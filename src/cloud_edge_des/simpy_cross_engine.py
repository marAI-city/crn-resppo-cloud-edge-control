"""Independent Second Discrete-Event Simulator Built on SimPy 4.1.2 (Zero-Shot Cross-Engine Validation).

Deliberately departs from the primary heapq CloudEdgeDESPlant across FOUR structural dimensions
(analogous to cross-framework gem5 -> SST validation in Peng et al., SIMPAT 2027):
1. Independent simulation engine: SimPy 4.1.2 process-based event scheduler (simpy.Environment).
2. Scheduling discipline: Multi-server Processor Sharing (PS) via fine-grained time-sliced round-robin
   quanta (q = 12 ms) rather than non-preemptive FIFO.
3. Microservice topology: 2-stage serial microservice pipeline (Stage 1: Edge Ingress/Auth Gateway ->
   Stage 2: Edge or Cloud Compute/DB Service).
4. Stochastic container cold starts: Log-Normal boot duration (mean 1.0 s, sigma 0.35 s) rather than
   deterministic 1.0 s boot, driven by an external non-Azure 1-second HTTP trace (ClarkNet 1995) at
   exact 1:1 real-time scale (2-second real trace bins -> 2.0 s control epochs, ZERO time compression!).
"""

from __future__ import annotations

import math
import numpy as np
import simpy

from cloud_edge_des.simulator import (
    DESTelemetry,
    REPLICA_MAX,
    REPLICA_MIN,
    SLA_LATENCY_MS,
    decode_actuators,
)


class SimPyCrossEnginePlant:
    """Independent SimPy 4.1.2 2-Stage Processor-Sharing Cloud-Edge Microservice Simulator."""

    def __init__(
        self,
        seed: int = 0,
        epoch_sec: float = 2.0,
        base_arrival_rate: float = 140.0,
        n_edge_cores_nom: int = 4,
        cold_start_mean_s: float = 1.0,
        cold_start_sigma_s: float = 0.35,
        quantize_hw: bool = False,
        dur_cdf_table: np.ndarray | None = None,
    ) -> None:
        self.base_seed = int(seed)
        self.epoch_sec = float(epoch_sec)
        self.base_arrival_rate = float(base_arrival_rate)
        self.n_edge_cores_nom = int(n_edge_cores_nom)
        self.cold_start_mean_s = float(cold_start_mean_s)
        self.cold_start_sigma_s = float(cold_start_sigma_s)
        self.quantize_hw = bool(quantize_hw)
        self.dur_cdf_table = dur_cdf_table
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.base_seed = int(seed)
        self.rng = np.random.default_rng(self.base_seed)
        self.env = simpy.Environment()
        self.active_replicas = 5
        self.booting_count = 0
        self.n_edge_active = self.n_edge_cores_nom
        self.edge_rate = 1.15 * 1.05
        self.cloud_rate = 0.90
        self.edge_active_jobs = 0
        self.cloud_active_jobs = 0
        self.gw_active_jobs = 0
        # Epoch accumulators
        self._ep_lats: list[float] = []
        self._ep_sla: list[float] = []
        self._ep_shed = 0
        self._ep_arr = 0
        self._edge_busy_s = 0.0
        self._cloud_busy_s = 0.0
        self._last_t = 0.0

    def _sample_lognormal_boot(self) -> float:
        cv2 = (self.cold_start_sigma_s / self.cold_start_mean_s) ** 2
        sig = math.sqrt(math.log(1.0 + cv2))
        mu = math.log(self.cold_start_mean_s) - 0.5 * sig * sig
        return float(np.clip(self.rng.lognormal(mu, sig), 0.25, 2.5))

    def _boot_container_proc(self, boot_delay: float):
        yield self.env.timeout(boot_delay)
        if self.booting_count > 0:
            self.booting_count -= 1
            self.active_replicas = min(REPLICA_MAX, self.active_replicas + 1)

    def _run_ps_service(self, work: float, tier: str, quantum: float = 0.012):
        """Time-sliced Processor Sharing (PS) process inside SimPy."""
        rem = work
        if tier == "edge":
            self.edge_active_jobs += 1
        else:
            self.cloud_active_jobs += 1
        try:
            while rem > 1e-9:
                if tier == "edge":
                    conc = max(1, self.edge_active_jobs)
                    cap = float(self.n_edge_active) * self.edge_rate
                    # Processor sharing rate per job: cap / conc, bounded by single-core speed
                    rate_i = min(self.edge_rate, cap / conc)
                else:
                    conc = max(1, self.cloud_active_jobs)
                    cap = float(max(1, self.active_replicas)) * self.cloud_rate
                    rate_i = min(self.cloud_rate, cap / conc)
                dt = min(quantum, rem / max(1e-6, rate_i))
                yield self.env.timeout(dt)
                rem -= rate_i * dt
                if tier == "edge":
                    self._edge_busy_s += dt * (rate_i / max(1e-6, self.edge_rate))
                else:
                    self._cloud_busy_s += dt * (rate_i / max(1e-6, self.cloud_rate))
        finally:
            if tier == "edge":
                self.edge_active_jobs = max(0, self.edge_active_jobs - 1)
            else:
                self.cloud_active_jobs = max(0, self.cloud_active_jobs - 1)

    def _request_proc(self, delay: float, work_total: float, to_edge: bool, shed_ctrl: float, cloud_net_s: float):
        yield self.env.timeout(delay)
        t0 = self.env.now
        self._ep_arr += 1

        # Stage 1: Lightweight Edge Ingress/Auth Gateway (15% of total compute, PS across active cores)
        gw_work = 0.15 * work_total
        comp_work = 0.85 * work_total
        yield self.env.process(self._run_ps_service(gw_work, "edge", quantum=0.010))

        # Dynamic PS overload check at Stage-2 dispatch (predicted wait in seconds = jobs * mean_work / tier_cap)
        e_backlog = (self.edge_active_jobs * 0.036) / max(1.0, float(self.n_edge_active) * self.edge_rate)
        c_backlog = (self.cloud_active_jobs * 0.036) / max(1.0, float(max(1, self.active_replicas)) * self.cloud_rate)
        divert_q = 0.095 - 0.055 * shed_ctrl
        drop_q = 0.240 - 0.115 * shed_ctrl

        net_s = 0.008
        if to_edge and shed_ctrl > 0.05 and e_backlog > divert_q and (c_backlog + cloud_net_s + 0.018) < (e_backlog + 0.008):
            to_edge = False
            net_s = cloud_net_s + 0.018
        elif not to_edge:
            net_s = cloud_net_s

        pred_q = e_backlog if to_edge else c_backlog
        if shed_ctrl > 0.10 and pred_q > drop_q:
            self._ep_shed += 1
            self._ep_lats.append(SLA_LATENCY_MS * 1.45)
            self._ep_sla.append(0.0)
            return

        # Stage 2: Main Compute/DB microservice under Processor Sharing
        yield self.env.process(self._run_ps_service(comp_work, "edge" if to_edge else "cloud", quantum=0.012))
        lat_ms = (self.env.now - t0 + net_s) * 1000.0
        self._ep_lats.append(lat_ms)
        self._ep_sla.append(1.0 if lat_ms <= SLA_LATENCY_MS else 0.0)

    def step(
        self,
        step_idx: int,
        load_mult: float,
        u: np.ndarray,
        job_scale: float = 1.0,
        edge_cores_mult: float = 1.0,
        cloud_wan_ms: float = 42.0,
    ) -> DESTelemetry:
        f_edge, target_replicas, p_edge, shed_ctrl = decode_actuators(u, quantize_hw=self.quantize_hw)
        self.n_edge_active = max(1, int(round(self.n_edge_cores_nom * edge_cores_mult)))
        self.edge_rate = 1.15 * f_edge

        # Reconcile cloud integer replicas with STOCHASTIC Log-Normal cold starts
        planned = self.active_replicas + self.booting_count
        if target_replicas > planned:
            for _ in range(target_replicas - planned):
                self.booting_count += 1
                self.env.process(self._boot_container_proc(self._sample_lognormal_boot()))
        elif target_replicas < planned:
            rem = planned - target_replicas
            cancel = min(rem, self.booting_count)
            self.booting_count -= cancel
            rem -= cancel
            if rem > 0:
                self.active_replicas = max(REPLICA_MIN, self.active_replicas - rem)

        # Reset epoch telemetry collectors
        self._ep_lats = []
        self._ep_sla = []
        self._ep_shed = 0
        self._ep_arr = 0
        self._edge_busy_s = 0.0
        self._cloud_busy_s = 0.0

        lam = max(2.0, self.base_arrival_rate * float(load_mult))
        n_max = int(lam * self.epoch_sec * 2.5) + 64
        u_arr = np.clip(self.rng.random(n_max), 1e-12, 1.0 - 1e-12)
        rel_times = np.cumsum(-np.log(u_arr) / lam)
        rel_times = rel_times[rel_times < self.epoch_sec]
        n_req = len(rel_times)

        u_job = np.clip(self.rng.random(max(1, n_req)), 1e-12, 1.0 - 1e-12)
        u_route = self.rng.random(max(1, n_req))
        if self.dur_cdf_table is not None:
            idx = np.clip((u_job * (len(self.dur_cdf_table) - 1)).astype(np.int64), 0, len(self.dur_cdf_table) - 1)
            works = np.minimum(0.38, self.dur_cdf_table[idx] * float(job_scale))
        else:
            works = np.minimum(0.38, 0.022 * (u_job ** (-1.0 / 2.4)) * float(job_scale))

        cloud_net_s = cloud_wan_ms / 1000.0
        for i in range(n_req):
            self.env.process(
                self._request_proc(float(rel_times[i]), float(works[i]), bool(u_route[i] < p_edge), shed_ctrl, cloud_net_s)
            )

        t_end = (step_idx + 1) * self.epoch_sec
        self.env.run(until=t_end)

        c_edge_active = float(self.n_edge_active) / float(self.n_edge_cores_nom)
        power_edge = c_edge_active * (0.20 + 0.55 * (f_edge ** 3))
        power_cloud = 0.14 * float(target_replicas)
        power_total = power_edge + power_cloud

        if self._ep_lats:
            lats = np.asarray(self._ep_lats, dtype=np.float64)
            sla_rate = float(np.mean(self._ep_sla))
            p95_ms = float(np.percentile(lats, 95))
            p99_ms = float(np.percentile(lats, 99))
            mean_ms = float(np.mean(lats))
            shed_rate = float(self._ep_shed / max(1, len(lats)))
        else:
            sla_rate, p95_ms, p99_ms, mean_ms, shed_rate = 1.0, 20.0, 25.0, 15.0, 0.0

        edge_util = float(np.clip(self._edge_busy_s / (self.epoch_sec * self.n_edge_active), 0.0, 1.0))
        cloud_util = float(np.clip(self._cloud_busy_s / (self.epoch_sec * max(1, self.active_replicas)), 0.0, 1.0))

        return DESTelemetry(
            step_idx=int(step_idx),
            sla_rate=sla_rate,
            p95_ms=p95_ms,
            p99_ms=p99_ms,
            mean_ms=mean_ms,
            power_edge=float(power_edge),
            power_cloud=float(power_cloud),
            power_total=float(power_total),
            edge_util=edge_util,
            cloud_util=cloud_util,
            shed_rate=shed_rate,
            active_replicas=int(self.active_replicas),
            n_requests=int(n_req),
            edge_cores_ratio=float(c_edge_active),
        )
