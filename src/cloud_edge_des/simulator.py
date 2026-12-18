"""Request-Level Event-Driven Cloud-Edge Discrete-Event Simulator (DES).

Driven by authentic, peer-reviewed public high-resolution workload traces:
1. Primary (Train Days 1-7 / Held-out Test Days 8-14):
   Microsoft Azure Functions Dataset 2019 (HTTP triggers, Shahrad et al., USENIX ATC 2020)
   - 1-minute resolution HTTP invocation counts (20,160 real minutes, 2.81B invocations)
   - Empirical count-weighted HTTP function execution duration CDFs (strictly separated train vs test!)
2. External Non-Azure Cross-Domain Transfer (S5):
   NASA KSC HTTP Access Log (Jul 1995, Arlitt & Williamson 1997, 1-second timestamps -> 10s real bins)
   - Empirical HTTP response-byte-scaled service-time CDF

Physical cluster features:
- Priority-queue (heapq) request-level event timeline (ARRIVAL + REPLICA_READY events)
- Multi-server FIFO G/G/c queues with continuous cross-epoch backlog persistence
- Active-core-scaled cubic edge CMOS DVFS power: P_edge = c_edge * (0.20 + 0.55 * f_edge^3)
- Integer cloud container replicas {2..10} with cold-start boot delay (t_boot = 1.0 s)
- Physically grounded one-sided SLA-versus-cost operational objective (w* = 0.90, L* = 145 ms)
- Per-epoch substream-synchronized RNG for exact Glasserman-Yao CRN variance reduction
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

STATE_DIM = 14
ACTION_DIM = 4
TARGET_SLA = 0.90
SLA_LATENCY_MS = 145.0

DVFS_PSTATES = np.array([0.50, 0.775, 1.05, 1.325, 1.60], dtype=np.float64)
REPLICA_MIN, REPLICA_MAX = 2, 10


@dataclass
class DESTelemetry:
    step_idx: int
    sla_rate: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    power_edge: float
    power_cloud: float
    power_total: float
    edge_util: float
    cloud_util: float
    shed_rate: float
    active_replicas: int
    n_requests: int
    edge_cores_ratio: float = 1.0


def load_real_traces() -> dict[str, np.ndarray]:
    """Load authentic preprocessed Azure 2019 HTTP, NASA 1995 HTTP, and ClarkNet 1995 HTTP traces."""
    az = np.load(DATA_DIR / "azure2019_http_processed.npz")
    nasa = np.load(DATA_DIR / "nasa1995_http_processed.npz")
    clark = np.load(DATA_DIR / "clarknet1995_http_processed.npz")

    http_1min = az["http_1min"].astype(np.float64)
    train_mins = int(az["train_mins"])
    med_tr = float(np.median(http_1min[:train_mins]))
    az_norm = http_1min / max(1.0, med_tr)

    # Scale empirical Azure HTTP durations (mean ~215.5 ms on baseline vCPU) to edge compute units
    # (mean 36.0 ms at 1.0x normalized speed, preserving exact empirical Azure CDF skewness & quantiles!)
    dur_q_train_raw = az["dur_q_train_s"].astype(np.float64)
    dur_q_test_raw = az["dur_q_test_s"].astype(np.float64)
    scale_dur = 0.036 / max(1e-6, float(np.mean(dur_q_train_raw)))
    dur_q_train = dur_q_train_raw * scale_dur
    dur_q_test = dur_q_test_raw * scale_dur

    # NASA & ClarkNet empirical response-byte-proportional service-time CDFs (log-compressed payload work + fixed parse)
    def _bytes_to_work_cdf(bq: np.ndarray) -> np.ndarray:
        # Realistic web-request service work: fixed protocol/auth base + payload-proportional serialization
        w = 0.014 + 0.022 * (np.log1p(bq) / max(1.0, float(np.mean(np.log1p(bq)))))
        return np.clip(w, 0.008, 0.35)

    return {
        "azure_train_1min": az_norm[:train_mins].copy(),
        "azure_test_1min": az_norm[train_mins:].copy(),
        "dur_q_train": dur_q_train,
        "dur_q_test": dur_q_test,
        "nasa_10s": nasa["counts_10s"].astype(np.float64),
        "nasa_60s": nasa["counts_60s"].astype(np.float64),
        "nasa_dur_q": _bytes_to_work_cdf(nasa["bytes_q"].astype(np.float64)),
        "clark_2s": clark["counts_2s"].astype(np.float64),
        "clark_10s": clark["counts_10s"].astype(np.float64),
        "clark_dur_q": _bytes_to_work_cdf(clark["bytes_q"].astype(np.float64)),
    }


def decode_actuators(u: np.ndarray, quantize_hw: bool = False) -> tuple[float, int, float, float]:
    """Map normalized u in [-1, 1]^4 to physical infrastructure controls."""
    uc = np.clip(np.asarray(u, dtype=np.float64), -1.0, 1.0)
    f_edge = 1.05 + 0.55 * float(uc[0])
    c_cont = 6.0 + 4.0 * float(uc[1])
    p_edge = 0.50 + 0.35 * float(uc[2])
    shed = 0.50 + 0.50 * float(uc[3])

    c_cloud = int(np.clip(np.rint(c_cont), REPLICA_MIN, REPLICA_MAX))
    if quantize_hw:
        f_edge = float(DVFS_PSTATES[int(np.argmin(np.abs(DVFS_PSTATES - f_edge)))])
        p_grid = np.linspace(0.15, 0.85, 8)
        p_edge = float(p_grid[int(np.argmin(np.abs(p_grid - p_edge)))])
        s_grid = np.linspace(0.0, 1.0, 6)
        shed = float(s_grid[int(np.argmin(np.abs(s_grid - shed)))])
    return f_edge, c_cloud, p_edge, shed


def compute_step_reward(
    tel: DESTelemetry,
    u: np.ndarray,
    prev_u: np.ndarray,
) -> dict[str, float]:
    """Physically grounded one-sided operational objective."""
    sla_shortfall = max(0.0, TARGET_SLA - tel.sla_rate)
    r_sla = -6.0 * sla_shortfall - 28.0 * (sla_shortfall ** 2)
    r_cost = -1.35 * tel.power_total
    tail_excess = max(0.0, (tel.p95_ms - SLA_LATENCY_MS) / 100.0)
    r_tail = -1.2 * tail_excess - 2.5 * (tail_excess ** 2)
    du = np.asarray(u, dtype=np.float64) - np.asarray(prev_u, dtype=np.float64)
    r_smooth = -1.60 * float(np.dot(du, du))
    r_total = r_sla + r_cost + r_tail + r_smooth
    return {
        "r_total": float(r_total),
        "r_sla": float(r_sla),
        "r_cost": float(r_cost),
        "r_tail": float(r_tail),
        "r_smooth": float(r_smooth),
    }


def build_state_vector(
    tel: DESTelemetry | None,
    prev_u: np.ndarray,
    sla_ema: float,
    sla_deriv: float,
    innov_norm: float,
    d_edge_util: float = 0.0,
    d_cloud_util: float = 0.0,
) -> np.ndarray:
    if tel is None:
        return np.zeros(STATE_DIM, dtype=np.float64)
    sla_err = tel.sla_rate - TARGET_SLA
    p95_norm = np.clip((tel.p95_ms - SLA_LATENCY_MS) / 100.0, -1.5, 2.5)
    pwr_norm = np.clip((tel.power_total - 1.65) / 1.5, -1.5, 2.0)
    return np.array([
        np.clip(sla_err * 3.0, -2.0, 1.5),
        np.clip(sla_ema * 3.0, -2.0, 1.5),
        np.clip(sla_deriv * 3.0, -2.0, 2.0),
        float(p95_norm),
        float(pwr_norm),
        np.clip(tel.edge_util - 0.70, -1.0, 1.0),
        np.clip(tel.cloud_util - 0.70, -1.0, 1.0),
        np.clip(d_edge_util * 3.0, -1.5, 1.5),
        np.clip(d_cloud_util * 3.0, -1.5, 1.5),
        np.clip(innov_norm, 0.0, 2.5),
        float(prev_u[0]),
        float(prev_u[1]),
        float(prev_u[2]),
        float(prev_u[3]),
    ], dtype=np.float64)


class CloudEdgeDESPlant:
    """Request-level heapq Discrete-Event Simulator (DES) driven by empirical service-time CDFs."""

    def __init__(
        self,
        seed: int = 0,
        epoch_sec: float = 2.0,
        base_arrival_rate: float = 160.0,
        n_edge_cores_nom: int = 4,
        cold_start_sec: float = 1.0,
        sync_crn: bool = False,
        quantize_hw: bool = False,
        dur_cdf_table: np.ndarray | None = None,
    ) -> None:
        self.base_seed = int(seed)
        self.epoch_sec = float(epoch_sec)
        self.base_arrival_rate = float(base_arrival_rate)
        self.n_edge_cores_nom = int(n_edge_cores_nom)
        self.cold_start_sec = float(cold_start_sec)
        self.sync_crn = bool(sync_crn)
        self.quantize_hw = bool(quantize_hw)
        self.dur_cdf_table = None if dur_cdf_table is None else np.asarray(dur_cdf_table, dtype=np.float64)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.base_seed = int(seed)
        self.rng = np.random.default_rng(self.base_seed)
        self.t_now = 0.0
        self.edge_free_times = [0.0] * self.n_edge_cores_nom
        self.active_replicas = 5
        self.cloud_free_times = [0.0] * self.active_replicas
        self.booting_replicas: list[float] = []

    def _step_rng(self, step_idx: int) -> np.random.Generator:
        if self.sync_crn:
            ss = np.random.SeedSequence([self.base_seed, int(step_idx) + 1, 7919])
            return np.random.default_rng(ss)
        return self.rng

    def step(
        self,
        step_idx: int,
        load_mult: float,
        u: np.ndarray,
        job_scale: float = 1.0,
        edge_cores_mult: float = 1.0,
        cloud_wan_ms: float = 42.0,
        pareto_alpha: float | None = None,
    ) -> DESTelemetry:
        rng = self._step_rng(step_idx)
        f_edge, target_replicas, p_edge, shed_ctrl = decode_actuators(u, quantize_hw=self.quantize_hw)

        t_start = self.t_now
        t_end = t_start + self.epoch_sec

        # 1. Adjust active edge cores
        n_edge_active = max(1, int(round(self.n_edge_cores_nom * edge_cores_mult)))
        if len(self.edge_free_times) > n_edge_active:
            self.edge_free_times = sorted(self.edge_free_times)[:n_edge_active]
        elif len(self.edge_free_times) < n_edge_active:
            self.edge_free_times.extend([t_start] * (n_edge_active - len(self.edge_free_times)))
        heapq.heapify(self.edge_free_times)

        # 2. Reconcile cloud integer replicas with container cold-start delay
        still_booting = []
        for rt in self.booting_replicas:
            if rt <= t_start:
                heapq.heappush(self.cloud_free_times, t_start)
            else:
                still_booting.append(rt)
        self.booting_replicas = still_booting

        total_planned = len(self.cloud_free_times) + len(self.booting_replicas)
        if target_replicas > total_planned:
            for _ in range(target_replicas - total_planned):
                self.booting_replicas.append(t_start + self.cold_start_sec)
        elif target_replicas < total_planned:
            n_rem = total_planned - target_replicas
            while n_rem > 0 and self.booting_replicas:
                self.booting_replicas.pop()
                n_rem -= 1
            if n_rem > 0 and len(self.cloud_free_times) > REPLICA_MIN:
                keep = max(REPLICA_MIN, len(self.cloud_free_times) - n_rem)
                self.cloud_free_times = sorted(self.cloud_free_times)[-keep:]
                heapq.heapify(self.cloud_free_times)

        # 3. CRN-monotone Poisson arrival times + empirical service-time inverse-CDF sampling
        lam = max(2.0, self.base_arrival_rate * float(load_mult))
        n_max = int(lam * self.epoch_sec * 2.5) + 64
        u_arr = np.clip(rng.random(n_max), 1e-12, 1.0 - 1e-12)
        arr_times = t_start + np.cumsum(-np.log(u_arr) / lam)
        arr_times = arr_times[arr_times < t_end]
        n_req = len(arr_times)

        u_job = np.clip(rng.random(max(1, n_req)), 1e-12, 1.0 - 1e-12)
        u_route = rng.random(max(1, n_req))

        if self.dur_cdf_table is not None and pareto_alpha is None:
            # Monotone empirical inverse-CDF from authentic Azure 2019 / NASA / ClarkNet duration distributions
            idx_f = u_job * (len(self.dur_cdf_table) - 1)
            idx_lo = np.floor(idx_f).astype(np.int64)
            idx_hi = np.minimum(idx_lo + 1, len(self.dur_cdf_table) - 1)
            frac = idx_f - idx_lo
            work_units = (self.dur_cdf_table[idx_lo] * (1.0 - frac) + self.dur_cdf_table[idx_hi] * frac) * float(job_scale)
            work_units = np.minimum(work_units, 0.38)
        else:
            alpha = 2.6 if pareto_alpha is None else float(pareto_alpha)
            work_units = np.minimum(0.38, 0.022 * (u_job ** (-1.0 / alpha)) * float(job_scale))

        # Build heapq event timeline: REPLICA_READY (type=0) precedes simultaneous ARRIVAL (type=1)
        events: list[tuple[float, int, int]] = []
        for rt in self.booting_replicas:
            if rt < t_end:
                heapq.heappush(events, (rt, 0, -1))
        for i in range(n_req):
            heapq.heappush(events, (float(arr_times[i]), 1, i))
        self.booting_replicas = [rt for rt in self.booting_replicas if rt >= t_end]

        edge_rate = 1.15 * f_edge
        cloud_rate = 0.90
        edge_net_s = 0.008
        cloud_net_s = cloud_wan_ms / 1000.0
        divert_q_s = 0.095 - 0.055 * shed_ctrl
        drop_q_s = 0.240 - 0.115 * shed_ctrl

        latencies_ms = np.empty(n_req, dtype=np.float64)
        sla_ok = np.zeros(n_req, dtype=np.float64)
        n_shed = 0
        edge_busy_s = 0.0
        cloud_busy_s = 0.0

        while events:
            t_ev, ev_type, idx = heapq.heappop(events)
            if ev_type == 0:
                heapq.heappush(self.cloud_free_times, t_ev)
                continue

            w_i = float(work_units[idx])
            to_edge = float(u_route[idx]) < p_edge
            e_wait = max(0.0, self.edge_free_times[0] - t_ev)
            c_wait = max(0.0, self.cloud_free_times[0] - t_ev)

            if to_edge and shed_ctrl > 0.05 and e_wait > divert_q_s and (c_wait + cloud_net_s + 0.018) < (e_wait + edge_net_s) and (idx % 3 == 0):
                to_edge = False
                cloud_net_eff = cloud_net_s + 0.018
            else:
                cloud_net_eff = cloud_net_s

            pred_wait = e_wait if to_edge else c_wait
            if shed_ctrl > 0.10 and pred_wait > drop_q_s:
                n_shed += 1
                latencies_ms[idx] = SLA_LATENCY_MS * 1.45
                sla_ok[idx] = 0.0
                continue

            if to_edge:
                free_t = heapq.heappop(self.edge_free_times)
                start_t = t_ev if t_ev > free_t else free_t
                fin_t = start_t + w_i / edge_rate
                heapq.heappush(self.edge_free_times, fin_t)
                lat_ms = (fin_t - t_ev + edge_net_s) * 1000.0
                edge_busy_s += min(t_end, fin_t) - max(t_start, start_t)
            else:
                free_t = heapq.heappop(self.cloud_free_times)
                start_t = t_ev if t_ev > free_t else free_t
                fin_t = start_t + w_i / cloud_rate
                heapq.heappush(self.cloud_free_times, fin_t)
                lat_ms = (fin_t - t_ev + cloud_net_eff) * 1000.0
                cloud_busy_s += min(t_end, fin_t) - max(t_start, start_t)

            latencies_ms[idx] = lat_ms
            if lat_ms <= SLA_LATENCY_MS:
                sla_ok[idx] = 1.0

        self.t_now = t_end
        self.edge_free_times = [min(ft, t_end + 0.6) for ft in self.edge_free_times]
        self.cloud_free_times = [min(ft, t_end + 0.6) for ft in self.cloud_free_times]
        heapq.heapify(self.edge_free_times)
        heapq.heapify(self.cloud_free_times)
        self.active_replicas = len(self.cloud_free_times)

        # Physically grounded power: dead edge cores consume 0 power
        c_edge_active = float(n_edge_active) / float(self.n_edge_cores_nom)
        power_edge = c_edge_active * (0.20 + 0.55 * (f_edge ** 3))
        power_cloud = 0.14 * float(target_replicas)
        power_total = power_edge + power_cloud

        if n_req > 0:
            sla_rate = float(np.mean(sla_ok))
            p95_ms = float(np.percentile(latencies_ms, 95))
            p99_ms = float(np.percentile(latencies_ms, 99))
            mean_ms = float(np.mean(latencies_ms))
            shed_rate = float(n_shed / n_req)
        else:
            sla_rate, p95_ms, p99_ms, mean_ms, shed_rate = 1.0, 20.0, 25.0, 15.0, 0.0

        edge_util = float(np.clip(edge_busy_s / (self.epoch_sec * n_edge_active), 0.0, 1.0))
        cloud_util = float(np.clip(cloud_busy_s / (self.epoch_sec * max(1, self.active_replicas)), 0.0, 1.0))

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


def make_evaluation_scenarios(traces: dict[str, np.ndarray]) -> list[dict]:
    """Six held-out evaluation scenarios strictly disjoint from Azure Days 1-7 training split:
    S1: Azure 2019 HTTP Diurnal (Day 8, 80 real 1-min samples, unmodified)
    S2: Azure 2019 HTTP Real Flash Crowd (Day 9 authentic 5.2x spike window, linearly provisioned at 0.42x)
    S3: Azure 2019 HTTP + 75% Edge Outage OOD (Day 12, 4 -> 1 core at k=20, WAN 50 ms at k=45)
    S4: Azure 2019 HTTP Realistic Deploy Lag-1 (Day 13, 1.55x surge + 25% edge loss + Lag=1 + 5-state HW)
    S4b: Azure 2019 HTTP Realistic Deploy Lag-2 (same as S4 with Lag=2 + 5-state HW)
    S5: External Non-Azure Transfer — NASA KSC 1995 HTTP 10-second real trace (8.65x dynamic swing!)
    """
    az_te = traces["azure_test_1min"]
    dur_te = traces["dur_q_test"]

    # NASA 10s real active window (80 contiguous 10-second bins = 800 real seconds, 0.20x..1.73x)
    nasa_10s = traces["nasa_10s"]
    nasa_win = nasa_10s[91375 : 91375 + 80].copy()
    nasa_norm = nasa_win / max(1.0, float(np.median(nasa_win)))

    s4_base = {
        "trace": az_te[7200 : 7280].copy(),
        "dur_q": dur_te,
        "quantize_hw": True,
        "load_fn": lambda k, v: v * (1.55 if 30 <= k < 60 else 1.0),
        "job_scale_fn": lambda k: 1.20 if k >= 30 else 1.0,
        "edge_cap_fn": lambda k: 0.75 if k >= 55 else 1.0,
        "wan_fn": lambda k: 62.0 if k >= 55 else 42.0,
    }

    return [
        {
            "name": "S1_Azure_Diurnal",
            "trace": az_te[0:80].copy(),
            "dur_q": dur_te,
            "lag": 0,
            "quantize_hw": False,
            "load_fn": lambda k, v: v,
            "job_scale_fn": lambda k: 1.0,
            "edge_cap_fn": lambda k: 1.0,
            "wan_fn": lambda k: 42.0,
        },
        {
            "name": "S2_Azure_FlashCrowd",
            # Authentic Azure Day 9 production flash crowd (1.06x..5.60x -> linear 0.42x cluster sizing = 0.45x..2.35x!)
            "trace": az_te[2475:2555].copy(),
            "dur_q": dur_te,
            "lag": 0,
            "quantize_hw": False,
            "load_fn": lambda k, v: v * 0.42,
            "job_scale_fn": lambda k: 1.15 if k >= 25 else 1.0,
            "edge_cap_fn": lambda k: 1.0,
            "wan_fn": lambda k: 42.0,
        },
        {
            "name": "S3_EdgeOutage_OOD",
            "trace": az_te[5760:5840].copy(),
            "dur_q": dur_te,
            "lag": 0,
            "quantize_hw": False,
            "load_fn": lambda k, v: v * (1.35 if k >= 20 else 1.0),
            "job_scale_fn": lambda k: 1.10 if k >= 20 else 1.0,
            "edge_cap_fn": lambda k: 0.25 if k >= 20 else 1.0,
            "wan_fn": lambda k: 50.0 if k >= 45 else 42.0,
        },
        {"name": "S4_Deploy_Lag1", "lag": 1, **s4_base},
        {"name": "S4b_Deploy_Lag2", "lag": 2, **s4_base},
        {
            "name": "S5_NASA_External",
            "trace": nasa_norm,
            "dur_q": traces["nasa_dur_q"],
            "lag": 0,
            "quantize_hw": False,
            "load_fn": lambda k, v: v,
            "job_scale_fn": lambda k: 1.0,
            "edge_cap_fn": lambda k: 1.0,
            "wan_fn": lambda k: 42.0,
        },
    ]
