"""Request-Level Discrete-Event Cloud-Edge Simulator (heapq DES)
driven by authentic Wikimedia Foundation Nov 2024 hourly production traces.

Physical elements modeled via event-driven priority queue (heapq):
1. Non-homogeneous Poisson request arrivals scaled by real Wikimedia hourly traces
   (en.wikipedia.org for train/S1-S4; ja.wikipedia.org for S5 external cross-workload transfer).
2. Heavy-tailed Pareto service demand distribution (alpha=2.6 nominal, 1.75 under flash crowds).
3. Multi-server FIFO queues at Edge (N_edge CPU cores with DVFS frequency f_edge and cubic
   dynamic power P_edge = 0.20 + 0.55 * f_edge^3) and Cloud (integer replicas C_cloud in [2..10]
   with linear power/cost 0.14 * C_cloud and explicit container cold-start boot delay events).
4. Cross-epoch queue backlog persistence (unfinished requests carry over cleanly between steps).
5. Per-step substream RNG synchronization (sync_crn=True) for exact CRN variance reduction.
6. Physically grounded one-sided SLA objective (w* = 0.90, L_95 <= 145 ms) + direct cluster
   energy/replica cost + actuator thrashing penalty.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

TARGET_SLA = 0.90          # One-sided SLA target: >= 90% requests within 145 ms
SLA_LATENCY_MS = 145.0     # Aligned latency deadline (ms)
ACTION_DIM = 4             # [edge_dvfs, cloud_replicas, edge_offload, tail_admission]
STATE_DIM = 14             # Normalized controller observation vector (incl. util derivatives)

# Hardware discrete grids for realistic quantized deployment (S4)
DVFS_PSTATES = np.array([0.50, 0.775, 1.05, 1.325, 1.60], dtype=np.float64)
REPLICA_MIN, REPLICA_MAX = 2, 10


@dataclass
class DESTelemetry:
    """Exact per-epoch empirical telemetry collected from request-level DES."""
    step_idx: int
    sla_rate: float           # Fraction of arriving requests meeting <= 145 ms (and not shed)
    p95_ms: float             # Empirical 95th percentile end-to-end latency (ms)
    p99_ms: float             # Empirical 99th percentile end-to-end latency (ms)
    mean_ms: float            # Mean end-to-end latency (ms)
    power_edge: float         # Physical edge power: 0.20 + 0.55 * f_edge^3
    power_cloud: float        # Physical cloud replica cost: 0.14 * C_cloud
    power_total: float        # Total normalized cluster power/cost
    edge_util: float          # Empirical edge server utilization in [0, 1]
    cloud_util: float         # Empirical cloud server utilization in [0, 1]
    shed_rate: float          # Fraction of requests shed by admission gate
    active_replicas: int      # Effective active cloud replicas at end of epoch
    n_requests: int           # Total simulated requests in this epoch


def load_trace(name: str = "enwiki") -> np.ndarray:
    """Load authentic 720-hour Wikimedia traffic trace normalized by its training-split median."""
    fname = "real_trace_enwiki_202411.csv" if name == "enwiki" else "real_trace_jawiki_202411.csv"
    df = pd.read_csv(DATA_DIR / fname)
    views = df["views"].to_numpy(dtype=np.float64)
    # Normalize strictly using Days 1-14 (hours 0..335) median for enwiki (zero test leakage)
    ref_med = float(np.median(views[:336])) if name == "enwiki" else float(np.median(views))
    return views / ref_med


def decode_actuators(u: np.ndarray, quantize_hw: bool = False) -> tuple[float, int, float, float]:
    """Map normalized u in [-1, 1]^4 to physical infrastructure controls:
    - f_edge in [0.50, 1.60] (or 5 discrete P-states if quantize_hw=True)
    - c_cloud integer replicas in {2, ..., 10} (always integer in DES!)
    - p_edge offload probability in [0.15, 0.85] (10% steps if quantize_hw=True)
    - shed_thresh tail admission aggressiveness in [0.0, 1.0] (20% steps if quantize_hw=True)
    """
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
    """Physically grounded one-sided operational objective:
    1. One-sided SLA violation penalty (0 penalty when sla_rate >= TARGET_SLA = 0.90)
    2. Direct physical cluster power/replica cost (naturally curbs over-provisioning)
    3. Aligned P95 tail-latency excess penalty above 145 ms deadline
    4. Actuator thrashing penalty ||u_k - u_{k-1}||_2^2
    """
    sla_shortfall = max(0.0, TARGET_SLA - tel.sla_rate)
    r_sla = -6.0 * sla_shortfall - 28.0 * (sla_shortfall ** 2)

    r_cost = -1.35 * tel.power_total

    tail_excess = max(0.0, (tel.p95_ms - SLA_LATENCY_MS) / 100.0)
    r_tail = -1.2 * tail_excess - 2.5 * (tail_excess ** 2)

    du = np.asarray(u, dtype=np.float64) - np.asarray(prev_u, dtype=np.float64)
    # Realistic container/DVFS actuator thrashing cost (penalizes violent step-to-step oscillation)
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
    """14D normalized state vector shared across all RL controllers."""
    if tel is None:
        return np.zeros(STATE_DIM, dtype=np.float64)
    sla_err = tel.sla_rate - TARGET_SLA
    p95_norm = np.clip((tel.p95_ms - SLA_LATENCY_MS) / 100.0, -1.5, 3.0)
    pwr_norm = np.clip((tel.power_total - 1.50) / 1.0, -1.5, 2.5)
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
    """Event-driven heapq Discrete-Event Simulator (DES) for a two-tier Cloud-Edge cluster.

    Each control step simulates a continuous epoch of duration `epoch_sec` seconds
    (default 10.0 s at ~22 req/s nominal => ~220 individual requests per control epoch).
    Pending server busy times (residual queueing backlogs) and booting containers
    carry across epochs continuously.
    """

    def __init__(
        self,
        seed: int = 0,
        epoch_sec: float = 2.0,
        base_arrival_rate: float = 160.0,
        n_edge_cores_nom: int = 4,
        cold_start_sec: float = 1.0,
        sync_crn: bool = False,
        quantize_hw: bool = False,
    ) -> None:
        self.base_seed = int(seed)
        self.epoch_sec = float(epoch_sec)
        self.base_arrival_rate = float(base_arrival_rate)
        self.n_edge_cores_nom = int(n_edge_cores_nom)
        self.cold_start_sec = float(cold_start_sec)
        self.sync_crn = bool(sync_crn)
        self.quantize_hw = bool(quantize_hw)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.base_seed = int(seed)
        self.rng = np.random.default_rng(self.base_seed)
        self.t_now = 0.0
        # Server free-time min-heaps (exact multi-server FIFO G/G/c queues)
        self.edge_free_times = [0.0] * self.n_edge_cores_nom
        self.active_replicas = 5
        self.cloud_free_times = [0.0] * self.active_replicas
        # Scheduled cold-start container boot completions (ready_time)
        self.booting_replicas: list[float] = []

    def _step_rng(self, step_idx: int) -> np.random.Generator:
        if self.sync_crn:
            # Deterministic per-epoch substream for exact Glasserman & Yao CRN pairing
            ss = np.random.SeedSequence([self.base_seed, int(step_idx) + 1, 7919])
            return np.random.default_rng(ss)
        return self.rng

    def step(
        self,
        step_idx: int,
        load_mult: float,
        u: np.ndarray,
        pareto_alpha: float = 2.6,
        edge_cores_mult: float = 1.0,
        cloud_wan_ms: float = 42.0,
    ) -> DESTelemetry:
        rng = self._step_rng(step_idx)
        f_edge, target_replicas, p_edge, shed_ctrl = decode_actuators(u, quantize_hw=self.quantize_hw)

        t_start = self.t_now
        t_end = t_start + self.epoch_sec

        # 1. Adjust active edge cores (e.g. 50% node outage drops 4 cores -> 2 cores)
        n_edge_active = max(1, int(round(self.n_edge_cores_nom * edge_cores_mult)))
        if len(self.edge_free_times) > n_edge_active:
            self.edge_free_times = sorted(self.edge_free_times)[:n_edge_active]
        elif len(self.edge_free_times) < n_edge_active:
            self.edge_free_times.extend([t_start] * (n_edge_active - len(self.edge_free_times)))
        heapq.heapify(self.edge_free_times)

        # 2. Reconcile cloud integer replicas with realistic container cold-start delay
        # First bring online any containers that already finished booting before t_start
        still_booting = []
        for rt in self.booting_replicas:
            if rt <= t_start:
                heapq.heappush(self.cloud_free_times, t_start)
            else:
                still_booting.append(rt)
        self.booting_replicas = still_booting

        total_planned = len(self.cloud_free_times) + len(self.booting_replicas)
        if target_replicas > total_planned:
            # Scale UP: new containers incur cold_start_sec boot delay
            n_add = target_replicas - total_planned
            for _ in range(n_add):
                self.booting_replicas.append(t_start + self.cold_start_sec)
        elif target_replicas < total_planned:
            # Scale DOWN: cancel pending boots first, then gracefully retire soonest-free replicas
            n_rem = total_planned - target_replicas
            while n_rem > 0 and self.booting_replicas:
                self.booting_replicas.pop()
                n_rem -= 1
            if n_rem > 0 and len(self.cloud_free_times) > REPLICA_MIN:
                keep = max(REPLICA_MIN, len(self.cloud_free_times) - n_rem)
                self.cloud_free_times = sorted(self.cloud_free_times)[-keep:]
                heapq.heapify(self.cloud_free_times)

        # 3. Generate exact Poisson arrival event list + Pareto job demands using CRN-aligned draws
        lam = max(2.0, self.base_arrival_rate * float(load_mult))
        # Generate inter-arrival times via inverse CDF (monotone in U for maximal CRN correlation)
        n_max = int(lam * self.epoch_sec * 2.5) + 64
        u_arr = np.clip(rng.random(n_max), 1e-12, 1.0 - 1e-12)
        inter_arr = -np.log(u_arr) / lam
        arr_times = t_start + np.cumsum(inter_arr)
        arr_times = arr_times[arr_times < t_end]
        n_req = len(arr_times)

        # Synchronized draws for job size (Pareto inverse CDF) and routing decision
        u_job = np.clip(rng.random(max(1, n_req)), 1e-12, 1.0 - 1e-12)
        u_route = rng.random(max(1, n_req))

        # Pareto service work in normalized compute units:
        # At alpha=2.6, mean work = 0.022 * 2.6/1.6 = 0.0358 s (~31 ms on 1.15x edge core, ~39 ms on cloud)
        # Nominal edge RTT 8 ms -> ~39 ms total; cloud WAN 42 ms -> ~81 ms total (cleanly inside 145 ms SLA
        # when lightly loaded, crossing 145 ms realistically under FIFO queueing, bursts, and outages!)
        work_units = 0.022 * (u_job ** (-1.0 / pareto_alpha))
        work_units = np.minimum(work_units, 0.38)  # Cap extreme straggler at 380 ms compute work

        # Build heapq event timeline combining ARRIVAL (type=1) and REPLICA_READY (type=0)
        events: list[tuple[float, int, int]] = []
        for rt in self.booting_replicas:
            if rt < t_end:
                heapq.heappush(events, (rt, 0, -1))
        for i in range(n_req):
            heapq.heappush(events, (float(arr_times[i]), 1, i))

        # Remove booting replicas that will activate inside this epoch from pending list
        self.booting_replicas = [rt for rt in self.booting_replicas if rt >= t_end]

        # Processing speed per core / replica (calibrated so nominal load=1.0x gives ~68% util at u=0)
        edge_rate = 1.15 * f_edge       # Scales with DVFS frequency f_edge in [0.50, 1.60]
        cloud_rate = 0.90               # Fixed vCPU speed per integer container replica (2..10)
        edge_net_s = 0.008              # 8 ms edge RTT
        cloud_net_s = cloud_wan_ms / 1000.0

        # Adaptive straggler admission/rerouting threshold controlled by shed_ctrl in [0, 1]
        divert_q_s = 0.095 - 0.055 * shed_ctrl  # 95 ms down to 40 ms edge queue diversion trigger
        drop_q_s = 0.240 - 0.115 * shed_ctrl    # 240 ms down to 125 ms hard overload shed trigger

        latencies_ms = np.empty(n_req, dtype=np.float64)
        sla_ok = np.zeros(n_req, dtype=np.float64)
        n_shed = 0
        edge_busy_s = 0.0
        cloud_busy_s = 0.0

        while events:
            t_ev, ev_type, idx = heapq.heappop(events)
            if ev_type == 0:
                # REPLICA_READY: newly booted cloud container enters FIFO pool
                heapq.heappush(self.cloud_free_times, t_ev)
                continue

            w_i = float(work_units[idx])
            to_edge = float(u_route[idx]) < p_edge

            # Peek earliest server availability at both tiers
            e_wait = max(0.0, self.edge_free_times[0] - t_ev)
            c_wait = max(0.0, self.cloud_free_times[0] - t_ev)

            # Straggler-aware tier diversion: only stateless subset (35%) can spill from an overloaded edge
            # to remote cloud after ingress routing, incurring a realistic 18 ms redirect/serialization hop
            if to_edge and shed_ctrl > 0.05 and e_wait > divert_q_s and (c_wait + cloud_net_s + 0.018) < (e_wait + edge_net_s) and (idx % 3 == 0):
                to_edge = False
                cloud_net_eff = cloud_net_s + 0.018
            else:
                cloud_net_eff = cloud_net_s

            # Admission shedding only under severe predicted overload
            pred_wait = e_wait if to_edge else c_wait
            if shed_ctrl > 0.10 and pred_wait > drop_q_s:
                n_shed += 1
                latencies_ms[idx] = SLA_LATENCY_MS * 1.45  # Shed request counts as SLA miss (210 ms equiv)
                sla_ok[idx] = 0.0
                continue

            if to_edge:
                free_t = heapq.heappop(self.edge_free_times)
                start_t = t_ev if t_ev > free_t else free_t
                serv_t = w_i / edge_rate
                fin_t = start_t + serv_t
                heapq.heappush(self.edge_free_times, fin_t)
                lat_ms = (fin_t - t_ev + edge_net_s) * 1000.0
                edge_busy_s += min(t_end, fin_t) - max(t_start, start_t)
            else:
                free_t = heapq.heappop(self.cloud_free_times)
                start_t = t_ev if t_ev > free_t else free_t
                serv_t = w_i / cloud_rate
                fin_t = start_t + serv_t
                heapq.heappush(self.cloud_free_times, fin_t)
                lat_ms = (fin_t - t_ev + cloud_net_eff) * 1000.0
                cloud_busy_s += min(t_end, fin_t) - max(t_start, start_t)

            latencies_ms[idx] = lat_ms
            if lat_ms <= SLA_LATENCY_MS:
                sla_ok[idx] = 1.0

        self.t_now = t_end
        # Cap residual carryover backlog at 0.6s to keep unstable baselines finite
        self.edge_free_times = [min(ft, t_end + 0.6) for ft in self.edge_free_times]
        self.cloud_free_times = [min(ft, t_end + 0.6) for ft in self.cloud_free_times]
        heapq.heapify(self.edge_free_times)
        heapq.heapify(self.cloud_free_times)

        self.active_replicas = len(self.cloud_free_times)

        # Physical power/cost model: cubic edge CMOS DVFS + linear active/planned cloud replicas
        power_edge = 0.20 + 0.55 * (f_edge ** 3)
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
        )


def make_evaluation_scenarios(
    en_trace: np.ndarray,
    ja_trace: np.ndarray,
) -> list[dict]:
    """Five rigorous held-out evaluation scenarios (strictly Days 15-30 for enwiki, hours >= 336):
    S1: Diurnal (unmodified en.wikipedia.org hours 360..439)
    S2: Flash Crowd (enwiki hours 480..559 + 1.85x viral burst at k=25 + Pareto alpha=1.75 at k=50)
    S3: Edge Outage OOD (enwiki hours 600..679 + sudden 50% edge core loss at k=20 + 75ms WAN spike at k=50)
    S4: Realistic Deployment (enwiki hours 400..479 + 1.45x surge at k=30 + 1-step lag + 5-state HW quantization)
    S5: External Cross-Workload Transfer (unseen ja.wikipedia.org hours 360..439 with 9.48x diurnal swing!)
    """
    return [
        {
            "name": "S1_Diurnal",
            "trace": en_trace[360:440].copy(),
            "lag": 0,
            "quantize_hw": False,
            "load_fn": lambda k, v: v,
            "alpha_fn": lambda k: 2.6,
            "edge_cap_fn": lambda k: 1.0,
            "wan_fn": lambda k: 42.0,
        },
        {
            "name": "S2_FlashCrowd",
            "trace": en_trace[480:560].copy(),
            "lag": 0,
            "quantize_hw": False,
            "load_fn": lambda k, v: v * (1.85 if 25 <= k < 55 else 1.0),
            "alpha_fn": lambda k: 1.75 if k >= 50 else 2.6,
            "edge_cap_fn": lambda k: 1.0,
            "wan_fn": lambda k: 42.0,
        },
        {
            "name": "S3_EdgeOutage_OOD",
            "trace": en_trace[600:680].copy(),
            "lag": 0,
            "quantize_hw": False,
            "load_fn": lambda k, v: v * (1.35 if k >= 20 else 1.0),
            "alpha_fn": lambda k: 2.10 if k >= 20 else 2.6,
            "edge_cap_fn": lambda k: 0.25 if k >= 20 else 1.0,
            "wan_fn": lambda k: 50.0 if k >= 45 else 42.0,
        },
        {
            "name": "S4_Realistic_Deploy",
            "trace": en_trace[400:480].copy(),
            "lag": 1,
            "quantize_hw": True,
            "load_fn": lambda k, v: v * (1.60 if 30 <= k < 60 else 1.0),
            "alpha_fn": lambda k: 1.95 if k >= 30 else 2.6,
            "edge_cap_fn": lambda k: 0.75 if k >= 55 else 1.0,
            "wan_fn": lambda k: 62.0 if k >= 55 else 42.0,
        },
        {
            "name": "S5_JaWiki_External",
            "trace": ja_trace[360:440].copy(),
            "lag": 0,
            "quantize_hw": False,
            "load_fn": lambda k, v: v,
            "alpha_fn": lambda k: 2.4,
            "edge_cap_fn": lambda k: 1.0,
            "wan_fn": lambda k: 42.0,
        },
    ]
