"""Cloud-Edge DES Controllers:
1. DelayAlignedRLSMPC (2D Smooth MPC and 4D Multi-Objective MPC) with:
   - Automatic telemetry-timestamp delay detection & action-history ring buffer
   - Time-aligned RLS parameter identification (phi_{k-delta}, y_k)
   - Smith-predictor in-flight action compensation
   - Physical monotonicity bounds + offset-free disturbance observer
   - Exact Lipschitz-normalized projected gradient descent (PGD-QP)
2. InnovationGatedResidualController:
   - Couples DelayAlignedRLSMPC + zero-initialized residual MLP +
     Innovation-Aware Error Gate + Hard Slew-Rate & Box Safety Filter
3. Baselines: ThresholdHPA, MultiLoopPID, FrameStackedPPOController, GaussianMLPActorCritic.
"""

from __future__ import annotations

from collections import deque
import numpy as np
from .simulator import (
    ACTION_DIM,
    DESTelemetry,
    SLA_LATENCY_MS,
    STATE_DIM,
    TARGET_SLA,
    build_state_vector,
)


class GaussianMLPActorCritic:
    """Pure-NumPy 2-layer tanh Gaussian MLP Actor-Critic with Adam & PPO update."""

    def __init__(self, state_dim: int, action_dim: int = ACTION_DIM, hidden: int = 32, seed: int = 0) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden = int(hidden)
        rng = np.random.default_rng(seed)

        def init_w(n_in: int, n_out: int, scale: float = 1.0) -> np.ndarray:
            return rng.normal(0.0, scale * np.sqrt(2.0 / (n_in + n_out)), size=(n_in, n_out)).astype(np.float64)

        self.params: dict[str, np.ndarray] = {
            "a_W1": init_w(state_dim, hidden), "a_b1": np.zeros(hidden),
            "a_W2": init_w(hidden, hidden),    "a_b2": np.zeros(hidden),
            "a_W3": init_w(hidden, action_dim, 0.05), "a_b3": np.zeros(action_dim),
            "log_std": np.full(action_dim, -0.90, dtype=np.float64),
            "c_W1": init_w(state_dim, hidden), "c_b1": np.zeros(hidden),
            "c_W2": init_w(hidden, hidden),    "c_b2": np.zeros(hidden),
            "c_W3": init_w(hidden, 1, 0.05),   "c_b3": np.zeros(1),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    def zero_init_residual_head(self, log_std: float = -0.90) -> None:
        # Near-zero initialization (1e-3) preserves safe MPC warm-start while avoiding exact zero
        # backprop lock on update 1 (d_h2 = d_z3 @ a_W3.T != 0).
        rng_z = np.random.default_rng(17)
        self.params["a_W3"][:] = rng_z.normal(0.0, 1e-3, size=self.params["a_W3"].shape)
        self.params["a_b3"][:] = 0.0
        self.params["log_std"][:] = float(log_std)

    def clone_weights(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def load_weights(self, w: dict[str, np.ndarray]) -> None:
        for k in self.params:
            self.params[k] = np.asarray(w[k], dtype=np.float64).copy()

    def forward_actor(self, S: np.ndarray) -> tuple[np.ndarray, tuple]:
        z1 = S @ self.params["a_W1"] + self.params["a_b1"]
        h1 = np.tanh(z1)
        z2 = h1 @ self.params["a_W2"] + self.params["a_b2"]
        h2 = np.tanh(z2)
        z3 = h2 @ self.params["a_W3"] + self.params["a_b3"]
        mu = np.tanh(z3)
        return mu, (S, h1, h2, mu)

    def forward_critic(self, S: np.ndarray) -> tuple[np.ndarray, tuple]:
        z1 = S @ self.params["c_W1"] + self.params["c_b1"]
        h1 = np.tanh(z1)
        z2 = h1 @ self.params["c_W2"] + self.params["c_b2"]
        h2 = np.tanh(z2)
        val = (h2 @ self.params["c_W3"] + self.params["c_b3"]).squeeze(-1)
        return val, (S, h1, h2)

    def sample_action(
        self,
        state: np.ndarray,
        rng: np.random.Generator,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        S = state[None, :]
        mu, _ = self.forward_actor(S)
        mu = mu[0]
        val = float(self.forward_critic(S)[0][0])
        std = np.exp(np.clip(self.params["log_std"], -2.2, 0.2))
        if deterministic:
            act = np.clip(mu, -1.0, 1.0)
            logp = 0.0
        else:
            raw = mu + std * rng.standard_normal(self.action_dim)
            act = np.clip(raw, -1.0, 1.0)
            logp = float(-0.5 * np.sum(((act - mu) / std) ** 2 + 2.0 * np.log(std) + np.log(2.0 * np.pi)))
        return act, logp, val

    def ppo_update(
        self,
        S: np.ndarray,
        A: np.ndarray,
        old_lp: np.ndarray,
        ret: np.ndarray,
        adv: np.ndarray,
        clip_eps: float = 0.20,
        lr: float = 2.5e-3,
        epochs: int = 6,
        ent_coef: float = 0.004,
        vf_coef: float = 0.5,
        max_grad_norm: float = 1.5,
        step_weights: np.ndarray | None = None,
    ) -> None:
        adv_n = (adv - np.mean(adv)) / (np.std(adv) + 1e-8)
        n = len(S)
        sw = np.ones(n, dtype=np.float64) if step_weights is None else np.asarray(step_weights, dtype=np.float64)
        sw_sum = max(1.0, float(np.sum(sw)))
        for _ in range(epochs):
            mu, (s_a, h1_a, h2_a, mu_a) = self.forward_actor(S)
            val, (s_c, h1_c, h2_c) = self.forward_critic(S)

            log_std = np.clip(self.params["log_std"], -2.2, 0.2)
            std = np.exp(log_std)
            inv_var = 1.0 / (std ** 2)
            diff = A - mu
            lp = -0.5 * np.sum((diff ** 2) * inv_var + 2.0 * log_std + np.log(2.0 * np.pi), axis=-1)

            ratio = np.exp(np.clip(lp - old_lp, -10.0, 10.0))
            active = ((adv_n >= 0) & (ratio <= 1.0 + clip_eps)) | ((adv_n < 0) & (ratio >= 1.0 - clip_eps))
            d_lp = np.where(active, -ratio * adv_n * sw, 0.0) / sw_sum

            d_mu = d_lp[:, None] * (diff * inv_var)
            d_z3 = d_mu * (1.0 - mu_a ** 2)

            grads: dict[str, np.ndarray] = {}
            grads["a_W3"] = h2_a.T @ d_z3
            grads["a_b3"] = np.sum(d_z3, axis=0)
            d_h2 = d_z3 @ self.params["a_W3"].T
            d_z2 = d_h2 * (1.0 - h2_a ** 2)
            grads["a_W2"] = h1_a.T @ d_z2
            grads["a_b2"] = np.sum(d_z2, axis=0)
            d_h1 = d_z2 @ self.params["a_W2"].T
            d_z1 = d_h1 * (1.0 - h1_a ** 2)
            grads["a_W1"] = s_a.T @ d_z1
            grads["a_b1"] = np.sum(d_z1, axis=0)

            d_log_std = np.sum(d_lp[:, None] * ((diff ** 2) * inv_var - 1.0), axis=0) - ent_coef
            grads["log_std"] = d_log_std

            # Critic gradient
            d_val = (vf_coef * 2.0 * (val - ret) / n)[:, None]
            grads["c_W3"] = h2_c.T @ d_val
            grads["c_b3"] = np.sum(d_val, axis=0)
            dc_h2 = d_val @ self.params["c_W3"].T
            dc_z2 = dc_h2 * (1.0 - h2_c ** 2)
            grads["c_W2"] = h1_c.T @ dc_z2
            grads["c_b2"] = np.sum(dc_z2, axis=0)
            dc_h1 = dc_z2 @ self.params["c_W2"].T
            dc_z1 = dc_h1 * (1.0 - h1_c ** 2)
            grads["c_W1"] = s_c.T @ dc_z1
            grads["c_b1"] = np.sum(dc_z1, axis=0)

            # Global norm clip + Adam step
            total_norm = np.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
            scale = min(1.0, max_grad_norm / (total_norm + 1e-8))
            self._t += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            for k, g in grads.items():
                gk = g * scale
                self._m[k] = b1 * self._m[k] + (1.0 - b1) * gk
                self._v[k] = b2 * self._v[k] + (1.0 - b2) * (gk ** 2)
                mh = self._m[k] / (1.0 - b1 ** self._t)
                vh = self._v[k] / (1.0 - b2 ** self._t)
                self.params[k] -= lr * mh / (np.sqrt(vh) + eps)
            self.params["log_std"] = np.clip(self.params["log_std"], -2.1, -0.25)


class DelayAlignedRLSMPC:
    """Delay-Aligned Offset-Free Online RLS-MPC with Smith-Predictor Compensation.

    Supports both:
    - 2D regulated output (Smooth RLS-MPC): [sla_rate - 0.92, (p95_ms - 138)/100]
    - 4D multi-objective linear output (4D RLS-MPC): adds [power_total - 1.35, edge_util - 0.72]
    """

    def __init__(
        self,
        horizon: int = 5,
        slew_limit: float = 0.35,
        r_du: float = 0.45,
        r_u: float = 0.25,
        lambda_rls: float = 0.92,
        dist_alpha: float = 0.55,
        multi_obj: bool = False,
        use_delay_align: bool = True,
        sla_setpoint: float = 0.94,
    ) -> None:
        self.horizon = int(horizon)
        self.slew_limit = float(slew_limit)
        self.r_du = float(r_du)
        self.r_u = float(r_u)
        self.lambda_rls = float(lambda_rls)
        self.dist_alpha = float(dist_alpha)
        self.multi_obj = bool(multi_obj)
        self.use_delay_align = bool(use_delay_align)
        self.sla_setpoint = float(sla_setpoint)
        self.out_dim = 4 if multi_obj else 3
        self.reset()

    def reset(self) -> None:
        self.prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
        self.u_history: dict[int, np.ndarray] = {}
        self.step_counter = 0
        self.last_innov_norm = 0.0

        # 3D Physics-informed sensitivity matrix B_nom (y_k = [e_sla, e_p95, edge_util - cloud_util]):
        # Separating cross-tier utilization balance (row 2, strictly monotone in u[2]) lets linear MPC
        # automatically offload traffic off a failed edge node during OOD outages (S3).
        self.B_nom = np.zeros((self.out_dim, ACTION_DIM), dtype=np.float64)
        self.B_nom[0] = [ 0.18,  0.24,  0.00,  0.02]  # d(SLA)/du
        self.B_nom[1] = [-0.28, -0.34,  0.00, -0.04]  # d(P95/100)/du
        self.B_nom[2] = [-0.25,  0.20,  0.65, -0.05]  # d(edge_util - cloud_util)/du
        if self.multi_obj:
            self.B_nom[3] = [0.65, 0.56, 0.00, 0.00]  # d(power)/du (4th linear channel)

        self.r_u_vec = np.array([0.60, 0.22, 0.08, 0.50], dtype=np.float64) * (self.r_u / 0.25)
        self.theta = np.zeros((self.out_dim, ACTION_DIM + 1), dtype=np.float64)
        self.theta[:, :ACTION_DIM] = self.B_nom.copy()
        self.P = np.eye(ACTION_DIM + 1, dtype=np.float64) * 1.5
        self.d_hat = np.zeros(self.out_dim, dtype=np.float64)
        self.prev_err_d = np.zeros(self.out_dim, dtype=np.float64)
        self.d_lead = np.zeros(self.out_dim, dtype=np.float64)
        self.detected_lag = 0

        if self.multi_obj:
            self.Q = np.diag([120.0, 34.0, 70.0, 3.5])
        else:
            self.Q = np.diag([120.0, 34.0, 70.0])

    def _extract_y(self, tel: DESTelemetry) -> np.ndarray:
        # One-sided SLA shortfall + gentle trim only when well above SLA target
        sp = self.sla_setpoint + (0.008 * self.detected_lag if self.use_delay_align else 0.0)
        if tel.sla_rate < sp:
            e_sla = tel.sla_rate - sp
        elif tel.sla_rate > 0.975:
            e_sla = 0.20 * (tel.sla_rate - 0.975)
        else:
            e_sla = 0.0
        # One-sided P95 latency tracking + Cross-tier utilization balance (edge_util - cloud_util)
        e_p95 = max(0.0, (tel.p95_ms - 134.0) / 100.0)
        e_imb = tel.edge_util - tel.cloud_util
        if not self.multi_obj:
            return np.array([e_sla, e_p95, e_imb], dtype=np.float64)
        e_pwr = tel.power_total - 1.35
        return np.array([e_sla, e_p95, e_imb, e_pwr], dtype=np.float64)

    def _apply_physical_bounds(self) -> None:
        """Enforce physical sign consistency on primary & tier-balance channels + shrinkage."""
        B = 0.85 * self.theta[:, :ACTION_DIM] + 0.15 * self.B_nom
        B[0, 0] = np.clip(B[0, 0], 0.08, 0.42)
        B[0, 1] = np.clip(B[0, 1], 0.10, 0.48)
        B[0, 2] = np.clip(B[0, 2], -0.30, 0.30)
        B[0, 3] = np.clip(B[0, 3], 0.00, 0.12)
        B[1, 0] = np.clip(B[1, 0], -0.55, -0.10)
        B[1, 1] = np.clip(B[1, 1], -0.58, -0.12)
        B[1, 2] = np.clip(B[1, 2], -0.35, 0.35)
        B[1, 3] = np.clip(B[1, 3], -0.18, 0.00)
        B[2, 2] = np.clip(B[2, 2], 0.35, 1.10)
        if self.multi_obj:
            B[3, 0] = np.clip(B[3, 0], 0.25, 1.40)
            B[3, 1] = np.clip(B[3, 1], 0.35, 0.80)
        self.theta[:, :ACTION_DIM] = B
        self.theta[:, -1] = np.clip(self.theta[:, -1], -0.6, 0.6)

    def _update_rls_and_observer(self, tel: DESTelemetry) -> np.ndarray:
        # Time-align regressor phi with exact action that generated tel.step_idx!
        self.detected_lag = 0
        if self.use_delay_align and tel.step_idx in self.u_history:
            u_aligned = self.u_history[tel.step_idx]
            self.detected_lag = max(0, (self.step_counter - 1) - tel.step_idx)
        else:
            u_aligned = self.prev_u
        y = self._extract_y(tel)

        phi = np.concatenate([u_aligned, [1.0]])
        y_pred_prior = self.theta @ phi + self.d_hat
        innov = y - y_pred_prior
        # Track normalized 2D primary innovation for Innovation-Aware Error Gate
        self.last_innov_norm = float(np.linalg.norm(innov[:2]))

        # RLS update on exact time-aligned pair (phi_{k-delta}, y_k)
        denom = self.lambda_rls + float(phi @ self.P @ phi)
        K_gain = (self.P @ phi) / max(1e-8, denom)
        self.theta += np.outer(y - self.theta @ phi, K_gain)
        self.P = (self.P - np.outer(K_gain, phi @ self.P)) / self.lambda_rls
        tr_p = float(np.trace(self.P))
        if tr_p > 25.0:
            self.P *= 25.0 / tr_p
        self._apply_physical_bounds()

        # Delay-aware predictive lead disturbance observer (Normey-Rico & Camacho, 2008):
        # 1. Exact time-aligned regressor (phi_{k-delta}, y_k) keeps RLS unbiased under telemetry lag.
        # 2. One-sided predictive lead extrapolates worsening SLA/P95 trends across the blind lag window.
        err_d = y - self.theta @ phi
        self.d_hat = self.dist_alpha * err_d + (1.0 - self.dist_alpha) * self.d_hat
        self.d_hat = np.clip(self.d_hat, -1.2, 1.2)
        self.d_lead = np.zeros(self.out_dim, dtype=np.float64)
        if self.use_delay_align and self.detected_lag > 0:
            slope = err_d - self.prev_err_d
            # Extrapolate worsening SLA drop (slope[0] < 0) and rising P95 (slope[1] > 0) across lag
            self.d_lead[0] = float(np.clip(0.35 * self.detected_lag * min(0.0, slope[0]), -0.30, 0.0))
            self.d_lead[1] = float(np.clip(0.35 * self.detected_lag * max(0.0, slope[1]), 0.0, 0.40))
        self.prev_err_d = err_d.copy()
        return y

    def compute_mpc_action(self, tel: DESTelemetry | None) -> np.ndarray:
        if tel is not None:
            self._update_rls_and_observer(tel)
        else:
            self.last_innov_norm = 0.0
            self.detected_lag = 0
            self.d_lead = np.zeros(self.out_dim, dtype=np.float64)

        B = self.theta[:, :ACTION_DIM]
        c_eff = self.theta[:, -1] + self.d_hat + self.d_lead
        H = self.horizon
        r_du_eff = self.r_du
        BtQ = B.T @ self.Q
        BtQB = BtQ @ B
        eig_max = float(np.max(np.linalg.eigvalsh(BtQB)))
        L = 2.0 * (eig_max + float(np.max(self.r_u_vec)) + 4.0 * r_du_eff)
        eta = 1.0 / max(1e-6, L)

        # Zero-anchor linear MPC (unbiased baseline; nonlinear cubic-DVFS & offload learned by RL)
        u_ref = np.zeros(ACTION_DIM, dtype=np.float64)
        U = np.tile(self.prev_u, (H, 1))
        disc = np.array([0.9 ** j for j in range(H)], dtype=np.float64)
        # Physical actuator slew rates:
        # - Cloud replicas (u[1]) and routing/admission stay smoothly slew-limited (0.35/epoch).
        # - Edge CPU DVFS (u[0]) switches P-states in microseconds: smoothly limited during nominal
        #   operation, with unthrottled emergency scale-up (1.0) during severe SLA/P95 overload
        #   (matching real Linux schedutil/ondemand turbo governors).
        slew_up = self.slew_limit
        slew_down = self.slew_limit / (1.0 + 1.2 * self.detected_lag) if self.use_delay_align else self.slew_limit
        emerg_dvfs = (tel is not None) and (tel.sla_rate < TARGET_SLA - 0.02 or tel.p95_ms > SLA_LATENCY_MS + 20.0)
        lo_step = np.array([-slew_down, -slew_down, -slew_up, -slew_up], dtype=np.float64)
        hi_step = np.array([1.0 if emerg_dvfs else slew_up, slew_up, slew_up, slew_up], dtype=np.float64)

        for _ in range(50):
            # Vectorized gradient computation over horizon H
            Y_pred = U @ B.T + c_eff[None, :]
            grad = 2.0 * (disc[:, None] * (Y_pred @ self.Q)) @ B + 2.0 * (U - u_ref[None, :]) * self.r_u_vec[None, :]
            U_prev = np.vstack([self.prev_u[None, :], U[:-1]])
            grad += 2.0 * r_du_eff * (U - U_prev)
            grad[:-1] -= 2.0 * r_du_eff * (U[1:] - U[:-1])
            U -= eta * grad
            # Sequential slew & box projection
            p = self.prev_u
            for j in range(H):
                du = np.clip(U[j] - p, lo_step, hi_step)
                U[j] = np.clip(p + du, -1.0, 1.0)
                p = U[j]
        return U[0].copy()

    def act(self, tel: DESTelemetry | None) -> np.ndarray:
        u = self.compute_mpc_action(tel)
        self.u_history[self.step_counter] = u.copy()
        self.prev_u = u.copy()
        self.step_counter += 1
        return u


class InnovationGatedResidualController:
    """Delay-Aligned RLS-MPC + Innovation-Aware Error-Gated Residual PPO + Hard Slew Filter."""

    def __init__(
        self,
        policy: GaussianMLPActorCritic,
        beta0: float = 0.65,
        kappa_sla: float = 65.0,
        kappa_innov: float = 12.0,
        slew_limit: float = 0.35,
        r_du: float = 0.45,
        lambda_rls: float = 0.92,
        dist_alpha: float = 0.55,
        use_innovation_gate: bool = True,
        use_delay_align: bool = True,
        use_slew_filter: bool = True,
    ) -> None:
        self.policy = policy
        self.beta0 = float(beta0)
        self.kappa_sla = float(kappa_sla)
        self.kappa_innov = float(kappa_innov)
        self.slew_limit = float(slew_limit)
        self.use_innovation_gate = bool(use_innovation_gate)
        self.use_slew_filter = bool(use_slew_filter)
        self.mpc = DelayAlignedRLSMPC(
            horizon=5, slew_limit=slew_limit, r_du=r_du,
            lambda_rls=lambda_rls, dist_alpha=dist_alpha,
            multi_obj=False, use_delay_align=use_delay_align,
        )
        self.dummy_rng = np.random.default_rng(0)
        self.reset()

    def reset(self) -> None:
        self.mpc.reset()
        self.prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
        self.sla_ema = 0.0
        self.prev_sla_err = 0.0
        self.prev_e_util = 0.5
        self.prev_c_util = 0.5
        self.last_gate = self.beta0

    def compute_gate(self, tel: DESTelemetry | None, innov_norm: float) -> float:
        if tel is None:
            return self.beta0
        if not self.use_innovation_gate:
            # Legacy slow EMA gate (for causal ablation)
            return self.beta0 * float(np.exp(-22.0 * (self.sla_ema ** 2)))
        # Tight Innovation-Aware One-Sided Fault Gate (w_safe = 0.92):
        # Retains full residual authority whenever SLA >= 92% and RLS innovation is small,
        # while slamming shut to ~0 on Step 1 of SLA shortfalls or severe OOD faults (S3).
        sla_shortfall = max(0.0, (TARGET_SLA + 0.02) - tel.sla_rate)
        exponent = self.kappa_sla * (sla_shortfall ** 2) + self.kappa_innov * (innov_norm ** 2)
        return self.beta0 * float(np.exp(-exponent))

    def apply_safety_barrier(self, tel: DESTelemetry | None, act_res: np.ndarray, u_mpc: np.ndarray, gate: float) -> np.ndarray:
        """Physically asymmetric Control Barrier Function (CBF) projection (Ames et al., 2019):
        1. Cloud replicas u[1] (linear cost, 1.0s container cold-start): enforce warm-pool floor
           u[1] >= -0.20 (minReplicas=5) and forbid a[1] < 0 whenever SLA < 0.92 or P95 > 138 ms.
        2. Edge DVFS u[0] (cubic f^3 power, microsecond P-state switch): enforce active P-state
           floor u[0] >= -0.38 (f_edge >= 0.84 GHz, avoiding sleep-state burst shocks while
           retaining >75% of cubic power savings) and forbid a[0] < 0 during SLA emergencies/OOD.
        """
        a = act_res.copy()
        if tel is None or not self.use_innovation_gate:
            return a
        # Protect linear cloud replicas under SLA/P95 stress; forbid pushing traffic onto an overloaded edge!
        if tel.sla_rate < TARGET_SLA + 0.02 or tel.p95_ms > SLA_LATENCY_MS - 7.0:
            a[1] = max(0.0, a[1])
            if tel.edge_util > 0.88:
                a[2] = min(0.0, a[2])
        # Protect local edge DVFS strictly under severe SLA emergency or OOD model shock
        if tel.sla_rate < TARGET_SLA - 0.02 or self.mpc.last_innov_norm > 0.28:
            a[0] = max(0.0, a[0])
        if gate > 1e-6:
            # Utilization-aware active/warm-pool floors:
            # During active daytime load (edge_util > 0.42 or cloud_util > 0.35), maintain active
            # DVFS (u[0]>=-0.32) & warm replicas (u[1]>=-0.05) to prevent burst-onset cold-start craters;
            # during deep off-peak troughs (e.g., ja.wikipedia.org 4 AM 0.25x load), allow deep power saving.
            active_load = (tel.edge_util > 0.42) or (tel.cloud_util > 0.35)
            dvfs_floor = -0.32 if active_load else -0.58
            rep_floor = -0.05 if active_load else -0.60
            if (u_mpc[0] + gate * a[0]) < dvfs_floor:
                a[0] = max(a[0], (dvfs_floor - u_mpc[0]) / gate)
            if (u_mpc[1] + gate * a[1]) < rep_floor:
                a[1] = max(a[1], (rep_floor - u_mpc[1]) / gate)
        return np.clip(a, -1.0, 1.0)

    def act(self, tel: DESTelemetry | None, deterministic: bool = True, rng: np.random.Generator | None = None) -> np.ndarray:
        if tel is not None:
            err = tel.sla_rate - TARGET_SLA
            self.sla_ema = 0.55 * err + 0.45 * self.sla_ema
            err_deriv = err - self.prev_sla_err
            self.prev_sla_err = err
            de_u = tel.edge_util - self.prev_e_util
            dc_u = tel.cloud_util - self.prev_c_util
            self.prev_e_util = tel.edge_util
            self.prev_c_util = tel.cloud_util
        else:
            err_deriv = de_u = dc_u = 0.0

        self.mpc.prev_u = self.prev_u.copy()
        u_mpc = self.mpc.compute_mpc_action(tel)
        innov = self.mpc.last_innov_norm
        # Feed (obs_14D, u_mpc_4D) = 18D state so residual actor observes both load trends and MPC command
        st = np.concatenate([build_state_vector(tel, self.prev_u, self.sla_ema, err_deriv, innov, de_u, dc_u), u_mpc], axis=0)
        act_res, _, _ = self.policy.sample_action(st, rng or self.dummy_rng, deterministic=deterministic)

        gate = self.compute_gate(tel, innov)
        self.last_gate = gate
        act_safe = self.apply_safety_barrier(tel, act_res, u_mpc, gate)
        u_cmd = u_mpc + gate * act_safe
        if self.use_slew_filter:
            slew_down = self.slew_limit / (1.0 + 1.2 * self.mpc.detected_lag) if self.mpc.use_delay_align else self.slew_limit
            emerg_dvfs = (tel is not None) and (tel.sla_rate < TARGET_SLA - 0.02 or tel.p95_ms > SLA_LATENCY_MS + 20.0)
            lo_s = np.array([-slew_down, -slew_down, -self.slew_limit, -self.slew_limit], dtype=np.float64)
            hi_s = np.array([1.0 if emerg_dvfs else self.slew_limit, self.slew_limit, self.slew_limit, self.slew_limit], dtype=np.float64)
            u_app = np.clip(self.prev_u + np.clip(u_cmd - self.prev_u, lo_s, hi_s), -1.0, 1.0)
        else:
            u_app = np.clip(u_cmd, -1.0, 1.0)

        self.mpc.u_history[self.mpc.step_counter] = u_app.copy()
        self.mpc.step_counter += 1
        self.prev_u = u_app.copy()
        return u_app


class ThresholdHPA:
    """Industry-standard deadband Horizontal Pod + DVFS Autoscaler."""

    def reset(self) -> None:
        self.u = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def act(self, tel: DESTelemetry | None) -> np.ndarray:
        if tel is None:
            return self.u.copy()
        if tel.sla_rate < TARGET_SLA - 0.02 or tel.p95_ms > SLA_LATENCY_MS:
            self.u[0] += 0.28
            self.u[1] += 0.25
            self.u[3] += 0.15
        elif tel.sla_rate > TARGET_SLA + 0.05 and tel.p95_ms < 110.0:
            self.u[0] -= 0.16
            self.u[1] -= 0.16
            self.u[3] -= 0.12
        if tel.edge_util > 0.82:
            self.u[2] -= 0.18
        elif tel.edge_util < 0.45:
            self.u[2] += 0.14
        self.u = np.clip(self.u, -1.0, 1.0)
        return self.u.copy()


class MultiLoopPID:
    """Tuned multi-loop PID controller for SLA, P95 latency, and edge utilization."""

    def reset(self) -> None:
        self.u = np.zeros(ACTION_DIM, dtype=np.float64)
        self.int_sla = 0.0
        self.prev_err = 0.0

    def act(self, tel: DESTelemetry | None) -> np.ndarray:
        if tel is None:
            return self.u.copy()
        # Regulate toward 0.92 SLA (slight margin above 0.90)
        err = 0.92 - tel.sla_rate
        self.int_sla = float(np.clip(self.int_sla + err, -1.5, 1.5))
        d_err = err - self.prev_err
        self.prev_err = err

        sig = 2.2 * err + 0.55 * self.int_sla + 0.65 * d_err
        p95_sig = max(0.0, (tel.p95_ms - 135.0) / 100.0)
        self.u[0] += 0.55 * sig + 0.35 * p95_sig - 0.04 * (self.u[0] + 0.3)
        self.u[1] += 0.65 * sig + 0.30 * p95_sig - 0.03 * (self.u[1] + 0.2)
        self.u[2] += 0.45 * (0.68 - tel.edge_util)
        self.u[3] += 0.45 * p95_sig - 0.12 * max(0.0, tel.sla_rate - 0.94)
        self.u = np.clip(self.u, -1.0, 1.0)
        return self.u.copy()


class FrameStackedPPOController:
    """4-frame history-stacked end-to-end PPO baseline (FS-PPO)."""

    def __init__(self, policy: GaussianMLPActorCritic, stack_len: int = 4) -> None:
        self.policy = policy
        self.stack_len = int(stack_len)
        self.dummy_rng = np.random.default_rng(0)
        self.reset()

    def reset(self) -> None:
        self.prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
        self.sla_ema = 0.0
        self.prev_err = 0.0
        self.prev_e_util = 0.5
        self.prev_c_util = 0.5
        self.hist = deque([np.zeros(STATE_DIM, dtype=np.float64) for _ in range(self.stack_len)], maxlen=self.stack_len)

    def act(self, tel: DESTelemetry | None) -> np.ndarray:
        if tel is not None:
            err = tel.sla_rate - TARGET_SLA
            self.sla_ema = 0.55 * err + 0.45 * self.sla_ema
            err_deriv = err - self.prev_err
            self.prev_err = err
            de_u = tel.edge_util - self.prev_e_util
            dc_u = tel.cloud_util - self.prev_c_util
            self.prev_e_util = tel.edge_util
            self.prev_c_util = tel.cloud_util
        else:
            err_deriv = de_u = dc_u = 0.0
        self.hist.append(build_state_vector(tel, self.prev_u, self.sla_ema, err_deriv, 0.0, de_u, dc_u))
        st = np.concatenate(list(self.hist), axis=0)
        act, _, _ = self.policy.sample_action(st, self.dummy_rng, deterministic=True)
        u_app = np.clip(act, -1.0, 1.0)
        self.prev_u = u_app.copy()
        return u_app
