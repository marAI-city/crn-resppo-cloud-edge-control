"""Controllers & RL policies for closed-loop asymmetric combat balancing.

Includes:
- B1_Static: Fixed neutral opponent parameters
- B2_HeuristicDDA: Industry-standard threshold-based DDA
- B3_PID: Discrete PID feedback controller with anti-windup & slew-rate limiting
- B4_MPC: Online RLS-identified Linear-Quadratic Receding-Horizon MPC
- B5_PurePPO: Pure Proximal Policy Optimization (Gaussian MLP Actor-Critic in NumPy)
- Proposed_MPC_ResidualPPO: RLS-MPC nominal law + Bounded Residual PPO + Control-Barrier Slew Filter
- 3 Ablations: Ablation_NoSlewCBF, Ablation_WinRateOnly (and B5 = NoMPC, B4 = NoResidual)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from combat_balance.scenarios import WindowTelemetry

TARGET_WIN_RATE = 0.50
TARGET_EXPLOIT = 0.45  # Healthy balanced attack mix (3 attacks -> ~0.33-0.45 max share)
ACTION_DIM = 4
STATE_DIM = 12


def build_state_vector(
    tel: WindowTelemetry | None,
    prev_u: np.ndarray,
    err_ema: float,
    err_deriv: float,
    exploit_ema: float,
) -> np.ndarray:
    """Compact 12-D normalized state vector including observed guard-break pressure."""
    if tel is None:
        return np.zeros(STATE_DIM, dtype=np.float64)
    return np.array(
        [
            tel.win_rate - TARGET_WIN_RATE,
            err_ema,
            err_deriv,
            tel.tension - 0.65,
            tel.entropy - 0.70,
            tel.exploit_dominance - TARGET_EXPLOIT,
            exploit_ema - TARGET_EXPLOIT,
            tel.guard_break_rate - 0.25,
            prev_u[0],
            prev_u[1],
            prev_u[2],
            prev_u[3],
        ],
        dtype=np.float64,
    )


def compute_step_reward(
    tel: WindowTelemetry,
    u: np.ndarray,
    prev_u: np.ndarray,
    include_exploit_terms: bool = True,
    include_smoothness: bool = True,
) -> float:
    """Multi-objective closed-loop balancing reward."""
    win_err = abs(tel.win_rate - TARGET_WIN_RATE)
    r_win = -4.5 * (win_err ** 2) - 1.2 * win_err

    # Reward exciting close-finish tension
    r_tension = 0.45 * tel.tension

    # Penalize exploit dominance above healthy threshold 0.48
    exploit_excess = max(0.0, tel.exploit_dominance - 0.48)
    r_exploit = (-2.6 * exploit_excess - 3.0 * (exploit_excess ** 2) + 0.30 * tel.entropy) if include_exploit_terms else 0.0

    # Penalize excessive actuation jitter
    du = float(np.linalg.norm(u - prev_u))
    r_smooth = (-0.55 * (du ** 2) - 0.06 * float(np.dot(u, u))) if include_smoothness else 0.0

    return float(r_win + r_tension + r_exploit + r_smooth)


class BaseController:
    name: str = "base"

    def reset(self) -> None:
        self.prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
        self.err_ema = 0.0
        self.prev_err = 0.0
        self.exploit_ema = 0.45

    def _update_filters(self, tel: WindowTelemetry | None) -> tuple[float, float, float]:
        if tel is None:
            return 0.0, 0.0, 0.45
        err = tel.win_rate - TARGET_WIN_RATE
        self.err_ema = 0.55 * err + 0.45 * self.err_ema
        err_deriv = err - self.prev_err
        self.prev_err = err
        self.exploit_ema = 0.60 * tel.exploit_dominance + 0.40 * self.exploit_ema
        return err, err_deriv, self.exploit_ema

    def act(self, tel: WindowTelemetry | None, rng: np.random.Generator | None = None) -> np.ndarray:
        raise NotImplementedError


class StaticController(BaseController):
    name = "B1_Static"

    def act(self, tel: WindowTelemetry | None, rng: np.random.Generator | None = None) -> np.ndarray:
        self._update_filters(tel)
        self.prev_u = np.zeros(ACTION_DIM, dtype=np.float64)
        return self.prev_u.copy()


class HeuristicDDAController(BaseController):
    """Industry-standard threshold-based Dynamic Difficulty Adjustment."""

    name = "B2_HeuristicDDA"

    def __init__(self, step_size: float = 0.16, deadband: float = 0.06) -> None:
        self.step_size = step_size
        self.deadband = deadband
        self.reset()

    def act(self, tel: WindowTelemetry | None, rng: np.random.Generator | None = None) -> np.ndarray:
        if tel is None:
            return self.prev_u.copy()
        err, _, _ = self._update_filters(tel)
        u = self.prev_u.copy()
        if err > self.deadband:
            u[:3] += self.step_size
        elif err < -self.deadband:
            u[:3] -= self.step_size
        if tel.exploit_dominance > 0.62:
            u[3] += self.step_size * 1.4
        elif tel.exploit_dominance < 0.45:
            u[3] -= self.step_size * 0.6
        self.prev_u = np.clip(u, -1.0, 1.0)
        return self.prev_u.copy()


class PIDController(BaseController):
    """Discrete PID feedback controller with anti-windup & slew-rate limiting."""

    name = "B3_PID"

    def __init__(
        self,
        kp: float = 1.65,
        ki: float = 0.48,
        kd: float = 0.35,
        slew_limit: float = 0.28,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.slew_limit = slew_limit
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.integral = 0.0
        self.exploit_integral = 0.0

    def act(self, tel: WindowTelemetry | None, rng: np.random.Generator | None = None) -> np.ndarray:
        if tel is None:
            return self.prev_u.copy()
        err, err_deriv, exp_ema = self._update_filters(tel)

        # Anti-windup clamped integrator
        self.integral = float(np.clip(self.integral + err, -2.0, 2.0))
        u_scalar = self.kp * err + self.ki * self.integral + self.kd * err_deriv

        # Distribute control effort across reaction, offense, defense
        exp_err = exp_ema - TARGET_EXPLOIT
        self.exploit_integral = float(np.clip(self.exploit_integral + exp_err, -1.5, 1.5))
        u_anti = 2.4 * exp_err + 0.65 * self.exploit_integral

        u_raw = np.array(
            [1.05 * u_scalar, 0.90 * u_scalar, 0.85 * u_scalar, u_anti],
            dtype=np.float64,
        )
        du = np.clip(u_raw - self.prev_u, -self.slew_limit, self.slew_limit)
        self.prev_u = np.clip(self.prev_u + du, -1.0, 1.0)
        return self.prev_u.copy()


class RLSMPCController(BaseController):
    """Receding-Horizon Model Predictive Control (MPC) with Online RLS System Identification.

    Identifies local affine combat dynamics:
        y_{k+1} = a * y_k + B * u_k + d_k
    where y_k = [win_rate - 0.5, exploit_dominance - 0.45]^T,
    using exponential forgetting Recursive Least Squares (RLS), then solves a
    horizon-H constrained quadratic optimal control problem at each step.
    """

    name = "B4_MPC"

    def __init__(
        self,
        horizon: int = 5,
        slew_limit: float = 0.25,
        forgetting: float = 0.90,
        q_win: float = 12.0,
        q_exp: float = 4.5,
        r_du: float = 1.6,
        r_u: float = 0.12,
    ) -> None:
        self.horizon = horizon
        self.slew_limit = slew_limit
        self.forgetting = forgetting
        self.Q = np.diag([q_win, q_exp])
        self.r_du = r_du
        self.r_u = r_u
        self.reset()

    def reset(self) -> None:
        super().reset()
        # Nominal physically-grounded input sensitivity matrix B (2 outputs x 4 inputs)
        # Higher u_reaction/u_offense/u_defense decreases player win_rate (negative gain)
        # Higher u_anti_exploit decreases player exploit_dominance and slightly lowers win_rate
        self.B_nom = np.array(
            [
                [-0.24, -0.22, -0.14, -0.06],
                [-0.03, -0.02, -0.08, -0.28],
            ],
            dtype=np.float64,
        )
        # RLS parameters per output channel: phi = [u0, u1, u2, u3, 1.0] -> y_{k+1}
        self.theta = np.zeros((2, ACTION_DIM + 1), dtype=np.float64)
        self.theta[:, :ACTION_DIM] = self.B_nom
        self.P = [np.eye(ACTION_DIM + 1, dtype=np.float64) * 0.45 for _ in range(2)]
        self.disturbance = np.zeros(2, dtype=np.float64)
        self.has_obs = False

    def _update_rls(self, y_obs: np.ndarray, u_applied: np.ndarray) -> None:
        phi = np.concatenate([u_applied, [1.0]])
        for i in range(2):
            P_i = self.P[i]
            y_hat = float(np.dot(self.theta[i], phi))
            innov = float(y_obs[i] - y_hat)
            denom = self.forgetting + float(phi @ P_i @ phi)
            k_gain = (P_i @ phi) / max(1e-6, denom)
            self.theta[i] = self.theta[i] + k_gain * innov
            # Keep control gains physically sign-consistent via gentle regularization to nominal
            self.theta[i, :ACTION_DIM] = 0.85 * self.theta[i, :ACTION_DIM] + 0.15 * self.B_nom[i]
            self.theta[i, :ACTION_DIM] = np.clip(self.theta[i, :ACTION_DIM], -0.55, -0.005)
            self.P[i] = (P_i - np.outer(k_gain, phi @ P_i)) / self.forgetting
            # Clip covariance trace to prevent numerical blow-up
            trace = float(np.trace(self.P[i]))
            if trace > 25.0:
                self.P[i] *= 25.0 / trace

        # Direct disturbance estimator (offset-free MPC tracking!)
        B_hat = self.theta[:, :ACTION_DIM]
        c_hat = self.theta[:, ACTION_DIM]
        pred = B_hat @ u_applied + c_hat
        self.disturbance = 0.65 * (y_obs - pred) + 0.35 * self.disturbance

    def compute_mpc_action(self, tel: WindowTelemetry | None) -> np.ndarray:
        if tel is None:
            return self.prev_u.copy()

        y_obs = np.array(
            [tel.win_rate - TARGET_WIN_RATE, max(-0.08, tel.exploit_dominance - TARGET_EXPLOIT)],
            dtype=np.float64,
        )
        if self.has_obs:
            self._update_rls(y_obs, self.prev_u)
        else:
            # First-step disturbance bootstrap
            self.disturbance = y_obs - self.B_nom @ self.prev_u
            self.has_obs = True

        B = self.theta[:, :ACTION_DIM]
        d = self.theta[:, ACTION_DIM] + self.disturbance

        # Solve receding-horizon constrained QP via Lipschitz-normalized PGD (H steps)
        # Decision variables: U = [u_0, u_1, ..., u_{H-1}] in R^{H x 4}
        H = self.horizon
        U = np.tile(self.prev_u, (H, 1))
        w_vec = 0.90 ** np.arange(H, dtype=np.float64)
        # Tight spectral upper bound on Hessian max eigenvalue L:
        # H_QP = diag(2 w_j B^T Q B + 2 r_u I) + 2 r_du (T_H \otimes I), lambda_max(T_H) < 4
        btqb = B.T @ self.Q @ B
        l_btqb = float(np.max(np.linalg.eigvalsh(btqb)))
        L_lip = 2.0 * (l_btqb + self.r_u + 4.0 * self.r_du)
        lr = 1.0 / max(1e-6, L_lip)

        for _ in range(50):
            Y = U @ B.T + d[None, :]  # (H, out_dim)
            grad = 2.0 * ((w_vec[:, None] * (Y @ self.Q)) @ B) + 2.0 * self.r_u * U
            # Smoothness gradient from sum_{j=0}^{H-1} r_du ||u_j - u_{j-1}||^2
            U_prev = np.vstack([self.prev_u[None, :], U[:-1]])
            grad += 2.0 * self.r_du * (U - U_prev)
            if H > 1:
                grad[:-1] -= 2.0 * self.r_du * (U[1:] - U[:-1])
            U -= lr * grad
            # Project onto box [-1, 1] and slew-rate constraints sequentially
            prev_j = self.prev_u
            for j in range(H):
                du = np.clip(U[j] - prev_j, -self.slew_limit, self.slew_limit)
                U[j] = np.clip(prev_j + du, -1.0, 1.0)
                prev_j = U[j]

        return U[0].copy()

    def act(self, tel: WindowTelemetry | None, rng: np.random.Generator | None = None) -> np.ndarray:
        self._update_filters(tel)
        u_mpc = self.compute_mpc_action(tel)
        self.prev_u = u_mpc
        return self.prev_u.copy()


class MultiObjectiveRLSMPCController(BaseController):
    """4-Output Multi-Objective RLS-MPC (Fairness Baseline for Reviewer 2).

    Identifies local affine 4-output combat dynamics:
        y_{k+1} = B_k * u_k + c_k + d_k
    where y_k = [win_rate - 0.50, max(-0.08, exploit - 0.45),
                 tension - target_tension, entropy - target_entropy]^T in R^4.
    Solves the receding-horizon constrained QP with exact Lipschitz step size 1/L.
    """

    name = "B4_MPC_MultiObj"

    def __init__(
        self,
        horizon: int = 5,
        slew_limit: float = 0.25,
        forgetting: float = 0.90,
        q_win: float = 12.0,
        q_exp: float = 4.5,
        q_tension: float = 3.0,
        q_entropy: float = 2.0,
        target_tension: float = 0.72,
        target_entropy: float = 0.86,
        r_du: float = 1.6,
        r_u: float = 0.12,
    ) -> None:
        self.horizon = horizon
        self.slew_limit = slew_limit
        self.forgetting = forgetting
        self.Q = np.diag([q_win, q_exp, q_tension, q_entropy])
        self.target_tension = target_tension
        self.target_entropy = target_entropy
        self.r_du = r_du
        self.r_u = r_u
        self.reset()

    def reset(self) -> None:
        super().reset()
        # Channels 0-1: physically monotonic win_rate & exploit gains
        # Channels 2-3: non-monotonic tension & entropy gains initialized gently near zero
        self.B_nom = np.array(
            [
                [-0.24, -0.22, -0.14, -0.06],
                [-0.03, -0.02, -0.08, -0.28],
                [0.02, -0.02, 0.03, 0.02],
                [0.01, -0.01, 0.02, 0.03],
            ],
            dtype=np.float64,
        )
        self.theta = np.zeros((4, ACTION_DIM + 1), dtype=np.float64)
        self.theta[:, :ACTION_DIM] = self.B_nom
        self.P = [np.eye(ACTION_DIM + 1, dtype=np.float64) * 0.45 for _ in range(4)]
        self.disturbance = np.zeros(4, dtype=np.float64)
        self.has_obs = False

    def _update_rls(self, y_obs: np.ndarray, u_applied: np.ndarray) -> None:
        phi = np.concatenate([u_applied, [1.0]])
        for i in range(4):
            P_i = self.P[i]
            y_hat = float(np.dot(self.theta[i], phi))
            innov = float(y_obs[i] - y_hat)
            denom = self.forgetting + float(phi @ P_i @ phi)
            k_gain = (P_i @ phi) / max(1e-6, denom)
            self.theta[i] = self.theta[i] + k_gain * innov
            if i < 2:
                # Sign-consistent regularization for monotonic win-rate / exploit channels
                self.theta[i, :ACTION_DIM] = 0.85 * self.theta[i, :ACTION_DIM] + 0.15 * self.B_nom[i]
                self.theta[i, :ACTION_DIM] = np.clip(self.theta[i, :ACTION_DIM], -0.55, -0.005)
            else:
                # Sign-free mild regularization for non-monotonic tension / entropy channels
                self.theta[i, :ACTION_DIM] = 0.90 * self.theta[i, :ACTION_DIM] + 0.10 * self.B_nom[i]
                self.theta[i, :ACTION_DIM] = np.clip(self.theta[i, :ACTION_DIM], -0.40, 0.40)
            self.P[i] = (P_i - np.outer(k_gain, phi @ P_i)) / self.forgetting
            trace = float(np.trace(self.P[i]))
            if trace > 25.0:
                self.P[i] *= 25.0 / trace

        B_hat = self.theta[:, :ACTION_DIM]
        c_hat = self.theta[:, ACTION_DIM]
        pred = B_hat @ u_applied + c_hat
        self.disturbance = 0.65 * (y_obs - pred) + 0.35 * self.disturbance

    def compute_mpc_action(self, tel: WindowTelemetry | None) -> np.ndarray:
        if tel is None:
            return self.prev_u.copy()

        y_obs = np.array(
            [
                tel.win_rate - TARGET_WIN_RATE,
                max(-0.08, tel.exploit_dominance - TARGET_EXPLOIT),
                tel.tension - self.target_tension,
                tel.entropy - self.target_entropy,
            ],
            dtype=np.float64,
        )
        if self.has_obs:
            self._update_rls(y_obs, self.prev_u)
        else:
            self.disturbance = y_obs - self.B_nom @ self.prev_u
            self.has_obs = True

        B = self.theta[:, :ACTION_DIM]
        d = self.theta[:, ACTION_DIM] + self.disturbance

        H = self.horizon
        U = np.tile(self.prev_u, (H, 1))
        w_vec = 0.90 ** np.arange(H, dtype=np.float64)
        btqb = B.T @ self.Q @ B
        l_btqb = float(np.max(np.linalg.eigvalsh(btqb)))
        L_lip = 2.0 * (l_btqb + self.r_u + 4.0 * self.r_du)
        lr = 1.0 / max(1e-6, L_lip)

        for _ in range(50):
            Y = U @ B.T + d[None, :]
            grad = 2.0 * ((w_vec[:, None] * (Y @ self.Q)) @ B) + 2.0 * self.r_u * U
            U_prev = np.vstack([self.prev_u[None, :], U[:-1]])
            grad += 2.0 * self.r_du * (U - U_prev)
            if H > 1:
                grad[:-1] -= 2.0 * self.r_du * (U[1:] - U[:-1])
            U -= lr * grad
            prev_j = self.prev_u
            for j in range(H):
                du = np.clip(U[j] - prev_j, -self.slew_limit, self.slew_limit)
                U[j] = np.clip(prev_j + du, -1.0, 1.0)
                prev_j = U[j]

        return U[0].copy()

    def act(self, tel: WindowTelemetry | None, rng: np.random.Generator | None = None) -> np.ndarray:
        self._update_filters(tel)
        u_mpc = self.compute_mpc_action(tel)
        self.prev_u = u_mpc
        return self.prev_u.copy()


# ---------------------------------------------------------------------------
# Pure NumPy Neural PPO Actor-Critic (100% CPU, Zero CUDA / Zero External DL Deps)
# ---------------------------------------------------------------------------

class GaussianMLPActorCritic:
    """Two-layer tanh MLP Gaussian Actor + Value Critic with Adam optimizer in pure NumPy."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 32, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        s1 = np.sqrt(2.0 / (state_dim + hidden))
        s2 = np.sqrt(2.0 / (hidden + hidden))
        s3 = 0.05

        self.params: dict[str, np.ndarray] = {
            # Actor
            "a_W1": rng.normal(0.0, s1, (state_dim, hidden)),
            "a_b1": np.zeros(hidden),
            "a_W2": rng.normal(0.0, s2, (hidden, hidden)),
            "a_b2": np.zeros(hidden),
            "a_W3": rng.normal(0.0, s3, (hidden, action_dim)),
            "a_b3": np.zeros(action_dim),
            "log_std": np.full(action_dim, -0.95),
            # Critic
            "c_W1": rng.normal(0.0, s1, (state_dim, hidden)),
            "c_b1": np.zeros(hidden),
            "c_W2": rng.normal(0.0, s2, (hidden, hidden)),
            "c_b2": np.zeros(hidden),
            "c_W3": rng.normal(0.0, s3, (hidden, 1)),
            "c_b3": np.zeros(1),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    def clone_weights(self) -> dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def load_weights(self, weights: dict[str, np.ndarray]) -> None:
        self.params = {k: v.copy() for k, v in weights.items()}

    def forward_actor(self, S: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        z1 = S @ self.params["a_W1"] + self.params["a_b1"]
        h1 = np.tanh(z1)
        z2 = h1 @ self.params["a_W2"] + self.params["a_b2"]
        h2 = np.tanh(z2)
        mu = np.tanh(h2 @ self.params["a_W3"] + self.params["a_b3"])
        return mu, {"S": S, "h1": h1, "h2": h2, "mu": mu}

    def forward_critic(self, S: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        z1 = S @ self.params["c_W1"] + self.params["c_b1"]
        h1 = np.tanh(z1)
        z2 = h1 @ self.params["c_W2"] + self.params["c_b2"]
        h2 = np.tanh(z2)
        val = (h2 @ self.params["c_W3"] + self.params["c_b3"]).squeeze(-1)
        return val, {"S": S, "h1": h1, "h2": h2}

    def sample_action(self, state: np.ndarray, rng: np.random.Generator, deterministic: bool = False) -> tuple[np.ndarray, float, float]:
        S = state[None, :]
        mu, _ = self.forward_actor(S)
        val, _ = self.forward_critic(S)
        mu0 = mu[0]
        std = np.exp(np.clip(self.params["log_std"], -2.2, -0.15))
        if deterministic:
            act = np.clip(mu0, -1.0, 1.0)
        else:
            act = np.clip(mu0 + rng.normal(0.0, 1.0, size=mu0.shape) * std, -1.0, 1.0)
        logp = float(-0.5 * np.sum(((act - mu0) / std) ** 2 + 2.0 * np.log(std) + np.log(2.0 * np.pi)))
        return act, logp, float(val[0])

    def ppo_update(
        self,
        S: np.ndarray,
        A: np.ndarray,
        old_logp: np.ndarray,
        returns: np.ndarray,
        adv: np.ndarray,
        clip_eps: float = 0.20,
        lr: float = 2.5e-3,
        epochs: int = 6,
        ent_coef: float = 0.005,
    ) -> dict[str, float]:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = S.shape[0]
        last_loss = 0.0

        for _ in range(epochs):
            mu, ac = self.forward_actor(S)
            val, cc = self.forward_critic(S)
            log_std = np.clip(self.params["log_std"], -2.2, -0.15)
            std = np.exp(log_std)
            var = std ** 2

            logp = -0.5 * np.sum(((A - mu) / std) ** 2 + 2.0 * log_std + np.log(2.0 * np.pi), axis=-1)
            ratio = np.exp(np.clip(logp - old_logp, -8.0, 8.0))
            surr1 = ratio * adv
            surr2 = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv

            # Subgradient of -min(surr1, surr2) w.r.t. logp
            active_mask = (surr1 <= surr2).astype(np.float64)
            # When clipped and active_mask==0, gradient w.r.t. logp is 0
            d_loss_d_logp = -(active_mask * ratio * adv) / n  # (N,)

            # d_logp / d_mu = (A - mu) / var
            d_loss_d_mu = d_loss_d_logp[:, None] * ((A - mu) / var)
            # Backprop through mu = tanh(pre_mu)
            d_pre_mu = d_loss_d_mu * (1.0 - mu ** 2)

            # Actor gradients
            grads: dict[str, np.ndarray] = {}
            grads["a_W3"] = ac["h2"].T @ d_pre_mu
            grads["a_b3"] = d_pre_mu.sum(axis=0)
            dh2 = (d_pre_mu @ self.params["a_W3"].T) * (1.0 - ac["h2"] ** 2)
            grads["a_W2"] = ac["h1"].T @ dh2
            grads["a_b2"] = dh2.sum(axis=0)
            dh1 = (dh2 @ self.params["a_W2"].T) * (1.0 - ac["h1"] ** 2)
            grads["a_W1"] = ac["S"].T @ dh1
            grads["a_b1"] = dh1.sum(axis=0)

            # d_logp / d_log_std = ((A - mu)^2 / var - 1), plus entropy bonus -ent_coef * 1
            d_logp_d_ls = ((A - mu) ** 2) / var - 1.0
            grads["log_std"] = (d_loss_d_logp[:, None] * d_logp_d_ls).sum(axis=0) - ent_coef

            # Critic MSE loss: 0.5 * mean((val - returns)^2)
            dv = ((val - returns) / n)[:, None]
            grads["c_W3"] = cc["h2"].T @ dv
            grads["c_b3"] = dv.sum(axis=0)
            cdh2 = (dv @ self.params["c_W3"].T) * (1.0 - cc["h2"] ** 2)
            grads["c_W2"] = cc["h1"].T @ cdh2
            grads["c_b2"] = cdh2.sum(axis=0)
            cdh1 = (cdh2 @ self.params["c_W2"].T) * (1.0 - cc["h1"] ** 2)
            grads["c_W1"] = cc["S"].T @ cdh1
            grads["c_b1"] = cdh1.sum(axis=0)

            # Global gradient norm clip & Adam step
            total_norm = np.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
            scale = min(1.0, 1.5 / (total_norm + 1e-8))
            self._t += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            for k, g in grads.items():
                g_c = g * scale
                self._m[k] = b1 * self._m[k] + (1.0 - b1) * g_c
                self._v[k] = b2 * self._v[k] + (1.0 - b2) * (g_c ** 2)
                m_hat = self._m[k] / (1.0 - b1 ** self._t)
                v_hat = self._v[k] / (1.0 - b2 ** self._t)
                self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

            self.params["log_std"] = np.clip(self.params["log_std"], -2.2, -0.35)
            last_loss = float(-np.mean(np.minimum(surr1, surr2)) + 0.5 * np.mean((val - returns) ** 2))

        return {"loss": last_loss, "std_mean": float(np.mean(np.exp(self.params["log_std"])))}


class PurePPOController(BaseController):
    """B5: Pure RL controller outputting u_k directly without MPC prior."""

    name = "B5_PurePPO"

    def __init__(self, policy: GaussianMLPActorCritic, deterministic: bool = True) -> None:
        self.policy = policy
        self.deterministic = deterministic
        self.reset()

    def act(self, tel: WindowTelemetry | None, rng: np.random.Generator | None = None) -> np.ndarray:
        _, err_deriv, exp_ema = self._update_filters(tel)
        state = build_state_vector(tel, self.prev_u, self.err_ema, err_deriv, exp_ema)
        rng_use = rng if rng is not None else np.random.default_rng(0)
        act, _, _ = self.policy.sample_action(state, rng_use, deterministic=self.deterministic)
        self.prev_u = np.clip(act, -1.0, 1.0)
        return self.prev_u.copy()


class FrameStackedPPOController(BaseController):
    """B5_PurePPO_FrameStack: History-stacked Pure PPO (K_hist consecutive 12-D states) for POMDP memory fairness."""

    name = "B5_PurePPO_FrameStack"

    def __init__(
        self,
        policy: GaussianMLPActorCritic,
        stack_len: int = 4,
        deterministic: bool = True,
    ) -> None:
        self.policy = policy
        self.stack_len = stack_len
        self.deterministic = deterministic
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.history = [np.zeros(STATE_DIM, dtype=np.float64) for _ in range(self.stack_len)]

    def act(self, tel: WindowTelemetry | None, rng: np.random.Generator | None = None) -> np.ndarray:
        _, err_deriv, exp_ema = self._update_filters(tel)
        state = build_state_vector(tel, self.prev_u, self.err_ema, err_deriv, exp_ema)
        self.history.pop(0)
        self.history.append(state)
        stacked = np.concatenate(self.history, axis=0)
        rng_use = rng if rng is not None else np.random.default_rng(0)
        act, _, _ = self.policy.sample_action(stacked, rng_use, deterministic=self.deterministic)
        self.prev_u = np.clip(act, -1.0, 1.0)
        return self.prev_u.copy()


class ControlGuidedResidualPPOController(BaseController):
    """Proposed: RLS-MPC nominal law + Error-Gated Bounded Residual PPO + Slew-Rate Input Filter."""

    name = "Proposed_MPC_ResidualPPO"

    def __init__(
        self,
        policy: GaussianMLPActorCritic,
        residual_scale: float = 0.28,
        slew_limit: float = 0.25,
        r_du: float = 2.4,
        use_slew_barrier: bool = True,
        use_guard_break_rule: bool = False,
        error_gate_kappa: float = 22.0,
        deterministic: bool = True,
        custom_name: str | None = None,
    ) -> None:
        self.mpc = RLSMPCController(horizon=5, slew_limit=slew_limit, r_du=r_du)
        self.policy = policy
        self.residual_scale = residual_scale
        self.slew_limit = slew_limit
        self.use_slew_barrier = use_slew_barrier
        self.use_guard_break_rule = use_guard_break_rule
        self.error_gate_kappa = error_gate_kappa
        self.deterministic = deterministic
        if custom_name is not None:
            self.name = custom_name
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.mpc.reset()

    def act(self, tel: WindowTelemetry | None, rng: np.random.Generator | None = None) -> np.ndarray:
        if tel is None:
            return self.prev_u.copy()
        _, err_deriv, exp_ema = self._update_filters(tel)

        # 1. Nominal MPC action using RLS-identified local combat plant
        self.mpc.prev_u = self.prev_u.copy()
        u_mpc = self.mpc.compute_mpc_action(tel)

        # 2. Error-Gated Bounded Residual RL correction:
        #    beta(e_k) = beta_0 * exp(-kappa * err_ema^2)
        #    Yields fast offset-free MPC recovery on large regime shocks while
        #    preserving full RL optimization of Tension/Jitter/Exploit near equilibrium.
        state = build_state_vector(tel, self.prev_u, self.err_ema, err_deriv, exp_ema)
        rng_use = rng if rng is not None else np.random.default_rng(0)
        res_raw, _, _ = self.policy.sample_action(state, rng_use, deterministic=self.deterministic)
        eff_beta = self.residual_scale * float(np.exp(-self.error_gate_kappa * (self.err_ema ** 2)))
        u_combined = u_mpc + eff_beta * res_raw

        # Guard-break aware nonlinear damping against grapplers (Zangief/King)
        if self.use_guard_break_rule and tel.guard_break_rate > 0.35 and u_combined[2] > 0.2:
            shift = min(0.25, 0.45 * (tel.guard_break_rate - 0.35))
            u_combined[2] -= shift
            u_combined[0] += 0.6 * shift

        # 3. Slew-Rate & Box-Constrained Input Filter (guarantees bounded parameter jitter)
        if self.use_slew_barrier:
            du = np.clip(u_combined - self.prev_u, -self.slew_limit, self.slew_limit)
            self.prev_u = np.clip(self.prev_u + du, -1.0, 1.0)
        else:
            self.prev_u = np.clip(u_combined, -1.0, 1.0)

        return self.prev_u.copy()
