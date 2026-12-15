"""
Mechanistic model for a non-isothermal CSTR (exothermic reaction A -> B).
Parameters follow the standard Seborg et al. CSTR benchmark.
"""

from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class CSTRParams:
    V: float = 100.0          # reactor volume [L]
    rho: float = 1000.0       # density [g/L]
    Cp: float = 0.239         # specific heat capacity [J/(g*K)]
    dH_r: float = -50000.0    # heat of reaction [J/mol]
    E_over_R: float = 8750.0  # Ea / R [K]
    k0: float = 7.2e10        # pre-exponential factor [1/min]
    UA: float = 50000.0       # overall heat transfer coeff * area [J/(min*K)]


class CSTRModel:
    def __init__(self, params=None):
        self.params = params or CSTRParams()

    def rate_constant(self, T):
        T_clamped = float(np.clip(T, 150.0, 1200.0))
        return float(self.params.k0 * np.exp(-self.params.E_over_R / T_clamped))

    def ode_rhs(self, t, state, u):
        """Mass and energy balance derivatives [dCA/dt, dT/dt]."""
        CA = max(float(state[0]), 0.0)
        T = float(np.clip(state[1], 150.0, 1200.0))
        F, CA0, T0, Tc = u

        p = self.params
        k = self.rate_constant(T)
        dilution = F / p.V

        dCA_dt = dilution * (CA0 - CA) - k * CA
        dT_dt = (
            dilution * (T0 - T)
            + (-p.dH_r / (p.rho * p.Cp)) * k * CA
            - (p.UA / (p.rho * p.Cp * p.V)) * (T - Tc)
        )
        return [dCA_dt, dT_dt]

    def step(self, state, u, dt=0.05):
        y0 = np.array([max(float(state[0]), 0.0), float(state[1])], dtype=np.float64)
        sol = solve_ivp(
            lambda t, y: self.ode_rhs(t, y, u),
            (0.0, dt),
            y0,
            method="BDF",
            rtol=1e-7,
            atol=1e-9,
        )
        y_next = sol.y[:, -1]
        y_next[0] = max(y_next[0], 0.0)
        return y_next

    def simulate(self, initial_state, u_schedule, dt=0.05):
        """Integrate over an input array u_schedule of shape (steps, 4)."""
        n_steps = len(u_schedule)
        states = np.zeros((n_steps + 1, 2), dtype=np.float64)
        states[0] = [max(float(initial_state[0]), 0.0), float(initial_state[1])]

        # Batch consecutive constant-input steps into one solve_ivp call
        i = 0
        while i < n_steps:
            u_curr = u_schedule[i]
            j = i + 1
            while j < n_steps and np.allclose(u_schedule[j], u_curr, atol=1e-12):
                j += 1

            t_eval = np.arange(1, j - i + 1, dtype=np.float64) * dt
            sol = solve_ivp(
                lambda t, y, u_val=u_curr: self.ode_rhs(t, y, u_val),
                (0.0, (j - i) * dt),
                states[i],
                t_eval=t_eval,
                method="BDF",
                rtol=1e-7,
                atol=1e-9,
            )
            seg = sol.y.T
            seg[:, 0] = np.maximum(seg[:, 0], 0.0)
            states[i + 1 : j + 1] = seg
            i = j

        return states


def generate_trajectories(num_episodes=240, num_steps=200, dt=0.05, seed=42):
    """Sample diverse CSTR trajectories using step, ramp, and sinusoidal inputs."""
    rng = np.random.default_rng(seed)
    cstr = CSTRModel()
    # [F, CA0, T0, Tc] operating bounds
    bounds = [(60.0, 140.0), (0.6, 1.4), (325.0, 375.0), (280.0, 315.0)]

    states = np.zeros((num_episodes, num_steps + 1, 2), dtype=np.float32)
    inputs = np.zeros((num_episodes, num_steps, 4), dtype=np.float32)
    t_grid = np.arange(num_steps, dtype=np.float64) * dt

    for ep in range(num_episodes):
        u = np.zeros((num_steps, 4), dtype=np.float64)
        mode = ep % 3
        for col, (lo, hi) in enumerate(bounds):
            if mode == 0:
                idx = 0
                while idx < num_steps:
                    seg = int(rng.integers(20, 65))
                    u[idx : min(idx + seg, num_steps), col] = rng.uniform(lo, hi)
                    idx += seg
            elif mode == 1:
                u[:, col] = np.linspace(rng.uniform(lo, hi), rng.uniform(lo, hi), num_steps)
            else:
                mid = 0.5 * (lo + hi)
                amp = rng.uniform(0.1, 0.35) * (hi - lo)
                freq = rng.uniform(0.2, 0.8)
                u[:, col] = np.clip(mid + amp * np.sin(freq * t_grid + rng.uniform(0, 2 * np.pi)), lo, hi)

        if ep % 4 == 0:
            y0 = [rng.uniform(0.45, 0.55), rng.uniform(345.0, 355.0)]
        else:
            y0 = [rng.uniform(0.05, 0.95), rng.uniform(305.0, 405.0)]

        states[ep] = cstr.simulate(np.array(y0), u, dt=dt).astype(np.float32)
        inputs[ep] = u.astype(np.float32)

    return states, inputs
