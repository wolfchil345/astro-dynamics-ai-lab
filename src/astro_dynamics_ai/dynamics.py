"""Classical orbital-dynamics models."""

from collections.abc import Sequence

import numpy as np
from scipy.integrate import solve_ivp


def two_body_rhs(
    time: float,
    state: np.ndarray,
    mu: float = 1.0,
) -> np.ndarray:
    """Return the derivative of a planar two-body state.

    State order:
        [x, y, vx, vy]
    """
    del time

    x, y, vx, vy = state
    radius = np.hypot(x, y)

    if radius <= 0.0:
        raise ValueError("Orbital radius must be greater than zero.")

    acceleration_factor = -mu / radius**3

    return np.array(
        [
            vx,
            vy,
            acceleration_factor * x,
            acceleration_factor * y,
        ],
        dtype=float,
    )


def propagate(
    initial_state: Sequence[float],
    time_span: tuple[float, float],
    evaluation_times: np.ndarray | None = None,
    mu: float = 1.0,
):
    """Propagate a planar orbit with a numerical ODE solver."""
    state = np.asarray(initial_state, dtype=float)

    if state.shape != (4,):
        raise ValueError(
            "initial_state must contain [x, y, vx, vy]."
        )

    if mu <= 0.0:
        raise ValueError("mu must be greater than zero.")

    solution = solve_ivp(
        fun=two_body_rhs,
        t_span=time_span,
        y0=state,
        t_eval=evaluation_times,
        args=(mu,),
        method="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )

    if not solution.success:
        raise RuntimeError(
            f"Orbit propagation failed: {solution.message}"
        )

    return solution


def specific_energy(
    states: np.ndarray,
    mu: float = 1.0,
) -> np.ndarray:
    """Calculate specific orbital energy."""
    states = np.asarray(states, dtype=float)

    x = states[0]
    y = states[1]
    vx = states[2]
    vy = states[3]

    radius = np.hypot(x, y)
    speed_squared = vx**2 + vy**2

    return 0.5 * speed_squared - mu / radius


def angular_momentum_z(states: np.ndarray) -> np.ndarray:
    """Calculate z-direction specific angular momentum."""
    states = np.asarray(states, dtype=float)

    x = states[0]
    y = states[1]
    vx = states[2]
    vy = states[3]

    return x * vy - y * vx
