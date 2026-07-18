"""Simulate a circular orbit and check conservation laws."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from astro_dynamics_ai.dynamics import (
    angular_momentum_z,
    propagate,
    specific_energy,
)


def main() -> None:
    """Run one circular two-body orbit."""
    mu = 1.0
    orbital_period = 2.0 * np.pi

    initial_state = np.array(
        [
            1.0,  # x
            0.0,  # y
            0.0,  # vx
            1.0,  # vy
        ],
        dtype=float,
    )

    evaluation_times = np.linspace(
        0.0,
        orbital_period,
        1_000,
    )

    solution = propagate(
        initial_state=initial_state,
        time_span=(0.0, orbital_period),
        evaluation_times=evaluation_times,
        mu=mu,
    )

    states = solution.y

    energies = specific_energy(states, mu=mu)
    momenta = angular_momentum_z(states)

    final_state_error = np.linalg.norm(
        states[:, -1] - initial_state
    )

    energy_drift = np.max(
        np.abs(energies - energies[0])
    )

    momentum_drift = np.max(
        np.abs(momenta - momenta[0])
    )

    print("Simulation complete")
    print(f"Final-state error:      {final_state_error:.3e}")
    print(f"Maximum energy drift:   {energy_drift:.3e}")
    print(f"Maximum momentum drift: {momentum_drift:.3e}")

    project_root = Path(__file__).resolve().parents[1]
    figures_directory = project_root / "figures"
    figures_directory.mkdir(exist_ok=True)

    figure, axis = plt.subplots(figsize=(7, 7))

    axis.plot(
        states[0],
        states[1],
        label="Spacecraft orbit",
    )

    axis.scatter(
        [0.0],
        [0.0],
        marker="*",
        s=200,
        label="Central body",
    )

    axis.scatter(
        [initial_state[0]],
        [initial_state[1]],
        s=60,
        label="Initial position",
    )

    axis.set_title("Planar Two-Body Circular Orbit")
    axis.set_xlabel("x position")
    axis.set_ylabel("y position")
    axis.set_aspect("equal")
    axis.grid(True)
    axis.legend()

    output_path = figures_directory / "two_body_orbit.png"

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)

    print(f"Figure saved to: {output_path}")


if __name__ == "__main__":
    main()
