"""Milestone 1 validation: does the integrator reproduce a known answer?

The system under test is a mass on a spring, which has an exact solution
we can compare against. If RK4 matches it, the integrator is trustworthy
and no later bug needs to be blamed on it.
"""

import numpy as np
import matplotlib.pyplot as plt

from vehicle.integrator import simulate, rk4_step, euler_step

# --- the system -----------------------------------------------------------
M = 1.0                      # mass [kg]
K = 4.0                      # spring stiffness [N/m]
OMEGA = np.sqrt(K / M)       # natural frequency [rad/s]

X0 = np.array([1.0, 0.0])    # start 1 m from rest position, not moving

T_END = 10.0                 # [s]
DT = 0.01                    # [s]


def spring_mass(t, x):
    """State is [position, velocity]; return [velocity, acceleration]."""
    position, velocity = x
    acceleration = -(K / M) * position
    return np.array([velocity, acceleration])


def analytic(t):
    """The exact answer for these initial conditions."""
    return X0[0] * np.cos(OMEGA * t)


if __name__ == "__main__":
    t, x_rk4 = simulate(spring_mass, X0, T_END, DT, step=rk4_step)
    _, x_euler = simulate(spring_mass, X0, T_END, DT, step=euler_step)
    x_exact = analytic(t)

    err_rk4 = np.max(np.abs(x_rk4[:, 0] - x_exact))
    err_euler = np.max(np.abs(x_euler[:, 0] - x_exact))

    print(f"max error, RK4   : {err_rk4:.3e} m   ({100 * err_rk4 / X0[0]:.6f} % of amplitude)")
    print(f"max error, Euler : {err_euler:.3e} m   ({100 * err_euler / X0[0]:.6f} % of amplitude)")

    assert err_rk4 < 1e-3 * X0[0], "RK4 did not meet the 0.1% accuracy gate"
    print("PASS -- integrator validated")

    fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    ax[0].plot(t, x_exact, "k-", lw=2, label="exact")
    ax[0].plot(t, x_rk4[:, 0], "C0--", lw=1.5, label="RK4")
    ax[0].plot(t, x_euler[:, 0], "C3:", lw=1.5, label="Euler")
    ax[0].set_ylabel("Position [m]")
    ax[0].set_title("Mass on a spring: RK4 lies on top of the exact answer, Euler grows")
    ax[0].legend()
    ax[0].grid(True)

    ax[1].semilogy(t, np.abs(x_rk4[:, 0] - x_exact) + 1e-18, "C0-", label="RK4")
    ax[1].semilogy(t, np.abs(x_euler[:, 0] - x_exact) + 1e-18, "C3-", label="Euler")
    ax[1].set_xlabel("Time [s]")
    ax[1].set_ylabel("Absolute error [m]")
    ax[1].legend()
    ax[1].grid(True, which="both")

    plt.tight_layout()
    plt.show()