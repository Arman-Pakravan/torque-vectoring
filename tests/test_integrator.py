# M1 validation. A mass on a spring has an exact solution, so if RK4 tracks it
# the integrator is trustworthy and nothing later can be blamed on it.

import numpy as np
import matplotlib.pyplot as plt

from vehicle.integrator import simulate, rk4_step, euler_step

M = 1.0                     # kg
K = 4.0                     # N/m
OMEGA = np.sqrt(K / M)

X0 = np.array([1.0, 0.0])   # 1 m from the rest position, not moving

T_END = 10.0
DT = 0.01


def spring_mass(t, x):
    pos, vel = x
    return np.array([vel, -(K / M) * pos])


def analytic(t):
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

    # +1e-18 keeps the log axis from choking on the zero error at t=0
    ax[1].semilogy(t, np.abs(x_rk4[:, 0] - x_exact) + 1e-18, "C0-", label="RK4")
    ax[1].semilogy(t, np.abs(x_euler[:, 0] - x_exact) + 1e-18, "C3-", label="Euler")
    ax[1].set_xlabel("Time [s]")
    ax[1].set_ylabel("Absolute error [m]")
    ax[1].legend()
    ax[1].grid(True, which="both")

    plt.tight_layout()
    plt.show()
