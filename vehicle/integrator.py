# Fixed-step integrators. Nothing in here knows about the car - you hand it a
# function that returns state derivatives and it steps the state forward.

import numpy as np


def euler_step(f, t, x, dt):
    # Only here for the M1 comparison plot. Don't use it for anything real.
    return x + dt * f(t, x)


def rk4_step(f, t, x, dt):
    k1 = f(t, x)
    k2 = f(t + 0.5 * dt, x + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, x + 0.5 * dt * k2)
    k4 = f(t + dt, x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate(f, x0, t_end, dt, step=rk4_step):
    """Run from t=0 to t_end. Returns t (n,) and x (n, n_states)."""
    x0 = np.asarray(x0, dtype=float)
    n = int(round(t_end / dt)) + 1
    t = np.linspace(0.0, t_end, n)
    x = np.zeros((n, x0.size))
    x[0] = x0
    for i in range(n - 1):
        x[i + 1] = step(f, t[i], x[i], dt)
    return t, x
