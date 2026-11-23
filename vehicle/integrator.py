"""Fixed-step numerical integrators.

The integrator knows nothing about cars, springs or physics. It only knows
how to take a state and a function that reports rates of change, and push
the state forward in time.
"""

import numpy as np


def euler_step(f, t, x, dt):
    """Advance the state by one step of forward Euler.

    Here only so you can see how much worse it is than RK4.
    """
    return x + dt * f(t, x)


def rk4_step(f, t, x, dt):
    """Advance the state by one step of classical Runge-Kutta 4.

    f  : function f(t, x) -> dx/dt, taking and returning numpy arrays
    t  : current time [s]
    x  : current state vector
    dt : timestep [s]
    """
    k1 = f(t, x)
    k2 = f(t + 0.5 * dt, x + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, x + 0.5 * dt * k2)
    k4 = f(t + dt, x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def simulate(f, x0, t_end, dt, step=rk4_step):
    """Run a fixed-step simulation from t = 0 to t = t_end.

    Returns
        t : array of shape (n,)          -- the time of each sample
        x : array of shape (n, n_states) -- the state at each time
    """
    x0 = np.asarray(x0, dtype=float)
    n = int(round(t_end / dt)) + 1
    t = np.linspace(0.0, t_end, n)
    x = np.zeros((n, x0.size))
    x[0] = x0
    for i in range(n - 1):
        x[i + 1] = step(f, t[i], x[i], dt)
    return t, x