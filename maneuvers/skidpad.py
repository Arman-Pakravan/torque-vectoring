# Constant-radius skidpad, the standard steady-state handling test.
#
# Drive a fixed circle, work up through the speeds, and record how much steer
# angle each one needs. For a car with linear tyres that relationship is
#
#     delta = L/R + K_us * ay/g
#
# so the intercept is the Ackermann angle and the slope is the understeer
# gradient. Both have hand-calculable answers, which is what makes this the
# validation gate for the whole plant.
#
# Each speed gets its own run rather than one slow speed ramp. Near the limit
# the car takes about five seconds to settle (M8), and a ramp fast enough to
# be convenient would read transients instead of steady states.

import numpy as np

from maneuvers.driver import speed_hold, steer_for_radius
from vehicle import params as p
from vehicle.integrator import simulate
from vehicle.model import derivatives, initial_state

DT = 0.001


def steady_point(u_target, radius, t_end=15.0, dt=DT, settle=1.0):
    """Hold a speed on a circle until nothing is moving. Returns a dict."""
    # The PI's integral rides along as an eleventh state so the whole thing
    # goes through one integrator rather than being stepped by hand.
    z0 = np.concatenate((initial_state(u_target), [0.0]))

    def f(t, z):
        x = z[:10]
        delta, err = steer_for_radius(x, radius, z[10])
        dx = derivatives(t, x, delta, speed_hold(x, u_target))
        return np.concatenate((dx, [err]))

    t, z = simulate(f, z0, t_end, dt)

    n = int(settle / dt)
    tail = z[-n:]
    u = tail[:, 0].mean()
    r = tail[:, 2].mean()
    delta, _ = steer_for_radius(z[-1, :10], radius, z[-1, 10])

    return {
        "u": u,
        "r": r,
        "ay": r * u,
        "delta": delta,
        "radius": u / r if abs(r) > 1e-9 else np.inf,
        "settled": float(np.std(tail[:, 2])) < 1e-3,
    }


def sweep(radius, speeds, **kw):
    """One steady point per speed. Stops once the car can no longer hold the
    circle, which is the skidpad's own definition of the limit."""
    out = []
    for u in speeds:
        pt = steady_point(u, radius, **kw)
        radius_error = abs(pt["radius"] - radius) / radius
        if not pt["settled"] or radius_error > 0.05:
            pt["held"] = False
            out.append(pt)
            break
        pt["held"] = True
        out.append(pt)
    return out


def understeer_gradient(points, ay_max=0.4 * p.G):
    """Least-squares slope of delta against ay/g, over the gentle points only.

    The delta = L/R + K*ay/g relation comes from linear tyres, so fitting it
    across the whole curve would mix in the nonlinear bend near the limit and
    report a gradient the car only has at its limit. K_US in params.py is the
    low-g slope, so that is what gets compared.
    """
    use = [q for q in points if q["held"] and abs(q["ay"]) <= ay_max]
    x = np.array([q["ay"] / p.G for q in use])
    y = np.array([q["delta"] for q in use])
    slope, intercept = np.polyfit(x, y, 1)
    return slope, intercept, len(use)