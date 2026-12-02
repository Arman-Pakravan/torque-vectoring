# One place that knows how to drive the car through a manoeuvre. Everything
# from here on - the baseline runs in M11, every controller in Phase 3 - goes
# through this, so comparisons are always like for like.
#
# controller(t, state, delta) -> four extra torques, added on top of whatever
# the speed hold is asking for. That is the hook Phase 3 plugs into. None means
# the bare car.

import numpy as np

from maneuvers import lane_change
from maneuvers.driver import pure_pursuit, sine_dwell, speed_hold, step
from vehicle import params as p
from vehicle.integrator import simulate
from vehicle.model import derivatives, initial_state

DT = 0.001


def _run(steer_of, u0, t_end, hold, dt, controller, mu):
    def f(t, x):
        delta = steer_of(t, x)
        torque = speed_hold(x, hold if hold is not None else u0)
        if controller is not None:
            torque = torque + controller(t, x, delta)
        return derivatives(t, x, delta, torque, mu)

    return simulate(f, initial_state(u0), t_end, dt)


def step_steer(u0, amplitude, t_end=6.0, dt=DT, hold=None, controller=None,
               mu=p.MU):
    return _run(lambda t, x: step(t, amplitude), u0, t_end, hold, dt,
                controller, mu)


def sine_with_dwell(u0, amplitude, t_end=8.0, dt=DT, controller=None, mu=p.MU):
    return _run(lambda t, x: sine_dwell(t, amplitude), u0, t_end, u0, dt,
                controller, mu)


def double_lane_change(u0, dt=DT, controller=None, mu=p.MU, margin=1.4):
    """ISO 3888-2 at a given entry speed. Runs until the car is past the exit."""
    t_end = margin * lane_change.LENGTH / u0
    return _run(lambda t_, s: pure_pursuit(s, lane_change.path_y),
                u0, t_end, u0, dt, controller, mu)


def lateral_accel(t, x):
    """Body-frame ay over a run, m/s^2.

    ay = dv/dt + r*u, and the dv/dt term is not optional here. A lane change is
    nothing but transient, so r*u on its own reports accelerations the road
    could not possibly supply - it read 6 g on a 1 g surface the first time
    this was written that way.
    """
    return np.gradient(x[:, 1], t) + x[:, 2] * x[:, 0]


def lane_change_result(t, x):
    """What happened: did it stay inside the cones, and did it stay stable."""
    over = lane_change.cone_hits(x[:, 3], x[:, 4], x[:, 5])
    finished = x[-1, 3] >= lane_change.LENGTH
    return {
        "clean": bool(np.max(over) <= 0.0) and finished,
        "worst_overshoot": float(np.max(over)),
        "finished": bool(finished),
        "peak_yaw_rate": float(np.max(np.abs(x[:, 2]))),
        "peak_sideslip": float(np.max(np.abs(np.arctan2(x[:, 1], x[:, 0])))),
        "peak_ay": float(np.max(np.abs(lateral_accel(t, x)))),
        "min_speed": float(np.min(x[:, 0])),
    }


def max_clean_speed(lo=6.0, hi=26.0, tol=0.1, **kw):
    """Bisect on entry speed for the fastest clean ISO 3888-2 run.

    The headline number for the whole project. Phase 3 calls this again with a
    controller fitted and the two get compared, so nothing else may change
    between the runs - same course, same driver, same speed hold, same dt.
    """
    if not lane_change_result(*double_lane_change(lo, **kw))["clean"]:
        return float("nan")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if lane_change_result(*double_lane_change(mid, **kw))["clean"]:
            lo = mid
        else:
            hi = mid
    return lo


# --- FMVSS 126, the regulation that made stability control mandatory --------

COS = 0.5 + 1.0 / 0.7 + 0.5   # completion of steer, s


def steer_for_03g(u):
    """Steer angle giving 0.3 g at this speed, by the linear-region formula.

    FMVSS 126 scales its steering amplitudes by this, so that the test asks
    the same thing of a car whatever its steering ratio happens to be.
    """
    yaw_gain = u / (p.WHEELBASE + p.K_US * u * u / p.G)
    return (0.3 * p.G / u) / yaw_gain


STEER_START = 0.5   # s, when the sine input begins


def fmvss126_result(t, x):
    """The three criteria.

    Stability: after the steering comes back to centre the car has to settle,
    not keep rotating. One second after the steer ends its yaw rate must be
    under 35% of the peak it reached, and 1.75 s after, under 20%. A car that
    spins fails both. This is the test ESC was written to pass.

    Responsiveness: 1.07 s after the steer starts the car must have moved at
    least 1.83 m sideways. Without this a car could pass the stability
    criteria by simply not turning - plough straight on, no yaw to decay, two
    ratios of nearly zero. The regulation closes that hole and so does this.
    """
    peak = np.max(np.abs(x[:, 2]))
    r1 = abs(np.interp(COS + 1.00, t, x[:, 2])) / peak
    r2 = abs(np.interp(COS + 1.75, t, x[:, 2])) / peak
    disp = abs(np.interp(STEER_START + 1.07, t, x[:, 4]))
    return {
        "peak_yaw_rate": float(peak),
        "ratio_1s": float(r1),
        "ratio_175s": float(r2),
        "displacement": float(disp),
        "stable": bool(r1 <= 0.35 and r2 <= 0.20),
        "responsive": bool(disp >= 1.83),
        "passes": bool(r1 <= 0.35 and r2 <= 0.20 and disp >= 1.83),
        "peak_sideslip": float(np.max(np.abs(np.arctan2(x[:, 1], x[:, 0])))),
    }


def lane_change_steer(x):
    """Steer angle at each sample of a lane-change run.

    Pure pursuit is a function of the state alone, so the input can be
    recovered exactly after the fact instead of being recorded during it.
    """
    return np.array([pure_pursuit(xi, lane_change.path_y) for xi in x])