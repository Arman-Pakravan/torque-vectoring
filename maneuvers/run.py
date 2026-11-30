# One place that knows how to drive the car through a manoeuvre. Everything
# from here on - the baseline runs in M11, every controller in Phase 3 - goes
# through this, so comparisons are always like for like.

import numpy as np

from maneuvers import lane_change
from maneuvers.driver import pure_pursuit, sine_dwell, speed_hold, step
from vehicle import params as p
from vehicle.integrator import simulate
from vehicle.model import derivatives, initial_state

DT = 0.001


def _run(steer_of, u0, t_end, hold, dt, controller):
    def f(t, x):
        delta = steer_of(t, x)
        torque = speed_hold(x, hold if hold is not None else u0)
        if controller is not None:
            torque = torque + controller(t, x, delta)
        return derivatives(t, x, delta, torque)

    return simulate(f, initial_state(u0), t_end, dt)


def step_steer(u0, amplitude, t_end=6.0, dt=DT, hold=None, controller=None):
    return _run(lambda t, x: step(t, amplitude), u0, t_end, hold, dt, controller)


def sine_with_dwell(u0, amplitude, t_end=6.0, dt=DT, hold=None, controller=None):
    return _run(lambda t, x: sine_dwell(t, amplitude), u0, t_end, hold, dt,
                controller)


def double_lane_change(u0, dt=DT, controller=None, margin=1.4):
    """ISO 3888-2 at a given entry speed. Runs until the car is past the exit."""
    t_end = margin * lane_change.LENGTH / u0
    t, x = _run(lambda t_, s: pure_pursuit(s, lane_change.path_y),
                u0, t_end, u0, dt, controller)
    return t, x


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