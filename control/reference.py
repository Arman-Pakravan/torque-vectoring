# What the driver is asking the car to do.
#
# Everything in Phase 3 is built on the gap between this and what the car
# actually does, so it is worth being clear about what it represents.
#
# The reference is the LINEAR car - the one from M5, the one the bicycle model
# describes. That is deliberate. A driver's mental model of a car is linear:
# turn the wheel twice as far and the car turns twice as sharply. Nobody
# steers by solving Pacejka in their head. The job of a yaw controller is to
# make the real car behave like that mental model for as long as physics
# allows, and to be honest about it when it cannot.
#
# Which is what the clip is for. Past a certain point the road simply cannot
# supply the yaw the driver is asking for, and a controller that keeps chasing
# it will saturate the tyres and make things worse. Deciding what NOT to
# attempt is as much a part of control design as the feedback law.

import numpy as np

from vehicle import params as p


def yaw_rate(u, delta, mu=p.MU, factor=1.0, u_min=1.0):
    """Target yaw rate, rad/s. Positive is left, as everything else is.

    factor < 1 pulls the ceiling below the theoretical friction limit. The
    theoretical one is optimistic: it assumes every tyre on its peak at once,
    which M8 showed an understeering car never manages.
    """
    speed = np.maximum(np.abs(u), u_min)
    want = u * delta / (p.WHEELBASE + p.K_US * u * u / p.G)
    cap = factor * np.asarray(mu).max() * p.G / speed
    return np.clip(want, -cap, cap)


def is_clipped(u, delta, mu=p.MU, factor=1.0, u_min=1.0):
    """True where the driver is asking for more yaw than the road can give."""
    speed = np.maximum(np.abs(u), u_min)
    want = np.abs(u * delta / (p.WHEELBASE + p.K_US * u * u / p.G))
    return want > factor * np.asarray(mu).max() * p.G / speed


def tracking(t, x, steer, mu=p.MU, factor=1.0):
    """Reference, actual, and error over a whole run.

    steer is the steer angle at each sample - the manoeuvre has to hand it
    over, because the driver is closed loop and it is not in the state.
    """
    u, r = x[:, 0], x[:, 2]
    ref = yaw_rate(u, np.asarray(steer), mu, factor)
    err = ref - r
    return {
        "reference": ref,
        "actual": r,
        "error": err,
        "rms_error": float(np.sqrt(np.mean(err ** 2))),
        "peak_error": float(np.max(np.abs(err))),
        "clipped_fraction": float(np.mean(is_clipped(u, np.asarray(steer), mu, factor))),
    }