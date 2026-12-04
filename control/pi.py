# The first controller. Two gains and a subtraction.
#
# Measure the yaw rate, compare it with what the driver asked for, and twist
# the car towards the difference by driving one side harder than the other.
# Everything clever in M14-M16 is a better answer to the same question.

import numpy as np

from control import reference
from control.allocation import allocate
from vehicle import params as p


class YawPI:
    """PI on yaw rate error, output allocated by a naive left-right split.

    factor defaults to 1.2, not 1.0. mu*g/u is the STEADY-STATE yaw rate a
    circle of that speed allows; in a transient the car can carry more for a
    moment without running out of grip, because lateral acceleration is
    dv/dt + r*u and not r*u alone. Held to 1.0 the controller is so obedient
    it fails the FMVSS 126 responsiveness criterion - stable, but too slow to
    get out of the way. 1.2 passes everything.
    """

    n_states = 1   # the integral of the error

    def __init__(self, kp=150000.0, ki=300000.0, mu=p.MU, factor=1.2,
                 max_moment=8000.0, allocator="naive"):
        self.kp = kp
        self.ki = ki
        self.mu = mu
        self.factor = factor
        self.max_moment = max_moment
        self.allocator = allocator

    def __call__(self, t, x, delta, z, committed=None):
        r_ref = reference.yaw_rate(x[0], delta, self.mu, self.factor)
        err = float(r_ref - x[2])

        raw = self.kp * err + self.ki * z[0]
        mz = float(np.clip(raw, -self.max_moment, self.max_moment))

        # Anti-windup. With the output on its stop, carrying on integrating
        # only builds up a demand that has to be unwound later, and the car
        # keeps turning for a moment after the driver has stopped asking.
        d_integral = 0.0 if (raw != mz and err * raw > 0) else err

        if committed is None:
            committed = np.zeros(4)
        torques = allocate(mz, x, delta, committed, self.mu, self.allocator)
        return torques, np.array([d_integral])