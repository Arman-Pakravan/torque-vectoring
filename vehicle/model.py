# The whole plant in one function. This is what closes the loop: slip makes
# force, force changes motion, motion changes slip.
#
# Everything the integrator needs to know about the car goes through here, so
# swapping the tyre model in M6 or adding wheel dynamics in M8 means editing
# this file and nothing else.

import numpy as np

from vehicle import tires
from vehicle.chassis import derivatives as chassis_derivatives
from vehicle.kinematics import slips, free_rolling_omega


def derivatives(t, state, delta):
    # Wheels are free rolling until M8 gives them their own dynamics, so the
    # slip ratios come back as zero and there is no longitudinal tyre force.
    alpha, _ = slips(state, free_rolling_omega(state, delta), delta)

    f_wheel = np.column_stack((np.zeros(4), tires.lateral(alpha)))
    return chassis_derivatives(t, state, f_wheel, delta)
