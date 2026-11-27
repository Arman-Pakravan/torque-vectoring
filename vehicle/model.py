# The whole plant in one function. This is what closes the loop: slip makes
# force, force changes motion, motion changes slip.
#
# Everything the integrator needs to know about the car goes through here, so
# swapping the tyre model or adding wheel dynamics in M8 means editing this
# file and nothing else.

import numpy as np

from vehicle import loads, tires
from vehicle import params as p
from vehicle.chassis import derivatives as chassis_derivatives
from vehicle.chassis import wheel_to_body
from vehicle.kinematics import slips, free_rolling_omega


def derivatives(t, state, delta):
    # Wheels are free rolling until M8 gives them their own dynamics, so the
    # slip ratios come back as zero and there is no longitudinal tyre force.
    alpha, _ = slips(state, free_rolling_omega(state, delta), delta)

    # Load transfer depends on acceleration, acceleration depends on tyre
    # force, and tyre force depends on load. Break the loop by taking one pass
    # at static load purely to estimate the accelerations, then doing it
    # properly with the loads that estimate implies. Sum(F)/m is the right
    # acceleration to use here: it is what the CG actually feels.
    guess = np.column_stack((np.zeros(4), tires.lateral(alpha, p.FZ_STATIC)))
    body = wheel_to_body(guess, delta)
    fz = loads.vertical(body[:, 0].sum() / p.MASS, body[:, 1].sum() / p.MASS)

    f_wheel = np.column_stack((np.zeros(4), tires.lateral(alpha, fz)))
    return chassis_derivatives(t, state, f_wheel, delta)