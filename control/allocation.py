# Turning one yaw moment into four wheel torques.
#
# M13 version: drive one side, drag the other. Crude, and crude in ways worth
# naming, because M15 exists to fix them:
#   - it ignores what the tyres have left. At the limit the outside wheels are
#     already using all their grip laterally and have nothing to spare, so the
#     torque asked for here simply does not appear as force.
#   - it ignores what the motors are already doing for the speed hold.
#   - it spreads the demand evenly over four wheels whether or not that is the
#     cheapest way to get the moment.

import numpy as np

from vehicle import params as p


def naive_split(mz):
    """Four wheel torques, Nm, that ask for a yaw moment mz.

    Right wheels sit at y = -t/2 and left at +t/2, and Mz = sum(-y * Fx), so
    adding T to both right wheels and subtracting it from both left gives
    Mz = 2 * t * T / R. Invert that for T.

    Net thrust is unchanged: what one side gains the other gives up, so the
    speed controller does not have to fight it.
    """
    t_wheel = mz * p.R_WHEEL / (2.0 * p.TRACK_F)
    return np.array([-t_wheel, t_wheel, -t_wheel, t_wheel])


def moment_of(torques):
    """The yaw moment a set of torques asks for, if the tyres can deliver it.
    Only exact while nothing is saturated - which is the point M15 makes."""
    fx = np.asarray(torques) / p.R_WHEEL
    return float(np.sum(-p.WHEEL_POS[:, 1] * fx))