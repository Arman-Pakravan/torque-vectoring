# Vertical load on each tyre.
#
# Accelerating moves weight rearward, braking moves it forward, cornering moves
# it outboard. This matters because a tyre's grip depends on what is pressing it
# into the road - so load transfer is the link between what the car is doing and
# how much grip it has left.

import numpy as np

from vehicle import params as p


def vertical(ax, ay, roll_front=None):
    """Vertical load per tyre, N, in wheel order. ax and ay are body frame."""
    if roll_front is None:
        roll_front = p.ROLL_STIFF_FRONT

    # Longitudinal. Positive ax is accelerating, which unloads the front.
    dfz_x = p.MASS * ax * p.H_CG / p.WHEELBASE
    axle_f = p.LOAD_F_STATIC - dfz_x
    axle_r = p.LOAD_R_STATIC + dfz_x

    # Lateral. Positive ay is cornering left, which loads the right-hand side.
    # How the transfer splits between the axles is set by roll stiffness: the
    # stiffer end takes more of it. That is the main knob for limit balance,
    # and it is why a stiffer front anti-roll bar makes a car understeer more.
    dfz_f = roll_front * p.MASS * ay * p.H_CG / p.TRACK_F
    dfz_r = (1.0 - roll_front) * p.MASS * ay * p.H_CG / p.TRACK_R

    fz = np.array([
        0.5 * axle_f - dfz_f,   # FL
        0.5 * axle_f + dfz_f,   # FR
        0.5 * axle_r - dfz_r,   # RL
        0.5 * axle_r + dfz_r,   # RR
    ])

    # A lifted wheel carries nothing. This model does not hand its share to the
    # other wheel on the axle, so a run that trips this clamp is outside what
    # the model can say anything useful about.
    return np.maximum(fz, 0.0)