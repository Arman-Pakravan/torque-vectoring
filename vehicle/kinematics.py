# How much each tyre is sliding, and in which direction. Pure geometry - no
# forces here, no tyre model. The outputs feed the tyre model in M5.
#
# Only reads state[0:3] = u, v, r, so it keeps working once M8 bolts the wheel
# speeds onto the end of the state vector.

import numpy as np

from vehicle import params as p

V_MIN = 0.5  # m/s. Stops the slip ratio blowing up at a standstill.


def steer_angles(delta):
    # Only the fronts steer. Separate function because M5 onwards keeps asking
    # for this same array.
    return np.array([delta, delta, 0.0, 0.0])


def contact_velocities(state):
    """Velocity at each contact patch in the body frame, (4, 2) of [vx, vy]."""
    u, v, r = state[0], state[1], state[2]
    # Each wheel sits somewhere off the CG, so when the car yaws it picks up
    # velocity the CG doesn't have: V_wheel = V_cg + omega x position.
    vx = u - r * p.WHEEL_POS[:, 1]
    vy = v + r * p.WHEEL_POS[:, 0]
    return np.column_stack((vx, vy))


def slips(state, omega, delta):
    """Slip angle (rad) and slip ratio (-) per wheel, in wheel order."""
    vb = contact_velocities(state)
    d = steer_angles(delta)
    c, s = np.cos(d), np.sin(d)

    # Rotate into each wheel's own frame so vxw is along the tyre's heading.
    vxw = vb[:, 0] * c + vb[:, 1] * s
    vyw = -vb[:, 0] * s + vb[:, 1] * c

    # Minus sign so alpha > 0 means the tyre is tracking right of where it
    # points, which is the direction that makes it push left. Matches params.py.
    alpha = -np.arctan2(vyw, vxw)
    kappa = (omega * p.R_WHEEL - vxw) / np.maximum(np.abs(vxw), V_MIN)
    return alpha, kappa


def free_rolling_omega(state, delta):
    """Wheel speeds that give zero slip ratio. Handy for initialising a run."""
    vb = contact_velocities(state)
    d = steer_angles(delta)
    vxw = vb[:, 0] * np.cos(d) + vb[:, 1] * np.sin(d)
    return vxw / p.R_WHEEL
