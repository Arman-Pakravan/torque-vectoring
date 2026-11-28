# Planar chassis. Three degrees of freedom the car actually has (forward,
# sideways, yaw) plus three bookkeeping states for where it ended up on the
# ground. Tyre forces come in from outside - this file does not care where
# they came from.
#
# state = [u, v, r, X, Y, psi]
#   u    forward velocity, body frame, m/s
#   v    lateral velocity, body frame, m/s (positive = sliding left)
#   r    yaw rate, rad/s (positive = turning left)
#   X,Y  position in the world, m
#   psi  heading, rad, CCW from the world X axis

import numpy as np

from vehicle import params as p


def wheel_to_body(f_wheel, delta):
    # Tyre forces come out along each wheel's own heading, so the steered
    # fronts need rotating before they can be summed with the rears.
    steer = np.array([delta, delta, 0.0, 0.0])
    c, s = np.cos(steer), np.sin(steer)
    fx = f_wheel[:, 0] * c - f_wheel[:, 1] * s
    fy = f_wheel[:, 0] * s + f_wheel[:, 1] * c
    return np.column_stack((fx, fy))


def derivatives(t, state, f_wheel, delta):
    # t is unused but the integrator hands it over, so it stays in the
    # signature. f_wheel is (4, 2) of [Fx, Fy] in each wheel's own frame.
    # Indexed rather than unpacked, because M8 bolts the wheel speeds onto the
    # end of the state vector and the chassis does not care about them.
    u, v, r, psi = state[0], state[1], state[2], state[5]

    f_body = wheel_to_body(f_wheel, delta)
    fx = f_body[:, 0].sum()
    fy = f_body[:, 1].sum()

    # Moment about the CG, z component of sum(pos x force).
    mz = np.sum(p.WHEEL_POS[:, 0] * f_body[:, 1] - p.WHEEL_POS[:, 1] * f_body[:, 0])

    # The r*v and r*u terms are there because the body frame is rotating.
    # Drop them and the car quietly stops conserving momentum in a corner.
    du = fx / p.MASS + r * v
    dv = fy / p.MASS - r * u
    dr = mz / p.IZZ

    dX = u * np.cos(psi) - v * np.sin(psi)
    dY = u * np.sin(psi) + v * np.cos(psi)

    return np.array([du, dv, dr, dX, dY, r])
