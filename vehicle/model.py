# The whole plant in one function.
#
# state = [u, v, r, X, Y, psi, w_FL, w_FR, w_RL, w_RR]
# inputs = steer angle (rad) and four wheel torques (Nm), which is what a real
# four-motor car actually gives you.
#
# The loop: wheel speeds and body motion set the slips, slips and loads set the
# tyre forces, tyre forces accelerate the body and slow the wheels.
#
# mu is an input too, scalar or one value per wheel, so a run can be put on a
# wet or icy surface - or on a mu-split, with one side of the car on each.
#
# A warning about timestep. Wheel dynamics are stiff - a wheel's slip settles
# with a time constant of roughly I_WHEEL*u / (C_KAPPA*R^2), which at 20 m/s is
# about 3 ms and gets shorter as the car slows. dt = 0.001 is stable down to
# around 3 m/s; below that it needs a smaller step. This is a real property of
# the problem, not a quirk of this code.

import numpy as np

from vehicle import loads, tires
from vehicle import params as p
from vehicle.chassis import derivatives as chassis_derivatives
from vehicle.chassis import wheel_to_body
from vehicle.kinematics import slips


def tire_state(state, delta, mu=p.MU):
    """Everything the tyres are doing right now: slips, loads, forces.

    Split out of derivatives so the allocator in M15 can ask what grip each
    tyre has left without redoing the whole two-pass load estimate itself.
    A real car would estimate these rather than know them - see the note in
    control/allocation.py.
    """
    alpha, kappa = slips(state, state[6:10], delta)

    # Load transfer depends on acceleration, acceleration depends on tyre
    # force, and tyre force depends on load. One pass at static load gives an
    # acceleration estimate; the second pass uses the loads it implies.
    fx0, fy0 = tires.combined(alpha, kappa, p.FZ_STATIC, mu)
    body = wheel_to_body(np.column_stack((fx0, fy0)), delta)
    fz = loads.vertical(body[:, 0].sum() / p.MASS, body[:, 1].sum() / p.MASS)

    fx, fy = tires.combined(alpha, kappa, fz, mu)
    return alpha, kappa, fz, fx, fy


def derivatives(t, state, delta, torque, mu=p.MU):
    alpha, kappa, fz, fx, fy = tire_state(state, delta, mu)
    chassis_dot = chassis_derivatives(t, state, np.column_stack((fx, fy)), delta)

    # Each wheel is its own flywheel: the motor spins it up, the ground's
    # reaction to the force it is making slows it down.
    omega_dot = (torque - fx * p.R_WHEEL) / p.I_WHEEL

    return np.concatenate((chassis_dot, omega_dot))


def initial_state(u0, delta=0.0, v0=0.0, r0=0.0):
    """A car rolling straight at u0 with every tyre at zero slip ratio."""
    x = np.zeros(10)
    x[0], x[1], x[2] = u0, v0, r0
    x[6:10] = u0 / p.R_WHEEL
    return x