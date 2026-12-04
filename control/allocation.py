# Turning one yaw moment into four wheel torques.
#
# M14 proved this is where the remaining performance is. Quadrupling the yaw
# moment the controller was allowed changed the lane-change speed by nothing,
# because the naive split asks all four wheels for the same magnitude whether
# or not they have any grip spare - and at the limit the outside tyres have
# none. The torque gets commanded, the friction circle scales it away, and no
# force appears.
#
# The constrained allocator asks a different question: given what each tyre
# has left, what is the cheapest set of forces that produces the moment?
#
# A note on honesty. This reads the plant's true loads and lateral forces. A
# real car estimates them - load from suspension travel or a model, lateral
# force not at all directly. Treating them as known is the usual first pass
# and it is optimistic. M17 is where being wrong about the road gets tested.

import math

import numpy as np

from vehicle import params as p, tires

N_PASSES = 3        # redistribution rounds after clipping
MIN_HEADROOM = 50.0  # N, so a fully saturated tyre still has a defined bound


def naive_split(mz):
    """M13's allocator. Drive one side, drag the other, in equal measure.

    Kept because every comparison in M15 is against it.
    """
    t_wheel = mz * p.R_WHEEL / (2.0 * p.TRACK_F)
    return np.array([-t_wheel, t_wheel, -t_wheel, t_wheel])


def moment_of(torques, delta=0.0):
    """The yaw moment a set of torques asks for, if the tyres can deliver it."""
    fx = np.asarray(torques) / p.R_WHEEL
    return float(np.sum(_moment_arms(delta) * fx))


def _moment_arms(delta):
    """How much yaw moment each newton of wheel-frame Fx is worth.

    A steered wheel's drive force points partly sideways, so it gets leverage
    from its distance ahead of the CG as well as from its distance off the
    centreline: arm = x sin(delta) - y cos(delta).
    """
    d = np.array([delta, delta, 0.0, 0.0])
    return p.WHEEL_POS[:, 0] * np.sin(d) - p.WHEEL_POS[:, 1] * np.cos(d)


def headroom(fz, fy, committed, mu=p.MU):
    """How much longitudinal force each tyre could still take, N.

    Two ceilings, and the lower one wins:
      - the friction circle. A tyre already making fy out of a budget of D has
        sqrt(D^2 - fy^2) left for the other direction, and nothing at all once
        it is at its lateral limit.
      - the motor, minus whatever the speed controller has already asked for.
    """
    budget = tires.peak_force(fz, mu)
    spare = np.sqrt(np.maximum(budget ** 2 - np.asarray(fy) ** 2, 0.0))

    motor = np.asarray(committed, dtype=float)
    up = (p.T_MOTOR_MAX - motor) / p.R_WHEEL
    down = (-p.T_MOTOR_MAX - motor) / p.R_WHEEL

    hi = np.maximum(np.minimum(spare, up), MIN_HEADROOM)
    lo = np.minimum(np.maximum(-spare, down), -MIN_HEADROOM)
    return lo, hi


def constrained_split(mz, delta, fz, fy, committed, mu=p.MU, keep_thrust=True):
    """Wheel torques that produce mz without asking a tyre for what it hasn't got.

    Minimises sum of (Fx_i / headroom_i)^2 subject to producing the moment and
    leaving net thrust alone. Weighting by headroom is what does the work: a
    tyre with little left is expensive to use, so the solution leans on the
    ones with grip to spare.

    Solved as a weighted least-norm problem, then any wheel that lands outside
    its bound is pinned there and the rest re-solved. Three rounds is enough
    for four wheels, and it is fast - this runs inside the derivative
    function, four times a timestep, tens of thousands of times a run, so a
    general-purpose QP solver is out of the question.

    Returns (torques, achieved_moment).
    """
    s, c = math.sin(delta), math.cos(delta)
    half_f, half_r = 0.5 * p.TRACK_F, 0.5 * p.TRACK_R
    arms = np.array([p.A * s - half_f * c, p.A * s + half_f * c,
                     -half_r, half_r])
    thrust = np.array([c, c, 1.0, 1.0])
    lo, hi = headroom(fz, fy, committed, mu)

    # Weight by how much the tyre has to give. A wheel with headroom is cheap
    # to use, one at its limit is expensive, so the solution leans on the
    # wheels with grip left. In a left-hand corner that usually means braking
    # the lightly-used inside wheels rather than driving the saturated
    # outside ones - which is what brake-based stability control does.
    w = np.maximum(np.abs(hi), np.abs(lo)) ** 2
    fx = np.zeros(4)
    free = np.ones(4, dtype=bool)
    fixed = np.zeros(4)

    for _ in range(N_PASSES):
        wf = np.where(free, w, 0.0)
        wa = wf * arms
        d_mz = mz - float(arms @ fixed)

        if keep_thrust and free.sum() >= 2:
            wt = wf * thrust
            g00 = float(wa @ arms)
            g01 = float(wa @ thrust)
            g11 = float(wt @ thrust)
            det = g00 * g11 - g01 * g01
            d_th = -float(thrust @ fixed)
            if abs(det) > 1e-6:
                l0 = (g11 * d_mz - g01 * d_th) / det
                l1 = (g00 * d_th - g01 * d_mz) / det
                trial = wa * l0 + wt * l1
            else:
                keep_thrust = False
                continue
        else:
            # Out of spare wheels to hold both constraints. The moment is what
            # the car is actually asking for; net thrust is a convenience for
            # the speed controller, so that is the one to give up.
            keep_thrust = False
            g00 = float(wa @ arms)
            if g00 < 1e-6:
                break
            trial = wa * (d_mz / g00)

        fx = np.where(free, trial, fixed)
        out = free & ((fx > hi) | (fx < lo))
        if not out.any():
            break
        fx = np.clip(fx, lo, hi)
        fixed = np.where(out, fx, fixed)
        free = free & ~out

    fx = np.clip(fx, lo, hi)
    return fx * p.R_WHEEL, float(arms @ fx)


def allocate(mz, state, delta, committed, mu=p.MU, mode="constrained"):
    """Pick an allocator by name. The controllers take this as an option so
    the same control law can be run both ways and compared honestly."""
    if mode == "naive":
        return naive_split(mz)
    from vehicle.model import tire_state
    _, _, fz, _, fy = tire_state(state, delta, mu)
    torques, _ = constrained_split(mz, delta, fz, fy, committed, mu)
    return torques