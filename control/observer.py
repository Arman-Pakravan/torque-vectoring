# Estimating the state nobody can measure.
#
# M17 left this hanging. Every controller in this project reads lateral
# velocity, there is no sensor on a road car that measures it, and taking it
# away changed how all three controllers behaved. The missing case is the one
# a real car actually has: lateral velocity ESTIMATED from things that can be
# measured, which is neither the truth nor zero.
#
# Two ways to get it, each wrong in a different place.
#
#   KINEMATIC. The accelerometer at the centre of gravity reads specific
#   force, which in a planar model is vdot + r*u. Rearrange and integrate:
#
#       vdot = a_y_measured - r_measured * u
#
#   No vehicle model at all. Correct through any manoeuvre, at any slip
#   angle, on any surface - and useless over time, because an accelerometer
#   bias integrates. A 0.1 m/s^2 bias is 0.5 m/s of error after five
#   seconds, which at 15 m/s is about two degrees of sideslip invented from
#   nothing.
#
#   MODEL. In steady-state cornering the rear axle force must balance its
#   share of the lateral acceleration, which pins lateral velocity to yaw
#   rate and speed alone:
#
#       v = r * (b - m*a*u^2 / (L*C_r))
#
#   No integration, so no drift ever. But it is a STEADY-STATE identity from
#   LINEAR tyres, so it is wrong during the transient and wrong again at the
#   limit where the rear tyres saturate - which is exactly when sideslip
#   matters and exactly the failure M16 already paid for once.
#
# One drifts and never lies about the present. The other never drifts and
# lies whenever the car is interesting. So: use the accelerometer for the
# fast motion, use the model to pull the slow drift out, and estimate the
# accelerometer bias while you are at it. That is a complementary filter,
# and it is roughly what production sideslip estimators do.

import numpy as np

from vehicle import params as p

CR = 2.0 * p.C_ALPHA_R      # rear axle cornering stiffness, N/rad


def steady_state_v(r, u, u_min=2.0):
    """Lateral velocity the bicycle model implies, from yaw rate and speed.

    Derivation, so the constant is checkable rather than quoted: in a steady
    corner the rear axle carries a/L of the lateral force, so
        F_yr = m * (r*u) * a / L
    and for a linear tyre F_yr = -C_r * alpha_r with alpha_r = (v - b*r)/u.
    Eliminating alpha_r and solving for v gives the expression below. At low
    speed it collapses to v = b*r, which is just the rear axle following the
    curve, and that is the right answer there.
    """
    speed = max(abs(u), u_min)
    return r * (p.B - p.MASS * p.A * speed ** 2 / (p.WHEELBASE * CR))


class TruthObserver:
    """Not an observer. Hands back the true state, so the comparison below
    has the M17 'perfect measurement' case in the same shape as the rest."""

    n_states = 0
    name = "true v"

    def derivatives(self, z, ay, r, u, v_true):
        return np.zeros(0)

    def estimate(self, z, r, u, v_true):
        return v_true


class ZeroObserver:
    """Also not an observer: assume no sideslip. This is what a car without
    an estimator is doing, whether or not it admits it, and M17 found it was
    not obviously worse than the truth."""

    n_states = 0
    name = "v = 0"

    def derivatives(self, z, ay, r, u, v_true):
        return np.zeros(0)

    def estimate(self, z, r, u, v_true):
        return 0.0


class KinematicObserver:
    """Integrate a_y - r*u. Model-free, and drifts with accelerometer bias."""

    n_states = 1
    name = "kinematic"

    def derivatives(self, z, ay, r, u, v_true):
        return np.array([ay - r * u])

    def estimate(self, z, r, u, v_true):
        return float(z[0])


class ModelObserver:
    """The steady-state identity, used directly. No states, no drift, and no
    idea that a transient or a saturated tyre is happening."""

    n_states = 0
    name = "model"

    def derivatives(self, z, ay, r, u, v_true):
        return np.zeros(0)

    def estimate(self, z, r, u, v_true):
        return steady_state_v(r, u)


class FusedObserver:
    """Accelerometer for the fast motion, model to hold the drift down, and
    the accelerometer bias estimated as a state.

    k_v   1/s. How hard the model pulls the estimate back. Large trusts the
          model, small trusts the accelerometer. This is the crossover
          frequency of the complementary filter and nothing more mysterious.
    k_b   1/s^2. How fast the bias estimate moves. Has to be well below k_v
          or the bias state chases the model error instead of the bias.
    """

    n_states = 2            # [v_hat, accelerometer bias estimate]
    name = "fused"

    def __init__(self, k_v=1.0, k_b=1.0):
        self.k_v = k_v
        self.k_b = k_b

    def derivatives(self, z, ay, r, u, v_true):
        v_hat, bias = float(z[0]), float(z[1])
        innovation = steady_state_v(r, u) - v_hat
        return np.array([(ay - bias - r * u) + self.k_v * innovation,
                         -self.k_b * innovation])

    def estimate(self, z, r, u, v_true):
        return float(z[0])


OBSERVERS = {
    "true": TruthObserver, "zero": ZeroObserver,
    "kinematic": KinematicObserver, "model": ModelObserver,
    "fused": FusedObserver,
}