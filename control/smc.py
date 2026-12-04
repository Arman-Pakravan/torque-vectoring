# Sliding mode control. The one that does not trust the model.
#
# The LQR in M14 is optimal for a car that does not exist. Its gains were
# solved from the linear bicycle model: constant cornering stiffness, no load
# transfer, no friction limit, tyres that produce force in proportion to slip
# forever. The real car is none of those things, and the further it is pushed
# the less it resembles the one the gains were designed for.
#
# Sliding mode takes the opposite position. Do not try to know the plant.
# Define a single scalar that is zero exactly when the car is behaving, then
# push on it hard enough, and in the right direction, that it cannot help but
# go to zero - whatever the plant turns out to be, as long as the push is
# bigger than the uncertainty.
#
# The scalar is the sliding surface
#
#     s = e + lam * integral(e),     e = r - r_ref
#
# s = 0 is a first-order differential equation whose solution is e decaying
# like exp(-lam*t). So the two-dimensional problem "get the error to zero"
# has been turned into the one-dimensional problem "get s to zero", and that
# one has a brutally simple answer: look at the sign of s and shove the other
# way.
#
# What you buy and what you pay:
#
#   buy   A reaching condition that holds for any plant whose mismatch with
#         the model is bounded by the switching gain. Not "stable near the
#         operating point" - stable, full stop, inside that bound.
#
#   pay   The shove never stops. s does not settle at zero, it crosses zero,
#         over and over, as fast as the loop will let it. That is chattering,
#         and on a real car it is a yaw moment flapping between its stops at
#         some hundreds of hertz, which the motors cannot do, the driveline
#         will not thank you for, and the passengers can hear.
#
# The fix for chattering is to stop switching discontinuously and blend
# through a thin boundary layer instead - tanh(s/phi) rather than sign(s).
# That is not a free lunch. Inside the layer the control is proportional, not
# switching, so the guarantee weakens from "e goes to zero" to "e ends up
# somewhere inside a band set by phi". Both versions are here and the test
# measures the trade rather than asserting it.

import numpy as np

from control import reference
from control.allocation import allocate
from vehicle import params as p

CF = 2.0 * p.C_ALPHA_F   # axle cornering stiffness, N/rad
CR = 2.0 * p.C_ALPHA_R


def model_yaw_accel(u, v, r, delta, mu=p.MU, u_min=1.0, capped=True):
    """Yaw acceleration the bicycle model predicts with no control moment.

    This is f in rdot = f + Mz/Izz - the controller's whole picture of the
    car. Two axles, linear tyres, no load transfer. It is wrong by design;
    the switching term exists to cover the difference.

    capped=False is the version this milestone started with, and it is kept
    because it is the most instructive mistake in the project. A linear tyre
    has no friction limit: ask it for 27 degrees of slip, which is an
    ordinary number on snow, and it reports 51.7 kN from an axle carrying
    3.8 kN of grip. The equivalent control then spends its whole budget
    cancelling a yaw acceleration that does not exist. Measured on a mu=0.4
    run it demanded 105,106 Nm against a 8,000 Nm limit and sat on the stop
    for the entire manoeuvre.

    The lesson is not "clip the model". It is that sliding mode's guarantee
    is robustness to BOUNDED uncertainty, and a model with no friction limit
    is unbounded. No finite switching gain covers it. Capping the forces at
    what the believed friction coefficient allows is what makes the bound
    exist, and only then is there anything for k_switch to be larger than.
    """
    speed = max(abs(u), u_min)
    alpha_f = (v + p.A * r) / speed - delta
    alpha_r = (v - p.B * r) / speed
    fyf = -CF * alpha_f
    fyr = -CR * alpha_r
    if capped:
        cap_f = mu * p.LOAD_F_STATIC
        cap_r = mu * p.LOAD_R_STATIC
        fyf = min(max(fyf, -cap_f), cap_f)
        fyr = min(max(fyr, -cap_r), cap_r)
    return (p.A * fyf - p.B * fyr) / p.IZZ


class YawSMC:
    """Integral sliding mode on yaw rate.

    lam        1/s. How fast the error decays once the surface is reached.
               Not a gain in the usual sense - it does not set how hard the
               controller pushes, it sets what "behaving" means.
    k_switch   Nm. How hard it pushes. Has to exceed Izz times the worst
               mismatch between the real yaw acceleration and the bicycle
               model's guess at it, or the surface is never reached.
    boundary   rad/s. Half-width of the blend. Zero gives true sign()
               switching and full chattering.
    """

    n_states = 2   # integral of the error, and a lagged copy of the reference

    def __init__(self, mu=p.MU, factor=1.2, lam=6.0, k_switch=4000.0,
                 boundary=0.01, max_moment=8000.0, allocator="naive",
                 tau=0.05, equivalent=True, capped=True):
        self.capped = capped
        self.mu = mu
        self.factor = factor
        self.lam = lam
        self.k_switch = k_switch
        self.boundary = boundary
        self.max_moment = max_moment
        self.allocator = allocator
        self.tau = tau
        self.equivalent = equivalent

    def surface(self, x, z, delta):
        """s and the error that built it. Pulled out so the test can watch."""
        r_ref = reference.yaw_rate(x[0], delta, self.mu, self.factor)
        err = float(x[2] - r_ref)
        return err + self.lam * float(z[0]), err, r_ref

    def moment(self, x, z, delta):
        """The yaw moment, before allocation. Also exposed for the test."""
        s, err, r_ref = self.surface(x, z, delta)

        # The reference moves, and a controller that assumes it does not will
        # always be chasing it. There is no analytic derivative available
        # here - r_ref depends on the steer angle, which comes from a closed
        # loop driver - so it gets differentiated the way hardware does it,
        # by lagging the signal and taking the difference. Noisy in principle,
        # and M17 is where that stops being a principle.
        rdot_ref = (r_ref - float(z[1])) / self.tau

        if self.equivalent:
            # Equivalent control: the moment that would hold s exactly at
            # zero if the bicycle model were the truth. Doing this is what
            # lets k_switch be small - it only has to cover the model's
            # error, not the whole dynamics.
            fhat = model_yaw_accel(x[0], x[1], x[2], delta,
                                   np.asarray(self.mu).max(), capped=self.capped)
            mz_eq = p.IZZ * (rdot_ref - self.lam * err - fhat)
        else:
            mz_eq = 0.0

        if self.boundary > 0.0:
            switch = -self.k_switch * np.tanh(s / self.boundary)
        else:
            switch = -self.k_switch * np.sign(s)

        raw = mz_eq + switch
        return float(np.clip(raw, -self.max_moment, self.max_moment)), raw, s, err, r_ref

    def __call__(self, t, x, delta, z, committed=None):
        mz, raw, s, err, r_ref = self.moment(x, z, delta)

        # Same anti-windup argument as the PI. With the moment on its stop
        # the integral is no longer buying anything, and the surface it
        # defines drifts somewhere the car cannot follow.
        d_integral = 0.0 if (raw != mz and err * raw < 0) else err
        d_lag = (r_ref - float(z[1])) / self.tau

        if committed is None:
            committed = np.zeros(4)
        torques = allocate(mz, x, delta, committed, self.mu, self.allocator)
        return torques, np.array([d_integral, d_lag])