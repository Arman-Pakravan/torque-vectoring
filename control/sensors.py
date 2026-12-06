# What the controller actually gets to see, and when it gets to act.
#
# Every controller in this project so far has been handed the exact state of
# the car, instantly, for free. It reads yaw rate with no noise and no bias,
# it reads lateral velocity - which no production car can measure at all -
# and the torque it asks for appears at the contact patch in the same
# instant. None of those three things is true.
#
#   Yaw rate comes off a MEMS gyro. Automotive parts of this class run
#   somewhere around 0.3 deg/s of noise and carry a bias that drifts with
#   temperature and can sit near a degree per second. The bias is the
#   nastier of the two: noise averages out, a bias does not, and an
#   integrator will happily wind up against it forever.
#
#   Lateral velocity has no sensor. There is no instrument on a road car
#   that reads sideslip. It gets estimated, badly, from the yaw rate and the
#   accelerometers, and the estimate is worst exactly when it matters - at
#   the limit, where the tyre model the estimator leans on stops being
#   right. The M14 and M16 notes both flag this and both carry on using it.
#   Here it finally gets taken away.
#
#   Motor torque does not step. There is a current loop underneath it and it
#   has a bandwidth. Twenty milliseconds is a reasonable figure for the whole
#   chain, and twenty milliseconds at 16 m/s is a third of a metre.
#
# This module wraps a controller rather than changing one, so the PI, the LQR
# and the sliding mode law go through it unmodified and the comparison stays
# like for like.

import numpy as np

from vehicle import params as p

GYRO_NOISE = np.radians(0.3)    # rad/s, one sigma
GYRO_BIAS = np.radians(1.0)     # rad/s, constant offset
V_NOISE = 0.10                  # m/s, on the lateral velocity estimate
ACTUATOR_TAU = 0.020            # s, first order lag on motor torque
NOISE_RATE = 100.0              # Hz, bandwidth of the generated noise


def noise_track(duration=60.0, rate=NOISE_RATE, seed=0):
    """A fixed noise sequence, generated once and read back by time.

    Drawing a fresh random number inside the derivative function would be
    wrong twice over. RK4 evaluates the derivative four times per step at
    different points in the same interval, and those four evaluations have
    to see one consistent signal or the integration is solving a different
    problem each time. And a run that cannot be repeated cannot be compared
    against anything, which would make the whole battery meaningless.

    So the noise is drawn on a fixed 100 Hz grid with a seeded generator and
    interpolated. Deterministic, repeatable, and band-limited at something
    like a real sensor's bandwidth rather than at the integrator's step.
    """
    n = int(duration * rate) + 2
    return np.random.default_rng(seed).standard_normal(n)


def _read(track, t, rate=NOISE_RATE):
    """Linear interpolation into a uniform grid, without a binary search."""
    x = t * rate
    i = int(x)
    if i < 0:
        return float(track[0])
    if i >= len(track) - 1:
        return float(track[-1])
    f = x - i
    return float(track[i] * (1.0 - f) + track[i + 1] * f)


class Sensed:
    """A controller with real measurements going in and a real actuator out.

    inner         any of YawPI, YawLQR, YawSMC - used unmodified
    gyro_noise    rad/s, one sigma on the yaw rate reading
    gyro_bias     rad/s, constant offset added to it
    v_noise       m/s, one sigma on the lateral velocity estimate
    v_available   False hands the controller v = 0, which is what a car
                  without a sideslip estimator actually has
    tau           s, first order lag between commanded and delivered torque
    """

    def __init__(self, inner, gyro_noise=GYRO_NOISE, gyro_bias=GYRO_BIAS,
                 v_noise=0.0, v_available=True, tau=ACTUATOR_TAU,
                 seed=0, duration=60.0):
        self.inner = inner
        self.gyro_noise = gyro_noise
        self.gyro_bias = gyro_bias
        self.v_noise = v_noise
        self.v_available = v_available
        # tau = None or 0 bypasses the lag entirely rather than modelling a
        # very fast one. A first order lag is integrated at the simulation
        # step, so asking for a time constant near that step makes the lag
        # equation stiffer than the vehicle and the whole run goes to NaN.
        # The first version of this module used tau = 1e-6 as a stand-in for
        # "no lag" and did exactly that.
        self.lagged = tau is not None and tau > 0.0
        if self.lagged and tau < 0.005:
            raise ValueError(
                f"tau = {tau} s is too fast for a 1 ms step. Pass tau=None "
                f"for no lag, or keep it above about 5 ms.")
        self.tau = tau
        # Four lag states, one per motor, carried on the end of whatever the
        # inner controller already keeps - and none at all if there is no lag.
        self.n_states = inner.n_states + (4 if self.lagged else 0)
        self._r_track = noise_track(duration, seed=seed)
        self._v_track = noise_track(duration, seed=seed + 991)
        # The rig and the tests reach for these on whatever they are given.
        self.factor = getattr(inner, "factor", 1.0)
        self.mu = getattr(inner, "mu", p.MU)
        self.max_moment = getattr(inner, "max_moment", 8000.0)

    def measure(self, t, x):
        """The state as the controller believes it to be."""
        seen = np.array(x, dtype=float)
        if self.gyro_noise or self.gyro_bias:
            seen[2] = x[2] + self.gyro_bias + \
                self.gyro_noise * _read(self._r_track, t)
        if not self.v_available:
            seen[1] = 0.0
        elif self.v_noise:
            seen[1] = x[1] + self.v_noise * _read(self._v_track, t)
        return seen

    def __call__(self, t, x, delta, z, committed=None):
        n = self.inner.n_states
        seen = self.measure(t, x)

        # The controller reasons entirely about what it can see. That
        # includes the allocator - M15's headroom calculation runs off the
        # state it is handed, so it inherits the same errors, which is what
        # would happen on a car.
        commanded, inner_dz = self.inner(t, seen, delta, z[:n], committed)
        if not self.lagged:
            return commanded, np.atleast_1d(inner_dz)

        delivered = np.asarray(z[n:], dtype=float)
        d_lag = (np.asarray(commanded, dtype=float) - delivered) / self.tau
        return delivered, np.concatenate((np.atleast_1d(inner_dz), d_lag))