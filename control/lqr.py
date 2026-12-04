# Gain-scheduled LQR.
#
# The PI's two gains were picked by hand: try a number, run the course, try a
# bigger number. That works, but it does not scale - a four-state problem has
# no knobs you can turn by feel, and the gains that suit 10 m/s are wrong at
# 30 because the car itself is a different system at a different speed.
#
# LQR replaces the guessing with a statement of priorities. Say how much each
# error bothers you and how expensive control effort is, and the solver
# returns the gains that are optimal for that trade. You still choose - the
# weights are a judgement - but you choose in units that mean something
# instead of in units of "seems about right".
#
# The design model is the linear bicycle car with a yaw moment input. That is
# deliberate: it is the car the driver thinks they are steering (M12), it has
# a closed form, and the real car reduces to it at small slip (M5, M9). The
# controller is designed against the ideal and then meets reality on the road.

import numpy as np
from scipy.linalg import solve_continuous_are

from control.allocation import allocate
from vehicle import params as p

CF = 2.0 * p.C_ALPHA_F   # axle cornering stiffness, N/rad
CR = 2.0 * p.C_ALPHA_R


def plant(u):
    """Bicycle model as dx/dt = A x + B Mz + Bd delta, with x = [v, r].

    v is lateral velocity (m/s), r is yaw rate (rad/s), Mz is the yaw moment
    the torque vectoring produces (Nm) and delta is the steer angle (rad).
    """
    a, b, m, izz = p.A, p.B, p.MASS, p.IZZ
    A = np.array([
        [-(CF + CR) / (m * u),            (b * CR - a * CF) / (m * u) - u],
        [(b * CR - a * CF) / (izz * u),   -(a * a * CF + b * b * CR) / (izz * u)],
    ])
    B = np.array([[0.0], [1.0 / izz]])
    Bd = np.array([[CF / m], [a * CF / izz]])
    return A, B, Bd


def steady_state(u, delta=1.0):
    """[v, r] the design model settles at, per radian of steer, with no Mz.

    Only here to be checked against the understeer gradient from M2 - if the
    design model does not reproduce the car's own handling, the gains are
    being designed for the wrong vehicle.
    """
    A, _, Bd = plant(u)
    return -np.linalg.solve(A, Bd).ravel() * delta


# Weights. Bryson's rule: penalise each state by one over the square of how
# much of it you are willing to tolerate, and the input the same way. That
# turns an arbitrary choice into an explicit statement about what "large"
# means for each quantity, which is at least a judgement you can defend.
V_MAX = 1.0        # m/s of lateral velocity before it bothers us
R_MAX = 0.03       # rad/s (1.7 deg/s) of yaw rate error before it bothers us
Z_MAX = 0.02       # rad of accumulated error before it bothers us
MZ_MAX = 10000.0   # Nm of yaw moment we are happy to spend
#
# The first guess at these was R_MAX = 0.15, which is 8.6 deg/s - and the
# solver duly returned gains that tracked to 4.6 deg/s rms, five times worse
# than the hand-tuned PI. Bryson's rule does not remove the judgement, it
# moves it somewhere you can see it: the mistake was not "the gain was too
# small", it was "I said 8.6 deg/s of error was acceptable".
#
# Tightening R_MAX further keeps improving tracking (0.15 deg/s rms at 0.01
# with MZ_MAX 12000) but the gains reach 1.2 million, which will amplify
# sensor noise. M17 is where that gets tested rather than guessed at.


def design(u, v_max=V_MAX, r_max=R_MAX, z_max=Z_MAX, mz_max=MZ_MAX):
    """Optimal gains at one speed, for the state [v, r - r_ref, integral].

    The integral is in here for the same reason the PI had one: without it a
    steady disturbance leaves a steady error, and at the limit the car is one
    long steady disturbance.
    """
    A, B, _ = plant(u)
    Aa = np.zeros((3, 3))
    Aa[:2, :2] = A
    Aa[2, 1] = 1.0            # d(integral)/dt = yaw rate error
    Ba = np.vstack((B, [[0.0]]))

    Q = np.diag([1.0 / v_max ** 2, 1.0 / r_max ** 2, 1.0 / z_max ** 2])
    R = np.array([[1.0 / mz_max ** 2]])

    P = solve_continuous_are(Aa, Ba, Q, R)
    return (np.linalg.solve(R, Ba.T @ P)).ravel()


def schedule(speeds, **kw):
    """Gains across a speed grid, for interpolating between."""
    return np.array([design(u, **kw) for u in speeds])


SPEED_GRID = np.array([5.0, 8.0, 11.0, 14.0, 17.0, 20.0, 24.0, 28.0, 33.0, 40.0])


class YawLQR:
    """Gain-scheduled LQR on [v, r - r_ref, integral of yaw error].

    The gains are computed once at a grid of speeds and interpolated in
    between. A linear model is only linear about an operating point, and
    speed is the operating point that matters here: the same car at 10 m/s
    and 30 m/s has different A matrices, different natural frequencies and
    different right answers.
    """

    n_states = 1

    def __init__(self, mu=p.MU, factor=1.2, max_moment=8000.0,
                 speeds=SPEED_GRID, allocator="naive", **weights):
        from control import reference
        self._reference = reference
        self.mu = mu
        self.factor = factor
        self.max_moment = max_moment
        self.allocator = allocator
        self.speeds = np.asarray(speeds, dtype=float)
        self.gains = schedule(self.speeds, **weights)

    def gain_at(self, u):
        u = float(np.clip(u, self.speeds[0], self.speeds[-1]))
        return np.array([np.interp(u, self.speeds, self.gains[:, i])
                         for i in range(self.gains.shape[1])])

    def __call__(self, t, x, delta, z, committed=None):
        u, v, r = x[0], x[1], x[2]
        r_ref = self._reference.yaw_rate(u, delta, self.mu, self.factor)
        err = float(r - r_ref)          # note the sign: the design model's
        k = self.gain_at(u)             # state, not the PI's error

        raw = -(k[0] * v + k[1] * err + k[2] * z[0])
        mz = float(np.clip(raw, -self.max_moment, self.max_moment))

        d_integral = 0.0 if (raw != mz and err * raw < 0) else err
        if committed is None:
            committed = np.zeros(4)
        torques = allocate(mz, x, delta, committed, self.mu, self.allocator)
        return torques, np.array([d_integral])