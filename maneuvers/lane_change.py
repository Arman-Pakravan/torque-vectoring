# ISO 3888-2, the obstacle avoidance test. Known to everyone as the moose test.
#
# Five sections over 61 m: a straight, a swerve, a straight in the next lane
# over, a swerve back, a straight. Section lengths are fixed by the standard;
# widths scale with the vehicle so a big car and a small one face the same
# difficulty. The lane offset is 3.5 m.
#
#       sec 1        sec 2        sec 3        sec 4        sec 5
#      (12 m)      (13.5 m)      (11 m)      (12.5 m)      (12 m)
#     ========                 ==========                ========
#                               offset 3.5 m
#
# Sections 2 and 4 have no cones - they are the room you get to make the move.
#
# Why bother with the standard instead of inventing a swerve: the dimensions
# are not arbitrary, they were chosen to be genuinely hard, and a result quoted
# against them can be compared with everyone else's.

import numpy as np

from vehicle import params as p

OFFSET = 3.5  # m, lateral displacement of the middle lane

# (start x, end x, lane width, centreline y). None width = no cones.
_B = p.VEHICLE_WIDTH
SECTIONS = (
    (0.0, 12.0, 1.1 * _B + 0.25, 0.0),
    (12.0, 25.5, None, None),
    (25.5, 36.5, _B + 1.0, OFFSET),
    (36.5, 49.0, None, None),
    (49.0, 61.0, max(1.3 * _B + 0.25, 3.0), 0.0),
)
LENGTH = SECTIONS[-1][1]


def _smoothstep(t):
    # Quintic, so curvature is continuous at the joins. A straight ramp would
    # ask the car for a step change in steering, which is not a lane change,
    # it is an impulse test.
    t = np.clip(t, 0.0, 1.0)
    return t * t * t * (t * (6.0 * t - 15.0) + 10.0)


# The swerves deliberately start before the cone-free gap and finish after it.
# Confining all 3.5 m of movement to the 13.5 m gap would need a 7.7 m radius,
# which is 1.9 g at 12 m/s on a car that has 0.89 - nobody could drive it. Real
# drivers use the width of the lanes, starting the move while still legally
# inside the entry lane, and so does this.
_INTO = (11.0, 27.0)
_BACK = (35.0, 51.0)


def path_y(x):
    """Centreline of the reference path, m. Accepts scalars or arrays.

    A guide, not the test. The cones decide pass or fail, exactly as they do
    on a real track, where a driver aims through the gaps rather than along a
    painted line.
    """
    x = np.asarray(x, dtype=float)
    into = _smoothstep((x - _INTO[0]) / (_INTO[1] - _INTO[0]))
    back = 1.0 - _smoothstep((x - _BACK[0]) / (_BACK[1] - _BACK[0]))
    return OFFSET * np.select(
        [x < _INTO[0], x < _INTO[1], x < _BACK[0], x < _BACK[1]],
        [0.0, into, 1.0, back],
        default=0.0,
    )


def path_demand(u):
    """Lateral acceleration, m/s^2, that following the reference exactly would
    take at speed u. Worth printing: it is usually more than the car has."""
    xs = np.linspace(0.0, LENGTH, 20001)
    ys = path_y(xs)
    return u * u * float(np.max(np.abs(np.gradient(np.gradient(ys, xs), xs))))


def corners(X, Y, psi):
    """The four corners of the body in world coordinates, (n, 4, 2)."""
    half = p.VEHICLE_WIDTH / 2.0
    nose = p.A + p.FRONT_OVERHANG
    tail = -(p.B + p.REAR_OVERHANG)
    box = np.array([[nose, half], [nose, -half], [tail, -half], [tail, half]])

    c, s = np.cos(psi), np.sin(psi)
    gx = np.outer(c, box[:, 0]) - np.outer(s, box[:, 1]) + np.asarray(X)[:, None]
    gy = np.outer(s, box[:, 0]) + np.outer(c, box[:, 1]) + np.asarray(Y)[:, None]
    return np.stack((gx, gy), axis=-1)


def cone_hits(X, Y, psi):
    """How far outside the cones the car got, per sample. Zero means clean.

    Checks all four corners of the body, not just the centre of gravity: the
    car yaws through the swerve, so its corners sweep wider than its middle,
    and that is exactly how cones get hit in real life.
    """
    pts = corners(X, Y, psi)
    worst = np.zeros(len(np.atleast_1d(X)))

    for x0, x1, width, centre in SECTIONS:
        if width is None:
            continue
        lo, hi = centre - width / 2.0, centre + width / 2.0
        inside = (pts[:, :, 0] >= x0) & (pts[:, :, 0] <= x1)
        over = np.maximum(pts[:, :, 1] - hi, lo - pts[:, :, 1])
        worst = np.maximum(worst, np.max(np.where(inside, over, -np.inf), axis=1))

    return np.maximum(worst, 0.0)


def clean(X, Y, psi):
    return float(np.max(cone_hits(X, Y, psi))) <= 0.0