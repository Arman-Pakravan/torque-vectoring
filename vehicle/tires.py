# Tyre force.
#
# Pacejka's Magic Formula - an empirical curve fit, not derived from anything.
# It is what the industry actually uses because it matches measured rubber
# better than any physical model of comparable cost.
#
#   Fy = D sin(C arctan(B*a - E(B*a - arctan(B*a))))
#
#   D  peak force. Set to mu*Fz, so the tyre can never invent grip.
#   C  shape factor. Controls how far past the peak the curve falls away.
#   B  stiffness. Set from C_ALPHA so the slope at a=0 is the cornering
#      stiffness params.py already uses - the M5 linear model is the tangent
#      to this curve at the origin, which keeps the understeer gradient and
#      everything validated against it intact.
#   E  curvature. More negative pulls the peak towards smaller slip angles.
#
# C and E are chosen to put the peak at a realistic slip angle. They are not
# fitted to any particular measured tyre.

import numpy as np

from vehicle import params as p

C_SHAPE = 1.5
E_CURVE = -2.0

# Longitudinal shape. Sharper peak, reached at a smaller slip, which is how
# real tyres behave in that direction.
C_SHAPE_X = 1.65
E_CURVE_X = -1.0

FZ_MIN = 1.0  # N. Keeps B finite if a wheel ever goes light.

FZ_NOM = p.WEIGHT / 4.0   # N, average static load. Where mu is exactly MU.
LOAD_SENS = 0.85          # exponent below 1 = grip grows slower than load


def peak_force(fz, mu=p.MU):
    """What the tyre can actually deliver, N.

    mu*Fz would make grip proportional to load. Rubber does not work that way:
    press harder and you get back less than your money's worth. Double the
    load here and grip goes up 1.8x, not 2x. That is why shifting weight onto
    two wheels costs the car grip overall, and it is most of the reason cars
    handle the way they do.
    """
    fz = np.maximum(fz, FZ_MIN)
    return mu * FZ_NOM * (fz / FZ_NOM) ** LOAD_SENS


def magic_formula(slip, stiffness, fz, mu=p.MU, c_shape=C_SHAPE, e_curve=E_CURVE):
    """Force, N, from a slip quantity. Works on scalars or arrays.

    Used for both directions: pass a slip angle and C_ALPHA for lateral, or a
    slip ratio and C_KAPPA for longitudinal. B is built from the stiffness so
    the slope at zero slip is always that stiffness, whatever D does.
    """
    d = peak_force(fz, mu)
    b = stiffness / (c_shape * d)
    phi = b * slip
    inner = phi - e_curve * (phi - np.arctan(phi))
    return d * np.sin(c_shape * np.arctan(inner))


def lateral(alpha, fz=None, mu=p.MU):
    """All four tyres at once, in wheel order. M7 starts passing a live fz."""
    if fz is None:
        fz = p.FZ_STATIC
    return magic_formula(alpha, p.C_ALPHA, fz, mu)


def longitudinal(kappa, fz=None, mu=p.MU):
    """Drive and brake force per tyre, N. Same curve shape, steeper and with
    its peak at around 10% slip instead of 8 degrees of slip angle."""
    if fz is None:
        fz = p.FZ_STATIC
    return magic_formula(kappa, p.C_KAPPA, fz, mu,
                         c_shape=C_SHAPE_X, e_curve=E_CURVE_X)


def combined(alpha, kappa, fz=None, mu=p.MU):
    """Both forces at once, sharing one friction budget.

    A tyre has a single contact patch and one lot of grip to spend. Work out
    each direction on its own, then if the resultant asks for more than the
    tyre has, scale both down to fit. That is the friction circle, and it is
    why you cannot brake and corner at full force at the same time.

    Crude in one way worth knowing: below the limit the two directions here do
    not interact at all, where a real tyre loses a little lateral grip the
    moment you apply any drive. Good enough for the limit behaviour this
    project cares about, and bounded by construction.

    mu may be a scalar or four values, one per wheel. Four is how you get a
    mu-split surface: ice down one side of the car, dry tarmac down the other.
    """
    if fz is None:
        fz = p.FZ_STATIC
    fx = longitudinal(kappa, fz, mu)
    fy = lateral(alpha, fz, mu)

    budget = peak_force(fz, mu)
    asked = np.hypot(fx, fy)
    scale = np.minimum(1.0, budget / np.maximum(asked, 1e-9))
    return fx * scale, fy * scale


def linear(alpha):
    """The M5 model. Kept for comparison plots and nothing else."""
    return p.C_ALPHA * alpha