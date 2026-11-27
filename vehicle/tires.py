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


def magic_formula(alpha, c_alpha, fz, mu=p.MU):
    """Lateral force, N. Works on scalars or arrays, broadcasting as usual."""
    d = peak_force(fz, mu)
    b = c_alpha / (C_SHAPE * d)
    phi = b * alpha
    inner = phi - E_CURVE * (phi - np.arctan(phi))
    return d * np.sin(C_SHAPE * np.arctan(inner))


def lateral(alpha, fz=None):
    """All four tyres at once, in wheel order. M7 starts passing a live fz."""
    if fz is None:
        fz = p.FZ_STATIC
    return magic_formula(alpha, p.C_ALPHA, fz)


def linear(alpha):
    """The M5 model. Kept for comparison plots and nothing else."""
    return p.C_ALPHA * alpha