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
FZ_MIN = 1.0  # N. Keeps B finite if a wheel ever goes light in M7.


def magic_formula(alpha, c_alpha, fz, mu=p.MU):
    """Lateral force, N. Works on scalars or arrays, broadcasting as usual."""
    d = mu * np.maximum(fz, FZ_MIN)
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