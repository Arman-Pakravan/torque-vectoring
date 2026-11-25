# Tyre force.
#
# M5 version: lateral force is just proportional to slip angle. That is close
# to true for the first few degrees and badly wrong after that - a real tyre
# peaks somewhere around 5-10 deg and then gives back less, while this one
# keeps climbing forever. M6 replaces it with Pacejka.

from vehicle import params as p


def lateral(alpha):
    """Lateral force per tyre, N, in the wheel frame."""
    return p.C_ALPHA * alpha
