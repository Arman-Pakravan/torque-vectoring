# Inputs a driver supplies. M8 only needs the throttle half; M10 adds steering
# that follows a path.

import numpy as np

from vehicle import params as p

KP_SPEED = 20000.0  # Nm of total torque per m/s of error


def speed_hold(state, u_target, kp=KP_SPEED):
    """Equal torque to all four wheels, proportional on speed error.

    Not a contribution to the project's control work - it exists so a test can
    hold a speed while something else is being measured. Without it the car
    coasts, and past the grip limit the tyres scrub speed away so fast that
    nothing reaches steady state, which is what blocked a proper limit sweep in
    M6 and M7.
    """
    per_wheel = kp * (u_target - state[0]) / 4.0
    return np.clip(np.full(4, per_wheel), -p.T_MOTOR_MAX, p.T_MOTOR_MAX)