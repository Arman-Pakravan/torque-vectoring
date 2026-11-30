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


MAX_STEER = np.radians(30.0)


def steer_for_radius(state, radius, integral, kp=0.30, ki=0.30):
    """Steer angle to hold a circle of a given radius. Returns (delta, error).

    Feedforward is the Ackermann angle L/R, which is all a car with weightless
    tyres would need. Everything the PI has to add on top of that is the
    understeer - which is the quantity the skidpad is there to measure, so the
    feedforward deliberately does NOT include any guess at it.
    """
    r_target = state[0] / radius
    err = r_target - state[2]
    delta = p.WHEELBASE / radius + kp * err + ki * integral
    return float(np.clip(delta, -MAX_STEER, MAX_STEER)), err


def pure_pursuit(state, path, lookahead_gain=0.20, lookahead_min=3.0):
    """Steer angle to follow a path y(x). Classic pure pursuit.

    Pick a point on the path some distance ahead, work out the arc that would
    take the car from where it is to that point, and steer to it. The lookahead
    grows with speed, because at 25 m/s a point 5 m ahead arrives in a fifth of
    a second and the car would twitch at it.

    Short lookahead means tight tracking and nervous steering. Long lookahead
    means smooth steering that cuts corners. The gain here is the only tuning
    in the whole driver and it is deliberately gentle.
    """
    X, Y, psi, u = state[3], state[4], state[5], state[0]
    ld = lookahead_gain * abs(u) + lookahead_min

    x_t = X + ld
    y_t = float(path(x_t))
    eta = np.arctan2(y_t - Y, x_t - X) - psi
    delta = np.arctan2(2.0 * p.WHEELBASE * np.sin(eta), ld)
    return float(np.clip(delta, -MAX_STEER, MAX_STEER))


def step(t, amplitude, t_start=0.5, rise=0.1):
    """Steer angle for a step input, ramped over `rise` so it is not an impulse."""
    return amplitude * float(np.clip((t - t_start) / rise, 0.0, 1.0))


def sine_dwell(t, amplitude, freq=0.7, dwell=0.5, t_start=0.5):
    """FMVSS 126 sine-with-dwell: 0.7 Hz sine, held for half a second at the
    second peak, then finished. The pause is what makes it hard - it gives the
    car time to build up sideslip before asking it to come back the other way,
    which is where a car without stability control spins."""
    tt = t - t_start
    if tt <= 0.0:
        return 0.0
    quarter_three = 0.75 / freq
    if tt < quarter_three:
        return amplitude * np.sin(2.0 * np.pi * freq * tt)
    if tt < quarter_three + dwell:
        return -amplitude
    if tt < 1.0 / freq + dwell:
        return amplitude * np.sin(2.0 * np.pi * freq * (tt - dwell))
    return 0.0   # one cycle and done; the car is left to settle or not
