# Every number describing the car lives here. If a magic number turns up
# anywhere else in the project, it belongs in this file.
#
# Conventions are ISO 8855: x forward, y LEFT, z up, right-handed, seen from
# above.
#   r > 0      yaw rate CCW from above, i.e. the car is turning left
#   delta > 0  front wheels steered left
#   Fy > 0     tyre pushing the car towards its left
#   alpha > 0  tyre travelling right of where it points, so it pushes left
# Short version: left is positive for everything. When a sign looks wrong,
# check it against this before touching any physics.
#
# Careful: SAE J670 is the mirror image of this (y right, z down, yaw positive
# turning right). Check which one a paper uses before lifting equations.
#
# Wheel order is 0=FL, 1=FR, 2=RL, 3=RR everywhere in the project.
#
# The numbers are representative of a mid-size EV sedan with four independent
# motors, not taken from any one production car.

import numpy as np

FL, FR, RL, RR = 0, 1, 2, 3

G = 9.81            # m/s^2
RHO_AIR = 1.225     # kg/m^3
MU = 1.0            # dry asphalt

MASS = 1800.0       # kg
IZZ = 3000.0        # kg m^2, yaw inertia about the CG

A = 1.30            # m, CG to front axle
B = 1.55            # m, CG to rear axle
WHEELBASE = A + B
TRACK_F = 1.60      # m
TRACK_R = 1.60      # m
H_CG = 0.50         # m

# Body box, for working out whether a cone got hit. Measured from the CG.
VEHICLE_WIDTH = 1.85    # m, excluding mirrors, which is what ISO 3888 wants
FRONT_OVERHANG = 0.85   # m ahead of the front axle
REAR_OVERHANG = 1.00    # m behind the rear axle

# [x, y] of each wheel in the body frame, in wheel order. Fronts sit at +A and
# rears at -B: A and B are lengths, these are coordinates.
WHEEL_POS = np.array([
    [ A,  TRACK_F / 2.0],
    [ A, -TRACK_F / 2.0],
    [-B,  TRACK_R / 2.0],
    [-B, -TRACK_R / 2.0],
])

# Cornering stiffness per tyre, N/rad. The rears are wider so they're stiffer,
# which is what makes this car understeer rather than oversteer.
C_ALPHA_F = 55000.0
C_ALPHA_R = 65000.0
C_ALPHA = np.array([C_ALPHA_F, C_ALPHA_F, C_ALPHA_R, C_ALPHA_R])

# Longitudinal slip stiffness per tyre, N per unit slip ratio. Much steeper
# than the cornering stiffness: a tyre reaches its longitudinal peak at around
# 10% slip, where it takes 8 degrees of slip angle to reach the lateral one.
C_KAPPA = 80000.0

# Longitudinal slip stiffness per tyre, N per unit slip ratio. Much higher than
# the cornering stiffness: a tyre reaches its longitudinal peak at around 10%
# slip, where it needs 8 degrees of slip angle to reach the lateral one.
C_KAPPA = 80000.0

R_WHEEL = 0.33          # m, effective rolling radius
I_WHEEL = 1.2           # kg m^2 per wheel, including the rotor
T_MOTOR_MAX = 1000.0    # Nm at the wheel, after gearing

C_DRAG = 0.28
AREA_FRONT = 2.20       # m^2
F_ROLL = 0.012

ROLL_STIFF_FRONT = 0.55  # share of total roll stiffness at the front axle

# --- derived ---

WEIGHT = MASS * G
LOAD_F_STATIC = WEIGHT * B / WHEELBASE
LOAD_R_STATIC = WEIGHT * A / WHEELBASE

FZ_STATIC = np.array([
    LOAD_F_STATIC / 2.0,
    LOAD_F_STATIC / 2.0,
    LOAD_R_STATIC / 2.0,
    LOAD_R_STATIC / 2.0,
])

# Understeer gradient, rad/g. Positive means it understeers.
# M9 measures this off the skidpad sweep and has to land within 10% of it.
# Written down now, before any simulation exists, so the check stays honest.
K_US = LOAD_F_STATIC / (2.0 * C_ALPHA_F) - LOAD_R_STATIC / (2.0 * C_ALPHA_R)

# Speed at which an understeering car needs twice the low-speed steer angle for
# the same corner. Road cars sit around 80-150 km/h, so this is a cheap sanity
# check on the whole parameter set at once.
V_CHARACTERISTIC = np.sqrt(WHEELBASE * G / K_US)


if __name__ == "__main__":
    print(f"mass                  : {MASS:.0f} kg")
    print(f"wheelbase             : {WHEELBASE:.2f} m")
    print(f"weight distribution   : {100 * B / WHEELBASE:.1f} % front / "
          f"{100 * A / WHEELBASE:.1f} % rear")
    print(f"static load per tyre  : {FZ_STATIC[FL]:.0f} N front, "
          f"{FZ_STATIC[RL]:.0f} N rear")
    print(f"static loads sum to   : {FZ_STATIC.sum():.0f} N "
          f"(must equal {WEIGHT:.0f} N)")
    print(f"understeer gradient   : {np.degrees(K_US):.3f} deg/g")
    print(f"characteristic speed  : {V_CHARACTERISTIC:.1f} m/s "
          f"({3.6 * V_CHARACTERISTIC:.0f} km/h)")
    print(f"max long. accel       : {4 * T_MOTOR_MAX / R_WHEEL / WEIGHT:.2f} g "
          f"motor-limited, {MU:.2f} g grip-limited")