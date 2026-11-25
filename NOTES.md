## M0 2026-11-22
Setup done. Python 3.x, venv working, smoke test plots.
Next: M1, write the RK4 integrator and test it on a spring-mass system.

## M1 2026-11-22
RK4 integrator in vehicle/integrator.py, validated against the analytic
spring-mass solution. Max error 2.4e-8 m vs Euler's 0.21 m over 10 s.
Run with: python -m tests.test_integrator
Next: M2, vehicle parameters and sign conventions.

## M2 2026-11-23
Vehicle params in vehicle/params.py. Mid-size EV sedan, 1800 kg, 2.85 m WB.
ISO 8855 conventions: x fwd, y LEFT, z up, left is positive for everything.
Hand-calculated understeer gradient = 1.452 deg/g  <-- M9 must reproduce this.
Run with: python -m vehicle.params
Next: M3, chassis equations driven by fake tyre forces.

## M3 2026-11-23
Chassis in vehicle/chassis.py. State is [u, v, r, X, Y, psi].
Six sign cases pass; moment arms recovered exactly (0.80 = t/2, 1.30 = a,
1.55 = b), so geometry is verified too, not just signs.
Run with: python -m tests.test_chassis
Next: M4, slip angles and slip ratios - pure geometry, no forces.

## M4 2026-11-25
Slip geometry in vehicle/kinematics.py. Exact checks: steer-only gives front
alpha = delta; 10% overspeed gives kappa = 0.1; locked gives -1.
Yaw-only puts front and rear alpha on opposite signs - the car's natural yaw
damping. Would catch a WHEEL_POS sign error.
Run with: python -m tests.test_kinematics
Next: M5, linear tyres. First milestone where the car drives itself.