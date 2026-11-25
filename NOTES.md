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

## M5 2026-11-25
Loop closed. tires.py (Fy = C_alpha * alpha), model.py ties slip -> force ->
motion together. Car drives itself.
Step steer 1.72 deg @ 20 m/s: settled r within 0.05% of the bicycle formula.
Speed sweep 5-45 m/s: worst 0.38%, and the yaw gain peaks at 32.4 m/s vs the
33.2 m/s characteristic speed from params.py. Sim never computes K_US, so
that peak is an independent confirmation of it.
Car coasts (no drive force yet) so it bleeds ~2% speed per 6 s - compare
against the settled u, not the initial one.
Linear tyre is fiction above 5 deg slip: claims 2.9x mu*Fz at 14 deg.
Run with: python -m tests.test_linear_tyres
Next: M6, Pacejka. Give the tyre a limit.