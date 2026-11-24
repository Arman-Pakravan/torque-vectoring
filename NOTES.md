## M0 — 2026-11-22
Setup done. Python 3.x, venv working, smoke test plots.
Next: M1, write the RK4 integrator and test it on a spring-mass system.

## M1 — 2026-11-22
RK4 integrator in vehicle/integrator.py, validated against the analytic
spring-mass solution. Max error 2.4e-8 m vs Euler's 0.21 m over 10 s.
Run with: python -m tests.test_integrator
Next: M2, vehicle parameters and sign conventions.