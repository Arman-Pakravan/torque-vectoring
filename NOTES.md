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





## M6 2026-11-26/27
Pacejka in vehicle/tires.py. D = mu*Fz so peak = available grip; B built from
C_ALPHA so the slope at zero slip is exactly the cornering stiffness, i.e. the
M5 linear model is the tangent at the origin. C = 1.5, E = -2.0 chosen to put
the peak at a sensible slip angle (front 8.6 deg, rear 6.1 deg), not fitted.
Low-g step steer still within 0.15% of the bicycle model, so M9 is unaffected.
Peak |ay| across 18 runs = 0.9956 g against a mu*g bound. M5 managed 1.24 g.
Coasting car now departs at ~7 deg of steer at 20 m/s - first time it can
lose control at all.
Careful: r*u is NOT lateral acceleration once the car stops settling. Use
dv + r*u. Proper constant-speed limit testing needs drive force, so M8.
Run with: python -m tests.test_pacejka
Next: M7, load transfer and load sensitivity.





## M7 2026-11-27
loads.py gives per-wheel Fz from ax and ay. tires.py gets load sensitivity:
peak grip goes as Fz^0.85, so double the load buys 1.80x the grip, not 2x.
That is why transfer costs grip at all.
model.py breaks the circular dependency (transfer <- accel <- force <- load)
with one pass at static load to estimate accel, then the real loads.
Results: at 0.8 g the outside front carries 7277 N vs 2327 N inside. Grip lost
to transfer is 0.27% at 0.3 g, 2.22% at 0.9 g. Limit falls 0.996 -> 0.974 g.
Front needs 54.4% of the force and has 53.7% of the grip -> limit understeer,
courtesy of ROLL_STIFF_FRONT = 0.55. Crossover to oversteer is at ~43%.
Linear region untouched because B*C*D = C_ALPHA whatever happens to D.

M7 fallout: two older tests broke.
test_pacejka asserted peak = mu*Fz, which was an M6 fact superseded by load
sensitivity. Updated to follow tires.peak_force.
test_linear_tyres swept speed at a fixed steer angle, so the fast points were
cornering at 0.67 g with 4 deg of slip and being compared against a
small-angle formula. Reworked to hold ay at 0.10 g, renamed
test_bicycle_model.py. Worst error went 0.38% -> 0.05%. The flaw was
invisible while the tyres were linear.
Run with: python -m tests.test_loads
Next: M8, wheel dynamics and drive torque.




## M8 2026-11-28
State is now 10: [u,v,r,X,Y,psi,w_FL,w_FR,w_RL,w_RR]. Inputs are a steer angle
and four torques, which is what a real four-motor car gives you.
tires.py gains longitudinal force (same Magic Formula, C_KAPPA = 80000, peak
at ~10% slip) and combined(), which scales both directions to fit one friction
circle. maneuvers/driver.py holds speed so tests can do constant-speed runs.
Wheel inertia acts as 44.1 kg of extra mass; ax = F/(m + 4I/R^2) to 0.1%.
Full torque gives 0.669 g vs 0.670 predicted - MOTOR limited, not grip
limited, exactly as params.py claimed in M2 from a totally different route.
Limit at a held 20 m/s is 0.887 g at 9.5 deg of steer, falling to 0.868 at
14 deg (terminal understeer). M7's 0.974 g assumed every tyre on its peak at
once; only the outside front actually gets there (88/100/97/86%). The stranded
grip on the other three is what torque vectoring is for.
Settling near the limit takes ~5 s vs 0.3 s in the linear region. 2.5 s runs
read the transient and overstated the limit by 0.05 g.
Wheel dynamics are STIFF: need dt = 0.001, stable down to ~3 m/s.
Run with: python -m tests.test_wheels
Next: M9, the validation gate - skidpad and the understeer gradient.





## M9 2026-11-28  *** VALIDATION GATE PASSED ***
Constant-radius skidpad, R = 50 m, eleven steady-state points.
maneuvers/skidpad.py runs it; driver.py gains steer_for_radius (PI on yaw
rate, feedforward is pure Ackermann L/R with NO understeer term, so the
measurement is not circular).
Ackermann intercept : 3.2634 deg vs 3.2659 hand  -> 0.07 %
Understeer gradient : 1.4753 deg/g vs 1.4522 hand -> 1.59 %   (gate was 10%)
Residual is the fit window, not error: fitting below 0.2 g gives 1.02%.
K_US is the ay->0 slope and any finite window catches some of the bend.
Local gradient is flat to ~0.5 g then goes 8x steeper - load transfer
compounding. A bicycle model predicts a straight line forever.
Limit 0.878 g vs M8's 0.887 g by a completely different method.
The plant is now validated. Anything odd from here is the controller.
Run with: python -m tests.test_skidpad
Next: M10, maneuver library and a path-following driver.





## M10 2026-11-28
maneuvers/lane_change.py has ISO 3888-2 (looked up, not remembered): 61 m,
sections 12/13.5/11/12.5/12, widths 1.1b+0.25 / b+1 / 1.3b+0.25 (min 3 m),
offset 3.5 m. With b = 1.85 that is 21.8 cm clearance each side in lane 1.
Cone check uses all four body corners - yaw makes them sweep wider than the CG.
driver.py gains pure_pursuit (lookahead 0.20u + 3.0), step and sine_dwell.
maneuvers/run.py is the single rig everything uses from here, with a
controller= hook for Phase 3.

Two bugs the plots caught:
 - first reference path crammed 3.5 m into the 13.5 m gap: 7.7 m radius, 1.9 g
   at 12 m/s on a 0.89 g car. Undrivable. Widened transitions to 16 m, starting
   inside the entry lane like a real driver. Still needs 1.16 g - the reference
   is a GUIDE, the cones are the test.
 - sine_dwell never stopped; FMVSS 126 is one cycle then done.

r*u is NOT lateral acceleration in a transient. Reported 6 g before the fix.
Third time this has bitten (M6, M8, M10). Use dv/dt + r*u.

Clean to 14.0 m/s (50 km/h), cone by 0.06 m at 16, by 1.02 m at 18.
Peak sideslip bottoms out at 14 m/s then climbs - earliest sign of trouble.
Run with: python -m tests.test_maneuvers
Next: M11, find the baseline car's real edge.






## M11 2026-11-30
mu is now an input to the tyre model and the plant, scalar or four values
(per-wheel, for the mu-split runs in M17).

*** BASELINE NUMBERS. Everything in Phase 3 is measured against these. ***
  ISO 3888-2 fastest clean entry speed
    mu 1.00 dry    15.61 m/s  (56.2 km/h)   <- THE headline number
    mu 0.80 damp   14.91
    mu 0.60 wet    13.66
    mu 0.50 greasy 12.48
    mu 0.35 snow    9.83
  FMVSS 126 at 80 km/h: dry PASSES at 3.5x and 6.5x; wet (mu 0.5) FAILS both
    stability criteria, 16.6 deg of sideslip.

Settled before measuring: at 15.91 m/s some tyre is at 99%+ of budget for 73%
of the course, so the CAR is the limit, not the pure-pursuit driver. If the
driver had been the limit, Phase 3 would be measuring nothing.
Peak ay in the manoeuvre is 0.796 g vs 0.887 g steady - a transient never
reaches the steady figure (rotating force vector, unsettled load transfer,
some budget spent holding speed).

Dry FMVSS pass is because the car understeers - the test catches spins and
ploughing is not spinning. Treat it as a GUARD for Phase 3, not a target.
Added the 1.83 m responsiveness criterion: without it a car passes the
stability ratios by not turning at all (mu 0.3, 6.5x did exactly that).

Bisections use dt = 0.002, verified identical to 0.001 and half the runtime.
Run with: python -m tests.test_baseline
Next: M12, reference yaw rate and the error signal. Phase 3 begins.




## M12 2026-12-01   Phase 3 begins
control/reference.py: the yaw rate the driver is asking for, clipped to what
the road can give. No controller yet.
The reference is deliberately the LINEAR car - a driver's mental model of a
car is linear, and the controller's job is to make the real one behave like
that model for as long as physics allows. Everything M6-M9 added (saturation,
load transfer, the gradient going 8x steeper) is the DISTURBANCE, not part of
the reference.
Clip: cap = factor * mu * g / u. At 20 m/s dry, 0.5 rad of steer asks for
148 deg/s and the road has 28. A controller chasing that saturates every tyre
and makes things worse. factor < 1 available since mu*g assumes every tyre on
its peak at once, which M8 showed never happens.

Tracking through ISO 3888-2:
  12.00 m/s clean  rms 3.39 deg/s  peak  8.05  clipped  0.0%
  15.61 m/s clean  rms 6.94 deg/s  peak 18.79  clipped 15.3%   <- M13's target
  17.10 m/s cones  rms 7.92 deg/s  peak 23.72  clipped 35.7%

Error is spread evenly, NOT concentrated at the exit (9.61 vs 9.10 deg/s over
the two swerves). Position error is the double integral of yaw error, so a
steady gap in rate becomes a growing gap in metres - which is why it is always
one of the last cones that gets hit.
Two metrics for Phase 3 now: max clean speed (coarse) and rms yaw error
(sensitive, moves first while tuning).
Run with: python -m tests.test_reference
Next: M13, PI controller and a naive torque split. First real result.






## M13 2026-12-01
control/pi.py: PI on yaw rate error with anti-windup. control/allocation.py:
naive left-right split, Mz = 2*t*T/R inverted. run.py now carries controller
states through the integrator (n_states attribute) - a PI accumulating on
every call would be wrong, RK4 evaluates the derivative 4x per step at four
different states.

RESULTS vs the M11 baseline:
  rms yaw error at 15.61 m/s : 6.94 -> 0.84 deg/s   (88 % better)
  peak yaw error             : 18.79 -> 2.15 deg/s
  fastest clean, dry         : 15.61 -> 16.55 m/s   (+6.0 %, 56.2 -> 59.6 km/h)
  fastest clean, wet         : 13.66 -> 13.97 m/s   (+2.3 %)
  FMVSS 126 wet 3.5x and 6.5x: FAIL unstable -> PASS
  sideslip, wet 3.5x         : 16.6 -> 3.7 deg
FMVSS was meant to be a guard for Phase 3; the controller fixed it instead.
The car now passes the regulation that made ESC mandatory in the US, and
without the controller it does not.

Gains: kp = 150000, ki = 300000 Nm per (rad/s). Loop time constant Izz/kp is
about 20 ms, well inside the car's own ~300 ms yaw response.

Tuning finding worth keeping. At factor = 1.0 the controller is so obedient it
FAILS FMVSS on RESPONSIVENESS (1.71 m vs the 1.83 m minimum) - stable, but too
slow to get out of the way. Cause: mu*g/u is the STEADY-STATE yaw rate limit,
and in a transient the car can carry more without running out of grip, because
ay = dv/dt + r*u and not r*u alone. Trade-off:
  factor   dry m/s   FMVSS wet 3.5x
   1.0      16.47    1.71 m / 1.7 deg / unresponsive
   1.2      16.55    1.87 m / 3.7 deg / PASS      <- chosen, least sideslip
   1.4      16.55    1.97 m / 6.3 deg / PASS
   1.6      16.55    2.03 m / 8.8 deg / PASS

Why only +6 % on the lane change: peak vectoring demand is 825 Nm of the 1000
available, so the MOTORS are not the limit. The torque is not turning into
force, because at the limit the outside wheels have already spent their grip
laterally and have nothing left for a longitudinal demand. The naive split
does not know that - it just asks all four wheels for the same magnitude.
That is exactly M15's job.

Plot trap, applies to every before/after figure from here (M14, M15, M16 all
produce one). The driver is closed loop, so the controlled car takes a
different line, sees different steer angles, and is therefore asked for a
DIFFERENT reference. Drawing one reference against both runs' actuals makes
the controller look like it is missing a target that was never set for it.
Each run must be plotted against its own reference.

Run with: python -m tests.test_pi
Next: M14, gain-scheduled LQR.






## M14 2026-12-02
control/lqr.py: gain-scheduled LQR on [v, r - r_ref, integral], designed
against the linear bicycle model with a yaw moment input, scheduled over
5-40 m/s and interpolated.

Design-model checks:
  steady-state yaw gain matches the M2 hand calc and the M9 skidpad to 0.000%
  integral gain = sqrt(Qz/R) = 500000 exactly, at every speed
  all closed-loop poles real and stable, slowest -1.39 /s
  gain spread over 5-40 m/s: lateral velocity 34x, yaw rate 1.29x, integral 1x
  -> scheduling matters for the SIDESLIP feedback, not the yaw feedback.
     Sideslip is the part of the car that changes most with speed; it even
     changes sign.

Tracking at 15.61 m/s: bare 6.94 -> PI 0.84 -> LQR 0.49 deg/s rms.
42% better than the hand-tuned PI, with nothing tuned by hand.

Weights mistake worth keeping: first attempt used R_MAX = 0.15 rad/s, which
is 8.6 deg/s of yaw error declared acceptable. Got gains that tracked to 4.55
rms, five times worse than the PI. Bryson's rule does not remove the
judgement, it moves it somewhere visible - the diagnosis was "I said 8.6
deg/s was fine", not "the gain was too small".

*** THE FINDING ***
PI 16.50 m/s, LQR 16.50 m/s. Identical, despite LQR tracking twice as well.
Gave the LQR more authority:
  max_moment  4000 -> 16.50 m/s (412 Nm/wheel)
  max_moment  8000 -> 16.50 m/s (825)
  max_moment 16000 -> 16.41 m/s (1451, more than the motors have)
  max_moment 30000 -> 16.41 m/s (1451)
Quadrupling it changes nothing. The bottleneck is not the control law, not
the moment limit, not the motors. The torque is not becoming FORCE: at the
limit the outside tyres have spent their grip laterally and a longitudinal
demand on a saturated tyre is scaled straight back out by the friction
circle. +5.7% is close to the ceiling for ANY control law on this allocator.
That is M15.

Run with: python -m tests.test_lqr
Next: M15, control allocation under constraints. The one that should matter.






## M15 2026-12-03
control/allocation.py: constrained allocator. Minimises sum of
(Fx_i/headroom_i)^2 subject to producing the moment and leaving net thrust
alone. Headroom = min(friction circle sqrt(D^2 - Fy^2), motor minus what the
speed hold already committed). Weighted least-norm with pinned-wheel
redistribution, hand-rolled 2x2 - a QP solver would be 10x slower and this
runs 4x per timestep.
Falls back to the naive split exactly when nothing is saturated. In a corner
it chooses to BRAKE THE INSIDE wheels rather than drive the saturated outside
ones, which is what brake-based ESC does. That came out of the weighting, it
was not programmed.
model.py now exposes tire_state() so the allocator can read loads and lateral
forces. Honest caveat: a real car estimates these, it does not know them.
run.py passes the speed-hold torque to the controller as `committed`.

*** CORRECTION TO M14 ***
M14 inferred from the moment sweep that the allocator was the bottleneck.
Built it, tested it, and on dry tarmac the inference is WRONG: +0.4 %.
Reason: mean grip used per wheel on dry is [0.78 0.79 0.80 0.81] and all four
are above 95 % at once 0 % of the course. One wheel is usually maxed but a
different one each time - there is no persistently starved wheel to rescue.
M14's measurement was consistent with the explanation but did not establish
it, and I over-read it.

Where it IS right - the benefit scales inversely with grip:
  mu 1.00  naive 16.50 -> constrained 16.56  (+0.4 %)
  mu 0.40  naive 10.58 -> constrained 11.20  (+5.9 %)

*** THE RESULT ***
mu-split, left dry right icy [1.0, 0.35, 1.0, 0.35]:
  no controller   13.31 m/s
  LQR naive       12.88 m/s   <- WORSE THAN NO CONTROLLER
  LQR constrained 13.50 m/s
The naive allocator commands the icy wheels torque they cannot deliver, so
the moment that appears is not the one asked for and the controller fights
its own actuator for the whole manoeuvre. Without constrained allocation the
controller is worse than useless on the surface where it is needed most.

Run with: python -m tests.test_allocation
Next: M16, sliding mode.






## M16 2026-12-04
control/smc.py: integral sliding mode. s = e + lam*integral(e), equivalent
control from the bicycle model plus a switching term. Two new files, nothing
existing touched.

Verified against closed form on the design model: reaching time 0.1118 s vs
|s0|*Izz/k = 0.1125 s, and decay after reaching 6.025 /s vs lam = 6.000.
Finite-time reaching, as advertised.

Dry, u = 15.61, naive allocation: bare 6.94, PI 0.84, LQR 0.49, SMC 0.06
deg/s rms. NOT a win for sliding mode as such - the SMC has an Izz*rdot_ref
feedforward and the LQR has none. Same feedforward on the LQR would close
most of it.

Chattering: sign(s) gives 345 reversals/s and 2,689,534 Nm/s of command
travel. tanh(s/0.01) gives 2.2 and 9,843 - 273x less actuator work for
0.06 deg/s of tracking. Error band is linear in phi over a 25x range
(6.3 to 6.4 deg/s per unit phi), which is what the theory predicts.

*** THE SNOW FAILURE ***
mu = 0.4, u = 10.4: bare 3.23, LQR 1.22, SMC 29.17 deg/s and into the cones.
WORSE THAN NO CONTROLLER. Cause: a linear tyre has no friction limit. At
35.8 deg of slip the model claims 68.7 kN from an axle that has 3.8 kN at
mu = 0.4 - out by 18x. The equivalent control spent everything cancelling a
yaw acceleration that was not happening: peak demand 105,582 Nm against an
8000 Nm limit, on the stop 71% of the run.
Fix: cap the model's forces at mu*Fz. 29.17 -> 1.91 deg/s, saturation
71% -> 2.3%, clean. Dry unchanged (0.12 -> 0.08): the cap only bites where
the model lied.
LESSON: sliding mode is robust to BOUNDED uncertainty. An unbounded model is
not covered by any finite switching gain - the guarantee was never in force.

Checked the obvious rival explanation and it failed: with the model bounded,
dropping k_switch 80x (4000 -> 50) degrades tracking smoothly and stays
clean. No cliff. The cliff was the model, not the gain.

*** WRONG MU, WHICH IS WHAT THE MILESTONE WAS FOR ***
road mu = 0.4, u = 10.4, constrained allocation:
             believes 0.28   believes 0.40   believes 0.52
  PI            3.33 ok         1.36 ok      9.01 CONES
  LQR           3.62 ok         1.22 ok         2.27 ok
  SMC           3.13 ok         1.91 ok     13.11 CONES
The LQR survives a 30% overestimate and the SMC does not. The controller
with the robustness theorem loses to the one with no robustness claim.
Same cause: sliding mode is robust to the PLANT differing from the model,
not to the REFERENCE being impossible. A wrong target is not a disturbance.
The equivalent control inverts the model to deliver rdot_ref exactly, so the
harder the reference is to reach the harder it pulls; the LQR is bounded-gain
state feedback and simply gives up.
Possible second factor: the LQR's lateral-velocity term as a sideslip damper.
UNTESTED - M17.

Speed, constrained allocation:
  dry  LQR 16.55  SMC 16.39
  snow LQR 11.23  SMC 11.16
8x the tracking accuracy on dry and none of it in lap time. Third milestone
agreeing: grip-limited, not control-limited.

Run with: python -m tests.test_smc
Next: the fault-injection pass, then M17.





## Fault injection  2026-12-04 / 12-05 / 12-06
tests/fault_injection.py: 9 injected faults x 10 validation tests, each run
in a subprocess with the fault monkeypatched in before import. Controller
tests excluded - they measure control laws against the model, so a broken
model moves their reference.

Two predictions written down before the first run:
  IZZ_20_PERCENT uncaught   : RIGHT. 0/10. No steady state in this project
                              contains Izz, and every gate here is steady
                              state.
  LOAD_SENSITIVITY_OFF      : WRONG, usefully. test_pacejka DID miss it, for
    uncaught                  exactly the predicted reason - it checks the
                              code against the same constant the code uses.
                              test_loads caught it with
                                assert ay_max < p.MU * p.G
                              which never mentions the exponent. It asserts
                              a CONSEQUENCE, and a consequence cannot be
                              satisfied by definition.

THE RULE THIS PRODUCED: assertions about physical consequences catch faults.
Assertions comparing the code against the code's own constants do not. The
M7 Pacejka fix introduced exactly that tautology and it was never revisited.

*** THE HARNESS WAS WRONG BEFORE THE RESULT WAS RIGHT ***
The first matrix did not reproduce. Machine A with --jobs 2 said 7/9 caught.
Machine B with --jobs 8 said 8/9. Three rows differed and every disagreement
went the same way - the loaded machine saw a catch where the quiet one saw a
miss:
  LATERAL_TRANSFER_SIGN  2/10 -> 4/10
  ROLL_SPLIT_IGNORED     0/10 -> 3/10
  WHEEL_INERTIA_TENTH    3/10 -> 5/10
All seven disputed cells were in the five SLOW tests. Not one of the five
fast tests disagreed.

Cause, in my own harness: run_one() worked out WHETHER a test failed and
threw away HOW. A fired assertion and a timeout came back as the same X.
Machine B runs those five tests in 831 s serially against machine A's 177 s,
so test_skidpad takes ~275 s there uncontended against a 420 s wall - eight
jobs on eight cores clears it. test_integrator at 4 s would need a 100x
slowdown, which is why no fast test ever moved.

So the matrix was reporting a property of the machine mixed in with a
property of the suite. Same class of failure this whole exercise exists to
find, in the instrument rather than the thing being measured.

Fixed: cells read A (assertion) / E (crash) / T (did not finish) / . (miss).
T is NOT scored as a catch, it is reported separately. --jobs defaults to
half the cores with a warning above that. Cells running >3x their unloaded
control time are flagged. Added --only and --tests to re-run a slice.

RESOLVED - both machines, serial, agree cell for cell:
  LATERAL_TRANSFER_SIGN   .  .  A  .  .    1/5
  ROLL_SPLIT_IGNORED      .  .  .  .  .    0/5
  WHEEL_INERTIA_TENTH     .  A  .  A  .    2/5
No T anywhere, no machine-dependent assertion. All seven were timeouts.

CONFIRMED RESULT: 7/9 caught.
BLIND SPOTS:  ROLL_SPLIT_IGNORED 0/10, IZZ_20_PERCENT 0/10
NEAR-BLIND:   LOAD_SENSITIVITY_OFF 1/10, LATERAL_TRANSFER_SIGN 2/10
              Reversing lateral transfer is invisible to test_skidpad, which
              fits K_US at low ay where transfer is small. Same reason
              ROLL_SPLIT hides.

Caveats for the report: test_integrator scores 0/9 and that is CORRECT - it
tests RK4 against an analytic spring-mass. And 3 catches are incidental -
WHEEL_INERTIA_TENTH was caught by test_reference's "tracking gets worse with
speed" monotonicity check, which was not looking for it. Incidental catches
are luck, not coverage.

OPEN: neither blind spot is closed, and the reason is structural. Both
faults change a PARAMETER. Any prediction to check the car against - the
bicycle model's yaw natural frequency for Izz, the expected axle load split
for the roll distribution - reads the same constant the fault changed, so
the fault moves both sides and the assertion still holds. A wrong parameter
can only be caught against a number from OUTSIDE the model: a hardcoded
anchor from a hand calculation, or a measurement. Listed as open work.

Run with: python -m tests.fault_injection --jobs 1 --only A,B --tests X,Y
Next: M17.





## M17 2026-12-06
control/sensors.py: Sensed wraps any controller unmodified. Gyro noise
(0.3 deg/s 1-sigma), gyro bias (1.0 deg/s), 20 ms first-order actuator lag,
optional removal of lateral velocity. Noise pre-generated on a 100 Hz grid
with a seeded RNG and interpolated - RK4 evaluates 4x per step and those 4
must see one consistent signal, and a run that cannot be repeated cannot be
compared. tau=None bypasses the lag; the first version used tau=1e-6 as a
stand-in and made the lag stiffer than the timestep -> NaN. Now raises below
5 ms.

*** THE RANKING WAS AN ARTEFACT OF PERFECT SENSORS ***
dry, u=15.61:      perfect  noise   bias    lag   all
  PI                 0.84   0.84   1.29   0.85   1.30
  LQR                0.49   0.52   1.10   0.50   1.12
  SMC                0.06   0.21   1.00   0.10   1.03
spread across controllers: 13.1x perfect -> 1.3x with a real gyro.
It is the BIAS, not noise (+0.00 to +0.14) or lag (+0.01 to +0.03). Bias
contributes +0.45 to +0.94. A controller drives MEASURED yaw rate onto the
reference, leaving TRUE yaw rate one bias away forever. No control law beats
it - the error it minimises is the wrong error.

CORRECTION TO M16 (boundary layer): M16 concluded thinner is strictly better
down to phi=0.002. With noise:
  phi 0.002 (0.4 sigma): 0.01 -> 0.24 deg/s (19.1x)
  phi 0.050 (9.5 sigma): 0.32 -> 0.34 deg/s ( 1.1x)
Tuning below the sensor's noise floor buys nothing. M16 holds only above it.

M16 HYPOTHESIS REFUTED: the LQR's wrong-mu robustness does NOT come from its
lateral-velocity term. Removing v helps slightly (0.49->0.44 dry,
2.27->1.49 snow). CAVEAT IN THE FILE: v=0 is a crude stand-in for a bad
estimator and swept estimator error is non-monotone (small helps, large
hurts). Why they are better without v is NOT established.

*** THE RESULT ***
road mu=0.40, u=10.4, 4 seeds, ONLY the noise seed differs:
              believes 0.40 (right)      believes 0.52 (+30%)
  PI      1.32- 1.43 (1.1x) 4/4 clean   1.34-11.34 (8.4x) 3/4 clean
  LQR     1.17- 1.28 (1.1x) 4/4 clean   2.16- 7.70 (3.6x) 4/4 clean
  SMC     1.89- 2.15 (1.1x) 4/4 clean   9.75-14.65 (1.5x) 0/4 clean
Right mu: reproducible to 1.1x. Wrong mu: the PI swings 8.4x and FLIPS
between clearing the cones and hitting them on sensor noise alone.
A wrong friction estimate makes the car UNPREDICTABLE, which is worse than
reliably mediocre.

M16's qualitative verdict HOLDS (SMC 0/4, LQR 4/4). M16's NUMBERS do not -
it printed LQR 2.27 as a property of the controller; the range is 2.16-7.70.
M16's PI figure of 9.01/CONES was the unlucky draw: 3/4 clean here.
Single runs at that operating point are not measurements. Ensembles from
here on.

Run with: python -m tests.test_robustness
Next: M18, run_all.py and the lane-change animation.






## M18 2026-12-06
run_all.py (repo root) + maneuvers/animate.py. Seven figures and a GIF into
figures/. 648 s end to end. --only N,M for sections, --no-gif, --list.

Rule: every figure regenerates from live simulation, same simulate() and
same timestep as the tests. Nothing cached, nothing hardcoded. The tyre
panels tile the sweep to (N,4) so tires.combined broadcasts and column 0 is
a real tyre - re-deriving the curve in plotting code would let the figure
and the model drift apart.
Deliberately does NOT re-run the test suite: most test simulations exist to
support an assertion, not to draw anything. Correctness in tests, pictures
here.

*** FIG 5 CAUGHT A REAL THING ***
First draft left the controller on its default mu=1.0 and the constrained
allocator came out WORST, contradicting M15. Not a regression - M15 passes
mu=0.35, the icy value. Kept both as bars:
  no controller                 13.31 m/s
  naive split (believes 0.35)   12.88 m/s
  constrained (believes 0.35)   13.50 m/s
  constrained (believes 1.00)   12.69 m/s  <- worst of the four
A constrained allocator is only as good as its grip estimate. Told the road
is dry it hands torque to wheels that have none - the naive failure with
extra steps. Ties M15 to M17's wrong-mu result. Figure asserts all three
relations so it cannot drift from the claim.

BUG CAUGHT BY ABSURDITY: p.K_US is stored in rad/g. Compared a degrees
figure against it and got a 5761% error. Correct answer 2.22%.

HONEST PANEL: combined-slip shows vertical runs, not a friction ellipse.
That IS the model - tires.combined computes each direction independently and
couples them only when the circle binds, as its own docstring says. Titled
"independent until the circle binds (a known simplification)" rather than
smoothed over.

ANIMATION: two cars at 16.5 m/s, between the bare car's 15.61 limit (M11)
and the controlled car's 16.56 (M15), so the margin shown is real. Stacked
lanes, not overlaid - both follow the same reference and overlay as one car.
The red X marks the offending BODY CORNER at the moment it crossed a gate,
not the CG: the car yaws through the swerve so the striking corner is metres
from the centre. 130 frames, 2.9 MB. run_all.py asserts the bare car hits
and the controlled one does not, so the GIF cannot stop matching its caption.

Run with: python run_all.py
Next: M19, README and report.


## M19 2026-12-07/08
README.md at the repo root, plus cleanup. Deleted smoke_test.py, the M0
scaffold, dead since week one.

*** A WRONG NUMBER IN MY OWN DRAFT ***
First version of the headline table claimed the controller bought +14% on
snow: 9.83 -> 11.23 m/s. Those are two different surfaces. 9.83 is the bare
car at mu=0.35 (M11) and 11.23 is the controlled car at mu=0.40 (M16).
Measured the missing number: bare car at mu=0.40 is 10.84 m/s, so the real
gain is +3.6%, not +14%.
Caught by noticing the comparison, not by anything failing. No test covers
the README, which is the point - prose is the least verified artifact in the
repo and the easiest place to overstate a result.

That correction forced a better headline. The old draft apologised for the
speed numbers before anyone had attacked them. The speed gains ARE small and
that is a RESULT: the course is grip-limited, not control-limited, which M14,
M15 and M16 each concluded independently. Reordered the table to lead with
what the controller actually buys - an order of magnitude of tracking
accuracy and a failed FMVSS 126 run turning into a passed one.

STRUCTURE: GIF, headline numbers, block diagram, model, validation,
controllers, then the three results worth reading. Two sections most
portfolio READMEs do not have - "Where I was wrong" (five documented
self-corrections with the measurement that forced each) and "Testing the
tests" (the fault injection, including that the harness had the same class
of bug it was built to find).

Benchmarked against my banking-fraud-pipeline README as a bar. Took the
block diagram and the stack table from it. Did NOT take CI: that repo's
thesis was that the engineering IS the deliverable, so a green badge carried
weight there. Here the deliverable is the physics, and the controller tests
are too slow to gate a push without carving out the interesting half. A
badge proving 10 of 16 test files pass is a weak version of someone else's
strength.
Mermaid block diagram renders natively on GitHub. Verified.

GITIGNORE BUG: .gitignore line 3 was `figures/`, written at M0 when figures
were scratch output. They are deliverables now. Every image in the README
rendered as a broken icon on the first push. Removed the line and committed
the eight files, 3.5 MB, mostly the GIF.

Rewrote once for voice: cut 39 em-dashes to 0, added first person, dropped
the aphorism that was closing every section.

STILL OPEN: the hand-drawn ISO 8855 sign-conventions sketch, deferred from
M2 to this milestone and still not done. Goes in docs/ and into the model
section when it exists.



## M20 2026-12-10
control/observer.py: four observers behind one interface. Kinematic
(integrate a_y - r*u), model (steady-state identity), fused complementary
filter with accelerometer bias as a state, plus true/zero reference cases.
sensors.py gains a lateral accelerometer and carries observer states.
Accelerometer identity verified to 1e-9: it reads Fy/m = vdot + r*u.

OPEN-LOOP rms error in v [m/s]:
                 zero   kinematic   model   fused
  dry  15.61    0.187      0.529    0.190   0.119
  snow 10.40    0.161      0.371    0.248   0.186

1. Kinematic is WORSE THAN ASSUMING ZERO. Dominant drift is not the
   accelerometer bias (0.10 m/s^2) but the gyro bias through r*u (0.27).
2. Model looks worthless on dry and is not broken: zero-sideslip speed is
   15.67 m/s and the lane change runs at 15.61, 0.4% away. The model
   correctly says v~0 there and so does doing nothing. The manoeuvre used
   since M10 is the worst possible speed for testing a sideslip estimator.
3. Fused: -36% on dry, +16% WORSE on snow. The model term is a linear
   steady-state identity and the rear tyres are saturated. Third time a
   linear tyre model has failed exactly where it matters: M16, M17, M20.

*** CLOSED LOOP, snow, 4 seeds ***
  LQR true  1.20 1.17 1.28 1.19   4/4   1.1x
  LQR zero  0.98 0.97 1.02 1.02   4/4   1.0x
  LQR fused 1.11 0.94 0.97 1.00   4/4   1.2x
  SMC true  2.15 1.89 1.89 2.11   4/4   1.1x
  SMC zero  1.65 1.60 1.83 1.73   4/4   1.1x
  SMC fused 13.13! 1.03 1.28 1.43 3/4  12.8x
The estimate makes the SMC better than either alternative on 3 seeds of 4
(median 1.35 vs 1.69 zero, 2.00 true) and puts the fourth into the cones.
BETTER MEDIAN, NEW TAIL. Wrong trade for a safety function. 4 seeds cannot
size the tail and the test says so. The LQR does not do this.

A single run would have shown "estimator is great" or "estimator is broken"
depending on the seed. M17 is the only reason ensembles were run.

Run with: python -m tests.test_observer