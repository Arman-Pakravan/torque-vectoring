# Torque Vectoring Yaw Control

A four-wheel nonlinear vehicle model and three yaw-rate controllers, validated
against ISO 3888-2 and FMVSS 126. Built from scratch in Python. No vehicle
dynamics library, no control toolbox.

![Double lane change, with and without torque vectoring](figures/lane_change.gif)

Same car, same corner, same entry speed. The bottom one has torque vectoring.

I built the car before I built any controller, because a control law tuned on a
model nobody checked is just a number generator. The model reproduces a
hand-calculated understeer gradient to within 2.2%. Only then did the
controllers go on.

Then I attached a realistic gyro, and most of what I thought I had measured
turned out to be the sensor.

---

## Headline numbers

| | |
|---|---|
| Yaw rate tracking error, rms | **6.94 → 0.49 °/s** |
| FMVSS 126 sine-with-dwell on wet | **fail → pass**, peak sideslip 16.6° → 3.7° |
| Fastest clean ISO 3888-2, dry | 15.61 → **16.55 m/s** (+6.0%) |
| Fastest clean, μ = 0.40 snow | 10.84 → **11.23 m/s** (+3.6%) |
| Understeer gradient vs hand calculation | **within 2.2%** |
| Injected faults caught by the test suite | **7 of 9** |
| Controller spread, perfect sensors vs real gyro | **13.1× → 1.3×** |
| Sideslip estimate vs assuming none, dry | **0.187 → 0.119 m/s** rms |

The speed gains are small, and that is a result rather than a disappointment.
This course is limited by the grip available, not by how well yaw rate is held.
Three separate milestones landed on that from different directions before I
believed it. What the controller actually buys is an order of magnitude in
tracking accuracy and a failed safety standard turning into a passed one.

---

## The loop

```mermaid
flowchart LR
    COURSE[("ISO 3888-2<br/>cone course")] --> DRIVER
    DRIVER["<b>Driver</b><br/>pure pursuit<br/>+ speed hold"]

    subgraph CONTROL["control/"]
        REF["<b>reference</b><br/>bicycle yaw gain,<br/>clipped at the<br/>friction limit"]
        LAW["<b>control law</b><br/>PI · LQR ·<br/>sliding mode"]
        ALLOC["<b>allocation</b><br/>naive split, or<br/>constrained<br/>least-norm"]
    end

    ACT["<b>actuators</b><br/>four motors,<br/>20 ms lag"]

    subgraph VEHICLE["vehicle/"]
        TYRES["<b>tyres</b><br/>Pacejka, load transfer,<br/>friction circle"]
        CHASSIS["<b>chassis</b><br/>3-DOF planar<br/>+ 4 wheel speeds<br/>RK4 at 1 kHz"]
    end

    SENSE["<b>sensors</b><br/>gyro noise + bias<br/>lateral velocity:<br/>no sensor exists"]

    DRIVER -->|steer angle| REF
    DRIVER -->|steer angle| TYRES
    REF -->|target yaw rate| LAW
    LAW -->|yaw moment| ALLOC
    ALLOC -->|four torques| ACT
    ACT --> TYRES
    TYRES -->|forces| CHASSIS
    CHASSIS --> SENSE
    SENSE -->|measured yaw rate| LAW
    CHASSIS -.->|position| DRIVER
```

The driver is its own closed loop: pure pursuit steering toward the course,
with a separate speed hold. Nothing here replays a recorded steer input. The
controller has to work against a driver that reacts to whatever the car
actually does, which is a harder test than a fixed steer profile and the reason
several of the results below are messier than they would otherwise be.

---

## The model

Ten states. A 3-DOF planar chassis plus four wheel speeds, integrated with
fixed-step RK4 at 1 kHz.

Tyres are the Pacejka Magic Formula, with the stiffness factor built so the
slope at the origin comes out exactly equal to the cornering stiffness.
Combined slip goes through a friction circle. Load sensitivity uses an exponent
of 0.85, so grip grows more slowly than load, which is *why* weight transfer
costs a car grip rather than just an assertion that it does.

Load transfer is longitudinal and lateral, with the lateral part split front to
rear by roll stiffness distribution. Sign conventions are ISO 8855 throughout.

![Tyre model](figures/02_tyres.png)

The right-hand panel is unflattering on purpose. This model computes
longitudinal and lateral force separately and only couples them once the
friction circle binds, so below the limit drive force costs no lateral force at
all. A real tyre starts giving up grip the moment you apply any drive. I left
the panel in and labelled it rather than cropping to something prettier.

---

## Validation

A simulation that produces plausible numbers is worth nothing. The gate here is
the understeer gradient, which you can derive by hand from geometry and
cornering stiffnesses and then measure off the four-wheel model on a 50 m
skidpad.

![Skidpad validation](figures/03_validation.png)

**Understeer gradient within 2.2%. Ackermann intercept within 0.13%.** The hand
calculation shares no code with the simulation.

The hollow points are excluded deliberately. `δ = L/R + K·a_y/g` falls out of
linear tyres, so fitting through the nonlinear bend near the limit would report
a gradient the car only has when it is nearly sliding.

Sixteen test files behind that, each checking something against a closed form
or an independent calculation rather than against the code's own constants.
That distinction turns out to matter a lot, and there is a section on it below.

---

## The controllers

| | approach | tracking error, perfect sensors |
|---|---|---|
| PI | yaw rate error to yaw moment, with anti-windup | 0.84 °/s |
| LQR | gain-scheduled over speed, solved from the algebraic Riccati equation | 0.49 °/s |
| Sliding mode | integral sliding surface, `tanh` boundary layer | 0.06 °/s |

![Controller comparison](figures/04_controllers.png)

Each one produces a yaw moment. Splitting that moment across four motors is a
separate problem, and it turned out to be a more interesting one.

---

## Allocation decides whether the controller helps or hurts

![mu-split allocation](figures/05_allocation.png)

On a μ-split surface, dry on the left and ice on the right, **the naive
left-right split makes the car slower than having no controller at all.**

It commands the icy wheels torque they cannot deliver. The yaw moment that
shows up is not the one the controller asked for, so the controller spends the
whole manoeuvre fighting its own actuator and loses to the bare car.

The constrained allocator wins. Feed it an optimistic friction estimate and it
becomes the worst of all four, because it is only as good as its picture of
the grip available. That one I found by accident, when a default argument in
my figure script contradicted a result I had already written down.

---

## Sliding mode, and the most expensive mistake I made

![Sliding mode](figures/06_sliding_mode.png)

Left panel: `sign(s)` switching chatters at 345 reversals per second and drags
the actuator through 2,690 kNm/s of travel. A `tanh` boundary layer cuts that
by **273×** and costs 0.06 °/s of tracking.

Right panel is the interesting one. My first working sliding mode controller
tracked eight times better than the LQR on dry tarmac and was **worse than no
controller at all on snow**. 29 °/s of error, cones everywhere, the yaw moment
pinned against its stop for 71% of the run.

The cause is a linear tyre model with no friction limit. At 36° of slip it
claimed 68.7 kN from an axle that has 3.8 kN, so the equivalent control spent
everything it had cancelling a yaw acceleration that was not happening. Peak
demand 105,582 Nm against an 8,000 Nm motor limit.

The fix is one clip. The lesson is not "clip your model":

> Sliding mode is robust to **bounded** uncertainty. A tyre model with no
> friction limit is unbounded, so no finite switching gain covers it. The
> guarantee was never in force.

I then checked the obvious rival explanation, that the switching gain was
simply too small, and ruled it out. With the model bounded you can drop that
gain by a factor of eighty and the car still clears the cones.

---

## What a real gyro does to all of this

![Robustness](figures/07_robustness.png)

Everything above assumes the car reports its own state exactly, instantly, for
free. That includes lateral velocity, which no production car can measure at
all. So I added a MEMS gyro with 0.3 °/s of noise and 1.0 °/s of bias, and 20 ms
of actuator lag.

```
            perfect   noise    bias     lag    all three
  PI           0.84    0.84    1.29    0.85    1.30
  LQR          0.49    0.52    1.10    0.50    1.12
  SMC          0.06    0.21    1.00    0.10    1.03
```

**The spread between the three controllers collapses from 13.1× to 1.3×.** The
law that tracked fourteen times better than the PI now tracks 1.3 times better.
Most of what my earlier milestones measured was the quality of my sensor model,
not the quality of the control law.

It is the bias that does it, not the noise or the lag. A controller drives the
*measured* yaw rate onto the reference, which parks the *true* yaw rate one bias
away and leaves it there. No control law beats that. The error it is minimising
is not the error you care about.

Then I ran the same thing with the friction coefficient 30% too high, changing
nothing between runs but the noise seed:

```
              believes 0.40 (right)        believes 0.52 (+30%)
  PI      1.32- 1.43 (1.1x) 4/4 clean   1.34-11.34 (8.4x) 3/4 clean
  LQR     1.17- 1.28 (1.1x) 4/4 clean   2.16- 7.70 (3.6x) 4/4 clean
  SMC     1.89- 2.15 (1.1x) 4/4 clean   9.75-14.65 (1.5x) 0/4 clean
```

Right friction estimate: everything reproducible to 1.1×. Wrong one: the PI
swings by 8.4× and **flips between clearing the cones and hitting them on
sensor noise alone.**

A wrong friction estimate does not just make the car worse. It makes it
unpredictable, which is a worse thing to ship than something reliably mediocre.

---

## Where I was wrong

The project kept catching itself. Every one of these is in `NOTES.md` with the
measurement that forced the correction.

- **`r·u` is not lateral acceleration during a transient.** I got this wrong
  three separate times. The third time it reported 6 g on a 1 g road.
- **M14 concluded the allocator was the bottleneck** from a flat moment sweep.
  M15 built the better allocator and found the inference was wrong on dry
  tarmac: +0.4%. Mean grip used per wheel is [0.78 0.79 0.80 0.81], and all
  four are above 95% at once for 0% of the course, so there was no starved
  wheel to rescue. The original measurement was consistent with my explanation
  but never established it, and I over-read it.
- **M16 concluded a thinner sliding-mode boundary layer is strictly better.**
  True only above the sensor noise floor. Below it the layer is just an
  amplifier for noise.
- **M16 guessed the LQR's robustness came from its lateral-velocity term** and
  I flagged it as untested. M17 tested it. Wrong: removing that state entirely
  does not hurt the LQR.
- **M16 reported one number per cell** in its wrong-μ table. Ensembles showed
  those numbers span a factor of 8. The qualitative verdict held. The numbers
  did not.

### Testing the tests

Fifteen passing test files prove nothing by themselves. A suite that asserts
nothing useful also passes, and from the outside the two look identical.

So I broke the car on purpose. Nine faults, injected one at a time, with the
whole suite run against each.

**Seven of nine were caught. Two broke the car and nothing noticed.**

The blind spots are a 20% error in yaw inertia and a roll-stiffness
distribution flattened to 50/50. Both are *parameters*, and I could not close
either one, for a reason worth stating: a wrong parameter cannot be caught by
checking a model against itself, because every prediction you would compare
against reads the same constant the fault changed. Catching those needs a
number from outside the model.

The harness then turned out to have the same class of bug it was built to find.
It recorded *whether* a test failed and threw away *how*, so a timeout and a
real assertion failure were indistinguishable, and the matrix was quietly
reporting a property of my laptop alongside a property of the suite. Two
machines disagreed on seven cells before I caught it.

---

## Estimating the state nobody can measure

If the controller needs lateral velocity and no car has a sensor for it, the
real question is what happens when you *estimate* it. Two ways to do that, each
wrong somewhere different.

**Kinematic.** An accelerometer at the centre of gravity reads `v̇ + r·u`.
Rearrange and integrate. No vehicle model, correct at any slip angle on any
surface, and it drifts, because bias integrates.

**Model-based.** In a steady corner the rear axle force pins lateral velocity
to yaw rate and speed alone: `v = r·(b − m·a·u²/(L·C_r))`. Never drifts. Wrong
during transients and wrong again at the limit, because it assumes linear tyres.

So I fused them: accelerometer for the fast motion, model to hold the drift
down, accelerometer bias estimated as a third state.

![Sideslip estimators](figures/08_observer.png)

| rms error in lateral velocity | assume v = 0 | kinematic | model | fused |
|---|---|---|---|---|
| Dry, 15.61 m/s | 0.187 | 0.529 | 0.190 | **0.119** |
| Snow μ=0.4, 10.4 m/s | **0.161** | 0.371 | 0.248 | 0.186 |

**The kinematic estimator is worse than assuming no sideslip at all.** The
dominant drift term isn't even the accelerometer: a 1 °/s gyro bias enters
through `r·u` as 0.27 m/s², nearly three times the accelerometer's own 0.10.

**The model-based one looks worthless on the dry run, and it isn't broken.**
That manoeuvre sits 0.4% away from this car's zero-sideslip speed of 15.67 m/s,
where the model correctly says `v ≈ 0` and so does doing nothing. The course I'd
been using since M10 turned out to be the single worst speed for evaluating a
sideslip estimator, entirely by coincidence.

**The fused one beats assuming zero by 36% on dry and loses to it by 16% on
snow**, because the model term inside it is a linear identity and the rear
tyres are saturated. That's the third time a linear tyre model has failed in
exactly the place where the thing it's being asked about matters most.

### A better estimate is not a better car

Feeding the estimate to the controllers instead of the truth, on snow, four
noise seeds each:

```
  LQR true  :   1.20   1.17   1.28   1.19   clean 4/4   spread  1.1x
  LQR zero  :   0.98   0.97   1.02   1.02   clean 4/4   spread  1.0x
  LQR fused :   1.11   0.94   0.97   1.00   clean 4/4   spread  1.2x
  SMC true  :   2.15   1.89   1.89   2.11   clean 4/4   spread  1.1x
  SMC zero  :   1.65   1.60   1.83   1.73   clean 4/4   spread  1.1x
  SMC fused :  13.13!   1.03   1.28   1.43   clean 3/4   spread 12.8x
```

The sliding mode controller with an estimate is **better than either
alternative on three seeds out of four** — median 1.35 against 1.69 for
assuming zero and 2.00 for the truth. The fourth hits the cones.

Better median, new tail. For something that is nominally a safety function
that is the wrong way round, and four seeds is nowhere near enough to say how
often it happens. The LQR does not do this, which points at the controller
that inverts a model to decide what to do.

---

## Stack

| | |
|---|---|
| Language | Python 3.11, NumPy, SciPy, Matplotlib |
| Integration | Fixed-step RK4 at 1 kHz, hand-written |
| Tyres | Pacejka Magic Formula, friction circle, load sensitivity |
| Control | PI with anti-windup · gain-scheduled LQR (`solve_continuous_are`) · integral sliding mode |
| Allocation | Weighted least-norm with active-set redistribution |
| Estimation | Complementary filter for sideslip, with bias state |
| Conventions | ISO 8855 |
| Manoeuvres | ISO 3888-2 double lane change · FMVSS 126 sine-with-dwell · 50 m skidpad |
| Verification | 16 test files · 9-fault injection harness |

The Riccati solve is SciPy. Everything else is written from scratch: tyres,
chassis, integrator, allocator, sensor models. The point was to understand the
model, not to call one.

---

## Running it

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m tests.test_skidpad       # the validation gate
python -m tests.test_robustness    # the sensor results
python run_all.py                  # regenerate every figure and the GIF
```

Every figure in this README regenerates from live simulation, through the same
integrator the tests use. Nothing is cached and no number is hardcoded. If a
parameter changes, the figures change with it.

```
vehicle/     params, RK4, chassis, slip kinematics, load transfer, Pacejka
control/     reference yaw rate, PI, gain-scheduled LQR, sliding mode,
             allocation, sensor models, sideslip observer
maneuvers/   ISO 3888-2 course, skidpad, driver models, simulation rig, animation
tests/       16 test files plus the fault-injection harness
run_all.py   regenerates figures/
NOTES.md     every milestone, including what broke and what it cost
```

---

## Limitations

- No suspension kinematics, no roll or pitch degrees of freedom. Load transfer
  is quasi-static.
- No tyre relaxation length, so lateral force responds to slip angle instantly.
- Combined slip couples the two force directions only at the friction limit.
- The lateral velocity estimator is a complementary filter around a linear
  steady-state identity, so it degrades exactly where sideslip matters. A
  nonlinear observer, or one that estimates tyre forces rather than assuming
  them, is the obvious next piece of work.
- Four noise seeds is enough to show the sliding mode controller has a tail
  with the estimator attached. It is nowhere near enough to size that tail.
- No real vehicle data. Every parameter is a plausible mid-size EV sedan figure.
  The absolute numbers are indicative; the comparisons between controllers on
  the same model are the part worth reading.