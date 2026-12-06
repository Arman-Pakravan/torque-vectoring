# Testing the tests.
#
# Sixteen milestones in, every test in this repo passes. That is a statement
# about the code, and it is worth having. It is not a statement about the
# tests - a suite of fifteen files that assert nothing useful would also pass
# every time, and from the outside the two look identical.
#
# The only way to tell them apart is to break the car on purpose and find out
# whether anything notices. So: take a working model, introduce one specific
# fault, run the whole validation suite, and record which tests fail. Repeat
# for a catalogue of faults. The output is a matrix, and the interesting part
# of that matrix is the empty rows - the faults that sail through everything.
#
# The faults below are not strawmen. Every one is a mistake that could
# plausibly be made in this codebase, and two of them are mistakes that were
# actually made during it: the sign of the r*u term went wrong three separate
# times (M6, M8 and M10, the last reading 6 g on a 1 g road), and M7's first
# Pacejka test asserted a property of the code against the same constant the
# code used, which is the shape of the LOAD_SENSITIVITY fault here.
#
# Two predictions, written down before this was first run, so that they count
# for something either way:
#
#   IZZ_20_PERCENT will not be caught. Every validation gate in this project
#   is a steady-state measurement - the skidpad understeer gradient, the
#   bicycle model's steady yaw gain, the load sums, the Ackermann intercept.
#   Yaw inertia does not appear in any steady state. It only shows up in how
#   fast the car gets there, and nothing here measures that against an
#   independent reference.
#
#   LOAD_SENSITIVITY_OFF will not be caught either, for a different reason.
#   test_pacejka checks the peak force against tires.peak_force(), and
#   peak_force() is where the exponent lives. The test and the code read the
#   same constant, so the assertion holds whatever that constant says. It is
#   a tautology wearing the costume of a test.
#
# RESULT, first run, 2026-12-04. 7 of 9 faults caught, 790 s on two cores.
#
#   Prediction 1, IZZ_20_PERCENT uncaught: RIGHT. 0 of 10 tests noticed a
#   yaw inertia 20% out. The reasoning held - there is no steady state in
#   this project that contains Izz.
#
#   Prediction 2, LOAD_SENSITIVITY_OFF uncaught: WRONG, and the way it was
#   wrong is the most useful thing in the run. test_pacejka did sail
#   straight past it, exactly as predicted and for exactly the predicted
#   reason. What caught it was test_loads, with
#
#       assert ay_max < p.MU * p.G, "transfer should have cost the car grip"
#
#   which never mentions the exponent. It asserts a CONSEQUENCE - that a car
#   with weight transfer cannot reach the friction coefficient times g - and
#   a consequence cannot be satisfied by definition the way a constant can.
#   That is the difference between the two kinds of assertion in this repo,
#   and it is worth more than the catch itself.
#
#   Third blind spot, not predicted: ROLL_SPLIT_IGNORED. Moving the roll
#   stiffness distribution from 55/45 to 50/50 changes the car's limit
#   balance and nothing in ten test files noticed.
#
# test_integrator catches 0 of 9 and that is correct - it checks RK4 against
# an analytic spring-mass and has no opinion about vehicles. A test that
# catches nothing here is not necessarily a bad test, it is a test of
# something else.
#
# SECOND RUN, different machine, --jobs 8. The matrix did not reproduce.
#
#   Six of the nine rows came out identical. Three did not, and every
#   disagreement went the same way - the second machine recorded a catch
#   where the first recorded a miss:
#
#     LATERAL_TRANSFER_SIGN   2/10 -> 4/10   (+skidpad, +maneuvers)
#     ROLL_SPLIT_IGNORED      0/10 -> 3/10   (+pacejka, +skidpad, +maneuvers)
#     WHEEL_INERTIA_TENTH     3/10 -> 5/10   (+bicycle_model, +wheels)
#
#   All seven disputed cells are in the five SLOW tests. Not one of the five
#   fast tests disagreed. Re-run uncontended, all seven pass in 21-56 s.
#
#   The first version of this file could not say which it was, because
#   run_one() worked out whether a test had failed and then threw away how.
#   A timeout and a fired assertion both came back as the same X.
#
#   So the matrix was reporting a property of the machine alongside a
#   property of the suite, with no way to separate them. That is the same
#   failure this whole exercise exists to find, in the instrument rather
#   than the thing being measured, and it is worth saying plainly in the
#   report rather than quietly picking whichever run looked better.
#
#   Fixed: cells now read A (assertion), E (crash), T (did not finish) or
#   "." (missed). T is NOT scored as a catch. --jobs defaults to half the
#   cores, and any cell that ran more than 3x its unloaded control time is
#   flagged, because a contended run is one where a T means nothing.
#
# RESOLVED. Both machines re-ran the three disputed faults serially against
# the five slow tests, and now agree cell for cell:
#
#     LATERAL_TRANSFER_SIGN   .  .  A  .  .    1/5
#     ROLL_SPLIT_IGNORED      .  .  .  .  .    0/5
#     WHEEL_INERTIA_TENTH     .  A  .  A  .    2/5
#
#   No T anywhere, no machine-dependent assertion. Every one of the seven
#   disputed cells was a timeout scored as a catch. The timings say why:
#   those five tests take 831 s serially on the second machine against 177 s
#   on the first, so test_skidpad runs ~275 s there before any contention,
#   against a 420 s wall. Eight jobs on eight cores clears it. test_integrator
#   at 4 s would need a 100x slowdown, which is why no fast test ever moved.
#
#   Confirmed: 7 of 9 caught. Blind spots ROLL_SPLIT_IGNORED and
#   IZZ_20_PERCENT.
#
# WHY NEITHER BLIND SPOT IS CLOSED HERE. Both faults change a PARAMETER, and
# a parameter cannot be caught by checking the model against itself. Any
# prediction to compare the car against - the bicycle model's yaw natural
# frequency for Izz, the expected axle load split for the roll distribution -
# reads the same constant the fault changed, so the fault moves both sides of
# the comparison and the assertion still holds. Closing these needs a number
# from OUTSIDE the model: a hardcoded anchor from a hand calculation, or a
# measurement. That is a different kind of test from everything else in this
# repo and it is listed as open work rather than quietly papered over.
#
# Run with:  python -m tests.fault_injection
#            python -m tests.fault_injection --jobs 4
#
# Allow 20-30 minutes on a laptop. This is a one-off analysis, not something
# to run per commit - the output belongs in the report, not in CI.

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# The validation suite: the tests that make a claim about the vehicle model.
# The controller tests (pi, lqr, allocation, smc) are deliberately left out -
# they test control laws against the model, so a broken model moves the
# reference they are measured against and what they report is ambiguous.
TESTS = [
    "integrator", "chassis", "kinematics", "bicycle_model", "pacejka",
    "loads", "wheels", "skidpad", "reference", "maneuvers",
]

# Each patch runs before the test imports anything of its own. That ordering
# matters for the chassis faults: vehicle.model does `from vehicle.chassis
# import derivatives`, so the replacement has to be in place before
# vehicle.model is first imported, or the old function gets bound instead.
FAULTS = [
    (
        "RU_SIGN_FLIPPED",
        "chassis: dv = fy/m + r*u instead of - r*u",
        "the rotating-frame term with its sign reversed. Got this wrong three"
        " times for real, in M6, M8 and M10.",
        """
import numpy as np
from vehicle import chassis
from vehicle import params as p
def broken(t, state, f_wheel, delta):
    u, v, r, psi = state[0], state[1], state[2], state[5]
    fb = chassis.wheel_to_body(f_wheel, delta)
    fx, fy = fb[:, 0].sum(), fb[:, 1].sum()
    mz = np.sum(p.WHEEL_POS[:, 0] * fb[:, 1] - p.WHEEL_POS[:, 1] * fb[:, 0])
    return np.array([fx / p.MASS + r * v, fy / p.MASS + r * u, mz / p.IZZ,
                     u * np.cos(psi) - v * np.sin(psi),
                     u * np.sin(psi) + v * np.cos(psi), r])
chassis.derivatives = broken
""",
    ),
    (
        "ROTATING_TERMS_DROPPED",
        "chassis: both r*v and r*u removed",
        "treating a rotating body frame as if it were inertial.",
        """
import numpy as np
from vehicle import chassis
from vehicle import params as p
def broken(t, state, f_wheel, delta):
    u, v, r, psi = state[0], state[1], state[2], state[5]
    fb = chassis.wheel_to_body(f_wheel, delta)
    fx, fy = fb[:, 0].sum(), fb[:, 1].sum()
    mz = np.sum(p.WHEEL_POS[:, 0] * fb[:, 1] - p.WHEEL_POS[:, 1] * fb[:, 0])
    return np.array([fx / p.MASS, fy / p.MASS, mz / p.IZZ,
                     u * np.cos(psi) - v * np.sin(psi),
                     u * np.sin(psi) + v * np.cos(psi), r])
chassis.derivatives = broken
""",
    ),
    (
        "MOMENT_ARM_SIGN",
        "chassis: lateral moment arm of the front-left wheel negated",
        "one wheel's y position with the wrong sign, which is what a careless"
        " transcription of the wheel table looks like.",
        """
from vehicle import params as p
p.WHEEL_POS[0, 1] = -p.WHEEL_POS[0, 1]
""",
    ),
    (
        "STIFFNESS_SWAPPED",
        "tyres: front and rear cornering stiffness swapped",
        "the front stiffness wired to the rear wheels. Turns a car designed to"
        " understeer into one that oversteers, while K_US still claims"
        " otherwise.",
        """
from vehicle import params as p
p.C_ALPHA = p.C_ALPHA[[2, 3, 0, 1]].copy()
""",
    ),
    (
        "LATERAL_TRANSFER_SIGN",
        "loads: lateral weight transfer reversed",
        "loading the inside wheels in a corner instead of the outside ones.",
        """
import numpy as np
from vehicle import loads
from vehicle import params as p
def broken(ax, ay, roll_front=None):
    if roll_front is None:
        roll_front = p.ROLL_STIFF_FRONT
    dfz_x = p.MASS * ax * p.H_CG / p.WHEELBASE
    af, ar = p.LOAD_F_STATIC - dfz_x, p.LOAD_R_STATIC + dfz_x
    df = -roll_front * p.MASS * ay * p.H_CG / p.TRACK_F
    dr = -(1.0 - roll_front) * p.MASS * ay * p.H_CG / p.TRACK_R
    return np.maximum(np.array([0.5 * af - df, 0.5 * af + df,
                                0.5 * ar - dr, 0.5 * ar + dr]), 0.0)
loads.vertical = broken
""",
    ),
    (
        "ROLL_SPLIT_IGNORED",
        "loads: roll stiffness split forced to 50/50",
        "ignoring ROLL_STIFF_FRONT. A tempting simplification that quietly"
        " changes the car's limit balance.",
        """
from vehicle import params as p
p.ROLL_STIFF_FRONT = 0.5
""",
    ),
    (
        "WHEEL_INERTIA_TENTH",
        "params: wheel inertia an order of magnitude too small",
        "a units slip, or forgetting the motor rotor.",
        """
from vehicle import params as p
p.I_WHEEL = p.I_WHEEL / 10.0
""",
    ),
    (
        "IZZ_20_PERCENT",
        "params: yaw inertia 20% too large",
        "a number nobody measured. PREDICTED UNCAUGHT - every gate in this"
        " project is steady state, and Izz appears in no steady state.",
        """
from vehicle import params as p
p.IZZ = p.IZZ * 1.2
""",
    ),
    (
        "LOAD_SENSITIVITY_OFF",
        "tyres: load sensitivity exponent set to 1.0",
        "grip made proportional to load. PREDICTED UNCAUGHT - test_pacejka"
        " checks the code against the same constant the code uses.",
        """
from vehicle import tires
tires.LOAD_SENS = 1.0
""",
    ),
]

RUNNER = """
import runpy, matplotlib
matplotlib.use("Agg")
{patch}
runpy.run_module("tests.test_{test}", run_name="__main__")
"""


def run_one(patch, test, timeout=900):
    """How the test reacted, and how long it took.

    Returns one of:
      "."  passed - did not notice
      "A"  an assertion fired. The suite doing its job on purpose.
      "E"  crashed some other way - a NaN that propagated, a solver refusing.
           Still noticing, but by accident rather than by design.
      "T"  did not finish inside the timeout. NOT a catch. A test can run
           long because the fault made the car unstable, or because eight of
           these were fighting over four cores. Those are different things
           and this harness cannot tell them apart, so it refuses to score
           it either way.

    The first version of this returned a bare True/False and counted "T" as
    a catch. That made the matrix depend on how loaded the machine was, and
    two runs of it on different machines disagreed on seven cells. Recording
    the kind is the whole fix.
    """
    code = RUNNER.format(patch=patch, test=test)
    t0 = time.time()
    try:
        done = subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True, timeout=timeout,
                              cwd=os.path.dirname(os.path.dirname(
                                  os.path.abspath(__file__))))
    except subprocess.TimeoutExpired:
        return "T", time.time() - t0
    if done.returncode == 0:
        return ".", time.time() - t0
    tail = done.stderr.strip().splitlines()
    hit = any("AssertionError" in ln for ln in tail)
    return ("A" if hit else "E"), time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    # Default to HALF the cores. These are numpy processes and they do not
    # share a machine politely; oversubscribing them stretches the slow
    # tests toward the timeout, which is how the first version of this
    # produced two different matrices on two different machines.
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--only", default="", help="comma-separated fault names")
    ap.add_argument("--tests", default="", help="comma-separated test names")
    args = ap.parse_args()

    faults = FAULTS
    if args.only:
        want = {s.strip() for s in args.only.split(",")}
        faults = [f for f in FAULTS if f[0] in want]
        missing = want - {f[0] for f in faults}
        if missing:
            sys.exit(f"no such fault: {sorted(missing)}")
    tests = TESTS
    if args.tests:
        want = {s.strip() for s in args.tests.split(",")}
        tests = [t for t in TESTS if t in want]
        if not tests:
            sys.exit(f"no such test: {sorted(want)}")

    cores = os.cpu_count() or 1
    if args.jobs > cores:
        print(f"WARNING: --jobs {args.jobs} on {cores} cores. These are "
              f"CPU-bound numpy processes;\n         oversubscribing them "
              f"inflates the slow tests toward the timeout.\n")

    print(f"fault injection: {len(faults)} faults x {len(tests)} tests, "
          f"{args.jobs} at a time ({cores} cores)")
    print("A = assertion fired   E = crashed   T = did not finish   . = missed")
    print("this takes a while. the point is the empty rows.\n")
    t0 = time.time()

    # Control. If the clean suite is not green the matrix means nothing. It
    # also tells us how long an unloaded test takes, which is the yardstick
    # for spotting a cell that only "failed" because the machine was busy.
    print("control run, no fault injected ... ", end="", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        clean = list(pool.map(lambda t: run_one("", t, args.timeout), tests))
    bad = [t for t, (k, _) in zip(tests, clean) if k != "."]
    if bad:
        print(f"FAILED: {bad}")
        sys.exit(1)
    baseline = {t: el for t, (_, el) in zip(tests, clean)}
    print(f"all {len(tests)} green ({time.time() - t0:.0f}s)\n")

    pairs = [(fi, ti) for fi in range(len(faults)) for ti in range(len(tests))]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        out = list(pool.map(
            lambda j: run_one(faults[j[0]][3], tests[j[1]], args.timeout),
            pairs))
    cell = {j: r for j, r in zip(pairs, out)}

    width = max(len(f[0]) for f in faults)
    head = " " * (width + 2) + " ".join(f"{t[:4]:>4s}" for t in tests)
    print(head)
    print(" " * (width + 2) + " ".join(f"{t[4:8]:>4s}" for t in tests))
    print("-" * len(head))
    missed, unscored = [], []
    for fi, fault in enumerate(faults):
        row, hits = [], 0
        for ti in range(len(tests)):
            kind, el = cell[(fi, ti)]
            if kind in "AE":
                hits += 1
            elif kind == "T":
                unscored.append((fault[0], tests[ti]))
            row.append(f"  {kind} ")
        if hits == 0:
            missed.append(fault)
        print(f"{fault[0]:<{width}}  " + " ".join(row) + f"   {hits}/{len(tests)}")
    print("-" * len(head))

    # Which tests are earning their keep.
    print("\ncatch rate per test")
    for ti, t in enumerate(tests):
        n = sum(cell[(fi, ti)][0] in "AE" for fi in range(len(faults)))
        print(f"  test_{t:<14s} {n}/{len(faults)}  {'#' * n}")

    # Any cell that ran far longer than its unloaded control is suspect even
    # if it did finish - it means this run was contended, and a contended
    # run is one where a T could be an artefact rather than a finding.
    stretched = [(f[0], tests[ti], el / max(baseline[tests[ti]], 1e-9))
                 for fi, f in enumerate(faults) for ti in range(len(tests))
                 if (el := cell[(fi, ti)][1]) > 3.0 * baseline[tests[ti]]]
    if stretched:
        print(f"\n{len(stretched)} cells ran >3x their unloaded time. Either "
              f"the fault slowed them\nor the machine was contended; "
              f"re-run with fewer --jobs before trusting any T.")
        for name, t, factor in sorted(stretched, key=lambda s: -s[2])[:5]:
            print(f"  {name} x test_{t}: {factor:.1f}x")

    print(f"\n{len(faults) - len(missed)}/{len(faults)} faults caught by "
          f"something, in {time.time() - t0:.0f}s")

    if unscored:
        print(f"\n{len(unscored)} cells did not finish and are NOT scored "
              f"either way:")
        for name, t in unscored:
            print(f"  {name} x test_{t}")

    if missed:
        print("\nTHE BLIND SPOTS - these broke the car and nothing noticed:")
        for name, what, why, _ in missed:
            print(f"\n  {name}")
            print(f"    {what}")
            print(f"    {why}")
    else:
        print("\nno blind spots found, which is a stronger claim than it")
        print("looks and should be treated with suspicion rather than pride.")