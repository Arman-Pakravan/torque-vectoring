"""Regenerate every figure in the report, and the animation, from scratch.

Nothing here is cached and nothing is hardcoded. Every curve, bar and point
below comes out of the same simulate() the tests use, at the same timestep,
through the same model. If a parameter changes, the figures change with it,
and if a figure stops agreeing with the text it is because the text is now
wrong. That is the only arrangement worth having - a figure that was correct
when it was drawn and has not been checked since is worse than no figure.

What this does NOT do is re-run the test suite. The tests exist to make
assertions, and most of their simulations are there to support an assertion
rather than to draw anything; running all of them end to end takes well over
an hour and would regenerate nothing extra. Correctness lives in the tests.
This file draws pictures.

    python run_all.py                 everything, about 12 minutes
    python run_all.py --only 4,7      just those figures
    python run_all.py --no-gif        skip the animation
    python run_all.py --list          what the numbers mean

Output lands in figures/.
"""

import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")           # must precede pyplot: this file never shows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402

from control import reference, sensors    # noqa: E402
from control.lqr import YawLQR            # noqa: E402
from control.pi import YawPI              # noqa: E402
from control.sensors import Sensed        # noqa: E402
from control.smc import YawSMC            # noqa: E402
from maneuvers import lane_change, skidpad  # noqa: E402
from maneuvers.animate import lane_change_gif  # noqa: E402
from maneuvers.run import (double_lane_change, lane_change_result,  # noqa: E402
                           lane_change_steer, max_clean_speed)
from vehicle import params as p, tires    # noqa: E402

OUT = "figures"
U_DRY = 15.61
U_SNOW = 10.40
SEEDS = (0, 1, 2, 3)
PERFECT = dict(gyro_noise=0.0, gyro_bias=0.0, tau=None)


def _save(fig, name):
    path = os.path.join(OUT, name)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"    wrote {path}")


def _lane(ctrl, u, mu=1.0):
    t, x = double_lane_change(u, controller=ctrl, mu=mu)
    steer = lane_change_steer(x)
    tr = reference.tracking(t, x, steer, mu,
                            getattr(ctrl, "factor", 1.0) if ctrl else 1.0)
    return t, x, steer, tr, lane_change_result(t, x)


# ------------------------------------------------------------------- 1 ---
def fig_course():
    """The course, and the speed at which the bare car stops fitting in it."""
    fig, ax = plt.subplots(2, 1, figsize=(12, 5.4))
    xs = np.linspace(0, lane_change.LENGTH, 500)
    for a, u in zip(ax, (U_DRY, U_DRY + 1.0)):
        _, x, _, _, res = _lane(None, u)
        for x0, x1, width, centre in lane_change.SECTIONS:
            if width is None:
                continue
            for y in (centre - width / 2, centre + width / 2):
                a.plot(np.linspace(x0, x1, 4), np.full(4, y), "^",
                       color="darkorange", ms=6)
        a.plot(xs, lane_change.path_y(xs), ":", color="0.6", lw=1.1)
        box = lane_change.corners(x[:, 3], x[:, 4], x[:, 5])
        a.plot(x[:, 3], x[:, 4], color="C0" if res["clean"] else "C3", lw=1.6)
        for k in range(0, len(x), max(1, len(x) // 14)):
            a.add_patch(plt.Polygon(box[k], closed=True, fill=False,
                                    ec="0.45", lw=0.6))
        a.set_xlim(-3, lane_change.LENGTH + 4)
        a.set_ylim(-3.0, 6.4)
        a.set_aspect("equal")
        a.set_ylabel("y [m]")
        a.grid(True, alpha=0.3)
        a.set_title(f"No controller, {u:.2f} m/s - "
                    f"{'clean' if res['clean'] else 'CONES'}"
                    f"   (peak {res['peak_ay'] / p.G:.2f} g)")
    ax[1].set_xlabel("x [m]")
    _save(fig, "01_course.png")


# ------------------------------------------------------------------- 2 ---
def fig_tyres():
    """The tyre model. No simulation - these are the curves themselves."""
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    alpha = np.radians(np.linspace(-15, 15, 400))

    # tires.lateral and tires.combined do all four wheels at once, reading
    # p.C_ALPHA of shape (4,). Tiling a sweep to (N, 4) lets them broadcast
    # normally and column 0 is then one front tyre, computed by the same code
    # the car runs on. Re-deriving the curve here instead would let the
    # figure and the model drift apart, which is how a plot ends up being
    # correct on the day it was drawn and wrong by the time anyone reads it.
    def tiled(v):
        return np.repeat(np.asarray(v, dtype=float)[:, None], 4, axis=1)

    al4 = tiled(alpha)
    for fz in (2000.0, 4000.0, 6000.0, 8000.0):
        fy = tires.lateral(al4, np.full_like(al4, fz))[:, 0]
        ax[0].plot(np.degrees(alpha), fy / 1000, label=f"{fz / 1000:.0f} kN")
    ax[0].plot(np.degrees(alpha), tires.linear(al4)[:, 0] / 1000, "k--",
               lw=1.0, label="linear, slope = C_alpha")
    ax[0].set_xlabel("Slip angle [deg]")
    ax[0].set_ylabel("Lateral force [kN]")
    ax[0].set_title("Pacejka lateral force by vertical load")
    ax[0].set_ylim(-9, 9)
    ax[0].legend(fontsize=8)

    fz = np.linspace(500, 10000, 300)
    ax[1].plot(fz / 1000, tires.peak_force(fz) / 1000, lw=1.8,
               label=f"actual, exponent {tires.LOAD_SENS}")
    ax[1].plot(fz / 1000, p.MU * fz / 1000, "k--", lw=1.0,
               label="mu x Fz, if grip scaled with load")
    ax[1].set_xlabel("Vertical load [kN]")
    ax[1].set_ylabel("Peak force available [kN]")
    ax[1].set_title("Load sensitivity: why transfer costs grip")
    ax[1].legend(fontsize=8)

    # One curve per slip ratio, each sweeping slip angle. Scattering the
    # whole grid instead just fills the disc in and shows nothing: what is
    # worth seeing is that asking for more drive force pulls the available
    # lateral force down along the circle, which is why you cannot brake and
    # corner at full force at once.
    sweep = np.radians(np.linspace(-12, 12, 200))
    for kappa in (0.0, 0.02, 0.05, 0.10, 0.25):
        a4 = tiled(sweep)
        fx, fy = tires.combined(a4, np.full_like(a4, kappa),
                                np.full_like(a4, tires.FZ_NOM))
        ax[2].plot(fx[:, 0] / 1000, fy[:, 0] / 1000, lw=1.5,
                   label=f"slip ratio {kappa:.2f}")
    circ = np.linspace(0, 2 * np.pi, 200)
    lim = tires.peak_force(np.array([tires.FZ_NOM]))[0] / 1000
    ax[2].plot(lim * np.cos(circ), lim * np.sin(circ), "k--", lw=1.0,
               label="friction circle")
    ax[2].set_xlabel("Longitudinal force [kN]")
    ax[2].set_ylabel("Lateral force [kN]")
    # The vertical runs are not a plotting artefact, they are the model. Each
    # direction is computed on its own and the two only meet when the circle
    # binds, so below the limit drive force costs no lateral force at all. A
    # real tyre starts giving up grip the moment any drive is applied.
    # tires.combined says so in its own docstring; the figure should not
    # quietly smooth it over.
    ax[2].set_title(f"Combined slip at {tires.FZ_NOM / 1000:.1f} kN:\n"
                    f"independent until the circle binds (a known "
                    f"simplification)")
    ax[2].legend(fontsize=7, loc="lower left")
    ax[2].set_aspect("equal")
    ax[2].legend(fontsize=8)

    for a in ax:
        a.grid(True, alpha=0.3)
    _save(fig, "02_tyres.png")


# ------------------------------------------------------------------- 3 ---
def fig_validation():
    """The skidpad gate. The measured understeer gradient against the number
    worked out by hand from the parameters, which is the single check that
    says the four-wheel model is a car rather than a plausible animation."""
    pts = skidpad.sweep(50.0, np.arange(8.0, 26.0, 2.0))
    slope, intercept, n = skidpad.understeer_gradient(pts)
    held = [q for q in pts if q["held"]]
    ay = np.array([q["ay"] / p.G for q in held])
    delta = np.array([np.degrees(q["delta"]) for q in held])

    # The fit deliberately uses only the gentle points - delta = L/R + K*ay/g
    # comes from linear tyres, so fitting through the bend near the limit
    # would report a gradient the car only has when it is nearly sliding.
    # Showing which points were used, and which were not, is the difference
    # between a fit and a fit you can check.
    used = ay <= 0.4
    fig, a = plt.subplots(figsize=(7.4, 4.8))
    a.plot(ay[used], delta[used], "o", ms=8, color="C0",
           label=f"used in the fit ({used.sum()} points, below 0.4 g)")
    a.plot(ay[~used], delta[~used], "o", ms=8, mfc="none", color="C0",
           label=f"measured but excluded ({(~used).sum()}, nonlinear)")
    grid = np.linspace(0, ay.max() * 1.05, 50)
    a.plot(grid, np.degrees(intercept + slope * grid), "-", lw=1.6,
           label=f"fit to the gentle points: {np.degrees(slope):.4f} deg/g")

    # The line the car is supposed to lie on, built only from the geometry
    # and the cornering stiffnesses in params.py: delta = L/R + K_US * ay/g.
    # Nothing in this line comes from the simulation. K_US is stored in
    # radians per g, as test_skidpad reads it - comparing a degrees figure
    # against it directly reports a 5761% error, which is what the first
    # draft of this did.
    ackermann = p.WHEELBASE / 50.0
    a.plot(grid, np.degrees(ackermann + p.K_US * grid), "k--", lw=1.2,
           label=f"hand calculation: {np.degrees(p.K_US):.4f} deg/g")

    err_k = abs(slope / p.K_US - 1) * 100
    err_a = abs(intercept / ackermann - 1) * 100
    a.set_xlabel("Lateral acceleration [g]")
    a.set_ylabel("Steer angle [deg]")
    a.set_title(f"50 m skidpad: four-wheel model vs hand calculation\n"
                f"understeer gradient within {err_k:.2f}%, "
                f"Ackermann intercept within {err_a:.2f}%")
    print(f"    K_US measured {np.degrees(slope):.4f} vs {p.K_US:.4f} deg/g "
          f"({err_k:.2f}%), intercept error {err_a:.2f}%")
    a.grid(True, alpha=0.3)
    a.legend(fontsize=9)
    _save(fig, "03_validation.png")


# ------------------------------------------------------------------- 4 ---
def fig_controllers():
    """What each control law does to yaw rate tracking, perfect sensors."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    runs = [("no controller", None, "0.4"), ("PI", YawPI(), "C2"),
            ("LQR", YawLQR(), "C1"), ("sliding mode", YawSMC(), "C0")]
    bars = []
    for label, ctrl, colour in runs:
        t, x, steer, tr, _ = _lane(ctrl, U_DRY)
        ax[0].plot(t, np.degrees(x[:, 2]), color=colour, lw=1.5, label=label)
        bars.append((label, np.degrees(tr["rms_error"]), colour))
        if ctrl is None:
            ax[0].plot(t, np.degrees(tr["reference"]), "k--", lw=1.1,
                       label="reference")
    ax[0].set_xlabel("Time [s]")
    ax[0].set_ylabel("Yaw rate [deg/s]")
    ax[0].set_title(f"Yaw rate through the lane change, {U_DRY} m/s")
    ax[0].legend(fontsize=8, ncol=2)

    ax[1].bar([b[0] for b in bars], [b[1] for b in bars],
              color=[b[2] for b in bars])
    for k, b in enumerate(bars):
        ax[1].text(k, b[1], f" {b[1]:.2f}", ha="center", va="bottom",
                   fontsize=9)
    ax[1].set_ylabel("Yaw rate error, rms [deg/s]")
    ax[1].set_title("Tracking error, perfect measurement\n"
                    "(M17 shows most of this gap is the sensor model)")
    for a in ax:
        a.grid(True, alpha=0.3)
    _save(fig, "04_controllers.png")


# ------------------------------------------------------------------- 5 ---
def fig_allocation():
    """The mu-split result: a naive allocator is worse than no controller."""
    split = np.array([1.0, 0.35, 1.0, 0.35])
    # Same bisection settings test_allocation uses, so the figure and the
    # milestone report the same numbers. Different brackets land on different
    # points of the bisection grid and shift the answer by a tolerance.
    bisect = dict(mu=split, dt=0.002, lo=7.0, hi=15.0)

    # The fourth case was not planned. The first draft of this figure left
    # the controller on its default mu = 1.0 and the constrained allocator
    # came out WORST of everything, flatly contradicting M15. It was not a
    # regression: M15 gives the controller mu = 0.35, the icy value, and a
    # constrained allocator is only as good as its grip estimate. Told the
    # surface is dry it confidently hands torque to wheels that have none,
    # which is the naive allocator's failure with extra steps. Keeping both.
    cases = [("no controller", None, "0.5"),
             ("naive split\n(believes 0.35)", YawLQR(mu=0.35), "C3"),
             ("constrained\n(believes 0.35)",
              YawLQR(mu=0.35, allocator="constrained"), "C0"),
             ("constrained\n(believes 1.00)",
              YawLQR(mu=1.0, allocator="constrained"), "C1")]
    speeds = []
    for label, ctrl, colour in cases:
        v = max_clean_speed(controller=ctrl, **bisect)
        speeds.append((label, v, colour))
        print(f"    {label.replace(chr(10), ' '):32s} {v:5.2f} m/s")

    bare, naive, good, optimistic = (s[1] for s in speeds)
    assert naive < bare, "M15: the naive allocator should be harmful here"
    assert good > bare, "M15: constrained allocation should beat the bare car"
    assert optimistic < naive, "an optimistic mu should be worse than naive"

    fig, a = plt.subplots(figsize=(8.6, 4.8))
    a.barh([s[0] for s in speeds], [s[1] for s in speeds],
           color=[s[2] for s in speeds])
    a.axvline(speeds[0][1], color="k", ls="--", lw=1.2)
    for k, s in enumerate(speeds):
        a.text(s[1] + 0.03, k, f"{s[1]:.2f}", va="center", fontsize=10)
    a.set_xlim(min(s[1] for s in speeds) - 0.5, max(s[1] for s in speeds) + 0.4)
    a.set_xlabel("Fastest clean entry speed [m/s]")
    a.set_title("mu-split, left dry and right icy [1.0, 0.35, 1.0, 0.35]\n"
                "dashed line is the bare car: two of the three controllers "
                "are worse than nothing")
    a.grid(True, alpha=0.3, axis="x")
    _save(fig, "05_allocation.png")


# ------------------------------------------------------------------- 6 ---
def fig_sliding_mode():
    """Chattering, and the unbounded model that broke it on snow."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))

    for boundary, colour, lw in ((0.0, "C3", 0.8), (0.01, "C0", 1.8)):
        ctrl = YawSMC(boundary=boundary)
        t, x, steer, _, _ = _lane(ctrl, U_DRY)
        mz = np.array([ctrl.moment(x[i, :10], x[i, 10:], steer[i])[0]
                       for i in range(len(t))])
        travel = np.sum(np.abs(np.diff(mz))) / (t[-1] - t[0])
        m = (t > 2.0) & (t < 2.3)
        ax[0].plot(t[m], mz[m], color=colour, lw=lw,
                   label=("sign(s)" if boundary == 0 else "tanh(s/0.01)")
                   + f": {travel / 1000:.0f} kNm/s")
    ax[0].set_xlabel("Time [s]")
    ax[0].set_ylabel("Commanded yaw moment [Nm]")
    ax[0].set_title("Chattering, 300 ms of a dry lane change")
    ax[0].legend(fontsize=8)

    for capped, colour, lw in ((False, "C3", 1.0), (True, "C0", 1.4)):
        ctrl = YawSMC(mu=0.4, allocator="constrained", capped=capped)
        t, x, steer, tr, res = _lane(ctrl, U_SNOW, 0.4)
        raw = np.array([ctrl.moment(x[i, :10], x[i, 10:], steer[i])[1]
                        for i in range(len(t))])
        ax[1].plot(t, raw / 1000, color=colour, lw=lw,
                   label=("capped at mu*Fz" if capped else "linear tyre model")
                   + f": {np.degrees(tr['rms_error']):.2f} deg/s, "
                   + ("clean" if res["clean"] else "cones"))
    ax[1].fill_between([0, t[-1]], -8, 8, color="0.85", zorder=0,
                       label="what the motors can do")
    ax[1].set_yscale("symlog", linthresh=8.0)
    ax[1].set_yticks([-100, -8, 0, 8, 100])
    ax[1].set_yticklabels(["-100", "-8", "0", "8", "100"])
    ax[1].set_xlabel("Time [s]")
    ax[1].set_ylabel("Yaw moment demanded, before clipping [kNm]")
    ax[1].set_title("Snow: a tyre model with no friction limit")
    ax[1].legend(fontsize=8, loc="upper right")

    for a in ax:
        a.grid(True, alpha=0.3)
    _save(fig, "06_sliding_mode.png")


# ------------------------------------------------------------------- 7 ---
def fig_robustness():
    """The two M17 results: the ranking is a sensor artefact, and a wrong
    friction estimate turns a deterministic car into a lottery."""
    make = {"PI": YawPI, "LQR": YawLQR, "SMC": YawSMC}
    conds = [("perfect", PERFECT), ("noise", dict(gyro_bias=0.0, tau=None)),
             ("bias", dict(gyro_noise=0.0, tau=None)),
             ("lag", dict(gyro_noise=0.0, gyro_bias=0.0)),
             ("all three", dict())]

    fig, ax = plt.subplots(1, 2, figsize=(13.5, 4.8))
    width = 0.15
    for k, (cond, kw) in enumerate(conds):
        vals = []
        for name, cls in make.items():
            _, _, _, tr, _ = _lane(Sensed(cls(), **kw), U_DRY)
            vals.append(np.degrees(tr["rms_error"]))
        ax[0].bar(np.arange(len(make)) + k * width, vals, width, label=cond)
    ax[0].set_xticks(np.arange(len(make)) + 2 * width)
    ax[0].set_xticklabels(list(make))
    ax[0].set_ylabel("Yaw rate error, rms [deg/s]")
    ax[0].set_title(f"The ranking is an artefact of perfect sensors\n"
                    f"bias = {np.degrees(sensors.GYRO_BIAS):.1f} deg/s "
                    f"sets the floor, and no law beats it")
    ax[0].legend(fontsize=8)

    for k, (name, cls) in enumerate(make.items()):
        for j, believed in enumerate((0.40, 0.52)):
            vals = []
            for s in SEEDS:
                ctrl = Sensed(cls(mu=believed, allocator="constrained"),
                              gyro_bias=0.0, tau=None, seed=s)
                _, _, _, tr, res = _lane(ctrl, U_SNOW, 0.4)
                vals.append((np.degrees(tr["rms_error"]), res["clean"]))
            ax[1].plot(np.full(len(vals), k + j * 0.26 - 0.13),
                       [v[0] for v in vals],
                       "o" if all(v[1] for v in vals) else "X", ms=8,
                       color="C0" if believed == 0.40 else "C3",
                       label=(f"believes {believed:.2f}" if k == 0 else None))
    ax[1].set_xticks(range(len(make)))
    ax[1].set_xticklabels(list(make))
    ax[1].set_yscale("log")
    ax[1].set_ylabel("Yaw rate error, rms [deg/s]")
    ax[1].set_title("One point per noise seed, mu = 0.4 road\n"
                    "X marks a set where at least one seed hit cones")
    ax[1].legend(fontsize=8)

    for a in ax:
        a.grid(True, alpha=0.3)
    _save(fig, "07_robustness.png")


# ------------------------------------------------------------------- 8 ---
def fig_observer():
    """How well the sideslip estimators do, on both surfaces.

    Open loop only, two runs. The closed-loop ensembles belong in a table -
    twenty-four runs to draw a scatter nobody reads is a bad trade, and the
    numbers are in the README already.
    """
    from tests.test_observer import measurements, score
    from control.observer import (FusedObserver, KinematicObserver,
                                  ModelObserver, ZeroObserver)

    built = [ZeroObserver(), KinematicObserver(), ModelObserver(),
             FusedObserver()]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    for a, (mu, u, label) in zip(ax, ((1.0, U_DRY, "Dry, 15.61 m/s"),
                                      (0.4, U_SNOW, "Snow, 10.4 m/s"))):
        t, x, r_meas, a_meas = measurements(mu, u)
        a.plot(t, x[:, 1], "k-", lw=2.2, label="true")
        for obs in built:
            if obs.name == "v = 0":
                continue
            est, rms, _ = score(obs, t, x, r_meas, a_meas)
            a.plot(t, est, lw=1.3, label=f"{obs.name} ({rms:.3f})")
            print(f"    {label:16s} {obs.name:10s} rms {rms:.3f}")
        a.set_xlabel("Time [s]")
        a.set_ylabel("Lateral velocity [m/s]")
        a.set_ylim(-1.6, 1.6)
        a.set_title(f"{label}  (rms error in brackets)")
        a.legend(fontsize=8)
        a.grid(True, alpha=0.3)
    _save(fig, "08_observer.png")


FIGURES = {
    1: ("the course and where the bare car runs out of room", fig_course),
    2: ("the tyre model", fig_tyres),
    3: ("the skidpad validation gate", fig_validation),
    4: ("what each control law does", fig_controllers),
    5: ("mu-split allocation", fig_allocation),
    6: ("sliding mode: chattering and the snow failure", fig_sliding_mode),
    7: ("sensors, and the wrong-mu lottery", fig_robustness),
    8: ("how well the sideslip estimators do", fig_observer),
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="", help="comma-separated figure numbers")
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        for k, (what, _) in FIGURES.items():
            print(f"  {k}  {what}")
        print("     plus lane_change.gif unless --no-gif")
        raise SystemExit

    os.makedirs(OUT, exist_ok=True)
    wanted = ([int(s) for s in args.only.split(",")] if args.only
              else list(FIGURES))
    t0 = time.time()

    for k in wanted:
        what, fn = FIGURES[k]
        print(f"  [{k}] {what}")
        fn()

    if not args.no_gif and not args.only:
        print("  [gif] the lane change, two cars, one course")
        res = lane_change_gif(os.path.join(OUT, "lane_change.gif"),
                              YawLQR(allocator="constrained"), u=16.5)
        mb = os.path.getsize(os.path.join(OUT, "lane_change.gif")) / 1e6
        print(f"    wrote {OUT}/lane_change.gif, {res['frames']} frames, "
              f"{mb:.1f} MB")
        print(f"    bare car hit cones: {res['bare_hit']}   "
              f"controlled: {res['ctrl_hit']}")
        # If this ever stops being true the GIF is no longer showing what the
        # caption says it shows, and the caption is the thing people read.
        assert res["bare_hit"] and not res["ctrl_hit"], (
            "the animation no longer demonstrates its own claim")

    print(f"\ndone in {time.time() - t0:.0f}s. everything in {OUT}/")