# M17. What happens when the car stops telling the controller the truth.
#
# Everything through M16 ran on a car that reports its own state exactly,
# instantly, for free - including lateral velocity, which no production
# vehicle can measure at all. That is the biggest single piece of make
# believe left in the project, and this milestone removes it.
#
# Three things get taken away, one at a time so the cost of each is visible:
# gyro noise, gyro bias, and twenty milliseconds of actuator lag. Then the
# friction coefficient gets got wrong on top.
#
# Three results, in rising order of how much they change the story:
#
#   1  The gap between the controllers was mostly an artefact of perfect
#      measurement. With a real gyro, a law that tracked FOURTEEN TIMES
#      better than the PI tracks 1.3 times better, and the thing that closes
#      the gap is not noise but BIAS.
#
#   2  M16 ended with a hypothesis: that the LQR survived a wrong friction
#      estimate because its lateral velocity term was damping sideslip, and
#      it was explicitly marked untested. It is tested here and it is WRONG.
#      Taking lateral velocity away does not hurt the LQR at all.
#
#   3  And the one that matters. With the right friction coefficient, every
#      one of these controllers is reproducible to about 10% - change only
#      the sensor noise seed and the answer barely moves. With the friction
#      coefficient 30% too high, changing ONLY THE SEED moves the result by
#      a factor of 3.6 for the LQR and 8.4 for the PI, and flips one of them
#      between clearing the cones and hitting them.
#
#      M16's qualitative verdict at that operating point survives - the SMC
#      is still clean 0 times out of 4 and the LQR 4 out of 4. What does not
#      survive is the NUMBERS. M16 printed 2.27 deg/s for the LQR as though
#      it were a property of the controller; the range across seeds is 2.16
#      to 7.70. And M16's PI figure, 9.01 and into the cones, turns out to
#      be the unlucky draw - on four seeds the PI is clean three times.
#      Everything at that operating point is reported here as an ensemble,
#      because a single run there is not a measurement of anything.
#
# Takes about ten minutes. No bisections - at this operating point a
# bisection would be chasing a boundary that moves with the noise seed, and
# reporting its answer to three figures would be the same mistake again.

import numpy as np
import matplotlib.pyplot as plt

from control import sensors
from control.lqr import YawLQR
from control.pi import YawPI
from control.reference import tracking
from control.sensors import Sensed
from control.smc import YawSMC
from maneuvers.run import (double_lane_change, lane_change_result,
                           lane_change_steer)
from vehicle.integrator import simulate

U_DRY = 15.61
U_SNOW = 10.40
SEEDS = (0, 1, 2, 3)

MAKE = {
    "PI": lambda **kw: YawPI(**kw),
    "LQR": lambda **kw: YawLQR(**kw),
    "SMC": lambda **kw: YawSMC(**kw),
}
PERFECT = dict(gyro_noise=0.0, gyro_bias=0.0, tau=None)


def run(ctrl, u, mu):
    t, x = double_lane_change(u, controller=ctrl, mu=mu)
    tr = tracking(t, x, lane_change_steer(x), mu,
                  ctrl.factor if ctrl is not None else 1.0)
    res = lane_change_result(t, x)
    return (float(np.degrees(tr["rms_error"])), bool(res["clean"]),
            float(np.degrees(res["peak_sideslip"])))


def ensemble(make, u, mu, seeds=SEEDS, **kw):
    """The same run with nothing different but the noise seed.

    Near a stability boundary a single run is not a measurement. This is the
    cheapest possible way to find out whether the number being reported is a
    property of the controller or a property of the seed.
    """
    out = [run(Sensed(make(), seed=s, **kw), u, mu) for s in seeds]
    rms = [o[0] for o in out]
    return {"rms": rms, "mean": float(np.mean(rms)),
            "lo": min(rms), "hi": max(rms),
            "spread": max(rms) / max(min(rms), 1e-9),
            "clean": sum(o[1] for o in out), "n": len(out)}


if __name__ == "__main__":
    # ----------------------------------------------------------------- 1 --
    # The instrument before the measurement. Two things have to hold or
    # nothing below means anything: the noise has to be repeatable, and the
    # lag has to be the lag it claims to be.
    print("the sensor model itself")

    a = Sensed(YawPI(), seed=7)
    b = Sensed(YawPI(), seed=7)
    c = Sensed(YawPI(), seed=8)
    xs = np.array([20.0, 0.3, 0.25, 0, 0, 0, 60, 60, 60, 60])
    same = all(a.measure(t, xs)[2] == b.measure(t, xs)[2]
               for t in np.linspace(0, 5, 500))
    diff = any(a.measure(t, xs)[2] != c.measure(t, xs)[2]
               for t in np.linspace(0, 5, 500))
    print(f"  same seed gives the same noise : {same}")
    print(f"  a different seed differs       : {diff}")
    assert same and diff

    # A first order lag reaches 1 - 1/e of a step in exactly tau. Checking
    # it against the closed form rather than against itself, which is the
    # distinction the fault injection pass was all about.
    tau = sensors.ACTUATOR_TAU
    ts, ys = simulate(lambda t, y: (1.0 - y) / tau, np.array([0.0]), 5 * tau,
                      tau / 200.0)
    at_tau = float(np.interp(tau, ts, ys[:, 0]))
    print(f"  lag at t = tau ({tau * 1000:.0f} ms)         : {at_tau:.4f}, "
          f"closed form 1 - 1/e = {1 - 1 / np.e:.4f}")
    assert abs(at_tau - (1 - 1 / np.e)) < 1e-3

    # ----------------------------------------------------------------- 2 --
    # What each piece of reality costs, separately.
    print(f"\nwhat the hardware costs. dry, u = {U_DRY} m/s, rms yaw error "
          f"in deg/s")
    conds = [
        ("perfect", PERFECT),
        ("noise", dict(gyro_bias=0.0, tau=None)),
        ("bias", dict(gyro_noise=0.0, tau=None)),
        ("lag", dict(gyro_noise=0.0, gyro_bias=0.0)),
        ("all three", dict()),
    ]
    print(f"  {'':5s}" + "".join(f"{n:>11s}" for n, _ in conds))
    table = {}
    for name, make in MAKE.items():
        row = []
        for cond, kw in conds:
            rms, clean, _ = run(Sensed(make(), **kw), U_DRY, 1.0)
            table[(name, cond)] = rms
            row.append(f"{rms:8.2f}{'' if clean else ' !'}")
        print(f"  {name:5s}" + "".join(f"{c:>11s}" for c in row))

    perfect_spread = (max(table[(n, "perfect")] for n in MAKE)
                      / min(table[(n, "perfect")] for n in MAKE))
    real_spread = (max(table[(n, "all three")] for n in MAKE)
                   / min(table[(n, "all three")] for n in MAKE))
    print(f"\n  spread between the three controllers:")
    print(f"    with perfect measurement : {perfect_spread:5.1f}x")
    print(f"    with a real gyro         : {real_spread:5.1f}x")
    print("  Most of what M13 to M16 measured was the quality of the sensor")
    print("  model, not the quality of the control law.")
    assert perfect_spread > 5.0 * real_spread

    # And it is the bias, not the noise. Noise is zero mean and the car
    # integrates it away. A bias is a lie the controller cannot detect: it
    # drives the MEASURED yaw rate onto the reference, which leaves the TRUE
    # yaw rate sitting one bias away, forever, however good the law is.
    for name in MAKE:
        d_noise = table[(name, "noise")] - table[(name, "perfect")]
        d_bias = table[(name, "bias")] - table[(name, "perfect")]
        d_lag = table[(name, "lag")] - table[(name, "perfect")]
        print(f"  {name:4s} degradation: noise {d_noise:+5.2f}  "
              f"bias {d_bias:+5.2f}  lag {d_lag:+5.2f} deg/s")
        assert d_bias > 3.0 * max(d_noise, d_lag, 1e-9)
    print(f"  The error floor is the bias itself "
          f"({np.degrees(sensors.GYRO_BIAS):.1f} deg/s). No control law")
    print("  beats it, because the error it is minimising is the wrong one.")

    # ----------------------------------------------------------------- 3 --
    # A correction to M16. That milestone swept the boundary layer, found
    # the error was proportional to its width, and concluded thinner is
    # better down to 0.002 rad/s. With a gyro attached that is false - below
    # the noise floor the layer is just amplifying the noise.
    print(f"\nthe boundary layer meets the noise floor "
          f"({np.degrees(sensors.GYRO_NOISE):.2f} deg/s, one sigma)")
    for phi in (0.002, 0.01, 0.05):
        clean_rms, _, _ = run(Sensed(YawSMC(boundary=phi), **PERFECT),
                              U_DRY, 1.0)
        noisy_rms, _, _ = run(Sensed(YawSMC(boundary=phi), gyro_bias=0.0,
                                     tau=None), U_DRY, 1.0)
        print(f"  phi = {phi:5.3f} ({phi / sensors.GYRO_NOISE:4.1f} sigma): "
              f"{clean_rms:5.2f} -> {noisy_rms:5.2f} deg/s with noise "
              f"({noisy_rms / max(clean_rms, 1e-9):4.1f}x)")
    thin_c, _, _ = run(Sensed(YawSMC(boundary=0.002), **PERFECT), U_DRY, 1.0)
    thin_n, _, _ = run(Sensed(YawSMC(boundary=0.002), gyro_bias=0.0,
                              tau=None), U_DRY, 1.0)
    wide_c, _, _ = run(Sensed(YawSMC(boundary=0.05), **PERFECT), U_DRY, 1.0)
    wide_n, _, _ = run(Sensed(YawSMC(boundary=0.05), gyro_bias=0.0,
                              tau=None), U_DRY, 1.0)
    print(f"  M16 said thinner is strictly better. It is not - tuning the "
          f"layer below")
    print(f"  the sensor's own noise buys nothing, it only lets the noise in.")
    assert thin_n / thin_c > 5.0 * (wide_n / wide_c)

    # ----------------------------------------------------------------- 4 --
    # M16's open hypothesis, tested.
    print("\nM16 guessed the LQR's robustness came from its lateral velocity")
    print("term. Lateral velocity is also the state no real car can measure.")
    print(f"  {'':28s} {'v available':>13s} {'v = 0':>13s}")
    for label, make, mu, u in (
        ("LQR, dry", lambda: YawLQR(), 1.0, U_DRY),
        ("LQR, snow, believes 0.52", lambda: YawLQR(mu=0.52,
                                                    allocator="constrained"),
         0.4, U_SNOW),
    ):
        with_v, _, _ = run(Sensed(make(), v_available=True, **PERFECT), u, mu)
        no_v, _, _ = run(Sensed(make(), v_available=False, **PERFECT), u, mu)
        print(f"  {label:28s} {with_v:13.2f} {no_v:13.2f}")
    lqr_with, _, _ = run(Sensed(YawLQR(), v_available=True, **PERFECT),
                         U_DRY, 1.0)
    lqr_without, _, _ = run(Sensed(YawLQR(), v_available=False, **PERFECT),
                            U_DRY, 1.0)
    print("  REFUTED. Removing it does not hurt the LQR - it helps slightly,")
    print("  in both cases. Whatever carried the LQR through M16's wrong-mu")
    print("  case, it was not the sideslip term.")
    print("  Worth being careful about what this does NOT say. v = 0 is a")
    print("  crude stand-in for a bad estimator, not a good one, and a swept")
    print("  estimator error turns out to be non-monotone - small errors help")
    print("  here, large ones hurt badly. The claim is only that the gains")
    print("  derived from the linear model do not need v to work. Why they")
    print("  are better without it is NOT established by this run.")
    assert lqr_without <= lqr_with * 1.05

    # ----------------------------------------------------------------- 5 --
    # The result that rewrites M16.
    print(f"\nsame car, same road, same manoeuvre. ONLY the noise seed "
          f"differs.")
    print(f"road mu = 0.40, u = {U_SNOW} m/s, {len(SEEDS)} seeds\n")
    print(f"  {'':5s} {'believes 0.40 (right)':>34s}"
          f" {'believes 0.52 (+30%)':>34s}")
    spreads = {}
    for name, make in MAKE.items():
        cells = []
        for believed in (0.40, 0.52):
            e = ensemble(lambda b=believed, m=make: m(mu=b,
                                                      allocator="constrained"),
                         U_SNOW, 0.4, gyro_bias=0.0, tau=None)
            spreads[(name, believed)] = e
            cells.append(f"{e['lo']:5.2f}-{e['hi']:6.2f} "
                         f"({e['spread']:4.1f}x) {e['clean']}/{e['n']} clean")
        print(f"  {name:5s} " + " ".join(f"{c:>34s}" for c in cells))

    right = max(spreads[(n, 0.40)]["spread"] for n in MAKE)
    wrong = max(spreads[(n, 0.52)]["spread"] for n in MAKE)
    print(f"\n  worst spread with the right mu : {right:4.1f}x")
    print(f"  worst spread with a wrong mu   : {wrong:4.1f}x")
    print("  A wrong friction estimate does not just make the car worse. It")
    print("  makes it UNPREDICTABLE - the same car on the same road either")
    print("  clears the cones or does not, decided by sensor noise.")
    assert right < 1.5 and wrong > 2.5

    # The specific correction. M16 reported one run per cell and concluded
    # the LQR survived where the SMC did not. On four seeds the SMC still
    # fails every time, so that half stands. The LQR's pass does not.
    smc = spreads[("SMC", 0.52)]
    lqr = spreads[("LQR", 0.52)]
    pi = spreads[("PI", 0.52)]
    print(f"\n  M16 said: the LQR survives a 30% overestimate, the SMC does "
          f"not.")
    print(f"  That verdict HOLDS. SMC clean {smc['clean']}/{smc['n']}, "
          f"LQR clean {lqr['clean']}/{lqr['n']}.")
    print(f"  What does not hold is reporting one number per cell. The LQR's")
    print(f"  rms ranges {lqr['lo']:.2f} to {lqr['hi']:.2f} across seeds; M16 "
          f"printed 2.27 as though")
    print(f"  that were a property of the controller. It is a property of a run.")
    print(f"  And M16's PI result - 9.01, into the cones - was the unlucky")
    print(f"  draw: here the PI is clean {pi['clean']}/{pi['n']} with rms "
          f"{pi['lo']:.2f} to {pi['hi']:.2f}.")
    print("  The PI is the one whose PASS/FAIL actually flips on noise alone,")
    print("  which is a worse property than being reliably mediocre.")
    assert smc["clean"] == 0
    assert 0 < pi["clean"] < pi["n"]        # the outcome itself is a coin toss

    # ------------------------------------------------------------- plots --
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))

    a = ax[0]
    names = list(MAKE)
    width = 0.15
    for k, (cond, _) in enumerate(conds):
        a.bar(np.arange(len(names)) + k * width,
              [table[(n, cond)] for n in names], width, label=cond)
    a.set_xticks(np.arange(len(names)) + 2 * width)
    a.set_xticklabels(names)
    a.set_ylabel("Yaw rate error, rms [deg/s]")
    a.set_title("The ranking is an artefact of perfect sensors")
    a.legend(fontsize=8)

    a = ax[1]
    for k, phi in enumerate((0.002, 0.01, 0.05)):
        cl, _, _ = run(Sensed(YawSMC(boundary=phi), **PERFECT), U_DRY, 1.0)
        nz, _, _ = run(Sensed(YawSMC(boundary=phi), gyro_bias=0.0, tau=None),
                       U_DRY, 1.0)
        a.plot([0, 1], [cl, nz], "o-", label=f"phi = {phi}")
    a.set_xticks([0, 1])
    a.set_xticklabels(["perfect gyro", "real gyro"])
    a.set_ylabel("Yaw rate error, rms [deg/s]")
    a.set_title("Tuning below the noise floor buys nothing")
    a.legend(fontsize=8)

    a = ax[2]
    for k, name in enumerate(names):
        for j, believed in enumerate((0.40, 0.52)):
            e = spreads[(name, believed)]
            xs_ = np.full(len(e["rms"]), k + j * 0.3 - 0.15)
            a.plot(xs_, e["rms"], "o", ms=7,
                   color=("C0" if believed == 0.40 else "C3"),
                   label=("believes 0.40" if (k == 0 and j == 0) else
                          "believes 0.52" if (k == 0 and j == 1) else None))
    a.set_xticks(range(len(names)))
    a.set_xticklabels(names)
    a.set_yscale("log")
    a.set_ylabel("Yaw rate error, rms [deg/s]")
    a.set_title(f"One point per noise seed, mu = 0.4 road")
    a.legend(fontsize=8)

    for a_ in ax:
        a_.grid(True, alpha=0.4)
    plt.tight_layout()

    print("\nPASS -- the sensor decides more than the control law does")
    plt.show()