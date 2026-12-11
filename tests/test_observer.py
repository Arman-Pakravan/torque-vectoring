# M20. Estimating the state nobody can measure.
#
# M17 proved that every controller here reads lateral velocity, that no road
# car can measure it, and that taking it away changed all three controllers.
# It stopped there, with two cases: the truth, and zero. The case a real car
# actually has is the third one, an ESTIMATE, and this is it.
#
# Three results, and the last one is the one I would lead with in a review.
#
#   1  The kinematic estimator - integrate a_y - r*u, no vehicle model at
#      all - is WORSE THAN ASSUMING NO SIDESLIP. Bias integrates, and the
#      dominant bias is not even the accelerometer's.
#
#   2  The model-based estimator looks worthless on the dry lane change. It
#      is not broken. That run happens to sit 0.4% away from this car's
#      zero-sideslip speed, where the model correctly says v is about zero
#      and so does doing nothing. The manoeuvre I had been using since M10
#      was, by coincidence, the single worst speed at which to evaluate a
#      sideslip estimator.
#
#   3  The fused estimator beats assuming zero by 36% on dry and LOSES to it
#      on snow, because the model term inside it is a linear steady-state
#      identity and the rear tyres are saturated. That is the third time in
#      this project that a linear tyre model has failed in exactly the place
#      where the thing it is being asked about matters most - M16's sliding
#      mode blow-up, M17's wrong-mu lottery, and now this.
#
# And in closed loop, feeding the SMC the estimate instead of the truth
# improves three runs out of four and puts the fourth into the cones. Better
# median, new tail. For something that is nominally a safety system, that is
# the wrong trade, and it is not visible at all from a single run.
#
# About twenty minutes. Thirty-two simulations, most of them the ensembles.

import numpy as np
import matplotlib.pyplot as plt

from control import sensors
from control.lqr import YawLQR
from control.observer import (OBSERVERS, FusedObserver, KinematicObserver,
                              ModelObserver, ZeroObserver, steady_state_v)
from control.reference import tracking
from control.sensors import Sensed, lateral_accel, noise_track, _read
from control.smc import YawSMC
from maneuvers.run import (double_lane_change, lane_change_result,
                           lane_change_steer)
from vehicle import params as p
from vehicle.model import derivatives, initial_state

U_DRY, U_SNOW = 15.61, 10.40
SEEDS = (0, 1, 2, 3)
CR = 2.0 * p.C_ALPHA_R


def measurements(mu, u):
    """One run, and the signals an estimator would actually be handed.

    The observers here are passive - they do not touch the car - so they can
    all be scored against a single recorded trajectory instead of one run
    each. That is only legitimate because nothing feeds back; the closed
    loop section below re-runs properly.
    """
    ctrl = Sensed(YawLQR(mu=mu), observer=OBSERVERS["true"]())
    t, x = double_lane_change(u, controller=ctrl, mu=mu)
    steer = lane_change_steer(x)
    ay = np.array([lateral_accel(x[i, :10], steer[i], mu) for i in range(len(t))])
    r_track = noise_track(60.0, seed=0)
    a_track = noise_track(60.0, seed=1783)
    r_meas = (x[:, 2] + sensors.GYRO_BIAS
              + sensors.GYRO_NOISE * np.array([_read(r_track, s) for s in t]))
    a_meas = (ay + sensors.ACCEL_BIAS
              + sensors.ACCEL_NOISE * np.array([_read(a_track, s) for s in t]))
    return t, x, r_meas, a_meas


def score(obs, t, x, r_meas, a_meas):
    """Integrate an observer along a recorded run and compare to the truth."""
    z = np.zeros(obs.n_states)
    est = np.empty(len(t))
    for i in range(len(t)):
        est[i] = obs.estimate(z, r_meas[i], x[i, 0], x[i, 1])
        if obs.n_states:
            step = (t[i + 1] - t[i]) if i + 1 < len(t) else 0.0
            z = z + step * obs.derivatives(z, a_meas[i], r_meas[i],
                                           x[i, 0], x[i, 1])
    err = est - x[:, 1]
    return est, float(np.sqrt(np.mean(err ** 2))), float(err[-1])


def closed_loop(make, observer, mu, u, seed=0, believed=None):
    ctrl = Sensed(make(mu=believed if believed is not None else mu,
                       allocator="constrained"),
                  observer=OBSERVERS[observer](), gyro_bias=0.0, tau=None,
                  seed=seed)
    t, x = double_lane_change(u, controller=ctrl, mu=mu)
    tr = tracking(t, x, lane_change_steer(x), mu, ctrl.factor)
    return (float(np.degrees(tr["rms_error"])),
            bool(lane_change_result(t, x)["clean"]))


if __name__ == "__main__":
    # ----------------------------------------------------------------- 1 --
    # The measurement model, before anything is estimated from it.
    #
    # An accelerometer reads specific force, not acceleration. The planar
    # chassis has vdot = Fy/m - r*u, so the instrument should read exactly
    # Fy/m. If that identity is off, every estimator below inherits the
    # error and none of the comparisons mean anything.
    print("the measurement model")
    state = initial_state(20.0, delta=0.05, v0=0.5, r0=0.30)
    d = derivatives(0.0, state, 0.05, np.zeros(4))
    reading = lateral_accel(state, 0.05)
    expected = d[1] + state[2] * state[0]       # vdot + r*u
    print(f"  accelerometer reads   {reading:+.8f} m/s^2")
    print(f"  vdot + r*u            {expected:+.8f} m/s^2")
    assert abs(reading - expected) < 1e-9

    # ----------------------------------------------------------------- 2 --
    # The model term, and the speed at which it has nothing to say.
    print("\nthe steady-state identity")
    u_zero = np.sqrt(p.B * p.WHEELBASE * CR / (p.MASS * p.A))
    print(f"  zero-sideslip speed     {u_zero:5.2f} m/s")
    for u in (8.0, U_SNOW, U_DRY, 25.0):
        print(f"    at {u:5.2f} m/s the model says  v = {steady_state_v(1.0, u):+.3f} * r")
    print(f"  the dry lane change runs at {U_DRY} m/s, which is "
          f"{abs(U_DRY / u_zero - 1) * 100:.1f}% away from it.")
    print("  So on that manoeuvre the model predicts almost no sideslip, and")
    print("  neither does assuming none. Of all the speeds to have been")
    print("  using since M10, this is the worst one for testing an estimator.")
    assert abs(U_DRY / u_zero - 1) < 0.01
    # Below the zero-sideslip speed the rear axle leads the corner, above it
    # the car runs nose-out. The sign flip is the physics, not a bug.
    assert steady_state_v(1.0, 8.0) > 0 and steady_state_v(1.0, 25.0) < 0

    # ----------------------------------------------------------------- 3 --
    # How good the estimates actually are, open loop.
    print("\nestimator accuracy, rms error in lateral velocity [m/s]")
    built = [ZeroObserver(), KinematicObserver(), ModelObserver(),
             FusedObserver()]
    results = {}
    traces = {}
    for mu, u, label in ((1.0, U_DRY, "dry "), (0.4, U_SNOW, "snow")):
        t, x, r_meas, a_meas = measurements(mu, u)
        traces[label] = (t, x, r_meas, a_meas)
        peak = np.abs(x[:, 1]).max()
        print(f"  {label} u={u}, peak |v| {peak:.3f} m/s "
              f"({np.degrees(np.arctan2(peak, u)):.1f} deg of sideslip)")
        for obs in built:
            est, rms, drift = score(obs, t, x, r_meas, a_meas)
            results[(label, obs.name)] = (est, rms, drift)
            print(f"    {obs.name:12s} rms {rms:5.3f}   final error "
                  f"{drift:+6.3f}")

    # The kinematic one is model-free and correct at any slip angle, and it
    # is still the worst of the four, because it integrates. The dominant
    # term is not the accelerometer bias either: a 1 deg/s gyro bias enters
    # through r*u, which at 15.6 m/s is 0.27 m/s^2 - nearly three times the
    # accelerometer's own 0.10.
    gyro_term = sensors.GYRO_BIAS * U_DRY
    print(f"\n  why the kinematic one drifts: accelerometer bias "
          f"{sensors.ACCEL_BIAS:.2f} m/s^2,")
    print(f"  but the gyro bias enters through r*u as "
          f"{gyro_term:.2f} m/s^2. The gyro dominates.")
    assert gyro_term > 2.0 * sensors.ACCEL_BIAS
    assert results[("dry ", "kinematic")][1] > results[("dry ", "v = 0")][1]

    # Fused beats doing nothing on dry, and loses to it on snow.
    dry_zero = results[("dry ", "v = 0")][1]
    dry_fused = results[("dry ", "fused")][1]
    snow_zero = results[("snow", "v = 0")][1]
    snow_fused = results[("snow", "fused")][1]
    print(f"\n  fused vs assuming zero:")
    print(f"    dry  {dry_zero:.3f} -> {dry_fused:.3f}  "
          f"({(1 - dry_fused / dry_zero) * 100:+.0f}%)")
    print(f"    snow {snow_zero:.3f} -> {snow_fused:.3f}  "
          f"({(1 - snow_fused / snow_zero) * 100:+.0f}%)")
    print("  The model term is a steady-state identity from LINEAR tyres. On")
    print("  snow the rear tyres are saturated, the identity is wrong, and")
    print("  the estimator is worst exactly where sideslip matters most.")
    print("  Third time a linear tyre model has done this: M16, M17, now M20.")
    assert dry_fused < 0.75 * dry_zero
    assert snow_fused > snow_zero

    # ----------------------------------------------------------------- 4 --
    # Closed loop. A better estimate of a state is not the same thing as a
    # better car, and this is where that gets measured rather than assumed.
    print(f"\nclosed loop, dry u={U_DRY}, one seed [rms deg/s]")
    print(f"  {'':6s} {'true v':>12s} {'v = 0':>12s} {'estimated':>12s}")
    for name, make in (("LQR", YawLQR), ("SMC", YawSMC)):
        row = []
        for obs in ("true", "zero", "fused"):
            rms, clean = closed_loop(make, obs, 1.0, U_DRY)
            row.append(f"{rms:6.2f} {'ok' if clean else 'CONES'}")
        print(f"  {name:6s} " + " ".join(f"{c:>12s}" for c in row))

    print(f"\nclosed loop, snow mu=0.4 u={U_SNOW}, {len(SEEDS)} seeds each")
    print("  (M17's lesson: at this operating point one run is not a "
          "measurement)")
    ensembles = {}
    for name, make in (("LQR", YawLQR), ("SMC", YawSMC)):
        for obs in ("true", "zero", "fused"):
            out = [closed_loop(make, obs, 0.4, U_SNOW, seed=s) for s in SEEDS]
            rms = [o[0] for o in out]
            clean = sum(o[1] for o in out)
            ensembles[(name, obs)] = (rms, clean)
            marks = " ".join(f"{r:6.2f}{'' if c else '!'}" for r, c in out)
            print(f"  {name} {obs:6s}: {marks}   clean {clean}/{len(SEEDS)}"
                  f"   spread {max(rms) / min(rms):5.1f}x")

    # The result worth the milestone.
    smc_true = ensembles[("SMC", "true")]
    smc_zero = ensembles[("SMC", "zero")]
    smc_fused = ensembles[("SMC", "fused")]
    print(f"\n  The SMC with an estimate is BETTER than either alternative on")
    print(f"  three seeds out of four: median {np.median(smc_fused[0]):.2f} "
          f"against {np.median(smc_zero[0]):.2f} for assuming zero and "
          f"{np.median(smc_true[0]):.2f} for")
    print(f"  the truth. The fourth seed hits the cones.")
    print(f"  Better median, new tail. For something that is nominally a")
    print(f"  safety function that is the wrong way round, and four seeds is")
    print(f"  nowhere near enough to put a number on how often it happens.")
    assert np.median(smc_fused[0]) < np.median(smc_zero[0])
    assert smc_fused[1] < len(SEEDS)            # the tail is real
    assert smc_true[1] == len(SEEDS) and smc_zero[1] == len(SEEDS)
    # The LQR does not do this. Whatever the mechanism, it is specific to the
    # controller that inverts a model to decide what to do.
    assert ensembles[("LQR", "fused")][1] == len(SEEDS)

    # ------------------------------------------------------------- plots --
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))

    for a, label in zip(ax[:2], ("dry ", "snow")):
        t, x, _, _ = traces[label]
        a.plot(t, x[:, 1], "k-", lw=2.0, label="true")
        for obs in built:
            if obs.name == "v = 0":
                continue
            est = results[(label, obs.name)][0]
            a.plot(t, est, lw=1.3,
                   label=f"{obs.name} ({results[(label, obs.name)][1]:.3f})")
        a.set_xlabel("Time [s]")
        a.set_ylabel("Lateral velocity [m/s]")
        a.set_title(f"{'Dry, 15.61 m/s' if label == 'dry ' else 'Snow, 10.4 m/s'}"
                    f"  (rms error in brackets)")
        a.legend(fontsize=8)
        a.set_ylim(-1.6, 1.6)

    a = ax[2]
    for k, name in enumerate(("LQR", "SMC")):
        for j, obs in enumerate(("true", "zero", "fused")):
            rms, clean = ensembles[(name, obs)]
            a.plot(np.full(len(rms), k + j * 0.26 - 0.26), rms,
                   "o" if clean == len(SEEDS) else "X", ms=8, color=f"C{j}",
                   label=(f"{obs}" if k == 0 else None))
    a.set_xticks([0, 1])
    a.set_xticklabels(["LQR", "SMC"])
    a.set_yscale("log")
    a.set_ylabel("Yaw rate error, rms [deg/s]")
    a.set_title("Snow, one point per noise seed\nX = at least one seed hit cones")
    a.legend(fontsize=8)

    for a_ in ax:
        a_.grid(True, alpha=0.4)
    plt.tight_layout()

    print("\nPASS -- a better estimate is not the same as a better car")
    plt.show()