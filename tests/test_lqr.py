# M14. Gain-scheduled LQR - and the discovery that the control law is not
# what is holding the car back.
#
# Three things get checked here. That the design model is actually this car
# (if it is not, the gains are optimal for some other vehicle). That the
# gains are right (two of them have closed-form answers). And then the
# question the milestone turned out to be about: does a better control law
# make the car faster?
#
# Takes about three minutes, most of it bisections.

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigvals

from control.allocation import moment_of
from control.lqr import (MZ_MAX, R_MAX, SPEED_GRID, V_MAX, Z_MAX, YawLQR,
                         design, plant, steady_state)
from control.pi import YawPI
from control.reference import tracking
from maneuvers.run import (COS, double_lane_change, fmvss126_result,
                           lane_change_result, lane_change_steer,
                           max_clean_speed, sine_with_dwell, steer_for_03g)
from vehicle import params as p

U_BASE = 15.61
U_FMVSS = 22.22


if __name__ == "__main__":
    # 1. Is the design model this car? The bicycle model's steady-state yaw
    #    gain has to be the one M2 worked out by hand and M9 measured off a
    #    skidpad. Three routes, one number.
    print("design model vs the car")
    for u in (10.0, 20.0, 30.0):
        _, r = steady_state(u)
        want = u / (p.WHEELBASE + p.K_US * u * u / p.G)
        assert abs(r / want - 1) < 1e-9, (u, r, want)
        print(f"  u = {u:4.0f} m/s : r/delta = {r:6.4f} /s, "
              f"hand calculation {want:6.4f}")

    # 2. The integral gain has a closed form, sqrt(Qz/R), whatever the car is.
    #    A free check that the solver was handed what it was meant to be.
    k = design(20.0)
    assert abs(k[2] - np.sqrt((1 / Z_MAX ** 2) / (1 / MZ_MAX ** 2))) < 1e-6
    print(f"  integral gain       : {k[2]:.0f} = sqrt(Qz/R), exactly")

    # 3. Every scheduled design is stable, and not by a whisker.
    worst = -np.inf
    for u in SPEED_GRID:
        A, B, _ = plant(u)
        Aa = np.zeros((3, 3))
        Aa[:2, :2] = A
        Aa[2, 1] = 1.0
        Ba = np.vstack((B, [[0.0]]))
        ev = eigvals(Aa - Ba @ design(u).reshape(1, 3))
        worst = max(worst, float(np.max(ev.real)))
        assert np.all(ev.real < 0), (u, ev)
    print(f"  closed-loop poles   : all stable, slowest is {worst:.2f} /s")

    # 4. Scheduling is doing something. Not much of it shows in the yaw gain -
    #    that only moves 1.3x - but the lateral velocity gain changes by a
    #    factor of 34, because sideslip is the part of the car's behaviour
    #    that depends most on speed. It even changes sign with speed, which
    #    the steady_state check above shows.
    gains = np.array([design(u) for u in SPEED_GRID])
    spreads = gains.max(axis=0) / gains.min(axis=0)
    assert spreads[0] > 5.0, spreads
    print(f"  gain spread 5-40 m/s: lateral velocity {spreads[0]:.0f}x, "
          f"yaw rate {spreads[1]:.2f}x, integral {spreads[2]:.2f}x")

    # 5. Against the hand-tuned PI, on tracking.
    runs = {}
    for name, c in (("bare", None), ("PI", YawPI()), ("LQR", YawLQR())):
        t, x = double_lane_change(U_BASE, controller=c)
        runs[name] = (t, x, tracking(t, x, lane_change_steer(x)))
    print(f"\nyaw tracking at {U_BASE:.2f} m/s")
    for name in ("bare", "PI", "LQR"):
        tr = runs[name][2]
        print(f"  {name:4s} : rms {np.degrees(tr['rms_error']):5.2f} deg/s, "
              f"peak {np.degrees(tr['peak_error']):5.2f}")
    assert runs["LQR"][2]["rms_error"] < runs["PI"][2]["rms_error"], \
        "LQR should beat the hand-tuned gains"
    print(f"  and nobody tuned a gain by hand to get there")

    # 6. Now the headline, and the surprise.
    print(f"\nfastest clean ISO 3888-2, dry")
    speeds = {}
    for name, mk in (("PI", lambda: YawPI()), ("LQR", lambda: YawLQR())):
        speeds[name] = max_clean_speed(mu=1.0, dt=0.002, lo=15.0, hi=18.0,
                                       controller=mk())
        print(f"  {name:4s} : {speeds[name]:5.2f} m/s")
    print(f"  bare : 15.61 m/s (M11)")

    # 7. Why they are the same. Hand the controller more authority and see
    #    whether it uses it. This is the whole finding of the milestone.
    print(f"\ngive the LQR more yaw moment to play with:")
    moment_sweep = {}
    for mm in (4000.0, 8000.0, 16000.0, 30000.0):
        v = max_clean_speed(mu=1.0, dt=0.002, lo=15.0, hi=18.0,
                            controller=YawLQR(max_moment=mm))
        t, x = double_lane_change(16.4, controller=YawLQR(max_moment=mm))
        d = lane_change_steer(x)
        tq = np.array([YawLQR(max_moment=mm)(0.0, x[i], d[i], x[i, 10:])[0]
                       for i in range(0, len(t), 20)])
        moment_sweep[mm] = (v, float(np.abs(tq).max()))
        print(f"  max_moment {mm:6.0f} Nm : {v:5.2f} m/s, "
              f"peak {np.abs(tq).max():5.0f} Nm/wheel "
              f"(motors have {p.T_MOTOR_MAX:.0f})")

    vs = [moment_sweep[m][0] for m in sorted(moment_sweep)]
    assert max(vs) - min(vs) < 0.15, \
        "if more moment helped, the bottleneck would not be the allocator"
    print(f"\n  Quadrupling the available yaw moment changes the lane-change")
    print(f"  speed by {max(vs) - min(vs):.2f} m/s. At 16000 Nm the controller is")
    print(f"  asking for more torque than the motors have, and still nothing.")
    print(f"  The torque is not becoming force: at the limit the outside")
    print(f"  tyres have spent their grip laterally, and a longitudinal")
    print(f"  demand on a saturated tyre is scaled straight back out by the")
    print(f"  friction circle. The control law is not the bottleneck.")
    print(f"  The allocator is, and that is M15.")

    # 8. Still has to not break the regulation.
    d03 = steer_for_03g(U_FMVSS)
    for mu in (1.0, 0.5):
        r = fmvss126_result(*sine_with_dwell(U_FMVSS, 3.5 * d03, t_end=COS + 3.0,
                                             mu=mu, controller=YawLQR(mu=mu)))
        print(f"\nFMVSS 126 mu {mu:.1f} 3.5x : "
              f"{'pass' if r['passes'] else 'FAIL'}, "
              f"sideslip {np.degrees(r['peak_sideslip']):.1f} deg")
        assert r["passes"]

    print("\nPASS -- optimal gains, no hand tuning, and a diagnosis")

    # --- plots ---------------------------------------------------------------

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    fine = np.linspace(SPEED_GRID[0], SPEED_GRID[-1], 200)
    g = np.array([design(u) for u in fine])
    a = ax[0]
    a.plot(fine, g[:, 0], label="on lateral velocity")
    a.plot(fine, g[:, 1], label="on yaw rate error")
    a.plot(fine, g[:, 2], label="on the integral")
    a.plot(SPEED_GRID, gains[:, 1], "ko", ms=4, label="schedule points")
    a.set_yscale("log")
    a.set_xlabel("Speed [m/s]")
    a.set_ylabel("Gain [Nm per unit state]")
    a.set_title("One design per speed, interpolated between")
    a.legend(fontsize=7)

    a = ax[1]
    t, x, tr = runs["LQR"]
    a.plot(x[:, 3], np.degrees(tr["reference"]), "--", color="C0", lw=1.0,
           alpha=0.7, label="LQR: asked for")
    for name, col in (("bare", "C3"), ("PI", "C2"), ("LQR", "C0")):
        _, xx, trr = runs[name]
        a.plot(xx[:, 3], np.degrees(trr["actual"]), color=col, lw=1.3,
               label=f"{name} ({np.degrees(trr['rms_error']):.2f} rms)")
    a.set_xlim(0, 62)
    a.set_xlabel("X [m]")
    a.set_ylabel("Yaw rate [deg/s]")
    a.set_title(f"Tracking at {U_BASE:.2f} m/s")
    a.legend(fontsize=7)

    a = ax[2]
    ms = sorted(moment_sweep)
    a.plot(ms, [moment_sweep[m][0] for m in ms], "o-", ms=6)
    a.axhline(15.61, color="C3", ls="--", lw=1.2, label="bare car, 15.61 m/s")
    a.set_ylim(15.4, 17.0)
    a.set_xlabel("Yaw moment the controller is allowed [Nm]")
    a.set_ylabel("Fastest clean entry speed [m/s]")
    a.set_title("More authority buys nothing")
    a.legend(fontsize=8)

    for a_ in ax:
        a_.grid(True)

    plt.tight_layout()
    plt.show()