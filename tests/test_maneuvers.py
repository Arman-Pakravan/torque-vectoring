# M10. The manoeuvre library and a driver that can follow a path.
#
# Nothing new in the car here. What gets built is the test rig: the ISO 3888-2
# course, the standard steering inputs, and a driver model. From M11 onwards
# every run - baseline and controlled alike - goes through maneuvers/run.py, so
# comparisons are always like for like.

import numpy as np
import matplotlib.pyplot as plt

from maneuvers import lane_change as lc
from maneuvers.driver import sine_dwell, step
from maneuvers.run import double_lane_change, lane_change_result, step_steer
from vehicle import params as p

SAFE = 12.0   # m/s entry speed the car should manage comfortably


if __name__ == "__main__":
    # 1. The course matches the standard.
    lengths = [x1 - x0 for x0, x1, _, _ in lc.SECTIONS]
    assert np.allclose(lengths, [12.0, 13.5, 11.0, 12.5, 12.0]), lengths
    assert abs(lc.LENGTH - 61.0) < 1e-9
    w1, w3, w5 = lc.SECTIONS[0][2], lc.SECTIONS[2][2], lc.SECTIONS[4][2]
    assert abs(w1 - (1.1 * p.VEHICLE_WIDTH + 0.25)) < 1e-9
    assert abs(w3 - (p.VEHICLE_WIDTH + 1.0)) < 1e-9
    assert abs(w5 - max(1.3 * p.VEHICLE_WIDTH + 0.25, 3.0)) < 1e-9
    print(f"ISO 3888-2 course        : {lc.LENGTH:.0f} m, sections "
          f"{'/'.join(f'{l:g}' for l in lengths)} m, offset {lc.OFFSET:.1f} m")
    print(f"  lane widths            : {w1:.3f} / {w3:.3f} / {w5:.3f} m")
    print(f"  clearance each side    : {(w1 - p.VEHICLE_WIDTH) / 2:.3f} / "
          f"{(w3 - p.VEHICLE_WIDTH) / 2:.3f} / "
          f"{(w5 - p.VEHICLE_WIDTH) / 2:.3f} m")

    # 2. The reference path sits where the lanes are, and moves smoothly.
    assert abs(float(lc.path_y(6.0))) < 1e-12
    assert abs(float(lc.path_y(31.0)) - lc.OFFSET) < 1e-12
    assert abs(float(lc.path_y(55.0))) < 1e-12
    # The reference, driven at its own heading, fits between the cones.
    xs = np.linspace(0, lc.LENGTH, 4001)
    ys = lc.path_y(xs)
    heading = np.arctan2(np.gradient(ys, xs), 1.0)
    assert lc.clean(xs, ys, heading), "the reference path itself hits cones"
    curvature = np.max(np.abs(np.gradient(np.gradient(ys, xs), xs)))
    print(f"  reference path         : clean, tightest radius {1 / curvature:.1f} m")

    # But following it exactly is not on, and that is the point. A reference is
    # a guide; the cones are the test. Real drivers aim through the gaps.
    for u in (SAFE, 18.0):
        print(f"    tracking it at {u:4.1f} m/s would need "
              f"{lc.path_demand(u) / p.G:.2f} g (car has 0.89)")
    assert lc.path_demand(SAFE) > 0.9 * p.G

    # 3. Cone detection. Park the car well outside and make sure it notices.
    assert lc.clean(np.array([6.0]), np.array([0.0]), np.array([0.0]))
    assert not lc.clean(np.array([6.0]), np.array([1.5]), np.array([0.0]))
    # And catch a car that is centred but slewed: the corners swing out even
    # when the middle of the car is exactly on the line.
    assert not lc.clean(np.array([6.0]), np.array([0.0]), np.radians([25.0]))
    print("  cone check             : catches lateral error and yaw-induced sweep")

    # 4. Steering inputs. The step ramps rather than jumping, and the
    #    sine-with-dwell actually dwells.
    assert step(0.0, 0.1) == 0.0 and abs(step(5.0, 0.1) - 0.1) < 1e-12
    assert abs(sine_dwell(0.0, 0.1)) < 1e-12
    t0 = 0.5 + 0.75 / 0.7          # three quarters of a cycle in
    held = [sine_dwell(s, 0.1) for s in np.linspace(t0 + 1e-3, t0 + 0.499, 40)]
    assert np.allclose(held, -0.1, atol=1e-12), "the dwell is not holding"
    assert sine_dwell(t0 + 0.51, 0.1) > -0.1, "the dwell did not release"
    t_done = 0.5 + 1.0 / 0.7 + 0.5
    assert abs(sine_dwell(t_done + 0.01, 0.1)) < 1e-12, "input should stop after one cycle"
    print(f"\nsine-with-dwell          : 0.7 Hz, holds from t = {t0:.3f} s "
          f"for 0.5 s, then finishes")

    # 5. A step steer through the rig should land on the numbers M5 and M9
    #    already established, which says the rig is not changing the car.
    DELTA = 0.03
    t, x = step_steer(20.0, DELTA, t_end=8.0, hold=20.0)
    r_ref = 20.0 / (p.WHEELBASE + p.K_US * 400.0 / p.G) * DELTA
    err = abs(x[-1, 2] / r_ref - 1)
    print(f"step steer through rig   : r = {x[-1, 2]:.5f} vs bicycle "
          f"{r_ref:.5f} rad/s  ({100 * err:.2f} %)")
    assert err < 0.05

    # 6. The milestone's own gate: get round the course cleanly.
    print(f"\nlane change, entry speed sweep")
    best = None
    for u in (8.0, 10.0, 12.0, 14.0, 16.0, 18.0):
        t, x = double_lane_change(u)
        res = lane_change_result(t, x)
        mark = "clean" if res["clean"] else f"cone by {res['worst_overshoot']:.2f} m"
        print(f"  {u:4.1f} m/s ({3.6 * u:4.1f} km/h) : {mark:16s} "
              f"peak ay {res['peak_ay'] / p.G:.2f} g, "
              f"yaw {np.degrees(res['peak_yaw_rate']):4.1f} deg/s, "
              f"sideslip {np.degrees(res['peak_sideslip']):4.2f} deg")
        if res["clean"]:
            best = u

    t, x = double_lane_change(SAFE)
    res = lane_change_result(t, x)
    assert res["clean"], f"should be clean at {SAFE} m/s, overshot by " \
                         f"{res['worst_overshoot']:.3f} m"
    print(f"\nfastest clean pass here  : {best:.1f} m/s "
          f"({3.6 * best:.0f} km/h). M11 finds the real edge.")

    print("\nPASS -- course built, driver follows it, inputs behave")

    # --- plots ---------------------------------------------------------------

    fig = plt.figure(figsize=(15, 7))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])

    ax0 = fig.add_subplot(gs[0, :])
    for x0, x1, w, c in lc.SECTIONS:
        if w is None:
            continue
        for edge in (c - w / 2, c + w / 2):
            ax0.plot([x0, x1], [edge, edge], "k-", lw=2.5)
        ax0.plot([x0, x0, np.nan, x1, x1], [c - w / 2, c + w / 2, np.nan,
                                            c - w / 2, c + w / 2], "k:", lw=0.8)
    xs = np.linspace(0, lc.LENGTH, 500)
    ax0.plot(xs, lc.path_y(xs), "--", color="C7", lw=1, label="reference path")
    for u, style in ((12.0, "C0-"), (18.0, "C3-")):
        _, xx = double_lane_change(u)
        ok = lane_change_result(_, xx)["clean"]
        ax0.plot(xx[:, 3], xx[:, 4], style, lw=1.6,
                 label=f"{u:.0f} m/s ({'clean' if ok else 'cones'})")
    ax0.set_xlabel("X [m]")
    ax0.set_ylabel("Y [m]")
    ax0.set_title("ISO 3888-2 obstacle avoidance course")
    ax0.set_xlim(-2, 63)
    ax0.legend(fontsize=8, loc="upper left")
    ax0.grid(True)

    ax1 = fig.add_subplot(gs[1, 0])
    tt = np.linspace(0, 4.0, 2000)
    ax1.plot(tt, [np.degrees(sine_dwell(s, np.radians(6.0))) for s in tt])
    ax1.axvspan(0.5 + 0.75 / 0.7, 0.5 + 0.75 / 0.7 + 0.5, color="C3", alpha=0.15,
                label="0.5 s dwell")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Steer angle [deg]")
    ax1.set_title("Sine with dwell (FMVSS 126)")
    ax1.legend(fontsize=8)
    ax1.grid(True)

    ax2 = fig.add_subplot(gs[1, 1])
    for u, style in ((12.0, "C0-"), (18.0, "C3-")):
        tt2, xx = double_lane_change(u)
        ax2.plot(xx[:, 3], np.degrees(xx[:, 2]), style, lw=1.4, label=f"{u:.0f} m/s")
    ax2.set_xlabel("X [m]")
    ax2.set_ylabel("Yaw rate [deg/s]")
    ax2.set_title("Yaw rate through the course")
    ax2.legend(fontsize=8)
    ax2.grid(True)

    plt.tight_layout()
    plt.show()