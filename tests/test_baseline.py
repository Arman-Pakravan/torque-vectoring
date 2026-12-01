# M11. The "before" picture.
#
# Every number Phase 3 reports is a comparison against this file. Nothing here
# is a check that the car is right - M9 settled that. This is characterisation:
# where does the bare car run out, and what does running out look like.
#
# Takes a couple of minutes. Two bisections and a dozen FMVSS runs.

import numpy as np
import matplotlib.pyplot as plt

from maneuvers import lane_change as lc
from maneuvers.driver import pure_pursuit
from maneuvers.run import (COS, double_lane_change, fmvss126_result,
                           lane_change_result, lateral_accel, max_clean_speed,
                           sine_with_dwell, steer_for_03g)
from vehicle import loads, tires
from vehicle import params as p
from vehicle.kinematics import slips

U_FMVSS = 22.22   # m/s, the 80 km/h the regulation specifies


if __name__ == "__main__":
    # --- how fast can the bare car get through the cones ---------------------

    # dt = 0.002 for the bisections. Checked against 0.001: same answer to the
    # centimetre per second, half the runtime, and there are a lot of runs here.
    print("ISO 3888-2, fastest clean entry speed")
    surfaces = ((1.00, "dry"), (0.80, "damp"), (0.60, "wet"),
                (0.50, "greasy"), (0.35, "snow"))
    limits = {}
    for mu, name in surfaces:
        limits[mu] = max_clean_speed(mu=mu, dt=0.002)
        print(f"  mu = {mu:.2f} ({name:6s}) : {limits[mu]:5.2f} m/s  "
              f"({3.6 * limits[mu]:5.1f} km/h)")
    assert 12.0 < limits[1.0] < 20.0, limits[1.0]
    assert limits[0.35] < limits[0.6] < limits[1.0], "less grip should mean less speed"

    # --- is it the car that runs out, or the driver? -------------------------
    #
    # Worth settling before Phase 3 measures anything. If the driver were the
    # binding constraint, a better controller would not move this number and
    # the whole project would be measuring the wrong thing.

    u_fail = limits[1.0] + 0.3
    t, x = double_lane_change(u_fail)
    ay = lateral_accel(t, x)
    # Only while the course is asking for something. The run carries on past
    # the last cone and that straight-line tail would dilute the figure.
    active = np.where((x[:, 3] > 10.0) & (x[:, 3] < 55.0))[0][::10]
    used = []
    for j in active:
        d = pure_pursuit(x[j], lc.path_y)
        a, k = slips(x[j], x[j, 6:10], d)
        fz = loads.vertical(0.0, ay[j])
        fx, fy = tires.combined(a, k, fz)
        used.append(np.max(np.hypot(fx, fy) / tires.peak_force(fz)))
    used = np.array(used)
    saturated = float(np.mean(used > 0.99))

    print(f"\nat {u_fail:.2f} m/s, just over the edge:")
    print(f"  some tyre at 99%+ of budget for {100 * saturated:.0f} % of the "
          f"course (X = 10 to 55 m)")
    print(f"  peak ay {np.max(np.abs(ay)) / p.G:.3f} g against "
          f"{0.887:.3f} g steady (a transient never gets the steady figure)")
    print("  -> grip limited, not driver limited. The metric is measuring the car.")
    assert saturated > 0.5, "driver, not car, is the limit - Phase 3 would be pointless"

    # --- FMVSS 126, the regulation that made ESC mandatory -------------------

    d03 = steer_for_03g(U_FMVSS)
    print(f"\nFMVSS 126 at {3.6 * U_FMVSS:.0f} km/h, "
          f"delta(0.3 g) = {np.degrees(d03):.2f} deg")
    print(f"  {'amplitude':>12s} {'mu':>5s} {'r@1s':>7s} {'r@1.75s':>8s} "
          f"{'disp':>6s} {'beta':>6s}   verdict")

    fmvss = {}
    for mu in (1.0, 0.5):
        for scale in (3.5, 6.5):
            t, x = sine_with_dwell(U_FMVSS, scale * d03, t_end=COS + 3.0, mu=mu)
            r = fmvss126_result(t, x)
            fmvss[(mu, scale)] = r
            verdict = ("pass" if r["passes"] else
                       "FAIL " + ("unstable" if not r["stable"] else "unresponsive"))
            print(f"  {scale:9.1f}x    {mu:5.2f} {r['ratio_1s']:7.3f} "
                  f"{r['ratio_175s']:8.3f} {r['displacement']:5.2f}m "
                  f"{np.degrees(r['peak_sideslip']):5.1f}d   {verdict}")

    assert fmvss[(1.0, 6.5)]["passes"], "baseline should pass on dry tarmac"
    assert not fmvss[(0.5, 3.5)]["stable"], "should go unstable on a wet road"

    print("\n  The bare car already passes on dry tarmac, because it understeers")
    print("  by design - this test catches cars that spin, and ploughing is not")
    print("  spinning. On a wet road it fails both stability criteria.")
    print("  For Phase 3 this is a guard, not a target: a controller that buys")
    print("  lane-change speed by making the car loose has to not break it.")

    # --- what failure looks like ---------------------------------------------

    print(f"\nbaseline numbers for Phase 3 to beat")
    print(f"  max clean lane change, dry : {limits[1.0]:.2f} m/s")
    print(f"  max clean lane change, wet : {limits[0.6]:.2f} m/s")
    print(f"  FMVSS 126 dry 6.5x         : pass")
    print(f"  FMVSS 126 wet 3.5x         : fail, "
          f"{np.degrees(fmvss[(0.5, 3.5)]['peak_sideslip']):.1f} deg of sideslip")

    print("\nPASS -- baseline characterised")

    # --- plots ---------------------------------------------------------------

    fig, ax = plt.subplots(2, 2, figsize=(14, 8))

    a0 = ax[0, 0]
    for x0, x1, w, c in lc.SECTIONS:
        if w is None:
            continue
        for edge in (c - w / 2, c + w / 2):
            a0.plot([x0, x1], [edge, edge], "k-", lw=2.5)
    for u, col in ((limits[1.0], "C0"), (limits[1.0] + 1.5, "C3")):
        _, xx = double_lane_change(u)
        ok = lane_change_result(_, xx)["clean"]
        a0.plot(xx[:, 3], xx[:, 4], color=col, lw=1.6,
                label=f"{u:.1f} m/s, {'clean' if ok else 'cones'}")
    a0.set_xlim(-2, 70)
    a0.set_xlabel("X [m]")
    a0.set_ylabel("Y [m]")
    a0.set_title("Dry: either side of the edge")
    a0.legend(fontsize=8, loc="upper left")

    a1 = ax[0, 1]
    mus = np.array(sorted(limits))
    a1.plot(mus, 3.6 * np.array([limits[m] for m in mus]), "o-")
    a1.set_xlabel("Friction coefficient")
    a1.set_ylabel("Fastest clean entry speed [km/h]")
    a1.set_title("How much the road is worth")

    a2 = ax[1, 0]
    for mu, col in ((1.0, "C0"), (0.5, "C3")):
        t, x = sine_with_dwell(U_FMVSS, 3.5 * d03, t_end=COS + 3.0, mu=mu)
        a2.plot(t, np.degrees(x[:, 2]), color=col, label=f"mu = {mu:.1f}")
    a2.axvline(COS, color="k", ls=":", lw=1)
    a2.axvline(COS + 1.00, color="C7", ls="--", lw=1)
    a2.axvline(COS + 1.75, color="C7", ls="--", lw=1)
    a2.set_xlabel("Time [s]")
    a2.set_ylabel("Yaw rate [deg/s]")
    a2.set_title("FMVSS 126 sine-with-dwell, 3.5x")
    a2.legend(fontsize=8)

    a3 = ax[1, 1]
    for mu, col in ((1.0, "C0"), (0.5, "C3")):
        t, x = sine_with_dwell(U_FMVSS, 3.5 * d03, t_end=COS + 3.0, mu=mu)
        a3.plot(t, np.degrees(np.arctan2(x[:, 1], x[:, 0])), color=col,
                label=f"mu = {mu:.1f}")
    a3.set_xlabel("Time [s]")
    a3.set_ylabel("Sideslip angle [deg]")
    a3.set_title("Sideslip: the car losing its line")
    a3.legend(fontsize=8)

    for row in ax:
        for a_ in row:
            a_.grid(True)

    plt.tight_layout()
    plt.show()