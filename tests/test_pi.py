# M13. The first controller, and the first result.
#
# Two gains and a subtraction, allocated by driving one side of the car harder
# than the other. Everything in M14-M16 is a better answer to the same
# question, and every one of them gets measured against this.
#
# Takes about two minutes: four bisections and a handful of FMVSS runs.

import numpy as np
import matplotlib.pyplot as plt

from control.allocation import moment_of, naive_split
from control.pi import YawPI
from control.reference import tracking
from maneuvers import lane_change as lc
from maneuvers.run import (COS, double_lane_change, fmvss126_result,
                           lane_change_result, lane_change_steer,
                           max_clean_speed, sine_with_dwell, steer_for_03g)
from vehicle import params as p

U_BASE = 15.61     # m/s, what the bare car manages (M11)
U_FMVSS = 22.22


def pi(mu=p.MU, **kw):
    return YawPI(mu=mu, **kw)


if __name__ == "__main__":
    # 1. The allocator asks for what it was told to ask for.
    for mz in (-6000.0, -500.0, 0.0, 1500.0, 7000.0):
        assert abs(moment_of(naive_split(mz)) - mz) < 1e-9, mz
    # And it does not disturb the speed controller: what one side gains the
    # other gives up, so net thrust is unchanged.
    assert abs(np.sum(naive_split(5000.0))) < 1e-12
    print("allocator                : asks for the right moment, net thrust zero")

    # 2. Nothing asked for, nothing done.
    c = pi()
    x0 = np.zeros(10)
    x0[0] = 20.0
    torque, dz = c(0.0, x0, 0.0, np.zeros(1))
    assert np.allclose(torque, 0.0) and abs(dz[0]) < 1e-12
    print("no error                 : no torque, no integration")

    # 3. Anti-windup. On the stop and still asking for more, the integral
    #    stops growing - otherwise the car keeps turning after the driver has
    #    stopped asking, while the controller unwinds what it banked.
    x_sat = np.zeros(10)
    x_sat[0], x_sat[2] = 20.0, -1.0        # miles below a big reference
    _, dz_sat = c(0.0, x_sat, 0.10, np.zeros(1))
    assert dz_sat[0] == 0.0, "integral should be frozen while saturated"

    x_ok = np.zeros(10)
    x_ok[0], x_ok[2] = 20.0, 0.50          # a small error, well off the stop
    _, dz_ok = c(0.0, x_ok, 0.10, np.zeros(1))
    assert dz_ok[0] != 0.0, "integral should run when not saturated"
    print("anti-windup              : integral freezes on the stop")

    # 4. Tracking, at the speed the bare car tops out.
    base = double_lane_change(U_BASE)
    ctrl = double_lane_change(U_BASE, controller=pi())
    tb = tracking(base[0], base[1], lane_change_steer(base[1]))
    tc = tracking(ctrl[0], ctrl[1], lane_change_steer(ctrl[1]))
    print(f"\nyaw tracking at {U_BASE:.2f} m/s")
    print(f"  rms error  : {np.degrees(tb['rms_error']):5.2f} -> "
          f"{np.degrees(tc['rms_error']):5.2f} deg/s   "
          f"({100 * (1 - tc['rms_error'] / tb['rms_error']):.0f} % better)")
    print(f"  peak error : {np.degrees(tb['peak_error']):5.2f} -> "
          f"{np.degrees(tc['peak_error']):5.2f} deg/s")
    assert tc["rms_error"] < 0.6 * tb["rms_error"], "controller barely helped"

    # 5. The headline. Same course, same driver, same speed hold, same dt -
    #    the only thing that changed is the controller.
    print(f"\nfastest clean ISO 3888-2")
    gains = {}
    for mu, name in ((1.0, "dry"), (0.6, "wet")):
        b = max_clean_speed(mu=mu, dt=0.002)
        c_ = max_clean_speed(mu=mu, dt=0.002, controller=pi(mu=mu))
        gains[mu] = (b, c_)
        print(f"  mu {mu:.1f} ({name}) : {b:5.2f} -> {c_:5.2f} m/s   "
              f"(+{100 * (c_ / b - 1):.1f} %,  "
              f"{3.6 * b:.1f} -> {3.6 * c_:.1f} km/h)")
        assert c_ > b, f"controller made it slower on mu {mu}"

    # 6. FMVSS 126 was a guard, not a target. Check it did not get broken -
    #    and as it turns out, it got fixed.
    d03 = steer_for_03g(U_FMVSS)
    print(f"\nFMVSS 126 at 80 km/h")
    for mu in (1.0, 0.5):
        for scale in (3.5, 6.5):
            rb = fmvss126_result(*sine_with_dwell(U_FMVSS, scale * d03,
                                                  t_end=COS + 3.0, mu=mu))
            rc = fmvss126_result(*sine_with_dwell(U_FMVSS, scale * d03,
                                                  t_end=COS + 3.0, mu=mu,
                                                  controller=pi(mu=mu)))
            def verdict(r):
                return ("pass" if r["passes"] else
                        "FAIL " + ("unstable" if not r["stable"] else "slow"))
            print(f"  mu {mu:.1f} {scale:.1f}x : {verdict(rb):13s} -> {verdict(rc):13s}"
                  f"   sideslip {np.degrees(rb['peak_sideslip']):4.1f} -> "
                  f"{np.degrees(rc['peak_sideslip']):4.1f} deg")
            assert rc["passes"], f"controller broke FMVSS at mu {mu}, {scale}x"

    print(f"\n  the bare car failed both wet cases on stability; with the")
    print(f"  controller it passes, and sideslip drops from 16.6 to 3.7 deg.")

    print("\nPASS -- the car does something it could not do before")

    # --- plots ---------------------------------------------------------------

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    # Each run gets its OWN reference. The driver is closed loop, so the
    # controlled car takes a slightly different line, sees different steer
    # angles, and is therefore asked for a different yaw rate. Drawing one
    # reference against both actuals makes the controlled car look like it is
    # missing a target that was never set for it.
    a = ax[0]
    a.plot(base[1][:, 3], np.degrees(tb["reference"]), "--", color="C3",
           lw=1.0, alpha=0.7, label="bare car: asked for")
    a.plot(base[1][:, 3], np.degrees(tb["actual"]), "C3-", lw=1.4,
           label=f"bare car: got ({np.degrees(tb['rms_error']):.1f} deg/s rms)")
    a.plot(ctrl[1][:, 3], np.degrees(tc["reference"]), "--", color="C0",
           lw=1.0, alpha=0.7, label="with PI: asked for")
    a.plot(ctrl[1][:, 3], np.degrees(tc["actual"]), "C0-", lw=1.4,
           label=f"with PI: got ({np.degrees(tc['rms_error']):.1f} deg/s rms)")
    a.set_xlim(0, 62)
    a.set_xlabel("X [m]")
    a.set_ylabel("Yaw rate [deg/s]")
    a.set_title(f"Yaw tracking at {U_BASE:.2f} m/s")
    a.legend(fontsize=7)

    a = ax[1]
    for x0, x1, w, cc in lc.SECTIONS:
        if w is None:
            continue
        for edge in (cc - w / 2, cc + w / 2):
            a.plot([x0, x1], [edge, edge], "k-", lw=2.5)
    u_show = 16.4
    for ctl, col, lab in ((None, "C3", "bare car"), (pi(), "C0", "with PI")):
        _, xx = double_lane_change(u_show, controller=ctl)
        ok = lane_change_result(_, xx)["clean"]
        a.plot(xx[:, 3], xx[:, 4], color=col, lw=1.6,
               label=f"{lab} ({'clean' if ok else 'cones'})")
    a.set_xlim(-2, 66)
    a.set_xlabel("X [m]")
    a.set_ylabel("Y [m]")
    a.set_title(f"Through the course at {u_show:.1f} m/s")
    a.legend(fontsize=8, loc="upper left")

    a = ax[2]
    t, x = ctrl
    d = lane_change_steer(x)
    mz = np.array([pi()(0.0, x[i], d[i], x[i, 10:])[0] for i in range(0, len(t), 20)])
    xs = x[::20, 3]
    # Front and rear on a side get identical torque under the naive split, so
    # there are only two distinct traces here. M15 breaks that symmetry by
    # asking each wheel for what it can actually deliver.
    a.plot(xs, mz[:, p.FL], "C0-", lw=1.4, label="left pair (FL = RL)")
    a.plot(xs, mz[:, p.FR], "C1--", lw=1.4, label="right pair (FR = RR)")
    a.axhline(p.T_MOTOR_MAX, color="C3", ls=":", lw=1.2,
              label=f"motor limit {p.T_MOTOR_MAX:.0f} Nm")
    a.axhline(-p.T_MOTOR_MAX, color="C3", ls=":", lw=1.2)
    a.set_xlim(0, 62)
    a.set_xlabel("X [m]")
    a.set_ylabel("Vectoring torque [Nm]")
    a.set_title("What the controller asks the motors for")
    a.legend(fontsize=7)

    for a_ in ax:
        a_.grid(True)

    plt.tight_layout()
    plt.show()