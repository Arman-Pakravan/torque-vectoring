# M12. Instrumenting the problem before trying to fix it.
#
# No controller here. What gets built is the signal a controller would act on:
# the yaw rate the driver is asking for, what the car actually delivers, and
# the gap between them. The numbers at the bottom are the tracking baseline
# M13 has to improve.

import numpy as np
import matplotlib.pyplot as plt

from control.reference import is_clipped, tracking, yaw_rate
from maneuvers.run import (double_lane_change, lane_change_result,
                           lane_change_steer)
from vehicle import params as p

CLEAN = 15.61    # m/s, the fastest the bare car gets through (M11)
OVER = 17.10     # m/s, comfortably past it


def bicycle(u, delta):
    return u * delta / (p.WHEELBASE + p.K_US * u * u / p.G)


if __name__ == "__main__":
    # 1. Away from the limit the reference is just the bicycle model, which is
    #    the point: it is the car the driver thinks they are steering.
    for u, d in ((10.0, 0.02), (20.0, 0.01), (30.0, 0.005)):
        assert abs(yaw_rate(u, d) - bicycle(u, d)) < 1e-12
        assert not is_clipped(u, d)
    print("gentle inputs            : reference is exactly the bicycle model")

    # 2. Ask for too much and it stops at what the road can give.
    for u, mu in ((20.0, 1.0), (20.0, 0.4), (30.0, 0.7)):
        big = yaw_rate(u, 0.5, mu=mu)
        assert abs(big - mu * p.G / u) < 1e-12, (u, mu, big)
        assert is_clipped(u, 0.5, mu=mu)
        print(f"  {u:4.0f} m/s on mu {mu:.1f}      : capped at "
              f"{np.degrees(mu * p.G / u):5.1f} deg/s "
              f"({np.degrees(bicycle(u, 0.5)):.0f} asked for)")

    # 3. Less grip, tighter cap, in proportion.
    assert yaw_rate(20.0, 0.5, mu=0.5) / yaw_rate(20.0, 0.5, mu=1.0) == 0.5

    # 4. Through the manoeuvre. The gap should widen with entry speed, and the
    #    car should spend more of the run being asked for the impossible.
    print(f"\nyaw tracking through ISO 3888-2")
    print(f"  {'entry':>6s} {'clean':>6s} {'rms err':>9s} {'peak err':>9s} "
          f"{'clipped':>8s}")
    runs = {}
    for u in (12.0, CLEAN, OVER):
        t, x = double_lane_change(u)
        d = lane_change_steer(x)
        tr = tracking(t, x, d)
        res = lane_change_result(t, x)
        runs[u] = (t, x, d, tr, res)
        print(f"  {u:5.2f}  {str(res['clean']):>6s} "
              f"{np.degrees(tr['rms_error']):7.2f}   "
              f"{np.degrees(tr['peak_error']):7.2f}   "
              f"{100 * tr['clipped_fraction']:6.1f} %")

    rms = [runs[u][3]["rms_error"] for u in (12.0, CLEAN, OVER)]
    clip = [runs[u][3]["clipped_fraction"] for u in (12.0, CLEAN, OVER)]
    assert rms[0] < rms[1] < rms[2], "tracking should get worse with speed"
    assert clip[0] < clip[1] < clip[2], "clipping should bite harder with speed"

    # 5. Where the error lives. Not concentrated at the end - it is spread
    #    fairly evenly. What accumulates is the consequence: position error is
    #    the double integral of yaw error, so a steady gap in yaw rate becomes
    #    a growing gap in metres, which is why the cone that gets hit is
    #    nearly always one of the last ones.
    t, x, d, tr, _ = runs[OVER]
    half = x[:, 3] < 35.0
    e1 = np.sqrt(np.mean(tr["error"][half & (x[:, 3] > 10)] ** 2))
    e2 = np.sqrt(np.mean(tr["error"][~half & (x[:, 3] < 60)] ** 2))
    print(f"\n  at {OVER:.2f} m/s, rms yaw error is "
          f"{np.degrees(e1):.2f} deg/s over the first swerve and "
          f"{np.degrees(e2):.2f} over the second")
    print(f"  the error is steady; it is the position error that accumulates")

    # 6. What M13 inherits.
    print(f"\nbaseline tracking for M13 to beat, at {CLEAN:.2f} m/s")
    print(f"  rms yaw rate error : {np.degrees(runs[CLEAN][3]['rms_error']):.2f} deg/s")
    print(f"  peak               : {np.degrees(runs[CLEAN][3]['peak_error']):.2f} deg/s")
    print(f"  driver asking for the impossible "
          f"{100 * runs[CLEAN][3]['clipped_fraction']:.0f} % of the time")

    print("\nPASS -- the error signal is built and measured")

    # --- plots ---------------------------------------------------------------

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    for col, u in enumerate((CLEAN, OVER)):
        t, x, d, tr, res = runs[u]
        a = ax[col]
        a.plot(x[:, 3], np.degrees(tr["reference"]), "k--", lw=1.2,
               label="asked for")
        a.plot(x[:, 3], np.degrees(tr["actual"]), "C0-", lw=1.4, label="delivered")
        a.fill_between(x[:, 3], np.degrees(tr["reference"]),
                       np.degrees(tr["actual"]), color="C3", alpha=0.25,
                       label="shortfall")
        clipped = is_clipped(x[:, 0], d)
        a.fill_between(x[:, 3], -40, 40, where=clipped, color="C7", alpha=0.12,
                       label="road cannot deliver")
        a.set_xlim(0, 62)
        a.set_ylim(-40, 40)
        a.set_xlabel("X [m]")
        a.set_ylabel("Yaw rate [deg/s]")
        a.set_title(f"{u:.2f} m/s - {'clean' if res['clean'] else 'hits cones'}")
        a.legend(fontsize=7, loc="upper right")

    for u, col in ((12.0, "C2"), (CLEAN, "C0"), (OVER, "C3")):
        t, x, d, tr, _ = runs[u]
        ax[2].plot(x[:, 3], np.degrees(np.abs(tr["error"])), color=col, lw=1.3,
                   label=f"{u:.2f} m/s")
    ax[2].set_xlim(0, 62)
    ax[2].set_xlabel("X [m]")
    ax[2].set_ylabel("|yaw rate error| [deg/s]")
    ax[2].set_title("The gap, through the course")
    ax[2].legend(fontsize=8)

    for a_ in ax:
        a_.grid(True)

    plt.tight_layout()
    plt.show()