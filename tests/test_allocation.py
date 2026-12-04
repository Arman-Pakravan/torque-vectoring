# M15. Allocation under constraints - and a correction to M14.
#
# M14 saw that quadrupling the yaw moment bought nothing and concluded the
# allocator was the bottleneck. M15 built the better allocator and tested
# that claim. On dry tarmac it is wrong: the gain is 0.4 %, because the car
# is rarely limited by one starved wheel for long enough to matter.
#
# Where it is right is everywhere the grip runs out. The benefit grows as the
# road gets worse, and on a mu-split surface the naive allocator is actively
# harmful - it makes the car slower than fitting no controller at all.
#
# Takes about three minutes. Seven bisections.

import numpy as np
import matplotlib.pyplot as plt

from control.allocation import (constrained_split, headroom, moment_of,
                                naive_split)
from control.lqr import YawLQR
from maneuvers.run import (double_lane_change, lane_change_steer,
                           max_clean_speed)
from vehicle import params as p, tires
from vehicle.model import tire_state

SPLIT = np.array([1.0, 0.35, 1.0, 0.35])   # left dry, right icy


if __name__ == "__main__":
    # 1. With grip to spare it should do exactly what the naive split does.
    #    A clever allocator that behaves oddly in easy conditions is a
    #    liability, not an improvement.
    fz, fy, com = p.FZ_STATIC.copy(), np.zeros(4), np.zeros(4)
    for mz in (-4000.0, 500.0, 3000.0):
        tq, got = constrained_split(mz, 0.0, fz, fy, com)
        assert np.allclose(tq, naive_split(mz), atol=1e-6), (mz, tq)
        assert abs(got - mz) < 1e-6
    print("plenty of grip           : identical to the naive split")

    # 2. It never asks a tyre for more than it has.
    fz_c = np.array([2000.0, 7200.0, 1700.0, 6700.0])
    budget = tires.peak_force(fz_c)
    fy_c = np.array([0.3, 0.99, 0.3, 0.99]) * budget
    lo, hi = headroom(fz_c, fy_c, com)
    for mz in (1000.0, 3000.0, 9000.0, -9000.0):
        tq, got = constrained_split(mz, 0.05, fz_c, fy_c, com)
        fx = tq / p.R_WHEEL
        assert np.all(fx <= hi + 1e-6) and np.all(fx >= lo - 1e-6), (mz, fx)
        assert abs(got) <= abs(mz) + 1e-6
    print(f"tyres at their limit     : stays inside headroom "
          f"{hi.round(0)} N, never over-commits")

    # 3. Asked for the impossible it delivers the most it can, not nothing.
    _, got = constrained_split(9000.0, 0.05, fz_c, fy_c, com)
    assert got > 4000.0, got
    print(f"asked 9000 Nm, had 4600  : delivered {got:.0f}, degrades gracefully")

    # 4. Headroom is the friction circle doing its job.
    for frac in (0.0, 0.5, 0.9, 1.0):
        _, h = headroom(fz, frac * tires.peak_force(fz), com)
        print(f"  tyre at {100 * frac:3.0f} % laterally : {h[0]:6.0f} N left "
              f"for drive or brake")
    _, h_free = headroom(fz, np.zeros(4), com)
    _, h_gone = headroom(fz, tires.peak_force(fz), com)
    assert h_gone[0] < 0.1 * h_free[0]

    # 5. Does it make the car faster? Depends entirely on the road.
    print(f"\nfastest clean ISO 3888-2, LQR with each allocator")
    bench = {}
    for mu, lo_, hi_, name in ((1.0, 15.0, 19.0, "dry"), (0.4, 8.0, 13.0, "snow")):
        a = max_clean_speed(mu=mu, dt=0.002, lo=lo_, hi=hi_,
                            controller=YawLQR(mu=mu))
        b = max_clean_speed(mu=mu, dt=0.002, lo=lo_, hi=hi_,
                            controller=YawLQR(mu=mu, allocator="constrained"))
        bench[mu] = (a, b)
        print(f"  mu {mu:.2f} ({name:4s}) : naive {a:5.2f} -> constrained {b:5.2f} m/s"
              f"   ({100 * (b / a - 1):+.1f} %)")
    assert bench[0.4][1] > bench[0.4][0], "should help most where grip is short"
    assert (bench[0.4][1] / bench[0.4][0]) > (bench[1.0][1] / bench[1.0][0]), \
        "the benefit should grow as the road gets worse"

    # 6. Why dry gains so little. Nothing is starved for long.
    t, x = double_lane_change(16.6, controller=YawLQR())
    d = lane_change_steer(x)
    idx = np.where((x[:, 3] > 10) & (x[:, 3] < 55))[0][::20]
    used = np.array([np.hypot(*tire_state(x[i], d[i], 1.0)[3:5])
                     / tires.peak_force(tire_state(x[i], d[i], 1.0)[2])
                     for i in idx])
    print(f"\n  on dry, mean grip used per wheel : {used.mean(axis=0).round(2)}")
    print(f"  all four above 95 % at once      : "
          f"{100 * np.mean((used > 0.95).all(axis=1)):.0f} % of the course")
    print(f"  no wheel is starved for long, so there is little to redistribute")
    assert np.mean((used > 0.95).all(axis=1)) < 0.10

    # 7. The case it was built for. One side on ice: the naive allocator
    #    cheerfully asks the icy wheels for the same torque as the dry ones,
    #    gets a fraction of it, and produces a yaw moment that is nothing
    #    like the one the controller asked for.
    print(f"\nmu-split, left dry right icy {SPLIT.tolist()}")
    split_res = {}
    for name, ctl in (("no controller", None),
                      ("LQR naive", YawLQR(mu=0.35)),
                      ("LQR constrained", YawLQR(mu=0.35, allocator="constrained"))):
        v = max_clean_speed(mu=SPLIT, dt=0.002, lo=7.0, hi=15.0, controller=ctl)
        split_res[name] = v
        print(f"  {name:16s} : {v:5.2f} m/s")

    assert split_res["LQR naive"] < split_res["no controller"], \
        "the naive allocator should be actively harmful here"
    assert split_res["LQR constrained"] > split_res["no controller"]
    print(f"\n  The naive allocator makes the car SLOWER than no controller at")
    print(f"  all. It commands torque the icy wheels cannot deliver, so the")
    print(f"  moment that appears is not the one asked for, and the")
    print(f"  controller spends the manoeuvre fighting its own actuator.")

    print("\nPASS -- allocation matters, where grip is short")

    # --- plots ---------------------------------------------------------------

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    a = ax[0]
    mus = sorted(bench)
    width = 0.35
    pos = np.arange(len(mus))
    a.bar(pos - width / 2, [bench[m][0] for m in mus], width, label="naive")
    a.bar(pos + width / 2, [bench[m][1] for m in mus], width, label="constrained")
    for i, m in enumerate(mus):
        a.text(i, max(bench[m]) + 0.2,
               f"{100 * (bench[m][1] / bench[m][0] - 1):+.1f} %", ha="center")
    a.set_xticks(pos)
    a.set_xticklabels([f"mu = {m:.2f}" for m in mus])
    a.set_ylabel("Fastest clean entry speed [m/s]")
    a.set_title("The worse the road, the more it matters")
    a.set_ylim(0, 20)
    a.legend(fontsize=8)

    a = ax[1]
    names = list(split_res)
    a.barh(names, [split_res[n] for n in names],
           color=["C7", "C3", "C0"])
    a.axvline(split_res["no controller"], color="k", ls="--", lw=1)
    a.set_xlabel("Fastest clean entry speed [m/s]")
    a.set_xlim(12, 14)
    a.set_title("mu-split: naive is worse than nothing")

    a = ax[2]
    fracs = np.linspace(0.0, 1.0, 100)
    for i, (lab, load) in enumerate((("lightly loaded", 2000.0),
                                     ("heavily loaded", 7000.0))):
        fzi = np.full(4, load)
        h = [headroom(fzi, f * tires.peak_force(fzi), com)[1][0] for f in fracs]
        a.plot(100 * fracs, np.array(h) / 1000.0, label=f"{lab} ({load / 1000:.0f} kN)")
    a.set_xlabel("Lateral grip already in use [%]")
    a.set_ylabel("Longitudinal force still available [kN]")
    a.set_title("What the allocator is reading")
    a.legend(fontsize=8)

    for a_ in ax:
        a_.grid(True)

    plt.tight_layout()
    plt.show()