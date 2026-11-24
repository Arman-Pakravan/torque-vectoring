# M3 sign checks. No tyre model yet - we shove the chassis with made-up forces
# and confirm it moves the way the conventions sketch says it should. Doing it
# now means any weird result in M5 onwards is the tyres' fault, not this.

import numpy as np
import matplotlib.pyplot as plt

from vehicle import params as p
from vehicle.chassis import derivatives
from vehicle.integrator import simulate

U0 = 20.0       # m/s, about 72 km/h
T_END = 3.0
DT = 0.001
PUSH = 500.0    # N per wheel, arbitrary


def run(fx=(0, 0, 0, 0), fy=(0, 0, 0, 0), delta=0.0):
    f_wheel = np.column_stack((np.array(fx, dtype=float), np.array(fy, dtype=float)))
    x0 = np.array([U0, 0.0, 0.0, 0.0, 0.0, 0.0])
    return simulate(lambda t, x: derivatives(t, x, f_wheel, delta), x0, T_END, DT)


cases = {
    "all four driven":   dict(fx=(PUSH, PUSH, PUSH, PUSH)),
    "right side only":   dict(fx=(0, PUSH, 0, PUSH)),
    "left side only":    dict(fx=(PUSH, 0, PUSH, 0)),
    "front tyres pushed left": dict(fy=(PUSH, PUSH, 0, 0)),
    "rear tyres pushed left":  dict(fy=(0, 0, PUSH, PUSH)),
    "fronts driven, steered left": dict(fx=(PUSH, PUSH, 0, 0), delta=0.10),
}

# What the sketch says each case has to do to the yaw rate.
expected = {
    "all four driven": 0,
    "right side only": +1,
    "left side only": -1,
    "front tyres pushed left": +1,
    "rear tyres pushed left": -1,
    "fronts driven, steered left": +1,
}

if __name__ == "__main__":
    results = {}
    for name, kwargs in cases.items():
        t, x = run(**kwargs)
        results[name] = (t, x)
        r_end = x[-1, 2]
        sign = 0 if abs(r_end) < 1e-9 else int(np.sign(r_end))
        ok = "ok" if sign == expected[name] else "WRONG"
        print(f"{name:30s} r = {r_end:+7.3f} rad/s   expected {expected[name]:+d}   {ok}")
        assert sign == expected[name], f"{name} yawed the wrong way"

    # Straight-line case has an exact answer: no rotation, so u just integrates
    # the applied force. Catches a broken integrator hookup or a mass typo.
    _, x_straight = results["all four driven"]
    u_expected = U0 + (4 * PUSH / p.MASS) * T_END
    assert abs(x_straight[-1, 0] - u_expected) < 1e-6, "straight-line speed is off"
    assert abs(x_straight[-1, 1]) < 1e-9, "car drifted sideways with no lateral force"
    print(f"\nstraight-line u after {T_END:.0f} s : {x_straight[-1, 0]:.4f} m/s "
          f"(exact {u_expected:.4f})")

    # Yaw decouples from u and v while the forces are constant, so r after T is
    # exactly (Mz/Izz)*T. That pins down the moment arms as well as the signs,
    # so a swapped A and B or a half-track typo shows up here.
    couple = 2 * PUSH
    moments = {
        "right side only": p.TRACK_F / 2 * couple,
        "front tyres pushed left": p.A * couple,
        "rear tyres pushed left": -p.B * couple,
        "fronts driven, steered left": p.A * couple * np.sin(0.10),
    }
    print()
    for name, mz in moments.items():
        r_expected = mz / p.IZZ * T_END
        r_end = results[name][1][-1, 2]
        assert abs(r_end - r_expected) < 1e-9, f"{name}: got {r_end:.6f}, want {r_expected:.6f}"
        print(f"{name:30s} r = {r_end:+8.5f}   exact {r_expected:+8.5f}")

    print("\nPASS -- chassis signs and moment arms agree with the conventions sketch")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))

    for name, (t, x) in results.items():
        ax[0].plot(x[:, 3], x[:, 4], label=name)
        ax[1].plot(t, np.degrees(x[:, 2]), label=name)

    ax[0].set_xlabel("X [m]")
    ax[0].set_ylabel("Y [m]")
    ax[0].set_title("Path over ground (+Y is to the left)")
    ax[0].axis("equal")
    ax[0].grid(True)
    ax[0].legend(fontsize=8)

    ax[1].set_xlabel("Time [s]")
    ax[1].set_ylabel("Yaw rate [deg/s]")
    ax[1].set_title("Positive yaw rate = turning left")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].grid(True)

    plt.tight_layout()
    plt.show()