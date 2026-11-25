# M4 checks. Slip is geometry, so most of these have exact answers you can work
# out on paper. Anything that only checks a sign is marked as such.

import numpy as np
import matplotlib.pyplot as plt

from vehicle import params as p
from vehicle.kinematics import contact_velocities, slips, free_rolling_omega

U = 20.0
FL, FR, RL, RR = p.FL, p.FR, p.RL, p.RR


def state(u=U, v=0.0, r=0.0):
    return np.array([u, v, r, 0.0, 0.0, 0.0])


def rolling(st, delta=0.0):
    return slips(st, free_rolling_omega(st, delta), delta)


if __name__ == "__main__":
    # 1. Straight, no steer, free rolling. Nothing is sliding.
    a, k = rolling(state())
    assert np.allclose(a, 0.0, atol=1e-12), a
    assert np.allclose(k, 0.0, atol=1e-12), k
    print("straight and free rolling      : all slips zero")

    # 2. Steer left, still going straight. The fronts are now pointed off their
    #    direction of travel by exactly the steer angle; the rears don't care.
    d = 0.15
    a, _ = rolling(state(), delta=d)
    assert abs(a[FL] - d) < 1e-12 and abs(a[FR] - d) < 1e-12, a
    assert np.allclose(a[[RL, RR]], 0.0, atol=1e-12), a
    print(f"steered {np.degrees(d):.1f} deg, going straight : front alpha = "
          f"{np.degrees(a[FL]):.3f} deg, rear = {np.degrees(a[RL]):.3f} deg")

    # 3. Yawing left with no steer. Fronts swing left so they track left of
    #    where they point (alpha < 0); the tail swings right, so the rears go
    #    the other way. Signs only - the exact values get checked at step 5.
    r = 0.20
    a, _ = rolling(state(r=r))
    assert a[FL] < 0 and a[FR] < 0, a
    assert a[RL] > 0 and a[RR] > 0, a
    print(f"yawing left at {r} rad/s         : front alpha = "
          f"{np.degrees(a[FL]):.3f} deg, rear = {np.degrees(a[RL]):.3f} deg")

    # 4. Pure sideslip to the left. All four tyres track left of where they
    #    point, so all four alphas go negative and the tyres will push back
    #    to the right. Outer and inner are identical with no yaw.
    a, _ = rolling(state(v=1.0))
    assert np.all(a < 0), a
    assert np.allclose(a, a[0], atol=1e-12), a
    print(f"sliding left at 1 m/s          : alpha = {np.degrees(a[0]):.3f} deg "
          f"on all four")

    # 5. Contact-patch speeds during a left turn. Outside wheels travel further
    #    so they must run faster, by exactly r*track/2.
    vb = contact_velocities(state(r=r))
    assert vb[FR, 0] > vb[FL, 0] and vb[RR, 0] > vb[RL, 0], vb
    assert abs((vb[FR, 0] - vb[FL, 0]) - r * p.TRACK_F) < 1e-12
    # Lateral velocity at the axles is r*a forward and -r*b back.
    assert abs(vb[FL, 1] - r * p.A) < 1e-12
    assert abs(vb[RL, 1] + r * p.B) < 1e-12
    print(f"left turn at {r} rad/s           : right side {vb[FR, 0]:.2f} m/s, "
          f"left side {vb[FL, 0]:.2f} m/s")

    # 6. Slip ratio. Spin the wheels 10% faster than free rolling and you get
    #    exactly 0.1; lock them and you get exactly -1.
    st = state()
    w_free = free_rolling_omega(st, 0.0)
    _, k = slips(st, 1.10 * w_free, 0.0)
    assert np.allclose(k, 0.10, atol=1e-12), k
    _, k_locked = slips(st, np.zeros(4), 0.0)
    assert np.allclose(k_locked, -1.0, atol=1e-12), k_locked
    print("wheels 10% overspeed           : kappa = +0.100, locked = -1.000")

    print("\nPASS -- slip geometry checks out")

    # --- plots: each panel is a line whose slope you can predict ---
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    deltas = np.linspace(-0.2, 0.2, 101)
    af = [rolling(state(), delta=d)[0][FL] for d in deltas]
    ar = [rolling(state(), delta=d)[0][RL] for d in deltas]
    ax[0].plot(np.degrees(deltas), np.degrees(af), label="front")
    # dashed and fat, otherwise the flat rear line vanishes under the axis
    ax[0].plot(np.degrees(deltas), np.degrees(ar), "--", lw=2.5, label="rear")
    ax[0].set_xlabel("Steer angle [deg]")
    ax[0].set_ylabel("Slip angle [deg]")
    ax[0].set_title("Steering only: front slope = 1, rear = 0")

    rates = np.linspace(-0.4, 0.4, 101)
    af = [rolling(state(r=rr))[0][FL] for rr in rates]
    ar = [rolling(state(r=rr))[0][RL] for rr in rates]
    ax[1].plot(rates, np.degrees(af), label="front")
    ax[1].plot(rates, np.degrees(ar), label="rear")
    ax[1].set_xlabel("Yaw rate [rad/s]")
    ax[1].set_ylabel("Slip angle [deg]")
    ax[1].set_title(f"Yaw only: slopes are -a/u and +b/u")

    ratios = np.linspace(0.8, 1.2, 101)
    kk = [slips(st, rr * w_free, 0.0)[1][FL] for rr in ratios]
    ax[2].plot(ratios, kk, color="C2")
    ax[2].set_xlabel("Wheel speed / free-rolling speed")
    ax[2].set_ylabel("Slip ratio [-]")
    ax[2].set_title("Slip ratio crosses zero at free rolling")

    for a_ in ax:
        a_.grid(True)
        a_.axhline(0, color="k", lw=0.8)
        a_.axvline(0 if a_ is not ax[2] else 1, color="k", lw=0.8)
    ax[0].legend()
    ax[1].legend()

    plt.tight_layout()
    plt.show()