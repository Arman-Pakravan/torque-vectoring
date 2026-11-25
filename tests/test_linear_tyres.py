# M5. First milestone where the car drives itself. The steady-state yaw gain
# of a linear car has a closed-form answer, so that is what we check against -
# and the same check, run across a speed sweep, has to peak at exactly the
# characteristic speed that params.py worked out by hand.

import numpy as np
import matplotlib.pyplot as plt

from vehicle import params as p
from vehicle.integrator import simulate
from vehicle.model import derivatives

DT = 0.001


def step_steer(u0, delta, t_end=6.0, r0=0.0, dt=DT):
    x0 = np.array([u0, 0.0, r0, 0.0, 0.0, 0.0])
    return simulate(lambda t, x: derivatives(t, x, delta), x0, t_end, dt)


def yaw_gain(u):
    """Bicycle-model steady-state r/delta. K_US is rad per g, hence the /G."""
    return u / (p.WHEELBASE + p.K_US * u ** 2 / p.G)


if __name__ == "__main__":
    # 1. No steer input, no turn. Nothing should wake up.
    t, x = step_steer(20.0, 0.0)
    assert np.allclose(x[:, 2], 0.0, atol=1e-12)
    assert np.allclose(x[:, 1], 0.0, atol=1e-12)
    print("no steer                      : stays straight")

    # 2. Spin the car up and let go. M4 showed yaw puts front and rear slip on
    #    opposite signs, so the tyres should make a couple that kills it.
    t, x = step_steer(20.0, 0.0, t_end=3.0, r0=0.30)
    assert abs(x[-1, 2]) < 0.01 * 0.30, x[-1, 2]
    print(f"spun up to 0.30 rad/s, let go : decayed to {x[-1, 2]:.2e} rad/s")

    # 3. Step steer. Settled yaw rate against the closed-form answer, evaluated
    #    at the speed the car actually ended up at (it bleeds a little off in
    #    the corner, because the steered fronts drag).
    U0, DELTA = 20.0, 0.03
    t, x = step_steer(U0, DELTA)
    r_sim, u_end = x[-1, 2], x[-1, 0]
    # There is no drive force yet, so the car coasts and bleeds a little speed
    # the whole way. The yaw transient is long dead by 1 s; what is left is r
    # following u quasi-statically, which is why this is a relative check.
    drift = abs(x[-1, 2] - x[-500, 2]) / abs(x[-1, 2])
    assert drift < 0.005, f"yaw rate had not settled, still drifting {drift:.1%}"

    r_ref = yaw_gain(u_end) * DELTA
    err = abs(r_sim - r_ref) / r_ref
    print(f"\nstep steer {np.degrees(DELTA):.2f} deg at {U0:.0f} m/s")
    print(f"  settled yaw rate : {r_sim:.5f} rad/s")
    print(f"  bicycle model    : {r_ref:.5f} rad/s  (at settled u = {u_end:.2f} m/s)")
    print(f"  error            : {100 * err:.2f} %")
    assert err < 0.05, "settled yaw rate is more than 5% off the bicycle model"

    # 4. Yaw gain across a speed sweep. For an understeering car this peaks at
    #    the characteristic speed, so finding the peak is an independent check
    #    on K_US - nothing in the simulation was ever told that number.
    speeds = np.arange(5.0, 45.1, 2.0)
    u_end_sweep, gains = [], []
    for u0 in speeds:
        _, xs = step_steer(u0, DELTA, t_end=2.5, dt=0.004)
        u_end_sweep.append(xs[-1, 0])     # compare at the speed it ended at,
        gains.append(xs[-1, 2] / DELTA)   # not the one it started at
    u_end_sweep, gains = np.array(u_end_sweep), np.array(gains)

    ref = yaw_gain(u_end_sweep)
    worst = np.max(np.abs(gains - ref) / ref)
    u_peak = u_end_sweep[np.argmax(gains)]
    print(f"\nspeed sweep 5-45 m/s")
    print(f"  worst gain error : {100 * worst:.2f} %")
    print(f"  gain peaks at    : {u_peak:.1f} m/s "
          f"(characteristic speed is {p.V_CHARACTERISTIC:.1f} m/s)")
    assert worst < 0.05, "yaw gain curve is more than 5% off somewhere"
    assert abs(u_peak - p.V_CHARACTERISTIC) < 3.0, "gain peak is in the wrong place"

    print("\nPASS -- linear car matches the bicycle model")

    # 5. Not a test, a warning. A linear tyre has no limit, so past a few
    #    degrees of slip it invents grip that does not exist.
    a_break = p.MU * p.FZ_STATIC[p.FL] / p.C_ALPHA_F
    _, xs = step_steer(20.0, 0.25, t_end=3.0, dt=0.002)
    print(f"\nlinear front tyre exceeds mu*Fz above {np.degrees(a_break):.1f} deg "
          f"of slip, and claims {p.C_ALPHA_F * 0.25 / (p.MU * p.FZ_STATIC[p.FL]):.1f}x "
          f"the possible force at 14 deg.")
    print(f"whole car at 14.3 deg of steer pulls {xs[-1, 2] * xs[-1, 0] / p.G:.2f} g "
          f"on a {p.MU:.2f} g road.")

    # --- plots ---
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    t, x = step_steer(U0, DELTA, t_end=2.0)
    ax[0].plot(t, np.degrees(x[:, 2]), label="simulation")
    ax[0].axhline(np.degrees(r_ref), color="k", ls="--", lw=1, label="bicycle model")
    ax[0].set_xlabel("Time [s]")
    ax[0].set_ylabel("Yaw rate [deg/s]")
    ax[0].set_title(f"Step steer {np.degrees(DELTA):.1f} deg at {U0:.0f} m/s")
    ax[0].legend()

    fine = np.linspace(5, 45, 200)
    ax[1].plot(fine, yaw_gain(fine), "k-", lw=1.5, label="bicycle model")
    ax[1].plot(u_end_sweep, gains, "o", ms=5, label="simulation")
    ax[1].axvline(p.V_CHARACTERISTIC, color="C3", ls=":", lw=1.5,
                  label=f"char. speed {p.V_CHARACTERISTIC:.1f} m/s")
    ax[1].set_xlabel("Speed [m/s]")
    ax[1].set_ylabel("Yaw gain r/delta [1/s]")
    ax[1].set_title("Steady-state yaw gain peaks at the characteristic speed")
    ax[1].legend()

    a_sweep = np.linspace(-0.25, 0.25, 200)
    fz = p.FZ_STATIC[p.FL]
    ax[2].plot(np.degrees(a_sweep), p.C_ALPHA_F * a_sweep / 1000.0, label="linear model")
    ax[2].axhline(p.MU * fz / 1000.0, color="C3", ls="--", lw=1.5,
                  label=f"mu * Fz = {p.MU * fz / 1000.0:.1f} kN")
    ax[2].axhline(-p.MU * fz / 1000.0, color="C3", ls="--", lw=1.5)
    ax[2].axvline(np.degrees(a_break), color="C7", ls=":", lw=1.2)
    ax[2].axvline(-np.degrees(a_break), color="C7", ls=":", lw=1.2)
    ax[2].set_xlabel("Slip angle [deg]")
    ax[2].set_ylabel("Front tyre lateral force [kN]")
    ax[2].set_title(f"Fiction above {np.degrees(a_break):.1f} deg of slip. M6 fixes this.")
    ax[2].legend()

    for a_ in ax:
        a_.grid(True)

    plt.tight_layout()
    plt.show()
