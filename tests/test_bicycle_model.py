# Does the full car agree with the closed-form bicycle model?
#
# Born in M5 as test_linear_tyres.py, when the tyres were literally linear and
# the two agreed everywhere. Since M6 they only agree at small slip, so the
# sweep below holds lateral acceleration low instead of holding steer angle
# fixed - at a fixed steer angle a fast car corners hard, and comparing that
# against a small-angle formula is comparing the wrong things.
#
# Worth keeping as a permanent test: it is the check that says the plant still
# reduces to known textbook behaviour in the regime where textbook behaviour
# applies, which is what makes M9's validation mean anything.

import numpy as np
import matplotlib.pyplot as plt

from vehicle import params as p
from vehicle.integrator import simulate
from vehicle.model import derivatives, initial_state

DT = 0.001
AY_TARGET = 0.10 * p.G   # gentle enough that every tyre stays on its straight bit


COAST = np.zeros(4)   # no drive torque: the car coasts, as it did before M8


def step_steer(u0, delta, t_end=6.0, r0=0.0, dt=DT):
    x0 = initial_state(u0, r0=r0)
    return simulate(lambda t, x: derivatives(t, x, delta, COAST), x0, t_end, dt)


def yaw_gain(u):
    """Bicycle-model steady-state r/delta. K_US is rad per g, hence the /G."""
    return u / (p.WHEELBASE + p.K_US * u ** 2 / p.G)


def steer_for(u, ay):
    """Steer angle that holds a given lateral acceleration at a given speed."""
    return ay / (u * yaw_gain(u))


if __name__ == "__main__":
    # 1. No steer input, no turn.
    t, x = step_steer(20.0, 0.0)
    assert np.allclose(x[:, 2], 0.0, atol=1e-12)
    assert np.allclose(x[:, 1], 0.0, atol=1e-12)
    print("no steer                      : stays straight")

    # 2. Spin it up and let go. Front and rear slip end up opposite signs, so
    #    the tyres make a couple that kills the rotation.
    t, x = step_steer(20.0, 0.0, t_end=3.0, r0=0.30)
    assert abs(x[-1, 2]) < 0.01 * 0.30
    print(f"spun up to 0.30 rad/s, let go : decayed to {x[-1, 2]:.2e} rad/s")

    # 3. Step steer at low g. Compared at the speed the car ended up at, since
    #    it coasts and bleeds a little the whole way.
    U0 = 20.0
    DELTA = steer_for(U0, AY_TARGET)
    t, x = step_steer(U0, DELTA)
    r_sim, u_end = x[-1, 2], x[-1, 0]
    drift = abs(x[-1, 2] - x[-500, 2]) / abs(x[-1, 2])
    assert drift < 0.005, f"yaw rate still drifting {drift:.1%}"

    r_ref = yaw_gain(u_end) * DELTA
    err = abs(r_sim - r_ref) / r_ref
    print(f"\nstep steer {np.degrees(DELTA):.2f} deg at {U0:.0f} m/s "
          f"({r_sim * u_end / p.G:.2f} g)")
    print(f"  settled yaw rate : {r_sim:.5f} rad/s")
    print(f"  bicycle model    : {r_ref:.5f} rad/s  (at settled u = {u_end:.2f} m/s)")
    print(f"  error            : {100 * err:.2f} %")
    assert err < 0.05

    # 4. Yaw gain across a speed sweep, every point at the same lateral
    #    acceleration. For an understeering car the gain peaks at the
    #    characteristic speed - and nothing in the simulation ever computes
    #    K_US, so finding that peak is an independent check on it.
    speeds = np.arange(5.0, 45.1, 2.0)
    u_end_sweep, gains = [], []
    for u0 in speeds:
        d = steer_for(u0, AY_TARGET)
        _, xs = step_steer(u0, d, t_end=2.5, dt=0.001)
        u_end_sweep.append(xs[-1, 0])
        gains.append(xs[-1, 2] / d)
    u_end_sweep, gains = np.array(u_end_sweep), np.array(gains)

    ref = yaw_gain(u_end_sweep)
    worst = np.max(np.abs(gains - ref) / ref)
    u_peak = u_end_sweep[np.argmax(gains)]
    print(f"\nspeed sweep 5-45 m/s at {AY_TARGET / p.G:.2f} g")
    print(f"  worst gain error : {100 * worst:.2f} %")
    print(f"  gain peaks at    : {u_peak:.1f} m/s "
          f"(characteristic speed is {p.V_CHARACTERISTIC:.1f} m/s)")
    assert worst < 0.05, "yaw gain curve is more than 5% off somewhere"
    assert abs(u_peak - p.V_CHARACTERISTIC) < 3.0, "gain peak is in the wrong place"

    print("\nPASS -- car reduces to the bicycle model where it should")

    # --- plots ---
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

    t, x = step_steer(U0, DELTA, t_end=2.0)
    ax[0].plot(t, np.degrees(x[:, 2]), label="simulation")
    ax[0].axhline(np.degrees(r_ref), color="k", ls="--", lw=1, label="bicycle model")
    ax[0].set_xlabel("Time [s]")
    ax[0].set_ylabel("Yaw rate [deg/s]")
    ax[0].set_title(f"Step steer to {AY_TARGET / p.G:.2f} g at {U0:.0f} m/s")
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

    for a_ in ax:
        a_.grid(True)

    plt.tight_layout()
    plt.show()