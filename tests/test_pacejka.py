# M6. Check the tyre curve on its own before letting it near the car, then
# confirm the car inherits the limit.
#
# Note on method: there is still no drive force, so the car coasts. Past the
# grip limit the tyres scrub off speed fast and nothing reaches steady state,
# which means a proper constant-speed limit sweep has to wait for M8. What can
# be checked exactly right now is the bound - lateral acceleration can never
# exceed mu*g, at any instant, because every tyre is capped at mu*Fz.

import numpy as np
import matplotlib.pyplot as plt

from vehicle import params as p
from vehicle import tires
from vehicle.integrator import simulate
from vehicle.model import derivatives, initial_state

FZ_F = p.FZ_STATIC[p.FL]
FZ_R = p.FZ_STATIC[p.RL]
U0 = 20.0


def front(alpha):
    return tires.magic_formula(alpha, p.C_ALPHA_F, FZ_F)


def rear(alpha):
    return tires.magic_formula(alpha, p.C_ALPHA_R, FZ_R)


def peak_of(curve):
    a = np.linspace(0.0, 0.6, 60001)
    f = curve(a)
    i = np.argmax(f)
    return a[i], f[i]


COAST = np.zeros(4)   # no drive torque: the car coasts, as it did before M8


def step_steer(u0, delta, t_end=4.0, dt=0.001):
    x0 = initial_state(u0)
    return simulate(lambda t, x: derivatives(t, x, delta, COAST), x0, t_end, dt)


def lateral_accel(x, delta):
    """Body-frame ay over a whole run. Equal to sum(Fy)/m by construction, so
    this is the quantity the tyre limit actually bounds. r*u only equals it in
    steady state, which is exactly what stops being true past the limit."""
    dv = np.array([derivatives(0.0, xi, delta, COAST)[1] for xi in x])
    return dv + x[:, 2] * x[:, 0]


if __name__ == "__main__":
    # --- the tyre on its own -------------------------------------------------

    assert abs(front(0.0)) < 1e-12
    a_test = np.linspace(-0.3, 0.3, 61)
    assert np.allclose(front(a_test), -front(-a_test), atol=1e-9)
    print("zero and symmetry        : ok")

    # Slope at the origin must be the cornering stiffness, because that is what
    # B was built from. Keeps M2's understeer gradient valid.
    h = 1e-7
    slope_f = (front(h) - front(-h)) / (2 * h)
    slope_r = (rear(h) - rear(-h)) / (2 * h)
    assert abs(slope_f / p.C_ALPHA_F - 1) < 1e-4
    assert abs(slope_r / p.C_ALPHA_R - 1) < 1e-4
    print(f"slope at zero slip       : front {slope_f:.0f}, rear {slope_r:.0f} N/rad "
          f"(params: {p.C_ALPHA_F:.0f}, {p.C_ALPHA_R:.0f})")

    # The peak has to be whatever the tyre model says is available at that
    # load. M6 wrote this as mu*Fz; M7's load sensitivity made that only true
    # at the nominal load, so the check follows peak_force instead.
    a_pk_f, f_pk_f = peak_of(front)
    a_pk_r, f_pk_r = peak_of(rear)
    assert abs(f_pk_f / tires.peak_force(FZ_F) - 1) < 1e-4
    assert abs(f_pk_r / tires.peak_force(FZ_R) - 1) < 1e-4
    print(f"peak force               : front {f_pk_f:.0f}, rear {f_pk_r:.0f} N "
          f"(mu*Fz would be {p.MU * FZ_F:.0f}, {p.MU * FZ_R:.0f})")

    print(f"peak slip angle          : front {np.degrees(a_pk_f):.1f} deg, "
          f"rear {np.degrees(a_pk_r):.1f} deg")
    assert 0.06 < a_pk_f < 0.22 and 0.06 < a_pk_r < 0.22

    for deg in (0.5, 1.0, 2.0, 4.0):
        a = np.radians(deg)
        err = 1 - front(a) / (p.C_ALPHA_F * a)
        print(f"  {deg:4.1f} deg of slip       : {100 * err:5.2f} % below the linear model")
        if deg <= 1.0:
            assert err < 0.03

    # --- the car -------------------------------------------------------------

    # Low g: nothing should have changed, which is what keeps M9 workable.
    DELTA = 0.03
    t, x = step_steer(U0, DELTA)
    u_end, r_sim = x[-1, 0], x[-1, 2]
    r_ref = u_end / (p.WHEELBASE + p.K_US * u_end ** 2 / p.G) * DELTA
    err = abs(r_sim - r_ref) / r_ref
    print(f"\nstep steer {np.degrees(DELTA):.2f} deg : r = {r_sim:.5f} vs bicycle "
          f"{r_ref:.5f} rad/s  ({100 * err:.2f} %)")
    assert err < 0.05, "Pacejka broke the low-g agreement with the bicycle model"

    # The hard bound. Every tyre is capped at mu*Fz, the four Fz sum to mg, so
    # |ay| <= mu*g at every instant no matter what the car is doing. This is the
    # whole point of the milestone and it holds to machine precision.
    steers = np.radians(np.arange(1.0, 18.1, 2.0))
    worst = 0.0
    for d in steers:
        _, xs = step_steer(U0, d)
        worst = max(worst, np.max(np.abs(lateral_accel(xs, d))))
    # mu*g is the hard ceiling. Since M7 the real limit sits a little under it,
    # because transfer costs grip - test_loads.py is where that gets measured.
    print(f"\npeak |ay| over all runs  : {worst / p.G:.4f} g "
          f"(hard ceiling is mu = {p.MU:.2f} g)")
    assert worst <= p.MU * p.G * (1 + 1e-9), "car exceeded the grip limit"
    print(f"M5's linear tyres managed  1.24 g on the same road.")

    # Where does it let go? Coasting, so a departed car scrubs its speed away.
    fine = np.radians(np.arange(4.0, 9.1, 0.5))
    departed = None
    for d in fine:
        _, xs = step_steer(U0, d, t_end=4.0)
        if xs[-1, 0] < 0.75 * U0:
            departed = d
            break
    print(f"\ncoasting car departs at  : {np.degrees(departed):.1f} deg of steer "
          f"at {U0:.0f} m/s" if departed else "no departure found")
    assert departed is not None, "car never departs, something is too forgiving"

    print("\nPASS -- tyre has a limit and the car respects it")

    # --- plots ---------------------------------------------------------------

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    a = np.linspace(-0.25, 0.25, 500)
    ax[0].plot(np.degrees(a), front(a) / 1000, label="Pacejka")
    ax[0].plot(np.degrees(a), p.C_ALPHA_F * a / 1000, "--", label="M5 linear")
    pk = tires.peak_force(FZ_F)
    ax[0].axhline(pk / 1000, color="C3", ls=":", lw=1.5,
                  label=f"available grip = {pk / 1000:.1f} kN")
    ax[0].axhline(-pk / 1000, color="C3", ls=":", lw=1.5)
    ax[0].plot(np.degrees(a_pk_f), f_pk_f / 1000, "ko", ms=5)
    ax[0].set_ylim(-9, 9)
    ax[0].set_xlabel("Slip angle [deg]")
    ax[0].set_ylabel("Front tyre lateral force [kN]")
    ax[0].set_title("The linear model is the tangent at the origin")
    ax[0].legend()

    for scale, style in ((0.6, ":"), (1.0, "-"), (1.4, "--")):
        ax[1].plot(np.degrees(a),
                   tires.magic_formula(a, p.C_ALPHA_F, scale * FZ_F) / 1000,
                   style, color="C0", label=f"Fz = {scale * FZ_F / 1000:.1f} kN")
    ax[1].set_xlabel("Slip angle [deg]")
    ax[1].set_ylabel("Lateral force [kN]")
    ax[1].set_title("Grip grows slower than load, since M7")
    ax[1].legend()

    for d_deg in (2.0, 4.0, 5.5, 7.0):
        d = np.radians(d_deg)
        # cut before the departed car scrubs itself to a standstill, which
        # otherwise drops off a cliff and looks like a numerical glitch
        ts, xs = step_steer(U0, d, t_end=5.0)
        ax[2].plot(ts, np.degrees(xs[:, 2]), label=f"{d_deg:.1f} deg")
    ax[2].set_xlabel("Time [s]")
    ax[2].set_ylabel("Yaw rate [deg/s]")
    ax[2].set_title("Past the limit the car stops settling")
    ax[2].legend(title="steer angle")

    for a_ in ax:
        a_.grid(True)

    plt.tight_layout()
    plt.show()