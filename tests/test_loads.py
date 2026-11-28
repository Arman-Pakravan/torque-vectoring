# M7. Most of this is checked straight off the load and tyre models rather
# than out of a simulation, because load transfer has exact answers and the
# car still coasts so it cannot hold a steady cornering speed anyway.

import numpy as np
import matplotlib.pyplot as plt

from vehicle import loads, tires
from vehicle import params as p
from vehicle.integrator import simulate
from vehicle.model import derivatives, initial_state

FL, FR, RL, RR = p.FL, p.FR, p.RL, p.RR
U0 = 20.0


def axle_grip(fz):
    """Peak lateral force each axle can make, given the four loads."""
    d = tires.peak_force(fz)
    return d[FL] + d[FR], d[RL] + d[RR]


def limit_ay(roll_front=None, tol=1e-10):
    """Highest steady lateral acceleration the four tyres can support.

    Self-consistent: the transfer depends on ay and the grip depends on the
    transfer, so iterate until it stops moving.
    """
    ay = p.MU * p.G
    for _ in range(200):
        fz = loads.vertical(0.0, ay, roll_front)
        new = tires.peak_force(fz).sum() / p.MASS
        if abs(new - ay) < tol:
            break
        ay = new
    return ay


COAST = np.zeros(4)   # no drive torque: the car coasts, as it did before M8


def step_steer(u0, delta, t_end=4.0, dt=0.001):
    x0 = initial_state(u0)
    return simulate(lambda t, x: derivatives(t, x, delta, COAST), x0, t_end, dt)


if __name__ == "__main__":
    # 1. Standing still, the loads are the static ones from params.py.
    fz = loads.vertical(0.0, 0.0)
    assert np.allclose(fz, p.FZ_STATIC), fz
    print(f"at rest                  : {fz[FL]:.0f} {fz[FR]:.0f} {fz[RL]:.0f} "
          f"{fz[RR]:.0f} N  (matches params.py)")

    # 2. Whatever the car is doing, the four loads still carry the car.
    for ax, ay in [(0, 0), (3, 0), (-5, 0), (0, 6), (0, -6), (2, 7), (-4, -8)]:
        s = loads.vertical(ax, ay).sum()
        assert abs(s - p.WEIGHT) < 1e-9, (ax, ay, s)
    print(f"loads always sum to      : {p.WEIGHT:.0f} N, for every ax and ay tried")

    # 3. Directions. Accelerating sits the car back, cornering left leans it
    #    onto the right-hand wheels.
    fz = loads.vertical(4.0, 0.0)
    assert fz[FL] < p.FZ_STATIC[FL] and fz[RL] > p.FZ_STATIC[RL]
    print(f"accelerating at 0.4 g    : front {fz[FL]:.0f} N, rear {fz[RL]:.0f} N "
          f"(was {p.FZ_STATIC[FL]:.0f} / {p.FZ_STATIC[RL]:.0f})")

    fz = loads.vertical(0.0, 8.0)
    assert fz[FR] > fz[FL] and fz[RR] > fz[RL]
    print(f"cornering left at 0.8 g  : outside {fz[FR]:.0f} N, inside {fz[FL]:.0f} N")

    # 4. The split between the axles is the roll stiffness fraction, exactly.
    ay = 8.0
    fz = loads.vertical(0.0, ay)
    d_f = (fz[FR] - fz[FL]) / 2
    d_r = (fz[RR] - fz[RL]) / 2
    assert abs(d_f / (d_f + d_r) - p.ROLL_STIFF_FRONT) < 1e-12
    print(f"transfer split           : {100 * d_f / (d_f + d_r):.1f} % front "
          f"(ROLL_STIFF_FRONT = {100 * p.ROLL_STIFF_FRONT:.0f} %)")

    # 5. Load sensitivity. Twice the load does not buy twice the grip.
    ratio = tires.peak_force(2 * tires.FZ_NOM) / tires.peak_force(tires.FZ_NOM)
    assert abs(ratio - 2 ** tires.LOAD_SENS) < 1e-12
    print(f"\ndouble the load          : {ratio:.3f}x the grip, not 2x")

    # 6. Which is why transfer costs the car grip. Same total weight, moved
    #    around, buys less.
    flat = tires.peak_force(np.full(4, tires.FZ_NOM)).sum()
    for g in (0.3, 0.6, 0.9):
        fz = loads.vertical(0.0, g * p.G)
        lost = 1 - tires.peak_force(fz).sum() / flat
        print(f"  grip lost at {g:.1f} g      : {100 * lost:5.2f} %")

    ay_max = limit_ay()
    print(f"\nmost the car can corner  : {ay_max / p.G:.3f} g "
          f"(mu = {p.MU:.2f}, M6 could reach {0.9956:.3f})")
    assert ay_max < p.MU * p.G, "transfer should have cost the car some grip"

    # 7. Which end runs out first. For pure cornering each axle has to supply
    #    force in proportion to the weight it carries, so compare that against
    #    the grip it actually has.
    fz = loads.vertical(0.0, ay_max)
    g_f, g_r = axle_grip(fz)
    share_have = g_f / (g_f + g_r)
    share_need = p.B / p.WHEELBASE
    print(f"at the limit, the front  : needs {100 * share_need:.1f} % of the force, "
          f"has {100 * share_have:.1f} % of the grip")
    print("  -> front saturates first, so the car understeers at the limit")
    assert share_have < share_need, "roll stiffness split should give limit understeer"

    # 8. Nothing should have changed down in the linear region. B was built
    #    from C_ALPHA and divides by D, so B*C*D is still the cornering
    #    stiffness whatever load sensitivity does to D.
    DELTA = 0.03
    t, x = step_steer(U0, DELTA)
    u_end, r_sim = x[-1, 0], x[-1, 2]
    r_ref = u_end / (p.WHEELBASE + p.K_US * u_end ** 2 / p.G) * DELTA
    err = abs(r_sim - r_ref) / r_ref
    print(f"\nstep steer {np.degrees(DELTA):.2f} deg      : r = {r_sim:.5f} vs bicycle "
          f"{r_ref:.5f} rad/s  ({100 * err:.2f} %)")
    assert err < 0.05, "load transfer should not have touched the linear region"

    print("\nPASS -- load transfer in, and it costs the car grip")

    # --- plots ---------------------------------------------------------------

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    gs = np.linspace(0, 1.0, 100)
    fzs = np.array([loads.vertical(0.0, g * p.G) for g in gs])
    for i, lab in ((FL, "front inside"), (FR, "front outside"),
                   (RL, "rear inside"), (RR, "rear outside")):
        ax[0].plot(gs, fzs[:, i] / 1000, label=lab)
    ax[0].set_xlabel("Lateral acceleration [g]")
    ax[0].set_ylabel("Vertical load [kN]")
    ax[0].set_title("Cornering leans the car onto two wheels")
    ax[0].legend(fontsize=8)

    f = np.linspace(500, 11000, 300)
    ax[1].plot(f / 1000, tires.peak_force(f) / 1000, label="with load sensitivity")
    ax[1].plot(f / 1000, p.MU * f / 1000, "--", label="mu*Fz (M6)")
    ax[1].set_xlabel("Vertical load [kN]")
    ax[1].set_ylabel("Peak lateral force [kN]")
    ax[1].set_title(f"Grip grows as Fz^{tires.LOAD_SENS}, not Fz")
    ax[1].legend()

    rf = np.linspace(0.35, 0.75, 60)
    margin = []
    for r in rf:
        a = limit_ay(r)
        gf, gr = axle_grip(loads.vertical(0.0, a, r))
        margin.append(gf / (gf + gr) - p.B / p.WHEELBASE)
    margin = np.array(margin)
    ax[2].plot(100 * rf, 100 * margin)
    ax[2].axhline(0, color="k", lw=1)
    ax[2].axvline(100 * p.ROLL_STIFF_FRONT, color="C3", ls=":", lw=1.5,
                  label=f"this car, {100 * p.ROLL_STIFF_FRONT:.0f} %")
    ax[2].set_xlabel("Share of roll stiffness at the front [%]")
    ax[2].set_ylabel("Front grip minus front demand [% of total]")
    ax[2].set_title("Below zero understeers, above zero oversteers")
    ax[2].legend()

    for a_ in ax:
        a_.grid(True)

    plt.tight_layout()
    plt.show()