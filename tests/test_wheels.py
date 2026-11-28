# M8. Wheels get their own rotation and the car gets a throttle, so the inputs
# are now what a real four-motor car gives you: a steer angle and four torques.
#
# dt is 0.001 throughout. Wheel dynamics are stiff - see the note at the top of
# model.py - and a coarser step goes unstable once the car slows down.

import numpy as np
import matplotlib.pyplot as plt

from maneuvers.driver import speed_hold
from vehicle import loads, tires
from vehicle import params as p
from vehicle.integrator import simulate
from vehicle.kinematics import slips
from vehicle.model import derivatives, initial_state

DT = 0.001
FL, FR, RL, RR = p.FL, p.FR, p.RL, p.RR


def run(u0, delta=0.0, torque=0.0, t_end=4.0, dt=DT, hold=None):
    """hold = target speed to use the speed controller; otherwise fixed torque."""
    tq = np.full(4, torque / 4.0) if np.isscalar(torque) else np.asarray(torque)

    def f(t, x):
        t_in = speed_hold(x, hold) if hold is not None else tq
        return derivatives(t, x, delta, t_in)

    return simulate(f, initial_state(u0), t_end, dt)


if __name__ == "__main__":
    # 1. No torque, no steer. Wheels stay at free rolling, so no slip ratio and
    #    no longitudinal force - the car should coast exactly as it did in M7.
    t, x = run(20.0, t_end=2.0)
    _, k = slips(x[-1], x[-1, 6:10], 0.0)
    assert np.max(np.abs(k)) < 1e-6, k
    assert abs(x[-1, 0] - 20.0) < 1e-6
    print(f"coasting straight        : kappa = {np.max(np.abs(k)):.1e}, "
          f"speed held at {x[-1, 0]:.4f} m/s")

    # 2. Equal drive torque. Not all of the force reaches the road: some of it
    #    goes into spinning the wheels up. Four wheels at I_WHEEL act like an
    #    extra 4*I/R^2 kilograms bolted to the car, so the acceleration is
    #    F/(m + 4I/R^2) and not F/m.
    M_EFF = p.MASS + 4 * p.I_WHEEL / p.R_WHEEL ** 2
    TQ = 1200.0
    t, x = run(20.0, torque=TQ, t_end=3.0)
    ax_meas = (x[-1, 0] - x[0, 0]) / 3.0
    ax_pred = TQ / p.R_WHEEL / M_EFF
    _, k = slips(x[-1], x[-1, 6:10], 0.0)
    print(f"\nwheel inertia is worth   : {4 * p.I_WHEEL / p.R_WHEEL ** 2:.1f} kg "
          f"of extra mass ({p.MASS:.0f} -> {M_EFF:.0f} kg)")
    print(f"{TQ:.0f} Nm total          : ax = {ax_meas:.3f} m/s2, "
          f"predicted {ax_pred:.3f}")
    print(f"  slip ratio             : {k[FL]:.4f} front, {k[RL]:.4f} rear")
    assert abs(ax_meas / ax_pred - 1) < 0.01, (ax_meas, ax_pred)
    assert np.all(k > 0), "driving should give positive slip ratio"

    # 3. Longitudinal load transfer is finally doing something, because until
    #    now ax was always about zero.
    fx0, fy0 = tires.combined(*slips(x[-1], x[-1, 6:10], 0.0), p.FZ_STATIC)
    fz = loads.vertical(fx0.sum() / p.MASS, 0.0)
    print(f"  load under accel       : front {fz[FL]:.0f} N, rear {fz[RL]:.0f} N "
          f"(static {p.FZ_STATIC[FL]:.0f} / {p.FZ_STATIC[RL]:.0f})")
    assert fz[FL] < p.FZ_STATIC[FL] and fz[RL] > p.FZ_STATIC[RL]

    # 4. Full torque in a straight line. This car cannot spin its wheels on dry
    #    tarmac - the motors run out before the tyres do, exactly as params.py
    #    said back in M2 (0.69 g motor-limited against 1.00 g of grip).
    t, x = run(20.0, torque=4 * p.T_MOTOR_MAX, t_end=3.0)
    ax_meas = (x[-1, 0] - x[0, 0]) / 3.0
    ax_pred = 4 * p.T_MOTOR_MAX / p.R_WHEEL / M_EFF
    _, k = slips(x[-1], x[-1, 6:10], 0.0)
    print(f"\nfull torque, {4 * p.T_MOTOR_MAX:.0f} Nm      : ax = {ax_meas / p.G:.3f} g, "
          f"predicted {ax_pred / p.G:.3f} g, slip ratio {k[FL]:.3f}")
    print(f"  motor limited, not grip limited (grip would allow "
          f"{p.MU:.2f} g)")
    assert abs(ax_meas / ax_pred - 1) < 0.02
    assert ax_meas < p.MU * p.G, "car out-accelerated the available grip"
    assert np.max(k) < 0.08, "should not be anywhere near wheelspin on dry tarmac"

    # 5. Braking. Negative torque, negative slip, car slows.
    t, x = run(20.0, torque=-2000.0, t_end=2.0)
    _, k = slips(x[-1], x[-1, 6:10], 0.0)
    assert x[-1, 0] < 20.0 and np.all(k < 0)
    print(f"\nbraking at 2000 Nm       : {20.0:.0f} -> {x[-1, 0]:.2f} m/s, "
          f"kappa = {k[FL]:.3f}")

    # 6. The friction circle. Drive hard and corner hard at once and every tyre
    #    has to stay inside its own budget.
    t, x = run(20.0, delta=0.06, torque=2500.0, t_end=3.0)
    a, k = slips(x[-1], x[-1, 6:10], 0.06)
    fz = loads.vertical(0.0, x[-1, 2] * x[-1, 0])
    fx, fy = tires.combined(a, k, fz)
    used = np.hypot(fx, fy) / tires.peak_force(fz)
    print(f"\ncornering and driving    : worst tyre is at "
          f"{100 * np.max(used):.1f} % of its grip budget")
    assert np.max(used) <= 1.0 + 1e-9, used

    # 7. The thing M8 unlocks. Hold a speed while cornering, which neither M6
    #    nor M7 could do, and sweep the steer angle to find the real limit.
    # 6 s a point, which is a lot, but near the limit the car takes about five
    # seconds to settle where it took a third of a second down in the linear
    # region. Checked against 9 s runs: 2.5 s was still reading the transient
    # and overstated the limit by half a tenth of a g.
    print(f"\nsteer sweep at a held 20 m/s")
    steers = np.radians(np.arange(2.0, 14.1, 1.5))
    ay, held, states = [], [], []
    for d in steers:
        _, xs = run(20.0, delta=d, t_end=6.0, hold=20.0)
        n = int(0.5 / DT)
        ay.append(np.mean(xs[-n:, 2] * xs[-n:, 0]))
        held.append(np.mean(xs[-n:, 0]))
        states.append(xs[-1])
    ay, held = np.array(ay), np.array(held)
    i_pk = int(np.argmax(ay))

    print(f"  speed held to within   : {np.max(np.abs(held - 20.0)):.3f} m/s")
    print(f"  best lateral accel     : {ay[i_pk] / p.G:.3f} g at "
          f"{np.degrees(steers[i_pk]):.1f} deg of steer")
    print(f"  steering harder gives  : {ay[-1] / p.G:.3f} g at "
          f"{np.degrees(steers[-1]):.1f} deg - terminal understeer")

    # Why it is not the 0.974 g the M7 load model gave. That figure assumed
    # every tyre sitting on its own peak at the same moment. Check what they
    # are actually doing.
    xp = states[i_pk]
    a_pk, k_pk = slips(xp, xp[6:10], steers[i_pk])
    fz_pk = loads.vertical(0.0, ay[i_pk])
    fx_pk, fy_pk = tires.combined(a_pk, k_pk, fz_pk)
    used_pk = np.hypot(fx_pk, fy_pk) / tires.peak_force(fz_pk)
    print(f"\n  at that point:")
    print(f"    front slip           : {np.degrees(a_pk[FL]):.1f} deg "
          f"(peaks at 8.6, so the front is over the top and plowing)")
    print(f"    rear slip            : {np.degrees(a_pk[RL]):.1f} deg "
          f"(peaks at 6.1, so the rear still has grip in hand)")
    print(f"    grip used per tyre   : " +
          " ".join(f"{100 * u:.0f}%" for u in used_pk))
    print(f"  M7's 0.974 g was the ceiling with every tyre on its peak at once.")
    print(f"  An understeering car cannot get there - the front runs out first.")

    assert np.max(np.abs(held - 20.0)) < 0.5, "speed controller is not holding"
    assert 0.80 < ay[i_pk] / p.G < 0.974, "limit is outside the plausible band"
    assert ay[-1] < ay[i_pk], "steering past the limit should give less, not more"
    assert np.degrees(a_pk[FL]) > np.degrees(a_pk[RL]), "front should be working harder"

    print("\nPASS -- wheels spin, the car has a throttle, and it can hold a speed")

    # --- plots ---------------------------------------------------------------

    fig, ax_ = plt.subplots(1, 3, figsize=(15, 4.5))

    s = np.linspace(-0.3, 0.3, 400)
    fz1 = p.FZ_STATIC[FL]
    ax_[0].plot(100 * s, tires.longitudinal(s, fz1) / 1000,
                label="longitudinal, vs slip ratio [%]")
    ax_[0].plot(np.degrees(s),
                tires.magic_formula(s, p.C_ALPHA_F, fz1) / 1000,
                "--", label="lateral, vs slip angle [deg]")
    ax_[0].set_xlabel("Slip ratio [%]  or  slip angle [deg]")
    ax_[0].set_ylabel("Force [kN]")
    ax_[0].set_title("Longitudinal peaks sooner and harder")
    ax_[0].legend(fontsize=8)

    # Every combination of slip angle and slip ratio the front-left tyre can be
    # asked for, and what comes out. Nothing escapes the circle.
    grid = np.linspace(-0.35, 0.35, 70)
    aa, kk = np.meshgrid(grid, grid)
    fx1, fy1 = tires.combined(np.full(4, 0.0), np.full(4, 0.0), p.FZ_STATIC)
    fxg = tires.longitudinal(kk, p.FZ_STATIC[FL])
    fyg = tires.magic_formula(aa, p.C_ALPHA_F, p.FZ_STATIC[FL])
    budget = tires.peak_force(p.FZ_STATIC[FL])
    sc = np.minimum(1.0, budget / np.maximum(np.hypot(fxg, fyg), 1e-9))
    ax_[1].plot((fxg * sc).ravel() / 1000, (fyg * sc).ravel() / 1000, ".",
                ms=1.5, alpha=0.4, color="C0")
    th = np.linspace(0, 2 * np.pi, 300)
    ax_[1].plot(budget * np.cos(th) / 1000, budget * np.sin(th) / 1000, "k--",
                lw=1.2, label=f"budget = {budget / 1000:.1f} kN")
    ax_[1].set_xlabel("Longitudinal force [kN]")
    ax_[1].set_ylabel("Lateral force [kN]")
    ax_[1].set_title("One budget, shared")
    ax_[1].axis("equal")
    ax_[1].legend(fontsize=8)

    ax_[2].plot(np.degrees(steers), ay / p.G, "o-", ms=4, label="achieved")
    ax_[2].plot(np.degrees(steers[i_pk]), ay[i_pk] / p.G, "ko", ms=9, mfc="none")
    ax_[2].axhline(0.974, color="C2", ls="-.", lw=1.5,
                   label="every tyre on its peak: 0.974 g")
    ax_[2].axhline(p.MU, color="C3", ls="--", lw=1.5, label=f"mu = {p.MU:.2f} g")
    ax_[2].set_xlabel("Steer angle [deg]")
    ax_[2].set_ylabel("Steady lateral acceleration [g]")
    ax_[2].set_title("More steering stops helping, then hurts")
    ax_[2].legend(fontsize=8)

    for a2 in ax_:
        a2.grid(True)

    plt.tight_layout()
    plt.show()