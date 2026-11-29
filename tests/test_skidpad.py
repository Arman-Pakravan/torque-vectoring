# M9. The validation gate.
#
# Everything the plant does from here is built on this check. The understeer
# gradient was hand-calculated in M2, from mass distribution and cornering
# stiffnesses, before any of the simulation existed. This measures the same
# quantity by driving the car round a circle and reading the steering, which
# shares no code with that calculation. If the two agree, the plant is sound.
#
# Takes about a minute - it is a dozen separate steady-state runs.

import numpy as np
import matplotlib.pyplot as plt

from maneuvers.driver import speed_hold, steer_for_radius
from maneuvers.skidpad import DT, steady_point, sweep, understeer_gradient
from vehicle import params as p
from vehicle.integrator import simulate
from vehicle.model import derivatives, initial_state

RADIUS = 50.0
SPEEDS = np.arange(6.0, 21.1, 1.5)
T_END = 12.0


if __name__ == "__main__":
    print(f"skidpad, {RADIUS:.0f} m radius\n")
    points = sweep(RADIUS, SPEEDS, t_end=T_END)
    held = [q for q in points if q["held"]]

    for q in points:
        flag = "" if q["held"] else "   <- lost the circle"
        print(f"  u = {q['u']:5.2f} m/s   ay = {q['ay'] / p.G:5.3f} g   "
              f"delta = {np.degrees(q['delta']):6.3f} deg   "
              f"R = {q['radius']:6.2f} m{flag}")

    # 1. Ackermann. As lateral acceleration goes to zero the steer angle has to
    #    approach L/R, which is pure geometry and nothing to do with tyres.
    slope, intercept, n_fit = understeer_gradient(held)
    ackermann = p.WHEELBASE / RADIUS
    print(f"\nfitted over {n_fit} points below 0.4 g")
    print(f"  intercept        : {np.degrees(intercept):.4f} deg")
    print(f"  Ackermann L/R    : {np.degrees(ackermann):.4f} deg")
    print(f"  error            : {100 * abs(intercept / ackermann - 1):.2f} %")
    assert abs(intercept / ackermann - 1) < 0.02, "Ackermann intercept is off"

    # 2. The gate itself.
    print(f"\n  measured gradient: {np.degrees(slope):.4f} deg/g")
    print(f"  hand calculation : {np.degrees(p.K_US):.4f} deg/g   (params.py, M2)")
    err = abs(slope / p.K_US - 1)
    print(f"  error            : {100 * err:.2f} %")
    assert err < 0.10, "UNDERSTEER GRADIENT GATE FAILED - do not proceed to M10"

    # 3. Past the linear region the gradient grows: load transfer keeps piling
    #    load onto the outside front, and grip grows slower than load. The
    #    bicycle model cannot predict this - it has one constant gradient.
    hi = [q for q in held if q["ay"] / p.G > 0.55]
    if len(hi) >= 2:
        x = np.array([q["ay"] / p.G for q in hi])
        y = np.array([q["delta"] for q in hi])
        slope_hi = np.polyfit(x, y, 1)[0]
        print(f"\n  gradient above 0.55 g: {np.degrees(slope_hi):.3f} deg/g, "
              f"{slope_hi / slope:.1f}x the linear value")
        assert slope_hi > slope, "the curve should steepen, not flatten"

    # 4. Where it runs out, cross-checked against M8's steer sweep.
    ay_max = max(q["ay"] for q in held) / p.G
    print(f"\n  highest ay held  : {ay_max:.3f} g")
    print(f"  M8 steer sweep   : 0.887 g, by a different method")
    assert 0.80 < ay_max < 0.95

    print("\nPASS -- the plant reproduces its own hand calculation. Gate open.")

    # --- plots ---------------------------------------------------------------

    ay_g = np.array([q["ay"] / p.G for q in held])
    dd = np.degrees([q["delta"] for q in held])

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    line = np.linspace(0, ay_g.max() * 1.05, 50)
    ax[0].plot(ay_g, dd, "o-", ms=5, label="simulation")
    ax[0].plot(line, np.degrees(intercept + slope * line), "k--", lw=1.2,
               label=f"linear fit, {np.degrees(slope):.2f} deg/g")
    ax[0].axhline(np.degrees(ackermann), color="C2", ls=":", lw=1.5,
                  label=f"Ackermann L/R = {np.degrees(ackermann):.2f} deg")
    ax[0].set_xlabel("Lateral acceleration [g]")
    ax[0].set_ylabel("Steer angle [deg]")
    ax[0].set_title(f"Constant-radius skidpad, R = {RADIUS:.0f} m")
    ax[0].legend(fontsize=8)

    # Local slope between neighbouring points: the understeer gradient the car
    # actually has at each lateral acceleration.
    mid = 0.5 * (ay_g[1:] + ay_g[:-1])
    local = np.diff(dd) / np.diff(ay_g)
    ax[1].plot(mid, local, "o-", ms=5)
    ax[1].axhline(np.degrees(p.K_US), color="C3", ls="--", lw=1.5,
                  label=f"M2 hand calc, {np.degrees(p.K_US):.2f} deg/g")
    ax[1].set_xlabel("Lateral acceleration [g]")
    ax[1].set_ylabel("Local understeer gradient [deg/g]")
    ax[1].set_title("Constant only while the tyres are linear")
    ax[1].legend(fontsize=8)

    # Proof the rig is doing what it claims: drive one point and plot the path.
    u_demo = 16.0
    z0 = np.concatenate((initial_state(u_demo), [0.0]))

    def f(t, z):
        x = z[:10]
        d, e = steer_for_radius(x, RADIUS, z[10])
        return np.concatenate((derivatives(t, x, d, speed_hold(x, u_demo)), [e]))

    _, zz = simulate(f, z0, 25.0, DT)
    ax[2].plot(zz[:, 3], zz[:, 4], lw=1.2)
    th = np.linspace(0, 2 * np.pi, 200)
    cx, cy = zz[-1, 3], zz[-1, 4]
    ax[2].plot(RADIUS * np.cos(th) + (zz[0, 3]),
               RADIUS * np.sin(th) + (zz[0, 4] + RADIUS), "k--", lw=1,
               label=f"{RADIUS:.0f} m circle")
    ax[2].set_xlabel("X [m]")
    ax[2].set_ylabel("Y [m]")
    ax[2].set_title(f"The car really is driving a circle ({u_demo:.0f} m/s)")
    ax[2].axis("equal")
    ax[2].legend(fontsize=8)

    for a_ in ax:
        a_.grid(True)

    plt.tight_layout()
    plt.show()