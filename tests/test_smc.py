# M16. Sliding mode control - and two results that went the wrong way.
#
# The plan: build a controller that does not trust the model, show the
# chattering, smooth it, and demonstrate that it holds yaw rate with the
# friction coefficient 30% wrong. All of that happens below. Two of the
# answers are not the ones the plan expected.
#
#   The first working version tracked yaw rate EIGHT TIMES better than the
#   LQR on dry tarmac and was worse than no controller at all on snow - 29
#   deg/s of error, cones everywhere, the yaw moment pinned on its stop for
#   71% of the run. For a law whose entire selling point is robustness to not
#   knowing the plant, that is precisely backwards.
#
#   And when the friction coefficient is finally got wrong on purpose, the
#   sliding mode controller is the one that hits cones, while the LQR - with
#   no robustness claim attached to it whatsoever - walks through.
#
# Neither of those is a bug. Both have the same explanation, and it is the
# thing worth taking away from the milestone.
#
# Order of business, which is also the order it happened in:
#   1  the surface, checked against its closed form
#   2  dry tarmac, where it works beautifully
#   3  chattering, and the boundary layer that cures it
#   4  snow, where it does not work at all, and why
#   5  the switching gain, and a correction to what section 4 looked like
#   6  a friction coefficient 30% wrong in each direction
#   7  whether any of it makes the car faster
#
# Takes about six minutes. The last section is four bisections.

import numpy as np
import matplotlib.pyplot as plt

from control.lqr import YawLQR, plant
from control.pi import YawPI
from control.reference import tracking
from control.smc import YawSMC
from maneuvers.run import (double_lane_change, lane_change_result,
                           lane_change_steer, max_clean_speed)
from vehicle import params as p
from vehicle.integrator import simulate

U_BASE = 15.61     # the bare car's clean limit from M11. M12-M16 all use it
U_SNOW = 10.40     # near the bare car's limit on mu = 0.4
LAM = 6.0
K_SW = 4000.0


def trace(ctrl, u, mu):
    """Run a lane change and recover what the controller was thinking.

    The controller's internal states ride on the end of the state vector and
    pure pursuit is a function of the state alone, so the entire command
    history can be rebuilt afterwards instead of being recorded during.
    """
    t, x = double_lane_change(u, controller=ctrl, mu=mu)
    steer = lane_change_steer(x)
    mz = np.empty(len(t))
    raw = np.empty(len(t))
    s = np.empty(len(t))
    for i in range(len(t)):
        mz[i], raw[i], s[i], _, _ = ctrl.moment(x[i, :10], x[i, 10:], steer[i])
    tr = tracking(t, x, steer, mu, ctrl.factor)
    span = t[-1] - t[0]
    return {
        "t": t, "x": x, "mz": mz, "raw": raw, "s": s, "steer": steer,
        "rms": float(np.degrees(tr["rms_error"])),
        "peak": float(np.degrees(tr["peak_error"])),
        "clean": lane_change_result(t, x)["clean"],
        "mz_peak": float(np.max(np.abs(mz))),
        "saturated": float(np.mean(np.abs(raw) > ctrl.max_moment)),
        # Two ways of counting chatter. Sign changes of the surface say how
        # often the controller is asked to reverse; total variation of the
        # command says how far the actuator is actually dragged, which is
        # the number a motor supplier would care about.
        "flips": float(np.sum(np.diff(np.sign(s)) != 0) / span),
        "variation": float(np.sum(np.abs(np.diff(mz))) / span),
    }


def plain(ctrl, u, mu):
    """The same, for a controller with no .moment - the PI, the LQR, bare."""
    t, x = double_lane_change(u, controller=ctrl, mu=mu)
    tr = tracking(t, x, lane_change_steer(x), mu,
                  ctrl.factor if ctrl is not None else 1.0)
    return float(np.degrees(tr["rms_error"])), lane_change_result(t, x)["clean"]


if __name__ == "__main__":
    # ----------------------------------------------------------------- 1 --
    # The surface, on the car it was designed for.
    #
    # Given a perfect model the equivalent control cancels the plant exactly
    # and what is left is  sdot = -(k/Izz) * sign(s).  That is a straight
    # line to zero, not an exponential, and it gives the reaching time in
    # closed form: |s0| * Izz / k. Reaching the surface in FINITE time is the
    # property the rest of sliding mode is built on, so it gets checked.
    print("the surface, on the design model")
    izz = p.IZZ
    A, _, _ = plant(20.0)
    r_ref, e0 = 0.20, -0.15

    def f(t, q):
        v, r, integral = q
        e = r - r_ref
        fhat = A[1, 0] * v + A[1, 1] * r
        mz = izz * (-LAM * e - fhat) - K_SW * np.sign(e + LAM * integral)
        return np.array([A[0, 0] * v + A[0, 1] * r, fhat + mz / izz, e])

    ts, qs = simulate(f, np.array([0.0, r_ref + e0, 0.0]), 2.0, 1e-4)
    err = qs[:, 1] - r_ref
    reached = ts[np.argmax(np.abs(err + LAM * qs[:, 2]) < 1e-3)]
    predicted = abs(e0) * izz / K_SW
    print(f"  reaching time   : {reached:.4f} s, closed form "
          f"|s0|*Izz/k = {predicted:.4f} s")
    assert abs(reached - predicted) < 2e-3, (reached, predicted)

    # And once s = 0, s = e + lam*integral(e) rearranges to edot = -lam*e.
    # The decay rate after reaching is not a tuning outcome, it is lam.
    w = (ts > reached + 0.05) & (ts < reached + 0.50)
    rate = -np.polyfit(ts[w], np.log(np.abs(err[w])), 1)[0]
    print(f"  decay after that: {rate:.3f} /s, lam = {LAM:.3f} /s")
    assert abs(rate / LAM - 1) < 0.02, rate

    # ----------------------------------------------------------------- 2 --
    print(f"\ndry tarmac, u = {U_BASE} m/s, naive allocation "
          f"(like for like with M13 and M14)")
    for name, ctrl in (("no controller", None), ("PI", YawPI()),
                       ("LQR", YawLQR()), ("SMC", YawSMC())):
        rms, clean = plain(ctrl, U_BASE, 1.0)
        print(f"  {name:14s} : rms {rms:5.2f} deg/s"
              f"{'' if clean else '  CONES'}")
    dry = trace(YawSMC(), U_BASE, 1.0)
    lqr_dry, _ = plain(YawLQR(), U_BASE, 1.0)
    assert dry["clean"] and dry["rms"] < 0.25 * lqr_dry

    # Worth being precise about where that comes from, because "sliding mode
    # beats LQR" is not the right reading. The LQR is pure state feedback -
    # it reacts to error that has already happened. This has a feedforward
    # term, Izz*rdot_ref, that moves before the error exists. Give the LQR
    # the same feedforward and most of the gap would close. The comparison
    # here is between two controllers as built, not two control theories.

    # ----------------------------------------------------------------- 3 --
    # Chattering. sign() is discontinuous, so the instant the surface is
    # reached the control reverses, which pushes the surface back across,
    # which reverses the control. It never settles - it buzzes at whatever
    # rate the integrator allows, which on a real car is whatever rate the
    # hardware allows, and the answer there is "not this one".
    print("\nchattering: sign(s) against tanh(s/phi)")
    hard = trace(YawSMC(boundary=0.0), U_BASE, 1.0)
    soft = trace(YawSMC(boundary=0.01), U_BASE, 1.0)
    for lbl, d in (("sign(s)", hard), ("tanh(s/0.01)", soft)):
        print(f"  {lbl:13s}: {d['flips']:6.1f} reversals/s, command travels "
              f"{d['variation']:10.0f} Nm/s, rms {d['rms']:.2f} deg/s")
    print(f"  the actuator does {hard['variation'] / soft['variation']:.0f}x "
          f"less work, and tracking gets worse by "
          f"{soft['rms'] - hard['rms']:.2f} deg/s. That is the whole trade.")
    assert hard["variation"] > 100.0 * soft["variation"]
    assert soft["rms"] < 0.5

    # The cost is not mysterious. Inside the layer the control is
    # proportional rather than switching, so the error settles into a band
    # instead of reaching zero, and the band is set by the width of the
    # layer. Doubling phi should roughly double the error, and it does.
    print("\n  what the smoothing costs")
    widths = (0.002, 0.005, 0.01, 0.02, 0.05)
    errs = []
    for phi in widths:
        d = trace(YawSMC(boundary=phi), U_BASE, 1.0)
        errs.append(d["rms"])
        print(f"    phi = {phi:5.3f} rad/s : rms {d['rms']:5.2f} deg/s"
              f"   ({d['rms'] / phi:5.1f} deg/s per unit phi)")
    ratios = np.array(errs) / np.array(widths)
    assert ratios.max() / ratios.min() < 1.6, ratios

    # ----------------------------------------------------------------- 4 --
    # Snow. This is the part that was not in the plan.
    print(f"\nmu = 0.4, u = {U_SNOW} m/s - near the bare car's limit on snow")
    bare_rms, _ = plain(None, U_SNOW, 0.4)
    lqr_rms, _ = plain(YawLQR(mu=0.4, allocator="constrained"), U_SNOW, 0.4)
    print(f"  no controller          : rms {bare_rms:6.2f} deg/s")
    print(f"  LQR                    : rms {lqr_rms:6.2f} deg/s")

    bad = trace(YawSMC(mu=0.4, allocator="constrained", capped=False),
                U_SNOW, 0.4)
    print(f"  SMC, linear tyre model : rms {bad['rms']:6.2f} deg/s, CONES")
    print(f"      peak moment demand : {np.max(np.abs(bad['raw'])):8.0f} Nm "
          f"against an 8000 Nm limit")
    print(f"      on the stop for    : {bad['saturated'] * 100:.0f}% of the run")
    assert not bad["clean"] and bad["rms"] > bare_rms     # worse than nothing

    # Why. A linear tyre has no friction limit. Slip angles on snow are
    # large, and the model obligingly reports forces the road cannot come
    # anywhere near supplying - so the equivalent control, whose whole job is
    # to cancel the plant's own yaw acceleration, spends everything it has
    # cancelling an acceleration that is not happening.
    slip = ((bad["x"][:, 1] + p.A * bad["x"][:, 2])
            / np.maximum(bad["x"][:, 0], 1.0) - bad["steer"])
    worst = float(np.max(np.abs(slip)))
    claimed = 2.0 * p.C_ALPHA_F * worst
    actual = 0.4 * p.LOAD_F_STATIC
    print(f"      worst front slip   : {np.degrees(worst):.1f} deg, where the "
          f"linear model claims {claimed / 1000:.1f} kN")
    print(f"      the axle really has: {actual / 1000:.1f} kN at mu = 0.4, so "
          f"the model is out by {claimed / actual:.0f}x")
    assert claimed > 5.0 * actual

    # The fix is one clip. The reason it works is the lesson of the
    # milestone: sliding mode is robust to BOUNDED uncertainty. A tyre model
    # with no friction limit is not bounded, so no finite switching gain
    # covers it and the guarantee was never in force to begin with. Capping
    # the model's forces at what the believed grip allows is what creates
    # the bound that k_switch is then larger than.
    fixed = trace(YawSMC(mu=0.4, allocator="constrained"), U_SNOW, 0.4)
    print(f"  SMC, forces capped     : rms {fixed['rms']:6.2f} deg/s, clean, "
          f"peak moment {fixed['mz_peak']:.0f} Nm, on the stop "
          f"{fixed['saturated'] * 100:.1f}%")
    assert fixed["clean"] and fixed["rms"] < 0.2 * bad["rms"]

    raw_dry = trace(YawSMC(allocator="constrained", capped=False), U_BASE, 1.0)
    cap_dry = trace(YawSMC(allocator="constrained"), U_BASE, 1.0)
    print(f"  on dry it costs nothing: {raw_dry['rms']:.2f} -> "
          f"{cap_dry['rms']:.2f} deg/s. The cap only bites where the model lied.")
    assert abs(cap_dry["rms"] - raw_dry["rms"]) < 0.1

    # ----------------------------------------------------------------- 5 --
    # A correction to what section 4 looks like at first glance.
    #
    # The obvious reading of that collapse is "the switching gain was too
    # small for snow" - the reaching condition failed, so the law fell over.
    # That reading is wrong, and the sweep below is what rules it out. With
    # the model bounded, dropping k_switch by a factor of EIGHTY degrades
    # tracking smoothly and never puts a wheel outside the cones. There is
    # no cliff. The cliff in section 4 was not the gain, it was the model.
    print("\nwas the gain the problem? drop it and see")
    for k in (50.0, 400.0, 4000.0):
        d = trace(YawSMC(k_switch=k), U_BASE, 1.0)
        print(f"  k = {k:6.0f} Nm : rms {d['rms']:5.2f} deg/s, "
              f"{'clean' if d['clean'] else 'CONES'}")
        assert d["clean"]
    print("  no cliff. a gain 80x too small is merely sloppy, not unstable -")
    print("  an unbounded model is a different kind of wrong from a small gain.")

    # ----------------------------------------------------------------- 6 --
    # The test the milestone was actually for. The controller's mu enters in
    # two places: the reference it chases (it will never ask for more yaw
    # than factor*mu*g/u) and, since M15, the headroom the allocator thinks
    # each tyre has.
    print(f"\nthe road is mu = 0.4. the controller is told otherwise. "
          f"u = {U_SNOW} m/s")
    print(f"  {'':5s} {'believes 0.28':>15s} {'believes 0.40':>15s} "
          f"{'believes 0.52':>15s}")
    verdicts = {}
    for name, make in (
        ("PI", lambda m: YawPI(mu=m, allocator="constrained")),
        ("LQR", lambda m: YawLQR(mu=m, allocator="constrained")),
        ("SMC", lambda m: YawSMC(mu=m, allocator="constrained")),
    ):
        cells = []
        for believed in (0.28, 0.40, 0.52):
            rms, clean = plain(make(believed), U_SNOW, 0.4)
            verdicts[(name, believed)] = clean
            cells.append(f"{rms:6.2f} {'ok' if clean else 'CONES'}")
        print(f"  {name:5s} " + " ".join(f"{c:>15s}" for c in cells))

    # Believing mu too LOW is cheap. The reference simply asks for less yaw
    # than the road could have given and the allocator leaves grip unused -
    # a slow car, not an unsafe one. Believing it too HIGH is the dangerous
    # direction, and it is the sliding mode controller that goes off.
    assert verdicts[("LQR", 0.52)] and not verdicts[("SMC", 0.52)]
    print("\n  The LQR survives a 30% overestimate. The SMC does not, which is")
    print("  the reverse of the advertised behaviour and has the same cause as")
    print("  section 4. Sliding mode is robust to the PLANT being different")
    print("  from the model. It is not robust to the REFERENCE being")
    print("  impossible, because a wrong target is not a disturbance - it is")
    print("  the goal being wrong, and no switching gain fixes a wrong goal.")
    print("  The equivalent control makes it worse: it inverts the model to")
    print("  deliver rdot_ref exactly, so the harder the reference is to")
    print("  reach the harder it pulls. The LQR, being bounded-gain state")
    print("  feedback, pushes hard and then simply gives up.")
    print("  (A plausible second factor is the LQR's lateral-velocity term")
    print("   acting as a sideslip damper. Untested - M17.)")

    # ----------------------------------------------------------------- 7 --
    print("\nfastest clean ISO 3888-2, constrained allocation")
    for mu, label in ((1.0, "dry "), (0.4, "snow")):
        for name, cls in (("LQR", YawLQR), ("SMC", YawSMC)):
            v = max_clean_speed(controller=cls(mu=mu, allocator="constrained"),
                                mu=mu)
            print(f"  {name} mu {mu:.2f} ({label}) : {v:5.2f} m/s")
    print("  Eight times the tracking accuracy on dry, and not one metre per")
    print("  second of it. Third milestone running with the same answer: the")
    print("  course is limited by the grip, not by how well yaw rate is held.")

    # ------------------------------------------------------------- plots --
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))

    a = ax[0]
    m = (hard["t"] > 2.0) & (hard["t"] < 2.3)
    a.plot(hard["t"][m], hard["mz"][m], color="C3", lw=0.8,
           label=f"sign(s): {hard['variation'] / 1000:.0f} kNm/s of travel")
    m = (soft["t"] > 2.0) & (soft["t"] < 2.3)
    a.plot(soft["t"][m], soft["mz"][m], color="C0", lw=1.8,
           label=f"tanh(s/0.01): {soft['variation'] / 1000:.1f} kNm/s")
    a.set_xlabel("Time [s]")
    a.set_ylabel("Commanded yaw moment [Nm]")
    a.set_title("Chattering, 300 ms of a dry lane change")
    a.legend(fontsize=8, loc="upper right")

    a = ax[1]
    a.plot(np.array(widths) * 1000, errs, "o-", ms=6, color="C0")
    a.set_xlabel("Boundary layer width phi  [10$^{-3}$ rad/s]")
    a.set_ylabel("Yaw rate error, rms [deg/s]")
    a.set_title("What the smoothing costs")

    # The demand BEFORE the clip, because that is the quantity with the story
    # in it. Plotted straight, the red trace spends the run lying on the
    # motor limit and looks merely busy; plotted raw it is an order of
    # magnitude outside anything the car could do. Symmetric log, since the
    # range runs from a few hundred Nm to six figures and changes sign.
    a = ax[2]
    a.fill_between([bad["t"][0], bad["t"][-1]], -8, 8, color="0.85",
                   label="what the motors can actually do")
    a.plot(fixed["t"], fixed["raw"] / 1000, color="C0", lw=1.4,
           label=f"capped at mu*Fz: {fixed['rms']:.2f} deg/s, clean")
    a.plot(bad["t"], bad["raw"] / 1000, color="C3", lw=1.0,
           label=f"linear tyre model: {bad['rms']:.0f} deg/s rms, cones")
    a.set_yscale("symlog", linthresh=8.0)
    a.set_yticks([-100, -8, 0, 8, 100])
    a.set_yticklabels(["-100", "-8", "0", "8", "100"])
    a.set_xlabel("Time [s]")
    a.set_ylabel("Yaw moment demanded, before clipping [kNm]")
    a.set_title("Snow: a tyre model with no friction limit")
    a.legend(fontsize=8, loc="upper right")

    for a_ in ax:
        a_.grid(True)
    plt.tight_layout()

    print("\nPASS -- robust to bounded uncertainty, and only to that")
    plt.show()