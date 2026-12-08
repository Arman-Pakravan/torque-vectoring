# The lane change, as a picture that moves.
#
# Every number in this project is a summary of something that happened over
# about four seconds, and summaries are what you reach for when the reader
# cannot watch. A GIF lets them watch. Two cars enter the same course at the
# same speed, one with torque vectoring and one without, and the difference
# is visible before anyone has read a table.
#
# The bottom panel is there because the top panel alone would be a driving
# video. Yaw rate against time, with the reference the controller is chasing
# and a cursor showing where in the run the cars currently are, is what makes
# it a control systems figure rather than a car going round some cones.
#
# Nothing here recomputes or approximates anything. Both cars are run through
# the same simulate() the tests use, at the same timestep, and the frames are
# samples of those trajectories.

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from control import reference
from maneuvers import lane_change
from maneuvers.run import double_lane_change, lane_change_steer
from vehicle import params as p

FPS = 25
CONES_PER_EDGE = 4


def gate_cones():
    """Cone positions, from the same SECTIONS the pass/fail check reads.

    Taking them from anywhere else would let the picture and the verdict
    disagree, which is the one thing a figure like this must never do.
    """
    pts = []
    for x0, x1, width, centre in lane_change.SECTIONS:
        if width is None:
            continue
        for x in np.linspace(x0, x1, CONES_PER_EDGE):
            pts.append((x, centre - width / 2.0))
            pts.append((x, centre + width / 2.0))
    return np.array(pts)


def offending_corner(X, Y, psi):
    """Where the body actually crossed a gate line, per sample.

    cone_hits() reports HOW FAR outside the car got but not WHICH corner did
    it, and marking the centre of gravity instead would put the cross in the
    middle of the lane while the car is still inside it. The car yaws through
    the swerve, so the corner that strikes is metres from the centre.

    Reads lane_change.SECTIONS and lane_change.corners, the same two things
    the pass/fail check reads, so the picture cannot disagree with the
    verdict.
    """
    pts = lane_change.corners(np.atleast_1d(X), np.atleast_1d(Y),
                              np.atleast_1d(psi))
    best = np.zeros(len(pts))
    where = np.full((len(pts), 2), np.nan)
    for x0, x1, width, centre in lane_change.SECTIONS:
        if width is None:
            continue
        lo, hi = centre - width / 2.0, centre + width / 2.0
        inside = (pts[:, :, 0] >= x0) & (pts[:, :, 0] <= x1)
        out = np.maximum(lo - pts[:, :, 1], pts[:, :, 1] - hi)
        out = np.where(inside, out, 0.0)
        k = np.argmax(out, axis=1)
        rows = np.arange(len(pts))
        better = out[rows, k] > best
        best = np.where(better, out[rows, k], best)
        where[better] = pts[rows, k][better]
    return best, where


def _trace(controller, u, mu):
    t, x = double_lane_change(u, controller=controller, mu=mu)
    steer = lane_change_steer(x)
    ref = np.array([reference.yaw_rate(x[i, 0], steer[i], mu,
                                       getattr(controller, "factor", 1.0))
                    for i in range(len(t))])
    hits = lane_change.cone_hits(x[:, 3], x[:, 4], x[:, 5])
    _, spot = offending_corner(x[:, 3], x[:, 4], x[:, 5])
    return {"t": t, "x": x, "ref": ref, "hits": hits, "spot": spot}


def lane_change_gif(path, controller, u=16.5, mu=1.0, fps=FPS, dpi=80,
                    labels=("no controller", "torque vectoring")):
    """Two cars, one course. Writes a GIF to `path`.

    u defaults to 16.5 m/s, which is chosen rather than guessed: M11 measured
    the bare car's clean limit at 15.61 and M15 measured the controlled car's
    at 16.56, so this is a speed the controller survives and the bare car
    does not. The GIF is showing a real margin, not a staged one.
    """
    bare = _trace(None, u, mu)
    ctrl = _trace(controller, u, mu)

    span = min(bare["t"][-1], ctrl["t"][-1])
    frames = np.arange(0.0, span, 1.0 / fps)
    cones = gate_cones()
    xs = np.linspace(0, lane_change.LENGTH, 400)

    # One lane each. The two cars start in the same place and follow the same
    # reference, so drawn on one set of axes they sit on top of each other and
    # the viewer sees one car. These are two separate simulations and showing
    # them as two is both clearer and more honest than overlaying them.
    fig, (lane_a, lane_b, bot) = plt.subplots(
        3, 1, figsize=(13, 7.2), height_ratios=[1.0, 1.0, 1.15])
    fig.set_dpi(dpi)

    bodies, trails, marks = [], [], []
    for ax, run, colour, label in ((lane_a, bare, "C3", labels[0]),
                                   (lane_b, ctrl, "C0", labels[1])):
        ax.plot(cones[:, 0], cones[:, 1], "^", color="darkorange", ms=6,
                zorder=1)
        ax.plot(xs, lane_change.path_y(xs), ":", color="0.6", lw=1.1, zorder=0)
        ax.set_xlim(-3, lane_change.LENGTH + 4)
        ax.set_ylim(-3.0, 6.6)
        ax.set_aspect("equal")
        ax.set_ylabel("y [m]")
        ax.grid(True, alpha=0.3)
        ax.text(0.5, 5.2, label, fontsize=10, family="monospace",
                color=colour, weight="bold")

        body = plt.Polygon(np.zeros((4, 2)), closed=True, fc=colour,
                           ec="black", lw=0.8, zorder=3)
        ax.add_patch(body)
        trail, = ax.plot([], [], "-", color=colour, lw=1.4, alpha=0.6,
                         zorder=2)
        # Where the car first put a corner outside a gate. Marked where it
        # happened and left there, because a hit does not un-happen.
        mark, = ax.plot([], [], "x", color="red", ms=14, mew=3, zorder=4)
        bodies.append(body)
        trails.append(trail)
        marks.append(mark)

        bot.plot(run["t"], np.degrees(run["x"][:, 2]), color=colour, lw=1.6,
                 label=label)

    lane_a.set_title(f"ISO 3888-2 double lane change, {u:.1f} m/s "
                     f"({u * 3.6:.0f} km/h), dry")
    bot.plot(ctrl["t"], np.degrees(ctrl["ref"]), "--", color="0.35", lw=1.2,
             label="reference")
    cursor = bot.axvline(0.0, color="0.2", lw=1.0)
    bot.set_xlim(0, span)
    bot.set_ylim(-62, 50)
    bot.set_xlabel("Time [s]")
    bot.set_ylabel("Yaw rate [deg/s]")
    bot.legend(fontsize=8, loc="lower center", ncol=3)
    bot.grid(True, alpha=0.3)

    def draw(now):
        out = []
        for run, body, trail, mark in zip((bare, ctrl), bodies, trails, marks):
            k = min(int(np.searchsorted(run["t"], now)), len(run["t"]) - 1)
            body.set_xy(lane_change.corners(run["x"][k:k + 1, 3],
                                            run["x"][k:k + 1, 4],
                                            run["x"][k:k + 1, 5])[0])
            trail.set_data(run["x"][:k + 1, 3], run["x"][:k + 1, 4])
            struck = np.flatnonzero(run["hits"][:k + 1] > 0)
            if len(struck):
                j = struck[0]
                body.set_fc("red")
                mark.set_data([run["spot"][j, 0]], [run["spot"][j, 1]])
            out += [body, trail, mark]
        cursor.set_xdata([now, now])
        return out + [cursor]

    plt.tight_layout()
    anim = FuncAnimation(fig, draw, frames=frames, blit=False,
                         interval=1000 / fps)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)

    return {"bare_hit": bool(bare["hits"].max() > 0),
            "ctrl_hit": bool(ctrl["hits"].max() > 0),
            "frames": len(frames)}