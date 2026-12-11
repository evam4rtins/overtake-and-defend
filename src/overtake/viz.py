
from __future__ import annotations
from typing import Dict, Optional
import matplotlib.pyplot as plt
import numpy as np

from .speed_profile import accelerations
from .track import arc_length, curvature

COLORS = {"ego": "tab:red", "opponent": "tab:blue", "attacker": "tab:red", "defender": "tab:blue"}


def _color(name: str, k: int) -> str:
    return COLORS.get(name, f"C{k}")


def draw_track(ax, track, title: str = "Trajectories"):
    """ Track edges and the corner, with equal axes. """
    left, right = track.bounds()
    ax.plot(*left, "k", lw=1)
    ax.plot(*right, "k", lw=1)
    ax.set(xlabel="x [m]", ylabel="y [m]", aspect="equal", title=title)


def car_outline(x, y, psi, params):
    """ Corners of the car's rectangle (closed polygon), for drawing it to scale. """
    l, w = params.length / 2.0, params.width / 2.0
    corners = np.array([[l, w], [l, -w], [-l, -w], [-l, w], [l, w]])
    c, s = np.cos(psi), np.sin(psi)
    return x + c * corners[:, 0] - s * corners[:, 1], y + s * corners[:, 0] + c * corners[:, 1]


def plot_episode(track, result, plans: Optional[Dict[str, object]] = None, outcome=None, title: str = ""):
    """
    One run in 6 panels: trajectories (with the cars drawn at the start and at the end),
    speed v(s), lateral position d(s), gap between the first two cars, g-g diagram, summary.

    Args:
        track:   CornerTrack.
        result:  EpisodeResult from Simulator.run().
        plans:   optional dict name -> GlobalPlan, drawn as dotted racing lines.
        outcome: optional Outcome, printed in the summary panel.
        title:   figure title.

    Returns:
        matplotlib Figure.
    """
    plans = plans or {}
    names = list(result.cars)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    ax_map, ax_v, ax_d, ax_gap, ax_gg, ax_info = axes.ravel()

    # Trajectories
    draw_track(ax_map, track)
    for k, name in enumerate(names):
        log, color = result.cars[name], _color(name, k)
        if name in plans:
            ax_map.plot(*track.from_frenet(track.s, plans[name].d), ":", color=color, lw=0.8)
        ax_map.plot(log["x"], log["y"], color=color, label=name)
        for i in (0, -1):
            ax_map.fill(*car_outline(log["x"][i], log["y"][i], log["psi"][i], result.params[name]),
                        color=color, alpha=0.6 if i == 0 else 0.3)
    ax_map.legend(fontsize=8)

    # Speed and lateral position along the track
    for k, name in enumerate(names):
        log, color = result.cars[name], _color(name, k)
        if name in plans:
            ax_v.plot(plans[name].s, plans[name].trajectory.v, ":", color=color, lw=0.8)
            ax_d.plot(plans[name].s, plans[name].d, ":", color=color, lw=0.8)
        ax_v.plot(log["s"], log["v"], color=color, label=name)
        ax_d.plot(log["s"], log["d"], color=color, label=name)
    for ax in (ax_v, ax_d):
        ax.axvspan(track.corner_start, track.corner_end, color="0.92", zorder=0)
    half = track.width / 2.0
    ax_d.axhline(half, color="k", lw=0.8)
    ax_d.axhline(-half, color="k", lw=0.8)
    ax_v.set(xlabel="s [m]", ylabel="v [m/s]", title="Speed along the track (dotted: racing line)")
    ax_d.set(xlabel="s [m]", ylabel="d [m] (> 0 = left)", title="Lateral position (lines: track edges)")
    ax_v.legend(fontsize=8)

    # Gap between the first two cars
    if len(names) >= 2:
        a, b = names[0], names[1]
        ax_gap.plot(result.cars[b]["t"], result.cars[b]["s"] - result.cars[a]["s"], color="tab:purple")
        ax_gap.axhline(0.0, color="k", lw=0.8)
        ax_gap.set(xlabel="t [s]", ylabel="[m]",
                   title=f"s_{b} - s_{a} (> 0: {b} ahead), min clearance {result.min_clearance:.2f} m")

    # g-g diagram from the logged accelerations
    theta = np.linspace(0, 2 * np.pi, 200)
    for k, name in enumerate(names):
        log, p = result.cars[name], result.params[name]
        ax_gg.plot(p.a_y_max * np.cos(theta), p.a_x_max * np.sin(theta), color=_color(name, k), lw=0.8)
        ax_gg.plot(log["a_y"], log["a_x"], ".", ms=2, color=_color(name, k), label=name)
    ax_gg.set(xlabel="a_y [m/s²]", ylabel="a_x [m/s²]", aspect="equal", title="g-g diagram (line: friction ellipse)")
    ax_gg.legend(fontsize=8)

    # Summary
    ax_info.axis("off")
    lines = [f"{name}: finish " + ("-" if result.finish_times[name] is None else f"{result.finish_times[name]:.2f} s")
             for name in names]
    lines += [f"collision: {result.collision}", f"off track: {result.off_track}",
              f"min clearance: {result.min_clearance:.2f} m"]
    if outcome is not None:
        margin = None if outcome.margin is None else round(outcome.margin, 2)
        lines += ["", f"success: {outcome.success}", f"overtook: {outcome.overtook}",
                  f"safe re-entry: {outcome.safe_reentry}", f"margin t_opp - t_ego: {margin} s"]
    ax_info.text(0.0, 1.0, "\n".join(lines), va="top", family="monospace", fontsize=11)

    if title:
        fig.suptitle(title)
    return fig


def path_gg(track, plan):
    """ (a_x, a_y) along a racing line, e.g. to compare the plan with the logged g-g points. """
    x, y = track.from_frenet(track.s, plan.d)
    return accelerations(arc_length(x, y), plan.trajectory.v, curvature(x, y))
