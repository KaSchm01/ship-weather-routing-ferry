"""Figures for the poster that are not result charts (runs/figures/).

    python value_mpc/poster_figures.py

    control_loop.png     the closed loop: two plans, the evidence, the learned trust
    example_voyage.png   one test voyage on the map for a good and a useless forecast (needs runs/page_data.json)
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figures import FIGURES, style

INK, MUTED = "#16263d", "#5d6b7a"
COLOR = {"plan": "#e08a1e", "mpc": "#1b8a6b", "forecast": "#7a5cc0", "learned": "#c2185b", "oracle": "#1f4e9c"}


def box(ax, x, y, w, h, text, edge=INK, face="white", size=8, weight="normal", color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=face, ec=edge, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=color, fontweight=weight,
            linespacing=1.35)


def arrow(ax, start, end, color=INK, style="-|>", curve=0.0, dashed=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=11, lw=1.3, color=color,
                                 connectionstyle=f"arc3,rad={curve}", linestyle="--" if dashed else "-",
                                 shrinkA=2, shrinkB=2))


def control_loop():
    style()
    fig, ax = plt.subplots(figsize=(8.4, 3.7))
    ax.set_xlim(0, 10.7)
    ax.set_ylim(0, 4.85)
    ax.axis("off")
    size = 7.5
    # what the ship knows
    box(ax, 0.1, 3.05, 2.2, 0.9, "Weather seen now\n(the whole sea)", size=size)
    box(ax, 0.1, 1.7, 2.2, 0.9, "Forecast held\n(quality not told)", size=size)
    box(ax, 0.1, 0.15, 2.2, 1.1, "Evidence: how well did\nearlier forecasts match\nwhat happened?", edge=COLOR["learned"], size=size)
    # the two plans and the learned trust
    box(ax, 3.05, 3.05, 2.9, 0.9, "Plan to the port as if the\nweather stayed   →   $Q_{pers}(e)$", edge=COLOR["mpc"], size=size)
    box(ax, 3.05, 1.7, 2.9, 0.9, "Plan to the port on the\nforecast   →   $Q_{fc}(e)$", edge=COLOR["forecast"], size=size)
    box(ax, 3.05, 0.15, 2.9, 1.1, "Learned network\nreads the evidence\n→   trust  $w$  (0 to 1)", edge=COLOR["learned"],
        face="#fdf3f7", weight="bold", color=COLOR["learned"], size=size)
    # the decision
    box(ax, 6.7, 1.95, 2.35, 1.6, "$Q(e) = (1-w)\\,Q_{pers}(e)$\n$\\qquad\\quad +\\ w\\,Q_{fc}(e)$\n\nsail the edge with\nthe smallest $Q$", face="#f1f3f6", size=size)
    box(ax, 9.45, 2.3, 1.15, 0.9, "Ship sails\none edge", face="#dceaf5", size=size)
    arrow(ax, (2.3, 3.5), (3.05, 3.5))
    arrow(ax, (2.3, 2.15), (3.05, 2.15))
    arrow(ax, (2.3, 0.7), (3.05, 0.7), COLOR["learned"])
    arrow(ax, (5.95, 3.5), (6.7, 3.1), COLOR["mpc"])
    arrow(ax, (5.95, 2.15), (6.7, 2.45), COLOR["forecast"])
    arrow(ax, (5.95, 0.7), (7.6, 1.95), COLOR["learned"], curve=0.25)
    arrow(ax, (9.05, 2.75), (9.45, 2.75))
    # the loop closes: the weather has changed, the forecast can be checked
    ax.plot([10.0, 10.0, 1.2], [3.2, 4.4, 4.4], "--", color=MUTED, lw=1.3)
    arrow(ax, (1.2, 4.4), (1.2, 3.95), MUTED, dashed=True)
    ax.text(5.6, 4.62, "at the next node the weather has changed, and the forecast can be checked against it",
            ha="center", va="center", fontsize=7.5, color=MUTED)
    arrow(ax, (0.6, 3.05), (0.6, 2.6), MUTED, dashed=True)
    arrow(ax, (0.6, 1.7), (0.6, 1.25), MUTED, dashed=True)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / "control_loop.png", bbox_inches="tight", pad_inches=0.05)
    return FIGURES / "control_loop.png"


def example_voyage(voyage_index=None):
    """One test voyage for the smallest and the largest sigma: where each controller sails."""
    data = json.loads((RUNS / "page_data.json").read_text())
    lat, lon = np.array(data["graph"]["lat"]), np.array(data["graph"]["lon"])
    voyages, noises = data["voyages"], data["noises"]
    if voyage_index is None:        # the voyage on which full trust in a useless forecast costs most
        gap = [(v["runs"]["forecast"][-1]["cost"] or 0) - (v["runs"]["learned"][-1]["cost"] or np.inf) for v in voyages]
        voyage_index = int(np.argmax(gap))
    voyage = voyages[voyage_index]
    style()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), sharex=True, sharey=True)
    for ax, k in zip(axes, (0, len(noises) - 1)):
        ax.set_facecolor("#ece8dc")
        ax.scatter(lon, lat, s=5, marker="s", color="#dceaf5", lw=0, zorder=1)
        lines = [("oracle", voyage["oracle"], "Oracle", "--", 1.3), ("mpc", voyage["mpc"], "MPC, persistence", "-", 1.5),
                 ("forecast", voyage["runs"]["forecast"][k], "MPC on the forecast", "-", 1.5),
                 ("learned", voyage["runs"]["learned"][k], "Learned trust", "-", 2.4)]
        for key, run, label, dash, width in lines:
            above = 100.0 * (run["cost"] / voyage["oracle"]["cost"] - 1.0)
            ax.plot(lon[run["path"]], lat[run["path"]], dash, color=COLOR[key], lw=width, zorder=3 if key == "learned" else 2,
                    label=label if key == "oracle" else f"{label}: +{above:.1f} %")
        for code in (voyage["start"], voyage["arrival"]):
            node = data["ports"][code]["node"]
            ax.plot(lon[node], lat[node], "o", color="black", ms=4, zorder=4)
            ax.annotate(data["ports"][code]["name"], (lon[node], lat[node]), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=7, zorder=5)
        ax.set_title(f"forecast error σ = {noises[k]:g}" + (" (good)" if k == 0 else " (useless)"), loc="left", fontsize=8.5)
        ax.legend(frameon=True, framealpha=0.9, fontsize=6.5, loc="lower left")
        ax.set_aspect(1.0 / np.cos(np.radians(lat.mean())))
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("latitude (°N)")
    for ax in axes:
        ax.set_xlabel("longitude (°E)")
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
    date = voyage["atd"][:8]
    fig.suptitle(f"Departure {date[:4]}-{date[4:6]}-{date[6:]}: sailing time above the oracle on one test voyage",
                 x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES / "example_voyage.png", bbox_inches="tight", pad_inches=0.05)
    return FIGURES / "example_voyage.png"


if __name__ == "__main__":
    print(control_loop())
    if (RUNS / "page_data.json").exists():
        print(example_voyage())
