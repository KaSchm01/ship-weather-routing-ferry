"""Tables and figures of the forecast experiment on the test weeks.

    python value_mpc/forecast_results.py            (after run_forecast.py --name test ...)

Reads runs/forecast/test.parquet and runs/forecast_selected.json. Writes
    runs/forecast_test_table.csv          time above the oracle [%] per controller and sigma, and over all sigmas
    runs/forecast_test_differences.csv    learned trust against every other controller, per sigma and over all
    runs/figures/forecast_by_quality.png  the table as lines over sigma
    runs/figures/forecast_all.png         mean over all sigmas with 95 % intervals
    runs/figures/learned_trust.png        the trust the learned controller used, per sigma
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RUNS

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures import FIGURES, style
from forecast_tables import by_noise, difference, interval_all

COLOR = {"plan": "#e08a1e", "mpc": "#1b8a6b", "forecast": "#7a5cc0", "fixed": "#5f7d95", "skill": "#9a8c5a",
         "learned": "#c2185b", "told": "#9aa3ad", "other": "#b98aa0", "oracle": "#1f4e9c"}
LABEL = {"plan": "Route planned in port on the forecast (operators' baseline)",
         "mpc": "MPC, weather assumed to persist (ignores the forecast)",
         "forecast": "MPC on the forecast (full trust)",
         "fixed": "Blend with the best fixed trust",
         "skill": "Blend, trust from a hand-made skill rule",
         "learned": "Blend with learned trust",
         "other": "Blend with learned trust, the other training signal",
         "told": "Reference: best fixed trust for each σ (told σ)"}


def load(name="test"):
    """(results with page keys as method names, the keys present, the sigmas)."""
    selected = json.loads((RUNS / "forecast_selected.json").read_text())
    results = pd.read_parquet(RUNS / "forecast" / f"{name}.parquet")
    names = {"plan": "forecast_plan", "mpc": "mpc_persistence", "forecast": "mpc_forecast", "fixed": selected["fixed"],
             "skill": "trust_by_skill", "other": (selected.get("learned_other") or [None])[0],
             "learned": selected["learned"],
             "told": "trust_told_sigma", "oracle": "oracle"}
    names = {key: name for key, name in names.items() if name in set(results.method)}
    results = results[results.method.isin(names.values())].copy()
    results["method"] = results.method.map({name: key for key, name in names.items()})
    selected["signal"] = {key: ("the outcomes of training voyages" if "outcome" in names[key] else "hindsight costs")
                          for key in ("learned", "other") if key in names}
    return results, [key for key in names if key != "oracle"], sorted(results.noise.unique()), selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="test")
    args = parser.parse_args()
    results, keys, noises, selected = load(args.results)
    suffix = "" if args.results == "test" else f"_{args.results}"

    table = by_noise(results).loc[keys]
    interval = interval_all(results, keys)
    table["all_lo"], table["all_hi"] = [interval[k][0] for k in keys], [interval[k][1] for k in keys]
    table.insert(0, "controller", [LABEL[k] for k in keys])
    table.to_csv(RUNS / f"forecast_test_table{suffix}.csv")
    differences = pd.concat([difference(results, "learned", other).assign(learned_against=other)
                             for other in keys if other != "learned"])
    differences.to_csv(RUNS / f"forecast_test_differences{suffix}.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.drop(columns="controller").round(2).to_string())
    print(differences[differences.noise == "all"].round(3).to_string(index=False))

    style()
    FIGURES.mkdir(exist_ok=True)
    x = np.arange(len(noises))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for key in [k for k in ("plan", "mpc", "forecast", "fixed", "skill", "learned") if k in keys]:
        ax.plot(x, table.loc[key, noises], "-o", color=COLOR[key], lw=2.4 if key == "learned" else 1.5,
                ms=5 if key == "learned" else 3.5, label=LABEL[key], zorder=3 if key == "learned" else 2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{noise:g}" for noise in noises])
    ax.set_xlabel("forecast error σ (0.25 = good, 8 = useless); the ship is not told")
    ax.set_ylabel("sailing time above the oracle (%)")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    fig.suptitle("Held-out test weeks: the learned trust stays close to the best controller\nat every forecast quality, without being told the quality",
                 x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES / f"forecast_by_quality{suffix}.png", bbox_inches="tight", pad_inches=0.05)

    fig, ax = plt.subplots(figsize=(7.4, 0.42 * len(keys) + 1.0))
    order = [k for k in ("plan", "mpc", "forecast", "fixed", "skill", "other", "learned", "told") if k in keys]
    for y, key in enumerate(reversed(order)):
        r = table.loc[key]
        ax.plot([r.all_lo, r.all_hi], [y, y], color=COLOR[key], lw=3, alpha=0.45, solid_capstyle="round")
        ax.plot(r["all"], y, "o", color=COLOR[key], ms=7)
        ax.annotate(f"{r['all']:.1f} %", (r.all_hi, y), xytext=(6, 0), textcoords="offset points", va="center",
                    color=COLOR[key], fontsize=8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([LABEL[k] for k in reversed(order)])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.axvline(0, color=COLOR["oracle"], lw=1.5)
    ax.set_xlim(-0.3, 1.16 * table.all_hi.max())
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("sailing time above the oracle (%), mean over all forecast qualities")
    fig.tight_layout()
    fig.savefig(FIGURES / f"forecast_all{suffix}.png", bbox_inches="tight", pad_inches=0.05)

    if "learned" in keys:
        trust = results[results.method == "learned"].groupby("noise").mean_trust
        fig, ax = plt.subplots(figsize=(4.6, 3.0))
        ax.fill_between(x, trust.quantile(0.1), trust.quantile(0.9), color=COLOR["learned"], alpha=0.15, lw=0,
                        label="80 % of the voyages")
        ax.plot(x, trust.mean(), "-o", color=COLOR["learned"], lw=2, label="learned trust, mean of a voyage")
        told = [selected["trust_told_sigma"][f"{noise:g}"] for noise in noises]
        ax.plot(x, told, "s--", color=COLOR["told"], lw=1.2, ms=4, label="best fixed trust when σ is known")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{noise:g}" for noise in noises])
        ax.set_xlabel("forecast error σ (not told to the ship)")
        ax.set_ylabel("trust in the forecast")
        ax.set_ylim(-0.03, 1.03)
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGURES / f"learned_trust{suffix}.png", bbox_inches="tight", pad_inches=0.05)


if __name__ == "__main__":
    main()
