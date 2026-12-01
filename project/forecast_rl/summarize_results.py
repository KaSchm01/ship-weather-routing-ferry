"""Combine saved RL runs and reference baselines into the final results table.

Usage (from the VISIR root, after the training runs and the baseline runs):

    python -m project.forecast_rl.summarize_results <path-to-forecast_rl-folder>

Inputs, all in the forecast_rl output folder:
    held_s{skill}_{seed}.csv   learned + nominal_visir rows from run_experiment
    base_s{skill}.csv          reference policies from reference_baselines

Outputs, written to the same folder:
    final_table.csv            one row per (skill, policy) with paired statistics
    final_per_scenario.csv     long table of every scenario, for plots
    final_results.json         compact numbers for the project website
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

POLICY_ORDER = ["nominal_visir", "untrained_rl", "learned", "forecast_visir", "calibrated_visir",
                "perfect_foresight"]


def load_runs(folder: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(folder.glob("held_s*_*.csv")):
        match = re.fullmatch(r"held_s(\d{3})_(\d+)\.csv", path.name)
        if not match:
            continue
        frame = pd.read_csv(path)
        frame["skill"] = int(match.group(1)) / 100
        frame["train_seed"] = int(match.group(2))
        frames.append(frame)
    for path in sorted(folder.glob("base_s*.csv")):
        match = re.fullmatch(r"base_s(\d{3})\.csv", path.name)
        if not match:
            continue
        frame = pd.read_csv(path)
        frame["skill"] = int(match.group(1)) / 100
        frame["train_seed"] = -1  # reference policies need no training
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"no held_s*_*.csv or base_s*.csv files in {folder}")
    return pd.concat(frames, ignore_index=True)


def check_nominal_consistency(data: pd.DataFrame, tol: float = 1e-6) -> float:
    """Max difference between nominal_visir rows of different runs (should be 0)."""
    nominal = data[data.policy == "nominal_visir"]
    spread = nominal.groupby(["skill", "seed"])["co2_tonnes"].agg(lambda s: s.max() - s.min())
    worst = float(spread.max()) if len(spread) else 0.0
    if worst > tol:
        print(f"WARNING: nominal_visir differs between runs by up to {worst:.6f} t; "
              "the baseline runs may not use the same scenarios as the RL runs.")
    return worst


def paired_table(data: pd.DataFrame) -> pd.DataFrame:
    """Per skill and policy: mean CO2 and paired savings versus nominal VISIR.

    The learned policy is averaged over its training seeds scenario by scenario
    first, so every policy contributes one value per held-out scenario.
    """
    per_scenario = (data.groupby(["skill", "policy", "seed"])
                    .agg(co2_tonnes=("co2_tonnes", "mean"),
                         duration_hours=("duration_hours", "mean"),
                         arrived=("arrived", "mean"))
                    .reset_index())
    rows = []
    for skill, block in per_scenario.groupby("skill"):
        wide = block.pivot(index="seed", columns="policy", values="co2_tonnes")
        nominal = wide["nominal_visir"]
        forecast_gain = (nominal - wide["forecast_visir"]).mean() if "forecast_visir" in wide else np.nan
        for policy in [p for p in POLICY_ORDER if p in wide.columns]:
            saving = nominal - wide[policy]
            n = int(saving.notna().sum())
            mean_saving = float(saving.mean())
            half_width = float(1.96 * saving.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
            sub = block[block.policy == policy]
            seeds_used = data[(data.skill == skill) & (data.policy == policy)]["train_seed"].nunique()
            rows.append({
                "forecast_skill": skill,
                "policy": policy,
                "training_seeds": seeds_used if policy == "learned" else 0,
                "scenarios": n,
                "mean_co2_t": float(wide[policy].mean()),
                "saving_vs_nominal_t": mean_saving,
                "saving_ci95_low_t": mean_saving - half_width,
                "saving_ci95_high_t": mean_saving + half_width,
                "saving_vs_nominal_pct": 100 * mean_saving / float(nominal.mean()),
                "share_of_forecast_visir_gain": (mean_saving / forecast_gain
                                                 if forecast_gain and np.isfinite(forecast_gain)
                                                 else np.nan),
                "scenarios_better_than_nominal": int((saving > 1e-9).sum()),
                "mean_duration_h": float(sub["duration_hours"].mean()),
                "arrival_rate": float(sub["arrived"].mean()),
            })
    return pd.DataFrame(rows)


def learned_vs_forecast_visir(data: pd.DataFrame) -> pd.DataFrame:
    """Paired comparison of each learned training seed with forecast VISIR."""
    rows = []
    for (skill, train_seed), block in data[data.policy == "learned"].groupby(["skill", "train_seed"]):
        ref = data[(data.skill == skill) & (data.policy == "forecast_visir")]
        if ref.empty:
            continue
        merged = block.merge(ref[["seed", "co2_tonnes"]], on="seed", suffixes=("", "_fv"))
        diff = merged["co2_tonnes_fv"] - merged["co2_tonnes"]  # >0 means RL better
        rows.append({"forecast_skill": skill, "train_seed": train_seed,
                     "rl_minus_forecast_visir_t": float(-diff.mean()),
                     "rl_better_scenarios": int((diff > 1e-9).sum()),
                     "scenarios": len(diff)})
    return pd.DataFrame(rows)


def main(folder: str) -> None:
    folder = Path(folder)
    data = load_runs(folder)
    worst = check_nominal_consistency(data)
    table = paired_table(data)
    versus = learned_vs_forecast_visir(data)
    table.to_csv(folder / "final_table.csv", index=False)
    versus.to_csv(folder / "final_learned_vs_forecast_visir.csv", index=False)
    per_scenario = (data.groupby(["skill", "policy", "seed"])["co2_tonnes"].mean()
                    .reset_index())
    per_scenario.to_csv(folder / "final_per_scenario.csv", index=False)
    payload = {
        "nominal_consistency_max_diff_t": worst,
        "table": table.to_dict(orient="records"),
        "learned_vs_forecast_visir": versus.to_dict(orient="records"),
        "per_scenario": per_scenario.to_dict(orient="records"),
    }
    with open(folder / "final_results.json", "w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=1)
    pd.set_option("display.width", 200)
    print(table[["forecast_skill", "policy", "mean_co2_t", "saving_vs_nominal_pct",
                 "saving_ci95_low_t", "saving_ci95_high_t",
                 "share_of_forecast_visir_gain", "arrival_rate"]].round(3).to_string(index=False))
    if not versus.empty:
        print("\nLearned RL minus forecast VISIR (t CO2, negative = RL better):")
        print(versus.round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
