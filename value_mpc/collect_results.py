"""Copy the small result files that the README, the website and the poster refer to from runs/
(not versioned) into results/ (versioned): tables, figures and the two trust networks.

    python value_mpc/collect_results.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, RUNS

import shutil

TABLES = ["regression_first_trial.csv", "controllers_summary.csv", "test_table.csv", "test_differences.csv",
          "out_of_sample.csv", "where_it_helps.csv", "forecast_skill.csv", "learning_full.csv", "learning_rollout.csv",
          "learning_no_history.csv", "forecast_validation.csv", "forecast_selected.json", "forecast_test_table.csv",
          "forecast_test_differences.csv", "models/trust_hindsight_held_out.csv", "models/trust_outcome_held_out.csv"]
FIGURES = ["controllers_year.png", "test_weeks.png", "weight_of_the_correction.png", "forecast_by_quality.png",
           "forecast_all.png", "learned_trust.png", "control_loop.png", "example_voyage.png"]
MODELS = ["trust_hindsight.pt", "trust_outcome.pt"]


def main():
    copied = 0
    for folder, source, names in (("tables", RUNS, TABLES), ("figures", RUNS / "figures", FIGURES), ("models", RUNS / "models", MODELS)):
        (HERE / "results" / folder).mkdir(parents=True, exist_ok=True)
        for name in names:
            if (source / name).exists():
                shutil.copy2(source / name, HERE / "results" / folder / os.path.basename(name))
                copied += 1
            else:
                print(f"missing: {source / name}")
    size = sum(file.stat().st_size for file in (HERE / "results").rglob("*") if file.is_file())
    print(f"{copied} files copied to {HERE / 'results'} ({size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
