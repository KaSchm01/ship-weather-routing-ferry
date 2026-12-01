"""Held-out scenario evaluation for learned and VISIR reference routes."""

from __future__ import annotations

from .baselines import evaluate_fixed_route, visir_nominal_route
from .environment import ForecastRoutingEnv


def evaluate(graph, policy, source, target, dt_hours, arrival_limit_hours,
             seeds, uncertainty=None, reward_scale_tonnes=0.01, progress=True):
    """Compare the unshielded learned policy with VISIR on shared scenarios."""
    nominal_path, _ = visir_nominal_route(graph, source, target, dt_hours)
    rows = []
    seeds = list(seeds)
    progress_every = max(1, len(seeds) // 10)
    for index, seed in enumerate(seeds):
        env_args = dict(graph=graph, source=source, target=target,
                        dt_hours=dt_hours, arrival_limit_hours=arrival_limit_hours,
                        uncertainty=uncertainty,
                        reward_scale_tonnes=reward_scale_tonnes)

        learned_env = ForecastRoutingEnv(**env_args)
        learned = policy.run_greedy(learned_env, seed=seed)

        baseline_env = ForecastRoutingEnv(**env_args)
        nominal = evaluate_fixed_route(baseline_env, nominal_path, seed)

        for name, result in (("learned", learned), ("nominal_visir", nominal)):
            rows.append({"seed": seed, "policy": name,
                         "co2_tonnes": result["co2_tonnes"],
                         "duration_hours": result["duration_hours"],
                         "arrived": result["arrived"],
                         "path": result["path"]})
        if progress and ((index + 1) % progress_every == 0 or index + 1 == len(seeds)):
            print(f"[RL] Evaluation scenario {index + 1}/{len(seeds)}")
    return rows
