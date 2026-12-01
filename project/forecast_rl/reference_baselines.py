"""Reference policies that put the RL result in context.

These runs need no training, so they are cheap to repeat. They use exactly the
same corridor graph, uncertainty settings and held-out scenario seeds as
``run.run_experiment``, so their rows pair one-to-one with the ``learned`` rows
already saved in ``held_<skill>_<seed>.csv``.

Policies
--------
nominal_visir      VISIR least-CO2 route planned once on the unperturbed costs
                   (the original VISIR route; same as in run_experiment).
forecast_visir     VISIR's own time-dependent Dijkstra, re-run on each
                   scenario's *forecast* costs. It sees exactly the information
                   the RL agent sees, so it is the fair "same observations"
                   comparator.
perfect_foresight  VISIR's Dijkstra on the *realized* costs. Not implementable:
                   it is a hindsight lower bound on achievable CO2.
calibrated_visir   VISIR's Dijkstra on forecast costs corrected by a learned
                   forecast-error model (a regression of realized on forecast
                   log-costs, fitted on separate past scenarios). This is the
                   "learn a weather-error model, then plan" approach.
untrained_rl       The RL agent's greedy policy with an empty Q table (zero
                   training episodes). It isolates what training adds on top of
                   the cost-to-go initialisation and the forecast correction.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import evaluate_fixed_route, visir_nominal_route, visir_scenario_route
from .environment import ForecastRoutingEnv
from .q_learning import TabularQLearner
from .uncertainty import ScenarioBook

EVALUATION_SEED_START = 3026  # must match run.run_experiment
CALIBRATION_SEED_START = 500000  # disjoint from training (seed+100000) and evaluation
CALIBRATION_SCENARIOS = 10


def fit_forecast_error_model(graph, uncertainty, seeds):
    """Learn how realized edge costs relate to forecast edge costs.

    Fits, by least squares over every edge and time step of past (training)
    scenarios, the regression

        log(realized / nominal) = a + k * log(forecast / nominal)

    k says how far the forecast should be trusted: k = 0 means ignore it,
    k = 1 means take it at face value. The learner only sees forecast and
    realized costs from past scenarios, never the generator's parameters.
    """
    xs, ys = [], []
    edges = list(graph.edges(keys=True))
    for seed in seeds:
        book = ScenarioBook(graph, seed=seed, **uncertainty)
        for edge in edges:
            u, v, key = edge
            base = np.asarray(graph[u][v][key]["CO2t"], dtype=float)
            scenario = book[edge]
            ok = np.isfinite(base) & (base > 0)
            if not ok.any():
                continue
            xs.append(np.log(scenario.forecast_co2[ok] / base[ok]))
            ys.append(np.log(scenario.realized_co2[ok] / base[ok]))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    x_mean, y_mean = x.mean(), y.mean()
    var_x = float(np.mean((x - x_mean) ** 2))
    slope = float(np.mean((x - x_mean) * (y - y_mean)) / var_x) if var_x > 0 else 0.0
    intercept = float(y_mean - slope * x_mean)
    residual = y - (intercept + slope * x)
    r2 = float(1 - residual.var() / y.var()) if y.var() > 0 else 0.0
    return {"intercept": intercept, "slope": slope, "r2": r2, "n": int(x.size)}


def calibrated_route(graph, book, model, source, target, dt_hours):
    """VISIR's Dijkstra on forecast costs corrected by the learned error model."""
    scenario_graph = graph.copy()
    for u, v, key in graph.edges(keys=True):
        data = scenario_graph[u][v][key]
        scenario = book[(u, v, key)]
        base_co2 = np.asarray(graph[u][v][key]["CO2t"], dtype=float)
        base_time = np.asarray(graph[u][v][key]["time"], dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = np.where(base_co2 > 0, np.log(scenario.forecast_co2 / base_co2), 0.0)
        multiplier = np.exp(model["intercept"] + model["slope"] * log_ratio)
        data["CO2t"] = base_co2 * multiplier
        data["time"] = base_time * multiplier
    return visir_nominal_route(scenario_graph, source, target, dt_hours)


def evaluate_reference_policies(graph, source, target, dt_hours, arrival_limit_hours,
                                seeds, uncertainty, max_steps=None, progress=True,
                                error_model=None):
    """Return one row per (seed, policy) for the reference policies."""
    nominal_path, _ = visir_nominal_route(graph, source, target, dt_hours)
    if error_model is None:
        error_model = fit_forecast_error_model(
            graph, uncertainty,
            range(CALIBRATION_SEED_START, CALIBRATION_SEED_START + CALIBRATION_SCENARIOS))
    if progress:
        print(f"[RL-baselines] Learned forecast-error model: "
              f"log(realized/nominal) = {error_model['intercept']:.4f} + "
              f"{error_model['slope']:.3f} * log(forecast/nominal)  (R2={error_model['r2']:.3f})")
    env_args = dict(graph=graph, source=source, target=target, dt_hours=dt_hours,
                    arrival_limit_hours=arrival_limit_hours,
                    uncertainty=uncertainty, max_steps=max_steps)
    rows = []
    seeds = list(seeds)
    progress_every = max(1, len(seeds) // 10)
    for index, seed in enumerate(seeds):
        # The same seed rebuilds the identical forecast/realization book that
        # the evaluation environments use (ScenarioBook is deterministic).
        book = ScenarioBook(graph, seed=seed, **uncertainty)
        forecast_path, _ = visir_scenario_route(graph, book, source, target, dt_hours,
                                                use_realized_costs=False)
        hindsight_path, _ = visir_scenario_route(graph, book, source, target, dt_hours,
                                                 use_realized_costs=True)
        calibrated_path, _ = calibrated_route(graph, book, error_model, source, target,
                                              dt_hours)
        results = {
            "nominal_visir": evaluate_fixed_route(ForecastRoutingEnv(**env_args),
                                                  nominal_path, seed),
            "forecast_visir": evaluate_fixed_route(ForecastRoutingEnv(**env_args),
                                                   forecast_path, seed),
            "perfect_foresight": evaluate_fixed_route(ForecastRoutingEnv(**env_args),
                                                      hindsight_path, seed),
            "calibrated_visir": evaluate_fixed_route(ForecastRoutingEnv(**env_args),
                                                     calibrated_path, seed),
            "untrained_rl": TabularQLearner(seed=0).run_greedy(
                ForecastRoutingEnv(**env_args), seed=seed),
        }
        for name, result in results.items():
            rows.append({"seed": seed, "policy": name,
                         "co2_tonnes": result["co2_tonnes"],
                         "duration_hours": result["duration_hours"],
                         "arrived": result["arrived"]})
        if progress and ((index + 1) % progress_every == 0 or index + 1 == len(seeds)):
            print(f"[RL-baselines] Scenario {index + 1}/{len(seeds)}")
    return rows


def run_reference_baselines(graph, namelist, output_dir, *, evaluation_scenarios=100,
                            forecast_sigma=0.10, realization_sigma=0.12,
                            temporal_correlation=0.75, forecast_skill=0.70,
                            corridor_hops=1):
    """Entry point called from MAIN_Tracce when VISIR_RL_MODE=baselines."""
    from Utilita.utils import get_node_ID
    from .run import route_corridor

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    skill_tag = f"s{int(round(forecast_skill * 100)):03d}"
    source = int(get_node_ID(namelist.graph, namelist.start_coords))
    target = int(get_node_ID(namelist.graph, namelist.arrival_coords))
    dt_hours = float(namelist.timeGrid.Dtau) / 60.0
    arrival_limit = float(namelist.timeGrid.Ntau) * float(namelist.timeGrid.Dtau) / 60.0
    graph, _ = route_corridor(graph, source, target, dt_hours, hops=corridor_hops)
    # run.evaluate() builds its evaluation environments without max_steps, so
    # the default step cap is used here too; nominal_visir rows then reproduce
    # the saved held_*.csv values exactly (a built-in consistency check).
    uncertainty = {"forecast_sigma": forecast_sigma, "realization_sigma": realization_sigma,
                   "temporal_correlation": temporal_correlation,
                   "forecast_skill": forecast_skill}
    print(f"[RL-baselines] Corridor: {graph.number_of_nodes()} nodes, "
          f"{graph.number_of_edges()} edges; skill={forecast_skill}")
    seeds = range(EVALUATION_SEED_START, EVALUATION_SEED_START + evaluation_scenarios)
    error_model = fit_forecast_error_model(
        graph, uncertainty,
        range(CALIBRATION_SEED_START, CALIBRATION_SEED_START + CALIBRATION_SCENARIOS))
    rows = evaluate_reference_policies(graph, source, target, dt_hours, arrival_limit,
                                       seeds, uncertainty, error_model=error_model)
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / f"base_{skill_tag}.csv", index=False)
    summary = frame.groupby("policy").agg(
        mean_co2_tonnes=("co2_tonnes", "mean"),
        std_co2_tonnes=("co2_tonnes", "std"),
        mean_duration_hours=("duration_hours", "mean"),
        arrival_rate=("arrived", "mean"),
    ).reset_index()
    summary.to_csv(output_dir / f"bsum_{skill_tag}.csv", index=False)
    with open(output_dir / f"binfo_{skill_tag}.json", "w", encoding="utf-8") as stream:
        json.dump({"source": source, "target": target, "dt_hours": dt_hours,
                   "arrival_limit_hours": arrival_limit,
                   "evaluation_seed_start": EVALUATION_SEED_START,
                   "evaluation_scenarios": evaluation_scenarios,
                   "corridor_hops": corridor_hops,
                   "uncertainty": uncertainty,
                   "forecast_error_model": error_model,
                   "calibration_seed_start": CALIBRATION_SEED_START,
                   "calibration_scenarios": CALIBRATION_SCENARIOS}, stream, indent=2)
    return summary
