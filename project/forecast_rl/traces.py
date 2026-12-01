"""Export route traces for the website's interactive figure.

For each held-out scenario, plan with VISIR's Dijkstra on the forecast
corrected by a *chosen* trust k (log(realized/nominal) = a + k log(forecast/nominal)),
for a grid of k, then sail the route through that scenario's realized costs.
k = 0 reproduces the original VISIR route, k = 1 the raw forecast. The learned
k and the perfect-foresight route are exported too.

Run from MAIN_Tracce with VISIR_RL_MODE=traces. Writes traces_s{skill}.json.
"""

from __future__ import annotations

import json
from pathlib import Path

from .baselines import visir_nominal_route, visir_scenario_route
from .environment import ForecastRoutingEnv
from .reference_baselines import (CALIBRATION_SCENARIOS, CALIBRATION_SEED_START,
                                  EVALUATION_SEED_START, calibrated_route,
                                  fit_forecast_error_model)
from .uncertainty import ScenarioBook

K_GRID = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
TRACE_SCENARIOS = 20  # scenarios whose full routes are exported (all get CO2 totals)


def sail(env_args, path, seed):
    """Sail a fixed route through one scenario's realized costs, node by node."""
    env = ForecastRoutingEnv(**env_args)
    env.reset(seed)
    hours, co2 = [0.0], [0.0]
    for destination in path[1:]:
        if env.done:
            break
        actions = [a for a in env.actions() if a[1] == destination]
        if not actions:
            raise ValueError(f"route uses an unavailable edge to {destination!r}")
        action = min(actions, key=lambda item: env.forecast_cost(item)[0])
        env.step(action)
        hours.append(round(env.elapsed_hours, 4))
        co2.append(round(env.total_co2_tonnes, 5))
    arrived = env.node == env.target and env.elapsed_hours <= env.arrival_limit_hours
    return {"co2": co2[-1], "hours": hours[-1], "arrived": bool(arrived),
            "t": hours, "c": co2}


def trace_policies(graph, source, target, dt_hours, arrival_limit_hours, seeds,
                   uncertainty, error_model, progress=True):
    env_args = dict(graph=graph, source=source, target=target, dt_hours=dt_hours,
                    arrival_limit_hours=arrival_limit_hours, uncertainty=uncertainty)
    nominal_path, _ = visir_nominal_route(graph, source, target, dt_hours)
    scenarios = []
    seeds = list(seeds)
    for index, seed in enumerate(seeds):
        book = ScenarioBook(graph, seed=seed, **uncertainty)
        keep = index < TRACE_SCENARIOS
        row = {"seed": seed, "k": {}}
        routes = {"nominal": nominal_path,
                  "perfect": visir_scenario_route(graph, book, source, target, dt_hours,
                                                  use_realized_costs=True)[0],
                  "learned_k": calibrated_route(graph, book, error_model, source, target,
                                                dt_hours)[0]}
        for k in K_GRID:
            model = {"intercept": error_model["intercept"], "slope": k}
            routes[f"k{k}"] = calibrated_route(graph, book, model, source, target, dt_hours)[0]
        for name, path in routes.items():
            result = sail(env_args, path, seed)
            entry = {"co2": result["co2"], "hours": result["hours"], "arrived": result["arrived"]}
            if keep:
                entry.update(path=[int(n) for n in path], t=result["t"], c=result["c"])
            if name.startswith("k") and name != "learned_k":
                row["k"][name[1:]] = entry
            else:
                row[name] = entry
        scenarios.append(row)
        if progress and (index + 1) % 10 == 0:
            print(f"[RL-traces] Scenario {index + 1}/{len(seeds)}")
    return scenarios


def run_traces(graph, namelist, output_dir, *, evaluation_scenarios=100,
               forecast_sigma=0.10, realization_sigma=0.12, temporal_correlation=0.75,
               forecast_skill=0.70, corridor_hops=1):
    """Entry point called from MAIN_Tracce when VISIR_RL_MODE=traces."""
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
    uncertainty = {"forecast_sigma": forecast_sigma, "realization_sigma": realization_sigma,
                   "temporal_correlation": temporal_correlation,
                   "forecast_skill": forecast_skill}
    error_model = fit_forecast_error_model(
        graph, uncertainty,
        range(CALIBRATION_SEED_START, CALIBRATION_SEED_START + CALIBRATION_SCENARIOS))
    print(f"[RL-traces] skill={forecast_skill}, learned k={error_model['slope']:.3f}")
    seeds = range(EVALUATION_SEED_START, EVALUATION_SEED_START + evaluation_scenarios)
    scenarios = trace_policies(graph, source, target, dt_hours, arrival_limit, seeds,
                               uncertainty, error_model)
    payload = {"skill": forecast_skill, "source": source, "target": target,
               "k_grid": K_GRID, "learned_k": error_model["slope"],
               "error_model": error_model, "scenarios": scenarios}
    with open(output_dir / f"traces_{skill_tag}.json", "w", encoding="utf-8") as stream:
        json.dump(payload, stream, separators=(",", ":"))
    print(f"[RL-traces] wrote traces_{skill_tag}.json")
    return None
