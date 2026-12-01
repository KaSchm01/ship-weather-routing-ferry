"""Run the uncertainty-aware controller from a live VISIR routing graph."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import networkx as nx

from Utilita.utils import get_node_ID
from .environment import ForecastRoutingEnv
from .evaluate import evaluate
from .q_learning import TabularQLearner
from .baselines import visir_nominal_route


def route_corridor(graph, source, target, dt_hours, hops=2):
    """Keep the nominal VISIR path and nearby alternatives for tractable RL."""
    nominal_path, _ = visir_nominal_route(graph, source, target, dt_hours)
    undirected = graph.to_undirected()
    corridor_nodes = set(nominal_path)
    for node in nominal_path:
        corridor_nodes.update(
            nx.single_source_shortest_path_length(
                undirected, node, cutoff=hops
            ).keys()
        )
    corridor = graph.subgraph(corridor_nodes).copy()
    if source not in corridor or target not in corridor:
        raise ValueError("route corridor unexpectedly excluded an endpoint")
    return corridor, nominal_path


def run_experiment(graph, namelist, output_dir, *, episodes=1000,
                   evaluation_scenarios=100, seed=2026,
                   forecast_sigma=0.10, realization_sigma=0.12,
                   temporal_correlation=0.75, forecast_skill=0.70,
                   corridor_hops=1):
    """Train and evaluate using edge costs from the current VISIR job."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    skill_tag = f"s{int(round(forecast_skill * 100)):03d}"
    run_tag = f"{skill_tag}_{seed}"
    source = int(get_node_ID(namelist.graph, namelist.start_coords))
    target = int(get_node_ID(namelist.graph, namelist.arrival_coords))
    dt_hours = float(namelist.timeGrid.Dtau) / 60.0
    arrival_limit = (float(namelist.timeGrid.Ntau)
                     * float(namelist.timeGrid.Dtau) / 60.0)
    full_graph_nodes = graph.number_of_nodes()
    full_graph_edges = graph.number_of_edges()
    graph, nominal_path = route_corridor(
        graph, source, target, dt_hours, hops=corridor_hops
    )
    max_episode_steps = max(100, min(250, 5 * len(nominal_path)))
    print(
        f"[RL] Training on route corridor: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} directed edges "
        f"(full graph: {full_graph_nodes} nodes, {full_graph_edges} edges)."
    )
    uncertainty = {
        "forecast_sigma": forecast_sigma,
        "realization_sigma": realization_sigma,
        "temporal_correlation": temporal_correlation,
        "forecast_skill": forecast_skill,
    }
    env_args = dict(graph=graph, source=source, target=target,
                    dt_hours=dt_hours, arrival_limit_hours=arrival_limit,
                    uncertainty=uncertainty, max_steps=max_episode_steps)

    training_env = ForecastRoutingEnv(**env_args)
    agent = TabularQLearner(seed=seed)
    # Keep training scenario seeds disjoint from the fixed held-out set, even
    # when the episode count changes between experiments.
    training_scenario_seed = seed + 100000
    training = agent.train(training_env, episodes=episodes,
                           seed=training_scenario_seed)
    pd.DataFrame(training).to_csv(output_dir / "training.csv", index=False)

    # Reuse one held-out set across agent-training seeds for paired comparisons.
    evaluation_seed_start = 3026
    evaluation_seeds = range(evaluation_seed_start,
                             evaluation_seed_start + evaluation_scenarios)
    rows = evaluate(graph, agent, source, target, dt_hours, arrival_limit,
                    evaluation_seeds, uncertainty=uncertainty)
    frame = pd.DataFrame(rows)
    frame = frame.drop(columns=["path"])
    frame.to_csv(output_dir / "held_out_results.csv", index=False)
    summary = frame.groupby("policy").agg(
        mean_co2_tonnes=("co2_tonnes", "mean"),
        std_co2_tonnes=("co2_tonnes", "std"),
        mean_duration_hours=("duration_hours", "mean"),
        arrival_rate=("arrived", "mean"),
    ).reset_index()
    summary.to_csv(output_dir / "summary.csv", index=False)
    # Keep a permanent per-training-seed snapshot while leaving the root files
    # convenient for the most recent run.
    pd.DataFrame(training).to_csv(output_dir / f"train_{run_tag}.csv", index=False)
    frame.to_csv(output_dir / f"held_{run_tag}.csv", index=False)
    summary.to_csv(output_dir / f"sum_{run_tag}.csv", index=False)
    run_info = {
        "source": source, "target": target, "dt_hours": dt_hours,
        "arrival_limit_hours": arrival_limit, "episodes": episodes,
        "evaluation_scenarios": evaluation_scenarios,
        "training_scenario_seed_start": training_scenario_seed,
        "evaluation_seed_start": evaluation_seed_start,
        "corridor_hops": corridor_hops,
        "nominal_path_nodes": len(nominal_path),
        "max_episode_steps": max_episode_steps,
        "failure_penalty": 10000.0,
        "no_node_revisits": True,
        "epsilon_decay": 0.999,
        "q_initialization": "nominal CO2 cost-to-go from a static current-time-slice Dijkstra heuristic",
        "full_graph_nodes": full_graph_nodes,
        "full_graph_edges": full_graph_edges,
        "training_graph_nodes": graph.number_of_nodes(),
        "training_graph_edges": graph.number_of_edges(),
        "seed": seed, "uncertainty": uncertainty,
        "uncertainty_interpretation": "synthetic cost-space proxy; not calibrated weather error",
    }
    for filename in ("run_info.json", f"info_{run_tag}.json"):
        with open(output_dir / filename, "w", encoding="utf-8") as stream:
            json.dump(run_info, stream, indent=2)
    return summary
