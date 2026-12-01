"""Reference routes and evaluation helpers for the uncertainty experiment."""

from __future__ import annotations

from _d_Tracce.weighted_tdep import single_source_dijkstra_tdep


def visir_nominal_route(graph, source, target, dt_hours):
    """Reproduce VISIR's nominal dynamic least-CO2 route on the input graph."""
    costs, paths = single_source_dijkstra_tdep(
        dt_hours, graph, source, "CO2t", target=target
    )
    if target not in paths:
        raise ValueError("VISIR found no nominal route between the selected nodes")
    return paths[target], costs[target]


def visir_scenario_route(graph, scenarios, source, target, dt_hours,
                         use_realized_costs=False):
    """Run VISIR's solver with one scenario's forecast or realized edge arrays.

    ``use_realized_costs=True`` is a perfect-foresight hindsight bound. It must
    never be presented as an implementable operator policy.
    """
    scenario_graph = graph.copy()
    for u, v, key in graph.edges(keys=True):
        scenario = scenarios[(u, v, key)]
        data = scenario_graph[u][v][key]
        data["time"] = (scenario.realized_time if use_realized_costs
                        else scenario.forecast_time)
        data["CO2t"] = (scenario.realized_co2 if use_realized_costs
                        else scenario.forecast_co2)
    return visir_nominal_route(scenario_graph, source, target, dt_hours)


def evaluate_fixed_route(env, path, seed):
    """Evaluate a fixed nominal route against one hidden realization."""
    env.reset(seed)
    if not path or path[0] != env.source or path[-1] != env.target:
        raise ValueError("path must run from the environment source to target")
    for destination in path[1:]:
        if env.done:
            break
        actions = [action for action in env.actions() if action[1] == destination]
        if not actions:
            raise ValueError(f"fixed route contains an unavailable edge to {destination!r}")
        # VISIR graphs normally have one directed edge per node pair. If a
        # parallel edge exists, use the one with the lowest current forecast.
        action = min(actions, key=lambda item: env.forecast_cost(item)[0])
        _, _, _, _ = env.step(action)
    return {
        "path": path,
        "co2_tonnes": env.total_co2_tonnes,
        "duration_hours": env.elapsed_hours,
        "arrived": env.node == env.target and env.elapsed_hours <= env.arrival_limit_hours,
        "failed_horizon": env.elapsed_hours > env.arrival_limit_hours,
    }
