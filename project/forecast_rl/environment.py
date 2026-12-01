"""Small episodic routing environment backed by a VISIR MultiDiGraph."""

from __future__ import annotations

from typing import Hashable, Optional

import numpy as np
import networkx as nx

from .uncertainty import EdgeScenario, ScenarioBook


class ForecastRoutingEnv:
    """Move over legal VISIR edges using noisy forecasts and hidden costs.

    The graph should be produced by VISIR's ``make_nx_graph`` and contain
    ``time`` and ``CO2t`` edge arrays. Edge time arrays use the same uniform
    time grid as VISIR. The environment is intentionally a model experiment,
    not a bridge-voyage controller.
    """

    def __init__(self, graph, source: Hashable, target: Hashable, dt_hours: float,
                 arrival_limit_hours: float, reward_scale_tonnes: float = 0.01,
                 failure_penalty: float = 10000.0, uncertainty: Optional[dict] = None,
                 max_steps: Optional[int] = None):
        if dt_hours <= 0 or arrival_limit_hours <= 0:
            raise ValueError("time step and arrival limit must be positive")
        if source not in graph or target not in graph:
            raise ValueError("source and target must be graph nodes")
        if reward_scale_tonnes <= 0:
            raise ValueError("reward_scale_tonnes must be positive")
        self.graph = graph
        self.source = source
        self.target = target
        self.dt_hours = float(dt_hours)
        self.arrival_limit_hours = float(arrival_limit_hours)
        self.reward_scale_tonnes = float(reward_scale_tonnes)
        self.failure_penalty = float(failure_penalty)
        self.potential_scale = 20.0
        self.discount = 0.99
        self.uncertainty = dict(uncertainty or {})
        self.max_steps = int(max_steps or max(100, 4 * graph.number_of_nodes()))
        self.nominal_cost_to_go_cache = graph.graph.setdefault(
            "_forecast_rl_cost_to_go_cache", {}
        )
        reverse_graph = graph.reverse(copy=False)
        self.distance_to_target = nx.single_source_shortest_path_length(
            reverse_graph, target
        )
        edge_cost_means = []
        for _, _, _, attrs in graph.edges(keys=True, data=True):
            values = np.asarray(attrs.get("CO2t", []), dtype=float)
            finite = values[np.isfinite(values) & (values > 0)]
            if finite.size:
                edge_cost_means.append(float(np.mean(finite)))
            if len(edge_cost_means) >= 1000:
                break
        self.mean_edge_co2 = float(np.mean(edge_cost_means)) if edge_cost_means else 0.01
        self.elapsed_hours = 0.0
        self.total_co2_tonnes = 0.0
        self.node = source
        # Keep each simulated voyage loop-free. This is an explicit simplifying
        # assumption for this prototype: a route may not revisit a graph node.
        self.visited_nodes = {source}
        self.done = False
        self.scenarios = {}
        self.steps = 0

    def reset(self, seed: int):
        """Start a fresh voyage with a reproducible uncertainty realization."""
        self.scenarios = ScenarioBook(self.graph, seed=seed, **self.uncertainty)
        self.elapsed_hours = 0.0
        self.total_co2_tonnes = 0.0
        self.node = self.source
        self.visited_nodes = {self.source}
        self.done = self.source == self.target
        self.steps = 0
        return self.state()

    def actions(self):
        """Legal next-edge actions as ``(destination_node, edge_key)`` tuples."""
        if self.done:
            return []
        feasible = []
        for u, v, key in self.graph.out_edges(self.node, keys=True):
            # Do not let exploration enter a dead-end component from which the
            # destination cannot be reached in the navigable graph.
            if v not in self.distance_to_target:
                continue
            # Forbid cycles, which otherwise let tabular exploration spend the
            # time budget wandering around the corridor.
            if v in self.visited_nodes:
                continue
            edge = self.scenarios[(u, v, key)]
            idx = self._time_index(edge)
            if (np.isfinite(edge.realized_time[idx]) and edge.realized_time[idx] > 0
                    and np.isfinite(edge.forecast_time[idx]) and edge.forecast_time[idx] > 0
                    and np.isfinite(edge.realized_co2[idx]) and edge.realized_co2[idx] >= 0
                    and np.isfinite(edge.forecast_co2[idx]) and edge.forecast_co2[idx] >= 0):
                feasible.append((u, v, key))
        return feasible

    def _time_index(self, edge: EdgeScenario) -> int:
        return min(len(edge.realized_time) - 1,
                   max(0, int(self.elapsed_hours // self.dt_hours)))

    def state(self):
        """Return node, time bin, and a coarse local forecast-cost regime."""
        if self.done:
            return (self.node, int(self.elapsed_hours // self.dt_hours), 0)
        actions = self.actions()
        if not actions:
            return (self.node, int(self.elapsed_hours // self.dt_hours), 0)
        forecast_now = []
        nominal_now = []
        for u, v, key in actions:
            edge = self.scenarios[(u, v, key)]
            idx = self._time_index(edge)
            forecast_now.append(edge.forecast_co2[idx])
            base = np.asarray(self.graph[u][v][key].get("CO2t", [0]), dtype=float)
            nominal_now.append(base[min(idx, len(base) - 1)])
        forecast_mean = float(np.mean(forecast_now))
        nominal_mean = float(np.mean(nominal_now))
        ratio = forecast_mean / nominal_mean if nominal_mean > 1e-12 else 1.0
        # Three discrete forecast regimes keep the Q table interpretable.
        regime = 0 if ratio < 0.95 else (2 if ratio > 1.05 else 1)
        return (self.node, int(self.elapsed_hours // self.dt_hours), regime)

    def forecast_cost(self, action):
        """Return forecast CO2 and time for an outgoing action at current time."""
        u, v, key = action
        edge = self.scenarios[(u, v, key)]
        idx = self._time_index(edge)
        return float(edge.forecast_co2[idx]), float(edge.forecast_time[idx])

    def nominal_cost(self, action):
        """Return the unperturbed VISIR CO2/time estimates for an edge."""
        u, v, key = action
        attrs = self.graph[u][v][key]
        idx = min(int(self.elapsed_hours // self.dt_hours), len(attrs["time"]) - 1)
        return float(attrs.get("CO2t", [0])[idx]), float(attrs["time"][idx])

    def nominal_cost_to_go(self, node, time_index: int) -> float:
        """Estimate remaining nominal CO2 with a static time-slice Dijkstra.

        This is a heuristic for Q-learning initialization. It uses the current
        time slice on every remaining edge, so it is not a replacement for
        VISIR's full time-dependent route solver.
        """
        idx = max(0, int(time_index))
        cache_key = (self.target, idx)
        if cache_key not in self.nominal_cost_to_go_cache:
            reverse = nx.DiGraph()
            reverse.add_nodes_from(self.graph.nodes)
            for u, v, key, attrs in self.graph.edges(keys=True, data=True):
                values = np.asarray(attrs.get("CO2t", []), dtype=float)
                if values.size == 0:
                    continue
                cost = float(values[min(idx, len(values) - 1)])
                if not np.isfinite(cost) or cost < 0:
                    continue
                old = reverse.get_edge_data(v, u, {}).get("weight", np.inf)
                if cost < old:
                    reverse.add_edge(v, u, weight=cost)
            self.nominal_cost_to_go_cache[cache_key] = nx.single_source_dijkstra_path_length(
                reverse, self.target, weight="weight"
            )
        return float(self.nominal_cost_to_go_cache[cache_key].get(node, np.inf))

    def step(self, action):
        """Traverse one edge and return ``(state, reward, done, info)``."""
        if self.done:
            raise RuntimeError("episode is finished; call reset(seed) first")
        if action not in self.actions():
            raise ValueError(f"illegal route action: {action!r}")
        u, v, key = action
        edge = self.scenarios[(u, v, key)]
        idx = self._time_index(edge)
        edge_hours = float(edge.realized_time[idx])
        edge_co2 = float(edge.realized_co2[idx])
        self.elapsed_hours += edge_hours
        self.total_co2_tonnes += edge_co2
        self.node = v
        self.visited_nodes.add(v)
        self.steps += 1

        failed = (self.elapsed_hours > self.arrival_limit_hours
                  or self.steps >= self.max_steps and self.node != self.target)
        reached = self.node == self.target
        self.done = failed or reached
        reward = -edge_co2 / self.reward_scale_tonnes
        if failed:
            reward -= self.failure_penalty
        else:
            before = self.distance_to_target.get(u, self.graph.number_of_nodes())
            if reached:
                shaping = self.potential_scale * before
            else:
                after = self.distance_to_target.get(v, self.graph.number_of_nodes())
                shaping = self.potential_scale * (
                    before - self.discount * after
                )
            reward += shaping
        info = {"edge_co2_tonnes": edge_co2, "edge_hours": edge_hours,
                "total_co2_tonnes": self.total_co2_tonnes,
                "elapsed_hours": self.elapsed_hours,
                "arrived": reached and not failed, "failed_horizon": failed}
        return self.state(), reward, self.done, info
