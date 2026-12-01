"""Checks for the reference policies used to interpret the RL result."""

import networkx as nx
import numpy as np
import pandas as pd

from project.forecast_rl.environment import ForecastRoutingEnv
from project.forecast_rl.q_learning import TabularQLearner
from project.forecast_rl.reference_baselines import evaluate_reference_policies
from project.forecast_rl.uncertainty import ScenarioBook

NT = 30  # time steps per edge array


def grid_graph(n=5, seed=0):
    """Small directed grid with time-invariant costs (so Dijkstra is exact)."""
    rng = np.random.default_rng(seed)
    graph = nx.MultiDiGraph()
    for i in range(n):
        for j in range(n):
            for di, dj in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                a, b = i + di, j + dj
                if 0 <= a < n and 0 <= b < n:
                    co2 = float(rng.uniform(0.5, 1.5))
                    graph.add_edge(i * n + j, a * n + b,
                                   time=np.full(NT, 1.0), CO2t=np.full(NT, co2))
    return graph


def run(uncertainty, seeds=range(5)):
    graph = grid_graph()
    rows = evaluate_reference_policies(graph, 0, 24, dt_hours=1.0,
                                       arrival_limit_hours=25.0, seeds=seeds,
                                       uncertainty=uncertainty, progress=False)
    return pd.DataFrame(rows)


def test_without_noise_forecast_and_hindsight_routes_equal_nominal():
    frame = run({"forecast_sigma": 0.0, "realization_sigma": 0.0})
    co2 = frame.pivot(index="seed", columns="policy", values="co2_tonnes")
    np.testing.assert_allclose(co2["forecast_visir"], co2["nominal_visir"])
    np.testing.assert_allclose(co2["perfect_foresight"], co2["nominal_visir"])
    assert frame["arrived"].all()


def test_perfect_foresight_is_a_lower_bound_with_static_costs():
    frame = run({"forecast_sigma": 0.10, "realization_sigma": 0.12,
                 "forecast_skill": 0.7}, seeds=range(10))
    co2 = frame.pivot(index="seed", columns="policy", values="co2_tonnes")
    for policy in ("nominal_visir", "forecast_visir", "untrained_rl"):
        assert (co2["perfect_foresight"] <= co2[policy] + 1e-9).all(), policy


def test_forecast_route_helps_on_average_when_forecast_is_skilful():
    frame = run({"forecast_sigma": 0.10, "realization_sigma": 0.12,
                 "forecast_skill": 1.0}, seeds=range(30))
    mean = frame.groupby("policy")["co2_tonnes"].mean()
    assert mean["forecast_visir"] < mean["nominal_visir"]


def test_untrained_rl_matches_a_fresh_learner_run_on_the_same_scenario():
    uncertainty = {"forecast_sigma": 0.10, "realization_sigma": 0.12}
    frame = run(uncertainty, seeds=[7])
    graph = grid_graph()
    env = ForecastRoutingEnv(graph, 0, 24, dt_hours=1.0, arrival_limit_hours=25.0,
                             uncertainty=uncertainty)
    direct = TabularQLearner(seed=123).run_greedy(env, seed=7)
    row = frame[frame.policy == "untrained_rl"].iloc[0]
    assert np.isclose(row.co2_tonnes, direct["co2_tonnes"])


def test_scenario_book_is_identical_across_instances():
    graph = grid_graph()
    edge = next(iter(graph.edges(keys=True)))
    a = ScenarioBook(graph, seed=3026, forecast_skill=0.7)[edge]
    b = ScenarioBook(graph, seed=3026, forecast_skill=0.7)[edge]
    np.testing.assert_array_equal(a.realized_co2, b.realized_co2)
    np.testing.assert_array_equal(a.forecast_co2, b.forecast_co2)


def test_error_model_recovers_how_much_to_trust_the_forecast():
    from project.forecast_rl.reference_baselines import fit_forecast_error_model
    graph = grid_graph()
    base = {"forecast_sigma": 0.10, "realization_sigma": 0.12}
    useless = fit_forecast_error_model(graph, {**base, "forecast_skill": 0.0}, range(5))
    perfect = fit_forecast_error_model(graph, {**base, "forecast_skill": 1.0}, range(5))
    assert abs(useless["slope"]) < 0.05          # ignore an uninformative forecast
    assert abs(perfect["slope"] - 1.2) < 0.05    # sigma_r / sigma_f = 0.12 / 0.10


def test_calibrated_route_does_not_chase_an_uninformative_forecast():
    frame = run({"forecast_sigma": 0.10, "realization_sigma": 0.12,
                 "forecast_skill": 0.0}, seeds=range(30))
    mean = frame.groupby("policy")["co2_tonnes"].mean()
    assert mean["calibrated_visir"] <= mean["forecast_visir"]


def test_trace_with_zero_trust_reproduces_the_original_route():
    from project.forecast_rl.reference_baselines import fit_forecast_error_model
    from project.forecast_rl.traces import trace_policies
    graph = grid_graph()
    uncertainty = {"forecast_sigma": 0.10, "realization_sigma": 0.12, "forecast_skill": 0.7}
    model = fit_forecast_error_model(graph, uncertainty, range(3))
    rows = trace_policies(graph, 0, 24, 1.0, 25.0, [5, 6], uncertainty, model, progress=False)
    for row in rows:
        assert row["k"]["0.0"]["path"] == row["nominal"]["path"]
        assert abs(row["k"]["0.0"]["co2"] - row["nominal"]["co2"]) < 1e-9
        assert row["perfect"]["co2"] <= min(e["co2"] for e in row["k"].values()) + 1e-9
