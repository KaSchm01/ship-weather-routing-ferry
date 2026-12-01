"""Fast unit checks for the project wrapper; not VISIR integration tests."""

import networkx as nx
import numpy as np

from project.forecast_rl.environment import ForecastRoutingEnv
from project.forecast_rl.q_learning import TabularQLearner
from project.forecast_rl.uncertainty import ScenarioBook


def small_graph():
    graph = nx.MultiDiGraph()
    graph.add_edge(0, 1, time=np.array([1.0, 1.0]), CO2t=np.array([0.3, 0.3]))
    graph.add_edge(1, 3, time=np.array([1.0, 1.0]), CO2t=np.array([0.3, 0.3]))
    graph.add_edge(0, 2, time=np.array([1.0, 1.0]), CO2t=np.array([0.2, 0.2]))
    graph.add_edge(2, 3, time=np.array([1.0, 1.0]), CO2t=np.array([0.5, 0.5]))
    return graph


def test_scenarios_are_seeded_positive_and_reproducible():
    graph = small_graph()
    first = ScenarioBook(graph, seed=17)
    second = ScenarioBook(graph, seed=17)
    edge = (0, 1, 0)
    np.testing.assert_allclose(first[edge].forecast_co2, second[edge].forecast_co2)
    assert np.all(first[edge].realized_time > 0)
    assert np.all(first[edge].realized_co2 >= 0)


def test_environment_only_allows_graph_edges_and_reaches_goal():
    env = ForecastRoutingEnv(
        small_graph(), 0, 3, dt_hours=1.0, arrival_limit_hours=5.0,
        uncertainty={"forecast_sigma": 0.0, "realization_sigma": 0.0},
    )
    env.reset(seed=2)
    assert set(env.actions()) == {(0, 1, 0), (0, 2, 0)}
    env.step((0, 2, 0))
    _, _, done, info = env.step((2, 3, 0))
    assert done
    assert info["arrived"]
    assert info["total_co2_tonnes"] == 0.7


def test_q_learner_can_run_a_greedy_episode_after_training():
    env = ForecastRoutingEnv(
        small_graph(), 0, 3, dt_hours=1.0, arrival_limit_hours=5.0,
        uncertainty={"forecast_sigma": 0.0, "realization_sigma": 0.0},
    )
    agent = TabularQLearner(seed=3)
    agent.train(env, episodes=20, seed=100)
    result = agent.run_greedy(env, seed=300)
    assert result["arrived"]
    assert result["path"][0] == 0
    assert result["path"][-1] == 3
