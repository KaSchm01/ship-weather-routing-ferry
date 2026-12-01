"""Tabular Q-learning for the compact VISIR forecast-routing environment."""

from __future__ import annotations

from collections import defaultdict
import math
import random
from typing import Dict, Tuple


class TabularQLearner:
    """Learn action values over (node, elapsed-time-bin, forecast-regime).

    This is intentionally plain Q-learning: each update has a direct
    interpretation as immediate emissions cost plus estimated future cost.
    It is suitable only for a pruned, modest graph; a large global graph would
    need function approximation or a learned value model.
    """

    def __init__(self, alpha: float = 0.15, gamma: float = 0.99,
                 epsilon: float = 1.0, epsilon_min: float = 0.03,
                 epsilon_decay: float = 0.999, seed: int = 0):
        if not 0 < alpha <= 1 or not 0 <= gamma <= 1:
            raise ValueError("alpha must be in (0, 1] and gamma in [0, 1]")
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = random.Random(seed)
        self.q: Dict[Tuple[tuple, tuple], float] = defaultdict(float)

    def choose_action(self, env, state, explore: bool = False):
        actions = env.actions()
        if not actions:
            return None
        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(actions)
        # Q approximates expected return under training scenarios. Correct its
        # immediate edge-cost component by the current forecast's deviation
        # from the nominal VISIR estimate, so a new forecast can change action.
        values = []
        for action in actions:
            forecast_co2, _ = env.forecast_cost(action)
            nominal_co2, _ = env.nominal_cost(action)
            adjusted_q = self._q_value(env, state, action) - (
                forecast_co2 - nominal_co2
            ) / env.reward_scale_tonnes
            values.append((adjusted_q, forecast_co2, action))
        best_q = max(row[0] for row in values)
        candidates = [row for row in values if row[0] == best_q]
        return min(candidates, key=lambda row: (row[1], repr(row[2])))[2]

    def _q_value(self, env, state, action):
        """Use a nominal CO2 cost-to-go prior for unseen actions.

        Zero is unrealistically optimistic for untried actions. The cached
        static time-slice shortest-cost estimate gives Q-learning a useful
        starting value while forecast deviations can still change its choice.
        """
        key = (state, action)
        if key in self.q:
            return self.q[key]
        edge_co2, _ = env.nominal_cost(action)
        time_index = int(env.elapsed_hours // env.dt_hours)
        remaining_co2 = env.nominal_cost_to_go(action[1], time_index)
        if not math.isfinite(remaining_co2):
            remaining_hops = env.distance_to_target.get(
                action[1], env.graph.number_of_nodes()
            )
            remaining_co2 = max(0, remaining_hops) * env.mean_edge_co2
        estimated_co2 = edge_co2 + remaining_co2
        remaining_potential = env.potential_scale * env.distance_to_target.get(
            state[0], 0
        )
        return (-estimated_co2 / env.reward_scale_tonnes
                + remaining_potential)

    def train(self, env, episodes: int, seed: int = 0, progress: bool = True):
        """Train complete voyage episodes; return per-episode summaries."""
        history = []
        progress_every = max(1, episodes // 20)
        for episode in range(episodes):
            state = env.reset(seed + episode)
            total_reward = 0.0
            while not env.done:
                action = self.choose_action(env, state, explore=True)
                if action is None:
                    total_reward -= env.failure_penalty
                    env.done = True
                    break
                key = (state, action)
                old_value = self.q.get(key)
                if old_value is None:
                    old_value = self._q_value(env, state, action)
                next_state, reward, done, info = env.step(action)
                if done:
                    target = reward
                else:
                    next_actions = env.actions()
                    next_value = max(
                        (self._q_value(env, next_state, candidate)
                         for candidate in next_actions),
                        default=0.0,
                    )
                    target = reward + self.gamma * next_value
                self.q[key] = old_value + self.alpha * (target - old_value)
                total_reward += reward
                state = next_state
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            history.append({
                "episode": episode,
                "reward": total_reward,
                "co2_tonnes": env.total_co2_tonnes,
                "duration_hours": env.elapsed_hours,
                "arrived": env.node == env.target and env.elapsed_hours <= env.arrival_limit_hours,
            })
            if progress and ((episode + 1) % progress_every == 0 or episode + 1 == episodes):
                recent = history[-progress_every:]
                mean_co2 = sum(row["co2_tonnes"] for row in recent) / len(recent)
                arrival_rate = sum(row["arrived"] for row in recent) / len(recent)
                print(
                    f"[RL] Episode {episode + 1}/{episodes}: "
                    f"recent mean CO2={mean_co2:.3f} t, "
                    f"arrival rate={arrival_rate:.1%}, epsilon={self.epsilon:.3f}"
                )
        return history

    def run_greedy(self, env, seed: int = 0):
        """Run the learned policy without exploration and return its voyage."""
        state = env.reset(seed)
        path = [env.node]
        while not env.done:
            action = self.choose_action(env, state, explore=False)
            if action is None:
                env.done = True
                break
            state, _, _, _ = env.step(action)
            path.append(env.node)
        return {
            "path": path,
            "co2_tonnes": env.total_co2_tonnes,
            "duration_hours": env.elapsed_hours,
            "arrived": env.node == env.target and env.elapsed_hours <= env.arrival_limit_hours,
        }
