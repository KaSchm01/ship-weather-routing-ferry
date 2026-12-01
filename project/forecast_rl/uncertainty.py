"""Scenario generator for forecast uncertainty in VISIR edge costs.

The model is deliberately at the cost layer: it perturbs the time-indexed
travel-time and CO2 estimates produced by VISIR. It preserves positivity and
correlates forecast errors across adjacent time steps. It is a proxy until
forecast errors can be calibrated from meteorological hindcasts.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Hashable, Mapping, Tuple

import numpy as np


EdgeId = Tuple[Hashable, Hashable, Hashable]


@dataclass(frozen=True)
class EdgeScenario:
    """Forecast and hidden realized costs for one directed graph edge."""

    forecast_time: np.ndarray
    realized_time: np.ndarray
    forecast_co2: np.ndarray
    realized_co2: np.ndarray


class ScenarioBook:
    """Lazily create edge scenarios so repeated RL episodes stay inexpensive."""

    def __init__(self, graph, *, seed: int, forecast_sigma: float = 0.10,
                 realization_sigma: float = 0.12, temporal_correlation: float = 0.75,
                 forecast_skill: float = 0.70):
        if forecast_sigma < 0 or realization_sigma < 0:
            raise ValueError("uncertainty scales must be non-negative")
        if not 0.0 <= temporal_correlation < 1.0:
            raise ValueError("temporal_correlation must be in [0, 1)")
        if not 0.0 <= forecast_skill <= 1.0:
            raise ValueError("forecast_skill must be in [0, 1]")
        self.graph = graph
        self.seed = int(seed)
        self.forecast_sigma = forecast_sigma
        self.realization_sigma = realization_sigma
        self.rho = temporal_correlation
        self.forecast_skill = forecast_skill
        self.cache = {}

    def __getitem__(self, edge_id: EdgeId) -> EdgeScenario:
        if edge_id not in self.cache:
            u, v, key = edge_id
            attrs = self.graph[u][v][key]
            base_time = np.asarray(attrs["time"], dtype=float)
            base_co2 = np.asarray(attrs.get("CO2t", np.zeros_like(base_time)), dtype=float)
            if base_time.ndim == 0:
                base_time = base_time.reshape(1)
            if base_co2.ndim == 0:
                base_co2 = base_co2.reshape(1)
            if base_time.shape != base_co2.shape:
                raise ValueError(f"edge {edge_id!r} has mismatched time and CO2t arrays")
            n = len(base_time)
            digest = hashlib.sha256(repr(edge_id).encode("utf-8")).digest()
            edge_seed = int.from_bytes(digest[:4], byteorder="little")
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, edge_seed]))
            shared = _ar1_noise(rng, n, self.rho)
            local = _ar1_noise(rng, n, self.rho)
            forecast_error = self.forecast_sigma * (
                np.sqrt(0.5) * shared + np.sqrt(0.5) * local
            )
            residual = _ar1_noise(rng, n, self.rho)
            if self.forecast_sigma > 0:
                forecast_signal = forecast_error / self.forecast_sigma
                realized_error = self.realization_sigma * (
                    self.forecast_skill * forecast_signal
                    + np.sqrt(max(0.0, 1.0 - self.forecast_skill ** 2))
                    * residual
                )
            else:
                # With a deterministic forecast, its skill cannot convey any
                # information about the independent realization error.
                realized_error = residual * self.realization_sigma
            # Keep the marginal realized uncertainty fixed as forecast skill
            # changes; only forecast/realization dependence should change.
            realized_variance = self.realization_sigma ** 2
            # Mean-correct the lognormal multipliers so the ensemble's mean
            # edge cost stays at the original VISIR estimate.
            forecast_multiplier = np.exp(
                forecast_error - 0.5 * self.forecast_sigma ** 2
            )
            realized_multiplier = np.exp(
                realized_error - 0.5 * realized_variance
            )
            self.cache[edge_id] = EdgeScenario(
                forecast_time=base_time * forecast_multiplier,
                realized_time=base_time * realized_multiplier,
                forecast_co2=base_co2 * forecast_multiplier,
                realized_co2=base_co2 * realized_multiplier,
            )
        return self.cache[edge_id]


def _ar1_noise(rng: np.random.Generator, size: int, rho: float) -> np.ndarray:
    """Return unit-variance, temporally correlated Gaussian noise."""
    if size <= 0:
        return np.empty(0, dtype=float)
    innovations = rng.normal(size=size)
    values = np.empty(size, dtype=float)
    values[0] = innovations[0]
    scale = np.sqrt(max(0.0, 1.0 - rho * rho))
    for i in range(1, size):
        values[i] = rho * values[i - 1] + scale * innovations[i]
    return values


def generate_edge_scenarios(
    graph,
    *,
    seed: int,
    forecast_sigma: float = 0.10,
    realization_sigma: float = 0.12,
    temporal_correlation: float = 0.75,
    forecast_skill: float = 0.70,
) -> Mapping[EdgeId, EdgeScenario]:
    """Create one reproducible cost-forecast/realization scenario per edge.

    VISIR edge arrays are indexed by elapsed-time grid step. Forecast errors
    are generated in log space, so multiplying costs by their exponentials
    cannot produce negative travel times or emissions. The realization shares
    some of the forecast error (``forecast_skill``) and has additional error.

    Parameters are fractions/coefficients, not meteorological units. For
    example, ``forecast_sigma=0.10`` is approximately a 10% one-standard-
    deviation edge-cost error for small errors. This should not be described
    as a measured wave-forecast error without external calibration.
    """
    if forecast_sigma < 0 or realization_sigma < 0:
        raise ValueError("uncertainty scales must be non-negative")
    if not 0.0 <= temporal_correlation < 1.0:
        raise ValueError("temporal_correlation must be in [0, 1)")
    if not 0.0 <= forecast_skill <= 1.0:
        raise ValueError("forecast_skill must be in [0, 1]")

    book = ScenarioBook(
        graph, seed=seed, forecast_sigma=forecast_sigma,
        realization_sigma=realization_sigma,
        temporal_correlation=temporal_correlation,
        forecast_skill=forecast_skill,
    )
    return {edge: book[edge] for edge in graph.edges(keys=True)}
