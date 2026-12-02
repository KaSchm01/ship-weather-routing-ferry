"""How far to trust a forecast of unknown quality: candidates, evidence, controllers, the network.

At a decision the ship rates a few candidate edges e with two models of the weather ahead:

    Q_pers(e) = cost of e now + cost-to-go from its head if the weather stayed as it is   (MPC with persistence)
    Q_fc(e)   = cost of e now + cost-to-go from its head if the forecast came true         (MPC on the forecast)

and sails the edge with the smallest

    Q(e) = (1 - w) * Q_pers(e) + w * Q_fc(e),            0 <= w <= 1  the trust in the forecast.

w = 0 is MPC with persistence, w = 1 is MPC on the forecast (both exactly: tests/test_forecast.py).
The controllers differ in where w comes from:

    TrustMPC(w)       one fixed number for all voyages;
    SkillTrustMPC     a rule: w = how much better than persistence the forecast has just proved to be;
    LearnedTrustMPC   w from a network that reads the evidence about the forecast. Two ways to train it:
                      TrustValueNet  predicts what sailing on with each trust level will cost, learned from
                                     the outcomes of training voyages sailed with every level
                                     (make_trust_outcomes.py); the controller takes the cheapest level;
                      TrustNet       outputs w directly, fitted so that Q matches the hindsight cost of
                                     the candidates (make_trust_dataset.py). Kept for comparison.

The candidates are the `candidates` best open edges of MPC with persistence, plus the first edge of
the forecast's best route; Q_fc of the other candidates is never below that of the forecast's own edge
(rate_candidates). The evidence (EVIDENCE) is what the ship has seen of the forecast's
quality during this voyage; it never contains sigma or any weather later than now.
"""
import numpy as np
import torch
from torch import nn

from common import CONFIG
from controllers import UNREACHABLE, MPCPersistence

N_CANDIDATES = int(CONFIG["forecast"]["candidates"])
LONG_CHECK_H = float(CONFIG["forecast"]["long_check_h"])
FORECAST_MARGIN = 1e-6             # by how much the forecast rates its own edge better than any other [reference costs]
TRUST_WITHOUT_EVIDENCE = 0.5       # SkillTrustMPC at departure, before the forecast could be checked

EVIDENCE = [
    "checked",             # 1 once the forecast could be checked against a later moment (0 at departure)
    "skill_last",          # skill of the forecast held at the previous node, checked now (forecast.Forecast.skill)
    "skill_long",          # the same for the forecast held about `long_check_h` hours ago
    "lead_long",           # the lead of that check [6 h]
    "skill_mean",          # mean of skill_last over the voyage so far
    "elapsed",             # time since departure [24 h]
    "voyage_left",         # persistence cost-to-go from here / reference cost
    "pers_rates_fc_edge",  # how much worse persistence rates the forecast's edge than its own [reference costs]
    "fc_rates_pers_edge",  # how much worse the forecast rates persistence's edge than its own [reference costs]
    "since_issue",         # age of the forecast in force [6 h]
]


def rate_candidates(voyage):
    """(edges, Q_pers, Q_fc, forecast's edge or None) for the candidate edges of this decision;
    edges[0] is the choice of MPC with persistence. Empty arrays if no edge can be sailed.
    If the forecast shows no route to the port, Q_fc = Q_pers (it gives no advice)."""
    edges, can_sail, cost_now = voyage.options()
    graph, knowledge, forecast = voyage.graph, voyage.knowledge, voyage.forecast
    unreachable = UNREACHABLE * voyage.reference_cost
    heads = graph.head[edges]
    to_go = knowledge.cost_to_go()[heads]
    q_pers = cost_now + np.where(np.isfinite(to_go), to_go, unreachable)
    is_open = np.flatnonzero(can_sail)
    chosen = is_open[np.argsort(q_pers[is_open], kind="stable")][:N_CANDIDATES]
    if len(chosen) == 0:
        return edges[:0], q_pers[:0], q_pers[:0], None
    _, route = forecast.route(voyage.node, voyage.elapsed_h, knowledge.now)
    if len(route) == 0:
        return edges[chosen], q_pers[chosen], q_pers[chosen].copy(), None
    forecast_edge = route[0]
    position = int(np.flatnonzero(edges == forecast_edge)[0])
    if position not in chosen:
        chosen = np.append(chosen, position)
    arrival_h = voyage.elapsed_h + knowledge.time_of(edges[chosen])
    to_go = forecast.costs_to_go(heads[chosen], arrival_h, knowledge.now)
    q_fc = cost_now[chosen] + np.where(np.isfinite(to_go), to_go, unreachable)
    # The forecast's own route is its recommendation: no other edge is rated better than it.
    # (VISIR's search is not exactly optimal where edges open later, so a detour can look cheaper
    # than the route it found; such gains depend on exact timing and do not survive a timing error.)
    is_recommended = edges[chosen] == forecast_edge
    floor = q_fc[is_recommended][0] + FORECAST_MARGIN * voyage.reference_cost
    q_fc = np.where(is_recommended, q_fc, np.maximum(q_fc, floor))
    return edges[chosen], q_pers[chosen], q_fc, forecast_edge


def evidence(voyage, q_pers, q_fc):
    """The EVIDENCE values at this decision (float32)."""
    forecast, now = voyage.forecast, voyage.knowledge.now
    dtau_h, reference = voyage.knowledge.dtau_h, voyage.reference_cost
    earlier = sorted({column for column in voyage.columns if column < now})
    values = dict.fromkeys(EVIDENCE, 0.0)
    if earlier:
        long_columns = LONG_CHECK_H / dtau_h
        held_long = min(earlier, key=lambda column: (abs((now - column) - long_columns), column))
        checks = [forecast.skill(a, b) for a, b in zip(earlier, earlier[1:] + [now])]
        values.update(checked=1.0, skill_last=checks[-1], skill_long=forecast.skill(held_long, now),
                      lead_long=(now - held_long) * dtau_h / 6.0, skill_mean=float(np.mean(checks)))
    left = voyage.knowledge.cost_to_go()[voyage.node] / reference
    values.update(elapsed=min(voyage.elapsed_h / 24.0, 3.0), voyage_left=float(min(left, 3.0)),
                  pers_rates_fc_edge=float(min((q_pers[np.argmin(q_fc)] - q_pers.min()) / reference, 0.5)),
                  fc_rates_pers_edge=float(min((q_fc[np.argmin(q_pers)] - q_fc.min()) / reference, 0.5)),
                  since_issue=(now - forecast.issue_column(now)) * dtau_h / 6.0)
    return np.array([values[name] for name in EVIDENCE], dtype=np.float32)


TRUST_LEVELS = [0.0, 0.25, 0.5, 0.75, 1.0]      # the trusts whose outcomes are recorded and predicted (TrustValueNet)


class TrustValueNet(nn.Module):
    """evidence -> for every trust level, the predicted cost of sailing on with that trust, in per
    cent of the reference cost and relative to MPC with persistence (make_trust_outcomes.py,
    train_trust.py). The controller uses the level with the smallest prediction."""

    kind = "outcome"

    def __init__(self, hidden=32):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(len(EVIDENCE), hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                  nn.Linear(hidden, len(TRUST_LEVELS)))

    def forward(self, evidence_rows):
        return self.body(evidence_rows)

    def trust(self, evidence_row, shift=0.0):
        """`shift` [per cent of the reference cost] is added to the prediction for trust 0: positive
        values make the controller more willing to use the forecast (a validation knob, 0 = as learned)."""
        with torch.no_grad():
            predicted = self.body(torch.as_tensor(evidence_row)[None])[0].numpy().copy()
        predicted[0] += shift
        return TRUST_LEVELS[int(np.argmin(predicted))]


class TrustNet(nn.Module):
    """evidence -> trust in the forecast, a number between 0 and 1, fitted to hindsight costs
    (make_trust_dataset.py, train_trust.py --loss value | regret).
    The last layer starts at zero: an untrained network trusts both models equally (w = 0.5)."""

    kind = "hindsight"

    def __init__(self, hidden=32):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(len(EVIDENCE), hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                  nn.Linear(hidden, 1))
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self, evidence_rows):
        return torch.sigmoid(self.body(evidence_rows).squeeze(-1))

    def trust(self, evidence_row, shift=0.0):
        """Trust for one decision; `shift` moves it on the logit scale (a validation knob, 0 = as learned)."""
        with torch.no_grad():
            logit = self.body(torch.as_tensor(evidence_row)[None]).item()
        return float(1.0 / (1.0 + np.exp(-(logit + shift))))


def save_trust_net(model, path, **notes):
    torch.save({"state": model.state_dict(), "kind": model.kind, "evidence": EVIDENCE, "levels": TRUST_LEVELS,
                "notes": notes}, path)


def load_trust_net(path):
    stored = torch.load(path, map_location="cpu", weights_only=False)
    if stored["evidence"] != EVIDENCE or stored.get("levels", TRUST_LEVELS) != TRUST_LEVELS:
        raise ValueError(f"{path} was trained with other evidence values or trust levels")
    model = {"outcome": TrustValueNet, "hindsight": TrustNet}[stored.get("kind", "hindsight")](
        stored["state"]["body.0.weight"].shape[0])
    model.load_state_dict(stored["state"])
    return model.eval()


class TrustMPC:
    """Blend of MPC with persistence and MPC on the forecast with one fixed trust w.
    With record=True the evidence seen at every decision is kept in `evidence_rows` (for training)."""

    uses_evidence = False

    def __init__(self, trust, name=None, record=False):
        self.fixed_trust = float(trust)
        self.name = name or f"trust_{trust:g}"
        self.record = record

    def start(self, voyage):
        self.trusts = []                                   # the trust used at every decision (for figures) ...
        self.hours = []                                    # ... the elapsed time of that decision ...
        self.evidence_rows = []                            # ... and, if asked for, the evidence seen

    def trust(self, seen):
        return self.fixed_trust

    def choose(self, voyage):
        edges, q_pers, q_fc, _ = rate_candidates(voyage)
        if len(edges) == 0:
            return None
        record = getattr(self, "record", False)
        seen = evidence(voyage, q_pers, q_fc) if (self.uses_evidence or record) else None
        w = self.trust(seen)
        self.trusts.append(w)
        self.hours.append(voyage.elapsed_h)
        if record:
            self.evidence_rows.append(seen)
        return int(edges[np.argmin((1.0 - w) * q_pers + w * q_fc)])


class SkillTrustMPC(TrustMPC):
    """A rule without learning: trust the forecast as far as it has just proved better than persistence."""

    uses_evidence = True

    def __init__(self, name="trust_by_skill"):
        self.name = name

    def trust(self, seen):
        values = dict(zip(EVIDENCE, seen))
        if not values["checked"]:
            return TRUST_WITHOUT_EVIDENCE
        return float(np.clip(values["skill_long"], 0.0, 1.0))


class LearnedTrustMPC(TrustMPC):
    """The trust comes from a network (TrustValueNet or TrustNet)."""

    uses_evidence = True

    def __init__(self, model, shift=0.0, name="learned_trust"):
        self.model, self.shift, self.name = model, shift, name

    def trust(self, seen):
        return self.model.trust(seen, self.shift)


class MPCOnForecast:
    """Full trust: at every node take the first edge of the best route on the forecast.
    Where the forecast shows no route, do what MPC with persistence does."""

    name = "mpc_forecast"

    def start(self, voyage):
        pass

    def choose(self, voyage):
        _, route = voyage.forecast.route(voyage.node, voyage.elapsed_h, voyage.knowledge.now)
        return route[0] if route else MPCPersistence().choose(voyage)


class ForecastPlan:
    """The operators' way with a forecast: plan the whole route in port on the departure forecast and
    sail it; plan again (on the forecast of that moment) only when the next edge cannot be sailed."""

    name = "forecast_plan"

    def start(self, voyage):
        self.replans = 0
        self._adopt_plan(voyage)

    def _adopt_plan(self, voyage):
        _, route = voyage.forecast.route(voyage.node, voyage.elapsed_h, voyage.knowledge.now)
        self.plan = list(route)

    def choose(self, voyage):
        edges, can_sail, _ = voyage.options()
        if not self.plan or not can_sail[edges == self.plan[0]].any():
            self._adopt_plan(voyage)
            self.replans += 1
        if not self.plan:                      # the forecast shows no route: one step of MPC, then plan again
            return MPCPersistence().choose(voyage)
        return self.plan.pop(0)
