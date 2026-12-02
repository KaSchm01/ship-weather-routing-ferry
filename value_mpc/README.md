# Sailing with a forecast of unknown quality: a learned cost-to-go inside MPC

Second trial of the course project (reinforcement learning for optimal control) on the ship
weather-routing model VISIR-2 (Mannarini et al., *Geosci. Model Dev.* 17, 4355-4382, 2024).
The first trial (`data/rl_adapted/rl/`) is left untouched; this folder shares no code with it and
only reads the data it exported (graph, time-dependent edge weights, stored routes) and a copy of
its split into training, validation and test weeks (`split.csv`).

One-page website with an interactive figure: `website/index.html` at the root of this repository
(published by `.github/workflows/pages.yml`). Result tables, figures and the trained networks: `results/`.

**System.** A First 36.7 sailboat between Monemvasia and Marmaris (Aegean Sea), both directions,
one departure per day of 2022, least sailing time. VISIR-2 gives a graph (2,874 nodes, 156,162
directed edges) and, for each departure, the time needed to sail every edge in every half hour of
the following 60 hours (currents, wind and leeway included); an edge is closed when the wind does
not allow that heading.

**Question.** VISIR-2 plans with the whole weather record of the voyage. A ship at sea knows the
weather up to now and, at best, a forecast whose quality nobody tells it. It must re-plan as it
goes. How much does it lose, and where can learning from past voyages recover part of that loss?

**Answer in short** (sailing time above the oracle, VISIR's route with the true future weather):

* **Part A, no forecast.** Deciding edge by edge loses 10.3 %, a route planned once in port 8.9 %,
  re-planning at every node with the weather assumed to persist (MPC) 4.7 %. A network that
  corrects MPC's cost-to-go from the weather of the past hours gains only 0.26 points
  [0.06, 0.47] on 612 held-out voyages. Past weather does not tell enough about the future.
* **Part B, a forecast of unknown quality.** The ship rates every candidate edge with two models
  (weather persists; forecast comes true) and blends the two ratings with a trust w. A small
  network sets w from how well the forecast has verified so far. On the held-out weeks, averaged
  over forecasts from good to useless, it is 2.38 % above the oracle, against 2.93 % for the best
  fixed trust, 3.77 % for MPC on the forecast, 3.88 % for MPC with persistence and 6.40 % for the
  operators' route planned in port on the forecast. It is ahead of the best fixed trust by
  0.55 points [0.35, 0.76] and level with a reference that is told the forecast quality
  (+0.02 [-0.13, 0.17]).

## 1. The control problem

| | |
|---|---|
| state | the node the ship is at, the elapsed time, and the weather maps it has seen so far |
| action | one of the edges leaving the node that is open in the present weather (no "wait") |
| dynamics | the ship moves to the head of the edge; the time advances by the edge's sailing time in the weather column in which the edge is entered, `column = min(last, int(60 t // 30))` (VISIR's rule) |
| disturbance | the weather: a new map of edge times every half hour, unknown in advance |
| objective | total sailing time to the arrival port |
| constraints | closed edges cannot be sailed; a voyage is abandoned after 150 legs or 120 hours |
| information | the present weather map everywhere and the earlier maps of the voyage; never a later map |
| information, Part B | in addition a forecast of the weather ahead, of a quality the ship is not told (Section 3.1) |

The information rule is enforced in code: controllers see the weather only through
`simulate.ShipKnowledge`, which raises an error when asked for a weather column later than the
present (`tests/test_no_future.py` also checks that the learned controller's inputs are identical,
bit for bit, when the future is replaced by noise).

## 2. Part A: no forecast

### 2.1 Controllers (`controllers.py`)

| controller | what it does |
|---|---|
| myopic rule | each decision in isolation: the edge with the best speed made good towards the port |
| departure plan, re-planned when blocked | the operators' baseline: least-time route planned in port on the departure weather; planned again, on the weather of that moment, only when its next edge is closed |
| MPC, weather assumed to persist | at every node, plan the rest of the voyage as if the present weather stayed, sail the first edge: `argmin_e cost_now(e) + J_now(head(e))` with `J_now` the cost-to-go table of the present map |
| MPC on the trend | the same on a map extrapolated linearly from the change over the last hours (no learning) |
| MPC on a forecast | the same on a statistical forecast learned from the training days: the present weather fades, with the lead time, into the usual weather of that hour and season (`climatology.py`); the memory of the present is chosen by routing cost on the validation weeks (`tune_forecast.py`) |
| MPC + learned correction | `argmin_e cost_now(e) + J_now(head(e)) + lam * advantage(e)`: a small network corrects MPC's estimate (Section 2.2) |
| oracle | VISIR's time-dependent search with the true future weather: a bound, not a competitor |
| rollout bound | knows the future only through the true cost of "sail edge e, then let MPC finish"; takes the best e. One step of policy improvement over MPC with exact values: the bound for a network trained on rollout targets |

**Why deciding each step in isolation fails.** Over the whole year the myopic rule is
10.3 % above the oracle and does not reach the port on 0.4 % of the voyages; MPC, which
looks to the end of the voyage at every node, is 4.7 % above it. The fastest edge now can lead
to a place from which the way on is slow or closed, which only a look ahead reveals.

### 2.2 The learned correction

MPC's only error is its guess of the future weather. The learned term sits exactly there:
a correction of MPC's estimate for each candidate edge, trained on what the solver says the
voyage really cost.

* **Features** (`features.py`, 27 per candidate edge, four groups): what MPC uses now; how the
  cost-to-go and the edge's cost changed over the last 3 and 6 hours; hour of the day and day of
  the year; position.
* **Targets** (`make_dataset.py`), computed with the true future weather for every shortlisted
  edge of every recorded state:
  *hindsight* `Q*(e)` = time of e + best time from its head with perfect foresight (optimistic);
  *rollout* `Q_MPC(e)` = time of e + time MPC with persistence really needs from its head
  (choosing the edge with the smallest `Q_MPC` is the rollout algorithm: one step of policy
  improvement over MPC).
* **Model** (`model.py`): one multilayer perceptron (27 -> 64 -> 64 -> 1) applied to each edge;
  its output relative to MPC's own choice is the predicted advantage, in per cent of a reference
  voyage time. An untrained network, or `lam = 0`, is exactly MPC (`tests/test_controllers.py`).
* **Training** (`learn.py`): states visited by MPC on the training weeks, then three rounds in
  which the best controller so far sails the training weeks and the states it visits are added
  (DAgger-style aggregation).
* **Chosen by the decision, not by the loss**: checkpoint, round and `lam` are those with the
  lowest sailing time on the validation weeks (`validate.py`).

### 2.3 Results

Intervals are 95 % bootstrap intervals over departure days. "Ahead of MPC" is
100 x (MPC time - time) / oracle time, averaged over voyages.

#### 2.3.1 The new code reproduces the first trial (`check_first_trial.py`)

All 730 voyages of the three shared controllers (departure plan, MPC with persistence, oracle)
have the same route and the same sailing time as in the first trial (largest difference 0).

#### 2.3.2 Controllers without learning, whole year (724 voyages with a route; `run_controllers.py`)

| controller | reaches the port | above the oracle [95 %] | saving vs departure plan | ahead of MPC, points [95 %] |
|---|---|---|---|---|
| myopic rule | 99.6 % | 10.33 % [9.63, 11.02] | -1.66 % | -5.67 [-6.41, -4.92] |
| departure plan, re-planned when blocked | 100.0 % | 8.85 % [8.26, 9.46] | 0.00 % | -4.20 [-4.63, -3.75] |
| MPC on the 3 h trend, extrapolated 1.5 h | 100.0 % | 6.11 % [5.68, 6.57] | +2.31 % | -1.45 [-1.75, -1.15] |
| MPC on the 6 h trend, extrapolated 3 h | 99.9 % | 8.32 % [7.75, 8.89] | +0.32 % | -3.68 [-4.06, -3.29] |
| MPC, weather assumed to persist | 100.0 % | 4.66 % [4.30, 5.00] | +3.62 % | 0 |

Re-planning at every node with the present weather halves the loss of the departure plan.
Extrapolating the recent trend makes MPC worse, the more so the further it extrapolates.

#### 2.3.3 Held-out test weeks (110 voyages, sailed once; `final_test.py`)

| controller | reaches the port | above the oracle [95 %] | saving vs departure plan | ahead of MPC, points [95 %] |
|---|---|---|---|---|
| myopic rule | 99.1 % | 10.80 % [9.01, 12.77] | -3.76 % | -6.90 [-9.02, -5.05] |
| departure plan, re-planned when blocked | 100.0 % | 7.04 % [5.74, 8.57] | 0 | -3.16 [-4.21, -2.13] |
| MPC on the 3 h trend, extrapolated 1.5 h | 100.0 % | 4.62 % [3.77, 5.55] | +2.05 % | -0.74 [-1.38, -0.12] |
| MPC on the forecast from the usual weather | 100.0 % | 3.85 % [3.08, 4.71] | +2.78 % | +0.02 [-0.52, 0.53] |
| MPC, weather assumed to persist | 100.0 % | 3.88 % [3.12, 4.72] | +2.74 % | 0 |
| MPC + learned correction, hindsight targets | 100.0 % | 3.75 % [2.98, 4.71] | +2.89 % | +0.13 [-0.33, 0.64] |
| MPC + learned correction, hindsight targets, no history features | 100.0 % | 3.59 % [2.78, 4.52] | +3.03 % | +0.29 [-0.13, 0.72] |
| MPC + learned correction, rollout targets | 100.0 % | 3.46 % [2.70, 4.32] | +3.14 % | +0.42 [0.00, 0.81] |
| bound: one-step improvement of MPC with the future known | 100.0 % | 1.76 % [1.40, 2.14] | +4.64 % | +2.12 [1.60, 2.72] |

Chosen on the validation weeks: hindsight targets, round 2, `lam` = 0.25;
rollout targets, round 3, `lam` = 0.25; no history features, round 0, `lam` = 0.25;
forecast memory 6 h (anomaly form). The selected networks all use the smallest weight tried
(`lam` = 0.25); with the full correction (`lam` = 1) every network of every round was worse than MPC on the
validation weeks (`results/figures/weight_of_the_correction.png`).

#### 2.3.4 All voyages a controller was not fitted on (`crossfit_*.py`, `summarise_learning.py`)

110 test voyages give wide intervals. For a tighter answer the training weeks were divided into 5
groups; each group was sailed by a network (or with a climatology) fitted without it, with the
settings chosen on the validation weeks. Together with the test weeks this gives 612 voyages.

| controller | voyages | n | ahead of MPC, points [95 %] | better / worse / same |
|---|---|---|---|---|
| learned correction, rollout targets | test weeks | 110 | +0.42 [0.00, 0.81] | 57 / 47 / 6 |
| learned correction, rollout targets | training weeks, cross-fitted | 502 | +0.23 [0.02, 0.46] | 228 / 260 / 14 |
| learned correction, rollout targets | pooled | 612 | +0.26 [0.06, 0.47] | 285 / 307 / 20 |
| learned correction, hindsight targets | test weeks | 110 | +0.13 [-0.33, 0.64] | 42 / 66 / 2 |
| learned correction, hindsight targets | training weeks, cross-fitted | 502 | +0.18 [-0.02, 0.41] | 232 / 263 / 7 |
| learned correction, hindsight targets | pooled | 612 | +0.17 [-0.03, 0.37] | 274 / 329 / 9 |
| learned correction, hindsight targets, no history | test weeks | 110 | +0.29 [-0.13, 0.72] | 56 / 46 / 8 |
| learned correction, hindsight targets, no history | training weeks, cross-fitted | 502 | +0.11 [-0.09, 0.34] | 231 / 258 / 13 |
| learned correction, hindsight targets, no history | pooled | 612 | +0.14 [-0.05, 0.34] | 287 / 304 / 21 |
| MPC on the forecast from the usual weather | test weeks | 110 | +0.02 [-0.52, 0.53] | 51 / 59 / 0 |
| MPC on the forecast from the usual weather | training weeks, cross-fitted | 502 | -0.15 [-0.52, 0.24] | 221 / 281 / 0 |
| MPC on the forecast from the usual weather | pooled | 612 | -0.12 [-0.46, 0.21] | 272 / 340 / 0 |

#### 2.3.5 How predictable is the weather from what the ship knows? (`forecast_skill.py`)

Root-mean-square error of the edge speed [knots] on validation days, by lead time (closed edges
count as speed 0):

| speed predicted by | 1 h | 3 h | 6 h | 12 h | 24 h | 36 h |
|---|---|---|---|---|---|---|
| persistence (the present speed) | 1.53 | 2.04 | 2.69 | 3.30 | 3.72 | 3.91 |
| the usual speed of that hour and season | 2.81 | 2.77 | 3.00 | 2.99 | 3.03 | 3.01 |
| blend of the two (memory 24 h) | 1.46 | 1.89 | 2.47 | 2.81 | 2.97 | 2.98 |

### 2.4 Reading

* **MPC with persistence is hard to improve without knowledge of the future.** The best learned
  controller (rollout targets) is ahead of it by 0.26 points [0.06, 0.47] on the 612 voyages it was
  not fitted on: a real but small gain, about 6 % of MPC's distance to the oracle. With
  hindsight targets the gain is 0.17 points [-0.03, 0.37], not distinguishable from zero.
* **The history features do not help**: without them the gain is 0.14 points [-0.05, 0.34],
  the same within the intervals. Neither does a forecast built from the usual weather
  (-0.12 points [-0.46, 0.21]) or the extrapolated trend (worse than MPC).
* **Why.** The edge speeds of a sailboat change quickly and irregularly: one hour ahead, persistence
  is already wrong by 1.5 knots (edges open and close with the wind direction), and from about 12
  hours on it is no better than the usual weather of the season. Blending the two improves the
  prediction by 5 to 25 %, which is not enough to change which first edge is best.
* **What knowing more would be worth.** If the true outcome of "this edge, then MPC" were known, one
  step of policy improvement would bring MPC from 3.88 % to 1.76 % above the oracle on the test
  weeks (107 voyages better, 0 worse). The networks are trained on exactly these outcomes
  but must predict them from the present; they recover about a tenth of that margin.
* Part B gives the ship what was missing here: a forecast.

Limits: one year of weather (254 training days); one training run per setting; three learned
variants were compared, and the interval of the best one is not corrected for that; the weather
records of consecutive days overlap (a training day's record reaches 36 hours into the following
days), which the climatology avoids by using only the first 24 hours of each record, while the
training targets do use the whole record; hindsight targets are optimistic by construction.

## 3. Part B: a forecast of unknown quality

![the closed loop](results/figures/control_loop.png)

### 3.1 The forecast (`forecast.py`)

The data hold one weather record per departure, not forecast bulletins (the records of consecutive
days are identical on the hours they share). The forecast is therefore simulated, with the error
model of the first trial, written again here and checked to give the same voyages
(`tests/test_forecast.py`):

    forecast[e, j] = truth[e, now + (j - now) * (1 + sigma * eps(e))]

It is real weather shown at the wrong time: what is forecast for h hours ahead arrives typically
sigma x h hours early or late. `eps` is a smooth random field over the sea (half of its variance
common to the whole sea, half regional), drawn anew with every issue; a new forecast is issued
every 6 hours. sigma = 0.25 is a good forecast, sigma = 1 a poor one (timing error as large as the
lead time), sigma = 8 a useless one. Every voyage is sailed with each of the six values 0.25, 0.5,
1, 2, 4, 8. **The ship is not told sigma.**

### 3.2 Controllers (`trust.py`)

At a node the ship rates each candidate edge e (the 12 best open edges of MPC with persistence
plus the first edge of the forecast's best route) with two models of the weather ahead:

    Q_pers(e) = time of e now + time from its head to the port if the weather stayed as it is
    Q_fc(e)   = time of e now + time from its head to the port if the forecast came true
    Q(e)      = (1 - w) * Q_pers(e) + w * Q_fc(e)          sail the edge with the smallest Q

The trust w is the only difference between the controllers. w = 0 is MPC with persistence and
w = 1 is MPC on the forecast, both exactly (tested). `Q_fc` of the other candidates is never below
that of the forecast's own first edge (see Section 3.4).

| controller | trust w |
|---|---|
| route planned in port on the forecast, re-planned when blocked | none: the operators' practice when a forecast is available; open loop until an edge is closed |
| MPC, weather assumed to persist | 0 |
| MPC on the forecast | 1 |
| blend with a fixed trust | one number for all voyages, chosen on the validation weeks |
| blend, hand-made skill rule | w = the measured skill of the forecast (below), 0.5 before the first check; no learning |
| blend with learned trust | w = network(evidence) |
| reference told sigma | the fixed trust that is best for the sigma of the voyage; not available to a real ship |

### 3.3 The evidence and the learned trust

The ship can check the forecast. At every node it compares the weather it sees now with what the
forecast it held at an earlier node said about this moment, and with what persistence would have
said: `skill = 1 - (error of the forecast) / (error of persistence)`, on the boat speeds of all
edges. The **evidence** is 10 numbers (`trust.EVIDENCE`): whether a check was possible yet, the
skill since the previous node, the skill over about 6 hours and the lead of that check, the mean
skill of the voyage so far, the elapsed time, the share of the voyage left, how much worse each
model rates the other model's favourite edge, and the age of the forecast in force. It contains
neither sigma nor any weather later than now.

The network (10 -> 32 -> 32 -> 1, 1,441 weights) maps the evidence to w. Two training signals were
tried on 130 of the 254 training departures (both directions, all six sigmas):

* **hindsight costs** (`make_trust_dataset.py`, `train_trust.py --loss value`; 63,592 recorded
  decisions): each candidate edge is labelled with what the rest of the voyage really cost from
  there on the best route under the true weather, and w is fitted so that the blended Q matches
  these costs (Huber loss on the differences between candidates). What is learned is a cost-to-go.
* **voyage outcomes** (`make_trust_outcomes.py`, `train_trust.py --loss outcome`; 7,680 voyages,
  325,337 decisions): every voyage is sailed to the end with each trust 0, 0.25, 0.5, 0.75, 1; a
  network with five outputs predicts the cost of the voyage for each level from the evidence, and
  the controller uses the level with the lowest prediction.

### 3.4 Choices made on the validation weeks (`select_trust.py`)

112 validation voyages x 6 sigmas, sailing time above the oracle [%]:

| controller | 0.25 | 0.5 | 1 | 2 | 4 | 8 | all |
|---|---|---|---|---|---|---|---|
| `learned:trust_hindsight` | 1.41 | 2.40 | 3.51 | 4.24 | 5.11 | 5.77 | 3.74 |
| `learned:trust_outcome` | 1.21 | 2.28 | 3.39 | 4.45 | 5.67 | 5.83 | 3.81 |
| `trust_by_skill` | 1.85 | 2.95 | 4.63 | 5.02 | 5.54 | 5.50 | 4.25 |
| `trust_0.75` | 1.58 | 2.59 | 3.43 | 4.59 | 6.16 | 7.29 | 4.27 |
| `trust_0.5` | 2.31 | 2.94 | 3.74 | 4.42 | 6.03 | 6.25 | 4.28 |
| `trust_0.9` | 1.23 | 2.27 | 3.41 | 4.97 | 6.44 | 8.44 | 4.46 |
| `trust_0.25` | 3.39 | 3.60 | 4.27 | 4.83 | 5.41 | 5.67 | 4.53 |
| `mpc_forecast` | 1.22 | 2.14 | 3.40 | 5.62 | 7.83 | 10.08 | 5.05 |
| `mpc_persistence` | 5.68 | 5.68 | 5.68 | 5.68 | 5.68 | 5.68 | 5.68 |
| `forecast_plan` | 4.78 | 6.87 | 8.25 | 9.30 | 10.85 | 12.25 | 8.72 |
| `replan_when_blocked` | 11.12 | 11.12 | 11.12 | 11.12 | 11.12 | 11.12 | 11.12 |

Chosen: fixed trust 0.75; for the reference told sigma, trust 1 at sigma = 0.25, 1 at sigma = 0.5, 1 at sigma = 1, 0.5 at sigma = 2, 0.25 at sigma = 4, 0.25 at sigma = 8;
of the two networks, the one trained on hindsight costs.

Two things were changed after a first pass over the validation weeks, before the test weeks were
sailed. (1) The blend with full trust was worse than MPC on the forecast (1.92 % against 1.22 % at
sigma = 0.25): rated edge by edge, the forecast sometimes preferred a detour to its own route,
because VISIR's search is not exactly optimal where edges open later, and such gains did not
survive a timing error. Since then `Q_fc` of another edge is never below that of the forecast's
own first edge. (2) The network trained on voyage outcomes was added as a second training signal.

### 3.5 Results on the held-out test weeks (`run_forecast.py --name test`, `forecast_results.py`)

110 voyages of 55 departure days x 6 sigmas, sailed once. Sailing time above the oracle [%];
"all" is the mean over the six sigmas with a 95 % interval (departures resampled). Without any
forecast, the route planned in port on the departure weather is 7.04 % above the oracle on these voyages.

| controller | 0.25 | 0.5 | 1 | 2 | 4 | 8 | all [95 %] |
|---|---|---|---|---|---|---|---|
| route planned in port on the forecast, re-planned when blocked (operators' baseline) | 3.27 | 4.34 | 5.65 | 7.22 | 8.70 | 9.23 | 6.40 [5.50, 7.36] |
| MPC, weather assumed to persist (ignores the forecast) | 3.88 | 3.88 | 3.88 | 3.88 | 3.88 | 3.88 | 3.88 [3.12, 4.72] |
| MPC on the forecast (trust 1) | 0.78 | 1.47 | 2.44 | 4.05 | 5.96 | 7.91 | 3.77 [3.24, 4.36] |
| blend with the best fixed trust (0.75) | 0.95 | 1.53 | 2.27 | 3.27 | 4.22 | 5.33 | 2.93 [2.46, 3.45] |
| blend, trust from a hand-made skill rule | 1.15 | 1.96 | 3.01 | 3.66 | 3.77 | 3.57 | 2.86 [2.34, 3.44] |
| blend with learned trust, trained on voyage outcomes | 0.82 | 1.38 | 2.26 | 2.73 | 3.54 | 3.78 | 2.42 [2.00, 2.88] |
| **blend with learned trust, trained on hindsight costs** | 0.93 | 1.46 | 2.24 | 2.82 | 3.25 | 3.57 | 2.38 [1.94, 2.89] |
| reference told sigma: best fixed trust for each sigma | 0.78 | 1.47 | 2.44 | 2.76 | 3.36 | 3.60 | 2.40 [1.97, 2.93] |

How far the learned trust (hindsight costs) is ahead of the others, in points of the oracle's
time, all sigmas together (660 voyage-sigma pairs):

| against | ahead by [95 %] | voyages better / worse |
|---|---|---|
| route planned in port on the forecast, re-planned when blocked (operators' baseline) | +4.02 [3.46, 4.68] | 602 / 54 |
| MPC, weather assumed to persist (ignores the forecast) | +1.50 [1.08, 1.96] | 452 / 176 |
| MPC on the forecast (trust 1) | +1.39 [1.13, 1.66] | 394 / 230 |
| blend with the best fixed trust (0.75) | +0.55 [0.35, 0.76] | 331 / 197 |
| blend, trust from a hand-made skill rule | +0.48 [0.30, 0.67] | 329 / 231 |
| blend with learned trust, trained on voyage outcomes | +0.04 [-0.17, 0.23] | 249 / 308 |
| reference told sigma: best fixed trust for each sigma | +0.02 [-0.13, 0.17] | 257 / 265 |

By sigma:

| against | 0.25 | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|---|
| MPC with persistence | +2.95 [2.34, 3.65] | +2.41 [1.85, 2.98] | +1.64 [1.10, 2.24] | +1.06 [0.63, 1.55] | +0.63 [0.23, 1.06] | +0.31 [-0.24, 0.84] |
| MPC on the forecast | -0.15 [-0.36, 0.06] | +0.01 [-0.27, 0.30] | +0.20 [-0.24, 0.62] | +1.23 [0.79, 1.72] | +2.71 [2.02, 3.41] | +4.34 [3.49, 5.23] |
| best fixed trust | +0.03 [-0.08, 0.13] | +0.07 [-0.10, 0.24] | +0.03 [-0.21, 0.26] | +0.45 [0.04, 0.90] | +0.98 [0.38, 1.56] | +1.76 [1.15, 2.38] |

![by forecast quality](results/figures/forecast_by_quality.png)

### 3.6 Reading and limits

* **Learning replaces a number nobody knows.** The best fixed trust depends on the forecast
  quality. The network infers it from the evidence: its mean trust falls from 0.72 at sigma = 0.25
  to 0.21 at sigma = 8 (`results/figures/learned_trust.png`), and the ship does as well as the
  reference that is told sigma.
* **It beats what a ship could fix in advance**: the best fixed trust by 0.55 points [0.35, 0.76],
  the hand-made skill rule by 0.48 points [0.30, 0.67], MPC on the forecast by 1.39 points [1.13, 1.66]
  and MPC with persistence by 1.50 points [1.08, 1.96].
* **Where it does not help.** With a good forecast, plain MPC on the forecast is as good (sigma up
  to 1: differences within the intervals). With a useless forecast it is no better than ignoring
  the forecast. The gain is that one controller is near the best at every quality.
* **The training signal matters little here**: the two networks differ by +0.04 points
  [-0.17, 0.23], although they use the trust differently (mean trust at sigma = 0.25: 0.72 and 0.98).

Limits. The forecast error is simulated, and it is a timing error only; real forecasts also get
the strength and the place of the weather wrong. The check of the forecast uses the present
weather over the whole sea, which a real ship would get from an analysis, not from its own
instruments. One route, one vessel, one year; half of the training departures were used; one
training run per network. The skill rule was not tuned. The oracle is VISIR's time-dependent
search, which is not exactly optimal where edges open later; no controller here beat it on average.

## 4. How to run

Environment: Python 3.11 with numpy, scipy, pandas, pyarrow, pyyaml, numba, torch, matplotlib, pytest
(here: the conda environment `visir-rl`). All commands from the repository root; outputs go to
`value_mpc/runs/` (ignored by git; the small tables, the figures and the two trust networks are
copied to `value_mpc/results/`, which is versioned). The exported VISIR data (27 GB per weight set) are not in
the repository: `data/rl_adapted/README.md` describes how they are produced. Times are for 8 cores and data on a slow external disk.

```bash
PY=python                                              # the interpreter of that environment
$PY -m pytest value_mpc/tests                          # 60 tests, 30 s

# Part A: no forecast
$PY value_mpc/run_controllers.py --workers 4           # controllers without learning, whole year (18 min)
$PY value_mpc/check_first_trial.py                     # regression against the first trial
$PY value_mpc/learn.py --rounds 3 --workers 5          # hindsight targets: data, training, validation (100 min)
$PY value_mpc/learn.py --tag rollout --target rollout --rounds 3 --workers 3            # rollout targets (60 min)
$PY value_mpc/learn.py --tag no_history --groups now time place --states-from full --rounds 3   # ablation (20 min)
$PY value_mpc/climatology.py --folds 5                 # usual weather of the training days (10 min)
$PY value_mpc/tune_forecast.py                         # memory of the forecast, on the validation weeks (8 min)
$PY value_mpc/final_test.py --workers 6                # the test weeks, once (5 min)
$PY value_mpc/crossfit_forecast.py                     # cross-fitted evaluations on the training weeks
$PY value_mpc/crossfit_learned.py --name rollout --target rollout --epochs 20 --lam 0.25 \
    --data rollout_round0 rollout_round1 rollout_round2 rollout_round3
$PY value_mpc/crossfit_learned.py --name hindsight --data full_round0 --epochs 40 --lam 0.25
$PY value_mpc/crossfit_learned.py --name no_history --data full_round0 --groups now time place --epochs 20 --lam 0.25
$PY value_mpc/summarise_learning.py                    # out_of_sample.csv, where_it_helps.csv
$PY value_mpc/forecast_skill.py                        # forecast_skill.csv
$PY value_mpc/figures.py                               # runs/figures/*.png

# Part B: a forecast of unknown quality
$PY value_mpc/make_trust_outcomes.py --limit 130 --workers 7    # training voyages with every trust level (40 min)
$PY value_mpc/make_trust_dataset.py --name hindsight --limit 130 --workers 7   # decisions with hindsight costs (12 min)
$PY value_mpc/train_trust.py --name trust_outcome --data outcomes --loss outcome
$PY value_mpc/train_trust.py --name trust_hindsight --data hindsight --loss value
$PY value_mpc/run_forecast.py --name val --split val --workers 7 --controllers mpc_forecast forecast_plan \
    trust:0.25 trust:0.5 trust:0.75 trust:0.9 skill \
    learned:runs/models/trust_outcome.pt learned:runs/models/trust_hindsight.pt       # validation weeks (18 min)
$PY value_mpc/select_trust.py --runs val               # runs/forecast_selected.json
$PY value_mpc/run_forecast.py --name test --split test --workers 7 --controllers mpc_forecast forecast_plan \
    trust:0.75 skill told learned:runs/models/trust_hindsight.pt learned:runs/models/trust_outcome.pt   # the test weeks, once (11 min)
$PY value_mpc/forecast_results.py                      # tables and figures of the test weeks

# Website, poster figures, versioned copies of the small results
# the website is built from the repository root: see the top-level README (website/export_site_data.py, website/build_site.py)
$PY value_mpc/poster_figures.py                        # control loop diagram, example voyage
$PY value_mpc/collect_results.py                       # runs/ -> results/
```

## 5. Files

| file | content |
|---|---|
| `config.yaml`, `common.py` | data set, ports, limits; thread settings and paths |
| `data.py` | graph, weather of one departure, data split |
| `planner.py` | compiled searches: cost-to-go on one map, VISIR's time-dependent search, MPC rollout, search on the statistical forecast |
| `simulate.py` | what the ship may know (`ShipKnowledge`), the state of a voyage, sailing a voyage |
| `controllers.py` | the controllers of Part A |
| `evaluate.py` | summary tables and bootstrap intervals |
| `features.py`, `model.py` | inputs and network of the learned correction |
| `make_dataset.py`, `train.py`, `validate.py`, `learn.py` | targets from the solver, regression, closed-loop validation, the whole procedure |
| `climatology.py`, `tune_forecast.py`, `forecast_skill.py` | the usual weather, the forecast controller's memory, how good such forecasts are |
| `run_controllers.py`, `check_first_trial.py`, `final_test.py` | whole-year run, regression check, test weeks |
| `crossfit_forecast.py`, `crossfit_learned.py`, `summarise_learning.py` | cross-fitted evaluation on the training weeks, pooled tables |
| `figures.py` | result figures of Part A |
| `forecast.py` | Part B: the forecast with a timing error, the route search on it, the check of a forecast against what happened |
| `trust.py` | Part B: rating of the candidate edges, the evidence, the controllers, the two trust networks |
| `make_trust_dataset.py`, `make_trust_outcomes.py`, `train_trust.py` | Part B: the two kinds of training data and the training |
| `run_forecast.py`, `select_trust.py`, `forecast_tables.py`, `forecast_results.py` | Part B: closed-loop runs for every sigma, choices on the validation weeks, tables, figures |
| `../website/` | the one-page website: `export_site_data.py`, `build_site.py`, `template.html`, `page.js`, a jsdom test in `test_page.js` |
| `poster_figures.py`, `collect_results.py`, `results/` | figures for the poster; versioned copies of the small result files |
| `tests/` | planner against SciPy and against VISIR's stored routes; the rollout against the MPC voyage; `lam` = 0 equals MPC; no input depends on the future; Part B: a perfect forecast gives the oracle route, trust 0 and 1 are the two MPCs, the directed search equals the plain one, the first trial's voyages are reproduced |
| `split.csv` | departure -> train / val / test (whole weeks), copied from the first trial |
