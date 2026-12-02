# Trusting the forecast: sailboat weather routing with a forecast of unknown quality

IFT6162 course project (reinforcement learning for optimal control).
Team: Vishwa Anilkumar Kachhadiya, Rafael Almeida Albuquerque, Karolina Schmidt.

**Website:** `website/index.html` (published with GitHub Pages; see below).

## Question

VISIR-2 ([Mannarini et al., 2024](https://gmd.copernicus.org/articles/17/4355/2024/)) plans a ship's
route assuming the weather of the whole voyage is known. A boat at sea knows the weather up to now and
holds a forecast whose quality nobody tells it. We close the loop (re-plan at every waypoint) and ask
what should be learned: the boat rates every candidate leg twice, once as if the present weather stays
and once as if the forecast comes true, and a small network learns how far to trust the forecast.

## Result (110 held-out voyages per forecast quality; sailing time saved versus the route planned in port)

| Method | σ 0.25 | 0.5 | 1 | 2 | 4 | 8 | All |
|---|---:|---:|---:|---:|---:|---:|---:|
| Re-planning with learned trust | +5.4% | +4.9% | +4.2% | +3.7% | +3.3% | +3.1% | +4.1% |
| Re-planning, fixed trust 0.75 (chosen on validation) | +5.4% | +4.9% | +4.2% | +3.3% | +2.4% | +1.4% | +3.6% |
| Re-planning on the raw forecast (trust 1) | +5.5% | +4.9% | +4.0% | +2.6% | +0.9% | −1.0% | +2.8% |
| Re-planning without forecast (trust 0) | +2.7% | +2.7% | +2.7% | +2.7% | +2.7% | +2.7% | +2.7% |
| Route planned in port on the forecast | +3.3% | +2.3% | +1.1% | −0.3% | −1.6% | −2.1% | +0.4% |
| Perfect foresight (bound) | +6.3% | +6.3% | +6.3% | +6.3% | +6.3% | +6.3% | +6.3% |

σ is the forecast's timing error (0.25 good, 1 poor, 8 useless); the boat is never told it. The route
planned in port takes 42.7 h on average. Over all forecast qualities the learned trust is ahead of the
trust fixed in advance (0.75) by 0.52 [0.33, 0.71] points, of the fixed trust that turned out best on the
test voyages (0.5) by 0.22 [0.08, 0.34] points, and of the raw forecast by 1.29 [1.05, 1.53] points
(95% intervals, departure days resampled). It is level with a reference that is told σ (+0.02 [-0.12, 0.14]).
Every method reached port in every voyage. Full table: `results/final_table.csv`; per voyage:
`results/per_voyage.csv`; figure: `results/results_figure.png`.

## Setup

- Route: Monemvasia ↔ Marmaris (Aegean Sea), First 36.7 sailboat, one departure per day of 2022 in each
  direction, least sailing time. VISIR-2 graph: 2,874 nodes / 156,162 legs; leg sailing times for every
  half hour of the following 60 hours (currents, wind, leeway); a leg is closed when the wind does not
  allow that heading.
- Forecast: simulated, re-issued every 6 hours. It is real weather shown at the wrong time: what is
  forecast for h hours ahead arrives about σ × h hours early or late, with a timing error that varies
  smoothly over the sea. Every voyage is sailed with σ = 0.25, 0.5, 1, 2, 4, 8.
- Data split: whole weeks into training, validation and test. The trust network (10 inputs, 1,441
  weights) is trained on 130 training departures; every choice is made on the validation weeks; the
  55 test departures (110 voyages) were sailed once. Fixed trusts 0.25, 0.5 and 0.9 were sailed on the
  test voyages afterwards for the website's slider only.

## Code

`value_mpc/` is a package that runs inside a VISIR-2 folder (GPL-3.0) on graphs and leg sailing times
exported from VISIR-2 for every departure (see `value_mpc/README.md`, which also documents the
experiment without forecast). Copy `value_mpc/` into the VISIR-2 root.

| File | Role |
|---|---|
| `value_mpc/forecast.py` | The forecast with a timing error, route search on it, check of a forecast against what happened |
| `value_mpc/trust.py` | Rating of candidate legs, the evidence, the controllers, the trust networks |
| `value_mpc/simulate.py`, `planner.py`, `data.py` | Closed-loop simulator (no look-ahead), compiled route searches, data access |
| `value_mpc/make_trust_dataset.py`, `make_trust_outcomes.py`, `train_trust.py` | Training data from the solver and training |
| `value_mpc/run_forecast.py`, `select_trust.py`, `forecast_tables.py` | Closed-loop runs for every σ, choices on validation weeks, tables |
| `value_mpc/tests/` | 60 unit tests (`python -m pytest value_mpc/tests`) |
| `website/export_site_data.py`, `build_site.py`, `template.html`, `page.js` | Result tables and the website |

Run (from the VISIR-2 root, Python 3.11 with numpy, scipy, pandas, pyarrow, pyyaml, numba, torch, pytest):

```bash
python -m pytest value_mpc/tests
python value_mpc/make_trust_outcomes.py --limit 130 --workers 7
python value_mpc/make_trust_dataset.py --name hindsight --limit 130 --workers 7
python value_mpc/train_trust.py --name trust_outcome --data outcomes --loss outcome
python value_mpc/train_trust.py --name trust_hindsight --data hindsight --loss value
python value_mpc/run_forecast.py --name val --split val --controllers mpc_forecast forecast_plan \
    trust:0.25 trust:0.5 trust:0.75 trust:0.9 skill \
    learned:runs/models/trust_outcome.pt learned:runs/models/trust_hindsight.pt
python value_mpc/select_trust.py --runs val
python value_mpc/run_forecast.py --name test --split test --controllers mpc_forecast forecast_plan \
    trust:0.75 skill told learned:runs/models/trust_hindsight.pt learned:runs/models/trust_outcome.pt
python value_mpc/run_forecast.py --name test_slider --split test --controllers trust:0.25 trust:0.5 trust:0.9
```

Tables and website (from this repository):

```bash
python website/export_site_data.py --visir <path to the VISIR-2 folder>   # results/*.csv, results/site_data.json
python website/build_site.py                                              # website/index.html
node website/test_page.js website/index.html                              # optional: runs the page in jsdom
```

## Checks

The route search returns VISIR-2's own stored routes, and trust 0 and trust 1 are exactly the two plain
re-planning controllers (unit tests). Controllers see the weather only through an object that raises an
error when asked for a later weather map. For the website every stored route (8,580) was sailed again
through the true weather: the largest difference in sailing time is 0.0000 h. Perfect foresight was
beaten in 31 of 7,920 paired voyages, by at most 0.09 h, because VISIR's time-dependent search is not
exactly optimal where legs open later. All of these are in `results/checks.json`.

## Website

One-time: Settings → Pages → Build and deployment → Source: **GitHub Actions**. Every push to
`main` that changes `website/` then publishes it at `https://<user>.github.io/<repository>/`.

## Limitations

The forecast error is simulated and is a timing error only; real forecasts also get the strength and
the place of the weather wrong. One route, one vessel, one year, sailing time as the cost. Half of the
training departures were used and each network was trained once. With a good forecast the learned
trust is no better than taking the forecast at face value; its value is being near the best at every
forecast quality. On single voyages it can lose: at σ = 8 it was slower than the route planned in port
on 19 of 110 voyages.
