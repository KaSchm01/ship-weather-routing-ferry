# Trusting the wave forecast: ship weather routing under forecast uncertainty

IFT6162 course project (reinforcement learning for optimal control).
Team: Vishwa Anilkumar Kachhadiya, Rafael Almeida Albuquerque, Karolina Schmidt.

**Website:** `website/index.html` (published with GitHub Pages; see below).

## Question

VISIR-2 ([Mannarini et al., 2024](https://gmd.copernicus.org/articles/17/4355/2024/)) plans a ship's
least-CO₂ route assuming the weather is known. We add forecast uncertainty and ask which kind of
learning helps a ferry use an imperfect forecast: learning a routing policy (tabular Q-learning) or
learning how far to trust the forecast (a forecast-error model) and planning with VISIR's own solver.

## Result (100 held-out scenarios per forecast skill; CO₂ saved versus the original VISIR route)

| Method | Skill 0.0 | Skill 0.7 | Skill 1.0 |
|---|---:|---:|---:|
| VISIR + learned forecast-error model | 0.0% | +6.5% | +12.0% |
| VISIR on the raw forecast | −5.2% | +6.1% | +11.1% |
| Q-learning, untrained | −3.4% | +3.8% | +7.6% |
| Q-learning, trained (3 seeds) | −3.1% | +2.6% | +5.5% |
| Perfect foresight (bound) | +11.8% | +11.8% | +12.0% |

All methods arrived within the 50-hour limit in every voyage. Full table with paired 95% intervals:
`results/final_table.csv`; figure: `results/results_figure.png`.

## Setup

- Route: Bari → Igoumenitsa, 125 m ferry, departure 17 Feb 2026 03:00 UTC, waves only
  (VISIR-2 v7 quick-run inputs, Copernicus Mediterranean wave fields).
- Graph: 2,604 nodes / 104,538 edges; RL trains on a 407-node corridor around the VISIR route.
- Uncertainty: synthetic, at the edge-cost level. Each scenario draws a forecast and a hidden
  realization (log-normal, AR(1) in time). `forecast_skill` sets how well the forecast error predicts
  the realized error; the realized error's size is fixed. Not calibrated to real forecast errors.

## Code

`project/forecast_rl/` is a package that plugs into VISIR-2 v7 (GPL-3.0; download it from the
paper's Zenodo record). Copy `project/` into the VISIR root and replace `_d_Tracce/MAIN_Tracce.py`
with `visir_patch/MAIN_Tracce.py` (adds an opt-in hook; VISIR's own routes are unchanged).

| File | Role |
|---|---|
| `uncertainty.py` | Forecast/realization scenario generator |
| `environment.py` | Episodic routing environment on the VISIR graph |
| `q_learning.py` | Tabular Q-learning agent |
| `baselines.py`, `reference_baselines.py` | VISIR nominal / forecast / perfect-foresight routes, learned error model, untrained agent |
| `run.py` | Training + held-out evaluation entry point |
| `traces.py` | Route traces for a grid of trust k (website figure) |
| `summarize_results.py` | Final paired table |
| `tests/` | 11 unit tests (`python -m pytest project/forecast_rl/tests -q`) |

Run (Anaconda Prompt, from the VISIR root, `visir-venv` environment):

```bat
set PYTHONPATH=%CD%
python _a_Grafi/MAIN_Grafi.py --job adri_ionian_grafo
python _b_Campi/MAIN_Campi.py --job adri_ionian_campi
set VISIR_FORECAST_RL=1
set VISIR_RL_EVAL_SCENARIOS=100
rem Q-learning: skills 0.0 / 0.7 / 1.0, seeds 2026 / 2027 / 2028
set VISIR_RL_MODE=train
set VISIR_RL_EPISODES=1000
set VISIR_RL_FORECAST_SKILL=0.7
set VISIR_RL_SEED=2026
python _d_Tracce/MAIN_Tracce.py --job adri_ionian_tracce_ITBRI_GRIGO
rem Reference methods + learned error model: once per skill
set VISIR_RL_MODE=baselines
python _d_Tracce/MAIN_Tracce.py --job adri_ionian_tracce_ITBRI_GRIGO
rem Route traces for the website: once per skill
set VISIR_RL_MODE=traces
python _d_Tracce/MAIN_Tracce.py --job adri_ionian_tracce_ITBRI_GRIGO
python -m project.forecast_rl.summarize_results <forecast_rl output folder>
```

## Checks

With the uncertainty switched off (`VISIR_RL_FORECAST_SIGMA=0`, `VISIR_RL_REALIZATION_SIGMA=0`) the evaluator reproduces VISIR-2's own least-CO₂ route: 17.477 t, 23.047 h. Trust k = 0 returns the original route in every exported trace. Perfect foresight beat every other controller in 2,998 of 3,000 paired voyages (the 2 exceptions, at most 0.03 t, come from VISIR's approximate time-dependent Dijkstra).

## Website

One-time: Settings → Pages → Build and deployment → Source: **GitHub Actions**. Every push to
`main` that changes `website/` then publishes it at `https://<user>.github.io/<repository>/`.

## Limitations

Synthetic, cost-level forecast errors; one route, one departure, waves only; the forecast is
fixed at departure (no in-voyage updates). The error model has the same form as the error
generator, so its fit at skill 1 is a best case.
