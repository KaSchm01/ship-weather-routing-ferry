# Learn what to trust, not how to act: ship weather routing with imperfect forecasts

IFT6162 course project (reinforcement learning for optimal control).
Team: Vishwa Anilkumar Kachhadiya, Rafael Almeida Albuquerque, Karolina Schmidt.

Two studies on top of VISIR-2 ([Mannarini et al., 2024](https://gmd.copernicus.org/articles/17/4355/2024/)),
which plans routes as if the weather were known. In both, learning **how far to trust an imperfect
forecast** beats both ignoring it and trusting it fully.

| | Study 1: ferry (`project/forecast_rl/`) | Study 2: sailboat (`value_mpc/`) |
|---|---|---|
| Vessel, route | 125 m Ro-Pax ferry, Bari → Igoumenitsa, one departure | First 36.7 sailboat, Monemvasia ↔ Marmaris, every day of 2022 |
| Cost | CO₂ | sailing time |
| Control | route planned once in port | re-planned at every node (MPC) |
| Learned | trust k, regression from 10 past voyages | trust w, network fed with how well the forecast has verified |
| Main result | +6.5% CO₂ vs original VISIR at skill 0.7; never worse | +4.1% time vs route planned in port; level with a reference told the forecast quality |

## Website

`website/index.html` is the landing page with both studies; `website/ferry/` and `website/sailboat/`
hold each study's interactive page. Published with GitHub Pages from `main`
(Settings → Pages → Source: **GitHub Actions**).

- Ferry page: built from `results/ferry/` (see Study 1 below).
- Sailboat page: `python website/sailboat/build_site.py` (reads `results/sailboat/site_data.json`;
  produced by `website/sailboat/export_site_data.py --out results/sailboat`).

---

# Study 1: ferry, planned in port

### Question

VISIR-2 ([Mannarini et al., 2024](https://gmd.copernicus.org/articles/17/4355/2024/)) plans a ship's
least-CO₂ route assuming the weather is known. We add forecast uncertainty and ask which kind of
learning helps a ferry use an imperfect forecast: learning a routing policy (tabular Q-learning) or
learning how far to trust the forecast (a forecast-error model) and planning with VISIR's own solver.

### Result (100 held-out scenarios per forecast skill; CO₂ saved versus the original VISIR route)

| Method | Skill 0.0 | Skill 0.7 | Skill 1.0 |
|---|---:|---:|---:|
| VISIR + learned forecast-error model | 0.0% | +6.5% | +12.0% |
| VISIR on the raw forecast | −5.2% | +6.1% | +11.1% |
| Q-learning, untrained | −3.4% | +3.8% | +7.6% |
| Q-learning, trained (3 seeds) | −3.1% | +2.6% | +5.5% |
| Perfect foresight (bound) | +11.8% | +11.8% | +12.0% |

All methods arrived within the 50-hour limit in every voyage. Full table with paired 95% intervals:
`results/ferry/final_table.csv`; figure: `results/ferry/results_figure.png`.

### Setup

- Route: Bari → Igoumenitsa, 125 m ferry, departure 17 Feb 2026 03:00 UTC, waves only
  (VISIR-2 v7 quick-run inputs, Copernicus Mediterranean wave fields).
- Graph: 2,604 nodes / 104,538 edges; RL trains on a 407-node corridor around the VISIR route.
- Uncertainty: synthetic, at the edge-cost level. Each scenario draws a forecast and a hidden
  realization (log-normal, AR(1) in time). `forecast_skill` sets how well the forecast error predicts
  the realized error; the realized error's size is fixed. Not calibrated to real forecast errors.

### Code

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

### Checks

With the uncertainty switched off (`VISIR_RL_FORECAST_SIGMA=0`, `VISIR_RL_REALIZATION_SIGMA=0`) the evaluator reproduces VISIR-2's own least-CO₂ route: 17.477 t, 23.047 h. Trust k = 0 returns the original route in every exported trace. Perfect foresight beat every other controller in 2,998 of 3,000 paired voyages (the 2 exceptions, at most 0.03 t, come from VISIR's approximate time-dependent Dijkstra).

### Limitations

Synthetic, cost-level forecast errors; one route, one departure, waves only; the forecast is
fixed at departure (no in-voyage updates). The error model has the same form as the error
generator, so its fit at skill 1 is a best case.

---

# Study 2: sailboat, re-planning at every node

Full description, results and commands: [`value_mpc/README.md`](value_mpc/README.md).
Summary tables for the website: `results/sailboat/` (`final_table.csv`, `per_voyage.csv`, `checks.json`).

Sailing time saved versus the route planned in port (110 held-out test voyages per forecast timing error σ):

| Method | σ 0.25 | 0.5 | 1 | 2 | 4 | 8 | All |
|---|---:|---:|---:|---:|---:|---:|---:|
| Re-planning with learned trust | +5.4% | +4.9% | +4.2% | +3.7% | +3.3% | +3.1% | +4.1% |
| Re-planning, fixed trust 0.75 | +5.4% | +4.9% | +4.2% | +3.3% | +2.4% | +1.4% | +3.6% |
| Re-planning on the raw forecast | +5.5% | +4.9% | +4.0% | +2.6% | +0.9% | −1.0% | +2.8% |
| Re-planning without forecast | +2.7% | +2.7% | +2.7% | +2.7% | +2.7% | +2.7% | +2.7% |
| Perfect foresight (bound) | +6.3% | +6.3% | +6.3% | +6.3% | +6.3% | +6.3% | +6.3% |
