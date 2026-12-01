# Forecast-uncertainty routing experiment

This package is an experimental layer around VISIR-2 v7. It is designed to consume a VISIR `MultiDiGraph` whose edges contain the time-indexed `time` and `CO2t` arrays created by `_c_Pesi/makeWeightedGraph.py`. It does not change VISIR's published route solver.

## Scope and assumptions

The first version perturbs the computed edge travel-time and CO2 forecasts, rather than modifying raw NetCDF wave fields. This is a transparent cost-space proxy for forecast error and is useful for testing the control loop. It is **not** a calibrated meteorological forecast-error model. The `forecast_skill` parameter controls the correlation between standardized forecast and realization log-errors while holding the marginal realization uncertainty fixed. A stronger final study should estimate wave-height and direction errors from forecast-versus-analysis data and propagate those perturbations through the ferry response model.

The quick-run graph's eastern bound has been extended to 21.9° E so Patras (21.7277° E) falls inside the modeled region. Build the graph and process the wave fields from scratch in this copy before routing; do not reuse graph or field products from the original 21.5° E extent.

The graph's existing edges already encode navigability, so selecting only outgoing edges enforces the graph's land and bathymetry constraints. An arrival horizon is an additional constraint. This abstraction does not model collision avoidance or detailed ship dynamics.

## Planned experiment

The package is hooked into `_d_Tracce/MAIN_Tracce.py` behind an opt-in environment variable. With VISIR's Conda environment active and the repository root on `PYTHONPATH`, run the standard Tracce job with:

```powershell
$env:VISIR_FORECAST_RL = "1"
$env:VISIR_RL_EPISODES = "1000"
$env:VISIR_RL_EVAL_SCENARIOS = "100"
python _d_Tracce/MAIN_Tracce.py --job adri_ionian_tracce_ITBRI_GRIGO
```

The standard VISIR least-distance, least-time, and least-CO2 runs still execute first. The added run narrows learning to a one-edge neighborhood around VISIR's nominal route and prints progress every 5% of training. The Q-learning exploration rate decays by 0.999 per episode (minimum 0.03). The latest run is written to `forecast_rl/summary.csv`; short per-run snapshots such as `sum_s000_2026.csv` and `held_s000_2026.csv` preserve results by forecast skill and training seed without creating long Windows paths. The uncertainty settings can be changed with `VISIR_RL_FORECAST_SIGMA`, `VISIR_RL_REALIZATION_SIGMA`, `VISIR_RL_TEMPORAL_CORRELATION`, and `VISIR_RL_FORECAST_SKILL`. Set `VISIR_FORECAST_RL` back to `0` (or remove it) to run unmodified routing behavior.

The experiment compares the learned policy directly with VISIR's nominal least-CO2 route on the same held-out seeds. There is no VISIR fallback in the learned policy. Training scenarios use a separate seed range, and the evaluation seed range stays fixed when the episode count changes. This makes results across training lengths comparable without leaking evaluation scenarios into training. The learned controller is trained in a one-edge corridor around the nominal route. A topology-based distance reward helps it discover complete voyages. Unseen state-action values start from a cached shortest nominal CO2 cost-to-go estimate for the current time slice, rather than an arbitrary zero or average-edge guess; forecast cost deviations can still change the action choice, and learning updates these values with experience. This is a heuristic prior, not a hard-coded VISIR route or a fallback. The environment forbids revisiting a graph node during one voyage to reduce unproductive loops. This is a simplifying assumption: routes that deliberately revisit a node to exploit time-varying conditions cannot be represented. Missing the arrival limit has a 10,000-point reward penalty (100 tonnes at the current reward scale).

`held_out_results.csv` and `summary.csv` report only `learned` and `nominal_visir`. Realized costs are used for both policies' evaluation metrics. Treat arrival rate as a hard performance measure alongside emissions; a lower-emission partial voyage is not a successful improvement.

The loop restriction and failure penalty are prototype choices, not universal routing rules. When interpreting results, report both emissions and arrival rate, and note the loop-free-route assumption.

## Next validation steps

1. Reproduce the unperturbed VISIR output first.
2. Check that the selected source and target nodes match the route namelist, and that the time grid is in hours as expected by the graph solver.
3. Train on one set of seeds and report only held-out evaluation seeds.
4. Check arrival rate and constraint failures alongside emissions; lower CO2 with frequent missed arrivals is not an improvement.
5. Replace the provisional cost-space error model with wave-field perturbations calibrated from forecast-versus-analysis data if that data can be obtained within the project scope.

No policy results should be reported until the route reproduction, unit checks, and held-out evaluation are complete. The current implementation is a scaffold for the experiment and still needs validation and interpretation before its outputs can support a scientific claim.
