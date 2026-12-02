"""Collect the numbers and route traces of the project website from the closed-loop runs of value_mpc.

    python website/export_site_data.py --visir /path/to/VISIR-Project [--out results]

Reads (nothing is written to the VISIR folder):
    value_mpc/runs/forecast/test.parquet          every controller on the held-out test weeks (run_forecast.py --name test)
    value_mpc/runs/forecast/test_slider.parquet   the extra fixed trusts 0.25, 0.5, 0.9 on the same voyages (display only)
    data/rl_adapted/<graph>/                      node positions, edge list and the true edge sailing times

Writes: results/final_table.csv, results/per_voyage.csv, results/checks.json, results/site_data.json.
Every stored route is sailed again through the true weather here; the sailing time must come out the same.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

GRAPH = "data/rl_adapted/Aegean_nu05_inv015_T06"
WEIGHTS = "unige_First_367__P000__Fcu-wi-le"
BASE, ORACLE, LEARNED = "replan_when_blocked", "oracle", "learned:trust_hindsight"
TRUST = {0.0: "mpc_persistence", 0.25: "trust_0.25", 0.5: "trust_0.5", 0.75: "trust_0.75", 0.9: "trust_0.9", 1.0: "mpc_forecast"}
METHODS = [ORACLE, LEARNED, "learned:trust_outcome", "trust_told_sigma", "trust_by_skill", "trust_0.75", "mpc_forecast",
           "mpc_persistence", "forecast_plan", BASE]
PORT = {"GRMON": "Monemvasia", "TRMRM": "Marmaris"}
VOYAGE = ["atd", "start", "arrival"]
N_TRACED = 20


def bootstrap(per_voyage, n=2000, seed=0):
    """95 % interval of the mean of `per_voyage` (a Series indexed by atd, ...): departures are resampled."""
    dep = per_voyage.groupby(level="atd").agg(["sum", "count"])
    picks = np.random.default_rng(seed).integers(0, len(dep), size=(n, len(dep)))
    means = dep["sum"].values[picks].sum(1) / dep["count"].values[picks].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--visir", required=True); ap.add_argument("--out", default="results")
    a = ap.parse_args(); V = Path(a.visir); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs = V / "value_mpc/runs/forecast"
    res = pd.read_parquet(runs / "test.parquet")
    checks = {}
    slider = runs / "test_slider.parquet"
    if slider.exists():
        extra = pd.read_parquet(slider)
        both = extra.merge(res, on=["method", "noise"] + VOYAGE, suffixes=("", "_first"))     # controllers sailed in both runs
        checks["rerun_controllers_max_abs_diff_h"] = float((both.time_h - both.time_h_first).abs().max())
        checks["rerun_controllers_rows"] = int(len(both))
        res = pd.concat([res, extra[~extra.method.isin(res.method.unique())]], ignore_index=True)
    trusts = [w for w, m in TRUST.items() if m in set(res.method)]
    noises = sorted(res.noise.unique())
    assert res.reached_port.all() and res.time_h.notna().all()

    # ---- graph and exact replay of every stored route through the true weather
    g = V / GRAPH / "graph"
    nodes = np.load(g / "node_location.npz"); edges = np.load(g / "edges.npy"); length = np.load(g / "edgeLengths.npz")["edges_lengths"]
    lonlat = {int(n): (round(float(lo), 4), round(float(la), 4)) for n, lo, la in zip(nodes["node"], nodes["lon"], nodes["lat"])}
    edge_of = {(int(u), int(v)): i for i, (u, v) in enumerate(edges)}
    assert len(edge_of) == len(edges)
    res["t_nodes"] = None; res["nm"] = np.nan
    worst = 0.0
    for atd, part in res.groupby("atd"):
        with np.load(V / GRAPH / "weights" / WEIGHTS / f"{atd}.npz") as z:
            time_h = z["time_h"]; dtau = float(json.loads(str(z["meta"]))["Dtau_min"])
        last = time_h.shape[1] - 1
        for i, row in part.iterrows():
            path = [int(x) for x in row.path_visir_ids.split()]; t = 0.0; ts = [0.0]; nm = 0.0
            for u, v in zip(path[:-1], path[1:]):
                e = edge_of[(u, v)]; t += float(time_h[e, min(int((60.0 * t) // dtau), last)]); ts.append(t); nm += float(length[e])
            worst = max(worst, abs(t - row.time_h)); res.at[i, "t_nodes"] = ts; res.at[i, "nm"] = nm
    checks["replay_max_abs_diff_h"] = worst; checks["replay_routes"] = int(len(res))
    assert worst < 1e-3, worst

    # ---- per-voyage table and savings against the route planned in port
    wide = res.pivot_table(index=VOYAGE + ["noise"], columns="method", values="time_h")
    save = 100.0 * (wide[BASE].values[:, None] - wide.values) / wide[BASE].values[:, None]
    save = pd.DataFrame(save, index=wide.index, columns=wide.columns)
    above = 100.0 * wide.div(wide[ORACLE], axis=0) - 100.0
    wide.reset_index().to_csv(out / "per_voyage.csv", index=False)
    rows = []
    for m in [x for x in METHODS + [TRUST[w] for w in trusts] if x in wide.columns]:
        if any(r["method"] == m for r in rows): continue
        for label, sel in [(f"{s:g}", save.index.get_level_values("noise") == s) for s in noises] + [("all", np.ones(len(save), bool))]:
            s = save.loc[sel, m]; lo, hi = bootstrap(s)
            rows.append({"method": m, "sigma": label, "voyages": int(sel.sum()), "mean_hours": float(wide.loc[sel, m].mean()),
                         "saved_vs_port_plan_pct": float(s.mean()), "ci95_low": lo, "ci95_high": hi,
                         "above_perfect_foresight_pct": float(above.loc[sel, m].mean()),
                         "voyages_faster_than_port_plan": int((s > 1e-9).sum()), "voyages_slower": int((s < -1e-9).sum()),
                         "reached_port": float(res[res.method == m].reached_port.mean())})
    table = pd.DataFrame(rows); table.to_csv(out / "final_table.csv", index=False)
    gap = wide.drop(columns=ORACLE).sub(wide[ORACLE], axis=0)
    checks["oracle_beaten_pairs"] = int((gap < -1e-9).values.sum()); checks["oracle_pairs"] = int(gap.size)
    checks["oracle_beaten_worst_h"] = float(-gap.values.min()) if (gap.values < 0).any() else 0.0
    lead = -save.sub(save[LEARNED], axis=0)                      # how far the learned trust is ahead, in points
    others = ["mpc_forecast", "mpc_persistence", "forecast_plan", "trust_told_sigma"] + [TRUST[w] for w in trusts if 0 < w < 1]
    checks["learned_ahead_pp"] = {m: [float(lead[m].mean()), *bootstrap(lead[m])] for m in others}
    fixed = {w: float(save[TRUST[w]].mean()) for w in trusts}                # every fixed trust, mean over all sigmas
    checks["fixed_trust_saved_pct"] = {f"{w:g}": v for w, v in fixed.items()}
    checks["best_fixed_trust_on_test"] = max(fixed, key=fixed.get)          # known only in hindsight; 0.75 was chosen on the validation weeks
    checks["learned_worse_than_port_plan_by_sigma"] = {f"{s:g}": int((save.xs(s, level="noise")[LEARNED] < -1e-9).sum()) for s in noises}
    json.dump(checks, open(out / "checks.json", "w"), indent=1)

    # ---- data of the page
    T = table.set_index(["method", "sigma"])
    summary = [{"s": sg, "p": m, "h": round(T.loc[(m, sg), "mean_hours"], 2), "pct": round(T.loc[(m, sg), "saved_vs_port_plan_pct"], 4),
                "lo": round(T.loc[(m, sg), "ci95_low"], 4), "hi": round(T.loc[(m, sg), "ci95_high"], 4),
                "ab": round(T.loc[(m, sg), "above_perfect_foresight_pct"], 2), "arr": T.loc[(m, sg), "reached_port"]}
               for m in table.method.unique() for sg in table.sigma.unique()]
    scen = {f"{s:g}": {m: [round(float(x), 2) for x in save.xs(s, level="noise")[m]] for m in save.columns} for s in noises}
    voyages = save.xs(noises[0], level="noise").index
    labels = [f"{pd.to_datetime(atd[:8]).strftime('%-d %b %Y')} · {PORT[a]} → {PORT[b]}" for atd, a, b in voyages]
    mean_trust = {f"{s:g}": round(float(res[(res.method == LEARNED) & (res.noise == s)].mean_trust.mean()), 3) for s in noises}

    atds = sorted(res.atd.unique()); pick = [atds[int(round(i))] for i in np.linspace(0, len(atds) - 1, N_TRACED // 2)]
    key = res.set_index(["method", "noise"] + VOYAGE)
    used = set()
    def trace(method, s, v, with_trust=False):
        r = key.loc[(method, s) + v]; path = [int(x) for x in r.path_visir_ids.split()]; used.update(path)
        e = {"path": path, "t": [round(x, 2) for x in r.t_nodes], "hours": round(float(r.time_h), 2), "nm": round(float(r.nm), 1)}
        if with_trust: e["w"] = [float(x) for x in r.trusts.split()]; e["mw"] = round(float(r.mean_trust), 2)
        return e
    traced = []
    for atd in pick:
        for a, b in [("GRMON", "TRMRM"), ("TRMRM", "GRMON")]:
            v = (atd, a, b)
            item = {"label": f"{pd.to_datetime(atd[:8]).strftime('%-d %b %Y')} · {PORT[a]} → {PORT[b]}", "from": PORT[a], "to": PORT[b],
                    "base": trace(BASE, noises[0], v), "perfect": trace(ORACLE, noises[0], v), "s": {}}
            for s in noises:
                item["s"][f"{s:g}"] = {"learned": trace(LEARNED, s, v, True), "plan": trace("forecast_plan", s, v),
                                       "k": {f"{w:g}": trace(TRUST[w], s if w > 0 else noises[0], v) for w in trusts}}
            traced.append(item)
    tr = {"sig": {f"{s:g}": {"curve": {f"{w:g}": round(float(save.xs(s, level="noise")[TRUST[w]].mean()), 4) for w in trusts},
                             "learned_w": mean_trust[f"{s:g}"], "learned_pct": round(float(save.xs(s, level="noise")[LEARNED].mean()), 4),
                             "pf": round(float(save.xs(s, level="noise")[ORACLE].mean()), 4)} for s in noises},
          "voy": traced, "coords": {str(n): lonlat[n] for n in sorted(used)}, "grid": trusts,
          "ports": {PORT[c]: lonlat[n] for c, n in [("GRMON", 1863), ("TRMRM", 2102)]}}
    facts = {"n_voyages": int(len(voyages)), "n_departures": int(res.atd.nunique()), "n_sigma": len(noises), "nodes": int(len(nodes["node"])),
             "edges": int(len(edges)), "base_hours": round(float(wide[BASE].mean()), 1), "oracle_hours": round(float(wide[ORACLE].mean()), 1),
             "base_nm": round(float(res[res.method == BASE].nm.mean()), 0), "trusts": trusts, "mean_trust": mean_trust, "checks": checks}
    json.dump({"summary": summary, "scen": scen, "labels": labels, "noises": [f"{s:g}" for s in noises], "tr": tr, "facts": facts},
              open(out / "site_data.json", "w"), separators=(",", ":"))
    print(table[table.sigma == "all"][["method", "mean_hours", "saved_vs_port_plan_pct", "ci95_low", "ci95_high", "above_perfect_foresight_pct"]].round(2).to_string(index=False))
    print(json.dumps(checks, indent=1)); print("site_data.json", (out / "site_data.json").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
