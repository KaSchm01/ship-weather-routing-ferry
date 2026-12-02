"""Build the one-page website from the exported results.

    python website/build_site.py            # website/template.html + website/page.js + results/site_data.json -> website/index.html

Every number in the text of the page is filled in here from results/site_data.json; nothing is typed by hand.
"""
import json, re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "results").exists() else HERE


def main(data_file=None, out=None):
    default = HERE.parents[1] / "results" / "sailboat" / "site_data.json"  # combined repository layout
    data = json.loads(Path(data_file or (default if default.exists() else ROOT / "results" / "site_data.json")).read_text())
    land = json.loads((HERE / "land_aegean.json").read_text())
    S = {(r["s"], r["p"]): r for r in data["summary"]}
    f, c = data["facts"], data["facts"]["checks"]
    pct = lambda p, s="all": S[(s, p)]["pct"]
    def r(x, d=1):                      # rounds like JavaScript's toFixed, which formats the same numbers in the charts and table
        return str(Decimal(float(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
    L, RAW, FIX, M0, PLAN, PF = "learned:trust_hindsight", "mpc_forecast", "trust_0.75", "mpc_persistence", "forecast_plan", "oracle"
    assert pct(RAW, "8") < 0 and pct(PLAN, "8") < 0, "the text says both are slower than the port plan at sigma = 8"
    assert pct(L) > pct(FIX) > 0 and pct(L) > pct(RAW) and c["learned_ahead_pp"][FIX][1] > 0
    assert all(S[(s, L)]["pct"] > 0 for s in data["noises"])
    assert abs(pct(L, "8") - pct(M0)) < 1.0 and abs(pct(L, "0.25") - pct(RAW, "0.25")) < 0.5
    lead = c["learned_ahead_pp"]
    sgn = lambda x: ("+" if x > 0 else "−" if x < 0 else "") + r(abs(x), 2)
    BEST = c["best_fixed_trust_on_test"]
    assert all(v[1] > 0 for k, v in lead.items() if k.startswith("trust_0")), "the lede says: ahead of every fixed trust"
    assert lead["trust_told_sigma"][1] < 0 < lead["trust_told_sigma"][2], "the lede says: level with the reference told sigma"
    F = {"learned_all": r(pct(L)), "raw_all": r(pct(RAW)), "mpc0_all": r(pct(M0)), "pf_all": r(pct(PF)),
         "raw_025": r(pct(RAW, '0.25')), "learned_025": r(pct(L, '0.25')), "learned_8": r(pct(L, '8')),
         "raw_8_abs": r(-pct(RAW, '8')), "plan_8_abs": r(-pct(PLAN, '8')),
         "learned_share": r(100 * pct(L) / pct(PF), 0),
         "lead_fixed": r(lead[FIX][0], 2), "lead_fixed_lo": r(lead[FIX][1], 2), "lead_fixed_hi": r(lead[FIX][2], 2),
         "lead_raw": r(lead[RAW][0], 2), "lead_raw_lo": r(lead[RAW][1], 2), "lead_raw_hi": r(lead[RAW][2], 2),
         "best_w": f"{BEST:g}", "lead_best": r(lead[f"trust_{BEST:g}"][0], 2), "lead_best_lo": r(lead[f"trust_{BEST:g}"][1], 2), "lead_best_hi": r(lead[f"trust_{BEST:g}"][2], 2),
         "lead_told": sgn(lead["trust_told_sigma"][0]), "lead_told_lo": sgn(lead["trust_told_sigma"][1]), "lead_told_hi": sgn(lead["trust_told_sigma"][2]),
         "learned_worse_8": str(c["learned_worse_than_port_plan_by_sigma"]["8"]),
         "w_good": r(f['mean_trust']['0.25'], 2), "w_mid": r(f['mean_trust']['1'], 2), "w_bad": r(f['mean_trust']['8'], 2),
         "n_voyages": str(f["n_voyages"]), "n_departures": str(f["n_departures"]), "n_sigma": str(f["n_sigma"]),
         "n_rows": f"{c['replay_routes']:,}", "replay_routes": f"{c['replay_routes']:,}", "replay_diff": f"{c['replay_max_abs_diff_h']:.4f}",
         "oracle_beaten": str(c["oracle_beaten_pairs"]), "oracle_pairs": f"{c['oracle_pairs']:,}", "oracle_worst": f"{c['oracle_beaten_worst_h']:.2f}",
         "base_hours": r(f['base_hours']), "oracle_hours": r(f['oracle_hours']), "base_nm": r(f['base_nm'], 0),
         "nodes": f"{f['nodes']:,}", "edges": f"{f['edges']:,}", "fixed_w": "0.75"}
    page = (HERE / "template.html").read_text(encoding="utf-8")
    for key, value in F.items():
        page = page.replace("{{" + key + "}}", value)
    left = re.findall(r"\{\{\w+\}\}", page)
    assert not left, left
    script = (HERE / "page.js").read_text(encoding="utf-8")
    script = script.replace("/*DATA*/", json.dumps({k: data[k] for k in ("summary", "scen", "labels", "noises", "tr")}, separators=(",", ":")))
    script = script.replace("/*LAND*/", json.dumps(land, separators=(",", ":")))
    page = page.replace("/*SCRIPT*/", script)
    target = Path(out or HERE / "index.html"); target.write_text(page, encoding="utf-8")
    print(target, target.stat().st_size // 1024, "KB")
    return F


if __name__ == "__main__":
    main()
