"""Sail training voyages with every trust level and record what each level cost in the end.

    python value_mpc/make_trust_outcomes.py --name outcomes --limit 130

Every recorded voyage (departure, direction, error level sigma) is sailed once with each fixed
trust of trust.TRUST_LEVELS. Stored per departure:

    advantage[voyage, level]   cost of the whole voyage with that trust minus the cost with trust 0
                               (MPC with persistence), in per cent of the reference cost; a voyage
                               that does not reach the port counts as PENALTY
    evidence[state], voyage[state], level[state]
                               what the ship knew about the forecast's quality at every decision of
                               every one of these voyages (trust.EVIDENCE), which voyage it belongs
                               to and with which level it was sailed
    noise[voyage]              sigma (for tables only: the network never sees it)

The departures are taken in a random order, so that a part of them already covers all seasons.
Output: runs/trust_outcomes/<name>/<departure>.npz (finished departures are kept).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CONFIG, COST_KEY, DIRECTIONS, RUNS

import argparse
import multiprocessing as mp

import numpy as np

from data import Graph, departures
from simulate import Departure, sail
from trust import TRUST_LEVELS, TrustMPC

NOISES = CONFIG["forecast"]["noises"]
PENALTY = 20.0
_worker = {}


def record_departure(atd):
    if "graph" not in _worker:
        _worker["graph"] = Graph()
    departure = Departure(_worker["graph"], atd)
    advantage, noises, evidence, voyage_of, level_of = [], [], [], [], []
    for direction in DIRECTIONS:
        for noise in NOISES:
            costs, rows = [], []
            for trust in TRUST_LEVELS:
                controller = TrustMPC(trust, record=True)
                voyage = departure.voyage(direction, noise)
                costs.append(sail(controller, voyage)[COST_KEY])
                rows.append(np.array(controller.evidence_rows, dtype=np.float32).reshape(-1, 10))
            if not np.isfinite(costs[0]):                  # MPC with persistence does not arrive: nothing to compare with
                continue
            relative = 100.0 * (np.array(costs) - costs[0]) / voyage.reference_cost
            advantage.append(np.where(np.isfinite(relative), relative, PENALTY))
            noises.append(noise)
            for level, part in enumerate(rows):
                evidence.append(part)
                voyage_of.append(np.full(len(part), len(advantage) - 1))
                level_of.append(np.full(len(part), level))
    return atd, dict(advantage=np.array(advantage, np.float32), noise=np.array(noises),
                     evidence=np.concatenate(evidence), voyage=np.concatenate(voyage_of), level=np.concatenate(level_of))


def load_trust_outcomes(names, atds=None):
    """(evidence [state, :], target [state, level], noise [state], atd [state]) of the named folders."""
    evidence, target, noise, atd = [], [], [], []
    for name in names:
        for file in sorted((RUNS / "trust_outcomes" / name).glob("*.npz")):
            if atds is not None and file.stem not in atds:
                continue
            with np.load(file) as part:
                evidence.append(part["evidence"])
                target.append(part["advantage"][part["voyage"]])
                noise.append(part["noise"][part["voyage"]])
                atd.append(np.full(len(part["voyage"]), file.stem))
    return np.concatenate(evidence), np.concatenate(target), np.concatenate(noise), np.concatenate(atd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="outcomes")
    parser.add_argument("--split", default="train")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="only this many departures (in the random order)")
    args = parser.parse_args()
    folder = RUNS / "trust_outcomes" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    atds = departures(args.split)
    np.random.default_rng(0).shuffle(atds)
    todo = [atd for atd in atds[:args.limit] if not (folder / f"{atd}.npz").exists()]
    print(f"{args.name}: {len(todo)} departures to record", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, (atd, arrays) in enumerate(pool.imap_unordered(record_departure, todo)):
            np.savez_compressed(folder / f"{atd}.tmp.npz", **arrays)
            os.replace(folder / f"{atd}.tmp.npz", folder / f"{atd}.npz")
            if i % 10 == 0:
                print(f"  {i + 1}/{len(todo)}  {atd}  {len(arrays['voyage'])} states", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
