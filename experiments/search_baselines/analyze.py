#!/usr/bin/env python
"""Genetic search vs. baselines.

    python experiments/search_baselines/analyze.py results/image_search

Pairs runs of each baseline with genetic-search runs of the same ROI and seed (and the same
vocabulary/generator/budget) and reports:
  * win rate, mean score difference with a percentile-bootstrap 95% CI over pairs, and a
    Wilcoxon signed-rank p-value, Holm-corrected over all tests in the table (the baselines, and
    with --per-roi also the ROIs);
  * the fraction of the budget the genetic search needs to reach the baseline's final best
    score (median, IQR) and the implied speed-up (1 / median).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import bootstrap_ci, by_roi_seed, holm, load_runs, print_table  # noqa: E402


def budget_to_match(history_genetic: np.ndarray, target: float) -> float:
    hit = np.flatnonzero(history_genetic >= target)
    return (hit[0] + 1) / len(history_genetic) if hit.size else 1.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", help="--out-dir of run_image_search.py")
    p.add_argument("--per-roi", action="store_true", help="one test per baseline and ROI instead of pooling ROIs")
    a = p.parse_args()

    conditions: dict[str, dict] = {}
    for d in sorted(Path(a.root).iterdir()):
        if d.is_dir():
            algo, rest = d.name.split("__", 1)
            conditions.setdefault(rest, {})[algo] = by_roi_seed(load_runs(d))

    for rest, algos in conditions.items():
        if "genetic" not in algos:
            continue
        print(f"\n## {rest}")
        rows_score, rows_budget = [], []
        for algo, runs in algos.items():
            if algo == "genetic":
                continue
            common_keys = sorted(set(runs) & set(algos["genetic"]))
            groups = ({roi: [k for k in common_keys if k[0] == roi] for roi in dict.fromkeys(k[0] for k in common_keys)}
                      if a.per_roi else {"all": common_keys})
            for roi, keys in groups.items():
                if keys:
                    score_row, budget_row = compare(algos["genetic"], runs, keys)
                    tag = dict(baseline=algo, roi=roi) if a.per_roi else dict(baseline=algo)
                    rows_score.append(tag | score_row)
                    rows_budget.append(tag | budget_row)
        for row, p_adj in zip(rows_score, holm([r["p"] for r in rows_score])):
            row["p_holm"] = p_adj
        print_table(rows_score)
        print()
        print_table(rows_budget)


def compare(genetic: dict, runs: dict, keys: list) -> tuple[dict, dict]:
    g = np.array([genetic[k]["score"] for k in keys])
    b = np.array([runs[k]["score"] for k in keys])
    d = g - b
    lo, hi = bootstrap_ci(d)
    score_row = dict(n=len(keys), won_by_genetic=f"{np.mean(d > 0):.0%}", delta=float(d.mean()),
                     ci=f"[{lo:+.3f}, {hi:+.3f}]", p=float(wilcoxon(d).pvalue) if np.any(d) else 1.0)
    frac = np.array([budget_to_match(np.load(genetic[k]["dir"] / "history_best.npy"), runs[k]["score"])
                     for k in keys])
    q1, med, q3 = np.quantile(frac, [0.25, 0.5, 0.75])
    budget_row = dict(budget=f"{med:.0%}", iqr=f"[{q1:.0%}, {q3:.0%}]", speedup=f"{1 / med:.1f}x")
    return score_row, budget_row


if __name__ == "__main__":
    main()
