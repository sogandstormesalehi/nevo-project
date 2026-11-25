#!/usr/bin/env python
"""ROI-constrained vs. unconstrained search space.

    python scripts/run_nevo.py --rois FFA EBA pSTS MT --seeds 0-24 --out-dir results/constrained
    python scripts/run_nevo.py --rois FFA EBA pSTS MT --seeds 0-24 --out-dir results/unconstrained --unconstrained
    python experiments/search_space/compare_spaces.py results/constrained results/unconstrained

Reports per ROI the mean final score under each space, the relative change, a percentile-
bootstrap 95% CI of the relative change (resampling each condition's seeds independently),
and a Welch t-test p-value.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import ttest_ind

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_runs, print_table  # noqa: E402


def scores_by_roi(root: str) -> dict[str, np.ndarray]:
    out = defaultdict(list)
    for r in load_runs(root):
        out[r["roi"]].append(r["score"])
    return {k: np.asarray(v) for k, v in out.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("constrained")
    p.add_argument("unconstrained")
    p.add_argument("--n-boot", type=int, default=10_000)
    a = p.parse_args()

    con, unc = scores_by_roi(a.constrained), scores_by_roi(a.unconstrained)
    rng = np.random.default_rng(0)
    rows = []
    for roi in sorted(set(con) & set(unc)):
        c, u = con[roi], unc[roi]
        boots = [rng.choice(u, len(u)).mean() / rng.choice(c, len(c)).mean() - 1 for _ in range(a.n_boot)]
        lo, hi = np.quantile(boots, [0.025, 0.975])
        rows.append(dict(roi=roi, n=f"{len(c)}/{len(u)}", constrained=float(c.mean()),
                         unconstrained=float(u.mean()), delta=f"{u.mean() / c.mean() - 1:+.1%}",
                         ci=f"[{lo:+.1%}, {hi:+.1%}]", p=float(ttest_ind(u, c, equal_var=False).pvalue)))
    print_table(rows)


if __name__ == "__main__":
    main()
