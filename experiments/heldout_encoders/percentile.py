#!/usr/bin/env python
"""Where do NEvo videos fall among natural videos, under each encoder?

    python experiments/heldout_encoders/percentile.py results/heldout/*.json

For each encoder and ROI, reports the percentile rank of the median NEvo score within
the MiT reference distribution. The 95% CI is a percentile bootstrap (10,000 resamples)
in which the NEvo seeds and the MiT clips are resampled independently.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import print_table  # noqa: E402


def percentile_of_median(nevo: np.ndarray, ref: np.ndarray) -> float:
    return float((ref < np.median(nevo)).mean() * 100)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scores", nargs="+", help="outputs of score_stimuli.py")
    p.add_argument("--n-boot", type=int, default=10_000)
    a = p.parse_args()

    rows = []
    for f in a.scores:
        d = json.loads(Path(f).read_text())
        if not isinstance(d, dict) or "stimuli" not in d:     # e.g. a --mit-cache key file
            print(f"skipping {f}: not a score_stimuli.py output")
            continue
        for roi in d["rois"]:
            if not d.get("mit"):
                raise SystemExit(f"{f} was scored without --mit; no reference distribution")
            nevo = np.array([x["score"] for x in d["stimuli"] if x["roi"] == roi])
            ref = np.array(d["mit"][roi])
            if not len(nevo):
                continue
            rng = np.random.default_rng(0)
            boots = [percentile_of_median(rng.choice(nevo, len(nevo)), rng.choice(ref, len(ref)))
                     for _ in range(a.n_boot)]
            lo, hi = np.quantile(boots, [0.025, 0.975])
            rows.append(dict(file=Path(f).stem, encoder=d["encoder"], roi=roi, n=len(nevo),
                             percentile=f"{percentile_of_median(nevo, ref):.1f}%",
                             ci=f"[{lo:.1f}, {hi:.1f}]", n_ref=len(ref)))
    print_table(rows)


if __name__ == "__main__":
    main()
