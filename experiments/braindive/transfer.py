#!/usr/bin/env python
"""Guidance-scale sweep: does the gain on the guiding encoder transfer to a held-out one?

    python experiments/braindive/run_video.py --rois FFA --hemi rh --seeds 42-54 --run-name sweep \
        --scales 0 .05 .1 .2 .4 .8 1.6
    for enc in vjepa2 s3d; do
      python experiments/heldout_encoders/score_stimuli.py --encoder $enc --rois FFA_rh \
          --runs results/braindive_video/sweep --out results/braindive_sweep/$enc.json
    done
    python experiments/braindive/transfer.py results/braindive_sweep/vjepa2.json results/braindive_sweep/s3d.json

Inputs are score_stimuli.py outputs for the same sweep folder: first the guiding encoder (V-JEPA 2),
then one or more held-out encoders. For each scale s > 0 and encoder E,

    delta_E(s) = mean over (ROI, seed) of [ E(stimulus at s) - E(unguided stimulus, same seed) ]
    transfer(s) = delta_heldout(s) / delta_guidance(s)

so 1 means the held-out encoder gains as much as the guiding one, 0 means no gain carries over.
Both encoders score the saved files with the same preprocessing as the NEvo evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import bootstrap_ci, print_table  # noqa: E402


def paired_deltas(path: str) -> tuple[str, dict[float, dict[tuple, float]]]:
    """``{scale: {(roi, seed): score - unguided score}}`` for one encoder."""
    d = json.loads(Path(path).read_text())
    by_scale: dict[float, dict[tuple, float]] = defaultdict(dict)
    for x in d["stimuli"]:
        if "scale" not in x:
            raise SystemExit(f"{path}: stimuli carry no 'scale'; score a braindive sweep folder")
        by_scale[float(x["scale"])][(x["roi"], int(x["seed"]))] = x["score"]
    if 0.0 not in by_scale:
        raise SystemExit(f"{path}: the sweep has no unguided (scale 0) stimuli")
    base = by_scale.pop(0.0)
    return d["encoder"], {s: {k: v - base[k] for k, v in m.items() if k in base} for s, m in by_scale.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("guidance", help="score_stimuli.py output of the guiding encoder (vjepa2)")
    p.add_argument("heldout", nargs="+", help="score_stimuli.py outputs of held-out encoders")
    a = p.parse_args()

    g_name, g = paired_deltas(a.guidance)
    held = [paired_deltas(f) for f in a.heldout]
    rows = []
    for s in sorted(g):
        keys = sorted(set(g[s]).intersection(*(set(h[s]) for _, h in held if s in h)))
        if not keys:
            continue
        dg = np.array([g[s][k] for k in keys])
        row = dict(scale=s, n=len(keys), **{f"d_{g_name}": float(dg.mean())})
        for name, h in held:
            dh = np.array([h[s][k] for k in keys])
            lo, hi = bootstrap_ci(np.stack([dh, dg], 1), stat=lambda x: x[:, 0].mean() / x[:, 1].mean())
            row[f"d_{name}"] = float(dh.mean())
            row[f"transfer_{name}"] = f"{dh.mean() / dg.mean():.2f} [{lo:.2f}, {hi:.2f}]"
        rows.append(row)
    print("deltas are paired with the unguided stimulus of the same seed; "
          "transfer CI: percentile bootstrap over seeds\n")
    print_table(rows)


if __name__ == "__main__":
    main()
