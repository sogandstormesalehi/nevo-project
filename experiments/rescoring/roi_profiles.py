#!/usr/bin/env python
"""Generator dependence of the discovered selectivity.

For every condition (e.g. two video generators, or one generator at two resolutions), scores
each synthesized video on every ROI, giving a (scoring ROI x target ROI) matrix of mean
responses, then correlates these profiles between conditions, per scoring ROI and pooled.

    python scripts/run_nevo.py --rois pSTS PPA FFA V3 --seeds 0 1 --out-dir results/ltx512
    python scripts/run_nevo.py --rois pSTS PPA FFA V3 --seeds 0 1 --out-dir results/ltx256 --video-size 256
    python experiments/rescoring/roi_profiles.py ltx512=results/ltx512 ltx256=results/ltx256
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import add_config_args, config_from_args, device, load_runs, print_table  # noqa: E402
from nevo.rois import roi_indices  # noqa: E402
from nevo.pipeline import scoring_transform  # noqa: E402
from nevo.scoring import EncoderScorer  # noqa: E402
from nevo.video import load_video  # noqa: E402


def profile(scorer: EncoderScorer, root: str, rois: list[str], prep) -> np.ndarray:
    """(scoring ROI, target ROI) mean predicted response."""
    runs = load_runs(root)
    out = np.zeros((len(rois), len(rois)))
    for j, target in enumerate(rois):
        vids = [load_video(r["dir"] / "best_video.mp4") for r in runs if r["roi"] == target]
        if not vids:
            raise FileNotFoundError(f"No {target} runs under {root}")
        pred = scorer.predict([prep(v) for v in vids])
        for i, roi in enumerate(rois):
            out[i, j] = pred[:, torch.as_tensor(roi_indices(roi))].mean().item()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("conditions", nargs="+", help="name=run_dir, at least two")
    p.add_argument("--rois", nargs="+", default=["pSTS", "PPA", "FFA", "V3"])
    p.add_argument("--no-canonicalize", action="store_true", help="same as --set canonical.enabled=false")
    add_config_args(p)
    a = p.parse_args()
    a.overrides = (["canonical.enabled=false"] if a.no_canonicalize else []) + a.overrides
    cfg = config_from_args(a)

    scorer = EncoderScorer.from_config(cfg.scorer, device=device())
    profiles = {}
    for spec in a.conditions:
        name, root = spec.split("=", 1)
        profiles[name] = m = profile(scorer, root, a.rois, scoring_transform(cfg.canonical))
        print(f"\n## {name}  (rows: scoring ROI, columns: target ROI)")
        print_table([dict(scoring=r, **{t: float(m[i, j]) for j, t in enumerate(a.rois)},
                          ranking=" > ".join(np.array(a.rois)[np.argsort(-m[i])]))
                     for i, r in enumerate(a.rois)])

    pairs = list(itertools.combinations(profiles, 2))
    rows = [dict(scoring=r, **{f"{x} vs {y}": float(pearsonr(profiles[x][i], profiles[y][i])[0])
                               for x, y in pairs}) for i, r in enumerate(a.rois)]
    rows.append(dict(scoring="all pooled", **{f"{x} vs {y}": float(pearsonr(profiles[x].ravel(),
                                                                            profiles[y].ravel())[0])
                                              for x, y in pairs}))
    print("\n## Pearson r between conditions")
    print_table(rows)


if __name__ == "__main__":
    main()
