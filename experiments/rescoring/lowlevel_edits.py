#!/usr/bin/env python
"""Low-level image statistics vs. content.

Re-scores synthesized videos after global edits (brightness, contrast, blend to grey) and
compares the change in the target-ROI response with the response gap between videos optimized
for the target ROI and videos optimized for a control ROI.

    python experiments/rescoring/lowlevel_edits.py results/nevo --target FFA --control PPA

Reports, per edit, the mean change of the target-ROI response of target-ROI videos relative to
the unedited videos, and the target-minus-control gap under that edit, each with a percentile-
bootstrap 95% CI.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import add_config_args, bootstrap_ci, config_from_args, device, load_runs, print_table  # noqa: E402
from nevo.rois import roi_indices  # noqa: E402
from nevo.pipeline import scoring_transform  # noqa: E402
from nevo.scoring import EncoderScorer  # noqa: E402
from nevo.video import load_video  # noqa: E402

GREY = 0.5
EDITS = {
    "none (unedited)": lambda v: v,
    "brightness x0.25": lambda v: v * 0.25,
    "brightness x1.80": lambda v: v * 1.80,
    "contrast x0.20": lambda v: (v - v.mean()) * 0.20 + v.mean(),
    "contrast x2.20": lambda v: (v - v.mean()) * 2.20 + v.mean(),
    "80% blend to grey": lambda v: 0.2 * v + 0.8 * GREY,
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", help="--out-dir of scripts/run_nevo.py")
    p.add_argument("--target", default="FFA")
    p.add_argument("--control", default="PPA")
    add_config_args(p)
    a = p.parse_args()
    cfg = config_from_args(a)
    prep = scoring_transform(cfg.canonical)

    runs = load_runs(a.runs)
    videos = {roi: [prep(load_video(r["dir"] / "best_video.mp4")) for r in runs if r["roi"] == roi]
              for roi in (a.target, a.control)}
    scorer = EncoderScorer.from_config(cfg.scorer, device=device())
    voxels = roi_indices(a.target)
    score = lambda vs, edit: np.array(scorer.score([edit(v).clamp(0, 1) for v in vs], voxels))  # noqa: E731

    base = score(videos[a.target], EDITS["none (unedited)"])
    rows = []
    for name, edit in EDITS.items():
        tgt, ctl = score(videos[a.target], edit), score(videos[a.control], edit)
        delta = tgt - base
        rng = np.random.default_rng(0)
        gaps = [rng.choice(tgt, len(tgt)).mean() - rng.choice(ctl, len(ctl)).mean() for _ in range(10_000)]
        dlo, dhi = bootstrap_ci(delta)
        rows.append(dict(edit=name, delta=f"{delta.mean():+.3f} [{dlo:+.3f}, {dhi:+.3f}]",
                         gap=f"{tgt.mean() - ctl.mean():+.3f} [{np.quantile(gaps, .025):+.3f}, "
                             f"{np.quantile(gaps, .975):+.3f}]"))
    print(f"{a.target} response; {len(videos[a.target])} {a.target} videos, "
          f"{len(videos[a.control])} {a.control} videos\n")
    print_table(rows)


if __name__ == "__main__":
    main()
