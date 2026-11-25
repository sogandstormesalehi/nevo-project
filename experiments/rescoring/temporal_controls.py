#!/usr/bin/env python
"""Does the response follow the motion? Temporal manipulations of NEvo videos.

Each synthesized video is altered in time while its appearance stays the same, then
re-scored:
  * first / middle frame held  -- a static clip of one frame (no motion);
  * 0.25x / 0.5x / 0.75x playback -- the first 25/50/75% of the clip stretched to 2 s.

    python experiments/rescoring/temporal_controls.py results/nevo --rois MT FFA --encoder s3d

For each ROI and manipulation, reports the motion that remains (mean Farneback optical-flow
magnitude relative to the unmodified video) and the percent change in the ROI response
relative to the unmodified video, averaged over videos. Significance comes from paired
t-tests on the responses, Holm-corrected over all manipulations and ROIs. Spearman's rho
between relative optical flow and relative response is computed per ROI over all variants.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import spearmanr, ttest_rel

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "heldout_encoders")]
from common import add_config_args, config_from_args, device, holm, load_runs, print_table  # noqa: E402
from nevo.rois import roi_indices  # noqa: E402
from nevo.pipeline import scoring_transform  # noqa: E402
from nevo.video import load_video  # noqa: E402
from score_stimuli import build_scorer  # noqa: E402


def hold(frame_pos: float):
    return lambda v: v[int(round(frame_pos * (len(v) - 1)))].expand_as(v).clone()


def playback(rate: float):
    def f(v):
        n = len(v)
        idx = np.linspace(0, (n - 1) * rate, n).round().astype(int)
        return v[torch.as_tensor(idx)]
    return f


MANIPULATIONS = {
    "first frame held": hold(0.0),
    "middle frame held": hold(0.5),
    "0.25x playback": playback(0.25),
    "0.5x playback": playback(0.5),
    "0.75x playback": playback(0.75),
}


def flow_magnitude(video: torch.Tensor) -> float:
    """Mean Farneback optical-flow magnitude between consecutive frames."""
    grey = [cv2.cvtColor((f.permute(1, 2, 0).numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) for f in video]
    mags = [np.linalg.norm(cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0), axis=-1).mean()
            for a, b in zip(grey[:-1], grey[1:])]
    return float(np.mean(mags))


def stars(p: float) -> str:
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", help="--out-dir of scripts/run_nevo.py")
    p.add_argument("--rois", nargs="+", default=["MT", "FFA"])
    p.add_argument("--encoder", default="s3d", choices=["vjepa2", "s3d", "internvideo2"])
    p.add_argument("--encoder-root", default=None)
    add_config_args(p)
    a = p.parse_args()
    cfg = config_from_args(a)
    prep = scoring_transform(cfg.canonical)

    scorer = build_scorer(a.encoder, a.encoder_root, device(), cfg)
    rows, pvals, rhos = [], [], {}
    for roi in a.rois:
        videos = [prep(load_video(r["dir"] / "best_video.mp4")) for r in load_runs(a.runs) if r["roi"] == roi]
        voxels = roi_indices(roi)
        base = np.array(scorer.score(videos, voxels))
        base_flow = np.array([flow_magnitude(v) for v in videos])
        rel_flow_all, rel_resp_all = [], []
        for name, fn in MANIPULATIONS.items():
            edited = [fn(v) for v in videos]
            resp = np.array(scorer.score(edited, voxels))
            rel_flow = np.array([flow_magnitude(v) for v in edited]) / base_flow
            change = (resp - base) / np.abs(base) * 100
            rel_flow_all += rel_flow.tolist()
            rel_resp_all += (resp / base).tolist()
            pvals.append(ttest_rel(resp, base).pvalue)
            rows.append(dict(roi=roi, manipulation=name, n=len(videos), optical_flow=f"{rel_flow.mean():.2f}x",
                             response_change=f"{change.mean():+.1f}%"))
        rel_flow_all += [1.0] * len(videos)
        rel_resp_all += [1.0] * len(videos)
        rhos[roi] = spearmanr(rel_flow_all, rel_resp_all)
    for row, p_adj in zip(rows, holm(pvals)):
        row["p_holm"], row["sig"] = p_adj, stars(p_adj)
    print(f"encoder: {a.encoder}\n")
    print_table(rows)
    print()
    print_table([dict(roi=r, spearman_rho=float(s.statistic), p=float(s.pvalue)) for r, s in rhos.items()])


if __name__ == "__main__":
    main()
