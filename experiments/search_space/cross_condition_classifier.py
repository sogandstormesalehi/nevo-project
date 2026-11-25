#!/usr/bin/env python
"""Cross-condition ROI classifier on synthesized images.

Checks whether two NEvo set-ups (two image generators, or two search spaces) converge on the
same ROI-specific content. Each condition's best images are embedded with CLIP, a logistic-
regression classifier predicting the target ROI is trained on condition A and tested on B (and
vice versa), and the per-ROI accuracy is reported (chance = 1 / number of ROIs).

    python experiments/search_space/cross_condition_classifier.py \
        results/image_search/genetic__paper-constrained__flux.2-klein-4b__400evals \
        results/image_search/genetic__paper-constrained__sdxl-turbo__400evals
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_runs, print_table  # noqa: E402


@torch.no_grad()
def clip_embed(paths: list[Path], model_name: str, device: str) -> np.ndarray:
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(model_name[0], pretrained=model_name[1])
    model = model.to(device).eval()
    feats = []
    for i in range(0, len(paths), 32):
        x = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + 32]]).to(device)
        f = model.encode_image(x).float()
        feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    return np.concatenate(feats)


def load_condition(root: str, rois: list[str] | None):
    runs = [r for r in load_runs(root) if rois is None or r["roi"] in rois]
    return [r["dir"] / "best_image.png" for r in runs], np.array([r["roi"] for r in runs])


def per_roi_accuracy(clf, x, y) -> dict[str, float]:
    pred = clf.predict(x)
    return {roi: float(np.mean(pred[y == roi] == roi)) for roi in np.unique(y)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("condition_a")
    p.add_argument("condition_b")
    p.add_argument("--rois", nargs="+", default=None)
    p.add_argument("--clip", nargs=2, default=["ViT-L-14", "openai"], metavar=("ARCH", "WEIGHTS"))
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    (pa, ya), (pb, yb) = load_condition(a.condition_a, a.rois), load_condition(a.condition_b, a.rois)
    xa, xb = clip_embed(pa, a.clip, device), clip_embed(pb, a.clip, device)
    ab = per_roi_accuracy(LogisticRegression(max_iter=5000).fit(xa, ya), xb, yb)
    ba = per_roi_accuracy(LogisticRegression(max_iter=5000).fit(xb, yb), xa, ya)
    rois = sorted(set(ab) & set(ba))
    rows = [dict(roi=r, a_to_b=ab[r], b_to_a=ba[r], mean=(ab[r] + ba[r]) / 2) for r in rois]
    rows.append(dict(roi="overall", a_to_b=float(np.mean([ab[r] for r in rois])),
                     b_to_a=float(np.mean([ba[r] for r in rois])),
                     mean=float(np.mean([(ab[r] + ba[r]) / 2 for r in rois]))))
    print(f"A = {a.condition_a}\nB = {a.condition_b}\nchance = {1 / len(rois):.3f}\n")
    print_table(rows)


if __name__ == "__main__":
    main()
