#!/usr/bin/env python
"""Score synthesized stimuli and the MiT reference clips with one encoder.

    python experiments/heldout_encoders/score_stimuli.py --encoder s3d \
        --runs results/nevo --mit results/mit_reference --rois EBA pSTS FFA MT PPA V3A \
        --out results/heldout/s3d.json

``--encoder`` is ``vjepa2`` (the encoder that guided the search) or a held-out encoder,
``s3d`` or ``internvideo2`` (see ``encoders.py`` for where their weights come from).
Each video's score is its mean predicted response over the ROI's vertices, as during
the search. NEvo videos are first re-encoded with the ``canonical`` settings of the config
(default 256², 24 fps, 2 s, CRF 18), which is the format prepare_mit_reference.py writes the MiT
clips in; keep the two in sync if you change either. ``--config``/``--set`` also set the V-JEPA 2
scorer (section ``scorer``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from common import add_config_args, config_from_args, device, load_runs  # noqa: E402
from nevo.config import Config  # noqa: E402
from nevo.pipeline import scoring_transform  # noqa: E402
from nevo.rois import roi_indices  # noqa: E402
from nevo.scoring import EncoderScorer  # noqa: E402
from nevo.video import load_video  # noqa: E402


def build_scorer(name: str, root: str | None, device: str, cfg: Config | None = None) -> EncoderScorer:
    if name == "vjepa2":
        return EncoderScorer.from_config((cfg or Config()).scorer, device=device)
    from encoders import load_heldout_encoder
    # pass clips through untouched (48 frames, 256²); the encoder resamples them to the
    # geometry its readout was fit at
    return EncoderScorer(load_heldout_encoder(name, root), device=device, num_frames=48, size=256, batch_size=4)


def load_stimulus(run_dir: Path):
    """``best_video.mp4`` if present, else ``best_image.png`` (scored as a static clip)."""
    if (run_dir / "best_video.mp4").exists():
        return load_video(run_dir / "best_video.mp4")
    if (run_dir / "best_image.png").exists():
        return Image.open(run_dir / "best_image.png").convert("RGB")
    raise FileNotFoundError(f"No best_video.mp4 or best_image.png in {run_dir}")


def mit_predictions(scorer: EncoderScorer, clips: list[Path], cache: str | None, key: dict):
    """(n_clips, n_vertices) predictions for the reference clips, optionally cached on disk."""
    import numpy as np

    if cache and Path(cache + ".json").exists():
        if json.loads(Path(cache + ".json").read_text()) != key:
            raise SystemExit(f"{cache}.json was made with different settings; use another --mit-cache")
        print(f"MiT predictions from cache {cache}.npy")
        return np.load(cache + ".npy")
    out = []
    for i in range(0, len(clips), 16):
        out.append(scorer.predict([load_video(c) for c in clips[i:i + 16]]).numpy())
    pred = np.concatenate(out).astype(np.float32)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache + ".npy", pred)
        Path(cache + ".json").write_text(json.dumps(key))
    return pred


def roi_means(scorer: EncoderScorer, videos: list, rois: list[str]) -> list[dict[str, float]]:
    pred = scorer.predict(videos)
    cols = {r: pred[:, torch.as_tensor(roi_indices(r))].mean(dim=1) for r in rois}
    return [{r: float(cols[r][i]) for r in rois} for i in range(len(videos))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", required=True, choices=["vjepa2", "s3d", "internvideo2"])
    p.add_argument("--encoder-root", default=None, help="held-out encoder folder (default: $NEVO_HELDOUT_ENCODERS, else heldout_encoders/ in the repository root)")
    p.add_argument("--runs", required=True,
                   help="folder with result.json stimuli: --out-dir of scripts/run_nevo.py, "
                        "experiments/run_image_search.py or experiments/braindive/run_*.py")
    p.add_argument("--mit", default=None, help="--out-dir of prepare_mit_reference.py (omit to score "
                                               "only the stimuli, e.g. for braindive/transfer.py)")
    p.add_argument("--mit-cache", default=None,
                   help="file prefix for caching the MiT predictions of this encoder (all vertices), "
                        "so several stimulus sets reuse one pass over the reference clips")
    p.add_argument("--rois", nargs="+", default=["EBA", "pSTS", "FFA", "MT", "PPA", "V3A"])
    p.add_argument("--out", required=True)
    add_config_args(p)
    a = p.parse_args()
    cfg = config_from_args(a)
    prep = scoring_transform(cfg.canonical)

    scorer = build_scorer(a.encoder, a.encoder_root, device(), cfg)
    runs = [r for r in load_runs(a.runs) if r["roi"] in a.rois]
    if not runs:
        raise SystemExit(f"No stimuli for ROIs {a.rois} under {a.runs}")
    stimuli = []
    for r in runs:
        clip = prep(load_stimulus(r["dir"]))
        score = roi_means(scorer, [clip], [r["roi"]])[0][r["roi"]]
        stimuli.append({"roi": r["roi"], "seed": r["seed"], "score": score,
                        "dir": str(Path(r["dir"]).resolve().relative_to(Path(a.runs).resolve())),
                        **{k: r[k] for k in ("scale", "method", "modality") if k in r}})
    print(f"scored {len(stimuli)} stimuli")

    mit = []
    if a.mit:
        clips = sorted((Path(a.mit) / "clips").glob("*.mp4"))
        pred = mit_predictions(scorer, clips, a.mit_cache, dict(
            encoder=a.encoder, scorer=cfg.scorer.__dict__ if a.encoder == "vjepa2" else None,
            clips=[c.name for c in clips]))
        mit = [{r: float(pred[i, roi_indices(r)].mean()) for r in a.rois} for i in range(len(clips))]
        print(f"scored {len(mit)} MiT clips")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(encoder=a.encoder, rois=a.rois, runs=str(a.runs), stimuli=stimuli,
                                           mit={r: [m[r] for m in mit] for r in a.rois} if mit else None),
                                      indent=1))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
