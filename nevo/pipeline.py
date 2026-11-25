"""NEvo two-stage search.

Stage 1 evolves a text-to-image prompt; each image is scored as a still clip.
Stage 2 uses the best image as the first frame and evolves a separate motion
prompt for the image-to-video model; each video is scored after a fixed-format
re-encoding. All settings come from a ``nevo.config.Config``.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import CanonicalConfig, Config
from .rois import roi_indices
from .search import Evaluator, SearchResult, genetic_search
from .space import PromptSpace
from .video import canonicalize, save_video


def parse_seeds(tokens: list[str]) -> list[int]:
    """CLI helper: ``["0-3", "7"]`` -> ``[0, 1, 2, 3, 7]``."""
    seeds = []
    for t in tokens:
        lo, _, hi = str(t).partition("-")
        seeds += list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    return seeds


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def scoring_transform(canonical: CanonicalConfig | None):
    """Clip transform applied before scoring: fixed-format re-encoding, or identity."""
    if canonical is None or not canonical.enabled:
        return lambda x: x
    kw = dict(size=canonical.size, fps=canonical.fps, duration_s=canonical.duration_s,
              crf=canonical.crf, preset=canonical.preset)
    return lambda x: canonicalize(x, **kw)


def image_objective(t2i, scorer, voxels, seed: int, canonical: CanonicalConfig | None = CanonicalConfig()):
    """Images are scored as static clips."""
    prep = scoring_transform(canonical)

    def objective(prompts):
        images = t2i(prompts, seed)
        return scorer.score([prep(im) for im in images], voxels), images
    return objective


def video_objective(i2v, scorer, voxels, seed: int, image,
                    canonical: CanonicalConfig | None = CanonicalConfig()):
    prep = scoring_transform(canonical)

    def objective(prompts):
        videos = [i2v(image, p, seed) for p in prompts]
        return scorer.score([prep(v) for v in videos], voxels), videos
    return objective


def search_image(roi: str, seed: int, t2i, scorer, cfg: Config | None = None,
                 space: PromptSpace | None = None, voxels=None) -> SearchResult:
    cfg = cfg or Config()
    set_seed(seed)
    voxels = roi_indices(roi) if voxels is None else voxels
    space = space or PromptSpace.for_image(roi, cfg.search.constrained)
    obj = image_objective(t2i, scorer, voxels, seed, cfg.canonical)
    ev = Evaluator(space, obj, cfg.search.image_evals, on_eval=_progress("image"))
    return genetic_search(ev, **cfg.search.ga_kwargs())


def search_video(roi: str, seed: int, image, i2v, scorer, cfg: Config | None = None,
                 space: PromptSpace | None = None, voxels=None) -> SearchResult:
    cfg = cfg or Config()
    set_seed(seed)
    voxels = roi_indices(roi) if voxels is None else voxels
    space = space or PromptSpace.for_motion(roi, cfg.search.constrained)
    obj = video_objective(i2v, scorer, voxels, seed, image, cfg.canonical)
    ev = Evaluator(space, obj, cfg.search.video_evals, on_eval=_progress("video"))
    return genetic_search(ev, **cfg.search.ga_kwargs())


def run_nevo(roi: str, seed: int, *, t2i, i2v, scorer, cfg: Config | None = None,
             out_dir: str | Path | None = None) -> dict[str, Any]:
    """Run both stages for one ROI and seed; optionally write results to ``out_dir``."""
    cfg = cfg or Config()
    voxels = roi_indices(roi)
    cuda = torch.cuda.is_available()
    offload = cfg.runtime.offload_idle_generator and cuda
    peak = {}
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    if offload:
        _place(i2v, "cpu")
        _place(t2i, scorer.device)
    img = search_image(roi, seed, t2i, scorer, cfg, voxels=voxels)
    if cuda:
        peak["image"] = torch.cuda.max_memory_allocated() / 2**30
    t1 = time.perf_counter()
    if offload:
        _place(t2i, "cpu")
        torch.cuda.empty_cache()
        _place(i2v, scorer.device)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    vid = search_video(roi, seed, img.best_media, i2v, scorer, cfg, voxels=voxels)
    if cuda:
        peak["video"] = torch.cuda.max_memory_allocated() / 2**30
    t2 = time.perf_counter()
    summary = {
        "roi": roi, "seed": seed, "n_voxels": int(len(voxels)), "config": cfg.to_dict(),
        "image_prompt": img.best_prompt, "image_score": img.best_score,
        "video_prompt": vid.best_prompt, "video_score": vid.best_score,
        # wall-clock seconds, excluding model loading
        "seconds": {"image": round(t1 - t0, 1), "video": round(t2 - t1, 1), "total": round(t2 - t0, 1)},
        "gpu": torch.cuda.get_device_name() if cuda else "cpu",
        "peak_gpu_gib": {k: round(v, 1) for k, v in peak.items()},   # tensors allocated by PyTorch
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        img.best_media.save(out / "best_image.png")
        save_video(vid.best_media, out / "best_video.mp4", fps=getattr(i2v, "fps", cfg.video.fps))
        for name, res in (("image", img), ("video", vid)):
            np.save(out / f"{name}_history_best.npy", np.asarray(res.history_best, np.float32))
            (out / f"{name}_log.json").write_text(json.dumps(res.log, indent=1))
        (out / "result.json").write_text(json.dumps(summary, indent=2))
    return summary


def _place(generator, device: str) -> None:
    """Move a generator between CPU and GPU if it supports it (test stubs do not)."""
    if hasattr(generator, "to") and getattr(generator, "device", None) != device:
        generator.to(device)


def _progress(stage: str):
    def report(ev: Evaluator) -> None:
        print(f"[{stage}] evals={ev.n_evals}/{ev.max_evals} best={ev.best_score:.4f}", flush=True)
    return report
