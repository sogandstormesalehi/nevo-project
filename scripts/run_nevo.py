#!/usr/bin/env python
"""Run NEvo (image search -> video search) for several ROIs and seeds.

    python scripts/run_nevo.py --rois FFA PPA EBA MT V3A pSTS --seeds 0-31 --out-dir results/nevo

Settings come from configs/default.yaml (or --config FILE), with per-key overrides
``--set section.key=value``. The shortcut flags below are equivalent to common overrides.
Each run writes <out-dir>/<ROI>/seed_<seed>/{best_image.png, best_video.mp4, result.json, ...};
the resolved settings are saved to <out-dir>/config.yaml. Finished runs are skipped, so the
command can be re-launched after an interruption.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nevo.config import load_config  # noqa: E402
from nevo.generators import LTXImageToVideo, TextToImage  # noqa: E402
from nevo.pipeline import parse_seeds, run_nevo  # noqa: E402
from nevo.scoring import EncoderScorer  # noqa: E402

# shortcut flag -> config key
SHORTCUTS = {
    "image_evals": "search.image_evals", "video_evals": "search.video_evals",
    "population_size": "search.population_size", "elite_frac": "search.elite_frac",
    "crossover_rate": "search.crossover_rate", "mutation_rate": "search.mutation_rate",
    "t2i_model": "image.model", "encoder": "scorer.encoder",
}


def add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="YAML settings file (default: built-in defaults)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override one setting, e.g. --set scorer.num_frames=48 (repeatable)")
    p.add_argument("--image-evals", type=int)
    p.add_argument("--video-evals", type=int)
    p.add_argument("--population-size", type=int)
    p.add_argument("--elite-frac", type=float)
    p.add_argument("--crossover-rate", type=float)
    p.add_argument("--mutation-rate", type=float)
    p.add_argument("--t2i-model")
    p.add_argument("--encoder")
    space = p.add_mutually_exclusive_group()
    space.add_argument("--constrained", action="store_true",
                       help="search only the ROI-specific prompt categories (the default)")
    space.add_argument("--unconstrained", action="store_true", help="search all prompt categories (the general space)")
    p.add_argument("--no-canonicalize", action="store_true", help="score raw generator output")
    p.add_argument("--video-size", type=int, help="LTX output resolution (square)")


def config_from_args(a: argparse.Namespace):
    overrides = [f"{key}={getattr(a, flag)}" for flag, key in SHORTCUTS.items() if getattr(a, flag) is not None]
    if a.constrained:
        overrides.append("search.constrained=true")
    if a.unconstrained:
        overrides.append("search.constrained=false")
    if a.no_canonicalize:
        overrides.append("canonical.enabled=false")
    if a.video_size is not None:
        overrides += [f"video.height={a.video_size}", f"video.width={a.video_size}"]
    return load_config(a.config, overrides + a.overrides)   # explicit --set wins


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rois", nargs="+", required=True, help="ROI tokens, e.g. FFA, MT_rh, SL-12")
    p.add_argument("--seeds", nargs="+", default=["0"], help="integers or ranges like 0-24")
    p.add_argument("--out-dir", default="results/nevo")
    add_config_args(p)
    a = p.parse_args()

    cfg = config_from_args(a)
    out_root = Path(a.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    saved = out_root / "config.yaml"
    result_affecting = lambda d: {k: v for k, v in d.items() if k != "runtime"}  # noqa: E731
    if saved.exists() and result_affecting(yaml.safe_load(saved.read_text())) != result_affecting(cfg.to_dict()):
        sys.exit(f"{saved} holds different settings; use a new --out-dir so runs with different "
                 f"settings are not mixed.")
    saved.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    scorer = EncoderScorer.from_config(cfg.scorer, device=device)
    t2i = TextToImage.from_config(cfg.image, device=device)
    # with offloading, LTX is built in CPU memory and moved to the GPU for the video stage only
    i2v = LTXImageToVideo.from_config(
        cfg.video, device="cpu" if cfg.runtime.offload_idle_generator and device == "cuda" else device)

    summary = []
    for roi in a.rois:
        for seed in parse_seeds(a.seeds):
            out = out_root / roi / f"seed_{seed}"
            if (out / "result.json").exists():
                print(f"[skip] {out}")
                summary.append(json.loads((out / "result.json").read_text()))
                continue
            print(f"=== {roi} seed {seed} ===", flush=True)
            summary.append(run_nevo(roi, seed, t2i=t2i, i2v=i2v, scorer=scorer, cfg=cfg, out_dir=out))
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
