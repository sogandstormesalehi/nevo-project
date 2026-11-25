#!/usr/bin/env python
"""Stage-1 (image) search only, with a choice of algorithm, prompt space and image generator.

Used by the experiments that do not need the video stage:

    # search-algorithm comparison
    python experiments/run_image_search.py --algorithm hill_climbing --rois FFA pSTS --seeds 0-20
    # image-generator swap
    python experiments/run_image_search.py --t2i-model black-forest-labs/FLUX.2-klein-4B --rois PPA FFA V3 EBA
    # alternative search space
    python experiments/run_image_search.py --vocab alt --rois PPA FFA V3 EBA

Writes <out-dir>/<tag>/<ROI>/seed_<seed>/{best_image.png, history_best.npy, log.json, result.json};
the tag encodes algorithm, vocabulary, generator and space so conditions never collide.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from nevo.generators import TextToImage  # noqa: E402
from nevo.pipeline import image_objective, parse_seeds, set_seed  # noqa: E402
from nevo.rois import roi_indices  # noqa: E402
from nevo.scoring import EncoderScorer  # noqa: E402
from nevo.search import Evaluator, genetic_search  # noqa: E402
from nevo.space import PromptSpace  # noqa: E402
from common import add_config_args, config_from_args, device  # noqa: E402
from search_baselines.baselines import ALGORITHMS  # noqa: E402


def make_space(vocab: str, roi: str, constrained: bool) -> PromptSpace:
    if vocab == "paper":
        return PromptSpace.for_image(roi, constrained)
    from search_space import alt_vocab
    return PromptSpace.for_image(roi, constrained, vocab=alt_vocab)


def condition_tag(a, cfg) -> str:
    gen = cfg.image.model.split("/")[-1].lower()
    space = "constrained" if cfg.search.constrained else "unconstrained"
    return f"{a.algorithm}__{a.vocab}-{space}__{gen}__{cfg.search.image_evals}evals"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rois", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", default=["0"], help="integers or ranges like 0-20")
    p.add_argument("--algorithm", choices=["genetic", *ALGORITHMS], default="genetic")
    p.add_argument("--vocab", choices=["paper", "alt"], default="paper")
    space = p.add_mutually_exclusive_group()
    space.add_argument("--constrained", action="store_true", help="ROI-specific categories (the default)")
    space.add_argument("--unconstrained", action="store_true", help="general space (all categories)")
    p.add_argument("--t2i-model", help="same as --set image.model=...")
    p.add_argument("--evals", type=int, help="same as --set search.image_evals=...")
    p.add_argument("--out-dir", default="results/image_search")
    add_config_args(p)
    a = p.parse_args()
    a.overrides = ((["search.constrained=true"] if a.constrained else [])
                   + (["search.constrained=false"] if a.unconstrained else [])
                   + ([f"image.model={a.t2i_model}"] if a.t2i_model else [])
                   + ([f"search.image_evals={a.evals}"] if a.evals else []) + a.overrides)
    cfg = config_from_args(a)

    dev = device()
    scorer = EncoderScorer.from_config(cfg.scorer, device=dev)
    t2i = TextToImage.from_config(cfg.image, device=dev)
    root = Path(a.out_dir) / condition_tag(a, cfg)

    for roi in a.rois:
        voxels = roi_indices(roi)
        for seed in parse_seeds(a.seeds):
            out = root / roi / f"seed_{seed}"
            if (out / "result.json").exists():
                continue
            print(f"=== {root.name} {roi} seed {seed} ===", flush=True)
            set_seed(seed)
            space = make_space(a.vocab, roi, cfg.search.constrained)
            ev = Evaluator(space, image_objective(t2i, scorer, voxels, seed, cfg.canonical), cfg.search.image_evals)
            res = (genetic_search(ev, **cfg.search.ga_kwargs()) if a.algorithm == "genetic"
                   else ALGORITHMS[a.algorithm](ev))
            out.mkdir(parents=True, exist_ok=True)
            res.best_media.save(out / "best_image.png")
            np.save(out / "history_best.npy", np.asarray(res.history_best, np.float32))
            (out / "log.json").write_text(json.dumps(res.log, indent=1))
            (out / "result.json").write_text(json.dumps(dict(
                roi=roi, seed=seed, condition=root.name, algorithm=a.algorithm, vocab=a.vocab,
                t2i_model=cfg.image.model, config=cfg.to_dict(), best_prompt=res.best_prompt, best_score=res.best_score,
                n_evals=len(res.log)), indent=2))
            print(f"best={res.best_score:.4f}  {res.best_prompt}", flush=True)


if __name__ == "__main__":
    main()
