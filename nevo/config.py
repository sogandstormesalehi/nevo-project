"""Every tunable setting of NEvo in one place.

The dataclass defaults are the settings of the released code (they reproduce
``configs/default.yaml``). Change them by editing a copy of that file and passing
``--config my.yaml``, or per run with ``--set section.key=value``:

    python scripts/run_nevo.py --rois MT --config configs/default.yaml \
        --set search.image_evals=200 --set video.height=256 --set video.width=256

From Python: ``load_config("my.yaml", ["scorer.num_frames=48"])``.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass
class SearchConfig:
    """Genetic search, run once per stage (paper Alg. 1)."""
    image_evals: int = 400
    video_evals: int = 200
    population_size: int = 20
    elite_frac: float = 0.3
    crossover_rate: float = 0.5           # probability that a child mixes two parents gene-by-gene
    mutation_rate: float = 0.2            # per-gene resampling probability
    constrained: bool = True              # True = ROI-specific categories; False = general space (all categories)

    def ga_kwargs(self) -> dict:
        return dict(population_size=self.population_size, elite_frac=self.elite_frac,
                    crossover_rate=self.crossover_rate, mutation_rate=self.mutation_rate)


@dataclass
class ImageConfig:
    """Stage-1 text-to-image generator (any Diffusers pipeline)."""
    model: str = "stabilityai/sdxl-turbo"
    num_inference_steps: int | None = None   # None = model preset (SDXL-Turbo: 1 step, CFG 0, 512 px)
    guidance_scale: float | None = None
    height: int | None = None
    width: int | None = None
    batch_size: int = 16

    def call_kwargs(self) -> dict:
        keys = ("num_inference_steps", "guidance_scale", "height", "width")
        return {k: getattr(self, k) for k in keys if getattr(self, k) is not None}


@dataclass
class VideoConfig:
    """Stage-2 image-to-video generator: native LTX-Video 0.9.8 13B distilled.

    Sampler settings (timesteps, skip blocks, ...) are in ``nevo/data/ltx_native_config.json``.
    """
    height: int = 512
    width: int = 512
    duration_s: float = 2.0
    fps: int = 24
    image_cond_noise_scale: float = 0.15
    negative_prompt: str = "worst quality, inconsistent motion, blurry, jittery, distorted"


@dataclass
class ScorerConfig:
    """Brain encoder and its input format."""
    encoder: str = "epfl-neuroai/vjepa2-encoder-basic"
    revision: str | None = "444c577936280d587b5023a27838d00bfff66a43"  # pinned; None = latest
    num_frames: int = 24          # frames passed to the encoder (24 = 12 fps over 2 s)
    size: int = 224               # spatial size passed to the encoder
    antialias: bool = False       # antialias when resizing to ``size``
    batch_size: int = 16
    # Optional: give dark or flat clips a fixed low score (off by default; see nevo/scoring.py).
    filter_invalid: bool = False
    invalid_score: float = -10.0


@dataclass
class CanonicalConfig:
    """Fixed-format re-encoding applied to every candidate before scoring."""
    enabled: bool = True
    size: int = 256
    fps: int = 24
    duration_s: float = 2.0
    crf: int = 18
    preset: str = "medium"


@dataclass
class RuntimeConfig:
    """Resource handling; does not change results."""
    # Keep only the generator of the current stage on the GPU (the other waits in CPU memory).
    # Lowers peak GPU memory at the cost of a few seconds per stage switch.
    offload_idle_generator: bool = True


@dataclass
class Config:
    search: SearchConfig = field(default_factory=SearchConfig)
    image: ImageConfig = field(default_factory=ImageConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    scorer: ScorerConfig = field(default_factory=ScorerConfig)
    canonical: CanonicalConfig = field(default_factory=CanonicalConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def _parse_value(text: str) -> Any:
    low = text.strip().lower()
    if low in ("none", "null"):
        return None
    if low in ("true", "false"):
        return low == "true"
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _coerce(value: Any, current: Any, name: str) -> Any:
    if value is None or current is None:
        return value
    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise TypeError(f"{name}: expected true/false, got {value!r}")
        return value
    if isinstance(current, (int, float)) and isinstance(value, (int, float)) and not isinstance(value, bool):
        return type(current)(value)
    return value


def _update(obj: Any, values: dict, prefix: str = "") -> None:
    known = {f.name for f in fields(obj)}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if key not in known:
            raise KeyError(f"Unknown config key {name!r}. Known: {sorted(known)}")
        current = getattr(obj, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"{name} is a section; expected a mapping")
            _update(current, value, f"{name}.")
        else:
            setattr(obj, key, _coerce(value, current, name))


def load_config(path: str | Path | None = None, overrides: Iterable[str] = ()) -> Config:
    """Defaults, then the YAML file at ``path`` (if any), then ``section.key=value`` overrides."""
    cfg = Config()
    if path is not None:
        import yaml

        _update(cfg, yaml.safe_load(Path(path).read_text()) or {})
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override {item!r} must look like section.key=value")
        *sections, leaf = key.strip().split(".")
        nested: dict = {leaf: _parse_value(value)}
        for s in reversed(sections):
            nested = {s: nested}
        _update(cfg, nested)
    return cfg
