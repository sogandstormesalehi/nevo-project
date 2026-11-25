"""ROI and searchlight masks on the fsaverage5 surface (20,484 vertices).

Masks are precomputed from the group atlas and shipped in ``nevo/data`` so no
atlas package is needed at runtime.

Token grammar (comma-separated tokens are unioned):
    ``FFA``             both hemispheres
    ``FFA_lh``/``_rh``  a single hemisphere
    ``SL-<n>``          searchlight region n (1-indexed, both hemispheres)
    ``SL-<n>_lh``/``_rh``
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

N_VOXELS = 20484
N_HEMI = N_VOXELS // 2
DATA_DIR = Path(__file__).parent / "data"

_ROI_RE = re.compile(r"^(?P<name>.+?)_(?P<hemi>lh|rh)$", re.IGNORECASE)
_SL_RE = re.compile(r"^SL-(?P<idx>\d+)(?:_(?P<hemi>lh|rh))?$", re.IGNORECASE)


@lru_cache(maxsize=None)
def _named_masks() -> dict[str, np.ndarray]:
    with np.load(DATA_DIR / "roi_masks.npz") as z:
        return {k: z[k].astype(bool) for k in z.files}


@lru_cache(maxsize=None)
def _searchlights(hemi: str) -> np.ndarray:
    with np.load(DATA_DIR / f"searchlight_{hemi}.npz") as z:
        return z["regions"].astype(bool)


def available_rois() -> list[str]:
    return sorted(_named_masks())


def searchlight_counts() -> dict[str, int]:
    return {h: len(_searchlights(h)) for h in ("both", "lh", "rh")}


def _restrict(mask: np.ndarray, hemi: str | None) -> np.ndarray:
    if hemi is None:
        return mask
    out = np.zeros_like(mask)
    sl = slice(0, N_HEMI) if hemi == "lh" else slice(N_HEMI, N_VOXELS)
    out[sl] = mask[sl]
    return out


def roi_mask(target: str) -> np.ndarray:
    """Boolean mask of length 20,484 for one or more ROI tokens."""
    tokens = [t.strip() for t in str(target).split(",") if t.strip()]
    if not tokens:
        raise ValueError("Empty ROI specification.")
    named = _named_masks()
    lookup = {k.lower(): k for k in named}
    mask = np.zeros(N_VOXELS, dtype=bool)
    for tok in tokens:
        m = _SL_RE.match(tok)
        if m:
            regions = _searchlights((m["hemi"] or "both").lower())
            idx = int(m["idx"])
            if not 1 <= idx <= len(regions):
                raise ValueError(f"{tok}: searchlight index must be in [1, {len(regions)}].")
            mask |= regions[idx - 1]
            continue
        m = _ROI_RE.match(tok)
        name, hemi = (m["name"], m["hemi"].lower()) if m else (tok, None)
        if name.lower() not in lookup:
            raise KeyError(f"Unknown ROI {name!r}. Available: {available_rois()}")
        mask |= _restrict(named[lookup[name.lower()]], hemi)
    return mask


def roi_indices(target: str) -> np.ndarray:
    return np.flatnonzero(roi_mask(target))
