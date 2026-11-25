"""Structured prompt space: one gene per category, alleles are the category's options."""
from __future__ import annotations

import random
import re
from types import ModuleType
from typing import Iterable, Sequence

from . import vocab as paper_vocab

Genes = tuple[int, ...]


class PromptSpace:
    """Cartesian product of attribute categories.

    Inactive categories are locked to their empty option (""), so they never
    appear in the decoded prompt. A prompt is the comma-joined list of non-empty
    selected options.
    """

    def __init__(self, vocab: dict[str, Sequence[str]], active: Iterable[str] | None = None):
        self.categories = list(vocab)
        self.options = [list(vocab[c]) for c in self.categories]
        active = set(self.categories if active is None else active)
        unknown = active - set(self.categories)
        if unknown:
            raise KeyError(f"Unknown categories: {sorted(unknown)}")
        self.active = [c in active for c in self.categories]
        self.empty = [opts.index("") if "" in opts else None for opts in self.options]
        for c, a, e in zip(self.categories, self.active, self.empty):
            if not a and e is None:
                raise ValueError(f"Category {c!r} has no empty option and cannot be deactivated.")

    def __len__(self) -> int:
        return len(self.categories)

    def random_gene(self, i: int) -> int:
        return random.randrange(len(self.options[i])) if self.active[i] else self.empty[i]

    def random_genes(self) -> Genes:
        return tuple(self.random_gene(i) for i in range(len(self)))

    def decode(self, genes: Sequence[int]) -> str:
        return ", ".join(o for o in (self.options[i][g] for i, g in enumerate(genes)) if o.strip())

    # ── the two NEvo stages ──────────────────────────────────────────────────
    # ``vocab`` is a module defining IMAGE_VOCAB, MOTION_VOCAB and their *_ROI_CATEGORIES
    # (default: the paper's space in nevo/vocab.py).
    @classmethod
    def for_image(cls, roi: str | None = None, constrained: bool = True,
                  vocab: ModuleType = paper_vocab) -> "PromptSpace":
        active = _active_for(roi, vocab.IMAGE_ROI_CATEGORIES) if constrained else None
        return cls(vocab.IMAGE_VOCAB, active)

    @classmethod
    def for_motion(cls, roi: str | None = None, constrained: bool = True,
                   vocab: ModuleType = paper_vocab) -> "PromptSpace":
        active = _active_for(roi, vocab.MOTION_ROI_CATEGORIES) if constrained else None
        return cls(vocab.MOTION_VOCAB, active)


def _active_for(roi: str | None, mapping: dict[str, list[str]]) -> set[str] | None:
    """Union of the ROI-specific categories over all ROI tokens.

    Returns None (= all categories) if any token has no ROI-specific entry,
    e.g. MT in the image stage or a searchlight patch.
    """
    if not roi:
        return None
    lookup = {k.lower(): v for k, v in mapping.items()}
    active: set[str] = set()
    for tok in str(roi).split(","):
        name = re.sub(r"_(lh|rh)$", "", tok.strip(), flags=re.IGNORECASE).lower()
        if name not in lookup:
            return None
        active.update(lookup[name])
    return active
