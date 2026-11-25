"""Helpers shared by the experiment scripts: loading run outputs and bootstrap statistics."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def add_config_args(p) -> None:
    """``--config`` / ``--set`` with the same meaning as in scripts/run_nevo.py."""
    p.add_argument("--config", default=None, help="YAML settings file (default: built-in defaults)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override one setting, e.g. --set scorer.num_frames=48 (repeatable)")


def config_from_args(a):
    from nevo.config import load_config
    return load_config(a.config, a.overrides)


def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_runs(root: str | Path) -> list[dict]:
    """All result.json files under ``root``; adds ``dir`` and a unified ``score`` field
    (the video score for full NEvo runs, the image score for image-only runs)."""
    runs = []
    for f in sorted(Path(root).glob("**/result.json")):
        r = json.loads(f.read_text())
        r["dir"] = f.parent
        r["score"] = r.get("video_score", r.get("best_score"))
        runs.append(r)
    if not runs:
        raise FileNotFoundError(f"No result.json under {root}")
    return runs


def by_roi_seed(runs: list[dict]) -> dict[tuple[str, int], dict]:
    return {(r["roi"], int(r["seed"])): r for r in runs}


def bootstrap_ci(x, stat=np.mean, n: int = 10_000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of ``stat`` over the first axis of ``x``."""
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    boots = [stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)]
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def holm(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj.tolist()


def print_table(rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(rows[0])
    fmt = lambda v: f"{v:.4g}" if isinstance(v, float) else str(v)  # noqa: E731
    widths = [max(len(c), *(len(fmt(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(fmt(r[c]).ljust(w) for c, w in zip(cols, widths)))
