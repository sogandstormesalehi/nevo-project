"""Baseline search algorithms compared with the genetic search.

All take an ``Evaluator`` and spend its budget, exactly like ``nevo.genetic_search``.
Only active categories of the space are searched.
"""
from __future__ import annotations

import random

import numpy as np

from nevo.search import Evaluator, SearchResult


def _active_dims(ev: Evaluator) -> list[int]:
    return [i for i, a in enumerate(ev.space.active) if a and len(ev.space.options[i]) > 1]


def random_search(ev: Evaluator, batch_size: int = 16) -> SearchResult:
    """Uniform i.i.d. sampling of the space."""
    while ev.remaining > 0:
        before = ev.n_evals
        ev([ev.space.random_genes() for _ in range(min(batch_size, ev.remaining))])
        if ev.n_evals == before and all(ev.seen(ev.space.random_genes()) for _ in range(1000)):
            break                                   # space exhausted
    return ev.result()


def greedy_search(ev: Evaluator, n_init: int = 8) -> SearchResult:
    """Coordinate-wise greedy: start from the best of ``n_init`` random prompts, then repeatedly
    sweep the categories in random order, trying every option of one category with the others fixed
    and keeping the best."""
    init = [ev.space.random_genes() for _ in range(n_init)]
    scores = ev(init)
    base = list(max(zip(scores, init), key=lambda t: t[0] if t[0] is not None else -np.inf)[1])
    dims = _active_dims(ev)
    while ev.remaining > 0:
        before = ev.n_evals
        random.shuffle(dims)
        for d in dims:
            if ev.remaining <= 0:
                break
            cands = [tuple(base[:d] + [v] + base[d + 1:]) for v in range(len(ev.space.options[d]))]
            scored = [(s, c) for s, c in zip(ev(cands), cands) if s is not None]
            if scored:
                base = list(max(scored)[1])
        if ev.n_evals == before:
            break                                   # converged: a full sweep found nothing new
    return ev.result()


def hill_climb(ev: Evaluator, n_neighbors: int = 8, k_init: int = 3, k_final: int = 1,
               patience: int = 8) -> SearchResult:
    """(1+lambda) local search with random restarts.

    Each step mutates ``k`` categories of the incumbent (``k`` annealed linearly from ``k_init`` to
    ``k_final`` over the budget) to make ``n_neighbors`` candidates, and moves to the best one if it
    improves. After ``patience`` steps without improvement it restarts from a random prompt.
    """
    dims = _active_dims(ev)
    inc = ev.space.random_genes()
    s_inc = ev([inc])[0]
    stall = 0
    while ev.remaining > 0:
        k = round(k_init - (k_init - k_final) * ev.n_evals / ev.max_evals)
        k = max(k_final, min(k, len(dims)))
        cands = []
        for _ in range(min(n_neighbors, ev.remaining)):
            child = list(inc)
            for d in random.sample(dims, k):
                child[d] = random.choice([v for v in range(len(ev.space.options[d])) if v != child[d]])
            cands.append(tuple(child))
        before = ev.n_evals
        scores = [s if s is not None else -np.inf for s in ev(cands)]
        best = int(np.argmax(scores))
        if scores[best] > (s_inc if s_inc is not None else -np.inf):
            inc, s_inc, stall = cands[best], scores[best], 0
        else:
            stall += 1
        if stall >= patience or ev.n_evals == before:
            inc = ev.space.random_genes()
            s_inc, stall = ev([inc])[0], 0
    return ev.result()


ALGORITHMS = {"random": random_search, "greedy": greedy_search, "hill_climbing": hill_climb}
