"""Budgeted black-box evaluation and the NEvo genetic search."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .space import Genes, PromptSpace

# objective(prompts) -> (scores, media); media[i] is the image/video that produced scores[i]
Objective = Callable[[list[str]], tuple[list[float], list[Any]]]


@dataclass
class SearchResult:
    best_prompt: str
    best_score: float
    best_genes: Genes
    best_media: Any
    history_best: list[float]          # best-so-far after each evaluation
    log: list[dict] = field(default_factory=list)


class Evaluator:
    """Caches scores by prompt, enforces the evaluation budget and keeps the best media only."""

    def __init__(self, space: PromptSpace, objective: Objective, max_evals: int,
                 on_eval: Callable[["Evaluator"], None] | None = None):
        self.space, self.objective, self.max_evals = space, objective, max_evals
        self.on_eval = on_eval
        self.scores: dict[str, float] = {}
        self.genes: dict[str, Genes] = {}
        self.log: list[dict] = []
        self.history_best: list[float] = []
        self.best_prompt: str | None = None
        self.best_media: Any = None

    @property
    def n_evals(self) -> int:
        return len(self.log)

    @property
    def remaining(self) -> int:
        return self.max_evals - self.n_evals

    @property
    def best_score(self) -> float:
        return self.scores[self.best_prompt] if self.best_prompt is not None else -np.inf

    def seen(self, genes: Sequence[int]) -> bool:
        return self.space.decode(genes) in self.scores

    def score_of(self, genes: Sequence[int]) -> float | None:
        return self.scores.get(self.space.decode(genes))

    def __call__(self, population: Sequence[Sequence[int]]) -> list[float | None]:
        """Evaluate unseen candidates (within budget); return each candidate's score or None."""
        todo: dict[str, Genes] = {}
        for g in population:
            p = self.space.decode(g)
            if p not in self.scores and p not in todo and len(todo) < self.remaining:
                todo[p] = tuple(g)
        if todo:
            prompts = list(todo)
            scores, media = self.objective(prompts)
            for p, s, m in zip(prompts, scores, media):
                self.scores[p], self.genes[p] = float(s), todo[p]
                if s > self.best_score:
                    self.best_prompt, self.best_media = p, m
                self.log.append({"eval": self.n_evals, "prompt": p, "genes": list(todo[p]), "score": float(s)})
                self.history_best.append(self.best_score)
            if self.on_eval:
                self.on_eval(self)
        return [self.score_of(g) for g in population]

    def result(self) -> SearchResult:
        if self.best_prompt is None:
            raise RuntimeError("Nothing was evaluated.")
        return SearchResult(self.best_prompt, self.best_score, self.genes[self.best_prompt],
                            self.best_media, list(self.history_best), list(self.log))


def genetic_search(ev: Evaluator, *, population_size: int = 20, elite_frac: float = 0.3,
                   crossover_rate: float = 0.5, mutation_rate: float = 0.2) -> SearchResult:
    """Truncation-selection GA (paper Alg. 1).

    Each generation keeps the top ``elite_frac`` of the population as parents and
    fills the population with children: with probability ``crossover_rate`` a child
    mixes two parents gene-by-gene (uniform crossover), otherwise it copies one;
    each gene is then resampled with probability ``mutation_rate``. Children whose
    prompt has already been evaluated are discarded. Runs until the budget is spent.
    """
    space = ev.space
    seen: set[str] = set()

    def fresh(genes: Genes) -> bool:
        p = space.decode(genes)
        if p in seen or p in ev.scores:
            return False
        seen.add(p)
        return True

    population: list[Genes] = []
    for _ in range(population_size * 50):
        if len(population) == population_size:
            break
        g = space.random_genes()
        if fresh(g):
            population.append(g)
    ev(population)

    while ev.remaining > 0:
        ranked = sorted(population, key=lambda g: s if (s := ev.score_of(g)) is not None else -np.inf,
                        reverse=True)
        elites = ranked[:max(1, round(len(ranked) * elite_frac))]
        children: list[Genes] = []
        for _ in range(population_size * 50):
            if len(elites) + len(children) >= population_size:
                break
            a = random.choice(elites)
            if len(elites) > 1 and random.random() < crossover_rate:
                b = random.choice(elites)
                child = [x if random.random() < 0.5 else y for x, y in zip(a, b)]
            else:
                child = list(a)
            for i in range(len(child)):
                if random.random() < mutation_rate:
                    child[i] = space.random_gene(i)
            if fresh(tuple(child)):
                children.append(tuple(child))
        if not children:
            break                                  # space exhausted around the elites
        ev(children)
        population = elites + children
    return ev.result()
