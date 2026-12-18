"""Reciprocal-rank fusion (Cormack et al., 2009): score(d) = sum over rankings of 1 / (k + rank)."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence


def rrf(rankings: Iterable[Sequence[Hashable]], k: int = 60, weights: Sequence[float] | None = None) -> list[tuple[Hashable, float]]:
    scores: dict[Hashable, float] = defaultdict(float)
    for i, ranking in enumerate(rankings):
        w = weights[i] if weights else 1.0
        seen = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] += w / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], str(kv[0])))
