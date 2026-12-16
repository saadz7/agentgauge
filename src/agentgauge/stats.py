"""The small amount of statistics an eval needs. Standard library only."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence


def wilson(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a pass rate. Stays sensible at 0% and 100%, unlike the textbook formula."""
    if trials == 0:
        return 0.0, 1.0
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def paired_bootstrap(
    differences: Sequence[float], samples: int = 10_000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for the mean per-case difference.

    Resamples cases, not individual trials: repeated trials of one case are not independent
    evidence, and treating them as such makes every change look significant.
    """
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(samples))
    return means[int(samples * 0.025)], means[int(samples * 0.975) - 1]


def sign_flip_p(differences: Sequence[float], samples: int = 10_000, seed: int = 0) -> float:
    """Two-sided p-value: how often would random sign flips look at least this different?

    Exact when there are few enough changed cases to enumerate, sampled otherwise.
    """
    changed = [d for d in differences if d]
    if not changed:
        return 1.0
    observed = abs(sum(changed)) - 1e-12
    n = len(changed)
    if 2**n <= samples:
        extreme = sum(
            abs(sum(d if mask >> i & 1 else -d for i, d in enumerate(changed))) >= observed
            for mask in range(2**n)
        )
        return extreme / 2**n
    rng = random.Random(seed)
    extreme = sum(abs(sum(d * rng.choice((-1, 1)) for d in changed)) >= observed for _ in range(samples))
    return (extreme + 1) / (samples + 1)


def cohens_kappa(a: Sequence[bool], b: Sequence[bool]) -> float:
    """Agreement beyond chance between two sets of labels. 1 is perfect, 0 is guessing."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equally long, non-empty label lists")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    chance = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if chance == 1 else (observed - chance) / (1 - chance)
