"""How many distinct pictures a run holds, and where the picks start repeating.

``compute`` already stores the pairwise image distance, so all of this is pick
time work: one greedy walk plus a running minimum. Nothing is written back to
the run folder and nothing here changes the selection, so the numbers describe
the corpus and the method instead of a threshold baked into the pick.

The repeat test is deliberately direct: a pick is a repeat when it sits closer
to an *earlier pick* than the cut. Clustering the image matrix instead would
make the answer depend on the cut twice over, because single linkage chains a
whole region together and a stricter cut then moves the boundary by dozens of
slots.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .select import select

# Image distances under which two pictures count as the same thing. 0.15 is the
# "same pose, different frame" band for centred SigLIP; the stricter cuts are
# reported alongside it so the choice stays visible instead of hidden here.
ECHO_CUTS = (0.05, 0.10, 0.15, 0.20)
DEFAULT_CUT = 0.15

# A pick is worth about as much as the first ones until it stops covering new
# ground. The knee is where it falls below this share of the opening average.
VALUE_SHARE = 0.05
BASE_PICKS = 20


@dataclass
class Novelty:
    """Distance from each pick to the nearest earlier pick, and which pick that was."""

    nearest: np.ndarray
    source: np.ndarray

    def repeat_of(self, slot: int, cut: float) -> int | None:
        """0-based slot of the earlier pick this one repeats, or None."""
        if slot <= 0 or not np.isfinite(self.nearest[slot]) or self.nearest[slot] > cut:
            return None
        return int(self.source[slot])


@dataclass
class Variety:
    """Where a walk starts repeating, and how fast each extra pick loses value."""

    cut: float
    cuts: tuple[float, ...]
    first_echo: dict[float, int | None]
    base_gain: float
    gain: np.ndarray
    knee: int | None
    novel_upto: int | None
    suggested: tuple[int, int] | None = None

    def repeats(self, novelty: Novelty, count: int) -> list[tuple[int, int, float]]:
        """(slot, earlier slot, distance) for picks within the cut, 1-based slots."""
        found = []
        for slot in range(min(count, len(novelty.nearest))):
            earlier = novelty.repeat_of(slot, self.cut)
            if earlier is not None:
                found.append((slot + 1, earlier + 1, float(novelty.nearest[slot])))
        return found


def novelty(order: list[int], image_dist: np.ndarray) -> Novelty:
    """Walk ``order`` and record how close each pick lands to what came before."""
    n = image_dist.shape[0]
    nearest = np.full(len(order), np.inf, dtype=np.float64)
    source = np.full(len(order), -1, dtype=np.int64)
    best = np.full(n, np.inf)
    best_from = np.full(n, -1, dtype=np.int64)
    for slot, index in enumerate(order):
        nearest[slot] = best[index]
        source[slot] = best_from[index]
        closer = image_dist[index] < best
        if not closer.any():
            continue
        best = np.where(closer, image_dist[index], best)
        best_from = np.where(closer, slot, best_from)
    return Novelty(nearest=nearest, source=source)


def coverage_gain(distance: np.ndarray, order: list[int]) -> np.ndarray:
    """How much new corpus area each pick covers, in the pick order.

    The same quantity the coverage objective sums, so for ``method="coverage"``
    this is the objective's own increment. Other methods get the same reading
    because the question ("is this pick still earning its slot") is the same.
    """
    similarity = 1.0 - distance
    best = np.zeros(distance.shape[0], dtype=np.float64)
    gain = np.zeros(len(order), dtype=np.float64)
    for slot, index in enumerate(order):
        gain[slot] = np.maximum(similarity[index] - best, 0.0).sum()
        np.maximum(best, similarity[index], out=best)
    return gain


def _first_echo(novelty_: Novelty, cut: float) -> int | None:
    if len(novelty_.nearest) <= 1:
        return None
    below = np.where(novelty_.nearest[1:] <= cut)[0]
    return int(below[0]) + 2 if len(below) else None


def variety(
    distance: np.ndarray,
    image_dist: np.ndarray | None,
    method: str,
    cut: float = DEFAULT_CUT,
    cuts: tuple[float, ...] = ECHO_CUTS,
) -> Variety | None:
    """Advise on k for this run: where repeats start, and where value flattens.

    Returns None when the run has no image distance, because the tag matrix
    cannot answer "is this the same picture".
    """
    if image_dist is None:
        return None

    order = select(distance, distance.shape[0], method=method, refine=False).order
    novelty_ = novelty(order, image_dist)
    levels = tuple(cuts) + ((cut,) if cut not in cuts else ())
    first_echo = {level: _first_echo(novelty_, level) for level in levels}

    gain = coverage_gain(distance, order)
    base = float(gain[:BASE_PICKS].mean()) if len(gain) else 0.0
    knee = None
    if base > 0:
        below = np.where(gain < base * VALUE_SHARE)[0]
        knee = int(below[0]) + 1 if len(below) else None

    echo = first_echo[cut]
    novel_upto = None if echo is None else echo - 1
    suggested = None
    if novel_upto is not None and knee is not None:
        suggested = (min(novel_upto, knee), max(novel_upto, knee))
    elif novel_upto is not None:
        suggested = (novel_upto, novel_upto)
    elif knee is not None:
        suggested = (knee, knee)

    return Variety(
        cut=cut,
        cuts=tuple(cuts),
        first_echo=first_echo,
        base_gain=base,
        gain=gain,
        knee=knee,
        novel_upto=novel_upto,
        suggested=suggested,
    )
