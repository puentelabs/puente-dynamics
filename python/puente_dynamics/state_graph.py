# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Rule-agnostic exact state-graph analysis for elementary CA (task T2.12).

Two exact, finite constructions, valid for all 256 rules:

1. **Ring functional graph** (periodic width ``W``): the map ``f: {0,1}^W -> {0,1}^W``
   over all ``2^W`` configurations, with cycle/transient/basin structure and
   Garden-of-Eden (no-predecessor) counts.
2. **Open-boundary preimage automaton**: a length-``n`` word has a radius-1
   preimage of length ``n+2`` iff the subset automaton over adjacent-pair states
   accepts it. Gives exact image-word counts, shortest forbidden (Garden-of-Eden)
   words, and a surjectivity test (Hedlund: surjective iff no forbidden word).

Everything here is exact combinatorics, not sampling. Results are DERIVED AND CHECKED
against brute force in ``tests/correctness/test_state_graph.py``.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from puente_dynamics.rules import rule_table

MAX_RING_WIDTH = 26  # 2^26 states * 8 B ~ 512 MiB per int64 array; callers may lower.


# --------------------------------------------------------------------------- ring


def ring_next_states(rule: int, width: int) -> np.ndarray:
    """Next-state array for every ring configuration.

    Index ``s`` encodes the row with site ``i`` in bit ``i`` (LSB = site 0), matching
    ``docs/COORDINATES.md``. Periodic boundary. Returns ``uint32`` for ``W <= 32``.
    """
    if not 1 <= width <= MAX_RING_WIDTH:
        raise ValueError(f"width must be in 1..{MAX_RING_WIDTH}")
    table = rule_table(rule)
    n = 1 << width
    x = np.arange(n, dtype=np.uint64)
    full = np.uint64(n - 1)
    one = np.uint64(1)
    w = np.uint64(width)
    # left neighbour of site i is site i-1 -> shift bits up by one (wrap); right is i+1.
    left = ((x << one) | (x >> (w - one))) & full if width > 1 else x
    right = ((x >> one) | (x << (w - one))) & full if width > 1 else x
    out = np.zeros(n, dtype=np.uint64)
    for code in range(8):
        if not table[code]:
            continue
        cl, cc, cr = (code >> 2) & 1, (code >> 1) & 1, code & 1
        m = full
        m = m & (left if cl else ~left)
        m = m & (x if cc else ~x)
        m = m & (right if cr else ~right)
        out |= m
    return (out & full).astype(np.uint32)


@dataclass(frozen=True)
class RingStructure:
    rule: int
    width: int
    n_states: int
    n_cyclic: int
    n_cycles: int
    cycle_periods: dict[int, int]
    """period -> number of cycles with that period."""
    max_transient: int
    n_garden_of_eden: int
    image_size: int
    basin_sizes: list[int]
    """Basin size of each cycle (including the cycle itself), sorted descending."""
    label: str = "exact finite-ring structure"


def ring_structure(rule: int, width: int) -> RingStructure:
    """Exact attractor structure of the periodic-ring functional graph."""
    nxt = ring_next_states(rule, width).astype(np.int64)
    n = nxt.size

    indeg = np.bincount(nxt, minlength=n).astype(np.int64)
    n_goe = int(np.count_nonzero(indeg == 0))
    image_size = int(np.count_nonzero(indeg > 0))

    # Peel in-degree-0 nodes layer by layer: leftover nodes are exactly the cyclic ones.
    weight = np.ones(n, dtype=np.int64)
    removed = np.zeros(n, dtype=bool)
    frontier = np.flatnonzero(indeg == 0)
    max_transient = 0
    while frontier.size:
        max_transient += 1  # each peel round is one more step of longest transient
        removed[frontier] = True
        np.add.at(weight, nxt[frontier], weight[frontier])
        dec = np.bincount(nxt[frontier], minlength=n)
        touched = np.flatnonzero(dec)
        indeg[touched] -= dec[touched]
        frontier = touched[(indeg[touched] == 0) & ~removed[touched]]

    cyclic = np.flatnonzero(~removed)
    n_cyclic = int(cyclic.size)
    if n_cyclic == 0:  # pragma: no cover - a finite functional graph always has a cycle
        raise AssertionError("functional graph without a cycle")

    # Cycle labels by pointer doubling restricted to cyclic nodes: label = min id on orbit.
    label = np.arange(n, dtype=np.int64)
    jump = nxt.copy()
    steps = 1
    while steps < n_cyclic:
        label[cyclic] = np.minimum(label[cyclic], label[jump[cyclic]])
        jump = jump[jump]
        steps <<= 1
    # One extra pass makes the minimum stable on the whole orbit.
    label[cyclic] = np.minimum(label[cyclic], label[jump[cyclic]])

    cyc_labels = label[cyclic]
    uniq, counts = np.unique(cyc_labels, return_counts=True)
    periods: dict[int, int] = {}
    for p in counts.tolist():
        periods[int(p)] = periods.get(int(p), 0) + 1

    basin = np.zeros(uniq.size, dtype=np.int64)
    idx = np.searchsorted(uniq, cyc_labels)
    np.add.at(basin, idx, weight[cyclic])

    return RingStructure(
        rule=rule,
        width=width,
        n_states=n,
        n_cyclic=n_cyclic,
        n_cycles=int(uniq.size),
        cycle_periods=dict(sorted(periods.items())),
        max_transient=max_transient,
        n_garden_of_eden=n_goe,
        image_size=image_size,
        basin_sizes=sorted((int(b) for b in basin), reverse=True),
    )


# ------------------------------------------------------------------ preimage automaton

# Pair state (a, b) is encoded as 2*a + b in 0..3. A subset of pair states is a 4-bit mask.
_PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1))


def _subset_step(table: list[int], mask: int, out_bit: int) -> int:
    """Subset reachable after reading output bit ``out_bit`` from pair-state subset ``mask``."""
    nxt = 0
    for p, (a, b) in enumerate(_PAIRS):
        if not (mask >> p) & 1:
            continue
        for d in (0, 1):
            if table[(a << 2) | (b << 1) | d] == out_bit:
                nxt |= 1 << (2 * b + d)
    return nxt


_FULL = 0b1111


def image_word_count(rule: int, n: int) -> int:
    """Number of distinct length-``n`` words that have a radius-1 preimage of length ``n+2``."""
    if n < 0:
        raise ValueError("n must be >= 0")
    table = rule_table(rule)
    dist: dict[int, int] = {_FULL: 1}
    for _ in range(n):
        nd: dict[int, int] = {}
        for mask, cnt in dist.items():
            for c in (0, 1):
                m2 = _subset_step(table, mask, c)
                if m2:
                    nd[m2] = nd.get(m2, 0) + cnt
        dist = nd
    return sum(dist.values())


def shortest_forbidden_word(rule: int) -> list[int] | None:
    """Shortest word with no preimage (Garden-of-Eden word), or ``None`` if none exists.

    ``None`` is equivalent to surjectivity of the CA on the full shift (Hedlund /
    Moore-Myhill), and the search is exact: the subset automaton has at most 16 states.
    """
    table = rule_table(rule)
    start = _FULL
    seen: dict[int, tuple[int, int] | None] = {start: None}
    queue: deque[int] = deque([start])
    while queue:
        mask = queue.popleft()
        for c in (0, 1):
            m2 = _subset_step(table, mask, c)
            if m2 == 0:
                word = [c]
                cur = mask
                while seen[cur] is not None:
                    prev, bit = seen[cur]  # type: ignore[misc]
                    word.append(bit)
                    cur = prev
                word.reverse()
                return word
            if m2 not in seen:
                seen[m2] = (mask, c)
                queue.append(m2)
    return None


def is_surjective(rule: int) -> bool:
    """True iff the CA is onto (no forbidden words)."""
    return shortest_forbidden_word(rule) is None


def has_preimage(rule: int, word: list[int]) -> bool:
    """Whether ``word`` has a radius-1 preimage of length ``len(word) + 2``."""
    table = rule_table(rule)
    mask = _FULL
    for c in word:
        mask = _subset_step(table, mask, c & 1)
        if not mask:
            return False
    return True


def image_growth_rate(rule: int, n: int) -> float:
    """``log2(image_word_count(n)) / n``: finite-n estimate of the image's topological entropy.

    A measurement at length ``n``; the exact limit is the log of the spectral radius of
    the subset automaton's reachable transfer matrix.
    """
    import math

    if n <= 0:
        raise ValueError("n must be positive")
    return math.log2(image_word_count(rule, n)) / n


__all__ = [
    "MAX_RING_WIDTH",
    "RingStructure",
    "has_preimage",
    "image_growth_rate",
    "image_word_count",
    "is_surjective",
    "ring_next_states",
    "ring_structure",
    "shortest_forbidden_word",
]
