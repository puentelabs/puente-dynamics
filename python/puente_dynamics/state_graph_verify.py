# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Independent pure-Python verifier for state-graph results (task T2.15).

This module intentionally avoids NumPy and does not import
``puente_dynamics.state_graph``. Tests and CLI compare its outputs to the
production module for agreement.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from puente_dynamics.rules import rule_table

_PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1))
_FULL = 0b1111


def _row_from_int(s: int, width: int) -> list[int]:
    return [(s >> i) & 1 for i in range(width)]


def _int_from_row(row: list[int]) -> int:
    return sum((b & 1) << i for i, b in enumerate(row))


def step_ring_pure(rule: int, state: int, width: int) -> int:
    """One periodic step; pure Python (LSB = site 0)."""
    table = rule_table(rule)
    row = _row_from_int(state, width)
    out = [0] * width
    for i in range(width):
        left = row[(i - 1) % width]
        center = row[i]
        right = row[(i + 1) % width]
        out[i] = table[(left << 2) | (center << 1) | right]
    return _int_from_row(out)


def ring_next_states_pure(rule: int, width: int) -> list[int]:
    if not 1 <= width <= 20:
        raise ValueError("pure verifier supports width 1..20")
    n = 1 << width
    return [step_ring_pure(rule, s, width) for s in range(n)]


@dataclass(frozen=True)
class RingStructurePure:
    rule: int
    width: int
    n_states: int
    n_cyclic: int
    n_cycles: int
    cycle_periods: dict[int, int]
    max_transient: int
    n_garden_of_eden: int
    image_size: int
    basin_sizes: list[int]


def ring_structure_pure(rule: int, width: int) -> RingStructurePure:
    nxt = ring_next_states_pure(rule, width)
    n = len(nxt)
    indeg = [0] * n
    for v in nxt:
        indeg[v] += 1
    n_goe = sum(1 for d in indeg if d == 0)
    image_size = sum(1 for d in indeg if d > 0)

    # Walk each node far enough to land on a cycle, then collect cycles.
    cyclic: set[int] = set()
    for s in range(n):
        v = s
        for _ in range(n):
            v = nxt[v]
        cyclic.add(v)

    cycles: list[list[int]] = []
    seen: set[int] = set()
    for c in sorted(cyclic):
        if c in seen:
            continue
        cyc = [c]
        seen.add(c)
        v = nxt[c]
        while v != c:
            cyc.append(v)
            seen.add(v)
            v = nxt[v]
        cycles.append(cyc)

    cyc_of = {v: i for i, cyc in enumerate(cycles) for v in cyc}
    basin = [0] * len(cycles)
    max_t = 0
    for s in range(n):
        v, t = s, 0
        while v not in cyc_of:
            v = nxt[v]
            t += 1
        basin[cyc_of[v]] += 1
        if t > max_t:
            max_t = t

    periods: dict[int, int] = {}
    for cyc in cycles:
        periods[len(cyc)] = periods.get(len(cyc), 0) + 1

    return RingStructurePure(
        rule=rule,
        width=width,
        n_states=n,
        n_cyclic=len(cyclic),
        n_cycles=len(cycles),
        cycle_periods=dict(sorted(periods.items())),
        max_transient=max_t,
        n_garden_of_eden=n_goe,
        image_size=image_size,
        basin_sizes=sorted(basin, reverse=True),
    )


def _subset_step(table: list[int], mask: int, out_bit: int) -> int:
    nxt = 0
    for p, (a, b) in enumerate(_PAIRS):
        if not (mask >> p) & 1:
            continue
        for d in (0, 1):
            if table[(a << 2) | (b << 1) | d] == out_bit:
                nxt |= 1 << (2 * b + d)
    return nxt


def image_word_count_pure(rule: int, n: int) -> int:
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


def shortest_forbidden_word_pure(rule: int) -> list[int] | None:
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


def is_surjective_pure(rule: int) -> bool:
    return shortest_forbidden_word_pure(rule) is None


def verify_against_production(
    *,
    rules: range | list[int] | None = None,
    widths: list[int] | None = None,
    image_ns: list[int] | None = None,
) -> dict:
    """Cross-check production ``state_graph`` vs this pure verifier.

    Returns a summary dict; raises ``AssertionError`` on the first mismatch.
    """
    # Import only here so this module stays NumPy-free at import time.
    from puente_dynamics import state_graph as prod

    rules = list(rules) if rules is not None else list(range(256))
    widths = widths or [4, 5, 6, 8]
    image_ns = image_ns or [0, 1, 2, 3, 4, 5, 6]
    checks = 0
    for rule in rules:
        for w in widths:
            got = prod.ring_structure(rule, w)
            ref = ring_structure_pure(rule, w)
            assert got.n_states == ref.n_states
            assert got.n_cyclic == ref.n_cyclic, (rule, w)
            assert got.n_cycles == ref.n_cycles, (rule, w)
            assert got.cycle_periods == ref.cycle_periods, (rule, w)
            assert got.max_transient == ref.max_transient, (rule, w)
            assert got.n_garden_of_eden == ref.n_garden_of_eden, (rule, w)
            assert got.image_size == ref.image_size, (rule, w)
            assert got.basin_sizes == ref.basin_sizes, (rule, w)
            checks += 1
        for n in image_ns:
            assert prod.image_word_count(rule, n) == image_word_count_pure(rule, n), (rule, n)
            checks += 1
        fw_p = prod.shortest_forbidden_word(rule)
        fw_v = shortest_forbidden_word_pure(rule)
        assert fw_p == fw_v, (rule, fw_p, fw_v)
        assert prod.is_surjective(rule) == is_surjective_pure(rule), rule
        checks += 2
    return {
        "rules": len(rules),
        "widths": widths,
        "image_ns": image_ns,
        "checks": checks,
        "ok": True,
        "label": "pure-Python verifier agrees with production state_graph",
    }


__all__ = [
    "RingStructurePure",
    "image_word_count_pure",
    "is_surjective_pure",
    "ring_next_states_pure",
    "ring_structure_pure",
    "shortest_forbidden_word_pure",
    "step_ring_pure",
    "verify_against_production",
]
