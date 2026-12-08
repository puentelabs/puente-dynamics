# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""State-graph module vs brute force (T2.12)."""

from __future__ import annotations

import itertools

import pytest

from puente_dynamics.cpu_oracle import BoundaryMode, step_row
from puente_dynamics.state_graph import (
    has_preimage,
    image_word_count,
    is_surjective,
    ring_next_states,
    ring_structure,
    shortest_forbidden_word,
)


def _to_row(s: int, w: int) -> list[int]:
    return [(s >> i) & 1 for i in range(w)]


def _to_int(row: list[int]) -> int:
    return sum(b << i for i, b in enumerate(row))


@pytest.mark.parametrize("width", [1, 2, 3, 5, 6])
def test_ring_next_matches_oracle_all_rules(width):
    for rule in range(256):
        nxt = ring_next_states(rule, width)
        for s in range(1 << width):
            expect = _to_int(step_row(rule, _to_row(s, width), mode=BoundaryMode.PERIODIC))
            assert int(nxt[s]) == expect, (rule, width, s)


def _brute_structure(rule: int, width: int):
    n = 1 << width
    nxt = [int(v) for v in ring_next_states(rule, width)]
    indeg = [0] * n
    for v in nxt:
        indeg[v] += 1
    # Cyclic nodes: those on a cycle, found by walking n steps.
    cyclic = set()
    for s in range(n):
        v = s
        for _ in range(n):
            v = nxt[v]
        cyclic.add(v)
    cycles = []
    seen = set()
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
    # Basin of each cycle and max transient.
    cyc_of = {v: i for i, cyc in enumerate(cycles) for v in cyc}
    basin = [0] * len(cycles)
    max_t = 0
    for s in range(n):
        v, t = s, 0
        while v not in cyc_of:
            v = nxt[v]
            t += 1
        basin[cyc_of[v]] += 1
        max_t = max(max_t, t)
    periods: dict[int, int] = {}
    for cyc in cycles:
        periods[len(cyc)] = periods.get(len(cyc), 0) + 1
    return {
        "n_cyclic": len(cyclic),
        "n_cycles": len(cycles),
        "periods": dict(sorted(periods.items())),
        "max_transient": max_t,
        "goe": sum(1 for d in indeg if d == 0),
        "image": sum(1 for d in indeg if d > 0),
        "basins": sorted(basin, reverse=True),
    }


@pytest.mark.parametrize("width", [4, 5, 7, 8])
def test_ring_structure_matches_brute_force_all_rules(width):
    for rule in range(256):
        got = ring_structure(rule, width)
        ref = _brute_structure(rule, width)
        assert got.n_states == 1 << width
        assert got.n_cyclic == ref["n_cyclic"], (rule, width)
        assert got.n_cycles == ref["n_cycles"], (rule, width)
        assert got.cycle_periods == ref["periods"], (rule, width)
        assert got.max_transient == ref["max_transient"], (rule, width)
        assert got.n_garden_of_eden == ref["goe"], (rule, width)
        assert got.image_size == ref["image"], (rule, width)
        assert got.basin_sizes == ref["basins"], (rule, width)
        assert sum(got.basin_sizes) == got.n_states
        assert sum(p * c for p, c in got.cycle_periods.items()) == got.n_cyclic


def test_known_trivial_rules():
    z = ring_structure(0, 8)
    assert z.n_cycles == 1 and z.n_cyclic == 1 and z.max_transient == 1
    ident = ring_structure(204, 8)
    assert ident.n_cycles == 256 and ident.max_transient == 0
    assert ident.n_garden_of_eden == 0


def _brute_image_words(rule: int, n: int) -> set[tuple[int, ...]]:
    out = set()
    for pre in itertools.product((0, 1), repeat=n + 2):
        img = tuple(
            step_row(rule, list(pre), mode=BoundaryMode.FIXED)[i] for i in range(1, n + 1)
        ) if False else None
        # Open-boundary image: cell i (1..n) sees pre[i-1], pre[i], pre[i+1].
        from puente_dynamics.rules import rule_table

        t = rule_table(rule)
        img = tuple(t[(pre[i - 1] << 2) | (pre[i] << 1) | pre[i + 1]] for i in range(1, n + 1))
        out.add(img)
    return out


def test_image_word_count_matches_brute_force_all_rules():
    for rule in range(256):
        for n in range(0, 7):
            assert image_word_count(rule, n) == len(_brute_image_words(rule, n)), (rule, n)


def test_forbidden_words_exact_against_brute_force():
    for rule in range(256):
        w = shortest_forbidden_word(rule)
        images = {n: _brute_image_words(rule, n) for n in range(1, 8)}
        # Brute-force shortest forbidden length within 1..7.
        brute_len = None
        for n in range(1, 8):
            if len(images[n]) < (1 << n):
                brute_len = n
                break
        if w is None:
            assert brute_len is None, rule
        else:
            assert not has_preimage(rule, w)
            if brute_len is not None:
                assert len(w) == brute_len, (rule, w, brute_len)
            else:
                assert len(w) > 7


def _preimage_counts(rule: int, n: int) -> dict[tuple[int, ...], int]:
    from puente_dynamics.rules import rule_table

    t = rule_table(rule)
    counts: dict[tuple[int, ...], int] = {}
    for pre in itertools.product((0, 1), repeat=n + 2):
        img = tuple(t[(pre[i - 1] << 2) | (pre[i] << 1) | pre[i + 1]] for i in range(1, n + 1))
        counts[img] = counts.get(img, 0) + 1
    return counts


def test_surjectivity_matches_balanced_preimage_criterion():
    """Independent check: onto iff every word of every length has exactly 4 preimages."""
    surj = {r for r in range(256) if is_surjective(r)}
    for rule in range(256):
        balanced = all(
            len(c) == 1 << n and set(c.values()) == {4}
            for n in range(1, 7)
            for c in [_preimage_counts(rule, n)]
        )
        assert balanced == (rule in surj), rule
    assert is_surjective(30) and is_surjective(90) and is_surjective(150)
    assert not is_surjective(110) and not is_surjective(0)
    assert all(r in surj for r in (15, 51, 60, 170, 204))
