# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""CLI entrypoint (tasks T1.30 / T1.33)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from puente_dynamics import __version__
from puente_dynamics.cpu_oracle import BoundaryMode, singleton_row
from puente_dynamics.engine import evolve
from puente_dynamics.extractors import extract_column, extract_row, record_spacetime
from puente_dynamics.manifest import make_manifest
from puente_dynamics.perturbation import diff_rows, flip_site
from puente_dynamics.rules import validate_rule30_table


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="puente-dynamics", description="Puente Dynamics CLI")
    p.add_argument("--version", action="version", version=f"puente-dynamics {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("evolve", help="Evolve an elementary CA")
    e.add_argument("--rule", type=int, required=True)
    e.add_argument("--width", type=int, default=63)
    e.add_argument("--generations", type=int, default=32)
    e.add_argument(
        "--boundary",
        choices=[m.value for m in BoundaryMode if m.value != "expanding"],
        default="periodic",
    )
    e.add_argument(
        "--backend",
        choices=["cpu", "cpu_oracle", "cuda"],
        default="cpu",
        help="cpu=bitpack, cpu_oracle=dense Python, cuda=CuPy",
    )
    e.add_argument("--singleton", action="store_true", help="Use a centered singleton seed")
    e.add_argument("--json", action="store_true", help="Emit final row as JSON")
    e.add_argument("--manifest", type=str, default=None, help="Write experiment manifest JSON path")

    d = sub.add_parser("dump", help="Dump row/column/spacetime excerpt as JSON")
    d.add_argument("--rule", type=int, required=True)
    d.add_argument("--width", type=int, default=63)
    d.add_argument("--generations", type=int, default=32)
    d.add_argument("--boundary", choices=["periodic", "fixed"], default="periodic")
    d.add_argument("--singleton", action="store_true")
    d.add_argument("--what", choices=["row", "column", "spacetime"], default="row")
    d.add_argument("--t", type=int, default=None, help="Row time (default: final)")
    d.add_argument("--x", type=int, default=None, help="Column site")

    c = sub.add_parser("compare", help="Compare two backends or a single-bit perturbation")
    c.add_argument("--rule", type=int, required=True)
    c.add_argument("--width", type=int, default=63)
    c.add_argument("--generations", type=int, default=32)
    c.add_argument("--boundary", choices=["periodic", "fixed"], default="periodic")
    c.add_argument("--singleton", action="store_true")
    c.add_argument("--backend-a", default="cpu")
    c.add_argument("--backend-b", default="cpu_oracle")
    c.add_argument("--flip", type=int, default=None, help="If set, compare IC vs flip at site")

    b = sub.add_parser("bench", help="Run short Milestone-1 benchmark smoke suite")
    b.add_argument("--full", action="store_true", help="Larger sizes (still short)")
    b.add_argument("--out", type=str, default=None, help="Write JSON results")

    v = sub.add_parser("viz-check", help="Headless viz self-check (no GUI)")
    v.add_argument("--png", type=str, default=None, help="Optional PNG path (needs pygame)")

    lab = sub.add_parser("lab", help="Interactive lab (pygame); headless --steps for CI")
    lab.add_argument("--rule", type=int, default=30)
    lab.add_argument("--width", type=int, default=127)
    lab.add_argument("--generations", type=int, default=200)
    lab.add_argument("--scale", type=int, default=3)
    lab.add_argument("--backend", choices=["cpu", "cpu_oracle"], default="cpu")
    lab.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Headless: run this many generations then exit (no pygame)",
    )

    g = sub.add_parser("graph", help="Exact state-graph analysis (ring attractors / image language)")
    g.add_argument("--rule", type=int, required=True)
    g.add_argument("--width", type=int, default=16, help="Ring width for attractor structure")
    g.add_argument("--image-n", type=int, default=12, help="Length for image-word count")
    g.add_argument("--skip-ring", action="store_true")

    vg = sub.add_parser(
        "verify-graph",
        help="Cross-check state_graph vs pure-Python verifier (T2.15)",
    )
    vg.add_argument(
        "--widths",
        type=str,
        default="4,5,6,8",
        help="Comma-separated ring widths (each <= 20)",
    )
    vg.add_argument(
        "--rules",
        type=str,
        default="all",
        help="'all' or comma-separated rule ids",
    )
    vg.add_argument("--image-ns", type=str, default="0,1,2,3,4,5,6")

    sub.add_parser("selfcheck", help="Run built-in sanity checks")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "selfcheck":
        validate_rule30_table()
        print("selfcheck ok", __version__)
        return 0

    if args.cmd == "verify-graph":
        from puente_dynamics.state_graph_verify import verify_against_production

        widths = [int(x) for x in args.widths.split(",") if x.strip()]
        image_ns = [int(x) for x in args.image_ns.split(",") if x.strip()]
        if args.rules.strip().lower() == "all":
            rules: list[int] | range = range(256)
        else:
            rules = [int(x) for x in args.rules.split(",") if x.strip()]
        summary = verify_against_production(rules=rules, widths=widths, image_ns=image_ns)
        print(json.dumps(summary))
        return 0

    if args.cmd == "graph":
        from puente_dynamics.state_graph import (
            image_word_count,
            ring_structure,
            shortest_forbidden_word,
        )

        report: dict = {"rule": args.rule, "label": "exact finite computation"}
        fw = shortest_forbidden_word(args.rule)
        report["surjective"] = fw is None
        report["shortest_forbidden_word"] = fw
        n = args.image_n
        report["image_words"] = {"n": n, "count": image_word_count(args.rule, n), "of": 1 << n}
        if not args.skip_ring:
            rs = ring_structure(args.rule, args.width)
            report["ring"] = {
                "width": rs.width,
                "n_states": rs.n_states,
                "n_cycles": rs.n_cycles,
                "n_cyclic": rs.n_cyclic,
                "cycle_periods": rs.cycle_periods,
                "max_transient": rs.max_transient,
                "garden_of_eden": rs.n_garden_of_eden,
                "image_size": rs.image_size,
                "largest_basins": rs.basin_sizes[:5],
            }
        print(json.dumps(report))
        return 0

    if args.cmd == "viz-check":
        from puente_dynamics.viz import render_singleton_png, run_headless_selfcheck

        run_headless_selfcheck()
        if args.png:
            render_singleton_png(args.png)
            print("wrote", args.png)
        else:
            print("viz-check ok", __version__)
        return 0

    if args.cmd == "lab":
        from puente_dynamics.lab import LabConfig, LabSession, run_pygame

        session = LabSession(
            LabConfig(
                rule=args.rule,
                width=args.width,
                max_generations=args.generations,
                backend=args.backend,
                scale=args.scale,
            )
        )
        if args.steps is not None:
            session.config.max_generations = args.steps
            state = session.run_blocking()
            print(
                json.dumps(
                    {
                        "state": state.value,
                        "generation": session.generation,
                        "width": args.width,
                        "rule": args.rule,
                    }
                )
            )
            return 0 if state.value == "finished" else 1
        run_pygame(session)
        return 0

    if args.cmd == "evolve":
        if not args.singleton:
            print("only --singleton is implemented; pass --singleton", file=sys.stderr)
            return 2
        ic = singleton_row(args.width)
        result = evolve(
            args.rule,
            ic,
            args.generations,
            backend=args.backend,
            mode=BoundaryMode(args.boundary),
        )
        if args.manifest:
            make_manifest(
                rule=args.rule,
                generations=args.generations,
                backend=result.backend,
                boundary=args.boundary,
                initial=ic,
            ).write(args.manifest)
        if args.json:
            print(
                json.dumps(
                    {
                        "rule": result.rule,
                        "row": result.row,
                        "backend": result.backend,
                        "generations": result.generations,
                    }
                )
            )
        else:
            print("".join("█" if b else "·" for b in result.row))
        return 0

    if args.cmd == "dump":
        if not args.singleton:
            print("pass --singleton", file=sys.stderr)
            return 2
        ic = singleton_row(args.width)
        st = record_spacetime(
            args.rule,
            ic,
            args.generations,
            mode=BoundaryMode(args.boundary),
        )
        assert not isinstance(st, list)
        if args.what == "row":
            t = args.generations if args.t is None else args.t
            payload = {"t": t, "row": extract_row(st, t)}
        elif args.what == "column":
            if args.x is None:
                print("--x required for column", file=sys.stderr)
                return 2
            payload = {"x": args.x, "column": extract_column(st, args.x)}
        else:
            payload = {"spacetime": st.cells, "x0": st.x0}
        print(json.dumps(payload))
        return 0

    if args.cmd == "compare":
        if not args.singleton:
            print("pass --singleton", file=sys.stderr)
            return 2
        ic = singleton_row(args.width)
        mode = BoundaryMode(args.boundary)
        if args.flip is not None:
            from puente_dynamics.perturbation import evolve_pair

            report = evolve_pair(
                args.rule,
                ic,
                flip_site(ic, args.flip),
                args.generations,
                backend=args.backend_a,
                mode=mode,
            )
            print(json.dumps({"hamming": report.hamming, "label": report.label, "width": report.width}))
            return 0
        a = evolve(args.rule, ic, args.generations, backend=args.backend_a, mode=mode)
        b = evolve(args.rule, ic, args.generations, backend=args.backend_b, mode=mode)
        report = diff_rows(a.row, b.row)
        print(
            json.dumps(
                {
                    "hamming": report.hamming,
                    "backend_a": a.backend,
                    "backend_b": b.backend,
                    "equal": report.hamming == 0,
                }
            )
        )
        return 0

    if args.cmd == "bench":
        from puente_dynamics.benchmarks.harness import run_milestone1_smoke

        suite = run_milestone1_smoke(short=not args.full)
        text = suite.to_json()
        if args.out:
            Path(args.out).write_text(text, encoding="utf-8")
            print(f"wrote {args.out} ({len(suite.samples)} samples)")
        else:
            print(text)
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
