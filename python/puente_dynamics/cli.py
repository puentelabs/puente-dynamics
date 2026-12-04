"""CLI entrypoint (Milestone 1 stub)."""

from __future__ import annotations

import argparse
import json
import sys

from puente_dynamics import __version__
from puente_dynamics.cpu_oracle import BoundaryMode, singleton_row
from puente_dynamics.engine import evolve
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

    sub.add_parser("selfcheck", help="Run built-in sanity checks")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "selfcheck":
        validate_rule30_table()
        print("selfcheck ok", __version__)
        return 0
    if args.cmd == "evolve":
        if not args.singleton:
            print("only --singleton is implemented in the stub; pass --singleton", file=sys.stderr)
            return 2
        ic = singleton_row(args.width)
        result = evolve(
            args.rule,
            ic,
            args.generations,
            backend=args.backend,
            mode=BoundaryMode(args.boundary),
        )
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
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
