#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Claim or release a task row in docs/AGENT_TASKS.md."""

from __future__ import annotations

import argparse
import datetime as dt
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BOARD = ROOT / "docs" / "AGENT_TASKS.md"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task_id", help="e.g. T1.10")
    p.add_argument("--owner", required=True, help="Agent or human name")
    p.add_argument(
        "--status",
        choices=["claimed", "open", "done", "blocked"],
        default="claimed",
    )
    p.add_argument("--done", default="", help="Commit SHA or PR when status=done")
    p.add_argument("--notes", default="")
    args = p.parse_args()

    text = BOARD.read_text(encoding="utf-8")
    # Match markdown table rows starting with | T1.10 |
    pattern = re.compile(
        rf"^(\| {re.escape(args.task_id)} \|.*?\|) ([a-z]+) (\| )(.*?)( \| )(.*?)( \| )(.*?)( \| )(.*)(\s*)$",
        re.M,
    )
    # Columns after Depends: Status | Owner | Claimed | Done | Notes |
    # Simpler line-based parse:
    lines = text.splitlines(keepends=True)
    out = []
    found = False
    for line in lines:
        if line.startswith(f"| {args.task_id} |"):
            parts = [c.strip() for c in line.strip().strip("|").split("|")]
            # ID Task Feature Depends Status Owner Claimed Done Notes
            if len(parts) < 9:
                print("unexpected table shape", parts, file=sys.stderr)
                return 1
            parts[4] = args.status
            parts[5] = args.owner if args.status != "open" else "—"
            if args.status == "claimed":
                parts[6] = utc_now()
            elif args.status == "open":
                parts[5] = "—"
                parts[6] = "—"
                parts[7] = "—"
            if args.status == "done":
                parts[7] = args.done or parts[7]
                if parts[6] in {"—", "-"}:
                    parts[6] = utc_now()
            if args.notes:
                parts[8] = args.notes
            line = "| " + " | ".join(parts) + " |\n"
            found = True
        out.append(line)
    if not found:
        print(f"task {args.task_id} not found", file=sys.stderr)
        return 1
    BOARD.write_text("".join(out), encoding="utf-8")
    print(f"{args.task_id} -> {args.status} by {args.owner}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
