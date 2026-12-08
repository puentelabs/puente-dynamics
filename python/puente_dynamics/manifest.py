# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Experiment manifest writer for reproducibility (task T1.32)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from puente_dynamics import __version__


PACK = "uint64-lsb0"
COORDS = "x-right-t-down"


def ic_hash(row: Sequence[int]) -> str:
    """SHA-256 of packed bit string (MSB-first text of 0/1, UTF-8)."""
    payload = "".join("1" if (b & 1) else "0" for b in row).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


@dataclass
class ExperimentManifest:
    rule: int
    generations: int
    backend: str
    boundary: str
    width: int | None
    seed: dict[str, Any]
    software_version: str = __version__
    pack: str = PACK
    coords: str = COORDS
    t0: int = 0
    created_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    notes: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        extras = d.pop("extras", {}) or {}
        d.update(extras)
        return d

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True) + "\n"

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text(self.to_json(), encoding="utf-8")
        return p


def make_manifest(
    *,
    rule: int,
    generations: int,
    backend: str,
    boundary: str,
    initial: Sequence[int] | None = None,
    width: int | None = None,
    seed: dict[str, Any] | None = None,
    notes: str = "",
    **extras: Any,
) -> ExperimentManifest:
    if seed is None:
        if initial is None:
            raise ValueError("provide initial or seed")
        seed = {
            "kind": "dense_bits",
            "width": len(initial),
            "ic_hash": ic_hash(initial),
            # Store short ICs inline; large ICs keep hash only.
            "bits": list(initial) if len(initial) <= 256 else None,
        }
        width = width if width is not None else len(initial)
    return ExperimentManifest(
        rule=rule,
        generations=generations,
        backend=backend,
        boundary=boundary,
        width=width,
        seed=seed,
        notes=notes,
        extras=dict(extras),
    )


__all__ = [
    "COORDS",
    "PACK",
    "ExperimentManifest",
    "ic_hash",
    "make_manifest",
]
