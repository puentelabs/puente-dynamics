# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""Checkpoint save/load for exact restart (task T1.35)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from puente_dynamics import __version__
from puente_dynamics.cpu_bitpack import pack_row, unpack_row
from puente_dynamics.cpu_oracle import BoundaryMode
from puente_dynamics.manifest import COORDS, PACK, ic_hash


@dataclass
class Checkpoint:
    rule: int
    generation: int
    width: int
    boundary: str
    row_bits: list[int]
    pack: str = PACK
    coords: str = COORDS
    software_version: str = __version__
    fixed_left: int | None = None
    fixed_right: int | None = None
    extras: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "rule": self.rule,
            "generation": self.generation,
            "width": self.width,
            "boundary": self.boundary,
            "row_bits": self.row_bits,
            "ic_hash": ic_hash(self.row_bits),
            "pack": self.pack,
            "coords": self.coords,
            "software_version": self.software_version,
            "fixed_left": self.fixed_left,
            "fixed_right": self.fixed_right,
        }
        if self.extras:
            d["extras"] = self.extras
        return d

    def write_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p

    def write_bin(self, path: str | Path) -> Path:
        """Little-endian uint64 packed row + sidecar ``path.json`` metadata."""
        p = Path(path)
        words = pack_row(self.row_bits)
        words.astype("<u8").tofile(p)
        meta = {k: v for k, v in self.to_dict().items() if k != "row_bits"}
        meta["row_bits_omitted"] = True
        meta["nwords"] = int(words.size)
        Path(str(p) + ".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return p


def save_checkpoint(
    path: str | Path,
    *,
    rule: int,
    row: Sequence[int],
    generation: int,
    boundary: BoundaryMode | str = BoundaryMode.PERIODIC,
    fixed_left: int | None = None,
    fixed_right: int | None = None,
    binary: bool = False,
) -> Checkpoint:
    boundary_s = boundary.value if isinstance(boundary, BoundaryMode) else str(boundary)
    cp = Checkpoint(
        rule=rule,
        generation=generation,
        width=len(row),
        boundary=boundary_s,
        row_bits=[b & 1 for b in row],
        fixed_left=fixed_left,
        fixed_right=fixed_right,
    )
    if binary:
        cp.write_bin(path)
    else:
        cp.write_json(path)
    return cp


def load_checkpoint(path: str | Path) -> Checkpoint:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    # Full JSON checkpoint (contains row_bits)
    if p.suffix == ".json":
        data = json.loads(text)
        if "row_bits" in data:
            return Checkpoint(
                rule=int(data["rule"]),
                generation=int(data["generation"]),
                width=int(data["width"]),
                boundary=str(data["boundary"]),
                row_bits=[b & 1 for b in data["row_bits"]],
                pack=data.get("pack", PACK),
                coords=data.get("coords", COORDS),
                software_version=data.get("software_version", ""),
                fixed_left=data.get("fixed_left"),
                fixed_right=data.get("fixed_right"),
                extras=data.get("extras"),
            )
        raise ValueError("JSON checkpoint missing row_bits; pass the .bin path for binary form")

    meta_path = Path(str(p) + ".json")
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing sidecar {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    width = int(meta["width"])
    words = np.fromfile(p, dtype="<u8")
    row = unpack_row(words.astype(np.uint64, copy=False), width)
    return Checkpoint(
        rule=int(meta["rule"]),
        generation=int(meta["generation"]),
        width=width,
        boundary=str(meta["boundary"]),
        row_bits=row,
        pack=meta.get("pack", PACK),
        coords=meta.get("coords", COORDS),
        software_version=meta.get("software_version", ""),
        fixed_left=meta.get("fixed_left"),
        fixed_right=meta.get("fixed_right"),
        extras=meta.get("extras"),
    )


__all__ = ["Checkpoint", "load_checkpoint", "save_checkpoint"]
