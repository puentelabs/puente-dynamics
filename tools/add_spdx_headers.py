# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Puente Labs contributors

"""One-shot helper: prepend Apache-2.0 SPDX headers to first-party sources."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY_HEADER = (
    "# SPDX-License-Identifier: Apache-2.0\n"
    "# Copyright (c) 2026 Puente Labs contributors\n\n"
)
C_HEADER = (
    "// SPDX-License-Identifier: Apache-2.0\n"
    "// Copyright (c) 2026 Puente Labs contributors\n\n"
)


def main() -> None:
    paths: list[Path] = []
    for base in ("python", "src", "tests", "tools"):
        p = ROOT / base
        if not p.exists():
            continue
        for pattern in ("*.py", "*.c", "*.cpp", "*.cu", "*.h", "*.hpp", "*.ps1"):
            paths.extend(p.rglob(pattern))
        paths.extend(p.rglob("CMakeLists.txt"))

    updated: list[Path] = []
    skipped: list[Path] = []
    for path in sorted(set(paths)):
        text = path.read_text(encoding="utf-8")
        head = "\n".join(text.splitlines()[:5])
        if "SPDX-License-Identifier" in head:
            skipped.append(path)
            continue
        suf = path.suffix.lower()
        if suf in {".py", ".ps1"} or path.name == "CMakeLists.txt":
            header = PY_HEADER
        else:
            header = C_HEADER
        if text.startswith("#!"):
            nl = text.find("\n")
            new = text[: nl + 1] + header + text[nl + 1 :] if nl >= 0 else text + "\n" + header
        else:
            new = header + text
        path.write_text(new, encoding="utf-8", newline="\n")
        updated.append(path)

    print(f"updated={len(updated)} skipped={len(skipped)}")
    for p in updated:
        print("+", p.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
