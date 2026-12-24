#!/usr/bin/env python3
"""Apply mechanical, auditable build fixes to the Phase 2 manuscript copy."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BIB = ROOT / "refs.bib"
MAIN = ROOT / "main.tex"


def split_bib_entries(text: str) -> tuple[str, list[tuple[str, str]]]:
    starts = list(re.finditer(r"(?m)^@\w+\s*\{\s*([^,\s]+)\s*,", text))
    if not starts:
        raise RuntimeError("No BibTeX entries found")
    prefix = text[: starts[0].start()]
    entries: list[tuple[str, str]] = []
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(text)
        entries.append((match.group(1), text[match.start() : end]))
    return prefix, entries


def clean_bibliography() -> None:
    original = BIB.read_text(encoding="utf-8")
    prefix, entries = split_bib_entries(original)
    counts = Counter(key.casefold() for key, _ in entries)
    seen: set[str] = set()
    kept: list[str] = []
    removed: list[str] = []

    for key, block in entries:
        folded = key.casefold()
        if folded in seen:
            removed.append(key)
            continue
        seen.add(folded)

        if folded == "desidr1":
            block, replacements = re.subn(
                r"(?m)^\s*author\s*=.*$",
                "       author = {{DESI Collaboration}},",
                block,
                count=1,
            )
            if replacements != 1:
                raise RuntimeError("Could not replace malformed desiDR1 author field")
        kept.append(block)

    cleaned = prefix + "".join(kept)
    BIB.write_text(cleaned, encoding="utf-8")
    print(f"Removed {len(removed)} duplicate BibTeX entries: {', '.join(removed)}")
    print(
        "Duplicate keys before cleanup: "
        + ", ".join(sorted(key for key, count in counts.items() if count > 1))
    )


def clean_main() -> None:
    original = MAIN.read_text(encoding="utf-8")
    cleaned = original.replace(r"\ion{H}{i}", r"\ion{H}{I}")
    if cleaned == original:
        raise RuntimeError("Expected radio-section ionization token was not found")
    MAIN.write_text(cleaned, encoding="utf-8")
    print("Normalized the H I ionization token in the radio appendix")


if __name__ == "__main__":
    clean_bibliography()
    clean_main()
