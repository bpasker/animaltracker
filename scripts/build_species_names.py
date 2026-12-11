#!/usr/bin/env python3
"""Rebuild src/animaltracker/data/species_names.tsv from SpeciesNet's label list.

The file holds one ``<label>\t<common name>`` line for every species SpeciesNet
can name, so the archive, the alerts and the settings can show "Wild Turkey"
without the model being loaded. Run it when the model's label list changes:

    python scripts/build_species_names.py <model folder>/*.labels.*.txt

The model folder is ~/.cache/kagglehub/models/google/speciesnet/pyTorch/<version>/1.
Names that need correcting go into ``species_names.SPECIES_MAP``, which is asked
first; this file is never edited by hand.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from animaltracker.species_names import COMMON_NAMES_FILE, species_label  # noqa: E402


def display_name(common: str) -> str:
    """"white-tailed deer" -> "White-tailed Deer", in American spelling."""
    common = re.sub(r"\bgrey\b", "gray", common.strip())
    return " ".join(word[:1].upper() + word[1:] for word in common.split())


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    names = {}
    for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
        fields = line.split(";")
        # No species, or (for a handful) no common name: those show their family's.
        if len(fields) != 7 or not fields[5] or fields[6].strip() in ("", "human"):
            continue
        names[species_label(*fields[1:6])] = display_name(fields[6])
    COMMON_NAMES_FILE.parent.mkdir(exist_ok=True)
    COMMON_NAMES_FILE.write_text(
        "".join(f"{label}\t{name}\n" for label, name in sorted(names.items())), encoding="utf-8")
    print(f"{len(names)} species written to {COMMON_NAMES_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
