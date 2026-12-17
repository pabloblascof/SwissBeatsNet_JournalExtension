"""Validate results/registry.jsonl. Exit non-zero on any violation.

Run as `make registry-check` or `python -m scripts.validate_registry`.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.registry import REGISTRY_PATH, RegistryError, paper_ready, read


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    path = Path(argv[0]) if argv else REGISTRY_PATH

    if not path.exists():
        print(f"registry not found at {path} (no runs recorded yet) -- OK")
        return 0

    try:
        rows = list(read(path))
    except RegistryError as exc:
        print(f"INVALID: {exc}")
        return 1

    ready = paper_ready(rows)
    provisional = sum(1 for r in rows if r["provisional"])
    runs = len({r["run_id"] for r in rows})

    print(f"{path}: {len(rows)} rows across {runs} run(s) -- schema OK")
    print(f"  provisional rows (never cited in the paper): {provisional}")
    print(f"  groups meeting >=3 seeds + bootstrap CIs:     {len(ready)}")
    if not ready and rows:
        print("  note: nothing here is citable yet.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
