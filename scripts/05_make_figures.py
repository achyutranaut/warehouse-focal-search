"""Generate IEEE 300 DPI figures (.png/.pdf) and LaTeX/CSV tables from Phase 3 results."""

from __future__ import annotations

from src.eval.plots import generate_all_tables_and_figures


def main() -> None:
    out = generate_all_tables_and_figures()
    print("Generated Figures:")
    for p in out["figures"]:
        print(f"  - {p}")
    print("Generated Tables:")
    for p in out["tables"]:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
