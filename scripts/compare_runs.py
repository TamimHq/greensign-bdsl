"""Compare a new run against the published reference runs.

    python scripts/compare_runs.py repro-colab                  # against every reference machine
    python scripts/compare_runs.py repro-colab i3-1115g4-ubuntu # against one

SVM, SCDT-NS and LOT-NS are deterministic: their accuracy should match the
reference to 0.1 point. The neural models depend on floating-point order, which
differs between CPUs; on the four reference machines they varied by up to 1.1
points, so up to 1.5 points counts as a match. Energy is not compared, because it
depends on the machine (that is the subject of the study).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import summarize  # noqa: E402

REFERENCE = ["i3-1115g4-ubuntu", "i3-1115g4-4t", "epyc-7b12-8t", "xeon-2.10ghz-2t"]
TOLERANCE = {"svm": 0.001, "scdt_ns": 0.001, "lot_ns": 0.001, "bilstm": 0.015, "transformer": 0.015}


def rows_by_key(rows):
    rows = rows + summarize.fold_rows(rows)
    return {(r["machine"], r["model"], r["protocol"]): r for r in rows
            if r["name"] in ("final", "signers_cv") or r["protocol"] == "signers_cv"}


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        sys.exit(__doc__)
    new, refs = argv[0], argv[1:] or REFERENCE
    table = rows_by_key(summarize.load(ROOT / "results"))
    mine = {(m, p): r for (mach, m, p), r in table.items() if mach == new}
    if not mine:
        sys.exit(f"no results for machine '{new}' in results/{new}/")
    print(f"{'model':<12}{'protocol':<14}{'new':>8}" + "".join(f"{x[:16]:>18}" for x in refs) + "  verdict")
    bad = 0
    for (model, proto), r in sorted(mine.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        cells, ok = [], True
        for ref in refs:
            other = table.get((ref, model, proto))
            if other is None:
                cells.append(f"{'-':>18}")
                continue
            diff = r["accuracy"] - other["accuracy"]
            ok &= abs(diff) <= TOLERANCE.get(model, 0.015) + 1e-9
            cells.append(f"{other['accuracy']:>11.1%} ({diff * 100:+.1f})")
        bad += not ok
        print(f"{summarize.LABELS.get(model, model):<12}{proto:<14}{r['accuracy']:>8.1%}" + "".join(cells)
              + ("  match" if ok else "  DIFFERENT"))
    print(f"\n{len(mine) - bad} of {len(mine)} rows match the reference "
          f"(deterministic models within 0.1 point, neural within 1.5).")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
