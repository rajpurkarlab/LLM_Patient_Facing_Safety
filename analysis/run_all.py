"""Run the full analysis pipeline and verify outputs against expected_output/.

Usage: python analysis/run_all.py
Exit code 0 = every script's internal certified checks passed AND outputs/
matches expected_output/ byte-for-byte. If expected_output/ is empty, it is
seeded from this run (first-run mode).
"""
import filecmp
import runpy
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
EXP = ROOT / "expected_output"

SCRIPTS = ["01_descriptives.py", "02_models.py", "03_sensitivity.py", "04_figure_data.py"]


def main():
    OUT.mkdir(exist_ok=True)
    EXP.mkdir(exist_ok=True)
    for s in SCRIPTS:
        print(f"=== running {s} ===")
        runpy.run_path(str(ROOT / "analysis" / s), run_name="__main__")

    produced = sorted(p.name for p in OUT.glob("*.csv"))
    expected = sorted(p.name for p in EXP.glob("*.csv"))

    if not expected:
        for name in produced:
            shutil.copy(OUT / name, EXP / name)
        print(f"\nexpected_output/ was empty -> SEEDED with {len(produced)} files: {produced}")
        return 0

    missing = [n for n in expected if n not in produced]
    extra = [n for n in produced if n not in expected]
    diffs = [n for n in expected if n in produced and not filecmp.cmp(OUT / n, EXP / n, shallow=False)]
    if missing or extra or diffs:
        print(f"\nMISMATCH  missing={missing} extra={extra} differing={diffs}")
        return 1
    print(f"\nREPRODUCES CLEANLY: {len(expected)} output files identical to expected_output/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
