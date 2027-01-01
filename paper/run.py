"""One entry point for checks, separate daily-model refits and rendering. No network access."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
S = HERE / "supplement"


def verify():
    seen = set()
    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        f = (HERE / rel).resolve()
        if not f.is_relative_to(HERE) or rel in seen or sha256(f.read_bytes()).hexdigest() != digest:
            raise ValueError("Missing or modified paper file: " + rel)
        seen.add(rel)
        if f.suffix == ".py":
            compile(f.read_bytes(), rel, "exec")
    with (S / "S1_S2_112.tsv").open(encoding="utf-8-sig", newline="") as src:
        cases = list(csv.DictReader(src, delimiter="\t"))
    assert len(cases) == 112
    for target in ("GUN", "HAFTA"):
        rows = [r for r in cases if r["hedef"] == target]
        assert len(rows) == 56 and len({(r["ref"], r["cmp"]) for r in rows}) == 52
        for size in (42, 14):
            family = sorted([r for r in rows if int(r["family"]) == size], key=lambda r: float(r["p_wilcoxon"]))
            assert len(family) == size and sorted(int(r["row"]) for r in family) == list(range(1, size+1))
            prev = 0
            for i, row in enumerate(family):
                p = float(row["p_wilcoxon"])
                assert 0 <= p <= 1
                prev = min(1, max(prev, p * (size-i)))
                assert abs(prev - float(row["p_holm_hedef"])) <= 1.e-11 * prev
                assert int(prev < .05) == int(row["reject_0.05"])
    assert len(json.loads((S / "S5_selection.json").read_text())) == 7
    print(f"{len(seen)} paper files verified. S1 and S2: 112 rows, 52 distinct pairs per target. Holm OK.", flush=True)


def execute(cwd, name, *args):
    print("Running", name, flush=True)
    subprocess.run([sys.executable, "-B", str(cwd / name), *map(str, args)], cwd=cwd, check=True)


def render(path):
    path.mkdir(exist_ok=False, parents=True)
    for f in (HERE / "render").glob("*.py"):
        shutil.copyfile(f, path / f.name)
    for directory in ["inputs", "supplement"]:
        dest = path / directory
        dest.mkdir()
        for fn in (HERE / directory).glob("*.csv"):
            shutil.copyfile(fn, dest / fn.name)
        if directory == "supplement":
            for ext in ["*.tsv", "*.json"]:
                for fn in (HERE / directory).glob(ext):
                    shutil.copyfile(fn, dest / fn.name)
    execute(path, "supplement.py")
    execute(path, "review.py")
    execute(path, "figures.py")
    assert len(list((path / "deliver").glob("*.pdf"))) == 2
    assert len(list((path / "fig").glob("*.pdf"))) == 18
    print("Rebuilt two S1-S5 PDFs and nine figures per language in", path)


def main():
    if not __debug__:
        raise SystemExit("Run without -O. The research checks use assertions.")
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = "1"
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("check", help="standard library: checksums, syntax, family sizes and Holm")
    sub.add_parser("verify", help="recalculate from recorded metrics, no training")
    for mode in ["render", "iv-e", "iv-f"]:
        cmd = sub.add_parser(mode)
        cmd.add_argument("--out", type=Path, required=True, help="new workspace, e.g. work/run1")
        if mode != "render":
            cmd.add_argument("--daily", type=Path, required=True, help="local uncompressed institutions-1_day.h5")
        if mode == "iv-e":
            cmd.add_argument("--archive", type=Path, help="optional matching archive.tsv.gz for extra daily checks")
    args = parser.parse_args()
    verify()
    if args.mode == "check":
        return
    if args.mode == "verify":
        execute(HERE / "checks", "families.py")
        execute(HERE / "checks", "scores.py")
        execute(HERE / "checks", "profiles.py")
        return
    out = args.out.expanduser().resolve()
    if out.exists():
        parser.error("Choose a new directory. Existing results will not be overwritten.")
    if out.is_relative_to(ROOT) and (not out.is_relative_to(ROOT/"work") or out == ROOT/"work"):
        parser.error("For an output inside this repository, choose a new subdirectory of work/.")
    if args.mode == "render":
        render(out)
        return
    from prepare import prepare
    prepare(args.mode.replace("-", "_"), args.daily.expanduser().resolve(), out, getattr(args, "archive", None))
    if args.mode == "iv-e":
        execute(out, "measure.py")
        execute(out, "experiment.py", "--boundary")
        execute(out, "report.py")
        execute(out, "check.py")
    else:
        for step in ["search.py", "evaluate.py", "checkpoints.py"]:
            execute(out, step)
    execute(HERE / "checks", "refits.py", args.mode, out)
    print("Finished", args.mode, "in", out)


if __name__ == "__main__":
    main()
