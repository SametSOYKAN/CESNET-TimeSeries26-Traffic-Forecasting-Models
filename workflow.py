"""Index and validate the CESNET-TimeSeries26 scripts. No automatic training."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tempfile
from zipfile import ZipFile, BadZipFile

ROOT = Path(__file__).resolve().parent
REP = ROOT / "replication"
CORE = [115, 106, 110, 111]
EXTRA = [104, 108, 109, 112, 113, 114, 103, 72, 73, 102, 100, 99, 98]
LIMIT = 70 * 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def local(relative):
    path = (ROOT / relative).resolve()
    require(path.is_relative_to(ROOT), f"Unexpected path {relative}")
    return path


def verified():
    rows = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))
    require(len(rows) == 116, "Expected 116 source entries")
    names, digests = set(), set()
    original = {f.name: f for f in [REP/"requirements.txt", REP/"mask.py", REP/"reproduce.py"]}
    for i, row in enumerate(rows, 1):
        require(row["order"] == i and all(0 < x < i for x in row["see_before"]), f"Order {i}")
        name = row["file"]
        file = local(row["path"])
        require(file.name == name and file.suffix == ".py" and name.casefold() not in names, name)
        payload = file.read_bytes()
        checksum = sha256(payload).hexdigest()
        require(checksum == row["sha256"] and checksum not in digests, f"Source {name}")
        require(len(payload) == row["size"], name)
        compile(payload, name, "exec")
        names.add(name.casefold())
        digests.add(checksum)
        if row["preset"]:
            original["original_scripts/" + name] = file
    require(len(original) == 48, "Expected 45 archived scripts and three replay files")
    for line in (ROOT / "support.sha256").read_text(encoding="utf-8").splitlines():
        checksum, rel = line.split("  ", 1)
        require(sha256(local(rel).read_bytes()).hexdigest() == checksum, rel)
    data, seen = {}, set()
    for line in (REP / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        checksum, rel = line.split("  ", 1)
        require(rel not in seen, rel)
        seen.add(rel)
        if rel.startswith("data/"):
            path = PurePosixPath(rel)
            require(len(path.parts) == 2 and path.suffix in {".tsv", ".json"} and "\\" not in rel, rel)
            data[rel] = checksum
        else:
            require(rel in original and sha256(original[rel].read_bytes()).hexdigest() == checksum, rel)
    require(set(original) | set(data) == seen and len(data) == 24, "Unexpected replay manifest")
    return rows, original, data


def fresh(path):
    path = path.expanduser().resolve()
    if path.is_relative_to(ROOT):
        require(path.is_relative_to(ROOT / "work") and path != ROOT / "work",
                "Within the repository choose a fresh directory below work/")
    path.mkdir(exist_ok=False, parents=True)
    return path


def prepare(rows, destination):
    folder = fresh(destination) / "06_Python_Kodları"
    folder.mkdir()
    for row in rows:
        if row["path"].startswith("src/"):
            shutil.copyfile(local(row["path"]), folder / row["file"])
    for source in (ROOT / "support").iterdir():
        if source.is_file():
            shutil.copyfile(source, folder / source.name)
    print(f"Copied {len(list(folder.glob('*.py')))} active and supporting scripts to {folder}")
    print("Review the historical configuration before use. No experiment started.")


def smoke(rows, extended):
    tests = CORE + (EXTRA if extended else [])
    with tempfile.TemporaryDirectory(prefix="cesnet_") as folder:
        for row in rows:
            shutil.copyfile(local(row["path"]), Path(folder) / row["file"])
        env = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        for number in tests:
            name = rows[number - 1]["file"]
            print(f"{number:03}  {name}", flush=True)
            subprocess.run([sys.executable, "-B", name, "--self-test"], cwd=folder, env=env,
                           check=True, timeout=240)
    print(f"PASS | {len(tests)} embedded self-tests")


def read_data(source, archive, rel):
    if archive is None:
        file = source / rel if (source / rel).is_file() else source / PurePosixPath(rel).name
        require(file.resolve().is_relative_to(source) and file.stat().st_size <= LIMIT, rel)
        return file.read_bytes()
    matches = [i for i in archive.infolist() if i.filename == rel or i.filename.endswith("/" + rel)]
    require(len(matches) == 1 and matches[0].file_size <= LIMIT, "Missing, duplicate or oversized " + rel)
    with archive.open(matches[0]) as stream:
        return stream.read(LIMIT + 1)


def replay(original, data, source, destination):
    require(not os.environ.get("PYTHONOPTIMIZE"), "Unset PYTHONOPTIMIZE before replay")
    source = source.expanduser().resolve(strict=True)
    target = fresh(destination)
    with (nullcontext(None) if source.is_dir() else ZipFile(source)) as archive:
        for rel, expected in data.items():
            payload = read_data(source, archive, rel)
            require(sha256(payload).hexdigest() == expected, f"Data mismatch {rel}")
            path = target / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
    for rel, file in original.items():
        path = target / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, path)
    shutil.copyfile(REP / "SHA256SUMS.txt", target / "SHA256SUMS.txt")
    # Run only repository code, never scripts found in the supplied archive.
    subprocess.run([sys.executable, "-B", "reproduce.py"], cwd=target, check=True)
    count = len(list((target / "results").glob("*.csv")))
    require(count == 24, f"Unexpected output count {count}")
    print(f"PASS | {count} CSV tables in {target / 'results'}")
    differences = []
    for line in (REP / "expected_results.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        produced = (target / "results" / name).read_bytes().replace(bytes([13, 10]), bytes([10]))
        if sha256(produced).hexdigest() != expected:
            differences.append(name)
    require(not differences, "Review differing CSV output (including possible platform rounding): "
            + ", ".join(differences))
    print("PASS | all 24 reference hashes match after newline normalization")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("check", help="verify sources, syntax and manifest without data")
    listing = actions.add_parser("list", help="show review order")
    listing.add_argument("--phase", type=int, choices=range(1, 13))
    tests = actions.add_parser("self-test", help="run synthetic CPU checks")
    tests.add_argument("--extended", action="store_true", help="run 17 tests including neural models")
    stage = actions.add_parser("prepare", help="create a separate flat copy for manual Colab use")
    stage.add_argument("--out", type=Path, required=True)
    replay_cmd = actions.add_parser("replay", help="recompute tables from previously recorded forecasts")
    replay_cmd.add_argument("--input", type=Path, required=True, help="authorized ZIP or data directory")
    replay_cmd.add_argument("--out", type=Path, required=True, help="a new directory, e.g. work/run01")
    args = parser.parse_args()
    rows, original, data = verified()
    if args.action == "check":
        print("PASS | 116 sources | 45 original scripts matched | 24 input hashes listed (data checked at replay)")
    elif args.action == "list":
        for r in rows:
            if args.phase is None or int(r["phase"]) == args.phase:
                print(f"{r['order']:03} {r['phase']} {r['stage']:10} {r['role']:12} {r['path']}")
    elif args.action == "prepare":
        prepare(rows, args.out)
    elif args.action == "self-test":
        smoke(rows, args.extended)
    elif args.action == "replay":
        replay(original, data, args.input, args.out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError, BadZipFile, SyntaxError) as error:
        sys.exit(f"Stopped | {error}")
