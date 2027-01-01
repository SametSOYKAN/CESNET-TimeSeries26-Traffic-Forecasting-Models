"""Reconstruct daily inputs from the exact Zenodo HDF5, keeping unobserved cells missing."""
from pathlib import Path
from hashlib import sha256
import shutil

HERE = Path(__file__).resolve().parent
D = HERE / "inputs"
H5_SHA256 = "6afa394d749e1efdd8d4f257b2f6260698e5cce09994f73fd7293d01da114c4c"


def prepare(which, daily, out, archive=None):
    import h5py
    import numpy as np
    import pandas as pd

    if which not in ("iv_e", "iv_f"):
        raise ValueError("Choose iv_e or iv_f")
    if sha256(daily.read_bytes()).hexdigest() != H5_SHA256:
        raise ValueError("Expected the uncompressed CESNET-TimeSeries26-institutions-1_day.h5 (see README)")
    with h5py.File(daily, "r") as store:
        times = store["times/times_1_day"]
        # HDF5 TIME has no numpy datetime conversion. Use the original file type
        # for this exact, hash-identified little-endian compound record.
        native = times.id.get_type()
        assert times.shape == (996,) and native.get_size() == 8
        clock = np.empty(996, dtype=[("id", "<i4"), ("utc", "<i4")])
        times.id.read(h5py.h5s.ALL, h5py.h5s.ALL, clock, mtype=native)
        dates = pd.date_range("2023-10-09", "2026-06-30", freq="D", tz="UTC")
        np.testing.assert_array_equal(clock["id"], np.arange(996))
        assert pd.to_datetime(clock["utc"], unit="s", utc=True).equals(dates)
        rec = store["institutions/agg_1_day"][:]

    inst = rec["id_institution"].astype("int64")
    day = rec["id_time"].astype("int64")
    assert len(rec) == 273681 and inst.min() >= 0 and inst.max() < 287
    assert day.min() == 0 and day.max() == 995 and len(set(inst)) == 285
    assert np.unique(inst * 996 + day).size == len(day)
    # IDs are not contiguous. A blank cell is not a measured zero.
    y = np.full((287, 996), np.nan)
    y[inst, day] = rec["n_flows"]
    ids = pd.read_csv(D / "train_archive.tsv", sep="\t").kurum_id.to_numpy("int64")
    assert len(ids) == len(set(ids)) == 269
    schedule = pd.read_csv(D / "schedule.tsv", sep="\t")
    assert len(schedule) == 137728 and set(schedule.kurum_id) == set(ids)
    assert schedule.groupby(["epoch", "kurum_id"]).size().eq(64).all()
    assert schedule.epoch.nunique() == 8

    # Write only to a new workspace. The original inputs and results stay untouched.
    out.mkdir(exist_ok=False, parents=True)
    for script in (HERE / which).iterdir():
        if script.suffix in (".py", ".json"):
            shutil.copyfile(script, out / script.name)
    inputs = out / "inputs"
    inputs.mkdir()
    (out / "out").mkdir()
    for fn in ["mask.tsv", "validation_mask.tsv", "schedule.tsv"]:
        shutil.copyfile(D / fn, inputs / fn)

    if which == "iv_e":
        for fn in ("pencere.tsv", "train_archive.tsv", "frozen.json"):
            shutil.copyfile(D / fn, inputs / fn)
        if archive:
            digest = sha256(archive.read_bytes()).hexdigest()
            if digest != "2f272c49c84783e6ed0a9f08ae8fb8bb4a394265feb901cce7cf6942d44c455d":
                raise ValueError("Unexpected forecast archive. See optional archive check in README.")
            shutil.copyfile(archive, inputs / "archive.tsv.gz")
        byte = np.full_like(y, np.nan)
        byte[inst, day] = rec["n_bytes"]
        rows = (inst == 26) & (day < 631)
        cols = ["id_institution", "id_time", "n_flows", "n_bytes", "n_packets"]
        raw = pd.DataFrame({col: rec[col][rows].astype("int64") for col in cols}).sort_values("id_time")
        np.testing.assert_array_equal(raw.id_time, np.arange(631))
        raw.to_csv(inputs / "inst26_all.csv", index=False)
        np.savez(out / "arrays.npz", flows=y, volume=byte, ids=ids)
    else:
        np.savez(out / "arrays.npz", flows=y, ids=ids)
    print(f"{which}: 996 UTC days, 269 training institutions, {out}", flush=True)
