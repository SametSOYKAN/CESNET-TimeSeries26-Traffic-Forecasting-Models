"""Check fresh IV-E or IV-F outputs. Never write to the reference tables."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent.parent
S = HERE / "supplement"
D = HERE / "inputs"


def read(p):
    return pd.read_csv(p, sep="\t" if p.suffix == ".tsv" else ",", float_precision="round_trip",
                       encoding="utf-8-sig")


def check_table(path, reference):
    fresh, ref = read(path), read(reference)
    pd.testing.assert_frame_equal(fresh, ref, check_exact=False, rtol=1e-10, atol=1e-6)
    print("Matched", reference.name, len(fresh), "rows")


def event(out):
    for src, name in [("results/macro_MAE.tsv", "S3_refit.tsv"),
                      ("results/institution26_cap.tsv", "S3_cap.tsv"),
                      ("out/measurement.csv", "S3_daily_medians.csv"),
                      ("out/S3_I26_15.csv", "S3_I26_15.csv")]:
        check_table(out / src, S / name)
    q = read(out / "results/institution26_test.tsv").query("scenario == 'base'")
    assert len(q) == 161 and q.date_utc.is_unique
    e = q["L-Hd"] - q.actual
    peak = q["L-Hd"] > q.actual.max()
    groups = [e < 0, (e >= 0) & ~peak, peak]
    ref = read(D / "case26.csv")
    assert ref.group.to_list() == ["under", "over_below_peak", "over_above_peak"]
    for group, row in zip(groups, ref.itertuples()):
        assert group.sum() == row.days
        np.testing.assert_allclose([100*group.mean(), 100*abs(e[group]).sum()/abs(e).sum()],
                                   [row.days_pct, row.error_pct], rtol=1e-10, atol=1e-8)
    print("Fig. 9: 161 observed days, count shares and absolute-error shares agree.")


def settings(out):
    for fn in ("validation", "test", "checkpoints"):
        check_table(out / "out" / (fn + ".csv"), S / ("S5_" + fn + ".csv"))
    for fn in ("validation_seeds.csv", "test_seeds.csv", "checkpoint4_seeds.csv"):
        check_table(out / "out" / fn, D / fn)
    actual = json.loads((out / "out/selection.json").read_text())
    assert actual == json.loads((S / "S5_selection.json").read_text())
    assert len(actual) == 7
    print("S5: all seven selected hyperparameters agree.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    {"iv-e": event, "iv-f": settings}[sys.argv[1]](Path(sys.argv[2]))
