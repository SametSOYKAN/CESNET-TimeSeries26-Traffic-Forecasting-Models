"""Verify the reported scores and Tables VIII-IX, without fitting or downloading models.

Use CPython 3.12 and the root requirements. Use --event after an IV-E refit or
--replay after an archived replay to verify the institution-week row as well.
"""
from pathlib import Path
from hashlib import sha256
import argparse
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "paper" / "inputs"
R, N = "Ridge@1_day", "Naive_7@ortak"
TARGETS = ("GUN", "HAFTA")
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def require(ok, context):
    if not ok:
        raise ValueError(context)


def transitions(label, first, second, expected):
    """Negative gaps favor L-Rd. Use paired units and reject any unexpected ties."""
    require(first.index.is_unique and first.index.equals(second.index), label + " alignment")
    require(np.isfinite(first).all() and np.isfinite(second).all(), label + " finite gaps")
    require(first.ne(0).all() and second.ne(0).all(), label + " tie")
    a, b = first.lt(0), second.lt(0)
    counts = tuple(int(x.sum()) for x in (a & b, a & ~b, ~a & b, ~a & ~b))
    pct = 100 * (counts[1] + counts[2]) / len(a)
    print(f"VIII  {label:23s}  n={len(a):4d}  RR/RN/NR/NN={counts}  flips={pct:.2f}%")
    require((*counts, round(pct, 2)) == expected, label + " vs. Table VIII")


def gap(q):
    return q[R] - q[N]


def from_replay(replay):
    """Optional Table VIII row 1. Consume just the verified 06B daily data."""
    f = replay / "data" / "06B_daily.tsv"
    hashes = (ROOT / "replication" / "SHA256SUMS.txt").read_text(encoding="utf-8")
    expected = [line.split("  ")[0] for line in hashes.splitlines()
                if line.endswith("  data/06B_daily.tsv")]
    require([sha256(f.read_bytes()).hexdigest()] == expected, "06B_daily.tsv checksum")
    df = pd.read_csv(f, sep="\t", encoding="utf-8-sig", float_precision="round_trip")
    df["tau_day"] = (pd.to_datetime(df.tau_utc, utc=True) - pd.Timestamp("2023-10-09", tz="UTC")).dt.days
    return df


def from_event(folder):
    df = pd.read_csv(folder / "predictions.tsv.gz", sep="\t", float_precision="round_trip")
    base = df.loc[(df.scenario == "base") & (df.t >= 731)].copy()
    return base.rename(columns={"id": "kurum_id", "t": "tau_day", "h": "gun_ufku",
                                "actual": "gercek", "L-Rd": R, "N7": N})


def weeks(df, matrices):
    keys = ["kurum_id", "tau_day"]
    require(len(df) == 36736 and not df.duplicated(keys + ["gun_ufku"]).any(), "Daily keys")
    require(df.groupby(keys).size().eq(7).all(), "Incomplete weeks")
    mask = pd.read_csv(DATA / "mask.tsv", sep="\t", encoding="utf-8-sig")
    require(set(df.gun_ufku) == set(range(1, 8)), "Day indices")
    require(df.set_index(keys).index.unique().sort_values().equals(
        mask.set_index(keys).index.sort_values()), "Institution-week mask")
    err = df[[R, N]].rsub(df.gercek, axis=0)
    require(np.isfinite(err).all().all(), "Daily errors")
    grouped = [df[c] for c in keys]
    day = err.abs().groupby(grouped).mean()
    week = err.groupby(grouped).sum().abs()
    # Independent reconstruction from the baseline daily forecasts, if supplied.
    for target, errors in (("GUN", err.set_index(df.kurum_id)), ("HAFTA", err.groupby(grouped).sum())):
        for name, component in (("under", errors.clip(lower=0)), ("over", (-errors).clip(lower=0))):
            obs = component.groupby(level=0).mean().sort_index()
            ref = matrices[target][name][[R, N]]
            require(obs.index.equals(ref.index), "Institution alignment")
            np.testing.assert_allclose(obs.values, ref.values, rtol=1e-10, atol=1e-6)
    print("Checked daily and weekly loss components against forecasts for L-Rd and N7.")
    transitions("Target, inst.-week", gap(day), gap(week), (1996, 683, 530, 2039, 23.11))


def institution_rows():
    score = pd.read_csv(DATA / "institution_scores.csv", float_precision="round_trip")
    score = score.loc[score.model.isin([R, N])]
    matrices = {}
    for t in TARGETS:
        q = score.loc[score.target == t].pivot(index="institution", columns="model",
                                               values=["mae", "under", "over"]).sort_index()
        require(q.shape == (256, 6) and np.isfinite(q).all().all() and (q >= 0).all().all(),
                "Expected complete, nonnegative institution scores")
        np.testing.assert_allclose(q.mae, q.under + q.over, rtol=1e-10, atol=1e-7)
        matrices[t] = q
    transitions("Target, institution", gap(matrices["GUN"].mae), gap(matrices["HAFTA"].mae),
                (106, 51, 23, 76, 28.91))
    periods = pd.read_csv(DATA / "periods.tsv", sep="\t", float_precision="round_trip")
    periods = periods.loc[(periods.panel == "ANA") & periods.yapilandirma.isin([R, N])]
    for t, label, expected in [
        ("GUN", "Period, daily", (107, 38, 48, 59, 34.13)),
        ("HAFTA", "Period, weekly", (77, 78, 50, 47, 50.79)),
    ]:
        q = periods.loc[periods.hedef == t].pivot(index="kurum_id", columns="yapilandirma",
                                                   values=["val_MAE", "test_MAE"])
        np.testing.assert_allclose(q.test_MAE[[R, N]], matrices[t].mae.loc[q.index, [R, N]],
                                   rtol=1e-10, atol=1e-7)
        transitions(label, gap(q.val_MAE), gap(q.test_MAE), expected)
    return matrices


def asymmetric(matrices):
    # Values below are acceptance targets at the precision printed in Table IX.
    # Weekly components come from signed errors summed within each week before
    # separating under- and overprediction. No model parameters are changed.
    targets = {
        "GUN": (258769.36, 285331.18, -26561.82, -67582.87, 2569.96, 1623.05, 95, 161),
        "HAFTA": (1449541.54, 1408451.88, 41089.66, -100904.18, 147800.88, 22977.66, 64, 192),
    }
    draw = np.random.default_rng(47).integers(0, 256, size=(10000, 256))
    raw = []
    for t in TARGETS:
        q = matrices[t]
        loss = 2 * q.under + q.over
        d = gap(loss).to_numpy()
        lo, hi = np.quantile(d[draw].mean(axis=1), [0.025, 0.975])
        observed = (loss[R].mean(), loss[N].mean(), d.mean(), lo, hi, np.median(d))
        wins = (int((d < 0).sum()), int((d > 0).sum()))
        actual = tuple(round(float(x), 2) for x in observed) + wins
        print(f"IX    {t:5s}  L-Rd={observed[0]:,.2f}  N7={observed[1]:,.2f}  "
              f"mean gap={d.mean():+,.2f}  CI=[{lo:,.2f}, {hi:,.2f}]  "
              f"median={np.median(d):,.2f}  wins={wins[0]}/{wins[1]}")
        require(actual == targets[t], t + " vs. Table IX")
        raw.append(wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue)
    # Holm adjustment for this separate two-target exploratory family.
    order = np.argsort(raw)
    adj = np.empty(2)
    adj[order] = np.minimum(1., np.maximum.accumulate(np.asarray(raw)[order] * [2., 1.]))
    print(f"IX    Holm-adjusted p (daily, weekly) = {adj[0]:.6f}, {adj[1]:.4e}")
    require(f"{adj[0]:.6f}" == "0.000207" and f"{adj[1]:.4e}" == "1.4462e-16", "Table IX p")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    source = args.add_mutually_exclusive_group()
    source.add_argument("--event", type=Path, help="Optional output directory of paper/run.py iv-e")
    source.add_argument("--replay", type=Path, help="Optional output directory of workflow.py replay")
    options = args.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        args.error("Run without -O or PYTHONOPTIMIZE. The original checks use assertions.")
    for script, command in [("workflow.py", "check"), ("paper/run.py", "verify")]:
        subprocess.run([sys.executable, "-B", str(ROOT / script), command], cwd=ROOT, check=True)
    matrices = institution_rows()
    if options.event:
        weeks(from_event(options.event.expanduser().resolve()), matrices)
    elif options.replay:
        weeks(from_replay(options.replay.expanduser().resolve()), matrices)
    else:
        print("SKIP  Table VIII row 1 requires daily forecasts (--event or --replay).")
    asymmetric(matrices)
    print("PASS  Included score checks and all requested comparisons agree.")


if __name__ == "__main__":
    main()
