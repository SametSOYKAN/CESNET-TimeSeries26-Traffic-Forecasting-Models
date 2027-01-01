"""IV-E: the same 18 configurations, evaluated on each period's eligible institutions."""
from pathlib import Path
import numpy as np
import pandas as pd

P = Path(__file__).resolve().parent.parent
D = P / "inputs"


def profiles():
    flags = pd.read_csv(D / "profile_flags.csv", index_col="kurum_id")
    assert flags.index.is_unique and len(flags) == 270
    assert not flags.isna().any().any() and flags.dtypes.eq(bool).all()
    val = pd.read_csv(D / "validation_main_mae.csv", float_precision="round_trip")
    test = pd.read_csv(D / "institution_scores.csv", float_precision="round_trip")
    pairs = pd.read_csv(D / "periods.tsv", sep="\t", float_precision="round_trip")
    codes = pd.read_csv(P / "supplement/S4_macro.csv").query("target=='GUN'").set_index("model").code
    rows = []
    for tg in ("GUN", "HAFTA"):
        main = pd.read_csv(D / f"ranks_main_panel_{tg}.csv").model
        v = val.loc[val.hedef == tg].pivot(index="kurum_id", columns="yapilandirma", values="MAE")
        t = test.loc[test.target == tg].pivot(index="institution", columns="model", values="mae")
        assert set(v.columns) == set(main) and v.shape == (255, 18) and t.shape == (256, 37)
        assert not v.isna().any().any() and not t.isna().any().any()
        common = pairs[(pairs.hedef == tg) & (pairs.panel == "ANA")].pivot(
            index="kurum_id", columns="yapilandirma", values="val_MAE")
        assert len(common) == 252
        np.testing.assert_allclose(v.loc[common.index, common.columns], common, rtol=1e-11, atol=1e-8)
        for phase, frame in [("validation", v[main]), ("test", t[main])]:
            for kind in ("missing_ge05", "cv_ge1"):
                for flag in (True, False):
                    subset = frame.loc[flags.loc[frame.index, kind] == flag]
                    avg = subset.mean().sort_values(kind="stable")
                    assert len(avg) == 18
                    rows.append([phase, tg, kind, flag, len(subset), codes[avg.index[0]], avg.iloc[0],
                                 codes[avg.index[1]], avg.iloc[1]])
        hgb = t["HGB@1_day"]
        top = hgb.nlargest(5).index
        assert set(top) == {0, 1, 2, 26, 48}
        reduced = t.drop(top).mean()
        print(tg, "L-Hd, institution 26 (%):", 100*hgb.loc[26]/hgb.sum(),
              "L-Rd minus N7 after excluding the five highest L-Hd errors:",
              reduced["Ridge@1_day"] - reduced["Naive_7@ortak"])
    return pd.DataFrame(rows, columns=["period", "target", "profile", "flag", "n", "first", "mae_1", "second", "mae_2"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    result = profiles()
    pd.testing.assert_frame_equal(result, pd.read_csv(D / "profile_comparison.csv"),
                                  rtol=1e-11, atol=1e-7)
    print(result.to_string(index=False))
