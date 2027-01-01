"""Verify the paper from institution-level scores, without raw traffic or model fitting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range, wilcoxon

P = Path(__file__).resolve().parent.parent
D, S = P / "inputs", P / "supplement"
N7, LR, LH = "Naive_7@ortak", "Ridge@1_day", "HGB@1_day"


def table(name, base=D):
    return pd.read_csv(base / name, encoding="utf-8-sig", float_precision="round_trip",
                       sep="\t" if name.endswith(".tsv") else ",")


def close(x, y, **kw):
    np.testing.assert_allclose(x, y, rtol=kw.get("rtol", 1e-10), atol=kw.get("atol", 1e-7), equal_nan=True)


def holm(p):
    p = np.asarray(p)
    idx = np.argsort(p, kind="stable")
    return np.minimum(1., np.maximum.accumulate(p[idx] * np.arange(len(p), 0, -1)))[np.argsort(idx)]


def cohorts():
    candidates = table("candidates.tsv")
    val, test = table("validation_mask.tsv"), table("mask.tsv")
    assert len(candidates) == 9953 and not candidates.duplicated(["kurum_id", "tau_utc"]).any()
    scales = ("10_minutes", "1_hour", "1_day")
    coverage = candidates[["coverage631_" + q for q in scales]].ge(.85).all(axis=1)
    lags = candidates[["lag_complete_" + q for q in scales]].all(axis=1)
    ok = candidates[["history_complete", "target_complete", "history_agree", "target_agree"]].all(axis=1)
    ok &= coverage & lags
    assert ok.equals(candidates.ortak_maske)
    pd.testing.assert_frame_equal(candidates.loc[ok, test.columns].reset_index(drop=True), test)
    for frame, size, n in [(test, 5248, 256), (val, 1484, 255)]:
        assert len(frame) == size and frame.kurum_id.nunique() == n and frame.ortak_maske.all()
        assert not frame.duplicated(["kurum_id", "tau_utc"]).any()
        assert pd.to_datetime(frame.tau_utc, utc=True).dt.weekday.eq(0).all()
    assert len(set(val.kurum_id) & set(test.kurum_id)) == 252
    print("Eligibility: 9,953 candidates, 5,248 test weeks, 1,484 validation weeks, 252 common institutions.")


def macro():
    scores = table("institution_scores.csv").set_index(["target", "institution", "model"])
    assert scores.index.is_unique and len(scores) == 37 * 2 * 256
    ref = table("S4_macro.csv", S).set_index(["target", "model"]).sort_index()
    assert ref.index.is_unique and ref.code.nunique() == 37
    group = scores.groupby(level=[0, 2])
    count = table("defined_counts.csv").set_index(["target", "model"]).sort_index()
    pd.testing.assert_frame_equal(count, group.count())
    obs = group.mean()
    obs["median_mae"] = group.mae.median()
    obs["rank"] = obs.mae.groupby(level=0).rank()
    obs["skill_pct"] = 100 * (1 - obs.mae / obs.mae.groupby(level=0).transform(lambda x: x.loc[x.name, N7]))
    assert obs.index.equals(ref.index)
    for col in obs:
        close(obs[col], ref[col])
    train = table("train_gap.tsv").set_index("yapilandirma")
    figure = table("training_ratios.csv").set_index("model").loc[train.index]
    assert len(train) == 13
    te = obs.loc["GUN"].loc[train.index, "mae"]
    close(te, train.test_makro_MAE)
    close(te / train.train_makro_MAE, train.makro_test_bolu_train)
    close(figure.train_mae, train.train_makro_MAE)
    close(figure.test_mae, te)
    close(figure.ratio, te / train.train_makro_MAE)
    print("S4: all 74 model-target rows and valid counts agree. Fig. 7: 13 ratios agree.")
    return scores.mae.unstack()


def ranks_and_periods(m):
    pairs = table("family378.tsv")
    ranks, critical = {}, {}
    assert len(pairs) == 378
    per = table("periods.tsv")
    idx = ["hedef", "kurum_id", "yapilandirma"]
    assert per.groupby(idx)[["val_MAE", "test_MAE"]].nunique().eq(1).all().all()
    per = per.drop_duplicates(idx)
    assert len(per) == 252 * 22 * 2
    means, boots = {}, {}
    ix = np.random.default_rng(47).integers(0, 256, (10000, 256))
    counts = np.stack([np.bincount(row, minlength=256) for row in ix]).astype(float)
    for target in ("GUN", "HAFTA"):
        s = m.loc[target]
        assert s.shape == (256, 37) and not s.isna().any().any()
        boots[target] = pd.DataFrame(counts @ s.to_numpy() / 256, columns=s.columns)
        part = per.loc[per.hedef == target]
        va, te = [part.pivot(index="kurum_id", columns="yapilandirma", values=k)
                  for k in ("val_MAE", "test_MAE")]
        close(te, s.loc[te.index, te.columns])
        means[target] = (va.mean(), te.mean())
        ref = table("period_" + target + ".csv").set_index("model").loc[va.columns]
        close(ref.validation, va.mean())
        close(ref.test, te.mean())
        close(ref.change_pct, 100 * (te.mean() / va.mean() - 1))
        for col, value in [(ref.validation_skill, va.mean()), (ref.test_skill, te.mean())]:
            close(col, 100 * (1 - value / value[N7]))
        flips = ((va[LR] - va[N7]) * (te[LR] - te[N7]) < 0).sum()
        if target == "HAFTA":
            assert flips == 128
        for panel, tag, k in [("ANA", "main_panel", 18), ("GUNLUK_KONTROL", "daily_control_panel", 9)]:
            rr = table(f"ranks_{tag}_{target}.csv").set_index("model")
            assert len(rr) == k
            q = s[rr.index]
            r = q.rank(axis=1)
            close(rr.mean_rank, r.mean())
            close(rr.wins, (r == 1).sum())
            ranks[panel, target] = r.mean()
            critical[panel] = studentized_range.ppf(.95, k, np.inf) * np.sqrt(k * (k + 1) / (12 * len(q)))
            f = friedmanchisquare(*q.to_numpy().T).statistic
            print(target, tag, "Friedman", round(f, 2), "Iman-Davenport", round(255*f/(256*(k-1)-f), 2))
    ref = table("nemenyi.csv").set_index(["panel", "target", "ref", "cmp"])
    assert ref.index.is_unique and len(ref) == len(pairs)
    raw, unique, changed, nemenyi = [], {}, [], []
    for j, row in enumerate(pairs.itertuples()):
        t, a, b = row.hedef, row.ref, row.cmp
        diff = m.loc[t, b] - m.loc[t, a]
        raw.append(wilcoxon(diff, zero_method="wilcox", alternative="two-sided").pvalue)
        close(diff.mean(), row.ort_fark)
        ci = np.quantile(boots[t][b] - boots[t][a], [.025, .975])
        close(ci, [row.CI95_alt, row.CI95_ust], atol=1e-5)
        avg = ranks[row.panel, t]
        gap = avg[b] - avg[a]
        cd = critical[row.panel]
        rr = ref.loc[(row.panel, t, a, b)]
        close([gap, cd], [rr.rank_gap, rr.critical_difference])
        nemenyi.append(abs(gap) > cd)
        assert bool(rr.nemenyi) == nemenyi[-1]
        assert bool(rr.wilcoxon_holm) == (row.p_holm_tumu < .05)
        key = (t, *sorted([a, b]))
        if key not in unique:
            unique[key] = j
            va, te = means[t]
            changed.append((va[b]-va[a]) * (te[b]-te[a]) < 0)
    adj = holm(raw)
    close(raw, pairs.p_wilcoxon, atol=0, rtol=1e-8)
    close(adj, pairs.p_holm_tumu, atol=0, rtol=1e-8)
    assert (adj < .05).sum() == 272 and np.sum((adj < .05) == nemenyi) == 329
    keep = list(unique.values())
    assert len(keep) == 358 and sum(changed) == 78
    dedup = holm(np.asarray(raw)[keep])
    assert (adj[keep] < .05).sum() == 264 and (dedup < .05).sum() == 265
    assert np.sum((adj[keep] < .05) != (dedup < .05)) == 1
    print("IV-E: 378 tests, 329 agreements, 358 unique hypotheses, 78 reversals. Fig. 8 verified.")


def sensitivity():
    plan = json.loads((P / "iv_f/plan.json").read_text())
    chosen = json.loads((S / "S5_selection.json").read_text())
    keys = ["model", "parameter"]
    values = ["daily", "weekly"]
    for stage in ["validation", "test"]:
        k = keys + (["epoch"] if stage == "validation" else [])
        source = table(stage + "_seeds.csv")
        assert not source.duplicated(k + ["seed"]).any()
        for name, part in source.groupby(k):
            seeds = plan["base_seeds"] if name[0] in plan["neural"] else [0]
            assert sorted(part.seed) == sorted(seeds)
        grouped = source.groupby(k)[values].mean()
        ref = table("S5_" + stage + ".csv", S).set_index(k).sort_index()
        assert grouped.index.equals(ref.index)
        close(grouped, ref[values])
        if stage == "validation":
            v = grouped.reset_index()
            assert len(v) == 25
            for name, group in v.loc[v.epoch != 4].groupby("model"):
                fixed = .001 if name in plan["neural"] else 1.0
                assert len(group) == 3
                group = group.assign(nonreference=group.parameter != fixed)
                pick = group.sort_values(["daily", "nonreference", "parameter"]).parameter.iloc[0]
                assert pick == chosen[name]
        else:
            assert sum(ref.selected) == len(chosen) == 7
            assert all(bool(row.selected) == (chosen[model] == param)
                       for (model, param), row in ref.iterrows())
            epoch8 = grouped.xs(.001, level="parameter")
    raw = table("checkpoint4_seeds.csv")
    assert not raw.duplicated(["model", "seed"]).any() and len(raw) == 20
    epoch4 = raw.groupby("model")[values].mean()
    epochs = table("S5_checkpoints.csv", S).set_index("model").sort_index()
    assert epoch4.index.equals(epochs.index) and epoch8.index.equals(epochs.index)
    close(epoch4, epochs[["daily_4", "weekly_4"]])
    close(epoch8, epochs[["daily_8", "weekly_8"]])
    print("S5: validation grid, 7 choices, test means and separate checkpoint comparison verified.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    cohorts()
    macro_mae = macro()
    ranks_and_periods(macro_mae)
    sensitivity()
