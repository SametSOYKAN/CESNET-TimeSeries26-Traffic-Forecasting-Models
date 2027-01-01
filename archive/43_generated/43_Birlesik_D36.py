# POST-HOC KOD DUZELTMESI / AŞAMA 36 (2026-11-10)
# Orijinal deneyin ciktisi DEGIL; yalnizca ayri, istege bagli gelistirme replikasyonu.
# Kilitli 38 protokolu ve 39_Test_* dosyalarina dokunmaz.
# Guzergah: yalnizca kaynak kodu inceledikten sonra elle etkinlestirin.
# -*- coding: utf-8 -*-
"""36 - CESNET-TimeSeries26: HGB fixed versus monthly expanding refit.

RESEARCH: Does monthly expanding refitting improve HGB enough to justify
its extra training cost compared with a fixed HGB, and how does this contrast
with the previously evaluated Ridge strategies?

Integrity:
 - Comparison uses the *same* training year, lags, target, model age, and
   institution-month target timestamps as stage 30.
 - Test rows may be read temporarily from CSV, but are filtered out
   before model-series construction and before any fit or metric calculation.
 - Every institution eligible in stage 30 is included (276 institutions);
   no evaluation-period selection. Four first-year traffic-scale strata are used only for reporting.
 - Fixed HGB fits once; updated HGB refits at EACH later calendar month
   start using past observations only, regardless of evaluation eligibility.
 - Hyperparameters fixed in advance, no tuning or claim of optimality.
 - A monthly window with <100 available common samples is excluded for both.
 - Missing hours remain NaN; no forward fill or assumption of zero traffic.
 - Comparing monthly errors cannot prove concept drift or a causal age effect.
 - Fixed HGB is checked against stage 35; stage 30 Ridge strategy results are read unchanged.

Reproducibility: CPU-only, scikit-learn >=1.2; requires stages 25,30,35.
HGB settings are exactly as defined in stage 35 (no optimization).
The independent test period remains untouched.
"""
from __future__ import annotations
import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
BASE_OUT = ROOT / '03_Deneyler'
OUT = BASE_OUT / '43_Birlesik_Sirali_Duzeltmeler' / 'Deney36'
RUN_DEVELOPMENT_REPLAY = True
if not RUN_DEVELOPMENT_REPLAY:
    raise SystemExit('43-D36: Kod duzeltmesi hazir; varsayilan olarak CALISTIRILMAZ. '
                     'Gelistirme kopyasini ozellikle calistirmak icin RUN_DEVELOPMENT_REPLAY=True yapin.')
PROTO25 = ROOT / '01_Veri_Analizi' / '25_Deney_Protokolu_ve_Sizinti_Denetimi.json'
COHORT30 = BASE_OUT / '30_Ilk_Yil_Egitim_Kapsami_ve_Adaylar.tsv'
METRIC30 = BASE_OUT / '30_Kurum_Ay_Model_Yasi_Metrikleri.tsv'
PILOT34 = BASE_OUT / '34_Kurum_Ay_Model_Metrikleri.tsv'
METRIC35 = BASE_OUT / '35_Kurum_Ay_Model_Metrikleri.tsv'
WHOLE35 = BASE_OUT / '35_Kurum_Tum_Donem_Model_Metrikleri.tsv'
METRIC30_ALL = BASE_OUT / '30_Kurum_Ay_Model_Yasi_Metrikleri.tsv'
WHOLE30_ALL = BASE_OUT / '30_Kurum_Tum_Donem_Strateji_Metrikleri.tsv'

START = pd.Timestamp('2023-10-09T00:00:00Z')
FIRST_CUTOFF = pd.Timestamp('2024-10-09T00:00:00Z')
TEST_CUTOFF = pd.Timestamp('2025-10-09T00:00:00Z')
N_HOURS = 23902
EXPECTED_INSTITUTIONS = 285
LAGS = (1, 24, 168)
MIN_EVAL = 100
NUM_BINS = 4
RIDGE_ALPHA = 1.0
HGB_PARAMS = dict(loss='squared_error', learning_rate=0.06,
                  max_iter=100, max_leaf_nodes=15, max_depth=5,
                  min_samples_leaf=50, l2_regularization=1.0,
                  early_stopping=False, random_state=42)

for p in (ARCHIVE, PROTO25, COHORT30, METRIC30, PILOT34, METRIC35, WHOLE35, METRIC30_ALL, WHOLE30_ALL):
    if not p.is_file():
        raise FileNotFoundError(f'Gerekli onceki asama veya arsiv dosyasi yok: {p}')
OUT.mkdir(parents=True, exist_ok=False)
proto = json.loads(PROTO25.read_text(encoding='utf-8'))
if int(proto['kurum']) != EXPECTED_INSTITUTIONS or int(proto['referans_utc_saat']) != N_HOURS:
    raise RuntimeError('25. asama protokol sayilari uyusmuyor')
cohort = pd.read_csv(COHORT30, sep='\t')
if len(cohort) != EXPECTED_INSTITUTIONS:
    raise RuntimeError('30. asama kurum kapsam tablosu beklenenden farkli')
if 'ilk_egitim_bilgisiyle_aday' not in cohort:
    raise RuntimeError('30. asama aday sutunu bulunamadi')
accepted = cohort['ilk_egitim_bilgisiyle_aday'].astype(str).str.lower().isin(('true', '1'))
train_eligible_ids = set(cohort.loc[accepted, 'kurum_id'].astype(int))
if len(train_eligible_ids) != 276:
    raise RuntimeError(f'30. asama ilk-yil adayi beklenmedik: {len(train_eligible_ids)}')

# Original UTC reference, without relying on tar archive file order.
with tarfile.open(ARCHIVE, 'r|gz') as tar:
    axis = None
    for member in tar:
        if member.name.replace('\\', '/') == 'institutions/times/times_1_hour.csv':
            with tar.extractfile(member) as src:
                axis = pd.read_csv(io.BytesIO(src.read()))
            break
if axis is None or len(axis) != N_HOURS:
    raise RuntimeError('Orijinal saat ekseni bulunamadi')
when = pd.DatetimeIndex(pd.to_datetime(axis['time'], utc=True, errors='raise'))
if not when.equals(pd.date_range(START, periods=N_HOURS, freq='h')):
    raise RuntimeError('Saatlik zaman ekseni uyusmuyor')
if not np.array_equal(axis['id_time'].to_numpy(), np.arange(N_HOURS)):
    raise RuntimeError('id_time ekseni uyusmuyor')
i_first = int(np.searchsorted(when.asi8, FIRST_CUTOFF.value))
i_test = int(np.searchsorted(when.asi8, TEST_CUTOFF.value))
if i_first != 8784 or i_test != 17544:
    raise RuntimeError('Kronolojik sinirlar beklenenden farkli')
month_starts = [FIRST_CUTOFF + pd.DateOffset(months=i) for i in range(13)]
monthly_ix = [int(np.searchsorted(when.asi8, t.value)) for t in month_starts]
assert monthly_ix[0] == i_first and monthly_ix[-1] == i_test

print('='*77)
print('36 - CESNET / SABIT HGB vs AYLIK EXPANDING HGB / 276 KURUM')
print('Ilk egitim: 2023-10-09 -- 2024-10-08 UTC; ileri degerlendirme 12 ay.')
print('30. asama ilk-yil uygunluk kohortunun TAMAMI; 4 egitim-olcegi grubu raporlanir.')
print('Sabit HGB / aylik expanding HGB; ilk ay ayni model. Aylik guncelleme sadece gecmisle.')
print('TEST YOK; HGB parametreleri 35 ile AYNI; eksik saat = 0 YOK.')
print('='*77)

# Single archive read. Keep only development-period data for train-selected
# institutions. Use all stage-30 eligible institutions, retaining training-year scale strata.
seen = set()
train_stats = []
series_by_id = {}
started = time.perf_counter()
with tarfile.open(ARCHIVE, 'r|gz') as tar:
    for member in tar:
        name = member.name.replace('\\', '/')
        if not (member.isfile() and name.startswith('institutions/agg_1_hour/') and name.endswith('.csv')):
            continue
        if not Path(name).stem.isdigit():
            raise RuntimeError(f'Beklenmeyen kurumsal dosya: {name}')
        k = int(Path(name).stem)
        if k in seen:
            raise RuntimeError(f'Tekrar eden kurum: {k}')
        seen.add(k)
        with tar.extractfile(member) as src:
            df = pd.read_csv(io.BytesIO(src.read()), usecols=['id_time','n_flows'])
        ids = pd.to_numeric(df['id_time'], errors='raise').to_numpy(dtype=np.int64)
        vals = pd.to_numeric(df['n_flows'], errors='raise').to_numpy(dtype=np.float64)
        if len(np.unique(ids)) != len(ids) or not ((ids >= 0) & (ids < N_HOURS)).all():
            raise RuntimeError(f'Kurum {k}: bozuk id_time')
        if (not np.isfinite(vals).all()) or (vals < 0).any():
            raise RuntimeError(f'Kurum {k}: bozuk n_flows')
        if k in train_eligible_ids:
            # Exclude future test targets BEFORE allocating series.
            mask = ids < i_test
            y = np.full(i_test, np.nan, dtype=np.float64)
            y[ids[mask]] = vals[mask]
            first = y[:i_first]
            if not np.isfinite(first).any():
                raise RuntimeError(f'Kurum {k}: aday ama ilk yilda veri yok')
            train_stats.append({'kurum_id': k,
                                'ilk_yil_medyan_akis': float(np.nanmedian(first)),
                                'ilk_yil_gozlem': int(np.isfinite(first).sum())})
            series_by_id[k] = y
        if len(seen) % 50 == 0:
            print('Taranan kurum:', len(seen))
if len(seen) != EXPECTED_INSTITUTIONS or len(train_stats) != len(train_eligible_ids):
    raise RuntimeError('Kurum envanteri veya egitim kohortu uyusmuyor')

ranked = pd.DataFrame(train_stats).sort_values(['ilk_yil_medyan_akis','kurum_id']).reset_index(drop=True)
ranked['egitim_olcek_grubu'] = pd.qcut(np.arange(len(ranked)), NUM_BINS, labels=False).astype(int) + 1
selected_ids = sorted(train_eligible_ids)
selection = ranked.assign(deneye_dahil=lambda x: x['kurum_id'].isin(selected_ids))
scale_of_id = dict(zip(ranked['kurum_id'].astype(int), ranked['egitim_olcek_grubu'].astype(int)))
print('Tam kohort kurum:', len(selected_ids), '| ilk-yil olcek gruplari:', NUM_BINS)
print('Olcek gruplari kurum sayisi:', ranked.groupby('egitim_olcek_grubu').size().to_dict())


def scores(actual, predicted):
    a = np.asarray(actual, np.float64)
    p = np.asarray(predicted, np.float64)
    if not len(a) or not (np.isfinite(a).all() and np.isfinite(p).all()):
        raise RuntimeError('Bos/gecersiz tahmin metrikleri')
    err = np.abs(a-p)
    denom = np.abs(a)+np.abs(p)
    smape_items = np.divide(200*err, denom, out=np.zeros_like(err), where=denom>0)
    total = np.abs(a).sum()
    return {'smape_yuzde': float(smape_items.mean()),
            'mae': float(err.mean()),
            'rmse': float(np.sqrt(np.mean((a-p)**2))),
            'wape_yuzde': float(100*err.sum()/total) if total>0 else np.nan}


# Model settings and the evaluation mask are identical to stage 35.
# Each monthly refit is an EXPANDING model, not a sliding-window model.
# Unused/skipped months are still present in the available past training data.
monthly_rows, whole_rows, fit_rows = [], [], []
skipped_windows = 0
updated_events = 0
for seq, k in enumerate(selected_ids, 1):
    y = series_by_id[k]
    eligible = np.isfinite(y)
    lag_arrays = []
    for lag in LAGS:
        v = np.full(i_test, np.nan, dtype=np.float64)
        v[lag:] = y[:-lag]
        eligible &= np.isfinite(v)
        lag_arrays.append(v)
    indices = np.flatnonzero(eligible)
    first_train = indices[indices < i_first]
    if len(first_train) < 500:
        raise RuntimeError(f'Kurum {k}: 30. asamaya ragmen ilk egitim yetersiz')
    X = np.stack([np.log1p(v[indices]) for v in lag_arrays], axis=1)
    z = np.log1p(y[indices])
    position = np.full(i_test, -1, np.int64)
    position[indices] = np.arange(len(indices))

    def fit_at(cutoff, name, month_number):
        # Training timestamps must precede the prediction month, strictly.
        rows = indices < cutoff
        if not rows.any() or indices[rows].max() >= cutoff:
            raise RuntimeError('Gelecek veri sizintisi veya bos train')
        tic = time.perf_counter()
        model = HistGradientBoostingRegressor(**HGB_PARAMS)
        model.fit(X[rows], z[rows])
        elapsed = time.perf_counter() - tic
        ceiling = float(z[rows].max() + np.log(10.0))
        fit_rows.append({'kurum_id':k,'egitim_olcek_grubu':scale_of_id[k],
                         'strateji':name,'yeniden_egitim_ay_sira':month_number,
                         'egitim_kesim_haric_utc':str(when[cutoff]),
                         'son_egitim_id_time':int(indices[rows].max()),
                         'egitim_ornek':int(rows.sum()),'fit_saniye':elapsed})
        return (model, ceiling)

    first = fit_at(i_first, 'hgb_sabit', 1)
    # The shared first fit is counted for BOTH strategies in total cost;
    # no needless second fitting is performed.
    first_fit_time = fit_rows[-1]['fit_saniye']
    fit_rows.append({'kurum_id':k,'egitim_olcek_grubu':scale_of_id[k],
                     'strateji':'hgb_aylik_expanding','yeniden_egitim_ay_sira':1,
                     'egitim_kesim_haric_utc':str(when[i_first]),
                     'son_egitim_id_time':int(first_train.max()),
                     'egitim_ornek':int(len(first_train)),
                     'fit_saniye':first_fit_time})

    predictions = {'hgb_sabit':[], 'hgb_aylik_expanding':[]}
    actual_parts = []
    for mi in range(12):
        begin, end = monthly_ix[mi], monthly_ix[mi+1]
        month_ids = indices[(indices >= begin) & (indices < end)]
        # Refitting is a CALENDAR EVENT, separate from evaluation eligibility.
        # All training rows must satisfy indices < begin.
        if mi == 0:
            updated = first
            fit_this_month = 0.0
            refit = 0
        else:
            updated = fit_at(begin, 'hgb_aylik_expanding', mi+1)
            fit_this_month = fit_rows[-1]['fit_saniye']
            refit = 1
            updated_events += 1
        # Eligibility is applied only to forecasting/metric rows.
        if len(month_ids) < MIN_EVAL:
            skipped_windows += 1
            continue
        pos = position[month_ids]
        if (pos < 0).any():
            raise RuntimeError('Ornek pozisyonu bulunamadi')
        pred = {}
        for strategy, state in (('hgb_sabit',first),('hgb_aylik_expanding',updated)):
            transformed = state[0].predict(X[pos])
            pred[strategy] = np.expm1(np.clip(transformed, 0., state[1]))
        true = y[month_ids]
        for strategy in pred:
            stats = scores(true, pred[strategy])
            monthly_rows.append({'kurum_id':k,'egitim_olcek_grubu':scale_of_id[k],
                                 'ay_sira':mi+1,'baslangic_utc':str(month_starts[mi]),
                                 'bitis_haric_utc':str(month_starts[mi+1]),
                                 'ortak_ornek':int(len(month_ids)),
                                 'strateji':strategy,
                                 'bu_ay_yeniden_egitim':refit if strategy=='hgb_aylik_expanding' else 0,
                                 'bu_ay_fit_saniye':fit_this_month if strategy=='hgb_aylik_expanding' else 0.,
                                 **stats})
            predictions[strategy].append(pred[strategy])
        actual_parts.append(true)
    if not actual_parts:
        raise RuntimeError(f'Kurum {k}: hicbir uygun degerlendirme ayi yok')
    actual = np.concatenate(actual_parts)
    for strategy, chunks in predictions.items():
        whole_rows.append({'kurum_id':k,'egitim_olcek_grubu':scale_of_id[k],
                           'strateji':strategy,'ortak_ornek':int(len(actual)),
                           'degerlendirilen_ay':int(len(actual_parts)),
                           **scores(actual, np.concatenate(chunks))})
    if seq % 25 == 0 or seq == len(selected_ids):
        print(f'Kurum {seq:03d}/{len(selected_ids)} | kurum_id={k} | ilerleme')

monthly = pd.DataFrame(monthly_rows)
whole = pd.DataFrame(whole_rows)
fits = pd.DataFrame(fit_rows)
expected_refit = 276 * 11
if updated_events != expected_refit:
    raise RuntimeError(f'Aylik HGB refit eksik: {updated_events} / {expected_refit}')
if len(fits[fits['strateji'].eq('hgb_aylik_expanding')]) != 276 * 12:
    raise RuntimeError('Aylik HGB mantiksal ilk+aylik fit kaydi eksik')
if len(monthly) != 2*3297 or len(whole) != 2*276:
    raise RuntimeError(f'30/35 ile beklenen ornek kapsami uyusmuyor: {len(monthly)}, {len(whole)}')
if monthly.groupby(['kurum_id','ay_sira'])['strateji'].nunique().ne(2).any():
    raise RuntimeError('Ortak kurum-ay maskesi bozuk')
if monthly.groupby(['kurum_id','ay_sira'])['ortak_ornek'].nunique().ne(1).any():
    raise RuntimeError('Ortak ornek sayilari bozuk')

# Reported stage-35 fixed model must be reproduced under the identical mask.
ref35 = pd.read_csv(METRIC35, sep='\t')
ref35 = ref35.loc[ref35['model'].eq('hgb_sabit'),
                 ['kurum_id','ay_sira','ortak_ornek','smape_yuzde','mae','wape_yuzde','rmse']]
current_fixed = monthly.loc[monthly['strateji'].eq('hgb_sabit')]
check35 = current_fixed.merge(ref35,on=['kurum_id','ay_sira'],how='outer',
                              validate='one_to_one',indicator=True,
                              suffixes=('_36','_35'))
if len(check35) != 3297 or not check35['_merge'].eq('both').all():
    raise RuntimeError('35 HGB sabit model: kurum-ay maskesi farkli')
if not check35['ortak_ornek_36'].eq(check35['ortak_ornek_35']).all():
    raise RuntimeError('35 HGB sabit model: ornek sayilari farkli')
for metric in ['smape_yuzde','mae','wape_yuzde','rmse']:
    err = (check35[f'{metric}_36'] - check35[f'{metric}_35']).abs()
    if err.notna().any() and err.max() > 1e-4:
        raise RuntimeError(f'35 HGB replikasyonu basarisiz: {metric} {err.max():.7f}')

# Cross-check fixed versus updated *first* month; same fitted object.
first_comparison = monthly.loc[monthly['ay_sira'].eq(1)].pivot(
    index='kurum_id', columns='strateji', values='smape_yuzde')
if not np.allclose(first_comparison['hgb_sabit'],first_comparison['hgb_aylik_expanding'],rtol=0,atol=0):
    raise RuntimeError('Ay 1: sabit ve expanding HGB farkli')

# Read stage-30 Ridge results unchanged, for cross-family interpretation.
ref30 = pd.read_csv(METRIC30_ALL,sep='\t')
ref30 = ref30[ref30['strateji'].isin(['ridge_sabit_eski','ridge_aylik_expanding'])]
if len(ref30) != len(monthly):
    raise RuntimeError('30 Ridge gelistirme kurumu-ay sayisi farkli')
keys36 = monthly[['kurum_id','ay_sira','ortak_ornek']].drop_duplicates()
keys30 = ref30[['kurum_id','ay_sira','ortak_ornek']].drop_duplicates()
if len(keys36) != len(keys30) or not keys36.merge(keys30,
    on=['kurum_id','ay_sira','ortak_ornek'],how='outer',indicator=True)['_merge'].eq('both').all():
    raise RuntimeError('30 Ridge ile 36 HGB kurum-ay/ornek maskesi farkli')

mwide = monthly.pivot(index=['kurum_id','ay_sira'],columns='strateji',values='smape_yuzde').reset_index()
mwide['hgb_guncel_eksi_sabit_smape_puan'] = mwide['hgb_aylik_expanding']-mwide['hgb_sabit']
mwide['hgb_guncelleme_kazanci_smape_puan'] = -mwide['hgb_guncel_eksi_sabit_smape_puan']
rwide = ref30.pivot(index=['kurum_id','ay_sira'],columns='strateji',values='smape_yuzde').reset_index()
rwide['ridge_guncel_eksi_sabit_smape_puan'] = rwide['ridge_aylik_expanding']-rwide['ridge_sabit_eski']
family_month = mwide.merge(rwide[['kurum_id','ay_sira','ridge_guncel_eksi_sabit_smape_puan']],
                            on=['kurum_id','ay_sira'],validate='one_to_one')
family_month['hgb_eksi_ridge_guncelleme_farki_puan'] = (family_month['hgb_guncel_eksi_sabit_smape_puan']-
                                                       family_month['ridge_guncel_eksi_sabit_smape_puan'])
monthly_summary = monthly.groupby(['ay_sira','strateji'],as_index=False).agg(
    kurum=('kurum_id','nunique'),kurum_medyan_smape=('smape_yuzde','median'),
    kurum_medyan_wape=('wape_yuzde','median'),kurum_medyan_mae=('mae','median'),
    toplam_refit=('bu_ay_yeniden_egitim','sum'),aylik_refit_saniye=('bu_ay_fit_saniye','sum'))
paired_month = family_month.groupby('ay_sira',as_index=False).agg(
    kurum=('kurum_id','nunique'),
    hgb_guncel_iyi_kurum=('hgb_guncel_eksi_sabit_smape_puan',lambda x:int((x<-1e-9).sum())),
    hgb_sabit_iyi_kurum=('hgb_guncel_eksi_sabit_smape_puan',lambda x:int((x>1e-9).sum())),
    hgb_medyan_guncel_eksi_sabit=('hgb_guncel_eksi_sabit_smape_puan','median'),
    hgb_ortalama_guncel_eksi_sabit=('hgb_guncel_eksi_sabit_smape_puan','mean'),
    ridge_medyan_guncel_eksi_sabit=('ridge_guncel_eksi_sabit_smape_puan','median'),
    iki_aile_medyan_farklarin_farki=('hgb_eksi_ridge_guncelleme_farki_puan','median'))
whole_summary = whole.groupby('strateji',as_index=False).agg(
    kurum=('kurum_id','nunique'),kurum_medyan_smape=('smape_yuzde','median'),
    kurum_medyan_wape=('wape_yuzde','median'),kurum_medyan_mae=('mae','median'))
w = whole.pivot(index='kurum_id',columns='strateji',values='smape_yuzde').reset_index()
w['hgb_guncel_eksi_sabit_smape_puan'] = w['hgb_aylik_expanding']-w['hgb_sabit']
ref30whole = pd.read_csv(WHOLE30_ALL,sep='\t')
rw = ref30whole[ref30whole['strateji'].isin(['ridge_sabit_eski','ridge_aylik_expanding'])].pivot(
    index='kurum_id',columns='strateji',values='smape_yuzde').reset_index()
rw['ridge_guncel_eksi_sabit_smape_puan'] = rw['ridge_aylik_expanding']-rw['ridge_sabit_eski']
whole_families = w.merge(rw[['kurum_id','ridge_guncel_eksi_sabit_smape_puan']],
                        on='kurum_id',validate='one_to_one')
whole_families['hgb_eksi_ridge_guncelleme_farki_puan'] = (whole_families['hgb_guncel_eksi_sabit_smape_puan']-
                                                         whole_families['ridge_guncel_eksi_sabit_smape_puan'])
whole_families['egitim_olcek_grubu'] = whole_families['kurum_id'].map(scale_of_id)
by_scale = whole_families.groupby('egitim_olcek_grubu',as_index=False).agg(
    kurum=('kurum_id','nunique'),
    hgb_medyan_guncel_eksi_sabit=('hgb_guncel_eksi_sabit_smape_puan','median'),
    ridge_medyan_guncel_eksi_sabit=('ridge_guncel_eksi_sabit_smape_puan','median'),
    hgb_guncel_iyi_kurum=('hgb_guncel_eksi_sabit_smape_puan',lambda x:int((x<-1e-9).sum())))
fit_cost = fits.groupby('strateji',as_index=False).agg(
    toplam_fit_saniye=('fit_saniye','sum'),model_fit_olayi=('fit_saniye','size'))

# Sonradan yapilan maliyet duzeltmesi orijinal kabul edilen
# kurum-ay tahmin performansini DEĞİŞTİRMEMELİDİR.
old36 = pd.read_csv(BASE_OUT / '36_Kurum_Ay_HGB_Strateji_Metrikleri.tsv', sep='\t')
keys36 = ['kurum_id', 'ay_sira', 'strateji']
metrics36 = ['ortak_ornek', 'smape_yuzde', 'mae', 'rmse', 'wape_yuzde']
cmp36 = monthly[keys36 + metrics36].merge(
    old36[keys36 + metrics36], on=keys36, how='outer',
    validate='one_to_one', indicator=True, suffixes=('_new', '_old'))
if len(cmp36) != len(monthly) or not cmp36['_merge'].eq('both').all():
    raise RuntimeError('Duzeltici 36: orijinal kurum-ay/strateji maskesi farkli')
for metric in metrics36:
    a, b = cmp36[f'{metric}_new'].to_numpy(), cmp36[f'{metric}_old'].to_numpy()
    if not np.allclose(a, b, rtol=1e-10, atol=1e-4, equal_nan=True):
        raise RuntimeError(f'Duzeltici 36: performans metrigi farkli - {metric}')
print('Duzeltici 36: orijinal kurum-ay ve performans metrikleri EŞLEŞTİ.')

saved = {
    '36_Kurum_Ay_HGB_Strateji_Metrikleri.tsv':monthly,
    '36_Kurum_Tum_Donem_HGB_Metrikleri.tsv':whole,
    '36_HGB_Aylik_Strateji_Ozeti.tsv':monthly_summary,
    '36_HGB_Aylik_Eslesik_Fark_Ozeti.tsv':paired_month,
    '36_HGB_ve_Ridge_Aylik_Guncelleme_Etkisi.tsv':family_month,
    '36_HGB_Tum_Donem_Strateji_Ozeti.tsv':whole_summary,
    '36_HGB_ve_Ridge_Tum_Donem_Guncelleme_Etkisi.tsv':whole_families,
    '36_HGB_Trafik_Olcegi_Grubu_Guncelleme_Etkisi.tsv':by_scale,
    '36_HGB_Yeniden_Egitim_Olaylari_ve_Maliyet.tsv':fits,
    '36_HGB_Toplam_Fit_Maliyeti.tsv':fit_cost,
    '36_HGB_35_Replikasyon_Denetimi.tsv':check35,
}
for name, table in saved.items():
    target = OUT/name
    table.to_csv(target,sep='\t',index=False,encoding='utf-8-sig',float_format='%.8f')
    print('Kaydedildi:',target,'| satir:',len(table))

report = {
    'asama':36,'arastirma_sorusu':'HGB icin aylik expanding yeniden egitimin sabit HGB karsisinda faydasi ve maliyeti',
    'kurum':len(selected_ids),'ortak_kurum_ay':len(mwide),
    'ilk_egitim_bitisi_haric':str(FIRST_CUTOFF),'gelistirme_sonu_haric':str(TEST_CUTOFF),
    'hgb_parametreleri':HGB_PARAMS,'lags':list(LAGS),'log1p':True,
    'yeniden_egitim':'degerlendirme filtresinden bagimsiz tum takvim aylarinda gecmise dayali refit; 1. ay ayni ilk fit',
    'ilk_fit_iki_stratejinin_maliyetine_dahil':True,
    'ilk_egitim_yili_kohortu':276,'min_ay_ornegi':MIN_EVAL,
    'atlanan_kurum_ay':skipped_windows,'aylik_refit_sayisi':updated_events,
    '35_hgb_sabit_replikasyonu':True,'30_ridge_kurum_ay_maskesi_uyumu':True,
    'bagimsiz_test_kullanildi':False,'eksik_saat_sifir_yapildi':False,
    'hiperparametre_aramasi':False,
    'sinirlar':[
        'HGB ayarlari 34-35 asamalarinda secilen sabit pilot parametreleridir, optimum olduklari iddia edilmez.',
        'Ridge 30 raporundan okunur; deney 36 yalnizca HGB modellerini yeniden egitir.',
        'Aylik expanding model hem daha yeni hem daha cok egitim verisi kullanir; etkiler ayristirilmaz.',
        'Gelistirme verisinde coklu karar/deney yapildigi icin bu istatistikler bagimsiz nihai genelleme kaniti degildir.',
        'Aylik medyan farki, tum donem kurum medyanlari farkina esit olmak zorunda degildir.',
        'Model fit maliyeti yalnizca fit() surelerini icerir; veri okuma ve tahmin suresi dahil degildir.',
        'Aylik hata farklari concept drift veya nedensel model yasi kaniti degildir.'
    ]
}
(OUT/'43_D36_HGB_Aylik_Egitim_Duzeltme_Protokolu.json').write_text(
    json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n=== HGB SABIT vs AYLIK: TUM DONEM KURUM MEDYANLARI ===')
print(whole_summary.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('\n=== HGB AYLIK ESLESIK SMAPE ve RIDGE 30 KARSILASTIRMASI ===')
print(paired_month.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('\n=== KURUM BAZLI TUM DONEM ESLESIK ETKI ===')
for col in ['hgb_guncel_eksi_sabit_smape_puan','ridge_guncel_eksi_sabit_smape_puan','hgb_eksi_ridge_guncelleme_farki_puan']:
    print(col,'| medyan:',round(whole_families[col].median(),6),
          '| ortalama:',round(whole_families[col].mean(),6))
print('HGB guncelleme daha iyi kurum:',int((w['hgb_guncel_eksi_sabit_smape_puan'] < -1e-9).sum()),
      '| sabit HGB daha iyi kurum:',int((w['hgb_guncel_eksi_sabit_smape_puan'] > 1e-9).sum()))
print('\n=== HGB TRAFIK OLCEGI GRUPLARI ===')
print(by_scale.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('\n=== MODEL FIT MALIYETLERI (SADECE FIT) ===')
print(fit_cost.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('Ek HGB aylik refit:',updated_events,'| <100 ornek nedeniyle atlanan kurum-ay:',skipped_windows)
print('35 sabit HGB metrikleri: DOGRULANDI | 30 Ridge maskesi: DOGRULANDI')
print('Bagimsiz test: KULLANILMADI | Ham veri: DEGISTIRILMEDI')
print('Toplam gecen sure (s):',round(time.perf_counter()-started,2))
print('36 TAMAMLANDI.')
