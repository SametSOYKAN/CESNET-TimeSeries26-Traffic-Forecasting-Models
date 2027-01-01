# -*- coding: utf-8 -*-
"""34 - CESNET-TimeSeries26: Ridge vs HistGradientBoosting fixed-model pilot.

RESEARCH: Are the forecasting and temporal stability conclusions based solely
on Ridge, or do we observe different behavior with a nonlinear tree model?

Integrity:
 - Comparison uses the *same* training year, lags, target, model age, and
   institution-month target timestamps as stage 30.
 - No test data at/after 2025-10-09 is loaded into modeled time series.
 - Institution pilot cohort is sampled deterministically using ONLY first-year
   training data, stratified by training median n_flows (4 rank groups x 6).
 - Models are trained ONCE on the first year, never refitted in pilot.
 - Hyperparameters fixed in advance, no tuning or claim of optimality.
 - A monthly window with <100 available common samples is excluded for both.
 - Missing hours remain NaN; no forward fill or assumption of zero traffic.
 - Comparing monthly errors cannot prove concept drift or a causal age effect.
 - Stage 30's Ridge scores are checked against this implementation.

Reproducibility: CPU-only, scikit-learn >=1.2; requires stage 25 + stage 30.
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
OUT = ROOT / '03_Deneyler'
PROTO25 = ROOT / '01_Veri_Analizi' / '25_Deney_Protokolu_ve_Sizinti_Denetimi.json'
COHORT30 = OUT / '30_Ilk_Yil_Egitim_Kapsami_ve_Adaylar.tsv'
METRIC30 = OUT / '30_Kurum_Ay_Model_Yasi_Metrikleri.tsv'

START = pd.Timestamp('2023-10-09T00:00:00Z')
FIRST_CUTOFF = pd.Timestamp('2024-10-09T00:00:00Z')
TEST_CUTOFF = pd.Timestamp('2025-10-09T00:00:00Z')
N_HOURS = 23902
EXPECTED_INSTITUTIONS = 285
LAGS = (1, 24, 168)
MIN_EVAL = 100
NUM_BINS, PER_BIN = 4, 6
RIDGE_ALPHA = 1.0
HGB_PARAMS = dict(loss='squared_error', learning_rate=0.06,
                  max_iter=100, max_leaf_nodes=15, max_depth=5,
                  min_samples_leaf=50, l2_regularization=1.0,
                  early_stopping=False, random_state=42)

for p in (ARCHIVE, PROTO25, COHORT30, METRIC30):
    if not p.is_file():
        raise FileNotFoundError(f'Gerekli onceki asama veya arsiv dosyasi yok: {p}')
OUT.mkdir(parents=True, exist_ok=True)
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
print('34 - CESNET / RIDGE vs HISTGRADIENTBOOSTING / SABIT MODEL YASI PILOTU')
print('Ilk egitim: 2023-10-09 -- 2024-10-08 UTC; ileri degerlendirme 12 ay.')
print('Pilot: egitim yilinda trafik olcegine gore 4 grup x 6 = 24 kurum.')
print('TUM modeller SABIT; bu asamada yeniden egitim YOK.')
print('Test verisi YOK; hiperparametre aramasi YOK; eksik saat = 0 YOK.')
print('='*77)

# Single archive read. Keep only development-period data for train-selected
# institutions. Select pilot after ranking training-year medians.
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
picked = []
for group, table in ranked.groupby('egitim_olcek_grubu', sort=True):
    table = table.sort_values(['ilk_yil_medyan_akis','kurum_id']).reset_index(drop=True)
    # Equally spaced ranks WITHIN each training-only scale group.
    positions = np.linspace(0, len(table)-1, PER_BIN).round().astype(int)
    if len(set(positions)) != PER_BIN:
        raise RuntimeError('Pilot kurum seciminde tekrar eden konum')
    picked.extend(table.iloc[positions]['kurum_id'].astype(int).tolist())
pilot_ids = sorted(set(picked))
if len(pilot_ids) != NUM_BINS * PER_BIN:
    raise RuntimeError(f'Pilot kurum sayisi tutarsiz: {len(pilot_ids)}')
selection = ranked.assign(pilota_secildi=lambda x: x['kurum_id'].isin(pilot_ids))
for k in list(series_by_id):
    if k not in pilot_ids:
        del series_by_id[k]
print('\nSecilen pilot kurumlar:', pilot_ids)
print('Kurum sayisi:', len(pilot_ids), '| ilk-yil olcek gruplari:', NUM_BINS)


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

monthly_rows, whole_rows, model_meta = [], [], []
for seq, k in enumerate(pilot_ids, 1):
    y = series_by_id[k]
    present = np.isfinite(y)
    lag_values = []
    eligible = present.copy()
    for lag in LAGS:
        lagged = np.full(i_test, np.nan, dtype=np.float64)
        lagged[lag:] = y[:-lag]
        lag_values.append(lagged)
        eligible &= np.isfinite(lagged)
    indices = np.flatnonzero(eligible)
    train_ids = indices[indices < i_first]
    if len(train_ids) < 500:
        raise RuntimeError(f'Kurum {k}: 30 kohortuna ragmen egitim yetersiz')
    X = np.empty((len(indices), 3), dtype=np.float64)
    for j, arr in enumerate(lag_values):
        X[:,j] = np.log1p(arr[indices])
    z = np.log1p(y[indices])
    train_mask = indices < i_first
    # Predict with per-institution feature arrays in the SAME original 30 lag order.
    x_train, z_train = X[train_mask], z[train_mask]
    ceiling = float(z_train.max() + np.log(10.0))
    models = {
        'ridge_sabit': Ridge(alpha=RIDGE_ALPHA, fit_intercept=True, solver='svd'),
        'hgb_sabit': HistGradientBoostingRegressor(**HGB_PARAMS),
    }
    preds = {}
    for label, model in models.items():
        tic = time.perf_counter()
        model.fit(x_train, z_train)
        elapsed = time.perf_counter() - tic
        tic = time.perf_counter()
        # Only timestamps where the target and all 3 past lags are available.
        p_all = np.expm1(np.clip(model.predict(X), 0., ceiling))
        predict_secs = time.perf_counter()-tic
        if (p_all < 0).any() or not np.isfinite(p_all).all():
            raise RuntimeError('Gecersiz model tahmini')
        preds[label] = p_all
        model_meta.append({'kurum_id':k, 'model':label,
                           'ilk_yil_egitim_ornek':int(train_mask.sum()),
                           'fit_saniye':elapsed,'tahmin_saniye':predict_secs,
                           'tahmin_ust_sinir_log':ceiling})
    used_target_indices = []
    actual_parts, ridge_parts, hgb_parts = [], [], []
    for mi in range(12):
        in_month = (indices >= monthly_ix[mi]) & (indices < monthly_ix[mi+1])
        pos = np.flatnonzero(in_month)
        if len(pos) < MIN_EVAL:
            continue
        target_ids = indices[pos]
        true = y[target_ids]
        for label in models:
            stat = scores(true, preds[label][pos])
            monthly_rows.append({'kurum_id':k,'ay_sira':mi+1,
                                 'baslangic_utc':str(month_starts[mi]),
                                 'ortak_ornek':len(pos), 'model':label, **stat})
        used_target_indices.extend(target_ids.tolist())
        actual_parts.append(true)
        ridge_parts.append(preds['ridge_sabit'][pos])
        hgb_parts.append(preds['hgb_sabit'][pos])
    if actual_parts:
        yy = np.concatenate(actual_parts)
        for label, chunks in (('ridge_sabit',ridge_parts), ('hgb_sabit',hgb_parts)):
            whole_rows.append({'kurum_id':k, 'model':label,
                               'ortak_ornek':len(yy), **scores(yy,np.concatenate(chunks))})
    print(f'Pilot {seq:02d}/{len(pilot_ids)} | kurum {k} | egitim {len(train_ids)} | degerlendirme {len(used_target_indices)}')

monthly = pd.DataFrame(monthly_rows)
whole = pd.DataFrame(whole_rows)
fits = pd.DataFrame(model_meta)
if monthly.empty or monthly.groupby(['kurum_id','ay_sira'])['model'].nunique().ne(2).any():
    raise RuntimeError('Pilot aylik eslesik gozlemler uyusmuyor')

# Stage-30 Ridge replication on same institutions/months; never uses test period.
old = pd.read_csv(METRIC30, sep='\t')
old = old.loc[old['strateji'].eq('ridge_sabit_eski') & old['kurum_id'].isin(pilot_ids)]
check = monthly.loc[monthly['model'].eq('ridge_sabit')].merge(
    old[['kurum_id','ay_sira','ortak_ornek','smape_yuzde','mae','wape_yuzde']],
    on=['kurum_id','ay_sira'], how='outer', validate='one_to_one', indicator=True, suffixes=('_34','_30'))
if not check['_merge'].eq('both').all() or not (check['ortak_ornek_34']==check['ortak_ornek_30']).all():
    raise RuntimeError('30. asama Ridge ile pilot kurum-ay veya ornek sayisi eslesmiyor')
for metric in ['smape_yuzde','mae','wape_yuzde']:
    diff = (check[f'{metric}_34']-check[f'{metric}_30']).abs()
    if diff.notna().any() and diff.max() > 0.0001:
        raise RuntimeError(f'30. asama Ridge replikasyonu uyusmuyor: {metric} max fark {diff.max()}')
print('\n30. asama sabit Ridge metrikleri birebir dogrulandi (rapor yuvarlama toleransi).')

wide = monthly.pivot(index=['kurum_id','ay_sira'], columns='model', values='smape_yuzde').reset_index()
wide['hgb_eksi_ridge_smape_puan'] = wide['hgb_sabit']-wide['ridge_sabit']
by_month = wide.groupby('ay_sira', as_index=False).agg(
    kurum=('kurum_id','nunique'),
    hgb_iyi_kurum=('hgb_eksi_ridge_smape_puan', lambda x: int((x < -1e-9).sum())),
    ridge_iyi_kurum=('hgb_eksi_ridge_smape_puan', lambda x: int((x > 1e-9).sum())),
    medyan_hgb_eksi_ridge=('hgb_eksi_ridge_smape_puan','median'),
    ortalama_hgb_eksi_ridge=('hgb_eksi_ridge_smape_puan','mean'))
month_summary = monthly.groupby(['ay_sira','model'], as_index=False).agg(
    kurum=('kurum_id','nunique'),
    kurum_medyan_smape=('smape_yuzde','median'),
    kurum_medyan_wape=('wape_yuzde','median'),
    kurum_medyan_mae=('mae','median'))
whole_summary = whole.groupby('model', as_index=False).agg(
    kurum=('kurum_id','nunique'),
    kurum_medyan_smape=('smape_yuzde','median'),
    kurum_medyan_wape=('wape_yuzde','median'),
    kurum_medyan_mae=('mae','median'))
whole_wide = whole.pivot(index='kurum_id',columns='model',values='smape_yuzde')
whole_wide['hgb_eksi_ridge_smape_puan'] = whole_wide['hgb_sabit']-whole_wide['ridge_sabit']

files = {
    '34_Ilk_Yil_Olcek_Katmanlari_ve_Pilot_Kurumlar.tsv': selection,
    '34_Kurum_Model_Ilk_Egitim_Sureleri.tsv': fits,
    '34_Kurum_Ay_Model_Metrikleri.tsv': monthly,
    '34_Aylik_Model_Karsilastirma_Ozeti.tsv': month_summary,
    '34_Aylik_Eslesik_Model_Farklari.tsv': wide,
    '34_Aylik_Eslesik_Fark_Ozeti.tsv': by_month,
    '34_Kurum_Tum_Donem_Model_Metrikleri.tsv': whole,
    '34_Tum_Donem_Genel_Ozet.tsv': whole_summary,
    '34_Ridge_Replikasyon_Denetimi.tsv': check,
}
for filename, table in files.items():
    target = OUT / filename
    table.to_csv(target, sep='\t', index=False, encoding='utf-8-sig', float_format='%.8f')
    print('Kaydedildi:', target, '| satir:', len(table))
summary = {
    'asama':34, 'soru':'Ridge bulgulari daha esnek sabit modelde de goruluyor mu?',
    'pilot':True, 'genellenebilirlik_sinirli':True,
    'pilot_secim':'Ilk egitim yilinin medyan n_flows degerine gore sirali 4 katman, her katmanda esit aralikli 6 kurum; gelecekteki veriyle secim yok',
    'pilot_kurumlar':pilot_ids,
    'train_end_exclusive_utc':str(FIRST_CUTOFF),
    'evaluation_end_exclusive_utc':str(TEST_CUTOFF),
    'n_flows_lags': list(LAGS), 'ridge_alpha':RIDGE_ALPHA,
    'hgb_params':HGB_PARAMS, 'hgb_optimal_parametre_iddiasi':False,
    'tum_modeller_sabit':True, 'yeniden_egitim_yapildi':False,
    'bagimsiz_test_kullanildi':False, 'eksik_saatler_sifir_yapildi':False,
    'minimum_kurum_ay_ornek':MIN_EVAL,
    'stage30_ridge_replikasyonu':True,
    'toplam_fit_saniye':fits.groupby('model')['fit_saniye'].sum().to_dict(),
    'tum_donem_smape_hgb_iyi_kurum':int((whole_wide['hgb_eksi_ridge_smape_puan'] < -1e-9).sum()),
    'tum_donem_smape_ridge_iyi_kurum':int((whole_wide['hgb_eksi_ridge_smape_puan'] > 1e-9).sum()),
    'kisitlar':[
        '24 kurumluk pilot genis kurum evrenine genellenemez.',
        'Algoritmalar ayni girdileri kullanir ama esit hiperparametre arama butcesi verilmedi; parametreler baslangic icin sabittir.',
        'Bu asamada yeniden egitim karsilastirilmaz; once sabit model sinifinin tahmin ve hata kararliligi sinanir.',
        'Aylik trafik donemleri mevsimsellige duyarlidir; bir hata artisi concept drift ya da nedensel model yasi etkisi kaniti degildir.',
        'Pilot sonucuna gore ayni gelistirme verisinde tekrar tekrar secim yapmak asiri uyuma yol acabilir.',
    ],
}
(OUT/'34_Model_Ailesi_Karsilastirma_Protokolu.json').write_text(
    json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')

print('\n=== TAM DONEM / KURUM MEDYANLARI ===')
print(whole_summary.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
print('\n=== AYLIK ESLESIK SMAPE (HGB - RIDGE) ===')
print(by_month.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
print('\n=== TUM DONEM KURUM KAZANANLARI ===')
print('HGB iyi:',summary['tum_donem_smape_hgb_iyi_kurum'],
      '| Ridge iyi:',summary['tum_donem_smape_ridge_iyi_kurum'])
print('\n=== MODEL FIT SURELERI (SADECE FIT) ===')
print(fits.groupby('model')['fit_saniye'].sum().round(4).to_string())
print('\nKontrol: Ridge 30. asama ile uyumlu; test hedefi kullanilmadi.')
print('Toplam gecen sure (s):',round(time.perf_counter()-started,2))
print('34 TAMAMLANDI: Karsilastirma bir pilot; concept drift ve optimal model iddiasi YOK.')
