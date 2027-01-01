# -*- coding: utf-8 -*-
"""28 - CESNET-TimeSeries26: Ridge ve son saat Naive haftalik kararlilik (SADECE train/validation).

Ham arşiv salt okunur. Bağımsız test hedefleri okunup değerlendirilmez.
Kurumlar yalnızca eğitim dönemi kapsamasına göre ön deney grubuna alınır.
Hedef n_flows[t], tahmin anı t-1 gözleminden hemen sonradır.
Ortak değerlendirme maskesi: t,t-1,t-24,t-168 mevcut.
26. asamadaki Ridge ve son-saat Naive birebir tekrar edilir; 26 metrikleriyle
kurum bazinda dogrulanir. Ardindan ayni dogrulama saatleri 7-gunluk sabit
pencerelere bolunur. Bu deney ne concept drift tespitidir ne de test sonucudur.
"""
from __future__ import annotations

import io
import json
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
OUT = ROOT / '03_Deneyler'
OUT.mkdir(parents=True, exist_ok=True)
REPORT = ROOT / '01_Veri_Analizi' / '25_Deney_Protokolu_ve_Sizinti_Denetimi.json'
OLD_METRICS = OUT / '26_Ilk_Modeller_Dogrulama_Kurum_Metrikleri.tsv'
OLD_GROUP = OUT / '26_Egitim_Kapsami_ve_On_Deney_Grubu.tsv'
WEEK_MIN_OBS = 48   # onceki haftalik kapsam icin aciklayici esik, model secimi degil
TOL = 1e-6

START = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
TEST_START = pd.Timestamp('2025-10-09T00:00:00Z')
LAST = pd.Timestamp('2026-06-30T21:00:00Z')
N = 23902
EXPECTED_KURUM = 285
LAGS = (1, 24, 168)
TRAIN_COVERAGE_THRESHOLD = 90.0
MIN_TRAIN_PAIRS = 500
MIN_VAL_PAIRS = 100
RIDGE_ALPHA = 1.0  # SABIT, dogrulama ile secilmez.

if not ARCHIVE.is_file():
    raise FileNotFoundError(f'Arsiv bulunamadi: {ARCHIVE}')
for required in (OLD_METRICS, OLD_GROUP):
    if not required.is_file():
        raise FileNotFoundError(f'26. asama ciktilari bulunamadi: {required}')
old_metrics = pd.read_csv(OLD_METRICS, sep='\t', encoding='utf-8-sig')
old_groups = pd.read_csv(OLD_GROUP, sep='\t', encoding='utf-8-sig')
old_wide = old_metrics.pivot(index='kurum_id', columns='model', values='smape_yuzde')
EXPECTED_IDS = set(map(int, old_wide.index))
if len(EXPECTED_IDS) != 274 or len(old_groups) != EXPECTED_KURUM:
    raise RuntimeError('26. asamadaki kurum sayilari beklentiden farkli; deney degistirilmeden incelenmeli')

print('=' * 79)
print('28 - CESNET / RIDGE VE SON SAAT NAIVE / HAFTALIK KARARLILIK')
print('26. asamanin modelleri sabit; haftalik dogrulama hatalari karsilastirilir.')
print('Bagimsiz test metrikleri hesaplanmaz; ham arşiv salt okunur.')
print('=' * 79)

# Beklenen 25. asama bolunmesini haricen de dogrula.
if not REPORT.is_file():
    raise FileNotFoundError(f'25. asama protokol raporu gerekli: {REPORT}')
r = json.loads(REPORT.read_text(encoding='utf-8'))
if r.get('referans_utc_saat') != N or r.get('kurum') != EXPECTED_KURUM:
    raise RuntimeError('25. asama raporuyla referans veri uyusmuyor')
periods = {p['donem']: p for p in r['donemler']}
train_shared_loss = int(periods['egitim']['ortak_kayip_saat'])
if train_shared_loss < 0 or train_shared_loss >= 15144:
    raise RuntimeError('25. asama egitim donemi ortak kayip sayisi gecersiz')

# Orijinal zaman ekseni, dosya sirasi varsayimi olmadan dogrulanir.
with tarfile.open(ARCHIVE, mode='r|gz') as archive:
    axis = None
    for member in archive:
        if member.name.replace('\\', '/') == 'institutions/times/times_1_hour.csv':
            stream = archive.extractfile(member)
            if stream is None:
                raise RuntimeError('Zaman ekseni okunamadi')
            with stream:
                axis = pd.read_csv(io.BytesIO(stream.read()))
            break
if axis is None:
    raise RuntimeError('Orijinal zaman ekseni bulunamadi')
if len(axis) != N or not np.array_equal(axis['id_time'].to_numpy(), np.arange(N)):
    raise RuntimeError('Zaman ekseni id_time duzensiz')
when = pd.DatetimeIndex(pd.to_datetime(axis['time'], utc=True, errors='raise'))
expected = pd.date_range(START, periods=N, freq='h')
if not when.equals(expected) or when[-1] != LAST:
    raise RuntimeError('Zaman ekseni veya UTC araliklari beklenenle uyusmuyor')
train_mask = np.asarray(when < TRAIN_END, dtype=bool)
val_mask = np.asarray((when >= TRAIN_END) & (when < TEST_START), dtype=bool)
test_mask = np.asarray(when >= TEST_START, dtype=bool)
if not ((train_mask.astype(int) + val_mask.astype(int) + test_mask.astype(int)) == 1).all():
    raise RuntimeError('Donemler cakismali')


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    if len(y_true) == 0:
        return {'mae': np.nan, 'rmse': np.nan, 'smape_yuzde': np.nan,
                'wape_yuzde': np.nan, 'ortalama_gercek': np.nan}
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        raise RuntimeError('Metriklerde sonsuz veya sayisal olmayan deger')
    err = np.abs(yt - yp)
    denom = np.abs(yt) + np.abs(yp)
    # Iki taraf sifir ise hata 0; sMAPE icin 200*abs(error)/(abs(y)+abs(pred)).
    smape = np.divide(200.0 * err, denom, out=np.zeros_like(err), where=denom > 0)
    ysum = np.abs(yt).sum()
    return {
        'mae': float(err.mean()),
        'rmse': float(np.sqrt(np.mean((yt - yp)**2))),
        'smape_yuzde': float(smape.mean()),
        'wape_yuzde': float(100.0 * err.sum() / ysum) if ysum > 0 else np.nan,
        'ortalama_gercek': float(yt.mean()),
    }

rows = []
weekly_rows = []
checks = []
all_ids = set()
processed = 0
start_time = time.perf_counter()

with tarfile.open(ARCHIVE, mode='r|gz') as archive:
    for member in archive:
        name = member.name.replace('\\', '/')
        if not (member.isfile() and name.startswith('institutions/agg_1_hour/') and name.endswith('.csv')):
            continue
        stem = Path(name).stem
        if not stem.isdigit():
            raise RuntimeError(f'Beklenmeyen kurum dosyasi: {name}')
        kurum = int(stem)
        if kurum in all_ids:
            raise RuntimeError(f'Tekrarli kurum ID: {kurum}')
        all_ids.add(kurum)
        stream = archive.extractfile(member)
        if stream is None:
            raise RuntimeError(f'Kurum verisi okunamadi: {kurum}')
        with stream:
            df = pd.read_csv(io.BytesIO(stream.read()), usecols=['id_time', 'n_flows'])
        ids = pd.to_numeric(df['id_time'], errors='raise').to_numpy()
        values = pd.to_numeric(df['n_flows'], errors='raise').to_numpy(dtype=np.float64)
        if not (np.isfinite(ids).all() and np.all(ids == np.floor(ids))
                and np.all((ids >= 0) & (ids < N)) and len(np.unique(ids)) == len(ids)):
            raise RuntimeError(f'Gecersiz id_time: kurum {kurum}')
        if not (np.isfinite(values).all() and (values >= 0).all()):
            raise RuntimeError(f'Gecersiz akiş degeri: kurum {kurum}')
        ids = ids.astype(np.int64)
        # Eksik saatlerde NaN bulunur; hicbir sifir doldurma yok.
        series = np.full(N, np.nan, dtype=np.float64)
        # Bagimsiz test donemindeki olcum DEGERLERI bu deney icin yuklenmez.
        dev = ids < int((~test_mask).sum())
        series[ids[dev]] = values[dev]
        present = np.isfinite(series)
        train_reference = int(train_mask.sum())
        train_obs = int((present & train_mask).sum())
        # Ortak kayip sayisi 25. asama raporundan okunur, sabit sayi varsayilmaz.
        train_nonshared_hours = train_reference - train_shared_loss
        train_cov = 100.0 * train_obs / train_nonshared_hours

        eligible = present.copy()
        lag_arrays = []
        for lag in LAGS:
            lag_arr = np.full(N, np.nan, dtype=np.float64)
            lag_arr[lag:] = series[:-lag]
            lag_arrays.append(lag_arr)
            eligible &= np.isfinite(lag_arr)
        tr_idx = np.flatnonzero(eligible & train_mask)
        va_idx = np.flatnonzero(eligible & val_mask)
        if np.any(test_mask[tr_idx]) or np.any(test_mask[va_idx]):
            raise RuntimeError('Veri sizintisi: test hedefi gelistirmeye karisti')
        selected_by_train_only = bool(train_cov >= TRAIN_COVERAGE_THRESHOLD and len(tr_idx) >= MIN_TRAIN_PAIRS)
        sufficient_val = len(va_idx) >= MIN_VAL_PAIRS
        checks.append({
            'kurum_id': kurum,
            'egitim_kapsam_yuzde': round(train_cov, 5),
            'egitim_ortak_ornek': len(tr_idx),
            'dogrulama_ortak_ornek': len(va_idx),
            'yalniz_egitimle_on_deney_adayi': selected_by_train_only,
            'dogrulama_raporlanabilir': sufficient_val,
            'bagimsiz_test_hedefi_kullanildi': False,
        })
        if selected_by_train_only and sufficient_val != (kurum in EXPECTED_IDS):
            raise RuntimeError(f'26. asama kurum uygunlugu tutarsiz: kurum={kurum}')
        if not selected_by_train_only or not sufficient_val:
            processed += 1
            if processed % 50 == 0:
                print('Islenen kurum:', processed)
            continue

        X_tr = np.stack([np.log1p(a[tr_idx]) for a in lag_arrays], axis=1)
        X_va = np.stack([np.log1p(a[va_idx]) for a in lag_arrays], axis=1)
        y_tr_log = np.log1p(series[tr_idx])
        y_va = series[va_idx]
        if not (np.isfinite(X_tr).all() and np.isfinite(X_va).all() and np.isfinite(y_tr_log).all()):
            raise RuntimeError(f'Gecersiz model girdisi: kurum {kurum}')
        t0 = time.perf_counter()
        ridge = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True, solver='svd')
        ridge.fit(X_tr, y_tr_log)
        fit_seconds = time.perf_counter() - t0
        log_pred = ridge.predict(X_va)
        # Asiri ekstrapolasyon ve sayisal tasma guvencesi; sinir yalniz egitimden hesaplanir.
        max_train_log = float(np.max(y_tr_log))
        log_pred = np.clip(log_pred, 0.0, max_train_log + np.log(10.0))
        pred_ridge = np.expm1(log_pred)
        predictions = {
            'naive_son_saat': lag_arrays[0][va_idx],
            'naive_haftalik_168': lag_arrays[2][va_idx],
            'ridge_log_lags': pred_ridge,
        }
        for model_name, yp in predictions.items():
            m = metrics(y_va, yp)
            rows.append({
                'kurum_id': kurum,
                'model': model_name,
                'egitim_ortak_ornek': len(tr_idx),
                'dogrulama_ortak_ornek': len(va_idx),
                'egitim_kapsam_yuzde': round(train_cov, 5),
                'egitim_suresi_saniye': fit_seconds if model_name == 'ridge_log_lags' else 0.0,
                **m,
            })
        # 26. asamadaki tam dogrulama SMAPE'lerini tekrar elde ettigimizi kontrol et.
        for nm in ('naive_son_saat', 'ridge_log_lags'):
            actual = metrics(y_va, predictions[nm])['smape_yuzde']
            expected_smape = float(old_wide.at[kurum, nm])
            if not np.isclose(actual, expected_smape, rtol=TOL, atol=TOL):
                raise RuntimeError(f'26. asama tekrar uyumsuz: kurum={kurum} model={nm} '
                                   f'beklenen={expected_smape:.10f} bulunan={actual:.10f}')
        # Haftalar UTC ile 2025-07-01 00:00'den itibaren sabit 168 saatlik bloklardir.
        # Son hafta kismi olabilir; ayrica isaretlenir.
        val_origin_idx = int(np.flatnonzero(val_mask)[0])
        week_num = (va_idx - val_origin_idx) // 168
        for w in np.unique(week_num):
            take = (week_num == w)
            n_obs = int(take.sum())
            week_start = val_origin_idx + int(w) * 168
            week_end_excl = min(week_start + 168, int(np.flatnonzero(val_mask)[-1]) + 1)
            m_r = metrics(y_va[take], pred_ridge[take])
            m_n = metrics(y_va[take], predictions['naive_son_saat'][take])
            weekly_rows.append({
                'kurum_id': kurum,
                'hafta_no': int(w) + 1,
                'hafta_baslangic_utc': when[week_start].isoformat(),
                'hafta_bitis_utc': when[week_end_excl - 1].isoformat(),
                'hafta_takvim_saat': week_end_excl - week_start,
                'ortak_uygun_ornek': n_obs,
                'hafta_yeterli_ornek': n_obs >= WEEK_MIN_OBS,
                'ridge_smape_yuzde': m_r['smape_yuzde'],
                'son_saat_smape_yuzde': m_n['smape_yuzde'],
                'ridge_eksi_son_saat_smape_puan': m_r['smape_yuzde'] - m_n['smape_yuzde'],
                'ridge_mae': m_r['mae'], 'son_saat_mae': m_n['mae'],
                'ridge_eksi_son_saat_mae': m_r['mae'] - m_n['mae'],
                'ridge_wape_yuzde': m_r['wape_yuzde'],
                'son_saat_wape_yuzde': m_n['wape_yuzde'],
                'ridge_eksi_son_saat_wape_puan': m_r['wape_yuzde'] - m_n['wape_yuzde'],
            })
        processed += 1
        if processed % 50 == 0:
            print('Islenen kurum:', processed)
        if processed == EXPECTED_KURUM:
            # Arsivde tum kurumlar oldugu goruldu; sonraki cozumunurlukleri okuma.
            break

if processed != EXPECTED_KURUM:
    raise RuntimeError(f'285 yerine {processed} kurum CSV incelendi')

cov_df = pd.DataFrame(checks).sort_values('kurum_id').reset_index(drop=True)
weekly = pd.DataFrame(weekly_rows).sort_values(['hafta_no', 'kurum_id']).reset_index(drop=True)
if weekly.empty:
    raise RuntimeError('Haftalik degerlendirme uretilemedi')
if set(weekly['kurum_id']) != EXPECTED_IDS:
    raise RuntimeError('26. asamadaki kurum kumesi korunamadi')
if weekly.duplicated(['kurum_id', 'hafta_no']).any():
    raise RuntimeError('Hafta kurum kaydi tekrari')

# Salt okunur 26 sonucu, kurum/hafta gozlem sayisini tam eslestirmeli.
from_26 = old_metrics.loc[old_metrics.model == 'ridge_log_lags',
                          ['kurum_id', 'dogrulama_ortak_ornek']].set_index('kurum_id')
from_week = weekly.groupby('kurum_id')['ortak_uygun_ornek'].sum()
if not np.array_equal(from_week.loc[from_26.index].to_numpy(),
                      from_26['dogrulama_ortak_ornek'].to_numpy()):
    raise RuntimeError('26 ile haftalik dogrulama ornek sayisi ayni degil')

valid = weekly[weekly['hafta_yeterli_ornek']].copy()
valid['ridge_iyi'] = valid['ridge_eksi_son_saat_smape_puan'] < 0
valid['naive_iyi'] = valid['ridge_eksi_son_saat_smape_puan'] > 0
weekly_summary = valid.groupby('hafta_no', as_index=False).agg(
    hafta_baslangic_utc=('hafta_baslangic_utc', 'first'),
    hafta_bitis_utc=('hafta_bitis_utc', 'first'),
    takvim_saat=('hafta_takvim_saat', 'first'),
    degerlendirilen_kurum=('kurum_id', 'nunique'),
    uygun_ornek_toplami=('ortak_uygun_ornek', 'sum'),
    ridge_iyi_kurum=('ridge_iyi', 'sum'),
    naive_iyi_kurum=('naive_iyi', 'sum'),
    medyan_eslesik_smape_farki=('ridge_eksi_son_saat_smape_puan', 'median'),
    medyan_ridge_smape=('ridge_smape_yuzde', 'median'),
    medyan_naive_smape=('son_saat_smape_yuzde', 'median'),
)
weekly_summary['ridge_iyi_yuzde'] = 100 * weekly_summary['ridge_iyi_kurum'] / weekly_summary['degerlendirilen_kurum']

by_inst = valid.groupby('kurum_id', as_index=False).agg(
    yeterli_hafta=('hafta_no', 'nunique'),
    ridge_iyi_hafta=('ridge_iyi', 'sum'),
    naive_iyi_hafta=('naive_iyi', 'sum'),
    eslesik_haftalik_fark_medyan=('ridge_eksi_son_saat_smape_puan', 'median'),
    eslesik_haftalik_fark_min=('ridge_eksi_son_saat_smape_puan', 'min'),
    eslesik_haftalik_fark_max=('ridge_eksi_son_saat_smape_puan', 'max'),
)
by_inst['ridge_iyi_hafta_orani_yuzde'] = 100 * by_inst['ridge_iyi_hafta'] / by_inst['yeterli_hafta']
# Degisim tetikleme veya drift testi DEGIL: sadece dogrulama dönemi zaman kararliligi.
paths = {
    '28_Kurum_Hafta_Ridge_Son_Saat_Metrikler.tsv': weekly,
    '28_Haftalik_Model_Ustunlugu_Ozet.tsv': weekly_summary,
    '28_Kurum_Bazli_Haftalik_Kararlilik.tsv': by_inst,
}
for filename, df in paths.items():
    path = OUT / filename
    df.to_csv(path, sep='\t', encoding='utf-8-sig', index=False)
    print('Kaydedildi:', path, '| satir:', len(df))
meta = {
    'asama': 28, 'kaynak_model': '26_Ilk_Tahmin_Baseline_Egitim_Dogrulama.py',
    'model_konfigurasyonu': 'Ridge(alpha=1, solver=svd) on log1p(1,24,168); 26 ile ayni clip ve expm1',
    'eslesik_ornek': int(weekly['ortak_uygun_ornek'].sum()),
    'kurum': int(weekly['kurum_id'].nunique()),
    'hafta_sayisi': int(weekly['hafta_no'].nunique()),
    'hafta_baslangic_kurali': '2025-07-01 00:00 UTC + ardışık 168 saat',
    'en_az_haftalik_ornek': WEEK_MIN_OBS,
    'bagimsiz_test_kullanildi': False,
    '26_kurum_metrikleri_tekrar_dogrulandi': True,
    'test_veri_degerleri_analize_alindi': False,
    'ham_veri_degistirildi': False,
    'sinirlamalar': [
        'Bir dogrulama doneminde tek model egitimi; rolling update veya drift testi yok.',
        'Haftalik SMAPE, kurum bazli tum donem SMAPE farkinin haftalara ayrilmasidir; haftalar istatistiksel bagimsiz degildir.',
        'Son kismi hafta 168 saatten kisadir ve ozel olarak raporlanir.',
        '26 asamasindaki ayni 274 kurum; gelistirme doneminde secilmis kurumlar.',
        'Kurum bazli haftalik model ustunlugu degisimi tek basina concept drift kaniti degildir.'
    ],
}
rep = OUT / '28_Haftalik_Kararlilik_Protokol_ve_Sonuclar.json'
rep.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
print('\n=== 26. ASAMA ILE UYUM ===')
print('Kurum:', meta['kurum'], '| Ortak dogrulama ornegi:', meta['eslesik_ornek'])
print('26 smape kurum bazinda tekrar dogrulandi:', meta['26_kurum_metrikleri_tekrar_dogrulandi'])
print('\n=== HAFTALIK SONUCLAR / KURUM MEDYANI VE KAZANAN SAYISI ===')
print(weekly_summary[['hafta_no', 'takvim_saat', 'degerlendirilen_kurum',
                      'ridge_iyi_kurum', 'naive_iyi_kurum', 'ridge_iyi_yuzde',
                      'medyan_eslesik_smape_farki']].to_string(index=False, float_format=lambda x: f'{x:.4f}'))
print('\n=== KURUM DÜZEYINDE HAFTALIK RIDGE USTUNLUGU ===')
print(by_inst['ridge_iyi_hafta_orani_yuzde'].describe(percentiles=[.1,.25,.5,.75,.9]).to_string())
print('Haftalarinin hepsinde Ridge iyi kurum:', int((by_inst.ridge_iyi_hafta == by_inst.yeterli_hafta).sum()))
print('Haftalarinin en az yarisinda Ridge iyi kurum:', int((by_inst.ridge_iyi_hafta * 2 >= by_inst.yeterli_hafta).sum()))
print('Haftalarinin hicbirinde Ridge iyi olmayan kurum:', int((by_inst.ridge_iyi_hafta == 0).sum()))
print('\n=== SINIRLAR ===')
print('Test hedefi kullanildi: False | Yeni hyperparametre aramasi: False')
print('Bu inceleme haftalik dogrulama kararliligidir, concept drift kaniti DEGILDIR.')
print('28 TAMAMLANDI')
