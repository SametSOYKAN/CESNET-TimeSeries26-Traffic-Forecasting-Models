# -*- coding: utf-8 -*-
"""26 - CESNET-TimeSeries26: ilk basit tahmin modelleri (SADECE train/validation).

Ham arşiv salt okunur. Bağımsız test hedefleri okunup değerlendirilmez.
Kurumlar yalnızca eğitim dönemi kapsamasına göre ön deney grubuna alınır.
Hedef n_flows[t], tahmin anı t-1 gözleminden hemen sonradır.
Ortak değerlendirme maskesi: t,t-1,t-24,t-168 mevcut.
Baselines: naive(t-1), weekly-naive(t-168), Ridge log1p(lags), fixed alpha=1.
Doğrulama sonuçlarına göre model seçimi bu betiğin amacı değildir.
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

print('=' * 79)
print('26 - CESNET / ILK TAHMIN BASELINE / SADECE EGITIM VE DOGRULAMA')
print('Modeller: Son saat naive, haftalik naive, Ridge log1p (alpha=1).')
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
        series[ids] = values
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
        processed += 1
        if processed % 50 == 0:
            print('Islenen kurum:', processed)
        if processed == EXPECTED_KURUM:
            # Arsivde tum kurumlar oldugu goruldu; sonraki cozumunurlukleri okuma.
            break

if processed != EXPECTED_KURUM:
    raise RuntimeError(f'285 yerine {processed} kurum CSV incelendi')

cov_df = pd.DataFrame(checks).sort_values('kurum_id').reset_index(drop=True)
model_df = pd.DataFrame(rows).sort_values(['kurum_id', 'model']).reset_index(drop=True)
if model_df.empty:
    raise RuntimeError('Egitim dogrulama ortak ornegi bulunan kurum kalmadi')
assert model_df.groupby('kurum_id')['model'].nunique().eq(3).all()
assert model_df.groupby('kurum_id')['dogrulama_ortak_ornek'].nunique().eq(1).all()

summary = model_df.groupby('model', as_index=False).agg(
    kurum_sayisi=('kurum_id', 'nunique'),
    dogrulama_ornek_toplami=('dogrulama_ortak_ornek', 'sum'),
    kurum_medyan_smape_yuzde=('smape_yuzde', 'median'),
    kurum_medyan_mae=('mae', 'median'),
    kurum_medyan_wape_yuzde=('wape_yuzde', 'median'),
    egitim_suresi_toplam_saniye=('egitim_suresi_saniye', 'sum'),
).sort_values('kurum_medyan_smape_yuzde')

wide = model_df.pivot(index='kurum_id', columns='model', values='smape_yuzde')
paired = pd.DataFrame({
    'kurum_id': wide.index,
    'ridge_eksi_haftalik_smape_puan': wide['ridge_log_lags'] - wide['naive_haftalik_168'],
    'ridge_eksi_son_saat_smape_puan': wide['ridge_log_lags'] - wide['naive_son_saat'],
    'haftalik_eksi_son_saat_smape_puan': wide['naive_haftalik_168'] - wide['naive_son_saat'],
}).reset_index(drop=True)

files = {
    '26_Ilk_Modeller_Dogrulama_Kurum_Metrikleri.tsv': model_df,
    '26_Ilk_Modeller_Genel_Ozet.tsv': summary,
    '26_Egitim_Kapsami_ve_On_Deney_Grubu.tsv': cov_df,
    '26_Model_Ciftleri_Eslesik_Farklar.tsv': paired,
}
for filename, frame in files.items():
    path = OUT / filename
    frame.to_csv(path, sep='\t', encoding='utf-8-sig', index=False)
    print('Kaydedildi:', path, '| satir:', len(frame))

meta = {
    'asama': 26,
    'olusturulma_utc': datetime.now(timezone.utc).isoformat(),
    'hedef': 'n_flows[t]',
    'tahmin_ufku_saat': 1,
    'lag_saatleri': LAGS,
    'egitim_baslangic_utc': START.isoformat(),
    'egitim_bitis_haric_utc': TRAIN_END.isoformat(),
    'dogrulama_baslangic_utc': TRAIN_END.isoformat(),
    'dogrulama_bitis_haric_utc': TEST_START.isoformat(),
    'test_baslangic_utc': TEST_START.isoformat(),
    'bagimsiz_test_kullanildi': False,
    'model_hyperparametreleri': {'ridge_alpha': RIDGE_ALPHA},
    'kurum_on_secim': {'yalniz_egitim_ortak_haric_kapsam_yuzde_en_az': TRAIN_COVERAGE_THRESHOLD,
                      'egitim_ortak_ornek_en_az': MIN_TRAIN_PAIRS},
    'dogrulama_metrigi_icin_en_az_ornek': MIN_VAL_PAIRS,
    'egitimde_islenen_kurum': processed,
    'on_deney_grubundaki_kurum': int(cov_df['yalniz_egitimle_on_deney_adayi'].sum()),
    'dogrulama_metrigi_raporlanan_kurum': model_df['kurum_id'].nunique(),
    'uc_modelde_ayni_dogrulama_saatleri': True,
    'eksik_saat_sifirla_dolduruldu': False,
    'ham_veri_degistirildi': False,
    'islem_suresi_saniye': time.perf_counter() - start_time,
    'uyari': ('Bu ilk sabit-alpha gelistirme deneyi; dogrulama kullanildi, test dokunulmadi. '
              'Model kalite karari icin farkli dogrulama pencereleri ve ek baz modeller gerekebilir. '
              'Mevcut saatler, bagimsiz kurumlar anlamina gelmez.'),
}
report_path = OUT / '26_Ilk_Modeller_Deney_Raporu.json'
report_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')

print('\n=== EGITIM TABANLI ADAY VE DOGRULAMA UYGUNLUGU ===')
print('Taranan kurum:', processed)
print('Yalniz egitimle on deney adayi:', meta['on_deney_grubundaki_kurum'])
print('Dogrulamada en az 100 ortak ornegi olan:', meta['dogrulama_metrigi_raporlanan_kurum'])
print('\n=== ILK DOGRULAMA KARSILASTIRMASI (KURUM MEDYANLARI) ===')
print(summary.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
print('\n=== ESLESIK KURUM FARKLARI: RIDGE - HAFTALIK NAIVE ===')
print(paired['ridge_eksi_haftalik_smape_puan'].describe(percentiles=[.1,.25,.5,.75,.9]).to_string())
print('\n=== DENEY SINIRLARI ===')
print('Bagimsiz test kullanildi:', meta['bagimsiz_test_kullanildi'])
print('Eksik saatler sifirla dolduruldu:', meta['eksik_saat_sifirla_dolduruldu'])
print('Tum modeller ayni kurum-saatlerde degerlendirildi:', meta['uc_modelde_ayni_dogrulama_saatleri'])
print('TAMAMLANDI. Ham veri degistirilmedi; test hedefleriyle model secilmedi.')
