# POST-HOC KOD DUZELTMESI / AŞAMA 30 (2026-11-10)
# Orijinal deneyin ciktisi DEGIL; yalnizca ayri, istege bagli gelistirme replikasyonu.
# Kilitli 38 protokolu ve 39_Test_* dosyalarina dokunmaz.
# Guzergah: yalnizca kaynak kodu inceledikten sonra elle etkinlestirin.
# -*- coding: utf-8 -*-
"""30 - CESNET-TimeSeries26: model yasi ve periyodik yeniden egitim.

Arastirma sorulari:
 A) 12 aylik gelistirme doneminde (2024-10-09 -- 2025-10-08 UTC)
    2024-10-09'da egitilmis SABIT Ridge modelinin hatasi nasil degisiyor?
 B) Her yeni ayin basinda SADECE GECMIS verilerle expanding-window
    yeniden egitim, AYNI kurum/saatlerde sabit Ridge'e gore fayda sagliyor mu?

Kritik kurallar:
 * Bagimsiz testin hedefleri gelistirme serisine/fit'e aktarilmaz;
   ham kurum CSV okunurken test donemine ait satirlar gecici RAM'e girebilir.
 * Kurum secimi SADECE 2024-10-09 ONCESI kapsam ve ornek sayisiyla.
 * Ridge: onceki deneyler gibi log1p(n_flows), lags=(1,24,168),
   alpha=1, fit_intercept=True, solver='svd', train-only clip.
 * Eksik gozlem asla sifira donusturulmez; tum modeller ayni saatlerde.
 * Tetikleyici arama ve hiperparametre optimizasyonu YOK.
 * Farkli aylarin seviye/mevsimselligi hata degisimini etkileyebilir.
   Model yasi-nedensellik ve concept drift kaniti olarak yorumlanamaz.
 * Aylik yeniden egitim yeni veri miktarini da arttirir; bu etki model
   yasi etkisinden ayrilmaz. Rapor bu siniri belirtir.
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

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
BASE_OUT = ROOT / '03_Deneyler'
OUT = BASE_OUT / '43_Duzeltici_Calistirmalar' / 'Deney30'
# Orijinal 30_* raporlari degistirilemez.
RUN_DEVELOPMENT_REPLAY = False
if not RUN_DEVELOPMENT_REPLAY:
    raise SystemExit('43-D30: Kod duzeltmesi hazir; varsayilan olarak CALISTIRILMAZ. '
                     'Gelistirme kopyasini ozellikle calistirmak icin RUN_DEVELOPMENT_REPLAY=True yapin.')
OUT.mkdir(parents=True, exist_ok=False)
REPORT25 = ROOT / '01_Veri_Analizi' / '25_Deney_Protokolu_ve_Sizinti_Denetimi.json'

DATA_FIRST = pd.Timestamp('2023-10-09T00:00:00Z')
INITIAL_CUTOFF = pd.Timestamp('2024-10-09T00:00:00Z')
TEST_START = pd.Timestamp('2025-10-09T00:00:00Z')
DATA_END = pd.Timestamp('2026-06-30T21:00:00Z')
N = 23902
EXPECTED_INSTITUTIONS = 285
LAGS = (1, 24, 168)
ALPHA = 1.0
MIN_INITIAL_COVERAGE = 90.0  # Baslangic egitim donemine gore, ortak kayip dahil konservatif payda
MIN_TRAIN_ROWS = 500
MIN_MONTH_EVAL = 100

if not ARCHIVE.is_file():
    raise FileNotFoundError(f'Gerekli ham arsiv yok: {ARCHIVE}')
if not REPORT25.is_file():
    raise FileNotFoundError(f'25 asama protokol dosyasi yok: {REPORT25}')
proto = json.loads(REPORT25.read_text(encoding='utf-8'))
if int(proto['kurum']) != EXPECTED_INSTITUTIONS or int(proto['referans_utc_saat']) != N:
    raise RuntimeError('25 protokol ile veri seti genel sayilari uyusmuyor')

# Zaman eksenini dogrula; arşivi ag_1_hour icin yeniden streaming ac.
with tarfile.open(ARCHIVE, mode='r|gz') as archive:
    axis = None
    for member in archive:
        if member.name.replace('\\', '/') == 'institutions/times/times_1_hour.csv':
            with archive.extractfile(member) as stream:
                axis = pd.read_csv(io.BytesIO(stream.read()))
            break
if axis is None or len(axis) != N:
    raise RuntimeError('Zaman ekseni bulunamadi veya uzunluk uyusmuyor')
when = pd.DatetimeIndex(pd.to_datetime(axis['time'], utc=True, errors='raise'))
if not when.equals(pd.date_range(DATA_FIRST, periods=N, freq='h')) or when[-1] != DATA_END:
    raise RuntimeError('Saatlik UTC zaman ekseni uyusmuyor')
if not np.array_equal(axis['id_time'].to_numpy(), np.arange(N)):
    raise RuntimeError('id_time referans ekseni gecersiz')
idx_initial = int(np.searchsorted(when.asi8, INITIAL_CUTOFF.value))
idx_test = int(np.searchsorted(when.asi8, TEST_START.value))
if idx_initial != 8784 or idx_test != 17544:
    raise RuntimeError(f'Baslangic ve test kesimleri beklenmedik: {idx_initial}, {idx_test}')

boundaries = [INITIAL_CUTOFF + pd.DateOffset(months=i) for i in range(13)]
if boundaries[-1] != TEST_START:
    raise RuntimeError('12 aylik pencereler test baslangiciyla bitmiyor')
month_idx = [int(np.searchsorted(when.asi8, t.value)) for t in boundaries]
if month_idx[0] != idx_initial or month_idx[-1] != idx_test:
    raise RuntimeError('Aylik sinir indeksleri uyusmuyor')


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if len(y) == 0 or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise RuntimeError('Bos veya gecersiz metrik girdisi')
    diff = np.abs(y - p)
    d = np.abs(y) + np.abs(p)
    smape = np.divide(200.0 * diff, d, out=np.zeros_like(diff), where=d > 0)
    denom = np.abs(y).sum()
    return {
        'smape_yuzde': float(smape.mean()),
        'mae': float(diff.mean()),
        'wape_yuzde': float(100.0 * diff.sum() / denom) if denom > 0 else np.nan,
        'rmse': float(np.sqrt(np.mean((y-p) ** 2))),
    }


def train_model(X: np.ndarray, y_log: np.ndarray, valid_ids: np.ndarray,
                cutoff: int, institution: int):
    train_ids = valid_ids[valid_ids < cutoff]
    if len(train_ids) < MIN_TRAIN_ROWS:
        raise RuntimeError(f'Kurum {institution}: yetersiz egitim ornegi, cutoff {cutoff}')
    tic = time.perf_counter()
    model = Ridge(alpha=ALPHA, fit_intercept=True, solver='svd')
    model.fit(X[train_ids], y_log[train_ids])
    fit_secs = time.perf_counter() - tic
    # 26. asamadaki ayni train-only tahmin siniri
    ceiling = float(y_log[train_ids].max() + np.log(10.0))
    return model, ceiling, fit_secs, len(train_ids), int(train_ids.max())


def model_predict(state, X: np.ndarray, eval_ids: np.ndarray) -> np.ndarray:
    model, ceiling = state[0], state[1]
    lp = model.predict(X[eval_ids])
    return np.expm1(np.clip(lp, 0.0, ceiling))

print('=' * 78)
print('30 - CESNET / MODEL YASI VE AYLIK YENIDEN EGITIM KARSILASTIRMASI')
print('Ilk egitim: 2023-10-09 -- 2024-10-08 UTC (366 gun).')
print('Gelistirme ici ileri degerlendirme: 2024-10-09 -- 2025-10-08 UTC (12 ay).')
print('Sabit Ridge / Aylik yeniden egitilen Ridge / Son saat Naive.')
print('Ana bagimsiz test verisi 2025-10-09+ KESINLIKLE kullanilmaz.')
print('Kurum secimi ilk egitim yilina gore; gelecekteki kapsama gore SECIM YOK.')
print('=' * 78)

monthly_rows = []
cohort_rows = []
whole_rows = []
seen = set()
processed = 0
fit_time_total = {'ridge_sabit_eski': 0.0, 'ridge_aylik_expanding': 0.0}
all_months = 12
started = time.perf_counter()
skipped_month_windows = 0
empty_month_windows = 0
calendar_refit_events = 0

with tarfile.open(ARCHIVE, mode='r|gz') as archive:
    for member in archive:
        path = member.name.replace('\\', '/')
        if not (member.isfile() and path.startswith('institutions/agg_1_hour/') and path.endswith('.csv')):
            continue
        stem = Path(path).stem
        if not stem.isdigit():
            raise RuntimeError(f'Beklenmeyen kurumsal CSV adi: {path}')
        institution = int(stem)
        if institution in seen:
            raise RuntimeError(f'Tekrarli kurum ID: {institution}')
        seen.add(institution)
        processed += 1
        with archive.extractfile(member) as stream:
            data = pd.read_csv(io.BytesIO(stream.read()), usecols=['id_time', 'n_flows'])
        ids = pd.to_numeric(data['id_time'], errors='raise').to_numpy(dtype=np.int64)
        ys = pd.to_numeric(data['n_flows'], errors='raise').to_numpy(dtype=np.float64)
        if len(np.unique(ids)) != len(ids) or not ((ids >= 0) & (ids < N)).all():
            raise RuntimeError(f'Gecersiz id_time: {institution}')
        if not np.isfinite(ys).all() or (ys < 0).any():
            raise RuntimeError(f'Gecersiz n_flows: {institution}')
        # Test donemi hedefleri filtrelenir; gelistirme serisine eklenmez.
        keep = ids < idx_test
        series = np.full(idx_test, np.nan, dtype=np.float64)
        series[ids[keep]] = ys[keep]
        first_year_obs = int(np.isfinite(series[:idx_initial]).sum())
        coverage = 100.0 * first_year_obs / idx_initial
        lagged = []
        good = np.isfinite(series)
        for lag in LAGS:
            v = np.full(idx_test, np.nan)
            v[lag:] = series[:-lag]
            lagged.append(v)
            good &= np.isfinite(v)
        valid_ids = np.flatnonzero(good)
        first_fit_ids = valid_ids[valid_ids < idx_initial]
        candidate = bool(coverage >= MIN_INITIAL_COVERAGE and len(first_fit_ids) >= MIN_TRAIN_ROWS)
        cohort_rows.append({
            'kurum_id': institution,
            'ilk_egitim_kapsam_yuzde': coverage,
            'ilk_egitim_gozlenen_saat': first_year_obs,
            'ilk_egitim_ortak_lag_ornek': len(first_fit_ids),
            'ilk_egitim_bilgisiyle_aday': candidate,
            'erken_donemde_kurum_secildi': candidate,
        })
        if not candidate:
            if processed % 50 == 0:
                print('Islenen kurum:', processed)
            continue
        # Yalnizca gecmisten uretilen gecikmeler. Su anki saat hedefi y(t).
        X = np.full((idx_test, len(LAGS)), np.nan, dtype=np.float64)
        X[valid_ids] = np.stack([np.log1p(v[valid_ids]) for v in lagged], axis=1)
        y_log = np.full(idx_test, np.nan)
        y_log[valid_ids] = np.log1p(series[valid_ids])
        fixed = train_model(X, y_log, valid_ids, idx_initial, institution)
        fit_time_total['ridge_sabit_eski'] += fixed[2]
        fit_time_total['ridge_aylik_expanding'] += fixed[2]  # Her iki strateji de ayni ilk egitimi gerektirir.
        predictions = {'ridge_sabit_eski': [], 'ridge_aylik_expanding': [],
                       'naive_son_saat': []}
        actual_parts = []
        complete_periods = 0
        for mi in range(all_months):
            begin, end = month_idx[mi], month_idx[mi + 1]
            ix = valid_ids[(valid_ids >= begin) & (valid_ids < end)]
            # ZAMAN CIZELGESI: AYLIK FIT, degerlendirme kabul esiginden
            # BAGIMSIZDIR. Bu pencereye ait hedeflerle model egitilemez.
            # Ay 1'de ilk fit sabit ve aylik stratejiler icin ortaktir.
            if mi == 0:
                updated = fixed
                update_secs = 0.0
                update_count = 0
                if not np.allclose(model_predict(fixed, X, ix),
                                   model_predict(updated, X, ix), rtol=0, atol=0):
                    raise RuntimeError('Ilk ay sabit ve guncel model farkli')
            else:
                updated = train_model(X, y_log, valid_ids, begin, institution)
                if updated[4] >= begin:
                    raise RuntimeError('Gelecekteki egitim ornegi kullanildi')
                fit_time_total['ridge_aylik_expanding'] += updated[2]
                update_secs = updated[2]
                update_count = 1
                calendar_refit_events += 1
            # ESIK SADECE DEGERLENDIRME ICIN: model her ay zaten yenilendi.
            if len(ix) < MIN_MONTH_EVAL:
                skipped_month_windows += 1
                if len(ix) == 0:
                    empty_month_windows += 1
                continue
            complete_periods += 1
            true = series[ix]
            pred = {
                'ridge_sabit_eski': model_predict(fixed, X, ix),
                'ridge_aylik_expanding': model_predict(updated, X, ix),
                'naive_son_saat': lagged[0][ix],
            }
            for name, val in pred.items():
                stat = scores(true, val)
                monthly_rows.append({
                    'kurum_id': institution,
                    'ay_sira': mi + 1,
                    'model_yasi_ay': mi,
                    'baslangic_utc': str(boundaries[mi]),
                    'bitis_haric_utc': str(boundaries[mi + 1]),
                    'takvim_saat': end - begin,
                    'ortak_ornek': len(ix),
                    'strateji': name,
                    'ilk_egitim_kapsam_yuzde': coverage,
                    'bu_ay_yeniden_egitim': update_count if name == 'ridge_aylik_expanding' else 0,
                    'bu_ay_fit_saniye': update_secs if name == 'ridge_aylik_expanding' else 0.0,
                    **stat,
                })
                predictions[name].append(val)
            actual_parts.append(true)
        # Kurum toplami: tum stratejiler ayni ay/saat alt-kumesi uzerinde.
        if complete_periods:
            whole_true = np.concatenate(actual_parts)
            for name in predictions:
                pp = np.concatenate(predictions[name])
                whole_rows.append({'kurum_id': institution,
                                   'strateji': name,
                                   'degerlendirilen_ay': complete_periods,
                                   'ortak_ornek': len(whole_true),
                                   **scores(whole_true, pp)})
        if processed % 50 == 0:
            print('Islenen kurum:', processed)

if len(seen) != EXPECTED_INSTITUTIONS:
    raise RuntimeError(f'Beklenen {EXPECTED_INSTITUTIONS} kurum, bulunan {len(seen)}')
cohort = pd.DataFrame(cohort_rows).sort_values('kurum_id')
by_month = pd.DataFrame(monthly_rows)
whole = pd.DataFrame(whole_rows)
if by_month.empty or whole.empty:
    raise RuntimeError('Deney icin uygun kurum veya ay kalmadi')
expected_calendar_refits = 11 * int(cohort['ilk_egitim_bilgisiyle_aday'].sum())
if calendar_refit_events != expected_calendar_refits:
    raise RuntimeError(f'Takvimsel refit sayisi beklenenden farkli: {calendar_refit_events} / {expected_calendar_refits}')
if not (by_month.groupby(['kurum_id','ay_sira'])['strateji'].nunique() == 3).all():
    raise RuntimeError('Her kurum-ayda 3 strateji ortak degil')
if not (by_month.groupby(['kurum_id','ay_sira'])['ortak_ornek'].nunique() == 1).all():
    raise RuntimeError('Ayni kurum-ay icin farkli ornek miktari')

# Aylik toplu istatistikler; her kuruma esit agirlik veren kurum-medyanlari.
monthly_overview = by_month.groupby(['ay_sira', 'model_yasi_ay', 'strateji'], as_index=False).agg(
    kurum=('kurum_id', 'nunique'),
    ortak_ornek_toplam=('ortak_ornek','sum'),
    kurum_medyan_smape=('smape_yuzde','median'),
    kurum_medyan_mae=('mae','median'),
    kurum_medyan_wape=('wape_yuzde','median'),
    yeniden_egitim=('bu_ay_yeniden_egitim','sum'),
    model_fit_saniye=('bu_ay_fit_saniye','sum'),
)
monthly_wide = by_month.pivot(index=['kurum_id','ay_sira'], columns='strateji', values='smape_yuzde')
paired = monthly_wide.reset_index()
paired['guncel_eksi_sabit_smape_puan'] = paired['ridge_aylik_expanding'] - paired['ridge_sabit_eski']
paired['sabit_eksi_naive_smape_puan'] = paired['ridge_sabit_eski'] - paired['naive_son_saat']
paired['guncel_eksi_naive_smape_puan'] = paired['ridge_aylik_expanding'] - paired['naive_son_saat']
paired_by_month = paired.groupby('ay_sira', as_index=False).agg(
    kurum=('kurum_id','nunique'),
    guncel_kazanilan_kurum=('guncel_eksi_sabit_smape_puan', lambda v: int((v < -1e-9).sum())),
    sabit_kazanilan_kurum=('guncel_eksi_sabit_smape_puan', lambda v: int((v > 1e-9).sum())),
    medyan_guncel_eksi_sabit_smape=('guncel_eksi_sabit_smape_puan','median'),
    medyan_sabit_eksi_naive_smape=('sabit_eksi_naive_smape_puan','median'),
)
whole_overview = whole.groupby('strateji', as_index=False).agg(
    kurum=('kurum_id','nunique'),
    ortak_ornek_toplam=('ortak_ornek','sum'),
    kurum_medyan_smape=('smape_yuzde','median'),
    kurum_medyan_mae=('mae','median'),
    kurum_medyan_wape=('wape_yuzde','median'),
)

# Duzeltici replikasyon: orijinal 30 sonucuyla AYNI kabul edilmis
# kurum-ay ve hata metrikleri olusmali. Zaman/maliyet haric kiyaslanir.
original_month = pd.read_csv(BASE_OUT / '30_Kurum_Ay_Model_Yasi_Metrikleri.tsv', sep='\t')
keys = ['kurum_id', 'ay_sira', 'strateji']
replay_cols = ['ortak_ornek', 'smape_yuzde', 'mae', 'wape_yuzde', 'rmse']
joined = by_month[keys + replay_cols].merge(
    original_month[keys + replay_cols], on=keys, how='outer',
    validate='one_to_one', indicator=True, suffixes=('_new', '_old'))
if len(joined) != len(by_month) or not joined['_merge'].eq('both').all():
    raise RuntimeError('Duzeltici 30: orijinal kurum-ay/strateji maskesi degisti')
for metric in replay_cols:
    a, b = joined[f'{metric}_new'].to_numpy(), joined[f'{metric}_old'].to_numpy()
    if not np.allclose(a, b, rtol=1e-10, atol=1e-4, equal_nan=True):
        raise RuntimeError(f'Duzeltici 30: orijinal sonucundan sapma - {metric}')
print('Duzeltici 30: orijinal kurum-ay ve performans metrikleri EŞLEŞTİ.')

outputs = {
    '30_Ilk_Yil_Egitim_Kapsami_ve_Adaylar.tsv': cohort,
    '30_Kurum_Ay_Model_Yasi_Metrikleri.tsv': by_month,
    '30_Aylik_Model_Yasi_Genel_Ozet.tsv': monthly_overview,
    '30_Aylik_Eslesik_Strateji_Farklari.tsv': paired,
    '30_Aylik_Eslesik_Strateji_Ozeti.tsv': paired_by_month,
    '30_Kurum_Tum_Donem_Strateji_Metrikleri.tsv': whole,
    '30_Tum_Donem_Genel_Ozet.tsv': whole_overview,
}
for filename, table in outputs.items():
    path = OUT / filename
    table.to_csv(path, sep='\t', index=False, encoding='utf-8-sig', float_format='%.8f')
    print('Kaydedildi:', path, '| satir:', len(table))

summary = {
    'asama': 30,
    'amac': 'Eski sabit Ridge modelinde zamansal hata degisimi; expanding aylik yeniden egitimin ayni saatlerde karsilastirilmasi',
    'ana_test_kullanildi': False,
    'kurum_secimi_baslangic_egitimine_dayali': True,
    'ilk_egitim_kesimi_haric_utc': str(INITIAL_CUTOFF),
    'aylik_degerlendirme_baslangici_utc': str(INITIAL_CUTOFF),
    'degerlendirme_bitis_haric_utc': str(TEST_START),
    'ilksel_egitim_kapsam_esigi_yuzde': MIN_INITIAL_COVERAGE,
    'min_ilk_egitim_ornegi': MIN_TRAIN_ROWS,
    'min_aylik_karsilastirma_ornegi': MIN_MONTH_EVAL,
    'alpha': ALPHA,
    'lags_saat': list(LAGS),
    'aylik_baslangic_sinirlari_utc': [str(b) for b in boundaries],
    'tarama_kurum': len(seen),
    'ilk_yil_egitimle_aday_kurum': int(cohort['ilk_egitim_bilgisiyle_aday'].sum()),
    'degerlendirilen_kurum': int(whole['kurum_id'].nunique()),
    'toplam_model_fit_saniye': fit_time_total,
    'atlanmis_kurum_ay_penceresi': skipped_month_windows,
    'sifir_uygun_ornekli_kurum_ay_penceresi': empty_month_windows,
    'kisitlar': [
        'Aylar arasi mevsimsellik ve baz seviyesi farki, model yasinin nedensel etkisinden ayrilamaz.',
        'Aylik expanding model, hem daha yeni hem de daha fazla egitim verisi kullanir.',
        'Model hatasinin artisi concept drift kaniti degildir.',
        'Ilk ay sabit ve guncel Ridge birebir aynidir.',
        'Tum kurumlar ilk yil egitim kapsamina gore secilir, test kapsami secimde yok.',
        'Ortak saatler ve tum gerekli laglar eksikse degerlendirme disindadir.',
        '2025-10-09 sonrasi test hedefleri gelistirme egitimi ve metriklere katilmaz; ham CSV okunurken RAM de bulunabilir.',
        'Toplam model fit saniyesi veri okumayi ve tum hesaplama maliyetini kapsamaz.',
    ],
}
json_path = OUT / '43_D30_Model_Yasi_ve_Yeniden_Egitim_Yeni_Kod_Raporu.json'
json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print('Kaydedildi:', json_path)

print('\n=== KAPSAM VE SIZINTI GUVENCELERI ===')
print('Taranan kurum:', len(seen), '| Yalniz ilk egitim doneminde uygun:',
      summary['ilk_yil_egitimle_aday_kurum'], '| en az bir aylik sonucu olan:', summary['degerlendirilen_kurum'])
print('Bagimsiz test kullanildi: HAYIR | Gelecekteki hedefle egitim: HAYIR')
print('Eksik saatler sifira dolduruldu: HAYIR')
print('100 ornek altinda atlanan kurum-ay:', skipped_month_windows,
      '| hic uygun ornegi olmayan:', empty_month_windows)
print('\n=== HER AY ICIN SABIT ve AYLIK RIDGE SMAPE KURUM MEDYANLARI ===')
print(monthly_overview[monthly_overview['strateji'].isin(['ridge_sabit_eski','ridge_aylik_expanding'])]
      .pivot(index='ay_sira', columns='strateji', values='kurum_medyan_smape').round(4).to_string())
print('\n=== GUNCEL - SABIT, ESLESIK AYLIK KURUM FARKI ===')
print(paired_by_month.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
print('\n=== TUM DONEM KURUM MEDYANLARI ===')
print(whole_overview.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
print('\nFit suresi (s):', {k: round(v, 3) for k, v in fit_time_total.items()})
print('Toplam calisma suresi (s):', round(time.perf_counter()-started, 2))
print('30 TAMAMLANDI. Model yasi ile hata iliskisi kontrol edildi; nedensellik veya concept drift iddiasi YOK.')
