# -*- coding: utf-8 -*-
"""29 - CESNET-TimeSeries26: on-line, gecmis hataya dayali yeniden egitim pilotu.

Sadece 2025-07-01 ... 2025-10-08 UTC dogrulama; test n_flows YUKLENMEZ.
26. asamadaki 274 kurum ve Ridge (log1p, lags 1/24/168, alpha=1).
Dort strateji: son-saat naive, sabit Ridge, 14-gunde-bir Ridge,
ve gecmis 7 gunluk sMAPE'de Ridge naive'den > 1 YUZDE PUAN kotuyse
(en az 100 eslesik gozlem ve 7 gun bekleme) tetiklemeli Ridge.

Tetikleyici gercek concept drift tespitcisi DEGILDIR. Parametreler pilot
icin onceden sabitlenmistir, optimal oldugu iddia edilmez.
Her gunun BASINDA onceki gunlere ait sonuclara bakarak egitilir;
gelecek hedefleri kullanilmaz. Sonuclar AYNI kurum-saatlerde olculur.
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
REPORT = ROOT / '01_Veri_Analizi' / '25_Deney_Protokolu_ve_Sizinti_Denetimi.json'
OLD_METRICS = OUT / '26_Ilk_Modeller_Dogrulama_Kurum_Metrikleri.tsv'
LAGS = (1, 24, 168)
ALPHA = 1.0
PERIOD_DAYS = 14
LOOKBACK_HOURS = 168
MIN_RECENT_OBS = 100
TRIGGER_MARGIN_SMAPE_PP = 1.0  # Gecmis haftada adaptive Ridge SMAPE > naive + 1 puan
COOLDOWN_HOURS = 168
MIN_TRAIN_PAIRS = 500
N = 23902
EXPECTED_KURUM = 285
START = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
TEST_START = pd.Timestamp('2025-10-09T00:00:00Z')

if not ARCHIVE.is_file():
    raise FileNotFoundError(ARCHIVE)
if not REPORT.is_file() or not OLD_METRICS.is_file():
    raise FileNotFoundError('25 ve 26. asama ciktilari gerekli')
OUT.mkdir(parents=True, exist_ok=True)
old = pd.read_csv(OLD_METRICS, sep='\t', encoding='utf-8-sig')
old_wide = old.pivot(index='kurum_id', columns='model', values='smape_yuzde')
EXPECTED_IDS = set(map(int, old_wide.index))
if len(EXPECTED_IDS) != 274:
    raise RuntimeError('26. asamadaki 274 kurum bekleniyor')
protocol = json.loads(REPORT.read_text(encoding='utf-8'))
if int(protocol['kurum']) != EXPECTED_KURUM or int(protocol['referans_utc_saat']) != N:
    raise RuntimeError('25. asama protokolu uyusmuyor')

with tarfile.open(ARCHIVE, 'r|gz') as tf:
    axis = None
    for m in tf:
        if m.name.replace('\\', '/') == 'institutions/times/times_1_hour.csv':
            with tf.extractfile(m) as stream:
                axis = pd.read_csv(io.BytesIO(stream.read()))
            break
if axis is None or len(axis) != N:
    raise RuntimeError('Saatlik zaman ekseni bulunamadi')
when = pd.DatetimeIndex(pd.to_datetime(axis['time'], utc=True))
if not when.equals(pd.date_range(START, periods=N, freq='h')):
    raise RuntimeError('UTC saatlik zaman ekseni uyusmuyor')
if not np.array_equal(axis['id_time'].to_numpy(), np.arange(N)):
    raise RuntimeError('id_time ekseni hatali')
train_end = int(np.searchsorted(when.asi8, TRAIN_END.value))
test_start = int(np.searchsorted(when.asi8, TEST_START.value))
if train_end != 15144 or test_start != 17544:
    raise RuntimeError('25/26 bolunme sinirlari degismis')


def score(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if not (len(y) and np.isfinite(y).all() and np.isfinite(pred).all()):
        raise RuntimeError('Gecersiz metrik girdisi')
    e = np.abs(y - pred)
    den = np.abs(y) + np.abs(pred)
    smape = np.divide(200.0 * e, den, out=np.zeros_like(e), where=den > 0)
    return {'smape_yuzde': float(smape.mean()),
            'mae': float(e.mean()),
            'wape_yuzde': float(100 * e.sum() / np.abs(y).sum()) if np.abs(y).sum() > 0 else np.nan,
            'rmse': float(np.sqrt(np.mean((y-pred)**2)))}


def smape_array(y, pred):
    den = np.abs(y) + np.abs(pred)
    return np.divide(200.0*np.abs(y-pred), den,
                     out=np.zeros_like(y, dtype=float), where=den>0)


def fit_model(X, yl, idx, cutoff, *, label, institution):
    usable = idx[idx < cutoff]
    if len(usable) < MIN_TRAIN_PAIRS or (usable >= cutoff).any():
        raise RuntimeError(f'Yetersiz veya ileri egitim: {institution}, {label}')
    start_fit = time.perf_counter()
    model = Ridge(alpha=ALPHA, fit_intercept=True, solver='svd')
    model.fit(X[usable], yl[usable])
    seconds = time.perf_counter() - start_fit
    ceiling = float(np.max(yl[usable]) + np.log(10.0))
    return model, ceiling, seconds, int(usable[-1]), len(usable)


def predict_model(state, X, idx):
    model, ceiling = state[0], state[1]
    lp = model.predict(X[idx])
    return np.expm1(np.clip(lp, 0.0, ceiling))

print('='*79)
print('29 - CESNET / GECMIS HATA ILE TETIKLENEN YENIDEN EGITIM PILOTU')
print('26. asama kurumlari, alpha=1 ve ortak ornekler. Sadece DOGRULAMA.')
print('Strateji: Sabit Ridge, 14-gun periyodik, 7-gun hataya duyarlı, naive.')
print('Tetikleyici ilk 7 gunden sonra; gecmis 168 saatte >=100 ortak ornek;')
print('adaptive SMAPE > naive SMAPE + 1 puan, en az 7 gun ara.')
print('Pilot kurallari OPTIMAL olarak degerlendirilmez.')
print('='*79)

rows = []
daily_rows = []
events = []
checks = []
all_ids = set()
processed = 0
T0 = time.perf_counter()

with tarfile.open(ARCHIVE, 'r|gz') as tf:
    for member in tf:
        name = member.name.replace('\\', '/')
        if not (member.isfile() and name.startswith('institutions/agg_1_hour/') and name.endswith('.csv')):
            continue
        institution = int(Path(name).stem)
        if institution in all_ids:
            raise RuntimeError('Tekrar kurum ID')
        all_ids.add(institution)
        processed += 1
        if institution not in EXPECTED_IDS:
            if processed % 50 == 0:
                print('Islenen kurum:', processed)
            continue
        with tf.extractfile(member) as sf:
            df = pd.read_csv(io.BytesIO(sf.read()), usecols=['id_time', 'n_flows'])
        src_ids = pd.to_numeric(df['id_time'], errors='raise').to_numpy(dtype=np.int64)
        src_values = pd.to_numeric(df['n_flows'], errors='raise').to_numpy(dtype=float)
        if len(np.unique(src_ids)) != len(src_ids) or not ((src_ids >= 0) & (src_ids < N)).all():
            raise RuntimeError(f'Kurum {institution}: gecersiz id_time')
        if not (np.isfinite(src_values).all() and (src_values >= 0).all()):
            raise RuntimeError(f'Kurum {institution}: gecersiz n_flows')
        # Bagimsiz testteki HICBIR deger RAM'e alinmaz.
        allow = src_ids < test_start
        series = np.full(test_start, np.nan, dtype=float)
        series[src_ids[allow]] = src_values[allow]
        lags = []
        available = np.isfinite(series)
        for lag in LAGS:
            a = np.full(test_start, np.nan, dtype=float)
            a[lag:] = series[:-lag]
            lags.append(a)
            available &= np.isfinite(a)
        tr_idx = np.flatnonzero(available[:train_end])
        va_idx = np.flatnonzero(available[train_end:]) + train_end
        exp_n = int(old.loc[(old['kurum_id'] == institution) &
                            (old['model'] == 'ridge_log_lags'), 'dogrulama_ortak_ornek'].iloc[0])
        if len(va_idx) != exp_n:
            raise RuntimeError(f'Kurum {institution}: 26. asama ornekleri uyusmuyor')
        idx_all = np.flatnonzero(available)
        X = np.full((test_start, 3), np.nan)
        X[idx_all] = np.stack([np.log1p(a[idx_all]) for a in lags], axis=1)
        yl = np.full(test_start, np.nan)
        yl[idx_all] = np.log1p(series[idx_all])
        initial = fit_model(X, yl, idx_all, train_end,
                            label='ilk', institution=institution)
        # Baslangic ayni fit kullanilir, stratejiler AYRI nesne yaratmadan
        # ancak yeniden egitimleri ayri nesneler olarak saklayarak ilerler.
        states = {'ridge_sabit': initial, 'ridge_14gun': initial,
                  'ridge_hata_tetik': initial}
        last_trigger_time = train_end
        pred = {key: np.full(test_start-train_end, np.nan)
                for key in ('naive_son_saat', *states)}
        fit_costs = {'ridge_sabit': initial[2], 'ridge_14gun': initial[2],
                     'ridge_hata_tetik': initial[2]}
        update_counts = {'ridge_sabit': 0, 'ridge_14gun': 0,
                         'ridge_hata_tetik': 0}
        idx_by_day = []
        day_no = 0
        for day_start in range(train_end, test_start, 24):
            day_end = min(day_start + 24, test_start)
            # 14-gunde-bir egitim: kesim gunu BASINDA, o gunden onceki
            # gercek gozlemler ile gerceklestirilir.
            if day_no > 0 and day_no % PERIOD_DAYS == 0:
                states['ridge_14gun'] = fit_model(X, yl, idx_all, day_start,
                    label='periyodik', institution=institution)
                fit_costs['ridge_14gun'] += states['ridge_14gun'][2]
                update_counts['ridge_14gun'] += 1
                events.append({'kurum_id': institution,
                    'strateji': 'ridge_14gun', 'zaman_utc': when[day_start].isoformat(),
                    'neden': '14_gun_takvim', 'son_168s_ortak_ornek': None,
                    'son_168s_ridge_smape': None, 'son_168s_naive_smape': None,
                    'egitim_son_hedef_saati_utc': when[states['ridge_14gun'][3]].isoformat(),
                    'egitim_ornek': states['ridge_14gun'][4]})
            # Tetikleme icin SON 168 SAATIN ONCEKI tahmin hatalari kullanilir.
            # Herhangi bir dogrulama HEDEF SAATI, ancak o saat gecince kullanilir.
            recent_start = max(train_end, day_start-LOOKBACK_HOURS)
            history_i = np.arange(recent_start, day_start, dtype=np.int64)
            valid_recent = np.isfinite(pred['ridge_hata_tetik'][history_i-train_end]) & \
                           np.isfinite(pred['naive_son_saat'][history_i-train_end])
            recent_i = history_i[valid_recent]
            if (day_no >= 7 and len(recent_i) >= MIN_RECENT_OBS and
                    day_start-last_trigger_time >= COOLDOWN_HOURS):
                truer = series[recent_i]
                adaptive_pred = pred['ridge_hata_tetik'][recent_i-train_end]
                naive_pred = pred['naive_son_saat'][recent_i-train_end]
                adaptive_err = float(smape_array(truer, adaptive_pred).mean())
                naive_err = float(smape_array(truer, naive_pred).mean())
                if adaptive_err > naive_err + TRIGGER_MARGIN_SMAPE_PP:
                    states['ridge_hata_tetik'] = fit_model(X, yl, idx_all, day_start,
                        label='hata_tetik', institution=institution)
                    fit_costs['ridge_hata_tetik'] += states['ridge_hata_tetik'][2]
                    update_counts['ridge_hata_tetik'] += 1
                    last_trigger_time = day_start
                    events.append({'kurum_id': institution,
                        'strateji': 'ridge_hata_tetik', 'zaman_utc': when[day_start].isoformat(),
                        'neden': 'son_168_saat_ridge_naiveden_1pp_kotu',
                        'son_168s_ortak_ornek': len(recent_i),
                        'son_168s_ridge_smape': adaptive_err,
                        'son_168s_naive_smape': naive_err,
                        'egitim_son_hedef_saati_utc': when[states['ridge_hata_tetik'][3]].isoformat(),
                        'egitim_ornek': states['ridge_hata_tetik'][4]})
            # Mevcut gunun tum hedefleri, AYNI gunun basinda dondurulmus
            # model durumuna gore tahmin edilir. T-1 lag gercekci olarak
            # tahmin aninda bilinir; hedef T kullanilmaz.
            day_i = va_idx[(va_idx >= day_start) & (va_idx < day_end)]
            if len(day_i):
                pos = day_i-train_end
                pred['naive_son_saat'][pos] = lags[0][day_i]
                for strategy in states:
                    pred[strategy][pos] = predict_model(states[strategy], X, day_i)
                for strategy in pred:
                    sm = score(series[day_i], pred[strategy][pos])
                    daily_rows.append({'kurum_id': institution,
                        'gun_no': day_no+1, 'gun_baslangic_utc': when[day_start].isoformat(),
                        'strateji': strategy, 'ortak_ornek': len(day_i), **sm})
            day_no += 1
        if any(not np.isfinite(a[va_idx-train_end]).all() for a in pred.values()):
            raise RuntimeError(f'Kurum {institution}: dogrulama tahmin eksigi')
        true = series[va_idx]
        for strategy in pred:
            result = score(true, pred[strategy][va_idx-train_end])
            rows.append({'kurum_id': institution, 'strateji': strategy,
                'ortak_dogrulama_ornek': len(va_idx),
                'yeniden_egitim_sayisi': update_counts.get(strategy, 0),
                'egitim_suresi_toplam_s': fit_costs.get(strategy, 0.0), **result})
        # 26. asama sabit Ridge ve naive'nin tam donem metrikleri BIREBIR.
        for s, old_name in [('ridge_sabit', 'ridge_log_lags'),
                            ('naive_son_saat', 'naive_son_saat')]:
            old_m = float(old.loc[(old['kurum_id']==institution)&
                                (old['model']==old_name), 'smape_yuzde'].iloc[0])
            new_m = score(true, pred[s][va_idx-train_end])['smape_yuzde']
            if not np.isclose(old_m, new_m, atol=1e-6, rtol=1e-6):
                raise RuntimeError(f'26. asama SMAPE tekrar uyumsuz kurum {institution}, {s}')
        checks.append({'kurum_id': institution, 'eslesik_ornek': len(va_idx),
                       '26_baseline_uyumu': True})
        if processed % 50 == 0:
            print('Islenen kurum:', processed)
        if processed == EXPECTED_KURUM:
            break
if processed != EXPECTED_KURUM or len(checks) != 274:
    raise RuntimeError(f'Kurum sayisi uyusmuyor: {processed}, aday {len(checks)}')

result = pd.DataFrame(rows).sort_values(['kurum_id', 'strateji'])
days = pd.DataFrame(daily_rows).sort_values(['kurum_id', 'gun_no', 'strateji'])
event_cols = ['kurum_id','strateji','zaman_utc','neden','son_168s_ortak_ornek',
              'son_168s_ridge_smape','son_168s_naive_smape',
              'egitim_son_hedef_saati_utc','egitim_ornek']
ev = pd.DataFrame(events, columns=event_cols)
summary = result.groupby('strateji', as_index=False).agg(
    kurum=('kurum_id','nunique'), ornek=('ortak_dogrulama_ornek','sum'),
    kurum_medyan_smape=('smape_yuzde','median'),
    kurum_medyan_mae=('mae','median'), kurum_medyan_wape=('wape_yuzde','median'),
    toplam_yeniden_egitim=('yeniden_egitim_sayisi','sum'),
    toplam_fit_saniye=('egitim_suresi_toplam_s','sum'))
wide = result.pivot(index='kurum_id', columns='strateji', values='smape_yuzde')
paired = pd.DataFrame({'kurum_id': wide.index,
    'periyodik_eksi_sabit_smape': wide['ridge_14gun']-wide['ridge_sabit'],
    'tetik_eksi_sabit_smape': wide['ridge_hata_tetik']-wide['ridge_sabit'],
    'tetik_eksi_periyodik_smape': wide['ridge_hata_tetik']-wide['ridge_14gun']})

for filename, data in [
    ('29_Kurum_Strateji_Dogrulama_Metrikleri.tsv', result),
    ('29_Gunluk_Strateji_Dogrulama_Metrikleri.tsv', days),
    ('29_Model_Yeniden_Egitim_Olaylari.tsv', ev),
    ('29_Strateji_Genel_Ozet.tsv', summary),
    ('29_Strateji_Eslesik_Kurum_Farklari.tsv', paired)]:
    path = OUT / filename
    data.to_csv(path, sep='\t', index=False, encoding='utf-8-sig')
    print('Kaydedildi:', path, '| satir:', len(data))

meta = {'asama':29, 'olusturulma_utc':datetime.now(timezone.utc).isoformat(),
    'veri':'CESNET-TimeSeries26', 'hedef':'n_flows[t]',
    'donem':'2025-07-01...2025-10-08 UTC (gelistirme-dogrulama)',
    'kurum':274, 'ortak_dogrulama_ornek':int(result.query("strateji=='ridge_sabit'")['ortak_dogrulama_ornek'].sum()),
    'alpha': ALPHA, 'lags':LAGS, 'periyodik_gun':PERIOD_DAYS,
    'tetik_bakis_saat':LOOKBACK_HOURS,'tetik_min_ornek':MIN_RECENT_OBS,
    'tetik_margin_smape_yuzde_puan':TRIGGER_MARGIN_SMAPE_PP,
    'tetik_bekleme_saat':COOLDOWN_HOURS,
    'bagimsiz_test_kullanildi':False, 'test_hedefleri_ram_e_alindi':False,
    'yeniden_egitim_yalniz_guncelleme_anindan_once':True,
    'kurum_secimi_26_asamasi':True,
    'uyarilar':[
        'Bu performans-tetikleme mekanizmasi concept drift algilama testi DEGILDIR.',
        'Guncelleme kuralinin esigi pilot icin onceden sabittir; optimal oldugu ileri surulmez.',
        'Ayni dogrulama doneminde gelistirme ve yorum yapilir; nihai genelleme icin test korunur.',
        'Egitim sureleri yalniz Ridge.fit icindir, toplam sistem maliyeti degildir.',
        'Daha az hata veya daha az egitim, tek basina drift tespit basarisi anlamina gelmez.',
        'Model her gunun basinda sabitlenir, sonraki gun basina kadar guncellenmez.',
    ]}
(OUT / '29_Deney_Protokolu.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
print('\n=== 26. ASAMA BASELINE DOGRU TEKRAR ===')
print('Kurum: 274 | Tum sabit Ridge ve naive SMAPE: uyumlu')
print('\n=== STRATEJI KARSILASTIRMASI (KURUM MEDYANLARI) ===')
print(summary.to_string(index=False))
print('\n=== ESLESIK SMAPE FARKLARI (yuzde puan, negatif ilk strateji lehine) ===')
print(paired.drop(columns='kurum_id').describe(percentiles=[.1,.25,.5,.75,.9]).to_string())
print('\n=== GUNCELLEME SAYILARI ===')
print(result.groupby('strateji')['yeniden_egitim_sayisi'].agg(['sum','median','min','max']).to_string())
print('\n=== TEMEL GUVENCELER ===')
print('Bagimsiz test: HAYIR | gelecekteki hedef ile egitim: HAYIR')
print('Model secimi: YAPILMADI | Esikler: onceden sabit pilot varsayimi')
print('Toplam calisma saniyesi:', round(time.perf_counter()-T0,2))
print('29 TAMAMLANDI: Konsept drift kaniti DEGIL, neden-sonuc etkisi ancak uygun kontrollu deneyle tartisilir.')
