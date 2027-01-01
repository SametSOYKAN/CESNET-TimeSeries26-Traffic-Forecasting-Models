# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | Deney 47.4A | Ortak tahmin baslangici denetimi.

AMAC
- t1/t2 modeli YOK: tek protokol, her Pazartesi 00:00 UTC'de tahmin baslangici tau.
- 10 dakika / 1 saat / 1 gun olceklerinde ayni kurum ve 7 gelecek tam UTC gununu
  degerlendirmek icin tek ortak maske olusturur.
- 270 kurumluk aday kohortu SADECE ilk egitim yili (366 gun) kullanilarak hesaplar.
- Gercek gelecekteki veriler SADECE dogrulama hedeflerinin eksiksizligini ve farkli
  olcekler arasindaki toplamlari denetlemek icin okunur; model girdisi DEGILDIR.
- Test tarihi 2025-10-09 00:00 UTC ve sonrasi n_flows degerleri analiz edilmez.
- MODEL EGITMEZ, TAHMIN URETMEZ, PERFORMANS METRIGI HESAPLAMAZ.
- Ham veri / diger deney dosyalari degistirilmez. Yeni klasore TSV ve JSON yazar.

GOOGLE COLAB (CPU)
    from google.colab import drive
    drive.mount('/content/drive')
    !pip -q install numpy pandas
    import runpy
    runpy.run_path('/content/drive/MyDrive/Colab Notebooks/47_04_Tek_Tahmin_Baslangici_Ortak_Maske_Denetimi.py', run_name='__main__')

Gerekiyorsa ARCHIVE/OUT_ROOT ortam degiskenleriyle yol degistirilebilir.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = Path(os.environ.get('CESNET47_ARCHIVE', str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
OUT_ROOT = Path(os.environ.get('CESNET47_REPORT_ROOT', str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
FIRST = pd.Timestamp('2023-10-09T00:00:00Z')
FIRST_YEAR_END = pd.Timestamp('2024-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END = pd.Timestamp('2025-10-09T00:00:00Z')
SCALES = ('10_minutes', '1_hour', '1_day')
SLOTS_PER_DAY = {'10_minutes': 144, '1_hour': 24, '1_day': 1}
NS_DAY = 86_400_000_000_000
NS_SLOT = {s: NS_DAY // SLOTS_PER_DAY[s] for s in SCALES}
AXES = {s: f'institutions/times/times_{s}.csv' for s in SCALES}
DATA_RE = re.compile(r'^institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv$')
COVERAGE_THRESHOLD = 0.90  # 47.3 raporunun 270-kurumluk ONERILEN adayi
HISTORY_DAYS = 7
FORECAST_DAYS = 7
EXPECTED_INSTITUTIONS = int(os.environ.get('CESNET47_EXPECTED_INSTITUTIONS', '285'))
EXPECTED_COHORT = int(os.environ.get('CESNET47_EXPECTED_COHORT', '270'))


def require(test, msg):
    if not test:
        raise RuntimeError(msg)


def write_tsv(df, path):
    df.to_csv(path, sep='\t', encoding='utf-8-sig', index=False)
    print('  Kaydedildi:', path.name, '| satir:', len(df))


def read_axes():
    result = {}
    with tarfile.open(ARCHIVE, 'r|gz') as tar:
        for entry in tar:
            if not entry.isfile():
                continue
            name = entry.name.replace('\\', '/').lstrip('./')
            if name not in AXES.values():
                continue
            scale = next(k for k, v in AXES.items() if v == name)
            require(scale not in result, f'Yinelenen zaman ekseni: {scale}')
            with tar.extractfile(entry) as stream:
                frame = pd.read_csv(io.BytesIO(stream.read()), usecols=['id_time', 'time'])
            ids = pd.to_numeric(frame['id_time'], errors='coerce').to_numpy(dtype=float)
            require(np.isfinite(ids).all() and
                    np.array_equal(ids.astype('int64'), np.arange(len(ids))),
                    f'{scale}: id_time ekseni bozuk')
            axis = pd.DatetimeIndex(pd.to_datetime(frame['time'], utc=True, errors='coerce'))
            require(axis.notna().all() and axis.is_unique and axis.is_monotonic_increasing,
                    f'{scale}: zaman etiketlerinde gecersiz, tekrar veya sira hatasi')
            result[scale] = axis
            print(f'  Zaman ekseni {scale}: {len(axis):,}')
            if len(result) == 3:
                break
    require(len(result) == 3, f'Eksik zaman eksenleri: {set(SCALES)-set(result)}')
    return result


def lookup(axis, scale, n_days):
    ticks = axis.asi8
    day = (ticks // NS_DAY - FIRST.value // NS_DAY).astype(np.int64)
    # Zaman damgasi ASLA kaydirilmaz/yuvarlanmaz; slot yalnizca sayim icindir.
    slot = ticks // NS_SLOT[scale]
    return {'day': day, 'slot': slot, 'scope': (day >= 0) & (day < n_days)}


def read_record(stream, axis, look, scale, n_days, n_initial):
    # test n_flows sayilara cevrilmeden *once* id_time ile kesilir
    raw = pd.read_csv(io.BytesIO(stream.read()), usecols=['id_time', 'n_flows'], dtype=str)
    raw_id = pd.to_numeric(raw['id_time'], errors='coerce').to_numpy(dtype=np.float64)
    good_id = np.isfinite(raw_id) & (raw_id >= 0) & (raw_id < len(axis)) & (raw_id == np.floor(raw_id))
    ix = raw_id[good_id].astype(np.int64)
    vals_raw = raw.loc[good_id, 'n_flows'].to_numpy()
    pretest = look['scope'][ix]
    ix, vals_raw = ix[pretest], vals_raw[pretest]

    vals = pd.to_numeric(pd.Series(vals_raw), errors='coerce').to_numpy(dtype=float)
    repeated = pd.Index(ix).duplicated(keep=False)
    valid = np.isfinite(vals) & (vals >= 0) & (vals == np.floor(vals)) & (vals <= 9e15)
    valid &= ~repeated
    ix, y = ix[valid], vals[valid]

    days = look['day'][ix]
    count = np.bincount(days, minlength=n_days)
    # Tek UTC slotuna iki farkli fazli zaman damgasi dusmesini tam saymayiz.
    slots = look['slot'][ix]
    unique_slots = np.unique(slots)
    unique_days = unique_slots // SLOTS_PER_DAY[scale] - FIRST.value // NS_DAY
    unique_count = np.bincount(unique_days.astype(np.int64), minlength=n_days)
    full = (count == SLOTS_PER_DAY[scale]) & (unique_count == SLOTS_PER_DAY[scale])
    summed = np.bincount(days, weights=y, minlength=n_days).astype(float)
    summed[~full] = np.nan
    return {
        'full': full, 'sum': summed,
        'initial_coverage': float(count[:n_initial].sum() / (n_initial * SLOTS_PER_DAY[scale])),
        'initial_full': int(full[:n_initial].sum()),
        'bad_id_rows': int((~good_id).sum()),
        'duplicate_pretest_rows': int(repeated.sum()),
        'invalid_pretest_rows': int((~valid).sum()),
    }


def preceding_full(mask, d, n):
    return d >= n and bool(np.all(mask[d-n:d]))


def main():
    require(ARCHIVE.is_file(), f'CESNET kurum arsivi bulunamadi: {ARCHIVE}')
    n_days = int((VALID_END - FIRST) / pd.Timedelta(days=1))
    n_train = int((TRAIN_END - FIRST) / pd.Timedelta(days=1))
    n_initial = int((FIRST_YEAR_END - FIRST) / pd.Timedelta(days=1))
    require((n_days, n_train, n_initial) == (731, 631, 366), 'Tarih sinirlari degisti')
    dates = pd.date_range(FIRST, VALID_END, freq='D', inclusive='left')
    starts = [i for i in range(n_train, n_days-FORECAST_DAYS+1)
              if dates[i].weekday() == 0]
    require(len(starts) == 13, f'13 tam dogrulama haftasi bekleniyor: {len(starts)}')
    print('='*80)
    print('CESNET-TimeSeries26 | 47.4A | TEK TAHMIN BASLANGICI / ORTAK MASKE')
    print('t1/t2 YOK | MODEL EGITIMI YOK | TARIHSEL TEST DEGERLERINE ERISIM YOK')
    print('Arsiv:', ARCHIVE)
    print('Egitim: 2023-10-09 .. 2025-06-30 (631 gun)')
    print('Dogrulama: 2025-07-01 .. 2025-10-08 (100 gun)')
    print('Ilk 366 gunde her uc olcekte >=%90 kapsamli aday kurumlar')
    print('Tahmin anlari:', len(starts), 'Pazartesi 00:00 UTC')
    axes = read_axes()
    look = {s: lookup(axes[s], s, n_days) for s in SCALES}
    records = {}
    seen = {s: set() for s in SCALES}
    with tarfile.open(ARCHIVE, 'r|gz') as tar:
        for entry in tar:
            if not entry.isfile():
                continue
            nm = entry.name.replace('\\', '/').lstrip('./')
            match = DATA_RE.fullmatch(nm)
            if not match:
                continue
            scale, ident = match.groups()
            inst = int(ident)
            require(inst not in seen[scale], f'Tekrarlanan kurum dosyasi: {nm}')
            seen[scale].add(inst)
            with tar.extractfile(entry) as stream:
                obj = read_record(stream, axes[scale], look[scale], scale, n_days, n_initial)
            records.setdefault(inst, {})[scale] = obj
            if sum(map(len, seen.values())) % 150 == 0:
                print('  Okunan kurum-olcek dosyasi:', sum(map(len, seen.values())))
    candidates = sorted(set.intersection(*seen.values()))
    require(len(candidates) == EXPECTED_INSTITUTIONS,
            f'Uc olcekte {EXPECTED_INSTITUTIONS} kurum bekleniyor; {len(candidates)} bulundu')
    selection = []
    weeks = []
    daily = []
    cohort_ids = []
    for inst in candidates:
        d = records[inst]
        coverages = {s: d[s]['initial_coverage'] for s in SCALES}
        in_cohort = all(coverages[s] >= COVERAGE_THRESHOLD for s in SCALES)
        selection.append({'kurum_id': inst,
                          **{f'ilk_yil_kapsam_{s}': coverages[s] for s in SCALES},
                          **{f'ilk_yil_tam_gun_{s}': d[s]['initial_full'] for s in SCALES},
                          'uc_olcek_ilk_yil_enaz_90_yuzde_kapsam': in_cohort})
        if not in_cohort:
            continue
        cohort_ids.append(inst)
        complete = np.logical_and.reduce([d[s]['full'] for s in SCALES])
        agree = (np.isclose(d['10_minutes']['sum'], d['1_hour']['sum'],
                            rtol=0, atol=1e-6, equal_nan=False) &
                 np.isclose(d['1_hour']['sum'], d['1_day']['sum'],
                            rtol=0, atol=1e-6, equal_nan=False))
        good = complete & agree
        for pos in starts:
            hist = preceding_full(good, pos, HISTORY_DAYS)
            future = bool(np.all(good[pos:pos+FORECAST_DAYS]))
            allowed = bool(hist and future)
            tau = dates[pos]
            weeks.append({
                'kurum_id': inst, 'tau_utc': tau.isoformat(),
                'hedef_hafta_sonu_haric_utc': (tau+pd.Timedelta(days=7)).isoformat(),
                'onceki_7_gun_tam': hist, 'gelecek_7_gun_tam_ve_esit': future,
                'ortak_maske': allowed,
                'gelecekte_tam_gun_adedi': int(good[pos:pos+FORECAST_DAYS].sum()),
                'gecmiste_tam_gun_adedi': int(good[pos-7:pos].sum())
            })
            if allowed:
                for k in range(7):
                    daily.append({'kurum_id': inst, 'tau_utc': tau.isoformat(),
                                  'hedef_gun_utc': dates[pos+k].date().isoformat(),
                                  'ufuk_gun': k+1})
    require(len(cohort_ids) == EXPECTED_COHORT,
            f'Ilk-yil kuraliyla {EXPECTED_COHORT} aday bekleniyor; {len(cohort_ids)} bulundu')
    all_weeks = pd.DataFrame(weeks)
    good_weeks = all_weeks.loc[all_weeks['ortak_maske']].copy()
    per_inst = (all_weeks.groupby('kurum_id', as_index=False)
                .agg(aday_hafta=('ortak_maske','size'),
                     uygun_hafta=('ortak_maske','sum'),
                     gecmis_tam_hafta=('onceki_7_gun_tam','sum'),
                     hedef_tam_hafta=('gelecek_7_gun_tam_ve_esit','sum')))
    out = OUT_ROOT / ('47_04A_TEK_TAU_ORTAK_MASKE_' +
                      datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True, exist_ok=False)
    write_tsv(pd.DataFrame(selection), out/'47_04A_Ilk_Yil_Kurum_Kohortu.tsv')
    write_tsv(all_weeks, out/'47_04A_Tum_Aday_Kurum_Hafta_Denetimi.tsv')
    write_tsv(good_weeks, out/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv')
    write_tsv(pd.DataFrame(daily), out/'47_04A_Ortak_Uygun_Kurum_Gunler.tsv')
    write_tsv(per_inst, out/'47_04A_Kurum_Bazli_Uygunluk.tsv')
    week_report = (all_weeks.groupby('tau_utc', as_index=False)
                   .agg(aday_kurum=('kurum_id','size'),
                        ortak_uygun_kurum=('ortak_maske','sum'),
                        gecmis_tam_kurum=('onceki_7_gun_tam','sum'),
                        hedef_tam_kurum=('gelecek_7_gun_tam_ve_esit','sum')))
    write_tsv(week_report, out/'47_04A_Hafta_Bazli_Uygunluk.tsv')
    summary = {
        'durum': 'GERCEK VERIYLE DENETIM (MODEL EGITIMI VE PERFORMANS HESABI YOK)',
        'kaynak': 'CESNET-TimeSeries26 / institutions.tar.gz',
        'arsiv': str(ARCHIVE), 'ilk_egitim_yili_bitis_haric': str(FIRST_YEAR_END),
        'egitim_bitis_haric': str(TRAIN_END), 'dogrulama_bitis_haric': str(VALID_END),
        'test_donemi_n_flows_analiz_edildi': False,
        't1_t2_karsilastirmasi': False,
        'kurum_kohortu_sadece_egitimin_ilk_yilindan': True,
        'uc_olcekli_tum_kurum': len(candidates), 'kohort': len(cohort_ids),
        'dogrulamadaki_olasi_tahmin_baslangici': len(starts),
        'potansiyel_kurum_hafta': int(len(all_weeks)),
        'ortak_maske_uygun_kurum_hafta': int(len(good_weeks)),
        'ortak_maske_uygun_kurum_gun': int(len(daily)),
        'enaz_bir_uygun_haftasi_olan_kurum': int((per_inst.uygun_hafta>0).sum()),
        'eksik_hedef_gun_sifirla_dolduruldu': False,
        'notlar': [
            'Haftalik bir tahmin baslangici = Pazartesi 00:00 UTC.',
            'Her haftanin 7 gun hedefi, 3 olcekte tam ve uyumlu olmalidir.',
            'Tahminde bilinmeyen gelecek n_flows degerleri egitim/ozellik girdisi degildir.',
            'Maske ortak veri uygunlugunu olcer; gercek model tahmini veya basari skoru degildir.',
            'Gelecek veri eksigi olan haftalar raporlanir; basariyi yukseltmek icin filtre sonradan gevsetilmez.',
            'Onceki 47.3 kurum-gun ve kurum-hafta sayilariyla birebir karsilastirilmamali.',
            'Daha once incelenmis tarihsel test bagimsiz kor test kabul edilmez.'
        ],
        'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }
    (out/'47_04A_Ozet.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n=== 47.4A GERCEK VERI DENETIM OZETI ===')
    for k in ('uc_olcekli_tum_kurum','kohort','dogrulamadaki_olasi_tahmin_baslangici',
              'potansiyel_kurum_hafta','ortak_maske_uygun_kurum_hafta',
              'ortak_maske_uygun_kurum_gun','enaz_bir_uygun_haftasi_olan_kurum'):
        print(f'{k}: {summary[k]}')
    print('Cikti dizini:', out)
    print('BITTI: DENETIM TAMAMLANDI; RIDGE/HGB/SARIMA/LSTM/GRU EGITIMI YAPILMADI.')


if __name__ == '__main__':
    main()
