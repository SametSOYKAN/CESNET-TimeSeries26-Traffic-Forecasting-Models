# -*- coding: utf-8 -*-
"""
CESNET-TimeSeries26 / Deney 47.1
SAATLIK - HAFTALIK - AYLIK veri ve kronolojik bolunme DENETIMI.

Bilimsel amac: Ayni GERCEK kurum saatlik sayimlarindan 1 saat, tam ISO haftasi
ve tam takvim ayina karsilik gelen tahmin hedefleri olusturulup olusturulamadigini,
ONCE model egitmeden belirlemek.

BU KOD MODEL EGITMEZ; veri doldurmaz, siniflandirmaz, kurum secmez;
2025-10-09 sonrasi test HEDEF DEGERLERINI HESAPLAMAZ.
Orijinal dosyalarin uzerine yazmaz; yeni rapor klasoru acilir.

Colab: CPU; numpy, pandas, matplotlib.
Kullanim: from pathlib import Path; import runpy;
         runpy.run_path(str(Path('.../47_01_Saat_Hafta_Ay_Veri_ve_Bolunme_Denetimi.py')),
                        run_name='__main__')
"""
from __future__ import annotations

import hashlib
import io
import json
import platform
import re
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
REPORT_ROOT = ROOT / '03_Deneyler' / '47_Yeni_Zaman_Olcegi_Calismasi'

FIRST = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END = pd.Timestamp('2025-10-09T00:00:00Z')
TEST_END = pd.Timestamp('2026-06-30T22:00:00Z')  # haric, son saat 21:00 UTC
N_HOURS = 23902
N_INSTITUTIONS = 285
LAGS_HOUR = (1, 24, 168)
WEEK_LAGS = (1, 2, 4)   # YALNIZ ORNEKLEM YETERLILIGI; model ozelligi henuz kilitlenmedi
MONTH_LAGS = (1, 2, 3)
HISTORICAL_FIRST_YEAR = pd.Timestamp('2024-10-09T00:00:00Z')
HISTORICAL_MIN_COVERAGE = 0.90
HISTORICAL_MIN_LAG_SAMPLES = 500


def require_ok(ok, message):
    if not ok:
        raise RuntimeError(message)


def get_axis():
    # .tar.gz icinde saat ekseni farkli sirada da gelebilir; ayri geciste bul.
    with tarfile.open(ARCHIVE, 'r|gz') as tf:
        for member in tf:
            if member.isfile() and member.name.replace('\\', '/') == 'institutions/times/times_1_hour.csv':
                with tf.extractfile(member) as f:
                    axis = pd.read_csv(io.BytesIO(f.read()), usecols=['id_time', 'time'])
                ids = pd.to_numeric(axis['id_time'], errors='raise').to_numpy(dtype=np.int64)
                require_ok(np.array_equal(ids, np.arange(N_HOURS)),
                           'Saat kimlikleri 0..23901 sirali olmalidir.')
                idx = pd.DatetimeIndex(pd.to_datetime(axis['time'], utc=True, errors='raise'))
                expected = pd.date_range(FIRST, periods=N_HOURS, freq='h')
                require_ok(idx.equals(expected), 'UTC saat ekseni beklenenden farkli.')
                require_ok(idx[-1] + pd.Timedelta(hours=1) == TEST_END,
                           'Veri bitisi 2026-06-30 21:00 UTC ile uyusmadi.')
                return idx
    raise FileNotFoundError('Tar icinde institutions/times/times_1_hour.csv bulunamadi.')


def calendar_windows(axis, interval, limits):
    # Hem takvim siniri hem veri bolunmesi icinde TAM donem aranir.
    if interval == 'week':
        starts = pd.date_range('2023-10-09', '2025-10-06', freq='W-MON', tz='UTC')
        end_offset = pd.Timedelta(days=7)
    elif interval == 'month':
        starts = pd.date_range('2023-10-01', '2025-10-01', freq='MS', tz='UTC')
        end_offset = pd.DateOffset(months=1)
    else:
        raise ValueError(interval)
    windows = []
    for start in starts:
        end = start + end_offset
        for part, (left, right) in limits.items():
            if start >= left and end <= right:
                i = int(axis.searchsorted(start))
                j = int(axis.searchsorted(end))
                require_ok(j-i == int((end-start)/pd.Timedelta(hours=1)),
                           f'Tam {interval} penceresinde saat sayisi uyusmadi: {start}')
                windows.append((part, start, end, i, j))
                break
    return windows


def mask_3lag(obs):
    ok = obs.copy()
    for lag in LAGS_HOUR:
        lagged = np.zeros(len(obs), dtype=bool)
        lagged[lag:] = obs[:-lag]
        ok &= lagged
    return ok


def mask_168_contiguous(obs):
    # Hedef saat t ve onceki 168 saatin TAMAMI var.
    out = np.zeros(len(obs), dtype=bool)
    cs = np.r_[0, np.cumsum(obs.astype(np.int8), dtype=np.int64)]
    ii = np.arange(168, len(obs), dtype=np.int64)
    out[ii] = (cs[ii+1]-cs[ii-168] == 169)
    return out


def clean_pretest(raw, limit):
    # Kayitlari sadece TRAIN+VALID araliginda sayisallastir.
    rid = pd.to_numeric(raw['id_time'], errors='coerce')
    good_id = rid.notna() & np.isfinite(rid.to_numpy(dtype=float))
    good_id &= (rid >= 0) & (rid % 1 == 0)
    before_test = good_id & (rid < limit)
    ids = rid.loc[before_test].astype('int64')
    vals = pd.to_numeric(raw.loc[before_test, 'n_flows'], errors='coerce').to_numpy(dtype=float)
    duplicates = ids.duplicated(keep=False).to_numpy()
    finite = np.isfinite(vals)
    nonnegative = vals >= 0
    integerlike = np.isclose(vals, np.round(vals), atol=1e-6, rtol=0)
    valid = (~duplicates) & finite & nonnegative & integerlike
    obs = np.zeros(limit, dtype=bool)
    yy = np.full(limit, np.nan, dtype=float)
    good_ids = ids.to_numpy(dtype='int64')[valid]
    obs[good_ids] = True
    yy[good_ids] = vals[valid]
    qc = {
        'ham_id_gecersiz_satir_tum_dosyadaki': int((~good_id).sum()),
        'train_valid_tekrarli_saat_satiri': int(duplicates.sum()),
        'train_valid_sayisal_olmayan_ve_sonsuz': int((~finite).sum()),
        'train_valid_negatif': int((finite & ~nonnegative).sum()),
        'train_valid_kesirli': int((finite & nonnegative & ~integerlike).sum()),
        'train_valid_gercek_sifir': int(np.count_nonzero((vals == 0) & valid)),
        'train_valid_eksik_veya_gecersiz_saat': int(limit - obs.sum()),
    }
    return obs, yy, qc


def contiguous_aggregation(obs, yy, windows):
    counts = np.r_[0, np.cumsum(obs.astype(np.int8), dtype=np.int64)]
    sums = np.r_[0.0, np.nancumsum(yy)]
    out = []
    for part, start, end, i, j in windows:
        size = j-i
        present = int(counts[j]-counts[i])
        full = present == size
        total = float(sums[j]-sums[i]) if full else np.nan
        out.append({
            'donem': part,
            'baslangic_utc': start.isoformat(),
            'bitis_utc_haric': end.isoformat(),
            'takvim_saati': size,
            'gozlenen_saat': present,
            'eksik_saat': int(size-present),
            'tam_pencere': bool(full),
            'akim_toplami_yalnizca_tamsa': total,
            'ortalama_saatlik_akis_yalnizca_tamsa': total/size if full else np.nan,
        })
    return out


def supervised_counts(items, period, lags):
    # LAG mutlaka GERCEK takvim farki olmali. Egitim/dogrulama sinirindaki
    # parcali hafta/ay atlandiginda liste indeksini kaydirmak veri hatasidir.
    starts = {pd.Timestamp(x['baslangic_utc']): x for x in items}
    totals = {'egitim': 0, 'dogrulama': 0}
    for item in items:
        if not item['tam_pencere']:
            continue
        current = pd.Timestamp(item['baslangic_utc'])
        ok = True
        for lag in lags:
            prev = (current - pd.Timedelta(weeks=lag) if period == 'week'
                    else current - pd.DateOffset(months=lag))
            old = starts.get(prev)
            if old is None or not old['tam_pencere']:
                ok = False
                break
        if ok:
            totals[item['donem']] += 1
    return totals


def save_tsv(df, name, output):
    file = output/name
    df.to_csv(file, sep='\t', index=False, encoding='utf-8-sig', float_format='%.8g')
    print('Kaydedildi:', file.name, '| satir:', len(df))


def main():
    require_ok(ARCHIVE.is_file(), f'Veri arsivi bulunamadi: {ARCHIVE}')
    require_ok(tarfile.is_tarfile(ARCHIVE), f'Gecersiz tar.gz: {ARCHIVE}')
    axis = get_axis()
    i_train = int(axis.searchsorted(TRAIN_END))
    i_valid = int(axis.searchsorted(VALID_END))
    i_old = int(axis.searchsorted(HISTORICAL_FIRST_YEAR))
    require_ok((i_train, i_valid, i_old) == (15144, 17544, 8784),
               'Kronolojik bolunme beklenen id_time ile uyusmadi.')
    limits = {
        'egitim': (FIRST, TRAIN_END),
        'dogrulama': (TRAIN_END, VALID_END),
    }
    weeks = calendar_windows(axis, 'week', limits)
    months = calendar_windows(axis, 'month', limits)

    print('='*76)
    print('DENEY 47.1 | SAAT-HAFTA-AY UYGUNLUK VE UC PARCALI ZAMAN BOLUNMESI')
    print('MODEL EGITIMI YOK | KURUM SECIMI YOK | VERI DUZELTME YOK')
    print('HAM TEST DEGERLERI ANALIZE KATILMAZ; TEST DONEMI AYRILDI.')
    print(f'Egitim: {FIRST} .. {TRAIN_END} (bitis haric), saat={i_train}')
    print(f'Dogrulama: {TRAIN_END} .. {VALID_END} (bitis haric), saat={i_valid-i_train}')
    print(f'Tarihsel test: {VALID_END} .. {TEST_END} (bitis haric), saat={N_HOURS-i_valid}')
    print('NOT: Eski 39 testinin sonuclari onceden goruldugu icin yeni calismada')
    print('bu ucuncu parca hic gorulmemis test gibi sunulamaz.')
    print('='*76)

    institution_rows = []
    interval_rows = []
    week_feature_rows = []
    month_feature_rows = []
    member_re = re.compile(r'^institutions/agg_1_hour/(\d+)\.csv$')
    seen = set()
    with tarfile.open(ARCHIVE, 'r|gz') as tf:
        for member in tf:
            if not member.isfile():
                continue
            m = member_re.match(member.name.replace('\\','/'))
            if m is None:
                continue
            inst = int(m.group(1))
            require_ok(inst not in seen, f'Tekrarlanan kurum dosyasi: {inst}')
            seen.add(inst)
            with tf.extractfile(member) as f:
                raw = pd.read_csv(io.BytesIO(f.read()), dtype=str,
                                  usecols=['id_time', 'n_flows'])
            obs, yy, qc = clean_pretest(raw, i_valid)
            masks = {'uc_gecikme': mask_3lag(obs),
                     '168_saat_kesintisiz': mask_168_contiguous(obs)}
            wk = contiguous_aggregation(obs, yy, weeks)
            mo = contiguous_aggregation(obs, yy, months)
            wkcounts = supervised_counts(wk, 'week', WEEK_LAGS)
            mocounts = supervised_counts(mo, 'month', MONTH_LAGS)

            count_initial = int(obs[:i_old].sum())
            coverage_initial = float(count_initial / i_old)
            historical_cohort = (coverage_initial >= HISTORICAL_MIN_COVERAGE
                                 and int(masks['uc_gecikme'][:i_old].sum()) >= HISTORICAL_MIN_LAG_SAMPLES)
            out_row = {
                'kurum_id': inst,
                'ilk_yil_kapsam_orani': round(coverage_initial, 8),
                'ilk_yil_uc_gecikmeli_ornek': int(masks['uc_gecikme'][:i_old].sum()),
                'eski_276_kohort_kuralina_uygun': bool(historical_cohort),
                **qc,
            }
            for part, left, right in [('egitim',0,i_train), ('dogrulama',i_train,i_valid)]:
                out_row[f'{part}_gozlenen_saat'] = int(obs[left:right].sum())
                out_row[f'{part}_uc_gecikme_ornegi'] = int(masks['uc_gecikme'][left:right].sum())
                out_row[f'{part}_168_saat_kesintisiz_ornek'] = int(masks['168_saat_kesintisiz'][left:right].sum())
                pw = [x for x in wk if x['donem']==part]
                pm = [x for x in mo if x['donem']==part]
                out_row[f'{part}_tam_hafta_sayisi'] = sum(x['tam_pencere'] for x in pw)
                out_row[f'{part}_tam_ay_sayisi'] = sum(x['tam_pencere'] for x in pm)
                out_row[f'{part}_haftalik_lag_1_2_4_ornek'] = wkcounts[part]
                out_row[f'{part}_aylik_lag_1_2_3_ornek'] = mocounts[part]
                interval_rows.extend([
                    {'kurum_id':inst,'donem':part,'olcek':'saat',
                     'takvim_penceresi':right-left,'tam_pencere':int(obs[left:right].sum()),
                     'gecerli_model_ornegi':int(masks['uc_gecikme'][left:right].sum()),
                     'ortak_model_kurali':'t-1, t-24, t-168'},
                    {'kurum_id':inst,'donem':part,'olcek':'hafta',
                     'takvim_penceresi':len(pw),'tam_pencere':sum(x['tam_pencere'] for x in pw),
                     'gecerli_model_ornegi':wkcounts[part],
                     'ortak_model_kurali':'Onceki 1,2,4 TAM hafta (ONERI; kilitlenmedi)'},
                    {'kurum_id':inst,'donem':part,'olcek':'ay',
                     'takvim_penceresi':len(pm),'tam_pencere':sum(x['tam_pencere'] for x in pm),
                     'gecerli_model_ornegi':mocounts[part],
                     'ortak_model_kurali':'Onceki 1,2,3 TAM ay (ONERI; kilitlenmedi)'},
                ])
            if historical_cohort:
                # Ayrintili takvim raporu yalniz eski kurala gore ADAY kurumlar icin.
                # Kurumlar nihai olarak secilmedi.
                week_feature_rows.extend([{'kurum_id':inst, **x} for x in wk])
                month_feature_rows.extend([{'kurum_id':inst, **x} for x in mo])
            institution_rows.append(out_row)
            if len(seen)%25==0:
                print('Denetlenen kurum:', len(seen), '/', N_INSTITUTIONS)
    require_ok(len(seen)==N_INSTITUTIONS,
               f'285 kurum bekleniyordu; bulunan {len(seen)}')
    cohort = pd.DataFrame(institution_rows).sort_values('kurum_id').reset_index(drop=True)
    tab = pd.DataFrame(interval_rows)
    weekly = pd.DataFrame(week_feature_rows)
    monthly = pd.DataFrame(month_feature_rows)

    candidates = cohort.loc[cohort['eski_276_kohort_kuralina_uygun']]
    candidate_summary = {}
    for scale, feat in [('saat','uc_gecikme_ornegi'),('hafta','haftalik_lag_1_2_4_ornek'),('ay','aylik_lag_1_2_3_ornek')]:
        for part in ('egitim','dogrulama'):
            col = f'{part}_{feat}'
            candidate_summary[f'{part}_{scale}_model_ornek_kurum_medyan'] = float(candidates[col].median()) if len(candidates) else None
            candidate_summary[f'{part}_{scale}_sifir_ornekli_kurum'] = int((candidates[col]==0).sum())

    now = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    OUT = REPORT_ROOT/f'47_01_{now}'
    OUT.mkdir(parents=True,exist_ok=False)
    save_tsv(cohort, '47_01_Kurum_Denetime_Dayali_Ozet.tsv', OUT)
    save_tsv(tab, '47_01_Kurum_Donem_Olcek_Karsilastirmasi.tsv', OUT)
    save_tsv(weekly, '47_01_Tam_Haftalar_Sadece_Onceki_276_Kuralina_Uyan_Adaylar.tsv', OUT)
    save_tsv(monthly, '47_01_Tam_Aylar_Sadece_Onceki_276_Kuralina_Uyan_Adaylar.tsv', OUT)

    summary = {
        'kapsam': 'Yalniz veri kalite denetimi, model egitimi YOK',
        'ham_veri': str(ARCHIVE),
        'ham_dosya_boyut_bayt': ARCHIVE.stat().st_size,
        'kod_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'python': platform.python_version(),
        'pandas': pd.__version__, 'numpy': np.__version__,
        'toplam_kurum': int(len(cohort)),
        'eski_kurala_uyan_aday': int(len(candidates)),
        'eski_276_kurali': 'Ilk yil >= %90 gecerli saat ve >=500 uc-lag ornegi; yeni kurum karari DEGIL',
        'train': {'baslangic':str(FIRST),'bitis_haric':str(TRAIN_END),'saat':i_train},
        'validation': {'baslangic':str(TRAIN_END),'bitis_haric':str(VALID_END),'saat':i_valid-i_train},
        'historical_test': {'baslangic':str(VALID_END),'bitis_haric':str(TEST_END),'saat':N_HOURS-i_valid,
                            'test_degerleri_incelendi':False,'yeni_kor_bagimsiz_test_sayilamaz':True},
        'takvim_tam_pencere': {part: {'hafta':sum(x[0]==part for x in weeks),
                                      'ay':sum(x[0]==part for x in months)}
                                 for part in ('egitim','dogrulama')},
        'eski_adaylar_icin_model_ornegi':candidate_summary,
        'toplam_kalite_sorunlari': {c:int(cohort[c].sum()) for c in
                                  ['train_valid_tekrarli_saat_satiri','train_valid_sayisal_olmayan_ve_sonsuz',
                                   'train_valid_negatif','train_valid_kesirli']},
        'karar_bekliyor': [
            'Kurum kohortu: onceki 276 adayi korunacak mi yoksa yeni train-only esik mi?',
            'Tam hafta/ay disinda eksik gozlem icin YENI bir kural gerekecek mi?',
            'Haftalik/aylik gecikme ozellikleri ve en az egitim ornegi esikleri',
            'Ayni baslangic aninda haftalik/aylik tahmin: saatlik model REKURSIF ileri tahmin',
            'Aylik duzeyde az egitim ornegi varsa hangi modelin uygulanabilir oldugu',
        ],
        'veri_degistirildi': False,'model_egitildi': False,'otomatik_asama_gecisi':False,
    }
    (OUT/'47_01_Ozet_ve_Onay_Gerektiren_Kararlar.json').write_text(
        json.dumps(summary,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print('\n=== UYGUNLUK OZETI ===')
    print('Eski kurala gore aday:',len(candidates),'/',len(cohort))
    print('Takvimde tam hafta/ay sayilari:',summary['takvim_tam_pencere'])
    print('Eski aday kurumlarda model kurali uygun ornek medyanlari:')
    for key,value in candidate_summary.items():
        print('  ',key,':',value)
    print('Toplam kalite sorunlari:',summary['toplam_kalite_sorunlari'])
    print('\n=== YONTEMSEL NOT ===')
    print('Haftalik/aylik tahmin hedefi: TAM takvim penceresinde ortalama saatlik n_flows.')
    print('Eksik saat bulunan haftalar/aylar simdilik degerlendirme DISI; veri doldurulmaz.')
    print('Saatlik modelin gelecekteki 168 saati/aylik saatleri tahmini REKURSIF olmalidir.')
    print('Dogru karsilastirma icin haftanin/ayin icindeki gercek degerler saate modele verilmez.')
    print('Egitimde 20 kadar tam takvim ayi bulunabilir; aylik HGB/LSTM/GRU icin yetersizlik riski vardir.')
    print('Bu asamada veri bolunmesi ve kurum karari kilitlenmedi: ONAY GEREKIR.')
    print('Cikti klasoru:',OUT)
    print('47.1 DENETIM TAMAMLANDI; 47.2 ICIN ARASTIRMACI ONAYI BEKLENIYOR.')


if __name__=='__main__':
    main()
