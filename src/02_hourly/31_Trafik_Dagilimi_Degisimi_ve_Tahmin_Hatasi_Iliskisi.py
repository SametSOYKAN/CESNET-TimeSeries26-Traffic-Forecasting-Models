# -*- coding: utf-8 -*-
"""31 - CESNET-TimeSeries26: dagilim degisimi / tahmin hatasi iliskisi.

30. asamadaki AYNI kurum-ay ve AYNI tahmin-uygun saatleri kullanir.
Ilk egitim: 2023-10-09 -- 2024-10-08 (UTC).
Gelistirme-ici ileri gozlem: 2024-10-09 -- 2025-10-08 (UTC).
Test baslangici: 2025-10-09; test n_flows RAM'e ALINMAZ.

Dagilim olculeri: 1) ham log1p(n_flows), 2) ilk egitim yilindan
ogrenilen UTC hafta-saati medyani cikarilmis log1p(n_flows).
Iki pencere: sabit ilk-yil referansi ve ardısik onceki ay (ay>=2).
Olcek: ilk yil hafta-saati kalintisinin IQR'i (min 0.1 log birimi).
KS etkisi ve normalized Wasserstein (p degeri/otomatik alarm YOK).
Bunlar marjinal dagilim degisim gostergeleridir: P(Y|X) drifti DEGIL.

Veri sızıntı korumaları:
- Kurumlar 30. asamanin ILK YIL temelli aday listesinden alinır.
- Hata degerleri 30. asamada kaydedilmis RAPORLARDAN okunur.
- Ilk-yil haftalik profilini hesaplarken sonraki donem verilmez.
- 30. asamadaki ortak lag uygunluk maskesi kullanilir.
- Eksik saatler asla sifira doldurulmaz.
- Sonraki aylar yalnizca RETROSPEKTIF olarak incelenir; gelecekteki
  degerleri kullanarak gercek-zamanli drift alarmi verildigi iddia edilmez.
"""
from __future__ import annotations

import io
import json
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance, spearmanr

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
OUT = ROOT / '03_Deneyler'
REPORT30 = OUT / '30_Model_Yasi_ve_Yeniden_Egitim_Protokolu.json'
COHORT30 = OUT / '30_Ilk_Yil_Egitim_Kapsami_ve_Adaylar.tsv'
MONTHLY30 = OUT / '30_Kurum_Ay_Model_Yasi_Metrikleri.tsv'

FIRST = pd.Timestamp('2023-10-09T00:00:00Z')
INITIAL_END = pd.Timestamp('2024-10-09T00:00:00Z')
TEST_START = pd.Timestamp('2025-10-09T00:00:00Z')
ALL_HOURS = 23902
EXPECTED_INST = 285
LAGS = (1, 24, 168)
MIN_MONTH_SAMPLES = 100  # stage30 ile bire bir
SCALE_FLOOR = 0.1  # log1p birimi; normalize edici sayisal guvence

for p in (ARCHIVE, REPORT30, COHORT30, MONTHLY30):
    if not p.is_file():
        raise FileNotFoundError(f'31. asama icin gerekli dosya bulunamadi: {p}')

proto = json.loads(REPORT30.read_text(encoding='utf-8'))
if proto.get('ana_test_kullanildi') or proto['ilk_egitim_kesimi_haric_utc'] != str(INITIAL_END):
    raise RuntimeError('30. asama protokolu beklenen sinirlarda degil')
if proto['degerlendirme_bitis_haric_utc'] != str(TEST_START) or proto['min_aylik_karsilastirma_ornegi'] != MIN_MONTH_SAMPLES:
    raise RuntimeError('30. asama aylik karsilastirma sinirlari eslesmedi')
cohort = pd.read_csv(COHORT30, sep='\t', encoding='utf-8-sig')
monthly = pd.read_csv(MONTHLY30, sep='\t', encoding='utf-8-sig')
needed_month = {'kurum_id', 'ay_sira', 'strateji', 'ortak_ornek', 'smape_yuzde', 'wape_yuzde'}
if not needed_month.issubset(monthly.columns):
    raise RuntimeError(f'30 aylik rapor kolonlari eksik: {needed_month - set(monthly.columns)}')
if not {'kurum_id', 'ilk_egitim_bilgisiyle_aday'}.issubset(cohort.columns):
    raise RuntimeError('30 aday kurum raporu kolonlari eksik')
candidate_ids = set(cohort.loc[cohort['ilk_egitim_bilgisiyle_aday'].astype(str).str.lower().isin(('true','1')), 'kurum_id'].astype(int))
if len(candidate_ids) != int(proto['ilk_yil_egitimle_aday_kurum']):
    raise RuntimeError('Aday kurum sayisi 30. asama ile uyusmuyor')
errors30 = monthly[monthly['strateji'].eq('ridge_sabit_eski')][['kurum_id','ay_sira','ortak_ornek','smape_yuzde','wape_yuzde']].copy()
if errors30.duplicated(['kurum_id','ay_sira']).any():
    raise RuntimeError('30 Ridge kurum-ay kayitlari tekrarlaniyor')
error_keys = set(map(tuple, errors30[['kurum_id','ay_sira']].to_numpy(dtype=int)))

# Zaman indeksi 30. asama ile bire bir; tarihler haftalik profil icin kullanilir.
with tarfile.open(ARCHIVE, mode='r|gz') as arc:
    axis = None
    for member in arc:
        if member.name.replace('\\','/') == 'institutions/times/times_1_hour.csv':
            with arc.extractfile(member) as fh:
                axis = pd.read_csv(io.BytesIO(fh.read()))
            break
if axis is None or len(axis) != ALL_HOURS or not np.array_equal(axis['id_time'].to_numpy(), np.arange(ALL_HOURS)):
    raise RuntimeError('Orijinal saatlik zaman ekseni dogrulanamadi')
when = pd.DatetimeIndex(pd.to_datetime(axis['time'], utc=True, errors='raise'))
if not when.equals(pd.date_range(FIRST, periods=ALL_HOURS, freq='h')):
    raise RuntimeError('UTC saatlik eksen beklenenle uyusmuyor')
initial_idx = int(np.searchsorted(when.asi8, INITIAL_END.value))
test_idx = int(np.searchsorted(when.asi8, TEST_START.value))
if (initial_idx, test_idx) != (8784,17544):
    raise RuntimeError('30. asama ile indeks uyusmazligi')
month_bounds = [INITIAL_END + pd.DateOffset(months=j) for j in range(13)]
if month_bounds[-1] != TEST_START:
    raise RuntimeError('Ay sonu farkli')
month_idx = [int(np.searchsorted(when.asi8, v.value)) for v in month_bounds]
# UTC: Pazartesi 00=0, Pazar 23=167.
weekhour = np.asarray(when[:test_idx].dayofweek, dtype=int) * 24 + np.asarray(when[:test_idx].hour, dtype=int)

print('=' * 78)
print('31 - CESNET / TRAFIK DAGILIMI DEGISIMI VE SABIT RIDGE HATASI ILISKISI')
print('30. asamadaki AYNI kurum-aylar / ortak lag maskesi; sadece gelistirme.')
print('Hedef: n_flows; ham log1p ve ilk yil hafta-saati kalintisi.')
print('TEST VERISI YOK. YENI MODEL YOK. ISTATISTIKSEL ANLAMLILIK IDDIASI YOK.')
print('=' * 78)

def distances(a, b, scale):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) < MIN_MONTH_SAMPLES or len(b) < MIN_MONTH_SAMPLES:
        return (np.nan, np.nan)
    # KS p-degeri kasitli olarak kullanilmiyor; seri otokorelasyonu var.
    ks_d = float(ks_2samp(a, b, alternative='two-sided', method='asymp').statistic)
    wd = float(wasserstein_distance(a, b) / scale)
    return ks_d, wd

records = []
seen = set()
started = time.perf_counter()
with tarfile.open(ARCHIVE, mode='r|gz') as arc:
    for member in arc:
        name = member.name.replace('\\','/')
        if not (member.isfile() and name.startswith('institutions/agg_1_hour/') and name.endswith('.csv')):
            continue
        raw_id = Path(name).stem
        if not raw_id.isdigit():
            raise RuntimeError(f'Beklenmeyen kurum adi {name}')
        kid = int(raw_id)
        if kid in seen:
            raise RuntimeError(f'Tekrarli kurum ID: {kid}')
        seen.add(kid)
        if kid not in candidate_ids:
            if len(seen) % 50 == 0:
                print('Taranan kurum:', len(seen))
            continue
        with arc.extractfile(member) as fh:
            df = pd.read_csv(io.BytesIO(fh.read()), usecols=['id_time','n_flows'])
        idx = pd.to_numeric(df['id_time'], errors='raise').to_numpy(dtype=np.int64)
        val = pd.to_numeric(df['n_flows'], errors='raise').to_numpy(dtype=np.float64)
        if len(idx) != len(np.unique(idx)) or not ((idx >= 0) & (idx < ALL_HOURS)).all():
            raise RuntimeError(f'{kid}: id_time hatali')
        if not np.isfinite(val).all() or (val < 0).any():
            raise RuntimeError(f'{kid}: n_flows hatali')
        keep = idx < test_idx
        series = np.full(test_idx, np.nan, dtype=float)
        series[idx[keep]] = val[keep]
        available = np.isfinite(series)
        for lag in LAGS:
            lagmask = np.zeros(test_idx, dtype=bool)
            lagmask[lag:] = np.isfinite(series[:-lag])
            available &= lagmask
        initial_mask = available[:initial_idx]
        train_log = np.log1p(series[:initial_idx][initial_mask])
        train_hour = weekhour[:initial_idx][initial_mask]
        if len(train_log) < 500:
            raise RuntimeError(f'{kid}: 30. asamada adayken egitim yetersiz')
        # Her hafta saati icin YALNIZ ilk egitim donemindeki medyan.
        profiles = np.full(168, np.nan, dtype=float)
        for h in range(168):
            part = train_log[train_hour == h]
            if len(part):
                profiles[h] = np.median(part)
        if not np.isfinite(profiles).all():
            raise RuntimeError(f'{kid}: egitim hafta-saat profili eksik; veri doldurulmaz')
        train_resid = train_log - profiles[train_hour]
        scale = max(float(np.percentile(train_resid,75)-np.percentile(train_resid,25)), SCALE_FLOOR)
        all_months = {}
        for m in range(1, 13):
            beg, end = month_idx[m-1], month_idx[m]
            good_idx = np.flatnonzero(available[beg:end]) + beg
            if len(good_idx) < MIN_MONTH_SAMPLES:
                if (kid,m) in error_keys:
                    raise RuntimeError(f'{kid} ay {m}: 30 raporu varken 31 ay yetersiz')
                continue
            if (kid,m) not in error_keys:
                raise RuntimeError(f'{kid} ay {m}: 30 raporunda var olmayan uygun ay')
            z = np.log1p(series[good_idx])
            resid = z - profiles[weekhour[good_idx]]
            all_months[m] = (z, resid, len(good_idx))
        for m, (z, resid, n) in all_months.items():
            ks_train_raw, w_train_raw = distances(train_log, z, scale)
            ks_train_res, w_train_res = distances(train_resid, resid, scale)
            if m-1 in all_months:
                prev_z, prev_res, _ = all_months[m-1]
                ks_prev_raw, w_prev_raw = distances(prev_z, z, scale)
                ks_prev_res, w_prev_res = distances(prev_res, resid, scale)
            else:
                ks_prev_raw = w_prev_raw = ks_prev_res = w_prev_res = np.nan
            records.append(dict(kurum_id=kid, ay_sira=m, ortak_ornek=n,
                ilk_yil_haftalik_log_iqr_olcek=scale,
                ks_ilk_yil_ham=ks_train_raw, w1_ilk_yil_ham_normalize=w_train_raw,
                ks_ilk_yil_haftalik_duzeltilmis=ks_train_res,
                w1_ilk_yil_haftalik_duzeltilmis_normalize=w_train_res,
                ks_onceki_ay_ham=ks_prev_raw, w1_onceki_ay_ham_normalize=w_prev_raw,
                ks_onceki_ay_haftalik_duzeltilmis=ks_prev_res,
                w1_onceki_ay_haftalik_duzeltilmis_normalize=w_prev_res,
                medyan_log_trafik=float(np.median(z)),
                medyan_ilk_yila_gore_haftalik_kalinti=float(np.median(resid)),
                ))
        if len(seen) % 50 == 0:
            print('Taranan kurum:', len(seen))

if len(seen) != EXPECTED_INST:
    raise RuntimeError(f'Arsivde {len(seen)} kurum bulundu, {EXPECTED_INST} bekleniyor')
shift = pd.DataFrame.from_records(records)
if shift.empty or shift.duplicated(['kurum_id','ay_sira']).any():
    raise RuntimeError('Dagilim raporu bos veya tekrarlanmis')
merged = errors30.merge(shift, on=['kurum_id','ay_sira','ortak_ornek'], how='outer', validate='one_to_one', indicator=True)
if not merged['_merge'].eq('both').all() or len(merged) != len(errors30):
    bad = merged.loc[merged['_merge'].ne('both'), ['kurum_id','ay_sira','_merge']]
    raise RuntimeError(f'30. asama ile eslesme hatasi:\n{bad.head(8)}')
merged.drop(columns=['_merge'], inplace=True)
merged.sort_values(['kurum_id','ay_sira'], inplace=True)
merged.rename(columns={'smape_yuzde':'sabit_ridge_smape_yuzde', 'wape_yuzde':'sabit_ridge_wape_yuzde'}, inplace=True)
merged['sabit_ridge_smape_aylik_fark'] = merged.groupby('kurum_id')['sabit_ridge_smape_yuzde'].diff()
# Ardısik iki ay varsa ay-ay hata farki anlamlidir; arada kayip ay varsa NaN.
prior_m = merged.groupby('kurum_id')['ay_sira'].shift()
merged.loc[merged['ay_sira'] - prior_m != 1, 'sabit_ridge_smape_aylik_fark'] = np.nan

wname='w1_onceki_ay_haftalik_duzeltilmis_normalize'
per_month=[]
for m, g in merged.groupby('ay_sira', sort=True):
    valid = g[[wname,'sabit_ridge_smape_aylik_fark']].dropna()
    rho = float(spearmanr(valid[wname], valid['sabit_ridge_smape_aylik_fark']).statistic) if len(valid)>10 and valid[wname].nunique()>1 and valid['sabit_ridge_smape_aylik_fark'].nunique()>1 else np.nan
    per_month.append(dict(ay_sira=int(m), kurum=int(len(g)),
        smape_kurum_medyan=float(g['sabit_ridge_smape_yuzde'].median()),
        ilk_yila_w1_duzeltilmis_medyan=float(g['w1_ilk_yil_haftalik_duzeltilmis_normalize'].median()),
        onceki_aya_w1_duzeltilmis_medyan=float(g[wname].median()) if g[wname].notna().any() else np.nan,
        onceki_ay_hata_farki_olan_kurum=int(len(valid)),
        bu_ay_kurumlar_arasi_spearman_rho=float(rho) if np.isfinite(rho) else np.nan,
        ))
monthly_overview=pd.DataFrame(per_month)

# Kurum ici: 11 ardısik aylik delta; en az 6 eslesik ay olmadan rho raporlanmaz.
by_inst=[]
for kid, g in merged.groupby('kurum_id', sort=True):
    g=g[[wname, 'sabit_ridge_smape_aylik_fark']].dropna()
    rho=np.nan
    if len(g)>=6 and g[wname].nunique()>1 and g['sabit_ridge_smape_aylik_fark'].nunique()>1:
        rho=float(spearmanr(g[wname],g['sabit_ridge_smape_aylik_fark']).statistic)
    by_inst.append(dict(kurum_id=int(kid), ardısik_ay_cifti=int(len(g)),
                        kurum_ici_spearman_rho=rho))
inst=pd.DataFrame(by_inst)
valid_inst=inst['kurum_ici_spearman_rho'].dropna()
# Buyuk driftin hatada bozulma ile ortaklasmasi: sadece BESLEYICI tanimlayici ozet.
valid_pairs=merged[[wname,'sabit_ridge_smape_aylik_fark']].dropna().copy()
q25,q75=valid_pairs[wname].quantile([0.25,0.75]).tolist()
low=valid_pairs.loc[valid_pairs[wname]<=q25,'sabit_ridge_smape_aylik_fark']
high=valid_pairs.loc[valid_pairs[wname]>=q75,'sabit_ridge_smape_aylik_fark']

outputs={
    '31_Kurum_Ay_Dagilim_Ve_Tahmin_Hatasi.tsv':merged,
    '31_Aylik_Dagilim_Ve_Hata_Ozeti.tsv':monthly_overview,
    '31_Kurum_Ici_Degisim_Hata_Iliskisi.tsv':inst,
}
OUT.mkdir(parents=True,exist_ok=True)
for name, table in outputs.items():
    filepath=OUT/name
    table.to_csv(filepath,sep='\t',index=False,encoding='utf-8-sig',float_format='%.8f')
    print(f'Kaydedildi: {filepath} | satir: {len(table)}')

summary={
 'asama':31,
 'hedef':'n_flows',
 'ilk_egitim_bitis_haric_utc':str(INITIAL_END),
 'gelistirme_degerlendirme_bitis_haric_utc':str(TEST_START),
 'model':'30. asamanin sabit Ridge SMAPE/WAPE kayitlari; yeniden egitim YOK',
 'gosterge':'KS istatistigi ve ilk-yil IQR ile normalize birinci Wasserstein',
 'haftalik_duzeltme':'yalniz ilk egitim yilinin UTC hafta-saat medyani (168 profil)',
 'haftalik_duzeltme_yillik_mevsimselligi_gidermiyor':True,
 'kurum_ilk_yila_gore_aday_sayisi':len(candidate_ids),
 'kurum_eslesen':int(merged['kurum_id'].nunique()),
 'kurum_ay_eslesen':int(len(merged)),
 'onceki_ay_ve_hata_farki_eslesen':int(len(valid_pairs)),
 'kurum_ici_rho_hesaplanan':int(len(valid_inst)),
 'kurum_ici_rho_medyan':float(valid_inst.median()) if len(valid_inst) else None,
 'w1_onceki_ay_duzeltilmis_q25':float(q25),
 'w1_onceki_ay_duzeltilmis_q75':float(q75),
 'kucuk_drift_grubu_smape_aylik_fark_medyan':float(low.median()),
 'buyuk_drift_grubu_smape_aylik_fark_medyan':float(high.median()),
 'kisitlar':[
  'Marjinal P(Y) degisimi ile concept drift P(Y|X) esit degildir.',
  'KS istatistigi etkidir; otokorelasyon nedeniyle klasik p-degeri raporlanmaz.',
  'Wasserstein mesafesi seviye ve yayilim degisimini olcer; alarm esigi veya anlamlilik testi degildir.',
  'Ay uzunluklari degisir; eksik gozlemler ve yillik donemsellik karsilastirmayi etkileyebilir.',
  'Kurum ici ve aylik korelasyonlar betimseldir, kurumlar/aylar bagimsiz kabul edilmez.',
  'Nedensellik, gercek-zamanli drift tespiti ve yeniden egitim ihtiyaci kanitlanmaz.',
  'Zaman indeksleri 30. asama ile aynidir; test doneminden hedef okunmaz.',
 ]
}
jsonfile=OUT/'31_Dagilim_Degisimi_Deney_Protokolu_ve_Ozet.json'
jsonfile.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print('Kaydedildi:',jsonfile)
print('\n=== 30. ASAMA ILE BIREBIR ORNEK ESLESMESI ===')
print(f"Kurum: {summary['kurum_eslesen']} | Kurum-ay: {summary['kurum_ay_eslesen']} | Aylik fark ciftleri: {len(valid_pairs)}")
print('\n=== AYLIK DAGILIM / SABIT RIDGE HATA OZETI ===')
print(monthly_overview.round(4).to_string(index=False))
print('\n=== KURUM ICINDE DEGİSIM MESAFESI ve HATA FARKI ===')
print('Kurum ici rho hesaplanan:',len(valid_inst),'| Medyan rho:',round(float(valid_inst.median()),4) if len(valid_inst) else 'YOK')
print('Pozitif rho:',int((valid_inst>0).sum()),'| Negatif rho:',int((valid_inst<0).sum()))
print('Dusuk W1 (alt %25) hata farki medyan:',round(float(low.median()),4))
print('Yuksek W1 (ust %25) hata farki medyan:',round(float(high.median()),4))
print('\n=== GUVENCELER ===')
print('Test verisi: HAYIR | Yeni model egitimi: HAYIR | Eksik saat=0: HAYIR')
print('Bu bulgular marjinal dagilim farkidir; concept driftin nedensel kaniti DEGILDIR.')
print('31 TAMAMLANDI.')
