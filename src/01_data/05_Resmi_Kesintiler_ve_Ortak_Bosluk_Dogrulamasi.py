# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26: resmî kesintiler ile ortak kurum boşluklarının kontrolü.
Ham veri yalnızca okunur; çıktılar 01_Veri_Analizi klasörüne yazılır.
Python 3.10+ ve Google Colab (pandas, numpy).
"""
from pathlib import Path
from datetime import datetime, timezone
import csv
import io
import json
import tarfile
import sys
import pandas as pd
import numpy as np

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
RAW = ROOT / 'CESNET-TimeSeries26'
OUT = ROOT / '01_Veri_Analizi'
ARCHIVE = RAW / 'institutions.tar.gz'
OUTAGES = RAW / 'outages.csv'
OUT.mkdir(parents=True, exist_ok=True)

print('=' * 76)
print('05 - RESMI KESINTILER ILE 451 ORTAK KAYITSIZ SAATIN KARSILASTIRILMASI')
print('Ham veri salt okunur; yeni tablo ve raporlar 01_Veri_Analizi altina yazilir.')
print('=' * 76)
if not ARCHIVE.is_file() or not OUTAGES.is_file():
    raise FileNotFoundError('institutions.tar.gz veya outages.csv bulunamadi.')

# Sıkıştırılmış arşivi ardışık oku. CSV üyelerinin metnini tek tek al; bütünü çıkarma.
time_df = None
ids = []
series = {}
with tarfile.open(ARCHIVE, mode='r|gz') as tf:
    for m in tf:
        if not m.isfile():
            continue
        nm = m.name
        is_time = nm == 'institutions/times/times_1_hour.csv'
        is_ids = nm == 'institutions/identifiers.csv'
        is_hour_csv = nm.startswith('institutions/agg_1_hour/') and nm.endswith('.csv')
        if not (is_time or is_ids or is_hour_csv):
            continue
        stream = tf.extractfile(m)
        if stream is None:
            continue
        with stream:
            content = stream.read()
        # Bu dosyalar tek tek birkaç MB'dir; BytesIO seekable olduğu için Python 3.13 uyumlu.
        if is_time:
            time_df = pd.read_csv(io.BytesIO(content))
        elif is_ids:
            id_df = pd.read_csv(io.BytesIO(content))
            ids = id_df['id_institution'].astype(int).tolist()
        elif is_hour_csv:
            inst = int(Path(nm).stem)
            part = pd.read_csv(io.BytesIO(content), usecols=['id_time'])
            series[inst] = part['id_time'].to_numpy(dtype=np.int64)
            if len(series) % 50 == 0:
                print('Okunan kurum:', len(series))

if time_df is None or not ids:
    raise ValueError('Arsivde zaman indeksi veya kurum kimlik listesi bulunamadi.')
if not {'id_time', 'time'}.issubset(time_df.columns):
    raise ValueError(f'Beklenmeyen zaman haritasi sutunlari: {time_df.columns.tolist()}')
if set(series) != set(ids):
    raise ValueError(f'Kurum kimlikleri uyusmuyor; kayit={len(series)}, ids={len(ids)}')
if time_df['id_time'].duplicated().any():
    raise ValueError('Referans zaman indeksinde tekrar eden id_time var.')

time_df['datetime_utc'] = pd.to_datetime(time_df['time'], utc=True, errors='raise')
time_df['id_time'] = time_df['id_time'].astype(np.int64)
time_df = time_df.sort_values('datetime_utc').reset_index(drop=True)
idx_ids = time_df['id_time'].to_numpy(dtype=np.int64)
dt = pd.DatetimeIndex(time_df['datetime_utc'])
if not dt.is_unique:
    raise ValueError('UTC zaman indeksinde tekrar var.')
expected = pd.date_range(dt.min(), dt.max(), freq='h', tz='UTC')
absent_from_grid = expected.difference(dt)
print('Referans izgara saat:', len(dt))
print('Beklenen UTC saat:', len(expected))
print('Referans disindaki saat:', len(absent_from_grid))

# Saat başına kaç kurumun verisi var? Kurum saatlerini pozisyona eşleştir.
locations = pd.Series(np.arange(len(time_df), dtype=np.int32), index=idx_ids)
coverage = np.zeros(len(time_df), dtype=np.int16)
for inst, arr in series.items():
    if len(np.unique(arr)) != len(arr):
        raise ValueError(f'Kurum {inst}: yinelenen id_time')
    loc = locations.reindex(arr)
    if loc.isna().any():
        raise ValueError(f'Kurum {inst}: zaman tablosunda olmayan id_time')
    coverage[loc.to_numpy(dtype=np.int32)] += 1

common_absent = coverage == 0
print('Tum kurumlarda ortak kayitsiz saat:', int(common_absent.sum()))
print('Toplam kayitsiz kurum-saat:', int((len(ids) - coverage).sum()))

# Resmî kesintiler: yalnızca ANA koleksiyon / altyapı geneli.
ref = pd.read_csv(OUTAGES)
main = ref[(ref['part'] == 'main') & (ref['scope'] == 'infrastructure-wide')].copy()
main['before_utc'] = pd.to_datetime(main['last_data_before'], utc=True)
main['resume_utc'] = pd.to_datetime(main['data_resumed'], utc=True)
# Kesinti sınırları 10 dakikalık ölçümlere dayanır; saat başını kaba eşleme olarak kullanıyoruz.
# Karşılaştırma kesin eşleşme değil, SAAT BASLANGICI zamanının kesinti aralığında olmasıdır.
mask_official = np.zeros(len(dt), dtype=bool)
for _, r in main.iterrows():
    mask_official |= (dt > r['before_utc']) & (dt < r['resume_utc'])

# Farklı sınıfların somut zamanları.
common_and_official = common_absent & mask_official
common_outside_official = common_absent & (~mask_official)
official_with_some_data = mask_official & (~common_absent)

hourly = pd.DataFrame({
    'datetime_utc': dt.astype(str),
    'id_time': idx_ids,
    'kurum_kayit_sayisi': coverage,
    'kurum_kayitsiz_sayisi': len(ids) - coverage,
    'tum_kurumlarda_bos': common_absent,
    'resmi_kesinti_saat_basi_eslesmesi': mask_official,
    'bos_ve_resmi_kesintide': common_and_official,
})

# Ayrı kesinti bazında kesişim ve süre aralığı özetleri.
by_event = []
for _, r in main.iterrows():
    in_period = (dt > r['before_utc']) & (dt < r['resume_utc'])
    by_event.append({
        'kesinti_id': r['id'],
        'son_veri_oncesi_utc': str(r['before_utc']),
        'veri_yeniden_basladi_utc': str(r['resume_utc']),
        'kesinti_turu': r['kind'],
        'belgelenen_10dk_pencere': r['n_windows_10min'],
        'araliga_dusen_saat_basi_sayisi': int(in_period.sum()),
        'araliktaki_ortak_bos_saat': int((in_period & common_absent).sum()),
        'araliktaki_veri_bulunan_saat': int((in_period & (~common_absent)).sum()),
    })
events = pd.DataFrame(by_event)

summary = {
    'analiz': '05 Resmi kesintiler ve ortak bosluk dogrulamasi',
    'calisma_zamani_utc': datetime.now(timezone.utc).isoformat(),
    'kurum_sayisi': len(ids),
    'zaman_izgarasi_saat': len(dt),
    'beklenen_saat': len(expected),
    'izgara_disindaki_saat': int(len(absent_from_grid)),
    'tum_kurumlarda_bos_saat': int(common_absent.sum()),
    'toplam_kayitsiz_kurum_saat': int((len(ids) - coverage).sum()),
    'resmi_ana_altyapi_kesintisi': len(main),
    'resmi_aralikta_saat_basi_sayisi': int(mask_official.sum()),
    'ortak_bos_ve_resmi_aralikta': int(common_and_official.sum()),
    'ortak_bos_ancak_resmi_aralik_disinda': int(common_outside_official.sum()),
    'resmi_aralikta_ama_en_az_bir_kurumda_veri_var': int(official_with_some_data.sum()),
    'uyari': 'Kesinti zaman damgalari 10 dakikalik, analiz saatliktir; saat basi eslesmesi kesin kapsama kaniti sayilamaz.'
}

files = {
    '05_Saat_Bazli_Kapsama_ve_Resmi_Kesinti.tsv': hourly,
    '05_Resmi_Kesinti_Bazli_Ozet.tsv': events,
    '05_Resmi_Kesinti_Disinda_Ortak_Bos_Saatler.tsv': hourly.loc[common_outside_official],
    '05_Referans_Izgara_Disindaki_Saatler.tsv': pd.DataFrame({'datetime_utc': absent_from_grid.astype(str)})
}
for filename, df in files.items():
    target = OUT / filename
    df.to_csv(target, sep='\t', index=False)
    print('Kaydedildi:', target, '| satir=', len(df))
with open(OUT / '05_Resmi_Kesinti_Karsilastirma_Ozet.json', 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print('\n=== OZET ===')
for k, v in summary.items():
    print(f'{k}: {v}')
print('\n=== RESMI KESINTI BAZLI KARSILASTIRMA ===')
print(events.to_string(index=False))
print('\nTAMAMLANDI: Ham veriler degistirilmedi.')
