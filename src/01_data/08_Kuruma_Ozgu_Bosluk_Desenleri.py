# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 - 08 / Kuruma özgü gözlem boşluklarının yapısal analizi.

Google Colab Python 3.10+. Yalnızca standart kütüphane ve numpy/pandas.
Ham institutions.tar.gz ve outages.csv salt okunur; arşiv çıkarılmaz.
Sonuçlar 01_Veri_Analizi dizinine yazılır.
"""
from pathlib import Path
from datetime import datetime, timezone
import csv
import io
import json
import tarfile
from collections import Counter

import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
RAW = ROOT / 'CESNET-TimeSeries26'
OUT = ROOT / '01_Veri_Analizi'
ARCH = RAW / 'institutions.tar.gz'
OUT.mkdir(parents=True, exist_ok=True)
if not ARCH.is_file():
    raise FileNotFoundError(f'Arşiv yok: {ARCH}')

print('=' * 76)
print('08 - KURUMA OZGU KAYITSIZ SAATLERIN DESEN ANALIZI')
print('Ham veri salt okunur. Kayitsiz saatler sifir trafik olarak doldurulmaz.')
print('=' * 76)

# Streaming tarfile ExFileObject'u pandas'a doğrudan geçirmiyoruz; yalnızca
# ihtiyaç duyulan üyenin baytlarını BytesIO'ya alıyoruz.
time_df = None
institution_ids = None
series = {}
with tarfile.open(ARCH, mode='r|gz') as tf:
    for member in tf:
        if not member.isfile():
            continue
        name = member.name
        if name == 'institutions/times/times_1_hour.csv':
            with tf.extractfile(member) as stream:
                time_df = pd.read_csv(io.BytesIO(stream.read()))
            print('Saat referansi okundu:', len(time_df))
        elif name == 'institutions/identifiers.csv':
            with tf.extractfile(member) as stream:
                id_df = pd.read_csv(io.BytesIO(stream.read()))
            institution_ids = set(pd.to_numeric(id_df['id_institution'], errors='raise').astype(int))
        elif name.startswith('institutions/agg_1_hour/') and name.endswith('.csv'):
            try:
                institution = int(Path(name).stem)
            except ValueError:
                continue
            with tf.extractfile(member) as stream:
                df = pd.read_csv(io.BytesIO(stream.read()), usecols=['id_time'])
            ids = pd.to_numeric(df['id_time'], errors='raise').astype('int64').to_numpy()
            if institution in series:
                raise ValueError(f'Yinelenen kurum dosyasi: {institution}')
            series[institution] = np.unique(ids)
            if len(series) % 50 == 0:
                print('Okunan kurum:', len(series))
            if institution_ids is not None and set(series) == institution_ids:
                print('Beklenen kurum dosyalari tamamlandi; arsiv taramasi durduruluyor.')
                break

if time_df is None or institution_ids is None:
    raise RuntimeError('Saat referansi veya kurum identifiers.csv bulunamadi.')
if set(series) != institution_ids:
    raise RuntimeError(f'Kurum uyumsuzlugu: {len(series)} / {len(institution_ids)}')
if time_df['id_time'].duplicated().any():
    raise ValueError('Saat referansinda yinelenen id_time var.')

ids_grid = pd.to_numeric(time_df['id_time'], errors='raise').astype('int64').to_numpy()
dates = pd.to_datetime(time_df['time'], utc=True, errors='raise')
if not np.array_equal(ids_grid, np.arange(len(ids_grid))):
    raise ValueError('Beklenen ardışık id_time 0..N-1 varsayimi dogrulanamadi.')
if not dates.is_monotonic_increasing or dates.duplicated().any():
    raise ValueError('Saat referansi kronolojik/benzersiz degil.')
if len(dates) > 1 and not ((dates.diff().dropna() == pd.Timedelta(hours=1)).all()):
    raise ValueError('Saat referansinda 1 saatlik UTC sureklilik yok.')
N = len(ids_grid)
M = len(institution_ids)

# Hangi saatte kaç kurumda veri mevcut?
coverage = np.zeros(N, dtype=np.int32)
for k, values in series.items():
    if len(values) and (values[0] < 0 or values[-1] >= N):
        raise ValueError(f'Kurum {k} zaman id aralik disinda')
    coverage[values] += 1
common_missing = coverage == 0
print('Ortak kayitsiz saat:', int(common_missing.sum()))
if N != 23902 or M != 285 or common_missing.sum() != 451:
    print('UYARI: Onceki analizden farkli sayilar elde edildi. Kaynak verinin durumu kontrol edilmeli.')

# Sadece ortak kayitsizlik DISINDA kalan veri boşluklarının her kurum için
# zamansal blokları. Aradaki ortak boş saatler, kurum-özel blokları yapay
# biçimde parçalamamak için blok bitişlerinde köprülenmez; ayrıca raporlanır.
def runs_of_true(mask):
    if not np.any(mask):
        return np.array([], dtype=int), np.array([], dtype=int)
    v = np.pad(mask.astype(np.int8), (1, 1), constant_values=0)
    delta = np.diff(v)
    return np.flatnonzero(delta == 1), np.flatnonzero(delta == -1) - 1

rows = []
block_rows = []
for institution in sorted(institution_ids):
    present = np.zeros(N, dtype=bool)
    present[series[institution]] = True
    missing_all = ~present
    missing_specific = missing_all & ~common_missing
    starts, ends = runs_of_true(missing_specific)
    durations = ends - starts + 1
    first_present = int(series[institution][0]) if len(series[institution]) else N
    last_present = int(series[institution][-1]) if len(series[institution]) else -1
    pre = np.arange(N) < first_present
    post = np.arange(N) > last_present
    # Prefix / suffix only count NON-common missing hours
    boundary_specific = missing_specific & (pre | post)
    interior_specific = missing_specific & ~(pre | post)
    for st, en, dur in zip(starts, ends, durations):
        block_rows.append({
            'kurum_id': institution,
            'baslangic_utc': dates.iloc[int(st)].isoformat(),
            'bitis_utc': dates.iloc[int(en)].isoformat(),
            'blok_saat': int(dur),
            'blok_turu': ('ilk_kayit_oncesi' if en < first_present else
                          'son_kayit_sonrasi' if st > last_present else 'ic_bosluk'),
        })
    rows.append({
        'kurum_id': institution,
        'kayitli_saat': int(present.sum()),
        'tum_kayitsiz_saat': int(missing_all.sum()),
        'ortak_saat_haric_kayitsiz': int(missing_specific.sum()),
        'ilk_kayit_oncesi_ozel_saat': int((missing_specific & pre).sum()),
        'son_kayit_sonrasi_ozel_saat': int((missing_specific & post).sum()),
        'ic_bosluk_ozel_saat': int(interior_specific.sum()),
        'tek_saatlik_blok_adedi': int((durations == 1).sum()),
        'en_az_24_saatlik_blok_adedi': int((durations >= 24).sum()),
        'en_uzun_ozel_blok_saat': int(durations.max()) if len(durations) else 0,
        'toplam_ozel_blok_adedi': int(len(durations)),
        'ilk_kayit_utc': dates.iloc[first_present].isoformat() if first_present < N else '',
        'son_kayit_utc': dates.iloc[last_present].isoformat() if last_present >= 0 else '',
    })

kurum = pd.DataFrame(rows)
blocks = pd.DataFrame(block_rows)
# Eksen ve toplama kontrolleri
assert int(kurum['ortak_saat_haric_kayitsiz'].sum()) == int((M - coverage[~common_missing]).sum())
assert (kurum['ortak_saat_haric_kayitsiz'] == (kurum['ilk_kayit_oncesi_ozel_saat'] + kurum['son_kayit_sonrasi_ozel_saat'] + kurum['ic_bosluk_ozel_saat'])).all()
assert int(kurum['tum_kayitsiz_saat'].sum()) == M * N - sum(map(len, series.values()))

hour_df = pd.DataFrame({
    'id_time': ids_grid,
    'saat_utc': dates.map(lambda x: x.isoformat()),
    'verisi_bulunan_kurum': coverage,
    'ortak_kayitsiz': common_missing,
    'ortak_haric_kayitsiz_kurum': np.where(common_missing, 0, M - coverage),
})
hour_df['yil_utc'] = dates.dt.year.to_numpy()
hour_df['ay_utc'] = dates.dt.month.to_numpy()
monthly = hour_df.groupby(['yil_utc', 'ay_utc'], as_index=False).agg(
    saat_sayisi=('id_time', 'size'),
    ortak_kayitsiz_saat=('ortak_kayitsiz', 'sum'),
    ortak_haric_kayitsiz_kurum_saat=('ortak_haric_kayitsiz_kurum', 'sum'),
    ortalama_verisi_bulunan_kurum=('verisi_bulunan_kurum', 'mean'),
)

paths = {
    'kurum': OUT / '08_Kurum_Ozel_Bosluk_Ozeti.tsv',
    'blok': OUT / '08_Kurum_Ozel_Bosluk_Bloklari.tsv',
    'aylik': OUT / '08_Aylik_Kurum_Kapsami.tsv',
    'ozet': OUT / '08_Kuruma_Ozgu_Bosluklar_Ozet.json',
}
kurum.to_csv(paths['kurum'], sep='\t', index=False, encoding='utf-8-sig')
blocks.to_csv(paths['blok'], sep='\t', index=False, encoding='utf-8-sig')
monthly.to_csv(paths['aylik'], sep='\t', index=False, encoding='utf-8-sig')

summary = {
    'analiz': '08 Kuruma ozgu kayitsiz saatlerin zaman desenleri',
    'olusturulma_utc': datetime.now(timezone.utc).isoformat(),
    'kurum_sayisi': M,
    'referans_saat': N,
    'ortak_kayitsiz_saat': int(common_missing.sum()),
    'toplam_kayitsiz_kurum_saat': int(kurum['tum_kayitsiz_saat'].sum()),
    'ortak_haric_kayitsiz_kurum_saat': int(kurum['ortak_saat_haric_kayitsiz'].sum()),
    'ilk_kayit_oncesi_ozel_saat': int(kurum['ilk_kayit_oncesi_ozel_saat'].sum()),
    'son_kayit_sonrasi_ozel_saat': int(kurum['son_kayit_sonrasi_ozel_saat'].sum()),
    'ic_bosluk_ozel_saat': int(kurum['ic_bosluk_ozel_saat'].sum()),
    'ozel_bosluk_blok_sayisi': int(len(blocks)),
    'tek_saatlik_blok_adedi': int((blocks['blok_saat'] == 1).sum()) if len(blocks) else 0,
    'en_az_24_saatlik_blok_adedi': int((blocks['blok_saat'] >= 24).sum()) if len(blocks) else 0,
    'en_uzun_ozel_blok_saat': int(blocks['blok_saat'].max()) if len(blocks) else 0,
    'not': ('Ortak boşluklar blok analizinden çıkarılmıştır; bu yaklaşım bölünen '
            'blok sayılarını etkileyebilir. Baş/son boşluklar kurumun gerçek aktif '
            'tarihleri bilinmeden kesin eksiklik olarak yorumlanmamalıdır.'),
}
paths['ozet'].write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
print('\n=== OZET ===')
for k, v in summary.items():
    print(f'{k}: {v}')
print('\n=== ORTAK HARIC KAYITSIZLIGI EN YUKSEK 10 KURUM ===')
print(kurum.sort_values('ortak_saat_haric_kayitsiz', ascending=False).head(10)[
    ['kurum_id', 'ortak_saat_haric_kayitsiz', 'ilk_kayit_oncesi_ozel_saat',
     'son_kayit_sonrasi_ozel_saat', 'ic_bosluk_ozel_saat', 'en_uzun_ozel_blok_saat']
].to_string(index=False))
print('\n=== EN UZUN 10 OZEL BOSLUK BLOGU ===')
print(blocks.sort_values('blok_saat', ascending=False).head(10).to_string(index=False))
print('\n=== KAYDEDILEN RAPORLAR ===')
for key, path in paths.items():
    print(path)
print('TAMAMLANDI. Ham veri degistirilmedi.')
