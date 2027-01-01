# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 / 06: Resmi izleme kesintileriyle saat araliklarinin cakismasi.
Ham veri salt okunur. 05 numarali saatlik kapsama tablosu ve outages.csv kullanilir.
Python >=3.10, pandas ve numpy. Dosya formatlari TSV'dir (Excel'e aktarilabilir).
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import pandas as pd
import numpy as np

BASE = Path('/content/drive/MyDrive/Colab Notebooks')
RAW = BASE / 'CESNET-TimeSeries26'
OUT = BASE / '01_Veri_Analizi'
HOURLY_FILE = OUT / '05_Saat_Bazli_Kapsama_ve_Resmi_Kesinti.tsv'
OUTAGES_FILE = RAW / 'outages.csv'

print('=' * 74)
print('06 - RESMI KESINTILERIN SAAT ARALIKLARIYLA ORTUSMESININ DOGRULANMASI')
print('Ham veriler salt okunur; 05 numarali analiz yeniden kullanilir.')
print('=' * 74)
for p in (HOURLY_FILE, OUTAGES_FILE):
    if not p.is_file():
        raise FileNotFoundError(f'Gerekli dosya bulunamadi: {p}')

hours = pd.read_csv(HOURLY_FILE, sep='\t')
needed = {'datetime_utc', 'id_time', 'kurum_kayit_sayisi', 'tum_kurumlarda_bos', 'resmi_kesinti_saat_basi_eslesmesi'}
if not needed.issubset(hours.columns):
    raise ValueError(f'05 dosyasinda eksik sutunlar: {needed - set(hours.columns)}')

def parse_bool(col):
    values = col.astype(str).str.strip().str.lower()
    if not values.isin({'true', 'false', '1', '0'}).all():
        raise ValueError(f'Boolean degerler anlasilamadi: {col.name}')
    return values.isin({'true', '1'}).to_numpy()

hours['baslangic_utc'] = pd.to_datetime(hours['datetime_utc'], utc=True, errors='raise')
hours = hours.sort_values('baslangic_utc').reset_index(drop=True)
if hours['id_time'].duplicated().any() or hours['baslangic_utc'].duplicated().any():
    raise ValueError('Tekrarlanan zaman kimligi veya saat baslangici tespit edildi.')
if len(hours) != 23902:
    raise ValueError(f'Beklenmeyen referans izgara uzunlugu: {len(hours)}')

outages = pd.read_csv(OUTAGES_FILE)
required_outage = {'id', 'part', 'scope', 'last_data_before', 'data_resumed'}
if not required_outage.issubset(outages.columns):
    raise ValueError(f'outages.csv dosyasinda eksik sutunlar: {required_outage - set(outages.columns)}')
main = outages.loc[(outages['part'] == 'main') & (outages['scope'] == 'infrastructure-wide')].copy()
main['before'] = pd.to_datetime(main['last_data_before'], utc=True, errors='raise')
main['resumed'] = pd.to_datetime(main['data_resumed'], utc=True, errors='raise')
if (main['resumed'] <= main['before']).any():
    raise ValueError('Baslangic/bitis sirasi gecersiz bir kesinti kaydi var.')

start = hours['baslangic_utc']
end = start + pd.Timedelta(hours=1)
# Maksimum cakisma: [hour_start, hour_end) ile (last_data_before, data_resumed)
# Kesinti baslangic/bitis damgalari 10 dakikalik araliklardan turemistir:
# bu sadece saatlik aralikla geometrik cakismadir, gercek akisin eksiksiz kaniti degildir.
overlap_sec = np.zeros(len(hours), dtype=float)
event_ids = [[] for _ in range(len(hours))]
for rec in main.itertuples(index=False):
    b, e = rec.before, rec.resumed
    left = start.where(start > b, b)
    right = end.where(end < e, e)
    sec = (right - left).dt.total_seconds().clip(lower=0).to_numpy()
    overlap_sec += sec
    for k in np.flatnonzero(sec > 0):
        event_ids[int(k)].append(str(rec.id))

overlap_sec = np.minimum(overlap_sec, 3600)
common = parse_bool(hours['tum_kurumlarda_bos'])
previous = parse_bool(hours['resmi_kesinti_saat_basi_eslesmesi'])
intersects = overlap_sec > 0
full_hour = np.isclose(overlap_sec, 3600)
partial_hour = intersects & ~full_hour

result = pd.DataFrame({
    'id_time': hours['id_time'].astype(int),
    'saat_baslangic_utc': start.astype(str),
    'kurum_kayit_sayisi': pd.to_numeric(hours['kurum_kayit_sayisi'], errors='raise').astype(int),
    'ortak_kayitsiz_saat': common,
    'onceki_saat_basi_eslesmesi': previous,
    'resmi_kesintiyle_herhangi_ortusme': intersects,
    'resmi_kesintiyle_tam_saat_ortusme': full_hour,
    'resmi_kesintiyle_kismi_ortusme': partial_hour,
    'ortusme_dakika': np.round(overlap_sec / 60, 3),
    'kesinti_idleri': [','.join(s) for s in event_ids],
})

# 05 numarali analizle farkli olarak gorulen tum sinir saatlerini ve istisnalari raporla.
interesting = result.loc[
    (common & ~previous) | (previous & ~common) |
    (intersects & ~previous) | (partial_hour & (common | (result['kurum_kayit_sayisi'].to_numpy() > 0)))
].copy()

summary = {
    'analiz': '06 Kesinti sinir saatleri ve aralik cakismasi dogrulamasi',
    'utc_calisma_zamani': datetime.now(timezone.utc).isoformat(),
    'resmi_ana_kesinti_sayisi': int(len(main)),
    'toplam_saat': int(len(result)),
    'ortak_kayitsiz_saat': int(common.sum()),
    '05_saat_basi_eslesmesi_ortak_kayitsiz': int((common & previous).sum()),
    '06_herhangi_ortusme_ortak_kayitsiz': int((common & intersects).sum()),
    '06_tam_saat_ortusme_ortak_kayitsiz': int((common & full_hour).sum()),
    '06_kismi_ortusme_ortak_kayitsiz': int((common & partial_hour).sum()),
    '06_ortusmesiz_ortak_kayitsiz': int((common & ~intersects).sum()),
    '05_aralikta_ama_veri_var': int((~common & previous).sum()),
    '06_kismi_ortusen_ve_veri_var': int((~common & partial_hour).sum()),
    '06_tam_ortusen_ve_veri_var': int((~common & full_hour).sum()),
    'yorum': 'Saat baslangici eslesmesi yerine saat araligi cakismasi kullanildi. Pozitif cakisma, gozlemin mutlaka eksik olmasi gerektigini kanitlamaz.'
}

OUT.mkdir(parents=True, exist_ok=True)
out_detail = OUT / '06_Kesinti_Sinir_Saatleri.tsv'
out_all = OUT / '06_Saat_Bazli_Kesinti_Ortusmesi.tsv'
out_json = OUT / '06_Kesinti_Sinir_Saatleri_Ozet.json'
interesting.to_csv(out_detail, sep='\t', index=False, encoding='utf-8-sig')
result.to_csv(out_all, sep='\t', index=False, encoding='utf-8-sig')
out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

print('\n=== SAYISAL OZET ===')
for k, v in summary.items():
    print(f'{k}: {v}')
print('\n=== INCELEME GEREKTIREN SINIR SAATLERI (ILK 25) ===')
print(interesting[['saat_baslangic_utc', 'kurum_kayit_sayisi', 'ortak_kayitsiz_saat',
                   'onceki_saat_basi_eslesmesi', 'ortusme_dakika', 'kesinti_idleri']]
      .head(25).to_string(index=False))
print('\n=== KAYDEDILEN RAPORLAR ===')
for p in (out_detail, out_all, out_json):
    print(p)
print('TAMAMLANDI. Ham veriler degistirilmedi.')
