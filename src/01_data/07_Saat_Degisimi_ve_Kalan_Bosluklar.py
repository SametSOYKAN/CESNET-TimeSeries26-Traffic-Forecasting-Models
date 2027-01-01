# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 - 07: DST tarihleri ile ortak kayitsiz saatlerin iliskisi.
Ham veri salt okunur; yalnizca analiz raporlari yazilir. Python 3.10+.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import pandas as pd

BASE = Path('/content/drive/MyDrive/Colab Notebooks')
RAW = BASE / 'CESNET-TimeSeries26'
OUT = BASE / '01_Veri_Analizi'
SRC = OUT / '06_Saat_Bazli_Kesinti_Ortusmesi.tsv'
DST = RAW / 'europe_time_changes.csv'
for p in (SRC, DST):
    if not p.is_file():
        raise FileNotFoundError(f'Dosya bulunamadi: {p}')

hours = pd.read_csv(SRC, sep='\t', encoding='utf-8-sig')
required = {'saat_baslangic_utc', 'kurum_kayit_sayisi',
            'ortak_kayitsiz_saat', 'resmi_kesintiyle_herhangi_ortusme'}
if not required.issubset(hours):
    raise ValueError(f'Eksik saatlik sutunlar: {required - set(hours.columns)}')
hours['utc'] = pd.to_datetime(hours['saat_baslangic_utc'], utc=True)
if hours['utc'].isna().any() or hours['utc'].duplicated().any():
    raise ValueError('Zaman damgalarinda eksiklik veya yineleme var.')
for col in ['ortak_kayitsiz_saat', 'resmi_kesintiyle_herhangi_ortusme']:
    vals = hours[col].astype(str).str.strip().str.lower()
    if not vals.isin(['true','false','1','0']).all():
        raise ValueError(f'Gecersiz mantiksal sutun: {col}')
    hours[col] = vals.isin(['true','1'])
hours['kurum_kayit_sayisi'] = pd.to_numeric(hours['kurum_kayit_sayisi'], errors='raise').astype(int)

changes = pd.read_csv(DST, encoding='utf-8-sig')
needed_dst = {'date', 'transition', 'measured_from', 'utc_offset_before', 'utc_offset_after'}
if not needed_dst.issubset(changes):
    raise ValueError(f'Saat degisimi referansinda sutun eksik: {needed_dst-set(changes.columns)}')
changes['date_utc'] = pd.to_datetime(changes['date'], errors='raise').dt.date

unexplained = hours.loc[hours['ortak_kayitsiz_saat'] & ~hours['resmi_kesintiyle_herhangi_ortusme']].copy()
print('='*76)
print('07 - RESMI SAAT DEGISIMLERI VE KALAN ORTAK KAYITSIZ SAATLER')
print('Ham veriler degistirilmez. Tarih eslesmesi nedensellik kaniti degildir.')
print('='*76)
print(f'Resmi kesintiyle ortusmeyen ortak bos saat: {len(unexplained)}')
print(f'europe_time_changes.csv referans satirlari: {len(changes)}')

outrows = []
contextrows = []
for rec in unexplained.itertuples(index=False):
    ts = rec.utc
    matching = changes.loc[(changes['date_utc'] == ts.date()) &
                           (changes['transition'].astype(str).str.contains('fall', case=False, na=False))]
    # Verinin referans degisim gunune denk gelmesi, degisim anina denk gelmesi demek degildir.
    match_date = len(matching) > 0
    outrows.append({
        'saat_baslangic_utc': ts.isoformat(),
        'referans_degisim_tarihinde': match_date,
        'referans_kayit_sayisi': len(matching),
        'referans_olcum_koleksiyonlari': '|'.join(matching['measured_from'].astype(str)),
        'referans_gecis_turleri': '|'.join(matching['transition'].astype(str)),
        'referans_utc_ofset_once': '|'.join(matching['utc_offset_before'].astype(str)),
        'referans_utc_ofset_sonra': '|'.join(matching['utc_offset_after'].astype(str)),
        'bilimsel_yorum': 'Takvimsel eslesme; 00:00 UTC saatindeki kayitsizligin nedeni henuz dogrulanmadi'
    })
    around = hours.loc[(hours['utc'] >= ts - pd.Timedelta(hours=3)) &
                       (hours['utc'] <= ts + pd.Timedelta(hours=4)),
                       ['utc','kurum_kayit_sayisi','ortak_kayitsiz_saat','resmi_kesintiyle_herhangi_ortusme']]
    for row in around.itertuples(index=False):
        contextrows.append({
            'incelenen_bos_saat_utc': ts.isoformat(),
            'karsilastirilan_saat_utc': row.utc.isoformat(),
            'goreli_saat': int((row.utc-ts)/pd.Timedelta(hours=1)),
            'kurum_kayit_sayisi': row.kurum_kayit_sayisi,
            'ortak_kayitsiz_saat': row.ortak_kayitsiz_saat,
            'resmi_kesintiyle_ortusme': row.resmi_kesintiyle_herhangi_ortusme
        })

records = pd.DataFrame(outrows)
context = pd.DataFrame(contextrows)
print('\n=== ORTAK BOS SAATLER / REFERANS KARSILASTIRMASI ===')
if len(records):
    print(records[['saat_baslangic_utc','referans_degisim_tarihinde',
                   'referans_olcum_koleksiyonlari','referans_gecis_turleri']].to_string(index=False))
else:
    print('Resmi kesinti disinda ortak bos saat bulunmadi.')
print('\n=== CEVRE SAATLERDEKI KURUM KAPSAMI ===')
if len(context):
    print(context.to_string(index=False))
else:
    print('Gosterilecek saat yok.')

summary = {
    'analiz': '07 DST referansi ve ortak bosluklar',
    'calisma_zamani_utc': datetime.now(timezone.utc).isoformat(),
    'resmi_kesinti_disinda_ortak_bos_saat': int(len(unexplained)),
    'sonbahar_saat_degisimi_tarihine_denk_gelen': int(records['referans_degisim_tarihinde'].sum()) if len(records) else 0,
    'tarih_eslesmesi_neden_kaniti_mi': False,
    'uyari': 'DST gecis anini ve zaman damgasi semantigini kaynaktan teyit etmeden neden atamasi yapmayin.'
}
OUT.mkdir(parents=True, exist_ok=True)
f1=OUT/'07_Saat_Degisimi_Eslesme_Denetimi.tsv'
f2=OUT/'07_Bos_Saatlerin_Cevresi.tsv'
f3=OUT/'07_Saat_Degisimi_Ozet.json'
records.to_csv(f1, sep='\t', index=False, encoding='utf-8-sig')
context.to_csv(f2, sep='\t', index=False, encoding='utf-8-sig')
f3.write_text(json.dumps(summary, ensure_ascii=False, indent=2),encoding='utf-8')
print('\n=== SONUC ===')
for k,v in summary.items(): print(f'{k}: {v}')
for p in (f1,f2,f3): print('Kaydedildi:',p)
print('TAMAMLANDI: Ham veri degistirilmedi.')
