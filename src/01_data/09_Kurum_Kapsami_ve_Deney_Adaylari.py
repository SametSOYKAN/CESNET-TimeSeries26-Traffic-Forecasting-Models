# -*- coding: utf-8 -*-
"""09 - CESNET-TimeSeries26: Kurum kapsami ve gozlem surekliligi denetimi.

08 numarali analizin TSV tablolarini OKUR; ham veriye dokunmaz.
Kesin model orneklemi belirlemez: raporlanan esikler sadece duyarlilik analizidir.
Python 3.10+, pandas/numpy.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
OUT = ROOT / '01_Veri_Analizi'
KURUM_FILE = OUT / '08_Kurum_Ozel_Bosluk_Ozeti.tsv'
BLOCK_FILE = OUT / '08_Kurum_Ozel_Bosluk_Bloklari.tsv'
MONTH_FILE = OUT / '08_Aylik_Kurum_Kapsami.tsv'
SUMMARY_FILE = OUT / '08_Kuruma_Ozgu_Bosluklar_Ozet.json'
for file in (KURUM_FILE, BLOCK_FILE, MONTH_FILE, SUMMARY_FILE):
    if not file.is_file():
        raise FileNotFoundError(f'Once 08 numarali analizi calistirin: {file}')

print('=' * 76)
print('09 - KURUM KAPSAMI, GOZLEM SUREKLILIGI VE DENEY ADAYLARI')
print('Salt okunur: 08 analizinin sonuc tablolari kullanilir; kurum silinmez.')
print('=' * 76)

kurum = pd.read_csv(KURUM_FILE, sep='\t', encoding='utf-8-sig')
blocks = pd.read_csv(BLOCK_FILE, sep='\t', encoding='utf-8-sig')
months = pd.read_csv(MONTH_FILE, sep='\t', encoding='utf-8-sig')
summary = json.loads(SUMMARY_FILE.read_text(encoding='utf-8'))

required = ['kurum_id', 'kayitli_saat', 'tum_kayitsiz_saat',
            'ortak_saat_haric_kayitsiz', 'ilk_kayit_oncesi_ozel_saat',
            'son_kayit_sonrasi_ozel_saat', 'ic_bosluk_ozel_saat',
            'en_uzun_ozel_blok_saat', 'ilk_kayit_utc', 'son_kayit_utc']
missing = set(required) - set(kurum.columns)
if missing:
    raise ValueError(f'08 kurum tablosunda beklenen sutunlar yok: {sorted(missing)}')
if kurum['kurum_id'].duplicated().any():
    raise ValueError('Yinelenen kurum_id mevcut; analiz durduruldu.')
N = int(summary['referans_saat'])
C = int(summary['ortak_kayitsiz_saat'])
M = int(summary['kurum_sayisi'])
eligible_hours = N - C
if len(kurum) != M or eligible_hours <= 0:
    raise ValueError('Kurum / zaman izgarasi boyutlari uyusmuyor.')

kurum['ortak_haric_saat'] = eligible_hours
kurum['kayit_kapsami_yuzde'] = (100 * kurum['kayitli_saat'] / eligible_hours).round(4)
kurum['ozel_kayitsiz_oran_yuzde'] = (100 * kurum['ortak_saat_haric_kayitsiz'] / eligible_hours).round(4)
kurum['ic_bosluk_oran_yuzde'] = (100 * kurum['ic_bosluk_ozel_saat'] / eligible_hours).round(4)
kurum['uc_bolum_toplam_kayitsiz'] = (kurum['ilk_kayit_oncesi_ozel_saat'] +
  kurum['son_kayit_sonrasi_ozel_saat'] + kurum['ic_bosluk_ozel_saat'])
if not (kurum['uc_bolum_toplam_kayitsiz'] == kurum['ortak_saat_haric_kayitsiz']).all():
    raise AssertionError('On / ic / son kayitsizlik toplamlari uyusmuyor.')
if not (kurum['kayitli_saat'] + kurum['ortak_saat_haric_kayitsiz'] == eligible_hours).all():
    raise AssertionError('Kayit + ozel bosluk toplaminda tutarsizlik.')

# Esiklere gore ancak BETIMSEL dagilim. Tam seri uzerinden kurum secerek
# tahmin testine gecilmesi secim yanliligina neden olabilir.
thresholds = [99, 98, 95, 90, 80, 50]
threshold_rows = []
for t in thresholds:
    sel = kurum['kayit_kapsami_yuzde'] >= t
    threshold_rows.append({
        'kapsam_alt_siniri_yuzde': t,
        'kurum_sayisi': int(sel.sum()),
        'kurum_orani_yuzde': round(100 * sel.mean(), 3),
        'toplam_mevcut_kayit': int(kurum.loc[sel, 'kayitli_saat'].sum()),
        'secim_turu': 'yalnizca_betimsel_duyarlilik',
    })
threshold_df = pd.DataFrame(threshold_rows)

# Blok uzunluklari mevcut TSV'deki ortak saatlerden dolayi bolunmus olabilir.
block_stats = pd.DataFrame([
    {'blok_saat_esigi': '1', 'blok_adedi': int((blocks['blok_saat'] == 1).sum()),
     'blok_saat_toplami': int(blocks.loc[blocks['blok_saat'] == 1, 'blok_saat'].sum())},
    {'blok_saat_esigi': '2-5', 'blok_adedi': int(blocks['blok_saat'].between(2,5).sum()),
     'blok_saat_toplami': int(blocks.loc[blocks['blok_saat'].between(2,5), 'blok_saat'].sum())},
    {'blok_saat_esigi': '6-23', 'blok_adedi': int(blocks['blok_saat'].between(6,23).sum()),
     'blok_saat_toplami': int(blocks.loc[blocks['blok_saat'].between(6,23), 'blok_saat'].sum())},
    {'blok_saat_esigi': '24-167', 'blok_adedi': int(blocks['blok_saat'].between(24,167).sum()),
     'blok_saat_toplami': int(blocks.loc[blocks['blok_saat'].between(24,167), 'blok_saat'].sum())},
    {'blok_saat_esigi': '168+', 'blok_adedi': int((blocks['blok_saat'] >= 168).sum()),
     'blok_saat_toplami': int(blocks.loc[blocks['blok_saat'] >= 168, 'blok_saat'].sum())},
])
if int(block_stats['blok_adedi'].sum()) != len(blocks):
    raise AssertionError('Blok sayisi toplamlari uyusmuyor.')
if int(block_stats['blok_saat_toplami'].sum()) != int(kurum['ortak_saat_haric_kayitsiz'].sum()):
    raise AssertionError('Blok saatleri toplaminda uyusmazlik.')

months['donem'] = (months['yil_utc'].astype(int).astype(str) + '-' +
                   months['ay_utc'].astype(int).astype(str).str.zfill(2))
months['ortak_haric_saat'] = months['saat_sayisi'] - months['ortak_kayitsiz_saat']
months['kurum_kapsami_orani_yuzde'] = np.where(
    months['ortak_haric_saat'] > 0,
    100 * (1 - months['ortak_haric_kayitsiz_kurum_saat'] /
           (months['ortak_haric_saat'] * M)),
    np.nan
).round(4)

out1 = OUT / '09_Kurum_Kapsam_ve_Sureklilik.tsv'
out2 = OUT / '09_Betimsel_Kapsam_Esikleri.tsv'
out3 = OUT / '09_Bosluk_Blok_Uzunluk_Dagilimi.tsv'
out4 = OUT / '09_Aylik_Gozlem_Kapsami.tsv'
out5 = OUT / '09_Kapsam_Denetimi_Ozet.json'
kurum.sort_values('kurum_id').drop(columns=['uc_bolum_toplam_kayitsiz']).to_csv(
    out1, sep='\t', index=False, encoding='utf-8-sig')
threshold_df.to_csv(out2, sep='\t', index=False, encoding='utf-8-sig')
block_stats.to_csv(out3, sep='\t', index=False, encoding='utf-8-sig')
months.sort_values(['yil_utc','ay_utc']).to_csv(out4, sep='\t', index=False, encoding='utf-8-sig')
report = {
    'analiz': '09 Kurum gozlem kapsami ve bosluk uzunluklari',
    'olusturulma_utc': datetime.now(timezone.utc).isoformat(),
    'kurum': M,
    'referans_saat': N,
    'ortak_bos_saat': C,
    'ortak_haric_degerlendirilebilir_saat': eligible_hours,
    'toplam_gozlenen_kurum_saat': int(kurum['kayitli_saat'].sum()),
    'toplam_ozel_bos_kurum_saat': int(kurum['ortak_saat_haric_kayitsiz'].sum()),
    'medyan_kapsam_yuzde': round(float(kurum['kayit_kapsami_yuzde'].median()),4),
    'min_kapsam_yuzde': round(float(kurum['kayit_kapsami_yuzde'].min()),4),
    'max_kapsam_yuzde': round(float(kurum['kayit_kapsami_yuzde'].max()),4),
    'en_az_24_saatlik_blok': int((blocks['blok_saat'] >= 24).sum()),
    'en_az_168_saatlik_blok': int((blocks['blok_saat'] >= 168).sum()),
    'ay_sayisi': len(months),
    'uyari': ('Tam seri gozlem kapsamina gore kurum secimi gelecekteki test doneminin '
              'erisilebilirlik bilgisini kullanabilir; model degerlendirmesi icin '
              'secim protokolu onceden belirlenmeli. Bloklar 451 ortak saatte '
              'bolunmus olabilir. Yuzdesel kapsam, gecerli trafik olculdugunu kanitlamaz.'),
}
out5.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')

print('\n=== OZET ===')
for k,v in report.items():
    print(f'{k}: {v}')
print('\n=== KAPSAM ESIKLERI (YALNIZCA BETIMSEL) ===')
print(threshold_df.to_string(index=False))
print('\n=== BLOK UZUNLUKLARI ===')
print(block_stats.to_string(index=False))
print('\n=== EN DUSUK KAPSAMLI 12 KURUM ===')
print(kurum.sort_values('kayit_kapsami_yuzde').head(12)[
    ['kurum_id','kayitli_saat','kayit_kapsami_yuzde',
     'ic_bosluk_ozel_saat','en_uzun_ozel_blok_saat']
].to_string(index=False))
print('\n=== EN DUSUK KAPSAMLI 6 AY ===')
print(months.sort_values('kurum_kapsami_orani_yuzde').head(6)[
    ['donem','saat_sayisi','ortak_kayitsiz_saat','kurum_kapsami_orani_yuzde']
].to_string(index=False))
print('\n=== KAYDEDILEN RAPORLAR ===')
for p in (out1,out2,out3,out4,out5):
    print(p)
print('TAMAMLANDI. Ham veriler degistirilmedi; model deneyleri baslatilmadi.')
