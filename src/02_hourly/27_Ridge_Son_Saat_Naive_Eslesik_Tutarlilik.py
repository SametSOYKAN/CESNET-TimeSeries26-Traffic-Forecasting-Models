# -*- coding: utf-8 -*-
"""27 - CESNET: Ridge ve son-saat Naive eslesik kurum karsilastirmasi.

Bu betik 26. asamanin KAYDEDILMIS dogrulama raporlarini okur.
Ham veri okumaz, model egitmez, bagimsiz test verisi kullanmaz.
Zaman boyunca kararlilik bu raporlardan hesaplanamaz; bunun icin
zaman damgali tahminler gerekir. Bilimsel yorum bu siniri korumalidir.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
OUT = ROOT / '03_Deneyler'
PAIRED = OUT / '26_Model_Ciftleri_Eslesik_Farklar.tsv'
METRICS = OUT / '26_Ilk_Modeller_Dogrulama_Kurum_Metrikleri.tsv'
OUTPUT = OUT / '27_Ridge_Son_Saat_Naive_Kurum_Eslesik_Metrikler.tsv'
SUMMARY = OUT / '27_Ridge_Son_Saat_Naive_Ozet.json'

for p in (PAIRED, METRICS):
    if not p.is_file():
        raise FileNotFoundError(f'26. asama raporu bulunamadi: {p}')

p = pd.read_csv(PAIRED, sep='\t', encoding='utf-8-sig')
m = pd.read_csv(METRICS, sep='\t', encoding='utf-8-sig')
needed_p = {'kurum_id', 'ridge_eksi_son_saat_smape_puan'}
needed_m = {'kurum_id', 'model', 'smape_yuzde', 'mae', 'wape_yuzde', 'dogrulama_ortak_ornek'}
if not needed_p.issubset(p.columns) or not needed_m.issubset(m.columns):
    raise RuntimeError('26. asama dosyalarinda beklenen sutunlar bulunamadi')
if p.kurum_id.duplicated().any() or m.duplicated(['kurum_id','model']).any():
    raise RuntimeError('Tekrarli kurum / model kaydi')
mod = m[m['model'].isin(['ridge_log_lags', 'naive_son_saat'])].copy()
if mod.groupby('kurum_id')['model'].nunique().ne(2).any():
    raise RuntimeError('Kurumlarin birinde Ridge veya Son-Saat modeli eksik')
ids = set(mod['kurum_id'].unique())
if ids != set(p['kurum_id'].unique()):
    raise RuntimeError('Kurum eslesmesinde uyumsuzluk')
wide = mod.pivot(index='kurum_id', columns='model', values=['smape_yuzde', 'mae', 'wape_yuzde', 'dogrulama_ortak_ornek'])
result = pd.DataFrame({'kurum_id': wide.index})
for metric in ('smape_yuzde', 'mae', 'wape_yuzde'):
    r = wide[(metric, 'ridge_log_lags')].to_numpy(dtype=float)
    n = wide[(metric, 'naive_son_saat')].to_numpy(dtype=float)
    result[f'ridge_{metric}'] = r
    result[f'son_saat_{metric}'] = n
    result[f'ridge_eksi_son_saat_{metric}'] = r - n
result['dogrulama_ortak_ornek'] = wide[('dogrulama_ortak_ornek', 'ridge_log_lags')].to_numpy(dtype=int)
if not np.array_equal(result['dogrulama_ortak_ornek'], wide[('dogrulama_ortak_ornek', 'naive_son_saat')].to_numpy(dtype=int)):
    raise RuntimeError('Modeller ayni ornek sayisinda degerlendirilmemis')
result = result.merge(p[['kurum_id', 'ridge_eksi_son_saat_smape_puan']], on='kurum_id', validate='one_to_one', suffixes=('', '_dosyadan'))
a = result['ridge_eksi_son_saat_smape_yuzde'].to_numpy(dtype=float)
b = result['ridge_eksi_son_saat_smape_puan'].to_numpy(dtype=float)
if not np.allclose(a, b, atol=1e-8, rtol=1e-8):
    raise RuntimeError('Kayitli eslesik SMAPE farklari ile metriklerden hesaplanan farklar uyusmuyor')
result = result.drop(columns=['ridge_eksi_son_saat_smape_puan'])
if not np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all():
    raise RuntimeError('Sayisal sonuclarda NaN veya sonsuz mevcut')
result = result.sort_values('kurum_id').reset_index(drop=True)
result.to_csv(OUTPUT, sep='\t', index=False, encoding='utf-8-sig')

def describe(metric):
    diff = result[f'ridge_eksi_son_saat_{metric}'].to_numpy(dtype=float)
    return {
        'ridge_daha_iyi_kurum': int(np.sum(diff < 0)),
        'son_saat_daha_iyi_kurum': int(np.sum(diff > 0)),
        'esit_kurum': int(np.sum(diff == 0)),
        'eslesik_fark_medyan': float(np.median(diff)),
        'eslesik_fark_ortalama': float(np.mean(diff)),
        'eslesik_fark_q10': float(np.quantile(diff, .10)),
        'eslesik_fark_q25': float(np.quantile(diff, .25)),
        'eslesik_fark_q75': float(np.quantile(diff, .75)),
        'eslesik_fark_q90': float(np.quantile(diff, .90)),
        'eslesik_fark_min': float(np.min(diff)),
        'eslesik_fark_max': float(np.max(diff)),
        'ridge_kurum_medyan': float(np.median(result[f'ridge_{metric}'])),
        'son_saat_kurum_medyan': float(np.median(result[f'son_saat_{metric}'])),
    }

summary = {
    'asama': 27,
    'kaynak': '26 numarali dogrulama TSV raporlari',
    'model_yeniden_egitildi': False,
    'bagimsiz_test_kullanildi': False,
    'kurum_sayisi': int(len(result)),
    'dogrulama_ornek_toplami': int(result['dogrulama_ortak_ornek'].sum()),
    'metrikler': {k: describe(k) for k in ('smape_yuzde', 'mae', 'wape_yuzde')},
    'sinirlamalar': [
        'Kurumlar arasi farklar olculdu; haftalik/zamansal kararlilik hesaplanmadi.',
        'Kurumlarin birbirinden istatistiksel olarak bagimsiz oldugu varsayilmadi.',
        'Farkli model secimi veya hiperparametre aramasi yapilmadi.',
        'Yalnizca 26. asamada secilmis 274 kurum ve 2025 Temmuz-Ekim dogrulama donemi.',
    ],
}
SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print('='*77)
print('27 - RIDGE / SON SAAT NAIVE - ESLESIK KURUM TUTARLILIGI')
print('Ham veri yok; yeni model egitimi yok; bagimsiz test yok.')
print('='*77)
print('Kurum:', len(result), '| Ortak dogrulama ornegi:', summary['dogrulama_ornek_toplami'])
for k, label in [('smape_yuzde','SMAPE (yuzde puan)'), ('mae','MAE (akis/saat)'), ('wape_yuzde','WAPE (yuzde puan)')]:
    s = summary['metrikler'][k]
    print('\n---',label,'---')
    print('Ridge iyi / Son saat iyi / Esit:', s['ridge_daha_iyi_kurum'], '/', s['son_saat_daha_iyi_kurum'], '/', s['esit_kurum'])
    print('Kurum medyanlari Ridge:', round(s['ridge_kurum_medyan'], 4), 'Son saat:', round(s['son_saat_kurum_medyan'], 4))
    print('Eslesik fark medyan:', round(s['eslesik_fark_medyan'], 4), '| ortalama:', round(s['eslesik_fark_ortalama'], 4))
    print('Eslesik fark p10,p25,p75,p90:', *(round(s[v],4) for v in ('eslesik_fark_q10','eslesik_fark_q25','eslesik_fark_q75','eslesik_fark_q90')))
print('\nSMAPE bakimindan Ridge avantajinin en buyuk oldugu 5 kurum:')
print(result.nsmallest(5,'ridge_eksi_son_saat_smape_yuzde')[['kurum_id','ridge_eksi_son_saat_smape_yuzde','dogrulama_ortak_ornek']].to_string(index=False))
print('\nSMAPE bakimindan Son Saat avantajinin en buyuk oldugu 5 kurum:')
print(result.nlargest(5,'ridge_eksi_son_saat_smape_yuzde')[['kurum_id','ridge_eksi_son_saat_smape_yuzde','dogrulama_ortak_ornek']].to_string(index=False))
print('\nKAYDEDILDI:', OUTPUT)
print('KAYDEDILDI:', SUMMARY)
print('NOT: Zaman boyunca tutarlilik icin haftalik tahmin hatalari gerekir; bu dosyalarda mevcut degil.')
print('27 TAMAMLANDI.')
