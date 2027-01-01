# -*- coding: utf-8 -*-
"""40 - CESNET-TimeSeries26: 31/32 karsilastirilabilir korelasyon denetimi.

Yalnizca 31/32'nin mevcut GELISTIRME donemi raporlarini kullanir.
Hicbir ag verisi arsivini acmaz; bagimsiz test dosyalarini okumaz;
model egitmez, hiperparametre/karar esigi aramaz.

Neden? 31. asamadaki 0.0182 ile 32. asamadaki 0.3951 farkli
bagimli degiskenler (aylik SMAPE farki / aylik SMAPE duzeyi) ve
farkli referanslar (onceki ay / ilk yil) ile elde edilmistir.
Burada ILK-YIL referansli iki gostergeyi AYNI bagimli degisken ve
AYNI kurum-aylar uzerinde, kurum bazinda eslesik kiyasliyoruz.

UYARI: Korelasyonun buyuklugu drift tespiti, erken alarm veya
nedensellik ve istatistiksel anlamlilik kaniti degildir.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(os.environ.get('CESNET_PROJECT_ROOT', '/content/drive/MyDrive/Colab Notebooks'))
OUT = ROOT / '03_Deneyler'
F31 = OUT / '31_Kurum_Ay_Dagilim_Ve_Tahmin_Hatasi.tsv'
F32 = OUT / '32_Kurum_Ay_Kosullu_Iliski_Ve_Hata.tsv'
KEY = ['kurum_id', 'ay_sira', 'ortak_ornek']
MIN_INSTITUTION_MONTHS = 6  # Onceki 31/32 betimsel rho protokolundeki esik
MAX_TEST_START = '2025-10-09T00:00:00Z'

for p in [F31, F32]:
    if not p.is_file():
        raise FileNotFoundError(f'Gelirtirme raporu bulunamadi: {p}')

raw31 = pd.read_csv(F31, sep='\t', encoding='utf-8-sig')
raw32 = pd.read_csv(F32, sep='\t', encoding='utf-8-sig')
need31 = set(KEY) | {
    'sabit_ridge_smape_yuzde', 'sabit_ridge_smape_aylik_fark',
    'w1_ilk_yil_haftalik_duzeltilmis_normalize',
    'w1_onceki_ay_haftalik_duzeltilmis_normalize',
}
need32 = set(KEY) | {'sabit_smape', 'kosullu_mutlak_log_fark_normalize',
    'w1_ilk_yil_haftalik_duzeltilmis_normalize'}
for desc, frame, required in [('31', raw31, need31), ('32', raw32, need32)]:
    absent = sorted(required - set(frame.columns))
    if absent:
        raise RuntimeError(f'{desc}. asama TSV sutunlari eksik: {absent}')
    if frame.duplicated(KEY).any():
        raise RuntimeError(f'{desc}. asama TSV tekrar eden kurum/ay/ornek anahtari iceriyor')
    if frame[KEY].isna().any().any():
        raise RuntimeError(f'{desc}. asama TSV eksik anahtar iceriyor')
    if not frame['ay_sira'].between(1, 12).all():
        raise RuntimeError(f'{desc}. asama beklenmeyen ay numarasi iceriyor')
    if not (frame['ortak_ornek'] >= 100).all():
        raise RuntimeError(f'{desc}. asama 100 altinda ortak ornek iceriyor')

if len(raw31) != 3297 or len(raw32) != 3297:
    raise RuntimeError(f'Beklenen 3297 kurum-ay: 31={len(raw31)}, 32={len(raw32)}')
if raw31.kurum_id.nunique() != 276 or raw32.kurum_id.nunique() != 276:
    raise RuntimeError('Beklenen 276 kurumluk GELISTIRME kohortu degisti')

f31 = raw31[KEY + [
    'sabit_ridge_smape_yuzde', 'sabit_ridge_smape_aylik_fark',
    'w1_ilk_yil_haftalik_duzeltilmis_normalize',
    'w1_onceki_ay_haftalik_duzeltilmis_normalize',
]].copy()
f32 = raw32[KEY + [
    'sabit_smape', 'kosullu_mutlak_log_fark_normalize',
    'w1_ilk_yil_haftalik_duzeltilmis_normalize',
]].copy()
merged = f31.merge(f32, on=KEY, how='outer', validate='one_to_one',
                   suffixes=('_31', '_32'), indicator=True)
if len(merged) != 3297 or not merged['_merge'].eq('both').all():
    bad = merged.loc[merged['_merge'].ne('both'), KEY + ['_merge']]
    raise RuntimeError(f'31/32 kurum-ay eslesmesi bozuk:\n{bad.head(10)}')
merged.drop(columns=['_merge'], inplace=True)
merged.sort_values(['kurum_id','ay_sira'], inplace=True)
merged.reset_index(drop=True, inplace=True)

# Onceki asama dosyalarinin kendi aralarindaki sayisal uyumunu denetle.
def equal_with_nan(left, right, name, tol=0.00003):
    a = pd.to_numeric(left, errors='raise').to_numpy(dtype=float)
    b = pd.to_numeric(right, errors='raise').to_numpy(dtype=float)
    if not np.array_equal(np.isnan(a), np.isnan(b)):
        raise RuntimeError(f'Uyumsuz eksik deger maskesi: {name}')
    if not np.isfinite(a[~np.isnan(a)]).all() or not np.isfinite(b[~np.isnan(b)]).all():
        raise RuntimeError(f'Sonlu olmayan veri: {name}')
    if not np.allclose(a, b, atol=tol, rtol=0, equal_nan=True):
        raise RuntimeError(f'31/32 sayisal veri eslesmedi: {name}, maksimum sapma={np.nanmax(np.abs(a-b))}')

equal_with_nan(merged['sabit_ridge_smape_yuzde'], merged['sabit_smape'], 'sabit Ridge SMAPE')
equal_with_nan(merged['w1_ilk_yil_haftalik_duzeltilmis_normalize_31'],
               merged['w1_ilk_yil_haftalik_duzeltilmis_normalize_32'],
               'ilk yil referansli marjinal W1')

# Aylik hata farki ANCAK pes pese iki uygun ay varsa tanimlidir.
expected_delta = merged.groupby('kurum_id')['sabit_ridge_smape_yuzde'].diff()
prior_month = merged.groupby('kurum_id')['ay_sira'].shift()
expected_delta.loc[(merged['ay_sira'] - prior_month) != 1] = np.nan
equal_with_nan(merged['sabit_ridge_smape_aylik_fark'], expected_delta,
               'onceki uygun ayla ardısik SMAPE farki', tol=0.00003)

frame = merged[KEY].copy()
frame['marjinal_ilk_yil_w1'] = merged['w1_ilk_yil_haftalik_duzeltilmis_normalize_31']
frame['kosullu_ilk_yil_fark'] = merged['kosullu_mutlak_log_fark_normalize']
frame['marjinal_onceki_ay_w1'] = merged['w1_onceki_ay_haftalik_duzeltilmis_normalize']
frame['sabit_ridge_smape_duzeyi'] = merged['sabit_ridge_smape_yuzde']
frame['sabit_ridge_smape_aylik_farki'] = merged['sabit_ridge_smape_aylik_fark']
for name in frame.columns[3:]:
    frame[name] = pd.to_numeric(frame[name], errors='raise')
    if not np.isfinite(frame[name].dropna()).all():
        raise RuntimeError(f'Sonlu olmayan metrik: {name}')

MARG = 'marjinal_ilk_yil_w1'
COND = 'kosullu_ilk_yil_fark'
PREV = 'marjinal_onceki_ay_w1'
OUTCOMES = [
    ('smape_duzeyi', 'sabit_ridge_smape_duzeyi'),
    ('smape_aylik_farki', 'sabit_ridge_smape_aylik_farki'),
]

def rank_rho(a, b, min_n=MIN_INSTITUTION_MONTHS):
    if len(a) < min_n or pd.Series(a).nunique() < 2 or pd.Series(b).nunique() < 2:
        return float('nan')
    val = float(spearmanr(a, b).statistic)
    return val if np.isfinite(val) else float('nan')

rows = []
month_rows = []
summary = []
for outcome_name, target in OUTCOMES:
    # Ayni hedef degiskeni, ayni kurum-aylar, iki ilk-yil referansli gosterge.
    valid = frame.dropna(subset=[MARG, COND, target]).copy()
    if outcome_name == 'smape_aylik_farki' and (valid['ay_sira'] == 1).any():
        raise RuntimeError('Ilk ay icin onceki aya SMAPE farki tanimli olamaz')
    if not len(valid):
        raise RuntimeError(f'Karsilastirilabilir ornek bulunamadi: {outcome_name}')

    for kid in sorted(frame['kurum_id'].unique()):
        g = valid.loc[valid['kurum_id'].eq(kid)]
        rho_m = rank_rho(g[MARG], g[target])
        rho_c = rank_rho(g[COND], g[target])
        # Yalniz aylik hata farki icin, 31'de kullanilan onceki ay W1'i
        # eslesik ORTAK orneklemde yardimci olarak kaydet. Ilk yil W1 ile
        # ayni bazin olcusu DEGILDIR, dogrudan rekabete sokulmamali.
        prior = g.dropna(subset=[PREV])
        rho_prev = rank_rho(prior[PREV], prior[target]) if outcome_name == 'smape_aylik_farki' else np.nan
        paired_valid = np.isfinite(rho_m) and np.isfinite(rho_c)
        rows.append(dict(kurum_id=int(kid), hedef=outcome_name,
            esit_ornek_ay=int(len(g)), rho_marjinal_ilk_yil=rho_m,
            rho_kosullu_ilk_yil=rho_c,
            rho_marjinal_onceki_ay_yardimci=rho_prev,
            eslesik_iki_rho_gecerli=bool(paired_valid),
            rho_kosullu_eksi_marjinal=(rho_c-rho_m) if paired_valid else np.nan,
            mutlak_rho_kosullu_eksi_marjinal=(abs(rho_c)-abs(rho_m)) if paired_valid else np.nan))

    for ay, g in valid.groupby('ay_sira', sort=True):
        month_rows.append(dict(hedef=outcome_name, ay_sira=int(ay),
            ortak_kurum=int(len(g)),
            kesitsel_rho_marjinal_ilk_yil=rank_rho(g[MARG],g[target],min_n=10),
            kesitsel_rho_kosullu_ilk_yil=rank_rho(g[COND],g[target],min_n=10)))

    this = pd.DataFrame([r for r in rows if r['hedef'] == outcome_name])
    both = this.loc[this['eslesik_iki_rho_gecerli']]
    if len(both) == 0:
        raise RuntimeError(f'Hic kurumda iki gosterge korelasyonu eslesmedi: {outcome_name}')
    summary.append(dict(hedef=outcome_name,
        hedefin_ortak_kurum_ay_sayisi=int(len(valid)),
        iki_rho_eslesik_kurum=int(len(both)),
        kurum_basi_medyan_rho_marjinal=float(both['rho_marjinal_ilk_yil'].median()),
        kurum_basi_medyan_rho_kosullu=float(both['rho_kosullu_ilk_yil'].median()),
        medyan_eslesik_rho_farki_kosullu_eksi_marjinal=float(both['rho_kosullu_eksi_marjinal'].median()),
        medyan_eslesik_mutlak_rho_farki=float(both['mutlak_rho_kosullu_eksi_marjinal'].median()),
        kosullu_daha_buyuk_mutlak_rho_kurum=int((both['mutlak_rho_kosullu_eksi_marjinal']>0).sum()),
        marjinal_daha_buyuk_mutlak_rho_kurum=int((both['mutlak_rho_kosullu_eksi_marjinal']<0).sum()),
        esit_mutlak_rho_kurum=int((both['mutlak_rho_kosullu_eksi_marjinal']==0).sum())))

inst = pd.DataFrame(rows).sort_values(['hedef','kurum_id']).reset_index(drop=True)
month = pd.DataFrame(month_rows).sort_values(['hedef','ay_sira']).reset_index(drop=True)
agg = pd.DataFrame(summary)

output_files = {
    '40_Ortak_Kurum_Ay_Girdileri.tsv':frame,
    '40_Kurum_Ici_Eslesik_Korelasyonlar.tsv':inst,
    '40_Korelasyon_Karsilastirma_Ozeti.tsv':agg,
    '40_Aylik_Kesitsel_Korelasyonlar.tsv':month,
}
OUT.mkdir(parents=True,exist_ok=True)
for name, tab in output_files.items():
    path = OUT/name
    if path.exists():
        raise FileExistsError(f'40. asama mevcut raporun uzerine yazilmadi: {path}')

protocol = dict(asama=40,
    yontem='Gelistirme TSV raporlarinin sonradan yapilan eslesik Spearman denetimi',
    kaynaklar=[F31.name,F32.name],
    bagimsiz_test_kullanildi=False, ham_arsiv_acildi=False, model_egitildi=False,
    kurum=int(frame.kurum_id.nunique()), kurum_ay=int(len(frame)),
    eslesik_iki_gosterge=[MARG,COND],
    hedefler=[v for _,v in OUTCOMES],
    onceki_ay_W1_yalniz_yardimci=True,
    asgari_kurum_ici_ay=MIN_INSTITUTION_MONTHS,
    istatistiksel_anlamlilik_veya_nedensellik_iddiasi=False,
    sinirlar=[
      'Kurum ici aylar otokorelasyonludur; klasik p-degeri ve bagimsiz ornek guven araligi raporlanmaz.',
      'Ayni ayin hedef verisinden uretildigi icin korelasyon bir erken alarm veya ongoru gucu degildir.',
      'Kosullu gosterge tam P(Y|X) degil, lag1 ve gun parcasi altinda parcali ortalama farkidir.',
      'Ilk yil referansli iki gostergenin sayisal olcekleri birbirinden farklidir.',
      'Ilk yil referansli marjinal W1 ile onceki ay referansli W1 farkli sorulara yanit verir.',
      'Gelistirme doneminde daha once gorulen iliskiler uzerine kurulan bu karsilastirma kesifseldir.',
      'Birden cok aylik korelasyon veya korelasyon buyuklugu concept driftin nedensel kaniti degildir.',
    ])
json_path = OUT / '40_Korelasyon_Denetimi_Protokolu.json'
md_path = OUT / '40_Bulgular_ve_Yorum_Sablonu.md'
for p in (json_path, md_path):
    if p.exists():
        raise FileExistsError(f'40. asama mevcut raporun uzerine yazilmadi: {p}')

for name, tab in output_files.items():
    tab.to_csv(OUT/name, sep='\t', index=False, encoding='utf-8-sig', float_format='%.8f')
json_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding='utf-8')
lines = [
    '# 40. Asama — 31/32 Korelasyonlarinin Esit Hata Degiskenleriyle Denetimi',
    '',
    'Bu analiz yalnizca gelistirme donemi kurum-ay TSV raporlarini kullanmistir.',
    'Bagimsiz test, ham trafik arsivi ve yeni model egitimi KULLANILMAMISTIR.',
    '',
    '## Kurum ici eslesik Spearman ozetleri',
    '',
    '| Hedef | Ortak kurum-ay | Eslesik kurum | Marjinal W1 medyan rho | Kosullu fark medyan rho | Eslesik rho farki medyani |',
    '|---|---:|---:|---:|---:|---:|',
]
for r in summary:
    lines.append('| {hedef} | {hedefin_ortak_kurum_ay_sayisi} | {iki_rho_eslesik_kurum} | {kurum_basi_medyan_rho_marjinal:.4f} | {kurum_basi_medyan_rho_kosullu:.4f} | {medyan_eslesik_rho_farki_kosullu_eksi_marjinal:.4f} |'.format(**r))
lines += [
    '',
    '## Bilimsel yorum sinirlari',
    '',
    '- Ilk yil referansli iki gosterge ayni hata duzeyi veya aylik hata farki ile ayni kurum-aylar uzerinde karsilastirildi.',
    '- Bir gorunen korelasyon farki model bozulmasini onceden kestirme, drift tespiti veya nedensel etkiyi kanitlamaz.',
    '- Eslesik rho farki medyani, iki grup rho medyaninin farkindan farkli olabilir.',
    '- Bir sonraki model secimi icin bu sonradan yapilan inceleme kullanilmamalidir; bagimsiz test kilidi korunur.',
]
md_path.write_text('\n'.join(lines)+'\n', encoding='utf-8')

print('=' * 80)
print('40 - CESNET / 31-32 KARSILASTIRILABILIR KORELASYON DENETIMI')
print('GELISTIRME RAPORLARI | MODEL EGITIMI YOK | HAM VERI YOK | TEST YOK | CPU')
print('=' * 80)
print('31/32 ortak kurum:',frame['kurum_id'].nunique(),'| kurum-ay:',len(frame))
print('\n=== AYNI HATA DEGISKENLERINDE ESLESIK KURUM ICI KORELASYONLAR ===')
print(agg.round(4).to_string(index=False))
print('\n=== AYLIK KURUMLAR ARASI BETIMSEL KORELASYON ===')
print(month.round(4).to_string(index=False))
print('\n=== KONTROLLER ===')
print('31/32 hata duzeyi birebir:', 'EVET')
print('31/32 ilk-yil W1 birebir:', 'EVET')
print('Ardisik aylik SMAPE farki tutarliligi:', 'EVET')
print('Eslesik kurum-ay maske:', 'EVET')
for name in [*output_files, json_path.name, md_path.name]:
    print('Kaydedildi:', OUT/name)
print('40 TAMAMLANDI: Kesifsel betimsel denetim; yeni test veya model secimi DEGIL.')
