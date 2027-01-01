# -*- coding: utf-8 -*-
"""37 - CESNET-TimeSeries26: four-strategy integrated retrospective analysis.

Read-only consolidation of stage 30 Ridge and stage 36 HGB reports.
No raw data loading, no fitting, no touching independent test.

IMPORTANT: Whole-period scores are loaded directly from stage 30 and 36;
they are NEVER reconstructed by averaging monthly SMAPE/WAPE. This prevents
incorrect aggregation for nonlinear error metrics.

The model comparison is exploratory development-period evidence. Any later
independent-test protocol must be preregistered before opening test targets.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
OUT = ROOT / '03_Deneyler'
IN = {
    'ridge_month': OUT / '30_Kurum_Ay_Model_Yasi_Metrikleri.tsv',
    'ridge_whole': OUT / '30_Kurum_Tum_Donem_Strateji_Metrikleri.tsv',
    'hgb_month': OUT / '36_Kurum_Ay_HGB_Strateji_Metrikleri.tsv',
    'hgb_whole': OUT / '36_Kurum_Tum_Donem_HGB_Metrikleri.tsv',
    'cost_hgb': OUT / '36_HGB_Toplam_Fit_Maliyeti.tsv',
}
for name, path in IN.items():
    if not path.is_file():
        raise FileNotFoundError(f'Eksik rapor: {name} => {path}')
OUT.mkdir(parents=True, exist_ok=True)
read = {name: pd.read_csv(path, sep='\t', encoding='utf-8-sig') for name, path in IN.items()}
SELECT = {
    'ridge_sabit_eski': 'Ridge - sabit',
    'ridge_aylik_expanding': 'Ridge - aylik expanding',
    'hgb_sabit': 'HGB - sabit',
    'hgb_aylik_expanding': 'HGB - aylik expanding',
}
METRICS = ['smape_yuzde', 'wape_yuzde', 'mae']
INDEX_M = ['kurum_id', 'ay_sira']
INDEX_W = ['kurum_id']
EXPECTED_N = 276
EXPECTED_MONTH_PAIRS = 3297


def prepare(names, key_cols, period):
    frames = []
    for dataset, allowed in names:
        df = read[dataset]
        needed = set(key_cols + ['strateji', 'ortak_ornek'] + METRICS)
        if not needed.issubset(df.columns):
            raise RuntimeError(f'{dataset}: eksik sutunlar: {sorted(needed - set(df.columns))}')
        df = df.loc[df['strateji'].isin(allowed)].copy()
        if len(df) == 0 or df.duplicated(key_cols + ['strateji']).any():
            raise RuntimeError(f'{dataset}: bos ya da tekrarli kayit')
        if df[METRICS + ['ortak_ornek']].isna().any().any():
            raise RuntimeError(f'{dataset}: eksik metrik/ornek')
        if (df['ortak_ornek'] < 100).any():
            raise RuntimeError(f'{dataset}: yetersiz ornek')
        frames.append(df[key_cols + ['strateji', 'ortak_ornek'] + METRICS])
    merged = pd.concat(frames, ignore_index=True)
    unique_pairs = merged[key_cols].drop_duplicates()
    if merged.duplicated(key_cols + ['strateji']).any():
        raise RuntimeError(f'{period}: tekrarlanan strateji')
    if (merged.groupby(key_cols)['strateji'].nunique() != 4).any():
        raise RuntimeError(f'{period}: dort stratejinin ortak destegi saglanmiyor')
    if (merged.groupby(key_cols)['ortak_ornek'].nunique() != 1).any():
        raise RuntimeError(f'{period}: Ridge / HGB ornek sayilari farkli')
    for k in METRICS:
        if not np.isfinite(merged[k]).all():
            raise RuntimeError(f'{period}: sonlu olmayan metrik {k}')
    return merged.sort_values(key_cols + ['strateji']).reset_index(drop=True), unique_pairs

monthly, monthly_pairs = prepare([
    ('ridge_month', ['ridge_sabit_eski', 'ridge_aylik_expanding']),
    ('hgb_month', ['hgb_sabit', 'hgb_aylik_expanding']),
], INDEX_M, 'aylik')
whole, whole_pairs = prepare([
    ('ridge_whole', ['ridge_sabit_eski', 'ridge_aylik_expanding']),
    ('hgb_whole', ['hgb_sabit', 'hgb_aylik_expanding']),
], INDEX_W, 'tum donem')
if len(monthly_pairs) != EXPECTED_MONTH_PAIRS or len(whole_pairs) != EXPECTED_N:
    raise RuntimeError(f'Beklenmeyen kapsam: {len(whole_pairs)} kurum, {len(monthly_pairs)} kurum-ay')
if set(monthly['kurum_id']) != set(whole['kurum_id']):
    raise RuntimeError('Aylik ve tum donem kurum kimlikleri eslesmiyor')

# For each institution, verify sample counts across strategies *and* across
# monthly vs whole-period reports. This does not substitute for a timestamp
# mask audit: 30/36 already perform that audit via upstream replication checks.
monthly_n = monthly.loc[monthly['strateji'].eq('hgb_sabit')].groupby('kurum_id')['ortak_ornek'].sum().sort_index()
whole_n = whole.loc[whole['strateji'].eq('hgb_sabit')].set_index('kurum_id')['ortak_ornek'].sort_index()
if not monthly_n.equals(whole_n):
    raise RuntimeError('Aylik ve tum donem ornek toplamlari uyusmuyor')

# Fixed and updating strategies share exact same samples by institution/month.
# Distinctive summaries: median of strategy scores vs median of paired differences.
full_overview = whole.groupby('strateji', as_index=False).agg(
    kurum=('kurum_id', 'nunique'),
    toplam_kurum_saat=('ortak_ornek', 'sum'),
    smape_kurum_medyan=('smape_yuzde', 'median'),
    smape_kurum_ortalama=('smape_yuzde', 'mean'),
    wape_kurum_medyan=('wape_yuzde', 'median'),
    mae_kurum_medyan=('mae', 'median'),
)
full_overview['model_adi'] = full_overview['strateji'].map(SELECT)
monthly_overview = monthly.groupby(['ay_sira', 'strateji'], as_index=False).agg(
    kurum=('kurum_id', 'nunique'),
    smape_kurum_medyan=('smape_yuzde', 'median'),
    smape_kurum_ortalama=('smape_yuzde', 'mean'),
    wape_kurum_medyan=('wape_yuzde', 'median'),
    mae_kurum_medyan=('mae', 'median'),
)
monthly_overview['model_adi'] = monthly_overview['strateji'].map(SELECT)


def paired_comparison(df, keys, description):
    wide = df.pivot(index=keys, columns='strateji', values='smape_yuzde')
    comparisons = [
        ('HGB sabit - Ridge sabit', 'hgb_sabit', 'ridge_sabit_eski'),
        ('HGB aylik - Ridge aylik', 'hgb_aylik_expanding', 'ridge_aylik_expanding'),
        ('HGB aylik - HGB sabit', 'hgb_aylik_expanding', 'hgb_sabit'),
        ('Ridge aylik - Ridge sabit', 'ridge_aylik_expanding', 'ridge_sabit_eski'),
        ('HGB aylik - Ridge sabit', 'hgb_aylik_expanding', 'ridge_sabit_eski'),
        ('HGB sabit - Ridge aylik', 'hgb_sabit', 'ridge_aylik_expanding'),
    ]
    item_rows, summary_rows = [], []
    for label, a, b in comparisons:
        d = wide[a] - wide[b]
        for ix, val in d.items():
            if not isinstance(ix, tuple):
                ix = (ix,)
            item_rows.append({**dict(zip(keys, ix)), 'karsilastirma': label,
                              'birinci_strateji': a, 'ikinci_strateji': b,
                              'birinci_eksi_ikinci_smape_puan': float(val)})
        summary_rows.append({
            'karsilastirma': label, 'eslesik_birim': description,
            'n': int(d.size), 'medyan_fark_puan': float(d.median()),
            'ortalama_fark_puan': float(d.mean()),
            'q10_fark_puan': float(d.quantile(0.1)),
            'q90_fark_puan': float(d.quantile(0.9)),
            'ilk_model_iyi': int((d < -1e-9).sum()),
            'ikinci_model_iyi': int((d > 1e-9).sum()),
            'esit': int((d.abs() <= 1e-9).sum()),
        })
    return pd.DataFrame(item_rows), pd.DataFrame(summary_rows)

whole_diffs, whole_diff_summary = paired_comparison(whole, INDEX_W, 'kurum/tum_donem')
month_diffs, month_diff_summary = paired_comparison(monthly, INDEX_M, 'kurum-ay')
month_diff_by_month = month_diffs.groupby(['ay_sira', 'karsilastirma'], as_index=False).agg(
    eslesik_kurum=('kurum_id','nunique'),
    medyan_fark_puan=('birinci_eksi_ikinci_smape_puan','median'),
    ortalama_fark_puan=('birinci_eksi_ikinci_smape_puan','mean'),
    ilk_model_iyi=('birinci_eksi_ikinci_smape_puan',lambda a:int((a < -1e-9).sum())),
    ikinci_model_iyi=('birinci_eksi_ikinci_smape_puan',lambda a:int((a > 1e-9).sum())),
)

# Four-way institution and institution-month winner counts. For ties, preserve
# all tied strategies; no arbitrary preferred winner.
def wins(df, keys):
    wide = df.pivot(index=keys, columns='strateji', values='smape_yuzde')
    best = wide.min(axis=1)
    masks = wide.sub(best, axis=0).abs().le(1e-9)
    winner_counts = masks.sum(axis=1)
    rows = []
    for strategy in SELECT:
        rows.append({'strateji':strategy, 'model_adi':SELECT[strategy],
                     'tek_basina_en_iyi':int((masks[strategy] & winner_counts.eq(1)).sum()),
                     'esitlik_dahil_en_iyi':int(masks[strategy].sum())})
    return pd.DataFrame(rows), int(winner_counts.gt(1).sum())

whole_winners, whole_ties = wins(whole, INDEX_W)
month_winners, month_ties = wins(monthly, INDEX_M)

# Monthly accuracy ranks are descriptive and cannot establish drift causality.
month_scores = monthly.pivot_table(index='ay_sira', columns='strateji', values='smape_yuzde', aggfunc='median')
month_scores = month_scores.reset_index()

# Costs are read, not inferred from approximation; Ridge stage-30 report
# contains timing but does not contain a guaranteed per-strategy cost TSV.
# Keep Ridge cost blank rather than fabricate a comparison.
hgb_cost = read['cost_hgb'].copy()
required_cost = {'strateji','toplam_fit_saniye','model_fit_olayi'}
if not required_cost.issubset(hgb_cost):
    raise RuntimeError(f'36. asama maliyet sutunlari eksik: {required_cost-set(hgb_cost)}')

# Explicitly delineate interpretation and final-test plan in structured report.
protocol = {
    'asama': 37,
    'adi': 'AS1-AS2-AS3 butunlesik dort strateji arastirma degerlendirmesi',
    'veri_donemi': {'ilk_egitim': '2023-10-09 / 2024-10-08 UTC',
                   'gelistirme_degerlendirme': '2024-10-09 / 2025-10-08 UTC',
                   'bagimsiz_test': '2025-10-09 / 2026-06-30 UTC; KULLANILMADI'},
    'kaynaklar': {name:str(path) for name,path in IN.items()},
    'kurum': len(whole_pairs), 'ortak_kurum_ay': len(monthly_pairs),
    'kurum_saat_toplami_bir_strateji': int(whole_n.sum()),
    'aylik_ve_tum_donem_ornek_eslesmesi': True,
    'islem': 'Yalnizca onceki kayitli metrik raporlarini okuma ve birlestirme; fit yok',
    'olcum': 'Tum donem metrikleri dogrudan onceki modellerin bireysel tum-donem tahmin raporlarindan okunur',
    'gosterge': 'Negatif birinci-eksi-ikinci SMAPE farki birinci strateji lehine',
    'bilimsel_sinirlar': [
        'Gelistirme doneminde modeller daha once karsilastirilmistir; kesifsel bulgular final test performansi degildir.',
        'Kurum bazli toplamlardan saatlik eslesik hata dagilimi veya kurumsal anlamlilik testi cikarsanamaz.',
        'Egitim veri buyuklugu ve guncelligi aylik expanding stratejide birlikte degisir.',
        'Modellerin farkli performans gostermesi, concept drift tespitini veya nedenini kanitlamaz.',
        'Kayitli kurum-ay ornek sayisi eslesmesi, ham saat kimliklerini tek basina dogrulamaz; onceki 30/35/36 denetimleri esas alinir.',
        'Ridge ve HGB maliyetleri farkli deneylerden geldiginden kontrollu donanim benchmarki degildir.',
        'Bagimsiz test henuz acilmadi. Test protokolu, dort stratejinin hepsini raporlayacak sekilde onceden sabitlenmeli.',
        'Testte her tahmin zamaninda yalnizca o ana kadar elde edilebilen hedef etiketler ve gecikmeli ozellikler kullanilabilir.',
    ],
    'on_tanimli_sonraki_test_plani': {
        'karsilastirilacak_stratejiler': list(SELECT),
        'kurum': 276,
        'ana_metrik': 'Kurum bazli tum-donem SMAPE ve eslesik strateji farklari',
        'ikincil_metrikler': ['MAE','WAPE','kurum icinde hangi strateji daha iyi','fit maliyeti'],
        'yeniden_egitim': 'Ay basi, expanding, gelistirmede belirlenen sabit hiperparametreler',
        'uyari': 'Testte yeniden egitim ve geri bakisli gecikmelerin nedenselligi veri erisilebilirligiyle ayrica denetlenmeli; test sonu secim/tuning yok.',
    },
}

exports = {
    '37_Dort_Strateji_Tum_Donem_Ozet.tsv': full_overview,
    '37_Dort_Strateji_Aylik_Ozet.tsv': monthly_overview,
    '37_Tum_Donem_Kurum_Eslesik_SMAPE_Farklari.tsv': whole_diffs,
    '37_Tum_Donem_Eslesik_SMAPE_Ozeti.tsv': whole_diff_summary,
    '37_Aylik_Kurum_Eslesik_SMAPE_Farklari.tsv': month_diffs,
    '37_Aylik_Eslesik_SMAPE_Ozeti.tsv': month_diff_by_month,
    '37_Aylik_Medyan_SMAPE_Matrisi.tsv': month_scores,
    '37_Tum_Donem_Dortlu_Kazananlar.tsv': whole_winners,
    '37_Aylik_Dortlu_Kazananlar.tsv': month_winners,
    '37_HGB_Kayitli_Fit_Maliyetleri.tsv': hgb_cost,
}

print('='*80)
print('37 - CESNET / AS1-AS2-AS3 / DORT STRATEJI ENTEGRE DEGERLENDIRME')
print('Yalnizca 30 ve 36. asama raporlari | YENI EGITIM YOK | TEST YOK | CPU')
print('='*80)
print('Ortak kapsam:', len(whole_pairs),'kurum,',len(monthly_pairs),
      'kurum-ay,',int(whole_n.sum()),'kurum-saat (strateji basina)')
print('\n=== TUM DONEM KURUM MEDYANLARI ===')
print(full_overview[['strateji','kurum','smape_kurum_medyan','wape_kurum_medyan','mae_kurum_medyan']].round(5).to_string(index=False))
print('\n=== TUM DONEM KURUM ESLESiK FARKLARI ===')
print(whole_diff_summary[['karsilastirma','n','medyan_fark_puan','ortalama_fark_puan','ilk_model_iyi','ikinci_model_iyi']].round(5).to_string(index=False))
print('\n=== DORTLU KAZANAN STRATEJI (KURUM) ===')
print(whole_winners.to_string(index=False))
print('Esitlik bulunan kurum:',whole_ties,'| kurum-ay:',month_ties)
print('\n=== AYLIK KURUM MEDYANI SMAPE ===')
print(month_scores.round(4).to_string(index=False))
print('\n=== KAYITLI HGB FIT MALIYETI ===')
print(hgb_cost.round(4).to_string(index=False))
for name, table in exports.items():
    target = OUT / name
    table.to_csv(target, sep='\t', index=False, encoding='utf-8-sig', float_format='%.8f')
    print('Kaydedildi:',target,'| satir:',len(table))
protocol['dortlu_esitlik_kurum'] = whole_ties
protocol['dortlu_esitlik_kurum_ay'] = month_ties
path = OUT / '37_AS1_AS2_AS3_Butunlesik_Degerlendirme_Protokolu.json'
path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
print('Kaydedildi:',path)
print('37 TAMAMLANDI: AS1-3 kesifsel entegrasyon, test korunuyor.')
