"""CESNET-TimeSeries26 / 21: Calendar-stratified review of large month-to-month changes.

Exploratory only. Reads the hourly archive and stage-20 outputs without mutation.
UTC hour-of-week medians are compared for shared strata, separately from raw
monthly medians. This does not demonstrate concept drift or a causal change.
"""
from __future__ import annotations

import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
OUT = ROOT / '01_Veri_Analizi'
MONTH_FILE = OUT / '20_Kurum_Aylik_Trafik_Profili.tsv'
CHANGES_FILE = OUT / '20_Ardisik_Ay_Degisim_Karsilastirmasi.tsv'
SHARED_FILE = OUT / '20_Aylik_Kapsam_ve_Ortak_Kayip.tsv'
OUT.mkdir(parents=True, exist_ok=True)
for path in (ARCHIVE, MONTH_FILE, CHANGES_FILE, SHARED_FILE):
    if not path.is_file():
        raise FileNotFoundError(f'Gerekli girdi bulunamadi: {path}')

# The 20th stage already defined the flags and coverage thresholds.
monthly = pd.read_csv(MONTH_FILE, sep='\t', encoding='utf-8-sig')
changes = pd.read_csv(CHANGES_FILE, sep='\t', encoding='utf-8-sig')
shared = pd.read_csv(SHARED_FILE, sep='\t', encoding='utf-8-sig')
flagged = changes.loc[changes['akis_medyan_2_kat_degisimi_isareti'].astype(str).str.lower() == 'true'].copy()
monthly_index = monthly.set_index(['kurum_id', 'ay_utc'])
shared_index = shared.set_index('ay_utc')
months = sorted(monthly['ay_utc'].unique())
START = pd.Timestamp('2023-10-09T00:00:00Z')
EXPECTED_HOURS = 23902
MASTER = pd.date_range(START, periods=EXPECTED_HOURS, freq='h')
# 168 UTC weekday-hour groups; indexing is not influenced by local DST.
HOURWEEK = (MASTER.dayofweek.to_numpy(dtype=np.int16) * 24 +
            MASTER.hour.to_numpy(dtype=np.int16))
MASTER_MONTH = np.asarray(MASTER.strftime('%Y-%m'))
TARGET_METRICS = ('n_flows', 'n_packets', 'n_bytes')
MIN_PER_STRATUM = 2
MIN_SHARED_STRATA = 100  # exploratory safeguard, not a statistical criterion

print('=' * 79)
print('21 - CESNET-TIMESERIES26 / ARDISIK AYLARDA TAKVIM DENGELI DEGISIM')
print('20. asamada isaretlenen ay ciftleri; UTC haftanin gunu x saat kontrolu.')
print('Ham veri salt okunur. Eksik gozlemler sifir degildir. Kavram kaymasi iddia edilmez.')
print('=' * 79)
print('20. asamadan iki kat degisim isareti alan kurum-ay cifti:', len(flagged))

flag_by_inst = {int(k): g.copy() for k, g in flagged.groupby('kurum_id')}
output = []
errors = []
processed = 0
observed_hours = 0

# For each flagged institution, compare the corresponding monthly 168-stratum
# distributions. No model fitting, no use of future test labels.
with tarfile.open(ARCHIVE, mode='r|gz') as tar:
    for member in tar:
        if not member.isfile():
            continue
        name = member.name.replace('\\', '/')
        if not (name.startswith('institutions/agg_1_hour/') and name.endswith('.csv')):
            continue
        try:
            institution = int(Path(name).stem)
        except ValueError:
            continue
        stream = tar.extractfile(member)
        if stream is None:
            raise RuntimeError(f'Arsiv CSV okunamadi: {name}')
        # Non-flagged institutions need not be parsed; still count archive entries.
        processed += 1
        if institution not in flag_by_inst:
            with stream:
                pass
            if processed % 50 == 0:
                print('Tarandi kurum:', processed)
            if processed == 285:
                break
            continue
        with stream:
            df = pd.read_csv(io.BytesIO(stream.read()), usecols=['id_time', *TARGET_METRICS])
        observed_hours += len(df)
        idf = pd.to_numeric(df['id_time'], errors='coerce')
        good = idf.notna() & idf.between(0, EXPECTED_HOURS - 1) & (idf % 1 == 0)
        if not bool(good.all()) or bool(idf.duplicated().any()):
            errors.append({'kurum_id': institution, 'sorun': 'id_time gecersiz veya tekrarli',
                           'adet': int((~good).sum() + idf.duplicated().sum())})
            raise RuntimeError(f'Kurum {institution}: zaman kimligi tutarsiz. Analiz durduruldu.')
        ids = idf.to_numpy(dtype=np.int64)
        df['ay_utc'] = MASTER_MONTH[ids]
        df['utc_hafta_saat'] = HOURWEEK[ids]
        for metric in TARGET_METRICS:
            df[metric] = pd.to_numeric(df[metric], errors='coerce')
            if not np.isfinite(df[metric]).all() or (df[metric] < 0).any():
                raise ValueError(f'Kurum {institution}: {metric} sayisal sorun')
        # Summaries of the conditional medians for each UTC hour-of-week.
        grp = df.groupby(['ay_utc', 'utc_hafta_saat'], sort=False)
        counts = grp.size().rename('sayim')
        strata = {metric: grp[metric].median().rename('medyan')
                  for metric in TARGET_METRICS}
        for pair in flag_by_inst[institution].itertuples(index=False):
            before = str(pair.onceki_ay)
            after = str(pair.sonraki_ay)
            ba = counts.loc[before] if before in counts.index.get_level_values(0) else pd.Series(dtype=float)
            aa = counts.loc[after] if after in counts.index.get_level_values(0) else pd.Series(dtype=float)
            common = ba.index.intersection(aa.index)
            usable = common[(ba.loc[common] >= MIN_PER_STRATUM).to_numpy() &
                            (aa.loc[common] >= MIN_PER_STRATUM).to_numpy()]
            prior_month = monthly_index.loc[(institution, before)]
            next_month = monthly_index.loc[(institution, after)]
            # Monthly observed coverage already excludes shared outages in denominator.
            base = {
                'kurum_id': institution, 'onceki_ay': before, 'sonraki_ay': after,
                'onceki_ay_gozlenen_saat': int(prior_month['gozlenen_saat']),
                'sonraki_ay_gozlenen_saat': int(next_month['gozlenen_saat']),
                'onceki_ay_ortak_haric_kapsam_yuzde': float(prior_month['ortak_haric_kapsam_yuzde']),
                'sonraki_ay_ortak_haric_kapsam_yuzde': float(next_month['ortak_haric_kapsam_yuzde']),
                'onceki_ay_ortak_kayip_saat': int(shared_index.loc[before, 'ortak_kayip_saat']),
                'sonraki_ay_ortak_kayip_saat': int(shared_index.loc[after, 'ortak_kayip_saat']),
                'her_iki_ay_yeterli_20': bool(pair.her_iki_ay_yeterli),
                'ortak_utc_hafta_saat_grubu': len(common),
                'en_az_iki_gozlemli_eslesik_grup': len(usable),
                'eslesik_grup_orani_yuzde': 100 * len(usable) / 168,
                'takvim_dengeli_on_yeterlilik': len(usable) >= MIN_SHARED_STRATA,
            }
            for metric in TARGET_METRICS:
                series = strata[metric]
                p = series.loc[before].reindex(usable) if len(usable) else pd.Series(dtype=float)
                n = series.loc[after].reindex(usable) if len(usable) else pd.Series(dtype=float)
                a = p.to_numpy(dtype=float)
                b = n.to_numpy(dtype=float)
                # Log1p difference permits zeros without an arbitrary epsilon.
                delta = np.log1p(b) - np.log1p(a)
                base[f'{metric}_eslesik_log1p_degisim_medyan'] = (
                    float(np.median(delta)) if len(delta) else np.nan)
                base[f'{metric}_eslesik_exp_log1p_degisim'] = (
                    float(np.exp(np.median(delta))) if len(delta) else np.nan)
                base[f'{metric}_eslesik_artis_grup_yuzde'] = (
                    float(100 * np.mean(b > a)) if len(a) else np.nan)
                base[f'{metric}_eslesik_azalis_grup_yuzde'] = (
                    float(100 * np.mean(b < a)) if len(a) else np.nan)
                # When positive, normal ratio of each matched calendar group.
                pos = a > 0
                ratios = b[pos] / a[pos]
                base[f'{metric}_eslesik_medyan_oran_pozitif_payda'] = (
                    float(np.median(ratios)) if len(ratios) else np.nan)
                base[f'{metric}_onceki_ay_medyan'] = float(prior_month[f'{metric}_medyan'])
                base[f'{metric}_sonraki_ay_medyan'] = float(next_month[f'{metric}_medyan'])
                base[f'{metric}_ham_aylik_medyan_orani'] = (
                    float(next_month[f'{metric}_medyan'] / prior_month[f'{metric}_medyan'])
                    if prior_month[f'{metric}_medyan'] > 0 else np.nan)
            # Difference in directional evidence, descriptive only.
            flow_month_ratio = base['n_flows_ham_aylik_medyan_orani']
            matched = base['n_flows_eslesik_medyan_oran_pozitif_payda']
            base['aylik_ve_eslesik_ayni_yon'] = (
                bool((flow_month_ratio > 1 and matched > 1) or
                     (flow_month_ratio < 1 and matched < 1))
                if np.isfinite(flow_month_ratio) and np.isfinite(matched) else None)
            base['yorum_uyarisi'] = (
                'Ortak kesinti saatleri fazla, takvim bileşimi yanli olabilir'
                if max(base['onceki_ay_ortak_kayip_saat'], base['sonraki_ay_ortak_kayip_saat']) >= 72
                else ('Eslesik takvim hucreleri yetersiz'
                      if len(usable) < MIN_SHARED_STRATA else 'Betimsel, nedensel degil'))
            output.append(base)
        if processed % 50 == 0:
            print('Tarandi kurum:', processed)
        if processed == 285:
            break

if processed != 285:
    raise RuntimeError(f'Beklenen 285, taranan {processed}')
results = pd.DataFrame(output)
if len(results) != len(flagged):
    raise RuntimeError(f'Isaretli cift sayisi uyusmuyor: {len(results)} != {len(flagged)}')
results = results.sort_values(['kurum_id', 'onceki_ay']).reset_index(drop=True)
valid = results.loc[results['takvim_dengeli_on_yeterlilik']]
# An exploratory direction check across the flagged pairs.
summary = pd.DataFrame([{
    'isaretli_ay_cifti': int(len(results)),
    'takvim_dengeli_on_yeterli': int(len(valid)),
    'ortak_kesinti_72_saat_ve_ustu_olan_cift': int(((results['onceki_ay_ortak_kayip_saat'] >= 72) |
                                                  (results['sonraki_ay_ortak_kayip_saat'] >= 72)).sum()),
    'eslesik_ve_aylik_ayni_yon_sayisi': int(valid['aylik_ve_eslesik_ayni_yon'].fillna(False).sum()),
    'eslesik_ve_aylik_ters_yon_sayisi': int((valid['aylik_ve_eslesik_ayni_yon'] == False).sum()),
    'eksik_saatler_sifira_donusturuldu': False,
}])

# Prioritize biggest upward/downward ratios and pairs around May 2026.
priority = results.assign(
    degisim_buyuklugu=np.where(results['n_flows_ham_aylik_medyan_orani'] > 0,
                              abs(np.log(results['n_flows_ham_aylik_medyan_orani'])), np.nan)
).sort_values('degisim_buyuklugu', ascending=False)

files = {
    '21_Takvim_Dengeli_Aylik_Degisim_Denetimi.tsv': results,
    '21_En_Buyuk_Aylik_Degisim_Inceleme_Listesi.tsv': priority.head(50),
    '21_Takvim_Dengeli_Analiz_Ozeti.tsv': summary,
    '21_Veri_Uyarilari.tsv': pd.DataFrame(errors, columns=['kurum_id', 'sorun', 'adet']),
}
for filename, df in files.items():
    dest = OUT / filename
    df.to_csv(dest, sep='\t', index=False, encoding='utf-8-sig')
    print('Kaydedildi:', dest, '| satir:', len(df))
report = {
    'analiz': '21 - UTC hafta-saat hucreleriyle ardisik ay degisim kontrolu',
    'utc': datetime.now(timezone.utc).isoformat(),
    'okunan_kurum_csv': int(processed),
    'aylik_degisim_isareti': int(len(flagged)),
    'yontem': 'Her ay UTC haftanin gunu x saat hucreleri, her ayda en az 2 gozlem olan ortak hucreler; eslesik medyan oranlari ve log1p farklari',
    'uyari': 'Bu betimsel standardizasyon; ay farki, ortak kayip saatleri ve yayinlanan verideki ornekleme yanliligi tam giderilemez. Mevsimsellik veya concept drift kaniti degildir.',
    'ozet': summary.to_dict(orient='records')[0],
}
(OUT / '21_Takvim_Dengeli_Degisim_Raporu.json').write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

print('\n=== GENEL OZET ===')
print(summary.to_string(index=False))
print('\n=== EN BUYUK ARTISLARIN TAKVIM DENGELI KONTROLU ===')
print(results.nlargest(12, 'n_flows_ham_aylik_medyan_orani')[
    ['kurum_id','onceki_ay','sonraki_ay', 'n_flows_ham_aylik_medyan_orani',
     'n_flows_eslesik_medyan_oran_pozitif_payda','en_az_iki_gozlemli_eslesik_grup',
     'aylik_ve_eslesik_ayni_yon', 'yorum_uyarisi']
].to_string(index=False))
print('\n=== MAYIS 2026 ORTAK KESINTI ETKISI OLAN ISARETLER (ILK 12) ===')
may = results[(results['onceki_ay'] == '2026-05') | (results['sonraki_ay'] == '2026-05')]
print(may.head(12)[['kurum_id','onceki_ay','sonraki_ay',
                    'onceki_ay_ortak_kayip_saat','sonraki_ay_ortak_kayip_saat',
                    'n_flows_ham_aylik_medyan_orani',
                    'n_flows_eslesik_medyan_oran_pozitif_payda',
                    'en_az_iki_gozlemli_eslesik_grup']].to_string(index=False))
print('\n21 TAMAMLANDI. Ham veri degistirilmedi; model kurulmadı.')
