"""CESNET-TimeSeries26 / 20 - Aylik trafik profili ve donemsel degisim.

Saatlik 285 kurum verisini kurum kurum, salt okunur tarar. Kayip saatler
sifir yapilmaz; tum-kurum ortak kayip saatleri AYRICA hesaplanir.
Bu betimsel kesif analizidir, mevsimsellik/kavram kaymasi kaniti veya
model secimi degildir. Kurum ve gozlem silinmez.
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
OUT.mkdir(parents=True, exist_ok=True)
METRICS = ('n_flows', 'n_packets', 'n_bytes')
START = pd.Timestamp('2023-10-09T00:00:00Z')
REFERENCE_HOURS = 23902
N_INST = 285
MIN_COVERAGE = 0.90  # Salt betimsel karsilastirma icin uyarici esik
MIN_OBS = 168         # En az 7 gunluk saat gozlemi; yeterlilik kaniti degil

if not ARCHIVE.is_file():
    raise FileNotFoundError(f'Arsiv bulunamadi: {ARCHIVE}')

master_time = pd.date_range(START, periods=REFERENCE_HOURS, freq='h')
master_month = pd.Index(master_time.strftime('%Y-%m'))
months = list(master_month.unique())
expected_by_month = pd.Series(master_month).value_counts().to_dict()
# Veri setinin baslangici/bitisi ay icinde mi? (kismi ay acikca isaretlenir)
partial_month = {}
for month in months:
    year, mo = map(int, month.split('-'))
    period_start = pd.Timestamp(year=year, month=mo, day=1, tz='UTC')
    period_end = period_start + pd.offsets.MonthBegin(1)
    available_hours = int((master_month == month).sum())
    full_hours = int((period_end - period_start) / pd.Timedelta(hours=1))
    partial_month[month] = available_hours != full_hours

# 285 x 23902 ~ 6.8 milyon bool = ~7 MB. Yalnizca zaman var/yok isareti.
obs_count_by_hour = np.zeros(REFERENCE_HOURS, dtype=np.int16)
monthly_rows = []
issues = []
processed = 0
seen_ids = set()

print('=' * 79)
print('20 - CESNET-TIMESERIES26 / AYLIK TRAFIK VE DONEMSEL DEGISIM')
print('Ham veri salt okunur; eksik saatler sifir yapilmaz. Zaman UTC.')
print('Esikler betimseldir; kavram kaymasi/mevsimsellik ispatlanmaz.')
print('=' * 79)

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
        if institution in seen_ids:
            raise RuntimeError(f'Arsivde tekrarli kurum CSV dosyasi: {institution}')
        seen_ids.add(institution)
        stream = tar.extractfile(member)
        if stream is None:
            raise RuntimeError(f'Okunamayan CSV: {name}')
        with stream:
            frame = pd.read_csv(io.BytesIO(stream.read()), usecols=['id_time', *METRICS])
        processed += 1
        ids_num = pd.to_numeric(frame['id_time'], errors='coerce')
        valid_ids = (ids_num.notna() & ids_num.between(0, REFERENCE_HOURS - 1) &
                     (ids_num % 1 == 0))
        if not bool(valid_ids.all()):
            issues.append({'kurum_id': institution, 'sorun': 'Gecersiz id_time',
                           'adet': int((~valid_ids).sum())})
            frame = frame.loc[valid_ids].copy()
            ids_num = ids_num.loc[valid_ids]
        frame['id_time'] = ids_num.astype('int64')
        duplicates = frame['id_time'].duplicated(keep='first')
        if bool(duplicates.any()):
            issues.append({'kurum_id': institution, 'sorun': 'Yinelenen id_time',
                           'adet': int(duplicates.sum())})
            frame = frame.loc[~duplicates].copy()
        ids = frame['id_time'].to_numpy(dtype=np.int64)
        obs_count_by_hour[ids] += 1
        frame['ay_utc'] = master_month.take(ids).to_numpy()
        for metric in METRICS:
            numeric = pd.to_numeric(frame[metric], errors='coerce')
            invalid = ~np.isfinite(numeric.to_numpy(dtype=float)) | (numeric.to_numpy(dtype=float) < 0)
            if invalid.any():
                issues.append({'kurum_id': institution,
                               'sorun': 'Gecersiz ' + metric, 'adet': int(invalid.sum())})
            # Sayi profilini kullanirken yalniz gecerli sayilari kullan; zaman mevcudiyeti korunur.
            frame[metric] = numeric.mask(invalid)

        group = frame.groupby('ay_utc', sort=False)
        for month, g in group:
            entry = {'kurum_id': institution, 'ay_utc': month,
                     'gozlenen_saat': int(len(g))}
            for metric in METRICS:
                values = g[metric].dropna()
                entry[f'{metric}_gecerli_saat'] = int(len(values))
                entry[f'{metric}_medyan'] = float(values.median()) if len(values) else np.nan
                entry[f'{metric}_ortalama'] = float(values.mean()) if len(values) else np.nan
                entry[f'{metric}_p95'] = float(values.quantile(0.95)) if len(values) else np.nan
            monthly_rows.append(entry)
        if processed % 50 == 0:
            print(f'Incelenen kurum: {processed}')
        if processed == N_INST:
            break

if processed != N_INST:
    raise RuntimeError(f'Beklenen kurum={N_INST}, okunan={processed}')

# Tamaminda kayip olan UTC saatlerini AYRI tanimla; tekil kurum zaman kapsamindan cikarma yok.
shared_missing_mask = obs_count_by_hour == 0
shared_by_month = pd.DataFrame({'ay_utc': master_month.to_numpy(),
                                'ortak_kayip': shared_missing_mask.astype(int)})\
    .groupby('ay_utc')['ortak_kayip'].sum().to_dict()
if int(shared_missing_mask.sum()) != 451:
    issues.append({'kurum_id': None, 'sorun': 'Onceki asamadaki 451 ortak saat farkli',
                   'adet': int(shared_missing_mask.sum())})

# Hic gozlem olmayan kurum-ay ciftlerini de ekle (0 trafik diye yorumlanmaz).
full_index = pd.MultiIndex.from_product([sorted(seen_ids), months],
                                        names=['kurum_id', 'ay_utc'])
monthly = pd.DataFrame(monthly_rows).set_index(['kurum_id', 'ay_utc'])\
    .reindex(full_index).reset_index()
monthly['gozlenen_saat'] = monthly['gozlenen_saat'].fillna(0).astype('int64')
for metric in METRICS:
    monthly[f'{metric}_gecerli_saat'] = monthly[f'{metric}_gecerli_saat'].fillna(0).astype('int64')
monthly['takvim_referans_saat'] = monthly['ay_utc'].map(expected_by_month).astype(int)
monthly['tum_kurum_ortak_kayip_saat'] = monthly['ay_utc'].map(shared_by_month).astype(int)
monthly['ortak_haric_degerlendirilebilir_saat'] = (
    monthly['takvim_referans_saat'] - monthly['tum_kurum_ortak_kayip_saat']
)
monthly['ham_kapsam_yuzde'] = 100 * monthly['gozlenen_saat'] / monthly['takvim_referans_saat']
monthly['ortak_haric_kapsam_yuzde'] = np.where(
    monthly['ortak_haric_degerlendirilebilir_saat'] > 0,
    100 * monthly['gozlenen_saat'] / monthly['ortak_haric_degerlendirilebilir_saat'], np.nan
)
monthly['kismi_ay'] = monthly['ay_utc'].map(partial_month).astype(bool)
monthly['on_karsilastirmaya_uygun'] = (
    ~monthly['kismi_ay'] &
    (monthly['gozlenen_saat'] >= MIN_OBS) &
    (monthly['ortak_haric_kapsam_yuzde'] >= 100 * MIN_COVERAGE)
)
monthly = monthly.sort_values(['kurum_id', 'ay_utc']).reset_index(drop=True)

# Ardışık takvim ayları. Karsilastirma yalniz iki ay da betimsel esigi gecerse.
change_rows = []
for institution, group in monthly.groupby('kurum_id', sort=False):
    group = group.sort_values('ay_utc').reset_index(drop=True)
    for i in range(1, len(group)):
        before, after = group.iloc[i - 1], group.iloc[i]
        valid_pair = bool(before['on_karsilastirmaya_uygun'] and after['on_karsilastirmaya_uygun'])
        item = {
            'kurum_id': int(institution),
            'onceki_ay': before['ay_utc'],
            'sonraki_ay': after['ay_utc'],
            'her_iki_ay_yeterli': valid_pair,
            'onceki_ay_kapsam_yuzde': float(before['ortak_haric_kapsam_yuzde']),
            'sonraki_ay_kapsam_yuzde': float(after['ortak_haric_kapsam_yuzde']),
        }
        for metric in METRICS:
            b = before[f'{metric}_medyan']
            a = after[f'{metric}_medyan']
            usable = valid_pair and pd.notna(b) and pd.notna(a)
            item[f'{metric}_medyan_orani'] = (
                float(a / b) if usable and b > 0 else np.nan
            )
            item[f'{metric}_log1p_medyan_farki'] = (
                float(np.log1p(a) - np.log1p(b)) if usable and b >= 0 and a >= 0
                else np.nan
            )
        ratio = item['n_flows_medyan_orani']
        item['akis_medyan_2_kat_degisimi_isareti'] = (
            bool(ratio >= 2 or ratio <= 0.5) if pd.notna(ratio) else False
        )
        change_rows.append(item)
changes = pd.DataFrame(change_rows).sort_values(['kurum_id', 'sonraki_ay'])

monthly_counts = monthly.groupby('ay_utc', as_index=False).agg(
    takvim_referans_saat=('takvim_referans_saat', 'first'),
    ortak_kayip_saat=('tum_kurum_ortak_kayip_saat', 'first'),
    gozlenen_kurum_saat=('gozlenen_saat', 'sum'),
    veri_olan_kurum=('gozlenen_saat', lambda s: int((s > 0).sum())),
    on_karsilastirmaya_uygun_kurum=('on_karsilastirmaya_uygun', 'sum'),
    kurum_kapsam_medyan_yuzde=('ortak_haric_kapsam_yuzde', 'median'),
    kurum_kapsam_min_yuzde=('ortak_haric_kapsam_yuzde', 'min'),
)
monthly_counts['kismi_ay'] = monthly_counts['ay_utc'].map(partial_month).astype(bool)

institution_summary = monthly.groupby('kurum_id', as_index=False).agg(
    gozlem_olan_ay=('gozlenen_saat', lambda s: int((s > 0).sum())),
    karsilastirmaya_uygun_ay=('on_karsilastirmaya_uygun', 'sum'),
    tum_donem_gozlenen_saat=('gozlenen_saat', 'sum'),
    aylik_kapsam_medyan_yuzde=('ortak_haric_kapsam_yuzde', 'median'),
)
change_agg = changes.groupby('kurum_id', as_index=False).agg(
    karsilastirilabilir_ay_cifti=('her_iki_ay_yeterli', 'sum'),
    iki_kat_akis_medyan_degisimi_isareti=('akis_medyan_2_kat_degisimi_isareti', 'sum'),
)
institution_summary = institution_summary.merge(change_agg, on='kurum_id', how='left')
issue_frame = pd.DataFrame(issues, columns=['kurum_id', 'sorun', 'adet'])

files = {
    '20_Kurum_Aylik_Trafik_Profili.tsv': monthly,
    '20_Ardisik_Ay_Degisim_Karsilastirmasi.tsv': changes,
    '20_Aylik_Kapsam_ve_Ortak_Kayip.tsv': monthly_counts,
    '20_Kurum_Donemsel_Degisim_Ozeti.tsv': institution_summary,
    '20_Veri_ve_Zaman_Uyarilari.tsv': issue_frame,
}
for filename, frame in files.items():
    target = OUT / filename
    frame.to_csv(target, sep='\t', index=False, encoding='utf-8-sig')
    print(f'Kaydedildi: {target} | satir={len(frame)}')

report = {
    'analiz': '20 - Aylik profil ve ardışık ay degisimleri',
    'olusturma_utc': datetime.now(timezone.utc).isoformat(),
    'kurum_sayisi': processed,
    'toplam_gozlenen_kurum_saat': int(monthly['gozlenen_saat'].sum()),
    'ay_sayisi': len(months),
    'ortak_kayip_saat': int(shared_missing_mask.sum()),
    'toplam_ay_kurum_kaydi': len(monthly),
    'karsilastirilan_ay_cifti': int(changes['her_iki_ay_yeterli'].sum()),
    'iki_kat_akis_medyan_isareti': int(changes['akis_medyan_2_kat_degisimi_isareti'].sum()),
    'kismi_aylar': [month for month in months if partial_month[month]],
    'uyari_sayisi': len(issues),
    'yorum': 'Kapsam esikleri ve iki kat fark sadece betimsel; istatistiksel anlamlilik, mevsimsellik, concept drift veya ariza kaniti degildir. Ortak kayip saatleri veri kapsam raporunda ayri tutulur. Hicbir model egitilmez ve kurum elenmez.',
}
(OUT / '20_Aylik_Trafik_Analiz_Raporu.json').write_text(
    json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

print('\n=== GENEL OZET ===')
for k, v in report.items():
    print(f'{k}: {v}')
print('\n=== ORTAK KAYIP VE AYLIK KAPSAM (SON 12 AY) ===')
print(monthly_counts.tail(12).to_string(index=False))
print('\n=== ORNEK KURUMLAR / SON 4 AY ===')
print(monthly[monthly.kurum_id.isin([0, 21, 99, 140, 285])]
      .groupby('kurum_id', group_keys=False).tail(4)[
          ['kurum_id','ay_utc','gozlenen_saat','ortak_haric_kapsam_yuzde',
           'n_flows_medyan','n_bytes_medyan','on_karsilastirmaya_uygun']
      ].to_string(index=False))
print('\n=== ARDISIK AY ICIN EN BUYUK AKIS MEDYAN ORANLARI (ESIK UYGUN) ===')
positive = changes.loc[changes['n_flows_medyan_orani'].notna()]
print(positive.nlargest(12, 'n_flows_medyan_orani')[
    ['kurum_id','onceki_ay','sonraki_ay','n_flows_medyan_orani',
     'onceki_ay_kapsam_yuzde','sonraki_ay_kapsam_yuzde']
].to_string(index=False))
print('\n20 TAMAMLANDI. Ham veriler degistirilmedi; model kurulmadı.')
