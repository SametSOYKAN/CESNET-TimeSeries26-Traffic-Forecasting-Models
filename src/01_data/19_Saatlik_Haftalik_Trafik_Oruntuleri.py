"""CESNET-TimeSeries26 / 19 - Saatlik ve haftalik trafik oruntuleri.

285 kurumun SADECE saatlik CSV verilerini salt okunur tarar.
Ham arşivi, kurum satirlarini veya zaman serilerini degistirmez.
Yalniz gozlenen kayitlar uzerinden betimsel istatistik uretir.
UTC saat dilimi kullanilir. Sezonluk/periyodik nedensellik iddiasi yoktur.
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

START_UTC = pd.Timestamp('2023-10-09T00:00:00Z')
REFERENCE_HOURS = 23902
METRICS = ('n_flows', 'n_packets', 'n_bytes')

if not ARCHIVE.is_file():
    raise FileNotFoundError(f'Arşiv bulunamadi: {ARCHIVE}')

hourly_rows, weekday_rows, institution_rows, issues = [], [], [], []
processed = 0

print('=' * 78)
print('19 - CESNET-TIMESERIES26 / SAATLIK VE HAFTALIK TRAFIK ORUNTULERI')
print('Yalniz gozlenen saatler; eksik saatler sifir yapilmaz. Tum saatler UTC.')
print('Ham arsiv salt okunur. Model kurulmuyor; mevsimsellik kanitlanmiyor.')
print('=' * 78)

with tarfile.open(ARCHIVE, mode='r|gz') as archive:
    for member in archive:
        if not member.isfile():
            continue
        name = member.name.replace('\\', '/')
        if not (name.startswith('institutions/agg_1_hour/') and name.endswith('.csv')):
            continue
        try:
            institution_id = int(Path(name).stem)
        except ValueError:
            continue
        stream = archive.extractfile(member)
        if stream is None:
            continue
        with stream:
            frame = pd.read_csv(io.BytesIO(stream.read()), usecols=['id_time', *METRICS])
        processed += 1
        frame['id_time'] = pd.to_numeric(frame['id_time'], errors='coerce')
        valid_id = frame['id_time'].notna() & frame['id_time'].between(0, REFERENCE_HOURS - 1) & (frame['id_time'] % 1 == 0)
        if not bool(valid_id.all()):
            issues.append({'kurum_id': institution_id, 'sorun': 'Gecersiz id_time', 'kayit': int((~valid_id).sum())})
            frame = frame.loc[valid_id].copy()
        if frame['id_time'].duplicated().any():
            issues.append({'kurum_id': institution_id, 'sorun': 'Yinelenen id_time', 'kayit': int(frame['id_time'].duplicated().sum())})
            frame = frame.drop_duplicates('id_time', keep='first')
        for metric in METRICS:
            frame[metric] = pd.to_numeric(frame[metric], errors='coerce')
            invalid = (~np.isfinite(frame[metric].to_numpy(dtype=float))) | (frame[metric] < 0).to_numpy(dtype=bool)
            if invalid.any():
                issues.append({'kurum_id': institution_id, 'sorun': 'Gecersiz ' + metric, 'kayit': int(invalid.sum())})
                frame = frame.loc[~invalid].copy()
        if frame.empty:
            issues.append({'kurum_id': institution_id, 'sorun': 'Gecerli saat kaydi yok', 'kayit': 0})
            continue

        # Resmi zaman ekseninden daha once dogrulanan UTC baslangici + saatlik id_time.
        dt = START_UTC + pd.to_timedelta(frame['id_time'].astype('int64'), unit='h')
        frame['utc_saat'] = dt.dt.hour.astype('int8')
        frame['utc_hafta_gunu'] = dt.dt.dayofweek.astype('int8')  # Pazartesi=0, Pazar=6
        frame['hafta_sonu'] = frame['utc_hafta_gunu'] >= 5

        for hour, g in frame.groupby('utc_saat', sort=True):
            item = {'kurum_id': institution_id, 'utc_saat': int(hour), 'gozlenen_saat': int(len(g))}
            for metric in METRICS:
                item[f'{metric}_medyan'] = float(g[metric].median())
                item[f'{metric}_ortalama'] = float(g[metric].mean())
                item[f'{metric}_p95'] = float(g[metric].quantile(0.95))
            hourly_rows.append(item)

        for weekday, g in frame.groupby('utc_hafta_gunu', sort=True):
            item = {'kurum_id': institution_id, 'utc_hafta_gunu': int(weekday), 'gozlenen_saat': int(len(g))}
            for metric in METRICS:
                item[f'{metric}_medyan'] = float(g[metric].median())
                item[f'{metric}_ortalama'] = float(g[metric].mean())
            weekday_rows.append(item)

        byhour = frame.groupby('utc_saat')['n_flows'].median()
        work = frame.loc[~frame['hafta_sonu']]
        rest = frame.loc[frame['hafta_sonu']]
        # Seyrek kurumlarda betimsel farklar istikrarsiz olabilir.
        enough = len(work) >= 100 and len(rest) >= 100 and byhour.size == 24
        work_med = float(work['n_flows'].median()) if len(work) else None
        rest_med = float(rest['n_flows'].median()) if len(rest) else None
        institution_rows.append({
            'kurum_id': institution_id,
            'gozlenen_saat': int(len(frame)),
            'referans_saat': REFERENCE_HOURS,
            'ham_kapsam_yuzde': round(100 * len(frame) / REFERENCE_HOURS, 6),
            'hafta_ici_gozlenen_saat': int(len(work)),
            'hafta_sonu_gozlenen_saat': int(len(rest)),
            'n_flows_genel_medyan': float(frame['n_flows'].median()),
            'n_bytes_genel_medyan': float(frame['n_bytes'].median()),
            'n_flows_hafta_ici_medyan': work_med,
            'n_flows_hafta_sonu_medyan': rest_med,
            'hafta_ici_sonu_medyan_orani': (work_med / rest_med if rest_med and rest_med > 0 else None),
            'n_flows_saatlik_medyan_min': float(byhour.min()),
            'n_flows_saatlik_medyan_max': float(byhour.max()),
            'n_flows_saatlik_medyan_max_min_orani': (float(byhour.max()/byhour.min()) if byhour.min() > 0 else None),
            'on_karsilastirma_yeterli_gozlem': bool(enough),
            'uyari': '' if enough else 'Az sayida hafta ici/sonu gozlem veya 24 saat grubundan eksik',
        })
        if processed % 50 == 0:
            print(f'Incelenen kurum: {processed}')
        if processed == 285:
            break

if processed != 285:
    raise RuntimeError(f'285 kurum bekleniyordu, okunan: {processed}')

hourly = pd.DataFrame(hourly_rows).sort_values(['kurum_id', 'utc_saat'])
weekday = pd.DataFrame(weekday_rows).sort_values(['kurum_id', 'utc_hafta_gunu'])
institutions = pd.DataFrame(institution_rows).sort_values('kurum_id')
issues_frame = pd.DataFrame(issues, columns=['kurum_id', 'sorun', 'kayit'])
outputs = {
    '19_Kurum_Saatlik_Trafik_Profili.tsv': hourly,
    '19_Kurum_Haftanin_Gunu_Trafik_Profili.tsv': weekday,
    '19_Kurum_Trafik_Oruntu_Ozeti.tsv': institutions,
    '19_Sayisal_Ve_Zaman_Uyarilari.tsv': issues_frame,
}
for fname, result in outputs.items():
    target = OUT / fname
    result.to_csv(target, sep='\t', index=False, encoding='utf-8-sig')
    print(f'Kaydedildi: {target} | satir: {len(result)}')

report = {
    'analiz': '19 - Kurum bazli saatlik ve haftalik trafik profilleri',
    'olusturma_utc': datetime.now(timezone.utc).isoformat(),
    'islenen_kurum': processed,
    'gozlenen_kurum_saat': int(institutions['gozlenen_saat'].sum()),
    'saatlik_profil_satir': len(hourly),
    'haftalik_profil_satir': len(weekday),
    'on_karsilastirma_yeterli_kurum': int(institutions['on_karsilastirma_yeterli_gozlem'].sum()),
    'uyari_sayisi': len(issues),
    'not': 'UTC kullanilir. Ham kapsam ortak ag kesintilerini de icerir. Eksikler sifirla doldurulmadi. Mevsimsellik, istatistiksel anlamlilik veya tahmin performansi iddia edilmez. Kurum secimi yapilmadi.',
}
(OUT/'19_Saatlik_Haftalik_Oruntu_Raporu.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
print('\n=== GENEL OZET ===')
for k, v in report.items():
    print(f'{k}: {v}')
print('\n=== SAATLIK GOZLEM VE MEDYAN ORNEKLERI ===')
print(hourly[hourly.kurum_id.isin([0,21,99,140,285])].groupby('kurum_id', as_index=False).agg(
    grup_sayisi=('utc_saat','count'),
    min_saatlik_gozlem=('gozlenen_saat','min'),
    max_saatlik_gozlem=('gozlenen_saat','max'),
    min_saatlik_n_flows_medyan=('n_flows_medyan','min'),
    max_saatlik_n_flows_medyan=('n_flows_medyan','max')
).to_string(index=False))
print('\n=== KURUM HAFTA ICI/SONU ORNEKLERI ===')
print(institutions[institutions.kurum_id.isin([0,21,99,140,285])][[
    'kurum_id','gozlenen_saat','hafta_ici_gozlenen_saat','hafta_sonu_gozlenen_saat',
    'n_flows_hafta_ici_medyan','n_flows_hafta_sonu_medyan',
    'hafta_ici_sonu_medyan_orani','on_karsilastirma_yeterli_gozlem'
]].to_string(index=False))
print('\n19 TAMAMLANDI. Ham veriler degistirilmedi. Model kurulmadi.')
