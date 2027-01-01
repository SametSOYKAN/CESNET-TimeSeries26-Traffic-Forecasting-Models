# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 / 10 - 19 sütunlu kurum saatlik değişkenlerinin kalite profili.

Google Colab Python 3.10+, pandas/numpy. Sıkıştırılmış arşivden yalnızca
institutions/agg_1_hour/*.csv üyelerini bellekte okur; ham veriyi değiştirmez.
Bu aşamada veri temizleme, kurum eleme ve model seçimi YAPILMAZ.
"""
from pathlib import Path
from datetime import datetime, timezone
import io
import json
import tarfile
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
OUT = ROOT / '01_Veri_Analizi'
OUT.mkdir(parents=True, exist_ok=True)
EXPECTED_INST = 285
PREFIX = 'institutions/agg_1_hour/'
COUNT_COLS = {'n_flows', 'n_packets', 'n_bytes'}
PROPORTION_CANDIDATES = {'tcp_udp_ratio_packets', 'tcp_udp_ratio_bytes',
                         'dir_ratio_packets', 'dir_ratio_bytes'}

print('='*78)
print('10 - CESNET-TIMESERIES26 / KURUM SAATLIK DEGISKENLERIN DEGER KALITESI')
print('Arsiv salt okunur; tum 18 trafik degiskeni sayisal olarak profillenir.')
print('='*78)
if not ARCHIVE.is_file():
    raise FileNotFoundError(ARCHIVE)

records = []
headers = {}
seen_ids = set()
overall = {}
errors = []
processed = 0

with tarfile.open(ARCHIVE, mode='r|gz') as archive:
    for member in archive:
        name = member.name
        if not (member.isfile() and name.startswith(PREFIX) and name.endswith('.csv')):
            continue
        remainder = name[len(PREFIX):]
        if '/' in remainder or not remainder[:-4].isdigit():
            continue
        inst_id = int(remainder[:-4])
        if inst_id in seen_ids:
            raise ValueError(f'Tekrarlanan kurum CSV: {inst_id}')
        seen_ids.add(inst_id)
        source = archive.extractfile(member)
        if source is None:
            raise OSError(f'Arsiv uyesi okunamadi: {name}')
        # tarfile r|gz altindaki dosya nesnesi seekable degildir.
        # Once yalnizca secilen ~MB boyutlu CSV uyesini okuyoruz.
        with source:
            payload = source.read()
        try:
            df = pd.read_csv(io.BytesIO(payload), low_memory=False)
        except Exception as exc:
            errors.append({'kurum_id': inst_id, 'dosya': name, 'hata': str(exc)})
            continue
        columns = list(df.columns)
        headers[inst_id] = columns
        if 'id_time' not in columns:
            errors.append({'kurum_id': inst_id, 'dosya': name, 'hata': 'id_time yok'})
            continue
        features = [c for c in columns if c != 'id_time']
        for feature in features:
            vals = pd.to_numeric(df[feature], errors='coerce').to_numpy(dtype=np.float64)
            finite = np.isfinite(vals)
            good = vals[finite]
            n_good = int(finite.sum())
            n_nan = int(pd.isna(df[feature]).sum())
            n_unreadable = int(len(vals) - n_good - n_nan)
            row = {
                'kurum_id': inst_id, 'degisken': feature,
                'satir_sayisi': len(df), 'sonlu_deger': n_good,
                'bos_deger': n_nan, 'sayisal_olmayan_veya_sonsuz': n_unreadable,
                'negatif_sayi': int((good < 0).sum()),
                'sifir_sayi': int((good == 0).sum()),
                'birden_buyuk_sayi': int((good > 1).sum()) if feature in PROPORTION_CANDIDATES else np.nan,
                'min': float(good.min()) if n_good else np.nan,
                'medyan': float(np.median(good)) if n_good else np.nan,
                'ortalama': float(good.mean()) if n_good else np.nan,
                'p95': float(np.percentile(good, 95)) if n_good else np.nan,
                'maksimum': float(good.max()) if n_good else np.nan,
            }
            records.append(row)
            stat = overall.setdefault(feature, {
                'satir_sayisi': 0, 'sonlu_deger': 0, 'bos_deger': 0,
                'sayisal_olmayan_veya_sonsuz': 0, 'negatif_sayi': 0,
                'sifir_sayi': 0, 'birden_buyuk_sayi': 0,
                'min': float('inf'), 'maksimum': float('-inf'),
                'toplam': 0.0, 'kurum_adedi': 0,
            })
            stat['satir_sayisi'] += len(df)
            stat['sonlu_deger'] += n_good
            for key in ('bos_deger', 'sayisal_olmayan_veya_sonsuz', 'negatif_sayi', 'sifir_sayi'):
                stat[key] += int(row[key])
            if feature in PROPORTION_CANDIDATES:
                stat['birden_buyuk_sayi'] += int(row['birden_buyuk_sayi'])
            if n_good:
                stat['min'] = min(stat['min'], float(good.min()))
                stat['maksimum'] = max(stat['maksimum'], float(good.max()))
                stat['toplam'] += float(good.sum(dtype=np.float64))
            stat['kurum_adedi'] += 1
        processed += 1
        if processed % 50 == 0:
            print(f'Islenen saatlik kurum: {processed}')
        if processed == EXPECTED_INST:
            print('285 kurumun saatlik CSV dosyalari okundu; diger cozumunurlukler taranmiyor.')
            break

if errors:
    print(f'UYARI: {len(errors)} dosya sorunu var. Raporlarda ayrica listelenecek.')
if processed != EXPECTED_INST:
    raise RuntimeError(f'Beklenen {EXPECTED_INST} kuruma karsilik {processed} CSV islenebildi; hata: {errors[:3]}')

profiles = pd.DataFrame.from_records(records).sort_values(['degisken', 'kurum_id'])
expected_features = set(next(iter(headers.values()))) - {'id_time'}
schema_variations = [k for k,v in headers.items() if set(v)-{'id_time'} != expected_features]
if schema_variations:
    print('UYARI: Degisken semasi farkli kurumlar:', schema_variations[:15])

summary_rows = []
for feature, s in sorted(overall.items()):
    summary_rows.append({
        'degisken': feature, 'kurum_sayisi': s['kurum_adedi'],
        'toplam_satir': s['satir_sayisi'], 'sonlu_deger': s['sonlu_deger'],
        'bos_deger': s['bos_deger'],
        'sayisal_olmayan_veya_sonsuz': s['sayisal_olmayan_veya_sonsuz'],
        'negatif_sayi': s['negatif_sayi'], 'sifir_sayi': s['sifir_sayi'],
        'oran_adi_tasiyan_birden_buyuk': s['birden_buyuk_sayi'] if feature in PROPORTION_CANDIDATES else np.nan,
        'minimum': s['min'] if np.isfinite(s['min']) else np.nan,
        'ortalama': s['toplam'] / s['sonlu_deger'] if s['sonlu_deger'] else np.nan,
        'maksimum': s['maksimum'] if np.isfinite(s['maksimum']) else np.nan,
    })
summary_df = pd.DataFrame(summary_rows)

issue = profiles[(profiles['bos_deger'] > 0) | (profiles['sayisal_olmayan_veya_sonsuz'] > 0) |
                 (profiles['negatif_sayi'] > 0) |
                 (profiles['birden_buyuk_sayi'].fillna(0) > 0)].copy()

paths = {
    'degisken_ozet': OUT / '10_Degisken_Genel_Kalite_Ozeti.tsv',
    'kurum_degiskene_gore': OUT / '10_Kurum_Degisken_Kalite_Profili.tsv',
    'inceleme_gerektiren': OUT / '10_Inceleme_Gerektiren_Kurum_Degiskenler.tsv',
    'json_rapor': OUT / '10_Degisken_Kalitesi_Raporu.json',
}
summary_df.to_csv(paths['degisken_ozet'], sep='\t', index=False, encoding='utf-8-sig')
profiles.to_csv(paths['kurum_degiskene_gore'], sep='\t', index=False, encoding='utf-8-sig')
issue.to_csv(paths['inceleme_gerektiren'], sep='\t', index=False, encoding='utf-8-sig')
report = {
    'analiz': '10 Kurum saatlik 18 trafik degiskeninin profil analizi',
    'olusturma_utc': datetime.now(timezone.utc).isoformat(),
    'arsiv': ARCHIVE.name, 'kurum_sayisi': processed,
    'degisken_sayisi': len(overall),
    'saatlik_satir_sayisi': int(summary_df['toplam_satir'].max()),
    'sema_farkliligi_olan_kurumlar': schema_variations,
    'inceleme_gerektiren_kurum_degisken_cifti': len(issue),
    'dosya_hatalari': errors,
    'uyari': ('Bu analiz sayisal uygunlugu test eder; alan semantigi ve 0-1 araliginda '
             'olmasi gereken degiskenler akademik dokumandan dogrulanmalidir. '
             'Aykiri degerler otomatik temizlenmemistir. Model secimi yapilmamistir.'),
}
paths['json_rapor'].write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

print('\n=== OZET ===')
for k,v in report.items():
    if k not in {'dosya_hatalari'}:
        print(f'{k}: {v}')
print('\n=== 18 DEGISKENIN GENEL KALITESI ===')
print(summary_df[['degisken','bos_deger','sayisal_olmayan_veya_sonsuz',
                  'negatif_sayi','sifir_sayi','minimum','ortalama','maksimum']].to_string(index=False))
print('\n=== INCELEME GEREKTIREN ILK 15 KURUM-DEGISKEN ===')
if issue.empty:
    print('Bu dört sayisal kontrol bakımından kayıt bulunmadı.')
else:
    print(issue[['kurum_id','degisken','bos_deger','sayisal_olmayan_veya_sonsuz',
                 'negatif_sayi','birden_buyuk_sayi']].head(15).to_string(index=False))
print('\n=== KAYDEDILEN RAPORLAR ===')
for path in paths.values():
    print(path)
print('TAMAMLANDI. Ham veri degistirilmedi. Bu sonuc semantik dogrulama yerine gecmez.')
