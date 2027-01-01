# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 / 03: kurum saatlik trafik kayıtlarının salt okunur incelenmesi.
Google Colab Python 3.10+; pandas, matplotlib. Ham arşiv değiştirilmez ve diske açılmaz.
"""
from pathlib import Path
import io
import json
import tarfile
import time
from datetime import datetime, timezone
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
RAW = ROOT / 'CESNET-TimeSeries26'
OUT = ROOT / '01_Veri_Analizi'
ARCHIVE = RAW / 'institutions.tar.gz'
OUT.mkdir(parents=True, exist_ok=True)
if not ARCHIVE.is_file():
    raise FileNotFoundError(f'Arşiv bulunamadı: {ARCHIVE}')

print('=' * 72)
print('03 - CESNET-TIMESERIES26 / 285 KURUMUN SAATLIK VERI KALITESI')
print('Ham veri salt okunur; arşiv diske çıkarılmaz.')
print('=' * 72)
start = time.monotonic()

# Resmî zaman indeksini arşivin başındaki times/ yolundan okuyoruz.
time_map = None
ids = None
rows = []
errors = []
seen_names = set()
metric_cols = ['n_flows', 'n_packets', 'n_bytes']
ratio_cols = ['tcp_udp_ratio_packets', 'tcp_udp_ratio_bytes',
              'dir_ratio_packets', 'dir_ratio_bytes']

with tarfile.open(ARCHIVE, 'r|gz') as tf:
    for member in tf:
        if not member.isfile():
            continue
        name = member.name.lstrip('./')
        target = (name == 'institutions/times/times_1_hour.csv'
                  or name == 'institutions/identifiers.csv'
                  or (name.startswith('institutions/agg_1_hour/') and name.endswith('.csv')))
        if not target:
            continue
        try:
            stream = tf.extractfile(member)
            if stream is None:
                errors.append({'dosya': name, 'hata': 'Okuma akışı bulunamadı'})
                continue
            with stream:
                raw_bytes = stream.read()
            df = pd.read_csv(io.BytesIO(raw_bytes), low_memory=False)
            if name == 'institutions/times/times_1_hour.csv':
                if not {'id_time', 'time'}.issubset(df.columns):
                    raise ValueError('Zaman indeksinde id_time veya time yok')
                df['id_time'] = pd.to_numeric(df['id_time'], errors='raise').astype('int64')
                if df['id_time'].duplicated().any():
                    raise ValueError('Zaman indeksinde yinelenen id_time var')
                df['datetime_utc'] = pd.to_datetime(df['time'], utc=True, errors='raise')
                time_map = df.set_index('id_time')['datetime_utc']
                print(f'Zaman ızgarası: {len(time_map):,} saat; {time_map.min()} - {time_map.max()}')
                continue
            if name == 'institutions/identifiers.csv':
                if 'id_institution' not in df:
                    raise ValueError('Kurum tanımlayıcı sütunu yok')
                ids = set(pd.to_numeric(df['id_institution'], errors='raise').astype(int))
                print(f'Kurum kimliği: {len(ids)}')
                continue
            if time_map is None:
                raise ValueError('Saatlik zaman ızgarası kurum dosyasından önce okunmadı')
            file_id = int(Path(name).stem)
            if file_id in seen_names:
                raise ValueError(f'Yinelenen kurum dosyası: {file_id}')
            seen_names.add(file_id)
            if 'id_time' not in df:
                raise ValueError('id_time sütunu bulunmuyor')
            raw_count = len(df)
            id_numeric = pd.to_numeric(df['id_time'], errors='coerce')
            missing_time_id = int(id_numeric.isna().sum())
            duplicates = int(id_numeric.duplicated().sum())
            valid_ids = id_numeric.dropna().astype('int64')
            unknown_ids = int((~valid_ids.isin(time_map.index)).sum())
            valid_timestamps = time_map.reindex(valid_ids).dropna()
            unique_known = valid_ids[valid_ids.isin(time_map.index)].nunique()
            absent_hours = len(time_map) - unique_known
            # Eksik saat, kurumun zaman ızgarasında kaydının bulunmamasıdır.
            # İzleme kesintisi / sıfır trafik ayrımını henüz YAPMIYORUZ.
            row = dict(kurum_id=file_id, kayit_sayisi=raw_count,
                       mevcut_benzersiz_saat=int(unique_known),
                       zaman_izgarasi_saat=len(time_map),
                       kayitsiz_saat=int(absent_hours),
                       kayitsiz_oran_yuzde=round(100 * absent_hours / len(time_map), 4),
                       yinelenen_id_time=duplicates,
                       gecersiz_id_time=missing_time_id,
                       eslesmeyen_id_time=unknown_ids,
                       ilk_kayit_utc=str(valid_timestamps.min()) if len(valid_timestamps) else '',
                       son_kayit_utc=str(valid_timestamps.max()) if len(valid_timestamps) else '')
            for col in metric_cols:
                if col not in df:
                    row[f'{col}_sütun_yok'] = True
                    continue
                series = pd.to_numeric(df[col], errors='coerce')
                row[f'{col}_eksik'] = int(series.isna().sum())
                row[f'{col}_negatif'] = int((series < 0).sum())
                row[f'{col}_sifir'] = int((series == 0).sum())
                row[f'{col}_ortalama'] = float(series.mean()) if series.notna().any() else None
                row[f'{col}_medyan'] = float(series.median()) if series.notna().any() else None
                row[f'{col}_p95'] = float(series.quantile(0.95)) if series.notna().any() else None
                row[f'{col}_maksimum'] = float(series.max()) if series.notna().any() else None
            for col in ratio_cols:
                if col in df:
                    series = pd.to_numeric(df[col], errors='coerce')
                    row[f'{col}_eksik'] = int(series.isna().sum())
                    row[f'{col}_aralik_disi'] = int(((series < 0) | (series > 1)).sum())
            rows.append(row)
            if len(rows) % 25 == 0:
                print(f'İşlenen saatlik kurum dosyası: {len(rows)}; geçen süre: {time.monotonic()-start:.0f} sn')
            if ids is not None and len(seen_names) >= len(ids):
                print('Beklenen kurum dosyalarına ulaşıldı; diğer çözünürlükleri okumadan duruldu.')
                break
        except Exception as ex:
            errors.append({'dosya': name, 'hata': repr(ex)})
            print('UYARI:', name, repr(ex))

if not rows:
    raise RuntimeError('Hiçbir saatlik kurum dosyası okunamadı. Hata kayıtlarına bakın.')
result = pd.DataFrame(rows).sort_values('kurum_id').reset_index(drop=True)
summary = {
    'analiz': '03 Kurum saatlik veri kalitesi (ham veride değişiklik yok)',
    'utc_analiz_zamani': datetime.now(timezone.utc).isoformat(),
    'arsiv': ARCHIVE.name,
    'beklenen_kurum': len(ids) if ids is not None else None,
    'okunan_kurum': len(rows),
    'farkli_kurum_kimlikleri': len(seen_names),
    'zaman_izgarasi_saat': len(time_map) if time_map is not None else None,
    'toplam_saatlik_kayit': int(result['kayit_sayisi'].sum()),
    'toplam_kayitsiz_kurum_saat': int(result['kayitsiz_saat'].sum()),
    'medyan_kayitsiz_oran_yuzde': float(result['kayitsiz_oran_yuzde'].median()),
    'min_kayitsiz_oran_yuzde': float(result['kayitsiz_oran_yuzde'].min()),
    'max_kayitsiz_oran_yuzde': float(result['kayitsiz_oran_yuzde'].max()),
    'yinelenen_zaman_id_toplami': int(result['yinelenen_id_time'].sum()),
    'eslesmeyen_zaman_id_toplami': int(result['eslesmeyen_id_time'].sum()),
    'hatali_dosya_sayisi': len(errors),
    'hatalar': errors,
    'not': ('Kayitsiz saatler henüz 0 olarak doldurulmamıştır. '
            'Resmî outages.csv maskelemesi sonraki analizde yapılacaktır.')
}
file_tsv = OUT / '03_Kurum_Saatlik_Kalite_Tablo.tsv'
file_json = OUT / '03_Kurum_Saatlik_Kalite_Ozet.json'
result.to_csv(file_tsv, sep='\t', index=False, encoding='utf-8-sig')
with file_json.open('w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print('\n=== ÖZET ===')
for k, v in summary.items():
    if k not in ('hatalar', 'not'):
        print(f'{k}: {v}')
print('\n=== EN FAZLA KAYITSIZ SAATE SAHİP 10 KURUM ===')
print(result.nlargest(10, 'kayitsiz_saat')[['kurum_id', 'kayit_sayisi', 'kayitsiz_saat', 'kayitsiz_oran_yuzde']].to_string(index=False))
print('\n=== KAYDEDİLEN RAPORLAR ===')
print(file_tsv)
print(file_json)
if errors:
    print('UYARI: Okuma hataları var; özet dosyasındaki hatalar kısmını kontrol edin.')
print('TAMAMLANDI: Ham veriler değiştirilmedi.')
