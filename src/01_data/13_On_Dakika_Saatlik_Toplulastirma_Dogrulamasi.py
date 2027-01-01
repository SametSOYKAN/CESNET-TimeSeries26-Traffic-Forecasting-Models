"""CESNET-TimeSeries26: 13 - 10 dakika / saatlik toplulaştırmanın çapraz denetimi.

Yalnızca 5 örnek kurumun ham CSV dosyalarını okur; ham verileri asla değiştirmez.
Saatlik ve 10 dakikalık id_time, ilgili ayrı referans zaman tabloları üzerinden UTC'ye bağlanır.
Kontroller sadece betimseldir; uyumsuzluk veri hatası olarak etiketlenmez.
"""
from pathlib import Path
from datetime import datetime, timezone
import io
import json
import tarfile
import pandas as pd
import numpy as np

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
OUT = ROOT / '01_Veri_Analizi'
OUT.mkdir(exist_ok=True, parents=True)
SAMPLE_IDS = [0, 21, 99, 140, 285]
FAMILIES = ['n_dest_ip', 'n_dest_asn', 'n_dest_ports']
AGG_METRICS = ['n_flows','n_packets','n_bytes']

if not ARCHIVE.is_file():
    raise FileNotFoundError(f'Arsiv bulunamadi: {ARCHIVE}')

print('='*78)
print('13 - 10 DAKIKALIK VE SAATLIK TOPLULASTIRMA / DOGRUDAN KARSILASTIRMA')
print('Ornek kurumlar:', SAMPLE_IDS)
print('Ham veri salt okunur. Eslesme veya eslesmeme neden kaniti degildir.')
print('='*78)

required_names = {
    'institutions/times/times_1_hour.csv',
    'institutions/times/times_10_minutes.csv',
}
for resolution in ('agg_1_hour','agg_10_minutes'):
    for institution in SAMPLE_IDS:
        required_names.add(f'institutions/{resolution}/{institution}.csv')

contents = {}
with tarfile.open(ARCHIVE, 'r|gz') as tar:
    for member in tar:
        if not member.isfile():
            continue
        name = member.name.replace('\\','/').lstrip('./')
        if name not in required_names:
            continue
        handle = tar.extractfile(member)
        if handle is None:
            continue
        with handle:
            contents[name] = pd.read_csv(io.BytesIO(handle.read()))
        print('Okundu:', name, 'satir:', len(contents[name]))
        if len(contents) == len(required_names):
            break

missing = sorted(required_names - contents.keys())
if missing:
    raise RuntimeError('Arsivde beklenen uyeler bulunamadi: ' + ', '.join(missing))

hour_times = contents['institutions/times/times_1_hour.csv'][['id_time','time']].copy()
ten_times = contents['institutions/times/times_10_minutes.csv'][['id_time','time']].copy()
for name, frame in [('saatlik',hour_times),('10_dakikalik',ten_times)]:
    frame['utc'] = pd.to_datetime(frame['time'], utc=True, errors='raise')
    if frame['id_time'].duplicated().any() or frame['utc'].duplicated().any():
        raise ValueError(f'{name}: referans zamanda yinelenen id_time veya UTC zamani')

summary_rows = []
example_rows = []
coverage_rows = []

for inst in SAMPLE_IDS:
    hour = contents[f'institutions/agg_1_hour/{inst}.csv'].merge(
        hour_times[['id_time','utc']], on='id_time', how='left', validate='many_to_one'
    )
    ten = contents[f'institutions/agg_10_minutes/{inst}.csv'].merge(
        ten_times[['id_time','utc']], on='id_time', how='left', validate='many_to_one'
    )
    if hour['utc'].isna().any() or ten['utc'].isna().any():
        raise ValueError(f'Kurum {inst}: referansta karsiligi olmayan zaman ID')
    hour['saat_utc'] = hour['utc'].dt.floor('h')
    ten['saat_utc'] = ten['utc'].dt.floor('h')
    ten_count = ten.groupby('saat_utc')['id_time'].size().rename('n_10dk_kayit')
    joined = hour.set_index('saat_utc').join(ten_count,how='left')
    joined['n_10dk_kayit'] = joined['n_10dk_kayit'].fillna(0).astype(int)
    coverage_rows.append({
        'kurum_id':inst, 'saatlik_satir':len(hour),'on_dakikalik_satir':len(ten),
        'hic_10dk_yok_saat':int((joined.n_10dk_kayit == 0).sum()),
        'bir_ile_bes_10dk_saat':int(joined.n_10dk_kayit.between(1,5).sum()),
        'alti_10dk_saat':int((joined.n_10dk_kayit == 6).sum()),
        'alti_ustunde_10dk_saat':int((joined.n_10dk_kayit > 6).sum())
    })

    checks = [(x,x,'sum') for x in AGG_METRICS]
    for fam in FAMILIES:
        checks.extend([
            ('sum_'+fam, 'sum_'+fam,'sum'),
            ('average_'+fam,'average_'+fam,'mean'),
            ('average_'+fam,'average_'+fam,'sum'),
        ])

    for hour_col, ten_col, operation in checks:
        if hour_col not in hour or ten_col not in ten:
            summary_rows.append({'kurum_id':inst,'saatlik_sutun':hour_col,'on_dk_sutun':ten_col,
                                 'islem':operation,'durum':'sutun_bulunamadi'})
            continue
        src = pd.to_numeric(ten[ten_col],errors='coerce')
        aux = pd.DataFrame({'saat_utc':ten['saat_utc'].values,
                            'value':src.values})
        # utc tz info preserved explicitly from ten column
        aux['saat_utc'] = ten['saat_utc'].reset_index(drop=True)
        grouped = aux.groupby('saat_utc')['value']
        predicted = (grouped.sum(min_count=1) if operation=='sum' else grouped.mean()).rename('turetilen')
        comparison = joined.join(predicted, how='left')
        orig = pd.to_numeric(comparison[hour_col],errors='coerce')
        valid = (comparison.n_10dk_kayit > 0) & orig.notna() & comparison.turetilen.notna()
        observed = orig[valid].astype(float)
        calculated = comparison.loc[valid, 'turetilen'].astype(float)
        diff = (observed-calculated).abs()
        # iki ondaliga yuvarlanmis metrikler icin 0.05 tolerans,
        # hacim sayaclari icin ise tam esitlik (0.00001)
        tolerance = 0.05 if hour_col.startswith('average_') else 0.00001
        match = diff <= tolerance
        summary_rows.append({
            'kurum_id':inst,'saatlik_sutun':hour_col,'on_dk_sutun':ten_col,
            'islem':operation,'durum':'hesaplandi','gecerli_saat':len(diff),
            'eslesen_saat':int(match.sum()),
            'eslesme_yuzde':round(float(match.mean()*100),4) if len(match) else None,
            'mutlak_fark_medyan':float(diff.median()) if len(diff) else None,
            'mutlak_fark_p95':float(diff.quantile(0.95)) if len(diff) else None,
            'mutlak_fark_maksimum':float(diff.max()) if len(diff) else None,
            'tolerans':tolerance,
        })
        # İlk 3 karşılaştırılabilir saat, 0/21/99 kurumları
        if inst in (0,21,99) and operation in ('sum','mean') and len(diff):
            for dt in diff.index[:3]:
                example_rows.append({
                    'kurum_id':inst,'saat_utc':dt.isoformat(),
                    'sutun':hour_col,'10dk_islem':operation,
                    '10dk_kayit':int(comparison.at[dt,'n_10dk_kayit']),
                    'saatlik_deger':float(orig.at[dt]),
                    '10dk_turetilen':float(comparison.at[dt,'turetilen']),
                    'mutlak_fark':float(diff.at[dt])
                })
    print('Karsilastirma tamamlandi: kurum',inst)

result = pd.DataFrame(summary_rows)
coverage = pd.DataFrame(coverage_rows)
examples = pd.DataFrame(example_rows)
files = {
    '13_Toplulastirma_Denetim_Ozeti.tsv':result,
    '13_10dk_Saatlik_Kapsam.tsv':coverage,
    '13_Toplulastirma_Karsilastirma_Ornekleri.tsv':examples,
}
for name,df in files.items():
    dest = OUT/name
    df.to_csv(dest,sep='\t',index=False,encoding='utf-8-sig')
    print('Kaydedildi:',dest,'satir:',len(df))

meta = {
    'analiz':'13 Kurum saatlik ile 10 dakikalik toplulastirma karsilastirmasi',
    'utc':datetime.now(timezone.utc).isoformat(),
    'kurumlar':SAMPLE_IDS,
    'uyari':('Bu analiz orneklem uzerindedir. Eslesmeyen toplulastirma kurallari '
             'veri hatasi kaniti degildir. Kurum ve IP duzeyi arasi islemler ayrica arastirilmalidir.'),
}
(OUT/'13_Toplulastirma_Denetim_Raporu.json').write_text(
    json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n=== 10 DAKIKALIK KAPSAM ===')
print(coverage.to_string(index=False))
print('\n=== TOPLULASTIRMA KONTROLLERI ===')
print(result[['kurum_id','saatlik_sutun','islem','durum','gecerli_saat','eslesme_yuzde','mutlak_fark_medyan']].to_string(index=False))
print('\n=== ILK KARSILASTIRMA ORNEKLERI ===')
print(examples.head(18).to_string(index=False))
print('\nTAMAMLANDI. Ham veriler degistirilmedi.')
