"""CESNET-TimeSeries26: 11 numaralı denetimin payda varsayımını araştırır.
Google Colab / Python 3.10+. Ham kurum arşivi sadece okunur; veri temizlenmez.
"""
from pathlib import Path
import io
import tarfile
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
OUT = ROOT / '01_Veri_Analizi'
OUT.mkdir(parents=True, exist_ok=True)
if not ARCHIVE.is_file():
    raise FileNotFoundError(ARCHIVE)

FAMILIES = ['n_dest_ip', 'n_dest_asn', 'n_dest_ports']
PERCENT_TOL = 0.02  # two decimal rounding in published means
ROWS = []
EXAMPLES = []
count = 0
print('='*72)
print('12 - TOPLAM/ORTALAMA PAYDASININ GOZLEMSEL DOGRULANMASI')
print('Eski 1-6 varsayimi gecerlilik karari olarak kullanilmaz.')
print('='*72)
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
        fileobj = tar.extractfile(member)
        if fileobj is None:
            continue
        with fileobj:
            df = pd.read_csv(io.BytesIO(fileobj.read()))
        count += 1
        for fam in FAMILIES:
            total = pd.to_numeric(df['sum_' + fam], errors='coerce').to_numpy(dtype=float)
            avg = pd.to_numeric(df['average_' + fam], errors='coerce').to_numpy(dtype=float)
            valid = np.isfinite(total) & np.isfinite(avg) & (avg > 0)
            ratio = total[valid] / avg[valid]
            # Inspect whether the same integer denominator approximately explains all samples.
            # Due to rounding of average to 2 decimal places, tolerance scales with total.
            distance6 = np.abs(total[valid] - 6*avg[valid])
            distance12 = np.abs(total[valid] - 12*avg[valid])
            near6 = distance6 <= (6*0.005 + 1e-8)
            near12 = distance12 <= (12*0.005 + 1e-8)
            ROWS.append({
                'kurum_id': institution,
                'degisken_ailesi': fam,
                'kayit_sayisi': len(df),
                'oran_hesaplanabilir_saat': int(valid.sum()),
                'ortalama_sifir_toplam_sifir': int(((avg==0)&(total==0)).sum()),
                'oran_medyan': float(np.median(ratio)) if ratio.size else None,
                'oran_p05': float(np.quantile(ratio, .05)) if ratio.size else None,
                'oran_p95': float(np.quantile(ratio, .95)) if ratio.size else None,
                'oran_min': float(ratio.min()) if ratio.size else None,
                'oran_max': float(ratio.max()) if ratio.size else None,
                'yaklasik_6_sayisi': int(near6.sum()),
                'yaklasik_12_sayisi': int(near12.sum()),
            })
            if institution in (0, 21, 99):
                indexes = np.flatnonzero(valid)[:8]
                for j in indexes:
                    EXAMPLES.append({
                        'kurum_id': institution, 'id_time': int(df.iloc[j]['id_time']),
                        'aile': fam, 'sum': float(total[j]), 'average': float(avg[j]),
                        'sum_bolu_average': float(total[j]/avg[j]),
                        '6_ile_beklenen_toplam': round(6*float(avg[j]), 2),
                        '12_ile_beklenen_toplam': round(12*float(avg[j]), 2),
                    })
        if count % 50 == 0:
            print(f'Okunan kurum: {count}')
        if count == 285:
            break
if count != 285:
    raise RuntimeError(f'Beklenen 285 yerine {count} kurum okundu!')

res = pd.DataFrame(ROWS).sort_values(['kurum_id','degisken_ailesi'])
samples = pd.DataFrame(EXAMPLES).sort_values(['kurum_id','id_time','aile'])
summary = []
for fam in FAMILIES:
    sub = res[res['degisken_ailesi']==fam]
    n = int(sub['oran_hesaplanabilir_saat'].sum())
    summary.append({
        'degisken_ailesi':fam, 'gecerli_oran':n,
        'yaklasik_6':int(sub['yaklasik_6_sayisi'].sum()),
        'yaklasik_12':int(sub['yaklasik_12_sayisi'].sum()),
        'kurum_medyanlarinin_medyan':float(sub['oran_medyan'].median()),
        'kurum_medyanlari_min':float(sub['oran_medyan'].min()),
        'kurum_medyanlari_max':float(sub['oran_medyan'].max()),
    })
sumdf = pd.DataFrame(summary)
files = {
    '12_Payda_Kurum_Ozeti.tsv':res,
    '12_Payda_Ilk_Kayit_Ornekleri.tsv':samples,
    '12_Payda_Genel_Ozet.tsv':sumdf,
}
for filename, frame in files.items():
    target = OUT / filename
    frame.to_csv(target, sep='\t', index=False, encoding='utf-8-sig')
    print(f'Kaydedildi: {target}, satir={len(frame)}')
meta = {'analiz':'12 Toplam/ortalama payda hipotezleri',
        'utc':datetime.now(timezone.utc).isoformat(),
        'kurum_sayisi':count,
        'kontrol':'6 veya 12 payda olasiligi, yuvarlama toleransiyla betimsel',
        'uyari':'6/12 eslesmesi toplulastirma mekanizmasinin kaniti degildir. 10 dakikalik alt serilerle ve resmi uretim koduyla teyit gereklidir.',
        'genel_ozet':summary}
(OUT/'12_Payda_Dogrulama_Raporu.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n=== GENEL OZET ===')
print(sumdf.to_string(index=False))
print('\n=== ORNEK 0, 21, 99 KURUMLARININ ILK SAATLERI ===')
print(samples.head(24).to_string(index=False))
print('\nTamamlandi. Ham veri degistirilmedi; isaretlenen kayitlar silinmedi.')
