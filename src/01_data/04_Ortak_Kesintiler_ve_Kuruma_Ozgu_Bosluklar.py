"""CESNET-TimeSeries26 / 04: Saatlik kayıtsızlıkların ayrıştırılması.
Ham TAR/CSV salt okunur. Google Colab Python 3.10+; pandas.
"""
from pathlib import Path
from collections import Counter
import tarfile, io, csv, json
import pandas as pd

BASE = Path('/content/drive/MyDrive/Colab Notebooks')
RAW = BASE / 'CESNET-TimeSeries26'
OUT = BASE / '01_Veri_Analizi'
ARCH = RAW / 'institutions.tar.gz'
if not ARCH.is_file():
    raise FileNotFoundError(ARCH)
OUT.mkdir(parents=True, exist_ok=True)

print('='*70)
print('04 - ORTAK KESINTILER VE KURUMA OZGU KAYITSIZ SAATLER')
print('Ham veriler salt okunur; hiçbir değer doldurulmaz.')
print('='*70)

# Akış moduyla TAR indeksini sırayla oku. extractfile nesnesini TextIOWrapper'a
# doğrudan sarmamak Python 3.13 uyumluluğu sağlar.
counts = Counter()
series = {}
all_ids = set()
time_df = None
with tarfile.open(ARCH, mode='r|gz') as tf:
    for member in tf:
        name = member.name
        if not member.isfile():
            continue
        if name == 'institutions/times/times_1_hour.csv':
            stream = tf.extractfile(member)
            if stream is None:
                continue
            with stream:
                time_df = pd.read_csv(io.BytesIO(stream.read()))
            print('Saatlik referans ızgara:', len(time_df), 'kayıt')
            continue
        if not (name.startswith('institutions/agg_1_hour/') and name.endswith('.csv')):
            continue
        stream = tf.extractfile(member)
        if stream is None:
            continue
        with stream:
            # Büyük trafik sütunlarını okumadan yalnızca id_time al.
            df = pd.read_csv(io.BytesIO(stream.read()), usecols=['id_time'])
        inst = int(Path(name).stem)
        ids = set(pd.to_numeric(df['id_time'], errors='coerce').dropna().astype(int))
        if len(ids) != len(df):
            print('UYARI: yinelenen/geçersiz id_time:', inst)
        series[inst] = ids
        counts.update(ids)
        all_ids.update(ids)
        if len(series) % 50 == 0:
            print('Okunan kurum:', len(series))
        if len(series) == 285:
            break

if time_df is None or len(series) != 285:
    raise RuntimeError(f'Beklenen 285 kurum / referans zaman ızgarası bulunamadı. Kurum={len(series)}, ızgara={time_df is not None}')

if not {'id_time', 'time'}.issubset(time_df.columns):
    raise ValueError('Zaman referansındaki id_time/time başlıklarını denetleyin: ' + str(time_df.columns.tolist()))
time_df['id_time'] = pd.to_numeric(time_df['id_time'], errors='raise').astype(int)
time_df['datetime_utc'] = pd.to_datetime(time_df['time'], utc=True)
expected_ids = set(time_df['id_time'])
if any(not ids.issubset(expected_ids) for ids in series.values()):
    raise ValueError('Referans ızgarada bulunmayan id_time saptandı.')
n_inst = len(series)
time_df['kurum_mevcut'] = time_df['id_time'].map(lambda x: counts.get(x, 0))
time_df['kurum_kayitsiz'] = n_inst - time_df['kurum_mevcut']
time_df['tum_kurumlarda_kayitsiz'] = time_df['kurum_mevcut'] == 0
time_df['en_az_bir_kurumda_kayitsiz'] = time_df['kurum_kayitsiz'] > 0
common_ids = set(time_df.loc[time_df['tum_kurumlarda_kayitsiz'],'id_time'])

# Resmî zaman ızgarası dışındaki dönemleri ayrıca hesapla.
full_hours = pd.date_range(time_df['datetime_utc'].min(), time_df['datetime_utc'].max(), freq='h', tz='UTC')
missing_global = full_hours.difference(pd.DatetimeIndex(time_df['datetime_utc']))

rows=[]
for inst, ids in sorted(series.items()):
    missing = expected_ids - ids
    shared = len(missing & common_ids)
    rows.append({
        'kurum_id':inst,
        'referans_izgara_saati':len(expected_ids),
        'kurum_mevcut_saati':len(ids),
        'referans_izgarada_kayitsiz':len(missing),
        'tum_kurumlarda_ortak_kayitsiz':shared,
        'ortak_disinda_kayitsiz':len(missing)-shared,
        'referans_izgara_disinda_saat':len(missing_global),
        'nominal_donemde_toplam_kayitsiz':len(missing)+len(missing_global),
        'not':'Kayıtsız = sıfır trafik değildir'
    })
inst_df=pd.DataFrame(rows)

# Resmî kayıtlı kesintileri ayrıntılı rapora iliştir (sıfır doldurma yok).
outages_path=RAW/'outages.csv'
outages=pd.read_csv(outages_path) if outages_path.exists() else pd.DataFrame()
if not outages.empty:
    outages_main = outages[outages['part'].astype(str).eq('main')].copy()
else:
    outages_main=pd.DataFrame()

hourly_report = time_df[['id_time','datetime_utc','kurum_mevcut','kurum_kayitsiz','tum_kurumlarda_kayitsiz']].copy()
hourly_report['datetime_utc'] = hourly_report['datetime_utc'].astype(str)
inst_path=OUT/'04_Kurum_Bosluk_Ayrimi.tsv'
hourly_path=OUT/'04_Saat_Bazli_Kurum_Kapsami.tsv'
global_path=OUT/'04_Referans_Izgara_Disindaki_Saatler.tsv'
summary_path=OUT/'04_Bosluk_Ayrimi_Ozet.json'
inst_df.to_csv(inst_path, sep='\t', index=False, encoding='utf-8-sig')
hourly_report.to_csv(hourly_path, sep='\t', index=False, encoding='utf-8-sig')
pd.DataFrame({'datetime_utc':[str(x) for x in missing_global]}).to_csv(global_path, sep='\t', index=False, encoding='utf-8-sig')
summary={
    'kurum_sayisi':n_inst,
    'referans_saat_sayisi':len(expected_ids),
    'nominal_kesintisiz_saat':len(full_hours),
    'referans_izgara_disinda_saat':len(missing_global),
    'tum_kurumlarda_ortak_kayitsiz_saat':len(common_ids),
    'en_az_bir_kurumda_kayitsiz_saat':int(time_df['en_az_bir_kurumda_kayitsiz'].sum()),
    'referans_izgarada_toplam_kayitsiz_kurum_saat':int(inst_df['referans_izgarada_kayitsiz'].sum()),
    'ortak_disinda_toplam_kayitsiz_kurum_saat':int(inst_df['ortak_disinda_kayitsiz'].sum()),
    'resmi_ana_koleksiyon_kesinti_kaydi':len(outages_main),
    'UYARI':'Ortak kayıtsızlık resmî kesinti ile zaman açısından ayrıca doğrulanmalıdır. Kayıtsız zamanlar sıfır trafik değildir.'
}
with open(summary_path,'w',encoding='utf-8') as f: json.dump(summary,f,ensure_ascii=False,indent=2)
print('\n=== ÖZET ===')
for key,val in summary.items():print(f'{key}: {val}')
print('\n=== ORTAK DIŞI KAYITSIZLIĞI EN YÜKSEK 10 KURUM ===')
print(inst_df.nlargest(10,'ortak_disinda_kayitsiz')[['kurum_id','ortak_disinda_kayitsiz','referans_izgarada_kayitsiz']].to_string(index=False))
print('\n=== DOSYALAR ===')
for p in [inst_path,hourly_path,global_path,summary_path]:print(p)
print('TAMAMLANDI: Ham veriler değiştirilmedi.')
