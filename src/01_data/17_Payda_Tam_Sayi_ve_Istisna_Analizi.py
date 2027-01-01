"""CESNET-TimeSeries26 | 17 - Ortuk payda tam sayi hipotezi ve istisna denetimi.
Bes kurumun 10 dakikalik ve saatlik olcumlerini salt okunur acarak
uc aile arasindaki payda uyumunu, yuksek capraz tahmin hatalarini,
saat degisimi ve buyuk degerleri inceler. Bu bir kesif analizidir.
"""
from pathlib import Path
from datetime import datetime, timezone
import io, json, tarfile
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCH = ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz'
OUT = ROOT/'01_Veri_Analizi'
OUT.mkdir(parents=True, exist_ok=True)
IDS = [0, 21, 99, 140, 285]
FAMS = ['n_dest_ip', 'n_dest_asn', 'n_dest_ports']
TOLERANCE = 0.05
if not ARCH.is_file():
    raise FileNotFoundError(ARCH)

wanted = {'institutions/times/times_1_hour.csv',
          'institutions/times/times_10_minutes.csv'}
for inst in IDS:
    for resolution in ('1_hour','10_minutes'):
        wanted.add(f'institutions/agg_{resolution}/{inst}.csv')
contents = {}
print('='*77)
print('17 - ORTUK PAYDA: TAM SAYI HIPOTEZI, YUKSEK FARKLAR VE DST DENETIMI')
print('Ham veriler salt okunur. Kesin fiziksel payda tanimi iddia edilmez.')
print('='*77)
with tarfile.open(ARCH,mode='r|gz') as archive:
    for item in archive:
        if not item.isfile():
            continue
        key=item.name.replace('\\','/').lstrip('./')
        if key not in wanted:
            continue
        src=archive.extractfile(item)
        if src is None:
            continue
        with src:
            contents[key]=pd.read_csv(io.BytesIO(src.read()))
        print('Okundu:',key,'satir:',len(contents[key]))
        if len(contents)==len(wanted):
            break
missing=wanted-set(contents)
if missing:
    raise RuntimeError('Arsivde bulunamayan dosyalar: '+str(sorted(missing)))

ref={}
for resolution in ('1_hour','10_minutes'):
    t=contents[f'institutions/times/times_{resolution}.csv'][['id_time','time']].copy()
    t['utc']=pd.to_datetime(t.time,utc=True,errors='raise')
    if t.id_time.duplicated().any() or t.utc.duplicated().any():
        raise ValueError('Zaman indeksi yineleniyor: '+resolution)
    ref[resolution]=t[['id_time','utc']]

payda_rows=[]
exception_rows=[]
comparison_rows=[]
coverage_rows=[]
case_hours={
    pd.Timestamp('2024-03-31 01:00:00',tz='UTC'),
    pd.Timestamp('2025-06-06 17:00:00',tz='UTC'),
    pd.Timestamp('2025-06-11 16:00:00',tz='UTC'),
    pd.Timestamp('2025-06-12 16:00:00',tz='UTC'),
}

for inst in IDS:
    h=contents[f'institutions/agg_1_hour/{inst}.csv'].merge(
        ref['1_hour'],on='id_time',validate='one_to_one')
    t=contents[f'institutions/agg_10_minutes/{inst}.csv'].merge(
        ref['10_minutes'],on='id_time',validate='one_to_one')
    h['hour']=h.utc.dt.floor('h')
    t['hour']=t.utc.dt.floor('h')
    if h.hour.duplicated().any() or t.utc.duplicated().any():
        raise ValueError('Yinelenen kurum saati: '+str(inst))
    for d in (h,t):
        for fam in FAMS:
            total=pd.to_numeric(d['sum_'+fam],errors='raise').astype('float64')
            avg=pd.to_numeric(d['average_'+fam],errors='raise').astype('float64')
            d['den_'+fam]=np.where(
                (avg>0)&np.isfinite(total)&np.isfinite(avg),total/avg,np.nan)
    coverage_rows.append({'kurum_id':inst,'saatlik_kayit':len(h),
                          'on_dakikalik_kayit':len(t),
                          'tam_alti_saat':int(t.groupby('hour').size().eq(6).sum())})
    # Tam sayi hipotezinin tek basina ispat olmadigini acikca koru.
    for scale,d in [('10_dakika',t),('1_saat',h)]:
        for fam in FAMS:
            den=d['den_'+fam]
            valid=den[np.isfinite(den)&(den>0)]
            dist=(valid-valid.round()).abs()
            payda_rows.append({
                'kurum_id':inst,'cozunurluk':scale,'aile':fam,
                'hesaplanabilir_kayit':int(len(valid)),
                'payda_medyan':float(valid.median()) if len(valid) else None,
                'payda_p95':float(valid.quantile(.95)) if len(valid) else None,
                'en_yakin_tam_sayiya_fark_medyan':float(dist.median()) if len(dist) else None,
                'tam_sayiya_0_01_yakin_yuzde':round(100*float((dist<=.01).mean()),4) if len(dist) else None,
                'tam_sayiya_0_1_yakin_yuzde':round(100*float((dist<=.1).mean()),4) if len(dist) else None,
            })
    # Hedef aile paydada kullanilmiyor: diger aileden 10dk paydalari ile
    # hedef aile 10dk TOPLAMLARINI saatlik ortalamaya donustur.
    for source,target in [('n_dest_ip','n_dest_asn'),
                          ('n_dest_ip','n_dest_ports'),
                          ('n_dest_asn','n_dest_ip')]:
        numerator=t.groupby('hour')['sum_'+target].sum()
        den_source=t.groupby('hour')['den_'+source].sum(min_count=1)
        valid_sub=t.groupby('hour')['den_'+source].apply(
            lambda x: bool(np.isfinite(x).all() and (x>0).all()))
        n10=t.groupby('hour').size()
        hourly=h.set_index('hour')
        pred=numerator/den_source
        j=pd.DataFrame({'tahmin':pred,'alt_pencere_sayisi':n10,
                        'kaynak_payda_gecerli':valid_sub}).join(
            hourly[['average_'+target]],how='inner')
        j=j.rename(columns={'average_'+target:'gercek'})
        j['gercek']=pd.to_numeric(j.gercek,errors='coerce')
        j['gecerli']=j.kaynak_payda_gecerli & np.isfinite(j.tahmin) & (j.tahmin>=0) & np.isfinite(j.gercek)
        j['mutlak_fark']=(j.gercek-j.tahmin).abs()
        j['goreli_fark_yuzde']=np.where(j.gercek.abs()>1e-12,
                        100*j.mutlak_fark/j.gercek.abs(),np.nan)
        for subset,mask in [('tam_6',j.alt_pencere_sayisi.eq(6)),
                            ('eksik_1_5',j.alt_pencere_sayisi.between(1,5))]:
            v=j[j.gecerli&mask]
            comparison_rows.append({
                'kurum_id':inst,'payda_kaynagi':source,'hedef':target,
                'grup':subset,'gecerli_saat':len(v),
                'mutlak_fark_0_05_ustu':int((v.mutlak_fark>TOLERANCE).sum()),
                'p95_mutlak_fark':float(v.mutlak_fark.quantile(.95)) if len(v) else None,
                'maks_mutlak_fark':float(v.mutlak_fark.max()) if len(v) else None,
                'p95_goreli_fark_yuzde':float(v.goreli_fark_yuzde.quantile(.95)) if len(v) else None,
                'maks_goreli_fark_yuzde':float(v.goreli_fark_yuzde.max()) if len(v) else None,
            })
        flagged=j[j.gecerli & ((j.mutlak_fark>TOLERANCE) | j.index.isin(case_hours))].copy()
        flagged=flagged.sort_values('mutlak_fark',ascending=False).head(25)
        for hr,row in flagged.iterrows():
            exception_rows.append({
                'kurum_id':inst,'saat_utc':hr.isoformat(),
                'payda_kaynagi':source,'hedef':target,
                'alt_pencere_sayisi':int(row.alt_pencere_sayisi),
                'saatlik_gercek':float(row.gercek),
                'capraz_tahmin':float(row.tahmin),
                'mutlak_fark':float(row.mutlak_fark),
                'goreli_fark_yuzde':float(row.goreli_fark_yuzde) if np.isfinite(row.goreli_fark_yuzde) else None,
                'avrupa_ilkbahar_dst_tarihinde':hr.date() in {
                    pd.Timestamp('2024-03-31').date(),pd.Timestamp('2025-03-30').date(),
                    pd.Timestamp('2026-03-29').date()},
            })
    print('Tamamlandi kurum:',inst)

frames={
    '17_Ortuk_Payda_Tam_Sayi_Testleri.tsv':pd.DataFrame(payda_rows),
    '17_Capraz_Tahmin_Hata_Dagilimi.tsv':pd.DataFrame(comparison_rows),
    '17_Istisna_Saatleri_Detay.tsv':pd.DataFrame(exception_rows),
    '17_Ornek_Kurum_Kapsami.tsv':pd.DataFrame(coverage_rows),
}
for filename,table in frames.items():
    path=OUT/filename
    table.to_csv(path,sep='\t',index=False,encoding='utf-8-sig')
    print('Kaydedildi:',path,'satir:',len(table))

print('\n=== TAM 6 PENCEREDE CAPRAZ TAHMIN HATA OZETI ===')
a=frames['17_Capraz_Tahmin_Hata_Dagilimi.tsv']
print(a[a.grup.eq('tam_6')][['kurum_id','payda_kaynagi','hedef','gecerli_saat',
    'mutlak_fark_0_05_ustu','maks_mutlak_fark','p95_goreli_fark_yuzde']].to_string(index=False))
print('\n=== EN BUYUK ISTISNALAR ===')
b=frames['17_Istisna_Saatleri_Detay.tsv']
if len(b):
    print(b.sort_values('mutlak_fark',ascending=False).head(15).to_string(index=False))
else:
    print('Isaretlenen istisna yok.')
print('\n=== PAYDALARIN TAM SAYIYA YAKINLIGI ===')
print(frames['17_Ortuk_Payda_Tam_Sayi_Testleri.tsv'][[
    'kurum_id','cozunurluk','aile','payda_medyan',
    'tam_sayiya_0_01_yakin_yuzde']].to_string(index=False))
summary={
    'analiz':'17 Ortuk payda tam sayi ve istisna analizi',
    'utc':datetime.now(timezone.utc).isoformat(),
    'kurumlar':IDS,'mutlak_fark_esigi':TOLERANCE,
    'sinirlar':[
        'Tam sayiya yakinlik, olcum paydasinin fiziksel tanimini kanitlamaz.',
        'Ortuk paydalar yuvarlanmis alanlardan turetildigi icin hata birikebilir.',
        'DST tarih eslesmesi nedensellik kaniti degildir.',
        'Bu bir modelleme, temizleme veya dis bagimsiz dogrulama adimi degildir.'
    ],
    'ham_veri_degistirildi':False
}
(OUT/'17_Ortuk_Payda_Istisna_Raporu.json').write_text(
    json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n17 TAMAMLANDI. Ham veriler degistirilmedi.')
