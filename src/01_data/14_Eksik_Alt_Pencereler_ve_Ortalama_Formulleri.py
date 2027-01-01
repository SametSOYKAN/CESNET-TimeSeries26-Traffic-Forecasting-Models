"""CESNET-TimeSeries26 / 14 - Saatlik ortalamalarin alt pencere sayisina gore denetimi.
Ham arsiv salt okunur. Varsayilan 5 ornek kurumda ortalama ailesi icin
basit ortalama, akisa gore agirlikli ortalama ve altipencere kapsam etkisini
karsilastirir. Sonuclar veri temizleme veya neden kaniti degildir.
"""
from pathlib import Path
from datetime import datetime, timezone
import tarfile
import io
import json
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz'
OUT = ROOT/'01_Veri_Analizi'
OUT.mkdir(parents=True, exist_ok=True)
INSTITUTIONS = [0, 21, 99, 140, 285]
FAMILIES = ['n_dest_ip','n_dest_asn','n_dest_ports']
if not ARCHIVE.is_file():
    raise FileNotFoundError(ARCHIVE)

names = {'institutions/times/times_1_hour.csv','institutions/times/times_10_minutes.csv'}
for inst in INSTITUTIONS:
    for res in ['agg_1_hour','agg_10_minutes']:
        names.add(f'institutions/{res}/{inst}.csv')

print('='*77)
print('14 - EKSİK ALT PENCERELER VE SAATLIK ORTALAMA FORMULLERI')
print('Ham veriler salt okunur; varsayimlar deneysel olarak karsilastirilir.')
print('='*77)
contents = {}
with tarfile.open(ARCHIVE, 'r|gz') as archive:
    for member in archive:
        if not member.isfile():
            continue
        name = member.name.replace('\\','/').lstrip('./')
        if name not in names:
            continue
        obj = archive.extractfile(member)
        if obj is None:
            continue
        with obj:
            contents[name] = pd.read_csv(io.BytesIO(obj.read()))
        print('Okundu:',name,'satir:',len(contents[name]))
        if len(contents) == len(names):
            break
missing = names - contents.keys()
if missing:
    raise RuntimeError('Beklenen arsiv dosyalari yok: '+str(sorted(missing)))

ht = contents['institutions/times/times_1_hour.csv'][['id_time','time']].copy()
tt = contents['institutions/times/times_10_minutes.csv'][['id_time','time']].copy()
for frame in (ht,tt):
    frame['utc'] = pd.to_datetime(frame['time'],utc=True)
    if frame['id_time'].duplicated().any() or frame['utc'].duplicated().any():
        raise ValueError('Referans zaman indeksinde tekrar')

summary = []
examples = []
coverage = []
for inst in INSTITUTIONS:
    hr = contents[f'institutions/agg_1_hour/{inst}.csv'].merge(
        ht[['id_time','utc']],on='id_time',validate='one_to_one')
    ten = contents[f'institutions/agg_10_minutes/{inst}.csv'].merge(
        tt[['id_time','utc']],on='id_time',validate='one_to_one')
    hr['hour'] = hr['utc'].dt.floor('h')
    ten['hour'] = ten['utc'].dt.floor('h')
    if hr['hour'].duplicated().any():
        raise ValueError(f'{inst}: yinelenen saat')
    h = hr.set_index('hour')
    cnt = ten.groupby('hour').size().rename('n10')
    h = h.join(cnt,how='left')
    h['n10'] = h['n10'].fillna(0).astype(int)
    if h['n10'].max() > 6:
        raise ValueError(f'{inst}: Bir saatte 6dan fazla alt pencere var; zaman hizalamasi incelenmeli')
    coverage.append({'kurum_id':inst,'saatlik_sayisi':len(h),
        **{f'alt_pencere_{i}':int((h.n10==i).sum()) for i in range(7)}})

    for fam in FAMILIES:
        col = 'average_'+fam
        if col not in ten or col not in h or 'n_flows' not in ten:
            raise KeyError(f'{inst}: eksik sutun {col} / n_flows')
        sub = ten[['hour',col,'n_flows']].copy()
        sub[col] = pd.to_numeric(sub[col],errors='raise')
        sub['n_flows'] = pd.to_numeric(sub['n_flows'],errors='raise')
        sub['weight_num'] = sub[col]*sub['n_flows']
        group = sub.groupby('hour')
        aggregated = group.agg(simple_mean=(col,'mean'),
                                sum_avg=(col,'sum'),
                                total_flow=('n_flows','sum'),
                                weighted_num=('weight_num','sum'))
        aggregated['flow_weighted_mean'] = np.where(
            aggregated.total_flow > 0,
            aggregated.weighted_num/aggregated.total_flow,np.nan)
        frame = h[[col,'n10']].join(aggregated[['simple_mean','flow_weighted_mean','sum_avg']],how='left')
        frame['observed'] = pd.to_numeric(frame[col],errors='raise')
        frame['simple_abs_error'] = (frame.observed-frame.simple_mean).abs()
        frame['flow_weighted_abs_error'] = (frame.observed-frame.flow_weighted_mean).abs()
        # 2 ondalik seviyesindeki ara hesap yuvarlama ve bolme belirsizligi icin.
        for n10 in range(1,7):
            part = frame[frame.n10 == n10]
            if len(part)==0: continue
            for method,errcol in [('simple_mean','simple_abs_error'),('flow_weighted_mean','flow_weighted_abs_error')]:
                errors = part[errcol].dropna()
                if len(errors)==0: continue
                summary.append({'kurum_id':inst,'aile':fam,'alt_pencere_sayisi':n10,
                    'yontem':method,'saat_sayisi':len(errors),
                    'eslesme_0_01_yuzde':round(100*float((errors<=0.01).mean()),4),
                    'eslesme_0_05_yuzde':round(100*float((errors<=0.05).mean()),4),
                    'medyan_mutlak_fark':float(errors.median()),
                    'p95_mutlak_fark':float(errors.quantile(.95)),
                    'maksimum_mutlak_fark':float(errors.max())})
        # Farklarin yiginlandigi ornekler; nedensellik cikarilmaz.
        bad = frame[(frame.n10.between(1,6)) & (frame.simple_abs_error>0.05)].copy()
        bad = bad.sort_values('simple_abs_error',ascending=False).head(8)
        for dt,row in bad.iterrows():
            examples.append({'kurum_id':inst,'aile':fam,'saat_utc':dt.isoformat(),
                'alt_pencere_sayisi':int(row.n10),'saatlik_deger':float(row.observed),
                'basit_ortalama':float(row.simple_mean),
                'akis_agirlikli_ortalama':float(row.flow_weighted_mean),
                'basit_fark':float(row.simple_abs_error),
                'agirlikli_fark':float(row.flow_weighted_abs_error)})
    print('Tamamlandi, kurum:',inst)

sdf=pd.DataFrame(summary).sort_values(['kurum_id','aile','alt_pencere_sayisi','yontem'])
edf=pd.DataFrame(examples)
cdf=pd.DataFrame(coverage)
paths={'14_Ortalama_Formul_Karsilastirmasi.tsv':sdf,
       '14_Yuksek_Fark_Ornekleri.tsv':edf,
       '14_Alt_Pencere_Kapsami.tsv':cdf}
for filename,frame in paths.items():
    target=OUT/filename
    frame.to_csv(target,sep='\t',index=False,encoding='utf-8-sig')
    print('Kaydedildi:',target,'satir:',len(frame))

print('\n=== ALT PENCERE SAYILARI ===')
print(cdf.to_string(index=False))
print('\n=== BASIT ORTALAMA: 0.05 TOLERANS, ALT PENCERE SAYISINA GORE ===')
print(sdf[sdf.yontem.eq('simple_mean')][['kurum_id','aile','alt_pencere_sayisi','saat_sayisi','eslesme_0_05_yuzde','medyan_mutlak_fark']].to_string(index=False))
print('\n=== ORNEK FARKLAR (ILK 12) ===')
print(edf.head(12).to_string(index=False) if len(edf) else 'Esik ustu ornek bulunamadi')
meta={'analiz':'14 Alt pencere sayisina gore ortalama formul denetimi',
    'utc':datetime.now(timezone.utc).isoformat(),'kurumlar':INSTITUTIONS,
    'uyari':'Yuvarlama, toplulastirma semantigi ve kurum/IP agirliklari teyit edilmeden hata veya neden atamasi yapilmaz.'}
(OUT/'14_Ortalama_Formul_Raporu.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n14 TAMAMLANDI. Ham veriler degistirilmedi.')
