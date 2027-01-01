"""CESNET-TimeSeries26 | 15 - Kurum ortalamalarinda ortuk payda hipotezi.
5 ornek kurumda 10-dakikalik -> saatlik iliski deneysel karsilastirilir.
Ham veriler salt okunur, esikler betimseldir. Python 3.10+ / Colab.
"""
from pathlib import Path
from datetime import datetime, timezone
import io, tarfile, json
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCH = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
OUT = ROOT / '01_Veri_Analizi'
OUT.mkdir(parents=True, exist_ok=True)
IDS = [0,21,99,140,285]
FAMS = ['n_dest_ip','n_dest_asn','n_dest_ports']
if not ARCH.is_file(): raise FileNotFoundError(ARCH)

required = {'institutions/times/times_1_hour.csv','institutions/times/times_10_minutes.csv'}
for inst in IDS:
    required.update([f'institutions/agg_1_hour/{inst}.csv',f'institutions/agg_10_minutes/{inst}.csv'])
contents={}
print('='*74)
print('15 - ORTUK PAYDA VE 10 DAKIKADAN SAATLIK ORTALAMA DOGRULAMASI')
print('Veri degistirilmez. Denenen formuller hipotez niteligindedir.')
print('='*74)
with tarfile.open(ARCH,'r|gz') as archive:
    for member in archive:
        if not member.isfile(): continue
        name = member.name.replace('\\','/').lstrip('./')
        if name not in required: continue
        src=archive.extractfile(member)
        if src is None: continue
        with src: contents[name]=pd.read_csv(io.BytesIO(src.read()))
        print('Okundu:',name, '| satir:',len(contents[name]))
        if len(contents)==len(required): break
if len(contents)!=len(required):
    raise RuntimeError('Eksik arsiv uyeleri: '+str(sorted(required-set(contents))))

times={}
for gran in ['1_hour','10_minutes']:
    f=contents[f'institutions/times/times_{gran}.csv'][['id_time','time']].copy()
    f['utc']=pd.to_datetime(f['time'],utc=True,errors='raise')
    if f['id_time'].duplicated().any() or f.utc.duplicated().any():
        raise ValueError('Zaman cizelgesinde tekrarlanan id/zaman: '+gran)
    times[gran]=f[['id_time','utc']]

results=[]; unusual=[]; examples=[]; coverage=[]
for inst in IDS:
    h=contents[f'institutions/agg_1_hour/{inst}.csv'].merge(times['1_hour'],on='id_time',validate='one_to_one')
    t=contents[f'institutions/agg_10_minutes/{inst}.csv'].merge(times['10_minutes'],on='id_time',validate='one_to_one')
    h['hour']=h['utc'].dt.floor('h');t['hour']=t['utc'].dt.floor('h')
    if h.hour.duplicated().any(): raise ValueError(f'{inst}: saat tekrar ediyor')
    cnt=t.groupby('hour').size().rename('n10')
    coverage.append({'kurum_id':inst,'saatlik_kayit':len(h),'on_dakika_kayit':len(t),
                     'tam_alti_pencere':int((h.hour.map(cnt).fillna(0)==6).sum())})
    for fam in FAMS:
        sm='sum_'+fam; av='average_'+fam
        t0=t[['hour',sm,av,'n_flows']].copy()
        for col in [sm,av,'n_flows']: t0[col]=pd.to_numeric(t0[col],errors='raise')
        # On dakikalik ortuk payda: sum / average, sadece average>0.
        t0['d10']=np.where(t0[av]>0,t0[sm]/t0[av],np.nan)
        t0['weighted_num']=t0[av]*t0['n_flows']
        t0['simple_num']=t0[av]
        ag=t0.groupby('hour').agg(n10=(av,'size'),mean10=(av,'mean'),
                     sum10=(sm,'sum'),den10=('d10','sum'),
                     flows=('n_flows','sum'),weighted_num=('weighted_num','sum'),
                     valid_den=('d10','count'),den_min=('d10','min'),den_max=('d10','max'))
        ag['weighted_flow']=np.where(ag.flows>0,ag.weighted_num/ag.flows,np.nan)
        ag['weighted_den']=np.where((ag.den10>0)&(ag.valid_den==ag.n10),ag.sum10/ag.den10,np.nan)
        j=h[['hour',sm,av]].merge(ag,left_on='hour',right_index=True,how='left',validate='one_to_one')
        j['n10']=j.n10.fillna(0).astype(int)
        j['hour_den']=np.where(j[av]>0,j[sm]/j[av],np.nan)
        j['den_diff']=j.hour_den-j.den10
        for label,col in [('basit_ortalama','mean10'),('akis_agirlikli_ortalama','weighted_flow'),
                          ('ortuk_payda_agirlikli','weighted_den')]:
            j['abs_err']=(j[av]-j[col]).abs()
            for n10_group,part in [('tum_kayitlar',j),('tam_6_pencere',j[j.n10.eq(6)]),('eksik_1_5_pencere',j[j.n10.between(1,5)])]:
                valid=part[['abs_err',col]].replace([np.inf,-np.inf],np.nan).dropna()
                if valid.empty: continue
                e=valid.abs_err
                results.append({'kurum_id':inst,'aile':fam,'saat_grubu':n10_group,'yontem':label,
                    'saat_sayisi':int(len(valid)),'eslesme_0_01_yuzde':round(float((e<=.01).mean()*100),3),
                    'eslesme_0_05_yuzde':round(float((e<=.05).mean()*100),3),
                    'medyan_mutlak_fark':float(e.median()),'p95_mutlak_fark':float(e.quantile(.95)),
                    'maks_mutlak_fark':float(e.max())})
        # Saatlik gizli payda ile 10 dk gizli paydalarinin toplamini ayri dogrula.
        valid=j.loc[(j.n10>0)&np.isfinite(j.hour_den)&np.isfinite(j.den10)&(j.den10>0)].copy()
        if len(valid):
            d=(valid.hour_den-valid.den10).abs()
            unusual.append({'kurum_id':inst,'aile':fam,'karsilastirilan_saat':len(valid),
                  'medyan_mutlak_payda_farki':float(d.median()),
                  'p95_mutlak_payda_farki':float(d.quantile(.95)),
                  'medyan_goreli_payda_farki':float((d/valid.hour_den.replace(0,np.nan)).median()),
                  'p95_goreli_payda_farki':float((d/valid.hour_den.replace(0,np.nan)).quantile(.95)),
                  'payda_farki_1den_az_yuzde':float(100*(d<=1).mean())})
            valid['pred_err']=(valid[av]-valid.weighted_den).abs()
            valid=valid.sort_values('pred_err',ascending=False).head(5)
            for _,r in valid.iterrows():
                examples.append({'kurum_id':inst,'aile':fam,'saat_utc':r.hour.isoformat(),
                   'n10':int(r.n10),'saatlik_ortalama':float(r[av]),
                   'basit_ortalama':float(r.mean10),'akis_agirlikli':float(r.weighted_flow),
                   'ortuk_payda_tahmini':float(r.weighted_den),
                   'saatlik_toplam':float(r[sm]),'10dk_toplamlari':float(r.sum10),
                   'saatlik_payda':float(r.hour_den),'10dk_payda_toplami':float(r.den10),
                   'tahmin_mutlak_fark':float(r.pred_err)})
    print('Tamamlanan kurum:',inst)

frames={
 '15_Ortalama_Formul_ve_Payda_Karsilastirmasi.tsv':pd.DataFrame(results),
 '15_Ortuk_Payda_Uyumu.tsv':pd.DataFrame(unusual),
 '15_En_Buyuk_Fark_Ornekleri.tsv':pd.DataFrame(examples),
 '15_Ornek_Kurum_Kapsami.tsv':pd.DataFrame(coverage)}
for name,df in frames.items():
    fn=OUT/name;df.to_csv(fn,sep='\t',index=False,encoding='utf-8-sig');print('Kaydedildi:',fn,'satir=',len(df))
print('\n=== TAM 6 PENCERE ICIN 0.05 TOLERANS YONTEM KARSILASTIRMASI ===')
s=frames['15_Ortalama_Formul_ve_Payda_Karsilastirmasi.tsv']
print(s.loc[s.saat_grubu.eq('tam_6_pencere'),['kurum_id','aile','yontem','saat_sayisi','eslesme_0_05_yuzde','medyan_mutlak_fark']].to_string(index=False))
print('\n=== PAYDA TUTARLILIGI ===')
print(frames['15_Ortuk_Payda_Uyumu.tsv'].to_string(index=False))
print('\n=== EN BUYUK FARKLARDAN ILK 10 ===')
print(frames['15_En_Buyuk_Fark_Ornekleri.tsv'].head(10).to_string(index=False))
meta={'analiz':'15 Ortuk payda hipotezi','utc':datetime.now(timezone.utc).isoformat(),
      'kurumlar':IDS,'uyari':'sum/average iliskisi deneysel bir vekildir; yuvarlama ve kaynak semantigi dikkate alinmalidir. Ham veri degistirilmedi.'}
(OUT/'15_Ortuk_Payda_Raporu.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n15 TAMAMLANDI. Ham veri degistirilmedi.')
