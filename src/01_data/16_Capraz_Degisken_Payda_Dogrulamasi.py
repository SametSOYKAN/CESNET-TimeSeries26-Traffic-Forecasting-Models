"""CESNET-TimeSeries26 | 16 - Capraz degiskenle bagimsiz payda sinamasi.
Saatlik hedef ortalamayi hesaplarken HEDEF ailenin kendi ortalamasi payda hesabinda kullanilmaz.
Bes ornek kurum, salt okunur arsiv; Colab/Python 3.10+.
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
IDS = [0, 21, 99, 140, 285]
FAMS = ['n_dest_ip','n_dest_asn','n_dest_ports']
if not ARCH.is_file(): raise FileNotFoundError(ARCH)
required = {'institutions/times/times_1_hour.csv', 'institutions/times/times_10_minutes.csv'}
for i in IDS:
    required |= {f'institutions/agg_1_hour/{i}.csv',f'institutions/agg_10_minutes/{i}.csv'}
contents={}
print('='*76)
print('16 - CAPRAZ DEGISKEN PAYDASIYLA BAGIMSIZ SAATLIK ORTALAMA DENETIMI')
print('Hedef ortalama, kendi paydasini uretmek icin KULLANILMAZ.')
print('Ham veriler degistirilmez.')
print('='*76)
with tarfile.open(ARCH,'r|gz') as tf:
    for member in tf:
        if not member.isfile(): continue
        name=member.name.replace('\\','/').lstrip('./')
        if name not in required: continue
        f=tf.extractfile(member)
        if f is None: continue
        with f: contents[name]=pd.read_csv(io.BytesIO(f.read()))
        print('Okundu:',name,'satir:',len(contents[name]))
        if len(contents)==len(required): break
missing=required-set(contents)
if missing: raise RuntimeError('Eksik arsiv uyeleri: '+str(sorted(missing)))
time={}
for resolution in ['1_hour','10_minutes']:
    x=contents[f'institutions/times/times_{resolution}.csv'][['id_time','time']].copy()
    x['utc']=pd.to_datetime(x.time,utc=True,errors='raise')
    if x.id_time.duplicated().any() or x.utc.duplicated().any(): raise ValueError('Yinelenen zaman: '+resolution)
    time[resolution]=x[['id_time','utc']]

def relative_gap(a,b):
    return np.abs(a-b)/np.maximum((np.abs(a)+np.abs(b))/2,1.)

results=[]; denoms=[]; mismatches=[]; coverage=[]
for inst in IDS:
    h=contents[f'institutions/agg_1_hour/{inst}.csv'].merge(time['1_hour'],on='id_time',validate='one_to_one')
    t=contents[f'institutions/agg_10_minutes/{inst}.csv'].merge(time['10_minutes'],on='id_time',validate='one_to_one')
    h['hour']=h.utc.dt.floor('h'); t['hour']=t.utc.dt.floor('h')
    if h.hour.duplicated().any() or t.utc.duplicated().any(): raise ValueError('Yinelenen kurum zamani')
    agg=pd.DataFrame(index=t.groupby('hour').size().index)
    agg['n10']=t.groupby('hour').size()
    for fam in FAMS:
        sm='sum_'+fam; av='average_'+fam
        # Ondalik yuvarlama 0 olan ortalamalarda payda tanimsizdir; tahmin icin kullanma.
        vals=t[['hour',sm,av]].copy()
        for c in [sm,av]: vals[c]=pd.to_numeric(vals[c],errors='raise').astype(float)
        vals['den']=np.where(vals[av]>0,vals[sm]/vals[av],np.nan)
        vals['usable']=(vals[av]>0)&np.isfinite(vals.den)&(vals.den>0)
        agg[f'num10_{fam}']=vals.groupby('hour')[sm].sum()
        agg[f'den10_{fam}']=vals.groupby('hour').den.sum(min_count=1)
        agg[f'valid10_{fam}']=vals.groupby('hour').usable.sum()
        agg[f'avg10_{fam}']=vals.groupby('hour')[av].mean()
        h[f'sum_{fam}']=pd.to_numeric(h[sm],errors='raise').astype(float)
        h[f'average_{fam}']=pd.to_numeric(h[av],errors='raise').astype(float)
        h[f'den_h_{fam}']=np.where(h[av]>0,h[sm]/h[av],np.nan)
    j=h[['hour']+[f'sum_{f}' for f in FAMS]+[f'average_{f}' for f in FAMS]+[f'den_h_{f}' for f in FAMS]].merge(
        agg,left_on='hour',right_index=True,validate='one_to_one',how='left')
    coverage.append({'kurum_id':inst,'saatlik_saat':len(j),'tam_alti_alt_pencere':int(j.n10.eq(6).sum()),
        'eksik_alt_pencere':int(j.n10.between(1,5).sum())})
    for source in FAMS:
        for target in FAMS:
            if source==target: continue
            # Kaynak IP/ASN/port ailesinin 10-dakikalik SUM/AVERAGE oranindan
            # TUM HEDEF ailenin saatlik ortalamasini tahmin ediyoruz.
            # Target'in average degeri bu tahmini olusturmak icin kullanilmiyor.
            n=j[f'num10_{target}']
            d=j[f'den10_{source}']
            predicted=n/d
            actual=j[f'average_{target}']
            valid=(j.n10>0)&(j[f'valid10_{source}']==j.n10)&np.isfinite(predicted)&(d>0)&np.isfinite(actual)
            abs_err=(actual-predicted).abs()
            for grouping, mask in [('tum',valid),('tam_6',valid&j.n10.eq(6)),('eksik_1_5',valid&j.n10.between(1,5))]:
                e=abs_err[mask]
                if e.empty: continue
                results.append({'kurum_id':inst,'payda_kaynagi':source,'tahmin_edilen_aile':target,'saat_grubu':grouping,
                    'saat_sayisi':len(e),'eslesme_0_01_yuzde':round(100*float((e<=.01).mean()),3),
                    'eslesme_0_05_yuzde':round(100*float((e<=.05).mean()),3),
                    'medyan_mutlak_fark':float(e.median()),'p95_mutlak_fark':float(e.quantile(.95)),
                    'en_buyuk_mutlak_fark':float(e.max())})
                if grouping=='tam_6':
                    cases=j.loc[mask,['hour','n10']].copy()
                    cases['actual']=actual[mask]; cases['predicted']=predicted[mask]; cases['abs_err']=e
                    for _,r in cases.sort_values('abs_err',ascending=False).head(3).iterrows():
                        mismatches.append({'kurum_id':inst,'payda_kaynagi':source,'hedef':target,'saat_utc':r.hour.isoformat(),
                            'n10':int(r.n10),'saatlik_gercek':float(r.actual),'capraz_tahmin':float(r.predicted),'mutlak_fark':float(r.abs_err)})
    # Birbirinden ayri degisken ailelerinin kendi icinden cikarilan paydalarini karsilastir.
    for left,right in [('n_dest_ip','n_dest_asn'),('n_dest_ip','n_dest_ports'),('n_dest_asn','n_dest_ports')]:
        for scale in ['h','10']:
            if scale=='h': a=j[f'den_h_{left}'];b=j[f'den_h_{right}']
            else: a=j[f'den10_{left}'];b=j[f'den10_{right}']
            mask=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
            rg=relative_gap(a[mask],b[mask])
            if not len(rg):continue
            denoms.append({'kurum_id':inst,'cozunurluk':scale,'aile_1':left,'aile_2':right,
                'karsilastirilan_saat':int(mask.sum()),'medyan_goreli_fark_yuzde':float(100*rg.median()),
                'p95_goreli_fark_yuzde':float(100*rg.quantile(.95)),
                'goreli_fark_1_yuzde_alti':float(100*(rg<.01).mean())})
    print('Tamamlanan kurum:',inst)

frames={
 '16_Capraz_Payda_Tahmin_Ozeti.tsv':pd.DataFrame(results),
 '16_Aileler_Arasi_Payda_Tutarliligi.tsv':pd.DataFrame(denoms),
 '16_Capraz_Tahmin_En_Buyuk_Farklar.tsv':pd.DataFrame(mismatches),
 '16_Ornek_Kurum_Kapsami.tsv':pd.DataFrame(coverage),
}
for name,df in frames.items():
    fn=OUT/name; df.to_csv(fn,sep='\t',index=False,encoding='utf-8-sig')
    print('Kaydedildi:',fn,'satir:',len(df))
print('\n=== HEDEF ORTALAMADAN BAGIMSIZ CAPRAZ TAHMIN / 6 PENCERE ===')
a=frames['16_Capraz_Payda_Tahmin_Ozeti.tsv']
print(a[a.saat_grubu.eq('tam_6')][['kurum_id','payda_kaynagi','tahmin_edilen_aile','saat_sayisi','eslesme_0_05_yuzde','p95_mutlak_fark']].to_string(index=False))
print('\n=== AYRI DEGISKEN AILELERININ PAYDA UYUMU ===')
print(frames['16_Aileler_Arasi_Payda_Tutarliligi.tsv'].to_string(index=False))
print('\n=== EN BUYUK CAPRAZ TAHMIN FARKLARI (ILK 10) ===')
print(frames['16_Capraz_Tahmin_En_Buyuk_Farklar.tsv'].sort_values('mutlak_fark',ascending=False).head(10).to_string(index=False))
meta={'analiz':'16 Capraz degisken payda sinamasi','utc':datetime.now(timezone.utc).isoformat(),
 'kurumlar':IDS,'aciklama':'Hedef ailenin average degeri tahmin formulunun paydasinda kullanilmaz; payda baska aileden gelir.',
 'sinirlar':'Kaynak ailenin sum/average orani yuvarlama nedeniyle belirsizdir; paydalarin gercek fiziksel tanimi bu deneyle tek basina kanitlanmaz.',
 'ham_veri_degistirildi':False}
(OUT/'16_Capraz_Payda_Raporu.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n16 TAMAMLANDI. Ham veri degistirilmedi.')
