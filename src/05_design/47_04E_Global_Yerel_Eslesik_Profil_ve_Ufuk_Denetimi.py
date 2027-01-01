# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 47.4E: 47.4B ve 47.4D eslesik hata denetimi.

SADECE VAR OLAN SONUC TSV'LERINI OKUR. Hammadde arsivine gitmez.

V2: 47.4D TSV dosyalari %.10g ile yazildigi icin MASE ve gercek hedef
alanlarinda olusabilen yuvarlama farklari kaynak seviyesinde denetlenir.
Karsilastirmada 47.4B Naive_7 kaynak degerleri kanonik alinir;
47.4B/47.4D dosyalari DEGISTIRILMEZ.
CPU, GPU/model egitimi yok, tarihsel test hedefi okunmaz.

Eşlenik modeller: Naive_7, Ridge (1_day, yerel/recursive),
LSTM ve GRU (1_day, global/direct 7 gun).

Yayin iddiasi yok: 47.4B/47.4D yöntem farkları ve sadece 8 uygun
Takvim haftası istatistiksel kanıt gücünü kısıtlar.

Colab dizin: Colab Notebooks/06_Python_Kodları/
Opsiyonel: CESNET47E_B_DIR, CESNET47E_D_DIR,
CESNET47E_PROFILE_DIR, CESNET47_REPORT_ROOT, CESNET47E_SELF_TEST=1.
"""
from __future__ import annotations
import os, json, math
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path('/content/drive/MyDrive/Colab Notebooks/03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi')
OUT_ROOT=Path(os.environ.get('CESNET47_REPORT_ROOT',str(ROOT)))
MODELS=['Naive_7','Ridge','LSTM','GRU']
COLS=['kurum_id','tau_utc']
# 47.4D '%.10g' olarak kaydedildi: 10 anlamli basamak icin
# en fazla ~5e-10 bagil yuvarlama farki beklenir.
SERIAL_RTOL=1e-9
SERIAL_ATOL=1e-7

def check(cond,msg):
    if not bool(cond):raise RuntimeError(msg)

def find_source(env,prefix,required):
    if os.environ.get(env):
        p=Path(os.environ[env]);check(p.is_dir(),f'{env} klasoru yok: {p}')
        check(all((p/r).is_file() for r in required),f'{env} dosyasi eksik: {p}')
        return p
    dirs=sorted((p for p in OUT_ROOT.glob(prefix+'*') if p.is_dir() and
                 all((p/r).is_file() for r in required)),reverse=True)
    check(len(dirs)>0,'Kaynak bulunamadi: '+prefix)
    return dirs[0]

def readtsv(folder,filename):
    return pd.read_csv(folder/filename,sep='\t',encoding='utf-8-sig')

def standardize(df,horizon):
    a=df.copy()
    a['kurum_id']=a['kurum_id'].astype(int)
    a['tau_utc']=pd.to_datetime(a['tau_utc'],utc=True)
    if horizon=='GUN':
        if 'gun_ufku' in a.columns:a=a.rename(columns={'gun_ufku':'gun_ileri'})
        a['gun_ileri']=a['gun_ileri'].astype(int)
        check(a.gun_ileri.between(1,7).all(),'Gun ufku 1-7 disinda')
    check(a[['kurum_id','tau_utc','model']+(['gun_ileri'] if horizon=='GUN' else [])].duplicated().sum()==0,
          'Benzersiz olmayan tahmin anahtari')
    return a

def metric(y,p,d):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    check(len(y)>0 and len(y)==len(p) and np.isfinite(y).all() and np.isfinite(p).all(),
          'Hata hesaplamasinda eksik veya sonlu olmayan sayi')
    ae=np.abs(y-p);se=(y-p)**2;div=np.abs(y)+np.abs(p)
    out={'MAE':float(ae.mean()),'RMSE':float(np.sqrt(se.mean())),
         'SMAPE_yuzde':float(np.divide(200*ae,div,out=np.zeros_like(ae),where=div>0).mean()),
         'WAPE_yuzde':float(100*ae.sum()/np.abs(y).sum()) if np.abs(y).sum()>0 else np.nan,
         'MASE':float(ae.mean()/d) if np.isfinite(d) and d>0 else np.nan}
    ss=float(((y-y.mean())**2).sum())
    out['R2']=float(1-se.sum()/ss) if len(y)>=2 and ss>0 else np.nan
    return out

def check_serialized_values(left,right,name):
    """Saglam kaynak denetimi: onemli sayisal uyusmazliklari ASLA gizleme.

    47.4D, %.10g ile diske yazildigindan 47.4B'nin daha uzun
    float temsiliyle bit duzeyinde ayni olmak zorunda degildir.
    """
    aa=pd.to_numeric(left,errors='raise').to_numpy(dtype=np.float64)
    bb=pd.to_numeric(right,errors='raise').to_numpy(dtype=np.float64)
    check(len(aa)==len(bb),name+': dizi boyutu farkli')
    ok=np.isclose(aa,bb,atol=SERIAL_ATOL,rtol=SERIAL_RTOL,equal_nan=True)
    if not ok.all():
        bad=np.flatnonzero(~ok)
        k=int(bad[0]);n=len(bad)
        raise RuntimeError(f'{name}: {n} anlamli uyusmazlik; ilk satir={k}, '
                           f'deger_47D={aa[k]!r}, deger_47B={bb[k]!r}. '
                           'Sadece yazim yuvarlamasi olmayan fark tespit edildi.')
    valid=np.isfinite(aa)&np.isfinite(bb)
    absdiff=np.abs(aa[valid]-bb[valid])
    reldiff=absdiff/np.maximum(np.abs(bb[valid]),1e-12)
    return {'alan':name,'kontrol_edilen_satir':len(aa),
            'en_buyuk_mutlak_fark':float(absdiff.max()) if absdiff.size else 0.,
            'en_buyuk_bagil_fark':float(reldiff.max()) if reldiff.size else 0.}


def self_test():
    y=[0,10,20];p=[0,15,10]
    r=metric(y,p,10)
    check(np.isclose(r['MAE'],5) and np.isclose(r['MASE'],.5),'MAE/MASE yanlis')
    check(np.isfinite(r['SMAPE_yuzde']) and np.isfinite(r['R2']),'Metrik NaN')
    a=pd.DataFrame({'kurum_id':[1,1],'tau_utc':['2025-07-07','2025-07-07'],
                    'model':['LSTM','LSTM'],'gun_ufku':[1,2]})
    check(len(standardize(a,'GUN'))==2,'Gunluk anahtar bozuk')
    b=pd.Series([1234567.123456789, 0.001234567890123, np.nan, 987654321.9876543])
    d=pd.Series([float(f'{v:.10g}') if np.isfinite(v) else v for v in b])
    check_serialized_values(d,b,'10_basamakli_deneme')
    try:
        check_serialized_values(pd.Series([1234567.103]),pd.Series([1234567.123456789]),'kotu_fark')
    except RuntimeError:pass
    else:raise RuntimeError('Anlamli fark yakalanmadi: self-test bozuk')
    print('47.4E sentetik self-test OK (yuvarlama kabul, anlamli fark ret). Model egitimi yok.')

def prepare():
    ddir=find_source('CESNET47E_D_DIR','47_04D_GLOBAL_GUNLUK_DIRECT7_',
              ['47_04D_Gunluk_Tahminler.tsv','47_04D_Haftalik_Tahminler.tsv',
               '47_04D_Protokol_ve_Sinirlar.json'])
    bdir=find_source('CESNET47E_B_DIR','47_04B_RIDGE_PILOT_',
              ['47_04B_Gunluk_Tahminler.tsv','47_04B_Haftalik_Tahminler.tsv',
               '47_04B_Egitim_Kayitlari.tsv'])
    pdir=find_source('CESNET47E_PROFILE_DIR','47_03B_YEREL_GLOBAL_MIMARI_',
              ['47_03B_Kurum_Train_Trafik_Profilleri.tsv'])
    btrain=readtsv(bdir,'47_04B_Egitim_Kayitlari.tsv')
    check(len(btrain)==810 and btrain.kurum_id.nunique()==270,
          '47.4B Ridge dosyasi tam 270 kurum deneyine ait degil')
    cfg=json.loads((ddir/'47_04D_Protokol_ve_Sinirlar.json').read_text(encoding='utf8'))
    check(cfg.get('cohort')==270 and cfg.get('valid_institution_weeks')==1484 and
          cfg.get('test_values_processed') is False,'47.4D protokolu uyusmuyor')
    profile=readtsv(pdir,'47_03B_Kurum_Train_Trafik_Profilleri.tsv')
    check(len(profile)==270 and profile.kurum_id.nunique()==270,'47.3B kurum profili bozuk')
    print('47.4D:',ddir);print('47.4B:',bdir);print('47.3B:',pdir)
    pairs={}
    precision_audit=[]
    for target,file_d,file_b,idxcol in [
        ('GUN','47_04D_Gunluk_Tahminler.tsv','47_04B_Gunluk_Tahminler.tsv','gun_ileri'),
        ('HAFTA','47_04D_Haftalik_Tahminler.tsv','47_04B_Haftalik_Tahminler.tsv',None)]:
        d=readtsv(ddir,file_d);b=readtsv(bdir,file_b)
        b=b.loc[(b.olcek=='1_day')&(b.model.isin(['Ridge','Naive_7']))]
        d=standardize(d,target);b=standardize(b,target)
        xkey=COLS+([idxcol] if idxcol else [])
        actual='gercek_gunluk_n_flows' if target=='GUN' else 'gercek_haftalik_n_flows'
        pred='tahmin_gunluk_n_flows' if target=='GUN' else 'tahmin_haftalik_n_flows'
        den='MASE_gun_egitim_payda' if target=='GUN' else 'MASE_hafta_egitim_payda'
        size=1484*(7 if target=='GUN' else 1)
        check(len(d)==size*3 and set(d.model)=={'LSTM','GRU','Naive_7'},'47.4D satir sayisi / model eksik')
        check(len(b)==size*2 and set(b.model)=={'Ridge','Naive_7'},'47.4B tam satirlar/model eksik')
        nd=d.loc[d.model=='Naive_7',xkey+[actual,pred,den]]
        nb=b.loc[b.model=='Naive_7',xkey+[actual,pred,den]]
        j=nd.merge(nb,on=xkey,validate='one_to_one',suffixes=('_d','_b'))
        check(len(j)==size and len(nd)==len(nb),'Naive-7 anahtar eslesme hatasi')
        # 47.4D on basamak, 47.4B tam float hassasiyetle yazildi.
        # FARKLARI ONCE DENETLE; asla kontrol etmeden esit varsayma.
        for nm in (actual,pred,den):
            rec=check_serialized_values(j[nm+'_d'],j[nm+'_b'],
                                        target+'/Naive_7/'+nm)
            rec['hedef']=target
            precision_audit.append(rec)

        # Kaynaktaki butun modellerin GERCEK hedefleri ve MASE paydalari
        # 47.4B Naive_7 ile ayni olmali (yalniz yazim yuvarlamasi serbest).
        # Kontrolden sonra B tablosunun tam hassasiyetli degerlerini esas al.
        canonical=nb[xkey+[actual,den]].rename(columns={
            actual:actual+'__B_referans',den:den+'__B_referans'})
        for label,table in [('47.4D',d),('47.4B',b)]:
            orig_n=len(table)
            table=table.merge(canonical,on=xkey,validate='many_to_one',how='left',indicator=True)
            check(len(table)==orig_n and table['_merge'].eq('both').all(),
                  label+' eksik kaynak anahtari veya birlestirme kaydi bozuk')
            table=table.drop(columns=['_merge'])
            # Eksik hedefler icin NaN kontrolu burada is_close tarafindan yakalanir.
            for nm in (actual,den):
                rec=check_serialized_values(table[nm],table[nm+'__B_referans'],
                                            target+'/'+label+'/tum_modeller/'+nm)
                rec['hedef']=target
                precision_audit.append(rec)
                table[nm]=table.pop(nm+'__B_referans')
            if label=='47.4D':d=table
            else:b=table

        # Naive_7 ve Ridge icin kanonik 47.4B tahminlerini kullan.
        # LSTM/GRU tahminleri 47.4D'den alinir; tahminler DEGISTIRILMEZ.
        combined=pd.concat([d.loc[d.model.isin(['LSTM','GRU'])],
                            b.loc[b.model.isin(['Naive_7','Ridge'])]],
                           ignore_index=True)
        check(len(combined)==size*4,'Birlestirilen satir sayisi yanlis')
        check(combined.groupby(xkey).size().eq(4).all(),'Model anahtarlari ortak degil')
        check(combined.groupby(xkey)[actual].nunique(dropna=False).eq(1).all(),
              'Dort modelin gercek hedefleri farkli')
        check(combined.groupby(xkey)[den].nunique(dropna=False).eq(1).all(),
              'Dort model MASE paydasi farkli')
        check(combined.kurum_id.nunique()==255 and combined.tau_utc.nunique()==8,
              '255 kurum/8 takvim haftasi bekleniyordu')
        check(combined.groupby('model').size().eq(size).all(),'Model bazli veri eksik')
        pairs[target]={'data':combined,'actual':actual,'pred':pred,'den':den,'xkey':xkey}
        print(target,'eslesen hedef:',size,'| modeller:',MODELS)
    return pairs,profile,ddir,bdir,pdir,precision_audit

def run():
    if os.environ.get('CESNET47E_SELF_TEST')=='1':return self_test()
    pairs,profile,ddir,bdir,pdir,precision_audit=prepare()
    out=OUT_ROOT/('47_04E_ESLESIK_PROFIL_UFUK_DENETIMI_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    results=[];horizon=[];calendar=[]
    for target,entry in pairs.items():
        df=entry['data'];actual=entry['actual'];pred=entry['pred'];den=entry['den']
        for (iid,m),g in df.groupby(['kurum_id','model'],sort=True):
            d=float(g[den].iloc[0]); results.append({'hedef':target,'kurum_id':int(iid),'model':m,
                'n_tahmin':len(g),'n_hafta':g.tau_utc.nunique(),**metric(g[actual],g[pred],d)})
        if target=='GUN':
            for (h,m),g in df.groupby(['gun_ileri','model'],sort=True):
                yy=g[actual].to_numpy(dtype=float);pp=g[pred].to_numpy(dtype=float)
                err=np.abs(yy-pp);denom=np.abs(yy)+np.abs(pp)
                horizon.append({'gun_ileri':int(h),'model':m,'n_kurum_hafta':len(g),
                      'toplu_MAE':float(err.mean()),'medyan_tekil_AE':float(np.median(err)),
                      'toplu_SMAPE_yuzde':float(np.divide(200*err,denom,out=np.zeros_like(err),where=denom>0).mean())})
        for (tau,m),g in df.groupby(['tau_utc','model'],sort=True):
            err=np.abs(g[actual].to_numpy(dtype=float)-g[pred].to_numpy(dtype=float))
            calendar.append({'hedef':target,'tau_utc':str(tau),'model':m,
                'n_kurum':g.kurum_id.nunique(),'n_hedef':len(g),'toplu_MAE':float(err.mean()),
                'medyan_tekil_AE':float(np.median(err))})
    scores=pd.DataFrame(results)
    check(len(scores)==255*4*2 and scores[['hedef','kurum_id','model']].duplicated().sum()==0,
          'Kurum model skorları eksik')
    macro=[]
    for (target,m),g in scores.groupby(['hedef','model']):
        row={'hedef':target,'model':m,'n_kurum':len(g)}
        for met in ('MAE','RMSE','SMAPE_yuzde','WAPE_yuzde','MASE','R2'):
            vals=g[met].dropna().to_numpy(dtype=float)
            row['makro_'+met]=float(vals.mean()) if len(vals) else np.nan
            row['medyan_'+met]=float(np.median(vals)) if len(vals) else np.nan
            row['Q1_'+met]=float(np.quantile(vals,.25)) if len(vals) else np.nan
            row['Q3_'+met]=float(np.quantile(vals,.75)) if len(vals) else np.nan
        macro.append(row)
    macro=pd.DataFrame(macro)
    baselines=['Naive_7','Ridge']
    compare=[]
    for target,g in scores.groupby('hedef'):
        piv=g.pivot(index='kurum_id',columns='model',values='MAE')
        check(list(sorted(piv.columns))==list(sorted(MODELS)) and len(piv)==255,
              'Kurum bazinda eslesik model eksik')
        for base in baselines:
            for challenger in [m for m in MODELS if m!=base]:
                dif=piv[base]-piv[challenger]
                compare.append({'hedef':target,'referans':base,'karsilastirilan':challenger,
                    'kurum_sayisi':len(dif),
                    'karsilastirilan_daha_iyi_kurum':int((dif>1e-8).sum()),
                    'referans_daha_iyi_kurum':int((dif< -1e-8).sum()),
                    'berabere':int((np.abs(dif)<=1e-8).sum()),
                    'medyan_referans_eksi_model_MAE':float(dif.median()),
                    'ortalama_referans_eksi_model_MAE':float(dif.mean())})
    comp=pd.DataFrame(compare)
    flags=['profil_eksik_gozlem_yuksek','profil_dusuk_varyans',
           'profil_yuksek_varyans','profil_gercek_sifir_sik']
    joined=scores.merge(profile,on='kurum_id',validate='many_to_one')
    profrows=[]
    for flag in flags:
        if flag not in joined:continue
        sel=joined[flag].astype(str).str.lower().isin(['true','1','1.0'])
        for (target,m),g in joined.loc[sel].groupby(['hedef','model']):
            profrows.append({'profil':flag,'hedef':target,'model':m,
                'n_kurum':g.kurum_id.nunique(),'makro_MAE':float(g.MAE.mean()),
                'medyan_MAE':float(g.MAE.median()),
                'medyan_SMAPE':float(g.SMAPE_yuzde.median()),
                'medyan_MASE':float(g.MASE.median())})
    profout=pd.DataFrame(profrows)
    check('egitim_gunluk_ortalama_n_flows' in profile.columns,'47.3B train hacim kolon yok')
    vol=profile[['kurum_id','egitim_gunluk_ortalama_n_flows']].copy()
    vol['egitim_gunluk_ortalama_n_flows']=pd.to_numeric(vol['egitim_gunluk_ortalama_n_flows'],errors='coerce')
    vol=vol.loc[vol.egitim_gunluk_ortalama_n_flows.notna()]
    vol['egitim_hacim_dortlugu']=pd.qcut(vol.egitim_gunluk_ortalama_n_flows.rank(method='first'),
                                              4,labels=['Q1_en_dusuk','Q2','Q3','Q4_en_yuksek'])
    vjoined=scores.merge(vol,on='kurum_id',validate='many_to_one')
    vout=(vjoined.groupby(['egitim_hacim_dortlugu','hedef','model'],observed=True)
         .agg(n_kurum=('kurum_id','nunique'),
              makro_MAE=('MAE','mean'),medyan_MAE=('MAE','median'),
              medyan_MASE=('MASE','median'),
              medyan_SMAPE=('SMAPE_yuzde','median')).reset_index())
    files={'47_04E_Kurum_Bazli_4_Model_Metrikleri.tsv':scores,
      '47_04E_Makro_Medyan_ve_Ceyrekler.tsv':macro,
      '47_04E_Eslesik_Kurum_MAE_Galibiyetleri.tsv':comp,
      '47_04E_Trafik_Profili_Karsilastirma.tsv':profout,
      '47_04E_Egitim_Hacmi_Dortlugu_Karsilastirma.tsv':vout,
      '47_04E_Gun_1_7_Ufuk_Hatalari.tsv':pd.DataFrame(horizon),
      '47_04E_Takvim_Haftalarina_Gore_Hatalar.tsv':pd.DataFrame(calendar),
      '47_04E_Yuvarlama_ve_Kaynak_Uyumu_Denetimi.tsv':pd.DataFrame(precision_audit)}
    for name,df in files.items():
        df.to_csv(out/name,sep='\t',index=False,encoding='utf-8-sig',float_format='%.10g')
        print('Kaydedildi:',name,'|',len(df),'satir')
    metadata={'deney':'47.4E','durum':'Descriptive paired audit, NO TRAINING',
        'source_47_04B':str(bdir),'source_47_04D':str(ddir),'source_47_03B':str(pdir),
        'models':MODELS,'scales':['1_day'],'institution_weeks':1484,
        'reference_precision':'47.4B Naive_7 canonical actual, Naive forecast and MASE denominators',
        'D_serialization':'47.4D %.10g; checked at rtol=1e-9 and atol=1e-7',
        'institutions':255,'valid_calendar_weeks':8,
        'daily_target_keys':10388,'weekly_target_keys':1484,
        'future_test_processed':False,'models_trained':False,
        'warning':['Training strategy confounded with local-global: Ridge recursive, RNN direct7.',
                   'No formal statistical significance test; same-week shared shocks and unequal institution-week counts.',
                   '47.4D write precision is 10 significant digits; rounding-only differences audited.',
                   'Training-only traffic profiles, not mutually exclusive.',
                   'R2 unstable when target series variance is very small.',
                   '47.4B/47.4D validation was already inspected, so no blind test claim.']}
    (out/'47_04E_Denetim_Protokolu.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf8')
    print('\n=== 47.4E MAKRO MAE VE MEDYAN MASE ===')
    print(macro[['hedef','model','n_kurum','makro_MAE','medyan_MAE','makro_MASE','medyan_MASE']].to_string(index=False))
    print('\n=== 47.4E KURUM MAE GALIBIYETLERI ===')
    print(comp[['hedef','referans','karsilastirilan','karsilastirilan_daha_iyi_kurum','referans_daha_iyi_kurum','berabere']].to_string(index=False))
    print('\nCikti:',out)
    print('BITTI: CPU; var olan 47.4B/47.4D TSV kaynaklari disinda hedef n_flows okunmadi; model egitilmedi.')

if __name__=='__main__':run()
