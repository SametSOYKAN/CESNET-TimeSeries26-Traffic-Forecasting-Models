# -*- coding: utf-8 -*-
"""47.5B: read-only diagnostic of 47.5A validation outputs; no training or test access."""
import json, hashlib, os
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
ROOT=Path('/content/drive/MyDrive/Colab Notebooks/03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi')
A=ROOT/'47_05A_YEREL_STRATEJI_KONTROL_20261125T222137_337706Z'
Y=ROOT/'47_04Y_ORTAK_TRAIN_PENCERE_20261125T220516_037942Z'
MASK=ROOT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z'/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv'
HASH='50b5da74533f8da707d920892719273eb3b9e9c81bf289d5162c9665aaa5201f'
MODELS=['Ridge_Direct7','Ridge_Recursive1','HGB_Direct7','HGB_Recursive1','Naive_7']
METRICS=['MAE','RMSE','SMAPE_yuzde','WAPE_yuzde','MASE','R2']
def check(ok,msg):
    if not bool(ok): raise RuntimeError(msg)
def read(p): return pd.read_csv(p,sep='\t',encoding='utf-8-sig')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b): return np.allclose(a,b,rtol=2e-8,atol=1e-5,equal_nan=True)
def write(df,p): df.to_csv(p,sep='\t',index=False,encoding='utf-8-sig',float_format='%.12g')
def metrics(g):
    a=g.gercek.to_numpy(float); p=g.tahmin.to_numpy(float); e=abs(p-a); den=g.payda.to_numpy(float)
    check(np.isnan(den).all() or (np.isfinite(den).all() and (den>0).all() and close(den,den[0])), 'MASE denominator inconsistent')
    total=abs(a).sum(); sst=((a-a.mean())**2).sum(); mae=e.mean()
    return dict(MAE=mae,RMSE=np.sqrt(np.mean(e**2)),SMAPE_yuzde=np.mean(np.divide(200*e,a+p,out=np.zeros_like(e),where=a+p>0)),WAPE_yuzde=100*e.sum()/total if total>0 else np.nan,MASE=mae/den[0] if np.isfinite(den[0]) else np.nan,R2=1-(e**2).sum()/sst if len(a)>1 and sst>0 else np.nan,n=len(a),actual_sum=total,actual_min=a.min(),actual_max=a.max(),pred_max=p.max(),max_abs_error=e.max(),mean_signed_error=(p-a).mean(),SST=sst,train_MASE_den=den[0])
def audit(d,w,mask,old,training,pool,expected=255,weeks=1484):
    k=['kurum_id','tau_utc']; kd=k+['gun_ufku']; d=d.copy();w=w.copy();mask=mask.copy()
    for f in (d,w,mask):f['tau_utc']=pd.to_datetime(f.tau_utc,utc=True)
    check(len(mask)==weeks and mask.kurum_id.nunique()==expected and not mask.duplicated(k).any(),'mask')
    for f,keys,count in [(d,kd,weeks*7),(w,k,weeks)]:
        check(set(f.model)==set(MODELS) and len(f)==count*5 and not f.duplicated(keys+['model']).any(),'model coverage')
        check(np.isfinite(f[['gercek','tahmin']]).all().all() and (f[['gercek','tahmin']]>=0).all().all(),'invalid values')
        base=f[f.model=='Naive_7'].sort_values(keys).reset_index(drop=True)
        for m,g in f.groupby('model'):
            g=g.sort_values(keys).reset_index(drop=True);check(g[keys].equals(base[keys]) and close(g.gercek,base.gercek) and close(g.payda,base.payda),'target/key/den mismatch '+m)
        check(set(map(tuple,base[k].drop_duplicates().to_numpy()))==set(map(tuple,mask[k].to_numpy())),'mask key mismatch')
    check(set(d.gun_ufku)==set(range(1,8)) and d.groupby(k+['model']).size().eq(7).all(),'horizon coverage')
    sums=d.groupby(k+['model'],as_index=False)[['gercek','tahmin']].sum().sort_values(k+['model']).reset_index(drop=True); ws=w.sort_values(k+['model']).reset_index(drop=True)
    check(sums[k+['model']].equals(ws[k+['model']]) and all(close(sums[c],ws[c]) for c in ['gercek','tahmin']),'weekly sum mismatch')
    for kind in ['Ridge','HGB']:
        f=d[d.gun_ufku==1].pivot(index=k,columns='model',values='tahmin');check(close(f[kind+'_Direct7'],f[kind+'_Recursive1']),'first horizon mismatch')
    scores=[]
    for h,f in [('GUN',d),('HAFTA',w)]:
        for (i,m),g in f.groupby(['kurum_id','model']):scores.append(dict(hedef=h,kurum_id=i,model=m,**metrics(g)))
    sc=pd.DataFrame(scores);keys=['hedef','kurum_id','model'];check(len(sc)==expected*10 and not old.duplicated(keys).any(),'scores coverage')
    merged=sc.merge(old[keys+METRICS],on=keys,how='outer',indicator=True,suffixes=('','_old'),validate='one_to_one');check(merged._merge.eq('both').all() and all(close(merged[c],merged[c+'_old']) for c in METRICS),'saved metric mismatch')
    check(not training.duplicated(['kurum_id','model']).any(),'training duplicate');check(not pool.duplicated(['kurum_id','tau_train_day']).any(),'pool duplicate')
    tr=training[training.model=='Ridge'][['kurum_id','draws','unique_draws']].merge(pool.groupby('kurum_id').size().rename('common_windows').reset_index(),on='kurum_id',validate='one_to_one');check(tr.kurum_id.is_unique and set(sc.kurum_id).issubset(set(tr.kurum_id)),'training coverage')
    sc=sc.merge(tr,on='kurum_id',validate='many_to_one');tops=[];contr=[];sens=[];hf=[]
    for h,g in sc.groupby('hedef'):
        for m,gg in g.groupby('model'):
            for metric in ['WAPE_yuzde','MASE','R2']:
                z=gg[np.isfinite(gg[metric])].copy(); z=z.sort_values(metric,ascending=(metric=='R2'));z['metric']=metric;z['rank_extreme']=np.arange(1,len(z)+1);tops.append(z.head(10))
                loss=(-z[metric]).clip(lower=0) if metric=='R2' else z[metric].clip(lower=0)
                for n in [1,5,10]:
                    contr.append(dict(hedef=h,model=m,metric=metric,top_n=n,n_defined=len(z),macro=z[metric].mean(),median=z[metric].median(),extreme_loss_share_pct=100*loss.head(n).sum()/loss.sum() if loss.sum()>0 else np.nan,mean_without_top_n=z[metric].iloc[n:].mean()))
        for kind in ['Ridge','HGB']:
            p=g.pivot(index='kurum_id',columns='model',values='MAE');diff=p[kind+'_Direct7']-p[kind+'_Recursive1'];s=diff.sort_values(ascending=False);pos=s.clip(lower=0)
            for n in [0,1,5,10]:sens.append(dict(hedef=h,model=kind,removed_largest_positive=n,mean_difference_remaining=s.iloc[n:].mean(),median_difference_remaining=s.iloc[n:].median(),positive_loss_share_pct=100*pos.head(n).sum()/pos.sum() if pos.sum()>0 else np.nan))
    d['abs_error']=abs(d.gercek-d.tahmin);d['signed_error']=d.tahmin-d.gercek
    by=d.groupby(['model','gun_ufku','kurum_id'],as_index=False)[['abs_error','signed_error']].mean()
    for kind in ['Ridge','HGB']:
        for h,g in by.groupby('gun_ufku'):
            p=g.pivot(index='kurum_id',columns='model',values='abs_error');delta=p[kind+'_Direct7']-p[kind+'_Recursive1'];hf.append(dict(model=kind,gun_ufku=h,mean_direct=p[kind+'_Direct7'].mean(),mean_recursive=p[kind+'_Recursive1'].mean(),mean_diff=delta.mean(),median_diff=delta.median(),direct_better=int((delta<0).sum()),recursive_better=int((delta>0).sum()),ties=int((delta==0).sum())))
    return sc,pd.concat(tops,ignore_index=True),pd.DataFrame(contr),pd.DataFrame(sens),pd.DataFrame(hf)
def main():
    p=json.loads((A/'47_05A_Protokol.json').read_text());yp=json.loads((Y/'47_04Y_Protokol.json').read_text());poolfile=Y/'47_04Y_Ortak_Pencere_Havuzu.tsv'
    check(p['status']=='COMPLETE' and p['test_targets_numerically_parsed'] is False and p['schedule_sha256']==yp['schedule_sha256']==HASH and yp['status']=='SCHEDULE_COMPLETE','source protocol');check(sha(Y/'47_04Y_Sabit_Egitim_Sirasi.tsv')==HASH and sha(poolfile)==yp['pool_sha256'],'source hash')
    tr=read(A/'47_05A_Egitim.tsv');pool=read(poolfile);check(len(pool)==134972 and len(tr)==538 and tr.scalar_fits.sum()==3766 and tr.draws.eq(512).all() and set(pool.kurum_id)==set(p['train_ids']),'training coverage')
    sc,tops,contr,sens,hf=audit(read(A/'47_05A_Gunluk.tsv'),read(A/'47_05A_Haftalik.tsv'),read(MASK),read(A/'47_05A_Kurum_Metrikleri.tsv'),tr,pool)
    out=ROOT/('47_05B_STRATEJI_HATA_DENETIMI_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir()
    for n,t in [('Kurum_Denetimi',sc),('Metrik_Uc_Kurumlar',tops),('Metrik_Yogunluk',contr),('MAE_Duyarlilik',sens),('Ufuk_Farki',hf)]:write(t,out/f'47_05B_{n}.tsv')
    (out/'47_05B_Protokol.json').write_text(json.dumps(dict(status='COMPLETE',source=str(A),schedule_sha256=HASH,training=False,test_access=False,score_rows=len(sc),sensitivity='post hoc; no removal from primary results'),indent=2),encoding='utf8')
    cols=['hedef','metric','kurum_id','rank_extreme','MAE','WAPE_yuzde','MASE','R2','actual_sum','SST','train_MASE_den','pred_max','common_windows','unique_draws']
    print('=== RIDGE DIRECT7 | EN UÇ KURUMLAR (her metrik ilk 3) ===');print(tops[(tops.model=='Ridge_Direct7')&(tops.rank_extreme<=3)][cols].to_string(index=False))
    print('\n=== RIDGE DIRECT7 | METRIK YOĞUNLUĞU ===');print(contr[contr.model=='Ridge_Direct7'].to_string(index=False))
    print('\n=== MAE FARKI | EN BÜYÜK POZITIF FARKLARI ÇIKARMA DUYARLILIĞI (KEŞİFSEL) ===');print(sens.to_string(index=False))
    print('\n=== UFUK FARKI | DIRECT - RECURSIVE ===');print(hf.to_string(index=False));print('OUT:',out,'| COMPLETE | CPU | no training/test')
def selftest():
    rows=[];mask=pd.DataFrame([(i,'2025-07-07') for i in [1,2]],columns=['kurum_id','tau_utc'])
    for i,t in mask.itertuples(index=False):
        for m in MODELS:
            for h in range(1,8): rows.append((i,t,h,m,10.+h,10.+h+(0 if h==1 else MODELS.index(m)),2.))
    d=pd.DataFrame(rows,columns=['kurum_id','tau_utc','gun_ufku','model','gercek','tahmin','payda']);w=d.groupby(['kurum_id','tau_utc','model'],as_index=False)[['gercek','tahmin']].sum();w['payda']=np.where(w.kurum_id==1,np.nan,3.)
    old=pd.DataFrame([dict(hedef=h,kurum_id=i,model=m,**metrics(g)) for h,f in [('GUN',d),('HAFTA',w)] for (i,m),g in f.groupby(['kurum_id','model'])]);tr=pd.DataFrame([(i,'Ridge',512,2) for i in [1,2]],columns=['kurum_id','model','draws','unique_draws']);pool=pd.DataFrame([(i,t) for i in [1,2] for t in [7,8]],columns=['kurum_id','tau_train_day'])
    assert len(audit(d,w,mask,old,tr,pool,2,2)[0])==20
    try:audit(d.iloc[:-1],w,mask,old,tr,pool,2,2)
    except RuntimeError:pass
    else:raise AssertionError('missing record accepted')
    print('SELFTEST OK: paired keys, weekly sums, horizon1, NaN MASE, metric recomputation, missing record rejection')
if __name__=='__main__':
    if os.getenv('CESNET475B_SELF_TEST')=='1':selftest()
    else:main()
