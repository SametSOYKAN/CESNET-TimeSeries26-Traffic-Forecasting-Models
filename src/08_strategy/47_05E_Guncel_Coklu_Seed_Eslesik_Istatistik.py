'''47.5E: validation-only comparisons, averaging errors across five fixed seed blocks (not an ensemble).'''
from pathlib import Path
from datetime import datetime, timezone
from itertools import combinations
import hashlib,json,os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
ROOT=Path('/content/drive/MyDrive/Colab Notebooks/03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi')
V=ROOT/'47_04V_ALTI_MODEL_ESLESIK_20261125T212354_730197Z'
D=ROOT/'47_05D_GLOBAL_COKLU_SEED_20261125T224442_105721Z'
A=ROOT/'47_05A_YEREL_STRATEJI_KONTROL_20261125T222137_337706Z'
SEEDS=[47404,47414,47424,47434,47444]; SCALES=['10_minutes','1_hour','1_day']; TARGETS=['GUN','HAFTA']; LOCAL=['Ridge','HGB','SARIMA']
GLOBAL=[(s,k+'_MIMO7') for s in SCALES for k in ['LSTM','GRU']]+[('1_day',k+'_Recursive1') for k in ['LSTM','GRU']]
CTRL=[k+'_'+st for k in ['Ridge','HGB'] for st in ['Direct7','Recursive1']]
HASH='50b5da74533f8da707d920892719273eb3b9e9c81bf289d5162c9665aaa5201f'
def check(c,m):
    if not bool(c):raise RuntimeError(m)
def read(p):return pd.read_csv(p,sep='\t',encoding='utf-8-sig')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(x,y):return np.allclose(x,y,rtol=1e-9,atol=1e-5,equal_nan=True)
def holm(p):
    p=np.asarray(p,float);o=np.argsort(p);r=np.empty_like(p);r[o]=np.minimum(1,np.maximum.accumulate(p[o]*(len(p)-np.arange(len(p)))));return r

def matrices(v,d,a):
    ids=sorted(v.kurum_id.unique());check(len(ids)==255,'255 IDs required')
    for x,cols,n in [(v,['hedef','olcek','model','kurum_id'],9180),(d,['hedef','olcek','model','base_seed','kurum_id'],20910),(a,['hedef','model','kurum_id'],2550)]:
        check(len(x)==n and not x.duplicated(cols).any(),'score count / duplicate');check(np.isfinite(x.MAE).all() and (x.MAE>=0).all(),'invalid MAE');check(x.groupby(cols[:-1]).kurum_id.apply(lambda q:set(q)==set(ids)).all(),'institution keys')
    out={};seedmat={}
    for h in TARGETS:
        vv=v[v.hedef==h].pivot(index='kurum_id',columns=['olcek','model'],values='MAE').reindex(ids)
        dd=d[d.hedef==h].pivot(index='kurum_id',columns=['olcek','model','base_seed'],values='MAE').reindex(ids)
        aa=a[a.hedef==h].pivot(index='kurum_id',columns='model',values='MAE').reindex(ids)
        check(set(vv.columns)=={(s,m) for s in SCALES for m in LOCAL+['LSTM','GRU','Naive_7']},'V config mismatch')
        check(set(dd.columns)=={(s,m,b) for s,m in GLOBAL for b in SEEDS}|{('ortak','Naive_7',0)},'D config mismatch')
        check(set(aa.columns)==set(CTRL+['Naive_7']),'A config mismatch')
        base=vv['1_day','Naive_7'];check(all(close(base,vv[s,'Naive_7']) for s in SCALES) and close(base,dd['ortak','Naive_7',0]) and close(base,aa.Naive_7),'Naive mismatch')
        g={f'{m}@{s}':np.column_stack([dd[s,m,b] for b in SEEDS]) for s,m in GLOBAL}
        old={f'{m}@{s}':vv[s,m].to_numpy() for s in SCALES for m in LOCAL}
        secondary={f'{m}@1_day_47A':aa[m].to_numpy() for m in CTRL}
        for name,local,gg in [('ANA',old,g),('GUNLUK_KONTROL',secondary,{k:w for k,w in g.items() if k.endswith('@1_day')})]:
            x=pd.DataFrame({'Naive_7@ortak':base.to_numpy(),**local,**{k:w.mean(axis=1) for k,w in gg.items()}},index=ids)
            out[name,h]=x;seedmat[name,h]={k:gg[k] if k in gg else np.repeat(x[k].to_numpy()[:,None],5,axis=1) for k in x}
    return out,seedmat

def compare(mats,seedmat,B=10000):
    rng=np.random.default_rng(47);draws=rng.integers(0,255,size=(B,255));pairs=[];ranks=[]
    for (panel,h),x in mats.items():
        ranks.extend(dict(panel=panel,hedef=h,yapilandirma=k,makro_MAE=x[k].mean(),medyan_MAE=x[k].median(),ortalama_sira=r) for k,r in x.rank(axis=1,method='average').mean().items())
        for ref,cmp in combinations(x.columns,2):
            delta=(x[cmp]-x[ref]).to_numpy();lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975]);perseed=(seedmat[panel,h][cmp]-seedmat[panel,h][ref]).mean(axis=0)
            p=1. if np.all(delta==0) else float(wilcoxon(delta,alternative='two-sided',zero_method='wilcox',method='auto').pvalue)
            pairs.append(dict(panel=panel,hedef=h,ref=ref,cmp=cmp,n_kurum=255,ort_fark=delta.mean(),medyan_fark=np.median(delta),CI95_alt=lo,CI95_ust=hi,cmp_iyi=int((delta<0).sum()),ref_iyi=int((delta>0).sum()),esit=int((delta==0).sum()),p_wilcoxon=p,seed_fark_min=perseed.min(),seed_fark_max=perseed.max(),cmp_iyi_seed=int((perseed<0).sum()),ref_iyi_seed=int((perseed>0).sum()),seed_esit=int((perseed==0).sum())))
    z=pd.DataFrame(pairs);check(len(z)==378,'pair count');z['p_holm_panel']=z.groupby('panel').p_wilcoxon.transform(holm);z['p_holm_tumu']=holm(z.p_wilcoxon);return z,pd.DataFrame(ranks)

def verify_predictions(vdir,ddir,adir,v,d,a):
    # Validation-only artifacts. Recompute MAE and align actuals and baseline on exact keys.
    for h,vsuf,dsuf,asuf,n in [('GUN','Gunluk','Gun','Gunluk',10388),('HAFTA','Haftalik','Hafta','Haftalik',1484)]:
        keys=['kurum_id','tau_utc']+(['gun_ufku'] if h=='GUN' else [])
        def ix(t):
            t=t.copy().rename(columns={'gun_ileri':'gun_ufku'});t['tau_utc']=pd.to_datetime(t.tau_utc,utc=True);check(len(t)==n and not t.duplicated(keys).any(),'prediction keys');return t.set_index(keys).sort_index()
        vt=read(vdir/f'47_04V_Eslesik_{vsuf}_Tahminler.tsv');ref=ix(vt[vt.olcek=='1_day']);check(np.isfinite(ref.gercek).all(),'actual invalid')
        def verify(t,pred,sc):
            check(t.index.equals(ref.index) and close(t.gercek,ref.gercek),'actual/key mismatch');check(np.isfinite(t[pred]).all() and (t[pred]>=0).all(),'invalid prediction');m=(t[pred]-t.gercek).abs().groupby(level='kurum_id').mean();s=sc.set_index('kurum_id').MAE.sort_index();check(m.index.equals(s.index) and close(m,s),'MAE recomputation mismatch')
        for s in SCALES:
            t=ix(vt[vt.olcek==s]);check(close(t.Naive_7,ref.Naive_7),'baseline mismatch V')
            for m in LOCAL+['Naive_7']:verify(t,m,v[(v.hedef==h)&(v.olcek==s)&(v.model==m)])
        for s,m,b in [('ortak','Naive_7',0)]+[(s,m,b) for s,m in GLOBAL for b in SEEDS]:
            t=ix(read(ddir/f'47_05D_{s}_{m}_{b}_{dsuf}.tsv'));verify(t,'tahmin',d[(d.hedef==h)&(d.olcek==s)&(d.model==m)&(d.base_seed==b)])
            if m=='Naive_7':check(close(t.tahmin,ref.Naive_7),'baseline mismatch D')
        at=read(adir/f'47_05A_{asuf}.tsv')
        for m in CTRL+['Naive_7']:
            t=ix(at[at.model==m]);verify(t,'tahmin',a[(a.hedef==h)&(a.model==m)])
            if m=='Naive_7':check(close(t.tahmin,ref.Naive_7),'baseline mismatch A')
        print(h,'prediction keys / actuals / MAE verified',flush=True)

def main():
    vp=V/'47_04V_Kurum_Bazli_Metrikler.tsv';dp=D/'47_05D_Kurum_Bazli_Metrikler.tsv';ap=A/'47_05A_Kurum_Metrikleri.tsv'
    proto=json.loads((D/'47_05D_Protokol.json').read_text());check(proto['status']=='COMPLETE' and proto['fits']==40 and proto['base_seeds']==SEEDS and proto['schedule_sha256']==HASH and proto['test_targets_numerically_parsed'] is False,'D protocol mismatch')
    v,d,a=map(read,[vp,dp,ap]);mats,sm=matrices(v,d,a);verify_predictions(V,D,A,v,d,a);z,r=compare(mats,sm)
    out=ROOT/('47_05E_GUNCEL_ESLESIK_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir()
    def save(t,n):t.to_csv(out/f'47_05E_{n}.tsv',sep='\t',index=False,encoding='utf-8-sig')
    save(z,'378_Cift');save(r,'Kurum_Siralari');save(pd.concat([x.rename_axis('kurum_id').reset_index().assign(panel=p,hedef=h).melt(id_vars=['kurum_id','panel','hedef'],var_name='yapilandirma',value_name='MAE') for (p,h),x in mats.items()]),'Kurum_Skorlari')
    (out/'47_05E_Protokol.json').write_text(json.dumps(dict(status='COMPLETE',sources={str(p):sha(p) for p in [vp,dp,ap]},schedule_sha256=HASH,n_kurum=255,bootstrap=10000,bootstrap_seed=47,primary_pairs=306,secondary_pairs=72,estimand='mean of five per-institution MAEs, not ensemble',limitations=['fixed five seeds and validation weeks','institution independence assumed','pointwise CI','Wilcoxon rank test, not mean test','local original vs global training protocols differ','exploratory validation; no historical test']),indent=2),encoding='utf8')
    print('=== RANKS / MACRO ===');print(r.sort_values(['panel','hedef','makro_MAE']).to_string(index=False));print('=== BASELINE AND DAILY STRATEGY PAIRS ===');q=z[(z.ref=='Naive_7@ortak')|((z.ref.str.contains('MIMO7@1_day'))&(z.cmp.str.contains('Recursive1@1_day'))&(z.ref.str[:3]==z.cmp.str[:3]))];print(q[['panel','hedef','ref','cmp','ort_fark','medyan_fark','CI95_alt','CI95_ust','cmp_iyi','ref_iyi','p_holm_tumu','cmp_iyi_seed']].to_string(index=False));print('OUT:',out,'| COMPLETE | CPU | no training/test')

def selftest():
    rng=np.random.default_rng(2);v=[];d=[];a=[]
    for h in TARGETS:
        for i in range(255):
            b=100+rng.random();v.extend(dict(hedef=h,kurum_id=i,olcek=s,model=m,MAE=b if m=='Naive_7' else b+rng.random()) for s in SCALES for m in LOCAL+['Naive_7','LSTM','GRU']);d.append(dict(hedef=h,kurum_id=i,olcek='ortak',model='Naive_7',base_seed=0,MAE=b));d.extend(dict(hedef=h,kurum_id=i,olcek=s,model=m,base_seed=j,MAE=b-1+rng.random()) for s,m in GLOBAL for j in SEEDS);a.extend(dict(hedef=h,kurum_id=i,model=m,MAE=b if m=='Naive_7' else b+rng.random()) for m in CTRL+['Naive_7'])
    v,d,a=map(pd.DataFrame,[v,d,a]);m,s=matrices(v,d,a);z,r=compare(m,s,100);assert len(z)==378 and len(r)==54 and np.allclose(holm([.01,.04,.03]),[.03,.06,.06]);assert (z[z.ref.eq('Naive_7@ortak')&z.cmp.str.contains('MIMO7')].ort_fark<0).all()
    try:matrices(v,d.iloc[:-1],a)
    except RuntimeError:pass
    else:raise AssertionError('missing row accepted')
    print('SELFTEST OK: 378 pairs, 54 ranks, missing row rejection')
if __name__=='__main__':
    if os.getenv('CESNET47E_SELF_TEST')=='1':selftest()
    else:main()
