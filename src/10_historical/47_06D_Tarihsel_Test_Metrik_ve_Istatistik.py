# -*- coding: utf-8 -*-
"""47.6D: frozen historical test scoring only; no fit, inference, model selection or raw archive read."""
import os, sys, json, hashlib, platform
from pathlib import Path
from datetime import datetime, timezone
from itertools import combinations
import numpy as np
import pandas as pd
import scipy
from scipy.stats import wilcoxon
ROOT=Path('/content/drive/MyDrive/Colab Notebooks/03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi')
F=ROOT/'47_05K_NIHAI_TARIHSEL_TEST_PROTOKOLU'; A=ROOT/'47_06A_TARIHSEL_TEST_ORTAK_MASKE_20261129T175257_954242Z'; L=ROOT/'47_06B_V1_1_YEREL_TARIHSEL_TEST_ENV_RESUME'; G=ROOT/'47_06C_GLOBAL_TARIHSEL_TEST_RESUME'
FSHA='59fc83d2bdd5a1266c484fddefa85075125db44b8931078514aa8f842e2888d2'; ASHA='cbfae9831dbc9f2aa6e3a9966027cb9ed7558eacc0c25522a2ecb56211b65f39'; LSHA='9d8cd38e0305effd87f277c82967c635ebe38befc49c63ac4b5a659125f92ff2'; GSHA='ac875fabf5d80294e839214d67956b87b58dae9bf3e7ca4588877f893a2c2219'; MSHA='047f1620f4858bb63e990ab36dfd2b1179178e60d40f500c6f32ccb2284249ce'; YSHA='50b5da74533f8da707d920892719273eb3b9e9c81bf289d5162c9665aaa5201f'
SEEDS=[47404,47414,47424,47434,47444]; SCALES=['10_minutes','1_hour','1_day']; BASE='Naive_7@ortak'; WKEY=['kurum_id','tau_utc']; DKEY=WKEY+['gun_ufku']; MET=['MAE','RMSE','SMAPE_yuzde','WAPE_yuzde','MASE','R2']
GLOBAL=[f'{k}_MIMO7@{s}' for s in SCALES for k in ('LSTM','GRU')]+[f'{k}_Recursive1@1_day' for k in ('LSTM','GRU')]
MAIN=[BASE]+[f'{k}@{s}' for s in SCALES for k in ('Ridge','HGB','SARIMA')]+GLOBAL
CONTROL=[BASE]+[f'{k}_{st}@1_day_47A' for k in ('Ridge','HGB') for st in ('Direct7','Recursive1')]+[k for k in GLOBAL if k.endswith('@1_day')]
LOCAL=[k for k in dict.fromkeys(MAIN+CONTROL) if k not in GLOBAL]; GC=[f'{k}__seed_{b}' for k in GLOBAL for b in SEEDS]
COLS=LOCAL+GC
DECISION='SCORE_FROZEN_HISTORICAL_FORECASTS'
def check(x,msg):
    if not bool(x):raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def read(p):return pd.read_csv(p,sep='\t',encoding='utf-8-sig',float_precision='round_trip')
def verified(p,h):
    check(sha(p)==h,'hash mismatch: '+str(p));return js(p)
def close(x,y):return np.allclose(x,y,rtol=1e-12,atol=1e-6,equal_nan=True)
def metric(y,p,denom):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    check(y.shape==p.shape and len(y)>0 and np.isfinite(y).all() and np.isfinite(p).all(),
          'Metrikte NaN/Inf veya bos dizi')
    ae=np.abs(y-p);se=(y-p)**2;div=np.abs(y)+np.abs(p)
    den=np.asarray(denom,dtype=float)
    m={'SMAPE_yuzde':float(np.divide(200*ae,div,out=np.zeros_like(ae),where=div>0).mean()),
       'MAE':float(ae.mean()),'RMSE':float(np.sqrt(se.mean())),
       'WAPE_yuzde':float(ae.sum()/np.abs(y).sum()*100) if np.abs(y).sum()>0 else np.nan,
       'MASE':float(ae.mean()/float(den)) if den.size==1 and np.isfinite(float(den)) and float(den)>0 else np.nan}
    ss=float(np.square(y-y.mean()).sum());m['R2']=float(1-se.sum()/ss) if len(y)>1 and ss>0 else np.nan
    return m

def holm(p):
    p=np.asarray(p,float);o=np.argsort(p);r=np.empty_like(p);r[o]=np.minimum(1,np.maximum.accumulate(p[o]*(len(p)-np.arange(len(p)))));return r

def compare(mats,seedmat,B=10000):
    n=len(next(iter(mats.values())));rng=np.random.default_rng(47);draws=rng.integers(0,n,size=(B,n));pairs=[];ranks=[]
    for (panel,h),x in mats.items():
        ranks.extend(dict(panel=panel,hedef=h,yapilandirma=k,makro_MAE=x[k].mean(),medyan_MAE=x[k].median(),ortalama_sira=r) for k,r in x.rank(axis=1,method='average').mean().items())
        for ref,cmp in combinations(x.columns,2):
            delta=(x[cmp]-x[ref]).to_numpy();lo,hi=np.quantile(delta[draws].mean(axis=1),[.025,.975]);perseed=(seedmat[panel,h][cmp]-seedmat[panel,h][ref]).mean(axis=0)
            p=1. if np.all(delta==0) else float(wilcoxon(delta,alternative='two-sided',zero_method='wilcox',method='auto').pvalue)
            pairs.append(dict(panel=panel,hedef=h,ref=ref,cmp=cmp,n_kurum=n,ort_fark=delta.mean(),medyan_fark=np.median(delta),CI95_alt=lo,CI95_ust=hi,cmp_iyi=int((delta<0).sum()),ref_iyi=int((delta>0).sum()),esit=int((delta==0).sum()),p_wilcoxon=p,seed_fark_min=perseed.min(),seed_fark_max=perseed.max(),cmp_iyi_seed=int((perseed<0).sum()),ref_iyi_seed=int((perseed>0).sum()),seed_esit=int((perseed==0).sum())))
    z=pd.DataFrame(pairs);check(len(z)==378,'pair count');z['p_holm_panel']=z.groupby('panel').p_wilcoxon.transform(holm);z['p_holm_tumu']=holm(z.p_wilcoxon);return z,pd.DataFrame(ranks)

def align(t,keys):
    ks=list(keys.columns);t=t.copy();t['tau_utc']=pd.to_datetime(t.tau_utc,utc=True)
    check(len(t)==len(keys) and not t.duplicated(ks).any(),'missing/duplicate keys')
    q=keys.merge(t,on=ks,how='left',validate='one_to_one',indicator=True,sort=False)
    check(q._merge.eq('both').all(),'unmatched keys');return q.drop(columns='_merge')
def assemble(mask,ld,lw,gd,gw):
    mask=mask.copy();mask['tau_utc']=pd.to_datetime(mask.tau_utc,utc=True)
    w=mask[WKEY].sort_values(WKEY).reset_index(drop=True);check(not w.duplicated().any(),'duplicate mask')
    d=w.loc[w.index.repeat(7)].reset_index(drop=True);d['gun_ufku']=np.tile(np.arange(1,8),len(w));out={}
    for h,k,l,g in [('GUN',d,ld,gd),('HAFTA',w,lw,gw)]:
        check(set(l)==set(k.columns)|{'gercek','payda'}|set(LOCAL),'local schema')
        check(set(g)==set(k.columns)|{'gercek','payda',BASE}|set(GC),'global schema')
        l=align(l,k);g=align(g,k)
        for c in ['gercek','payda',BASE]:check(np.array_equal(l[c],g[c],equal_nan=True),'local/global mismatch '+c)
        a=pd.concat([l,g[GC]],axis=1);check(np.isfinite(a[['gercek']+COLS]).all().all() and a[['gercek']+COLS].ge(0).all().all(),'invalid prediction/actual')
        check(np.isfinite(a.payda).all() and a.payda.gt(0).all(),'unexpected undefined test MASE denominator')
        check(a.groupby('kurum_id').payda.nunique().eq(1).all(),'nonconstant train denominator');out[h]=a
    check(close(out['GUN'].groupby(WKEY)[['gercek']+COLS].sum().sort_index(),out['HAFTA'].set_index(WKEY)[['gercek']+COLS].sort_index()),'weekly sum mismatch')
    return out

def score(tables):
    rows=[]
    for h,t in tables.items():
        for i,g in t.groupby('kurum_id',sort=True):
            for c in COLS:
                k,sep,b=c.partition('__seed_');m=metric(g.gercek,g[c],float(g.payda.iloc[0]));rows.append(dict(hedef=h,kurum_id=int(i),yapilandirma=k,base_seed=int(b) if sep else 0,n_obs=len(g),**m))
    return pd.DataFrame(rows)
def summaries(raw):
    # Undefined metric values depend on actuals/denominator, not seed. Reject partial seed missingness.
    gr=raw.groupby(['hedef','kurum_id','yapilandirma'],sort=False)
    sizes=gr.size();check(all(n==(5 if k in GLOBAL else 1) for (_,_,k),n in sizes.items()),'seed count')
    for c in MET:
        n=gr[c].count();check(((n==0)|(n==sizes)).all(),'partial seed undefined '+c)
    inst=gr[MET].mean().reset_index();agg=inst.groupby(['hedef','yapilandirma'],sort=False)[MET].agg(['mean','count']);agg.columns=[f'{"makro" if a=="mean" else "n_tanimli"}_{m}' for m,a in agg.columns];agg=agg.reset_index();agg['medyan_MAE']=inst.groupby(['hedef','yapilandirma'],sort=False).MAE.median().to_numpy()
    seed=raw.groupby(['hedef','yapilandirma','base_seed'])[MET].mean().reset_index()
    disp=seed[seed.base_seed!=0].groupby(['hedef','yapilandirma'])[MET].agg(['mean','std','min','max']);disp.columns=[f'{m}_{a}' for m,a in disp.columns];disp=disp.reset_index()
    mats={};sm={}
    for h in ['GUN','HAFTA']:
        x=inst[inst.hedef==h].pivot(index='kurum_id',columns='yapilandirma',values='MAE').sort_index();check(set(x)==set(LOCAL+GLOBAL) and np.isfinite(x).all().all(),'MAE coverage')
        z=raw[raw.hedef==h].pivot(index='kurum_id',columns=['yapilandirma','base_seed'],values='MAE').reindex(x.index)
        for panel,cols in [('ANA',MAIN),('GUNLUK_KONTROL',CONTROL)]:
            mats[panel,h]=x[cols];sm[panel,h]={k:np.column_stack([z[k,b] for b in SEEDS]) if k in GLOBAL else np.repeat(z[k,0].to_numpy()[:,None],5,axis=1) for k in cols}
    return inst,agg,seed,disp,mats,sm

def main():
    check(os.getenv('CESNET476D_DECISION')==DECISION,'explicit scoring decision required')
    fp=F/'47_05K_Nihai_Protokol.json';ap=A/'47_06A_Protokol.json';lp=L/'47_06B_Protokol.json';gp=G/'47_06C_Protokol.json';f,a,l,g=[verified(p,h) for p,h in [(fp,FSHA),(ap,ASHA),(lp,LSHA),(gp,GSHA)]]
    check(f['status']=='FROZEN_PROTOCOL_NO_TEST_RUN' and a['status']=='MASK_COMPLETE' and l['status']=='LOCAL_FORECASTS_COMPLETE_NO_SCORING' and g['status']=='GLOBAL_FORECASTS_COMPLETE_NO_SCORING','status chain')
    check(all(p['frozen_protocol_sha256']==FSHA for p in (a,l,g)) and l['mask_protocol_sha256']==g['mask_protocol_sha256']==ASHA and g['local_protocol_sha256']==LSHA and l['mask_sha256']==g['mask_sha256']==MSHA and g['schedule_sha256']==f['schedule_sha256']==YSHA,'provenance chain')
    check(not l['training'] and not g['training'] and not l['scoring'] and not g['scoring'] and not g['seed_aggregation'],'policy')
    check(set(f['policy']['main_panel'])==set(MAIN) and set(f['policy']['daily_control_panel'])==set(CONTROL) and f['policy']['seed_blocks']==SEEDS,'frozen panels')
    check((l['eligible_institutions'],l['eligible_weeks'],l['eligible_days'],l['daily_predictions'],l['weekly_predictions'])==(256,5248,36736,514304,73472),'local counts')
    check((g['eligible_institutions'],g['eligible_weeks'],g['eligible_days'],g['n_checkpoints'],g['daily_predictions'],g['weekly_predictions'])==(256,5248,36736,40,1469440,209920),'global counts')
    for folder,proto in [(A,a),(L,l),(G,g)]:
        for n,h in proto['files'].items():check(sha(folder/n)==h,'result hash '+n)
    check(len(g['receipts'])==40,'receipt count');labels=set()
    for n,h in g['receipts'].items():
        r=verified(G/'checkpoints'/n,h);labels.add(r['column']);check(r['manifest_sha256']==g['manifest_sha256'] and r['n_daily']==36736 and r['n_weekly']==5248,'receipt provenance')
        for suffix,k in [('_Gun.tsv','daily_sha256'),('_Hafta.tsv','weekly_sha256')]:check(sha(G/'checkpoints'/(Path(n).stem+suffix))==r[k],'checkpoint prediction hash')
    check(labels==set(GC),'checkpoint labels');check({r['column'] for r in g['configuration_map']}==set(GC),'global mapping')
    mp=A/'47_06A_Ortak_Uygun_Kurum_Haftalar.tsv';check(sha(mp)==MSHA,'mask hash');mask=read(mp)
    check(len(mask)==5248 and mask.kurum_id.nunique()==256 and mask.ortak_maske.eq(True).all() and len(set(mask.kurum_id)&set(f['policy']['validation_ids']))==252,'mask coverage')
    t=assemble(mask,read(L/'47_06B_Yerel_Gunluk.tsv'),read(L/'47_06B_Yerel_Haftalik.tsv'),read(G/'47_06C_Global_Gunluk.tsv'),read(G/'47_06C_Global_Haftalik.tsv'));print('All protocol, forecast hashes, keys, actuals, denominators and sums verified',flush=True)
    raw=score(t);check(len(raw)==54*256*2,'raw scores');inst,agg,seed,disp,mats,sm=summaries(raw);check(len(inst)==22*256*2,'aggregated scores');print('Metrics computed | 256 institutions | 54 raw / 22 unique configurations',flush=True)
    pairs,ranks=compare(mats,sm);check(len(pairs)==378 and len(ranks)==54,'comparison counts')
    out=ROOT/('47_06D_TARIHSEL_TEST_METRIK_ISTATISTIK_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir();files={}
    for n,df in [('Kurum_Seed_Metrikleri',raw),('Kurum_Metrikleri',inst),('Makro_Metrikler',agg),('Seed_Makro',seed),('Seed_Dagilimi',disp),('378_Cift',pairs),('Kurum_Siralari',ranks)]:
        p=out/f'47_06D_{n}.tsv';df.to_csv(p,sep='\t',index=False,encoding='utf-8-sig',float_format='%.17g');files[p.name]=sha(p)
    proto=dict(status='HISTORICAL_TEST_SCORING_COMPLETE',frozen_protocol_sha256=FSHA,mask_protocol_sha256=ASHA,mask_sha256=MSHA,local_protocol_sha256=LSHA,global_protocol_sha256=GSHA,schedule_sha256=YSHA,code_sha256=sha(__file__),files=files,n_kurum=256,n_common_validation=252,n_week=5248,n_day=36736,primary_pairs=306,secondary_pairs=72,bootstrap=10000,bootstrap_seed=47,seed_blocks=SEEDS,seed_aggregation='mean of per-institution metrics, not prediction ensemble',training=False,new_forecasts=False,tuning=False,historical_test_blind=False,environment=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__),limitations=['fixed seeds and weeks, institution independence assumed','pointwise CI not simultaneous','Wilcoxon is rank-based, not mean test','overlapping panels and contrasts','eligible institutions and weeks only','previously examined historical period'])
    pp=out/'47_06D_Protokol.json';pp.write_text(json.dumps(proto,ensure_ascii=False,indent=2),encoding='utf8')
    print('=== MACRO METRICS ===');print(agg.sort_values(['hedef','makro_MAE']).to_string(index=False));print('=== PANEL RANKS ===');print(ranks.sort_values(['panel','hedef','makro_MAE']).to_string(index=False));print('=== BASELINE AND STRATEGY PAIRS ===');q=pairs[(pairs.ref==BASE)|((pairs.ref.str.contains('MIMO7@1_day'))&(pairs.cmp.str.contains('Recursive1@1_day'))&(pairs.ref.str[:3]==pairs.cmp.str[:3]))|((pairs.ref.str.contains('Direct7'))&(pairs.cmp.str.contains('Recursive1'))&(pairs.ref.str.split('_').str[0]==pairs.cmp.str.split('_').str[0]))];print(q[['panel','hedef','ref','cmp','ort_fark','CI95_alt','CI95_ust','cmp_iyi','ref_iyi','p_holm_tumu','cmp_iyi_seed']].to_string(index=False));print('=== SEED DISPERSION (MAE) ===');print(disp[['hedef','yapilandirma','MAE_mean','MAE_std','MAE_min','MAE_max']].to_string(index=False));print('Protocol SHA256:',sha(pp));print('OUT:',out,'| HISTORICAL_TEST_SCORING_COMPLETE | no training/tuning')

def selftest():
    rng=np.random.default_rng(1);mask=pd.DataFrame([(i,pd.Timestamp('2025-11-03',tz='UTC')+pd.Timedelta(days=7*t)) for i in range(1,5) for t in range(2)],columns=WKEY);d=mask.loc[mask.index.repeat(7)].reset_index(drop=True);d['gun_ufku']=np.tile(np.arange(1,8),len(mask));d['gercek']=np.arange(len(d),dtype=float);d['payda']=2.
    for k in COLS:d[k]=d.gercek+rng.random(len(d))
    w=d.groupby(WKEY)[['gercek']+COLS].sum().reset_index();w['payda']=3.;ld=d[DKEY+['gercek','payda']+LOCAL];lw=w[WKEY+['gercek','payda']+LOCAL];gd=d[DKEY+['gercek','payda',BASE]+GC];gw=w[WKEY+['gercek','payda',BASE]+GC];t=assemble(mask,ld,lw,gd.sample(frac=1,random_state=2),gw);raw=score(t);inst,agg,seed,disp,m,sm=summaries(raw);z,r=compare(m,sm,100);assert len(z)==378 and len(r)==54 and len(raw)==432 and len(inst)==176
    assert metric([0,0],[0,0],1)['SMAPE_yuzde']==0 and np.isnan(metric([0,0],[0,0],1)['R2']) and np.isnan(metric([0,0],[0,0],1)['WAPE_yuzde']);assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06]);assert np.allclose(inst[inst.yapilandirma==GLOBAL[0]].MAE,raw[raw.yapilandirma==GLOBAL[0]].groupby(['hedef','kurum_id'],sort=False).MAE.mean())
    for args in [(mask,ld.iloc[:-1],lw,gd,gw),(mask,ld,lw,gd.assign(gercek=0),gw),(mask,ld,lw,gd,gw.assign(**{GC[0]:0})),(mask,ld.assign(payda=0),lw,gd,gw)]:
        try:assemble(*args)
        except RuntimeError:pass
        else:raise AssertionError('invalid data accepted')
    print('SELFTEST PASS: aligned keys, metrics, seed averaging, undefined values, weekly sums, 378 contrasts, Holm, invalid input rejection')
if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    else:main()
