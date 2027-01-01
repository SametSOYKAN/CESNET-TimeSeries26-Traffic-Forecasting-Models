# -*- coding: utf-8 -*-
"""47.4Y: train-only common Direct-7 window and batch schedule audit. CPU; no training.
Use the 47.3B train-only reader. No validation or test n_flows numeric conversion.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, runpy, tarfile, re
import numpy as np
import pandas as pd
ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
REPORT=ROOT/'03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'
ARCHIVE=ROOT/'CESNET-TimeSeries26/institutions.tar.gz'
CODE=Path(__file__).resolve().parent
A=REPORT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z'
U=REPORT/'47_04U_GLOBAL_10M_DIRECT7_ESIT_K_20261125T211828_486273Z'
X=REPORT/'47_04X_GLOBAL_ORTAK269_20261125T215311_695297Z'
B=REPORT/'47_03B_YEREL_GLOBAL_MIMARI_20261114T102508_018147Z'
FIRST=pd.Timestamp('2023-10-09T00:00:00Z'); END=pd.Timestamp('2025-07-01T00:00:00Z')
N=631; H=7; K=64; EPOCHS=8; BATCH=64; SEED=47404
PER={'10_minutes':144,'1_hour':24,'1_day':1}
CAND=np.arange(H,N-H+1,dtype=np.int64)

def check(c,m):
    if not bool(c): raise RuntimeError(m)

def read(p): return pd.read_csv(p,sep='\t',encoding='utf-8-sig')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(df,p): df.to_csv(p,sep='\t',index=False,encoding='utf-8-sig')

def valid_taus(raw):
    check(set(raw)==set(PER),'missing scale')
    bad={}
    for s,p in PER.items():
        a=np.asarray(raw[s]);check(a.shape==(N*p,),f'wrong train length {s}')
        bad[s]=np.r_[0,np.cumsum(~np.isfinite(a),dtype=np.int64)]
    future=bad['1_day'][CAND+H]-bad['1_day'][CAND]==0
    windows={s:CAND[((bad[s][CAND*p]-bad[s][(CAND-H)*p])==0)&future] for s,p in PER.items()}
    common=np.intersect1d(np.intersect1d(windows['10_minutes'],windows['1_hour']),windows['1_day'])
    return windows,common

def schedule(common,k=K,epochs=EPOCHS,seed=SEED,batch=BATCH):
    check(len(common)>0 and all(len(v)>0 for v in common.values()),'empty common pool')
    rows=[]
    for e in range(1,epochs+1):
        rng=np.random.default_rng(seed+e*1009)
        items=[]
        for i in sorted(common):
            v=np.asarray(common[i]);check(np.array_equal(v,np.unique(v)) and np.isin(v,CAND).all(),'bad common pool')
            items.extend((i,int(t)) for t in v[rng.integers(0,len(v),size=k)])
        rng.shuffle(items)
        for pos,(i,t) in enumerate(items):
            rows.append((e,pos+1,pos//batch+1,i,t))
    df=pd.DataFrame(rows,columns=['epoch','position','batch_id','kurum_id','tau_train_day'])
    df['tau_utc']=FIRST+pd.to_timedelta(df.tau_train_day,unit='D')
    check(len(df)==len(common)*k*epochs,'schedule size')
    check(df.groupby(['epoch','kurum_id']).size().eq(k).all(),'unbalanced schedule')
    check(((df.tau_utc-pd.Timedelta(days=H)>=FIRST)&(df.tau_utc+pd.Timedelta(days=H)<=END)).all(),'train leakage')
    for i,g in df.groupby('kurum_id'):check(np.isin(g.tau_train_day,common[i]).all(),'invalid schedule')
    return df

def main():
    helper=CODE/'47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py'
    check(helper.is_file(),'47.3B helper missing: extract ZIP')
    os.environ['CESNET47_ARCHIVE']=str(ARCHIVE)
    lib=runpy.run_path(str(helper),run_name='__47Y_HELPER__')
    a=read(A/'47_04A_Ilk_Yil_Kurum_Kohortu.tsv'); flag=a.uc_olcek_ilk_yil_enaz_90_yuzde_kapsam.astype(str).str.lower().isin(['true','1','1.0'])
    cohort=set(a.loc[flag,'kurum_id'].astype(int));check(len(cohort)==270,'cohort changed')
    audit=read(U/'47_04U_Train_Uygunluk_Denetimi.tsv');check(len(audit)==270 and audit.kurum_id.nunique()==270 and set(audit.kurum_id)==cohort,'U audit mismatch')
    count=audit.set_index('kurum_id').direct7_windows.astype(int);check(count.sum()==134972 and count.ge(0).all(),'U count changed')
    ids=set(count[count>0].index);check(len(ids)==269 and cohort-ids=={281},'U eligible changed')
    xp=json.loads((X/'47_04X_Protokol.json').read_text(encoding='utf8'));check(xp['status']=='COMPLETE' and set(xp['train_ids'])==ids and xp['draws']==137728 and xp['seed']==SEED and xp['test_targets_numerically_parsed'] is False,'X protocol changed')
    mask=read(A/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv');check(len(mask)==1484 and mask.kurum_id.nunique()==255 and set(mask.kurum_id).issubset(ids) and not mask.duplicated(['kurum_id','tau_utc']).any(),'mask changed')
    scalers=read(B/'47_03B_Kurum_Olcek_Egitim_Scaler.tsv').set_index(['kurum_id','olcek']);check(scalers.index.is_unique and set(scalers.index)=={(i,s) for i in cohort for s in PER},'scaler keys')
    axes={s:a.as_unit('ns') for s,a in lib['read_axes']().items()}
    # Only compact daily history masks retained; no full archive arrays held.
    raw_good={i:{} for i in cohort}; seen=set()
    print('47.4Y | TRAIN ONLY | 270 candidates / 269 common training IDs | CPU | no model training',flush=True)
    with tarfile.open(ARCHIVE,'r|gz') as f:
        for ent in f:
            if not ent.isfile():continue
            m=re.fullmatch(r'institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv',ent.name.replace('\\','/').lstrip('./'))
            if not m:continue
            s,i=m.group(1),int(m.group(2))
            if i not in cohort:continue
            check((i,s) not in seen,f'duplicate file {i}/{s}');seen.add((i,s))
            with f.extractfile(ent) as stream:arr,_=lib['read_train_only'](stream,axes[s],s)
            p=PER[s];check(arr.shape==(N*p,),f'length {i}/{s}')
            fit=lib['fit_log_zscore'](arr); ref=scalers.loc[(i,s)]
            for c in ('log_mean_train','log_std_train'):check(np.isclose(fit[c],float(ref[c]),rtol=1e-8,atol=1e-8),f'scaler differs {i}/{s}/{c}')
            raw_good[i][s]=np.isfinite(arr).reshape(N,p).all(axis=1)
            if len(seen)%90==0:print('Train institution-scale files:',len(seen),'/810',flush=True)
    check(len(seen)==810,'archive file coverage')
    stats=[];avail=[];common={}
    for i in sorted(cohort):
        # A fully observed day at the input scale exactly means all its slots are finite.
        # Prefix sums over these masks preserve the midnight-aligned Direct-7 eligibility rule.
        b={s:np.r_[0,np.cumsum(~g,dtype=np.int64)] for s,g in raw_good[i].items()}
        future=b['1_day'][CAND+H]-b['1_day'][CAND]==0
        w={s:CAND[((b[s][CAND]-b[s][CAND-H])==0)&future] for s in PER}
        c=np.intersect1d(np.intersect1d(w['10_minutes'],w['1_hour']),w['1_day'])
        check(len(w['10_minutes'])==count.loc[i],f'U individual window mismatch {i}')
        check(len(w['1_hour'])>0 and len(w['1_day'])>0,f'D/S eligibility changed {i}')
        if i in ids:common[i]=c
        stats.append(dict(kurum_id=i,**{f'n_{s}':len(w[s]) for s in PER},n_common=len(c),in_269=i in ids))
        for t in c:avail.append((i,int(t),FIRST+pd.Timedelta(days=int(t))))
    df=pd.DataFrame(stats);out=REPORT/('47_04Y_ORTAK_TRAIN_PENCERE_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir(parents=True,exist_ok=False)
    write(df,out/'47_04Y_Kurum_Pencere_Kapsami.tsv');write(pd.DataFrame(avail,columns=['kurum_id','tau_train_day','tau_utc']),out/'47_04Y_Ortak_Pencere_Havuzu.tsv')
    inc=df[df.in_269];zeros=inc.loc[inc.n_common==0,'kurum_id'].tolist()
    print('\n=== ORTAK TRAIN PENCERE KAPSAMI (269) ===');print(inc[['n_10_minutes','n_1_hour','n_1_day','n_common']].agg(['sum','min','median','max']).to_string())
    print('Ortak pencere olmayan kurumlar:',zeros,'| 47A haftalari:',int(mask.kurum_id.isin(zeros).sum()))
    p=dict(status='BLOCKED_EMPTY_COMMON_POOL' if zeros else 'SCHEDULE_COMPLETE',train_ids=sorted(ids),zero_common_ids=zeros,train_start=str(FIRST),train_end_exclusive=str(END),window_days=7,horizon_days=7,epochs=EPOCHS,K=K,batch=BATCH,seed=SEED,validation_n_flows_numerically_parsed=False,test_n_flows_numerically_parsed=False,source_X=str(X),source_U=str(U),source_A=str(A),source_B=str(B),helper_sha256=sha(helper),pool_sha256=sha(out/'47_04Y_Ortak_Pencere_Havuzu.tsv'),common_pool=int(inc.n_common.sum()))
    if not zeros:
        ds=schedule(common);sp=out/'47_04Y_Sabit_Egitim_Sirasi.tsv';write(ds,sp)
        p.update(draws=len(ds),schedule_sha256=sha(sp));print('Schedule rows:',len(ds),'| epochs:',EPOCHS,'| K:',K,'| batches/epoch:',len(ids)*K//BATCH,'| SHA256:',p['schedule_sha256'])
        print('Unique institution-tau pairs drawn:',ds[['kurum_id','tau_train_day']].drop_duplicates().shape[0])
    (out/'47_04Y_Protokol.json').write_text(json.dumps(p,indent=2,ensure_ascii=False),encoding='utf8')
    print('OUT:',out,'| STATUS:',p['status']);print('BITTI: train-only audit; no GPU, no model training.')

def selftest():
    a={s:np.ones(N*p) for s,p in PER.items()};w,c=valid_taus(a);assert len(c)==618 and c[0]==7 and c[-1]==624
    a['10_minutes'][100*144+4]=np.nan;a['1_day'][300]=np.nan;w,c=valid_taus(a);assert not np.isin(np.arange(101,108),c).any();assert not np.isin(np.arange(294,308),c).any()
    common={i:c if i%2 else c[::2] for i in range(269)};ds=schedule(common);assert len(ds)==137728 and ds.equals(schedule(common));assert ds.groupby('epoch').batch_id.max().eq(269).all()
    try:schedule({1:np.array([],dtype=int)})
    except RuntimeError:pass
    else:raise AssertionError('empty accepted')
    # Compare compressed-day logic with original per-slot calculation.
    b={s:np.r_[0,np.cumsum(~np.isfinite(v).reshape(N,PER[s]).all(axis=1),dtype=np.int64)] for s,v in a.items()};future=b['1_day'][CAND+H]-b['1_day'][CAND]==0
    for s in PER:assert np.array_equal(w[s],CAND[((b[s][CAND]-b[s][CAND-H])==0)&future])
    print('47Y SELFTEST OK: 269 IDs, 137728 rows; gap, boundary, repeatability, empty pool')
if __name__=='__main__':
    if os.getenv('CESNET47Y_SELF_TEST')=='1':selftest()
    else:main()
