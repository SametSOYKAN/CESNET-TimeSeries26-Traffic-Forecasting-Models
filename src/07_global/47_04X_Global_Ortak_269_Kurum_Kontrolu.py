# -*- coding: utf-8 -*-
"""47.4X: training-cohort sensitivity, re-run D/S only; reuse U. GPU required.
Original D/S algorithms and scale-specific samplers retained. Not a matched-window experiment.
"""
from pathlib import Path
from datetime import datetime, timezone
import os, sys, json, subprocess, hashlib, runpy
import numpy as np
import pandas as pd
ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
REPORT=ROOT/'03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'
CODE=Path(__file__).resolve().parent
U=REPORT/'47_04U_GLOBAL_10M_DIRECT7_ESIT_K_20261125T211828_486273Z'
V=REPORT/'47_04V_ALTI_MODEL_ESLESIK_20261125T212354_730197Z'
A=REPORT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z'
B=REPORT/'47_03B_YEREL_GLOBAL_MIMARI_20261114T102508_018147Z'
WORKERS={t:CODE/f'47_04X_{t}_Ortak269_Worker.py' for t in ('D','S')}
def check(c,m):
    if not bool(c):raise RuntimeError(m)
def read(p):return pd.read_csv(p,sep='\t',encoding='utf-8-sig')
def training_ids(audit,cohort,mask):
    check(len(audit)==270 and audit.kurum_id.nunique()==270 and set(audit.kurum_id)==set(cohort),'U audit cohort mismatch')
    count=pd.to_numeric(audit.direct7_windows,errors='raise')
    check(np.isfinite(count).all() and (count>=0).all() and (count==np.floor(count)).all() and count.sum()==134972,'U window audit changed')
    ids=sorted(audit.loc[count>0,'kurum_id'].astype(int))
    check(len(ids)==269 and set(cohort)-set(ids)=={281} and set(mask).issubset(ids),'269 common train / validation IDs mismatch')
    return ids

def compare(new,old,h,scale):
    k=['kurum_id','tau_utc']+(['gun_ufku'] if h=='GUN' else [])
    target='gunluk' if h=='GUN' else 'haftalik';den='gun' if h=='GUN' else 'hafta'
    a=old.loc[old.olcek==scale].copy();a.tau_utc=pd.to_datetime(a.tau_utc,utc=True)
    check(len(a)==(10388 if h=='GUN' else 1484) and a.kurum_id.nunique()==255 and not a.duplicated(k).any(),'47V source coverage')
    n=new.rename(columns={'gun_ileri':'gun_ufku',f'gercek_{target}_n_flows':'gercek',f'tahmin_{target}_n_flows':'pred',f'MASE_{den}_egitim_payda':'payda'}).copy();n.tau_utc=pd.to_datetime(n.tau_utc,utc=True)
    check(set(n.model)=={'LSTM','GRU','Naive_7'} and set(n.olcek)=={scale} and len(n)==3*len(a),'new model/scale coverage')
    a=a.set_index(k).sort_index(); rows=[]; forecasts={}
    for m in ['Naive_7','LSTM','GRU']:
        b=n[n.model==m].set_index(k).sort_index();check(b.index.is_unique and a.index.equals(b.index),'new keys differ')
        for c in ['gercek','payda']:check(np.allclose(a[c],b[c],rtol=1e-9,atol=.001,equal_nan=True),'target/denominator mismatch '+c)
        check(np.isfinite(b.pred).all() and (b.pred>=0).all(),'invalid forecast')
        forecasts[m]=b.pred
        if m=='Naive_7':check(np.allclose(a[m],b.pred,rtol=1e-9,atol=.001),'Naive mismatch');continue
        oldmae=(a.gercek-a[m]).abs().groupby(level='kurum_id').mean();newmae=(a.gercek-b.pred).abs().groupby(level='kurum_id').mean();d=newmae-oldmae
        for i in d.index:rows.append(dict(hedef=h,olcek=scale,model=m,kurum_id=i,MAE_270=oldmae[i],MAE_269=newmae[i],fark_269_eksi_270=d[i]))
    wide=a[['gercek']].assign(**forecasts).reset_index()
    return pd.DataFrame(rows),wide

def main():
    import torch
    check(torch.cuda.is_available(),'NVIDIA GPU gerekli')
    for f in WORKERS.values():check(f.is_file(),str(f)+' eksik: ZIP paketini cikartin')
    helper=CODE/'47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py';check(helper.is_file(),'47.3B helper missing')
    audit=read(U/'47_04U_Train_Uygunluk_Denetimi.tsv');a=read(A/'47_04A_Ilk_Yil_Kurum_Kohortu.tsv');flag=a.uc_olcek_ilk_yil_enaz_90_yuzde_kapsam.astype(str).str.lower().isin(['true','1','1.0']);mask=read(A/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv');check(len(mask)==1484 and mask.kurum_id.nunique()==255,'mask changed')
    ids=training_ids(audit,a.loc[flag,'kurum_id'],mask.kurum_id)
    p=json.loads((U/'47_04U_Protokol.json').read_text(encoding='utf-8-sig'))
    check(p['seed']==47404 and p['epochs']==8 and p['K']==64 and p['batch']==64 and p['hidden']==32 and p['lr']==.001 and p['test_targets_read'] is False,'U protocol changed')
    run=REPORT/('47_04X_GLOBAL_ORTAK269_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));run.mkdir(parents=True,exist_ok=False)
    idfile=run/'47_04X_Ortak_Egitim_ID.json';idfile.write_text(json.dumps(ids),encoding='utf8')
    env=os.environ.copy();env.update(CESNET47X_IDS=str(idfile),CESNET47X_RUN=str(run),CESNET47_REPORT_ROOT=str(REPORT),CESNET47_ARCHIVE=str(ROOT/'CESNET-TimeSeries26/institutions.tar.gz'),CESNET47D_A_DIR=str(A),CESNET47D_B_DIR=str(B),CESNET47S_D_SOURCE=str(WORKERS['D']),CESNET47S_B_SOURCE=str(helper))
    for t in ['D','S']:
        for k,v in dict(EPOCHS=8,K=64,BATCH=64,HIDDEN=32,LR=.001,SEED=47404,SELF_TEST=0).items():env[f'CESNET47{t}_{k}']=str(v)
    print('47.4X | common 269 training IDs; ID 281 omitted; U reused | 137728 draws/model',flush=True)
    allrows=[]
    for t,scale in [('D','1_day'),('S','1_hour')]:
        proc=subprocess.Popen([sys.executable,'-u',str(WORKERS[t])],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        with (run/f'{t}_console.log').open('w',encoding='utf8') as log:
            for line in proc.stdout:print(line,end='',flush=True);log.write(line);log.flush()
        check(proc.wait()==0,f'{t} training failed; log: {run}')
        directory=run/f'{t}_common269';wide={}
        for h,nm in [('GUN','Gunluk'),('HAFTA','Haftalik')]:
            new=read(directory/f'47_04{t}_{nm}_Tahminler.tsv');old=read(V/f'47_04V_Eslesik_{nm}_Tahminler.tsv');r,w=compare(new,old,h,scale);allrows.append(r);wide[h]=w
        keys=['kurum_id','tau_utc'];d=wide['GUN'].groupby(keys)[['gercek','Naive_7','LSTM','GRU']].sum().sort_index();w=wide['HAFTA'].set_index(keys).sort_index();check(d.index.equals(w.index) and np.allclose(d,w[d.columns],rtol=1e-9,atol=.001),'week sums mismatch')
    scores=pd.concat(allrows,ignore_index=True);check(len(scores)==2040,'expected 2040 paired institution scores')
    summary=scores.groupby(['hedef','olcek','model'],as_index=False).agg(n_kurum=('kurum_id','nunique'),MAE_270=('MAE_270','mean'),MAE_269=('MAE_269','mean'),ortalama_fark=('fark_269_eksi_270','mean'),medyan_fark=('fark_269_eksi_270','median'),daha_iyi_269=('fark_269_eksi_270',lambda d:int((d<0).sum())))
    scores.to_csv(run/'47_04X_Kurum_Eslesik_Kohort_Farki.tsv',sep='\t',index=False);summary.to_csv(run/'47_04X_Kohort_Duyarlilik_Ozeti.tsv',sep='\t',index=False)
    (run/'47_04X_Protokol.json').write_text(json.dumps(dict(status='COMPLETE',train_ids=ids,excluded=[281],U=str(U),V=str(V),A=str(A),B=str(B),draws=137728,seed=47404,validation_weeks=1484,validation_institutions=255,test_targets_numerically_parsed=False,worker_sha256={t:hashlib.sha256(f.read_bytes()).hexdigest() for t,f in WORKERS.items()},limitations=['scale-specific eligible windows and sampler retained','one seed; cohort change also changes RNG draw stream','no causal interpretation','not blind test']),indent=2),encoding='utf8')
    print('\n=== 47.4X 270 VS 269 KURUM EĞİTİMİ | NEGATİF FARK 269 LEHİNE ===');print(summary.to_string(index=False));print('OUT:',run)
    print('BITTI: 10m yeniden egitilmedi; ortak 269 egitim kurumu; test hedefleri sayisal islenmedi.')

def selftest():
    ids=list(range(269))+[281];audit=pd.DataFrame({'kurum_id':ids,'direct7_windows':[501]*268+[704,0]});check(audit.direct7_windows.sum()==134972,'fixture')
    assert len(training_ids(audit,ids,ids[:255]))==269
    # Match full key counts, compare signed MAE, reject changed target.
    inst=np.arange(1484)%255;weeks=pd.Timestamp('2025-07-07',tz='UTC')+pd.to_timedelta(np.arange(1484)//255*7,unit='D');a=pd.DataFrame(dict(kurum_id=inst,tau_utc=weeks,olcek='1_day',gercek=100.,payda=2.,Naive_7=90.,LSTM=110.,GRU=115.));a=pd.concat([a.assign(gun_ufku=j) for j in range(1,8)],ignore_index=True)
    z=pd.concat([a.assign(model=m,pred=a[m]+(0 if m=='Naive_7' else -2)) for m in ['Naive_7','LSTM','GRU']],ignore_index=True).rename(columns={'gun_ufku':'gun_ileri','gercek':'gercek_gunluk_n_flows','pred':'tahmin_gunluk_n_flows','payda':'MASE_gun_egitim_payda'})
    r,w=compare(z,a,'GUN','1_day');assert len(r)==510 and np.allclose(r.fark_269_eksi_270,-2)
    z.loc[0,'gercek_gunluk_n_flows']+=1
    try:compare(z,a,'GUN','1_day')
    except RuntimeError:pass
    else:raise AssertionError('bad target accepted')
    print('47X SELFTEST OK')
if __name__=='__main__':
    if os.getenv('CESNET47X_SELF_TEST')=='1':selftest()
    else:main()
