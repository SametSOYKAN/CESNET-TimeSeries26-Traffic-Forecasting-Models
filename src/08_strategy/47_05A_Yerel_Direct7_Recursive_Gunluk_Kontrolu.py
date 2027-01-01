# -*- coding: utf-8 -*-
"""47.5A: daily local Ridge/HGB strategy control, fixed 47Y schedule. CPU.
Same seven daily lags, normalization, cap, training rows and horizon-1 estimator.
Direct: seven separate horizon-specific models; recursive: reuse horizon-1 model.
No historical test target numeric conversion. No tuning on validation.
"""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[name]='1'
import hashlib, json, re, runpy, tarfile, time
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
CODE=Path(__file__).resolve().parent
REPORT=ROOT/'03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'
Y=REPORT/'47_04Y_ORTAK_TRAIN_PENCERE_20261125T220516_037942Z'
Z=REPORT/'47_04Z_GLOBAL_ORTAK_PENCERE_20261125T221323_972237Z'
A=REPORT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z'
B=REPORT/'47_03B_YEREL_GLOBAL_MIMARI_20261114T102508_018147Z'
RIDGE=REPORT/'47_04B_RIDGE_PILOT_20261114T021438_189254Z'
ARCHIVE=ROOT/'CESNET-TimeSeries26/institutions.tar.gz'
FIRST=pd.Timestamp('2023-10-09T00:00:00Z'); TRAIN=631; PRE=731; H=7
HASH='50b5da74533f8da707d920892719273eb3b9e9c81bf289d5162c9665aaa5201f'
MODELS=('Ridge','HGB')
def check(ok,msg):
    if not bool(ok): raise RuntimeError(msg)
def read(p): return pd.read_csv(p,sep='\t',encoding='utf-8-sig')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(d,p): d.to_csv(p,sep='\t',index=False,encoding='utf-8-sig',float_format='%.12g')
def js(d,p): p.write_text(json.dumps(d,indent=2,ensure_ascii=False),encoding='utf8')
def matrix(z,ts):
    ts=np.asarray(ts,dtype=int); x=z[ts[:,None]+np.arange(-H,0)]; y=z[ts[:,None]+np.arange(H)]
    check(np.isfinite(x).all() and np.isfinite(y).all(),'invalid train window');return x,y

def estimator(kind):
    if kind=='Ridge':return Ridge(alpha=1.)
    return HistGradientBoostingRegressor(learning_rate=.05,max_iter=100,max_leaf_nodes=15,l2_regularization=1.,early_stopping=False,random_state=47)

def forecast(fits,history,mu,sd,cap):
    # Input only observed past; predictions are clipped in raw scale before recursive feedback.
    x=np.asarray(history,dtype=float).reshape(-1,7).copy()
    check(np.isfinite(x).all(),'invalid history')
    def raw(v):return np.expm1(np.clip(np.asarray(v)*sd+mu,0,np.log1p(cap)))
    direct=np.column_stack([raw(f.predict(x)) for f in fits]);rec=[]
    for _ in range(7):
        p=raw(fits[0].predict(x));rec.append(p);x=np.column_stack([x[:,1:],(np.log1p(p)-mu)/sd])
    recursive=np.column_stack(rec)
    check(np.allclose(direct[:,0],recursive[:,0],rtol=0,atol=1e-8),'horizon 1 mismatch')
    check(np.isfinite(direct).all() and np.isfinite(recursive).all(),'nonfinite prediction');return direct,recursive

def main():
    zp=json.loads((Z/'47_04Z_Protokol.json').read_text());yp=json.loads((Y/'47_04Y_Protokol.json').read_text())
    sp=Y/'47_04Y_Sabit_Egitim_Sirasi.tsv';pp=Y/'47_04Y_Ortak_Pencere_Havuzu.tsv'
    check(zp['status']=='COMPLETE' and zp['test_targets_numerically_parsed'] is False and yp['status']=='SCHEDULE_COMPLETE','source status')
    check(sha(sp)==yp['schedule_sha256']==zp['schedule_sha256']==HASH and sha(pp)==yp['pool_sha256']==zp['pool_sha256'],'source hash mismatch')
    ids=sorted(map(int,yp['train_ids']));check(len(set(ids))==269 and ids==sorted(zp['train_ids']) and 281 not in ids,'train IDs')
    helper=CODE/'47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py';dh=CODE/'47_04D_Global_LSTM_GRU_Gunluk_Direkt_7Gun_Pilot.py';zh=CODE/'47_04Z_Global_Ortak_Pencere_Sabit_Sira_GPU.py'
    check(sha(helper)==yp['helper_sha256'],'47B helper differs');check(dh.is_file() and zh.is_file(),'extract complete ZIP')
    os.environ.update(CESNET47_ARCHIVE=str(ARCHIVE),CESNET47_REPORT_ROOT=str(REPORT),CESNET47D_A_DIR=str(A),CESNET47D_B_DIR=str(B))
    lib=runpy.run_path(str(helper),run_name='__48A_LIB__');D=runpy.run_path(str(dh),run_name='__48A_D__');Zlib=runpy.run_path(str(zh),run_name='__48A_Z__')
    _,_,cohort,mask,params,_=D['read_protocol']();check(set(cohort)-set(ids)=={281} and len(mask)==1484 and mask.kurum_id.nunique()==255 and set(mask.kurum_id).issubset(ids),'mask or cohort')
    pooltab=read(pp);check(len(pooltab)==134972 and not pooltab.duplicated(['kurum_id','tau_train_day']).any(),'pool count');pool={int(i):np.sort(g.tau_train_day.to_numpy(int)) for i,g in pooltab.groupby('kurum_id')};check(set(pool)==set(ids),'pool IDs')
    schedule=Zlib['validate_schedule'](read(sp),pool,ids);check(len(schedule)==137728 and schedule.groupby('kurum_id').size().eq(512).all(),'draw count')
    rdir,den,ref=D['load_matched_ridge_reference']();check(rdir==RIDGE,'47.4B source mismatch')
    axes=lib['read_axes']();axis=axes['1_day'].tz_convert('UTC').as_unit('ns');raw={}
    print('47.5A | daily local strategy control | 269 IDs | 512 frozen draws/ID | CPU',flush=True)
    with tarfile.open(ARCHIVE,'r|gz') as f:
        for ent in f:
            if not ent.isfile():continue
            m=re.fullmatch(r'institutions/agg_1_day/(\d+)\.csv',ent.name.replace('\\','/').lstrip('./'))
            if not m or int(m.group(1)) not in ids:continue
            i=int(m.group(1));check(i not in raw,'duplicate daily file')
            with f.extractfile(ent) as stream:raw[i]=D['read_daily_pretest'](stream,axis)
    check(set(raw)==set(ids),'daily archive coverage')
    # Preflight all validation keys/actuals/Naive against 47B and 47Z BEFORE fitting.
    keys=['kurum_id','tau_utc','gun_ufku'];vals=['gercek_gunluk_n_flows','tahmin_gunluk_n_flows'];rr=[];valid={}
    for i,g in mask.groupby('kurum_id'):
        i=int(i);ts=((g.tau_utc-FIRST)/pd.Timedelta(days=1)).to_numpy(int);check((ts>=TRAIN).all() and (ts+H<=PRE).all(),'validation boundary');valid[i]=(g.tau_utc.tolist(),ts)
        x,y=matrix(raw[i],ts)
        for j,tau in enumerate(g.tau_utc):
            rr.extend((i,tau,h+1,y[j,h],x[j,h]) for h in range(7))
    base=pd.DataFrame(rr,columns=keys+vals)
    def compare(other):
        other=other.copy();other['tau_utc']=pd.to_datetime(other.tau_utc,utc=True);m=base.merge(other[keys+vals],on=keys,how='outer',indicator=True,validate='one_to_one',suffixes=('_new','_ref'));check(len(m)==10388 and m._merge.eq('both').all(),'validation key mismatch');check(all(np.allclose(m[c+'_new'],m[c+'_ref'],rtol=1e-12,atol=1e-5) for c in vals),'actual/Naive mismatch')
    compare(ref);zday=read(Z/'47_04Z_Gunluk_Tahminler.tsv');zday=zday[(zday.olcek=='1_day')&(zday.model=='Naive_7')].rename(columns={'gun_ileri':'gun_ufku'});compare(zday)
    check(len(base)==10388,'daily count');print('47B / 47Z actual and Naive keys verified',flush=True)
    out=REPORT/('47_05A_YEREL_STRATEJI_KONTROL_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir(parents=True,exist_ok=False)
    proto=dict(status='RUNNING',train_ids=ids,source_Y=str(Y),source_Z=str(Z),schedule_sha256=HASH,draws_per_institution=512,training_draws=137728,validation_weeks=1484,validation_institutions=255,test_targets_numerically_parsed=False,history_days=7,forecast_days=7,feature='seven normalized daily lags, no calendar',strategy=['Direct7_separate_heads','Recursive1'],ridge_alpha=1.,hgb=dict(max_iter=100,learning_rate=.05,max_leaf_nodes=15,l2_regularization=1.,early_stopping=False,random_state=47),resume_supported=False)
    js(proto,out/'47_05A_Protokol.json');pred=[];timing=[]
    # Model is fitted only on frozen train rows; validation actuals only used for scoring.
    with threadpool_limits(limits=1):
        for j,i in enumerate(ids,1):
            a=raw[i];p=params[i];mu=p['log_mean_train'];sd=p['log_std_train'];sc=lib['fit_log_zscore'](a[:TRAIN]);check(all(np.isclose(sc[c],p[c],rtol=1e-8,atol=1e-8) for c in p),'scaler mismatch')
            cap=max(1.,5.*float(np.nanmax(a[:TRAIN])));z=D['scale'](a,p);ts=schedule.loc[schedule.kurum_id==i,'tau_train_day'].to_numpy(int);check((ts>=H).all() and (ts+H<=TRAIN).all(),'train leakage');x,y=matrix(z[:TRAIN],ts)
            for kind in MODELS:
                start=time.perf_counter();fits=[estimator(kind).fit(x,y[:,h]) for h in range(H)];elapsed=time.perf_counter()-start;timing.append((i,kind,len(ts),len(np.unique(ts)),7,elapsed))
                if i not in valid:continue
                taus,vt=valid[i];hist=z[vt[:,None]+np.arange(-H,0)];direct,recursive=forecast(fits,hist,mu,sd,cap)
                for strategy,pr in [('Direct7',direct),('Recursive1',recursive)]:
                    for k,tau in enumerate(taus):
                        for h in range(7):pred.append((i,str(tau),h+1,kind+'_'+strategy,float(a[vt[k]+h]),float(pr[k,h]),den[i]['MASE_gun_egitim_payda']))
            if j%25==0 or j==len(ids):print(f'{j}/269 institutions | fits={j*14}',flush=True)
    dd=pd.DataFrame(pred,columns=keys+['model','gercek','tahmin','payda']);base=base.rename(columns={vals[0]:'gercek',vals[1]:'tahmin'});base['tau_utc']=base.tau_utc.astype(str);base['model']='Naive_7';base['payda']=base.kurum_id.map(lambda i:den[i]['MASE_gun_egitim_payda']);dd=pd.concat([dd,base],ignore_index=True);dd['tau_utc']=pd.to_datetime(dd.tau_utc,utc=True)
    check(len(dd)==51940 and not dd.duplicated(keys+['model']).any(),'daily coverage');ww=dd.groupby(['kurum_id','tau_utc','model'],as_index=False)[['gercek','tahmin']].sum();ww['payda']=ww.kurum_id.map(lambda i:den[i]['MASE_hafta_egitim_payda']);check(len(ww)==7420,'weekly coverage')
    scores=[]
    for target,df in [('GUN',dd),('HAFTA',ww)]:
        for (i,m),g in df.groupby(['kurum_id','model']):scores.append(dict(hedef=target,kurum_id=i,model=m,**D['compute_metrics'](g.gercek,g.tahmin,float(g.payda.iloc[0]))))
    sc=pd.DataFrame(scores);check(len(sc)==2550,'score coverage');macro=sc.groupby(['hedef','model'],as_index=False).agg(n_kurum=('kurum_id','nunique'),n_MASE=('MASE','count'),MAE=('MAE','mean'),SMAPE=('SMAPE_yuzde','mean'),RMSE=('RMSE','mean'),WAPE=('WAPE_yuzde','mean'),MASE=('MASE','mean'),R2=('R2','mean'))
    pairs=[];rng=np.random.default_rng(47);idx=rng.integers(0,255,size=(10000,255))
    for target,g in sc.groupby('hedef'):
        w=g.pivot(index='kurum_id',columns='model',values='MAE').sort_index();check(len(w)==255 and not w.isna().any().any(),'paired coverage')
        for kind in MODELS:
            d=(w[kind+'_Direct7']-w[kind+'_Recursive1']).to_numpy();ci=np.quantile(d[idx].mean(1),[.025,.975]);pairs.append(dict(hedef=target,model=kind,ort_fark=d.mean(),medyan_fark=np.median(d),direct_iyi=int((d<0).sum()),recursive_iyi=int((d>0).sum()),esit=int((d==0).sum()),CI95_alt=ci[0],CI95_ust=ci[1]))
    pairs=pd.DataFrame(pairs);timing=pd.DataFrame(timing,columns=['kurum_id','model','draws','unique_draws','scalar_fits','fit_seconds']);check(len(timing)==538 and timing.scalar_fits.sum()==3766,'fit coverage')
    for name,df in [('Gunluk',dd),('Haftalik',ww),('Kurum_Metrikleri',sc),('Makro',macro),('Eslesik_Strateji_Farki',pairs),('Egitim',timing)]:write(df,out/f'47_05A_{name}.tsv')
    proto.update(status='COMPLETE',daily_rows=len(dd),weekly_rows=len(ww),scalar_fits=int(timing.scalar_fits.sum()));js(proto,out/'47_05A_Protokol.json')
    print('\n=== 47.5A MAKRO ===\n'+macro.to_string(index=False));print('\n=== DIRECT - RECURSIVE | negative Direct lehine | pointwise CI ===\n'+pairs.to_string(index=False));print('OUT:',out,'| COMPLETE | no test target numeric conversion')

def selftest():
    rng=np.random.default_rng(47);a=np.log1p(np.arange(100)+10.+rng.random(100));ts=np.arange(7,90);x,y=matrix(a,ts)
    with threadpool_limits(limits=1):
        for kind in MODELS:
            fits=[estimator(kind).fit(x,y[:,h]) for h in range(7)];d,r=forecast(fits,a[90:97][None,:],0.,1.,1000.);check(d.shape==r.shape==(1,7) and d[0,0]==r[0,0],'strategy test')
    print('SELFTEST OK: Ridge/HGB paired horizon 1, 7-step recursive without future input')
if __name__=='__main__':
    if os.getenv('CESNET475A_SELF_TEST')=='1':selftest()
    else:main()
