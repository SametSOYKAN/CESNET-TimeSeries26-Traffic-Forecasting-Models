# -*- coding: utf-8 -*-
"""47.6B v1.1: frozen local forecasts, CPU. Documented Python patch transition only. No fit, tuning, seed selection or scoring.
Per institution atomic outputs, manifest-bound resume. Run after completed 47.6A v1.1.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import io, json, hashlib, platform, re, runpy, sys, tarfile
from pathlib import Path
import importlib.metadata as md
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
BASE=Path('/content/drive/MyDrive/Colab Notebooks'); ROOT=BASE/'03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'; CODE=BASE/'06_Python_Kodları'
MASKDIR=ROOT/'47_06A_TARIHSEL_TEST_ORTAK_MASKE_20261129T175257_954242Z'; OUT=ROOT/'47_06B_V1_1_YEREL_TARIHSEL_TEST_ENV_RESUME'
MSHA='047f1620f4858bb63e990ab36dfd2b1179178e60d40f500c6f32ccb2284249ce'; PSHA='cbfae9831dbc9f2aa6e3a9966027cb9ed7558eacc0c25522a2ecb56211b65f39'
FSHA='59fc83d2bdd5a1266c484fddefa85075125db44b8931078514aa8f842e2888d2'; ASHA='1e0e75747068f7a526e4574ea3e4bb177ccd3d516de3ce6134095fa0696dc8b6'
FIRST=pd.Timestamp('2023-10-09T00:00:00Z'); PER={'10_minutes':144,'1_hour':24,'1_day':1}; SEASON={'10_minutes':144,'1_hour':24,'1_day':7}; TRAIN=631
H=ROOT/'47_05H_RIDGE_HGB_VALIDATION_REPLAY_RESUME'; J=ROOT/'47_05J_YEREL_STRATEJI_GLOBAL_CHECKPOINT_REPLAY_RESUME'; I=ROOT/'47_05I_V1_4_SARIMA_ENV_RECOVERY_REVIEW_RESUME'
DECISION='RUN_FROZEN_LOCAL_HISTORICAL_FORECASTS'; MODELS=['Naive_7@ortak']+[f'{k}@{s}' for s in PER for k in ('Ridge','HGB','SARIMA')]+[f'{k}_{st}@1_day_47A' for k in ('Ridge','HGB') for st in ('Direct7','Recursive1')]
DKEY=['kurum_id','tau_utc','gun_ufku']; WKEY=DKEY[:2]; DCOLS=DKEY+['gercek','payda']+MODELS; WCOLS=WKEY+['gercek','payda']+MODELS

def check(x,msg):
    if not bool(x):raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def read(p):return pd.read_csv(p,sep='\t',encoding='utf-8-sig',float_precision='round_trip')
def atomic_json(p,x):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');q.replace(p)
def atomic_table(p,x):
    q=p.with_suffix(p.suffix+'.tmp');x.to_csv(q,sep='\t',index=False,encoding='utf-8-sig',float_format='%.17g');q.replace(p)
def valid_prediction(x,n,label):
    a=np.asarray(x,float);check(a.shape==(n,7) and np.isfinite(a).all() and (a>=0).all(),label+' invalid forecast');return a

ENV_DECISION='ACCEPT_DOCUMENTED_PYTHON_3_13_16_TO_3_13_18_FOR_INFERENCE'
ENV_PACKAGES=('numpy','pandas','scipy','scikit-learn','statsmodels','joblib')

def validate_environment(f, current_python, versions, decision):
    """Require exact package versions; permit only the already documented patch pair.
    This is an explicit inference environment exception, not numerical equivalence.
    """
    frozen=f['freeze_environment']; saved=frozen['python']
    print('Frozen Python:',saved,'| current Python:',current_python,flush=True)
    check(set(versions)==set(ENV_PACKAGES),'incomplete current package inventory')
    differences={k:{'frozen':frozen['packages'].get(k),'current':v} for k,v in versions.items() if v!=frozen['packages'].get(k)}
    check(not differences,'package versions differ from frozen environment: '+json.dumps(differences))
    record=dict(frozen_python=saved,current_python=current_python,packages=dict(versions),
                numerical_equivalence_claimed=False)
    if saved==current_python:
        return dict(record,policy='EXACT_RECORDED_ENVIRONMENT',decision='NOT_REQUIRED')
    check((saved,current_python)==('3.13.16','3.13.18'),
          'Undocumented Python mismatch: frozen='+str(saved)+' current='+str(current_python)+'. No inference started.')
    transition=f['replay_environments']['I']
    check(transition.get('saved_python')==saved and transition.get('current_python')==current_python and
          transition.get('policy')=='EXPLICIT_PATCH_TRANSITION_NOT_NUMERICAL_EQUIVALENCE',
          'Python transition not documented in frozen 47.5I provenance')
    check(transition.get('packages')=={k:versions[k] for k in ('numpy','pandas','scipy','statsmodels')},
          '47.5I transition package provenance mismatch')
    check(decision==ENV_DECISION,'Explicit inference environment exception consent required: '+ENV_DECISION)
    return dict(record,policy='DOCUMENTED_PATCH_TRANSITION_FOR_INFERENCE_NOT_NUMERICAL_EQUIVALENCE',
                decision=decision,prior_47_05I_transition=transition)

def sarima_predict(rec,a,ts,s,lib):
    p=PER[s];lag=SEASON[s];params=np.asarray(rec['params'],float);cap=float(rec['cap'])
    check(rec['converged'] is True and rec['slots']==p and rec['season']==lag and np.isfinite(params).all() and cap>0,'SARIMA record')
    predictions=[]
    for t in ts:
        hist=a[(t-TRAIN)*p:t*p];check(hist.shape==(TRAIN*p,) and np.isfinite(hist).mean()>=.85 and np.isfinite(hist[-lag:]).all(),'SARIMA history')
        z=np.log1p(hist);m=lib['model'](z[lag:]-z[:-lag]);check(list(m.param_names)==rec['param_names'],'SARIMA parameter names')
        # No fit or optimizer call; only filtering fixed params over observations strictly before tau.
        dp=np.asarray(m.filter(params).forecast(7*p),float);check(dp.shape==(7*p,) and np.isfinite(dp).all(),'SARIMA forecast')
        predictions.append(lib['inverse'](z,dp,lag,cap,p))
    return valid_prediction(predictions,len(ts),'SARIMA '+s)

def tables(i,ts,taus,raw,preds,dd,dw):
    n=len(ts);check(set(preds)==set(MODELS),'prediction columns')
    y=np.stack([raw[t:t+7] for t in ts]);valid_prediction(y,n,'actual')
    d=pd.DataFrame([(i,str(tau),h) for tau in taus for h in range(1,8)],columns=DKEY);w=pd.DataFrame([(i,str(tau)) for tau in taus],columns=WKEY)
    d['gercek']=y.ravel();w['gercek']=y.sum(1);d['payda']=dd;w['payda']=dw
    for k in MODELS:
        a=valid_prediction(preds[k],n,k);d[k]=a.ravel();w[k]=a.sum(1)
    return d[DCOLS],w[WCOLS]

def validate_tables(d,w,mask):
    for a,keys,cols,expected in [(d,DKEY,DCOLS,[(int(r.kurum_id),str(r.tau_utc),h) for r in mask.itertuples() for h in range(1,8)]),(w,WKEY,WCOLS,[(int(r.kurum_id),str(r.tau_utc)) for r in mask.itertuples()])]:
        check(list(a.columns)==cols and not a.duplicated(keys).any() and set(a[keys].itertuples(index=False,name=None))==set(expected),'output keys/schema')
        check(np.isfinite(a[['gercek']+MODELS]).all().all() and a[['gercek']+MODELS].ge(0).all().all(),'invalid outputs')
        check((a.payda.isna() | (np.isfinite(a.payda)&a.payda.gt(0))).all(),'invalid denominator')
    sums=d.groupby(WKEY)[['gercek']+MODELS].sum().sort_index();week=w.set_index(WKEY)[['gercek']+MODELS].sort_index()
    check(np.allclose(sums,week,rtol=1e-12,atol=1e-6),'weekly summation')

def main():
    check(os.environ.get('CESNET476B_DECISION')==DECISION,'explicit historical forecast execution required')
    pp=MASKDIR/'47_06A_Protokol.json';check(sha(pp)==PSHA,'47.6A protocol changed');mp=js(pp)
    check(mp['status']=='MASK_COMPLETE' and mp['frozen_protocol_sha256']==FSHA and mp['archive_sha256']==ASHA and not mp['training'] and not mp['forecasting'] and not mp['scoring'],'mask protocol')
    for name,h in mp['files'].items():check(sha(MASKDIR/name)==h,'mask artifact changed '+name)
    maskpath=MASKDIR/'47_06A_Ortak_Uygun_Kurum_Haftalar.tsv';check(sha(maskpath)==MSHA,'mask hash')
    helper=CODE/'47_06A_v1_1_Tarihsel_Test_Ortak_Maske_Denetimi.py';check(sha(helper)==mp['code_sha256'],'mask helper changed');A=runpy.run_path(str(helper),run_name='__476B_MASK__');f,ids=A['load_frozen']()
    mask=read(maskpath);mask['tau_utc']=pd.to_datetime(mask.tau_utc,utc=True).map(str);mask=mask.sort_values(['kurum_id','tau_day']).reset_index(drop=True)
    check(len(mask)==5248 and mask.kurum_id.nunique()==256 and not mask.duplicated(WKEY).any() and set(mask.kurum_id)<=set(ids) and mask.ortak_maske.eq(True).all(),'mask keys')
    check((pd.to_datetime(mask.tau_utc,utc=True)==FIRST+pd.to_timedelta(mask.tau_day,unit='D')).all(),'mask dates')
    check(pd.to_datetime(mask.tau_utc,utc=True).dt.weekday.eq(0).all() and pd.to_datetime(mask.tau_utc,utc=True).ge(pd.Timestamp(mp['test_start'])).all() and (pd.to_datetime(mask.tau_utc,utc=True)+pd.Timedelta(days=7)).le(pd.Timestamp(mp['test_end_exclusive'])).all(),'mask bounds')
    inv={r['path']:r for r in f['inventory']}
    def frozen_path(p):
        p=Path(p);check(str(p) in inv,'not frozen: '+str(p));return p
    def lib(name):return runpy.run_path(str(frozen_path(CODE/name)),run_name='__476B_HELPER__')
    versions={k:md.version(k) for k in ENV_PACKAGES};print('Current environment:',platform.python_version(),versions,flush=True)
    environment=validate_environment(f,platform.python_version(),versions,os.environ.get('CESNET476B_ENV_DECISION'))
    print('INFERENCE ENVIRONMENT:',json.dumps(environment,ensure_ascii=False),flush=True)
    R=lib('47_04B_Ridge_Tek_Tau_Pilot.py');G=lib('47_04G_HGB_Yerel_Tek_Tau_Teknik_Pilot.py');L=lib('47_05A_Yerel_Direct7_Recursive_Gunluk_Kontrolu.py');S=lib('47_05I_SARIMA_Dogrulama_Tekrar_Uretimi.py')
    ip=js(frozen_path(I/'47_05I_v1_4_Protokol.json'));sr={}
    for r in ip['model_inventory']:
        p=frozen_path(r['path']);v=js(p);key=(int(v['kurum_id']),v['olcek']);check(key not in sr,'duplicate SARIMA key');sr[key]=v
    check(set(sr)=={(i,s) for i in ids for s in PER},'SARIMA coverage')
    check(set(MODELS)=={x for x in f['policy']['main_panel']+f['policy']['daily_control_panel'] if not x.startswith(('LSTM','GRU'))},'local panel mismatch')
    OUT.mkdir(exist_ok=True);store=OUT/'institutions';store.mkdir(exist_ok=True);manifest=OUT/'47_06B_Manifest.json'
    spec=dict(frozen_protocol_sha256=FSHA,mask_protocol_sha256=PSHA,mask_sha256=MSHA,archive_sha256=ASHA,code_sha256=sha(__file__),python=platform.python_version(),versions=versions,inference_environment=environment,models=MODELS,training=False,scoring=False,thread_limit=1)
    if manifest.exists():check(js(manifest)==spec,'resume manifest changed')
    else:atomic_json(manifest,spec)
    mh=sha(manifest);groups={int(i):g.copy() for i,g in mask.groupby('kurum_id')};pending=[];daily=[];weekly=[];receipts=[]
    for i,g in groups.items():
        rp=store/f'{i}.json';dp=store/f'{i}_Gun.tsv';wp=store/f'{i}_Hafta.tsv'
        if rp.exists():
            rr=js(rp);check(rr['kurum_id']==i and rr['manifest_sha256']==mh and rr['daily_sha256']==sha(dp) and rr['weekly_sha256']==sha(wp),'resume receipt/hash');d,w=read(dp),read(wp);validate_tables(d,w,g);daily.append(d);weekly.append(w);receipts.append(rr)
        else:pending.append(i)
    print('47.6B v1.1 | CPU | 14 local/baseline configurations | 256 institutions | pending:',len(pending),flush=True)
    if pending:
        axes=A['axes_from_archive']();_,n,dates,origins=A['calendar'](axes);check(n==996 and len(origins)==37,'calendar changed');raw={i:{} for i in pending};seen=set()
        with tarfile.open(A['ARCHIVE'],'r|gz') as tar:
            for m in tar:
                if not m.isfile():continue
                z=re.fullmatch(r'institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv',m.name.replace('\\','/').lstrip('./'))
                if not z:continue
                s,i=z[1],int(z[2]);
                if i not in raw:continue
                check((i,s) not in seen,'duplicate archive file');seen.add((i,s))
                with tar.extractfile(m) as stream:raw[i][s]=A['dense'](io.BytesIO(stream.read()),axes[s],s,n)
                if len(seen)%90==0:print('Loaded',len(seen),'/',3*len(pending),flush=True)
        check(seen=={(i,s) for i in pending for s in PER},'raw archive coverage')
        with threadpool_limits(limits=1):
            for i in pending:
                try:
                    a=raw.pop(i);g=groups[i];ts=g.tau_day.to_numpy(int);taus=pd.to_datetime(g.tau_utc,utc=True).tolist()
                    # Recheck exact eligibility for each institution against frozen mask, not reselect.
                    rec={s:A['summarize'](a[s],s,n,origins) for s in PER};eligible={r['tau_day'] for r in A['evaluate'](i,rec,origins,dates) if r['ortak_maske']};check(eligible==set(ts),'mask reproduction differs')
                    hb=joblib.load(frozen_path(H/'models'/f'{i}.joblib'));jb=joblib.load(frozen_path(J/'models'/f'{i}.joblib'));check(hb['kurum_id']==jb['kurum_id']==i,'bundle identity')
                    dd,dw=(float(hb['train_denominators'][k]) for k in ('daily','weekly'));train,_=R['complete_shared_days'](a);d0,w0,*_=R['mase_denominators'](train);check(np.allclose([dd,dw],[d0,w0],equal_nan=True,atol=.001,rtol=1e-9),'training denominator mismatch')
                    pred={'Naive_7@ortak':np.stack([a['1_day'][t-7:t] for t in ts])}
                    for s in PER:
                        for k in ('Ridge','HGB'):
                            b=hb['models'][s][k];est,cap=b['estimator'],float(b['cap']);check(cap>0,'cap')
                            pred[f'{k}@{s}']=np.stack([R['forecast'](est,a[s],s,tau,cap)[0] for tau in taus]) if k=='Ridge' else G['forecast_many'](est,a[s],s,taus,cap,R)[0]
                        pred[f'SARIMA@{s}']=sarima_predict(sr[(i,s)],a[s],ts,s,S)
                    par=jb['scaler'];mu,sd=float(par['log_mean_train']),float(par['log_std_train']);check(np.isfinite([mu,sd]).all() and sd>0,'scaler')
                    hist=(np.log1p(np.stack([a['1_day'][t-7:t] for t in ts]))-mu)/sd
                    for k in ('Ridge','HGB'):
                        d,r=L['forecast'](jb['models'][k],hist,mu,sd,float(jb['cap']));pred[k+'_Direct7@1_day_47A']=d;pred[k+'_Recursive1@1_day_47A']=r
                    d,w=tables(i,ts,taus,a['1_day'],pred,dd,dw);validate_tables(d,w,g)
                    dp=store/f'{i}_Gun.tsv';wp=store/f'{i}_Hafta.tsv';atomic_table(dp,d);atomic_table(wp,w);rr=dict(kurum_id=i,manifest_sha256=mh,n_daily=len(d),n_weekly=len(w),daily_sha256=sha(dp),weekly_sha256=sha(wp));atomic_json(store/f'{i}.json',rr);daily.append(d);weekly.append(w);receipts.append(rr)
                    if len(receipts)%10==0 or len(receipts)==len(groups):print('LOCAL',len(receipts),'/256 | last',i,'| weeks',len(w),flush=True)
                except Exception as e:
                    atomic_json(OUT/'47_06B_Last_Error.json',dict(kurum_id=i,error=repr(e),training=False,scoring=False));raise
    d=pd.concat(daily,ignore_index=True).sort_values(DKEY);w=pd.concat(weekly,ignore_index=True).sort_values(WKEY);validate_tables(d,w,mask)
    check(len(d)==36736 and len(w)==5248 and len(receipts)==256,'final coverage')
    dp=OUT/'47_06B_Yerel_Gunluk.tsv';wp=OUT/'47_06B_Yerel_Haftalik.tsv';atomic_table(dp,d);atomic_table(wp,w)
    result=dict(status='LOCAL_FORECASTS_COMPLETE_NO_SCORING',**spec,manifest_sha256=mh,eligible_institutions=256,eligible_weeks=5248,eligible_days=36736,n_models=len(MODELS),daily_predictions=len(d)*len(MODELS),weekly_predictions=len(w)*len(MODELS),undefined_daily_denominator_institutions=int(d.loc[d.payda.isna(),'kurum_id'].nunique()),undefined_weekly_denominator_institutions=int(w.loc[w.payda.isna(),'kurum_id'].nunique()),files={dp.name:sha(dp),wp.name:sha(wp)},sarima_exceptions=f['sarima_review_records'],test_targets_numerically_parsed=True)
    atomic_json(OUT/'47_06B_Protokol.json',result);print('=== LOCAL FORECAST COVERAGE ===');print(pd.DataFrame({'model':MODELS,'daily':len(d),'weekly':len(w)}).to_string(index=False));print('Undefined denominators (daily/weekly institutions):',result['undefined_daily_denominator_institutions'],result['undefined_weekly_denominator_institutions']);print('Protocol SHA256:',sha(OUT/'47_06B_Protokol.json'));print('OUT:',OUT,'| LOCAL_FORECASTS_COMPLETE_NO_SCORING | no fit/tuning',flush=True)

def selftest():
    from copy import deepcopy
    versions={'numpy':'2.4.6','pandas':'2.2.3','scipy':'1.16.3','scikit-learn':'1.6.1','statsmodels':'0.15.0','joblib':'1.6.0'}
    transition=dict(saved_python='3.13.16',current_python='3.13.18',packages={k:versions[k] for k in ('numpy','pandas','scipy','statsmodels')},policy='EXPLICIT_PATCH_TRANSITION_NOT_NUMERICAL_EQUIVALENCE')
    f=dict(freeze_environment=dict(python='3.13.16',packages={**versions,'torch':'example'}),replay_environments={'I':transition})
    original=deepcopy(f)
    assert validate_environment(f,'3.13.16',versions,None)['policy']=='EXACT_RECORDED_ENVIRONMENT'
    r=validate_environment(f,'3.13.18',versions,ENV_DECISION)
    assert r['policy']=='DOCUMENTED_PATCH_TRANSITION_FOR_INFERENCE_NOT_NUMERICAL_EQUIVALENCE' and r['numerical_equivalence_claimed'] is False
    assert f==original
    wrong=deepcopy(f);wrong['replay_environments']['I']['current_python']='3.13.17'
    wrong_provenance=deepcopy(f);wrong_provenance['replay_environments']['I']['packages']['numpy']='other'
    unknown=deepcopy(f);unknown['freeze_environment']['python']='3.13.17'
    for args in [(f,'3.13.18',versions,None),(f,'3.13.19',versions,ENV_DECISION),(unknown,'3.13.18',versions,ENV_DECISION),(f,'3.13.18',{**versions,'numpy':'other'},ENV_DECISION),(f,'3.13.18',{k:v for k,v in versions.items() if k!='joblib'},ENV_DECISION),(wrong,'3.13.18',versions,ENV_DECISION),(wrong_provenance,'3.13.18',versions,ENV_DECISION)]:
        try:validate_environment(*args)
        except RuntimeError:pass
        else:raise AssertionError('unapproved environment accepted')
    print('ENV SELFTEST PASS: exact version, explicit documented patch, missing consent, unknown patch, changed/missing package, inconsistent frozen provenance, source unchanged')
    ts=np.array([735,742]);taus=[FIRST+pd.Timedelta(days=int(t)) for t in ts];raw=np.arange(760,dtype=float);pred={k:np.ones((2,7)) for k in MODELS};mask=pd.DataFrame({'kurum_id':[1,1],'tau_utc':list(map(str,taus)),'tau_day':ts});d,w=tables(1,ts,taus,raw,pred,1.,np.nan);validate_tables(d,w,mask)
    for bad in (d.iloc[:-1],d.assign(gercek=-1),d.assign(payda=0)):
        try:validate_tables(bad,w,mask)
        except RuntimeError:pass
        else:raise AssertionError('bad table accepted')
    try:validate_tables(d,w.assign(gercek=0),mask)
    except RuntimeError:pass
    else:raise AssertionError('bad weekly sum accepted')
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'d.tsv';atomic_table(p,d);validate_tables(read(p),w,mask)
    # Parameter-only SARIMA forecast, with no fitting; exact same library model and inverse.
    sl=runpy.run_path(str(Path(__file__).parent/'47_05I_SARIMA_Dogrulama_Tekrar_Uretimi.py'),run_name='__TEST__');a=100+np.arange(760)%13;record=dict(converged=True,slots=1,season=7,params=[.2],param_names=['ar.L1'],cap=1000);p=sarima_predict(record,a,ts,'1_day',sl);assert p.shape==(2,7)
    changed=a.copy();changed[735:742]=999;assert np.array_equal(p[0],sarima_predict(record,changed,ts,'1_day',sl)[0]);print('SELFTEST PASS: exact keys, invalid values, weekly sum, TSV roundtrip, parameter-only SARIMA, target perturbation at origin')
if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    else:main()
