# -*- coding: utf-8 -*-
"""47.5I v1.4: explicit Python 3.13.16 -> 3.13.18 continuation; preserve v1/v1.2 records.
Training-only convergence recovery; mixed-runtime provenance is recorded, never concealed.
Original tolerance unchanged. Any prediction mismatch is REVIEW_REQUIRED, never a pass.
No test authorization. Changed optimizer settings remain separately flagged for review.
"""
from pathlib import Path
import os,sys,runpy,json,tarfile,time,subprocess,tempfile,platform,hashlib,warnings
import importlib.metadata as md
import numpy as np
import pandas as pd
BASE=Path('/content/drive/MyDrive/Colab Notebooks'); ROOT=BASE/'03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'; CODE=BASE/'06_Python_Kodları'
H=ROOT/'47_05H_RIDGE_HGB_VALIDATION_REPLAY_RESUME'; L=ROOT/'47_04L_SARIMA_270_TAM_RESUME'; N=ROOT/'47_04N_SARIMA_YAKINSAMA_KURTARMA'; OUT=ROOT/'47_05I_SARIMA_VALIDATION_REPLAY_RESUME'
HS='47_05H_Ridge_HGB_Dogrulama_Tekrar_Uretimi.py'; KS='47_04K_SARIMA_5_Kurum_3_Olcek_Ortak_Maske_Pilotu.py'; BS='47_04B_Ridge_Tek_Tau_Pilot.py'
ARCHIVE_SHA='1e0e75747068f7a526e4574ea3e4bb177ccd3d516de3ce6134095fa0696dc8b6'
SLOTS={'10_minutes':144,'1_hour':24,'1_day':1}; SEASONS={'10_minutes':144,'1_hour':24,'1_day':7}; TARGETS={(148,'10_minutes'),(153,'1_day'),(192,'10_minutes'),(284,'10_minutes'),(284,'1_hour')}
ORIGINAL=CODE/'47_05I_SARIMA_Dogrulama_Tekrar_Uretimi.py'
OLD_OUT=OUT
V12_OUT=ROOT/'47_05I_V1_2_SARIMA_REPLAY_REVIEW_RESUME'
V12_CODE=CODE/'47_05I_v1_2_SARIMA_Tekrar_Uretimi_Inceleme.py'
V13_OUT=ROOT/'47_05I_V1_3_SARIMA_RECOVERY_REVIEW_RESUME'
OUT=ROOT/'47_05I_V1_4_SARIMA_ENV_RECOVERY_REVIEW_RESUME'
OLD_PYTHON='3.13.16'; NEW_PYTHON='3.13.18'
EXPECTED_VERSIONS={'numpy':'2.4.6','pandas':'2.2.3','scipy':'1.16.3','statsmodels':'0.15.0'}
DIAG=ROOT/'47_05I_DIAGNOSTIC_20261126T000229_905691Z'/'diagnostic.json'
FIRST=pd.Timestamp('2023-10-09T00:00:00Z'); ATOL=1e-3; RTOL=1e-9

def check(x,msg):
    if not bool(x):raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');tmp.replace(p)
def read(p):return pd.read_csv(p,sep='\t',encoding='utf-8-sig')
def audit(a,b,label):
    a=np.asarray(a,float);b=np.asarray(b,float);check(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),label+' invalid shape/value')
    d=np.abs(a-b);check(np.all(d<=ATOL+RTOL*np.abs(b)),label+f' mismatch: max {d.max() if d.size else 0}')
    return float(d.max()) if d.size else None

def model(dz):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    return SARIMAX(dz,order=(1,0,0),seasonal_order=(0,0,0,0),trend='n',enforce_stationarity=False,enforce_invertibility=False,concentrate_scale=True)
def inverse(zh,dp,s,cap,slots):
    out=np.empty(len(dp));n=len(zh)
    for j in range(len(dp)):out[j]=dp[j]+(zh[n+j-s] if j<s else out[j-s])
    p=np.expm1(np.clip(out,0,np.log1p(cap))).reshape(7,slots).sum(1)
    check(np.isfinite(p).all() and (p>=0).all(),'invalid forecast');return p

def fit_and_predict(train,hist,slots,s,cap,method,maxiter):
    check(method in ('lbfgs','bfgs') and maxiter in (35,200),'optimizer invalid')
    check(train.shape==(631*slots,) and hist.ndim==2 and hist.shape[1]==len(train),'history shape')
    check(np.isfinite(train).mean()>=.85 and np.nanmin(train)>=0 and cap>0,'train coverage/cap')
    z=np.log1p(train);dz=z[s:]-z[:-s];check(np.isfinite(dz).sum()>3*s,'train differences')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');fitted=model(dz).fit(disp=False,maxiter=maxiter,method=method,low_memory=True)
    check(fitted.mle_retvals.get('converged',False),'frozen optimizer did not converge')
    params=np.asarray(fitted.params,float);check(np.isfinite(params).all(),'nonfinite params')
    preds=[];deltas=[]
    for h in hist:
        check(np.isfinite(h).mean()>=.85 and np.nanmin(h)>=0 and np.isfinite(h[-s:]).all(),'history coverage')
        zh=np.log1p(h);dh=zh[s:]-zh[:-s]
        a=np.asarray(fitted.apply(dh,refit=False).forecast(7*slots),float)
        b=np.asarray(model(dh).filter(params).forecast(7*slots),float)
        check(a.shape==b.shape==(7*slots,) and np.isfinite(a).all() and np.isfinite(b).all(),'forecast invalid')
        p=inverse(zh,a,s,cap,slots);q=inverse(zh,b,s,cap,slots)
        deltas.append(audit(q,p,'parameter reconstruction'));preds.append(p.tolist())
    return dict(params=params.tolist(),param_names=list(fitted.param_names),converged=True,method=method,maxiter=maxiter,season=s,slots=slots,cap=cap,n_valid_train=int(np.isfinite(train).sum()),n_valid_differences=int(np.isfinite(dz).sum()),predictions=preds,reconstruction_max=max(deltas) if deltas else None,warnings=[str(w.message)[:200] for w in caught][:8])

def worker(inp,out):
    with np.load(inp,allow_pickle=False) as f:
        r=fit_and_predict(f['train'],f['hist'],int(f['slots']),int(f['season']),float(f['cap']),str(f['method']),int(f['maxiter']))
    write(out,r)

def isolated(train,hist,slots,s,cap,method,maxiter,timeout,rss):
    with tempfile.TemporaryDirectory(prefix='475i_') as td:
        inp=Path(td)/'in.npz';out=Path(td)/'out.json';log=Path(td)/'worker.log'
        np.savez(inp,train=train,hist=hist,slots=slots,season=s,cap=cap,method=method,maxiter=maxiter)
        with log.open('w') as f:
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(inp),str(out)],stdout=f,stderr=subprocess.STDOUT)
            start=time.monotonic()
            try:
                while p.poll() is None:
                    if time.monotonic()-start>timeout:raise RuntimeError('worker timeout')
                    try:
                        mem=next((float(x.split()[1])/1024 for x in Path(f'/proc/{p.pid}/status').read_text().splitlines() if x.startswith('VmRSS:')),0)
                    except OSError:mem=0
                    check(mem<=rss,'worker RSS limit');time.sleep(.2)
                check(p.returncode==0 and out.is_file(),log.read_text(errors='replace')[-2500:])
            finally:
                if p.poll() is None:p.kill()
                p.wait()
        return js(out)

def replay_stats(a,b,truth):
    a=np.asarray(a,float);b=np.asarray(b,float);truth=np.asarray(truth,float)
    check(a.shape==b.shape==truth.shape and all(np.isfinite(x).all() and (x>=0).all() for x in (a,b,truth)), 'invalid replay shape/value')
    if not a.size:return dict(max_abs=None,n_fail=0,max_ratio=None,max_scaled_abs=None,mae_ref=None,mae_new=None,mae_delta=None)
    d=np.abs(a-b);ratio=d/(ATOL+RTOL*np.abs(b));mae_ref=float(np.abs(b-truth).mean());mae_new=float(np.abs(a-truth).mean())
    return dict(max_abs=float(d.max()),n_fail=int((ratio>1).sum()),max_ratio=float(ratio.max()),max_scaled_abs=float((d/np.maximum(1.,np.abs(b))).max()),mae_ref=mae_ref,mae_new=mae_new,mae_delta=mae_new-mae_ref)

def optimizer_order(method,mi):
    return list(dict.fromkeys([(method,mi),('lbfgs',200),('bfgs',200)]))

def validate_attempts(attempts,method,mi,actual_method,actual_mi):
    order=optimizer_order(method,mi)
    check(isinstance(attempts,list) and 1<=len(attempts)<=len(order),'bad recovery log length')
    for j,a in enumerate(attempts):
        check((a['method'],a['maxiter'])==order[j],'bad recovery order')
        check(a['status']==('CONVERGED' if j==len(attempts)-1 else 'NONCONVERGED'),'bad recovery status')
    check((actual_method,actual_mi)==order[len(attempts)-1],'wrong selected optimizer')

def recover(attempt,method,mi,on_fail=lambda m,k:None):
    attempts=[]
    for m,k in optimizer_order(method,mi):
        try:r=attempt(m,k)
        except RuntimeError as e:
            # Only the exact terminal error from the frozen worker permits fallback.
            if str(e).strip().splitlines()[-1:]!=['RuntimeError: frozen optimizer did not converge'] and str(e).strip()!='frozen optimizer did not converge':raise
            attempts.append(dict(method=m,maxiter=k,status='NONCONVERGED',error=str(e)[-2500:]));on_fail(m,k);continue
        check(r['converged'] is True and r['method']==m and r['maxiter']==k,'worker result mismatch')
        attempts.append(dict(method=m,maxiter=k,status='CONVERGED'));r['recovery_attempts']=attempts
        validate_attempts(attempts,method,mi,m,k);return r
    raise RuntimeError('All predefined optimizer attempts nonconverged: '+json.dumps(attempts))

def validate_environment_transition(saved,current):
    # A single, explicit exception, not a general waiver of manifest validation.
    check(saved.get('python')==OLD_PYTHON and current.get('python')==NEW_PYTHON,
          'unapproved Python transition: '+str((saved.get('python'),current.get('python'))))
    check(saved.get('versions')==current.get('versions')==EXPECTED_VERSIONS,
          'package version mismatch')
    expected=dict(saved,python=NEW_PYTHON)
    check(expected==current,'non-Python manifest difference: '+str(sorted(k for k in set(expected)|set(current) if k not in expected or k not in current or expected[k]!=current[k])))
    return dict(saved_python=OLD_PYTHON,current_python=NEW_PYTHON,
                packages=dict(EXPECTED_VERSIONS),policy='EXPLICIT_PATCH_TRANSITION_NOT_NUMERICAL_EQUIVALENCE')

def main():
    # Reuse the exact pretest loader and reference-key checks used in successful 47.5H.
    h=runpy.run_path(str(CODE/HS),run_name='__475I_H__');g=js(h['G']);check(sha(h['G'])==h['G_SHA'] and g['status']=='PROPOSED_NOT_AUTHORIZED','candidate changed')
    for item in g['inventory']:check(sha(item['path'])==item['sha256'],'source changed '+item['path'])
    hp=js(H/'47_05H_Protokol.json');hm=H/'47_05H_Manifest.json';check(hp['status']=='COMPLETE_RIDGE_HGB_ONLY' and hp['models']==1614 and hp['archive_sha256']==ARCHIVE_SHA and hp['manifest_sha256']==sha(hm),'47H incomplete')
    check(sha(CODE/HS)==js(hm)['code_sha256'],'47H code changed')
    archive=h['ARCHIVE'];check(sha(archive)==ARCHIVE_SHA,'archive changed since 47H')
    ids=sorted(map(int,js(h['Y']/'47_04Y_Protokol.json')['train_ids']));check(len(set(ids))==269 and 281 not in ids,'IDs')
    mask=read(h['A']/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv');mask['tau_utc']=pd.to_datetime(mask.tau_utc,utc=True)
    check(len(mask)==1484 and mask.kurum_id.nunique()==255 and set(mask.kurum_id)<=set(ids),'mask')
    check(((mask.tau_utc>=pd.Timestamp('2025-07-01',tz='UTC'))&(mask.tau_utc+pd.Timedelta(days=7)<=pd.Timestamp('2025-10-09',tz='UTC'))).all(),'mask outside validation')
    d=read(h['V']/'47_04V_Eslesik_Gunluk_Tahminler.tsv');w=read(h['V']/'47_04V_Eslesik_Haftalik_Tahminler.tsv');rd,rw=h['prepare_refs'](mask,d,w)
    for f in (rd,rw):check(np.isfinite(f.SARIMA).all() and f.SARIMA.ge(0).all(),'SARIMA ref')
    lp=js(L/'SABIT_PROTOKOL.json');np_=js(N/'47_04N_Sabit_Kurtarma_Protokolu.json');check(lp['maxiter']==35 and np_['recovery_maxiter']==200 and lp['seasons']==SEASONS,'optimizer/season protocol')
    check(lp['source_47K_sha256']==sha(CODE/KS) and lp['helper_47B_sha256']==sha(CODE/BS),'original code changed')
    check(np_['original_manifest_sha256']==sha(L/'SABIT_PROTOKOL.json') and set(np_['targets'])=={f'{i}:{s}' for i,s in TARGETS},'recovery protocol changed')
    trp=N/'47_04N_Birlesik_egitim.tsv';tr=read(trp).set_index(['kurum_id','olcek'],verify_integrity=True);check(len(tr)==810,'training record count')
    recovery={};hashes={}
    for i,s in sorted(TARGETS):
        p=N/'optimizer_kayitlari'/f'kurum_{i:03d}_{s}.json';r=js(p);check(r['kurtarma_durum']=='BASARILI' and r['winner_optimizer'] in ('lbfgs','bfgs') and int(r['kurum_id'])==i and r['olcek']==s,'bad recovery record')
        recovery[(i,s)]=r['winner_optimizer'];hashes[str(p)]=sha(p)
    print('Frozen recovery optimizers:',recovery,flush=True)
    manifest=dict(candidate_sha256=h['G_SHA'],archive_sha256=ARCHIVE_SHA,code_sha256=sha(ORIGINAL),source_47H_sha256=sha(CODE/HS),train_record_sha256=sha(trp),recovery_hashes=hashes,ids=ids,versions={p:md.version(p) for p in ['numpy','pandas','scipy','statsmodels']},python=platform.python_version(),atol=ATOL,rtol=RTOL,test_authorized=False)
    # Original records, manifest, and error are immutable. Continue in a different directory.
    mp=OLD_OUT/'47_05I_Manifest.json';oldstore=OLD_OUT/'models';ep=OLD_OUT/'47_05I_Last_Error.json'
    environment=validate_environment_transition(js(mp),manifest)
    print('EXPLICIT PYTHON TRANSITION:',environment,flush=True)
    check(not list((V13_OUT/'models').glob('*.json')),'v1.3 model records exist; migration not authorized')
    original=runpy.run_path(str(ORIGINAL),run_name='__475I_ORIGINAL__')
    frozen_error=js(ep);diag=js(DIAG)
    check((int(frozen_error['kurum_id']),frozen_error['olcek'])==(30,'1_day') and diag['task']==frozen_error and diag['existing_models']==92 and diag['repeat_max_abs']==0 and diag['original_worker_max_abs']==0 and diag['source_47N_vs_47V_daily_max']==0 and diag['source_47N_vs_47V_weekly_max']==0 and diag['test_authorized'] is False,'diagnostic mismatch')
    old_hashes={str(p):sha(p) for p in sorted(oldstore.glob('*.json'))};check(len(old_hashes)==92,'expected 92 original saved tasks')
    check(set(old_hashes)<={str(oldstore/f'{i:03d}_{s}.json') for i in ids for s in SLOTS},'unexpected old record')
    v12cp=V12_OUT/'47_05I_v1_2_Manifest.json';v12store=V12_OUT/'models';v12error=V12_OUT/'47_05I_Last_Error.json'
    expected_v12=dict(original_manifest_sha256=sha(mp),original_error_sha256=sha(ep),original_model_hashes=old_hashes,diagnostic_sha256=sha(DIAG),code_sha256=sha(V12_CODE),original_code_sha256=sha(ORIGINAL),original_L_manifest_sha256=sha(L/'SABIT_PROTOKOL.json'),original_N_manifest_sha256=sha(N/'47_04N_Sabit_Kurtarma_Protokolu.json'),atol=ATOL,rtol=RTOL,test_authorized=False,policy='COLLECT_FINITE_PREDICTION_MISMATCHES_WITH_REVIEW_STATUS_ONLY')
    check(js(v12cp)==expected_v12,'v1.2 manifest/environment mismatch')
    v12ch=sha(v12cp);v12hashes={str(p):sha(p) for p in sorted(v12store.glob('*.json'))}
    check(len(v12hashes)==656,'expected exactly 656 v1.2 records from preflight')
    check(set(v12hashes)<={str(v12store/f'{i:03d}_{s}.json') for i in ids for s in SLOTS},'unexpected v1.2 record')
    failure=js(v12error);failed=(int(failure['kurum_id']),failure['olcek'])
    check('frozen optimizer did not converge' in failure['error'] and failed==(253,'1_hour') and failed[0] in ids,'v1.2 failure is not expected convergence error')
    check(not (oldstore/f'{failed[0]:03d}_{failed[1]}.json').exists() and not (v12store/f'{failed[0]:03d}_{failed[1]}.json').exists(),'failed task already in old stores')
    print('Frozen failed task:',failed,'| original error:',failure['error'][-250:],flush=True)
    OUT.mkdir(exist_ok=True);store=OUT/'models';store.mkdir(exist_ok=True);cp=OUT/'47_05I_v1_4_Manifest.json'
    continuation=dict(original_manifest_sha256=sha(mp),original_error_sha256=sha(ep),original_model_hashes=old_hashes,v12_manifest_sha256=v12ch,v12_error_sha256=sha(v12error),v12_model_hashes=v12hashes,code_sha256=sha(__file__),atol=ATOL,rtol=RTOL,test_authorized=False,policy='RETRY_FROZEN_THEN_TRAIN_ONLY_CONVERGENCE_FALLBACK_REVIEW',fallback_order=[['lbfgs',200],['bfgs',200]],environment_transition=environment,current_manifest=manifest,original_environment=js(mp))
    if cp.exists():check(js(cp)==continuation,'v1.4 continuation manifest mismatch')
    else:write(cp,continuation)
    ch=sha(cp)
    check(set(str(p) for p in store.glob('*.json'))<={str(store/f'{i:03d}_{s}.json') for i in ids for s in SLOTS},'unexpected v1.4 record')
    groups={int(i):sorted(g.tau_utc.tolist()) for i,g in mask.groupby('kurum_id')};rows=[];pending=[]
    def references(i,s):
        taus=groups.get(i,[]);di=pd.MultiIndex.from_tuples([(i,t,s,j) for t in taus for j in range(1,8)],names=h['DKEY']);wi=pd.MultiIndex.from_tuples([(i,t,s) for t in taus],names=h['KEY']);return taus,rd.reindex(di),rw.reindex(wi)
    def verify_result(i,s,r):
        old=tr.loc[(i,s)];method=recovery.get((i,s),'lbfgs');mi=200 if (i,s) in TARGETS else 35
        changed=(r['method'],r['maxiter'])!=(method,mi)
        if 'recovery_attempts' in r:validate_attempts(r['recovery_attempts'],method,mi,r['method'],r['maxiter'])
        else:check(not changed,'legacy optimizer changed')
        check(r['kurum_id']==i and r['olcek']==s and r['manifest_sha256']==sha(mp) and r['converged'] and r['slots']==SLOTS[s] and r['season']==SEASONS[s] and np.isfinite(r['params']).all(),'saved task mismatch')
        check(int(old.maxiter)==mi and str(old.durum)=='BASARILI' and str(old.converged).lower()=='true','original fit record invalid')
        audit([r['cap']],[old.train_based_cap],'cap');check(r['n_valid_train']==int(old.n_valid_train) and r['n_valid_differences']==int(old.n_valid_differences),'train count changed')
        taus,rr,ww=references(i,s);p=np.asarray(r['predictions'],float).reshape(-1,7);check(len(p)==len(taus),'tau count')
        dm=replay_stats(p.ravel(),rr.SARIMA,rr.gercek);wm=replay_stats(p.sum(1),ww.SARIMA,ww.gercek)
        status='REVIEW_REQUIRED' if taus and (changed or dm['n_fail'] or wm['n_fail']) else ('REPLAY_PASS' if taus else 'FIT_ONLY_NO_VALIDATION')
        row=dict(kurum_id=i,olcek=s,fit_python=r.get('fit_python',OLD_PYTHON),optimizer=r['method'],maxiter=r['maxiter'],frozen_optimizer=method,frozen_maxiter=mi,optimizer_changed=changed,status=status,n_day=p.size,n_week=len(p),reconstruction_max=r['reconstruction_max'])
        for suffix,metrics in [('daily',dm),('weekly',wm)]:row.update({k+'_'+suffix:v for k,v in metrics.items()})
        return row
    for i in ids:
        for s in SLOTS:
            p=store/f'{i:03d}_{s}.json';oldp=oldstore/p.name;v12p=v12store/p.name
            check(sum(x.exists() for x in (p,oldp,v12p))<=1,'duplicate task across stores')
            if oldp.exists():
                row=verify_result(i,s,js(oldp));check(row['status']!='REVIEW_REQUIRED','original accepted record no longer passes');rows.append(row)
            elif v12p.exists():
                r=js(v12p);check(r['continuation_manifest_sha256']==v12ch and 'recovery_attempts' not in r,'v1.2 record mismatch');row=verify_result(i,s,r);check(row['status']==r['review_status'],'saved v1.2 review status changed');rows.append(row)
            elif p.exists():
                r=js(p);check(r['continuation_manifest_sha256']==ch and 'recovery_attempts' in r and r.get('fit_python')==NEW_PYTHON and r.get('fit_packages')==EXPECTED_VERSIONS,'v1.4 record mismatch');row=verify_result(i,s,r);check(row['status']==r['review_status'],'saved v1.4 review status changed');rows.append(row)
            else:pending.append((i,s))
    check(len(rows)+len(pending)==807 and len(pending)<=59,'unexpected total/pending count')
    print('47.5I v1.4 | CPU | 807 SARIMA | v1 preserved:',len(old_hashes),'| v1.2 preserved:',len(v12hashes),'| pending:',len(pending),flush=True)
    if pending:
        os.environ.update(CESNET47_ARCHIVE=str(archive),CESNET47_REPORT_ROOT=str(ROOT),CESNET47B_A_DIR=str(h['A']))
        lib=runpy.run_path(str(CODE/BS),run_name='__475I_B__');axes={s:a.as_unit('ns') if hasattr(a,'as_unit') else a for s,a in lib['load_axes']().items()};data={i:{} for i in {i for i,s in pending}}
        with tarfile.open(archive,'r|gz') as tar:
            for m in tar:
                if not m.isfile():continue
                mt=lib['RE_DATA'].fullmatch(m.name.replace('\\','/').lstrip('./'))
                if not mt:continue
                s,si=mt.groups();i=int(si)
                if i not in data:continue
                check(s not in data[i],'duplicate data')
                with tar.extractfile(m) as f:data[i][s]=lib['read_one'](f,axes[s],s)[0]
        check(all(set(x)==set(SLOTS) for x in data.values()),'archive incomplete')
        for j,(i,s) in enumerate(pending,1):
            try:
                old=tr.loc[(i,s)];loc=data[i];slots=SLOTS[s];length=631*slots;train=loc[s][:length];cap=float(np.nanmax(train)*5);taus,rr,ww=references(i,s);hist=[];actual=[];naive=[]
                common,nshared=lib['complete_shared_days'](loc);dd,dw,_,_=lib['mase_denominators'](common)
                check(nshared==int(old.common_complete_train_days),'shared train days changed')
                for name,v in [('MASE_gun_egitim_payda',dd),('MASE_hafta_egitim_payda',dw)]:check(np.isclose(v,float(old[name]),atol=ATOL,rtol=RTOL,equal_nan=True),'MASE denominator changed')
                for t in taus:
                    day=int((t-FIRST)/pd.Timedelta(days=1));idx=day*slots;hist.append(loc[s][idx-length:idx]);a=loc['1_day'][day:day+7];actual.append(a);naive.append(loc['1_day'][day-7:day]);audit(loc[s][idx:idx+7*slots].reshape(7,slots).sum(1),a,'cross-scale actual')
                for name,a in [('gercek',actual),('Naive_7',naive)]:
                    a=np.asarray(a,float).reshape(-1,7);audit(a.ravel(),rr[name],name+' daily');audit(a.sum(1),ww[name],name+' weekly')
                method=recovery.get((i,s),'lbfgs');mi=200 if (i,s) in TARGETS else 35
                def attempt(m,k):
                    return original['isolated'](train,np.asarray(hist,float).reshape(-1,length),slots,SEASONS[s],cap,m,k,float(np_['timeout_each_sec'] if k==200 else lp['timeout_seconds']),float(np_['rss_limit_each_mb'] if k==200 else lp['rss_limit_mb']))
                r=recover(attempt,method,mi,lambda m,k:print('NONCONVERGENCE',i,s,m,k,flush=True))
                if (r['method'],r['maxiter'])!=(method,mi):print('OPTIMIZER_CHANGED_REVIEW',i,s,r['method'],r['maxiter'],flush=True)
                r.update(kurum_id=i,olcek=s,manifest_sha256=sha(mp),continuation_manifest_sha256=ch,fit_python=NEW_PYTHON,fit_packages=dict(EXPECTED_VERSIONS));row=verify_result(i,s,r);r['review_status']=row['status'];write(store/f'{i:03d}_{s}.json',r);rows.append(row)
                if row['status']=='REVIEW_REQUIRED':print('REVIEW',i,s,'| daily/weekly n_fail:',row['n_fail_daily'],row['n_fail_weekly'],'| max_abs:',row['max_abs_daily'],row['max_abs_weekly'],flush=True)
            except Exception as e:
                write(OUT/'47_05I_Last_Error.json',dict(kurum_id=i,olcek=s,error=repr(e),test_authorized=False));raise
            if j%10==0 or j==len(pending):print(f'{j}/{len(pending)} | {i} {s} {method}{mi} | {row["status"]}',flush=True)
    df=pd.DataFrame(rows);check(len(df)==807 and not df.duplicated(['kurum_id','olcek']).any() and df.n_day.sum()==31164 and df.n_week.sum()==4452 and df.status.isin(['REPLAY_PASS','REVIEW_REQUIRED']).sum()==765 and df.status.eq('FIT_ONLY_NO_VALIDATION').sum()==42,'final coverage')
    check(sha(mp)==continuation['original_manifest_sha256'] and sha(ep)==continuation['original_error_sha256'] and {str(p):sha(p) for p in sorted(oldstore.glob('*.json'))}==old_hashes and sha(v12cp)==v12ch and sha(v12error)==continuation['v12_error_sha256'] and {str(p):sha(p) for p in sorted(v12store.glob('*.json'))}==v12hashes,'legacy records changed')
    df.to_csv(OUT/'47_05I_v1_4_Tekrar_Uretim_Denetimi.tsv',sep='\t',index=False,encoding='utf-8-sig')
    summary=df.groupby('olcek').agg(n_fit=('kurum_id','size'),n_optimizer_changed=('optimizer_changed','sum'),n_strict_pass=('status',lambda x:x.eq('REPLAY_PASS').sum()),n_review=('status',lambda x:x.eq('REVIEW_REQUIRED').sum()),n_fit_only=('status',lambda x:x.eq('FIT_ONLY_NO_VALIDATION').sum()),n_day=('n_day','sum'),n_week=('n_week','sum'),n_fail_daily=('n_fail_daily','sum'),n_fail_weekly=('n_fail_weekly','sum'),max_abs_daily=('max_abs_daily','max'),max_abs_weekly=('max_abs_weekly','max'),max_scaled_abs_daily=('max_scaled_abs_daily','max'),max_scaled_abs_weekly=('max_scaled_abs_weekly','max'),reconstruction_max=('reconstruction_max','max')).reset_index()
    summary.to_csv(OUT/'47_05I_v1_4_Ozet.tsv',sep='\t',index=False,encoding='utf-8-sig')
    reviews=df[df.status.eq('REVIEW_REQUIRED')].copy();reviews.to_csv(OUT/'47_05I_v1_4_Review.tsv',sep='\t',index=False,encoding='utf-8-sig')
    impact=df.groupby('olcek').agg(macro_mae_ref_daily=('mae_ref_daily','mean'),macro_mae_new_daily=('mae_new_daily','mean'),macro_mae_delta_daily=('mae_delta_daily','mean'),max_abs_inst_mae_delta_daily=('mae_delta_daily',lambda x:x.abs().max()),macro_mae_ref_weekly=('mae_ref_weekly','mean'),macro_mae_new_weekly=('mae_new_weekly','mean'),macro_mae_delta_weekly=('mae_delta_weekly','mean'),max_abs_inst_mae_delta_weekly=('mae_delta_weekly',lambda x:x.abs().max())).reset_index()
    impact.to_csv(OUT/'47_05I_v1_4_MAE_Etkisi.tsv',sep='\t',index=False,encoding='utf-8-sig')
    files=[dict(path=str(p),sha256=sha(p),fit_python=NEW_PYTHON if p.parent==store else OLD_PYTHON) for p in sorted(list(oldstore.glob('*.json'))+list(v12store.glob('*.json'))+list(store.glob('*.json')))];check(len(files)==807,'model files count')
    status='ENV_TRANSITION_REVIEW_REQUIRED_NOT_AUTHORIZED'
    check(df.fit_python.eq(OLD_PYTHON).sum()==748 and df.fit_python.eq(NEW_PYTHON).sum()==59,'runtime provenance counts')
    print('=== FIT PYTHON PROVENANCE ===');print(df.groupby(['fit_python','status']).size().to_string())
    write(OUT/'47_05I_v1_4_Protokol.json',dict(status=status,manifest_sha256=ch,original_manifest_sha256=sha(mp),archive_sha256=ARCHIVE_SHA,models=807,original_models=92,v12_models=len(v12hashes),v14_models=59,environment_transition=environment,fit_python_counts={OLD_PYTHON:748,NEW_PYTHON:59},optimizer_changed=int(df.optimizer_changed.sum()),strict_pass=int(df.status.eq('REPLAY_PASS').sum()),review_required=len(reviews),fit_only=42,daily_predictions=31164,weekly_predictions=4452,model_inventory=files,test_targets_numerically_parsed=False,test_authorized=False))
    changed=df[df.optimizer_changed].copy();changed.to_csv(OUT/'47_05I_v1_4_Optimizer_Changes.tsv',sep='\t',index=False,encoding='utf-8-sig');print('=== OPTIMIZER CHANGES (NOT AUTHORIZED) ===');print(changed[['kurum_id','olcek','frozen_optimizer','frozen_maxiter','optimizer','maxiter','status','n_fail_daily','n_fail_weekly']].to_string(index=False))
    print('=== STRICT REPLAY STATUS ===');print(summary.to_string(index=False))
    print('=== MAE IMPACT (replay minus original) ===');print(impact.to_string(index=False))
    print('=== REVIEW TASKS (top 15 by daily max tolerance ratio) ===');print(reviews.sort_values('max_ratio_daily',ascending=False).head(15)[['kurum_id','olcek','n_fail_daily','n_fail_weekly','max_abs_daily','max_abs_weekly','max_ratio_daily','max_ratio_weekly','mae_delta_daily','mae_delta_weekly']].to_string(index=False))
    print('OUT:',OUT,'|',status,'| no historical test target numeric conversion')

def selftest():
    saved=dict(python=OLD_PYTHON,versions=dict(EXPECTED_VERSIONS),atol=ATOL,code_sha256='original',test_authorized=False)
    current=dict(saved,python=NEW_PYTHON)
    assert validate_environment_transition(saved,current)['current_python']==NEW_PYTHON
    for bad in [dict(current,python='3.13.19'),dict(current,atol=.01),dict(current,code_sha256='changed'),dict(current,versions=dict(EXPECTED_VERSIONS,numpy='2.5.0')),dict(current,test_authorized=True),dict(current,extra='changed')]:
        try:validate_environment_transition(saved,bad)
        except RuntimeError:pass
        else:raise AssertionError('unexpected environment/manifest change accepted')
    print('SELFTEST OK: explicit Python transition; all other manifest differences rejected')
    a=replay_stats([411301.4+0.003582],[411301.4],[400000.]);assert a['n_fail']==1 and a['max_ratio']>2.5
    b=replay_stats([1.0001],[1.],[2.]);assert b['n_fail']==0 and abs(b['mae_delta']+.0001)<1e-12
    assert replay_stats([],[],[])['max_abs'] is None
    for a,b,y in [([1],[1,2],[2]),([float('nan')],[1],[2]),([-1],[1],[2])]:
        try:replay_stats(a,b,y)
        except RuntimeError:pass
        else:raise AssertionError('invalid data accepted')
    def mock(m,k):
        if (m,k)==('lbfgs',35):raise RuntimeError('Traceback...\nRuntimeError: frozen optimizer did not converge')
        return dict(converged=True,method=m,maxiter=k)
    result=recover(mock,'lbfgs',35);assert result['maxiter']==200 and len(result['recovery_attempts'])==2
    def fatal(m,k):raise RuntimeError('worker RSS limit')
    try:recover(fatal,'lbfgs',35)
    except RuntimeError as e:assert str(e)=='worker RSS limit'
    else:raise AssertionError('fatal error swallowed')
    def second(m,k):
        if m=='lbfgs':raise RuntimeError('frozen optimizer did not converge')
        return dict(converged=True,method=m,maxiter=k)
    assert recover(second,'lbfgs',35)['method']=='bfgs'
    try:validate_attempts(result['recovery_attempts'],'lbfgs',35,'bfgs',200)
    except RuntimeError:pass
    else:raise AssertionError('bad winner accepted')
    print('SELFTEST OK: strict tolerance, MAE impact, exact convergence-only fallback, ordered attempts, fatal rejection')
if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    else:main()
