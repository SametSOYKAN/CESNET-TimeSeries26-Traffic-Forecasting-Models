# -*- coding: utf-8 -*-
"""47.5I diagnostic only. No changes to original replay manifest, error or models.
Run failed institution-scale using the existing 47.5I worker and original 47K/47N worker.
"""
from pathlib import Path
from datetime import datetime, timezone
import os, runpy, sys, tempfile, subprocess, tarfile, json, platform
import importlib.metadata as md
import numpy as np
import pandas as pd

BASE=Path('/content/drive/MyDrive/Colab Notebooks')
CODE=BASE/'06_Python_Kodları'
SOURCE=CODE/'47_05I_SARIMA_Dogrulama_Tekrar_Uretimi.py'
NS='47_04N_SARIMA_5_Yakinsama_Kurtarma_ve_Eslesik_Kapsam.py'

def compare(a,b,atol=1e-3,rtol=1e-9):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.shape!=b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise RuntimeError('Invalid comparison array')
    delta=a-b;limit=atol+rtol*np.abs(b);ratio=np.abs(delta)/limit
    return delta,limit,ratio

def main():
    x=runpy.run_path(str(SOURCE),run_name='__475I_DIAG__')
    check,sha,js,read=x['check'],x['sha'],x['js'],x['read']
    out=x['OUT'];mp=out/'47_05I_Manifest.json';ep=out/'47_05I_Last_Error.json'
    manifest_before=sha(mp);error_before=sha(ep);m=js(mp);e=js(ep);i=int(e['kurum_id']);s=str(e['olcek'])
    check(s in x['SLOTS'] and i in m['ids'],'invalid error task')
    check('daily replay mismatch' in e['error'],'diagnostic only for daily replay mismatch')
    check(m['code_sha256']==sha(SOURCE) and m['test_authorized'] is False,'original 47I code/manifest changed')
    versions={k:md.version(k) for k in m['versions']}
    check(versions==m['versions'] and platform.python_version()==m['python'],'environment changed; do not mix')
    check(m['atol']==x['ATOL'] and m['rtol']==x['RTOL'],'tolerance changed')
    h=runpy.run_path(str(CODE/x['HS']),run_name='__475I_DIAG_H__')
    check(sha(h['G'])==h['G_SHA']==m['candidate_sha256'],'candidate changed')
    check(sha(CODE/x['HS'])==m['source_47H_sha256'],'47H source changed')
    g=js(h['G']);check(g['status']=='PROPOSED_NOT_AUTHORIZED','test protocol status')
    for it in g['inventory']:check(sha(it['path'])==it['sha256'],'source changed '+it['path'])
    archive=h['ARCHIVE'];check(sha(archive)==x['ARCHIVE_SHA']==m['archive_sha256'],'archive changed')
    lp=js(x['L']/'SABIT_PROTOKOL.json');np_=js(x['N']/'47_04N_Sabit_Kurtarma_Protokolu.json')
    check(lp['source_47K_sha256']==sha(CODE/x['KS']) and lp['helper_47B_sha256']==sha(CODE/x['BS']),'original code changed')
    check(np_['original_manifest_sha256']==sha(x['L']/'SABIT_PROTOKOL.json'),'recovery source changed')
    trp=x['N']/'47_04N_Birlesik_egitim.tsv';check(sha(trp)==m['train_record_sha256'],'train record changed')
    old=read(trp).set_index(['kurum_id','olcek'],verify_integrity=True).loc[(i,s)]
    for p,expected in m['recovery_hashes'].items():check(sha(p)==expected,'recovery record changed')
    recovery=(i,s) in x['TARGETS'];method=js(x['N']/'optimizer_kayitlari'/f'kurum_{i:03d}_{s}.json')['winner_optimizer'] if recovery else 'lbfgs';mi=200 if recovery else 35
    timeout=float(np_['timeout_each_sec'] if recovery else lp['timeout_seconds']);rss=float(np_['rss_limit_each_mb'] if recovery else lp['rss_limit_mb'])
    existing=list((out/'models').glob('*.json'));before={str(p):sha(p) for p in existing};check(str(out/'models'/f'{i:03d}_{s}.json') not in before,'failed task already saved')
    print('FAILED TASK:',i,s,'| saved model records:',len(existing),'| optimizer:',method,mi,flush=True)
    print('ERROR:',e['error'],'| versions:',versions,flush=True)
    mask=read(h['A']/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv');mask['tau_utc']=pd.to_datetime(mask.tau_utc,utc=True)
    check(len(mask)==1484 and mask.kurum_id.nunique()==255,'mask changed')
    taus=sorted(mask.loc[mask.kurum_id.eq(i),'tau_utc'].tolist());check(len(taus)>0,'no reference weeks')
    check(all(pd.Timestamp('2025-07-01',tz='UTC')<=t and t+pd.Timedelta(days=7)<=pd.Timestamp('2025-10-09',tz='UTC') for t in taus),'validation range')
    rd,rw=h['prepare_refs'](mask,read(h['V']/'47_04V_Eslesik_Gunluk_Tahminler.tsv'),read(h['V']/'47_04V_Eslesik_Haftalik_Tahminler.tsv'))
    di=pd.MultiIndex.from_tuples([(i,t,s,j) for t in taus for j in range(1,8)],names=h['DKEY']);wi=pd.MultiIndex.from_tuples([(i,t,s) for t in taus],names=h['KEY']);rd=rd.reindex(di);rw=rw.reindex(wi)
    os.environ.update(CESNET47_ARCHIVE=str(archive),CESNET47_REPORT_ROOT=str(x['ROOT']),CESNET47B_A_DIR=str(h['A']))
    lib=runpy.run_path(str(CODE/x['BS']),run_name='__475I_DIAG_B__');axes={k:a.as_unit('ns') if hasattr(a,'as_unit') else a for k,a in lib['load_axes']().items()};loc={}
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            if not member.isfile():continue
            mt=lib['RE_DATA'].fullmatch(member.name.replace('\\','/').lstrip('./'))
            if not mt:continue
            k,si=mt.groups()
            if int(si)!=i:continue
            check(k not in loc,'duplicate institution scale')
            with tar.extractfile(member) as f:loc[k]=lib['read_one'](f,axes[k],k)[0]
    check(set(loc)==set(x['SLOTS']),'missing scale')
    slots=x['SLOTS'][s];season=x['SEASONS'][s];length=631*slots
    train=np.asarray(loc[s][:length],float);cap=5.*float(np.nanmax(train));hist=[];truth=[];naive=[]
    common,nshared=lib['complete_shared_days'](loc);dd,dw,_,_=lib['mase_denominators'](common)
    check(nshared==int(old.common_complete_train_days),'shared train days changed')
    for name,v in [('MASE_gun_egitim_payda',dd),('MASE_hafta_egitim_payda',dw)]:check(np.isclose(v,float(old[name]),atol=x['ATOL'],rtol=x['RTOL'],equal_nan=True),'MASE denominator changed')
    for t in taus:
        day=int((t-x['FIRST'])/pd.Timedelta(days=1));idx=day*slots;hist.append(loc[s][idx-length:idx]);a=loc['1_day'][day:day+7];truth.append(a);naive.append(loc['1_day'][day-7:day]);x['audit'](loc[s][idx:idx+7*slots].reshape(7,slots).sum(1),a,'actual scales')
    hist=np.asarray(hist,float).reshape(-1,length)
    for name,arr in [('gercek',truth),('Naive_7',naive)]:
        a=np.asarray(arr,float);x['audit'](a.ravel(),rd[name],name);x['audit'](a.sum(1),rw[name],name+' week')
    x['audit']([cap],[old.train_based_cap],'cap');check(np.isfinite(train).sum()==int(old.n_valid_train),'train count changed')
    # Same worker, twice; original code is left unmodified.
    r1=x['isolated'](train,hist,slots,season,cap,method,mi,timeout,rss)
    r2=x['isolated'](train,hist,slots,season,cap,method,mi,timeout,rss)
    check(r1['n_valid_differences']==int(old.n_valid_differences),'train difference count changed')
    # Independently execute the exact original worker implementation, with identical inputs.
    original=CODE/(NS if recovery else x['KS']);check(original.is_file(),'original worker missing')
    with tempfile.TemporaryDirectory(prefix='475i_diag_') as td:
        inp=Path(td)/'input.npz';res=Path(td)/'output.json'
        np.savez_compressed(inp,train=train,tau_histories=hist,season=season,slots=slots,cap=cap,maxiter=mi)
        cmd=[sys.executable,'-u',str(original),'--worker',str(inp),str(res)]+([method] if recovery else [])
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=timeout+10)
        check(p.returncode==0 and res.is_file(),'original worker failed: '+p.stderr[-2000:])
        raw=js(res)
    check(raw['converged'] and raw['durum']=='BASARILI','original worker not converged')
    rr=sorted(raw['tau_results'],key=lambda z:z['index']);check([z['index'] for z in rr]==list(range(len(taus))) and all(z['durum']=='BASARILI' for z in rr),'original worker predictions incomplete')
    pred=np.asarray([z['tahmin_gunluk_n_flows'] for z in rr],float)
    a=np.asarray(r1['predictions'],float);b=np.asarray(r2['predictions'],float);ref=rd.SARIMA.to_numpy().reshape(-1,7);wref=rw.SARIMA.to_numpy()
    # Compare the original saved 47N predictions with the 47V wide reference as well.
    nd=read(x['N']/'47_04N_Birlesik_gunluk.tsv');nw=read(x['N']/'47_04N_Birlesik_haftalik.tsv')
    old_refs=[]
    for df,keys,index,col in [(nd,h['DKEY'],di,'tahmin_gunluk_n_flows'),(nw,h['KEY'],wi,'tahmin_haftalik_n_flows')]:
        df['tau_utc']=pd.to_datetime(df.tau_utc,utc=True)
        df=df.loc[df.kurum_id.eq(i)&df.olcek.eq(s)&df.model.astype(str).str.startswith('SARIMA')]
        check(len(df)==len(index) and not df.duplicated(keys).any(),'47N reference keys')
        arr=df.set_index(keys).reindex(index)[col].to_numpy(float);check(np.isfinite(arr).all(),'47N reference missing');old_refs.append(arr)
    print('47N saved vs 47V daily max:',float(np.abs(old_refs[0]-ref.ravel()).max()),'| weekly max:',float(np.abs(old_refs[1]-wref).max()))
    variants={'47I_run1':a,'47I_run2':b,'original_worker':pred}
    table=[];details=[]
    for label,pv in variants.items():
        for target,actual,reference,index in [('GUN',pv.ravel(),ref.ravel(),di),('HAFTA',pv.sum(1),wref,wi)]:
            delta,limit,ratio=compare(actual,reference,x['ATOL'],x['RTOL']);j=int(np.argmax(ratio));table.append(dict(run=label,hedef=target,n=len(delta),n_fail=int((ratio>1).sum()),max_abs=float(np.abs(delta).max()),max_tol_ratio=float(ratio.max()),worst_key=str(index[j]),reference_at_worst=float(reference[j]),prediction_at_worst=float(actual[j]),allowed_at_worst=float(limit[j])))
            for k,key in enumerate(index):details.append(dict(run=label,hedef=target,key=str(key),reference=float(reference[k]),prediction=float(actual[k]),difference=float(delta[k]),allowed=float(limit[k]),tol_ratio=float(ratio[k])))
    print('=== REPLAY DIFFERENCES (original tolerance unchanged) ===');print(pd.DataFrame(table).to_string(index=False))
    print('47I repeat max abs:',float(np.abs(a-b).max()),'| original vs 47I max abs:',float(np.abs(a-pred).max()))
    print('AR parameters repeat:',r1['params'],r2['params'],'| original worker version:',raw.get('statsmodels'),'| original params (if recorded):',raw.get('ar_params'))
    print('Reconstruction max:',r1['reconstruction_max'],r2['reconstruction_max'])
    check(all(sha(p)==v for p,v in before.items()) and sha(mp)==manifest_before and sha(ep)==error_before and set(before)=={str(p) for p in (out/'models').glob('*.json')},'original records changed')
    dest=x['ROOT']/('47_05I_DIAGNOSTIC_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));dest.mkdir()
    pd.DataFrame(table).to_csv(dest/'summary.tsv',sep='\t',index=False);pd.DataFrame(details).to_csv(dest/'details.tsv',sep='\t',index=False)
    x['write'](dest/'diagnostic.json',dict(task=e,existing_models=len(existing),versions=versions,params1=r1['params'],params2=r2['params'],original_worker_sha256=sha(original),original_worker_statsmodels=raw.get('statsmodels'),original_worker_params=raw.get('ar_params'),source_47N_vs_47V_daily_max=float(np.abs(old_refs[0]-ref.ravel()).max()),source_47N_vs_47V_weekly_max=float(np.abs(old_refs[1]-wref).max()),repeat_max_abs=float(np.abs(a-b).max()),original_worker_max_abs=float(np.abs(a-pred).max()),summary=table,test_authorized=False))
    print('OUT:',dest,'| DIAGNOSTIC ONLY | old records unchanged | no test targets numerically parsed')

def selftest():
    d,l,r=compare([1.003582,1000000.0005],[1,1000000]);assert r[0]>1 and r[1]<1
    try:compare([1],[1,2])
    except RuntimeError:pass
    else:raise AssertionError('shape failure not detected')
    print('SELFTEST OK: original tolerance, relative component, shape rejection')

if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    else:main()
