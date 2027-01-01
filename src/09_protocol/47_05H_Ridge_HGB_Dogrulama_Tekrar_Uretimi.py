# -*- coding: utf-8 -*-
"""47.5H: frozen original Ridge/HGB validation replay, CPU, resumable by institution.
No historical test target numeric conversion. No test authorization. Only trusted local joblib artifacts.
"""
from pathlib import Path
import hashlib, json, os, platform, runpy, tarfile, time
import importlib.metadata as md
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
BASE=Path('/content/drive/MyDrive/Colab Notebooks')
ROOT=BASE/'03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'
CODE=BASE/'06_Python_Kodları'
G=ROOT/'47_05G_TEST_ONCESI_PROTOKOL_ADAYI_20261125T231047_069338Z/47_05G_Protokol_Adayi.json'
G_SHA='b80d6d6035d44213315d5075cc833cee7825bbd157b82d91e637b8b62237d64c'
A=ROOT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z'
B=ROOT/'47_04B_RIDGE_PILOT_20261114T021438_189254Z'
H=ROOT/'47_04H_HGB_270_TAM_RESUME'
V=ROOT/'47_04V_ALTI_MODEL_ESLESIK_20261125T212354_730197Z'
Y=ROOT/'47_04Y_ORTAK_TRAIN_PENCERE_20261125T220516_037942Z'
OUT=ROOT/'47_05H_RIDGE_HGB_VALIDATION_REPLAY_RESUME'
ARCHIVE=BASE/'CESNET-TimeSeries26/institutions.tar.gz'
SCALES=('10_minutes','1_hour','1_day'); MODELS=('Ridge','HGB')
ATOL=1e-3; RTOL=1e-9
KEY=['kurum_id','tau_utc','olcek']; DKEY=KEY+['gun_ufku']
FIRST=pd.Timestamp('2023-10-09T00:00:00Z')
def check(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return pd.read_csv(p,sep='\t',encoding='utf-8-sig')
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write_json(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8');tmp.replace(p)
def audit_values(actual,ref,label,atol=ATOL,rtol=RTOL):
    a=np.asarray(actual,dtype=float);b=np.asarray(ref,dtype=float)
    check(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),label+' nonfinite/shape')
    delta=np.abs(a-b);ok=delta<=atol+rtol*np.abs(b)
    if not ok.all():
        ix=np.flatnonzero(~ok)[0];raise RuntimeError(f'{label}: {int((~ok).sum())} mismatch; first {a.flat[ix]} vs {b.flat[ix]}; max delta {delta.max()}')
    return dict(n=int(a.size),max_abs=float(delta.max()) if a.size else None,mean_abs=float(delta.mean()) if a.size else None)
def prepare_refs(mask,day,week):
    for df,keys,horizon in [(day,DKEY,7),(week,KEY,1)]:
        df['tau_utc']=pd.to_datetime(df.tau_utc,utc=True)
        expected=mask[['kurum_id','tau_utc']].merge(pd.DataFrame({'olcek':SCALES}),how='cross')
        if horizon==7:expected=expected.merge(pd.DataFrame({'gun_ufku':range(1,8)}),how='cross')
        check(not df.duplicated(keys).any() and len(df)==len(expected),'reference duplicate/count')
        check(df[keys].merge(expected,on=keys,how='outer',indicator=True)._merge.eq('both').all(),'reference keys')
        for c in ['gercek','Naive_7',*MODELS]:check(np.isfinite(df[c]).all() and df[c].ge(0).all(),'invalid reference '+c)
    return day.set_index(DKEY).sort_index(),week.set_index(KEY).sort_index()
def fit_task(i,s,local,taus,refs,train,lib,hgb):
    r=refs[0];w=refs[1];y=local[s];per=lib['SPDAY'][s]
    truth=np.asarray([local['1_day'][int((t-FIRST)/pd.Timedelta(days=1)):int((t-FIRST)/pd.Timedelta(days=1))+7] for t in taus],float).reshape(-1,7)
    naive=np.asarray([local['1_day'][int((t-FIRST)/pd.Timedelta(days=1))-7:int((t-FIRST)/pd.Timedelta(days=1))] for t in taus],float).reshape(-1,7)
    di=pd.MultiIndex.from_tuples([(i,t,s,d) for t in taus for d in range(1,8)],names=DKEY)
    wi=pd.MultiIndex.from_tuples([(i,t,s) for t in taus],names=KEY)
    rd=r.reindex(di);rw=w.reindex(wi)
    for t,actual in zip(taus,truth):
        j=int((t-FIRST)/pd.Timedelta(days=1))*per
        audit_values(y[j:j+7*per].reshape(7,per).sum(1),actual,'cross-scale actual',1e-6,0)
    if taus:
        for c,arr in [('gercek',truth),('Naive_7',naive)]:
            audit_values(arr.ravel(),rd[c],c+' daily',1e-6,0);audit_values(arr.sum(1),rw[c],c+' weekly',1e-6,0)
    artifacts={};rows=[]
    for kind in MODELS:
        if kind=='Ridge':m,cap,meta=lib['train_one'](y,s)
        else:m,cap,meta=hgb['fit_hgb'](y,s,lib)
        old=train[kind].loc[(i,s)]
        check(int(meta['egitim_ornek'])==int(old.egitim_ornek),f'{i}/{s}/{kind} train count mismatch')
        audit_values([cap],[old.sinir_sadece_egitimden],f'{i}/{s}/{kind} cap',1e-6,1e-12)
        if kind=='HGB':check(int(meta['gercek_iter'])==int(old.gercek_iter),'HGB iteration mismatch')
        if taus:
            if kind=='Ridge':p=np.stack([lib['forecast'](m,y,s,t,cap)[0] for t in taus])
            else:p=hgb['forecast_many'](m,y,s,taus,cap,lib)[0]
            daily=audit_values(p.ravel(),rd[kind],f'{i}/{s}/{kind} daily')
            weekly=audit_values(p.sum(1),rw[kind],f'{i}/{s}/{kind} weekly')
        else:daily=weekly=dict(n=0,max_abs=None,mean_abs=None)
        artifacts[kind]={'estimator':m,'cap':float(cap),'train_rows':int(meta['egitim_ornek'])}
        rows.append(dict(kurum_id=i,olcek=s,model=kind,status='REPLAY_PASS' if taus else 'FIT_ONLY_NO_VALIDATION',n_weeks=len(taus),n_day=daily['n'],n_week=weekly['n'],max_abs_daily=daily['max_abs'],mean_abs_daily=daily['mean_abs'],max_abs_weekly=weekly['max_abs'],mean_abs_weekly=weekly['mean_abs'],train_rows=int(meta['egitim_ornek'])))
    return artifacts,rows

def main():
    check(sha(G)==G_SHA,'47G candidate changed');g=js(G);check(g['status']=='PROPOSED_NOT_AUTHORIZED','unexpected candidate status')
    for item in g['inventory']:check(sha(item['path'])==item['sha256'],'47G source changed: '+item['path'])
    am=g['archive_metadata'];check(str(ARCHIVE)==am['path'] and ARCHIVE.stat().st_size==am['bytes'] and ARCHIVE.stat().st_mtime_ns==am['mtime_ns'],'archive metadata changed; review before proceeding')
    versions={x:md.version(x) for x in ['numpy','pandas','scipy','scikit-learn','joblib','threadpoolctl']}
    ids=sorted(map(int,js(Y/'47_04Y_Protokol.json')['train_ids']));check(len(set(ids))==269 and 281 not in ids,'candidate IDs')
    mask=read(A/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv');mask['tau_utc']=pd.to_datetime(mask.tau_utc,utc=True);check(len(mask)==1484 and mask.kurum_id.nunique()==255 and set(mask.kurum_id)<=set(ids) and not mask.duplicated(['kurum_id','tau_utc']).any(),'mask changed')
    check(((mask.tau_utc>=pd.Timestamp('2025-07-01',tz='UTC'))&(mask.tau_utc+pd.Timedelta(days=7)<=pd.Timestamp('2025-10-09',tz='UTC'))).all(),'validation outside pretest')
    refs=prepare_refs(mask,read(V/'47_04V_Eslesik_Gunluk_Tahminler.tsv'),read(V/'47_04V_Eslesik_Haftalik_Tahminler.tsv'))
    trainpaths={'Ridge':B/'47_04B_Egitim_Kayitlari.tsv','HGB':H/'47_04H_Egitim_Kayitlari.tsv'}
    train={k:read(p).set_index(['kurum_id','olcek'],verify_integrity=True) for k,p in trainpaths.items()}
    for k,df in train.items():check(len(df)==810 and set(df.index.get_level_values(0))>=set(ids),'training record incomplete '+k)
    os.environ.update(CESNET47_ARCHIVE=str(ARCHIVE),CESNET47_REPORT_ROOT=str(ROOT),CESNET47B_A_DIR=str(A),CESNET47G_A_DIR=str(A))
    lib=runpy.run_path(str(CODE/'47_04B_Ridge_Tek_Tau_Pilot.py'),run_name='__47H_REPLAY_RIDGE__')
    hgb=runpy.run_path(str(CODE/'47_04G_HGB_Yerel_Tek_Tau_Teknik_Pilot.py'),run_name='__47H_REPLAY_HGB__')
    hp=js(H/'PROTOKOL_SABIT.json');check(hgb['HGB_OPTIONS']==hp['hyperparametre'],'HGB hyperparameters mismatch')
    # Hash entire archive as opaque bytes: no numerical target conversion, not proof of historical archive identity.
    archive_sha=sha(ARCHIVE);check(ARCHIVE.stat().st_size==am['bytes'] and ARCHIVE.stat().st_mtime_ns==am['mtime_ns'],'archive changed while hashing')
    manifest=dict(candidate_sha256=G_SHA,archive_sha256=archive_sha,archive_metadata=am,code_sha256=sha(__file__),versions=versions,python=platform.python_version(),train_record_sha256={k:sha(p) for k,p in trainpaths.items()},ids=ids,atol=ATOL,rtol=RTOL,thread_limit=1,test_authorized=False)
    OUT.mkdir(exist_ok=True);store=OUT/'models';store.mkdir(exist_ok=True);mp=OUT/'47_05H_Manifest.json'
    if mp.exists():check(js(mp)==manifest,'resume manifest differs; do not mix runs')
    else:write_json(mp,manifest)
    groups={int(i):sorted(g.tau_utc.tolist()) for i,g in mask.groupby('kurum_id')};results=[];pending=[]
    for i in ids:
        cp=store/f'{i}.joblib';receipt=store/f'{i}.json'
        if receipt.exists():
            r=js(receipt);check(cp.is_file() and sha(cp)==r['sha256'] and r['kurum_id']==i and len(r['rows'])==6,'saved bundle mismatch '+str(i));results+=r['rows']
        else:pending.append(i)
    print('47.5H | CPU | 269 institutions / 1614 models | validation only | pending:',len(pending),flush=True)
    print('Archive SHA256:',archive_sha,flush=True)
    if pending:
        axes={s:a.as_unit('ns') if hasattr(a,'as_unit') else a for s,a in lib['load_axes']().items()};data={i:{} for i in pending}
        with tarfile.open(ARCHIVE,'r|gz') as tar:
            for m in tar:
                if not m.isfile():continue
                mt=lib['RE_DATA'].fullmatch(m.name.replace('\\','/').lstrip('./'))
                if not mt:continue
                s,si=mt.groups();i=int(si)
                if i not in data:continue
                check(s not in data[i],'duplicate institution/scale')
                with tar.extractfile(m) as f:data[i][s]=lib['read_one'](f,axes[s],s)[0]
        check(all(set(x)==set(SCALES) for x in data.values()),'archive incomplete')
        with threadpool_limits(limits=1):
            for j,i in enumerate(pending,1):
                local=data.pop(i);bundle={};rows=[];start=time.perf_counter()
                try:
                    daily_train,nshared=lib['complete_shared_days'](local)
                    dd,dw,_,_=lib['mase_denominators'](daily_train)
                    for k,tab in train.items():
                        for s in SCALES:
                            old=tab.loc[(i,s)]
                            check(int(old.ortak_tam_egitim_gun)==nshared,'shared train days changed')
                            for name,val in [('MASE_gun_egitim_payda',dd),('MASE_hafta_egitim_payda',dw)]:
                                check(np.isclose(float(old[name]),val,rtol=RTOL,atol=ATOL,equal_nan=True),'train denominator changed: '+name)
                    for s in SCALES:
                        bundle[s],rs=fit_task(i,s,local,groups.get(i,[]),refs,train,lib,hgb);rows+=rs
                    cp=store/f'{i}.joblib';tmp=store/f'{i}.joblib.tmp';joblib.dump(dict(kurum_id=i,models=bundle,train_denominators={'daily':dd,'weekly':dw},manifest_sha256=sha(mp)),tmp,compress=3);tmp.replace(cp)
                    write_json(store/f'{i}.json',dict(kurum_id=i,sha256=sha(cp),rows=rows));results+=rows
                except Exception as e:
                    write_json(OUT/'47_05H_Last_Error.json',dict(kurum_id=i,error=repr(e),test_authorized=False));raise
                if j%10==0 or j==len(pending):print(f'{j}/{len(pending)} new institutions | last {i} | {time.perf_counter()-start:.2f}s',flush=True)
    df=pd.DataFrame(results);check(len(df)==1614 and not df.duplicated(['kurum_id','olcek','model']).any(),'fit count')
    check((df.status=='REPLAY_PASS').sum()==1530 and (df.status=='FIT_ONLY_NO_VALIDATION').sum()==84,'replay counts')
    check(df.n_day.sum()==62328 and df.n_week.sum()==8904,'prediction count')
    df.to_csv(OUT/'47_05H_Tekrar_Uretim_Denetimi.tsv',sep='\t',index=False,encoding='utf-8-sig')
    summary=df.groupby(['olcek','model'],as_index=False).agg(n_fit=('kurum_id','size'),n_replayed=('status',lambda x:(x=='REPLAY_PASS').sum()),n_day=('n_day','sum'),n_week=('n_week','sum'),max_abs_daily=('max_abs_daily','max'),max_abs_weekly=('max_abs_weekly','max'))
    summary.to_csv(OUT/'47_05H_Ozet.tsv',sep='\t',index=False,encoding='utf-8-sig')
    write_json(OUT/'47_05H_Protokol.json',dict(status='COMPLETE_RIDGE_HGB_ONLY',manifest_sha256=sha(mp),models=1614,replayed=1530,fit_only=84,daily_predictions=62328,weekly_predictions=8904,archive_sha256=archive_sha,test_targets_numerically_parsed=False,test_authorized=False))
    print(summary.to_string(index=False));print('OUT:',OUT,'| COMPLETE_RIDGE_HGB_ONLY | no historical test target numeric conversion')

def selftest():
    from sklearn.linear_model import Ridge
    import tempfile
    audit_values([1.,1000000.0001],[1.,1000000.],'within tolerance')
    try:audit_values([1.,4.],[1.,2.],'bad')
    except RuntimeError:pass
    else:raise AssertionError('bad replay accepted')
    t=pd.Timestamp('2025-07-07',tz='UTC');mask=pd.DataFrame({'kurum_id':[1],'tau_utc':[t]});d=mask.merge(pd.DataFrame({'olcek':SCALES}),how='cross').merge(pd.DataFrame({'gun_ufku':range(1,8)}),how='cross');w=d[KEY].drop_duplicates().copy()
    for f in [d,w]:
        for c in ['gercek','Naive_7',*MODELS]:f[c]=1.
    prepare_refs(mask,d.copy(),w.copy())
    try:prepare_refs(mask,d.iloc[:-1].copy(),w.copy())
    except RuntimeError:pass
    else:raise AssertionError('missing key accepted')
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'model.joblib';m=Ridge().fit([[0.],[1.],[2.]],[0.,1.,2.]);joblib.dump(m,p,compress=3);audit_values(joblib.load(p).predict([[1.]]),m.predict([[1.]]),'joblib');assert len(sha(p))==64
    print('SELFTEST OK: tolerance, exact key coverage, missing-key rejection, Ridge serialization')
if __name__=='__main__':
    if os.getenv('CESNET475H_SELF_TEST')=='1':selftest()
    else:main()
