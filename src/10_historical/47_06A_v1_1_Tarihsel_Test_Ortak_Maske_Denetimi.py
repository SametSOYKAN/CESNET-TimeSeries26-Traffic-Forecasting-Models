# -*- coding: utf-8 -*-
"""47.6A: frozen historical-test eligibility, no model prediction, fit or scoring."""
from pathlib import Path
import hashlib, json, os, platform, re, tarfile, sys, io
from datetime import datetime, timezone
import numpy as np
import pandas as pd
BASE=Path('/content/drive/MyDrive/Colab Notebooks')
ROOT=BASE/'03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'
FROZEN=ROOT/'47_05K_NIHAI_TARIHSEL_TEST_PROTOKOLU/47_05K_Nihai_Protokol.json'
FSHA='59fc83d2bdd5a1266c484fddefa85075125db44b8931078514aa8f842e2888d2'
ASHA='1e0e75747068f7a526e4574ea3e4bb177ccd3d516de3ce6134095fa0696dc8b6'
ARCHIVE=BASE/'CESNET-TimeSeries26/institutions.tar.gz'
FIRST=pd.Timestamp('2023-10-09T00:00:00Z'); TEST=pd.Timestamp('2025-10-09T00:00:00Z')
PER={'10_minutes':144,'1_hour':24,'1_day':1}; SEASON={'10_minutes':144,'1_hour':24,'1_day':7}
NS=86400000000000; TRAIN=631; H=7
DECISION='RUN_FROZEN_HISTORICAL_TEST_MASK'
MASK_POLICY='Both prior 7 and target 7 calendar days complete at all three scales and daily aggregates agree (absolute tolerance 1e-6, rtol 0); for each scale additionally trailing 631 days >=85% finite, final seasonal lag (144,24,7) complete, for SARIMA; exclude only by common data rules, not model error; report reason and counts before forecasts'
END_POLICY='last common calendar day of three UTC axes; only full Monday-Sunday weeks within test; no error-based date selection'
def check(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(df,p):df.to_csv(p,sep='\t',index=False,encoding='utf-8-sig')
def load_frozen():
    check(sha(FROZEN)==FSHA,'47.5K frozen protocol hash mismatch')
    f=js(FROZEN);p=f['policy'];ids=sorted(map(int,p['candidate_ids']))
    check(f['status']=='FROZEN_PROTOCOL_NO_TEST_RUN' and f['test_authorized'] is False and f['requires_explicit_test_execution'] is True,'protocol state')
    check(f['archive_sha256']==ASHA and len(set(ids))==269 and 281 not in ids,'archive/cohort mismatch')
    check(p['mask']==MASK_POLICY and p['test_end_rule']==END_POLICY and p['test_start']=='2025-10-09T00:00:00Z' and p['train_start']=='2023-10-09T00:00:00Z' and p['train_end_exclusive']=='2025-07-01T00:00:00Z','frozen mask policy mismatch')
    check(len(p['main_panel'])==18 and len(p['daily_control_panel'])==9 and len(set(p['validation_ids']))==255 and set(p['validation_ids'])<=set(ids),'panel/cohort mismatch')
    check(p['no_test_based_tuning'] is True and p['no_profile_selection'] is True and p['historical_test_blind'] is False,'policy flags')
    inv=f['inventory'];check(len(inv)==2118 and len({r['path'] for r in inv})==2118,'inventory count')
    for j,r in enumerate(inv,1):
        x=Path(r['path']);check(x.is_file() and x.stat().st_size==r['bytes'] and sha(x)==r['sha256'],'frozen inventory mismatch: '+str(x))
        if j%300==0:print('Frozen inventory:',j,'/2118',flush=True)
    check(any(r['path']==str(ARCHIVE) and r['sha256']==ASHA for r in inv),'archive not in inventory')
    print('Frozen protocol and 2118 inventory hashes verified',flush=True)
    return f,ids

def axes_from_archive():
    axes={}
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for m in tar:
            if not m.isfile():continue
            n=m.name.replace('\\','/').lstrip('./');match=re.fullmatch(r'institutions/times/times_(10_minutes|1_hour|1_day)\.csv',n)
            if not match:continue
            s=match[1];check(s not in axes,'duplicate axis')
            with tar.extractfile(m) as stream:df=pd.read_csv(io.BytesIO(stream.read()),usecols=['id_time','time'])
            idx=pd.to_numeric(df.id_time,errors='coerce').to_numpy(float);check(np.array_equal(idx,np.arange(len(idx))),'axis id mismatch '+s)
            a=pd.DatetimeIndex(pd.to_datetime(df.time,utc=True,errors='raise')).as_unit('ns');check(a.notna().all() and a.is_unique and a.is_monotonic_increasing,'bad axis '+s);axes[s]=a
            if len(axes)==3:break
    check(set(axes)==set(PER),'missing time axes');return axes

def calendar(axes):
    common=set.intersection(*(set(a.normalize()) for a in axes.values()))
    check(bool(common),'no common calendar day');last=max(common);n=int((last-FIRST)/pd.Timedelta(days=1))+1
    check(n>731,'no historical test dates')
    dates=pd.date_range(FIRST,periods=n,freq='D');origins=np.array([j for j,t in enumerate(dates) if t>=TEST and t.weekday()==0 and j+H<=n],dtype=int)
    check(len(origins)>0,'no full historical test weeks');return last,n,dates,origins

def dense(stream,axis,s,n):
    raw=pd.read_csv(stream,usecols=['id_time','n_flows'],dtype=str)
    idx=pd.to_numeric(raw.id_time,errors='coerce').to_numpy(float)
    good=np.isfinite(idx)&(idx>=0)&(idx<len(axis))&(idx==np.floor(idx))
    slot=axis.asi8[idx[good].astype(np.int64)]//(NS//PER[s])-FIRST.value//(NS//PER[s]);inside=(slot>=0)&(slot<n*PER[s]);slot=slot[inside]
    y=pd.to_numeric(pd.Series(raw.loc[good,'n_flows'].to_numpy()[inside]),errors='coerce').to_numpy(float)
    valid=np.isfinite(y)&(y>=0)&(y==np.floor(y))&(y<=9e15)&(~pd.Index(slot).duplicated(keep=False))
    a=np.full(n*PER[s],np.nan);a[slot[valid]]=y[valid];return a

def summarize(a,s,n,origins):
    p=PER[s];a=np.asarray(a,float);check(a.size==n*p,'array size')
    days=a.reshape(n,p);full=np.isfinite(days).all(1);sums=np.where(full,days.sum(1),np.nan)
    finite=np.r_[0,np.cumsum(np.isfinite(a),dtype=np.int64)]
    end=origins*p;start=end-TRAIN*p;check((start>=0).all(),'insufficient trailing history')
    cov=(finite[end]-finite[start])/(TRAIN*p);lag=(finite[end]-finite[end-SEASON[s]])==SEASON[s]
    return dict(full=full,sums=sums,coverage=cov,season_complete=lag)

def evaluate(i,records,origins,dates):
    full=np.logical_and.reduce([records[s]['full'] for s in PER]);daily=records['1_day']['sums']
    agree=full.copy()
    for s in ('10_minutes','1_hour'):agree&=np.isclose(records[s]['sums'],daily,rtol=0,atol=1e-6,equal_nan=False)
    rows=[]
    for j,t in enumerate(origins):
        hist=bool(full[t-H:t].all());future=bool(full[t:t+H].all());ha=bool(agree[t-H:t].all());fa=bool(agree[t:t+H].all());cov=all(records[s]['coverage'][j]>=.85 for s in PER);lag=all(records[s]['season_complete'][j] for s in PER)
        reason='ELIGIBLE' if hist and future and ha and fa and cov and lag else ('HISTORY_INCOMPLETE' if not hist else 'TARGET_INCOMPLETE' if not future else 'HISTORY_AGGREGATE_MISMATCH' if not ha else 'TARGET_AGGREGATE_MISMATCH' if not fa else 'SARIMA_TRAILING_COVERAGE' if not cov else 'SARIMA_SEASONAL_LAG')
        rows.append(dict(kurum_id=i,tau_utc=str(dates[t]),tau_day=int(t),history_complete=hist,target_complete=future,history_agree=ha,target_agree=fa,sarima_coverage_ok=cov,sarima_lag_ok=lag,**{f'coverage631_{s}':float(records[s]['coverage'][j]) for s in PER},**{f'lag_complete_{s}':bool(records[s]['season_complete'][j]) for s in PER},ortak_maske=reason=='ELIGIBLE',primary_reason=reason))
    return rows

def main():
    check(os.environ.get('CESNET476A_DECISION')==DECISION,'Explicit historical test mask execution required')
    f,ids=load_frozen();axes=axes_from_archive();last,n,dates,origins=calendar(axes)
    print('47.6A | frozen eligibility only | 269 candidate institutions | CPU | no forecasts/training/scoring',flush=True)
    print('UTC axes:',{s:(len(a),str(a[0]),str(a[-1])) for s,a in axes.items()},flush=True)
    print('Test start:',TEST,'| last common calendar day:',last,'| candidate Mondays:',len(origins),flush=True)
    print('First/last origin:',dates[origins[0]],dates[origins[-1]],flush=True)
    records={i:{} for i in ids};seen=set()
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for m in tar:
            if not m.isfile():continue
            z=re.fullmatch(r'institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv',m.name.replace('\\','/').lstrip('./'))
            if not z:continue
            s,i=z[1],int(z[2])
            if i not in records:continue
            check((i,s) not in seen,'duplicate institution-scale file');seen.add((i,s))
            with tar.extractfile(m) as stream:records[i][s]=summarize(dense(io.BytesIO(stream.read()),axes[s],s,n),s,n,origins)
            if len(seen)%90==0:print('Institution-scale files:',len(seen),'/807',flush=True)
    check(seen=={(i,s) for i in ids for s in PER},'missing institution-scale files')
    rows=pd.DataFrame([r for i in ids for r in evaluate(i,records[i],origins,dates)]).sort_values(['kurum_id','tau_day']).reset_index(drop=True)
    check(len(rows)==269*len(origins) and not rows.duplicated(['kurum_id','tau_utc']).any(),'candidate grid mismatch')
    mask=rows.loc[rows.ortak_maske,['kurum_id','tau_utc','tau_day','ortak_maske']].copy()
    byweek=rows.groupby('tau_utc',sort=True).agg(n_candidate=('kurum_id','size'),n_eligible=('ortak_maske','sum')).reset_index();byweek['n_excluded']=byweek.n_candidate-byweek.n_eligible
    byid=rows.groupby('kurum_id').agg(n_candidate=('tau_utc','size'),n_eligible=('ortak_maske','sum')).reset_index();byid['validation_eligible']=byid.kurum_id.isin(f['policy']['validation_ids']);byid['test_eligible']=byid.n_eligible.gt(0)
    coverage=byid.groupby(['validation_eligible','test_eligible']).size().rename('n_kurum').reset_index()
    reasons=rows.groupby('primary_reason').size().rename('n_kurum_hafta').reset_index()
    flags=pd.DataFrame([{'criterion':c,'n_failed':int((~rows[c]).sum())} for c in ['history_complete','target_complete','history_agree','target_agree','sarima_coverage_ok','sarima_lag_ok']])
    out=ROOT/('47_06A_TARIHSEL_TEST_ORTAK_MASKE_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir(exist_ok=False)
    files={'47_06A_Aday_Kurum_Haftalar.tsv':rows,'47_06A_Ortak_Uygun_Kurum_Haftalar.tsv':mask,'47_06A_Hafta_Kapsami.tsv':byweek,'47_06A_Kurum_Kapsami.tsv':byid,'47_06A_Validation_Test_Kurum_Kapsami.tsv':coverage,'47_06A_Dislanma_Nedenleri.tsv':reasons,'47_06A_Kriter_Basarisizliklari.tsv':flags}
    for name,df in files.items():write(df,out/name)
    proto=dict(status='MASK_COMPLETE' if len(mask) else 'MASK_EMPTY_STOP',frozen_protocol_sha256=FSHA,archive_sha256=ASHA,code_sha256=sha(__file__),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,test_targets_numerically_parsed=True,test_targets_use='eligibility and aggregate consistency only; no predictions or errors; no raw target values exported',training=False,forecasting=False,scoring=False,mask_policy=MASK_POLICY,test_start=str(TEST),last_common_day=str(last),test_end_exclusive=str(last+pd.Timedelta(days=1)),candidate_ids=ids,candidate_origins=[str(dates[t]) for t in origins],n_candidate_weeks=len(rows),n_eligible_weeks=len(mask),n_eligible_days=7*len(mask),n_eligible_institutions=int(mask.kurum_id.nunique()),n_common_validation_test=int((byid.validation_eligible&byid.test_eligible).sum()),files={name:sha(out/name) for name in files})
    (out/'47_06A_Protokol.json').write_text(json.dumps(proto,ensure_ascii=False,indent=2),encoding='utf8')
    for title,df in [('WEEK COVERAGE',byweek),('EXCLUSION REASONS (exclusive)',reasons),('CRITERION FAILURES (overlap)',flags),('VALIDATION/TEST INSTITUTION OVERLAP',coverage)]:print('\n=== '+title+' ===\n'+df.to_string(index=False),flush=True)
    print('CANDIDATE:',len(rows),'| ELIGIBLE WEEKS:',len(mask),'| ELIGIBLE DAYS:',7*len(mask),'| INSTITUTIONS:',mask.kurum_id.nunique(),'| common validation/test:',proto['n_common_validation_test'])
    print('MASK SHA256:',proto['files']['47_06A_Ortak_Uygun_Kurum_Haftalar.tsv']);print('Protocol SHA256:',sha(out/'47_06A_Protokol.json'));print('OUT:',out,'|',proto['status'],'| historical test targets parsed only for eligibility | no fit/predict/score')

def selftest():
    import io
    n=760;dates=pd.date_range(FIRST,periods=n,freq='D');origins=np.array([735,742,749]);rec={}
    for s,p in PER.items():rec[s]=summarize(np.full(n*p,144/p),s,n,origins)
    assert all(r['ortak_maske'] for r in evaluate(1,rec,origins,dates))
    a=np.full(n*144,1.);a[735*144]=np.nan;bad=dict(rec);bad['10_minutes']=summarize(a,'10_minutes',n,origins);r=evaluate(1,bad,origins,dates);assert r[0]['primary_reason']=='TARGET_INCOMPLETE' and r[1]['primary_reason']=='HISTORY_INCOMPLETE'
    a=np.full(n*144,1.);a[735*144]=2;bad['10_minutes']=summarize(a,'10_minutes',n,origins);assert evaluate(1,bad,origins,dates)[0]['primary_reason']=='TARGET_AGGREGATE_MISMATCH'
    a=np.full(n*144,1.);a[200*144:400*144]=np.nan;bad['10_minutes']=summarize(a,'10_minutes',n,origins);assert evaluate(1,bad,origins,dates)[0]['primary_reason']=='SARIMA_TRAILING_COVERAGE'
    # Two distinct timestamps in one floor slot invalidate both observations.
    axis=pd.DatetimeIndex([FIRST,FIRST+pd.Timedelta(minutes=1),FIRST+pd.Timedelta(minutes=10)]).as_unit('ns');x=dense(io.StringIO('id_time,n_flows\n0,1\n1,2\n2,3\n'),axis,'10_minutes',1);assert np.isnan(x[0]) and x[1]==3
    ax={s:dates for s in PER};last,nn,_,oo=calendar(ax);assert nn==n and all(dates[t].weekday()==0 and dates[t]>=TEST and t+7<=n for t in oo)
    # Regression: actual tarfile streaming archive, both CSV reading paths.
    import tempfile
    global ARCHIVE
    old_archive=ARCHIVE
    with tempfile.TemporaryDirectory() as td:
        ARCHIVE=Path(td)/'synthetic.tar.gz'
        try:
            with tarfile.open(ARCHIVE,'w:gz') as tar:
                for scale,step in PER.items():
                    d=pd.date_range(FIRST,periods=2*step,freq=pd.Timedelta(days=1)/step)
                    raw=pd.DataFrame({'id_time':range(len(d)),'time':d.astype(str)}).to_csv(index=False).encode()
                    item=tarfile.TarInfo(f'institutions/times/times_{scale}.csv');item.size=len(raw);tar.addfile(item,io.BytesIO(raw))
                    raw=pd.DataFrame({'id_time':range(len(d)),'n_flows':[144//step]*len(d)}).to_csv(index=False).encode()
                    item=tarfile.TarInfo(f'institutions/agg_{scale}/1.csv');item.size=len(raw);tar.addfile(item,io.BytesIO(raw))
            axes=axes_from_archive(); assert set(axes)==set(PER)
            seen=set()
            with tarfile.open(ARCHIVE,'r|gz') as tar:
                for m in tar:
                    z=re.fullmatch(r'institutions/agg_(10_minutes|1_hour|1_day)/1\.csv',m.name)
                    if not z:continue
                    scale=z[1]
                    with tar.extractfile(m) as stream:
                        a=dense(io.BytesIO(stream.read()),axes[scale],scale,2)
                    assert len(a)==2*PER[scale] and np.all(a.reshape(2,PER[scale]).sum(1)==144)
                    seen.add(scale)
            assert seen==set(PER)
        finally:
            ARCHIVE=old_archive
    print('SELFTEST PASS: real synthetic tar.gz streaming, all three axes and institution CSV paths')
    print('SELFTEST PASS: mask, missing history/target, aggregate mismatch, trailing coverage, duplicate slots, full Monday weeks')
if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    else:main()
