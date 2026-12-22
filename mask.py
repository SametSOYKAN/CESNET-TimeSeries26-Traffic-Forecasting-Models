"""Reconstruct the common historical mask from the public institutions archive.
Reuses 47.06A data checks without depending on the Colab folder or the model inventory.
"""
import sys, json, tarfile, io, hashlib, re
from pathlib import Path
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
INPUT=BASE/"data"
ARCHIVE=None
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


def reconstruct(path):
    global ARCHIVE
    ARCHIVE=Path(path)
    proto=json.loads((INPUT/'protocol.json').read_text(encoding='utf8'))
    check(sha(ARCHIVE)==proto["archive_sha256"],"Unexpected institutions.tar.gz version")
    ids=sorted(proto["policy"]["candidate_ids"])
    axes=axes_from_archive()
    last,n,dates,origins=calendar(axes)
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

    stored=pd.read_csv(INPUT/"mask.tsv",sep="\t")
    pd.testing.assert_frame_equal(mask.reset_index(drop=True),stored.reset_index(drop=True),check_dtype=False)
    pd.testing.assert_frame_equal(rows,pd.read_csv(INPUT/'candidates.tsv',sep='\t'),check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
    print(rows.primary_reason.value_counts())
    print("Verified", len(mask), "eligible institution-weeks")
    return mask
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
    print('SELFTEST PASS: synthetic tar.gz streaming, all three axes and institution CSV paths')
    print('SELFTEST PASS: mask, missing history/target, aggregate mismatch, trailing coverage, duplicate slots, full Monday weeks')

if __name__ == "__main__":
    if sys.argv[1:]==["--self-test"]: selftest()
    elif len(sys.argv)==2: reconstruct(sys.argv[1])
    else: raise SystemExit("Run python mask.py --self-test or python mask.py PATH_TO_institutions.tar.gz")
