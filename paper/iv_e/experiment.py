"""Sensitivity to 21 May through 4 June 2024. Fixed original train cut and forecast keys.
Daily-input models only. Predictions across successive origins use completed weeks only.
The same function handles the unmodified replay and the calendar-preserving exclusion.
"""
import os
for _k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_k]='1'
from pathlib import Path
import hashlib, sys, json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
from sklearn import __version__ as sk_ver

F=Path(__file__).resolve().parent
D=F/'inputs'
BASE=pd.Timestamp('2023-10-09',tz='UTC')
END=631
A=(pd.Timestamp('2024-05-21',tz='UTC')-BASE).days
B=(pd.Timestamp('2024-06-05',tz='UTC')-BASE).days
assert (A,B)==(225,240)
def read(f):return pd.read_csv(f,sep='\t',encoding='utf-8-sig',float_precision='round_trip')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def features(state,t,global_fit=False):
    if global_fit: extra=[]
    else:extra=[np.zeros(len(t)),np.ones(len(t))]
    return np.column_stack([state[:,k] for k in (-1,-2,-7)]+[np.sin(2*np.pi*(t%7)/7),np.cos(2*np.pi*(t%7)/7)]+extra)
def lagrows(y):
    k=np.arange(7,END)
    k=k[np.isfinite(y[k[:,None]-np.array([0,1,2,7])]).all(1)]
    return k
def transform(y):
    val=np.log1p(y[:END][np.isfinite(y[:END])])
    a,b=float('%.12g'%np.mean(val)),float('%.12g'%np.std(val,ddof=0))
    assert b>0
    return ((np.log1p(y)-a)/b).astype(np.float32), a, b
def model_input(y,t,global_fit=False):
    if global_fit:
        z,a,b=transform(y)
    else:z=np.log1p(y)
    return features(z[t[:,None]+np.arange(-7,0)],t,global_fit),z[t]
def roll(model,y,origins,cap,global_fit=False):
    if global_fit:z,a,b=transform(y)
    else:z=np.log1p(y);a,b=0.,1.
    buf=np.zeros((len(origins),14))
    buf[:,:7]=z[origins[:,None]+np.arange(-7,0)]
    out=np.zeros((len(origins),7))
    raws=out.copy()
    for step in range(7):
        x=features(buf[:,:7+step],origins+step,global_fit)
        raw=model.predict(x)*b+a
        raws[:,step]=raw
        out[:,step]=np.expm1(np.clip(raw,0,np.log1p(cap)))
        buf[:,7+step]=(np.log1p(out[:,step])-a)/b
    assert np.isfinite(out).all()
    return out,raws
def one(args):
    i,x,t,scenarios=args
    out=[]
    for name,start,end in scenarios:
        y=x.copy();y[start:end]=np.nan
        k=lagrows(y)
        assert not np.isin(k[:,None]-[0,1,2,7],np.arange(start,end)).any()
        xx,yy=model_input(y,k)
        cap=5*float(np.nanmax(y[:END]))
        lr=make_pipeline(StandardScaler(),Ridge(alpha=1.0)).fit(xx,yy)
        h=HistGradientBoostingRegressor(learning_rate=.05,max_iter=100,max_leaf_nodes=15,
                   l2_regularization=1.,early_stopping=False,random_state=47).fit(xx,yy)
        assert h.n_iter_==100
        res={'id':i,'scenario':name,'rows':len(k),'cap':cap}
        if len(t):
            res['L-Rd'],res['rlog']=roll(lr,y,t,cap)
            res['L-Hd'],res['hlog']=roll(h,y,t,cap)
            res['N7']=x[t[:,None]+np.arange(-7,0)]
            res['actual']=x[t[:,None]+np.arange(7)]
            res['t']=t
        out.append(res)
    return out
def global_train(y,ids):
    xs=[];ys=[]
    for i in sorted(ids):
        xx,yy=model_input(y[i],lagrows(y[i]),True)
        xs.append(xx);ys.append(yy)
    return Ridge(alpha=1.).fit(np.vstack(xs),np.concatenate(ys))
def main():
    print('pandas',pd.__version__,'numpy',np.__version__,'scikit-learn',sk_ver,flush=True)
    arrays=np.load(F/'arrays.npz'); y=arrays['flows'];ids=np.sort(arrays['ids'])
    assert len(ids)==269
    ts={}
    for file,n,name in [('validation_mask.tsv',1484,'validation'),('mask.tsv',5248,'test')]:
        m=read(D/file)
        assert m.ortak_maske.all() and len(m)==n and not m.duplicated(['kurum_id','tau_utc']).any()
        ds=(pd.to_datetime(m.tau_utc,utc=True)-BASE).dt.days
        m['t']=ds
        assert (ds%7==0).all() and ds.min()>=END and ds.max()+7<=996 and set(m.kurum_id)<=set(ids)
        for i,g in m.groupby('kurum_id'):
            ts.setdefault(i,[]).extend(g.t.tolist())
    scenarios=[('base',0,0),('masked',A,B)]
    if '--boundary' in sys.argv:scenarios+=[('padded',A-1,B)]
    jobs=[(i,y[i],np.array(sorted(ts.get(i,[])),dtype=int),scenarios) for i in ids]
    obs=[];counts=[]
    with threadpool_limits(limits=1):
        models={}
        for name,start,end in scenarios:
            z=y.copy();z[:,start:end]=np.nan
            models[name]=global_train(z,ids)
        with ProcessPoolExecutor(max_workers=min(5,os.cpu_count() or 1)) as pool:
            for j,q in enumerate(pool.map(one,jobs,chunksize=4)):
                if j%60==0:print('completed',j,flush=True)
                for rec in q:
                    i=rec['id'];name=rec['scenario']
                    counts.append({k:rec[k] for k in ['id','scenario','rows','cap']})
                    if 't' not in rec:continue
                    s,e=next((s,e) for nm,s,e in scenarios if nm==name)
                    u=y[i].copy();u[s:e]=np.nan
                    rec['G-Rd'],_=roll(models[name],u,rec['t'],rec['cap'],True)
                    t=rec['t'];df=pd.DataFrame({'id':i,'scenario':name,'t':np.repeat(t,7),'h':np.tile(np.arange(1,8),len(t))})
                    for col in ['actual','L-Rd','L-Hd','G-Rd','N7','rlog','hlog']:df[col]=rec[col].ravel()
                    obs.append(df)
    pd.DataFrame(counts).to_csv(F/'fit_counts.tsv',sep='\t',index=False)
    pd.concat(obs).to_csv(F/'predictions.tsv.gz',sep='\t',index=False,float_format='%.17g')
    print('done',flush=True)
if __name__=='__main__':main()
