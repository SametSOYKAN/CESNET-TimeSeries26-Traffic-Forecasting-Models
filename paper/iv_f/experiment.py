"""Shared daily input and seven-day recursive forecast helpers. Daily series helpers for the validation and checkpoint study."""
import os
for _k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[_k]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

F=Path(__file__).resolve().parent
D=F/'inputs'
BASE=pd.Timestamp('2023-10-09',tz='UTC')
END=631
def read(f):return pd.read_csv(f,sep='\t',encoding='utf-8-sig',float_precision='round_trip')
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
