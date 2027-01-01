"""Retrospective CPU sensitivity. Fit on 631 days, choose on the 100-day validation block.
Run python search.py, followed by python evaluate.py. See plan.json.
"""
from experiment import *
import hashlib, json, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from sklearn.ensemble import HistGradientBoostingRegressor
cfg=json.loads((F/'plan.json').read_text())
O=F/'out'; C=F/'tmp'
O.mkdir(exist_ok=True); C.mkdir(exist_ok=True)
net=cfg['neural'];tab=cfg['tabular']
def load(limit):
    raw=np.load(F/'arrays.npz'); ids=np.sort(raw['ids']); y=raw['flows'][:,:limit].copy()
    z=np.full(y.shape,np.nan,np.float32)
    a,b,cap=[np.full(y.shape[0],np.nan) for _ in range(3)]
    for j in ids:
        z[j],a[j],b[j]=transform(y[j]);cap[j]=5*np.nanmax(y[j,:END])
    assert len(ids)==269
    return ids,y,z,a,b,cap
def getmask(test=False):
    m=read(D/('mask.tsv' if test else 'validation_mask.tsv'))
    i=m.kurum_id.to_numpy();t=(pd.to_datetime(m.tau_utc,utc=True)-BASE).dt.days.to_numpy()
    assert len(set(zip(i,t)))==len(m)==(5248 if test else 1484)
    assert (t%7==0).all() and m.ortak_maske.all() and (t>= (731 if test else 631)).all() and (t+6<(996 if test else 731)).all()
    assert len(np.unique(i))==(256 if test else 255)
    return i,t
def score(pred,y,i,t):
    e=y[i[:,None],t[:,None]+np.arange(7)]-pred
    assert e.shape==pred.shape==(len(i),7) and np.isfinite(e).all()
    return pd.DataFrame({'inst':i,'daily':np.abs(e).mean(1),'weekly':np.abs(e.sum(1))}).groupby('inst').mean()
def init():
    global ids,y,z,a,b,cap,iv,tv,X,Y,torch,nn,nets
    import nets, torch
    from torch import nn
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    warnings.filterwarnings("ignore",message="enable_nested_tensor.*")
    ids,y,z,a,b,cap=load(731);iv,tv=getmask()
    assert hashlib.sha256((D/'schedule.tsv').read_bytes()).hexdigest()=='50b5da74533f8da707d920892719273eb3b9e9c81bf289d5162c9665aaa5201f'
    sch=read(D/'schedule.tsv')
    p=sch.kurum_id.to_numpy();u=sch.tau_train_day.to_numpy()
    assert u.max()+6<END and u.min()>=7 and len(u)==137728
    w=z[p[:,None],u[:,None]+np.arange(-7,7)]
    assert np.isfinite(w).all()
    X=torch.tensor(w[:,:7,None]).reshape(8,269,64,7,1);Y=torch.tensor(w[:,7:]).reshape(8,269,64,7)
def build(n):
    import nets
    return nets.ForecastNet(('LSTM','GRU')[n]) if n<2 else nets.build_neural_model(('DLinear','PatchTST')[n-2],'1_day')
def infer(model,z,a,b,cap,i,t):
    import torch
    model.eval()
    with torch.no_grad():
        x=torch.from_numpy(z[i[:,None],t[:,None]+np.arange(-7,0),None])
        q=torch.cat([model(batch) for batch in x.split(64)]).numpy()
    return np.expm1(np.clip(q*b[i,None]+a[i,None],0,np.log1p(cap[i,None])))
def neural(job):
    name,rate,seed=job
    n=net.index(name);torch.manual_seed(seed+n);np.random.seed(seed+n)
    model=build(n);opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=1.e-4)
    res=[]
    for ep in range(8):
        model.train()
        for x,target in zip(X[ep],Y[ep]):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.smooth_l1_loss(model(x),target);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
        if ep==7 or (ep==3 and rate==.001):
            pred=infer(model,z,a,b,cap,iv,tv)
            torch.save(model.state_dict(),C/f'{name}_{rate}_{seed}_{ep+1}.pt')
            res.append([name,rate,seed,ep+1,*score(pred,y,iv,tv).mean().tolist()])
    return res
def local(job):
    i,raw,tt,alpha,hgb=job
    x,r=model_input(raw,lagrows(raw))
    if hgb:
        from sklearn.ensemble import HistGradientBoostingRegressor
        model=HistGradientBoostingRegressor(learning_rate=.05,max_iter=100,max_leaf_nodes=15,l2_regularization=alpha,early_stopping=False,random_state=47)
    else:model=make_pipeline(StandardScaler(),Ridge(alpha=alpha))
    model.fit(x,r)
    if len(tt):return roll(model,raw,tt,5*np.nanmax(raw[:END]))[0]
    return np.empty((0,7))
def table(name,alpha,data,i,t,pool):
    ids,y,z,a,b,cap=data
    pred=np.full((len(i),7),np.nan)
    if name=='G-Rd':
        u,v=zip(*(model_input(y[j],lagrows(y[j]),True) for j in ids))
        mod=Ridge(alpha=alpha).fit(np.vstack(u),np.concatenate(v))
        for j in np.unique(i):pred[i==j]=roll(mod,y[j],t[i==j],cap[j],True)[0]
    else:
        jobs=[(j,y[j],t[i==j],alpha,name=='L-Hd') for j in ids]
        for j,ph in zip(ids,pool.map(local,jobs,chunksize=5)):pred[i==j]=ph
    return pred
def run():
    jobs=[(m,r,s) for s in cfg['base_seeds'] for m in reversed(net) for r in cfg['LR']]
    rows=[]
    with ProcessPoolExecutor(max_workers=4,initializer=init) as pool:
        for i,l in enumerate(pool.map(neural,jobs)):
            rows+=l;print(i+1,l[-1],flush=True)
    data=load(731);iv,tv=getmask()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for m in tab:
            for r in cfg['L2']:
                p=table(m,r,data,iv,tv,pool);v=score(p,data[1],iv,tv).mean()
                rows.append([m,r,0,0,*v.tolist()]);print(m,r,list(v),flush=True)
    rr=pd.DataFrame(rows,columns=['model','parameter','seed','epoch','daily','weekly'])
    rr.to_csv(O/'validation_seeds.csv',index=False)
    g=rr.groupby(['model','parameter','epoch'],sort=False)[['daily','weekly']].mean().reset_index()
    g.to_csv(O/'validation.csv',index=False)
    picks={}
    for m in net+tab:
        u=g[(g.model==m)&(g.epoch!=4)].copy()
        assert len(u)==3
        u['pref']=(u.parameter!=(.001 if m in net else 1)).astype(int)
        picks[m]=float(u.sort_values(['daily','pref','parameter']).iloc[0].parameter)
    (O/'selection.json').write_text(json.dumps(picks,indent=2))
    print(g.to_string(index=False),picks)
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
