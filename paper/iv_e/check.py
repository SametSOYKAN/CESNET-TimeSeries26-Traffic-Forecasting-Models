"""Check cap ablations. The saved daily forecast comparison requires --archive."""
from experiment import (BASE, A, B, D, END, F, read, lagrows, model_input, roll,
                        HistGradientBoostingRegressor, np, pd, json)
O=F/'results'
O.mkdir(exist_ok=True)
keys=['id','t','h']
if (D/'archive.tsv.gz').is_file():
    archive=read(D/'archive.tsv.gz').set_index(keys).sort_index()
    replay=read(F/'predictions.tsv.gz').query('scenario=="base"').set_index(keys).sort_index()
    assert replay.index.is_unique and archive.index.equals(replay.index)
    cmp=[]
    for section,istest,n in [('Validation',False,10388),('Test',True,36736)]:
        a=archive[(archive.index.get_level_values('t')>=731)==istest]
        b=replay.loc[a.index]
        assert len(a)==n
        for field in ['actual','L-Rd','L-Hd']+(['G-Rd','N7'] if istest else []):
            gap=abs(a[field]-b[field])
            assert gap.notna().all() and gap.max()<1e-6
            if field in ['actual','N7']:assert gap.max()==0
            cmp.append(dict(period=section,field=field,matched=len(gap),max_abs_error=gap.max(),mean_abs_error=gap.mean()))
    c=pd.DataFrame(cmp)
    print(c.to_string(index=False))
    c.to_csv(O/'archive_check.tsv',sep='\t',float_format='%.17g',index=False)
else:
    archive = None
    print("SKIP external daily archive comparison (no --archive supplied)")
train=read(D/'train_archive.tsv').set_index('kurum_id').sort_index()
k=read(F/'fit_counts.tsv')
org=k.query('scenario=="base"').set_index('id').sort_index()
msk=k.query('scenario=="masked"').set_index('id').sort_index()
assert org.index.equals(train.index) and np.array_equal(org.rows,train.egitim_ornek)
assert np.array_equal(org.cap,train.sinir_sadece_egitimden)
assert org.rows.sum()==167698 and msk.rows.sum()==161780
a=np.load(F/'arrays.npz',allow_pickle=False)
y=a['flows'][26]; z=y.copy();z[A:B]=np.nan
def fit(x):
    xx,yy=model_input(x,lagrows(x))
    return HistGradientBoostingRegressor(learning_rate=.05,max_iter=100,max_leaf_nodes=15,
             l2_regularization=1.,early_stopping=False,random_state=47).fit(xx,yy)
h0,h1=fit(y),fit(z)
c0,c1=5*np.nanmax(y[:END]),5*np.nanmax(z[:END])
assert (c0,c1)==(2567334965,3695910)
origins=np.sort(read(D/'mask.tsv').query('kurum_id==26').tau_day.to_numpy())
assert len(origins)==23
actual=y[origins[:,None]+np.arange(7)]
target=(pd.Timestamp('2026-01-27',tz='UTC')-BASE).days
i,j=np.where(origins[:,None]+np.arange(7)==target)
assert len(i)==1 and actual[i[0],j[0]]==625425
fr={e['version']:e for e in json.loads((D/'frozen.json').read_text())}
ablation=[]; predictions={}
for name,m,limit in [('original',h0,c0),('cap_only',h0,c1),('refit_only',h1,c0),('mask',h1,c1)]:
    pred,raw=roll(m,y,origins,limit)
    predictions[name]=pred
    row=dict(limit=limit,capped=int((raw>=np.log1p(limit)).sum()),max_forecast=pred.max(),
             jan27=pred[i[0],j[0]],day1=pred[i[0],0], daily_mae=abs(actual-pred).mean(),
             weekly_mae=abs((actual-pred).sum(axis=1)).mean())
    for key,v in row.items():
        np.testing.assert_allclose(v,fr[name][key],rtol=0,atol=1e-6)
    ablation.append(dict(version=name,**row))
assert np.array_equal(predictions['refit_only'],predictions['mask'])
assert np.array_equal(roll(h0,y,origins,1e25)[0],predictions['original'])
if archive is not None:
    np.testing.assert_allclose(predictions['original'].ravel(),archive.query('id==26 & t>=731')['L-Hd'],rtol=0,atol=1e-6)
class Probe:
    calls=0
    def predict(self,xx):
        self.calls+=1
        return np.array([np.log1p(c0*2),-1.,np.log1p(123.)])
probe=Probe()
probe_preds,_=roll(probe,y,origins[:3],c0)
np.testing.assert_allclose(probe_preds,np.repeat([[c0],[0],[123]],7,axis=1),rtol=1e-13,atol=1e-10)
assert probe.calls==7
u=pd.DataFrame(ablation)
u.to_csv(O/'institution26_cap.tsv',sep='\t',float_format='%.17g',index=False)
print(u.to_string(index=False))
print('OK. Training counts, cap checks and four scenarios passed.')
