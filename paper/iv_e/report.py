"""Score matched calendar weeks. No re-selection based on model outcomes."""
from experiment import *
def write(x,name):
    x.to_csv(O/name,sep='\t',encoding='utf-8-sig',float_format='%.17g',index=False)
cols=['L-Rd','L-Hd','G-Rd','N7']
O=F/'results';O.mkdir(exist_ok=True)
ct=read(F/'fit_counts.tsv')
ct=ct.pivot(index='id',columns='scenario',values=['rows','cap'])
ct.columns=['_'.join(c) for c in ct.columns]
assert len(ct)==269 and (ct.rows_base-ct.rows_masked==22).all() and ct.rows_masked.min()>0
write(ct.reset_index(),'training.tsv')
x=read(F/'predictions.tsv.gz')
daily=['id','t','h'];wk=['id','t']
assert not x.duplicated(['scenario']+daily).any()
assert len(x)==(5248+1484)*7*x.scenario.nunique()
data=x.set_index(daily).sort_index()
ref=data[data.scenario=='base']
results=[];details=[]
for scen,df in data.groupby('scenario'):
    assert df.index.equals(ref.index) and (ref.actual==df.actual).all() and (ref['N7']==df['N7']).all()
    for period,tag,ni,nw in [('Test',True,256,5248),('Validation',False,255,1484)]:
        day=df.loc[(df.index.get_level_values('t')>=731)==tag,['actual']+cols]
        assert len(day)==nw*7 and day.groupby(level=wk).size().eq(7).all()
        for target,z in [('Daily',day),('Weekly',day.groupby(level=wk).sum())]:
            err=z[cols].sub(z.actual,axis=0).abs().groupby(level='id').mean()
            assert len(err)==ni
            details.append(err.assign(period=period,scenario=scen,target=target).reset_index())
scores=pd.concat(details)
write(scores,'institution_MAE.tsv')
for (period,target),g in scores.groupby(['period','target']):
    b=g[g.scenario=='base'].set_index('id').sort_index()
    n=len(b)
    # Nominal paired percentile intervals. Rows in one bootstrap draw represent institutions.
    ix=np.random.default_rng(47).integers(0,n,size=(10000,n))
    for scen,s in g.groupby('scenario'):
        if scen=='base':continue
        h=s.set_index('id').sort_index()
        assert h.index.equals(b.index)
        for m in cols:
            base=b[m].mean();mask=h[m].mean();diff=h[m]-b[m]
            lo,hi=np.quantile(diff.to_numpy()[ix].mean(1),[.025,.975])
            assert abs((mask-base)-diff.mean())<1e-6
            results.append(dict(period=period,target=target,model=m,exclusion=scen,n=n,original=base,refit=mask,change=diff.mean(),decrease_pct=-100*diff.mean()/base,lower95=lo,upper95=hi,improved=(diff<0).sum(),worse=(diff>0).sum(),tie=(diff==0).sum(),original_i26=b.loc[26,m],refit_i26=h.loc[26,m],contribution_26_pct=100*diff.loc[26]/diff.sum() if diff.sum() else np.nan,original_without26=b[m].drop(26).mean(),refit_without26=h[m].drop(26).mean()))
    if period=='Test':
        print(period,target)
        for scen,s in g.groupby('scenario'):
            print(scen,s[cols].mean().to_dict())
y=pd.DataFrame(results)
write(y,'macro_MAE.tsv')
print(y.query('exclusion=="masked" & period=="Test"').round(4).to_string(index=False))
arrays=np.load(F/'arrays.npz')
mx=arrays['flows']; ids=arrays['ids']
assert np.isfinite(mx[ids,A:B]).all() and (mx[ids,A:B]>0).all()
assert np.all(np.isin(np.argsort(-mx[26,:END])[:15],np.arange(A,B)))
assert np.nanmax(mx[26,:END])==513466993 and np.nanargmax(mx[26,:END])==230
event=pd.DataFrame({'date_utc':(BASE+pd.to_timedelta(np.arange(A,B),unit='D')).strftime('%Y-%m-%d'),'n_flows_26':mx[26,A:B].astype(int),'n_flows_other_268':mx[ids[ids!=26],A:B].sum(0).astype('int64'),'daily_records':np.isfinite(mx[ids,A:B]).sum(0)})
write(event,'event_dates.tsv')
sel=x.query('t>=731 & id==26').copy()
sel['date_utc']=(BASE+pd.to_timedelta(sel.t+sel.h-1,unit='D')).dt.strftime('%Y-%m-%d')
write(sel[['date_utc','t','h','scenario','actual']+cols].sort_values(['date_utc','scenario']),'institution26_test.tsv')
pool=read(D/'pencere.tsv')
sc=read(D/'schedule.tsv')
sample=[]
for raw,lab in [(pool,'window_pool'),(sc,'scheduled_draws')]:
    q=raw[(raw.tau_train_day+6>=A)&(raw.tau_train_day-7<B)]
    sample.append(dict(type=lab,total=len(raw),intersects=len(q),unique_intersections=len(q.drop_duplicates(['kurum_id','tau_train_day'])),institutions=q.kurum_id.nunique()))
write(pd.DataFrame(sample),'schedule_overlap.tsv')
print(sample)
assert [r['intersects'] for r in sample]==[6475,6663]
print('OK')
