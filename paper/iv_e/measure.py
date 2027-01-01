"""Recompute event-period medians using full daily coverage, without zero filling."""
from experiment import *
raw=np.load(F/'arrays.npz')
ids=raw['ids']
good=np.isfinite(raw['volume'][ids,:631]).all(1)&np.isfinite(raw['flows'][ids,:631]).all(1)
ids=ids[good];assert len(ids)==262 and 26 in ids
u=pd.read_csv(D/'inst26_all.csv').sort_values('id_time')
assert np.array_equal(u.id_time,np.arange(631))
assert np.array_equal(u.n_flows,raw['flows'][26,:631])
assert np.array_equal(u.n_bytes,raw['volume'][26,:631])
for label in ['bpf','ppf']:
    u[label]=u['n_bytes' if label=='bpf' else 'n_packets']/u.n_flows
u['panel_bytes']=raw['volume'][ids,:631].sum(0)
u['panel_flows']=raw['flows'][ids,:631].sum(0)
u['others_flows']=u.panel_flows-u.n_flows
ev=u.id_time.between(225,239)
assert set(u.nlargest(15,'n_flows').id_time)==set(range(225,240))
cols='n_bytes n_flows n_packets ppf bpf panel_bytes panel_flows others_flows'.split()
tab=pd.DataFrame({'15_days':u[ev][cols].median(),'616_days':u[~ev][cols].median()})
print(tab.to_string(float_format=lambda s:'%.6f'%s))
tab.to_csv(F/'out/measurement.csv')
print(u.loc[ev,'n_flows'].sum()/u.loc[ev,'panel_flows'].sum())

# Recreate the S3 daily extract in UTC order from the same training block.
# The published extract was prepared after reading a saved CSV of ratios.
# Preserve that serialization step for the last binary digit of the printed daily ratios.
# The medians above are computed directly from counts.
u.to_csv(F/'out/inst26_metrics.csv', index=False)
z = pd.read_csv(F/'out/inst26_metrics.csv').loc[ev].copy()
z['date_utc'] = (BASE + pd.to_timedelta(z.id_time, unit='D')).dt.strftime('%Y-%m-%d')
z['rank_by_flows'] = z.n_flows.rank(ascending=False).astype(int)
z['packets_per_flow'] = z.ppf
z['bytes_per_flow'] = z.bpf
z[['date_utc','id_institution','rank_by_flows','n_flows','n_packets','n_bytes',
   'packets_per_flow','bytes_per_flow']].to_csv(F/'out/S3_I26_15.csv',index=False,encoding='utf-8-sig')
