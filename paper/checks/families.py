"""Check exploratory families from paired institution MAEs and report all source p-values."""
from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import wilcoxon
F=Path(__file__).resolve().parent
D=F.parent/'inputs'
ref=D
score=pd.read_csv(ref/'institution_scores.csv',float_precision='round_trip')
groups={};frames=[]
def encode(f):
 if f=='Naive_7@ortak':return 'N7'
 if f=='Ridge@1_day':return 'L-Rd'
 if f=='Global_Ridge_Main@1_day':return 'G-Rd'
 if 'Recursive1@' in f or 'Direct7@' in f:return ('G-' if f.startswith('Global_') else 'L-')+('R' if 'Ridge' in f else 'H')+('7' if 'Direct7@' in f else '1')
 if 'MIMO7@' in f:return ('L-' if f.startswith('Local_') else 'G-')+f.replace('Local_','')[0]+('d' if '@1_day' in f else 'h' if '@1_hour' in f else 't')
 raise ValueError(f)
for n in [42,14]:
 plan=pd.read_csv(D/f'family{n}.tsv',sep='\t',dtype=str,encoding='utf-8-sig')
 for tg in ['GUN','HAFTA']:
  m=score.query('target==@tg').pivot(index='institution',columns='model',values='mae')
  q=plan.loc[plan.hedef==tg].copy().reset_index(drop=True)
  assert len(q)==n and len(m)==256
  p=[]
  for row in q.itertuples():
   e=m[row.cmp]-m[row.ref]
   p.append(wilcoxon(e,zero_method='wilcox',alternative='two-sided').pvalue)
   assert int((e<0).sum())==int(row.cmp_iyi) and abs(e.mean()-float(row.ort_fark))<1e-6
  p=np.array(p)
  order=np.argsort(p,kind='stable')
  adj=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(n,0,-1)))[np.argsort(order)]
  np.testing.assert_allclose(p,q['p_wilcoxon'].to_numpy(float),rtol=1e-10,atol=0)
  np.testing.assert_allclose(adj,q['p_holm_hedef'].to_numpy(float),rtol=1e-10,atol=0)
  q['family']=n;q['row']=np.arange(1,n+1)
  q['code_A']=q.ref.map(encode);q['code_B']=q.cmp.map(encode)
  q['reject_0.05']=(adj<.05).astype(int)
  groups[(n,tg)]=set(zip(q.ref,q.cmp))
  assert len(groups[(n,tg)])==n
  out=q[['family','row','hedef','code_A','code_B','ref','cmp','ort_fark','p_wilcoxon','p_holm_hedef','reject_0.05']]
  frames.append(out)
  print(n,tg,len(out),'verified',int(sum(adj<.05)),'rejections')
 assert groups[n,'GUN']==groups[n,'HAFTA']
overlap=groups[42,'GUN']&groups[14,'GUN']
assert len(overlap)==4 and len(set(frozenset(p) for p in (groups[42,'GUN']|groups[14,'GUN'])))==52
out=pd.concat(frames,ignore_index=True)
out['in_both_families']=[int((x.ref,x.cmp) in overlap) for x in out.itertuples()]
assert out[out.in_both_families==1].groupby(['hedef','ref','cmp']).p_wilcoxon.nunique().max()==1
assert len(out)==112 and len(out.drop_duplicates(['hedef','ref','cmp']))==104
assert len(set(zip(out.ref,out.code_A))|set(zip(out.cmp,out.code_B)))==len(set(out.code_A)|set(out.code_B))
print('overlap',[(encode(x),encode(y)) for x,y in overlap])
print(out[out.in_both_families==1][['family','hedef','code_A','p_wilcoxon','p_holm_hedef','reject_0.05']].to_string(index=False))
import sys
expected = pd.read_csv(F.parent/'supplement/S1_S2_112.tsv', sep='\t', dtype=str, encoding='utf-8-sig')
pd.testing.assert_frame_equal(out.astype(str), expected)
print("S1 and S2: all 112 rows match.")
if len(sys.argv) > 1:
    out.to_csv(Path(sys.argv[1])/'S1_S2_112.tsv',sep='\t',index=False,encoding='utf-8-sig')
