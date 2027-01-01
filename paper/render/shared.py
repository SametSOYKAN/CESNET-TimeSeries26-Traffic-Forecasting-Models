from pathlib import Path
import pandas as pd,numpy as np
import json,re
root=Path(__file__).resolve().parent
ref=root/'inputs'
def load(file):
 if file=='macro':
  return pd.read_csv(root/'supplement/S4_macro.csv',float_precision='round_trip').drop(columns=['code'])
 return pd.read_csv(ref/(file+'.csv'),float_precision='round_trip')
def code(x):
 if x=='Naive_7@ortak':return 'N7'
 n,y=x.split('@'); b=n.replace('Local_','').replace('Global_','');f=b.split('_')[0]
 local=x.startswith('Local_') or (f in ('HGB','SARIMA','Ridge') and not x.startswith('Global_'))
 suffix='1' if 'Recursive1' in b else '7' if 'Direct7' in b else {'10_minutes':'t','1_hour':'h','1_day':'d'}[y.split('_47')[0]]
 return ('L-' if local else 'G-')+f[0]+suffix
def nfmt(x,k=2,l='en',plus=False):
 v=f'{x:+,.{k}f}' if plus else f'{x:,.{k}f}'
 return (v if l=='en' else v.translate(str.maketrans(',。.', '.。,'))).replace('-','−')
def sw(s):return re.sub(r'(?<=\d)[,.](?=\d)',lambda a:'.' if a[0]==',' else ',',s)
df=pd.read_csv(root/'supplement/S1_S2_112.tsv',sep='\t',encoding='utf-8-sig',dtype=str)
def fam(n):
 return df.loc[(df.family==str(n))&(df.hedef=='GUN')].reset_index(drop=True)
def pairs():
 def val(n,j):
  q=fam(n).iloc[j];return q.code_A+' / '+q.code_B
 return [['A01–14','A15–28','A29–42','B01–14']]+[[val(42,i),val(42,i+14),val(42,i+28),val(14,i)] for i in range(14)]
