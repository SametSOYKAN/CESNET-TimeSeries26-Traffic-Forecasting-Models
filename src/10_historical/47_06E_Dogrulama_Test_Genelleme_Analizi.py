# -*- coding: utf-8 -*-
"""47.6E: descriptive temporal generalization; fixed models, no fit/forecast/tuning.
Uses previously scored institution-level MAE only. Paired changes in common institutions,
not matched weeks; exploratory pointwise bootstrap, no causal interpretation.
"""
import os, sys, json, hashlib
from pathlib import Path
from datetime import datetime, timezone
from itertools import combinations
import numpy as np
import pandas as pd
ROOT=Path('/content/drive/MyDrive/Colab Notebooks/03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi')
F=ROOT/'47_05K_NIHAI_TARIHSEL_TEST_PROTOKOLU'; E=ROOT/'47_05E_GUNCEL_ESLESIK_20261125T225748_704107Z'; D=ROOT/'47_06D_TARIHSEL_TEST_METRIK_ISTATISTIK_20261130T025322_396939Z'
FSHA='59fc83d2bdd5a1266c484fddefa85075125db44b8931078514aa8f842e2888d2'; DSHA='cfff1b376e6a4a756d64cd9283c0bfd1f9a419d4c8122e2e12ed5d07362cf890'
BASE='Naive_7@ortak'; SCALES=['10_minutes','1_hour','1_day']; GLOBAL=[f'{m}_MIMO7@{s}' for s in SCALES for m in ['LSTM','GRU']]+[f'{m}_Recursive1@1_day' for m in ['LSTM','GRU']]
MAIN=[BASE]+[f'{m}@{s}' for s in SCALES for m in ['Ridge','HGB','SARIMA']]+GLOBAL
CONTROL=[BASE]+[f'{m}_{st}@1_day_47A' for m in ['Ridge','HGB'] for st in ['Direct7','Recursive1']]+[k for k in GLOBAL if k.endswith('@1_day')]
PANELS={'ANA':MAIN,'GUNLUK_KONTROL':CONTROL}; KEYS=['panel','hedef','kurum_id','yapilandirma']
def check(x,m):
    if not bool(x):raise RuntimeError(m)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def read(p):return pd.read_csv(p,sep='\t',encoding='utf-8-sig',float_precision='round_trip')
def verified(p,h):
    check(sha(p)==h,'SHA256 mismatch '+str(p));return js(p)
def matrices(v,t):
    check(not v.duplicated(KEYS).any() and not t.duplicated(['hedef','kurum_id','yapilandirma']).any(),'duplicate keys')
    check(set(v.panel)==set(PANELS) and set(v.hedef)==set(t.hedef)=={'GUN','HAFTA'},'panels/targets')
    for z in (v,t):check(np.isfinite(z.MAE).all() and z.MAE.ge(0).all(),'invalid MAE')
    vi=set(v.kurum_id);ti=set(t.kurum_id);common=sorted(vi&ti);out={}
    for panel,cols in PANELS.items():
        for h in ['GUN','HAFTA']:
            a=v[(v.panel==panel)&(v.hedef==h)].pivot(index='kurum_id',columns='yapilandirma',values='MAE').sort_index()
            b=t[(t.hedef==h)&t.yapilandirma.isin(cols)].pivot(index='kurum_id',columns='yapilandirma',values='MAE').sort_index()
            check(set(a.columns)==set(b.columns)==set(cols) and set(a.index)==vi and set(b.index)==ti and np.isfinite(a).all().all() and np.isfinite(b).all().all(),'incomplete matrix')
            out[panel,h]=(a[cols],b[cols])
    for h in ['GUN','HAFTA']:
        for z in (0,1):
            a,b=out['ANA',h][z],out['GUNLUK_KONTROL',h][z];check(np.array_equal(a[b.columns.intersection(a.columns)],b[b.columns.intersection(a.columns)]),'overlapping panel mismatch')
    return out,common

def analyze(mats,common,B=10000):
    rng=np.random.default_rng(47);n=len(common);check(n>0,'empty intersection');draws=rng.integers(0,n,size=(B,n));rows=[];pairs=[];detail=[]
    def ci(x):return np.quantile(np.asarray(x)[draws].mean(axis=1),[.025,.975])
    def skill(a,b):return 100*(1-a/b) if b>0 else np.nan
    for (panel,h),(va,te) in mats.items():
        v=va.loc[common];t=te.loc[common];vr=v.rank(axis=1,method='average');tr=t.rank(axis=1,method='average');vf=va.rank(axis=1,method='average');tf=te.rank(axis=1,method='average')
        for k in v:
            delta=t[k]-v[k];gapv=v[k]-v[BASE];gapt=t[k]-t[BASE];dg=gapt-gapv;lo,hi=ci(delta);gl,gh=ci(dg)
            rows.append(dict(panel=panel,hedef=h,yapilandirma=k,n_val=len(va),n_test=len(te),n_common=n,val_full=va[k].mean(),test_full=te[k].mean(),val_common=v[k].mean(),test_common=t[k].mean(),delta_common=delta.mean(),delta_CI95_alt=lo,delta_CI95_ust=hi,change_pct_common=100*(t[k].mean()/v[k].mean()-1) if v[k].mean()>0 else np.nan,val_skill_full=skill(va[k].mean(),va[BASE].mean()),test_skill_full=skill(te[k].mean(),te[BASE].mean()),val_skill_common=skill(v[k].mean(),v[BASE].mean()),test_skill_common=skill(t[k].mean(),t[BASE].mean()),val_gap=gapv.mean(),test_gap=gapt.mean(),gap_change=dg.mean(),gap_change_CI95_alt=gl,gap_change_CI95_ust=gh,val_rank_full=vf[k].mean(),test_rank_full=tf[k].mean(),val_rank_common=vr[k].mean(),test_rank_common=tr[k].mean(),test_mae_lower_n=int((delta<0).sum()),test_mae_higher_n=int((delta>0).sum())))
            detail.extend(dict(panel=panel,hedef=h,kurum_id=i,yapilandirma=k,val_MAE=v.loc[i,k],test_MAE=t.loc[i,k],delta=delta.loc[i],val_gap=gapv.loc[i],test_gap=gapt.loc[i],gap_change=dg.loc[i]) for i in common)
        for a,b in combinations(v.columns,2):
            dv=v[b]-v[a];dt=t[b]-t[a];diff=dt-dv;lo,hi=ci(diff);pairs.append(dict(panel=panel,hedef=h,ref=a,cmp=b,n_common=n,val_gap=dv.mean(),test_gap=dt.mean(),gap_change=diff.mean(),gap_change_CI95_alt=lo,gap_change_CI95_ust=hi,val_cmp_better=int((dv<0).sum()),test_cmp_better=int((dt<0).sum()),direction_flip=bool(dv.mean()*dt.mean()<0)))
    return pd.DataFrame(rows),pd.DataFrame(pairs),pd.DataFrame(detail)

def main():
    check(os.getenv('CESNET476E_DECISION')=='ANALYZE_FROZEN_VALIDATION_TEST_GENERALIZATION','explicit analysis decision required')
    fp=F/'47_05K_Nihai_Protokol.json';dp=D/'47_06D_Protokol.json';f=verified(fp,FSHA);d=verified(dp,DSHA)
    check(d['status']=='HISTORICAL_TEST_SCORING_COMPLETE' and d['frozen_protocol_sha256']==FSHA and not d['training'] and not d['tuning'] and not d['new_forecasts'],'test protocol')
    check(set(f['policy']['main_panel'])==set(MAIN) and set(f['policy']['daily_control_panel'])==set(CONTROL),'frozen panel mismatch')
    inv={r['path']:r['sha256'] for r in f['inventory']}
    ep=E/'47_05E_Protokol.json';vp=E/'47_05E_Kurum_Skorlari.tsv';tp=D/'47_06D_Kurum_Metrikleri.tsv'
    for p in [ep,vp,E/'47_05E_378_Cift.tsv',E/'47_05E_Kurum_Siralari.tsv']:check(str(p) in inv and sha(p)==inv[str(p)],'frozen validation hash '+str(p))
    for name,h in d['files'].items():check(sha(D/name)==h,'test result hash '+name)
    e=js(ep);check(e['status']=='COMPLETE' and e['schedule_sha256']==d['schedule_sha256']==f['schedule_sha256'],'validation protocol')
    v,t=read(vp),read(tp);check(len(v)==54*255 and len(t)==22*256*2,'score counts');m,c=matrices(v,t);check(len(c)==252 and set(v.kurum_id)==set(f['policy']['validation_ids']) and t.kurum_id.nunique()==256,'cohort mismatch')
    # Reconcile full-cohort MAE and rank tables with previous artifacts.
    for folder,prefix,pos in [(E,'47_05E',0),(D,'47_06D',1)]:
        q=read(folder/f'{prefix}_Kurum_Siralari.tsv').set_index(['panel','hedef','yapilandirma']);check(len(q)==54 and q.index.is_unique,'rank rows')
        for (panel,h),ab in m.items():
            x=ab[pos];old=q.loc[(panel,h)];check(np.allclose(x.mean(),old.reindex(x.columns).makro_MAE,rtol=1e-10,atol=1e-6),'macro replay');check(np.allclose(x.rank(axis=1).mean(),old.reindex(x.columns).ortalama_sira,rtol=1e-10,atol=1e-8),'rank replay')
    r,p,z=analyze(m,c);check(len(r)==54 and len(p)==378 and len(z)==54*252,'output coverage')
    out=ROOT/('47_06E_DOGRULAMA_TEST_GENELLEME_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir();files={}
    for n,x in [('Genelleme_Ozet',r),('378_Fark_Degisimi',p),('Ortak_Kurum_MAE',z),('Kohort',pd.DataFrame({'kurum_id':sorted(set(v.kurum_id)|set(t.kurum_id))}).assign(validation=lambda x:x.kurum_id.isin(v.kurum_id),test=lambda x:x.kurum_id.isin(t.kurum_id)))]:
        path=out/f'47_06E_{n}.tsv';x.to_csv(path,sep='\t',index=False,encoding='utf-8-sig',float_format='%.17g');files[path.name]=sha(path)
    proto=dict(status='GENERALIZATION_ANALYSIS_COMPLETE',frozen_protocol_sha256=FSHA,test_scoring_protocol_sha256=DSHA,validation_protocol_sha256=sha(ep),validation_scores_sha256=sha(vp),test_scores_sha256=sha(tp),code_sha256=sha(__file__),files=files,n_val=255,n_test=256,n_common=252,bootstrap=10000,seed=47,training=False,new_forecasts=False,tuning=False,historical_test_blind=False,limitations=['descriptive post-test sensitivity','different weeks and coverage','pointwise institution bootstrap; conditional on periods and fixed seeds; independence assumed','no causal effect','no new significance claim from exploratory CIs','MAE only; skill is ratio of macro MAE'])
    pp=out/'47_06E_Protokol.json';pp.write_text(json.dumps(proto,indent=2),encoding='utf8')
    print('VALIDATION/TEST/COMMON:',255,256,252);print('=== GENERALIZATION SUMMARY ===');print(r[['panel','hedef','yapilandirma','val_full','test_full','val_common','test_common','change_pct_common','val_skill_common','test_skill_common','gap_change','gap_change_CI95_alt','gap_change_CI95_ust','val_rank_common','test_rank_common']].sort_values(['panel','hedef','test_common']).to_string(index=False));print('=== STRATEGY CHANGES ===');q=p[((p.ref.str.contains('Direct7')&p.cmp.str.contains('Recursive1'))|(p.ref.str.contains('MIMO7@1_day')&p.cmp.str.contains('Recursive1@1_day')))&(p.ref.str.split('_').str[0]==p.cmp.str.split('_').str[0])];print(q.to_string(index=False));print('Protocol SHA256:',sha(pp));print('OUT:',out,'| GENERALIZATION_ANALYSIS_COMPLETE | no training/tuning')

def selftest():
    rng=np.random.default_rng(2);vi=[1,2,3];ti=[2,3,4];configs=list(dict.fromkeys(MAIN+CONTROL));a=pd.DataFrame([(h,i,k,float(rng.random()+1)) for h in ['GUN','HAFTA'] for i in vi for k in configs],columns=['hedef','kurum_id','yapilandirma','MAE']);b=pd.DataFrame([(h,i,k,float(rng.random()+2)) for h in ['GUN','HAFTA'] for i in ti for k in configs],columns=a.columns);v=pd.concat([a[a.yapilandirma.isin(cols)].assign(panel=p) for p,cols in PANELS.items()]);m,c=matrices(v,b);r,p,z=analyze(m,c,100);assert c==[2,3] and len(r)==54 and len(p)==378 and len(z)==108;assert np.allclose(r[r.yapilandirma==BASE].gap_change,0);assert np.allclose(r.gap_change,r.test_gap-r.val_gap)
    try:matrices(v.iloc[:-1],b)
    except RuntimeError:pass
    else:raise AssertionError('missing key accepted')
    print('SELFTEST PASS: matched cohort, 54 summaries, 378 changes, baseline skill, missing keys rejected')
if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    else:main()
