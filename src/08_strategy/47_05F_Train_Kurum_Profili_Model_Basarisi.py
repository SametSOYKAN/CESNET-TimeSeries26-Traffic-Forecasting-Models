'''47.5F: descriptive institution profiles, fixed validation scores; no training/test.'''
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
ROOT=Path('/content/drive/MyDrive/Colab Notebooks/03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi')
E=ROOT/'47_05E_GUNCEL_ESLESIK_20261125T225748_704107Z'
Y=ROOT/'47_04Y_ORTAK_TRAIN_PENCERE_20261125T220516_037942Z'
B=ROOT/'47_03B_YEREL_GLOBAL_MIMARI_20261114T102508_018147Z'
A=ROOT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z'
HASH='50b5da74533f8da707d920892719273eb3b9e9c81bf289d5162c9665aaa5201f'
BASE='Naive_7@ortak'
FEATURES=['egitim_gunluk_ortalama_n_flows','egitim_eksik_ortak_gun_orani','egitim_gercek_sifir_gun_orani','egitim_gunluk_CV','egitim_log_gunluk_7gun_gecikme_korelasyonu','haftasonu_haftaici_ortalama_orani','ilk90_son90_medyan_nispi_degisim','n_common']
SCALES=['10_minutes','1_hour','1_day']
ANA={BASE}|{f'{m}@{s}' for m in ['Ridge','HGB','SARIMA','GRU_MIMO7','LSTM_MIMO7'] for s in SCALES}|{f'{m}_Recursive1@1_day' for m in ['GRU','LSTM']}
CTRL={BASE}|{f'{m}_{st}@1_day_47A' for m in ['Ridge','HGB'] for st in ['Direct7','Recursive1']}|{f'{m}_{st}@1_day' for m in ['GRU','LSTM'] for st in ['MIMO7','Recursive1']}
def check(c,m):
    if not bool(c):raise RuntimeError(m)
def read(p):return pd.read_csv(p,sep='\t',encoding='utf-8-sig')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def parse_bool(x):
    z=x.astype(str).str.lower();check(z.isin(['true','false','1','0']).all(),'invalid boolean');return z.isin(['true','1'])
def analyze(scores,prof,windows,mask,ranks):
    check(len(prof)==270 and prof.kurum_id.is_unique,'profile keys');check(len(windows)==270 and windows.kurum_id.is_unique and set(windows.kurum_id)==set(prof.kurum_id),'window keys')
    check(len(mask)==1484 and mask.kurum_id.nunique()==255 and not mask.duplicated(['kurum_id','tau_utc']).any(),'mask keys')
    check(parse_bool(windows.in_269).sum()==269 and set(windows.loc[~parse_bool(windows.in_269),'kurum_id'])=={281},'common cohort changed')
    p=prof.merge(windows[['kurum_id','n_common','in_269']],on='kurum_id',validate='one_to_one').merge(mask.groupby('kurum_id').size().rename('n_val_weeks'),on='kurum_id',how='left',validate='one_to_one');p.n_val_weeks=p.n_val_weeks.fillna(0).astype(int);p['evaluated']=p.n_val_weeks>0
    check(p.evaluated.sum()==255 and parse_bool(p.loc[p.evaluated,'in_269']).all(),'mask not in common cohort');check(p.n_common.ge(0).all(),'negative window count')
    ids=set(p.loc[p.evaluated,'kurum_id']);check(len(scores)==13770 and not scores.duplicated(['panel','hedef','yapilandirma','kurum_id']).any(),'score count / duplicate');check(np.isfinite(scores.MAE).all() and scores.MAE.ge(0).all(),'invalid MAE')
    check(set(zip(scores.panel,scores.hedef))=={(a,h) for a in ['ANA','GUNLUK_KONTROL'] for h in ['GUN','HAFTA']},'panel keys')
    for h in ['GUN','HAFTA']:
        n=scores[(scores.hedef==h)&(scores.yapilandirma==BASE)].pivot(index='kurum_id',columns='panel',values='MAE');check(len(n)==255 and np.allclose(n.ANA,n.GUNLUK_KONTROL,rtol=1e-9,atol=1e-5),'baseline across panels differs')
    groups={};grows=[];cov=[];cors=[]
    # Fixed 47.3B thresholds; NaN separate; 64 is K per epoch, not fitted to errors.
    def partition(name,col,cond):
        v=p[col];known=v.notna();yes=known&cond(v);groups[name+'_EVET']=yes;groups[name+'_HAYIR']=known&~yes;groups[name+'_TANIMSIZ']=~known
    partition('eksik_ge_05','egitim_eksik_ortak_gun_orani',lambda v:v>=.05)
    partition('sifir_ge_05','egitim_gercek_sifir_gun_orani',lambda v:v>=.05)
    partition('CV_lt_025','egitim_gunluk_CV',lambda v:v<.25)
    partition('CV_ge_1','egitim_gunluk_CV',lambda v:v>=1)
    partition('pencere_lt_K64','n_common',lambda v:v<64)
    groups['TUM']=pd.Series(True,index=p.index)
    for name,g in groups.items():
        sub=p[g];cov.append(dict(profil=name,n_cohort=len(sub),n_eval=int(sub.evaluated.sum()),n_no_eval=int((~sub.evaluated).sum()),n_val_weeks=int(sub.n_val_weeks.sum()),eval_pct=100*sub.evaluated.mean() if len(sub) else np.nan))
    for (panel,h),t in scores.groupby(['panel','hedef']):
        check(set(t.yapilandirma)==(ANA if panel=='ANA' else CTRL),'config mismatch');check(t.groupby('yapilandirma').kurum_id.apply(lambda a:set(a)==ids).all(),'institution mismatch')
        x=t.pivot(index='kurum_id',columns='yapilandirma',values='MAE').sort_index();rr=x.rank(axis=1,method='average');b=x[BASE]
        r=ranks[(ranks.panel==panel)&(ranks.hedef==h)].set_index('yapilandirma').reindex(x.columns);check(len(r)==len(x.columns) and np.allclose(x.mean(),r.makro_MAE,rtol=1e-9,atol=1e-5),'47E macro mismatch')
        for name,g in groups.items():
            ii=sorted(ids&set(p.loc[g,'kurum_id']));n=len(ii)
            if not n:continue
            xb=x.loc[ii];bb=b.loc[ii]
            for m in x:
                delta=xb[m]-bb;positive=bb>0;rel=delta[positive]/bb[positive]
                grows.append(dict(panel=panel,hedef=h,profil=name,yapilandirma=m,n_kurum=n,n_rel_defined=int(positive.sum()),makro_MAE=xb[m].mean(),medyan_MAE=xb[m].median(),ort_fark_Naive=delta.mean(),medyan_fark_Naive=delta.median(),medyan_nispi_fark_pct=100*rel.median() if len(rel) else np.nan,naive_gecen=int((delta<0).sum()),naive_esit=int((delta==0).sum()),ortalama_sira=rr.loc[ii,m].mean()))
        pp=p.set_index('kurum_id').reindex(x.index)
        for m in x:
            if m==BASE:continue
            rel=(x[m]-b)/b.where(b>0)
            for f in FEATURES:
                ok=np.isfinite(pp[f])&np.isfinite(rel);n=int(ok.sum());rho=float(spearmanr(pp.loc[ok,f],rel[ok]).statistic) if n>=10 and pp.loc[ok,f].nunique()>1 and rel[ok].nunique()>1 else np.nan
                cors.append(dict(panel=panel,hedef=h,yapilandirma=m,train_feature=f,n_defined=n,spearman_rho=rho))
    return p,pd.DataFrame(cov),pd.DataFrame(grows),pd.DataFrame(cors)
def critical(pairs):
    check(len(pairs)==378 and not pairs.duplicated(['panel','hedef','ref','cmp']).any(),'pair table count')
    specs={'ANA':[('Ridge@1_day','GRU_Recursive1@1_day'),('Ridge@1_day','HGB@1_hour'),('HGB@10_minutes','Ridge@1_day'),('HGB@1_hour','GRU_Recursive1@1_day')], 'GUNLUK_KONTROL':[('Ridge_Recursive1@1_day_47A','GRU_Recursive1@1_day'),('HGB_Recursive1@1_day_47A','GRU_Recursive1@1_day'),('Ridge_Direct7@1_day_47A','Ridge_Recursive1@1_day_47A'),('HGB_Direct7@1_day_47A','HGB_Recursive1@1_day_47A')]}
    sel=[]
    for panel,ps in specs.items():
        for h in ['GUN','HAFTA']:
            for a,b in ps:
                z=pairs[(pairs.panel==panel)&(pairs.hedef==h)&(((pairs.ref==a)&(pairs.cmp==b))|((pairs.ref==b)&(pairs.cmp==a)))];check(len(z)==1,'critical pair absent');sel.append(z.iloc[0].to_dict())
    return pd.DataFrame(sel)
def main():
    paths=[E/'47_05E_Kurum_Skorlari.tsv',B/'47_03B_Kurum_Train_Trafik_Profilleri.tsv',Y/'47_04Y_Kurum_Pencere_Kapsami.tsv',A/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv',E/'47_05E_Kurum_Siralari.tsv',E/'47_05E_378_Cift.tsv']
    ep=json.loads((E/'47_05E_Protokol.json').read_text());yp=json.loads((Y/'47_04Y_Protokol.json').read_text());bp=json.loads((B/'47_03B_Protokol.json').read_text());check(ep['status']=='COMPLETE' and ep['schedule_sha256']==HASH and ep['n_kurum']==255,'E protocol');check(yp['status']=='SCHEDULE_COMPLETE' and yp['schedule_sha256']==HASH,'Y protocol');check(bp['profil_train_only'] is True,'B profile protocol')
    s,p,w,m,r,z=map(read,paths);p,c,g,k=analyze(s,p,w,m,r);cp=critical(z)
    out=ROOT/('47_05F_KURUM_PROFIL_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir()
    for name,df in [('Profil_Kapsam',c),('Kurum_Profilleri',p),('Profil_Model_Metrikleri',g),('Spearman_Betimleyici',k),('47E_Kritik_Ciftler',cp)]:df.to_csv(out/f'47_05F_{name}.tsv',sep='\t',index=False,encoding='utf-8-sig')
    (out/'47_05F_Protokol.json').write_text(json.dumps(dict(status='COMPLETE',sources={str(f):sha(f) for f in paths},profiles='47.3B train-only fixed thresholds; n_common<64 additional exploratory K-based flag',no_training=True,no_test=True,limitations=['overlapping groups','descriptive only; no subgroup hypothesis tests','relative MAE excludes zero baseline denominator','no model selection by profile','fixed five seed error averages, not ensemble','Spearman not causal']),indent=2),encoding='utf8')
    print('=== PROFILE COVERAGE (270 cohort / 255 evaluation) ===');print(c.to_string(index=False));print('=== ANA PROFILE TOP 3 BY MACRO MAE (descriptive; n>=10) ===');print(g[(g.panel=='ANA')&(g.n_kurum>=10)].sort_values(['hedef','profil','makro_MAE']).groupby(['hedef','profil'],sort=False).head(3)[['hedef','profil','yapilandirma','n_kurum','makro_MAE','ort_fark_Naive','naive_gecen']].to_string(index=False));print('=== 47E CRITICAL PAIRS | CMP - REF ===');print(cp[['panel','hedef','ref','cmp','ort_fark','CI95_alt','CI95_ust','cmp_iyi','ref_iyi','p_holm_tumu']].to_string(index=False));print('OUT:',out,'| COMPLETE | CPU | no training/test')
def selftest():
    rng=np.random.default_rng(4);ids=np.arange(1,271);ids[-1]=281;evalids=ids[:255];p=pd.DataFrame({'kurum_id':ids});
    for f in FEATURES[:-1]:p[f]=rng.random(270)
    p.loc[0,'egitim_gunluk_CV']=np.nan;w=pd.DataFrame({'kurum_id':ids,'n_common':rng.integers(2,543,270),'in_269':ids!=281});w.loc[w.kurum_id==281,'n_common']=0
    m=pd.DataFrame([(i,j) for i in evalids for j in range(6 if i<=209 else 5)],columns=['kurum_id','tau_utc']);assert len(m)==1484
    s=pd.DataFrame([(panel,h,k,i,float(rng.random()*100)) for panel,ks in [('ANA',ANA),('GUNLUK_KONTROL',CTRL)] for h in ['GUN','HAFTA'] for k in sorted(ks) for i in evalids],columns=['panel','hedef','yapilandirma','kurum_id','MAE']);s.loc[s.yapilandirma==BASE,'MAE']=10.;s.loc[(s.yapilandirma==BASE)&(s.kurum_id==1),'MAE']=0;r=s.groupby(['panel','hedef','yapilandirma'],as_index=False).MAE.mean().rename(columns={'MAE':'makro_MAE'});pp,c,g,k=analyze(s,p,w,m,r);assert len(pp)==270 and c.loc[c.profil=='TUM','n_eval'].iloc[0]==255 and g.loc[g.profil=='TUM','n_rel_defined'].eq(254).all() and c.loc[c.profil=='CV_lt_025_TANIMSIZ','n_eval'].iloc[0]==1
    try:analyze(s.iloc[:-1],p,w,m,r)
    except RuntimeError:pass
    else:raise AssertionError('missing score accepted')
    print('SELFTEST OK: profile join, missing CV, zero baseline, missing score rejection')
if __name__=='__main__':
    if os.getenv('CESNET47F_SELF_TEST')=='1':selftest()
    else:main()
