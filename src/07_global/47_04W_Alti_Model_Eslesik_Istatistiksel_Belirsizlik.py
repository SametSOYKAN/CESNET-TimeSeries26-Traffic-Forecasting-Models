"""47.4W: fixed-cohort exploratory comparisons; no training, no raw data or test targets."""
from pathlib import Path
from itertools import combinations
from datetime import datetime, timezone
import os, json, hashlib, tempfile
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
ROOT=Path('/content/drive/MyDrive/Colab Notebooks/03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi')
SOURCE=ROOT/'47_04V_ALTI_MODEL_ESLESIK_20261125T212354_730197Z'
SCALES=('10_minutes','1_hour','1_day')
MODELS=('Naive_7','Ridge','HGB','SARIMA','LSTM','GRU')

def check(x,msg):
    if not bool(x): raise RuntimeError(msg)

def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); out=np.empty_like(p)
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out

def analyze(scores, macro, B=10000, seed=47):
    cols=['hedef','olcek','model','kurum_id','MAE','MASE']
    check(set(cols)<=set(scores),'Eksik 47V kolonlari')
    check(len(scores)==9180 and not scores.duplicated(cols[:4]).any(),'9180 benzersiz skor beklenir')
    check(set(scores.hedef)=={'GUN','HAFTA'} and set(scores.olcek)==set(SCALES) and set(scores.model)==set(MODELS),'Grup uyumsuz')
    check(np.isfinite(scores.MAE).all() and (scores.MAE>=0).all(),'MAE gecersiz')
    check(len(macro)==36 and not macro.duplicated(cols[:3]).any(),'36 makro satir beklenir')
    a=scores.groupby(cols[:3]).MAE.mean().sort_index(); b=macro.set_index(cols[:3]).makro_MAE.sort_index()
    check(a.index.equals(b.index) and np.allclose(a,b,rtol=1e-10,atol=1e-6),'47V makro MAE uyusmaz')
    ids=sorted(scores.kurum_id.unique());check(len(ids)==255,'255 kurum beklenir')
    rng=np.random.default_rng(seed); draws=rng.integers(0,255,size=(B,255))
    rows=[]; ranks=[]; cohort_rows=[]
    for h in ('GUN','HAFTA'):
        z=scores[scores.hedef==h].pivot(index='kurum_id',columns=['olcek','model'],values='MAE').reindex(ids)
        check(z.shape==(255,18) and not z.isna().any().any(),'Eksik eslesme')
        base=z[('1_day','Naive_7')]
        for s in SCALES:check(np.allclose(base,z[(s,'Naive_7')],rtol=1e-10,atol=1e-6),'Naive olcek farki')
        # The identical baseline is represented once across the three scales.
        configs=[('ortak','Naive_7')]+[(s,m) for s in SCALES for m in MODELS[1:]]
        x=pd.DataFrame({f'{m}@{s}':base if m=='Naive_7' else z[(s,m)] for s,m in configs},index=ids)
        for name,val in x.rank(axis=1,method='average').mean().items():ranks.append(dict(hedef=h,yapilandirma=name,ortalama_sira=val))
        for (s,m),(t,n) in combinations(configs,2):
            u=(base if m=='Naive_7' else z[(s,m)]).to_numpy();v=(base if n=='Naive_7' else z[(t,n)]).to_numpy();d=v-u
            # Same resampled institution indices for every comparison; no independent-week resampling.
            means=d[draws].mean(axis=1);lo,hi=np.quantile(means,[.025,.975]);med=np.median(d)
            p=1. if np.all(d==0) else float(wilcoxon(d,alternative='two-sided',zero_method='wilcox',method='auto').pvalue)
            pos=d[d>0]; top10=float(np.sort(pos)[-10:].sum()/pos.sum()*100) if len(pos) else np.nan
            cat='ayni_olcek' if s==t or m=='Naive_7' else ('ayni_model_farkli_olcek' if m==n else 'farkli_model_olcek')
            rows.append(dict(hedef=h,ref=f'{m}@{s}',cmp=f'{n}@{t}',kategori=cat,n_kurum=255,ref_MAE=u.mean(),cmp_MAE=v.mean(),ort_fark=d.mean(),medyan_fark=med,CI95_alt=lo,CI95_ust=hi,cmp_iyi=int((d<0).sum()),ref_iyi=int((d>0).sum()),esit=int((d==0).sum()),pozitif_kayip_top10_yuzde=top10,p_wilcoxon=p))
    out=pd.DataFrame(rows);check(len(out)==240,'240 cift beklenir')
    out['p_holm_hedef']=out.groupby('hedef')['p_wilcoxon'].transform(holm)
    out['p_holm_tumu']=holm(out.p_wilcoxon)
    return out,pd.DataFrame(ranks)

def run(src,folder,B,seed):
    f=src/'47_04V_Kurum_Bazli_Metrikler.tsv';g=src/'47_04V_Makro_Metrikler.tsv'
    scores=pd.read_csv(f,sep='\t');macro=pd.read_csv(g,sep='\t')
    out,ranks=analyze(scores,macro,B,seed)
    folder.mkdir(parents=True,exist_ok=False)
    out.to_csv(folder/'47_04W_240_Eslesik_Karsilastirma.tsv',sep='\t',index=False,encoding='utf-8-sig')
    ranks.to_csv(folder/'47_04W_16_Yapilandirma_Kurum_Siralari.tsv',sep='\t',index=False,encoding='utf-8-sig')
    (folder/'47_04W_Protokol.json').write_text(json.dumps(dict(source=str(src),sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (f,g)},B=B,seed=seed,n=255,pairs=240,CI='pointwise percentile institution bootstrap',holm='120 per target and 240 overall',limitations=['exploratory validation','institution independence assumed for inferential interpretation','same observed weeks and trained models conditional','single training seed','not causal scale or architecture effect','Wilcoxon symmetry assumption']),indent=2),encoding='utf8')
    print('=== 47.4W | 255 KURUM / 16 BENZERSIZ YAPILANDIRMA / 240 CIFT ===')
    print('Bootstrap:',B,'Seed:',seed,'| negatif fark CMP lehine; CI noktasal, Holm p kesifsel')
    chosen=[('GUN','Ridge@1_day','HGB@10_minutes'),('GUN','Naive_7@ortak','GRU@10_minutes'),('GUN','Naive_7@ortak','HGB@1_hour'),('HAFTA','LSTM@1_day','Ridge@1_day'),('HAFTA','Naive_7@ortak','LSTM@1_day'),('HAFTA','Naive_7@ortak','Ridge@1_day')]
    for h,a,b in chosen:
        q=out[(out.hedef==h)&(((out.ref==a)&(out.cmp==b))|((out.ref==b)&(out.cmp==a)))]
        check(len(q)==1,'Kritik cift bulunamadi');print(q[['hedef','ref','cmp','ort_fark','medyan_fark','CI95_alt','CI95_ust','cmp_iyi','ref_iyi','p_holm_tumu']].to_string(index=False,float_format=lambda x:f'{x:.6g}'))
    print('\n=== ORTALAMA KURUM SIRALARI ===');print(ranks.sort_values(['hedef','ortalama_sira']).to_string(index=False))
    print('OUT:',folder);print('BITTI: yeni egitim yok; test yok; GPU gerekmez.')

def selftest():
    rng=np.random.default_rng(14); rows=[]
    for h in ('GUN','HAFTA'):
        base=rng.uniform(100,1000,255)
        for s in SCALES:
            for m in MODELS:
                v=base if m=='Naive_7' else base+rng.normal(0,20,255)
                rows.extend(dict(hedef=h,olcek=s,model=m,kurum_id=i,MAE=x,MASE=x/100) for i,x in enumerate(v))
    scores=pd.DataFrame(rows);macro=scores.groupby(['hedef','olcek','model'],as_index=False).MAE.mean().rename(columns={'MAE':'makro_MAE'})
    assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06])
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);scores.to_csv(p/'47_04V_Kurum_Bazli_Metrikler.tsv',sep='\t',index=False);macro.to_csv(p/'47_04V_Makro_Metrikler.tsv',sep='\t',index=False);run(p,p/'W',200,47)
        assert len(pd.read_csv(p/'W/47_04W_240_Eslesik_Karsilastirma.tsv',sep='\t'))==240
    try:analyze(scores.iloc[:-1],macro,10,47)
    except RuntimeError:pass
    else:raise AssertionError('Eksik skor kabul edildi')
    print('SELFTEST BASARILI')

if __name__=='__main__':
    if os.getenv('CESNET47W_SELF_TEST')=='1':selftest()
    else:
        B=int(os.getenv('CESNET47W_BOOT','10000'));check(1000<=B<=50000,'Bootstrap 1000-50000 arasi')
        src=Path(os.getenv('CESNET47W_V_DIR',str(SOURCE)))
        run(src,ROOT/('47_04W_ALTI_MODEL_BELIRSIZLIK_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')),B,47)
