# -*- coding: utf-8 -*-
"""39: CESNET-TimeSeries26 independent chronological holdout.

Implements the exact pre-registered stage-38 protocol, WITHOUT tuning.
Prerequisites: original institutions.tar.gz; stage-30 first-year cohort;
stage-25 protocol; frozen stage-38 MD and JSON in 06_Python_Kodlari or root.
CPU only: Ridge and sklearn HistGradientBoostingRegressor.
The test target is used only for forward predictions/evaluation; model fits
are strictly on observations earlier than each update boundary.
"""
from __future__ import annotations
import hashlib
import io
import json
import platform
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz'
OUT = ROOT/'03_Deneyler'
PROTO25 = ROOT/'01_Veri_Analizi'/'25_Deney_Protokolu_ve_Sizinti_Denetimi.json'
COHORT30 = OUT/'30_Ilk_Yil_Egitim_Kapsami_ve_Adaylar.tsv'
PROTONAME='38_Bagimsiz_Test_Oncesi_Kilitli_Protokol'
EXPECTED_PROTO_SHA='206a76ac481a632d4e781743390849208b486fd84d47df3817578875866abe9f'
EXPECTED_N=23902
EXPECTED_COHORT=276
EXPECTED_INSTITUTIONS=285
LAGS=(1,24,168)
MIN_MONTH=100
BOOT=2000
SEED=20261110
DATA_START=pd.Timestamp('2023-10-09T00:00:00Z')
INITIAL=pd.Timestamp('2025-10-09T00:00:00Z')
TEST_END=pd.Timestamp('2026-06-30T22:00:00Z')
FIRST_YEAR_END=pd.Timestamp('2024-10-09T00:00:00Z')
HGB_PARAMS=dict(loss='squared_error',learning_rate=0.06,max_iter=100,
                max_leaf_nodes=15,max_depth=5,min_samples_leaf=50,
                l2_regularization=1.0,early_stopping=False,random_state=42)
STRATEGIES=('ridge_sabit','ridge_aylik_expanding','hgb_sabit','hgb_aylik_expanding')
PAIRS=(('hgb_aylik_expanding','hgb_sabit'),
       ('ridge_aylik_expanding','ridge_sabit'),
       ('hgb_aylik_expanding','ridge_aylik_expanding'),
       ('hgb_aylik_expanding','ridge_sabit'))

# Fail BEFORE reading any independent test values if protocol/cohort differs.
def frozen_path(suffix):
    choices=[ROOT/'06_Python_Kodları'/f'{PROTONAME}.{suffix}',
             ROOT/f'{PROTONAME}.{suffix}']
    for p in choices:
        if p.is_file(): return p
    raise FileNotFoundError('38. asama kilitli dosyasi yok; onceki dosyayi DEGISIKLIK YAPMADAN Drive\'a yukleyin: '+str(choices))

for path in (ARCHIVE,PROTO25,COHORT30):
    if not path.is_file(): raise FileNotFoundError(path)
md_path=frozen_path('md')
json_path=frozen_path('json')
md_hash=hashlib.sha256(md_path.read_bytes()).hexdigest()
lock=json.loads(json_path.read_text(encoding='utf-8'))
if md_hash != EXPECTED_PROTO_SHA or lock['sha256']!=EXPECTED_PROTO_SHA:
    raise RuntimeError('38. asama kilitli protokol hash uyusmazligi! Test acilmadi.')
if (int(lock['cohort'])!=EXPECTED_COHORT or int(lock['minimum_monthly_samples'])!=MIN_MONTH or
    int(lock['bootstrap_reps'])!=BOOT or int(lock['bootstrap_seed'])!=SEED or
    lock['test_start_utc']!='2025-10-09T00:00:00Z' or
    lock['test_end_exclusive_utc']!='2026-06-30T22:00:00Z' or
    lock['initial_training_end_exclusive_utc']!='2025-10-09T00:00:00Z' or
    tuple(lock['strategies'])!=STRATEGIES or
    lock['primary_strategy']!='hgb_aylik_expanding'):
    raise RuntimeError('38. protokol JSON sabitlerle uyusmuyor; test acilmadi')
p25=json.loads(PROTO25.read_text(encoding='utf-8'))
if int(p25['kurum'])!=EXPECTED_INSTITUTIONS or int(p25['referans_utc_saat'])!=EXPECTED_N:
    raise RuntimeError('25. asama envanter tutarsiz')
cohort=pd.read_csv(COHORT30,sep='\t')
if len(cohort)!=EXPECTED_INSTITUTIONS or 'ilk_egitim_bilgisiyle_aday' not in cohort:
    raise RuntimeError('30. asama kohort dosyasi tutarsiz')
sel=cohort['ilk_egitim_bilgisiyle_aday'].astype(str).str.lower().isin(('true','1'))
IDS=sorted(cohort.loc[sel,'kurum_id'].astype(int).tolist())
if len(IDS)!=EXPECTED_COHORT or len(set(IDS))!=EXPECTED_COHORT:
    raise RuntimeError(f'Kilitli 276 kurum kohortu bulunamadi: {len(IDS)}')

with tarfile.open(ARCHIVE,'r|gz') as tar:
    times=None
    for member in tar:
        if member.name.replace('\\','/')=='institutions/times/times_1_hour.csv':
            with tar.extractfile(member) as src: times=pd.read_csv(io.BytesIO(src.read()))
            break
if times is None or len(times)!=EXPECTED_N: raise RuntimeError('Saat ekseni yok')
when=pd.DatetimeIndex(pd.to_datetime(times['time'],utc=True,errors='raise'))
if not when.equals(pd.date_range(DATA_START,periods=EXPECTED_N,freq='h')):
    raise RuntimeError('Referans UTC saat ekseni farkli')
if not np.array_equal(times['id_time'].to_numpy(),np.arange(EXPECTED_N)):
    raise RuntimeError('Referans id_time bozuk')
def idx(t): return int(np.searchsorted(when.asi8,t.value))
i0=idx(INITIAL)
i_first=idx(FIRST_YEAR_END)
iend=idx(TEST_END)
if i0!=17544 or i_first!=8784 or iend!=EXPECTED_N:
    raise RuntimeError('Kronolojik kesimler farkli')
boundary=[INITIAL+pd.DateOffset(months=i) for i in range(9)] + [TEST_END]
starts=[idx(t) for t in boundary]
if starts[0]!=i0 or starts[-1]!=iend or len(starts)!=10:
    raise RuntimeError('Test aylik sinirlar yanlis')
if not all(starts[i]<starts[i+1] for i in range(9)):
    raise RuntimeError('Test pencereleri sirali degil')
OUT.mkdir(parents=True,exist_ok=True)
# Prevent accidental repeated opening of the independent test or overwriting results.
if list(OUT.glob('39_Test_*')):
    raise RuntimeError('39. asama test sonuc dosyalari zaten mevcut; yeniden kosma/uzerine yazma yasak. Mevcut raporlari inceleyin.')

print('='*80)
print('39 - CESNET / DORT STRATEJI BAGIMSIZ KRONOLOJIK TEST')
print('KILIT: 38 protokolu SHA-256 DOGRULANDI:',md_hash)
print('Kohort:',len(IDS),'| Test: 2025-10-09 00 -- 2026-06-30 21 UTC')
print('9 aylik pencere (sonuncusu kismi); eksik saat sifir yapilmaz.')
print('S1/S2 Ridge, S3/S4 HGB; yeni hiperparametre aramasi YOK | CPU')
print('SONUCLAR KESIFSEL YENIDEN SECIM ICIN KULLANILMAYACAK.')
print('='*80)
start_clock=time.perf_counter()

def metrics(a,p):
    a=np.asarray(a,dtype=np.float64);p=np.asarray(p,dtype=np.float64)
    if len(a)==0 or not np.isfinite(a).all() or not np.isfinite(p).all():
        raise RuntimeError('Metriklerde bos veya sonlu olmayan deger')
    d=np.abs(a-p)
    denom=np.abs(a)+np.abs(p)
    s=np.divide(200*d,denom,out=np.zeros_like(d),where=denom>0)
    total=np.abs(a).sum()
    return {'smape_yuzde':float(s.mean()),'mae':float(d.mean()),
            'rmse':float(np.sqrt(np.mean((a-p)**2))),
            'wape_yuzde':float(100*d.sum()/total) if total else np.nan}

def fit_model(X,z,train_mask,kind,cutoff,k,window):
    if int(train_mask.sum())<500:
        raise RuntimeError(f'Kurum {k}, ay {window}: 500 altinda train')
    tic=time.perf_counter()
    if kind=='ridge': model=Ridge(alpha=1.0,fit_intercept=True,solver='svd')
    else: model=HistGradientBoostingRegressor(**HGB_PARAMS)
    model.fit(X[train_mask],z[train_mask])
    secs=time.perf_counter()-tic
    ceiling=float(z[train_mask].max()+np.log(10.0))
    return (model,ceiling),secs

def predict(state,Xrows):
    return np.expm1(np.clip(state[0].predict(Xrows),0.,state[1]))

monthly_rows=[]; whole_rows=[]; fit_rows=[]; coverage_rows=[]
included_institutions=[]
found_ids=set();seen_ids=set()
# Monthly common outage counts are based on all 285 institution files as recorded;
# strict all-institution absence is determined from the FULL inventory.
any_present=np.zeros(EXPECTED_N,dtype=bool)
with tarfile.open(ARCHIVE,'r|gz') as tar:
    for member in tar:
        name=member.name.replace('\\','/')
        if not (member.isfile() and name.startswith('institutions/agg_1_hour/') and name.endswith('.csv')):
            continue
        if not Path(name).stem.isdigit(): raise RuntimeError('Beklenmeyen kurum dosyasi: '+name)
        k=int(Path(name).stem)
        if k in seen_ids: raise RuntimeError(f'Tekrarlanan kurum {k}')
        seen_ids.add(k)
        with tar.extractfile(member) as src:
            df=pd.read_csv(io.BytesIO(src.read()),usecols=['id_time','n_flows'])
        ids=pd.to_numeric(df['id_time'],errors='raise').to_numpy(dtype=np.int64)
        vals=pd.to_numeric(df['n_flows'],errors='raise').to_numpy(dtype=np.float64)
        if len(np.unique(ids))!=len(ids) or not ((ids>=0)&(ids<EXPECTED_N)).all():
            raise RuntimeError(f'Kurum {k}: id_time bozuk')
        if not np.isfinite(vals).all() or (vals<0).any():
            raise RuntimeError(f'Kurum {k}: n_flows bozuk')
        any_present[ids]=True
        if k not in IDS:
            # For all-institution outage detection, update the mask for every institution.
            continue
        found_ids.add(k)
        y=np.full(EXPECTED_N,np.nan,dtype=np.float64)
        y[ids]=vals
        lag_arr=[]
        valid=np.isfinite(y)
        for lag in LAGS:
            shifted=np.full(EXPECTED_N,np.nan,dtype=np.float64)
            shifted[lag:]=y[:-lag]
            lag_arr.append(shifted)
            valid &= np.isfinite(shifted)
        good=np.flatnonzero(valid)
        if (good<i0).sum()<500:
            raise RuntimeError(f'Kurum {k}: ilk test egitiminde yetersiz satir')
        X=np.stack([np.log1p(v[good]) for v in lag_arr],axis=1)
        z=np.log1p(y[good])
        pos=np.full(EXPECTED_N,-1,dtype=np.int64)
        pos[good]=np.arange(len(good))
        before=good<i0
        assert np.all(good[before]<i0)
        states={}
        for family in ('ridge','hgb'):
            state,cost=fit_model(X,z,before,family,i0,k,1)
            for mode in ('sabit','aylik_expanding'):
                label=f'{family}_{mode}'
                states[label]=state
                fit_rows.append({'kurum_id':k,'strateji':label,'ay_sira':1,
                                 'kesim_haric_utc':str(boundary[0]),'egitim_ornek':int(before.sum()),
                                 'son_egitim_id_time':int(good[before].max()),'fit_saniye':cost,
                                 'paylasilan_ilk_fit':True})
        predictions={s:[] for s in STRATEGIES}
        actual_chunks=[]
        valid_hours_total=0; assessed_hours=0
        for mi in range(9):
            start,end=starts[mi],starts[mi+1]
            m_ids=good[(good>=start)&(good<end)]
            obs=int(np.isfinite(y[start:end]).sum())
            used=len(m_ids) if len(m_ids)>=MIN_MONTH else 0
            coverage_rows.append({'kurum_id':k,'ay_sira':mi+1,'baslangic_utc':str(boundary[mi]),
                                  'bitis_haric_utc':str(boundary[mi+1]),
                                  'takvim_saati':int(end-start),'hedef_gozlenen_saat':obs,
                                  'gecerli_lagli_saat':int(len(m_ids)),
                                  'lag_nedeniyle_kayip':int(obs-len(m_ids)),
                                  'eksik_hedef_saat':int(end-start-obs),
                                  'kullanilan_saat':used,
                                  'yetersiz_ornek_penceresi':bool(len(m_ids)<MIN_MONTH),
                                  'kapsam_yuzde':float(100*used/(end-start))})
            valid_hours_total += len(m_ids)
            # Pre-registered update schedule: update on every boundary after month 1,
            # independently of whether this month's evaluation has >=100 valid samples.
            if mi>0:
                prior=good<start
                if not prior.any() or good[prior].max()>=start:
                    raise RuntimeError('Aylik guncellemede gelecek veri sizintisi')
                for family in ('ridge','hgb'):
                    state,cost=fit_model(X,z,prior,family,start,k,mi+1)
                    label=f'{family}_aylik_expanding'
                    states[label]=state
                    fit_rows.append({'kurum_id':k,'strateji':label,'ay_sira':mi+1,
                                     'kesim_haric_utc':str(boundary[mi]),'egitim_ornek':int(prior.sum()),
                                     'son_egitim_id_time':int(good[prior].max()),'fit_saniye':cost,
                                     'paylasilan_ilk_fit':False})
            if len(m_ids)<MIN_MONTH:
                # Only evaluation is excluded. The just-completed monthly retrain
                # remains available for the next window; all future fits use past data.
                continue
            assessed_hours+=len(m_ids)
            eval_x=X[pos[m_ids]]
            true=y[m_ids]
            actual_chunks.append(true)
            for s in STRATEGIES:
                pred=predict(states[s],eval_x)
                predictions[s].append(pred)
                monthly_rows.append({'kurum_id':k,'ay_sira':mi+1,
                                     'baslangic_utc':str(boundary[mi]),
                                     'bitis_haric_utc':str(boundary[mi+1]),
                                     'ortak_ornek':len(m_ids),'strateji':s,
                                     **metrics(true,pred)})
        if actual_chunks:
            included_institutions.append(k)
            target=np.concatenate(actual_chunks)
            for s in STRATEGIES:
                whole_rows.append({'kurum_id':k,'strateji':s,'ortak_ornek':len(target),
                                   'degerlendirilen_pencere':len(actual_chunks),
                                   **metrics(target,np.concatenate(predictions[s]))})
        if len(found_ids)%25==0 or len(found_ids)==EXPECTED_COHORT:
            print(f'Kurum {len(found_ids):03d}/{EXPECTED_COHORT} | kurum_id={k} | gecerli test={assessed_hours}')
if len(seen_ids)!=EXPECTED_INSTITUTIONS or found_ids!=set(IDS):
    raise RuntimeError('Kurum arsiv envanteri veya kilitli kohort uyusmuyor')
monthly=pd.DataFrame(monthly_rows)
whole=pd.DataFrame(whole_rows)
fits=pd.DataFrame(fit_rows)
coverage=pd.DataFrame(coverage_rows)
if monthly.empty or whole.empty: raise RuntimeError('Testte hic uygun ornek yok')
if monthly.groupby(['kurum_id','ay_sira'])['strateji'].nunique().ne(4).any():
    raise RuntimeError('Dort strateji kurum-ay ortakligi bozuk')
if monthly.groupby(['kurum_id','ay_sira'])['ortak_ornek'].nunique().ne(1).any():
    raise RuntimeError('Dort strateji aylik ornek sayisi esit degil')
if whole.groupby('kurum_id')['strateji'].nunique().ne(4).any():
    raise RuntimeError('Dort strateji kurum bazinda eslesmiyor')
assert coverage.shape[0]==EXPECTED_COHORT*9
assert len(whole)==4*len(included_institutions)
assert monthly['ortak_ornek'].sum()==4*coverage['kullanilan_saat'].sum()
# Regardless of monthly evaluation exclusions, all 9 scheduled model states
# (1 initial + 8 monthly updates) must be logged for every selected institution.
fit_counts=fits.groupby(['kurum_id','strateji']).size().unstack(fill_value=0)
if not (fit_counts['ridge_sabit'].eq(1).all() and
        fit_counts['hgb_sabit'].eq(1).all() and
        fit_counts['ridge_aylik_expanding'].eq(9).all() and
        fit_counts['hgb_aylik_expanding'].eq(9).all()):
    raise RuntimeError('Aylik fit takvimi eksik: 100 ornek filtresi yeniden egitimi etkilememeli')
# Strictly check first month is identical within family, per institution.
first=monthly[monthly.ay_sira==1].pivot(index='kurum_id',columns='strateji',values='smape_yuzde')
if not np.array_equal(first['ridge_sabit'].to_numpy(),first['ridge_aylik_expanding'].to_numpy()):
    raise RuntimeError('Ilk ay Ridge sabit/guncel farkli')
if not np.array_equal(first['hgb_sabit'].to_numpy(),first['hgb_aylik_expanding'].to_numpy()):
    raise RuntimeError('Ilk ay HGB sabit/guncel farkli')
# Final model times are totals per STRATEGY. Initial shared fits are double counted
# as per the frozen protocol, not actual hardware execution time.
whole_summary=whole.groupby('strateji',as_index=False).agg(
    kurum=('kurum_id','nunique'),smape_kurum_medyan=('smape_yuzde','median'),
    wape_kurum_medyan=('wape_yuzde','median'),mae_kurum_medyan=('mae','median'),
    rmse_kurum_medyan=('rmse','median'),degerlendirme_saatleri=('ortak_ornek','sum'))
monthly_summary=monthly.groupby(['ay_sira','strateji'],as_index=False).agg(
    kurum=('kurum_id','nunique'),smape_kurum_medyan=('smape_yuzde','median'),
    mae_kurum_medyan=('mae','median'),wape_kurum_medyan=('wape_yuzde','median'),
    toplam_saat=('ortak_ornek','sum'))
wide=whole.pivot(index='kurum_id',columns='strateji',values='smape_yuzde')
rng=np.random.default_rng(SEED)
paired_rows=[]
for first_s,second_s in PAIRS:
    diff=(wide[first_s]-wide[second_s]).to_numpy(dtype=np.float64)
    # Cluster/bootstrap at institution level; reproducible seed fixed by stage 38.
    boots=np.empty(BOOT,dtype=np.float64)
    for b in range(BOOT):
        samples=rng.integers(0,len(diff),size=len(diff))
        boots[b]=np.median(diff[samples])
    paired_rows.append({'ilk_strateji':first_s,'ikinci_strateji':second_s,
                        'kurum':len(diff),'medyan_eslesik_fark_puan':float(np.median(diff)),
                        'ortalama_eslesik_fark_puan':float(np.mean(diff)),
                        'fark_q25':float(np.quantile(diff,.25)),
                        'fark_q75':float(np.quantile(diff,.75)),
                        'ilk_iyi_kurum':int((diff<0).sum()),'ikinci_iyi_kurum':int((diff>0).sum()),
                        'esit_kurum':int((diff==0).sum()),
                        'bootstrap_yuzde95_alt':float(np.quantile(boots,.025)),
                        'bootstrap_yuzde95_ust':float(np.quantile(boots,.975))})
paired=pd.DataFrame(paired_rows)
wide_month=monthly.pivot(index=['kurum_id','ay_sira'],columns='strateji',values='smape_yuzde').reset_index()
monthly_pairs=[]
for (first_s,second_s) in PAIRS:
    for mo,frame in wide_month.groupby('ay_sira'):
        d=frame[first_s]-frame[second_s]
        monthly_pairs.append({'ay_sira':int(mo),'ilk_strateji':first_s,
                              'ikinci_strateji':second_s,'kurum':int(len(d)),
                              'medyan_eslesik_smape_fark_puan':float(d.median()),
                              'ilk_iyi_kurum':int((d<0).sum()),
                              'ikinci_iyi_kurum':int((d>0).sum())})
monthly_pairs=pd.DataFrame(monthly_pairs)
fit_summary=fits.groupby('strateji',as_index=False).agg(
    fit_olayi=('fit_saniye','size'),fit_saniye=('fit_saniye','sum'))
# Globally common-missing hours are slots with no institution observations.
global_missing=~any_present
hourly_coverage=[]
for mi in range(9):
    begin,end=starts[mi:mi+2]
    subset=coverage[coverage.ay_sira==mi+1]
    hourly_coverage.append({'ay_sira':mi+1,'baslangic_utc':str(boundary[mi]),
                            'bitis_haric_utc':str(boundary[mi+1]),
                            'takvim_saati':end-begin,
                            'tum_kurumlarda_eksik_saat':int(global_missing[begin:end].sum()),
                            'diger_eksik_kurum_saat':int(subset.eksik_hedef_saat.sum()-len(subset)*global_missing[begin:end].sum()),
                            'eksik_hedef_kurum_saat':int(subset.eksik_hedef_saat.sum()),
                            'lag_nedeniyle_kayip_kurum_saat':int(subset.lag_nedeniyle_kayip.sum()),
                            'yetersiz_pencere_sayisi':int(subset.yetersiz_ornek_penceresi.sum()),
                            'degerlendirilen_kurum':int((subset.kullanilan_saat>0).sum()),
                            'toplam_kullanilan_kurum_saat':int(subset.kullanilan_saat.sum())})
hourly_coverage=pd.DataFrame(hourly_coverage)
# This is intentionally a permanent test read; never rerun as another model-selection round.
files={
 '39_Test_Kurum_Ay_Dort_Strateji_Metrikleri.tsv':monthly,
 '39_Test_Kurum_Tum_Donem_Dort_Strateji_Metrikleri.tsv':whole,
 '39_Test_Dort_Strateji_Tum_Donem_Ozet.tsv':whole_summary,
 '39_Test_Dort_Strateji_Aylik_Ozet.tsv':monthly_summary,
 '39_Test_Tum_Donem_Eslesik_SMAPE_ve_Bootstrap.tsv':paired,
 '39_Test_Aylik_Eslesik_SMAPE.tsv':monthly_pairs,
 '39_Test_Kurum_Ay_Kapsam_ve_Eksiklik.tsv':coverage,
 '39_Test_Aylik_Ortak_Kesinti_ve_Kapsam.tsv':hourly_coverage,
 '39_Test_Fit_Olaylari.tsv':fits,
 '39_Test_Fit_Maliyeti.tsv':fit_summary,
}
for filename,df in files.items():
    p=OUT/filename
    if p.exists():
        raise RuntimeError(f'39. asama mevcut test ciktisi uzerine YAZMAK YASAK: {p}')
    df.to_csv(p,sep='\t',index=False,encoding='utf-8-sig',float_format='%.8f')
    print('Kaydedildi:',p,'| satir:',len(df))
metadata={'asama':39,'bagimsiz_test':True,'kilitli_protokol_md_sha256':md_hash,
          'python':platform.python_version(),'numpy':np.__version__,
          'pandas':pd.__version__,'sklearn':sklearn.__version__,
          'cohort_kurum':len(IDS),'degerlendirilen_kurum':len(included_institutions),
          'test_baslangic':str(INITIAL),'test_bitis_haric':str(TEST_END),
          'test_takvim_saati':int(iend-i0),
          'global_eksik_saat':int(global_missing[i0:iend].sum()),
          'ortak_kurum_saat':int(coverage.kullanilan_saat.sum()),
          'aylik_guncelleme':'testte her ayin 9unda (degerlendirme <100 olsa da), sadece gecmis hedeflerle expanding',
          'min_ornek':MIN_MONTH,'bootstrap_reps':BOOT,'bootstrap_seed':SEED,
          'hgb_params':HGB_PARAMS,'ridge_params':{'alpha':1.0,'fit_intercept':True,'solver':'svd'},
          'birincil_aday':'hgb_aylik_expanding','birincil_metric':'kurum tum test smape medyani',
          'notlar':['Ilk fit iki stratejinin karsilastirmali maliyetine dahil; gercekte tek fit calisti.',
                    'Aylarin bazilari <100 ornek nedeniyle yalnizca degerlendirmeden ortak dislandi; aylik fit atlanmadi.',
                    'Gecmis saatlerden n_flows lag girdileri test sirasinda kullanildi; gelecek hedefi kullanilmadi.',
                    'Bootstrap kurum duzeyinde, ortak zamansal soklar nedeniyle kesin bagimsizlik iddiasi yok.',
                    'Bundan sonra bu test ustunde model secimi veya hiperparametre degisimi yapilmaz.']}
metap=OUT/'39_Test_Kilitli_Protokol_ve_Ortam.json'
if metap.exists(): raise RuntimeError('39 test metadata zaten var; uzerine yazilmiyor')
metap.write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
print('\n=== BAGIMSIZ TEST / KURUM MEDYANLARI ===')
print(whole_summary.to_string(index=False,float_format=lambda v:f'{v:.5f}'))
print('\n=== BAGIMSIZ TEST / ESLESIK SMAPE VE %95 BOOTSTRAP ===')
print(paired.to_string(index=False,float_format=lambda v:f'{v:.5f}'))
print('\n=== BAGIMSIZ TEST / AYLIK KURUM MEDYANLARI ===')
print(monthly_summary.pivot(index='ay_sira',columns='strateji',values='smape_kurum_medyan').to_string(float_format=lambda v:f'{v:.4f}'))
print('\n=== TEST KAPSAMI VE ORTAK EKSIK SAATLER ===')
print(hourly_coverage.to_string(index=False))
print('\n=== FIT MALİYETI (SADECE FIT) ===')
print(fit_summary.to_string(index=False,float_format=lambda v:f'{v:.3f}'))
print('Toplam sure (s):',round(time.perf_counter()-start_clock,2))
print('39 TAMAMLANDI. BAGIMSIZ TEST ACILDI: SONUCLARA GORE PROTOKOL DEGISTIRMEYIN.')
