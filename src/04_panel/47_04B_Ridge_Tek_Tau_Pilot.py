# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | Deney 47.4B | RIDGE TEK-TAU PILOT (CPU).

- t1/t2 YOK. Pazartesi 00:00 UTC ortak tahmin baslangici (tau).
- 10 dk, 1 saat ve 1 gun ayri Ridge modelleri; 7 TAM gunun recursive tahmini.
- Sabit egitim: 2023-10-09 <= zaman < 2025-07-01.
- Tahmin anindaki bilgi: yalnizca zaman < tau; gecmis validation gozlemleri olabilir.
- 2025-10-09 ve sonrasi HEDEF n_flows degerleri analiz edilmez.
- 47.4A maskesi onceden tanimlanir; model skoru sonrasinda yeniden secilmez.
- Pilot 5 kurum x ilk 3 validation haftasi; SONUC NIHAl MODEL SIRALAMASI DEGILDIR.
- Tarihsel testin sonuclari daha once incelendigi icin KOR BAGIMSIZ TEST DEGILDIR.
- Haftalik R2 tek bir hafta icin hesaplanmaz; karsilastirma kurum bazlidir.

GOOGLE COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    import runpy
    runpy.run_path('/content/drive/MyDrive/Colab Notebooks/47_04B_Ridge_Tek_Tau_Pilot.py',run_name='__main__')

Env: CESNET47B_A_DIR=... (47.4A cikti dizini), CESNET47B_N_INST=5,
     CESNET47B_N_WEEKS=3, CESNET47_ARCHIVE=..., CESNET47_REPORT_ROOT=...
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = Path(os.environ.get('CESNET47_ARCHIVE',str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
OUT_ROOT = Path(os.environ.get('CESNET47_REPORT_ROOT',str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
A_DEFAULT = OUT_ROOT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z'
A_DIR = Path(os.environ.get('CESNET47B_A_DIR',str(A_DEFAULT)))
FIRST = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END = pd.Timestamp('2025-10-09T00:00:00Z')
SCALES = ('10_minutes','1_hour','1_day')
SPDAY = {'10_minutes':144,'1_hour':24,'1_day':1}
LAGS = {'10_minutes':(1,144,1008),'1_hour':(1,24,168),'1_day':(1,2,7)}
MIN_ROWS = {'10_minutes':1000,'1_hour':300,'1_day':60}
NS_DAY = 86_400_000_000_000
AXIS_FILES = {s:f'institutions/times/times_{s}.csv' for s in SCALES}
RE_DATA = re.compile(r'^institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv$')
N_INST = int(os.environ.get('CESNET47B_N_INST','5'))
N_WEEKS = int(os.environ.get('CESNET47B_N_WEEKS','3'))
ALPHA = 1.0
PRED_CAP_FACTOR = 5.0


def check(ok,msg):
    if not ok:
        raise RuntimeError(msg)


def save_tsv(rows, cols, path):
    df = pd.DataFrame(rows,columns=cols)
    df.to_csv(path,sep='\t',encoding='utf-8-sig',index=False)
    print(f'  Kaydedildi: {path.name}, satir={len(df)}')
    return df


def load_protocol():
    required = {'47_04A_Ozet.json','47_04A_Ilk_Yil_Kurum_Kohortu.tsv',
                '47_04A_Ortak_Uygun_Kurum_Haftalar.tsv'}
    check(A_DIR.is_dir(),f'47.4A klasoru bulunamadi: {A_DIR}')
    check(all((A_DIR/n).is_file() for n in required), '47.4A rapor dosyalari eksik')
    summary = json.loads((A_DIR/'47_04A_Ozet.json').read_text(encoding='utf-8'))
    check(summary['kohort']==270 and summary['ortak_maske_uygun_kurum_hafta']==1484,
          '47.4A ozet beklenen sabit protokolden farkli')
    check(summary.get('test_donemi_n_flows_analiz_edildi') is False,
          '47.4A test ayirimi dogrulanamadi')
    cohort = pd.read_csv(A_DIR/'47_04A_Ilk_Yil_Kurum_Kohortu.tsv',sep='\t')
    check(len(cohort)==285,'47.4A kurum sayisi 285 degil')
    boolcol = 'uc_olcek_ilk_yil_enaz_90_yuzde_kapsam'
    check({'kurum_id',boolcol}.issubset(cohort.columns),'47.4A kohort sutunlari eksik')
    flag = cohort[boolcol].astype(str).str.strip().str.lower().isin(('true','1','1.0'))
    ids = sorted(cohort.loc[flag,'kurum_id'].astype(int).unique().tolist())
    check(len(ids)==270,'270 kurumluk aday kohortla tutarsizlik var')
    good = pd.read_csv(A_DIR/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv',sep='\t')
    check(len(good)==1484,'47.4A ortak maske satir sayisi farkli')
    check({'kurum_id','tau_utc','ortak_maske'}.issubset(good.columns),'47.4A hafta sutunlari eksik')
    check(good['ortak_maske'].astype(str).str.lower().isin(['true','1']).all(),
          'Uygun hafta dosyasinda ortak maske disi satir var')
    good['tau_utc'] = pd.to_datetime(good['tau_utc'],utc=True)
    check(good[['kurum_id','tau_utc']].drop_duplicates().shape[0]==len(good),
          '47.4A ortak maske kurum-tau tekrarli')
    check(good['kurum_id'].isin(ids).all(),'47.4A maskede kohort disi kurum var')
    check(((good['tau_utc'] >= TRAIN_END)&
           (good['tau_utc']+pd.Timedelta(days=7)<=VALID_END)&
           (good['tau_utc'].dt.weekday==0)&
           (good['tau_utc'].dt.hour==0)).all(), '47.4A tau protokol disi')
    check(N_INST>0 and N_WEEKS>0,'Pilot kurum/hafta sayilari pozitif olmali')
    pick_ids = ids[:N_INST]
    tau_options = sorted(good['tau_utc'].unique())
    pick_taus = tau_options[:N_WEEKS]
    chosen=good.loc[good['kurum_id'].isin(pick_ids)&good['tau_utc'].isin(pick_taus)].copy()
    return ids, chosen, pick_taus


def load_axes():
    axes={}
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for m in tar:
            if not m.isfile(): continue
            name=m.name.replace('\\','/').lstrip('./')
            if name not in AXIS_FILES.values():continue
            scale = next(s for s in SCALES if AXIS_FILES[s]==name)
            check(scale not in axes,f'Tekrarlanan zaman ekseni: {scale}')
            with tar.extractfile(m) as f:
                df=pd.read_csv(io.BytesIO(f.read()),usecols=['id_time','time'])
            idt=pd.to_numeric(df['id_time'],errors='coerce').to_numpy(dtype=float)
            check(np.isfinite(idt).all() and np.array_equal(idt.astype('int64'),np.arange(len(idt))),
                  f'Zaman ekseni id_time bozuk: {scale}')
            dates=pd.DatetimeIndex(pd.to_datetime(df['time'],utc=True,errors='coerce'))
            check(dates.notna().all() and dates.is_monotonic_increasing and dates.is_unique,
                  f'Zaman ekseni hatali: {scale}')
            axes[scale]=dates
            print(f'  Zaman ekseni {scale}: {len(dates):,}')
            if len(axes)==3:break
    check(len(axes)==3,'Zaman eksenleri arşivde eksik')
    return axes


def read_one(f,axis,scale):
    """Pre-test id_time kesimi, hedef n_flows numerik analizinden ONCE uygulanir."""
    raw=pd.read_csv(io.BytesIO(f.read()),usecols=['id_time','n_flows'],dtype=str)
    idnum=pd.to_numeric(raw['id_time'],errors='coerce').to_numpy(dtype=float)
    good_id=np.isfinite(idnum)&(idnum>=0)&(idnum<len(axis))&(idnum==np.floor(idnum))
    raw_ids=idnum[good_id].astype(np.int64)
    absolute_slot = axis.asi8[raw_ids]//(NS_DAY//SPDAY[scale])
    start_slot=FIRST.value//(NS_DAY//SPDAY[scale])
    ix=absolute_slot-start_slot
    nslots=int((VALID_END-FIRST)/pd.Timedelta(days=1))*SPDAY[scale]
    within=(ix>=0)&(ix<nslots)
    ix=ix[within]
    # IMPORTANT: test tarihli satirlarin n_flows degerleri asla numerik hale getirilmez
    vals_raw=raw.loc[good_id,'n_flows'].to_numpy()[within]
    dup=pd.Index(ix).duplicated(keep=False)
    y=pd.to_numeric(pd.Series(vals_raw),errors='coerce').to_numpy(dtype=float)
    valid=np.isfinite(y)&(y>=0)&(y==np.floor(y))&(y<=9e15)&(~dup)
    dense=np.full(nslots,np.nan)
    dense[ix[valid].astype(np.int64)]=y[valid]
    return dense,{'gelen_pretest':int(len(ix)),'gecersiz_veya_tekerrur':int((~valid).sum()),
                  'gecerli_pretest':int(valid.sum())}


def calendar_features(index,slots_day):
    """Yalnizca zamanin takvim bilgisi kullanilir (bilinen geleceksel kovaryatlar)."""
    idx=np.asarray(index,dtype=np.int64)
    d=idx//slots_day
    pos=idx%slots_day
    dow=d%7  # 2023-10-09 Pazartesi
    return np.column_stack([
        np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),
        np.sin(2*np.pi*pos/slots_day),np.cos(2*np.pi*pos/slots_day)])


def make_matrix(z,idx,scale):
    lags=LAGS[scale]
    xs=[np.log1p(z[idx-lag]) for lag in lags]
    xs.append(calendar_features(idx,SPDAY[scale]))
    return np.column_stack(xs[:3]+[xs[3]])


def train_one(y,scale):
    stop=int((TRAIN_END-FIRST)/pd.Timedelta(days=1))*SPDAY[scale]
    lmax=max(LAGS[scale]); t=np.arange(lmax,stop,dtype=np.int64)
    ok=np.isfinite(y[t])
    for lag in LAGS[scale]:ok &= np.isfinite(y[t-lag])
    tt=t[ok]
    check(len(tt)>=MIN_ROWS[scale],f'{scale}: egitim satiri cok az: {len(tt)}')
    train_y=y[tt]
    model=make_pipeline(StandardScaler(),Ridge(alpha=ALPHA))
    started=time.perf_counter()
    model.fit(make_matrix(y,tt,scale),np.log1p(train_y))
    sec=time.perf_counter()-started
    cap=max(0.0,float(np.nanmax(y[:stop]))*PRED_CAP_FACTOR)
    return model,cap,{'olcek':scale,'egitim_ornek':len(tt),
                      'egitim_son_utc_haric':str(TRAIN_END),
                      'ridge_alpha':ALPHA,'y_log1p':True,
                      'lag_adimlari':str(LAGS[scale]),
                      'sinir_sadece_egitimden':cap,
                      'egitim_saniye':sec}


def forecast(model,series,scale,tau,cap):
    perday=SPDAY[scale]
    k=int((tau-FIRST)/pd.Timedelta(days=1))*perday
    horizon=7*perday
    check(k>=7*perday and k+horizon<=len(series),f'{scale}: horizon kapsam disi')
    # Bilinmeyen hedef haftanin butun gerceklerini gizle (strict leakage guard).
    available=np.full(k+horizon,np.nan)
    available[:k]=series[:k]
    preds=np.empty(horizon,dtype=float)
    t0=time.perf_counter()
    for i,t in enumerate(range(k,k+horizon)):
        check(all(t-l>=0 and np.isfinite(available[t-l]) for l in LAGS[scale]),
              f'{scale}: tau={tau}, {i}. adimda GECMIS EKSIK')
        x=make_matrix(available,np.array([t],dtype=np.int64),scale)
        logv=float(model.predict(x)[0])
        # Patlayan recursive tahminleri ONCEDEN tanimli, egitim-temelli sinira cek.
        v=float(np.expm1(np.clip(logv,0,np.log1p(cap))))
        available[t]=v
        preds[i]=v
    dur=time.perf_counter()-t0
    return preds.reshape(7,perday).sum(axis=1),dur


def complete_shared_days(series):
    n_train=int((TRAIN_END-FIRST)/pd.Timedelta(days=1))
    mats={s:series[s][:n_train*SPDAY[s]].reshape(n_train,SPDAY[s]) for s in SCALES}
    full=np.logical_and.reduce([np.isfinite(mats[s]).all(axis=1) for s in SCALES])
    sums={s:np.sum(mats[s],axis=1) for s in SCALES}
    same=np.isclose(sums['10_minutes'],sums['1_hour'],rtol=0,atol=1e-6)&\
         np.isclose(sums['1_hour'],sums['1_day'],rtol=0,atol=1e-6)
    target=np.where(full&same,sums['1_day'],np.nan)
    return target, int(np.isfinite(target).sum())


def mase_denominators(y):
    good=np.isfinite(y[7:])&np.isfinite(y[:-7])
    a=np.abs(y[7:][good]-y[:-7][good])
    den_day=float(a.mean()) if len(a)>0 and a.mean()>0 else float('nan')
    # Takvim haftalari 2023-10-09 Pazartesi'den baslar.
    week=np.array([np.sum(y[j:j+7]) if np.isfinite(y[j:j+7]).all() else np.nan
                   for j in range(0,len(y)-6,7)],dtype=float)
    is_pair=np.isfinite(week[1:])&np.isfinite(week[:-1])
    aw=np.abs(week[1:][is_pair]-week[:-1][is_pair])
    den_week=float(aw.mean()) if len(aw)>0 and aw.mean()>0 else float('nan')
    return den_day,den_week,int(good.sum()),int(is_pair.sum())


def metrics(real,pred,denom):
    a=np.asarray(real,dtype=float); p=np.asarray(pred,dtype=float)
    check(len(a)==len(p) and len(a)>0,'Bos veya farkli uzunluklu metrik girdisi')
    check(np.isfinite(a).all() and np.isfinite(p).all(),'Metrikte NaN/Inf var')
    error=np.abs(a-p)
    div=np.abs(a)+np.abs(p)
    smape=float(np.mean(np.divide(200*error,div,out=np.zeros_like(error),where=div>0)))
    mae=float(error.mean())
    rmse=float(np.sqrt(np.mean((a-p)**2)))
    wape=float(error.sum()/np.abs(a).sum()*100) if np.abs(a).sum()>0 else None
    r2=float(1-np.sum((a-p)**2)/np.sum((a-a.mean())**2)) if len(a)>=2 and np.var(a)>0 else None
    mase=float(mae/denom) if np.isfinite(denom) and denom>0 else None
    return {'SMAPE_yuzde':smape,'MAE':mae,'RMSE':rmse,'WAPE_yuzde':wape,
            'R2':r2,'MASE':mase}


def main():
    check(ARCHIVE.is_file(),f'CESNET arsivi yok: {ARCHIVE}')
    ids,mask,chosen_taus=load_protocol()
    pick_ids=ids[:N_INST]
    print('='*80)
    print('CESNET-TimeSeries26 | DENEY 47.4B | RIDGE PILOT / TEK TAU')
    print('T1/T2 YOK | TEST KOR OLDUGU IDDIA EDILMEZ | TEST HEDEFLERI KULLANILMAZ')
    print('Sabit model egitimi: ', FIRST, '..',TRAIN_END,'(haric)')
    print('Dogru validasyon: ', TRAIN_END,'..',VALID_END,'(haric)')
    print('Aden gelen kurum kohortu: ',len(ids),'; pilot secimi:',pick_ids)
    print('Pilot takvim haftalari:',[str(pd.Timestamp(t)) for t in chosen_taus])
    print('Ortak maske uyan pilot kurum-hafta:',len(mask))
    print('47.4A klasoru:', A_DIR)
    print('Bu PILOT bir hipotez testi / nihai model siralamasi DEGILDIR')
    print('='*80)
    axes=load_axes()
    series={i:{} for i in pick_ids}
    info={}
    seen=set()
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for m in tar:
            if not m.isfile():continue
            name=m.name.replace('\\','/').lstrip('./')
            match=RE_DATA.fullmatch(name)
            if not match:continue
            scale, sid=match.groups()
            inst=int(sid)
            if inst not in series:continue
            check((inst,scale) not in seen,f'Yinelenen kurum-olcek: {inst}/{scale}')
            seen.add((inst,scale))
            with tar.extractfile(m) as f:
                arr,counts=read_one(f,axes[scale],scale)
            series[inst][scale]=arr
            info[(inst,scale)]=counts
            print(f'  Okundu: kurum={inst}, olcek={scale}, pretest_gecti={counts["gecerli_pretest"]}')
    for inst in pick_ids:
        check(set(series[inst])==set(SCALES),f'{inst}: eksik olcek')
    out=OUT_ROOT/('47_04B_RIDGE_PILOT_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    dayrows=[]; weekrows=[]; trainrows=[]; issues=[]; denoms={}
    grouped={int(i):list(g['tau_utc']) for i,g in mask.groupby('kurum_id')}
    for inst in pick_ids:
        local=series[inst]
        daily_train,nshared=complete_shared_days(local)
        dd,dw,pd_count,pw_count=mase_denominators(daily_train)
        denoms[inst]=(dd,dw)
        models={}; caps={}
        for scale in SCALES:
            try:
                model,cap,meta=train_one(local[scale],scale)
                models[scale]=model;caps[scale]=cap
                trainrows.append({'kurum_id':inst,**meta,
                                  'ortak_tam_egitim_gun':nshared,
                                  'MASE_gun_egitim_payda':dd,
                                  'MASE_hafta_egitim_payda':dw,
                                  'MASE_gun_egitim_cift':pd_count,
                                  'MASE_hafta_egitim_cift':pw_count})
                print(f'  Egitildi: {inst} / {scale}: {meta["egitim_ornek"]:,} ornek; {meta["egitim_saniye"]:.2f}s')
            except Exception as e:
                issues.append({'kurum_id':inst,'tau_utc':'','asama':'EGITIM','olcek':scale,
                               'aciklama':str(e)})
        if len(models)!=3:
            print('  ATLANDI, 3 olcegin tamami egitilemedi:',inst)
            continue
        for tau in grouped.get(inst,[]):
            tau=pd.Timestamp(tau)
            di=int((tau-FIRST)/pd.Timedelta(days=1))
            true=local['1_day'][di:di+7].copy()
            prev=local['1_day'][di-7:di].copy()
            check(np.isfinite(true).all() and np.isfinite(prev).all(),
                  f'47.4A ortak maskesi ile ham hedef uyumsuz: {inst}/{tau}')
            forecasts={}; elapsed={}
            try:
                for scale in SCALES:
                    ix=di*SPDAY[scale]; n=7*SPDAY[scale]
                    actual=local[scale][ix:ix+n].reshape(7,SPDAY[scale])
                    check(np.isfinite(actual).all() and
                          np.isclose(actual.sum(axis=1),true,rtol=0,atol=1e-6).all(),
                          f'{inst}/{tau}/{scale}: 47.4A hedef karsilastirmasi tutarsiz')
                    fp,sec=forecast(models[scale],local[scale],scale,tau,caps[scale])
                    forecasts[scale]=fp;elapsed[scale]=sec
            except Exception as e:
                issues.append({'kurum_id':inst,'tau_utc':str(tau),'asama':'TAHMIN',
                               'olcek':'ORTAK','aciklama':str(e)})
                continue
            for scale in SCALES:
                for typ,pr in (('Ridge',forecasts[scale]),('Naive_7',prev)):
                    for d in range(7):
                        dayrows.append({'kurum_id':inst,'tau_utc':str(tau),
                                       'hedef_gun_utc':str((tau+pd.Timedelta(days=d)).date()),
                                       'gun_ufku':d+1,'olcek':scale,'model':typ,
                                       'gercek_gunluk_n_flows':float(true[d]),
                                       'tahmin_gunluk_n_flows':float(pr[d]),
                                       'MASE_gun_egitim_payda':dd})
                    weekrows.append({'kurum_id':inst,'tau_utc':str(tau),
                                     'olcek':scale,'model':typ,
                                     'gercek_haftalik_n_flows':float(true.sum()),
                                     'tahmin_haftalik_n_flows':float(np.sum(pr)),
                                     'MASE_hafta_egitim_payda':dw,
                                     'tahmin_saniye':elapsed[scale] if typ=='Ridge' else 0.0})
            print(f'  Tahmin tamam: kurum={inst}, tau={tau}, 3 olcek x 7 gun')
    daycols=['kurum_id','tau_utc','hedef_gun_utc','gun_ufku','olcek','model',
             'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda']
    weekcols=['kurum_id','tau_utc','olcek','model','gercek_haftalik_n_flows',
              'tahmin_haftalik_n_flows','MASE_hafta_egitim_payda','tahmin_saniye']
    traincols=['kurum_id','olcek','egitim_ornek','egitim_son_utc_haric',
               'ridge_alpha','y_log1p','lag_adimlari','sinir_sadece_egitimden',
               'egitim_saniye','ortak_tam_egitim_gun','MASE_gun_egitim_payda',
               'MASE_hafta_egitim_payda','MASE_gun_egitim_cift','MASE_hafta_egitim_cift']
    daily=save_tsv(dayrows,daycols,out/'47_04B_Gunluk_Tahminler.tsv')
    weekly=save_tsv(weekrows,weekcols,out/'47_04B_Haftalik_Tahminler.tsv')
    save_tsv(trainrows,traincols,out/'47_04B_Egitim_Kayitlari.tsv')
    save_tsv(issues,['kurum_id','tau_utc','asama','olcek','aciklama'],out/'47_04B_Eksik_Veya_Hatali_Kosullar.tsv')
    scores=[]
    for target,df,tcol,pcol,dcol in (
         ('GUN',daily,'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda'),
         ('HAFTA',weekly,'gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda')):
        if len(df)==0:continue
        for (inst,scale,model),g in df.groupby(['kurum_id','olcek','model']):
            den=float(g[dcol].iloc[0])
            scores.append({'hedef':target,'kurum_id':int(inst),'olcek':scale,'model':model,
                           'n_ornek':len(g),'n_tahmin_baslangici':g.tau_utc.nunique(),
                           **metrics(g[tcol].to_numpy(),g[pcol].to_numpy(),den)})
    scorecols=['hedef','kurum_id','olcek','model','n_ornek','n_tahmin_baslangici',
               'SMAPE_yuzde','MAE','RMSE','WAPE_yuzde','R2','MASE']
    scores_df=save_tsv(scores,scorecols,out/'47_04B_Kurum_Bazli_6_Metrik.tsv')
    if len(scores_df):
        agg=scores_df.groupby(['hedef','olcek','model'],as_index=False).agg(
            n_kurum=('kurum_id','nunique'),
            makro_SMAPE=('SMAPE_yuzde','mean'),makro_MAE=('MAE','mean'),
            makro_RMSE=('RMSE','mean'),makro_WAPE=('WAPE_yuzde','mean'),
            makro_R2=('R2','mean'),makro_MASE=('MASE','mean'),
            R2_tanimli_kurum=('R2','count'))
    else:
        agg=pd.DataFrame(columns=['hedef','olcek','model','n_kurum','makro_SMAPE',
                                  'makro_MAE','makro_RMSE','makro_WAPE','makro_R2',
                                  'makro_MASE','R2_tanimli_kurum'])
    agg.to_csv(out/'47_04B_Pilot_Makro_Metrik_Ozeti.tsv',sep='\t',encoding='utf-8-sig',index=False)
    print('\n=== SADECE PILOT KARSILASTIRMA (NIHAI SIRALAMA DEGIL) ===')
    print(agg.to_string(index=False,float_format=lambda x:f'{x:,.4f}'))
    summary={'durum':'47.4B PILOT TAMAMLANDI',
             'kaynak':'CESNET-TimeSeries26', '47_04A_dizini':str(A_DIR),
             't1_t2_kullanildi':False,'model_egitim_tarihi_sonu_haric':str(TRAIN_END),
             'validation_tarihi_sonu_haric':str(VALID_END),
             'test_tarihi_ve_sonrasi_n_flows_sayisal_olarak_islenmedi':True,
             'test_verisi_bagimsiz_kor_sayilamaz':True,
             'cohort':len(ids),'pilot_kurum_ids':pick_ids,
             'pilot_tahmin_baslangici':list(map(str,chosen_taus)),
             'pilot_maskede_kurum_hafta':len(mask),
             'basariyla_3_olcekte_tahmin_edilen_kurum_hafta':len(weekrows)//6,
             'pilot_gun_sayisi':len(dayrows)//6,
             'egitim_kayit':len(trainrows),'sorun_sayisi':len(issues),
             'metodoloji_notlari':[
                 'Egitim tek seferde 2025-07-01 oncesindeki veriler uzerinde yapildi.',
                 'Her pazartesi 00:00 UTC tau icin sadece bu andan once gozlenmis trafik kullanildi.',
                 'Validation doneminde onceki haftadan GOZLENMIS trafik tau aninda bilinir kabul edildi.',
                 'Tahmin edilen yedi gunun herhangi bir gercek alt araligi modele geri verilmedi.',
                 '10 dk 1008, saat 168 ve gun 7 recursive ileri adimdir.',
                 '10 dk/saat/gun Ridge lag setleri farklidir; dogrudan nedensel olcek etkisi iddia edilmez.',
                 'Bazi kurum-hafta kayiplari egitim ve recursive girdi kosullarindan kaynaklanabilir.',
                 'Pilot secilen 5 kurum ve ilk 3 haftayi temsil eder; nihai model siralamasi yok.',
                 'Haftalik R2 yalniz iki veya daha fazla hafta ve degisken hedefte kurum bazinda hesaplanabilir.',
                 'Dogru nihai test icin once incelenmemis ayrica bir test kaynagi gerekir.'
             ],
             'python':platform.python_version(), 'numpy':np.__version__,
             'pandas':pd.__version__,
             'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'47_04B_Pilot_Ozet.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('PILOT DOSYALARI:',out)
    print('BITTI: Yalniz pilot RIDGE ve NAIVE-7. HGB/SARIMA/LSTM/GRU EGITILMEDI.')


if __name__=='__main__':
    main()
