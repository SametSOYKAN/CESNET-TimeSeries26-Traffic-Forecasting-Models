# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | Deney 47.4J | 10 dakikalik SARIMA CPU fizibilitesi.

47.4I'deki (1,0,0)x(1,1,0,144) modelinin 90 saniyede tamamlanamamasinin
ardindan, bilincli olarak DAHA BASIT bir alternatif sinanir:
    SARIMA(1,0,0)x(0,1,0,144), log1p(n_flows).

MEVSIMSEL FARK MANUEL uygulanir: d_t = z_t - z_{t-144}; d serisine
AR(1) uyarlanir, sonra fark tahminleri tahmin anindan onceki z gecmisi
uzerine mevsimsel olarak geri entegre edilir. Bu model, orijinal 47.4I
modelinin aynisi DEGILDIR; mevsimsel AR terimi P=1 -> P=0 kaldirilmistir.

Sadece 47.4A maskesindeki ilk kurumun ilk uygun Pazartesi baslangici kullanilir.
Egitim donemi <2025-07-01; tau aninda gozlenen validation gecmisi yalnız
state filtresi icin kullanilir. Gelecek 7 gunun hedef degerleri sadece ana
surecte skorlamak icin kullanilir. Egitim uzunluklari: 28,84,631 gun.
Egitim pencerelerinin farki, sonucu nihai Ridge/HGB kiyasina uygun KILMAZ.

GEREKENLER: Bu dosya + 47_04I_SARIMA_Yerel_Teknik_Fizibilite_Pilotu.py
+ 47_04B_Ridge_Tek_Tau_Pilot.py ayni Google Drive klasorunde.

KULLANIM:
  os.environ['CESNET47J_TRAIN_DAYS']='28,84,631'  # varsayilan
  os.environ['CESNET47J_TIMEOUT']='120'           # isci basi
  os.environ['CESNET47J_MAX_RSS_MB']='2400'
  os.environ['CESNET47J_MAXITER']='35'
  runpy.run_path('.../47_04J_SARIMA_10dk_Hafif_Mevsimsellik_Fizibilite.py',run_name='__main__')

Test: CESNET47J_SELF_TEST=1 python 47_04J_...py
"""
from __future__ import annotations
import json
import hashlib
import os
import platform
import runpy
import sys
import time
import traceback
import warnings
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
HELPER_I=Path(os.environ.get('CESNET47J_I_HELPER', str(ROOT/'06_Python_Kodları'/'47_04I_SARIMA_Yerel_Teknik_Fizibilite_Pilotu.py')))
OUT_ROOT=Path(os.environ.get('CESNET47_REPORT_ROOT',str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
TRAIN_DAYS=tuple(int(i.strip()) for i in os.environ.get('CESNET47J_TRAIN_DAYS','28,84,631').split(',') if i.strip())
TIMEOUT=float(os.environ.get('CESNET47J_TIMEOUT','120'))
RSS_LIMIT=float(os.environ.get('CESNET47J_MAX_RSS_MB','2400'))
MAXITER=int(os.environ.get('CESNET47J_MAXITER','35'))
SEASON=144
DAY_SLOTS=144
TRAIN_DAYS_TOTAL=631
HORIZON=7*DAY_SLOTS
VERSION='47.4J-v1.0'


def require(ok,msg):
    if not bool(ok):raise RuntimeError(msg)


def dec_and_invert(z_history, diff_forecast, season):
    """Inverse (1-B^s) with strictly prior observations and prior forecasts."""
    history=np.asarray(z_history,dtype=float)
    d=np.asarray(diff_forecast,dtype=float)
    require(len(history)>=season and np.isfinite(history[-season:]).all(),'Son sezonsal gecmis eksik')
    require(d.ndim==1 and np.isfinite(d).all(),'Mevsimsel fark tahmini gecersiz')
    out=np.empty(len(d),dtype=float)
    for j,v in enumerate(d):
        lagged=history[len(history)+j-season] if j<season else out[j-season]
        out[j]=v+lagged
    return out


def worker(input_path:Path,output_path:Path):
    """Alt islem girdisinde tau-sonrasi GERCEK hedef bulunmaz."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    import statsmodels

    t0=time.perf_counter()
    with np.load(input_path,allow_pickle=False) as rec:
        history=np.asarray(rec['history'],dtype=float)
        train_end=int(rec['ntrain']);days=int(rec['days'])
        cap=float(rec['cap']);maxiter=int(rec['maxiter'])
    require(days>=7 and days<=TRAIN_DAYS_TOTAL,'Egitim penceresi sinir disi')
    require(len(history)>=train_end and train_end>=days*DAY_SLOTS,'Gecmis yetersiz')
    require(cap>=0 and np.isfinite(cap),'Egitim-turevli cap gecersiz')
    nwin=days*DAY_SLOTS
    train_y=history[train_end-nwin:train_end]
    tau_y=history[-nwin:]
    require(np.nanmin(train_y)>=0,'Egitimde negatif deger')
    require(float(np.isfinite(train_y).mean())>=.85,'Egitim kapsam < %85')
    require(float(np.isfinite(tau_y).mean())>=.85,'Tau gecmis kapsam < %85')
    require(np.isfinite(tau_y[-SEASON:]).all(),'Tau oncesi 144 zaman dilimi tam degil')
    train_z=np.log1p(train_y)
    state_z=np.log1p(tau_y)
    train_d=train_z[SEASON:]-train_z[:-SEASON]
    state_d=state_z[SEASON:]-state_z[:-SEASON]
    require(np.isfinite(train_d).sum()>3*SEASON,'Egitim mevsimsel fark gecersiz')
    model=SARIMAX(train_d,order=(1,0,0),seasonal_order=(0,0,0,0),
                  trend='n',enforce_stationarity=False,
                  enforce_invertibility=False,concentrate_scale=True)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always',ConvergenceWarning)
        fitted=model.fit(disp=False,maxiter=maxiter,method='lbfgs',low_memory=True)
    fit_elapsed=time.perf_counter()-t0
    converged=bool(fitted.mle_retvals.get('converged',False))
    t1=time.perf_counter()
    at_tau=fitted.apply(state_d,refit=False)
    state_elapsed=time.perf_counter()-t1
    t2=time.perf_counter()
    forecast_d=np.asarray(at_tau.forecast(HORIZON),dtype=float)
    require(forecast_d.size==HORIZON and np.isfinite(forecast_d).all(), 'Fark tahmini bozuk')
    forecast_log=dec_and_invert(state_z,forecast_d,SEASON)
    predicted=np.expm1(np.clip(forecast_log,0,np.log1p(cap)))
    require(np.isfinite(predicted).all() and np.all(predicted>=0),'Geri donusum bozuk')
    daily=predicted.reshape(7,DAY_SLOTS).sum(axis=1)
    info={
        'durum':'BASARILI' if converged else 'YAKINSAMADI',
        'sarima_order':[1,0,0], 'seasonal_order':[0,1,0,SEASON],
        'yorum':'MANUEL MEVSIMSEL FARK + AR1; 47.4I modelinden FARKLI',
        'converged':converged,'n_train_days':days,'ntrain_raw_obs':nwin,
        'ntrain_differenced_obs':len(train_d),
        'finite_train_differences':int(np.isfinite(train_d).sum()),
        'train_coverage':float(np.isfinite(train_y).mean()),
        'state_coverage':float(np.isfinite(tau_y).mean()),
        'fit_seconds':fit_elapsed,'filter_seconds':state_elapsed,
        'forecast_seconds':time.perf_counter()-t2,
        'worker_seconds':time.perf_counter()-t0,
        'train_cap':cap,
        'warnings':[str(w.message)[:250] for w in captured][:5],
        'statsmodels':statsmodels.__version__,
        'tahmin_gunluk_n_flows':daily.tolist()
    }
    output_path.write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')


def selftest():
    """Both season reintegration and separate-process prediction logic."""
    from tempfile import TemporaryDirectory
    s=SEASON
    rng=np.random.default_rng(47)
    n=28*DAY_SLOTS+7*DAY_SLOTS
    k=np.arange(n)
    y=np.maximum(10,150+12*np.sin(2*np.pi*k/s)+rng.normal(0,1.2,n))
    z=np.log1p(y)
    base=z[:28*DAY_SLOTS]
    future_diff=z[28*DAY_SLOTS:]-z[28*DAY_SLOTS-s:-s]
    inv=dec_and_invert(base,future_diff,s)
    assert np.allclose(inv,z[28*DAY_SLOTS:],atol=1e-12)
    with TemporaryDirectory() as td:
        td=Path(td);inp=td/'in.npz';out=td/'out.json'
        np.savez_compressed(inp,history=y[:28*DAY_SLOTS],ntrain=28*DAY_SLOTS,
                            days=28,cap=1000.0,maxiter=20)
        worker(inp,out)
        res=json.loads(out.read_text(encoding='utf-8'))
        assert len(res['tahmin_gunluk_n_flows'])==7
        assert np.isfinite(res['tahmin_gunluk_n_flows']).all()
        assert res['seasonal_order']==[0,1,0,144]
        assert res['ntrain_differenced_obs']==28*144-144
    print('47.4J SELF_TEST BASARILI: inverse differencing + 10m AR1 fit + 7gun tahmin')


def main():
    require(HELPER_I.is_file(), f'47.4I gerekli: {HELPER_I}')
    require(len(TRAIN_DAYS)>0 and len(set(TRAIN_DAYS))==len(TRAIN_DAYS), 'Pencere listesi hatali')
    require(all(7<=d<=631 for d in TRAIN_DAYS), 'Pencere gunleri 7-631 arasi olmali')
    require(TIMEOUT>=10 and RSS_LIMIT>=128 and MAXITER>=1,'Kaynak/iterasyon siniri hatali')
    # 47.4I only data/protocol utilities imported; not executing its main.
    os.environ['CESNET47I_N_INST']='1'
    os.environ['CESNET47I_N_WEEKS']='1'
    I=runpy.run_path(str(HELPER_I),run_name='__47J_I_DATA_ONLY__')
    lib,ids,mask,chosen_ids,weeks=I['prepare_mask']()
    require(len(chosen_ids)==1 and len(mask)==1,'Ilk kurum/hafta protokolu degisti')
    inst=int(chosen_ids[0]);tau=pd.Timestamp(mask.tau_utc.iloc[0]);scale='10_minutes'
    out=OUT_ROOT/('47_04J_SARIMA_10M_HAFIF_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    sub=out/'alt_islem';sub.mkdir()
    print('='*83)
    print('CESNET TS26 | 47.4J | SARIMA(1,0,0)x(0,1,0,144) | CPU / 10 DAKIKA')
    print('47.4I ile AYNI MODEL DEGIL: Mevsimsel AR P=1 -> P=0')
    print('Kurum:',inst,' | uygun tau:',tau,' | train_days:',TRAIN_DAYS)
    print('Timeout:',TIMEOUT,'s | RSS limit:',RSS_LIMIT,'MB | maxiter:',MAXITER)
    print('47.4A ortak maske:',1484,'| test n_flows okunmaz')
    print('Cikti:',out)
    print('='*83,flush=True)
    data=I['load_series'](lib,[inst])
    loc=data[inst]
    train_daily,complete=lib['complete_shared_days'](loc)
    dd,dw,_,_=lib['mase_denominators'](train_daily)
    d0=int((tau-I['FIRST'])/pd.Timedelta(days=1));k=d0*DAY_SLOTS
    truth=np.asarray(loc['1_day'][d0:d0+7],dtype=float)
    prev=np.asarray(loc['1_day'][d0-7:d0],dtype=float)
    require(np.isfinite(truth).all() and np.isfinite(prev).all() and len(truth)==7,'Hedef maske hatasi')
    require(np.allclose(loc[scale][k:k+HORIZON].reshape(7,DAY_SLOTS).sum(axis=1),truth,atol=1e-6,rtol=0),'Olcek-toplam tutarsizligi')
    cap=float(np.nanmax(loc[scale][:TRAIN_DAYS_TOTAL*DAY_SLOTS])*I['CAP_FACTOR'])
    require(np.isfinite(cap) and cap>0,'Egitim cap gecersiz')
    runs=[];metrics=[];daily=[];weekly=[]
    for days in TRAIN_DAYS:
        inp=sub/f'input_{days}g.npz';resjson=sub/f'sonuc_{days}g.json';log=sub/f'worker_{days}g.log'
        np.savez_compressed(inp,history=loc[scale][:k],ntrain=TRAIN_DAYS_TOTAL*DAY_SLOTS,
                            days=days,cap=cap,maxiter=MAXITER)
        try:
            res=I['isolated_run'](Path(__file__).resolve(),inp,resjson,log,TIMEOUT,RSS_LIMIT)
        finally:inp.unlink(missing_ok=True)
        status=res['durum']; wall=float(res['wall_saniye']);rss=float(res['peak_rss_mb'])
        print(f'  {days:>3} gun | durum={status} | wall={wall:.2f}s | RSS={rss:.1f}MB | '
              f'converged={res.get("converged", "-")}',flush=True)
        row={'egitim_gunu':days,'olcek':scale,'kurum_id':inst,'tau_utc':str(tau),
             **{a:b for a,b in res.items() if a not in ('tahmin_gunluk_n_flows','warnings')}}
        runs.append(row)
        if status!='BASARILI':continue
        pred=np.asarray(res['tahmin_gunluk_n_flows'],dtype=float)
        require(pred.shape==(7,) and np.isfinite(pred).all(),'Worker hatali tahmin dondurdu')
        for model,pred7 in [('SARIMA_47J',pred),('Naive_7',prev)]:
            for day in range(7):
                daily.append({'egitim_gunu':days,'kurum_id':inst,'tau_utc':str(tau),
                              'hedef_gun':str((tau+pd.Timedelta(days=day)).date()),
                              'model':model,'gercek':float(truth[day]),
                              'tahmin':float(pred7[day]),'mase_payda':dd})
            weekly.append({'egitim_gunu':days,'kurum_id':inst,'tau_utc':str(tau),
                           'model':model,'gercek':float(truth.sum()),
                           'tahmin':float(pred7.sum()),'mase_payda':dw})
            for target,y_true,y_pred,den in [('GUN',truth,pred7,dd),('HAFTA',np.array([truth.sum()]),np.array([pred7.sum()]),dw)]:
                score=lib['metrics'](y_true,y_pred,float(den))
                metrics.append({'egitim_gunu':days,'hedef':target,'model':model,
                                'n_kurum':1,'n_kurum_hafta':1,**score})
    for name,rows in [('47_04J_Islem_Sure_Bellek.tsv',runs),('47_04J_Metrikler.tsv',metrics),
                      ('47_04J_Gunluk_Tahminler.tsv',daily),('47_04J_Haftalik_Tahminler.tsv',weekly)]:
        pd.DataFrame(rows).to_csv(out/name,sep='\t',index=False,encoding='utf-8-sig')
    report={'surum':VERSION,'durum':'TEKNIK_PILOT','model':'SARIMA(1,0,0)x(0,1,0,144)',
            'manuell_mevsimsel_fark':True,'yalniz_kurum':inst,'tau':str(tau),
            'train_days':TRAIN_DAYS,'train_cutoff_exclusive':'2025-07-01T00:00:00Z',
            'test_hedefleri_kullanilmadi':True,
            'nihaî_esdeger_kiyas_degil':True,
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'python':platform.python_version(),'run_counts':{x:sum(r['durum']==x for r in runs) for x in ['BASARILI','YAKINSAMADI','HATALI','SINIR_ASIMI']},
            'output_folder':str(out)}
    (out/'47_04J_Protokol_ve_Ozet.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=list),encoding='utf-8')
    print('\n=== 47.4J OZET ===')
    print('BASARILI:',sum(r['durum']=='BASARILI' for r in runs),'/',len(runs),
          '| diger:',[(r['egitim_gunu'],r['durum']) for r in runs if r['durum']!='BASARILI'])
    if metrics:
        pretty=pd.DataFrame(metrics)[['egitim_gunu','hedef','model','SMAPE_yuzde','MAE','MASE','R2']]
        print(pretty.to_string(index=False,float_format=lambda x:f'{x:,.4f}'))
    print('CIKTI:',out)
    print('BITTI: YALNIZ 10 dakika hafif SARIMA teknik pilotu; GPU GEREKMEZ.')


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--worker':
        try:worker(Path(sys.argv[2]),Path(sys.argv[3]))
        except Exception:
            traceback.print_exc();sys.exit(2)
    elif os.environ.get('CESNET47J_SELF_TEST','0')=='1': selftest()
    else: main()
