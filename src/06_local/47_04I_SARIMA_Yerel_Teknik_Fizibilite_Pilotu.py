# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | 47.4I | Yerel SARIMA teknik fizibilite pilotu (CPU).

HEDEF: SARIMA(1,0,0)x(1,1,0,s) ile 10 dk (s=144), 1 saat (s=24),
1 gun (s=7) icin gercek hesaplama maliyeti / fizibiliteyi olcmek.

PROTOKOL:
- 47.4A ortak 270 kurum / 1484 kurum-hafta maskesi degismez.
- Ana egitim kapisi 2025-07-01 00:00 UTC (haric); tum parametreler yalniz
  bu oncesindeki secilmis son pencerede ogrenilir.
- Test zamani 2025-10-09 ve sonrasi n_flows SAYISAL okunmaz.
- Her pazartesi tau aninda, tahmin baslangicindan ONCE gozlenmis gecmisle
  durum filtrelemesi yapilir (parametre yenilemesi / refit YOK).
- 7 gun boyunca hicbir gercek hedef y degeri modele girmez.
- 10m icin 28 gun, 1h icin 84 gun, gunluk icin 631 gun TRAIN penceresi:
  ONCEDEN SABITLENMIS TEKNIK PILOT KARARIDIR; HGB/Ridge ile esit egitim
  uzunlugu DEGILDIR. Bu pilotu nihai model siralamasi icin kullanmayin.
- statsmodels SARIMAX, log1p(y), negatif/sinir asan tahminler train-only cap
  ile sinirlanir. Eksik zaman noktalarina sahte 0 yazilmaz, model NaN kabul eder.
- Gercek model her kurum-olcek icin ayri alt islemde calisir, sure/RSS
  asiminda yalniz bu gorev durdurulur. Varsayilan 1 kurum x 1 uygun hafta.
- Parametre sabitken her tau oncesindeki gozlenen gecmise apply(refit=False)
  ile yeniden filtreleme yapilir; bu, istatistiksel durum guncellemesidir.

GEREKEN DOSYALAR:
  47_04I_SARIMA_Yerel_Teknik_Fizibilite_Pilotu.py
  47_04B_Ridge_Tek_Tau_Pilot.py  [YALNIZCA VERI/METRIK yardimcilari]

ORTAM DEGISKENLERI:
  CESNET47I_N_INST=1      [pilot secilen ilk kac kurum]
  CESNET47I_N_WEEKS=1     [maskede kronolojik ilk kac uygun takvim haftasi]
  CESNET47I_TIMEOUT_10M=90  [saniye]
  CESNET47I_TIMEOUT_1H=70
  CESNET47I_TIMEOUT_1D=60
  CESNET47I_MAX_RSS_MB=2400  [alt islem bazli RSS]
  CESNET47I_MAXITER=20
  CESNET47I_SELF_TEST=1    [gercek CESNET dosyasi olmadan dahili test]
  CESNET47_ARCHIVE=...
  CESNET47_REPORT_ROOT=...
  CESNET47I_RIDGE_HELPER=...
  CESNET47I_A_DIR=...

NOT: Buradaki teknik modelin basarili olmasi, 270 kurum icin 631 gunluk
      10 dakika olcekli SARIMA'nin uygun maliyette egitilebildigini kanitlamaz.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import runpy
import subprocess
import sys
import tarfile
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
OUT_ROOT = Path(os.environ.get('CESNET47_REPORT_ROOT', str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
ARCHIVE = Path(os.environ.get('CESNET47_ARCHIVE', str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
HELPER = Path(os.environ.get('CESNET47I_RIDGE_HELPER', str(ROOT/'06_Python_Kodları'/'47_04B_Ridge_Tek_Tau_Pilot.py')))
A_DIR = Path(os.environ.get('CESNET47I_A_DIR',str(OUT_ROOT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z')))
PILOT_INST = int(os.environ.get('CESNET47I_N_INST', '1'))
PILOT_WEEKS = int(os.environ.get('CESNET47I_N_WEEKS', '1'))
MAXITER = int(os.environ.get('CESNET47I_MAXITER','20'))
RSS_LIMIT_MB = float(os.environ.get('CESNET47I_MAX_RSS_MB', '2400'))
TIMEOUTS = {
    '1_day': float(os.environ.get('CESNET47I_TIMEOUT_1D', '60')),
    '1_hour': float(os.environ.get('CESNET47I_TIMEOUT_1H', '70')),
    '10_minutes': float(os.environ.get('CESNET47I_TIMEOUT_10M', '90')),
}
TRAIN_WINDOWS = {'1_day': 631, '1_hour': 84, '10_minutes': 28}
SLOTS = {'1_day': 1, '1_hour': 24, '10_minutes': 144}
SEASONS = {'1_day': 7, '1_hour': 24, '10_minutes': 144}
SCALES = ('1_day', '1_hour', '10_minutes')  # en ucuzdan en pahaliya
ORDER = (1, 0, 0)
FIRST = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END = pd.Timestamp('2025-10-09T00:00:00Z')
CAP_FACTOR = 5.0
VERSION = '47.4I-v1.0'


def check(cond, message):
    if not bool(cond):
        raise RuntimeError(message)


def as_json(x):
    if isinstance(x, (np.integer, )):
        return int(x)
    if isinstance(x, (np.floating, )):
        return float(x)
    if isinstance(x, (np.bool_, )):
        return bool(x)
    if isinstance(x, (pd.Timestamp, )):
        return str(x)
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=as_json), encoding='utf-8')


def worker(input_path: Path, output_path: Path):
    """Isciye SADECE tau oncesi gozlemler verilir. Hedef y dizisi ASLA verilmez."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    import statsmodels

    started = time.perf_counter()
    with np.load(input_path, allow_pickle=False) as incoming:
        y = incoming['history'].astype(float)
        ntrain = int(incoming['ntrain'])
        season = int(incoming['season'])
        step_per_day = int(incoming['step_per_day'])
        days = int(incoming['window_days'])
        cap = float(incoming['cap'])
        maxiter = int(incoming['maxiter'])
    check(len(y)>ntrain>0, 'Worker: tau train sonunda degil veya veri eksik')
    stop = int(ntrain)
    nwin = int(days*step_per_day)
    check(nwin>=3*season and stop>=nwin, 'Worker: mevsimsellik icin egitim kisa')
    train = y[stop-nwin:stop]
    coverage = float(np.isfinite(train).mean())
    check(coverage>=0.85, f'Worker: train pencere kapsami yetersiz: {coverage:.3f}')
    check(np.isfinite(train).sum()>season*3, 'Worker: cok az gozlem')
    check(np.nanmin(train)>=0 and np.isfinite(np.nanmax(train)), 'Worker: negatif veya tamamen bos')
    model = SARIMAX(
        np.log1p(train), order=ORDER, seasonal_order=(1,1,0,season),
        trend='n', enforce_stationarity=False, enforce_invertibility=False,
        simple_differencing=False, concentrate_scale=True
    )
    with warnings.catch_warnings(record=True) as all_warnings:
        warnings.simplefilter('always', ConvergenceWarning)
        fitted = model.fit(disp=False, maxiter=maxiter, low_memory=True, method='lbfgs')
    fit_sec = time.perf_counter()-started
    converged = bool(fitted.mle_retvals.get('converged',False))
    # Son ilgili gecmis penceresini kullan; mevcut validation gecmisi TAU'da bilinir.
    # Parametre ayni, yeni egitim YOK. apply() filtreleme durumunu gunceller.
    recent = y[len(y)-nwin:]
    check(float(np.isfinite(recent).mean())>=0.85,'Worker: tau oncesi gecmisin kapsami yetersiz')
    filtering_t0 = time.perf_counter()
    filtered = fitted.apply(np.log1p(recent), refit=False)
    filtering_sec = time.perf_counter()-filtering_t0
    forecast_t0 = time.perf_counter()
    horizon = 7*step_per_day
    raw = np.asarray(filtered.forecast(steps=horizon), dtype=float)
    check(raw.size==horizon and np.isfinite(raw).all(), 'Worker: gecersiz SARIMA tahmini')
    vals = np.expm1(np.clip(raw, 0, np.log1p(cap)))
    check(np.isfinite(vals).all() and np.all(vals>=0), 'Worker: gecersiz ters donusum')
    predicted_daily = vals.reshape(7,step_per_day).sum(axis=1)
    info = {
        'durum':'BASARILI' if converged else 'YAKINSAMADI','season':season,'order':ORDER,
        'seasonal_order':(1,1,0,season),'fit_maxiter':maxiter,
        'fit_converged':converged,'fit_warnings':[str(w.message)[:500] for w in all_warnings][:8],
        'train_window_days':days,'train_obs':int(len(train)),
        'train_finite':int(np.isfinite(train).sum()),'train_coverage':coverage,
        'state_history_obs':int(len(recent)),
        'state_history_finite':int(np.isfinite(recent).sum()),
        'fit_saniye':fit_sec,'state_filter_saniye':filtering_sec,
        'forecast_saniye':time.perf_counter()-forecast_t0,
        'toplam_isci_saniye':time.perf_counter()-started,
        'train_only_prediction_cap':cap,
        'aic':float(fitted.aic) if np.isfinite(fitted.aic) else None,
        'bic':float(fitted.bic) if np.isfinite(fitted.bic) else None,
        'statsmodels_version':statsmodels.__version__,
        'tahmin_gunluk_n_flows':predicted_daily.tolist()
    }
    write_json(output_path, info)


def current_rss_mb(pid: int) -> float | None:
    # yalnizca calisan alt-islemin RSS'i; Colab ortami genel bellek olcumu DEGIL.
    try:
        with open(f'/proc/{pid}/status', encoding='ascii') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1])/1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def isolated_run(py_file, npz, out_json, worker_log, seconds, max_rss_mb):
    started=time.perf_counter()
    max_rss=0.0
    exceeded=None
    with worker_log.open('w',encoding='utf-8') as log:
        proc=subprocess.Popen([sys.executable,'-u',str(py_file),'--worker',str(npz),str(out_json)],
                              stdout=log,stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                elapsed=time.perf_counter()-started
                rss=current_rss_mb(proc.pid)
                if rss is not None: max_rss=max(max_rss,rss)
                if elapsed>seconds:
                    exceeded=f'TIMEOUT_{seconds:.0f}_SAN';proc.kill();break
                if rss is not None and rss>max_rss_mb:
                    exceeded=f'RSS_LIMIT_{max_rss_mb:.0f}_MB';proc.kill();break
                time.sleep(0.30)
            proc.wait(timeout=10)
        except Exception as e:
            proc.kill();proc.wait()
            exceeded=f'ALT_ISLEM_IZLEME_HATASI: {type(e).__name__}: {e}'
        rss=current_rss_mb(proc.pid)
        if rss is not None:max_rss=max(max_rss,rss)
    duration=time.perf_counter()-started
    if exceeded:
        return {'durum':'SINIR_ASIMI','hata':exceeded,'exit_code':proc.returncode,
                'wall_saniye':duration,'peak_rss_mb':round(max_rss,2)}
    if proc.returncode!=0 or not out_json.is_file():
        tail=worker_log.read_text(encoding='utf-8',errors='replace')[-3500:]
        return {'durum':'HATALI','hata':f'exit_code={proc.returncode}; '+tail,
                'exit_code':proc.returncode,'wall_saniye':duration,
                'peak_rss_mb':round(max_rss,2)}
    res=json.loads(out_json.read_text(encoding='utf-8'))
    res.update({'exit_code':proc.returncode,'wall_saniye':duration,
                'peak_rss_mb':round(max_rss,2)})
    return res


def prepare_mask():
    check(HELPER.is_file(),f'47.4B yardimcisi yok: {HELPER}')
    check(A_DIR.is_dir(),f'47.4A ortak maskesi yok: {A_DIR}')
    # 47B yardimcisi 270 kurum / 13 hafta secerek tum 47.4A protokolunu okur.
    os.environ['CESNET47B_N_INST']='270'
    os.environ['CESNET47B_N_WEEKS']='13'
    os.environ['CESNET47B_A_DIR']=str(A_DIR)
    lib=runpy.run_path(str(HELPER),run_name='__47I_DATA_ONLY__')
    check(all(x in lib for x in ('load_protocol','load_axes','read_one','metrics',
                                'complete_shared_days','mase_denominators')),
          '47.4B veri/metrik yardimcisi beklenenden farkli')
    check(lib['FIRST']==FIRST and lib['TRAIN_END']==TRAIN_END and
          lib['VALID_END']==VALID_END and lib['SPDAY']==SLOTS,
          '47.4B zaman/olcek protokolu uyumsuz')
    ids,fullmask,_=lib['load_protocol']()
    check(len(ids)==270 and len(fullmask)==1484,'Maskenin tam kapsami farkli')
    check(1<=PILOT_INST<=5 and 1<=PILOT_WEEKS<=3,
          '47.4I yalniz teknik pilot: en fazla 5 kurum / 3 takvim haftasi; tam deney ayri kod')
    chosen_ids=ids[:PILOT_INST]
    chosen_weeks=sorted(fullmask.tau_utc.unique())[:PILOT_WEEKS]
    selected=fullmask[fullmask.kurum_id.isin(chosen_ids)&fullmask.tau_utc.isin(chosen_weeks)].copy()
    check(len(selected)>0,'Pilot icin uygun kurum/hafta yok')
    return lib,ids,selected,chosen_ids,chosen_weeks


def load_series(lib, ids):
    axes=lib['load_axes']()
    collected={int(i):{} for i in ids}
    seen=set()
    rx=re.compile(r'^institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv$')
    print('  Arsivden yalnizca secilen kurumlar okunuyor...',flush=True)
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for m in tar:
            if not m.isfile():continue
            name=m.name.replace('\\','/').lstrip('./')
            mt=rx.fullmatch(name)
            if mt is None:continue
            scale, inst_str=mt.groups()
            inst=int(inst_str)
            if inst not in collected:continue
            check((inst,scale) not in seen,'Ayni kurum-olcek arsivde tekrarlanmis')
            seen.add((inst,scale))
            with tar.extractfile(m) as stream:
                series,meta=lib['read_one'](stream,axes[scale],scale)
            collected[inst][scale]=series
            print(f'    kurum={inst} olcek={scale} pretest_gecerli={meta["gecerli_pretest"]}',flush=True)
    for inst in ids:
        check(set(collected[int(inst)])==set(SLOTS),f'Kurum {inst} uc olcekte okunamadi')
    return collected


def save_tsv(rows, name, out):
    pd.DataFrame(rows).to_csv(out/name,sep='\t',index=False,encoding='utf-8-sig')


def main():
    check(ARCHIVE.is_file(),f'CESNET arsivi bulunamadi: {ARCHIVE}')
    check(MAXITER>=1 and 64<=RSS_LIMIT_MB and all(v>0 for v in TIMEOUTS.values()),
          'Hatalı kaynak siniri')
    lib,ids,mask,chosen_ids,weeks=prepare_mask()
    out=OUT_ROOT/('47_04I_SARIMA_TEKNIK_PILOT_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    (out/'alt_islem_kayitlari').mkdir()
    print('='*88)
    print('CESNET TS26 | 47.4I | YEREL SARIMA TEKNIK FIZIBILITE PILOTU | CPU')
    print('Kurum:',chosen_ids,' | hafta:',len(weeks),' | uygun kurum-hafta:',len(mask))
    print('SARIMA order:',ORDER,'; mevsimsel: (1,1,0,s), s=144 / 24 / 7')
    print('TRAIN pencereleri (gun):',TRAIN_WINDOWS,'| maxiter:',MAXITER)
    print('Isci zaman sinirlari:',TIMEOUTS,' | RSS siniri MB:',RSS_LIMIT_MB)
    print('UYARI: 10m/1h train kisa; HGB/Ridge ile NIHAI esdeger skor DEGIL.')
    print('47.4A tam maske:',1484,' | train end:',TRAIN_END,' | test okunmaz')
    print('Cikti:',out)
    print('='*88,flush=True)
    write_json(out/'47_04I_Protokol.json',{
        'surum':VERSION,'cikti':str(out),'47_04A':str(A_DIR),
        '47_04B_yardimcisi':str(HELPER),'secilen_kurumlar':chosen_ids,
        'secilen_haftalar':[str(t) for t in weeks],
        'ortak_maskeli_kurum_hafta':len(mask),'sabit_train_sonu':str(TRAIN_END),
        'hassas_test_sonrasi_n_flows_sayisal_okunmadi':True,
        'train_window_days':TRAIN_WINDOWS,'maxiter':MAXITER,'timeout_seconds':TIMEOUTS,
        'rss_limit_mb':RSS_LIMIT_MB,'order':ORDER,'seasonal_order_base':(1,1,0),
        'y_donusumu':'log1p','tahmin_cap_factor':CAP_FACTOR,
        'pilot_nihaiden_farkli':'10m 28g, saatlik 84g; gunluk 631g; egitim pencereleri esit degil',
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'python':platform.python_version(), 'numpy':np.__version__, 'pandas':pd.__version__})
    data=load_series(lib,chosen_ids)
    daily=[];weekly=[];runs=[];issues=[]
    for inst in chosen_ids:
        local=data[int(inst)]
        i_mask=mask.loc[mask.kurum_id==inst,'tau_utc'].sort_values().to_list()
        if not i_mask:
            print(f'  kurum {inst}: secilen haftalarda uygun tau YOK, atlandi')
            continue
        train_daily,complete=lib['complete_shared_days'](local)
        dd,dw,_,_=lib['mase_denominators'](train_daily)
        print(f'  kurum={inst} | secilen uygun tau={len(i_mask)} | ortak tam train gun={complete}',flush=True)
        cap={s:max(0.0,float(np.nanmax(local[s][:631*SLOTS[s]]))*CAP_FACTOR) for s in SCALES}
        for tau in i_mask:
            tau=pd.Timestamp(tau)
            d0=int((tau-FIRST)/pd.Timedelta(days=1))
            truth=np.asarray(local['1_day'][d0:d0+7],dtype=float)
            prev=np.asarray(local['1_day'][d0-7:d0],dtype=float)
            check(truth.size==7 and np.isfinite(truth).all() and np.isfinite(prev).all(),
                  f'Kurum={inst} tau={tau}: ortak maske hedef/gecmis uyumsuz')
            for scale in SCALES:
                k=d0*SLOTS[scale]
                actual=local[scale][k:k+7*SLOTS[scale]]
                check(len(actual)==7*SLOTS[scale] and np.isfinite(actual).all(),
                      f'{inst}/{tau}/{scale}: hedef tum cozunurlukte tam degil')
                check(np.allclose(actual.reshape(7,SLOTS[scale]).sum(axis=1),truth,
                                  atol=1e-6,rtol=0),
                      f'{inst}/{tau}/{scale}: gunluk olcek toplamlari uyumsuz')
                slug=f'kurum_{inst:03d}_{scale}_{tau.strftime("%Y%m%d")}'
                inp=out/'alt_islem_kayitlari'/f'{slug}.npz'
                result_json=out/'alt_islem_kayitlari'/f'{slug}_sonuc.json'
                worker_log=out/'alt_islem_kayitlari'/f'{slug}_log.txt'
                # Save only <tau observations; future target values are NOT passed to worker.
                np.savez_compressed(inp,history=local[scale][:k],
                                    ntrain=np.array(631*SLOTS[scale],dtype=np.int64),
                                    season=np.array(SEASONS[scale],dtype=np.int64),
                                    step_per_day=np.array(SLOTS[scale],dtype=np.int64),
                                    window_days=np.array(TRAIN_WINDOWS[scale],dtype=np.int64),
                                    maxiter=np.array(MAXITER,dtype=np.int64),
                                    cap=np.array(cap[scale],dtype=float))
                try:
                    result=isolated_run(Path(__file__).resolve(),inp,result_json,worker_log,
                                        TIMEOUTS[scale],RSS_LIMIT_MB)
                finally:
                    # Gecmis input NPZ kopyasini gereksiz yer tuketmemesi icin kaldir.
                    inp.unlink(missing_ok=True)
                info={k:v for k,v in result.items() if k not in ('tahmin_gunluk_n_flows','fit_warnings')}
                row={'kurum_id':int(inst),'tau_utc':str(tau),'olcek':scale,
                     'train_window_days':TRAIN_WINDOWS[scale],'season':SEASONS[scale],
                     **info}
                runs.append(row)
                status=result['durum']
                print(f'    {scale:>10} | tau={tau.date()} | durum={status} '
                      f'| wall={result["wall_saniye"]:.2f}s '
                      f'| RSS={result["peak_rss_mb"]:.1f}MB '
                      f'| converged={result.get("fit_converged","-")}',flush=True)
                if status!='BASARILI':
                    issues.append({'kurum_id':int(inst),'tau_utc':str(tau),
                                   'olcek':scale,'durum':status,'hata':result.get('hata','')})
                    continue
                yhat=np.asarray(result['tahmin_gunluk_n_flows'],dtype=float)
                check(yhat.shape==(7,) and np.isfinite(yhat).all(),
                      'Isci tahmin yaniti gecersiz')
                for model,pr in [('SARIMA',yhat),('Naive_7',prev)]:
                    for j in range(7):
                        daily.append({'kurum_id':int(inst),'tau_utc':str(tau),
                           'hedef_gun_utc':str((tau+pd.Timedelta(days=j)).date()),
                           'gun_ufku':j+1,'olcek':scale,'model':model,
                           'gercek_gunluk_n_flows':float(truth[j]),
                           'tahmin_gunluk_n_flows':float(pr[j]),
                           'MASE_gun_egitim_payda':dd})
                    weekly.append({'kurum_id':int(inst),'tau_utc':str(tau),'olcek':scale,
                         'model':model,'gercek_haftalik_n_flows':float(truth.sum()),
                         'tahmin_haftalik_n_flows':float(pr.sum()),
                         'MASE_hafta_egitim_payda':dw})
                # Isci sonucu kilitli, hedef icermeyen JSON'dur. Gunluk gercekler ayrica yazilir.
    save_tsv(runs,'47_04I_Islem_Sure_Bellek_Durumu.tsv',out)
    save_tsv(issues,'47_04I_Basarisiz_Veya_Atlanan_Gorevler.tsv',out)
    save_tsv(daily,'47_04I_Gunluk_Tahminler.tsv',out)
    save_tsv(weekly,'47_04I_Haftalik_Tahminler.tsv',out)
    results=[]
    for target,df,actual,pred,denom in [
        ('GUN',pd.DataFrame(daily),'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda'),
        ('HAFTA',pd.DataFrame(weekly),'gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda')]:
        if df.empty:continue
        for (scale,model),g in df.groupby(['olcek','model']):
            # Baslangic pilottaki sayilar: n_kurum=1 iken kurum makrosuna esit;
            # genisletilirse kurum bazinda metrik olusturup bunlari makro toplariz.
            for inst,z in g.groupby('kurum_id'):
                den=float(z[denom].iloc[0])
                metric=lib['metrics'](z[actual].to_numpy(),z[pred].to_numpy(),den)
                results.append({'hedef':target,'olcek':scale,'model':model,
                                'kurum_id':int(inst),'n_ornek':len(z),**metric})
    save_tsv(results,'47_04I_Kurum_Bazli_Metrikler.tsv',out)
    if results:
        score=pd.DataFrame(results)
        agg=score.groupby(['hedef','olcek','model'],as_index=False).agg(
            n_kurum=('kurum_id','nunique'),makro_SMAPE=('SMAPE_yuzde','mean'),
            makro_MAE=('MAE','mean'),makro_RMSE=('RMSE','mean'),
            makro_WAPE=('WAPE_yuzde','mean'),makro_R2=('R2','mean'),
            makro_MASE=('MASE','mean'))
    else:
        agg=pd.DataFrame(columns=['hedef','olcek','model','n_kurum','makro_SMAPE',
                                  'makro_MAE','makro_RMSE','makro_WAPE','makro_R2','makro_MASE'])
    agg.to_csv(out/'47_04I_Pilot_Makro_Metrikler.tsv',sep='\t',index=False,encoding='utf-8-sig')
    print('\n=== 47.4I TEKNIK FIZIBILITE / PILOT OZETI ===')
    print('Gorev:',len(runs),' | BASARILI:',sum(r['durum']=='BASARILI' for r in runs),
          '| LIMIT/HATA:',len(issues))
    print('UYARI: Train pencereleri farkli -> Ridge/HGB ile nihai akademik model siralamasi YOK.')
    if len(agg):print(agg.to_string(index=False,float_format=lambda v:f'{v:,.4f}'))
    write_json(out/'47_04I_Ozet.json',{
        'surum':VERSION,'durum':'PILOT_TAMAMLANDI','gorev_sayisi':len(runs),
        'basari':sum(r['durum']=='BASARILI' for r in runs),'hata_ve_sinir':len(issues),
        'kurum':chosen_ids,'secilen_ortak_kurum_hafta':len(mask),
        'kullanilan_train_penceresi_gun':TRAIN_WINDOWS,
        'bu_pilot_ridge_hgb_ile_nihaî_kiyas_degildir':True,
        'test_donemi_hedefleri_kullanilmadi':True,'cikti':str(out)})
    print('DOSYALAR:',out)
    print('BITTI: Yalniz SARIMA teknik pilotu. GPU GEREKMEZ.')


def selftest():
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        rng=np.random.default_rng(47)
        ntrain=100
        t=np.arange(ntrain+14)
        signal=np.maximum(10,100+4*np.sin(2*np.pi*t/7)+rng.normal(0,2,len(t)))
        src=root/'inp.npz';dest=root/'result.json'
        np.savez_compressed(src,history=signal[:ntrain+7],ntrain=ntrain,
                            season=7,step_per_day=1,window_days=80,maxiter=4,
                            cap=1000.0)
        worker(src,dest)
        answer=json.loads(dest.read_text(encoding='utf-8'))
        assert len(answer['tahmin_gunluk_n_flows'])==7
        assert np.isfinite(answer['tahmin_gunluk_n_flows']).all()
        assert answer['train_obs']==80 and answer['season']==7
        print('47.4I SELF_TEST BASARILI: train-only SARIMA, apply, 7 gun forecast')


if __name__ == '__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--worker':
        try:
            worker(Path(sys.argv[2]),Path(sys.argv[3]))
        except Exception:
            traceback.print_exc()
            sys.exit(2)
    elif os.environ.get('CESNET47I_SELF_TEST','0')=='1':
        selftest()
    else:
        main()
