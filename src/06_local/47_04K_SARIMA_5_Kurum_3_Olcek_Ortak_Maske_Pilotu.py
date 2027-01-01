# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | 47.4K | Yerel SARIMA 5 kurum x 3 olcek ortak-maskeli pilot.

Amaç: 47.4J'de 10 dakika icin uygulanabilir bulunan matematiksel modeli
HER COZUNURLUKTE ayni temel (p,d,q)x(P,D,Q,s)=(1,0,0)x(0,1,0,s)
ile, 631 gunluk SABIT egitim doneminde sinamak.
 s: 10 dakika=144, 1 saat=24 (gunluk donem), 1 gun=7 (haftalik donem).
 Model z=log1p(y); d_t=z_t-z_{t-s}; AR(1) d_t uzerine egitilir.
 Tahmin, mevsimsel farkin yalnizca tau-oncesi z gecmisiyle terslenmesidir.
 Haftalarin tamami 47.4A ortak maskesinde. Parametreler yalnizca train ile fit.
 Tau oncesindeki dogrulama verisi sadece state guncelleme icin kullanilir.

Burada farkli s'ler farkli fiziksel donemsellige denk gelir: uc olcek arasinda
'saf cozunurluk etkisi' iddia EDILEMEZ. 5 kurum pilotu TAM KOHORT DEGIL.

Gerekenler: 47_04K_...py ve 47_04B_Ridge_Tek_Tau_Pilot.py ayni klasorde.
 Varsayilan: 5 kurum, 8 uygun takvim haftasi, tek alt-islem/model
 Cevre degiskenleri CESNET47K_N_INST=5, CESNET47K_N_WEEKS=8,
 CESNET47K_TIMEOUT=180, CESNET47K_MAX_RSS_MB=2400, CESNET47K_MAXITER=35.
 CESNET47K_SELF_TEST=1 python 47_04K_...py (sentetik veri)
"""
from __future__ import annotations
import os,sys,json,runpy,tarfile,io,re,time,subprocess,traceback,warnings,hashlib,platform
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
OUT_ROOT=Path(os.environ.get('CESNET47_REPORT_ROOT',str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
ARCHIVE=Path(os.environ.get('CESNET47_ARCHIVE',str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
HELPER=Path(os.environ.get('CESNET47K_RIDGE_HELPER',str(ROOT/'06_Python_Kodları'/'47_04B_Ridge_Tek_Tau_Pilot.py')))
A_DIR=Path(os.environ.get('CESNET47K_A_DIR',str(OUT_ROOT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z')))
N_INST=int(os.environ.get('CESNET47K_N_INST','5'))
N_WEEKS=int(os.environ.get('CESNET47K_N_WEEKS','8'))
TIMEOUT=float(os.environ.get('CESNET47K_TIMEOUT','180'))
MAX_RSS_MB=float(os.environ.get('CESNET47K_MAX_RSS_MB','2400'))
MAXITER=int(os.environ.get('CESNET47K_MAXITER','35'))
SLOTS={'10_minutes':144,'1_hour':24,'1_day':1}
SEASONS={'10_minutes':144,'1_hour':24,'1_day':7}
SCALES=('10_minutes','1_hour','1_day')
TRAIN_DAYS=631
FIRST=pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END=pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END=pd.Timestamp('2025-10-09T00:00:00Z')
VERSION='47.4K-v1.0'

def check(ok,msg):
    if not bool(ok):raise RuntimeError(msg)

def json_default(x):
    if isinstance(x,(np.integer,)):return int(x)
    if isinstance(x,(np.floating,)):return float(x)
    if isinstance(x,(np.bool_,)):return bool(x)
    if isinstance(x,Path):return str(x)
    if isinstance(x,pd.Timestamp):return str(x)
    raise TypeError(type(x).__name__)

def inv_seasonal(history_z,d_hat,s):
    history_z=np.asarray(history_z,dtype=float)
    d_hat=np.asarray(d_hat,dtype=float)
    check(len(history_z)>=s and np.isfinite(history_z[-s:]).all(),'Mevsimsel son gecmis eksik')
    check(d_hat.ndim==1 and np.isfinite(d_hat).all(),'Fark tahmini gecersiz')
    out=np.empty(len(d_hat),dtype=float)
    n=len(history_z)
    for j in range(len(d_hat)):
        out[j]=d_hat[j]+(history_z[n+j-s] if j<s else out[j-s])
    return out

def worker(inp:Path,out:Path):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    import statsmodels
    t0=time.perf_counter()
    with np.load(inp,allow_pickle=False) as z:
        train=np.asarray(z['train'],dtype=float)
        tau_h=np.asarray(z['tau_histories'],dtype=float)
        s=int(z['season']);slots=int(z['slots']);cap=float(z['cap']);maxiter=int(z['maxiter'])
    check(train.ndim==1 and len(train)==TRAIN_DAYS*slots,'Egitim tam 631 gun olmali')
    check(tau_h.ndim==2 and tau_h.shape[1]==TRAIN_DAYS*slots,'Her tau 631gun onceki pencere olmali')
    check(np.isfinite(train).mean()>=.85 and np.nanmin(train)>=0,'Egitim kapsam/negatif sorun')
    check(np.isfinite(cap) and cap>0,'Cap gecersiz')
    z=np.log1p(train)
    dz=z[s:]-z[:-s]
    check(np.isfinite(dz).sum()>3*s,'Egitim mevsimsel fark yetersiz')
    model=SARIMAX(dz,order=(1,0,0),seasonal_order=(0,0,0,0),trend='n',
                  enforce_stationarity=False,enforce_invertibility=False,concentrate_scale=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        fitted=model.fit(disp=False,maxiter=maxiter,method='lbfgs',low_memory=True)
    fit_s=time.perf_counter()-t0
    converged=bool(fitted.mle_retvals.get('converged',False))
    result={'durum':'BASARILI' if converged else 'YAKINSAMADI','converged':converged,
            'ntrain':len(train),'n_valid_train':int(np.isfinite(train).sum()),
            'n_valid_differences':int(np.isfinite(dz).sum()),'fit_seconds':fit_s,
            'maxiter':maxiter,'season':s,'slots':slots,'statsmodels':statsmodels.__version__,
            'warning_texts':[str(w.message)[:180] for w in caught][:5],
            'tau_results':[]}
    if converged:
        for idx,h in enumerate(tau_h):
            t1=time.perf_counter()
            try:
                check(np.isfinite(h).mean()>=.85 and np.nanmin(h)>=0,'Tau kapsam yetersiz')
                check(np.isfinite(h[-s:]).all(),'Son mevsimlik bolum eksik')
                zh=np.log1p(h);dh=zh[s:]-zh[:-s]
                current=fitted.apply(dh,refit=False)
                pred_d=np.asarray(current.forecast(7*slots),dtype=float)
                check(len(pred_d)==7*slots and np.isfinite(pred_d).all(),'Fark tahmini gecersiz')
                pred_log=inv_seasonal(zh,pred_d,s)
                yhat=np.expm1(np.clip(pred_log,0,np.log1p(cap)))
                check(np.isfinite(yhat).all() and (yhat>=0).all(),'Tahmin ters donusum hatali')
                daily=yhat.reshape(7,slots).sum(axis=1)
                result['tau_results'].append({'index':idx,'durum':'BASARILI',
                    'tahmin_gunluk_n_flows':daily.tolist(),'state_and_forecast_seconds':time.perf_counter()-t1})
            except Exception as exc:
                result['tau_results'].append({'index':idx,'durum':'HATALI',
                    'hata':str(exc)[:500],'state_and_forecast_seconds':time.perf_counter()-t1})
    result['worker_seconds']=time.perf_counter()-t0
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=json_default),encoding='utf-8')

def rss_mb(pid):
    try:
        with open(f'/proc/{pid}/status',encoding='ascii') as f:
            for line in f:
                if line.startswith('VmRSS:'):return int(line.split()[1])/1024
    except (OSError,ValueError,IndexError):pass
    return None

def isolated_run(inp,out,log):
    start=time.perf_counter();peak=0.;issue=None
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(inp),str(out)],
                           stdout=f,stderr=subprocess.STDOUT)
        try:
            while p.poll() is None:
                x=rss_mb(p.pid)
                if x is not None:peak=max(peak,x)
                if time.perf_counter()-start>TIMEOUT:
                    issue=f'TIMEOUT_{TIMEOUT:.0f}s';p.kill();break
                if x is not None and x>MAX_RSS_MB:
                    issue=f'RSS_{MAX_RSS_MB:.0f}MB';p.kill();break
                time.sleep(.25)
            p.wait(timeout=10)
        except Exception as exc:
            issue=f'ISLEM_HATASI_{exc}';p.kill();p.wait()
    duration=time.perf_counter()-start
    if issue or p.returncode!=0 or not out.is_file():
        return {'durum':'SINIR_ASIMI' if issue else 'HATALI','hata':str(issue or log.read_text(encoding='utf-8',errors='replace')[-2500:]),
                'wall_saniye':duration,'peak_rss_mb':round(peak,2),'exit_code':p.returncode,'tau_results':[]}
    res=json.loads(out.read_text(encoding='utf-8'))
    res.update({'wall_saniye':duration,'peak_rss_mb':round(peak,2),'exit_code':p.returncode})
    return res

def load_selected(lib,inst_ids):
    axis=lib['load_axes']();data={int(x):{} for x in inst_ids};seen=set()
    rx=re.compile(r'^institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv$')
    print('  Secilen kurumlar arsivden yukleniyor...',flush=True)
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for info in tar:
            if not info.isfile():continue
            m=rx.fullmatch(info.name.replace('\\','/').lstrip('./'))
            if not m:continue
            scale,id_s=m.groups();inst=int(id_s)
            if inst not in data:continue
            check((inst,scale) not in seen,'Tekrarlanan kurum olcek')
            seen.add((inst,scale))
            with tar.extractfile(info) as file:
                values,_=lib['read_one'](file,axis[scale],scale)
            data[inst][scale]=values
    for inst in inst_ids:check(set(data[int(inst)])==set(SCALES),f'Kurum {inst} dosyalari eksik')
    return data

def save_tsv(rows,path):
    pd.DataFrame(rows).to_csv(path,sep='\t',index=False,encoding='utf-8-sig')

def selftest():
    from tempfile import TemporaryDirectory
    s=7;slots=1;rng=np.random.default_rng(47)
    yy=np.maximum(2,100+5*np.sin(2*np.pi*np.arange(631+14)/s)+rng.normal(0,1,631+14))
    z=np.log1p(yy);diff=z[631:]-z[631-s:-s]
    check(np.allclose(inv_seasonal(z[:631],diff,s),z[631:]),'Tersleme testi basarisiz')
    with TemporaryDirectory() as td:
        td=Path(td)
        np.savez_compressed(td/'a.npz',train=yy[:631],tau_histories=yy[:631].reshape(1,-1),
                            season=s,slots=slots,cap=1000.,maxiter=30)
        worker(td/'a.npz',td/'b.json')
        r=json.loads((td/'b.json').read_text())
        check(r['converged'] and len(r['tau_results'])==1 and len(r['tau_results'][0]['tahmin_gunluk_n_flows'])==7,
              'Alt islem tahmin testi basarisiz')
    print('47.4K SELF_TEST BASARILI: mevsimsel tersleme + 631 gun train + coklu-tau motoru')

def main():
    check(HELPER.is_file(),f'47B Ridge yardimci .py yok: {HELPER}')
    check(ARCHIVE.is_file(),f'CESNET arsivi bulunamadi: {ARCHIVE}')
    check(A_DIR.is_dir(),f'47.4A maske klasoru yok: {A_DIR}')
    check(1<=N_INST<=20 and 1<=N_WEEKS<=8,'47.4K yalniz 20 kurum / 8 hafta pilotudur')
    check(15<=TIMEOUT and MAX_RSS_MB>=128 and MAXITER>=1,'Kaynak sinirlari hatali')
    os.environ['CESNET47B_N_INST']='270';os.environ['CESNET47B_N_WEEKS']='13';os.environ['CESNET47B_A_DIR']=str(A_DIR)
    lib=runpy.run_path(str(HELPER),run_name='__47K_47B_IMPORT__')
    check(all(k in lib for k in ('load_protocol','load_axes','read_one','metrics','complete_shared_days','mase_denominators')),
          '47B yardimci islevleri uyumsuz')
    check(lib['FIRST']==FIRST and lib['TRAIN_END']==TRAIN_END and lib['VALID_END']==VALID_END and lib['SPDAY']==SLOTS,
          '47B zaman protokolu degisti')
    ids,full_mask,all_weeks=lib['load_protocol']()
    check(len(ids)==270 and len(full_mask)==1484 and len(all_weeks)==8,'47.4A ortak maske uyumsuz')
    chosen=ids[:N_INST];chosen_weeks=sorted(full_mask.tau_utc.unique())[:N_WEEKS]
    mask=full_mask.loc[full_mask.kurum_id.isin(chosen)&full_mask.tau_utc.isin(chosen_weeks)].copy()
    check(not mask.empty,'Secilen pilot maskesi bos')
    out=OUT_ROOT/('47_04K_SARIMA_ORTAK_MASKELI_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False);sub=out/'alt_islemler';sub.mkdir()
    print('='*87)
    print('CESNET TS26 | 47.4K | SARIMA(1,0,0)x(0,1,0,s) | 631 GUN / 3 OLCEK | CPU')
    print('Kurum:',N_INST,'| takvim haftasi:',N_WEEKS,'| uygun kurum-hafta:',len(mask))
    print('Mevsimsellik s:',SEASONS,'| train 631 gun | maxiter',MAXITER)
    print('Alt islem: timeout',TIMEOUT,'s | peak RSS limit',MAX_RSS_MB,'MB')
    print('UYARI: SADECE PILOT; farkli s gunluk/haftalik mevsimsellige denk gelir.')
    print('Output:',out)
    print('='*87,flush=True)
    data=load_selected(lib,chosen)
    runs=[];dailies=[];weeklies=[];issues=[]
    for pos,inst in enumerate(chosen,1):
        loc=data[int(inst)]
        taus=sorted(mask.loc[mask.kurum_id==inst,'tau_utc'].tolist())
        train_daily,complete=lib['complete_shared_days'](loc)
        dd,dw,_,_=lib['mase_denominators'](train_daily)
        if not taus:
            print(f' {pos}/{N_INST} kurum={inst} uygun hafta=0 -> model egitimi atlandi',flush=True)
            runs.append({'kurum_id':int(inst),'olcek':'TUM','durum':'UYGUN_HAFTA_YOK','n_tau':0})
            continue
        truth_by_tau={}
        for tau in taus:
            day=int((tau-FIRST)/pd.Timedelta(days=1))
            actual=np.asarray(loc['1_day'][day:day+7],dtype=float)
            prev=np.asarray(loc['1_day'][day-7:day],dtype=float)
            check(len(actual)==7 and np.isfinite(actual).all() and len(prev)==7 and np.isfinite(prev).all(),
                  f'Kurum{inst} tau{tau}: ortak maske hedef uyumsuz')
            truth_by_tau[tau]=(actual,prev)
        for scale in SCALES:
            slots=SLOTS[scale];s=SEASONS[scale]
            ytrain=np.asarray(loc[scale][:TRAIN_DAYS*slots],dtype=float)
            tau_h=[]
            for tau in taus:
                d0=int((tau-FIRST)/pd.Timedelta(days=1));k=d0*slots
                h=np.asarray(loc[scale][k-TRAIN_DAYS*slots:k],dtype=float)
                check(len(h)==TRAIN_DAYS*slots,f'Kurum{inst} {scale} tau onceki gecmis eksik')
                tau_h.append(h)
                real=loc[scale][k:k+7*slots]
                check(len(real)==7*slots and np.isfinite(real).all(),'Hedef olcek eksigi')
                check(np.allclose(real.reshape(7,slots).sum(axis=1),truth_by_tau[tau][0],atol=1e-6,rtol=0),
                      'Olcek gunluk hedef farkli')
            cap=float(np.nanmax(ytrain)*5.0)
            inp=sub/f'kurum_{inst}_{scale}.npz';result=sub/f'kurum_{inst}_{scale}.json';log=sub/f'kurum_{inst}_{scale}.log'
            np.savez_compressed(inp,train=ytrain,tau_histories=np.asarray(tau_h),season=s,
                                slots=slots,cap=cap,maxiter=MAXITER)
            try:r=isolated_run(inp,result,log)
            finally:inp.unlink(missing_ok=True)
            runs.append({'kurum_id':int(inst),'olcek':scale,'n_tau':len(taus),'durum':r['durum'],
                         'converged':r.get('converged'), 'wall_saniye':r['wall_saniye'],
                         'peak_rss_mb':r['peak_rss_mb'],'fit_seconds':r.get('fit_seconds'),
                         'worker_seconds':r.get('worker_seconds'),'n_valid_train':r.get('n_valid_train'),
                         'n_valid_differences':r.get('n_valid_differences'),'hata':r.get('hata','')})
            ok=0
            if r['durum']!='BASARILI':
                issues.append({'kurum_id':int(inst),'olcek':scale,'durum':r['durum'],'hata':r.get('hata','')})
            else:
                check(len(r['tau_results'])==len(taus),'Tau sayisi isci sonucuyla uyusmuyor')
                for rr in r['tau_results']:
                    idx=int(rr['index']);tau=taus[idx]
                    if rr['durum']!='BASARILI':
                        issues.append({'kurum_id':int(inst),'olcek':scale,'tau_utc':str(tau),
                                       'durum':rr['durum'],'hata':rr.get('hata','')})
                        continue
                    pred=np.asarray(rr['tahmin_gunluk_n_flows'],dtype=float)
                    check(pred.shape==(7,) and np.isfinite(pred).all(),'Model 7gun tahmin formati bozuk')
                    actual,prev=truth_by_tau[tau];ok+=1
                    for name,yhat in [('SARIMA_47K',pred),('Naive_7',prev)]:
                        for j in range(7):
                            dailies.append({'kurum_id':int(inst),'tau_utc':str(tau),
                                'hedef_gun_utc':str((tau+pd.Timedelta(days=j)).date()),
                                'gun_ufku':j+1,'olcek':scale,'model':name,
                                'gercek_gunluk_n_flows':float(actual[j]),
                                'tahmin_gunluk_n_flows':float(yhat[j]),'MASE_gun_egitim_payda':dd})
                        weeklies.append({'kurum_id':int(inst),'tau_utc':str(tau),'olcek':scale,
                            'model':name,'gercek_haftalik_n_flows':float(actual.sum()),
                            'tahmin_haftalik_n_flows':float(yhat.sum()),'MASE_hafta_egitim_payda':dw})
            print(f' {pos}/{N_INST} kurum={inst:>3} olcek={scale:>10} model={r["durum"]:<12} '
                  f'tau={ok}/{len(taus)} wall={r["wall_saniye"]:.2f}s RSS={r["peak_rss_mb"]:.1f}MB',flush=True)
        # kurum bitince o ana kadarki ciktilar korunur
        for nm,rows in [('47_04K_Islem_Sure_RSS.tsv',runs),('47_04K_Gunluk_Tahminler.tsv',dailies),
                        ('47_04K_Haftalik_Tahminler.tsv',weeklies),('47_04K_Eksik_Veya_Hatali.tsv',issues)]:
            save_tsv(rows,out/nm)
    scores=[]
    for target,df,act,pred,den in [
        ('GUN',pd.DataFrame(dailies),'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda'),
        ('HAFTA',pd.DataFrame(weeklies),'gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda')]:
        if df.empty:continue
        for (scale,model,inst),g in df.groupby(['olcek','model','kurum_id']):
            stat=lib['metrics'](g[act].to_numpy(dtype=float),g[pred].to_numpy(dtype=float),float(g[den].iloc[0]))
            scores.append({'hedef':target,'olcek':scale,'model':model,'kurum_id':int(inst),
                           'n_ornek':len(g),**stat})
    save_tsv(scores,out/'47_04K_Kurum_Bazli_Metrikler.tsv')
    if scores:
        dat=pd.DataFrame(scores)
        macro=dat.groupby(['hedef','olcek','model'],as_index=False).agg(
            n_kurum=('kurum_id','nunique'),makro_SMAPE=('SMAPE_yuzde','mean'),
            makro_MAE=('MAE','mean'),makro_RMSE=('RMSE','mean'),
            makro_WAPE=('WAPE_yuzde','mean'),makro_R2=('R2','mean'),
            makro_MASE=('MASE','mean'))
    else:macro=pd.DataFrame()
    macro.to_csv(out/'47_04K_Makro_Metrikler.tsv',sep='\t',index=False,encoding='utf-8-sig')
    output={'surum':VERSION,'tip':'5_KURUM_ORTAK_MASKELI_PILOT','n_inst':N_INST,
           'n_calendar_weeks':N_WEEKS,'n_eligible_pairs':len(mask),
           'n_successful_pairs_at_3_scales':len(weeklies)//2,
           'train_days':TRAIN_DAYS,'model':'SARIMA(1,0,0)x(0,1,0,s) MANUEL D_FARK + AR1',
           'seasons':SEASONS,'trained_only_until':str(TRAIN_END),
           'last_validation_exclusive':str(VALID_END),
           'target_after_validation_numerically_read':False,
           'test_blind_claimed':False,'not_full_cohort':True,
           'pilot_failed_tasks':len(issues),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'python':platform.python_version(),'results_folder':str(out)}
    (out/'47_04K_Protokol_Ozet.json').write_text(json.dumps(output,indent=2,ensure_ascii=False,default=json_default),encoding='utf-8')
    print('\n=== 47.4K ORTAK MASKELI SARIMA PILOT OZETI ===')
    print('Kurum:',N_INST,'| planlanan kurum-hafta:',len(mask),'| model-gecerli kurum-hafta:',len(weeklies)//2)
    print('Hata/sinir/atlanan:',len(issues),'| gunluk:',len(dailies),'| haftalik:',len(weeklies))
    if not macro.empty:print(macro.to_string(index=False,float_format=lambda x:f'{x:,.4f}'))
    print('KAYIT:',out)
    print('BITTI: 47.4K pilot; 270 kurumluk SARIMA tamamlanmis DEGIL. GPU GEREKMEZ.')

if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--worker':
        try:worker(Path(sys.argv[2]),Path(sys.argv[3]))
        except Exception:
            traceback.print_exc();sys.exit(2)
    elif os.environ.get('CESNET47K_SELF_TEST','0')=='1':selftest()
    else:main()
