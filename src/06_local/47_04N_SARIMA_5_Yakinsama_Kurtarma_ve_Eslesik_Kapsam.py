# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | 47.4N | SARIMA 47.4L beş yakınsamama hatası.

AMAÇ: 47.4L'de 805/810 başarılı görevin HİÇBİRİNİ değiştirmeden,
öğrenme mimarisini SABİT tutup sadece 5 hatalı görevin sayısal
optimizasyonunu sınamak. Çıktılar AYRI bir 47.4N klasörüne kaydedilir.

Model aynı: z=log1p(n_flows), d_t=z_t-z_(t-s), trend'siz SARIMAX AR(1)
(1,0,0) üzerinde concentrated_scale, enf_stationary=False, inverse differencing.
Orijinal 47.4L: L-BFGS maxiter=35. Bu kurtarma: L-BFGS maxiter=200;
train-only yakınsamazsa BFGS maxiter=200. Optimizasyon kararı validation
hatasına göre DEGİL, sadece training converged flag'ine göre verilir.

İşçi başına süre ve RSS sınırları uygulanır. Hatalı tahminleri veya
converged=False kayıtları geçerli performans sonucu olarak birleştirmez.
Birleştirilmiş RAPORLAR 47.4N klasörüne, 47.4L'ye dokunmadan yazılır.

Google Colab: CPU. Dosyaları aynı `06_Python_Kodları` klasörüne koyun:
  47_04N_SARIMA_5_Yakinsama_Kurtarma_ve_Eslesik_Kapsam.py
  47_04L_SARIMA_270_Kurum_Kesinti_Dayanikli_Tam_Deney.py
  47_04K_SARIMA_5_Kurum_3_Olcek_Ortak_Maske_Pilotu.py
  47_04B_Ridge_Tek_Tau_Pilot.py

Kurtarma koşulları: geçmiş eğitim sonu 2025-06-30, ortak 47.4A maskesi,
gelecekteki validation hedefleri sadece değerlendirmede, bağımsız test okunmaz.
"""
from __future__ import annotations
import os,sys,subprocess,runpy,hashlib,json,uuid,time,platform,traceback,warnings
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
CODE=ROOT/'06_Python_Kodları'
L_SOURCE=Path(os.environ.get('CESNET47N_47L_SOURCE', str(CODE/'47_04L_SARIMA_270_Kurum_Kesinti_Dayanikli_Tam_Deney.py')))
ORIGINAL=Path(os.environ.get('CESNET47N_47L_DIR', str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi'/'47_04L_SARIMA_270_TAM_RESUME')))
OUT=Path(os.environ.get('CESNET47N_OUT',str(ORIGINAL.parent/'47_04N_SARIMA_YAKINSAMA_KURTARMA')))
MAXITER=int(os.environ.get('CESNET47N_MAXITER','200'))
TIMEOUT=float(os.environ.get('CESNET47N_TIMEOUT','180'))
RSS_LIMIT=float(os.environ.get('CESNET47N_MAX_RSS_MB','2400'))
BFGS_FALLBACK=os.environ.get('CESNET47N_BFGS_FALLBACK','1')=='1'
TARGETS={(148,'10_minutes'),(153,'1_day'),(192,'10_minutes'),(284,'10_minutes'),(284,'1_hour')}
SCALES=('10_minutes','1_hour','1_day')
VERSION='47.4N-v1.0'


def check(cond,msg):
    if not bool(cond):raise RuntimeError(msg)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    os.replace(tmp,path)


def rss_mb(pid):
    try:
        with open(f'/proc/{pid}/status',encoding='ascii') as f:
            for line in f:
                if line.startswith('VmRSS:'):return int(line.split()[1])/1024
    except (ValueError,OSError,IndexError):pass
    return None


def safe_value(v):
    if isinstance(v,(np.generic,)):return v.item()
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,dict):return {str(k):safe_value(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [safe_value(x) for x in v]
    if isinstance(v,(float,int,str,bool)) or v is None:return v
    return str(v)


def inv_seasonal(zh,dp,s):
    zh=np.asarray(zh,dtype=float);dp=np.asarray(dp,dtype=float)
    check(len(zh)>=s and np.isfinite(zh[-s:]).all(),'Mevsimsel gecmis eksik')
    out=np.empty(len(dp),dtype=float)
    n=len(zh)
    for j in range(len(dp)):
        out[j]=dp[j]+(zh[n+j-s] if j<s else out[j-s])
    return out


def worker(inp:Path,out:Path,method:str):
    # 47.4K ile AYNI model tanimi; sadece optimizer / maxiter degisiyor.
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    import statsmodels
    t0=time.perf_counter()
    with np.load(inp,allow_pickle=False) as z:
        train=np.asarray(z['train'],dtype=float)
        tau_h=np.asarray(z['tau_histories'],dtype=float)
        s=int(z['season']);slots=int(z['slots']);cap=float(z['cap']);maxiter=int(z['maxiter'])
    check(method in ('lbfgs','bfgs'),'Desteklenmeyen optimizer')
    check(len(train)==631*slots and tau_h.ndim==2 and tau_h.shape[1]==631*slots,
          '631-gun boyut hatasi')
    check(np.isfinite(train).mean()>=.85 and np.nanmin(train)>=0,'Egitim kapsami hatali')
    check(np.isfinite(cap) and cap>0,'Train tabanli tavan gecersiz')
    z=np.log1p(train)
    dz=z[s:]-z[:-s]
    check(np.isfinite(dz).sum()>3*s,'Mevsimsel farkta gecerli egitim az')
    mod=SARIMAX(dz,order=(1,0,0),seasonal_order=(0,0,0,0),trend='n',
                enforce_stationarity=False,enforce_invertibility=False,concentrate_scale=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        fitted=mod.fit(disp=False,maxiter=maxiter,method=method,low_memory=True)
    converged=bool(fitted.mle_retvals.get('converged',False))
    result={'durum':'BASARILI' if converged else 'YAKINSAMADI',
            'optimizer':method,'converged':converged,'maxiter':maxiter,
            'n_valid_train':int(np.isfinite(train).sum()),
            'n_valid_differences':int(np.isfinite(dz).sum()),
            'train_difference_std':float(np.nanstd(dz)),
            'train_difference_unique_rounded':int(len(np.unique(np.round(dz[np.isfinite(dz)],8)))),
            'fit_seconds':float(time.perf_counter()-t0),
            'mle_retvals':safe_value(fitted.mle_retvals),
            'ar_params':safe_value(np.asarray(fitted.params)),
            'warning_texts':[str(w.message)[:250] for w in caught][:8],
            'statsmodels':statsmodels.__version__,'tau_results':[]}
    if converged:
        for idx,h in enumerate(tau_h):
            t1=time.perf_counter()
            try:
                check(np.isfinite(h).mean()>=.85 and np.nanmin(h)>=0,'Tau kapsami yetersiz')
                check(np.isfinite(h[-s:]).all(),'Son sezon gecmisi eksik')
                zh=np.log1p(h);dh=zh[s:]-zh[:-s]
                current=fitted.apply(dh,refit=False)
                pred_d=np.asarray(current.forecast(7*slots),dtype=float)
                check(pred_d.shape==(7*slots,) and np.isfinite(pred_d).all(),'Gecersiz fark tahmini')
                pred_log=inv_seasonal(zh,pred_d,s)
                yhat=np.expm1(np.clip(pred_log,0,np.log1p(cap)))
                check(np.isfinite(yhat).all() and (yhat>=0).all(),'Ters donusum hatasi')
                result['tau_results'].append({'index':idx,'durum':'BASARILI',
                   'tahmin_gunluk_n_flows':yhat.reshape(7,slots).sum(axis=1).tolist(),
                   'state_and_forecast_seconds':time.perf_counter()-t1})
            except Exception as exc:
                result['tau_results'].append({'index':idx,'durum':'HATALI',
                   'hata':str(exc)[:600],'state_and_forecast_seconds':time.perf_counter()-t1})
    result['worker_seconds']=time.perf_counter()-t0
    write_json(out,result)


def isolated_attempt(inp,out,log,method):
    start=time.perf_counter();peak=0.;issue=None
    with log.open('w',encoding='utf-8') as f:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),
                           '--worker',str(inp),str(out),method],stdout=f,stderr=subprocess.STDOUT)
        try:
            while p.poll() is None:
                x=rss_mb(p.pid)
                if x is not None:peak=max(peak,x)
                if time.perf_counter()-start>TIMEOUT:
                    issue=f'TIMEOUT_{TIMEOUT:.0f}s';p.kill();break
                if x is not None and x>RSS_LIMIT:
                    issue=f'RSS_{RSS_LIMIT:.0f}MB';p.kill();break
                time.sleep(.25)
            p.wait(timeout=10)
        except Exception as exc:
            issue=f'ISLEM_{exc}';p.kill();p.wait()
    sec=time.perf_counter()-start
    if issue or p.returncode!=0 or not out.is_file():
        result={'durum':'SINIR_ASIMI' if issue else 'HATALI',
                'hata':str(issue or log.read_text(encoding='utf-8',errors='replace')[-2000:]),
                'converged':False,'tau_results':[]}
    else:result=json.loads(out.read_text(encoding='utf-8'))
    result.update({'optimizer':method,'wall_saniye':sec,'peak_rss_mb':round(peak,2),
                  'exit_code':p.returncode})
    return result


def load_state_folder(folder):
    p=Path(folder)/'DURUM.json'
    if not p.is_file():return 'YOK'
    return json.loads(p.read_text(encoding='utf-8'))['durum']


def main():
    check(L_SOURCE.is_file(),'47.4L ana kodu Drive klasorunde bulunamadi: '+str(L_SOURCE))
    check(MAXITER>=36 and TIMEOUT>=15 and RSS_LIMIT>=128,'Kurtarma kaynak ayarlari gecersiz')
    # Orijinal 47.4L protokol, kayit ve tahmin dosyalari ASLA DEGISTIRILMEZ.
    l=runpy.run_path(str(L_SOURCE),run_name='__47N_LIBRARY__')
    check(l['RUN_DIR']==ORIGINAL,'47L kodunda farkli orijinal RUN_DIR var; CESNET47N_47L_DIR esitleyin')
    manifest_orig=ORIGINAL/'SABIT_PROTOKOL.json'
    check(manifest_orig.is_file(),'47L manifest yok')
    old=json.loads(manifest_orig.read_text(encoding='utf-8'))
    check(old.get('model')=='log1p + manual delta_s + AR(1) + inverse delta_s',
          'Orijinal model protokolu beklenenden farkli')
    check(int(old['maxiter'])==35,'Orijinal 47L maxiter=35 degil')
    check(int(old['n_mask'])==1484,'Orijinal maske 1484 degil')
    check(len(old['all_270_ids'])==270,'Orijinal kohort 270 degil')
    k,lib,ids,mask=l['load_dependencies']()
    check(len(ids)==270 and len(mask)==1484,'Guncel protokol degisti')
    # 47.4L'nin kayit altina aldigi yardimci kod ve maske SHA256 degerleri
    # ile birebir uyumu zorunlu tut. Kod degistiyse kurtarma geriye dogru
    # karsilastirilabilir sayilamaz.
    check(sha(l['SOURCE'])==old['source_47K_sha256'],
          '47.4K kaynak SHA256 orijinal 47L manifestinden farkli')
    check(sha(k['HELPER'])==old['helper_47B_sha256'],
          '47.4B yardimci SHA256 orijinal 47L manifestinden farkli')
    check(sha(k['A_DIR']/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv')==old['47A_mask_sha256'],
          '47.4A maske SHA256 orijinal 47L manifestinden farkli')
    check(sha(k['A_DIR']/'47_04A_Ilk_Yil_Kurum_Kohortu.tsv')==old['47A_cohort_sha256'],
          '47.4A kurum kohortu SHA256 orijinal 47L manifestinden farkli')
    ids_idx=set(int(x) for x in ids)
    check(all(x in ids_idx for x,_ in TARGETS),'Hata kurumunun kohort disinda oldugu goruldu')
    before={}
    for i in ids:
        for sc in SCALES:
            before[(int(i),sc)]=l['task_state'](i,sc)
    failed={t for t,v in before.items() if v=='HATALI'}
    other_bad={t:v for t,v in before.items() if v not in ('HATALI','OK')}
    check(not other_bad,f'47L orijinalinde bozuk veya eksik gorev: {list(other_bad.items())[:10]}')
    check(failed==TARGETS, f'47L hatali gorev listesi degismis: {sorted(failed)}')
    check(sum(v=='OK' for v in before.values())==805,'Orijinal 805 basarili gorev sayisi degisti')
    manifest={'deney':VERSION,'original_manifest_sha256':sha(manifest_orig),
              'source_47L_sha256':sha(L_SOURCE),'source_47K_sha256':sha(k['__file__']) if '__file__' in k else sha(l['SOURCE']),
              'helper_sha256':sha(k['HELPER']),'original_dir':str(ORIGINAL),
              'original_47L_maxiter':35,'recovery_maxiter':MAXITER,
              'optimizer_order':['lbfgs']+(['bfgs'] if BFGS_FALLBACK else []),
              'timeout_each_sec':TIMEOUT,'rss_limit_each_mb':RSS_LIMIT,
              'targets':sorted([f'{i}:{sc}' for i,sc in TARGETS]),
              'objective_selection':'converged on TRAIN ONLY, not validation performance',
              'no_change_to_47L':True}
    OUT.mkdir(parents=True,exist_ok=True)
    mfile=OUT/'47_04N_Sabit_Kurtarma_Protokolu.json'
    if mfile.exists():
        check(json.loads(mfile.read_text(encoding='utf-8'))==manifest,
              '47.4N manifest farkli. Ayni klasorde degisik optimizasyonlari birlestirmeyin.')
    else:write_json(mfile,manifest)
    (OUT/'_gecici').mkdir(exist_ok=True)
    (OUT/'gorevler').mkdir(exist_ok=True)
    (OUT/'optimizer_kayitlari').mkdir(exist_ok=True)
    (OUT/'loglar').mkdir(exist_ok=True)
    print('='*94)
    print('CESNET TS26 | 47.4N | 5 YAKINSAMAMA GOREVI | ORIJINAL 47L YAZMA KORUMALI')
    print('47L: 805 BASARILI / 5 HATALI; 47N: LBFGS200 -> gerekiyorsa BFGS200')
    print('5 kurum-olcek:',sorted(TARGETS),'| GPU GEREKMEZ')
    print('47L:',ORIGINAL,'\n47N:',OUT)
    print('='*94,flush=True)
    # Library'deki run_one işlevini aynen yeniden kullan, yalnızca kendi geçici dizininde
    # sayısal optimizasyonun iterasyon üst sınırını ve çalışanı kontrol et.
    run_one=l['run_one'];save_task=l['save_task']
    run_one.__globals__['RUN_DIR']=OUT
    run_one.__globals__['MAXITER']=MAXITER
    check(save_task.__globals__['RUN_DIR']==OUT,'Kayit dizini yanlis - 47L dosyalarina yazilmayacak')
    selected=sorted({i for i,_ in TARGETS})
    data=k['load_selected'](lib,selected)
    tau_by={int(i):sorted(x.tau_utc.tolist()) for i,x in mask.groupby('kurum_id')}
    diagnostics={}
    for j,(inst,scale) in enumerate(sorted(TARGETS),1):
        rescue_dir=OUT/'gorevler'/f'kurum_{inst:03d}_{scale}'
        if load_state_folder(rescue_dir)=='BASARILI':
            print(f'{j}/5 kurum={inst:3d} olcek={scale:10s} => daha once KURTARILMIS, atlandi',flush=True)
            continue
        if rescue_dir.exists():
            # Fail task tekrar denenmez; ayni protokolde basarisizlar kayitli kalir.
            print(f'{j}/5 kurum={inst:3d} olcek={scale:10s} => onceki başarısız 47N denemesi korunuyor',flush=True)
            continue
        methods=['lbfgs']+(['bfgs'] if BFGS_FALLBACK else [])
        attempt_log=[];winner={}
        def retry_runner(inp,out,log):
            nonlocal attempt_log,winner
            for method in methods:
                tmpout=OUT/'_gecici'/f'{inst}_{scale}_{method}_{uuid.uuid4().hex}.json'
                templog=OUT/'loglar'/f'{inst}_{scale}_{method}.log'
                ans=isolated_attempt(inp,tmpout,templog,method)
                attempt_log.append({key:ans.get(key) for key in ('optimizer','durum','converged','wall_saniye','peak_rss_mb','fit_seconds','mle_retvals','train_difference_std','train_difference_unique_rounded','hata','warning_texts')})
                tmpout.unlink(missing_ok=True)
                print(f'   kurum={inst} {scale} optimizer={method} durum={ans["durum"]} '
                      f'converged={ans.get("converged")} wall={ans["wall_saniye"]:.2f}s',flush=True)
                if ans['durum']=='BASARILI' and ans.get('converged') is True:
                    winner=ans
                    return ans
            return ans
        kk=dict(k);kk['isolated_run']=retry_runner
        rec,status=run_one(inst,scale,data[inst],tau_by.get(inst,[]),kk,lib)
        # Kurtarma denemesi farklı optimizer, sadece kurtarma kayıtlarına yazılır.
        if status=='BASARILI':
            rec['t'][0]['hata']=''
        save_task(inst,scale,rec,status)
        write_json(OUT/'optimizer_kayitlari'/f'kurum_{inst:03d}_{scale}.json',{
            'kurum_id':inst,'olcek':scale,'beklenen_tau':len(tau_by.get(inst,[])),
            'kurtarma_durum':status,'winner_optimizer':winner.get('optimizer'),
            'attempts':attempt_log,'kayit_47L_degistirilmedi':True})
        diagnostics[(inst,scale)]=status
        print(f'{j}/5 kurum={inst:3d} olcek={scale:10s} SONUC={status} '
              f'hafta={len(rec["w"])//2}/{len(tau_by.get(inst,[]))}',flush=True)
    # Kapsam birleştirmesi yalnızca OK görevlerden, asıl 47L klasörüne HIC yazmadan.
    nd=[];nw=[];nt=[];ni=[];merged_status={};recovery_origin=[]
    for inst in ids:
        for sc in SCALES:
            task=(int(inst),sc)
            if task in TARGETS:
                folder=OUT/'gorevler'/f'kurum_{int(inst):03d}_{sc}'
                provenance='47N_RECOVERY'
            else:
                folder=ORIGINAL/'gorevler'/f'kurum_{int(inst):03d}_{sc}'
                provenance='47L_ORIGINAL'
            state=load_state_folder(folder)
            merged_status[task]=state
            if state!='BASARILI':continue
            for arr,filename in [(nd,l['NAME_D']),(nw,l['NAME_W']),
                                 (nt,l['NAME_T']),(ni,l['NAME_I'])]:
                df=pd.read_csv(folder/filename,sep='\t',encoding='utf-8-sig')
                if len(df):
                    df['kaynak_denemesi']=provenance
                    arr.append(df)
            recovery_origin.append({'kurum_id':int(inst),'olcek':sc,'gorev_kaynagi':provenance,
                                    'gorev_durumu':state})
    merged={}
    for name,frames,cols in [
      ('gunluk',nd,l['D_COLS']),('haftalik',nw,l['W_COLS']),
      ('egitim',nt,l['T_COLS']),('sorunlar',ni,l['I_COLS'])]:
        df=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=cols+['kaynak_denemesi'])
        merged[name]=df
        df.to_csv(OUT/f'47_04N_Birlesik_{name}.tsv',sep='\t',index=False,encoding='utf-8-sig',float_format='%.15g')
    pd.DataFrame(recovery_origin).to_csv(OUT/'47_04N_Gorev_Kaynagi.tsv',sep='\t',index=False,encoding='utf-8-sig')
    day=merged['gunluk'];week=merged['haftalik']
    if len(day):check(not day[['kurum_id','tau_utc','hedef_gun_utc','olcek','model']].duplicated().any(),
                      'Birlesik gunluk tahmin anahtarinda tekrar')
    if len(week):check(not week[['kurum_id','tau_utc','olcek','model']].duplicated().any(),
                       'Birlesik haftalik tahmin anahtarinda tekrar')
    maskset=set((int(a),str(pd.Timestamp(b))) for a,b in zip(mask['kurum_id'],mask['tau_utc']))
    cover={}
    for scale in SCALES:
        ws=week[(week.olcek==scale)&(week.model=='SARIMA_47L')]
        found=set((int(a),str(pd.Timestamp(b))) for a,b in zip(ws.kurum_id,ws.tau_utc))
        check(found.issubset(maskset),'47N birlesik orijinal maskeyi asan tahmin var')
        cover[scale]={'beklenen':1484,'elde':len(found),'eksik':len(maskset-found),
                      'eksik_kurumler':sorted(set(i for i,_ in maskset-found))}
    valid_full=all(c['eksik']==0 for c in cover.values()) and len(day)==62328 and len(week)==8904
    # Aynı kurum, hafta ve hedef gün için gözlenen değer üç çözünürlükte eşit olmalı.
    for dtype,df,actual,pred in [('GUN',day,'gercek_gunluk_n_flows','tahmin_gunluk_n_flows'),
                                 ('HAFTA',week,'gercek_haftalik_n_flows','tahmin_haftalik_n_flows')]:
        if len(df)==0:continue
        keys=['kurum_id','tau_utc']+(['hedef_gun_utc'] if dtype=='GUN' else [])
        v=df.groupby(keys)[actual].agg(['min','max'])
        check(np.allclose(v['min'],v['max'],rtol=1e-12,atol=1e-4),f'{dtype} hedef olcek tutarsiz')
        n=df[df.model=='Naive_7'].groupby(keys)[pred].agg(['min','max'])
        check(np.allclose(n['min'],n['max'],rtol=1e-12,atol=1e-4),f'{dtype} Naive eslesik degil')
    scores=[]
    for target,df,actual,pred,den in [
        ('GUN',day,'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda'),
        ('HAFTA',week,'gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda')]:
        for (inst,scale,model),sub in df.groupby(['kurum_id','olcek','model']):
            denom=sub[den].dropna()
            m=lib['metrics'](sub[actual].to_numpy(dtype=float),sub[pred].to_numpy(dtype=float),
                             float(denom.iloc[0]) if len(denom) else float('nan'))
            scores.append({'hedef':target,'kurum_id':int(inst),'olcek':scale,'model':model,
                           'n_ornek':len(sub),'n_tau':sub.tau_utc.nunique(),**m})
    score_df=pd.DataFrame(scores)
    score_df.to_csv(OUT/'47_04N_Kurum_Bazli_Metrikler.tsv',sep='\t',index=False,encoding='utf-8-sig')
    macro=pd.DataFrame()
    if len(score_df):
        macro=score_df.groupby(['hedef','olcek','model'],as_index=False).agg(
            n_kurum=('kurum_id','nunique'),makro_SMAPE=('SMAPE_yuzde','mean'),
            makro_MAE=('MAE','mean'),makro_RMSE=('RMSE','mean'),
            makro_WAPE=('WAPE_yuzde','mean'),makro_R2=('R2','mean'),
            makro_MASE=('MASE','mean'),medyan_MASE=('MASE','median'))
    macro.to_csv(OUT/'47_04N_Makro_Metrikler.tsv',sep='\t',index=False,encoding='utf-8-sig')
    recovered=sum(merged_status.get(t)=='BASARILI' for t in TARGETS)
    good=sum(v=='BASARILI' for v in merged_status.values())
    status='TAM_810_OPTIMIZASYON_KURTARMA' if good==810 and valid_full else (
           'TAM_TAHMIN_KAPSAMI_EGITIM_KISMI' if valid_full else 'KISMI')
    summary={'deney':VERSION,'durum':status,'gorev_basarili':good,'gorev_beklenen':810,
             'kurtarilan_gorev':recovered,'kurtarilamayan_hedef_gorevler':[
                 {'kurum_id':i,'olcek':s} for i,s in sorted(TARGETS) if merged_status.get((i,s))!='BASARILI'],
             'olcek_bazli_kapsam':cover,'gunluk_satir':len(day),'haftalik_satir':len(week),
             'tam_hedef_tahmini':valid_full,'maxiter_sonuc':MAXITER,
             'original_47L_unchanged':True,'protokol':str(mfile),
             'kayit':str(OUT),'zaman_utc':datetime.now(timezone.utc).isoformat()}
    write_json(OUT/'47_04N_Ozet.json',summary)
    print('\n'+'='*90)
    print('=== 47.4N SAYISAL OPTIMIZASYON KURTARMA VE ESLESIK KAPSAM ===')
    print('Durum:',status,'| model gorev:',good,'/810 | kurtarilan:',recovered,'/5')
    for sc,val in cover.items():print(f'{sc:>10}: tahmin ciftleri {val["elde"]}/{val["beklenen"]}, eksik={val["eksik"]} kurum={val["eksik_kurumler"]}')
    print('Gunluk:',len(day),'/62328, Haftalik:',len(week),'/8904')
    if len(macro):print(macro.to_string(index=False,float_format=lambda x:f'{x:,.4f}'))
    print('Orijinal 47.4L degistirilmedi. CIKTI:',OUT)
    print('GPU GEREKMEZ. Bu kurtarma NUMERIK optimizer protokolu degisikligi olarak raporlanmalidir.')
    return summary


def selftest():
    # Dosya/durum eslesmesi, mevsimsel ters fonksiyonu ve modelin gercek fit/forecast smoke testleri
    assert np.allclose(inv_seasonal(np.arange(20,dtype=float),np.zeros(4),7), np.arange(13,17,dtype=float))
    x=np.arange(631,dtype=float)
    rng=np.random.default_rng(47)
    train=500+70*np.sin(2*np.pi*x/7)+rng.normal(0,20,len(x))
    train=np.maximum(train,0)
    base=Path('/tmp')/f'47N_test_{uuid.uuid4().hex}'
    base.mkdir()
    try:
        inp=base/'test.npz';out=base/'test.json'
        np.savez_compressed(inp,train=train,tau_histories=train[None,:],
                            season=7,slots=1,cap=float(np.max(train)*5),maxiter=200)
        worker(inp,out,'lbfgs')
        d=json.loads(out.read_text(encoding='utf-8'))
        check(d['converged'] and len(d['tau_results'])==1,'Sentetik model yakinsamadi/tahmin edilmedi')
        arr=np.asarray(d['tau_results'][0]['tahmin_gunluk_n_flows'],float)
        check(arr.shape==(7,) and np.isfinite(arr).all() and (arr>=0).all(),'Sentetik 7gun tahmin gecersiz')
        print('47N SELFTEST OK: mevsimsel fark, LBFGS fit, 7 gunluk tahmin, log/optimizasyon')
    finally:
        import shutil
        shutil.rmtree(base,ignore_errors=True)

if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    elif len(sys.argv)==5 and sys.argv[1]=='--worker':
        try:worker(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])
        except Exception:traceback.print_exc();sys.exit(2)
    else:main()
