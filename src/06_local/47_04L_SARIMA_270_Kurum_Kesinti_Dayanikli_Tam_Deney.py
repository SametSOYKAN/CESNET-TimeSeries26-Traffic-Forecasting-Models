# -*- coding: utf-8 -*-
"""CESNET TimeSeries26 | 47.4L | SARIMA 270 kurum x 3 olcek tam deney.

47.4K PILOTUNUN AYNI 631 gun + AR(1)/manuel mevsimsel fark modeli kullanilir:
    log1p(y), delta_s(z), AR(1), ters mevsimsel fark, expm1, egitim cap.
    10_minutes s=144, 1_hour s=24, 1_day s=7.
Hiperparametreler/maske sabit; train 2023-10-09..2025-06-30, val 2025-07-01..10-08;
test n_flows ASLA numerik okunmaz. Tahmin baslangicindan sonraki hedef kullanilmaz.

GEREKLI DOSYALAR ayni Drive/06_Python_Kodlari klasorunde:
  - 47_04L_SARIMA_270_Kurum_Kesinti_Dayanikli_Tam_Deney.py (bu dosya)
  - 47_04K_SARIMA_5_Kurum_3_Olcek_Ortak_Maske_Pilotu.py (ayni modelin isci kodu)
  - 47_04B_Ridge_Tek_Tau_Pilot.py (ortak veri okuma/metrik API'si)

CPU kullanin. Deney ile test arasinda veri kacagi onlemleri korunur.
Ilk calistirma:  os.environ['CESNET47L_MAX_NEW_TASKS']='3'  # 1 kurum, 3 olcek
Sonraki:        os.environ['CESNET47L_MAX_NEW_TASKS']='0'  # kalan hepsi
Hatali islerin yeniden denenmesi: CESNET47L_RETRY_FAILED=1
UYARI: Tum 810 model ve 1484*3 kurum-hafta eslesmedikce TAM ibaresi YOK.
"""
from __future__ import annotations
import os, sys, runpy, json, hashlib, time, uuid, shutil, platform, traceback
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
CODE = ROOT/'06_Python_Kodları'
OUTROOT = Path(os.environ.get('CESNET47_REPORT_ROOT', str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
SOURCENAME = '47_04K_SARIMA_5_Kurum_3_Olcek_Ortak_Maske_Pilotu.py'
SOURCE = Path(os.environ.get('CESNET47L_SARIMA_SOURCE', str(CODE/SOURCENAME)))
RUN_DIR = Path(os.environ.get('CESNET47L_RUN_DIR', str(OUTROOT/'47_04L_SARIMA_270_TAM_RESUME')))
MAX_NEW = int(os.environ.get('CESNET47L_MAX_NEW_TASKS','0'))
RETRY_FAILED = os.environ.get('CESNET47L_RETRY_FAILED','0')=='1'
TIMEOUT = float(os.environ.get('CESNET47L_TIMEOUT','180'))
MEM_MB = float(os.environ.get('CESNET47L_MAX_RSS_MB','2400'))
MAXITER = int(os.environ.get('CESNET47L_MAXITER','35'))
SCALES = ('10_minutes','1_hour','1_day')
NAME_D='47_04L_Gunluk_Tahminler.tsv'
NAME_W='47_04L_Haftalik_Tahminler.tsv'
NAME_T='47_04L_Calisma_Kayitlari.tsv'
NAME_I='47_04L_Hatalar.tsv'
D_COLS=['kurum_id','tau_utc','hedef_gun_utc','gun_ufku','olcek','model','gercek_gunluk_n_flows',
        'tahmin_gunluk_n_flows','MASE_gun_egitim_payda']
W_COLS=['kurum_id','tau_utc','olcek','model','gercek_haftalik_n_flows',
        'tahmin_haftalik_n_flows','MASE_hafta_egitim_payda']
T_COLS=['kurum_id','olcek','durum','planli_tau','basarili_tau','egitim_gunu','mevsimsellik_s',
        'maxiter','converged','fit_saniye','worker_saniye','wall_saniye','peak_rss_mb',
        'n_valid_train','n_valid_differences','common_complete_train_days','train_based_cap',
        'MASE_gun_egitim_payda','MASE_hafta_egitim_payda','hata']
I_COLS=['kurum_id','olcek','tau_utc','durum','hata']
VERSION='47.4L-v1.0'

def check(value, message):
    if not bool(value): raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_table(rows, cols, path):
    pd.DataFrame(rows,columns=cols).to_csv(path,sep='\t',encoding='utf-8-sig',index=False,float_format='%.15g')

def taskpath(inst,scale):
    return RUN_DIR/'gorevler'/f'kurum_{int(inst):03d}_{scale}'

def json_write_atomic(path,obj):
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    os.replace(tmp,path)

def task_state(inst,scale):
    folder=taskpath(inst,scale)
    state=folder/'DURUM.json'
    if not state.is_file():return 'YOK'
    try:
        o=json.loads(state.read_text(encoding='utf-8'))
        check(int(o['kurum_id'])==int(inst) and o['olcek']==scale,'Gorev kimligi tutarsiz')
        for name,cols,key in [(NAME_D,D_COLS,'n_daily'),(NAME_W,W_COLS,'n_weekly'),
                              (NAME_T,T_COLS,'n_train'),(NAME_I,I_COLS,'n_issues')]:
            df=pd.read_csv(folder/name,sep='\t',encoding='utf-8-sig')
            check(set(cols).issubset(df.columns),'Sutun eksik: '+name)
            check(len(df)==int(o[key]),'Satir sayisi tutarsiz: '+name)
        return 'OK' if o['durum']=='BASARILI' else 'HATALI'
    except (OSError,ValueError,KeyError,RuntimeError,TypeError):return 'BOZUK'

def save_task(inst,scale,records,status):
    tmpbase=RUN_DIR/'_gecici';tmpbase.mkdir(exist_ok=True)
    temp=tmpbase/f'{int(inst):03d}_{scale}_{uuid.uuid4().hex}'
    temp.mkdir()
    try:
        for name,cols,rows in [(NAME_D,D_COLS,records['d']), (NAME_W,W_COLS,records['w']),
                               (NAME_T,T_COLS,records['t']), (NAME_I,I_COLS,records['i'])]:
            write_table(rows,cols,temp/name)
        state={'kurum_id':int(inst),'olcek':scale,'durum':status,
               'n_daily':len(records['d']),'n_weekly':len(records['w']),
               'n_train':len(records['t']),'n_issues':len(records['i']),
               'yazilma_utc':datetime.now(timezone.utc).isoformat()}
        (temp/'DURUM.json').write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding='utf-8')
        target=taskpath(inst,scale)
        if target.exists():shutil.rmtree(target)
        os.replace(temp,target)
    finally:
        if temp.exists():shutil.rmtree(temp,ignore_errors=True)

def load_dependencies():
    check(SOURCE.is_file(),'47.4K kaynak kodu eksik: '+str(SOURCE))
    check(MAX_NEW>=0 and TIMEOUT>5 and MEM_MB>=128 and MAXITER>=1,'Kaynak veya gorev ayari hatali')
    os.environ['CESNET47B_N_INST']='270'
    os.environ['CESNET47B_N_WEEKS']='13'
    os.environ['CESNET47K_TIMEOUT']=str(TIMEOUT)
    os.environ['CESNET47K_MAX_RSS_MB']=str(MEM_MB)
    os.environ['CESNET47K_MAXITER']=str(MAXITER)
    k=runpy.run_path(str(SOURCE),run_name='__47L_SARIMA_LIBRARY__')
    check(all(x in k for x in ('HELPER','ARCHIVE','A_DIR','FIRST','TRAIN_END','VALID_END',
        'TRAIN_DAYS','SEASONS','SLOTS','SCALES','isolated_run','load_selected','json_default')),
        '47K kaynak API degisti')
    check(k['HELPER'].is_file(),'47B yardimci yok: '+str(k['HELPER']))
    check(k['ARCHIVE'].is_file(),'CESNET arsivi yok: '+str(k['ARCHIVE']))
    check(k['A_DIR'].is_dir(),'47.4A maske klasoru yok: '+str(k['A_DIR']))
    check(k['TRAIN_DAYS']==631 and k['SEASONS']=={'10_minutes':144,'1_hour':24,'1_day':7}
          and k['SLOTS']=={'10_minutes':144,'1_hour':24,'1_day':1},'47K protokol degisti')
    check(str(k['TRAIN_END'])=='2025-07-01 00:00:00+00:00', 'Train kesiti degisti')
    lib=runpy.run_path(str(k['HELPER']),run_name='__47L_RIDGE_HELPER__')
    ids,mask,weeks=lib['load_protocol']()
    check(len(ids)==270 and len(mask)==1484 and len(weeks)==8,'47.4A tam maske tutarsiz')
    check(mask[['kurum_id','tau_utc']].duplicated().sum()==0,'Maskede tekrar var')
    return k,lib,ids,mask

def prepare_manifest(k,ids,mask):
    manifest={
        'experiment':'47.4L','version':VERSION,
        'model':'log1p + manual delta_s + AR(1) + inverse delta_s',
        'source_47K_sha256':sha(SOURCE),'helper_47B_sha256':sha(k['HELPER']),
        '47A_cohort_sha256':sha(k['A_DIR']/'47_04A_Ilk_Yil_Kurum_Kohortu.tsv'),
        '47A_mask_sha256':sha(k['A_DIR']/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv'),
        'archive_path':str(k['ARCHIVE']),'archive_size':int(k['ARCHIVE'].stat().st_size),
        'train_days':631,'seasons':k['SEASONS'],'scales':list(SCALES),
        'maxiter':MAXITER,'timeout_seconds':TIMEOUT,'rss_limit_mb':MEM_MB,
        'train_end':str(k['TRAIN_END']),'valid_end':str(k['VALID_END']),
        'all_270_ids':[int(x) for x in ids], 'n_mask':len(mask),
        'no_test_target_numeric_use':True}
    RUN_DIR.mkdir(parents=True,exist_ok=True)
    manifest_file=RUN_DIR/'SABIT_PROTOKOL.json'
    if manifest_file.exists():
        old=json.loads(manifest_file.read_text(encoding='utf-8'))
        check(manifest==old,'Mevcut sonuclarla yeni 47L kaynak/maske/model/limit protokolu AYNI DEGIL. '
              'Eski dosyalarla yeni modeli karistirmayin. Yeni 47L_RUN_DIR belirleyin.')
    else:json_write_atomic(manifest_file,manifest)
    (RUN_DIR/'gorevler').mkdir(exist_ok=True)
    (RUN_DIR/'_gecici').mkdir(exist_ok=True)
    return manifest

def run_one(inst,scale,loc,taus,k,lib):
    d=[];w=[];t=[];issues=[]
    first=k['FIRST'];slots=int(k['SLOTS'][scale]);s=int(k['SEASONS'][scale])
    train_len=int(k['TRAIN_DAYS'])*slots
    wall0=time.perf_counter()
    status='HATALI';raw={}
    ncomplete=0;dd=np.nan;dw=np.nan;cap=np.nan
    try:
        common,ncomplete=lib['complete_shared_days'](loc)
        dd,dw,_,_=lib['mase_denominators'](common)
        ytrain=np.asarray(loc[scale][:train_len],dtype=float)
        check(len(ytrain)==train_len,'Train uzunluk farki')
        cap=5.*float(np.nanmax(ytrain))
        check(np.isfinite(cap) and cap>0,'Egitimden hesaplanan tavan gecersiz')
        histories=[];truths=[]
        for tau in taus:
            tau=pd.Timestamp(tau)
            day=int((tau-first)/pd.Timedelta(days=1))
            idx=day*slots
            hist=np.asarray(loc[scale][idx-train_len:idx],dtype=float)
            check(len(hist)==train_len,f'Gecmis uzunluk eksigi: {tau}')
            actual=np.asarray(loc['1_day'][day:day+7],dtype=float)
            prev=np.asarray(loc['1_day'][day-7:day],dtype=float)
            check(len(actual)==7 and np.isfinite(actual).all() and
                  len(prev)==7 and np.isfinite(prev).all(),'Ortak maskeye gore hedef/gecmis eksik')
            fine=np.asarray(loc[scale][idx:idx+7*slots],dtype=float)
            check(len(fine)==7*slots and np.isfinite(fine).all(), 'Hedef olcekte bosluk')
            check(np.allclose(fine.reshape(7,slots).sum(axis=1),actual,atol=1e-6,rtol=0),
                  'Ortak maske gunluk hedef farki')
            histories.append(hist);truths.append((actual,prev))
        tempdir=RUN_DIR/'_gecici'
        basename=f'{inst:03d}_{scale}_{uuid.uuid4().hex}'
        inp=tempdir/(basename+'.npz')
        out=tempdir/(basename+'.json')
        log=tempdir/(basename+'.log')
        try:
            np.savez_compressed(inp,train=ytrain,
                tau_histories=np.asarray(histories,dtype=float).reshape(len(taus),train_len),
                season=s,slots=slots,cap=cap,maxiter=MAXITER)
            raw=k['isolated_run'](inp,out,log)
        finally:
            inp.unlink(missing_ok=True)
            # normal durumda gecici dosyalari biriktirmeyin; hata ayrintisi meta kaydinda kalir
            out.unlink(missing_ok=True);log.unlink(missing_ok=True)
        if raw['durum']!='BASARILI':
            raise RuntimeError(str(raw.get('durum'))+': '+str(raw.get('hata','converged=False'))[:600])
        check(raw.get('converged') is True,'Yakinsama false')
        check(len(raw.get('tau_results',[]))==len(taus),'Model tau sonucu eksik')
        predicted={}
        for rr in raw['tau_results']:
            j=int(rr['index'])
            check(j not in predicted and j>=0 and j<len(taus),'Tau index tekrari/aralik')
            check(rr['durum']=='BASARILI',f'{taus[j]}: '+str(rr.get('hata','tahmin basarisiz')))
            pr=np.asarray(rr['tahmin_gunluk_n_flows'],dtype=float)
            check(pr.shape==(7,) and np.isfinite(pr).all() and (pr>=0).all(),'7gun gecersiz tahmin')
            predicted[j]=pr
        check(len(predicted)==len(taus),'Tahmin ufuklari eksik')
        for j,tau in enumerate(taus):
            true,prev=truths[j]
            for name,pred in [('SARIMA_47L',predicted[j]),('Naive_7',prev)]:
                for h in range(7):
                    d.append({'kurum_id':int(inst),'tau_utc':str(tau),
                        'hedef_gun_utc':str((tau+pd.Timedelta(days=h)).date()),
                        'gun_ufku':h+1,'olcek':scale,'model':name,
                        'gercek_gunluk_n_flows':float(true[h]),
                        'tahmin_gunluk_n_flows':float(pred[h]),
                        'MASE_gun_egitim_payda':dd})
                w.append({'kurum_id':int(inst),'tau_utc':str(tau),'olcek':scale,
                    'model':name,'gercek_haftalik_n_flows':float(true.sum()),
                    'tahmin_haftalik_n_flows':float(pred.sum()),'MASE_hafta_egitim_payda':dw})
        status='BASARILI'
    except Exception as exc:
        d=[];w=[]
        issues.append({'kurum_id':int(inst),'olcek':scale,'tau_utc':'',
                       'durum':str(raw.get('durum','HATALI')),
                       'hata':str(exc)[:1200]})
    t.append({'kurum_id':int(inst),'olcek':scale,'durum':status,
              'planli_tau':len(taus),'basarili_tau':len(w)//2,
              'egitim_gunu':631,'mevsimsellik_s':s,'maxiter':MAXITER,
              'converged':raw.get('converged'),
              'fit_saniye':raw.get('fit_seconds'),
              'worker_saniye':raw.get('worker_seconds'),
              'wall_saniye':raw.get('wall_saniye',time.perf_counter()-wall0),
              'peak_rss_mb':raw.get('peak_rss_mb'),
              'n_valid_train':raw.get('n_valid_train'),
              'n_valid_differences':raw.get('n_valid_differences'),
              'common_complete_train_days':ncomplete,'train_based_cap':cap,
              'MASE_gun_egitim_payda':dd,'MASE_hafta_egitim_payda':dw,
              'hata':issues[0]['hata'] if issues else ''})
    return {'d':d,'w':w,'t':t,'i':issues},status

def aggregate(ids,mask,lib):
    daily=[];weekly=[];training=[];issues=[];statuses=[]
    for inst in ids:
        for scale in SCALES:
            state=task_state(inst,scale)
            statuses.append((inst,scale,state))
            if state not in ('OK','HATALI'):continue
            folder=taskpath(inst,scale)
            for arr,name in [(daily,NAME_D),(weekly,NAME_W),
                             (training,NAME_T),(issues,NAME_I)]:
                df=pd.read_csv(folder/name,sep='\t',encoding='utf-8-sig')
                if len(df):arr.append(df)
    merged={NAME_D:(daily,D_COLS),NAME_W:(weekly,W_COLS),
            NAME_T:(training,T_COLS),NAME_I:(issues,I_COLS)}
    outputs={}
    for name,(frames,cols) in merged.items():
        df=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=cols)
        df.to_csv(RUN_DIR/name,sep='\t',encoding='utf-8-sig',index=False,float_format='%.15g')
        outputs[name]=df
    d=outputs[NAME_D];w=outputs[NAME_W]
    done=sum(state=='OK' for _,_,state in statuses)
    failure=sum(state=='HATALI' for _,_,state in statuses)
    full=done==810 and failure==0
    if len(d):
        check(not d[['kurum_id','tau_utc','hedef_gun_utc','olcek','model']].duplicated().any(),
              'Gunluk anahtarda tekrar var')
    if len(w):
        check(not w[['kurum_id','tau_utc','olcek','model']].duplicated().any(),
              'Haftalik anahtarda tekrar var')
    if full:
        check(len(d)==62328 and len(w)==8904,'Tam kohort tahmin satiri uyumsuz')
        pairs=w[['kurum_id','tau_utc']].drop_duplicates()
        maskset=set((int(a),str(pd.Timestamp(b))) for a,b in zip(mask.kurum_id,mask.tau_utc))
        pairset=set((int(a),str(pd.Timestamp(b))) for a,b in zip(pairs.kurum_id,pairs.tau_utc))
        check(maskset==pairset,'Maskede 1484 tahmin-baslangici birebir karsilanmadi')
        check(len(pairs)==1484,'Tam maske haftasi tutarsiz')
    scores=[]
    for target,df,actual_col,pred_col,denom in [
        ('GUN',d,'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda'),
        ('HAFTA',w,'gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda')]:
        if len(df)==0:continue
        for (inst,scale,model),part in df.groupby(['kurum_id','olcek','model']):
            den=part[denom].dropna()
            m=lib['metrics'](part[actual_col].to_numpy(dtype=float),
                             part[pred_col].to_numpy(dtype=float),
                             float(den.iloc[0]) if len(den) else float('nan'))
            scores.append({'hedef':target,'kurum_id':int(inst),'olcek':scale,'model':model,
                           'n_ornek':len(part),'n_tau':part.tau_utc.nunique(),**m})
    scores_df=pd.DataFrame(scores)
    scores_df.to_csv(RUN_DIR/'47_04L_Kurum_Bazli_Metrikler.tsv',sep='\t',
                     encoding='utf-8-sig',index=False,float_format='%.15g')
    macro=pd.DataFrame()
    if len(scores_df):
        macro=scores_df.groupby(['hedef','olcek','model'],as_index=False).agg(
            n_kurum=('kurum_id','nunique'),makro_SMAPE=('SMAPE_yuzde','mean'),
            makro_MAE=('MAE','mean'),makro_RMSE=('RMSE','mean'),
            makro_WAPE=('WAPE_yuzde','mean'),makro_R2=('R2','mean'),
            makro_MASE=('MASE','mean'),medyan_MASE=('MASE','median'))
    macro.to_csv(RUN_DIR/'47_04L_Makro_Metrikler.tsv',sep='\t',encoding='utf-8-sig',index=False)
    summary={'deney':VERSION,'durum':'TAM_270' if full else 'KISMI',
      'islenen_gorev':done+failure,'basarili_gorev':done,'hatalı_gorev':failure,
      'beklenen_gorev':810,'kurum_hafta':len(w)//6,'beklenen_kurum_hafta':1484,
      'gunluk_kayit':len(d),'beklenen_gunluk':62328,'haftalik_kayit':len(w),
      'beklenen_haftalik':8904,'hedef_sonrasi_test_sayisal_okunmaz':True,
      'kayit':str(RUN_DIR),'yazilma_utc':datetime.now(timezone.utc).isoformat()}
    json_write_atomic(RUN_DIR/'47_04L_Ozet.json',summary)
    print('\n=== 47.4L 270 KURUM SARIMA DURUM ===')
    print('Durum:',summary['durum'],'| gorev OK:',done,'/810 | HATALI:',failure)
    print('Kurum-hafta:',summary['kurum_hafta'],'/ 1484 | gunluk satir:',len(d),'| haftalik:',len(w))
    if len(macro): print(macro.to_string(index=False,float_format=lambda x:f'{x:,.4f}'))
    print('KAYIT:',RUN_DIR)
    if not full:print('TAM DEGIL: eksik/hata olan modelleri inceleyin; dogrulama eksikligi gizlenmez.')
    return summary

def main():
    k,lib,ids,mask=load_dependencies()
    prepare_manifest(k,ids,mask)
    todo=[];skip=0;errors=[]
    for inst in ids:
        for scale in SCALES:
            st=task_state(inst,scale)
            if st=='OK':skip+=1
            elif st=='HATALI' and not RETRY_FAILED:errors.append((inst,scale))
            else:todo.append((inst,scale))
    chosen=todo[:MAX_NEW] if MAX_NEW else todo
    print('='*91)
    print('CESNET TS26 | 47.4L | 270 KURUM / 3 OLCEK | SARIMA CPU KESINTI DAYANIKLI')
    print('Sabit SARIMA(1,0,0)x(0,1,0,s), log1p, 631 gun train | 47.4K ile AYNI model')
    print('Beklenen 810 gorev; tamamlanan atlandi:',skip,'| secilen yeni:',len(chosen),
          '| bekleyen hatali (retry kapali):',len(errors))
    print('Maxiter:',MAXITER,'| timeout:',TIMEOUT,'| peakRSS limit:',MEM_MB)
    print('Cikti:',RUN_DIR)
    print('GPU GEREKMEZ. Hedef haftasi tahmin girdisine GIREMEZ; harici test okunmaz.')
    print('='*91,flush=True)
    if chosen:
        pending=sorted({int(i) for i,_ in chosen})
        data=k['load_selected'](lib,pending)
        tau_by_inst={int(inst):sorted(x.tau_utc.tolist()) for inst,x in mask.groupby('kurum_id')}
        for count,(inst,scale) in enumerate(chosen,1):
            tau=tau_by_inst.get(int(inst),[])
            rows,status=run_one(inst,scale,data[int(inst)],tau,k,lib)
            save_task(inst,scale,rows,status)
            log=rows['t'][0]
            print(f' {count:>3}/{len(chosen)} kurum={inst:>3} olcek={scale:>10} '
                  f'durum={status:<9} tau={log["basarili_tau"]}/{len(tau)} '
                  f'wall={float(log["wall_saniye"] or 0):.2f}s '
                  f'RSS={float(log["peak_rss_mb"] or 0):.1f}MB',flush=True)
    aggregate(ids,mask,lib)

if __name__=='__main__':
    if '--self-test' in sys.argv:
        k=runpy.run_path(str(SOURCE),run_name='__47L_TEST_SOURCE__')
        k['selftest']()
        print('47.4L SELFTEST: 47.4K motoru gecerli')
    else:main()
