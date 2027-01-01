# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | 47.4H | HGB 270 kurum x 3 olcek tam dogrulama.

Kesinti dayanikli, kurum basi atomik kayit ve resume. 47.4G HGB algoritmasi ve
47.4B Ridge veri okuma + metrik yardimcilari degistirilmez. CPU; GPU gereksiz.

Colab icin:
    os.environ['CESNET47H_MAX_NEW'] = '3'     # on kontrol, istege bagli
    # sonra CESNET47H_MAX_NEW='0'             # kalan tum kurumlar
    runpy.run_path(..., run_name='__main__')

Guvenlik: 47.4A ortak maske; TRAIN 2023-10-09..2025-06-30;
validation hedefleri yalniz skor icin; 2025-10-09 sonrasi n_flows sayisal okunmaz.
Kurumluk tam tahmin parcalari geri alinabilir. Her bir kurumun sonuc kayitlari
tek bir dizin halinde atomik olarak yayinlanir. Tum 270 tamamlanmadan 'TAM' yok.
"""
from __future__ import annotations
import os, json, tarfile, re, runpy, hashlib, shutil, time, platform, uuid
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
OUT_ROOT=Path(os.environ.get('CESNET47_REPORT_ROOT',str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
SOURCE=Path(os.environ.get('CESNET47H_HGB_SOURCE',str(ROOT/'06_Python_Kodları'/'47_04G_HGB_Yerel_Tek_Tau_Teknik_Pilot.py')))
RUNDIR=Path(os.environ.get('CESNET47H_RUN_DIR',str(OUT_ROOT/'47_04H_HGB_270_TAM_RESUME')))
MAX_NEW=int(os.environ.get('CESNET47H_MAX_NEW','0')) # 0 = tum eksik kurumlar
FORCE_RETRY=os.environ.get('CESNET47H_RETRY_FAILED','0')=='1'

DAILY='47_04H_Gunluk_Tahminler.tsv'
WEEKLY='47_04H_Haftalik_Tahminler.tsv'
TRAIN='47_04H_Egitim_Kayitlari.tsv'
ISSUES='47_04H_Sorunlar.tsv'

DCOLS=['kurum_id','tau_utc','hedef_gun_utc','gun_ufku','olcek','model',
       'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda']
WCOLS=['kurum_id','tau_utc','olcek','model','gercek_haftalik_n_flows',
       'tahmin_haftalik_n_flows','MASE_hafta_egitim_payda','tahmin_saniye']
TCOLS=['kurum_id','olcek','egitim_ornek','egitim_saniye','egitim_son_utc_haric',
       'max_iter','gercek_iter','learning_rate','max_leaf_nodes','l2_regularization',
       'early_stopping','lag_adimlari','y_log1p','sinir_sadece_egitimden',
       'ortak_tam_egitim_gun','MASE_gun_egitim_payda','MASE_hafta_egitim_payda']
ICOLS=['kurum_id','olcek','asama','aciklama']


def check(ok,msg):
    if not bool(ok): raise RuntimeError(msg)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_tsv(df,path):
    df.to_csv(path,sep='\t',index=False,encoding='utf-8-sig',float_format='%.15g')


def read_tsv(path,columns):
    df=pd.read_csv(path,sep='\t',encoding='utf-8-sig')
    check(set(columns).issubset(df.columns),f'{path}: eksik sutun')
    return df


def result_dir(i):
    return RUNDIR/'kurumlar'/f'kurum_{i:03d}'


def prepare_env():
    check(SOURCE.is_file(),f'HGB ana kaynak kodu bulunamadi: {SOURCE}')
    check(MAX_NEW>=0,'CESNET47H_MAX_NEW negatif olamaz')
    # Pilottan farkli modelleme yok; sadece N_INST/N_WEEKS degisiyor.
    os.environ['CESNET47G_N_INST']='270'
    os.environ['CESNET47G_N_WEEKS']='13'
    src=runpy.run_path(str(SOURCE),run_name='__47H_REUSABLE__')
    lib=src['get_helper']()
    cohort,ids,taus,mask=src['load_mask']()
    check(len(ids)==270 and len(mask)==1484 and len(taus)==8,'47.4A tam maskesi degisti')
    check(len(cohort)==270,'Kohort sayisi degisti')
    return src,lib,ids,mask


def manifest(src,ids,mask):
    ar=src['ARCHIVE']; check(ar.is_file(),f'Arsiv yok: {ar}')
    return dict(deney='47.4H HGB Tam 270',hgb_kod_sha256=sha(SOURCE),
       helper_sha256=sha(src['HELPER']),
       a_kohort_sha256=sha(src['A_DIR']/'47_04A_Ilk_Yil_Kurum_Kohortu.tsv'),
       a_maske_sha256=sha(src['A_DIR']/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv'),
       arsiv=str(ar),arsiv_boyut=ar.stat().st_size,
       hyperparametre=src['HGB_OPTIONS'],olcekler=list(src['SCALES']),
       lags={k:list(v) for k,v in src['LAGS'].items()},
       train_end=str(src['TRAIN_END']),valid_end=str(src['VALID_END']),
       kurum_ids=[int(x) for x in ids],mask_kurum_hafta=len(mask),
       python=platform.python_version())


def check_manifest(wanted):
    RUNDIR.mkdir(parents=True,exist_ok=True)
    p=RUNDIR/'PROTOKOL_SABIT.json'
    if p.exists():
        old=json.loads(p.read_text(encoding='utf-8'))
        check(old==wanted,'Onceden baslanan 47.4H protokol SHA/ayar degisti. '
              'Guvenlik icin durduruldu; eski sonuclari yeni parametrelerle karistirmayin.')
    else:
        p.write_text(json.dumps(wanted,ensure_ascii=False,indent=2),encoding='utf-8')
    (RUNDIR/'kurumlar').mkdir(exist_ok=True)
    (RUNDIR/'_gecici').mkdir(exist_ok=True)


def is_complete(i):
    folder=result_dir(i)
    state=folder/'DURUM.json'
    if not state.is_file():return False,False
    try:
        obj=json.loads(state.read_text(encoding='utf-8'))
        ok=obj['kurum_id']==int(i)
        for filename,n in [(DAILY,obj['gunluk_satir']),
                           (WEEKLY,obj['haftalik_satir']),
                           (TRAIN,obj['egitim_satir']),
                           (ISSUES,obj['sorun_satir'])]:
            check((folder/filename).is_file(),'Dosya eksik')
            df=pd.read_csv(folder/filename,sep='\t')
            ok=ok and len(df)==n
        if not ok:return False,False
        return True,(obj['durum']=='BASARILI')
    except Exception:return False,False


def load_pending_series(src,lib,pending):
    axes=lib['load_axes']()
    pattern=re.compile(r'^institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv$')
    series={int(i):{} for i in pending};seen=set()
    print('Arsiv okunuyor; eksik kurum sayisi:',len(pending),flush=True)
    with tarfile.open(src['ARCHIVE'],'r|gz') as tar:
        for member in tar:
            if not member.isfile():continue
            name=member.name.replace('\\','/').lstrip('./')
            match=pattern.fullmatch(name)
            if match is None:continue
            scale,who=match.groups();inst=int(who)
            if inst not in series:continue
            check((inst,scale) not in seen,'Tekrarlanan kurum/olcek')
            seen.add((inst,scale))
            with tar.extractfile(member) as f:
                y,_=lib['read_one'](f,axes[scale],scale)
            series[inst][scale]=y
    check(all(set(series[i])==set(src['SCALES']) for i in pending),'Kurum-olcek veri eksik')
    print('Arsiv hazir; validation disi test n_flows sayisal kullanilmadi.',flush=True)
    return series


def compute_inst(i,local,taus,src,lib):
    d=[];w=[];tr=[];fail=[]
    try:
        daily_train,ncomplete=lib['complete_shared_days'](local)
        dd,dw,_,_=lib['mase_denominators'](daily_train)
        models={};caps={};timings={}
        for scale in src['SCALES']:
            try:
                model,cap,meta=src['fit_hgb'](local[scale],scale,lib)
                models[scale]=model;caps[scale]=cap
                tr.append({'kurum_id':i,'olcek':scale,**meta,
                           'ortak_tam_egitim_gun':ncomplete,
                           'MASE_gun_egitim_payda':dd,
                           'MASE_hafta_egitim_payda':dw})
            except Exception as e:
                fail.append({'kurum_id':i,'olcek':scale,'asama':'TRAIN','aciklama':repr(e)})
        if len(models)==3 and len(taus):
            forecasts={}
            for scale in src['SCALES']:
                forecasts[scale],timings[scale]=src['forecast_many'](
                    models[scale],local[scale],scale,taus,caps[scale],lib)
            for k,tau in enumerate(taus):
                tau=pd.Timestamp(tau)
                day_index=int((tau-src['FIRST'])/pd.Timedelta(days=1))
                truth=local['1_day'][day_index:day_index+7]
                naive=local['1_day'][day_index-7:day_index]
                check(len(truth)==7 and np.isfinite(truth).all() and np.isfinite(naive).all(),
                      f'{i}/{tau}: hedef veya gecmis eksik')
                for scale in src['SCALES']:
                    per=src['SLOTS'][scale]
                    actual=local[scale][day_index*per:(day_index+7)*per].reshape(7,per)
                    check(np.isfinite(actual).all() and
                          np.allclose(actual.sum(axis=1),truth,atol=1e-6,rtol=0),
                          f'{i}/{scale}/{tau}: gercek toplam farkli')
                    for mdl,pred in [('HGB',forecasts[scale][k]),('Naive_7',naive)]:
                        for h in range(7):
                            d.append({'kurum_id':i,'tau_utc':str(tau),
                               'hedef_gun_utc':str((tau+pd.Timedelta(days=h)).date()),
                               'gun_ufku':h+1,'olcek':scale,'model':mdl,
                               'gercek_gunluk_n_flows':float(truth[h]),
                               'tahmin_gunluk_n_flows':float(pred[h]),
                               'MASE_gun_egitim_payda':dd})
                        w.append({'kurum_id':i,'tau_utc':str(tau),'olcek':scale,'model':mdl,
                            'gercek_haftalik_n_flows':float(truth.sum()),
                            'tahmin_haftalik_n_flows':float(pred.sum()),
                            'MASE_hafta_egitim_payda':dw,
                            'tahmin_saniye':timings[scale] if mdl=='HGB' else 0.0})
    except Exception as e:
        fail.append({'kurum_id':i,'olcek':'ORTAK','asama':'FORECAST_OR_AUDIT',
                     'aciklama':repr(e)})
        d=[];w=[] # tum olceklerde ortak eslesme yoksa parcali yayim yok
    status='BASARILI' if len(tr)==3 and not fail and len(w)==6*len(taus) else 'HATALI'
    return {DAILY:pd.DataFrame(d,columns=DCOLS),WEEKLY:pd.DataFrame(w,columns=WCOLS),
            TRAIN:pd.DataFrame(tr,columns=TCOLS),ISSUES:pd.DataFrame(fail,columns=ICOLS)},status


def publish_inst(i,result,status):
    folder=result_dir(i)
    tmp=RUNDIR/'_gecici'/f'{i:03d}_{uuid.uuid4().hex}'
    tmp.mkdir(parents=True,exist_ok=False)
    try:
        for name,df in result.items():write_tsv(df,tmp/name)
        state=dict(kurum_id=int(i),durum=status,
                   gunluk_satir=len(result[DAILY]),haftalik_satir=len(result[WEEKLY]),
                   egitim_satir=len(result[TRAIN]),sorun_satir=len(result[ISSUES]),
                   kayit_utc=datetime.now(timezone.utc).isoformat())
        (tmp/'DURUM.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
        if folder.exists():
            shutil.rmtree(folder)  # yalniz tam yeni paket hazir olduktan sonra
        os.replace(tmp,folder)
    finally:
        if tmp.exists():shutil.rmtree(tmp,ignore_errors=True)


def aggregate(ids,mask,src,lib):
    done=[];fails=[];allfiles={n:[] for n in (DAILY,WEEKLY,TRAIN,ISSUES)}
    for i in ids:
        exists,success=is_complete(i)
        if exists:
            done.append(int(i))
            if not success:fails.append(int(i))
            folder=result_dir(i)
            for name in allfiles:
                allfiles[name].append(pd.read_csv(folder/name,sep='\t',encoding='utf-8-sig'))
    out={}
    for name,parts in allfiles.items():
        out[name]=pd.concat(parts,ignore_index=True) if parts else pd.DataFrame()
        if parts:write_tsv(out[name],RUNDIR/name)
    daily=out[DAILY];week=out[WEEKLY]
    n_pairs=len(week)//6 if len(week) else 0
    full=len(done)==270 and not fails
    if full:
        check(len(daily)==62328 and len(week)==8904 and n_pairs==1484,
             '270 kurum TAM ama 1484 uygun maskeli hafta kapsami eksik')
        check(daily[['kurum_id','tau_utc','hedef_gun_utc','olcek','model']].duplicated().sum()==0,
              'Gunluk satirlar tekrarlaniyor')
        check(week[['kurum_id','tau_utc','olcek','model']].duplicated().sum()==0,
              'Haftalik satirlar tekrarlaniyor')
    if len(daily) and len(week):
        metrics=[]
        for target,df,truelab,predlab,denlab in [
              ('GUN',daily,'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda'),
              ('HAFTA',week,'gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda')]:
            for (inst,scale,model),g in df.groupby(['kurum_id','olcek','model']):
                den=g[denlab].dropna()
                value=float(den.iloc[0]) if len(den) else np.nan
                mt=lib['metrics'](g[truelab].to_numpy(),g[predlab].to_numpy(),value)
                metrics.append(dict(hedef=target,kurum_id=int(inst),olcek=scale,model=model,
                                    n_ornek=len(g),n_tahmin_baslangici=g.tau_utc.nunique(),**mt))
        score=pd.DataFrame(metrics)
        write_tsv(score,RUNDIR/'47_04H_Kurum_Bazli_6_Metrik.tsv')
        agg=score.groupby(['hedef','olcek','model'],as_index=False).agg(
            n_kurum=('kurum_id','nunique'),makro_SMAPE=('SMAPE_yuzde','mean'),
            makro_MAE=('MAE','mean'),makro_RMSE=('RMSE','mean'),
            makro_WAPE=('WAPE_yuzde','mean'),makro_R2=('R2','mean'),
            makro_MASE=('MASE','mean'),medyan_MASE=('MASE','median'))
        write_tsv(agg,RUNDIR/'47_04H_Makro_Metrikler.tsv')
        if full:check(len(score)==3060,'Beklenen kurum bazli skor sayisi 3060 degil')
    else:agg=pd.DataFrame()
    report=dict(durum='TAM_270' if full else 'KISMI',
                kaydedilmis_kurum=len(done),basarisiz_kurum=fails,
                kaydedilmemis_kurum=[int(i) for i in ids if i not in done],
                kurum_hafta=n_pairs,gunluk_satir=len(daily),haftalik_satir=len(week),
                tam_maskeli_kurum_hafta=len(mask),kapsam_uyarisi='8 uygun takvim haftasi',
                gercek_test_donemi_n_flows_sayisal_okunmadi=True,
                bilgi='Kurumlarin train modelleri tamamlanabilir; maskesi olmayan kurumlar da egitilir')
    (RUNDIR/'47_04H_Calisma_Durumu.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n=== 47.4H TOPLU DURUM ===')
    print('Durum:',report['durum'],'| tamamlanan kurum:',len(done),'| hatali:',len(fails))
    print('Kurum-hafta:',n_pairs,'/',len(mask),'| gunluk kayit:',len(daily))
    if len(agg):print(agg.to_string(index=False,float_format=lambda x:f'{x:,.4f}'))
    print('Sonuc:',RUNDIR)
    if fails:print('UYARI: Hatalar:',fails,'| tekrar icin CESNET47H_RETRY_FAILED=1')
    if not full:print('UYARI: TAM 270 deneyi henuz bitmedi; kodu yeniden calistirarak devam edin.')
    return report


def run():
    src,lib,ids,mask=prepare_env()
    wanted=manifest(src,ids,mask)
    check_manifest(wanted)
    groups={int(i):list(g.tau_utc) for i,g in mask.groupby('kurum_id')}
    pending=[];skipped=0
    for i in ids:
        completed,success=is_complete(i)
        if completed and (success or not FORCE_RETRY):skipped+=1
        else:pending.append(int(i))
    if MAX_NEW:pending=pending[:MAX_NEW]
    print('='*84)
    print('CESNET TS26 | 47.4H | 270 KURUM HGB YEREL TAM DENEY | CPU/RESUME')
    print('Kayitli kurum atlandi:',skipped,'| bu oturumda yeni:',len(pending))
    print('Kayit klasoru:',RUNDIR)
    print('HGB 47.4G ile ayni ayarlar:',src['HGB_OPTIONS'])
    print('Not: GPU gerekmez. 47.4B/47.4G kodlari yeniden egitilmez.')
    print('='*84)
    if pending:
        data=load_pending_series(src,lib,pending)
        for j,i in enumerate(pending,1):
            started=time.perf_counter()
            try:result,status=compute_inst(i,data.pop(i),groups.get(i,[]),src,lib)
            except Exception as e:
                result={DAILY:pd.DataFrame(columns=DCOLS),WEEKLY:pd.DataFrame(columns=WCOLS),
                        TRAIN:pd.DataFrame(columns=TCOLS),
                        ISSUES:pd.DataFrame([dict(kurum_id=i,olcek='ORTAK',asama='BEKLENMEYEN',
                                                  aciklama=repr(e))],columns=ICOLS)}
                status='HATALI'
            publish_inst(i,result,status)
            print(f' {j:>3}/{len(pending)} kurum={i} durum={status} '
                  f'train={len(result[TRAIN])}/3 hafta={len(result[WEEKLY])//6} '
                  f'hata={len(result[ISSUES])} sure={time.perf_counter()-started:.2f}s',flush=True)
    aggregate(ids,mask,src,lib)


def selftest():
    from sklearn.ensemble import HistGradientBoostingRegressor
    from tempfile import TemporaryDirectory
    global RUNDIR
    old=RUNDIR
    with TemporaryDirectory() as t:
        RUNDIR=Path(t)
        (RUNDIR/'kurumlar').mkdir();(RUNDIR/'_gecici').mkdir()
        for inst in (0,1):
            values={DAILY:pd.DataFrame(columns=DCOLS),WEEKLY:pd.DataFrame(columns=WCOLS),
                    TRAIN:pd.DataFrame([{'kurum_id':inst,'olcek':'1_day'}],columns=TCOLS),
                    ISSUES:pd.DataFrame(columns=ICOLS)}
            publish_inst(inst,values,'BASARILI')
            assert is_complete(inst)==(True,True)
        assert len(pd.read_csv(result_dir(0)/TRAIN,sep='\t'))==1
        x=np.arange(500,dtype=float).reshape(100,5)
        m=HistGradientBoostingRegressor(max_iter=10,early_stopping=False).fit(x,x[:,0])
        assert np.isfinite(m.predict(x)).all()
    RUNDIR=old
    print('47.4H selftest BASARILI: atomik kayit, resume kaydi, HGB egitim')

if __name__=='__main__':
    if os.environ.get('CESNET47H_SELF_TEST','0')=='1':selftest()
    else:run()
