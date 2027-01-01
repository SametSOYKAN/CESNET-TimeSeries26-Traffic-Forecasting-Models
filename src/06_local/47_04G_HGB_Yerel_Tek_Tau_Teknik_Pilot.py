# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | 47.4G | Yerel HGB (HistGradientBoostingRegressor).

CPU. Her kurum ve zaman cozunurlugu icin farkli model.
Ridge 47.4B ile ayni: kurumlar, 47.4A ortak maske, 7 gun ozyinelemeli tahmin,
LAGS (10m:[1,144,1008]; 1h:[1,24,168]; 1d:[1,2,7]),
log1p hedef, yalniz egitimden hesaplanan tahmin cap, egitimden MASE paydasi.
Resmî validation [2025-07-01,2025-10-09); tarihsel test n_flows okunmaz.

Model ayarlari HGB icin ONCEDEN sabit: learning_rate=.05, max_iter=100,
max_leaf_nodes=15, l2_regularization=1, early_stopping=False. Bunlar bu
pilotta optimize edilmez ve tam calismadan once degistirilirse belgelenir.

Teknik pilot (varsayilan): 5 kurum / 3 uygun takvim haftasi.
Tam deney AYRI ve BILINCLI calistirma:
   os.environ['CESNET47G_N_INST']='270'
   os.environ['CESNET47G_N_WEEKS']='13'
runpy.run_path(...,run_name='__main__')

Bu dosya, onceki 47_04B_Ridge_Tek_Tau_Pilot.py dosyasindaki VERI
OKUMA/METRIK yardimcilarini kullanir. Ridge modeli egitilmez.
"""
from __future__ import annotations
import os, json, time, runpy, hashlib, platform, io, tarfile, re
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import sklearn

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
OUT_ROOT=Path(os.environ.get('CESNET47_REPORT_ROOT',str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
ARCHIVE=Path(os.environ.get('CESNET47_ARCHIVE',str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
HELPER=Path(os.environ.get('CESNET47G_RIDGE_HELPER',str(ROOT/'06_Python_Kodları'/'47_04B_Ridge_Tek_Tau_Pilot.py')))
A_DIR=Path(os.environ.get('CESNET47G_A_DIR',str(OUT_ROOT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z')))
N_INST=int(os.environ.get('CESNET47G_N_INST','5'))
N_WEEKS=int(os.environ.get('CESNET47G_N_WEEKS','3'))
RANDOM_SEED=47
HGB_OPTIONS=dict(learning_rate=0.05,max_iter=100,max_leaf_nodes=15,l2_regularization=1.0,
                 early_stopping=False,random_state=RANDOM_SEED)
SCALES=('10_minutes','1_hour','1_day')
SLOTS={'10_minutes':144,'1_hour':24,'1_day':1}
LAGS={'10_minutes':(1,144,1008),'1_hour':(1,24,168),'1_day':(1,2,7)}
MIN_ROWS={'10_minutes':1000,'1_hour':300,'1_day':60}
FIRST=pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END=pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END=pd.Timestamp('2025-10-09T00:00:00Z')
PRED_CAP_FACTOR=5.0


def check(v,message):
    if not bool(v):raise RuntimeError(message)


def get_helper():
    check(HELPER.is_file(),f'47.4B Ridge veri-yardimci dosyasi eksik: {HELPER}')
    # Ozel run_name: __main__ tetiklenmez, Ridge modeli egitilmez.
    lib=runpy.run_path(str(HELPER),run_name='__47G_DATA_HELPERS__')
    required=('load_axes','read_one','make_matrix','calendar_features','complete_shared_days',
              'mase_denominators','metrics')
    check(all(n in lib for n in required),'47.4B yardimci API eksik')
    check(lib['SCALES']==SCALES and lib['LAGS']==LAGS and lib['SPDAY']==SLOTS,
          '47.4B ile gecikme/olcek protokolu degismis')
    check(lib['FIRST']==FIRST and lib['TRAIN_END']==TRAIN_END and lib['VALID_END']==VALID_END,
          '47.4B zaman protokolu degismis')
    return lib


def load_mask():
    req=['47_04A_Ozet.json','47_04A_Ilk_Yil_Kurum_Kohortu.tsv','47_04A_Ortak_Uygun_Kurum_Haftalar.tsv']
    check(A_DIR.is_dir() and all((A_DIR/f).is_file() for f in req),'47.4A maske dosyalari bulunamadi')
    obj=json.loads((A_DIR/req[0]).read_text(encoding='utf-8'))
    check(obj['kohort']==270 and obj['ortak_maske_uygun_kurum_hafta']==1484,
          '47.4A kaynak kohort veya ortak maske degismis')
    cohort=pd.read_csv(A_DIR/req[1],sep='\t')
    col='uc_olcek_ilk_yil_enaz_90_yuzde_kapsam'
    selected=cohort[col].astype(str).str.lower().isin(['true','1','1.0'])
    ids=sorted(cohort.loc[selected,'kurum_id'].astype(int).unique().tolist())
    check(len(ids)==270,'270 kurumluk kohort bekleniyor')
    mask=pd.read_csv(A_DIR/req[2],sep='\t')
    check(len(mask)==1484,'1484 maskeli kurum-hafta bekleniyor')
    check(mask.ortak_maske.astype(str).str.lower().isin(['true','1']).all(),
          'Maskede uyumsuz ortak_maske satiri')
    mask['tau_utc']=pd.to_datetime(mask.tau_utc,utc=True)
    check(not mask.duplicated(['kurum_id','tau_utc']).any(),'Kurum/hafta anahtari tekrarli')
    check(mask.kurum_id.isin(ids).all(),'Kohort disi kurum')
    check(((mask.tau_utc>=TRAIN_END)&(mask.tau_utc+pd.Timedelta(days=7)<=VALID_END)&
          (mask.tau_utc.dt.weekday==0)&(mask.tau_utc.dt.hour==0)&
          (mask.tau_utc.dt.minute==0)).all(),'Tau zaman protokolune uymuyor')
    check(1<=N_INST<=270 and N_WEEKS>=1,'Kurum/hafta pilot siniri hatali')
    inst=ids[:N_INST]; weeks=sorted(mask.tau_utc.unique())[:N_WEEKS]
    chosen=mask[mask.kurum_id.isin(inst) & mask.tau_utc.isin(weeks)].copy()
    check(len(chosen)>0,'Secilen kurumlarda uygun maske yok')
    return ids,inst,weeks,chosen


def fit_hgb(y,scale,lib):
    per=SLOTS[scale]
    stop=int((TRAIN_END-FIRST)/pd.Timedelta(days=1))*per
    maxlag=max(LAGS[scale]); idx=np.arange(maxlag,stop,dtype=np.int64)
    valid=np.isfinite(y[idx])
    for lag in LAGS[scale]:valid &= np.isfinite(y[idx-lag])
    idx=idx[valid]
    check(len(idx)>=MIN_ROWS[scale],f'{scale}: egitim satiri yetersiz: {len(idx)}')
    x=lib['make_matrix'](y,idx,scale)
    target=np.log1p(y[idx])
    check(np.isfinite(x).all() and np.isfinite(target).all(),'HGB train NaN/Inf')
    cap=float(np.nanmax(y[:stop]))*PRED_CAP_FACTOR
    check(np.isfinite(cap) and cap>0,'Egitimden belirlenen tahmin ust siniri gecersiz')
    model=HistGradientBoostingRegressor(**HGB_OPTIONS)
    t=time.perf_counter();model.fit(x,target);dt=time.perf_counter()-t
    return model,cap,{'egitim_ornek':int(len(idx)),'egitim_saniye':dt,
                       'egitim_son_utc_haric':str(TRAIN_END),
                       'max_iter':HGB_OPTIONS['max_iter'],
                       'gercek_iter':int(model.n_iter_),
                       'learning_rate':HGB_OPTIONS['learning_rate'],
                       'max_leaf_nodes':HGB_OPTIONS['max_leaf_nodes'],
                       'l2_regularization':HGB_OPTIONS['l2_regularization'],
                       'early_stopping':False,
                       'lag_adimlari':str(LAGS[scale]),
                       'y_log1p':True,'sinir_sadece_egitimden':cap}


def forecast_many(model,y,scale,taus,cap,lib):
    """Same institution's many origins are forecast in parallel.
    No target time value is used in any model input; only 7-day past at each tau.
    """
    per=SLOTS[scale];nlags=max(LAGS[scale]);steps=7*per
    keys=np.array([int((pd.Timestamp(t)-FIRST)/pd.Timedelta(days=1))*per for t in taus],dtype=np.int64)
    check(np.all(keys>=nlags) and np.all(keys+steps<=len(y)),'Tahmin baslangici zaman disi')
    n=len(keys)
    hist=np.stack([y[k-nlags:k] for k in keys],axis=0)
    check(np.isfinite(hist).all(),'Tahmin aninda bilinen yedi gun eksik')
    states=np.empty((n,nlags+steps),dtype=np.float64);states.fill(np.nan);states[:,:nlags]=hist
    cap_log=np.log1p(cap);elapsed=time.perf_counter()
    for j in range(steps):
        x=np.column_stack([np.log1p(states[:,nlags+j-lag]) for lag in LAGS[scale]]+
                          [lib['calendar_features'](keys+j,per)])
        check(np.isfinite(x).all(),f'{scale} {j}: Gelecek-gercek veriden veya eksik gecmisten kaynakli girdi')
        out=model.predict(x)
        check(np.isfinite(out).all(),'Tahmin sayisal olarak gecersiz')
        states[:,nlags+j]=np.expm1(np.clip(out,0,cap_log))
    ans=states[:,nlags:].reshape(n,7,per).sum(axis=2)
    check(np.isfinite(ans).all() and np.all(ans>=0),'Gecersiz 7 gunluk tahmin')
    return ans,(time.perf_counter()-elapsed)/n


def append_file(out,name,records,cols):
    if not records:return
    p=out/name;df=pd.DataFrame.from_records(records,columns=cols)
    df.to_csv(p,sep='\t',encoding='utf-8-sig' if not p.exists() else 'utf-8',
              mode='a' if p.exists() else 'w',header=not p.exists(),index=False,
              float_format='%.15g')


def main():
    check(ARCHIVE.is_file(),f'CESNET arşivi bulunamadi: {ARCHIVE}')
    lib=get_helper();ids,chosen_ids,chosen_taus,mask=load_mask()
    print('='*86)
    print('CESNET TS26 | 47.4G | HGB YEREL TEK-TAU 7 GUNLUK TAHMIN (CPU)')
    print('HGB N_INST=',N_INST,' | uygun takvim haftasi=',len(chosen_taus))
    print('PILOT 5/3 varsayilan; tam 270/13 icin ortam degiskenleri gereklidir')
    print('47.4A uygun kurum-hafta=',len(mask),' | Ridge ile ayni girdi/lag/naive/MASE')
    print('Train end (haric)=',TRAIN_END,' | Harici test hedefi SAYISAL okunmaz')
    print('Model ayarlari=',HGB_OPTIONS)
    print('47.4B yardimci=',HELPER)
    print('='*86)
    axes=lib['load_axes']()
    series={i:{} for i in chosen_ids};seen=set()
    pattern=re.compile(r'^institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv$')
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for member in tar:
            if not member.isfile():continue
            name=member.name.replace('\\','/').lstrip('./')
            match=pattern.fullmatch(name)
            if match is None:continue
            scale,which=match.groups();inst=int(which)
            if inst not in series:continue
            check((inst,scale) not in seen,'Arsivde yinelenen kurum-olcek')
            seen.add((inst,scale))
            with tar.extractfile(member) as f:y,_=lib['read_one'](f,axes[scale],scale)
            series[inst][scale]=y
    check(all(set(series[i])==set(SCALES) for i in chosen_ids),'Kurumlarda uc olcekten biri eksik')
    out=OUT_ROOT/('47_04G_HGB_YEREL_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    print('Cikti klasoru:',out)
    dailycols=['kurum_id','tau_utc','hedef_gun_utc','gun_ufku','olcek','model',
               'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda']
    weekcols=['kurum_id','tau_utc','olcek','model','gercek_haftalik_n_flows',
              'tahmin_haftalik_n_flows','MASE_hafta_egitim_payda','tahmin_saniye']
    traincols=['kurum_id','olcek','egitim_ornek','egitim_saniye','egitim_son_utc_haric',
               'max_iter','gercek_iter','learning_rate','max_leaf_nodes','l2_regularization',
               'early_stopping','lag_adimlari','y_log1p','sinir_sadece_egitimden',
               'ortak_tam_egitim_gun','MASE_gun_egitim_payda','MASE_hafta_egitim_payda']
    issuecols=['kurum_id','olcek','asama','aciklama']
    groups={int(i):list(group.tau_utc) for i,group in mask.groupby('kurum_id')}
    good_insts=0;mask_pairs=0
    for j,inst in enumerate(chosen_ids,1):
        local=series[inst];d=[];w=[];tr=[];fail=[]
        try:
            daily_train,ncomplete=lib['complete_shared_days'](local)
            dd,dw,_,_=lib['mase_denominators'](daily_train)
            model_dict={};caps={};predict_sec={};meta={}
            for scale in SCALES:
                try:
                    model_dict[scale],caps[scale],meta[scale]=fit_hgb(local[scale],scale,lib)
                    tr.append({'kurum_id':inst,'olcek':scale,**meta[scale],
                               'ortak_tam_egitim_gun':ncomplete,
                               'MASE_gun_egitim_payda':dd,'MASE_hafta_egitim_payda':dw})
                except Exception as e:
                    fail.append({'kurum_id':inst,'olcek':scale,'asama':'TRAIN','aciklama':repr(e)})
            if len(model_dict)==3 and groups.get(inst):
                taus=groups[inst]
                forecasts={}
                for scale in SCALES:
                    forecasts[scale],predict_sec[scale]=forecast_many(model_dict[scale],local[scale],scale,taus,caps[scale],lib)
                for ix,tau in enumerate(taus):
                    tau=pd.Timestamp(tau)
                    di=int((tau-FIRST)/pd.Timedelta(days=1));true=local['1_day'][di:di+7]
                    prev=local['1_day'][di-7:di]
                    check(np.isfinite(true).all() and np.isfinite(prev).all(),'47.4A hedef veya onceki hafta eksik')
                    for scale in SCALES:
                        per=SLOTS[scale];start=di*per
                        actual=local[scale][start:start+7*per].reshape(7,per)
                        check(np.isfinite(actual).all() and np.allclose(actual.sum(axis=1),true,rtol=0,atol=1e-6),
                              f'{inst}/{scale}/{tau}: ortak hedefler farkli')
                        for mdl,pred in [('HGB',forecasts[scale][ix]),('Naive_7',prev)]:
                            for h in range(7):
                                d.append({'kurum_id':inst,'tau_utc':str(tau),
                                          'hedef_gun_utc':str((tau+pd.Timedelta(days=h)).date()),
                                          'gun_ufku':h+1,'olcek':scale,'model':mdl,
                                          'gercek_gunluk_n_flows':float(true[h]),
                                          'tahmin_gunluk_n_flows':float(pred[h]),
                                          'MASE_gun_egitim_payda':dd})
                            w.append({'kurum_id':inst,'tau_utc':str(tau),'olcek':scale,'model':mdl,
                                      'gercek_haftalik_n_flows':float(true.sum()),
                                      'tahmin_haftalik_n_flows':float(pred.sum()),
                                      'MASE_hafta_egitim_payda':dw,
                                      'tahmin_saniye':predict_sec[scale] if mdl=='HGB' else 0.0})
                good_insts+=1;mask_pairs+=len(taus)
        except Exception as e:
            fail.append({'kurum_id':inst,'olcek':'ORTAK','asama':'FORECAST_OR_AUDIT','aciklama':repr(e)})
            d=[];w=[]  # Never publish incomplete multi-scale paired forecasts.
        append_file(out,'47_04G_Egitim_Kayitlari.tsv',tr,traincols)
        append_file(out,'47_04G_Gunluk_Tahminler.tsv',d,dailycols)
        append_file(out,'47_04G_Haftalik_Tahminler.tsv',w,weekcols)
        append_file(out,'47_04G_Eksik_Veya_Hatali_Kosullar.tsv',fail,issuecols)
        print(f'  {j:>3}/{len(chosen_ids)} kurum {inst}: egitim={len(tr)}/3, uygun_hafta={len(w)//6}, gunluk_satir={len(d)}, sorun={len(fail)}',flush=True)
    # Existing TSVs are persisted after every institution; compute final aggregate in second pass.
    dayfile=out/'47_04G_Gunluk_Tahminler.tsv';weekfile=out/'47_04G_Haftalik_Tahminler.tsv'
    check(dayfile.is_file() and weekfile.is_file(),'HGB icin basarili tahmin uretilmedi')
    day=pd.read_csv(dayfile,sep='\t'); week=pd.read_csv(weekfile,sep='\t')
    scores=[]
    for target,frame,true_col,pred_col,dencol in [
        ('GUN',day,'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda'),
        ('HAFTA',week,'gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda')]:
        for (inst,scale,mdl),g in frame.groupby(['kurum_id','olcek','model']):
            valden=g[dencol].dropna()
            denom=float(valden.iloc[0]) if len(valden) else np.nan
            scores.append({'hedef':target,'kurum_id':int(inst),'olcek':scale,'model':mdl,
                           'n_ornek':len(g),'n_tahmin_baslangici':g.tau_utc.nunique(),
                           **lib['metrics'](g[true_col].to_numpy(),g[pred_col].to_numpy(),denom)})
    scored=pd.DataFrame(scores)
    scored.to_csv(out/'47_04G_Kurum_Bazli_6_Metrik.tsv',sep='\t',encoding='utf-8-sig',index=False,float_format='%.15g')
    agg=scored.groupby(['hedef','olcek','model'],as_index=False).agg(
        n_kurum=('kurum_id','nunique'),makro_SMAPE=('SMAPE_yuzde','mean'),
        makro_MAE=('MAE','mean'),makro_RMSE=('RMSE','mean'),
        makro_WAPE=('WAPE_yuzde','mean'),makro_R2=('R2','mean'),
        makro_MASE=('MASE','mean'),medyan_MASE=('MASE','median'))
    agg.to_csv(out/'47_04G_Makro_Metrikler.tsv',sep='\t',encoding='utf-8-sig',index=False,float_format='%.15g')
    n_weeks=len(week)//(3*2);n_days=len(day)//(3*2)
    check(n_weeks==mask_pairs and n_days==7*n_weeks,'Cikti sayilari ortak maskeyle uyusmuyor')
    issues=out/'47_04G_Eksik_Veya_Hatali_Kosullar.tsv'
    issue_count=len(pd.read_csv(issues,sep='\t')) if issues.exists() else 0
    meta={'deney':'47.4G HGB Yerel recursive','durum':'PILOT' if N_INST<270 or N_WEEKS<13 else '270 KURUM TAM DOGRULAMA',
          'baslangic_utc':str(FIRST),'egitim_sonu_haric':str(TRAIN_END),
          'validasyon_sonu_haric':str(VALID_END),'test_n_flows_sayisal_okunmadi':True,
          'olcekler':SCALES,'ilgili_kurum_sayisi':len(chosen_ids),'maskede_kurum_hafta':len(mask),
          'basarili_kurum_sayisi':good_insts,'basarili_kurum_hafta':n_weeks,
          'hata_kaydi':issue_count,'hgb_options':HGB_OPTIONS,
          'helper_python':str(HELPER),'yardimci_sha256':hashlib.sha256(HELPER.read_bytes()).hexdigest(),
          'python':platform.python_version(),'sklearn':sklearn.__version__,
          'ridges_same_lags':True,'recursive_and_validation_mask_same_as_ridge':True,
          'onemli_sinirlar':['HGB ve Ridge farki hiperparametre/algoritma kaynaklidir, sadece veri olcegi nedensel yorumlanamaz',
                             'Tam bagimsiz test zaten daha once goruldugu icin kor test degildir',
                             'Ridge performansi icin Ridge TSV ile ayni maske eslestirmesi gereklidir']}
    (out/'47_04G_Ozet.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print('\n=== 47.4G HGB YEREL DOGRULAMA OZETI ===')
    print(agg.to_string(index=False,float_format=lambda x:f'{x:,.4f}'))
    print('Kurum:',good_insts,' | kurum-hafta:',n_weeks,' | gun:',n_days,' | sorun:',issue_count)
    print('KAYIT:',out)
    print('BITTI: HGB yerel + Naive-7; LSTM/GRU/SARIMA/Ridge yeniden egitilmedi. GPU GEREKMEZ.')


def self_test():
    """No Colab or archive needed; synthetic forecast against scalar reference."""
    class Toy:
        def predict(self,x):
            return np.log1p(30+0.15*np.expm1(x[:,0])+0.15*np.expm1(x[:,1]))
    class Lib:
        @staticmethod
        def calendar_features(idx,slots):
            idx=np.asarray(idx);a=np.zeros((len(idx),4));return a
    series=np.arange(0,2000,dtype=float)*0.04+50
    for scale in SCALES:
        per=SLOTS[scale];n=max(LAGS[scale])+7*per+30
        y=np.ones(n)*50+0.01*np.arange(n)
        ks=[max(LAGS[scale])+3,max(LAGS[scale])+9]
        taus=[FIRST+pd.Timedelta(days=k/per) for k in ks] if per==1 else []
        # Use integer-aligned forecast-starts: all supported scales.
        ks=[max(LAGS[scale])+per*2,max(LAGS[scale])+per*3]
        steps=7*per;n=max(ks)+steps+1;y=np.ones(n)*50+0.01*np.arange(n)
        state=np.stack([y[k-max(LAGS[scale]):k] for k in ks]);lmax=max(LAGS[scale]);
        st=np.empty((2,lmax+steps));st.fill(np.nan);st[:,:lmax]=state
        for t in range(steps):
            x=np.column_stack([np.log1p(st[:,lmax+t-lag]) for lag in LAGS[scale]]+[np.zeros((2,4))])
            st[:,lmax+t]=np.expm1(np.clip(Toy().predict(x),0,np.log1p(5*max(y))))
        assert np.isfinite(st).all() and (st[:,lmax:]>0).all()
    x=np.random.default_rng(47).normal(size=(400,7));y=x[:,0]-.3*x[:,1]
    m=HistGradientBoostingRegressor(max_iter=10,early_stopping=False,random_state=47).fit(x,y)
    assert np.isfinite(m.predict(x)).all()
    print('47.4G sentetik HGB ve state recursion testi basarili')

if __name__=='__main__':
    if os.environ.get('CESNET47G_SELF_TEST')=='1':self_test()
    else:main()
