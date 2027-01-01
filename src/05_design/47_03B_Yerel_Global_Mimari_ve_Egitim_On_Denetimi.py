# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | DENEY 47.3B | YEREL/GLOBAL MIMARI ON DENETIMI.

BU BIR MODEL EGITIMI DEGILDIR. Ridge/HGB/SARIMA/LSTM/GRU EGITILMEZ.

- 47.4A'da olusan, sadece ilk egitim yilindan secilmis 270 kurumu kullanir.
- Kisisel kurum bazli global scaling: log1p(n_flows) ardindan TRAIN-ONLY z-score.
- Yerel: Ridge, HGB, SARIMA; her kurum ve olcek icin ayri model.
- Global: LSTM ve GRU; her olcekte bir model, 270 kuruma ortak parametreler.
- Dengeli kurum ornekleme icin fonksiyon/ilke sunar (henuz pencere uretmez).
- Kurum trafik profillerini YALNIZ TRAIN doneminin ortak tam UTC gunlerinden cikarir.
- Yillik/aylik trafik ve drift icin TANIMLAYICI train-only gostergeler olusturur.
- Dogrulama hedef degerleri, tarihsel test hedef degerleri SAYISAL OLARAK ISLENMEZ.
- T1/T2 YOK. Model secimi, hiperparametre aramasi ve test tahmini YOK.

Calistirma: /content/drive/MyDrive/Colab Notebooks/06_Python_Kodları/ altina koy.
    from google.colab import drive
    from pathlib import Path
    import runpy
    drive.mount('/content/drive')
    dosya = Path('/content/drive/MyDrive/Colab Notebooks/06_Python_Kodları/'
                 '47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py')
    if not dosya.is_file(): raise FileNotFoundError(dosya)
    _ = runpy.run_path(str(dosya),run_name='__main__')

Kontrol testleri: CESNET47D_SELF_TEST=1 ayarla, ham arşive ihtiyac yok.
Istege bagli CESNET47D_A_DIR, CESNET47_ARCHIVE, CESNET47_REPORT_ROOT env.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = Path(os.environ.get('CESNET47_ARCHIVE', str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
OUT_ROOT = Path(os.environ.get('CESNET47_REPORT_ROOT', str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
A_DIR_OVERRIDE = os.environ.get('CESNET47D_A_DIR', '').strip()
FIRST = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END = pd.Timestamp('2025-10-09T00:00:00Z')
FIRST_YEAR_END = pd.Timestamp('2024-10-09T00:00:00Z')
SCALES = ('10_minutes', '1_hour', '1_day')
SLOTS_PER_DAY = {'10_minutes':144, '1_hour':24, '1_day':1}
AXES = {s:f'institutions/times/times_{s}.csv' for s in SCALES}
RE_DATA = re.compile(r'^institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv$')
NS_DAY = 86_400_000_000_000
N_DAYS = int((TRAIN_END-FIRST)/pd.Timedelta(days=1))
N_FIRST_YEAR = int((FIRST_YEAR_END-FIRST)/pd.Timedelta(days=1))
EXPECTED_COHORT = 270
EXPECTED_ALL = 285
EPS_SIGMA = 1e-12


def require(condition:bool, message:str) -> None:
    if not condition:
        raise RuntimeError(message)


def csv_write(rows, name:str, folder:Path) -> None:
    df = rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(folder/name, sep='\t', index=False, encoding='utf-8-sig', float_format='%.12g')
    print(f'  Kaydedildi: {name} | satir: {len(df):,}')


def safe_finite(values):
    return np.asarray(values,dtype=np.float64)[np.isfinite(values)]


def fit_log_zscore(y_train:np.ndarray) -> dict:
    """Only TRAIN observations. Expected inverse: expm1(sigma*z + mu)."""
    arr = np.asarray(y_train,dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    require(len(arr) >= 2, 'Z-score icin iki veya daha fazla egitim gozlemi gerekli')
    require(np.all(arr >= 0), 'n_flows negatif olamaz')
    z = np.log1p(arr)
    mu = float(np.mean(z))
    raw_sigma = float(np.std(z,ddof=0))
    const = not np.isfinite(raw_sigma) or raw_sigma < EPS_SIGMA
    sigma = 1.0 if const else raw_sigma  # sabit seride sifira bolme yok
    return {'log_mean_train':mu, 'log_std_train':sigma,
            'log_std_raw_train':raw_sigma, 'sabit_veya_sifir_varyans':const,
            'egitim_gozlem':int(len(arr))}


def transform_global(y:np.ndarray,params:dict) -> np.ndarray:
    arr = np.asarray(y,dtype=np.float64)
    require(np.all((~np.isfinite(arr)) | (arr>=0)), 'Negatif sonlu trafik degeri')
    out = np.full(arr.shape,np.nan,dtype=float)
    good = np.isfinite(arr)
    out[good] = (np.log1p(arr[good])-params['log_mean_train'])/params['log_std_train']
    return out


def inverse_global(z:np.ndarray,params:dict) -> np.ndarray:
    zz = np.asarray(z,dtype=np.float64)
    val=np.expm1(zz*params['log_std_train']+params['log_mean_train'])
    # Bu fonksiyon ham tahmin uretiminden SONRA kullanilir; raporlama n_flows birimindedir.
    return np.maximum(val,0.0)


def balanced_window_weights(institution_ids:np.ndarray) -> np.ndarray:
    """Her kurumun pencere agirlik toplami esittir: her kurum 1/N.
    Bu agirliklar sonradan olusturulacak *egitim pencereleri* icindir;
    sadece kurum sayaclariyla degil, gercek pencere sayilariyla yeniden hesaplanmalidir.
    PyTorch WeightedRandomSampler(replacement=True) gibi ornekleyicide KULLANILABILIR.
    """
    ids = np.asarray(institution_ids)
    require(ids.ndim==1 and len(ids)>0,'Kurum pencereleri bos')
    unique,count=np.unique(ids,return_counts=True)
    require(np.all(count>0),'Bos kurum')
    frequencies = dict(zip(unique.tolist(),count.tolist()))
    return np.asarray([1.0/(len(unique)*frequencies[x]) for x in ids],dtype=np.float64)


def find_a_dir() -> Path:
    if A_DIR_OVERRIDE:
        folder=Path(A_DIR_OVERRIDE)
    else:
        dirs=sorted(p for p in OUT_ROOT.glob('47_04A_TEK_TAU_ORTAK_MASKE_*') if p.is_dir())
        require(bool(dirs),f'47.4A cikti klasoru bulunamadi: {OUT_ROOT}')
        folder=dirs[-1]
    require(folder.is_dir(),f'47.4A klasoru yok: {folder}')
    return folder


def load_existing_protocol(folder:Path):
    summary_path=folder/'47_04A_Ozet.json'
    cohort_path=folder/'47_04A_Ilk_Yil_Kurum_Kohortu.tsv'
    mask_path=folder/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv'
    for path in (summary_path,cohort_path,mask_path):
        require(path.is_file(),f'47.4A zorunlu dosya yok: {path}')
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    require(summary.get('kohort')==270 and summary.get('uc_olcekli_tum_kurum')==285,
            '47.4A ozet 270/285 kurumla tutarsiz')
    require(summary.get('ortak_maske_uygun_kurum_hafta')==1484,
            '47.4A ortak maske 1484 kayitla tutarsiz')
    require(summary.get('test_donemi_n_flows_analiz_edildi') is False,
            '47.4A test kuralini dogrulamiyor')
    cohort=pd.read_csv(cohort_path,sep='\t',encoding='utf-8-sig')
    require(len(cohort)==285,'47.4A tam kurum kaydi eksik')
    col='uc_olcek_ilk_yil_enaz_90_yuzde_kapsam'
    require({'kurum_id',col}.issubset(cohort.columns),'47.4A kurum kolonlari eksik')
    flag=cohort[col].astype(str).str.strip().str.lower().isin(('true','1','1.0'))
    ids=sorted(cohort.loc[flag,'kurum_id'].astype(int).unique().tolist())
    require(len(ids)==EXPECTED_COHORT,'Beklenen 270 kurum bulunamadi')
    mask=pd.read_csv(mask_path,sep='\t',encoding='utf-8-sig')
    require(len(mask)==1484,'Ortak maske satirlari beklenen sayida degil')
    require({'kurum_id','tau_utc'}.issubset(mask.columns),'Ortak maske kolonlari eksik')
    mask['tau_utc']=pd.to_datetime(mask.tau_utc,utc=True)
    require(set(mask.kurum_id.astype(int)).issubset(set(ids)),'Kohort disi maske kurumu')
    require(mask[['kurum_id','tau_utc']].drop_duplicates().shape[0]==len(mask),
            'Ortak maskede yinelenen kurum/tau')
    require(((mask.tau_utc>=TRAIN_END)&(mask.tau_utc+pd.Timedelta(days=7)<=VALID_END)).all(),
            'Dogrulama donemi disi ortak maske')
    return ids,mask


def read_axes() -> dict:
    axes={}
    with tarfile.open(ARCHIVE,'r|gz') as archive:
        for entry in archive:
            if not entry.isfile():continue
            name=entry.name.replace('\\','/').lstrip('./')
            if name not in AXES.values():continue
            scale=next(k for k,v in AXES.items() if v==name)
            require(scale not in axes,f'Yinelenen zaman ekseni: {scale}')
            with archive.extractfile(entry) as f:
                tab=pd.read_csv(io.BytesIO(f.read()),usecols=['id_time','time'])
            codes=pd.to_numeric(tab.id_time,errors='coerce').to_numpy(dtype=float)
            require(np.isfinite(codes).all() and
                    np.array_equal(codes.astype(np.int64),np.arange(len(codes))),
                    f'Zaman id_time kolonunda sorun: {scale}')
            axis=pd.DatetimeIndex(pd.to_datetime(tab.time,utc=True,errors='coerce'))
            require(axis.notna().all() and axis.is_monotonic_increasing and axis.is_unique,
                    f'UTC zaman ekseni bozuk: {scale}')
            axes[scale]=axis
            print(f'  UTC zaman ekseni {scale}: {len(axis):,}')
            if len(axes)==3:break
    require(len(axes)==3,'Eksik zaman ekseni')
    return axes


def read_train_only(stream, axis:pd.DatetimeIndex, scale:str) -> tuple[np.ndarray,dict]:
    """id_time ile 2025-07-01 oncesine kes; SONRA n_flows sayisal analiz yap.
    Zaman etiketleri degistirilmez, 10 dakika slotu sadece gruplama indeksidir.
    Bir UTC slotunda yinelenen gozlemler kalite suphelisi olarak NaN kalir.
    """
    raw=pd.read_csv(io.BytesIO(stream.read()),usecols=['id_time','n_flows'],dtype=str)
    ids=pd.to_numeric(raw.id_time,errors='coerce').to_numpy(dtype=float)
    valid_id=np.isfinite(ids)&(ids>=0)&(ids<len(axis))&(ids==np.floor(ids))
    sub_ids=ids[valid_id].astype(np.int64)
    absolute_slot=(axis.asi8[sub_ids]//(NS_DAY//SLOTS_PER_DAY[scale]))
    first_slot=FIRST.value//(NS_DAY//SLOTS_PER_DAY[scale])
    ix=absolute_slot-first_slot
    nslots=N_DAYS*SLOTS_PER_DAY[scale]
    is_train=(ix>=0)&(ix<nslots)
    selected_ix=ix[is_train].astype(np.int64)
    # TRAIN kesimi artik uygulanmistir; sadece egitimdeki n_flows degerlerini donustur.
    selected_val=raw.loc[valid_id,'n_flows'].to_numpy()[is_train]
    numeric=pd.to_numeric(pd.Series(selected_val),errors='coerce').to_numpy(dtype=np.float64)
    duplicated=pd.Index(selected_ix).duplicated(keep=False)
    valid=np.isfinite(numeric)&(numeric>=0)&(numeric==np.floor(numeric))&(
        numeric<=9e15)&(~duplicated)
    arr=np.full(nslots,np.nan,dtype=np.float64)
    arr[selected_ix[valid]]=numeric[valid]
    return arr,{'gecerli_egitim_gozlemi':int(valid.sum()),
                'yinelenen_slot_satiri':int(duplicated.sum()),
                'gecersiz_egitim_satiri':int((~valid).sum()),
                'egitim_toplam_slot':int(nslots)}


def complete_days(arr:np.ndarray,scale:str) -> np.ndarray:
    per=SLOTS_PER_DAY[scale]
    require(len(arr)==N_DAYS*per,'Gun slot uzunlugu uyusmuyor')
    mat=arr.reshape(N_DAYS,per)
    counts=np.isfinite(mat).sum(axis=1)
    totals=np.sum(np.where(np.isfinite(mat),mat,0.0),axis=1)
    totals[counts!=per]=np.nan  # Eksik trafik 0 sayilmaz.
    return totals


def training_profile(daily:np.ndarray, dates:pd.DatetimeIndex, institution:int) -> tuple[dict,list[dict]]:
    finite=np.isfinite(daily)
    yy=daily[finite]
    if len(yy)==0:
        return {'kurum_id':institution,'ortak_tam_egitim_gun':0},[]
    mean=float(yy.mean()); med=float(np.median(yy));std=float(yy.std(ddof=0))
    cv=float(std/mean) if mean>0 else None
    zero_ratio=float(np.mean(yy==0))
    x=np.log1p(daily)
    pairs=np.isfinite(x[7:])&np.isfinite(x[:-7])
    if int(pairs.sum())>=21 and np.std(x[7:][pairs])>0 and np.std(x[:-7][pairs])>0:
        weekcorr=float(np.corrcoef(x[7:][pairs],x[:-7][pairs])[0,1])
    else:weekcorr=None
    weekend=np.array(dates.weekday>=5)
    wkdy=daily[finite&(~weekend)]; wknd=daily[finite&weekend]
    weekend_ratio=float(wknd.mean()/wkdy.mean()) if len(wkdy)>0 and len(wknd)>0 and wkdy.mean()>0 else None
    # Uc bagimsiz profil isareti: eksik gozlem, gercek sifir, degiskenlik. Disjoint degiller.
    # Kesikler ARASTIRMA HIPOTEZI icin ONCEDEN tanimlanmis pilot esiklerdir; bilimsel dogal sabit degil.
    gaps=float(1.0-np.mean(finite))
    flags={
        'profil_eksik_gozlem_yuksek':bool(gaps>=0.05),
        'profil_gercek_sifir_sik':bool(zero_ratio>=0.05),
        'profil_dusuk_varyans':bool(cv is not None and cv<0.25),
        'profil_yuksek_varyans':bool(cv is not None and cv>=1.0)
    }
    month=pd.DataFrame({'utc_gun':dates,'deger':daily})
    month['ay']=month.utc_gun.dt.strftime('%Y-%m')
    mon=[]
    for m,g in month.groupby('ay',sort=True):
        good=g.deger.notna()
        mon.append({'kurum_id':institution,'ay_utc':m,
                    'takvim_gun':len(g),'ortak_tam_gun':int(good.sum()),
                    'kapsama_orani':float(good.mean()),
                    'ortak_tam_gun_ortalama_n_flows':float(g.loc[good,'deger'].mean()) if good.any() else None,
                    'ortak_tam_gun_medyan_n_flows':float(g.loc[good,'deger'].median()) if good.any() else None})
    # Son 90 vs ilk 90 gun: sadece train-only KABA kayma gostergesi, degisim noktasi KANITI DEGIL.
    pre=safe_finite(daily[:90]);last=safe_finite(daily[-90:])
    drift=float(np.median(last)/np.median(pre)-1) if len(pre)>=60 and len(last)>=60 and np.median(pre)>0 else None
    result={'kurum_id':institution,'ortak_tam_egitim_gun':int(finite.sum()),
            'egitim_tam_gun_kapsam_orani':float(finite.mean()),
            'egitim_eksik_ortak_gun_orani':gaps,
            'egitim_gercek_sifir_gun_orani':zero_ratio,
            'egitim_gunluk_ortalama_n_flows':mean,
            'egitim_gunluk_medyan_n_flows':med,
            'egitim_gunluk_std_n_flows':std,
            'egitim_gunluk_CV':cv,
            'egitim_log_gunluk_7gun_gecikme_korelasyonu':weekcorr,
            'haftasonu_haftaici_ortalama_orani':weekend_ratio,
            'ilk90_son90_medyan_nispi_degisim':drift,
            **flags}
    return result,mon


def self_test() -> None:
    a=np.array([0,1,9,100,1_000_000],dtype=float)
    b=np.array([0,200,400,800,5_000_000],dtype=float)
    pa=fit_log_zscore(a);pb=fit_log_zscore(b)
    za=transform_global(a,pa);zb=transform_global(b,pb)
    assert abs(za.mean())<1e-12 and abs(zb.mean())<1e-12
    assert abs(za.std()-1)<1e-12 and abs(zb.std()-1)<1e-12
    assert np.allclose(inverse_global(za,pa),a,rtol=1e-10)
    assert np.allclose(inverse_global(zb,pb),b,rtol=1e-10)
    # Validate value is NOT used to fit, and scaling does not clip it.
    extreme=transform_global(np.array([1e12]),pa)[0]
    assert np.isfinite(extreme) and extreme>np.max(za)
    weights=balanced_window_weights(np.array([0,0,0,0,1,1,2]))
    assert all(np.isclose(weights[np.array([0,0,0,0,1,1,2])==i].sum(),1/3) for i in (0,1,2))
    missing=np.ones(N_DAYS*144,dtype=float);missing[0]=np.nan
    assert np.isnan(complete_days(missing, '10_minutes')[0])
    print('SELF_TEST BASARILI: train-only scaler, ters donusum, missing, balanced sampling.')


def main() -> None:
    require(N_DAYS==631 and N_FIRST_YEAR==366,'Kronolojik protokol degisti')
    if os.environ.get('CESNET47D_SELF_TEST','0')=='1':
        self_test();return
    require(ARCHIVE.is_file(),f'Kurum arsivi bulunamadi: {ARCHIVE}')
    adir=find_a_dir(); institutions, mask=load_existing_protocol(adir)
    print('='*78)
    print('CESNET TS26 | 47.3B YEREL/GLOBAL MIMARI | TRAIN-ONLY ON DENETIM')
    print('MODEL EGITIMI YOK | T1/T2 YOK | GPU GEREKMEZ')
    print('Aday kurum:',len(institutions),'| 47.4A ortak kurum-hafta:',len(mask))
    print('Egitim:',FIRST,'...',TRAIN_END,'haric')
    print('Dogrulama n_flows OKUNMAZ; TEST n_flows OKUNMAZ')
    print('47.4A:',adir)
    axes=read_axes()
    dates=pd.date_range(FIRST,TRAIN_END,freq='D',inclusive='left')
    idset=set(institutions)
    scalers=[];readinfo=[]; daily_by_inst={i:{} for i in institutions};seen=set()
    with tarfile.open(ARCHIVE,'r|gz') as archive:
        for entry in archive:
            if not entry.isfile():continue
            nm=entry.name.replace('\\','/').lstrip('./')
            m=RE_DATA.fullmatch(nm)
            if not m:continue
            scale,rawid=m.groups(); iid=int(rawid)
            if iid not in idset:continue
            require((iid,scale) not in seen,f'Tekrar kurum: {iid}/{scale}')
            seen.add((iid,scale))
            with archive.extractfile(entry) as stream:
                arr,meta=read_train_only(stream,axes[scale],scale)
            good=arr[np.isfinite(arr)]
            params=fit_log_zscore(good)
            restored=inverse_global(transform_global(good,params),params)
            require(np.allclose(good,restored,atol=1e-4,rtol=1e-10),
                    f'Invers scaler dogrulamasi basarisiz: {iid}/{scale}')
            scalers.append({'kurum_id':iid,'olcek':scale,
                            'fit_baslangic_utc':str(FIRST),'fit_bitis_haric_utc':str(TRAIN_END),
                            **params})
            readinfo.append({'kurum_id':iid,'olcek':scale,
                             'egitim_kapsama_orani':float(np.mean(np.isfinite(arr))),**meta})
            daily_by_inst[iid][scale]=complete_days(arr,scale)
            if len(seen)%150==0:print('  Train-only kurum-olcek okundu:',len(seen))
    require(len(seen)==len(institutions)*len(SCALES),
            f'Beklenen {len(institutions)*len(SCALES)} kurum-olcek yerine {len(seen)} okundu')
    profiles=[];months=[]; mismatch=[]
    for iid in institutions:
        d=daily_by_inst[iid]
        require(len(d)==3,f'{iid}: eksik zaman olcegi')
        present=np.isfinite(d['10_minutes'])&np.isfinite(d['1_hour'])&np.isfinite(d['1_day'])
        agree=(np.isclose(d['10_minutes'],d['1_hour'],rtol=0,atol=1e-6)&
               np.isclose(d['1_hour'],d['1_day'],rtol=0,atol=1e-6))
        mismatch.append({'kurum_id':iid,'uc_olcekte_tam_egitim_gun':int(present.sum()),
                         'tam_ama_uyusmayan_gun':int((present&(~agree)).sum())})
        daily=d['1_day'].copy()
        daily[~(present&agree)]=np.nan
        prof,mon=training_profile(daily,dates,iid)
        profiles.append(prof);months.extend(mon)
    require(all(r['tam_ama_uyusmayan_gun']==0 for r in mismatch),
            'Egitim doneminde tam ama toplam uyusmayan gunler var; denetim gerekiyor')
    out=OUT_ROOT/('47_03B_YEREL_GLOBAL_MIMARI_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    local=[{'kurum_id':i,'olcek':s,'algoritma':algo,'ogrenme':'LOCAL',
            'egitim_son_haric_utc':str(TRAIN_END),
            'durum':'PLAN','model_parametreleri':'kuruma_ozel'}
           for i in institutions for s in SCALES for algo in ('Ridge','HGB','SARIMA')]
    globalplan=[{'olcek':s,'algoritma':algo,'ogrenme':'GLOBAL',
                 'kurum_sayisi':len(institutions),'model_sayisi':1,
                 'hedef_transform':'log1p_ve_kurum_bazli_Zscore',
                 'kurum_dengeli_pencere_ornekleme':True,
                 'durum':'PLAN','egitim_son_haric_utc':str(TRAIN_END)}
                for s in SCALES for algo in ('LSTM','GRU')]
    csv_write(scalers,'47_03B_Kurum_Olcek_Egitim_Scaler.tsv',out)
    csv_write(readinfo,'47_03B_Kurum_Olcek_Egitim_Veri_Kalitesi.tsv',out)
    csv_write(profiles,'47_03B_Kurum_Train_Trafik_Profilleri.tsv',out)
    csv_write(months,'47_03B_Aylik_Train_Mevsimsellik_Ozeti.tsv',out)
    csv_write(mismatch,'47_03B_Uc_Olcek_Train_Toplam_Denetimi.tsv',out)
    csv_write(local,'47_03B_Yerel_Egitim_Plani.tsv',out)
    csv_write(globalplan,'47_03B_Global_Egitim_Plani.tsv',out)
    audit={
        'veri':'CESNET-TimeSeries26 / institutions','asama':'47.3B mimari ve egitim-on-denetimi',
        'status':'MODEL EGITIMI YOK','t1_t2_var':False,
        'egitim_baslangic':str(FIRST),'egitim_son_haric':str(TRAIN_END),
        'dogrulama_son_haric':str(VALID_END),
        'dogrulama_gercek_n_flows_sayisal_olarak_kullanildi':False,
        'tarihsel_test_gercek_n_flows_sayisal_olarak_kullanildi':False,
        'tarihsel_test_onceden_incelendigi_icin_kor_degil':True,
        '47_04A_klasoru':str(adir), 'kohort':len(institutions),
        '47_04A_ortak_kurum_hafta':int(len(mask)),
        '47_04A_ortak_kurum_sayisi':int(mask.kurum_id.nunique()),
        'yerel_plan_satir':len(local),'global_plan_satir':len(globalplan),
        'global_her_zaman_olcegi_ayri_model':True,
        'global_skalalama':'z=(log1p(y)-mu_i_s_train)/sigma_i_s_train',
        'global_ters_donusum':'yhat=max(expm1(sigma_i_s_train*zhat+mu_i_s_train),0)',
        'sabit_seri_sigma':'std<1e-12 ise sigma=1; sabit isaretlenir',
        'kurum_dengeli_pencereler':'w_{i,j}=1/(N_kurum*n_train_window_i); '
                                   'gercek train pencereleri olusturulunca yeniden hesaplanir',
        'profil_train_only':True,
        'profil_kategorileri':'eksik gozlem >=5%; gercek sifir >=5%; CV<0.25; CV>=1',
        'profil_kesikleri':'ONERI; model basarisina bakilarak geriye donuk degistirilmez',
        'mevsimsellik':'aylik train-only betimleme; yillik tekrar icin ek deney gerekecek',
        'drift':'ilk/son 90 gun medyan farki sadece betimleyici vekil',
        'modelleme_notlari':[
          'Ridge/HGB/SARIMA local; LSTM/GRU global. HGB tasarim kapsamindadir.',
          'Scaler her kurum ve zaman cozunurlugu icin yalniz train uzerinde fit edilir.',
          'Eksik veya cakisik slotlar sifir trafik yerine NaN kalir.',
          'Global loss dengesi icin hem birim-dengeli transform hem pencere-dengeli sampling gerekir.',
          'Kurum-dengeli sampling model egitimi asamasinda gerceklestirilecek.',
          'Global window valde kurum basina train istatistikleri kullanilir; leakage engellenir.',
          'Model tahminleri ortak n_flows birimine ters donusturulur.',
          '47.4A ortak maske ve pazartesi 00:00 UTC tau korunur.',
          'Yillik karsilastirma icin sabit pencere tasarimi ve tarihsel test durumunun kaydi gereklidir.',
          'Kurum profilleri egitimden sabitlenir; dogrulama hatalari ile yeniden tanimlanmaz.'
        ],
        'python':platform.python_version(), 'numpy':np.__version__, 'pandas':pd.__version__,
        'sha256_script':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out/'47_03B_Protokol.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    p=pd.DataFrame(profiles)
    print('\n=== GERCEK VERI DENETIM OZETI ===')
    print('Yerel plan:',len(local),'| Global plan:',len(globalplan))
    print('Scaler kurum-olcek:',len(scalers),'| Profil kurum:',len(p))
    print('Uygun 47.4A kurum-hafta:',len(mask))
    for c in ('profil_eksik_gozlem_yuksek','profil_gercek_sifir_sik',
              'profil_dusuk_varyans','profil_yuksek_varyans'):
        print(c,':',int(p[c].sum()))
    print('Tam ama uyusmayan train gun sayisi:',sum(x['tam_ama_uyusmayan_gun'] for x in mismatch))
    print('Cikti:',out)
    print('BITTI: Model egitimi YOK. Sonraki asama yeni modeller icin train window loader denetimi.')


if __name__=='__main__':
    main()
