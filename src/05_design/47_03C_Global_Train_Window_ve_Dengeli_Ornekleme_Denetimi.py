# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | Deney 47.3C | GLOBAL TRAIN WINDOW DENETIMI (CPU).

Amac: 47.3B train-only scaler'larini kullanarak uc olcekte global
LSTM/GRU icin bir-adimlik gecikmeli ogrenme pencerelerini saymak,
gercek pencere orneklerini denetlemek, kurum-dengeli sampling agirliklarini
KAYIP FONKSIYONU CALISTIRMADAN once sabitlemek.

VERI GUVENLIGI:
* Yalniz TRAIN < 2025-07-01 n_flows islenir.
* Eksik/tekrarlanan slotlara ASLA sifir degeri atanmaz.
* 47.3B'de fit edilmis her kuruma+olcege ozgu scaler yeniden fit edilmez.
* Gelecekteki y gercekleri, tahmin baslangicindaki X pencere girisi degildir.
* 47.4A dogrulama ortak maskesi yalnizca sabit protokol referansidir.
* Tarihsel test hedefleri kullanilmaz; test donemi zaten kor sayilmaz.
* T1/T2 karsilastirmasi yok. LSTM/GRU MODEL EGITIMI YOK. GPU GEREKMEZ.

Yontem: 7 gunluk surekli gecmis -> bir sonraki alt-aralik (one-step) hedefi.
Pencere uzunluklari: 1008 (10dk), 168 (1s), 7 (1gun).
Sonraki LSTM/GRU tahmini: recursive 7gun (1008/168/7 adim), HER ADIMDA
onceki tahminleri kullanip ileri gercekleri kullanmadan yapilacak.

Bagimlilik: ayni klasorde 47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py
                47.3B gercek veri cikti klasoru
                47.4A gercek veri cikti klasoru.

Ornek Colab: runpy.run_path(str(Path(.../06_Python_Kodları)/bu_dosya), run_name='__main__').
Kendi kendine test: CESNET47C_SELF_TEST=1.
Istege bagli environment: CESNET47C_B_DIR, CESNET47C_SOURCE,
 CESNET47C_A_DIR, CESNET47_ARCHIVE, CESNET47_REPORT_ROOT.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import runpy
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
CODE_DIR=ROOT/'06_Python_Kodları'
OUT_ROOT=Path(os.environ.get('CESNET47_REPORT_ROOT',str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
SOURCE=Path(os.environ.get('CESNET47C_SOURCE',str(CODE_DIR/'47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py')))
ARCHIVE=Path(os.environ.get('CESNET47_ARCHIVE',str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
B_OVERRIDE=os.environ.get('CESNET47C_B_DIR','').strip()
A_OVERRIDE=os.environ.get('CESNET47C_A_DIR','').strip()
SCALES=('10_minutes','1_hour','1_day')
PER={'10_minutes':144,'1_hour':24,'1_day':1}
LOOKBACK={s:PER[s]*7 for s in SCALES}
FREQ_NS={s:86_400_000_000_000//PER[s] for s in SCALES}
FIRST=pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END=pd.Timestamp('2025-07-01T00:00:00Z')
TRAIN_DAYS=631
RE_DATA=re.compile(r'^institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv$')
SAMPLE_PER_SERIES=2
SEED=4703


def check(ok,msg):
    if not ok:raise RuntimeError(str(msg))


def latest(prefix, required):
    dirs=sorted((p for p in OUT_ROOT.glob(prefix+'*') if p.is_dir()), reverse=True)
    good=[p for p in dirs if all((p/f).is_file() for f in required)]
    check(bool(good),f'Uygun onceki cikti klasoru bulunamadi: {prefix} / {OUT_ROOT}')
    return good[0]


def valid_runs(y):
    """[start,end) araliklari; sadece sonlu araliklar, NaN'lar sınır olur."""
    mask=np.isfinite(np.asarray(y,dtype=np.float64))
    edge=np.diff(np.r_[False,mask,False].astype(np.int8))
    starts=np.flatnonzero(edge==1)
    ends=np.flatnonzero(edge==-1)
    check(len(starts)==len(ends),'Bozuk sureklilik segmentleri')
    return starts,ends


def window_blocks(y,lookback):
    """En az lookback+1 surekli gozlem iceren run bazinda index sayaci.
    Hedef indeksi [start+lookback, end). Gelecek egitim disina tasmaz.
    Eksik degerler asla X/y icine girmez.
    """
    starts,ends=valid_runs(y)
    n=np.maximum((ends-starts)-int(lookback),0).astype(np.int64)
    keep=n>0
    starts,ends,n=starts[keep],ends[keep],n[keep]
    return starts,ends,n


def index_from_rank(starts,counts,lookback,rank):
    """Toplam valid pencereler uzerinden uniform rank -> hedef indeksi."""
    check(len(counts)>0 and int(np.sum(counts))>0,'Orneklenebilir pencere yok')
    accum=np.cumsum(counts,dtype=np.int64)
    check(0<=int(rank)<int(accum[-1]),f'Gecersiz window rank: {rank}')
    k=int(np.searchsorted(accum,rank,side='right'))
    prev=0 if k==0 else int(accum[k-1])
    target=int(starts[k])+int(lookback)+(int(rank)-prev)
    return target


def one_window(y,params,lookback,starts,counts,rank,source_module):
    target=index_from_rank(starts,counts,lookback,rank)
    raw_x=y[target-lookback:target]
    raw_y=y[target:target+1]
    check(len(raw_x)==lookback and np.isfinite(raw_x).all() and np.isfinite(raw_y).all(),
          'Eksik veri pencereye girdi')
    x=source_module['transform_global'](raw_x,params)
    yy=source_module['transform_global'](raw_y,params)
    check(np.isfinite(x).all() and np.isfinite(yy).all(),'Olceklemede NaN/Inf')
    inv_x=source_module['inverse_global'](x,params)
    inv_y=source_module['inverse_global'](yy,params)
    check(np.allclose(raw_x,inv_x,rtol=1e-10,atol=1e-4) and
          np.allclose(raw_y,inv_y,rtol=1e-10,atol=1e-4),
          'Scaler ters donusum testi basarisiz')
    return target,raw_y.item(),float(yy[0]),float(x.min()),float(x.max())


def self_test():
    y=np.array([1,2,3,4,5,np.nan,6,7,8,9,10,11,12,13],dtype=float)
    st,en,counts=window_blocks(y,3)
    assert counts.tolist()==[2,5] and st.tolist()==[0,6]
    all_targets=[index_from_rank(st,counts,3,k) for k in range(int(counts.sum()))]
    assert all_targets==[3,4,9,10,11,12,13]
    class T:
        @staticmethod
        def transform_global(a,p):return (np.log1p(a)-p['log_mean_train'])/p['log_std_train']
        @staticmethod
        def inverse_global(a,p):return np.maximum(np.expm1(a*p['log_std_train']+p['log_mean_train']),0)
    z=np.log1p(y[np.isfinite(y)])
    p={'log_mean_train':float(z.mean()),'log_std_train':float(z.std())}
    one_window(y,p,3,st,counts,6,{'transform_global':T.transform_global,
                                 'inverse_global':T.inverse_global})
    masses=np.array([2,5,10]); weights=1/(3*masses)
    assert np.allclose(weights*masses,1/3) and np.isclose(sum(weights*masses),1)
    print('SELF_TEST OK: runs, missing, pencere siniri, ters scaling, kurum agirliklari.')


def main():
    if os.environ.get('CESNET47C_SELF_TEST','0')=='1':
        self_test();return
    check(TRAIN_DAYS==int((TRAIN_END-FIRST)/pd.Timedelta(days=1)),'Train takvimi degisti')
    check(SOURCE.is_file(),f'47.3B kaynak kodu eksik: {SOURCE}')
    check(ARCHIVE.is_file(),f'CESNET arşivi eksik: {ARCHIVE}')
    bdir=(Path(B_OVERRIDE) if B_OVERRIDE else latest('47_03B_YEREL_GLOBAL_MIMARI_',
           ['47_03B_Kurum_Olcek_Egitim_Scaler.tsv','47_03B_Protokol.json',
            '47_03B_Kurum_Train_Trafik_Profilleri.tsv']))
    check(bdir.is_dir(),'47.3B dizini yok')
    module=runpy.run_path(str(SOURCE))
    scalers=pd.read_csv(bdir/'47_03B_Kurum_Olcek_Egitim_Scaler.tsv',sep='\t',encoding='utf-8-sig')
    profiles=pd.read_csv(bdir/'47_03B_Kurum_Train_Trafik_Profilleri.tsv',sep='\t',encoding='utf-8-sig')
    prot=json.loads((bdir/'47_03B_Protokol.json').read_text(encoding='utf-8'))
    check(prot.get('status')=='MODEL EGITIMI YOK' and int(prot.get('kohort',0))==270,
          '47.3B protokol veya 270 kurum uyusmuyor')
    check(prot.get('dogrulama_gercek_n_flows_sayisal_olarak_kullanildi') is False and
          prot.get('tarihsel_test_gercek_n_flows_sayisal_olarak_kullanildi') is False,
          '47.3B veri siniri tutarsiz')
    check(len(scalers)==810 and len(profiles)==270,'810 scaler/270 profil bulunamadi')
    check(scalers[['kurum_id','olcek']].drop_duplicates().shape[0]==810,'Scaler tekil degil')
    insts=sorted(int(x) for x in profiles.kurum_id.unique())
    check(len(insts)==270,'270 tekil kurum bekleniyor')
    check((set(scalers.olcek)==set(SCALES)),'Zaman olcegi seti farkli')
    a_dir=(Path(A_OVERRIDE) if A_OVERRIDE else Path(prot['47_04A_klasoru']))
    check(a_dir.is_dir(),'47.4A dizini yok')
    mask=pd.read_csv(a_dir/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv',sep='\t',encoding='utf-8-sig')
    check(len(mask)==1484 and set(mask.kurum_id.astype(int)).issubset(insts),
          'Ortak maske degisti')
    params={ (int(r.kurum_id),str(r.olcek)):r._asdict() for r in scalers.itertuples(index=False) }
    check(len(params)==810,'Parametre tablosu 810 kayit degil')
    check(len(mask.tau_utc.unique())<=13,'Fazla tau')
    print('='*80)
    print('CESNET TS26 | 47.3C | GLOBAL TRAIN WINDOW / DENGELI SAMPLING DENETIMI')
    print('MODELLER EGITILMEZ | CPU | T1/T2 YOK | VAL/TEST HEDEF n_flows KULLANILMAZ')
    print('47.3B:',bdir)
    print('47.4A:',a_dir)
    print('Kohort:',len(insts),'| scaler:',len(params),'| 47.4A ortak kurum-hafta:',len(mask))
    print('Train:',FIRST,'...',TRAIN_END,'(haric)')
    print('One-step LSTM/GRU egitim icin 7gunluk X pencereleri:',LOOKBACK)
    print('='*80)
    axes=module['read_axes']()  # 47.3B: ayni UTC zaman esleme mantigi
    check(set(axes)==set(SCALES),'Uc zaman ekseni eksik')
    rng=np.random.default_rng(SEED)
    counts=[];examples=[];seen=set()
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for entry in tar:
            if not entry.isfile():continue
            name=entry.name.replace('\\','/').lstrip('./')
            m=RE_DATA.fullmatch(name)
            if not m:continue
            scale, sid=m.groups(); inst=int(sid)
            if inst not in insts:continue
            key=(inst,scale)
            check(key not in seen,f'Tekrar dosya {key}')
            seen.add(key)
            with tar.extractfile(entry) as stream:
                values,meta=module['read_train_only'](stream,axes[scale],scale)
            check(len(values)==TRAIN_DAYS*PER[scale],f'Yanlis train boyutu: {key}')
            scaler=params[key]
            # Tum scaler'lar yalniz TRAIN'den ayni 47.3B fit kuraliyla doğrulanir.
            recomputed=module['fit_log_zscore'](values[np.isfinite(values)])
            for prop in ('log_mean_train','log_std_train','log_std_raw_train'):
                a=float(recomputed[prop]);b=float(scaler[prop])
                check(np.isclose(a,b,rtol=2e-10,atol=2e-10),
                      f'Train-only scaler uyusmazligi: {key} {prop}: {a}/{b}')
            look=LOOKBACK[scale]
            starts,ends,segcounts=window_blocks(values,look)
            nw=int(segcounts.sum())
            ct={ 'kurum_id':inst, 'olcek':scale,'lookback_adim':look,
                'lookback_gun':7,'hedef_adim':1,
                'egitim_slotu':len(values), 'gecerli_egitim_gozlemi':int(np.isfinite(values).sum()),
                'valid_kesintisiz_segment':len(starts), 'global_one_step_train_window':nw,
                'pencere_yok':bool(nw==0),
                'parametre_mu_train':float(scaler['log_mean_train']),
                'parametre_sigma_train':float(scaler['log_std_train']),
                'train_std_sifir_veya_sabit':str(scaler['sabit_veya_sifir_varyans']).lower() in ('true','1'),
                'model_tipi':'GLOBAL_LSTM_GRU_HAZIRLIK' }
            counts.append(ct)
            for k in range(min(SAMPLE_PER_SERIES,nw)):
                rank=int(rng.integers(nw))
                idx,yy,z,mn,mx=one_window(values,scaler,look,starts,segcounts,rank,module)
                check(idx-look>=0 and idx<len(values),'Ornek train disinda')
                nominal_target=FIRST+pd.to_timedelta(idx*FREQ_NS[scale],unit='ns')
                check(nominal_target<TRAIN_END,'Nominal hedef train disina cikti')
                examples.append({'kurum_id':inst,'olcek':scale,'ornek_rank':k+1,
                   'uniform_window_index':rank,'nominal_hedef_utc':nominal_target.isoformat(),
                   'target_slot':idx,'ham_target_n_flows':yy,'normalize_target_z':z,
                   'normalize_x_min':mn,'normalize_x_max':mx,
                   'x_valid':True,'y_valid':True,'train_siniri_dahilinde':True,
                   'inverse_scaler_ok':True})
            if len(seen)%150==0:print('  Incelenen kurum-olcek:',len(seen))
    check(len(seen)==810,f'810 yerine {len(seen)} kurum-olcek okundu')
    df=pd.DataFrame(counts).sort_values(['olcek','kurum_id']).reset_index(drop=True)
    sampler=[];summary=[]
    for scale in SCALES:
        sub=df[df.olcek.eq(scale)]
        eligible=sub[sub.global_one_step_train_window.gt(0)]
        ninst=len(eligible)
        total=int(eligible.global_one_step_train_window.sum())
        check(ninst>0 and total>0,f'Global {scale} icin egitilebilir kurum yok')
        for r in sub.itertuples(index=False):
            windows=int(r.global_one_step_train_window)
            weight=1.0/(ninst*windows) if windows>0 else 0.0
            sampler.append({'olcek':scale,'kurum_id':int(r.kurum_id),
                'train_window_n':windows,'global_egitilebilir_kurum':ninst,
                'uniform_window_tum_pencerede_beklenen_kurum_payi': windows/total if total>0 else 0,
                'balanced_sampler_pencere_agirligi':weight,
                'balanced_sampler_beklenen_kurum_payi':weight*windows,
                'sampler_kurali':'Once_kurumu_esit_olasilikla_sec_sonra_o_kurum_penceresini_uniform_sec'})
        sub2=pd.DataFrame([r for r in sampler if r['olcek']==scale])
        mass=float(sub2.balanced_sampler_beklenen_kurum_payi.sum())
        check(abs(mass-1)<1e-10,f'Sampler toplam olasilik 1 degil: {scale}/{mass}')
        if ninst==270:
            check(np.allclose(sub2[sub2.train_window_n.gt(0)].balanced_sampler_beklenen_kurum_payi,
                              1/270,rtol=1e-10,atol=1e-12),
                  f'{scale}: esit kurum agirligi saglanmadi')
        summary.append({'olcek':scale,'kurum_270':len(sub),'global_egitilebilir_kurum':ninst,
                        'toplam_bir_adim_train_pencere':total,
                        'pencere_yok_kurum':len(sub)-ninst,
                        'enaz_kurum_window':int(eligible.global_one_step_train_window.min()),
                        'medyan_kurum_window':float(eligible.global_one_step_train_window.median()),
                        'enfazla_kurum_window':int(eligible.global_one_step_train_window.max()),
                        'dengeli_kurum_paylari_toplam':mass,
                        'degisken_lookback_gun':7,'hedef_ileri_adim':1})
    out=OUT_ROOT/('47_03C_GLOBAL_TRAIN_WINDOW_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    def save(df,name):
        df.to_csv(out/name,sep='\t',index=False,encoding='utf-8-sig',float_format='%.14g')
        print(f'  Kaydedildi: {name} | satir:{len(df):,}')
    save(df,'47_03C_Kurum_Olcek_Train_Window.tsv')
    save(pd.DataFrame(sampler),'47_03C_Kurum_Dengeli_Sampler.tsv')
    save(pd.DataFrame(examples),'47_03C_Pencere_Ornek_ve_Inverse_Denetimi.tsv')
    save(pd.DataFrame(summary),'47_03C_Olcek_Ozet.tsv')
    report={'deney':'47.3C','dataset':'CESNET-TimeSeries26 / institutions',
      'denetim_tarihi_utc':datetime.now(timezone.utc).isoformat(),
      'mode':'PRETRAIN_ONLY_NO_MODEL','t1_t2_yok':True,
      'train_start_inclusive':str(FIRST),'train_end_exclusive':str(TRAIN_END),
      'dogrulama_gercekleri_kullanildi':False,'test_gercekleri_kullanildi':False,
      'kor_test_oldugu_iddia_edilmez':True,
      'source_47_03B_code':str(SOURCE),'source_47_03B_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
      'source_47_03B_output':str(bdir),'source_47_04A_output':str(a_dir),
      'kohort':270,'ortak_maske_ref':1484,
      'global_models':['LSTM','GRU'],'local_models':['Ridge','HGB','SARIMA'],
      'fiziksel_bakimdan_esit_input_history': '7 gun',
      'train_task':'1-step autoregressive / recursive at inference',
      'recursive_inference_train_edilmedi':True,
      'lookbacks':LOOKBACK,
      'scaler_fit':'fit_47_03B_train_only_log1p_zscore',
      'sampler':'p(i)=1/N, p(window|i)=1/n_i, weight=1/(N*n_i)',
      'sampler_uygulandi':False,
      'sadece_sayim_ve_ornekleme_kurali':True,
      'temel_sinirlar':[
        'Bir-adim egitimi, yedi-gun recursive basarisi garanti etmez.',
        'Yedi-gun input gecmisi ilk adaydir; mevsimsellik duyarliligi sonra degerlendirilir.',
        'Olceklendirme ve dengeli sampling yüksek varyansli kurumlarin loss etkisini tamamen esit kılmaz.',
        'Training pencereleri birbirleriyle örtüşür; bagimsiz gozlem sayisi olarak yorumlanmaz.',
        '47.4A ortak değerlendirme maskesi aynı kalır; gelecekteki gercek hedefler tahmine girdi olmaz.',
        '47.3C model eğitmedi ve doğrulama/test n_flows analiz etmedi.'
      ],
      'olcek_ozeti':summary,
      'runtime':{'python':platform.python_version(),'numpy':np.__version__,
                 'pandas':pd.__version__},
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    }
    (out/'47_03C_Protokol_ve_Kontrol.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n=== GERCEK VERI TRAIN-WINDOW DENETIMI ===')
    print(pd.DataFrame(summary).to_string(index=False))
    print('Kaydedilen ornek X/y pencere test sayisi:',len(examples))
    print('Cikti:',out)
    print('BITTI: Global PyTorch LSTM/GRU egitimi baslatilmadi. GPU gerekmedi.')

if __name__=='__main__':main()
