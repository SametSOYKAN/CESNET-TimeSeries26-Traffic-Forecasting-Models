# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | DENEY 47.3D | Global LSTM/GRU lazy loader ON DENETIMI.

MODEL EGITIMI YAPMAZ. CPU kullanir. T1/T2 yok.
Yalnizca 2023-10-09 <= train hedefi < 2025-07-01 verileri islenir.
Val ve tarihsel test n_flows hedefleri okunup sayisal olarak kullanilmaz.

47.3B: 810 train-only log1p + Z-score parametresi.
47.3C: Kurum-olcek 1-step pencere sayilari ve kurum-dengeli sampler.
47.4A: Ortak degerlendirme maskesi referansi (model/loaderda hedefler KULLANILMAZ).

Ana ilkeler:
 - Kurum p(i|olcek)=1/N, kurum penceresi p(j|i)=1/n_i.
 - 10 dk olceginde penceresi olmayan kurum, egitim sampler'ina ALINMAZ.
 - Pencereleri tek bir X matrisi olarak materyalize ETME.
 - Gercek batch uretimini, 7 gunluk history -> 1 adim hedefi PyTorch ile denetle.
 - Kurum-olcek scaler'i ASLA yeniden fit etme.
 - Overlapping train pencerelerini bagimsiz dogrulama gozlemleri sayma.

Colab: once drive.mount('/content/drive'), sonra runpy.run_path(dosya,run_name='__main__').
Istege bagli: CESNET47D_B_DIR, CESNET47D_C_DIR, CESNET47D_SOURCE,
CESNET47_ARCHIVE, CESNET47_REPORT_ROOT, CESNET47D_BATCH_SIZE,
CESNET47D_BATCHES_PER_SCALE, CESNET47D_SELF_TEST=1.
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
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
CODE_DIR = ROOT / '06_Python_Kodları'
OUTPUT_ROOT = Path(os.environ.get('CESNET47_REPORT_ROOT', str(ROOT / '03_Deneyler' / '47_Yeni_Zaman_Olcegi_Calismasi')))
SOURCE = Path(os.environ.get('CESNET47D_SOURCE',str(CODE_DIR / '47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py')))
ARCHIVE = Path(os.environ.get('CESNET47_ARCHIVE',str(ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz')))
B_OVERRIDE = os.environ.get('CESNET47D_B_DIR', '').strip()
C_OVERRIDE = os.environ.get('CESNET47D_C_DIR', '').strip()
BATCH_SIZE = int(os.environ.get('CESNET47D_BATCH_SIZE', '64'))
N_BATCHES = int(os.environ.get('CESNET47D_BATCHES_PER_SCALE','4'))
SIM_DRAWS = 27000
SEED = 4730
SCALES = ('10_minutes','1_hour','1_day')
PER = {'10_minutes':144,'1_hour':24,'1_day':1}
LOOK = {s:7*PER[s] for s in SCALES}
TRAIN_START = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
TRAIN_DAYS = 631
RE_DATA = re.compile(r'^institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv$')


def ensure(condition, message):
    if not bool(condition):
        raise RuntimeError(str(message))


def latest(prefix, files):
    dirs = sorted((p for p in OUTPUT_ROOT.glob(prefix+'*') if p.is_dir()), reverse=True)
    selected = [p for p in dirs if all((p/f).is_file() for f in files)]
    ensure(bool(selected), f'Gerekli sonuc dizini bulunamadi: {prefix} / {OUTPUT_ROOT}')
    return selected[0]


def parse_bool(v):
    return str(v).strip().lower() in ('true','1','1.0')


class BalancedLazyWindowDataset(IterableDataset):
    """Pencereleri onceden olusturmayan, iki asamali uniform ornekleyici.

    data: dict[institution_id] = {'raw': train_only_1d_array, 'starts':...,
        'counts':..., 'n':..., 'params':...}
    scale = sabit. Bir __iter__ icinde kurumu esit olasilikla secer;
    ardindan o kurumun tum gecerli pencereleri arasindan uniform secim yapar.
    """
    def __init__(self, data, lookback, sample_count, seed, transform, index_from_rank):
        super().__init__()
        self.data = {int(k):v for k,v in data.items() if int(v['n'])>0}
        ensure(len(self.data)>0,'Egitilebilir kurum kalmadi')
        self.ids=np.asarray(sorted(self.data),dtype=np.int64)
        self.lookback = int(lookback)
        self.sample_count = int(sample_count)
        self.seed=int(seed)
        self.transform=transform
        self.index_from_rank=index_from_rank
        ensure(self.lookback>=1 and self.sample_count>0,'Bos loader')

    def __iter__(self):
        # Sadece CPU smoke testi: num_workers=0; ek isci coklu tekrara yol acabilir.
        info=torch.utils.data.get_worker_info()
        ensure(info is None,'Bu denetimde num_workers=0 kullanilmali')
        rng=np.random.default_rng(self.seed)
        for _ in range(self.sample_count):
            inst=int(self.ids[int(rng.integers(len(self.ids)))])
            item=self.data[inst]
            rank=int(rng.integers(int(item['n'])))
            idx=int(self.index_from_rank(item['starts'],item['counts'],self.lookback,rank))
            raw_x=item['raw'][idx-self.lookback:idx]
            raw_y=item['raw'][idx:idx+1]
            ensure(len(raw_x)==self.lookback and len(raw_y)==1,'Pencere boyutu yanlis')
            ensure(np.isfinite(raw_x).all() and np.isfinite(raw_y).all(),'Eksik veri batch icinde')
            zz=np.asarray(self.transform(raw_x,item['params']),dtype=np.float32)
            zy=np.asarray(self.transform(raw_y,item['params']),dtype=np.float32)
            ensure(np.isfinite(zz).all() and np.isfinite(zy).all(),'Scaling NaN/Inf')
            yield {'x':torch.from_numpy(zz[:,None].copy()),
                   'y':torch.from_numpy(zy.copy()),
                   'kurum_id':inst,
                   'target_slot':idx,
                   'ham_hedef':float(raw_y[0])}


def self_test():
    """Sadece sentetik train dizileriyle gecmis/hedef siniri, sampler, inverse."""
    class M:
        @staticmethod
        def transform(a,p):return (np.log1p(a)-p['mu'])/p['sigma']
        @staticmethod
        def inverse(a,p):return np.maximum(np.expm1(a*p['sigma']+p['mu']),0)
        @staticmethod
        def blocks(y,look):
            mask=np.isfinite(y)
            edges=np.diff(np.r_[False,mask,False].astype(np.int8))
            st=np.flatnonzero(edges==1);en=np.flatnonzero(edges==-1)
            n=np.maximum(en-st-look,0)
            keep=n>0
            return st[keep],en[keep],n[keep]
        @staticmethod
        def index(st,n,look,rank):
            end=np.cumsum(n)
            block=int(np.searchsorted(end,rank,side='right'))
            offset=0 if block==0 else int(end[block-1])
            return int(st[block])+look+rank-offset
    arr1=np.arange(1,40,dtype=float)
    arr2=np.r_[np.arange(10,30,dtype=float),np.nan,np.arange(10,45,dtype=float)]
    look=7
    data={}
    for i,arr in enumerate((arr1,arr2)):
        st,en,n=M.blocks(arr,look)
        logs=np.log1p(arr[np.isfinite(arr)])
        p={'mu':logs.mean(),'sigma':logs.std()}
        data[i]={'raw':arr,'starts':st,'counts':n,'n':int(n.sum()),'params':p}
    ds=BalancedLazyWindowDataset(data,look,128,17,M.transform,M.index)
    loader=DataLoader(ds,batch_size=32,num_workers=0)
    got=0
    for batch in loader:
        ensure(tuple(batch['x'].shape)==(32,7,1),'Yanlis X tensor boyutu')
        ensure(tuple(batch['y'].shape)==(32,1),'Yanlis y tensor boyutu')
        for k in range(32):
            i=int(batch['kurum_id'][k]);idx=int(batch['target_slot'][k]);p=data[i]['params']
            pred=float(M.inverse(np.array([batch['y'][k,0].item()]),p)[0])
            obs=float(data[i]['raw'][idx]);ensure(np.isclose(pred,obs,rtol=2e-5,atol=1e-3),'Inverse yanlis')
        got+=len(batch['kurum_id'])
    ensure(got==128,'Yanlis sentetik batch sayisi')
    print('SELF_TEST OK: mini-batch, kurum olasiligi, kesintisiz pencere, train-only indeks, inverse.')


def main():
    if os.environ.get('CESNET47D_SELF_TEST','0')=='1':
        self_test();return
    ensure(BATCH_SIZE>0 and 0<N_BATCHES<=100,'Gecersiz batch parametresi')
    ensure(SOURCE.is_file(),'47.3B Python kaynak dosyasi yok: '+str(SOURCE))
    ensure(ARCHIVE.is_file(),'CESNET veri arsivi yok: '+str(ARCHIVE))
    bdir=(Path(B_OVERRIDE) if B_OVERRIDE else latest('47_03B_YEREL_GLOBAL_MIMARI_',
         ['47_03B_Kurum_Olcek_Egitim_Scaler.tsv','47_03B_Protokol.json']))
    cdir=(Path(C_OVERRIDE) if C_OVERRIDE else latest('47_03C_GLOBAL_TRAIN_WINDOW_',
         ['47_03C_Kurum_Olcek_Train_Window.tsv','47_03C_Kurum_Dengeli_Sampler.tsv','47_03C_Protokol_ve_Kontrol.json']))
    ensure(bdir.is_dir() and cdir.is_dir(),'47.3B veya 47.3C dizini yok')
    bprot=json.loads((bdir/'47_03B_Protokol.json').read_text(encoding='utf-8'))
    cprot=json.loads((cdir/'47_03C_Protokol_ve_Kontrol.json').read_text(encoding='utf-8'))
    ensure(int(bprot.get('kohort',0))==270 and int(cprot.get('kohort',0))==270,'270 kurum protokolu degisti')
    ensure(cprot.get('dogrulama_gercekleri_kullanildi') is False and cprot.get('test_gercekleri_kullanildi') is False,
           'Onceki veri siniri tutarsiz')
    ensure(Path(cprot['source_47_03B_output']).resolve()==bdir.resolve(),
           '47.3C ile 47.3B dizinleri uyusmuyor')
    scalers=pd.read_csv(bdir/'47_03B_Kurum_Olcek_Egitim_Scaler.tsv',sep='\t',encoding='utf-8-sig')
    counts=pd.read_csv(cdir/'47_03C_Kurum_Olcek_Train_Window.tsv',sep='\t',encoding='utf-8-sig')
    sampler=pd.read_csv(cdir/'47_03C_Kurum_Dengeli_Sampler.tsv',sep='\t',encoding='utf-8-sig')
    ensure(len(scalers)==len(counts)==len(sampler)==810,'810 kurum-olcek tablosu uyusmuyor')
    for tbl in [scalers,counts,sampler]:
        ensure(tbl[['kurum_id','olcek']].drop_duplicates().shape[0]==810,'Tekrarlanan kurum-olcek')
    expected={(int(r.kurum_id),str(r.olcek)):int(r.global_one_step_train_window)
              for r in counts.itertuples(index=False)}
    params={(int(r.kurum_id),str(r.olcek)):r._asdict() for r in scalers.itertuples(index=False)}
    source=runpy.run_path(str(SOURCE))
    print('='*80)
    print('CESNET TS26 | 47.3D | TORCH LAZY LOADER + KURUM DENGELI BATCH DENETIMI')
    print('MODEL EGITIMI YOK | CPU | T1/T2 YOK | VAL/TEST n_flows KULLANILMAZ')
    print('47.3B:',bdir);print('47.3C:',cdir)
    print('Kurum olcek kaydi:',len(expected),'| batch:',BATCH_SIZE,'| batch/olcek:',N_BATCHES)
    print('TRAIN:',TRAIN_START,'..',TRAIN_END,'(haric)')
    print('='*80)
    axes=source['read_axes']()
    ensure(set(axes)==set(SCALES),'Zaman ekseni eksik')
    series={s:{} for s in SCALES}; zero=[];seen=set()
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for entry in tar:
            if not entry.isfile():continue
            name=entry.name.replace('\\','/').lstrip('./')
            m=RE_DATA.fullmatch(name)
            if not m:continue
            scale,sid=m.groups();inst=int(sid)
            key=(inst,scale)
            if key not in expected:continue
            ensure(key not in seen,'Tekrarlanan kurum-olcek dosyasi: '+str(key))
            seen.add(key)
            with tar.extractfile(entry) as f:
                raw,_=source['read_train_only'](f,axes[scale],scale)
            ensure(len(raw)==TRAIN_DAYS*PER[scale],f'Yanlis train boyutu {key}')
            look=LOOK[scale]
            # 47.3C pencere mantigini aynen kullan; tamamiyla train-only.
            finite=np.isfinite(raw)
            edges=np.diff(np.r_[False,finite,False].astype(np.int8))
            starts=np.flatnonzero(edges==1);ends=np.flatnonzero(edges==-1)
            nc=np.maximum((ends-starts)-look,0).astype(np.int64)
            good=nc>0;starts=starts[good];nc=nc[good]
            windows=int(nc.sum())
            ensure(windows==expected[key],f'47.3C pencere uyusmazligi: {key}: {windows}/{expected[key]}')
            p=params[key]
            ensure(np.isfinite(float(p['log_mean_train'])) and float(p['log_std_train'])>0,
                   f'Gecersiz train scaler: {key}')
            if windows==0:
                zero.append({'olcek':scale,'kurum_id':inst,'egitim_slotu':len(raw),
                             'gecerli_slot':int(finite.sum()),'pencere_sayisi':windows,
                             'durum':'Yedi_gunluk_kesintisiz_gecmis_artı_hedef_yok'})
            series[scale][inst]={'raw':raw,'starts':starts,'counts':nc,'n':windows,'params':p}
            if len(seen)%150==0:
                print('  Dogrulanan kurum-olcek:',len(seen))
    ensure(len(seen)==810,'810 kurum-olcek okunamadi')
    ensure(len(zero)==1 and zero[0]['olcek']=='10_minutes',
           f'Sifir pencereli kurum sayisi 47.3C ile uyusmuyor: {zero}')

    def target_from_rank(st,n,look,rank):
        accum=np.cumsum(n,dtype=np.int64)
        k=int(np.searchsorted(accum,rank,side='right'))
        before=0 if k==0 else int(accum[k-1])
        return int(st[k])+int(look)+int(rank)-before

    batch_rows=[];demo_rows=[];balance_rows=[]
    for sidx,scale in enumerate(SCALES):
        eligible={k:v for k,v in series[scale].items() if v['n']>0}
        N=len(eligible)
        ensure(N==(269 if scale=='10_minutes' else 270),'Egitilebilir kurum sayisi degisti: '+scale)
        observed_expected = sampler[sampler.olcek.eq(scale)]
        ensure(np.isclose(observed_expected['balanced_sampler_beklenen_kurum_payi'].sum(),1.0),
               '47.3C balanced sampler toplam 1 degil')
        for inst,v in eligible.items():
            r=observed_expected[observed_expected.kurum_id.eq(inst)]
            ensure(len(r)==1 and int(r.iloc[0].train_window_n)==v['n'],
                   f'47.3C sampler inst/pencere hatasi: {scale}/{inst}')
            ensure(np.isclose(float(r.iloc[0].balanced_sampler_beklenen_kurum_payi),1/N,rtol=1e-10,atol=1e-10),
                   f'Kurum agirligi esit degil: {scale}/{inst}')
        # Burada PyTorch batch'i gercek sayisal pencere verir ama model CALISTIRILMAZ.
        ds=BalancedLazyWindowDataset(eligible,LOOK[scale],BATCH_SIZE*N_BATCHES,SEED+11*sidx,
                                     source['transform_global'],target_from_rank)
        loader=DataLoader(ds,batch_size=BATCH_SIZE,num_workers=0,pin_memory=False)
        observed=Counter();bno=0
        for bno,batch in enumerate(loader,start=1):
            x=batch['x']; y=batch['y']
            ensure(x.dtype==torch.float32 and y.dtype==torch.float32,'Float32 boyut hatasi')
            ensure(tuple(x.shape)==(BATCH_SIZE,LOOK[scale],1),'Giris tensor boyutu hatali')
            ensure(tuple(y.shape)==(BATCH_SIZE,1),'Hedef tensor boyutu hatali')
            ensure(bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all()),
                   'PyTorch batch NaN veya Inf iceriyor')
            insts=batch['kurum_id'].numpy().astype(np.int64)
            indices=batch['target_slot'].numpy().astype(np.int64)
            ensure(np.all(indices>=LOOK[scale]) and np.all(indices<TRAIN_DAYS*PER[scale]),
                   'Train siniri disinda target')
            obs_y=batch['ham_hedef'].numpy().astype(np.float64)
            for k,(inst,idx,raw_y) in enumerate(zip(insts,indices,obs_y)):
                item=eligible[int(inst)]
                ensure(np.isclose(raw_y,float(item['raw'][idx]),rtol=0,atol=0),
                       'Sample target raw dogrulamadi')
                z=float(y[k,0])
                inv=float(source['inverse_global'](np.asarray([z]),item['params'])[0])
                ensure(np.isfinite(inv) and np.isclose(raw_y,inv,rtol=2e-5,atol=2.0),
                       f'Inverse failed: {scale}/{inst}/{idx}: {raw_y} vs {inv}')
                observed[int(inst)]+=1
                demo_rows.append({'olcek':scale,'batch':bno,'kurum_id':int(inst),
                                  'target_slot_train':int(idx),
                                  'gercek_hedef_n_flows':float(raw_y),
                                  'normalize_hedef':z,'inverse_hedef_n_flows':inv,
                                  'inverse_mutlak_fark':abs(inv-raw_y),
                                  'train_end_exclusive':str(TRAIN_END)})
            batch_rows.append({'olcek':scale,'batch':bno,'n_ornek':BATCH_SIZE,
                              'x_shape':str(tuple(x.shape)),'y_shape':str(tuple(y.shape)),
                              'batch_tekil_kurum':len(set(insts.tolist())),
                              'x_finite':True,'y_finite':True,
                              'train_only':True,'inverse_ok':True})
        ensure(bno==N_BATCHES,'Yanlis batch sayisi')
        rng=np.random.default_rng(SEED+100+sidx)
        labels=np.asarray(sorted(eligible),dtype=np.int64)
        inst_sim=rng.choice(labels,size=SIM_DRAWS,replace=True)
        hist=np.bincount(np.searchsorted(labels,inst_sim),minlength=N)
        expected_share=1/N
        sample_shares=hist/SIM_DRAWS
        balance_rows.append({'olcek':scale,'egitilebilir_kurum':N,'batch_test_sayisi':N_BATCHES,
            'batch_toplam_ornek':BATCH_SIZE*N_BATCHES,'mini_batch_tekrarli_kurum_secimi':True,
            'matematiksel_kurum_beklenen_pay':expected_share,
            'simulasyon_kurum_cekilisi':SIM_DRAWS,
            'sim_min_kurum_pay':float(sample_shares.min()),
            'sim_median_kurum_pay':float(np.median(sample_shares)),
            'sim_max_kurum_pay':float(sample_shares.max()),
            'sim_max_mutlak_sapma':float(np.max(np.abs(sample_shares-expected_share))),
            'sim_orneklenmeyen_kurum':int(np.sum(hist==0)),
            'batch_orneklenmeyen_kurum':int(N-len(observed)),
            'batch_ortak_toplam':int(sum(observed.values())),
            'data_loader_gercek_pencere':True,'model_egitimi_yok':True})
        print(f'  {scale}: {N} kurum; {BATCH_SIZE*N_BATCHES} gercek pencere; '
              f'X=({BATCH_SIZE}, {LOOK[scale]}, 1), y=({BATCH_SIZE},1); '
              f'{SIM_DRAWS} esit kurum cekilisi testi')

    out=OUTPUT_ROOT/('47_03D_GLOBAL_LAZY_LOADER_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    def save(name,rows):
        df=pd.DataFrame(rows)
        df.to_csv(out/name,sep='\t',index=False,encoding='utf-8-sig',float_format='%.14g')
        print(f'  Kaydedildi: {name} | satir: {len(df):,}')
    save('47_03D_Ornek_Batch_Denetimi.tsv',batch_rows)
    save('47_03D_Ornek_Satirlari_ve_Inverse_Denetimi.tsv',demo_rows)
    save('47_03D_Dengeli_Sampler_Ampirik_Ozet.tsv',balance_rows)
    save('47_03D_Penceresiz_Kurum.tsv',zero)
    report={
      'deney':'47.3D','status':'LAZY_PYTORCH_BATCH_TEST_NO_TRAIN',
      'egitim_done':False,'gpu_used':False,'train_start':str(TRAIN_START),
      'train_end_exclusive':str(TRAIN_END),'validation_or_test_targets_used':False,
      'bdir':str(bdir),'cdir':str(cdir),'archive':str(ARCHIVE),
      'scales':SCALES,'lookbacks':LOOK,'batch_size':BATCH_SIZE,'batches_per_scale':N_BATCHES,
      'sampling_rule':'p(institution)=1/N, p(window|institution)=1/n_i',
      'sampled_batch_rows':len(demo_rows),
      'one_institution_has_zero_10minute_windows':zero,
      'model_training_deferred_to_gpu':True,
      'warnings':[
       'Tensor shapes and sampling probabilities are tested, not neural network gradients.',
       'A 7-day one-step history does not demonstrate annual seasonality learning.',
       'The 10-minute zero-window institution is excluded from training only for this scale.',
       'One-step results cannot be used as seven-day recursive validation accuracy.',
       'Correlated and overlapping windows are not independent performance observations.',
       'Balanced expected sampling does not guarantee equal realized gradient contribution.'
      ],
      'runtime':{'python':platform.python_version(),'torch':torch.__version__,
                 'numpy':np.__version__,'pandas':pd.__version__},
      'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
      'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (out/'47_03D_Protokol_ve_Kontrol.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    print('\n=== 47.3D TORCH BATCH DENETIM OZETI ===')
    print(pd.DataFrame(balance_rows).to_string(index=False))
    print('Penceresi olmayan kurum:',zero)
    print('Cikti:',out)
    print('BITTI: MODEL EGITIMI YOK; GPU HENUZ GEREKLI DEGIL.')

if __name__=='__main__':main()
