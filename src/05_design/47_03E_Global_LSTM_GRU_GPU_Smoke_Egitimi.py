# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | Deney 47.3E | Global LSTM/GRU GPU smoke test.

Bu kod NIHAI model egitimi veya model karsilastirmasi DEGILDIR.
3 cozumurluk x 2 mimari icin cok kisa GPU/grad/sampler uyum testi yapar.
Sadece 2023-10-09 <= TRAIN hedefi < 2025-07-01 n_flows okunur.
Dogrulama ve test n_flows okunmaz. Gelistirme seciminde kullanilmaz.
Her kurumun log1p+zscore'u 47.3B TRAIN katsayilarindandir.
Her smoke-epoch'ta her EGITILEBILIR kurumdan tam bir pencere alinir.
Cok kisa egitimden tahmin basarisi / genel model ustunlugu cikarilamaz.

Colab CUDA GPU zorunludur: Runtime > Change runtime type > T4 GPU.
Klasor: /content/drive/MyDrive/Colab Notebooks/06_Python_Kodlari/
Ortam: CESNET47E_B_DIR, CESNET47E_C_DIR, CESNET47E_BATCH,
CESNET47E_EPOCHS, CESNET47E_HIDDEN, CESNET47E_LR, CESNET47E_SELF_TEST=1.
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
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import IterableDataset, DataLoader

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
CODE_DIR=ROOT/'06_Python_Kodları'
OUT_ROOT=Path(os.environ.get('CESNET47_REPORT_ROOT',str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
ARCHIVE=Path(os.environ.get('CESNET47_ARCHIVE',str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
SOURCE=Path(os.environ.get('CESNET47E_SOURCE',str(CODE_DIR/'47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py')))
B_DIR_RAW=os.environ.get('CESNET47E_B_DIR','').strip()
C_DIR_RAW=os.environ.get('CESNET47E_C_DIR','').strip()
SCALES=('10_minutes','1_hour','1_day')
PER={'10_minutes':144,'1_hour':24,'1_day':1}
LOOK={s:7*PER[s] for s in SCALES}
NDAYS=631
TRAIN_END='2025-07-01T00:00:00+00:00'
BATCH=int(os.environ.get('CESNET47E_BATCH','64'))
EPOCHS=int(os.environ.get('CESNET47E_EPOCHS','2'))
HIDDEN=int(os.environ.get('CESNET47E_HIDDEN','32'))
LR=float(os.environ.get('CESNET47E_LR','0.001'))
SEED=47305
RE_DATA=re.compile(r'^institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv$')

def check(ok,msg):
    if not bool(ok): raise RuntimeError(msg)

def latest(prefix,required):
    paths=sorted((p for p in OUT_ROOT.glob(prefix+'*') if p.is_dir()),reverse=True)
    for p in paths:
        if all((p/q).is_file() for q in required): return p
    raise FileNotFoundError(f'{prefix} dizini bulunamadi: {OUT_ROOT}')

def index_from_rank(starts,counts,look,rank):
    c=np.cumsum(counts,dtype=np.int64)
    block=int(np.searchsorted(c,rank,side='right'))
    before=0 if block==0 else int(c[block-1])
    return int(starts[block])+int(look)+int(rank)-before

class EachInstitutionOnce(IterableDataset):
    """Bir smoke-epoch'ta her kurumu tam BIR kez; her kurumdan tek pencere.
    Nihai tam egitimde her kurumdan birden fazla pencere/epoch gerekecek.
    """
    def __init__(self,data,look,seed,transform):
        super().__init__()
        self.data={int(k):v for k,v in data.items() if v['n']>0}
        self.ids=np.asarray(sorted(self.data),dtype=np.int64)
        self.look=int(look)
        self.seed=int(seed)
        self.transform=transform

    def __iter__(self):
        check(torch.utils.data.get_worker_info() is None,
              'Yinelenen veri cekisini onlemek icin num_workers=0 kullanin')
        rng=np.random.default_rng(self.seed)
        ids=self.ids.copy()
        rng.shuffle(ids)
        for institution in ids:
            institution=int(institution)
            a=self.data[institution]
            rank=int(rng.integers(a['n']))
            idx=index_from_rank(a['starts'],a['counts'],self.look,rank)
            x=a['raw'][idx-self.look:idx]
            y=a['raw'][idx:idx+1]
            check(len(x)==self.look and len(y)==1,'Pencere boyutu yanlis')
            check(np.isfinite(x).all() and np.isfinite(y).all(),
                  'Eksik deger egitime karisti')
            sx=np.asarray(self.transform(x,a['params']),dtype=np.float32)
            sy=np.asarray(self.transform(y,a['params']),dtype=np.float32)
            check(np.isfinite(sx).all() and np.isfinite(sy).all(),
                  'Standardizasyon sonlu deger uretmedi')
            yield {'x':torch.from_numpy(sx[:,None].copy()),
                   'y':torch.from_numpy(sy.copy()),
                   'kurum_id':institution,
                   'target_slot':idx}

class GlobalRecurrent(nn.Module):
    def __init__(self,kind,hidden):
        super().__init__()
        check(kind in ('LSTM','GRU'),'Model turu bilinmiyor')
        self.recurrent=(nn.LSTM if kind=='LSTM' else nn.GRU)(
            input_size=1,hidden_size=hidden,num_layers=1,
            batch_first=True,dropout=0.0)
        self.head=nn.Linear(hidden,1)

    def forward(self,x):
        # Tum modele standartlastirilmis kurum serileri girer.
        _,h=self.recurrent(x)
        if isinstance(h,tuple): h=h[0]  # LSTM hidden, cell
        return self.head(h[-1])

def self_test():
    class S:
        @staticmethod
        def trans(x,p):return (np.log1p(x)-p['mu'])/p['sigma']
    data={}
    for k in range(3):
        raw=np.arange(1,31,dtype=float)+k
        x=np.log1p(raw)
        p={'mu':float(x.mean()),'sigma':float(x.std())}
        data[k]={'raw':raw,'starts':np.array([0]),
                 'counts':np.array([len(raw)-7]),'n':len(raw)-7,'params':p}
    batches=list(DataLoader(EachInstitutionOnce(data,7,42,S.trans),batch_size=2,num_workers=0))
    ids=np.concatenate([b['kurum_id'].numpy() for b in batches])
    check(sorted(ids.tolist())==[0,1,2],'Kurumlar esit temsil edilmiyor')
    check(batches[0]['x'].shape==(2,7,1),'X boyutu yanlis')
    for kind in ('LSTM','GRU'):
        model=GlobalRecurrent(kind,8)
        out=model(batches[0]['x'])
        loss=nn.SmoothL1Loss()(out,batches[0]['y'])
        loss.backward()
        check(bool(torch.isfinite(loss)),'Kayip fonksiyonu sonlu degil')
        check(any(p.grad is not None for p in model.parameters()),'Gradyan uretilmedi')
    print('SELF_TEST OK: HER KURUM 1 KEZ; LSTM/GRU forward-backward; batch sekli.')

def main():
    if os.environ.get('CESNET47E_SELF_TEST','0')=='1':
        self_test();return
    check(1<=EPOCHS<=10,'Smoke test epoch sayisi 1..10 olmali')
    check(1<=BATCH<=256 and 4<=HIDDEN<=256 and LR>0,'GPU/egitim parametreleri gecersiz')
    if not torch.cuda.is_available():
        raise RuntimeError(
            '47.3E ilk kez gercek sinir agini EGITECEK. GPU gerekli. '
            'Colab: Calisma zamani > Calisma zamani turunu degistir > T4 GPU; '
            'ardindan bu hucresini yeniden calistirin.')
    device=torch.device('cuda')
    torch.manual_seed(SEED);np.random.seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    check(SOURCE.is_file(),'47.3B kaynak Python dosyasi yok: '+str(SOURCE))
    check(ARCHIVE.is_file(),'CESNET arsivi yok: '+str(ARCHIVE))
    bdir=Path(B_DIR_RAW) if B_DIR_RAW else latest('47_03B_YEREL_GLOBAL_MIMARI_',
        ['47_03B_Kurum_Olcek_Egitim_Scaler.tsv','47_03B_Protokol.json'])
    cdir=Path(C_DIR_RAW) if C_DIR_RAW else latest('47_03C_GLOBAL_TRAIN_WINDOW_',
        ['47_03C_Kurum_Olcek_Train_Window.tsv','47_03C_Protokol_ve_Kontrol.json'])
    bp=json.loads((bdir/'47_03B_Protokol.json').read_text(encoding='utf-8'))
    cp=json.loads((cdir/'47_03C_Protokol_ve_Kontrol.json').read_text(encoding='utf-8'))
    check(int(bp.get('kohort',0))==270 and int(cp.get('kohort',0))==270,
          '270 kurumluk tanim degisti')
    check(cp.get('dogrulama_gercekleri_kullanildi') is False and
          cp.get('test_gercekleri_kullanildi') is False,'Onceki train-only siniri farkli')
    check(Path(cp['source_47_03B_output']).resolve()==bdir.resolve(),
          '47.3B-47.3C protokol dizinleri uyusmuyor')
    scalers=pd.read_csv(bdir/'47_03B_Kurum_Olcek_Egitim_Scaler.tsv',sep='\t',encoding='utf-8-sig')
    counts=pd.read_csv(cdir/'47_03C_Kurum_Olcek_Train_Window.tsv',sep='\t',encoding='utf-8-sig')
    check(len(scalers)==len(counts)==810,'Kurum-olcek kaydi 810 olmali')
    param={(int(r.kurum_id),str(r.olcek)):r._asdict()
           for r in scalers.itertuples(index=False)}
    expected={(int(r.kurum_id),str(r.olcek)):int(r.global_one_step_train_window)
              for r in counts.itertuples(index=False)}
    check(len(param)==len(expected)==810,'Kurum/olcek tekrari var')
    source=runpy.run_path(str(SOURCE))
    print('='*79)
    print('CESNET TS26 | 47.3E | GLOBAL LSTM/GRU GPU SMOKE EGITIMI')
    print('NIHAI MODEL / BASARI / VALIDASYON DENEYI DEGIL')
    print('SADECE TRAIN n_flows | kurum basi train-only log1p+Z-score')
    print('47.3B:',bdir);print('47.3C:',cdir)
    print('GPU:',torch.cuda.get_device_name(0),'| PyTorch:',torch.__version__)
    print('Parametreler: hidden=',HIDDEN,'batch=',BATCH,'smoke_epoch=',EPOCHS,'lr=',LR)
    print('='*79)
    axes=source['read_axes']()
    check(set(axes)==set(SCALES),'Zaman ekseni eksik')
    all_data={s:{} for s in SCALES}
    seen=set()
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for ent in tar:
            if not ent.isfile():continue
            m=RE_DATA.fullmatch(ent.name.replace('\\','/').lstrip('./'))
            if not m:continue
            scale,sid=m.groups();inst=int(sid)
            key=(inst,scale)
            if key not in expected:continue
            check(key not in seen,'Ayni kurum/olcek tekrarlandi: '+str(key))
            seen.add(key)
            with tar.extractfile(ent) as f:
                raw,_=source['read_train_only'](f,axes[scale],scale)
            look=LOOK[scale]
            finite=np.isfinite(raw)
            edges=np.diff(np.r_[False,finite,False].astype(np.int8))
            starts=np.flatnonzero(edges==1)
            ends=np.flatnonzero(edges==-1)
            block_counts=np.maximum(ends-starts-look,0).astype(np.int64)
            good=block_counts>0
            starts=starts[good];block_counts=block_counts[good]
            n=int(block_counts.sum())
            check(n==expected[key],f'47.3C pencere sayisi tutarsiz: {key} {n}/{expected[key]}')
            p=param[key]
            check(np.isfinite(float(p['log_mean_train'])) and float(p['log_std_train'])>0,
                  f'Egitim scaler gecersiz: {key}')
            all_data[scale][inst]={'raw':raw,'starts':starts,'counts':block_counts,'n':n,'params':p}
            if len(seen)%150==0:print('  Okunan kurum-olcek:',len(seen))
    check(len(seen)==810,'810 kurum-olcek dosyasi okunamadi')
    log_rows=[];summary=[]
    for scale in SCALES:
        data={i:a for i,a in all_data[scale].items() if a['n']>0}
        N=len(data)
        check(N==(269 if scale=='10_minutes' else 270),
              'Kurum sayisi 47.3D ile tutarsiz: '+scale)
        for kind in ('LSTM','GRU'):
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            model=GlobalRecurrent(kind,HIDDEN).to(device)
            optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0.0001)
            criterion=nn.SmoothL1Loss(reduction='mean')
            epochs_loss=[]
            ts=time.perf_counter()
            for epoch in range(EPOCHS):
                # ayni scale/epoch seed'i LSTM ve GRU icin ayni pencere secimlerini verir
                ds=EachInstitutionOnce(data,LOOK[scale],SEED+epoch*37+SCALES.index(scale)*500,
                                       source['transform_global'])
                loader=DataLoader(ds,batch_size=BATCH,num_workers=0,pin_memory=True)
                model.train()
                observed=[];total_loss=0.0;total_n=0;step=0
                for batch in loader:
                    x=batch['x'].to(device,non_blocking=True)
                    y=batch['y'].to(device,non_blocking=True)
                    optimizer.zero_grad(set_to_none=True)
                    pred=model(x)
                    loss=criterion(pred,y)
                    check(bool(torch.isfinite(loss).item()),'GPU loss NaN/Inf')
                    loss.backward()
                    norm=nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)
                    check(bool(torch.isfinite(norm).item()),'GPU grad NaN/Inf')
                    optimizer.step()
                    bs=len(batch['kurum_id'])
                    observed.extend(batch['kurum_id'].tolist())
                    total_loss+=float(loss.detach().item())*bs
                    total_n+=bs
                    step+=1
                check(total_n==N,'Kurum dengeli smoke epoch tam kapsam degil')
                check(sorted(observed)==sorted(data),'Ayni kurum iki kez secildi / kurum atlandi')
                epoch_loss=total_loss/N
                epochs_loss.append(epoch_loss)
                log_rows.append({'olcek':scale,'model':kind,'smoke_epoch':epoch+1,
                    'egitilebilir_kurum':N,'pencere_ornek':total_n,
                    'batch_sayisi':step,'her_kurum_tam_bir_kez':True,
                    'normalize_smooth_l1_loss':epoch_loss,'gpu':torch.cuda.get_device_name(0),
                    'train_only':True,'validation_target_read':False,'test_target_read':False})
                print(f'  {scale:10} {kind:4} smoke epoch {epoch+1}/{EPOCHS}: '
                      f'{total_n} kuruma ait 1er pencere, {step} batch, '
                      f'normalized loss={epoch_loss:.6f}')
            elapsed=time.perf_counter()-ts
            summary.append({'olcek':scale,'model':kind,'kurum_sayisi':N,
                'smoke_epoch':EPOCHS,'pencere_basina_epoch_kurum_sayisi':N,
                'ilk_epoch_loss':epochs_loss[0],'son_epoch_loss':epochs_loss[-1],
                'egitim_suresi_saniye':elapsed,
                'parametre_sayisi':sum(p.numel() for p in model.parameters()),
                'peak_cuda_alloc_MB':torch.cuda.max_memory_allocated()/1024**2,
                'model_kaydedildi':False,
                'uyari':'Smoke loss tahmin basarisi degildir; full train/val uygulanmadi'})
            del model,optimizer
            torch.cuda.empty_cache()
    out=OUT_ROOT/('47_03E_GLOBAL_GPU_SMOKE_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(log_rows).to_csv(out/'47_03E_Epoch_Batch_Kurum_Denetimi.tsv',sep='\t',index=False,encoding='utf-8-sig')
    pd.DataFrame(summary).to_csv(out/'47_03E_Model_GPU_Smoke_Ozet.tsv',sep='\t',index=False,encoding='utf-8-sig')
    report={'deney':'47.3E','is_smoke_test':True,'is_final_training':False,
       'gpu':torch.cuda.get_device_name(0),'epochs':EPOCHS,'batch':BATCH,
       'hidden':HIDDEN,'seed':SEED,'train_end_exclusive':TRAIN_END,
       'doğrulama_test_n_flows_okundu':False,
       'scaler_fitted_on_train_only':True,'institution_sampling':'each_eligible_once_per_smoke_epoch',
       'institution_281_10min_training_excluded':True,
       'weights_or_checkpoints_saved':False,
       'bdir':str(bdir),'cdir':str(cdir),'archive':str(ARCHIVE),
       'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'runtime':{'torch':torch.__version__,'python':platform.python_version()},
       'warnings':['Bu smoke test bilimsel dogrulama veya model siralamasi DEĞİLDİR.',
                   'Smoketa her kurumdan yalnizca bir ornek/epoch vardir.',
                   'Nihai egitimde birden cok pencere/kurum, train-ici val ve recursive 7-gun tahmin gerekecek.',
                   'Egitim sonunda model agirlari kaydedilmedi; oturum kapanirsa kaybolur.',
                   'Esit kurum secimi esit gradient katkisi garantisi degildir.']}
    (out/'47_03E_Protokol_ve_Kontrol.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n=== 47.3E GPU SMOKE OZETI ===')
    print(pd.DataFrame(summary).to_string(index=False))
    print('Cikti:',out)
    print('BITTI: GERCEK GPU forward/backward yapildi; nihai model egitimi YAPILMADI.')
    print('UYARI: Model agirliklari bu smoke testte kaydedilmez; oturum kesilirse kaybolur.')

if __name__=='__main__':main()
