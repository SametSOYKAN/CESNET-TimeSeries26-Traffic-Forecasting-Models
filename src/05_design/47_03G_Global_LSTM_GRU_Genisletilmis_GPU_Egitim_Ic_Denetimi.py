# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | 47.3G | GLOBAL LSTM/GRU GENISLETILMIS TRAIN-IC DENETIM.

47.3F'nin yedi gunluk kesintisiz gecmis / one-step hedef mantigini korur.
270 kurumdan her epoch K gercek, train-only pencere ceker; 28 gunluk sabit
TRAIN-ICI monitor (resmi 2025-07..10 validasyonu DEGIL) kullanir.
Scaler her kurum/olcekte YALNIZ egitim icinde ilk 603 gunden hesaplanir.
Eksik gozlem ASLA 0'a cevrilmez. 10 dakikada pencere olmayan kurum 281
sadece o olcekte disarida kalir. Gercek yedi gunluk tahmin URETILMEZ.

Sonuclar: epoch bazli train ve monitor SmoothL1 loss; egitilebilir kurum sayisi;
model bazinda kurumlarin sabit monitor loss dagilimi; konfig / checkpoint uyarisi.

Ayarlar (opsiyonel ortam degiskenleri):
 CESNET47G_EPOCHS=8, CESNET47G_K=64, CESNET47G_VAL_K=8,
 CESNET47G_BATCH=64, CESNET47G_HIDDEN=32, CESNET47G_LR=0.001,
 CESNET47G_PATIENCE=4, CESNET47G_HOLDOUT_DAYS=28,
 CESNET47G_B_DIR, CESNET47G_C_DIR, CESNET47_ARCHIVE,
 CESNET47G_SELF_TEST=1 (arşivsiz CPU sentetik smoke).

Diğer kodlar Drive 06_Python_Kodları klasorunde bulunmali:
 47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py
 47_03E_Global_LSTM_GRU_GPU_Smoke_Egitimi.py
 47_03F_Global_LSTM_GRU_Coklu_Pencere_GPU_Egitim_On_Deneyi.py

Bu bir HIPERPARAMETRE/TEKNIK EĞITIM CALISMASIDIR. Nihai siralama degildir.
Tam model checkpoint KAYDEDILMEZ, oturum sonlanirsa agirliklar kaybolur.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
import runpy
import tarfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
CODE=ROOT/'06_Python_Kodları'
OUT_ROOT=Path(os.environ.get('CESNET47_REPORT_ROOT',str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
ARCHIVE=Path(os.environ.get('CESNET47_ARCHIVE',str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
B_SOURCE=Path(os.environ.get('CESNET47G_B_SOURCE',str(CODE/'47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py')))
E_SOURCE=Path(os.environ.get('CESNET47G_E_SOURCE',str(CODE/'47_03E_Global_LSTM_GRU_GPU_Smoke_Egitimi.py')))
F_SOURCE=Path(os.environ.get('CESNET47G_F_SOURCE',str(CODE/'47_03F_Global_LSTM_GRU_Coklu_Pencere_GPU_Egitim_On_Deneyi.py')))
SCALES=('10_minutes','1_hour','1_day')
PER={'10_minutes':144,'1_hour':24,'1_day':1}
N_DAYS=631
EPOCHS=int(os.environ.get('CESNET47G_EPOCHS','8'))
K=int(os.environ.get('CESNET47G_K','64'))
VAL_K=int(os.environ.get('CESNET47G_VAL_K','8'))
BATCH=int(os.environ.get('CESNET47G_BATCH','64'))
HIDDEN=int(os.environ.get('CESNET47G_HIDDEN','32'))
LR=float(os.environ.get('CESNET47G_LR','0.001'))
PATIENCE=int(os.environ.get('CESNET47G_PATIENCE','4'))
HOLDOUT_DAYS=int(os.environ.get('CESNET47G_HOLDOUT_DAYS','28'))
SEED=47307


def check(cond,msg):
    if not bool(cond): raise RuntimeError(msg)


def best_dir(prefix,files):
    matches=sorted([p for p in OUT_ROOT.glob(prefix+'*') if p.is_dir() and all((p/x).is_file() for x in files)],reverse=True)
    check(bool(matches),'Zorunlu deney klasoru bulunamadi: '+prefix)
    return matches[0]


def save_tsv(rows,path):
    pd.DataFrame(rows).to_csv(path,index=False,sep='\t',encoding='utf-8-sig',float_format='%.10g')
    print(f'  Kaydedildi: {path.name} | satir={len(rows):,}')


def make_loader(data,part,k,seed,transform,BalancedWindows):
    return DataLoader(BalancedWindows(data,part,k,seed,transform),batch_size=BATCH,
                      num_workers=0,pin_memory=True)


def compute_monitor(model, loader,device):
    model.eval()
    err_sum=0.0;n_total=0
    sum_per=defaultdict(float); count_per=defaultdict(int)
    with torch.inference_mode():
        for batch in loader:
            x=batch['x'].to(device,non_blocking=True)
            y=batch['y'].to(device,non_blocking=True)
            out=model(x)
            er=nn.functional.smooth_l1_loss(out,y,reduction='none').reshape(-1)
            check(bool(torch.isfinite(er).all().item()),'Izleme loss NaN/Inf')
            vals=er.detach().cpu().numpy()
            ids=batch['kurum_id'].numpy()
            for idx,v in zip(ids,vals):
                sum_per[int(idx)]+=float(v)
                count_per[int(idx)]+=1
            err_sum+=float(np.sum(vals,dtype=np.float64));n_total+=len(vals)
    check(n_total>0 and count_per and len(count_per)==len(loader.dataset.data),'Monitor bos/kurum eksigi var')
    return err_sum/n_total,n_total,{i:sum_per[i]/count_per[i] for i in sorted(count_per)},count_per


def self_test():
    f=runpy.run_path(str(F_SOURCE))
    f['self_test']()
    torch.manual_seed(SEED)
    model=nn.GRU(1,6,batch_first=True)
    x=torch.randn(3,7,1);y=torch.randn(3,1)
    class Demo(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn=model
            self.proj=nn.Linear(6,1)
        def forward(self,x):return self.proj(self.rnn(x)[0][:,-1,:])
    obj=Demo()
    loss=nn.functional.smooth_l1_loss(obj(x),y)
    loss.backward()
    check(torch.isfinite(loss).item(),'Self test kayip finite degil')
    check(all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in obj.parameters()),'Self test gradyan finite degil')
    print('47.3G SELF_TEST OK: 47.3F pencere, GRU forward/backward, finite loss/gradyan')


def main():
    if os.environ.get('CESNET47G_SELF_TEST','0')=='1':self_test();return
    check(torch.cuda.is_available(),'47.3G icin Colab GPU gerekli')
    check(1<=EPOCHS<=60 and 1<=K<=1024 and 1<=VAL_K<=128,'Epoch/K/VAL_K sinirlari disinda')
    check(7<=HOLDOUT_DAYS<=56 and 1<=BATCH<=512 and 4<=HIDDEN<=512 and 0<LR<1,'Konfigurasyon gecersiz')
    check(2<=PATIENCE<=EPOCHS,'Early stop patience gecersiz')
    for q in (B_SOURCE,E_SOURCE,F_SOURCE,ARCHIVE): check(q.is_file(),f'Gerekli kaynak eksik: {q}')
    bdir=Path(os.environ['CESNET47G_B_DIR']) if os.environ.get('CESNET47G_B_DIR') else best_dir(
      '47_03B_YEREL_GLOBAL_MIMARI_',['47_03B_Protokol.json','47_03B_Kurum_Olcek_Egitim_Scaler.tsv'])
    cdir=Path(os.environ['CESNET47G_C_DIR']) if os.environ.get('CESNET47G_C_DIR') else best_dir(
      '47_03C_GLOBAL_TRAIN_WINDOW_',['47_03C_Protokol_ve_Kontrol.json','47_03C_Kurum_Olcek_Train_Window.tsv'])
    bp=json.loads((bdir/'47_03B_Protokol.json').read_text(encoding='utf-8'))
    cp=json.loads((cdir/'47_03C_Protokol_ve_Kontrol.json').read_text(encoding='utf-8'))
    check(bp.get('kohort')==270 and cp.get('kohort')==270,'270 kurum kohortu tanimsiz')
    check(Path(cp['source_47_03B_output']).resolve()==bdir.resolve(),'47.3B/47.3C ayni veri zinciri degil')
    check(cp.get('dogrulama_gercekleri_kullanildi') is False and cp.get('test_gercekleri_kullanildi') is False,
          '47.3C harici dogrulama/test veri kurali farkli')
    counts=pd.read_csv(cdir/'47_03C_Kurum_Olcek_Train_Window.tsv',sep='\t',encoding='utf-8-sig')
    required={'kurum_id','olcek','global_one_step_train_window'}
    check(required.issubset(counts.columns) and len(counts)==810,'47.3C kolon/kayit sayisi beklenmiyor')
    expected={(int(x.kurum_id),str(x.olcek)):int(x.global_one_step_train_window)
              for x in counts.itertuples(index=False)}
    check(len(expected)==810,'47.3C kurumsal anahtarlar yineleniyor')
    bmod=runpy.run_path(str(B_SOURCE));emod=runpy.run_path(str(E_SOURCE));fmod=runpy.run_path(str(F_SOURCE))
    device=torch.device('cuda')
    torch.manual_seed(SEED);np.random.seed(SEED);torch.cuda.manual_seed_all(SEED)
    print('='*84)
    print('CESNET TS26 | 47.3G | GLOBAL LSTM/GRU GENISLETILMIS GPU TRAIN-ICI DENETIM')
    print('RESMI DOGRULAMA TEST YOK | 7 GUNLUK FORECAST YOK | CHECKPOINT YOK')
    print('GPU:',torch.cuda.get_device_name(0),'| torch:',torch.__version__)
    print('Train içi fit:',N_DAYS-HOLDOUT_DAYS,'gun | monitor:',HOLDOUT_DAYS,'gun')
    print('K/kurum/epoch:',K,'| monitor/kurum:',VAL_K,'| epochs:',EPOCHS,'| batch:',BATCH,'| hidden:',HIDDEN)
    print('='*84)
    axes=bmod['read_axes']()
    data={s:{} for s in SCALES}; seen=set();mask_rows=[]
    # One pass through the compressed archive to avoid multiple lengthy Drive reads.
    with tarfile.open(ARCHIVE,'r|gz') as ar:
        for entry in ar:
            if not entry.isfile():continue
            m=bmod['RE_DATA'].fullmatch(entry.name.replace('\\','/').lstrip('./'))
            if not m:continue
            scale,ss=m.groups();inst=int(ss);key=(inst,scale)
            if key not in expected:continue
            check(key not in seen,'Duplicated institution resolution file '+str(key));seen.add(key)
            with ar.extractfile(entry) as f:
                raw,_=bmod['read_train_only'](f,axes[scale],scale)
            check(len(raw)==N_DAYS*PER[scale],f'Train length wrong {key}')
            cutoff=(N_DAYS-HOLDOUT_DAYS)*PER[scale]
            look=7*PER[scale]
            ts,tc=fmod['contiguous_blocks'](raw,look,0,cutoff)
            ms,mc=fmod['contiguous_blocks'](raw,look,cutoff,len(raw))
            t_n=int(tc.sum());m_n=int(mc.sum())
            check(t_n+m_n==expected[key],f'47.3C total train window mismatch: {key}')
            fit_values=raw[:cutoff][np.isfinite(raw[:cutoff])]
            check(len(fit_values)>=2,'Scaler fit data insufficient '+str(key))
            par=bmod['fit_log_zscore'](fit_values)
            params={'log_mean_train':par['log_mean_train'],'log_std_train':par['log_std_train']}
            data[scale][inst]={'raw':raw,'cutoff':cutoff,'look':look,'params':params,
                'train_starts':ts,'train_counts':tc,'train_n':t_n,
                'monitor_starts':ms,'monitor_counts':mc,'monitor_n':m_n}
            mask_rows.append({'kurum_id':inst,'olcek':scale,'train_pencere':t_n,
                 'izleme_pencere':m_n,'scaler_ic_train_only':True,
                 'kurum_log_train_ortalamasi':par['log_mean_train'],
                 'kurum_log_train_std':par['log_std_train']})
            if len(seen)%150==0: print('  Okunan kurum-olcek:',len(seen))
    check(len(seen)==810,'810 kurum-olcek okunamadi')
    out=OUT_ROOT/('47_03G_GLOBAL_GPU_GENISLETILMIS_IC_DENETIM_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    history=[];summaries=[];by_inst=[]
    for si,scale in enumerate(SCALES):
        eligible={i:a for i,a in data[scale].items() if a['train_n']>0}
        monitoring={i:a for i,a in eligible.items() if a['monitor_n']>0}
        N=len(eligible);V=len(monitoring)
        check((N==269 if scale=='10_minutes' else N==270) and V>0,
             f'Trainable kurum uyuşmazlığı {scale}: {N}')
        print(f'  {scale} | train kurum={N}, monitor kurum={V}')
        for ki,kind in enumerate(('LSTM','GRU')):
            torch.manual_seed(SEED+si*100+ki)
            torch.cuda.manual_seed_all(SEED+si*100+ki)
            model=emod['GlobalRecurrent'](kind,HIDDEN).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
            nparams=sum(p.numel() for p in model.parameters())
            criterion=nn.SmoothL1Loss(reduction='mean')
            t0=time.perf_counter();best=float('inf');best_epoch=None;stale=0;best_inst={}
            for epoch in range(1,EPOCHS+1):
                loader=make_loader(eligible,'train',K,SEED+si*1000+epoch*31,
                                   bmod['transform_global'],fmod['BalancedWindows'])
                model.train();total=0;loss_sum=0.;train_counts=defaultdict(int)
                torch.cuda.reset_peak_memory_stats(device)
                for batch in loader:
                    x=batch['x'].to(device,non_blocking=True)
                    y=batch['y'].to(device,non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    o=model(x)
                    loss=criterion(o,y)
                    check(bool(torch.isfinite(loss).item()),'NaN/Inf train loss')
                    loss.backward()
                    gn=nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)
                    check(bool(torch.isfinite(gn).item()),'NaN/Inf gradient')
                    opt.step()
                    n=len(batch['kurum_id']);total+=n;loss_sum+=float(loss.detach())*n
                    for i in batch['kurum_id'].tolist():train_counts[int(i)]+=1
                check(total==N*K and len(train_counts)==N and all(v==K for v in train_counts.values()),
                    'Kurumun eşit eğitim penceresi payı bozuldu')
                mon_loader=make_loader(monitoring,'monitor',VAL_K,SEED+si*1000+98765,
                                        bmod['transform_global'],fmod['BalancedWindows'])
                monitor_loss,mon_count,inst_loss,inst_n=compute_monitor(model,mon_loader,device)
                check(mon_count==V*VAL_K and len(inst_loss)==V,'Izleme kurum veya pencere uyumsuz')
                epoch_row={'olcek':scale,'model':kind,'epoch':epoch,'train_n':total,
                   'train_loss':loss_sum/total,'monitor_n':mon_count,'monitor_loss':monitor_loss,
                   'kurum_train':N,'kurum_monitor':V,
                   'train_her_kurum_esit_k':True,
                   'monitor_sabit_tohum':True,
                   'gpu_peak_alloc_MB':torch.cuda.max_memory_allocated(device)/2**20}
                history.append(epoch_row)
                # Crash-resilient METRIC logging only; model weights remain unsaved.
                save_tsv(history,out/'47_03G_Epoch_Train_ve_Izleme_Loss.tsv')
                if monitor_loss<best-1e-6:
                    best=monitor_loss;best_epoch=epoch;best_inst=inst_loss.copy();stale=0
                else:stale+=1
                print(f'  {scale:10s} {kind:4s} {epoch:02d}/{EPOCHS} | '
                      f'train={loss_sum/total:.6f} | izleme={monitor_loss:.6f} | '
                      f'kurum={N}/{V} | stale={stale}')
                if stale>=PATIENCE:break
            elapsed=time.perf_counter()-t0
            check(best_epoch is not None and len(best_inst)==V,'En iyi izleme epoch bulunamadi')
            for i,err in best_inst.items():
                by_inst.append({'olcek':scale,'model':kind,'kurum_id':i,'en_iyi_epoch':best_epoch,
                                'izleme_smooth_l1':err,'izleme_ornek_sayisi':VAL_K,
                                'egitim_ici_monitor':True})
            summaries.append({'olcek':scale,'model':kind,'train_kurum':N,'monitor_kurum':V,
               'epoch_calistirilan':epoch,'epoch_ust_sinir':EPOCHS,'K_train_kurum_basina':K,
               'K_monitor_kurum_basina':VAL_K,'best_monitor_loss':best,'best_monitor_epoch':best_epoch,
               'last_train_loss':history[-1]['train_loss'],
               'last_monitor_loss':history[-1]['monitor_loss'],
               'train_suresi_s':elapsed,'parametre_sayisi':nparams,
               'checkpoint_kaydedildi':False,'nihai_model_degildir':True})
            save_tsv(by_inst,out/'47_03G_Kurum_Bazli_Best_Izleme_Loss.tsv')
            save_tsv(summaries,out/'47_03G_Alti_Model_Teknik_Ozet.tsv')
            del model,opt
            torch.cuda.empty_cache()
    save_tsv(mask_rows,out/'47_03G_Kurum_Olcek_Pencere_ve_Scaler.tsv')
    save_tsv(history,out/'47_03G_Epoch_Train_ve_Izleme_Loss.tsv')
    save_tsv(by_inst,out/'47_03G_Kurum_Bazli_Best_Izleme_Loss.tsv')
    save_tsv(summaries,out/'47_03G_Alti_Model_Teknik_Ozet.tsv')
    proto={'deney':'47.3G','tip':'GPU teknik egitim-ici denetim','resmi_val_yok':True,
        'tarihsel_test_n_flows_okunmadi':True,'yedı_gun_recursive_forecast_yok':True,
        'fit_train_days':N_DAYS-HOLDOUT_DAYS,'internal_monitor_days':HOLDOUT_DAYS,
        'training_target_end_exclusive':'2025-07-01T00:00:00Z',
        'monitor_one_step_actual_history_allowed':True,
        'scale_fit_only_on_inner_train':True,
        'sampling':'equal K random one-step windows/institution/epoch, with replacement',
        'monitor_sampling':'fixed seed per scale, K windows/institution',
        'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,
        'epochs_upper':EPOCHS,'K':K,'val_K':VAL_K,'batch':BATCH,'hidden':HIDDEN,
        'lr':LR,'patience':PATIENCE,'seed':SEED,
        'source_47_03B_output':str(bdir),'source_47_03C_output':str(cdir),
        'source_archive':str(ARCHIVE),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'user_training_checkpoints_saved':False,
        'warning':['Bu yedi gunluk tahmin basarisi degildir.',
                   'Izleme kismi 631 gunluk train icindedir, resmi validation degildir.',
                   'Kurum basina ayni sayida pencere kayip/gradyan esitligi garanti etmez.',
                   'Izleme loss epoch secimi icindir; farkli olceklerde dogrudan karsilastirilmaz.',
                   'Checkpoint dosyasi yok; Colab kesilirse model agirliklari kaybolur.']}
    (out/'47_03G_Protokol_ve_Uyarilar.json').write_text(json.dumps(proto,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n=== 47.3G SONUC: SADECE EGITIM-ICI KAYIP / KURUM DAGILIMI ===')
    print(pd.DataFrame(summaries).to_string(index=False))
    print('Sonuclar:',out)
    print('BITTI: RESMI VALIDASYON/TEST YOK; 7 GUNLUK FORECAST YOK; CHECKPOINT KAYDEDILMEDI.')

if __name__=='__main__': main()
