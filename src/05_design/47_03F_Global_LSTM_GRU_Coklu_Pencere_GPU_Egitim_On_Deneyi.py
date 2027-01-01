# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | 47.3F | Çoklu-pencere GPU eğitim ön-deneyi.

TEKNİK PİLOT: Nihai model eğitimi / 47.4A doğrulaması / model sıralaması değildir.
47.3E'deki kurum başına 1 pencere/tur kısıtını kaldırarak birden fazla
EĞİTİM penceresi kullanır. Eğitim sonu son 28 takvim günü, yalnızca
EĞİTİM-İÇİ bir-adım ileri izlemesi içindir. Harici doğrulama/test n_flows okunmaz.
Bu iç izlemeye bilgi sızıntısı olmaması için standardizasyon parametreleri
ilk 603 gün üzerinden geçici olarak hesaplanır; 47.3B'deki 631 günlük
katsayılar yalnızca nihai 631 günlük eğitim protokolüne aittir.

Tam 7 günlük ortak tahmin ve model/Ridge karşılaştırması BU KODDA YOK.
İşlem kısa bir teknik denemedir; model ağırlıkları kalıcı kaydedilmez.
Google Colab L4/T4 GPU gerektirir.

Girdi kodları aynı Drive klasöründe olmalı:
  47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py
  47_03E_Global_LSTM_GRU_GPU_Smoke_Egitimi.py
  47_03F_Global_LSTM_GRU_Coklu_Pencere_GPU_Egitim_On_Deneyi.py

Opsiyonel ortam değişkenleri:
  CESNET47F_B_DIR; CESNET47F_C_DIR; CESNET47F_HOLDOUT_DAYS (28);
  CESNET47F_K (4); CESNET47F_VAL_K (2); CESNET47F_EPOCHS (3);
  CESNET47F_HIDDEN (32); CESNET47F_BATCH (64); CESNET47F_LR (.001);
  CESNET47F_SELF_TEST (1) -- yalnızca sentetik CPU kontrolü.
"""
from __future__ import annotations
import hashlib, io, json, os, platform, re, runpy, tarfile, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, IterableDataset

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
CODE=ROOT/'06_Python_Kodları'
OUT_ROOT=Path(os.environ.get('CESNET47_REPORT_ROOT',str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
ARCHIVE=Path(os.environ.get('CESNET47_ARCHIVE',str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
B_SOURCE=Path(os.environ.get('CESNET47F_B_SOURCE',str(CODE/'47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py')))
E_SOURCE=Path(os.environ.get('CESNET47F_E_SOURCE',str(CODE/'47_03E_Global_LSTM_GRU_GPU_Smoke_Egitimi.py')))
B_DIR_RAW=os.environ.get('CESNET47F_B_DIR','').strip()
C_DIR_RAW=os.environ.get('CESNET47F_C_DIR','').strip()
SCALES=('10_minutes','1_hour','1_day')
PER={'10_minutes':144,'1_hour':24,'1_day':1}
LOOK={k:v*7 for k,v in PER.items()}
N_DAYS=631
HOLDOUT_DAYS=int(os.environ.get('CESNET47F_HOLDOUT_DAYS','28'))
K=int(os.environ.get('CESNET47F_K','4'))
VAL_K=int(os.environ.get('CESNET47F_VAL_K','2'))
EPOCHS=int(os.environ.get('CESNET47F_EPOCHS','3'))
HIDDEN=int(os.environ.get('CESNET47F_HIDDEN','32'))
BATCH=int(os.environ.get('CESNET47F_BATCH','64'))
LR=float(os.environ.get('CESNET47F_LR','0.001'))
SEED=47306
RE_DATA=re.compile(r'^institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv$')

def check(cond,msg):
    if not bool(cond): raise RuntimeError(msg)

def latest(prefix, names):
    for p in sorted((x for x in OUT_ROOT.glob(prefix+'*') if x.is_dir()),reverse=True):
        if all((p/n).is_file() for n in names):return p
    raise FileNotFoundError(f'Dizin bulunamadı: {prefix} / {OUT_ROOT}')

def contiguous_blocks(raw,look,lo,hi):
    """Target slot sıralarını verir, yalnızca hedef zamanına göre train/monitor ayrılır."""
    finite=np.isfinite(raw)
    edges=np.diff(np.r_[False,finite,False].astype(np.int8))
    beginnings=np.flatnonzero(edges==1)
    ends=np.flatnonzero(edges==-1)
    starts=[];counts=[]
    for a,b in zip(beginnings,ends):
        first=max(int(a)+look,int(lo))
        end=min(int(b),int(hi))
        if end>first:
            starts.append(first);counts.append(end-first)
    return np.asarray(starts,dtype=np.int64),np.asarray(counts,dtype=np.int64)

def sampled_target(starts,counts,rng):
    total=int(np.sum(counts))
    check(total>0,'Boş hedef pencere dizisi')
    rank=int(rng.integers(total))
    cumulative=np.cumsum(counts,dtype=np.int64)
    block=int(np.searchsorted(cumulative,rank,side='right'))
    previous=0 if block==0 else int(cumulative[block-1])
    return int(starts[block])+rank-previous

class BalancedWindows(IterableDataset):
    """Her turda kurum başına K pencere; pencere hedefleri kronolojik alt kümeye ait."""
    def __init__(self,data,part,per_inst,seed,transform):
        self.data={int(k):v for k,v in data.items() if v[part+'_n']>0}
        self.part=part;self.per_inst=per_inst;self.seed=seed;self.transform=transform
    def __iter__(self):
        check(torch.utils.data.get_worker_info() is None,'num_workers=0 gerekli')
        rng=np.random.default_rng(self.seed)
        ids=np.repeat(np.asarray(sorted(self.data),dtype=np.int64),self.per_inst)
        rng.shuffle(ids)
        for inst in ids:
            a=self.data[int(inst)]
            idx=sampled_target(a[self.part+'_starts'],a[self.part+'_counts'],rng)
            look=a['look'];x=a['raw'][idx-look:idx];y=a['raw'][idx:idx+1]
            check(x.shape==(look,) and y.shape==(1,),f'Hatalı pencere şekli {inst}')
            check(np.isfinite(x).all() and np.isfinite(y).all(),'NaN/inf pencere')
            if self.part=='train':check(idx<a['cutoff'],'Train hedefi iç izlemeye sızdı')
            else:check(idx>=a['cutoff'],'İzleme hedefi eğitime sızdı')
            X=self.transform(x,a['params']).astype(np.float32)
            Y=self.transform(y,a['params']).astype(np.float32)
            check(np.isfinite(X).all() and np.isfinite(Y).all(),'Standardizasyon sonrası NaN/inf')
            yield {'x':torch.from_numpy(X[:,None].copy()),
                   'y':torch.from_numpy(Y.copy()),
                   'kurum_id':int(inst),'target_slot':idx}

def self_test():
    def transform(a,p):return (np.log1p(a)-p['log_mean_train'])/p['log_std_train']
    data={}
    for i in range(3):
        arr=np.arange(1,61,dtype=np.float64)+i
        cutoff=40;look=7
        z=np.log1p(arr[:cutoff]);mu=float(np.mean(z));std=float(np.std(z))
        p={'log_mean_train':mu,'log_std_train':std}
        tr=contiguous_blocks(arr,look,0,cutoff)
        va=contiguous_blocks(arr,look,cutoff,len(arr))
        check(sum(tr[1])+sum(va[1])==len(arr)-look,'Pencere kapsamı yanlış')
        data[i]={'raw':arr,'cutoff':cutoff,'look':look,'params':p,
                 'train_starts':tr[0],'train_counts':tr[1], 'train_n':int(sum(tr[1])),
                 'monitor_starts':va[0],'monitor_counts':va[1], 'monitor_n':int(sum(va[1]))}
    model=nn.GRU(1,8,batch_first=True)
    for part in ('train','monitor'):
        loader=DataLoader(BalancedWindows(data,part,2,SEED,transform),batch_size=2,num_workers=0)
        batches=list(loader)
        ids=np.concatenate([b['kurum_id'].numpy() for b in batches])
        check(len(ids)==6 and all(np.sum(ids==i)==2 for i in range(3)),'Denge hatası')
        check(batches[0]['x'].shape==(2,7,1),'Tensor şekli yanlış')
        output,_=model(batches[0]['x'])
        check(torch.isfinite(output).all(),'RNN forward başarısız')
        if part=='train':check(all(np.all(b['target_slot'].numpy()<40) for b in batches),'Train sızıntısı')
        else:check(all(np.all(b['target_slot'].numpy()>=40) for b in batches),'İzleme sızıntısı')
    print('SELF TEST OK: çoklu pencere, kurum dengesi, kronolojik hedef ayırımı, şekil, forward.')

def main():
    if os.environ.get('CESNET47F_SELF_TEST','0')=='1':self_test();return
    check(torch.cuda.is_available(),'47.3F için Colab L4/T4 GPU etkinleştirin')
    check(7<=HOLDOUT_DAYS<=56,'Eğitim-içi izleme gün sayısı 7..56 aralığında olmalı')
    check(1<=K<=128 and 1<=VAL_K<=16 and 1<=EPOCHS<=20,'Pilot sınırları aşıldı')
    check(1<=BATCH<=256 and 4<=HIDDEN<=256 and 0<LR<1,'Model hiperparametreleri hatalı')
    check(B_SOURCE.is_file() and E_SOURCE.is_file() and ARCHIVE.is_file(),'Kaynak kod/arşiv eksik')
    bdir=Path(B_DIR_RAW) if B_DIR_RAW else latest('47_03B_YEREL_GLOBAL_MIMARI_',
      ['47_03B_Kurum_Olcek_Egitim_Scaler.tsv','47_03B_Protokol.json'])
    cdir=Path(C_DIR_RAW) if C_DIR_RAW else latest('47_03C_GLOBAL_TRAIN_WINDOW_',
      ['47_03C_Kurum_Olcek_Train_Window.tsv','47_03C_Protokol_ve_Kontrol.json'])
    bp=json.loads((bdir/'47_03B_Protokol.json').read_text(encoding='utf-8'))
    cp=json.loads((cdir/'47_03C_Protokol_ve_Kontrol.json').read_text(encoding='utf-8'))
    check(int(bp.get('kohort',0))==270 and int(cp.get('kohort',0))==270,'Kohort uyuşmazlığı')
    check(cp.get('dogrulama_gercekleri_kullanildi') is False and cp.get('test_gercekleri_kullanildi') is False,
        '47.3C train-only şartı farklı')
    check(Path(cp['source_47_03B_output']).resolve()==bdir.resolve(),'47.3B/C dizinleri uyuşmuyor')
    counts=pd.read_csv(cdir/'47_03C_Kurum_Olcek_Train_Window.tsv',sep='\t',encoding='utf-8-sig')
    expected={(int(x.kurum_id),str(x.olcek)):int(x.global_one_step_train_window)
              for x in counts.itertuples(index=False)}
    check(len(expected)==len(counts)==810,'810 kurum-ölçek kaydı yok')
    sb=runpy.run_path(str(B_SOURCE))
    se=runpy.run_path(str(E_SOURCE))
    device=torch.device('cuda')
    torch.manual_seed(SEED);np.random.seed(SEED);torch.cuda.manual_seed_all(SEED)
    print('='*82)
    print('CESNET TS26 | 47.3F | KURUM DENGELİ ÇOKLU PENCERE GPU ÖN-EĞİTİMİ')
    print('NİHAİ MODEL / 7 GÜNLÜK TAHMİN / RESMİ DOĞRULAMA DEĞİL')
    print('Eğitim içi son',HOLDOUT_DAYS,'gün izleme için ayrıldı; scaler daha önceki günlerden öğrenilir')
    print('GPU:',torch.cuda.get_device_name(0),'| PyTorch:',torch.__version__)
    print('K/kurum:',K,'| İzleme/kurum:',VAL_K,'| epoch:',EPOCHS,'| batch:',BATCH,'| hidden:',HIDDEN)
    print('='*82)
    axes=sb['read_axes']()
    all_data={s:{} for s in SCALES};seen=set();window_rows=[]
    with tarfile.open(ARCHIVE,'r|gz') as tar:
        for ent in tar:
            if not ent.isfile():continue
            m=RE_DATA.fullmatch(ent.name.replace('\\','/').lstrip('./'))
            if not m:continue
            scale,sid=m.groups(); inst=int(sid);key=(inst,scale)
            if key not in expected:continue
            check(key not in seen,'Çift kurum-ölçek dosyası: '+str(key));seen.add(key)
            with tar.extractfile(ent) as f:raw,_=sb['read_train_only'](f,axes[scale],scale)
            check(len(raw)==N_DAYS*PER[scale],'Eğitim aralığı uyuşmuyor')
            look=LOOK[scale];cutoff=(N_DAYS-HOLDOUT_DAYS)*PER[scale]
            train_s,train_c=contiguous_blocks(raw,look,0,cutoff)
            mon_s,mon_c=contiguous_blocks(raw,look,cutoff,len(raw))
            full_n=int(train_c.sum()+mon_c.sum())
            check(full_n==expected[key],f'Pencere kontrolü hatalı: {key} {full_n} != {expected[key]}')
            # İç izleme hedefleri scaler fit işleminde bulunmaz.
            valid_fit=raw[:cutoff][np.isfinite(raw[:cutoff])]
            check(len(valid_fit)>0,'İç train scaler verisi yok: '+str(key))
            pp=sb['fit_log_zscore'](valid_fit)
            params={'log_mean_train':pp['log_mean_train'], 'log_std_train':pp['log_std_train']}
            a={'raw':raw,'cutoff':cutoff,'look':look,'params':params,
               'train_starts':train_s,'train_counts':train_c,'train_n':int(train_c.sum()),
               'monitor_starts':mon_s,'monitor_counts':mon_c,'monitor_n':int(mon_c.sum())}
            all_data[scale][inst]=a
            window_rows.append({'olcek':scale,'kurum_id':inst,
                'egitim_ic_kesit_train_pencere':a['train_n'],
                'egitim_ic_izleme_pencere':a['monitor_n'],
                'toplam_47_03C_pencere':full_n,
                'scaler_yalniz_ic_train':True,
                'scaler_fit_gozlem':len(valid_fit)})
            if len(seen)%150==0:print('  Okundu kurum-ölçek:',len(seen))
    check(len(seen)==810,'810 kurum/ölçek verisi okunamadı')
    hist=[];summ=[]
    for si,scale in enumerate(SCALES):
        data={i:a for i,a in all_data[scale].items() if a['train_n']>0}
        monitoring={i:a for i,a in data.items() if a['monitor_n']>0}
        N=len(data); V=len(monitoring)
        print(f'  {scale}: iç train={N} kurum; iç izleme={V} kurum')
        check(N>=260,'Beklenmedik düşük eğitim kurumu sayısı')
        check(V>0,'Eğitim-içi izleme kurum sayısı sıfır')
        for ki,kind in enumerate(('LSTM','GRU')):
            torch.manual_seed(SEED+100*ki+si);torch.cuda.manual_seed_all(SEED+100*ki+si)
            model=se['GlobalRecurrent'](kind,HIDDEN).to(device)
            opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
            criterion=nn.SmoothL1Loss(reduction='mean')
            t0=time.perf_counter();peak=0
            for epoch in range(EPOCHS):
                # Aynı scale/epoch için LSTM ve GRU'ya aynı pencere örnekleme tohumu.
                tr_ds=BalancedWindows(data,'train',K,SEED+si*1000+epoch*31,
                                      sb['transform_global'])
                tr_dl=DataLoader(tr_ds,batch_size=BATCH,num_workers=0,pin_memory=True)
                model.train();tr_loss=0.;tr_n=0;institution_counts={i:0 for i in data}
                torch.cuda.reset_peak_memory_stats(device)
                for b in tr_dl:
                    x=b['x'].to(device,non_blocking=True)
                    y=b['y'].to(device,non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    out=model(x);loss=criterion(out,y)
                    check(bool(torch.isfinite(loss).item()),'Train loss NaN/Inf')
                    loss.backward()
                    gnorm=nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)
                    check(bool(torch.isfinite(gnorm).item()),'Gradyan NaN/Inf')
                    opt.step()
                    bn=len(b['kurum_id']);tr_n+=bn;tr_loss+=float(loss.detach())*bn
                    for i in b['kurum_id'].tolist():institution_counts[int(i)]+=1
                check(tr_n==N*K and set(institution_counts.values())=={K},
                      'Kurum başına eşit örnekleme sayısı bozuldu')
                tr_loss/=tr_n
                # SABİT train içi izleme hedefleri (1-adım, gözlenmiş önceki ölçümler serbest).
                vm_ds=BalancedWindows(monitoring,'monitor',VAL_K,
                                      SEED+si*1000+98765,sb['transform_global'])
                vm_dl=DataLoader(vm_ds,batch_size=BATCH,num_workers=0,pin_memory=True)
                model.eval();v_loss=0.;v_n=0
                with torch.no_grad():
                    for b in vm_dl:
                        x=b['x'].to(device,non_blocking=True)
                        y=b['y'].to(device,non_blocking=True)
                        output=model(x)
                        loss=criterion(output,y)
                        check(bool(torch.isfinite(loss).item()),'İzleme loss NaN/Inf')
                        bn=len(b['kurum_id']);v_n+=bn;v_loss+=float(loss.item())*bn
                check(v_n==V*VAL_K,'İzleme pencere sayısı değişti')
                v_loss/=v_n
                peak=max(peak,torch.cuda.max_memory_allocated(device)/1024**2)
                hist.append({'olcek':scale,'model':kind,'epoch':epoch+1,
                    'train_ornek':tr_n,'train_kurum':N,'train_smooth_l1_loss':tr_loss,
                    'egitim_ici_izleme_ornek':v_n,'egitim_ici_izleme_kurum':V,
                    'egitim_ici_izleme_smooth_l1_loss':v_loss,
                    'her_egitim_kurumu_esit_pencere':True,
                    'scaler_fit_izleme_disinda':True,
                    'resmi_val_test_kullanilmadi':True})
                print(f'  {scale:10} {kind:4} tur {epoch+1}/{EPOCHS}: '
                      f'train {tr_loss:.6f} (n={tr_n}), '
                      f'iç izleme {v_loss:.6f} (n={v_n})')
            elapsed=time.perf_counter()-t0
            hist_k=[r for r in hist if r['olcek']==scale and r['model']==kind]
            summ.append({'olcek':scale,'model':kind,'kurum_train':N,'kurum_ic_izleme':V,
                'epoch':EPOCHS,'k_train_pencere_kurum':K,'k_izleme_pencere_kurum':VAL_K,
                'son_train_loss':hist_k[-1]['train_smooth_l1_loss'],
                'en_dusuk_ic_izleme_loss':min(z['egitim_ici_izleme_smooth_l1_loss'] for z in hist_k),
                'en_iyi_ic_izleme_epoch':min(hist_k,key=lambda z:z['egitim_ici_izleme_smooth_l1_loss'])['epoch'],
                'egitim_suresi_s':elapsed,'peak_cuda_alloc_MB':peak,
                'parametre_sayisi':sum(p.numel() for p in model.parameters()),
                'checkpoint_kaydedildi':False,'nihai_model_sayilmaz':True})
            del model,opt
            torch.cuda.empty_cache()
    out=OUT_ROOT/('47_03F_GLOBAL_GPU_COKLU_PENCERE_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(window_rows).to_csv(out/'47_03F_Kurum_Olcek_Train_Ic_Protokol.tsv',index=False,sep='\t',encoding='utf-8-sig')
    pd.DataFrame(hist).to_csv(out/'47_03F_Epoch_Train_ve_Egitim_Ici_Izleme.tsv',index=False,sep='\t',encoding='utf-8-sig')
    pd.DataFrame(summ).to_csv(out/'47_03F_GPU_Alti_Model_Ozeti.tsv',index=False,sep='\t',encoding='utf-8-sig')
    protocol={'deney':'47.3F','teknik_pilot':True,'nihai_egitim':False,
        'train_start':'2023-10-09T00:00:00Z','train_end_exclusive':'2025-07-01T00:00:00Z',
        'internal_monitor_last_training_days':HOLDOUT_DAYS,
        'internal_fit_days':N_DAYS-HOLDOUT_DAYS,
        'internal_monitor_is_not_official_validation':True,
        'internal_monitor_is_one_step_with_observed_past':True,
        'recursive_7day_validation_done':False,
        'official_validation_targets_read':False,'historical_test_targets_read':False,
        'internal_scalers_fitted_without_monitoring_targets':True,
        'user_training_checkpoints_saved':False,
        'sampling':'equal K train windows per eligible institution per epoch; replacement within institution',
        'cuda_device':torch.cuda.get_device_name(0),'pytorch':torch.__version__,
        'K':K,'VAL_K':VAL_K,'epochs':EPOCHS,'hidden':HIDDEN,'batch':BATCH,'lr':LR,
        'bdir':str(bdir),'cdir':str(cdir),'archive':str(ARCHIVE),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'warnings':['Eğitim içi izleme kaybı 7 günlük recursive forecast başarısı değildir.',
                    '47.3B train-only scaler yerine 603 günlük iç-fit scaler pilot izleme sızıntısını önler.',
                    'Bu kısa deney model seçimi veya Ridge karşılaştırması değildir.',
                    'Kurum başına aynı pencere sayısı eşit gradyan katkısını garanti etmez.',
                    'Kalıcı checkpoint üretilmedi; oturum kaybında ağırlıklar kaybolur.']}
    (out/'47_03F_Protokol_ve_Kontrol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n=== 47.3F SONUÇ (SADECE EĞİTİM-İÇİ TEKNİK PİLOT) ===')
    print(pd.DataFrame(summ).to_string(index=False))
    print('Çıktı:',out)
    print('BITTI: harici validasyon/test kullanılmadı; nihai modeller eğitilmedi.')
    print('UYARI: Checkpoint kaydedilmedi; Colab oturumu kesilirse ağırlıklar kaybolur.')

if __name__=='__main__':main()
