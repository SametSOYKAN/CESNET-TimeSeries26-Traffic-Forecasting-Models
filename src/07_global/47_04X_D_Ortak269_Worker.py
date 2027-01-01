# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | 47.4D | GLOBAL LSTM/GRU 7-GUNLUK DOGRU HEDEF PILOTU.

AMAÇ: Tek bir Pazartesi 00:00 UTC tahmin başlangıcından 7 GELECEK tam
UTC gününün n_flows toplamini tahmin etme zincirini ilk kez uçtan uca test eder.
Bu ILK PILOT YALNIZCA 1_day çözünürlüğündedir. 10_minutes ve 1_hour sonra.

* T1/T2 yok; 47.4A ortak maskesi (1484 kurum-hafta) degistirilmez.
* 270 kurumluk kohort; GLOBAL: 1 LSTM + 1 GRU, kurumlar ortak parametre.
* Her kurumun log1p+Z-score katsayısı yalnız 631 günlük train'den.
* X: yedi gün GERÇEK geçmiş, Y: gelecek yedi gün. Training'de Y train içinde.
* Validation'da X yalnız tau öncesi; gelecek hafta X'e ASLA girmez.
* Hedef 7 günlük vektör: recursive degil, DIRECT MULTI-HORIZON (7 outputs).
  Ridge 47.4B recursive olduğu için farklar sadece local/global'e ATFEDILEMEZ.
* Deney, resmi doğrulama dönemine ait PILOT karşılaştırmadır; kör test DEGIL.
* 2025-10-09 sonrasi n_flows sayisal olarak okunmaz.
* Naive-7 referansı ve kurum başına makro 6 hata ölçütü hesaplanır.
* MASE eğitim paydaları 47.4B TAM RIDGE sonucundan birebir alınır;
  Naive-7 de aynı 47.4B ortak maskesine karşı tekrar doğrulanır.
* K/kurum/epoch eşit örnek sayısı; eksik eğitim penceresi ASLA 0 yapılmaz.
* Bu denemede checkpoint KAYDEDILMEZ; sonuç TSV/JSON kalıcı kaydedilir.

Varsayilan: GPU L4/T4, 8 epoch, kurum basina epoch'da 64 pencere, hidden32.
Ayarlar: CESNET47D_EPOCHS, CESNET47D_K, CESNET47D_BATCH,
 CESNET47D_HIDDEN, CESNET47D_LR, CESNET47D_SEED,
 CESNET47D_A_DIR, CESNET47D_B_DIR, CESNET47_ARCHIVE,
 CESNET47_REPORT_ROOT, CESNET47D_SELF_TEST=1.

GEREKLI ONCEKI PY:
 06_Python_Kodları/47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py
GEREKLI SONUC KLASORLERI: 47.4A ve 47.3B.
"""
from __future__ import annotations

import hashlib
import io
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
from torch.utils.data import IterableDataset, DataLoader

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
CODE = ROOT / '06_Python_Kodları'
OUT_ROOT = Path(os.environ.get('CESNET47_REPORT_ROOT',str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
ARCHIVE = Path(os.environ.get('CESNET47_ARCHIVE',str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
B_SOURCE = CODE/'47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py'
FIRST = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END = pd.Timestamp('2025-10-09T00:00:00Z')
N_TRAIN = 631
N_PRETEST = 731
NS_DAY = 86_400_000_000_000
H = 7
SEED = int(os.environ.get('CESNET47D_SEED','47404'))
EPOCHS = int(os.environ.get('CESNET47D_EPOCHS','8'))
K = int(os.environ.get('CESNET47D_K','64'))
BATCH = int(os.environ.get('CESNET47D_BATCH','64'))
HIDDEN = int(os.environ.get('CESNET47D_HIDDEN','32'))
LR = float(os.environ.get('CESNET47D_LR','0.001'))


def check(test,msg):
    if not bool(test): raise RuntimeError(msg)


def find_latest(prefix,required):
    items=sorted([d for d in OUT_ROOT.glob(prefix+'*')
                 if d.is_dir() and all((d/p).is_file() for p in required)])
    check(items,'Gerekli kaynak klasoru bulunamadi: '+prefix)
    return items[-1]


def read_protocol():
    adir=(Path(os.environ['CESNET47D_A_DIR']) if os.environ.get('CESNET47D_A_DIR')
          else find_latest('47_04A_TEK_TAU_ORTAK_MASKE_',
              ['47_04A_Ozet.json','47_04A_Ilk_Yil_Kurum_Kohortu.tsv','47_04A_Ortak_Uygun_Kurum_Haftalar.tsv']))
    bdir=(Path(os.environ['CESNET47D_B_DIR']) if os.environ.get('CESNET47D_B_DIR')
          else find_latest('47_03B_YEREL_GLOBAL_MIMARI_',
              ['47_03B_Protokol.json','47_03B_Kurum_Olcek_Egitim_Scaler.tsv']))
    summ=json.loads((adir/'47_04A_Ozet.json').read_text(encoding='utf8'))
    check(summ.get('kohort')==270 and summ.get('ortak_maske_uygun_kurum_hafta')==1484,
          '47.4A sabit kohort ve maske bozulmus')
    check(summ.get('test_donemi_n_flows_analiz_edildi') is False,'47.4A test kuralı bilinmiyor')
    cohort=pd.read_csv(adir/'47_04A_Ilk_Yil_Kurum_Kohortu.tsv',sep='\t',encoding='utf-8-sig')
    flag=cohort['uc_olcek_ilk_yil_enaz_90_yuzde_kapsam'].astype(str).str.lower().isin(['true','1','1.0'])
    ids=sorted(cohort.loc[flag,'kurum_id'].astype(int).unique().tolist())
    check(len(ids)==270,'47.4A kohort 270 degil')
    mask=pd.read_csv(adir/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv',sep='\t',encoding='utf-8-sig')
    check(len(mask)==1484 and {'kurum_id','tau_utc','ortak_maske'}.issubset(mask.columns),'Ortak maske kolon/sayi hatasi')
    mask['tau_utc']=pd.to_datetime(mask['tau_utc'],utc=True)
    check(mask['ortak_maske'].astype(str).str.lower().isin(['true','1']).all(),'Uygun olmayan maske satiri')
    check(mask[['kurum_id','tau_utc']].drop_duplicates().shape[0]==len(mask),'Maske tekrari')
    check(set(mask['kurum_id'].astype(int)).issubset(set(ids)),'Kohort disi maskede kurum')
    check(((mask.tau_utc >=TRAIN_END)&(mask.tau_utc+pd.Timedelta(days=H)<=VALID_END)&
          (mask.tau_utc.dt.weekday==0)&(mask.tau_utc.dt.hour==0)).all(),'Maske tarihi gecersiz')
    bproto=json.loads((bdir/'47_03B_Protokol.json').read_text(encoding='utf8'))
    check(int(bproto.get('kohort',0))==270,'47.3B kohort sorunu')
    scalers=pd.read_csv(bdir/'47_03B_Kurum_Olcek_Egitim_Scaler.tsv',sep='\t',encoding='utf-8-sig')
    daily=scalers.loc[scalers.olcek=='1_day'].copy()
    check(len(daily)==270 and daily.kurum_id.nunique()==270,'47.3B gunluk scaler sayisi bozuk')
    params={int(r.kurum_id):{'log_mean_train':float(r.log_mean_train),
                             'log_std_train':float(r.log_std_train)} for r in daily.itertuples()}
    check(set(params)==set(ids),'47.3B scaler ve 47.4A kohort farkli')
    profile=pd.read_csv(bdir/'47_03B_Kurum_Train_Trafik_Profilleri.tsv',sep='\t',encoding='utf-8-sig')
    check(len(profile)==270,'47.3B profil sayisi bozuk')
    return adir,bdir,ids,mask,params,profile


def load_matched_ridge_reference():
    """270 kurumluk gerçek 47.4B çıktısını bul; aynı MASE paydalarını kullan."""
    candidates=sorted((p for p in OUT_ROOT.glob('47_04B_RIDGE_PILOT_*')
                       if p.is_dir() and (p/'47_04B_Egitim_Kayitlari.tsv').is_file()
                       and (p/'47_04B_Gunluk_Tahminler.tsv').is_file()),reverse=True)
    for directory in candidates:
        if directory.name != "47_04B_RIDGE_PILOT_20261114T021438_189254Z":continue
        tr=pd.read_csv(directory/'47_04B_Egitim_Kayitlari.tsv',sep='\t',encoding='utf-8-sig')
        if len(tr)!=810 or tr.kurum_id.nunique()!=270:continue
        day=tr.loc[tr.olcek=='1_day', ['kurum_id','MASE_gun_egitim_payda','MASE_hafta_egitim_payda']]
        if len(day)!=270 or day.kurum_id.nunique()!=270:continue
        daily=pd.read_csv(directory/'47_04B_Gunluk_Tahminler.tsv',sep='\t',encoding='utf-8-sig')
        ref=daily.loc[(daily.olcek=='1_day') & (daily.model=='Naive_7'),
             ['kurum_id','tau_utc','gun_ufku','gercek_gunluk_n_flows','tahmin_gunluk_n_flows']].copy()
        if len(ref)!=1484*7:continue
        ref['tau_utc']=pd.to_datetime(ref['tau_utc'],utc=True)
        return directory,day.set_index('kurum_id').to_dict('index'),ref
    raise RuntimeError('47.4B tam 270 kurumlu eğitim kayıtları bulunamadı; MASE/payda karşılaştırması güvenli değil.')

def read_daily_pretest(stream,axis):
    """Test n_flows değerlerini numerik çevirmeden once zaman filtresi."""
    tab=pd.read_csv(io.BytesIO(stream.read()),usecols=['id_time','n_flows'],dtype=str)
    index=pd.to_numeric(tab['id_time'],errors='coerce').to_numpy(dtype=float)
    good=np.isfinite(index)&(index>=0)&(index<len(axis))&(index==np.floor(index))
    idx=index[good].astype(np.int64)
    days=axis.asi8[idx]//NS_DAY - FIRST.value//NS_DAY
    inside=(days>=0)&(days<N_PRETEST)
    days=days[inside].astype(np.int64)
    # n_flows values from 2025-10-09 onward never pass the filter.
    raw=tab.loc[good,'n_flows'].to_numpy()[inside]
    val=pd.to_numeric(pd.Series(raw),errors='coerce').to_numpy(dtype=np.float64)
    duplicate=pd.Index(days).duplicated(keep=False)
    valid=np.isfinite(val)&(val>=0)&(val==np.floor(val))&(val<=9e15)&(~duplicate)
    dense=np.full(N_PRETEST,np.nan,dtype=np.float64)
    dense[days[valid]]=val[valid]
    return dense


def train_taus(raw):
    """Train'de [tau-7,tau) input ve [tau,tau+7) target TAM olmali."""
    finite=np.isfinite(raw[:N_TRAIN])
    bad=np.r_[0,np.cumsum((~finite).astype(np.int64))]
    idx=np.arange(H,N_TRAIN-H+1,dtype=np.int64)
    return idx[(bad[idx+H]-bad[idx-H])==0]


def scale(z,params):
    return (np.log1p(z)-params['log_mean_train'])/params['log_std_train']


def inverse(yhat,params,cap):
    log=np.asarray(yhat,dtype=np.float64)*params['log_std_train']+params['log_mean_train']
    return np.expm1(np.clip(log,0.,np.log1p(cap)))


class Balanced7Days(IterableDataset):
    def __init__(self,data,k,seed):self.data=data;self.k=k;self.seed=seed
    def __iter__(self):
        check(torch.utils.data.get_worker_info() is None,'0 worker zorunlu')
        rng=np.random.default_rng(self.seed)
        ids=np.repeat(np.asarray(sorted(self.data),dtype=np.int64),self.k)
        rng.shuffle(ids)
        for iid in ids:
            d=self.data[int(iid)]; ts=d['train_taus'];tau=int(ts[rng.integers(len(ts))]);raw=d['raw']
            x=raw[tau-H:tau];y=raw[tau:tau+H]
            check(len(x)==len(y)==H and np.isfinite(x).all() and np.isfinite(y).all(),'Train NaN/gecmis')
            check(tau+H<=N_TRAIN,'Egitimde gelecek dogrulama hedefine ulasildi')
            params=d['params']
            X=scale(x,params).astype(np.float32);Y=scale(y,params).astype(np.float32)
            check(np.isfinite(X).all() and np.isfinite(Y).all(),'Train scaler NaN')
            yield {'x':torch.from_numpy(X[:,None].copy()),'y':torch.from_numpy(Y.copy()),
                   'kurum_id':int(iid),'tau_train':tau}


class GlobalDirect7(nn.Module):
    def __init__(self,kind,hidden):
        super().__init__()
        check(kind in ('LSTM','GRU'),'RNN turu tanimsiz')
        self.rnn=(nn.LSTM(1,hidden,batch_first=True) if kind=='LSTM'
                  else nn.GRU(1,hidden,batch_first=True))
        self.fc=nn.Linear(hidden,H)
    def forward(self,x):
        seq,_=self.rnn(x)
        return self.fc(seq[:,-1,:])


def mase_scale(y):
    ok=np.isfinite(y[H:])&np.isfinite(y[:-H]);dif=np.abs(y[H:][ok]-y[:-H][ok])
    day=float(np.mean(dif)) if dif.size and float(np.mean(dif))>0 else np.nan
    weeks=np.asarray([np.sum(y[j:j+H]) if np.isfinite(y[j:j+H]).all() else np.nan
                       for j in range(0,len(y)-H+1,H)],dtype=float)
    both=np.isfinite(weeks[1:])&np.isfinite(weeks[:-1]);difw=np.abs(weeks[1:][both]-weeks[:-1][both])
    week=float(np.mean(difw)) if difw.size and float(np.mean(difw))>0 else np.nan
    return day,week


def compute_metrics(real,pred,denom):
    a=np.asarray(real,dtype=float);b=np.asarray(pred,dtype=float)
    check(a.size>0 and a.size==b.size and np.isfinite(a).all() and np.isfinite(b).all(),'Metrik bozuk')
    e=np.abs(a-b);d=np.abs(a)+np.abs(b)
    return {'SMAPE_yuzde':float(np.mean(np.divide(200*e,d,out=np.zeros_like(e),where=d>0))),
            'MAE':float(np.mean(e)),
            'RMSE':float(np.sqrt(np.mean((a-b)**2))),
            'WAPE_yuzde':float(100*e.sum()/np.abs(a).sum()) if np.abs(a).sum()>0 else np.nan,
            'R2':float(1-np.sum((a-b)**2)/np.sum((a-a.mean())**2)) if a.size>=2 and np.var(a)>0 else np.nan,
            'MASE':float(np.mean(e)/denom) if np.isfinite(denom) and denom>0 else np.nan}


def self_test():
    # Train/validation day axis remains unchanged in forward / inverse.
    rng=np.random.default_rng(11);p={'log_mean_train':2.,'log_std_train':1.1}
    z=np.arange(10,31,dtype=float);q=inverse(scale(z,p),p,1e9)
    check(np.allclose(z,q,atol=1e-5),'Inverse yanlis')
    a=np.arange(N_PRETEST,dtype=float)+4.
    a[100]=np.nan
    ix=train_taus(a)
    check(93 in ix and 94 not in ix and 107 not in ix and 108 in ix,'Eksik pencere filtresi hatali')
    # Mask a future week and assert input is unchanged by future modifications.
    tau=638;x=a[tau-H:tau].copy();a[tau:tau+H]=999999.
    check(np.array_equal(x,a[tau-H:tau]),'Gelecek hedef girdiyle karisti')
    toy={k:{'raw':np.arange(N_PRETEST,dtype=float)+k+1,'params':p,
            'train_taus':np.arange(7,620)} for k in (1,2,3)}
    ds=Balanced7Days(toy,2,9)
    batches=list(DataLoader(ds,batch_size=3,num_workers=0)); ids=[]
    for batch in batches:
        check(batch['x'].shape==(3,7,1) and batch['y'].shape==(3,7),'Tensor boyutu yanlis')
        ids+=batch['kurum_id'].tolist()
    check(sorted(ids)==[1,1,2,2,3,3],'Dengeli örnekleme bozuk')
    for kind in ('LSTM','GRU'):
        m=GlobalDirect7(kind,8);xx=batches[0]['x'];yy=batches[0]['y'];yp=m(xx)
        loss=nn.functional.smooth_l1_loss(yp,yy);loss.backward()
        check(yp.shape==(3,7) and torch.isfinite(loss).item(),'RNN/GPU shape/loss bozuk')
    print('47.4D SELF TEST OK: DIRECT-7 X/y, train-only kesim, kurum dengesi, NaN, inverse, LSTM/GRU backprop.')


def main():
    if os.environ.get('CESNET47D_SELF_TEST','0')=='1':return self_test()
    check(torch.cuda.is_available(),'GPU gerekli: Colab > Calisma zamani > GPU (NVIDIA L4/T4).')
    check(1<=EPOCHS<=40 and 1<=K<=2048 and 1<=BATCH<=512 and 4<=HIDDEN<=512 and 0<LR<1,
          'Egitim parametresi gecersiz')
    check(ARCHIVE.is_file() and B_SOURCE.is_file(),'Arsiv veya 47.3B Python kodu eksik')
    adir,bdir,cohort,mask,pars,profiles=read_protocol()
    ridge_dir,ridge_denominators,ridge_naive=load_matched_ridge_reference()
    print('47.4B tam Ridge referans:',ridge_dir)
    bmod=runpy.run_path(str(B_SOURCE))
    torch.manual_seed(SEED);np.random.seed(SEED);torch.cuda.manual_seed_all(SEED)
    print('='*86)
    print('CESNET TS26 | 47.4X-D | GLOBAL LSTM/GRU DIRECT 7 GUNLUK TAHMIN PILOTU')
    print('YALNIZ 1_day | Resmi validation maskesi | TRAIN 631 gun | HISTORICAL TEST OKUNMAZ')
    print('GPU:',torch.cuda.get_device_name(0),'| epoch:',EPOCHS,'| K/kurum:',K,'| batch:',BATCH)
    print('47.4A:',adir);print('47.3B:',bdir);print('Maske:',len(mask),'| kohort:',len(cohort))
    axes=bmod['read_axes']();axis=axes['1_day']
    data={};seen=set()
    with tarfile.open(ARCHIVE,'r|gz') as ar:
        for entry in ar:
            if not entry.isfile():continue
            nm=entry.name.replace('\\','/').lstrip('./')
            if not nm.startswith('institutions/agg_1_day/') or not nm.endswith('.csv'):continue
            sid=nm.rsplit('/',1)[-1][:-4]
            if not sid.isdecimal():continue
            iid=int(sid)
            if iid not in pars:continue
            check(iid not in seen,'Tekrarlanan kurum verisi '+str(iid));seen.add(iid)
            with ar.extractfile(entry) as f:raw=read_daily_pretest(f,axis)
            check(len(raw)==N_PRETEST,'Pretest uzunluk tutarsiz')
            q=bmod['fit_log_zscore'](raw[:N_TRAIN][np.isfinite(raw[:N_TRAIN])])
            for key in ('log_mean_train','log_std_train'):
                check(np.isclose(float(q[key]),pars[iid][key],atol=1e-8,rtol=1e-8),
                      f'Scaler 47.3B kaynak ile tutarsiz: {iid}/{key}')
            taus=train_taus(raw)
            den_day,den_week=mase_scale(raw[:N_TRAIN])
            # 47.4B, MASE training denominator for common-complete 3-scale days.
            # Use the SAME reference denominator for interpretable comparison.
            den_day=float(ridge_denominators[iid]['MASE_gun_egitim_payda'])
            den_week=float(ridge_denominators[iid]['MASE_hafta_egitim_payda'])
            data[iid]={'raw':raw,'train_taus':taus,'params':pars[iid],
                       'cap':max(1.,5.*float(np.nanmax(raw[:N_TRAIN]))),
                       'den_day':den_day,'den_week':den_week}
            if len(seen)%90==0:print('  Kurum okundu:',len(seen))
    check(len(data)==len(cohort)==270,'270 gunluk kurum verisi eksik')
    eligible={iid:d for iid,d in data.items() if d['train_taus'].size}
    print('Train direct 7 tahmine uygun kurum:',len(eligible),'| olmayan:',sorted(set(cohort)-set(eligible)))
    check(len(eligible)==270,'47D original training eligibility changed')
    expected=set(json.loads(Path(os.environ['CESNET47X_IDS']).read_text(encoding='utf8')))
    check(expected==set(eligible)-{281} and len(expected)==269 and 281 not in set(mask.kurum_id),'47X cohort mismatch')
    eligible={i:d for i,d in eligible.items() if i in expected}
    print('47.4X D: common 269 training institutions; ID 281 excluded; validation unchanged')

    mask=mask.sort_values(['tau_utc','kurum_id']).reset_index(drop=True)
    validation=[]
    for r in mask.itertuples(index=False):
        iid=int(r.kurum_id)
        tau=int((r.tau_utc-FIRST)/pd.Timedelta(days=1))
        check(tau>=N_TRAIN and tau+H<=N_PRETEST,'Tau sure disi')
        d=data[iid]
        x=d['raw'][tau-H:tau];y=d['raw'][tau:tau+H]
        check(len(x)==len(y)==H and np.isfinite(x).all() and np.isfinite(y).all(),
              f'47.4A maskesi 1_day tam geçmiş/hedef ile uyusmuyor: {iid},{r.tau_utc}')
        check(iid in eligible,'Validation kurumu train direct horizon icin egitilemiyor: '+str(iid))
        validation.append({'kurum_id':iid,'tau_utc':r.tau_utc,'tau':tau,'x':x,'y':y,
                          'params':d['params'],'cap':d['cap']})
    check(len(validation)==1484,'Validasyon maskesi kaybi')
    print('Ortak validation kurum-hafta:',len(validation),'| kurum:',len(set(a['kurum_id'] for a in validation)))
    check(len(set(a['kurum_id'] for a in validation))==255,'255 uygun kurum degil')
    out=Path(os.environ['CESNET47X_RUN'])/'D_common269'
    out.mkdir(parents=True,exist_ok=False)
    dev=torch.device('cuda')
    train_hist=[];daily=[];weekly=[];time_stats=[]
    # Separate deterministic baseline; next 7 days are NOT input to it.
    for a in validation:
        week_true=float(np.sum(a['y']))
        weekly.append({'olcek':'1_day','model':'Naive_7','kurum_id':a['kurum_id'],
                       'tau_utc':str(a['tau_utc']),'gercek_haftalik_n_flows':week_true,
                       'tahmin_haftalik_n_flows':float(np.sum(a['x'])),
                       'MASE_hafta_egitim_payda':data[a['kurum_id']]['den_week']})
        for dd in range(H):
            daily.append({'olcek':'1_day','model':'Naive_7','kurum_id':a['kurum_id'],
                          'tau_utc':str(a['tau_utc']),'gun_ileri':dd+1,
                          'hedef_tarih_utc':str(a['tau_utc']+pd.Timedelta(days=dd)),
                          'gercek_gunluk_n_flows':float(a['y'][dd]),
                          'tahmin_gunluk_n_flows':float(a['x'][dd]),
                          'MASE_gun_egitim_payda':data[a['kurum_id']]['den_day']})
    # Exact Naive-7 ground-truth and forecast parity with the earlier full 47.4B.
    naive_ours=pd.DataFrame(daily)
    naive_ours['tau_utc']=pd.to_datetime(naive_ours['tau_utc'],utc=True)
    merged=naive_ours.merge(ridge_naive,left_on=['kurum_id','tau_utc','gun_ileri'],
        right_on=['kurum_id','tau_utc','gun_ufku'],validate='one_to_one',suffixes=('_ours','_47B'))
    check(len(merged)==1484*H,'Naive 47.4B ile anahtarlar tutarsiz')
    for col in ('gercek_gunluk_n_flows','tahmin_gunluk_n_flows'):
        check(np.allclose(merged[col+'_ours'],merged[col+'_47B'],atol=1e-5,rtol=1e-12),
              f'47.4B Naive-7 {col} tutarsiz')
    print('47.4B Naive-7 gercek/hedef dogrulandi:',len(merged),'gun-kurum kaydi')
    for ki,kind in enumerate(('LSTM','GRU')):
        torch.manual_seed(SEED+ki);torch.cuda.manual_seed_all(SEED+ki)
        model=GlobalDirect7(kind,HIDDEN).to(dev)
        optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
        torch.cuda.reset_peak_memory_stats()
        begin=time.perf_counter()
        for epoch in range(1,EPOCHS+1):
            dl=DataLoader(Balanced7Days(eligible,K,SEED+epoch*1009),batch_size=BATCH,
                          num_workers=0,pin_memory=True)
            model.train();total=0;totloss=0.;by_inst=defaultdict(int)
            for batch in dl:
                X=batch['x'].to(dev,non_blocking=True);Y=batch['y'].to(dev,non_blocking=True)
                check(X.shape[1:]==(H,1) and Y.shape[1:]==(H,), 'Batch sekli yanlis')
                optimizer.zero_grad(set_to_none=True)
                Yp=model(X);loss=nn.functional.smooth_l1_loss(Yp,Y)
                check(bool(torch.isfinite(loss).item()),'Egitim loss NaN')
                loss.backward();gn=nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.)
                check(bool(torch.isfinite(gn).item()),'Gradient NaN')
                optimizer.step()
                n=X.shape[0];total+=n;totloss+=float(loss.item())*n
                for iid in batch['kurum_id'].tolist():by_inst[int(iid)]+=1
            check(total==K*len(eligible) and all(by_inst[iid]==K for iid in eligible),'Kurum basina K farkli')
            train_hist.append({'olcek':'1_day','model':kind,'epoch':epoch,'train_loss':totloss/total,
                               'train_sample':total,'train_institution':len(eligible),'K_each':K})
            pd.DataFrame(train_hist).to_csv(out/'47_04D_Epoch_Train_Loss.tsv',sep='\t',index=False,encoding='utf-8-sig')
            torch.save({'model_state':model.state_dict(),'optimizer_state':optimizer.state_dict(),'epoch':epoch,'seed':SEED+ki},out/f'47_04D_{kind}_Checkpoint.pt')
            print(f'  1_day {kind} epoch {epoch}/{EPOCHS}: train normalized SmoothL1={totloss/total:.6f}, n={total}')
        sec=time.perf_counter()-begin
        time_stats.append({'olcek':'1_day','model':kind,'egitim_saniye':sec,
                           'parametre_sayisi':sum(p.numel() for p in model.parameters()),
                           'gpu_peak_alloc_MB':torch.cuda.max_memory_allocated(dev)/2**20,
                           'checkpoint_kaydedildi':True})
        model.eval()
        with torch.inference_mode():
            for start in range(0,len(validation),BATCH*4):
                chunk=validation[start:start+BATCH*4]
                x_norm=np.stack([scale(a['x'],a['params']) for a in chunk]).astype(np.float32)
                pred_z=model(torch.from_numpy(x_norm[:,:,None]).to(dev)).cpu().numpy()
                check(pred_z.shape==(len(chunk),H) and np.isfinite(pred_z).all(),'Tahmin sekli/NaN')
                for a,z in zip(chunk,pred_z):
                    forecast=inverse(z,a['params'],a['cap'])
                    check(np.isfinite(forecast).all() and (forecast>=0).all(),'Ters tahminde NaN/negatif')
                    weekly.append({'olcek':'1_day','model':kind,'kurum_id':a['kurum_id'],
                                  'tau_utc':str(a['tau_utc']),
                                  'gercek_haftalik_n_flows':float(np.sum(a['y'])),
                                  'tahmin_haftalik_n_flows':float(np.sum(forecast)),
                                  'MASE_hafta_egitim_payda':data[a['kurum_id']]['den_week']})
                    for dd in range(H):
                        daily.append({'olcek':'1_day','model':kind,'kurum_id':a['kurum_id'],
                                      'tau_utc':str(a['tau_utc']),'gun_ileri':dd+1,
                                      'hedef_tarih_utc':str(a['tau_utc']+pd.Timedelta(days=dd)),
                                      'gercek_gunluk_n_flows':float(a['y'][dd]),
                                      'tahmin_gunluk_n_flows':float(forecast[dd]),
                                      'MASE_gun_egitim_payda':data[a['kurum_id']]['den_day']})
        # Pilot weights deliberately not stored; short rerun possible.
        del model,optimizer
        torch.cuda.empty_cache()
    dd=pd.DataFrame(daily);ww=pd.DataFrame(weekly)
    check(len(dd)==3*1484*H and len(ww)==3*1484,'Hedef/pred satirlari eksik')
    for tab,cols in [(dd,['kurum_id','tau_utc','gun_ileri']),(ww,['kurum_id','tau_utc'])]:
        check(tab.groupby(cols)['model'].nunique().eq(3).all(),'Modeller ortak ornekleri paylasmiyor')
        check(tab.groupby(cols)[('gercek_gunluk_n_flows' if 'gun_ileri' in cols else 'gercek_haftalik_n_flows')].nunique().eq(1).all(),
              'Farkli modeller farkli gerceklerle karsilastiriliyor')
    # Exact weekly equality with sum of seven direct daily forecasts.
    sums=dd.groupby(['kurum_id','tau_utc','model'])['tahmin_gunluk_n_flows'].sum()
    w_idx=ww.set_index(['kurum_id','tau_utc','model'])
    check(np.allclose(sums.loc[w_idx.index].to_numpy(),w_idx['tahmin_haftalik_n_flows'].to_numpy(),rtol=1e-10,atol=1e-5),
          'Yedi gun toplamindan haftalik tahmine gecis tutarsiz')
    score=[]
    for target,tab,actual,predict,denom in [
        ('GUN',dd,'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda'),
        ('HAFTA',ww,'gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda')]:
        for (iid,kind),g in tab.groupby(['kurum_id','model'],sort=True):
            d=float(g[denom].iloc[0]);score.append({'hedef':target,'olcek':'1_day',
                 'kurum_id':int(iid),'model':kind,'n_hedef':len(g),
                 **compute_metrics(g[actual].to_numpy(),g[predict].to_numpy(),d)})
    scores=pd.DataFrame(score)
    macro=scores.groupby(['hedef','olcek','model'],as_index=False).agg(
        n_kurum=('kurum_id','nunique'),makro_SMAPE=('SMAPE_yuzde','mean'),
        makro_MAE=('MAE','mean'),makro_RMSE=('RMSE','mean'),
        makro_WAPE=('WAPE_yuzde','mean'),medyan_MAE=('MAE','median'),
        makro_MASE=('MASE','mean'),makro_R2=('R2','mean'),medyan_R2=('R2','median'))
    # Paired weekly and daily wins against same Naive_7 institution.
    naive=scores.loc[scores.model=='Naive_7',['hedef','kurum_id','MAE']].rename(columns={'MAE':'naive_MAE'})
    cmp=scores.merge(naive,on=['hedef','kurum_id'],how='left',validate='many_to_one')
    wins=pd.DataFrame([{'hedef':target,'model':kind,'n_kurum':len(g),
          'naive_MAE_kazanan_kurum':int((g.MAE<g.naive_MAE).sum()),
          'naive_MAE_berabere':int(np.isclose(g.MAE,g.naive_MAE,rtol=0,atol=1e-8).sum())}
          for (target,kind),g in cmp.loc[cmp.model!='Naive_7'].groupby(['hedef','model'])])
    # Profiles may overlap; report each flag independently.
    flags=['profil_eksik_gozlem_yuksek','profil_dusuk_varyans','profil_yuksek_varyans',
           'profil_gercek_sifir_sik']
    prof=profiles[['kurum_id']+[c for c in flags if c in profiles.columns]].copy()
    joined=scores.merge(prof,on='kurum_id',validate='many_to_one',how='left')
    segments=[]
    for flag in flags:
        if flag not in joined:continue
        v=joined[flag].astype(str).str.lower().isin(['true','1','1.0'])
        for (target,kind),g in joined.loc[v].groupby(['hedef','model']):
            segments.append({'profil':flag,'hedef':target,'model':kind,
                             'n_kurum':len(g),'medyan_MAE':g.MAE.median(),
                             'medyan_SMAPE':g.SMAPE_yuzde.median(),
                             'makro_MAE':g.MAE.mean()})
    outputs={
      '47_04D_Gunluk_Tahminler.tsv':dd,
      '47_04D_Haftalik_Tahminler.tsv':ww,
      '47_04D_Kurum_Bazli_Metrikler.tsv':scores,
      '47_04D_Makro_Metrikler.tsv':macro,
      '47_04D_Naive_Kurum_Galibiyetleri.tsv':wins,
      '47_04D_Egitim_Timing.tsv':pd.DataFrame(time_stats),
      '47_04D_Kurum_Profili_Ozet.tsv':pd.DataFrame(segments),
    }
    for fname,df in outputs.items():
        df.to_csv(out/fname,sep='\t',index=False,encoding='utf-8-sig',float_format='%.10g')
        print('  Kaydedildi:',fname,'|',len(df),'satir')
    config={'deney':'47.4X-D','training_ids':sorted(eligible),'excluded_training_ids':[281],'tip':'Exploratory end-to-end direct 7-day GLOBAL 1_day pilot',
      'train_start_inclusive':str(FIRST),'train_end_exclusive':str(TRAIN_END),
      'validation_end_exclusive':str(VALID_END),'test_values_processed':False,
      'scale':'1_day','models':['LSTM','GRU'],'direct_seven_daily_outputs':True,
      'recursive':False,'cohort':len(cohort),'eligible_direct_train_institutions':len(eligible),
      'valid_institution_weeks':len(validation),'unique_validation_institutions':255,
      'train_scalers_only':True,'target_values_not_inputs':True,
      'sample_count_equal_per_institution_per_epoch':True,
      'epochs':EPOCHS,'samples_per_institution_per_epoch':K,'batch':BATCH,
      'hidden':HIDDEN,'lr':LR,'seed':SEED,'device':torch.cuda.get_device_name(0),
      'source_47_04A':str(adir),'source_47_03B':str(bdir),'source_47_04B':str(ridge_dir),
      'checkpoint_saved':True,'note':[
       'Ilk 47.4D sonuçlari KESIN NIHAI MODEL siralamasi degildir.',
       'Ridge recursive; bu global model doğrudan 7 gunluk: fark globaliteye ait olarak yorumlanamaz.',
       '47.4A maske ve doğrulama haftalari 47.4B ile ayni, fakat metot farklidir.',
       'Tarihsel test verisi onceki denemelerde incelenmiştir: kor bagimsiz test iddiasi yok.']}
    (out/'47_04D_Protokol_ve_Sinirlar.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf8')
    print('\n=== 47.4D GERCEK DOGRULAMA PILOTU (1_day, global direkt 7 gun) ===')
    print(macro.to_string(index=False))
    print('\nNaive-7 kurum galibiyet sayilari:');print(wins.to_string(index=False))
    print('\nKayit klasoru:',out)
    print('47X: checkpoints saved; automatic resume not supported.')
    print('BITTI: ILK ORTAK 7 GUNLUK DOGRULAMA PILOTU; tarihsel test n_flows okunmadi.')

if __name__=='__main__':main()
