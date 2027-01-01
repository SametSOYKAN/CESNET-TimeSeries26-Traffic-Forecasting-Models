# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 / 47.4U -- 10-minute input, GLOBAL LSTM/GRU direct 7-day GPU fixed budget.

v1.0: reuse the successful 47.4T v1.2 data and training pipeline; audit the known 269 eligible institutions.
270 candidate institutions remain; zero-window institutes never enter sampling.
Optional CPU audit; fixed budget requires the verified reduced cohort and explicit opt-in.
FIXED BUDGET (8 epochs, 64 train windows / eligible institute / epoch).
Fresh initialization; no checkpoint is loaded. Per-institution budget follows 47.4D/S.
Inference protocol: 1008 observed 10-minute values -> 7 FUTURE daily n_flows totals.
The forecast target remains daily and identical to prior 47.4D (1_day input)
and local 47.4O comparisons; input resolution and eligible training cohort differ.
Training selection is based ONLY on [2023-10-09, 2025-07-01) UTC.
Validation common 47.4A mask is never used in training or fitting normalization.
Target values on or after 2025-10-09 are never converted numerically.
Global weights shared across institutions. Per-institution equal-K sampling.

Requires 47_04D_Global_LSTM_GRU_Gunluk_Direkt_7Gun_Pilot.py and
47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py in 06_Python_Kodları.
For separate 47.4B and 47.4A artifacts the tool reads prior Google Drive outputs.
GPU REQUIRED (NVIDIA T4/L4). CESNET47U_SELF_TEST=1 tests without GPU/data.
"""
from __future__ import annotations
import hashlib, io, json, os, runpy, tarfile, time
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
CODE=ROOT/'06_Python_Kodları'
D_SOURCE=Path(os.getenv('CESNET47U_D_SOURCE',str(CODE/'47_04D_Global_LSTM_GRU_Gunluk_Direkt_7Gun_Pilot.py')))
B_SOURCE=Path(os.getenv('CESNET47U_B_SOURCE',str(CODE/'47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py')))
ARCHIVE=Path(os.getenv('CESNET47_ARCHIVE',str(ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz')))
OUT_ROOT=Path(os.getenv('CESNET47_REPORT_ROOT',str(ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
FIRST=pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END=pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END=pd.Timestamp('2025-10-09T00:00:00Z')
H=7;PER=144;SEQ=H*PER;N_TRAIN=631;N_PRETEST=731
NS_SLOT=600_000_000_000
EPOCHS=int(os.environ.get('CESNET47U_EPOCHS','8'))
K=int(os.environ.get('CESNET47U_K','64'))
BATCH=int(os.environ.get('CESNET47U_BATCH','64'))
HIDDEN=int(os.environ.get('CESNET47U_HIDDEN','32'))
LR=float(os.environ.get('CESNET47U_LR','0.001'))
SEED=int(os.environ.get('CESNET47U_SEED','47404'))
AUDIT_ONLY=os.getenv('CESNET47U_AUDIT_ONLY','0')=='1'
ALLOW_FEWER=os.getenv('CESNET47U_ALLOW_FEWER','0')=='1' 


def check(cond,reason):
    if not bool(cond):raise RuntimeError(reason)


def inspect_axis(axis, scale):
    """Preserve source timestamps and IDs; align by UTC slots, not first row."""
    check(isinstance(axis,pd.DatetimeIndex) and len(axis)>0 and axis.tz is not None,
          f'Invalid timezone-aware axis: {scale}')
    axis=axis.tz_convert('UTC').as_unit('ns')
    check(axis.notna().all() and axis.is_monotonic_increasing and axis.is_unique,
          f'Invalid UTC ordering / duplicate timestamp: {scale}')
    # The grid is fixed by FIRST, not by the first timestamp in the archive.
    # Missing slots remain NaN. Timestamp phases and multiple rows per slot
    # are handled by the same slot rule as 47.3B and 47.4B.
    ns=NS_SLOT if scale=='10_minutes' else 86_400_000_000_000
    slots=axis.asi8//ns - FIRST.value//ns
    nslots=N_PRETEST*(PER if scale=='10_minutes' else 1)
    train_slots=N_TRAIN*(PER if scale=='10_minutes' else 1)
    check(np.any((slots>=0)&(slots<train_slots)),f'No training slots: {scale}')
    check(np.any((slots>=train_slots)&(slots<nslots)),f'No validation slots: {scale}')
    print(f'  UTC axis {scale}: first={axis[0]} | last={axis[-1]} | first_slot={slots[0]} | phase_first_ns={axis.asi8[0]%ns}')
    return axis


def read_10min_pretest(stream,axis):
    """Drop test rows by timestamp BEFORE numeric conversion of n_flows."""
    raw=pd.read_csv(io.BytesIO(stream.read()),usecols=['id_time','n_flows'],dtype=str)
    code=pd.to_numeric(raw.id_time,errors='coerce').to_numpy(float)
    ok=np.isfinite(code)&(code>=0)&(code<len(axis))&(code==np.floor(code))
    valid_idx=code[ok].astype(np.int64)
    slot=axis.as_unit('ns').asi8[valid_idx]//NS_SLOT - FIRST.value//NS_SLOT
    is_pretest=(slot>=0)&(slot<N_PRETEST*PER)
    slot=slot[is_pretest].astype(np.int64)
    # The original raw target column from outside pretest is NOT numerically parsed.
    val=pd.to_numeric(pd.Series(raw.loc[ok,'n_flows'].to_numpy()[is_pretest]),errors='coerce').to_numpy(float)
    duplicate=pd.Index(slot).duplicated(keep=False)
    good=np.isfinite(val)&(val>=0)&(val==np.floor(val))&(val<=9e15)&(~duplicate)
    a=np.full(N_PRETEST*PER,np.nan,dtype=np.float64)
    a[slot[good]]=val[good]
    return a


def fit_10min_taus(tenmin,day):
    """Train-only daily starts with seven complete historical days and seven future days."""
    check(tenmin.shape==(N_PRETEST*PER,) and day.shape==(N_PRETEST,), 'Kurum zaman dizisi yanlış')
    bad_hour=np.r_[0,np.cumsum((~np.isfinite(tenmin[:N_TRAIN*PER])).astype(np.int64))]
    bad_day=np.r_[0,np.cumsum((~np.isfinite(day[:N_TRAIN])).astype(np.int64))]
    taus=np.arange(H,N_TRAIN-H+1,dtype=np.int32)
    hist_good=(bad_hour[taus*PER]-bad_hour[(taus-H)*PER]==0)
    future_good=(bad_day[taus+H]-bad_day[taus]==0)
    return taus[hist_good&future_good]



def eligibility_record(iid, tenmin, day, fit, validation_weeks):
    """Explain zero-window cases using train-only counts and mask metadata."""
    h=np.isfinite(tenmin[:N_TRAIN*PER]); y=np.isfinite(day[:N_TRAIN])
    cand=np.arange(H,N_TRAIN-H+1,dtype=np.int32)
    hh=np.r_[0,np.cumsum(~h,dtype=np.int64)]
    yy=np.r_[0,np.cumsum(~y,dtype=np.int64)]
    hist=(hh[cand*PER]-hh[(cand-H)*PER]==0)
    fut=(yy[cand+H]-yy[cand]==0)
    expected=cand[hist&fut]
    check(np.array_equal(fit,expected),f'Eligibility discrepancy {iid}')
    edges=np.flatnonzero(np.diff(np.r_[False,h,False]))
    maxrun=int(np.max(edges[1::2]-edges[::2])) if len(edges) else 0
    reason=('ELIGIBLE' if len(fit) else 'NO_COMPLETE_ALIGNED_HISTORY' if not hist.any()
            else 'NO_COMPLETE_DAILY_TARGET' if not fut.any() else 'NO_JOINT_HISTORY_TARGET')
    return dict(kurum_id=int(iid),train_10m_valid_slots=int(h.sum()),train_10m_total_slots=len(h),
        train_daily_valid_days=int(y.sum()),longest_10m_run_slots=maxrun,
        candidate_daily_starts=len(cand),complete_history_starts=int(hist.sum()),
        complete_future_starts=int(fut.sum()),direct7_windows=len(fit),
        first_train_tau_utc=str(FIRST+pd.Timedelta(days=int(fit[0]))) if len(fit) else '',
        last_train_tau_utc=str(FIRST+pd.Timedelta(days=int(fit[-1]))) if len(fit) else '',
        training_eligible=bool(len(fit)),reason=reason,validation_mask_weeks=int(validation_weeks))


def s_10min(x,params):
    return (np.log1p(np.asarray(x,float))-params['log_mean_train'])/params['log_std_train']


def s_daily(x,params):
    return (np.log1p(np.asarray(x,float))-params['log_mean_train'])/params['log_std_train']


def inverse_daily(z,params,cap):
    v=np.asarray(z,float)*params['log_std_train']+params['log_mean_train']
    return np.expm1(np.clip(v,0.,np.log1p(cap)))


class EqualInstitutionWindows(Dataset):
    def __init__(self,source,k,seed):
        self.data=source
        self.ids=sorted(source)
        rng=np.random.default_rng(seed)
        self.items=[]
        for iid in self.ids:
            taus=source[iid]['taus']
            check(len(taus),'Train window count zero '+str(iid))
            picked=taus[rng.integers(0,len(taus),size=k)]
            self.items.extend((iid,int(t)) for t in picked)
        rng.shuffle(self.items)
    def __len__(self):return len(self.items)
    def __getitem__(self,j):
        iid,tau=self.items[j];d=self.data[iid]
        x=d['tenmin'][(tau-H)*PER:tau*PER]
        y=d['day'][tau:tau+H]
        check(x.size==SEQ and y.size==H and np.isfinite(x).all() and np.isfinite(y).all(),
              f'Invalid train pair: {iid}/{tau}')
        return (torch.from_numpy(s_10min(x,d['tenmin_par']).astype(np.float32)[:,None].copy()),
                torch.from_numpy(s_daily(y,d['day_par']).astype(np.float32).copy()),
                int(iid))


class Direct7(nn.Module):
    def __init__(self,kind,hid):
        super().__init__()
        self.rnn=nn.LSTM(1,hid,batch_first=True) if kind=='LSTM' else nn.GRU(1,hid,batch_first=True)
        self.output=nn.Linear(hid,H)
    def forward(self,x):
        y,_=self.rnn(x)
        return self.output(y[:,-1,:])


def selftest():
    # Local no-file tests; no fabricated real study output.
    # Regression: non-midnight phase, pre-train row, duplicate slots,
    # missing slot, and an out-of-window target (must not be parsed).
    from unittest.mock import patch
    axis=pd.DatetimeIndex([
        FIRST-pd.Timedelta(minutes=10),
        FIRST+pd.Timedelta(seconds=3),
        FIRST+pd.Timedelta(minutes=10,seconds=3),
        FIRST+pd.Timedelta(minutes=30,seconds=3),
        FIRST+pd.Timedelta(minutes=30,seconds=5),
        TRAIN_END+pd.Timedelta(seconds=3),
        VALID_END+pd.Timedelta(seconds=3),
    ]).as_unit('us')
    axis=inspect_axis(axis,'10_minutes')
    actual_to_numeric=pd.to_numeric
    def guarded_to_numeric(arg,*args,**kwargs):
        check('DO_NOT_PARSE_TEST' not in np.asarray(arg,dtype=str).tolist(),
              'Test target passed to numeric conversion')
        return actual_to_numeric(arg,*args,**kwargs)
    payload=b'id_time,n_flows\n0,999\n1,10\n2,20\n3,30\n4,40\n5,50\n6,DO_NOT_PARSE_TEST\n'
    with patch.object(pd,'to_numeric',side_effect=guarded_to_numeric):
        aligned=read_10min_pretest(io.BytesIO(payload),axis)
    check(aligned[0]==10 and aligned[1]==20 and np.isnan(aligned[2:4]).all()
          and aligned[N_TRAIN*PER]==50 and np.isfinite(aligned).sum()==3,
          'UTC slot regression failed')
    # A raw axis starting after FIRST is allowed; earlier absent slots stay missing.
    late=inspect_axis(pd.DatetimeIndex([FIRST+pd.Timedelta(minutes=20,seconds=3),TRAIN_END]),'10_minutes')
    a=read_10min_pretest(io.BytesIO(b'id_time,n_flows\n0,77\n1,88\n'),late)
    check(np.isnan(a[:2]).all() and a[2]==77 and a[N_TRAIN*PER]==88,
          'Late axis start must not rebase the grid')
    r=np.random.default_rng(47)
    d=np.arange(N_PRETEST,dtype=float)+10
    h=np.arange(N_PRETEST*PER,dtype=float)/PER+10
    fit=fit_10min_taus(h,d)
    check(fit[0]==7 and fit[-1]==624 and len(fit)==618,'Train window boundary incorrect')
    h[PER*400]=np.nan
    fit2=fit_10min_taus(h,d)
    check(400 in fit2 and 401 not in fit2 and 407 not in fit2 and 408 in fit2,
          'Missing input window exclusion incorrect')
    hp={'log_mean_train':3.,'log_std_train':1.1}
    dp={'log_mean_train':4.,'log_std_train':0.7}
    xx=np.asarray([10.,40.,100.])
    check(np.allclose(inverse_daily(s_daily(xx,dp),dp,1000),xx), 'Daily inverse wrong')
    toy={i:{'tenmin':np.arange(N_PRETEST*PER,dtype=float)+i+1,
             'day':np.arange(N_PRETEST,dtype=float)+i+1,
             'taus':np.arange(7,625), 'tenmin_par':hp,'day_par':dp} for i in [10,20,30]}
    ds=EqualInstitutionWindows(toy,3,17)
    check(len(ds)==9, 'Equal institution sample wrong')
    count=defaultdict(int)
    for a,b,i in DataLoader(ds,batch_size=3,num_workers=0):
        check(a.shape==(3,1008,1) and b.shape==(3,7),'RNN tensor shapes wrong')
        for x in i.tolist():count[x]+=1
        for kind in ['LSTM','GRU']:
            model=Direct7(kind,8)
            res=model(a);loss=nn.functional.smooth_l1_loss(res,b)
            check(res.shape==(3,7) and torch.isfinite(loss).item(),'RNN output invalid')
            loss.backward()
    check(count=={10:3,20:3,30:3},'Equal sampling wrong')
    # A cohort member can have >90% observed slots but no complete 7-day input.
    interrupted=np.ones(N_PRETEST*PER);interrupted[::PER*6]=np.nan
    nofit=fit_10min_taus(interrupted,d)
    rr=eligibility_record(99,interrupted,d,nofit,2)
    check(rr['direct7_windows']==0 and rr['reason']=='NO_COMPLETE_ALIGNED_HISTORY'
          and rr['validation_mask_weeks']==2 and rr['longest_10m_run_slots']==PER*6-1,
          'Zero-window eligibility regression failed')
    rr2=eligibility_record(100,toy[10]['tenmin'],toy[10]['day'],np.arange(7,625),8)
    check(rr2['direct7_windows']==618 and rr2['training_eligible'],'Complete eligibility regression failed')
    budget_ds=EqualInstitutionWindows(toy,64,47404)
    check(len(budget_ds)==192 and all(sum(i==iid for i,t in budget_ds.items)==64 for iid in toy),'K64 sampling failed')
    check(269*64*8==137728 and 270*64*8==138240,'Budget arithmetic failed')
    print('47.4U v1.0 SELFTEST OK: UTC slot alignment, phase, missing and duplicate slots, test exclusion; 631d train cut, missing-slot mask, normalized target, 1008→7, equal-K, LSTM/GRU backward. Synthetic only.')


def main():
    if os.environ.get('CESNET47U_SELF_TEST')=='1':return selftest()
    check(AUDIT_ONLY or torch.cuda.is_available(),'GPU gerekli: Colab > Çalışma zamanı > Çalışma zamanı türünü değiştir > T4/L4 GPU')
    check((EPOCHS,K,BATCH,HIDDEN,LR,SEED)==(8,64,64,32,0.001,47404),
          '47.4U fixed budget: epochs=8, K=64, batch=64, hidden=32, lr=.001, seed=47404')
    for dep in [D_SOURCE,B_SOURCE,ARCHIVE]:check(dep.is_file(),'Dosya bulunamadı: '+str(dep))
    D=runpy.run_path(str(D_SOURCE),run_name='__47U_LIB__')
    B=runpy.run_path(str(B_SOURCE),run_name='__47U_DATA_LIB__')
    adir,bdir,cohort,mask,day_scalers,profiles=D['read_protocol']()
    ridge_dir,denoms,naive_ref=D['load_matched_ridge_reference']()
    scalers=pd.read_csv(bdir/'47_03B_Kurum_Olcek_Egitim_Scaler.tsv',sep='\t',encoding='utf-8-sig')
    tenmin_rows=scalers.loc[scalers.olcek=='10_minutes'].copy()
    check(len(tenmin_rows)==270 and tenmin_rows.kurum_id.nunique()==270,'270 10-minute scalers missing')
    tenmin_scalers={int(r.kurum_id):{'log_mean_train':float(r.log_mean_train),
           'log_std_train':float(r.log_std_train)} for r in tenmin_rows.itertuples(index=False)}
    check(set(tenmin_scalers)==set(cohort)==set(day_scalers), 'Scaler or cohort mismatch')
    axes=B['read_axes']()
    raw={iid:{} for iid in cohort};counts=defaultdict(int)
    print('='*94)
    print('CESNET TS26 | 47.4U v1.0 | GLOBAL 10-MINUTE LSTM/GRU | 1008 10-MIN INPUT -> 7 DAILY OUTPUT | GPU')
    print('GPU:',('AUDIT_ONLY / CPU' if AUDIT_ONLY else torch.cuda.get_device_name(0)),'| epoch:',EPOCHS,'| K:',K,'| batch:',BATCH,
          '| hidden:',HIDDEN,'| lr:',LR)
    print('Train:',FIRST,'to',TRAIN_END,'(exclusive), validation 47.4A, TEST targets not numerically parsed')
    print('Source:',adir,bdir,ridge_dir)
    for m in ('10_minutes','1_day'):
        axes[m]=inspect_axis(axes[m],m)
    check(int((TRAIN_END-FIRST)/pd.Timedelta(days=1))==N_TRAIN and
          int((VALID_END-FIRST)/pd.Timedelta(days=1))==N_PRETEST, 'Fixed calendar length mismatch')
    with tarfile.open(ARCHIVE,'r|gz') as f:
        for entry in f:
            if not entry.isfile():continue
            nm=entry.name.replace('\\','/').lstrip('./')
            if not (nm.startswith('institutions/agg_10_minutes/') or nm.startswith('institutions/agg_1_day/')):continue
            if not nm.endswith('.csv'):continue
            sid=nm.rsplit('/',1)[-1][:-4]
            if not sid.isdecimal():continue
            iid=int(sid)
            if iid not in raw:continue
            scale='10_minutes' if 'agg_10_minutes/' in nm else '1_day'
            check(scale not in raw[iid],f'Duplicate institution/scale {iid}/{scale}')
            with f.extractfile(entry) as stream:
                data=(read_10min_pretest(stream,axes['10_minutes']) if scale=='10_minutes'
                      else D['read_daily_pretest'](stream,axes['1_day']))
            check(len(data)==(N_PRETEST*PER if scale=='10_minutes' else N_PRETEST),'Axis length wrong')
            raw[iid][scale]=data;counts[scale]+=1
    check(counts=={'10_minutes':270,'1_day':270},f'Archive missing: {dict(counts)}')
    by_inst={}; train_eligible={}; eligibility=[]
    validation_counts=mask.groupby('kurum_id').size().to_dict()
    for iid in cohort:
        tenmin=raw[iid]['10_minutes'];day=raw[iid]['1_day']
        hp=tenmin_scalers[iid];dp=day_scalers[iid]
        chk=B['fit_log_zscore'](tenmin[:N_TRAIN*PER][np.isfinite(tenmin[:N_TRAIN*PER])])
        for key in ['log_mean_train','log_std_train']:
            check(np.isclose(chk[key],hp[key],rtol=1e-8,atol=1e-8),f'47.3B 10-minute scaler mismatch {iid}/{key}')
        fit=fit_10min_taus(tenmin,day)
        vals=day[:N_TRAIN];good=vals[np.isfinite(vals)]
        check(good.size>0,'Empty daily train '+str(iid))
        dchk=B['fit_log_zscore'](good)
        for key in ['log_mean_train','log_std_train']:
            check(np.isclose(dchk[key],dp[key],rtol=1e-8,atol=1e-8),f'47.3B daily scaler mismatch {iid}/{key}')
        d={'tenmin':tenmin,'day':day,'taus':fit,'tenmin_par':hp,'day_par':dp,
           'cap':max(1.0,5*float(np.max(good))),'den_day':float(denoms[iid]['MASE_gun_egitim_payda']),
           'den_week':float(denoms[iid]['MASE_hafta_egitim_payda'])}
        by_inst[iid]=d
        eligibility.append(eligibility_record(iid,tenmin,day,fit,validation_counts.get(iid,0)))
        if len(fit):train_eligible[iid]=d
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=OUT_ROOT/('47_04U_GLOBAL_10M_DIRECT7_ESIT_K_'+stamp);out.mkdir(parents=True,exist_ok=False)
    et=pd.DataFrame(eligibility).sort_values('kurum_id')
    missing=et.loc[~et.training_eligible]
    et.to_csv(out/'47_04U_Train_Uygunluk_Denetimi.tsv',sep='\t',index=False,encoding='utf-8-sig')
    missing.to_csv(out/'47_04U_Sifir_Pencere_Kurumlar.tsv',sep='\t',index=False,encoding='utf-8-sig')
    check(len(et)==270 and et.kurum_id.nunique()==270,'Eligibility audit cohort mismatch')
    print('\n=== 47.4U v1.0 TRAIN DIRECT7 PENCERE DENETIMI ===')
    print('Global training eligible institutes:',len(train_eligible),'/270')
    print('Aday kurum: 270 | sifir pencere:',len(missing),'| toplam gecerli pencere:',int(et.direct7_windows.sum()))
    print('Epoch basina ornek:',len(train_eligible)*K,'| model basina toplam cekim:',len(train_eligible)*K*EPOCHS)
    print('Sifir pencere kurumlarinin ortak maske haftasi:',int(missing.validation_mask_weeks.sum()))
    print(missing[['kurum_id','train_10m_valid_slots','longest_10m_run_slots','complete_history_starts',
                   'complete_future_starts','direct7_windows','validation_mask_weeks','reason']].to_string(index=False))
    print('Uygunluk TSV:',out)
    check(len(train_eligible)>0,'No train eligible institutions; audit saved')
    mask=mask.sort_values(['tau_utc','kurum_id']).reset_index(drop=True)
    valid=[];naive_rows=[]
    for r in mask.itertuples(index=False):
        iid=int(r.kurum_id);tau=int((r.tau_utc-FIRST)/pd.Timedelta(days=1));d=by_inst[iid]
        check(N_TRAIN<=tau and tau+7<=N_PRETEST,'Validation tau outside window')
        x=d['tenmin'][(tau-7)*PER:tau*PER].copy()
        y=d['day'][tau:tau+7].copy()
        past7=d['day'][tau-7:tau].copy()
        check(x.size==1008 and y.size==past7.size==7 and np.isfinite(x).all() and
              np.isfinite(y).all() and np.isfinite(past7).all(),
              f'Common mask 47A not fulfilled in 10minute+day {iid}/{r.tau_utc}')
        valid.append({'kurum_id':iid,'tau_utc':r.tau_utc,'x':x,'y':y,'naive':past7,'d':d})
    check(len(valid)==1484 and len({v['kurum_id'] for v in valid})==255,
          'Validation 47.4A mask 1484/255 mismatch')
    # Independent guard: reference Naive-7 and actual identical to 47.4B.
    for a in valid:
        for h in range(7):
            naive_rows.append({'kurum_id':a['kurum_id'],'tau_utc':a['tau_utc'],'gun_ufku':h+1,
                'gercek_gunluk_n_flows':a['y'][h],'tahmin_gunluk_n_flows':a['naive'][h]})
    chk=pd.DataFrame(naive_rows)
    chk_ref=naive_ref.rename(columns={'gun_ufku':'gun_ufku'})
    matched=chk.merge(chk_ref,on=['kurum_id','tau_utc','gun_ufku'],how='outer',
                      indicator=True,validate='one_to_one',suffixes=('_new','_47B'))
    check(len(matched)==10388 and matched['_merge'].eq('both').all(),'47.4B Naive reference mismatch')
    for col in ('gercek_gunluk_n_flows','tahmin_gunluk_n_flows'):
        check(np.allclose(matched[col+'_new'],matched[col+'_47B'],rtol=1e-12,atol=1e-5),
              '47.4B reference differ: '+col)
    print('10minute/1day data & Naive 47.4B match successful; output:',out)
    audit_summary={'candidate_institutions':270,'train_eligible_institutions':len(train_eligible),
        'excluded_from_training_only':missing.kurum_id.astype(int).tolist(),
        'validation_weeks_of_zero_window_institutions':int(missing.validation_mask_weeks.sum()),
        'validation_institutions':255,'validation_institution_weeks':1484,
        'audit_only':AUDIT_ONLY,'allow_reduced_cohort_fixed_budget':ALLOW_FEWER,
        'train_windows_total':int(et.direct7_windows.sum()),'status':'AUDIT_COMPLETE'}
    (out/'47_04U_Train_Uygunluk_Ozet.json').write_text(json.dumps(audit_summary,ensure_ascii=False,indent=2),encoding='utf-8')
    if AUDIT_ONLY:
        print('BITTI: CPU uygunluk ve maske denetimi; model egitilmedi.');return
    # Freeze the eligibility result already observed in 47.4T v1.2. No silent change.
    check(len(train_eligible)==269 and missing.kurum_id.astype(int).tolist()==[281]
          and int(et.direct7_windows.sum())==134972
          and int(missing.validation_mask_weeks.sum())==0,
          '47.4T v1.2 eligibility mismatch; audit saved; do not train before reviewing')
    check(ALLOW_FEWER,'Set CESNET47U_ALLOW_FEWER=1 to explicitly accept the verified 269-institution training cohort')
    print('47.4T uygunluk sabit: 269 egitim kurumu, dislanan 281, 134972 pencere, 1484 validation haftasi.')
    print('Model basina 137728 pencere cekimi; 47.4D/S 138240, fark 512. Kurum basina K=64 esittir.')
    dev=torch.device('cuda');history=[];time_rows=[];daily=[];weekly=[]
    def append_preds(modelname,a,pred):
        d=a['d'];iid=a['kurum_id'];tau=str(a['tau_utc']);true=a['y']
        check(pred.shape==(7,) and np.isfinite(pred).all() and (pred>=0).all(),'Bad forecast')
        weekly.append({'olcek':'10_minutes','model':modelname,'kurum_id':iid,'tau_utc':tau,
            'gercek_haftalik_n_flows':float(np.sum(true)),
            'tahmin_haftalik_n_flows':float(np.sum(pred)),
            'MASE_hafta_egitim_payda':d['den_week']})
        for h in range(7):
            daily.append({'olcek':'10_minutes','model':modelname,'kurum_id':iid,'tau_utc':tau,
                'gun_ileri':h+1,'hedef_tarih_utc':str(a['tau_utc']+pd.Timedelta(days=h)),
                'gercek_gunluk_n_flows':float(true[h]),
                'tahmin_gunluk_n_flows':float(pred[h]),
                'MASE_gun_egitim_payda':d['den_day']})
    for a in valid:append_preds('Naive_7',a,a['naive'])
    for j,kind in enumerate(['LSTM','GRU']):
        torch.manual_seed(SEED+j);np.random.seed(SEED+j);torch.cuda.manual_seed_all(SEED+j)
        torch.cuda.reset_peak_memory_stats()
        model=Direct7(kind,HIDDEN).to(dev)
        optim=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
        torch.cuda.synchronize()
        tstart=time.perf_counter()
        for e in range(1,EPOCHS+1):
            ds=EqualInstitutionWindows(train_eligible,K,SEED+e*1009)
            dl=DataLoader(ds,batch_size=BATCH,num_workers=0,pin_memory=True,shuffle=False)
            model.train();n=0;s=0.;visit=defaultdict(int)
            for X,Y,iids in dl:
                X=X.to(dev,non_blocking=True);Y=Y.to(dev,non_blocking=True)
                optim.zero_grad(set_to_none=True)
                yp=model(X);loss=nn.functional.smooth_l1_loss(yp,Y)
                check(torch.isfinite(loss).item(),'Non-finite train loss')
                loss.backward();norm=nn.utils.clip_grad_norm_(model.parameters(),1.)
                check(torch.isfinite(norm).item(),'Non-finite gradient')
                optim.step()
                n+=len(X);s+=float(loss.item())*len(X)
                for iid in iids.tolist():visit[int(iid)]+=1
            check(n==len(train_eligible)*K and all(visit[i]==K for i in train_eligible),
                  'Equal institution sample invariance failed')
            history.append({'olcek':'10_minutes','model':kind,'epoch':e,'train_loss':s/n,
                'n_train_sample':n,'n_train_institution':len(train_eligible),'K_per_institution':K})
            pd.DataFrame(history).to_csv(out/'47_04U_Epoch_Train_Loss.tsv',sep='\t',index=False,encoding='utf-8-sig')
            # Preserve the latest checkpoint of each model after each epoch; not a resume mechanism.
            torch.save({'model_state':model.state_dict(),'optimizer_state':optim.state_dict(),
                        'epoch':e,'kind':kind,'n_train_institution':len(train_eligible),'seed':SEED+j},
                       out/f'47_04U_{kind}_Checkpoint.pt')
            print(f'  10_minutes {kind} epoch {e}/{EPOCHS} | n={n} | train SmoothL1={s/n:.6f}')
        torch.cuda.synchronize()
        train_seconds=time.perf_counter()-tstart
        model.eval()
        with torch.inference_mode():
            for k in range(0,len(valid),128):
                vs=valid[k:k+128]
                X=np.stack([s_10min(a['x'],a['d']['tenmin_par']) for a in vs]).astype(np.float32)[:,:,None]
                predz=model(torch.from_numpy(X).to(dev)).cpu().numpy()
                check(predz.shape==(len(vs),7) and np.isfinite(predz).all(),'Invalid batch predictions')
                for a,z in zip(vs,predz):
                    pred=inverse_daily(z,a['d']['day_par'],a['d']['cap'])
                    append_preds(kind,a,pred)
        time_rows.append({'olcek':'10_minutes','model':kind,'train_seconds':train_seconds,
            'parameters':sum(p.numel() for p in model.parameters()),
            'gpu_peak_alloc_MB':torch.cuda.max_memory_allocated()/1048576,
            'checkpoint_saved':True})
        del model,optim
        torch.cuda.empty_cache()
    DD=pd.DataFrame(daily);WW=pd.DataFrame(weekly)
    check(len(DD)==3*10388 and len(WW)==3*1484,'Expected global 10minute rows missing')
    for group,g in DD.groupby(['kurum_id','tau_utc','gun_ileri']):
        check(g.model.nunique()==3 and np.isclose(g.gercek_gunluk_n_flows.max(),
            g.gercek_gunluk_n_flows.min(),rtol=1e-12,atol=.01),'Target misalignment')
    sums=DD.groupby(['kurum_id','tau_utc','model'])['tahmin_gunluk_n_flows'].sum()
    weekidx=WW.set_index(['kurum_id','tau_utc','model'])
    check(np.allclose(sums.loc[weekidx.index],weekidx.tahmin_haftalik_n_flows,rtol=1e-12,atol=1e-2),
          'Predicted week sum inconsistent')
    records=[]
    for target,df,a,pred,den in [
        ('GUN',DD,'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda'),
        ('HAFTA',WW,'gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda')]:
        for (iid,kind),z in df.groupby(['kurum_id','model']):
            val=float(z[den].iloc[0]);m=D['compute_metrics'](z[a],z[pred],val)
            records.append({'hedef':target,'olcek':'10_minutes','kurum_id':int(iid),
                'model':kind,'n_hedef':len(z),**m})
    scores=pd.DataFrame(records)
    macro=scores.groupby(['hedef','olcek','model'],as_index=False).agg(
        n_kurum=('kurum_id','nunique'),n_kurum_MASE_tanimli=('MASE','count'),makro_SMAPE=('SMAPE_yuzde','mean'),
        makro_MAE=('MAE','mean'),makro_RMSE=('RMSE','mean'),
        makro_WAPE=('WAPE_yuzde','mean'),makro_MASE=('MASE','mean'),makro_R2=('R2','mean'))
    outputs={
        '47_04U_Gunluk_Tahminler.tsv':DD,'47_04U_Haftalik_Tahminler.tsv':WW,
        '47_04U_Kurum_Bazli_Metrikler.tsv':scores,'47_04U_Makro_Metrikler.tsv':macro,
        '47_04U_Egitim_Timing.tsv':pd.DataFrame(time_rows)}
    for filename,tab in outputs.items():
        tab.to_csv(out/filename,sep='\t',index=False,encoding='utf-8-sig',float_format='%.12g')
    proto={'experiment':'47.4U','code_version':'1.0','utc_slot_alignment':'47.3B/47.4B absolute UTC slots; raw axis origin is not grid origin','raw_axis_first':{m:str(axes[m][0]) for m in ('10_minutes','1_day')},'status':'FIXED_PER_INSTITUTION_BUDGET_EXPLORATORY_VALIDATION','input_scale':'10_minutes',
        'input_steps':1008,'input_window_days':7,'output':'direct 7 daily n_flows totals',
        'training_start':str(FIRST),'training_end_exclusive':str(TRAIN_END),
        'validation_end_exclusive':str(VALID_END),'train_institutions_total':270,
        'train_institutions_with_windows':len(train_eligible),'zero_window_train_institutions':missing.kurum_id.astype(int).tolist(),
        'training_cohort_reduced':len(train_eligible)!=270,'validation_institutions':255,
        'validation_institution_weeks':1484,'train_normalization_only':True,
        'future_validation_targets_never_training':True,'test_targets_read':False,
        'epochs':EPOCHS,'K':K,'batch':BATCH,'hidden':HIDDEN,'lr':LR,'seed':SEED,
        'gpu':torch.cuda.get_device_name(0),'source_47A':str(adir),
        'source_47_03B':str(bdir),'source_47B':str(ridge_dir),
        'weights_saved_after_each_epoch':True,'fresh_initialization':True,
        'reference_budget':'47.4D/S: 8 epochs, K=64, batch=64, hidden=32, lr=.001; 47.4U seed=47404',
        'sample_draws_per_model':len(train_eligible)*K*EPOCHS,'sample_draws_reference_D_S':138240,'source_pilot':'47.4T v1.2',
        'resume_supported':False,
        'caveats':['8 epochs and K=64 match the nominal per-institution budget of 47.4D/S; total sample draws differ because 269 rather than 270 institutions are eligible. Single seed, exploratory validation.',
                   'Global direct-7 vs local recursive confounds model class and forecast strategy.',
                   'If fewer than 270 training institutions, resolution comparisons also confound training cohort and sample budget; matched cohort control required.',
                   'Validation analysis is exploratory and not a blind independent test.']}
    (out/'47_04U_Protokol.json').write_text(json.dumps(proto,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n=== 47.4U 10M GLOBAL LSTM/GRU DIRECT 7 GPU SABIT KURUM BUTCESI (KEŞİFSEL) ===')
    print(macro.to_string(index=False,float_format=lambda x:f'{x:,.4f}'))
    print('\n=== EGITIM KAYNAK / KAPSAM ===')
    print(pd.DataFrame(time_rows).to_string(index=False,float_format=lambda x:f'{x:.3f}'))
    print('Train aday/uygun:',270,'/',len(train_eligible),'| zero-window IDs:',missing.kurum_id.tolist())
    print('Gunluk:',len(DD),'/',31164,'Haftalik:',len(WW),'/',4452)
    print('OUT:',out)
    print('BİTTİ: 47.4U 10 dakika sabit kurum butceli kesifsel dogrulama; ortak egitim kohortu kontrolu henuz yok; test hedefleri sayısal olarak işlenmedi.')

if __name__=='__main__':main()
