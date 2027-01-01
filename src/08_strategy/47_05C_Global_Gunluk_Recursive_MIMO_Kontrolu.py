# -*- coding: utf-8 -*-
"""47.5C: daily global recursive one-step vs MIMO-7, frozen 47Y schedule and common validation.
Run on Colab GPU. No historical test target is numerically converted.
"""
import hashlib, io, json, os, re, runpy, tarfile, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
CODE=Path(__file__).resolve().parent
REPORT=ROOT/'03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'
ARCHIVE=ROOT/'CESNET-TimeSeries26/institutions.tar.gz'
YDIR=REPORT/'47_04Y_ORTAK_TRAIN_PENCERE_20261125T220516_037942Z'
A=REPORT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z'
B=REPORT/'47_03B_YEREL_GLOBAL_MIMARI_20261114T102508_018147Z'
RIDGE=REPORT/'47_04B_RIDGE_PILOT_20261114T021438_189254Z'
FIRST=pd.Timestamp('2023-10-09T00:00:00Z'); TRAIN=631; PRE=731; H=7
PER={'10_minutes':144,'1_hour':24,'1_day':1}; EPOCHS=8; K=64; BATCH=64; HIDDEN=32; SEED=47404; LR=.001
ZDIR=REPORT/'47_04Z_GLOBAL_ORTAK_PENCERE_20261125T221323_972237Z'
SCHEDULE_HASH='50b5da74533f8da707d920892719273eb3b9e9c81bf289d5162c9665aaa5201f'
def check(c,m):
    if not bool(c):raise RuntimeError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return pd.read_csv(p,sep='\t',encoding='utf-8-sig')
def write(df,p):df.to_csv(p,sep='\t',index=False,encoding='utf-8-sig',float_format='%.12g')
def jsonwrite(x,p):p.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf8')
def read_pretest(stream,axis,scale):
    raw=pd.read_csv(io.BytesIO(stream.read()),usecols=['id_time','n_flows'],dtype=str)
    ids=pd.to_numeric(raw.id_time,errors='coerce').to_numpy(float)
    valid=np.isfinite(ids)&(ids>=0)&(ids<len(axis))&(ids==np.floor(ids))
    ns=86400000000000//PER[scale]
    slots=axis.asi8[ids[valid].astype(np.int64)]//ns-FIRST.value//ns
    inside=(slots>=0)&(slots<PRE*PER[scale]); slots=slots[inside].astype(np.int64)
    vals=pd.to_numeric(pd.Series(raw.loc[valid,'n_flows'].to_numpy()[inside]),errors='coerce').to_numpy(float)
    good=np.isfinite(vals)&(vals>=0)&(vals==np.floor(vals))&(vals<=9e15)&(~pd.Index(slots).duplicated(keep=False))
    a=np.full(PRE*PER[scale],np.nan);a[slots[good]]=vals[good];return a

def pool_for(raw):
    cand=np.arange(H,TRAIN-H+1)
    bad={s:np.r_[0,np.cumsum(~np.isfinite(raw[s][:TRAIN*p]).reshape(TRAIN,p).all(axis=1),dtype=np.int64)] for s,p in PER.items()}
    good=bad['1_day'][cand+H]-bad['1_day'][cand]==0
    for s in PER:good&=(bad[s][cand]-bad[s][cand-H]==0)
    return cand[good]

def validate_schedule(ds,pool,ids,epochs=EPOCHS,k=K,batch=BATCH):
    n=len(ids)*k;check(n%batch==0,'batch divisibility')
    cols=['epoch','position','batch_id','kurum_id','tau_train_day']
    for c in cols:
        v=pd.to_numeric(ds[c],errors='raise');check(np.isfinite(v).all() and (v==np.floor(v)).all(),f'noninteger {c}');ds[c]=v.astype(int)
    check(len(ds)==epochs*n and ds.epoch.tolist()==np.repeat(np.arange(1,epochs+1),n).tolist(),'epoch order')
    check(ds.position.tolist()==np.tile(np.arange(1,n+1),epochs).tolist(),'position order')
    check(ds.batch_id.tolist()==np.tile(np.arange(n)//batch+1,epochs).tolist(),'batch order')
    check(set(ds.kurum_id)==set(ids) and ds.groupby(['epoch','kurum_id']).size().eq(k).all(),'institution balance')
    check(ds.tau_train_day.between(H,TRAIN-H).all(),'train boundary')
    check((pd.to_datetime(ds.tau_utc,utc=True)==FIRST+pd.to_timedelta(ds.tau_train_day,unit='D')).all(),'tau mismatch')
    for i,g in ds.groupby('kurum_id'):check(np.isin(g.tau_train_day,pool[i]).all(),f'outside common pool {i}')
    return ds

class FrozenWindows(Dataset):
    def __init__(self,norm,rows,scale):self.norm=norm;self.rows=rows[['kurum_id','tau_train_day']].to_numpy(dtype=np.int64);self.p=PER[scale];self.scale=scale
    def __len__(self):return len(self.rows)
    def __getitem__(self,j):
        i,t=self.rows[j];x=self.norm[i][self.scale][(t-H)*self.p:t*self.p];y=self.norm[i]['1_day'][t:t+H]
        check(len(x)==H*self.p and len(y)==H and np.isfinite(x).all() and np.isfinite(y).all(),'invalid frozen window')
        return torch.from_numpy(x[:,None].copy()),torch.from_numpy(y.copy())

class ForecastNet(nn.Module):
    def __init__(self,kind,outputs=H):
        super().__init__();self.rnn=(nn.LSTM if kind=='LSTM' else nn.GRU)(1,HIDDEN,batch_first=True);self.head=nn.Linear(HIDDEN,outputs)
    def forward(self,x):return self.head(self.rnn(x)[0][:,-1,:])

def rollout(model, x, lo, hi):
    """Fixed-origin recursive forecasts; clip in normalized log space before feedback."""
    preds=[]
    for _ in range(H):
        z=model(x).squeeze(-1)
        z=torch.maximum(lo,torch.minimum(hi,z))
        preds.append(z)
        x=torch.cat((x[:,1:,:],z[:,None,None]),dim=1)
    return torch.stack(preds,dim=1)

def main():
    check(torch.cuda.is_available(),'NVIDIA GPU gerekli')
    yp=json.loads((YDIR/'47_04Y_Protokol.json').read_text(encoding='utf8'));sp=YDIR/'47_04Y_Sabit_Egitim_Sirasi.tsv';pp=YDIR/'47_04Y_Ortak_Pencere_Havuzu.tsv'
    check(yp['status']=='SCHEDULE_COMPLETE' and yp['draws']==137728 and yp['common_pool']==134972 and yp['seed']==SEED and yp['epochs']==EPOCHS and yp['K']==K and yp['batch']==BATCH,'Y protocol mismatch')
    check(sha(sp)==yp['schedule_sha256']==SCHEDULE_HASH and sha(pp)==yp['pool_sha256'],'Y file hash mismatch')
    ids=sorted(map(int,yp['train_ids']));check(len(set(ids))==269 and 281 not in ids,'Y IDs')
    ptab=read(pp);check(len(ptab)==134972 and not ptab.duplicated(['kurum_id','tau_train_day']).any() and set(ptab.kurum_id)==set(ids),'pool shape')
    check((pd.to_datetime(ptab.tau_utc,utc=True)==FIRST+pd.to_timedelta(ptab.tau_train_day,unit='D')).all(),'pool date mismatch')
    pool={int(i):np.sort(g.tau_train_day.to_numpy(int)) for i,g in ptab.groupby('kurum_id')}
    ds=validate_schedule(read(sp),pool,ids);check(len(ds.drop_duplicates(['kurum_id','tau_train_day']))==84921,'unique draw count')
    helper=CODE/'47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py';dhelper=CODE/'47_04D_Global_LSTM_GRU_Gunluk_Direkt_7Gun_Pilot.py'
    check(sha(helper)==yp['helper_sha256'],'47.3B helper differs from Y')
    os.environ['CESNET47_ARCHIVE']=str(ARCHIVE);os.environ['CESNET47_REPORT_ROOT']=str(REPORT);os.environ['CESNET47D_A_DIR']=str(A);os.environ['CESNET47D_B_DIR']=str(B)
    lib=runpy.run_path(str(helper),run_name='__47Z_B__');D=runpy.run_path(str(dhelper),run_name='__47Z_D__')
    _,_,cohort,mask,_,_=D['read_protocol']();check(set(cohort)-set(ids)=={281} and len(mask)==1484 and mask.kurum_id.nunique()==255 and set(mask.kurum_id).issubset(ids),'mask/cohort mismatch')
    mask=mask.sort_values(['tau_utc','kurum_id']).reset_index(drop=True)
    rdir,den,ref=D['load_matched_ridge_reference']();check(rdir==RIDGE,'unexpected 47B source')
    scalers=read(B/'47_03B_Kurum_Olcek_Egitim_Scaler.tsv').set_index(['kurum_id','olcek']);check(scalers.index.is_unique,'duplicate scalers')
    axes={s:a.tz_convert('UTC').as_unit('ns') for s,a in lib['read_axes']().items()}
    raw={i:{} for i in ids};seen=set()
    print('47.5C | daily global Recursive1 vs MIMO7 | fixed 47Y | 269 IDs | GPU:',torch.cuda.get_device_name(0),flush=True)
    print('schedule SHA256:',SCHEDULE_HASH,'| test targets not numerically parsed',flush=True)
    with tarfile.open(ARCHIVE,'r|gz') as f:
        for ent in f:
            if not ent.isfile():continue
            m=re.fullmatch(r'institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv',ent.name.replace('\\','/').lstrip('./'))
            if not m:continue
            s,i=m.group(1),int(m.group(2))
            if i not in raw:continue
            check((i,s) not in seen,'duplicate archive member');seen.add((i,s))
            with f.extractfile(ent) as stream:raw[i][s]=read_pretest(stream,axes[s],s)
            if len(seen)%90==0:print('Institution-scale files:',len(seen),'/807',flush=True)
    check(len(seen)==807,'archive coverage')
    norm={};params={};caps={}
    for i in ids:
        check(np.array_equal(pool_for(raw[i]),pool[i]),f'reconstructed pool differs {i}')
        norm[i]={};params[i]={}
        for s,p in PER.items():
            row=scalers.loc[(i,s)];par={c:float(row[c]) for c in ('log_mean_train','log_std_train')}
            chk=lib['fit_log_zscore'](raw[i][s][:TRAIN*p]);check(all(np.isclose(chk[c],par[c],rtol=1e-8,atol=1e-8) for c in par),f'scaler mismatch {i}/{s}')
            params[i][s]=par;norm[i][s]=D['scale'](raw[i][s],par).astype(np.float32)
        caps[i]=max(1.,5.*float(np.nanmax(raw[i]['1_day'][:TRAIN])))
    valid=[];rr=[]
    for r in mask.itertuples(index=False):
        i=int(r.kurum_id);t=int((r.tau_utc-FIRST)/pd.Timedelta(days=1));check(TRAIN<=t and t+H<=PRE,'validation bound')
        y=raw[i]['1_day'][t:t+H];naive=raw[i]['1_day'][t-H:t]
        check(np.isfinite(y).all() and np.isfinite(naive).all(),'validation target gap')
        for s,p in PER.items():check(np.isfinite(norm[i][s][(t-H)*p:t*p]).all(),'validation input gap')
        valid.append((i,t,r.tau_utc,y.copy(),naive.copy()))
        rr.extend((i,r.tau_utc,h+1,y[h],naive[h]) for h in range(H))
    cols=['kurum_id','tau_utc','gun_ufku','gercek_gunluk_n_flows','tahmin_gunluk_n_flows'];r=pd.DataFrame(rr,columns=cols).merge(ref,on=cols[:3],how='outer',indicator=True,validate='one_to_one',suffixes=('_new','_ref'))
    check(len(r)==10388 and r._merge.eq('both').all(),'47B keys');check(all(np.allclose(r[c+'_new'],r[c+'_ref'],rtol=1e-12,atol=1e-5) for c in cols[3:]),'47B actual/Naive mismatch')
    del raw
    out=REPORT/('47_05C_GLOBAL_STRATEJI_KONTROL_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir(parents=True,exist_ok=False)
    proto=dict(status='RUNNING',strategies=['MIMO7','Recursive1'],source_Z=str(ZDIR),recursive_feedback='clipped normalized prediction, no future observed inputs',train_ids=ids,draws_per_model=len(ds),seed=SEED,initialization_seeds={'LSTM':SEED,'GRU':SEED+1},schedule_sha256=sha(sp),pool_sha256=sha(pp),source_Y=str(YDIR),source_A=str(A),source_B=str(B),source_Ridge=str(RIDGE),epochs=EPOCHS,K=K,batch=BATCH,hidden=HIDDEN,lr=LR,validation_weeks=1484,test_targets_numerically_parsed=False,torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(0),resume_supported=False)
    jsonwrite(proto,out/'47_05C_Protokol.json');print('OUT:',out,'| pool and 47B verified',flush=True)
    check((ZDIR/'47_04Z_Protokol.json').is_file() and (ZDIR/'47_04Z_Gunluk_Tahminler.tsv').is_file() and (ZDIR/'47_04Z_Haftalik_Tahminler.tsv').is_file(),'47Z sources missing')
    history=[];timings=[];daily=[];weekly=[];device=torch.device('cuda')
    def append(s,kind,a,pred):
        i,t,tau,y,_=a;check(pred.shape==(H,) and np.isfinite(pred).all() and (pred>=0).all(),'forecast invalid')
        weekly.append((s,kind,i,str(tau),float(y.sum()),float(pred.sum()),den[i]['MASE_hafta_egitim_payda']))
        daily.extend((s,kind,i,str(tau),h+1,str(tau+pd.Timedelta(days=h)),float(y[h]),float(pred[h]),den[i]['MASE_gun_egitim_payda']) for h in range(H))
    for s,p in [('1_day',1)]:
        for a in valid:append(s,'Naive_7',a,a[-1])
        for kind,strategy in [(k,t) for k in ('LSTM','GRU') for t in ('MIMO7','Recursive1')]:
            j=('LSTM','GRU').index(kind); label=kind+'_'+strategy
            torch.manual_seed(SEED+j);torch.cuda.manual_seed_all(SEED+j);np.random.seed(SEED+j)
            torch.cuda.reset_peak_memory_stats();model=ForecastNet(kind,H if strategy=='MIMO7' else 1).to(device);opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
            torch.cuda.synchronize();start=time.perf_counter()
            for e in range(1,EPOCHS+1):
                rows=ds.loc[ds.epoch==e];dl=DataLoader(FrozenWindows(norm,rows,s),batch_size=BATCH,shuffle=False,num_workers=0,pin_memory=True)
                model.train();n=0;loss_sum=0.
                for x,y in dl:
                    x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True);opt.zero_grad(set_to_none=True);loss=nn.functional.smooth_l1_loss(model(x),y if strategy=='MIMO7' else y[:,:1]);check(torch.isfinite(loss).item(),'invalid loss');loss.backward();gn=nn.utils.clip_grad_norm_(model.parameters(),1.);check(torch.isfinite(gn).item(),'invalid gradient');opt.step();n+=len(x);loss_sum+=loss.item()*len(x)
                check(n==17216,'epoch sample count');history.append(dict(olcek=s,model=label,epoch=e,n=n,train_loss=loss_sum/n));write(pd.DataFrame(history),out/'47_05C_Epoch_Train_Loss.tsv')
                cp=out/f'47_05C_{s}_{label}_Checkpoint.pt';tmp=cp.with_suffix('.tmp');torch.save(dict(model_state=model.state_dict(),optimizer_state=opt.state_dict(),epoch=e,scale=s,kind=kind,strategy=strategy,schedule_sha256=SCHEDULE_HASH),tmp);tmp.replace(cp)
                print(f'{s} {label} epoch {e}/{EPOCHS} | n={n} | SmoothL1={loss_sum/n:.6f}',flush=True)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()/1048576;model.eval()
            with torch.inference_mode():
                for k in range(0,len(valid),BATCH):
                    group=valid[k:k+BATCH];xx=np.stack([norm[i][s][(t-H)*p:t*p] for i,t,_,_,_ in group]);x=torch.from_numpy(xx[:,:,None]).to(device)
                    if strategy=='MIMO7':zz=model(x).cpu().numpy()
                    else:
                        lo=torch.tensor([-params[a[0]][s]['log_mean_train']/params[a[0]][s]['log_std_train'] for a in group],device=device,dtype=x.dtype)
                        hi=torch.tensor([(np.log1p(caps[a[0]])-params[a[0]][s]['log_mean_train'])/params[a[0]][s]['log_std_train'] for a in group],device=device,dtype=x.dtype)
                        zz=rollout(model,x,lo,hi).cpu().numpy()
                    for z,a in zip(zz,group):append(s,label,a,D['inverse'](z,params[a[0]]['1_day'],caps[a[0]]))
            timings.append(dict(olcek=s,model=label,train_seconds=elapsed,parameters=sum(q.numel() for q in model.parameters()),gpu_peak_alloc_MiB=peak,checkpoint_saved=cp.is_file()));del model,opt;torch.cuda.empty_cache()
        print('Completed scale:',s,flush=True)
    dd=pd.DataFrame(daily,columns=['olcek','model','kurum_id','tau_utc','gun_ileri','hedef_tarih_utc','gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda']);ww=pd.DataFrame(weekly,columns=['olcek','model','kurum_id','tau_utc','gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda'])
    check(len(dd)==51940 and len(ww)==7420,'prediction count');keys=['olcek','model','kurum_id','tau_utc'];check(not dd.duplicated(keys+['gun_ileri']).any() and not ww.duplicated(keys).any(),'duplicate forecast');w=ww.set_index(keys).sort_index()
    for a,b in [('gercek_gunluk_n_flows','gercek_haftalik_n_flows'),('tahmin_gunluk_n_flows','tahmin_haftalik_n_flows')]:check(np.allclose(dd.groupby(keys)[a].sum().sort_index(),w[b],rtol=1e-12,atol=.01),'weekly sums')
    scores=[]
    for target,df,a,p,d in [('GUN',dd,'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda'),('HAFTA',ww,'gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda')]:
        for (s,kind,i),g in df.groupby(['olcek','model','kurum_id']):scores.append(dict(hedef=target,olcek=s,model=kind,kurum_id=i,**D['compute_metrics'](g[a],g[p],float(g[d].iloc[0]))))
    sc=pd.DataFrame(scores);macro=sc.groupby(['hedef','olcek','model'],as_index=False).agg(n_kurum=('kurum_id','nunique'),n_kurum_MASE_tanimli=('MASE','count'),makro_MAE=('MAE','mean'),makro_SMAPE=('SMAPE_yuzde','mean'),makro_RMSE=('RMSE','mean'),makro_WAPE=('WAPE_yuzde','mean'),makro_MASE=('MASE','mean'),makro_R2=('R2','mean'))
    check(len(sc)==2550 and len(macro)==10 and macro.n_kurum.eq(255).all(),'score coverage')
    for name,tab in [('Gunluk_Tahminler',dd),('Haftalik_Tahminler',ww),('Kurum_Bazli_Metrikler',sc),('Makro_Metrikler',macro),('Egitim_Timing',pd.DataFrame(timings))]:write(tab,out/f'47_05C_{name}.tsv')
    # Validate paired targets and Naive against the 47Z record; report direct replay difference.
    zproto=json.loads((ZDIR/'47_04Z_Protokol.json').read_text(encoding='utf8'))
    check(zproto['status']=='COMPLETE' and zproto['schedule_sha256']==SCHEDULE_HASH and zproto['train_ids']==ids,'47Z protocol mismatch')
    audit=[]
    for target,tab,filename,key,actual,pred,denom in [
        ('GUN',dd,'Gunluk_Tahminler',['kurum_id','tau_utc','gun_ileri'],'gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda'),
        ('HAFTA',ww,'Haftalik_Tahminler',['kurum_id','tau_utc'],'gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda')]:
        old=read(ZDIR/f'47_04Z_{filename}.tsv');old=old[old.olcek=='1_day'].copy()
        old['tau_utc']=pd.to_datetime(old.tau_utc,utc=True);tab=tab.copy();tab['tau_utc']=pd.to_datetime(tab.tau_utc,utc=True)
        for kind in ('Naive_7','LSTM','GRU'):
            label=kind if kind=='Naive_7' else kind+'_MIMO7'
            pair=tab[tab.model==label].merge(old[old.model==kind],on=key,how='outer',validate='one_to_one',indicator=True,suffixes=('_new','_old'))
            check(len(pair)==(10388 if target=='GUN' else 1484) and pair._merge.eq('both').all(),'47Z key mismatch')
            for col in (actual,denom):check(np.allclose(pair[col+'_new'],pair[col+'_old'],rtol=1e-9,atol=1e-5,equal_nan=True),'47Z actual/denom mismatch')
            delta=pair[pred+'_new']-pair[pred+'_old'];audit.append(dict(hedef=target,model=label,mean_abs_replay_delta=float(delta.abs().mean()),max_abs_replay_delta=float(delta.abs().max())))
            if kind=='Naive_7':check(np.allclose(delta,0,atol=1e-5,rtol=0),'Naive replay mismatch')
    contrasts=[]
    from scipy.stats import wilcoxon
    for target in ('GUN','HAFTA'):
        wide=sc[sc.hedef==target].pivot(index='kurum_id',columns='model',values='MAE').sort_index();check(len(wide)==255 and np.isfinite(wide.to_numpy()).all(),'paired coverage')
        for kind in ('LSTM','GRU'):
            d=(wide[kind+'_MIMO7']-wide[kind+'_Recursive1']).to_numpy();rng=np.random.default_rng(47);means=d[rng.integers(0,len(d),(10000,len(d)))].mean(axis=1);lo,hi=np.quantile(means,[.025,.975]);pval=1. if not np.any(d) else float(wilcoxon(d,alternative='two-sided').pvalue)
            contrasts.append(dict(hedef=target,model=kind,mean_MIMO_minus_recursive=d.mean(),median_difference=np.median(d),CI95_alt=lo,CI95_ust=hi,MIMO_better=int((d<0).sum()),recursive_better=int((d>0).sum()),ties=int((d==0).sum()),p_raw=pval))
    c=pd.DataFrame(contrasts);order=np.argsort(c.p_raw.to_numpy());adj=np.maximum.accumulate(c.p_raw.to_numpy()[order]*(len(c)-np.arange(len(c))));c['p_Holm_4']=np.minimum(1,adj[np.argsort(order)])
    write(c,out/'47_05C_Paired_Strategy.tsv');write(pd.DataFrame(audit),out/'47_05C_47Z_Replay_Audit.tsv')
    print('\n=== MIMO7 - RECURSIVE1 | negative MIMO better | exploratory ===\n'+c.to_string(index=False));print('\n=== 47Z direct replay audit ===\n'+pd.DataFrame(audit).to_string(index=False))
    proto.update(status='COMPLETE' ,daily_rows=len(dd),weekly_rows=len(ww));jsonwrite(proto,out/'47_05C_Protokol.json')
    print('\n=== 47.5C DAILY GLOBAL STRATEGY MACRO ===\n'+macro.to_string(index=False));print('\n=== RESOURCE ===\n'+pd.DataFrame(timings).to_string(index=False));print('OUT:',out,'| COMPLETE | no historical test target numeric conversion')

def selftest():
    from unittest.mock import patch
    torch.set_num_threads(1)
    a={s:np.arange(PRE*p,dtype=float)+1 for s,p in PER.items()};a['10_minutes'][144*100]=np.nan
    pool=pool_for(a);check(100 in pool and 101 not in pool and 107 not in pool and 108 in pool,'pool gap test')
    rows=pd.DataFrame([(1,1,1,10,7),(1,2,1,20,8)],columns=['epoch','position','batch_id','kurum_id','tau_train_day']);rows['tau_utc']=FIRST+pd.to_timedelta(rows.tau_train_day,unit='D');validate_schedule(rows,{10:pool,20:pool},[10,20],epochs=1,k=1,batch=2)
    norm={i:{s:np.log1p(v).astype(np.float32) for s,v in a.items()} for i in (10,20)}
    for s in PER:
        x,y=next(iter(DataLoader(FrozenWindows(norm,rows,s),batch_size=2,shuffle=False)));check(x.shape==(2,7*PER[s],1) and y.shape==(2,7),'shape')
        for kind in ('LSTM','GRU'):
            m=ForecastNet(kind);loss=nn.functional.smooth_l1_loss(m(x),y);loss.backward();check(torch.isfinite(loss).item(),'loss')
    for kind in ('LSTM','GRU'):
        m=ForecastNet(kind,1);x=torch.ones(2,7,1);loss=nn.functional.smooth_l1_loss(m(x),torch.ones(2,1));loss.backward()
        with torch.no_grad():
            z=rollout(m,x,torch.zeros(2),torch.ones(2));check(z.shape==(2,7) and (z>=0).all() and (z<=1).all(),'recursive rollout')
            check(torch.allclose(z[:,0],m(x).squeeze(-1).clamp(0,1)),'first-step rollout')
    axis=pd.DatetimeIndex([FIRST+pd.Timedelta(seconds=229),FIRST+pd.Timedelta(days=PRE,seconds=229)]).as_unit('ns');original=pd.to_numeric
    def guard(x,*args,**kwargs):check('NO_TEST_PARSE' not in np.asarray(x,dtype=str),'test passed numeric');return original(x,*args,**kwargs)
    with patch.object(pd,'to_numeric',side_effect=guard):v=read_pretest(io.BytesIO(b'id_time,n_flows\n0,19\n1,NO_TEST_PARSE\n'),axis,'10_minutes')
    check(v[0]==19 and np.isfinite(v).sum()==1,'slot reader')
    print('47C SELFTEST OK: synthetic shared pool, frozen order, six forward/backward, UTC slot, test exclusion')
if __name__=='__main__':
    if os.getenv('CESNET47C_SELF_TEST')=='1':selftest()
    else:main()
