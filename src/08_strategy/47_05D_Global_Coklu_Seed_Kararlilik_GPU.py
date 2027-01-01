# -*- coding: utf-8 -*-
"""47.5D: five initialization seed blocks, frozen 47Y schedule; eight global configurations.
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

BASE_SEEDS=(47404,47414,47424,47434,47444)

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
    print('47.5D | multi-seed global stability | fixed 47Y | 269 IDs | GPU:',torch.cuda.get_device_name(0),flush=True)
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
    out=REPORT/('47_05D_GLOBAL_COKLU_SEED_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir(parents=True,exist_ok=False)
    proto=dict(status='RUNNING',train_ids=ids,base_seeds=list(BASE_SEEDS),seed_policy='LSTM base, GRU base+1; fixed sample schedule',schedule_sha256=sha(sp),pool_sha256=sha(pp),draws_per_model=len(ds),epochs=EPOCHS,K=K,batch=BATCH,hidden=HIDDEN,lr=LR,validation_weeks=1484,test_targets_numerically_parsed=False,torch_version=str(torch.__version__),gpu=torch.cuda.get_device_name(0),resume_supported=False)
    jsonwrite(proto,out/'47_05D_Protokol.json');print('OUT:',out,flush=True)
    device=torch.device('cuda');history=[];timings=[];scores=[]
    configs=[(s,k,'MIMO7') for s in PER for k in ('LSTM','GRU')]+[('1_day',k,'Recursive1') for k in ('LSTM','GRU')]
    def save_predictions(s,label,base_seed,pred):
        check(pred.shape==(len(valid),H) and np.isfinite(pred).all() and (pred>=0).all(),'forecast invalid')
        daily=[];weekly=[]
        for yy,(i,t,tau,y,naive) in zip(pred,valid):
            daily.extend((i,str(tau),h+1,float(y[h]),float(yy[h]),den[i]['MASE_gun_egitim_payda']) for h in range(H))
            weekly.append((i,str(tau),float(y.sum()),float(yy.sum()),den[i]['MASE_hafta_egitim_payda']))
        dd=pd.DataFrame(daily,columns=['kurum_id','tau_utc','gun_ileri','gercek','tahmin','payda']);ww=pd.DataFrame(weekly,columns=['kurum_id','tau_utc','gercek','tahmin','payda'])
        check(len(dd)==10388 and len(ww)==1484 and not dd.duplicated(['kurum_id','tau_utc','gun_ileri']).any() and not ww.duplicated(['kurum_id','tau_utc']).any(),'forecast keys')
        check(np.allclose(dd.groupby(['kurum_id','tau_utc'])[['gercek','tahmin']].sum().sort_index(),ww.set_index(['kurum_id','tau_utc'])[['gercek','tahmin']].sort_index(),rtol=1e-12,atol=.01),'weekly sums')
        stem=f'47_05D_{s}_{label}_{base_seed}'
        write(dd,out/(stem+'_Gun.tsv'));write(ww,out/(stem+'_Hafta.tsv'))
        for target,tab in [('GUN',dd),('HAFTA',ww)]:
            for i,g in tab.groupby('kurum_id'):
                scores.append(dict(hedef=target,olcek=s,model=label,base_seed=base_seed,kurum_id=i,**D['compute_metrics'](g.gercek,g.tahmin,float(g.payda.iloc[0]))))
        check(dd.kurum_id.nunique()==255 and ww.kurum_id.nunique()==255,'institution count')
    save_predictions('ortak','Naive_7',0,np.stack([a[-1] for a in valid]))
    for base_seed in BASE_SEEDS:
        for s,kind,strategy in configs:
            p=PER[s];label=kind+'_'+strategy;seed=base_seed+int(kind=='GRU')
            torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);np.random.seed(seed)
            torch.cuda.reset_peak_memory_stats();model=ForecastNet(kind,H if strategy=='MIMO7' else 1).to(device);opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
            torch.cuda.synchronize();start=time.perf_counter()
            for e in range(1,EPOCHS+1):
                dl=DataLoader(FrozenWindows(norm,ds.loc[ds.epoch==e],s),batch_size=BATCH,shuffle=False,num_workers=0,pin_memory=True)
                model.train();n=0;loss_sum=0.
                for x,y in dl:
                    x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True);opt.zero_grad(set_to_none=True)
                    loss=nn.functional.smooth_l1_loss(model(x),y if strategy=='MIMO7' else y[:,:1]);check(torch.isfinite(loss).item(),'invalid loss');loss.backward();gn=nn.utils.clip_grad_norm_(model.parameters(),1.);check(torch.isfinite(gn).item(),'invalid gradient');opt.step();n+=len(x);loss_sum+=loss.item()*len(x)
                check(n==17216,'epoch sample count');history.append(dict(olcek=s,model=label,base_seed=base_seed,init_seed=seed,epoch=e,n=n,train_loss=loss_sum/n));write(pd.DataFrame(history),out/'47_05D_Epoch_Train_Loss.tsv')
                cp=out/f'47_05D_{s}_{label}_{base_seed}_Checkpoint.pt';tmp=cp.with_suffix('.tmp');torch.save(dict(model_state=model.state_dict(),optimizer_state=opt.state_dict(),epoch=e,scale=s,kind=kind,strategy=strategy,base_seed=base_seed,init_seed=seed,schedule_sha256=SCHEDULE_HASH),tmp);tmp.replace(cp)
                print(f'{base_seed} {s} {label} epoch {e}/{EPOCHS} | n={n} | SmoothL1={loss_sum/n:.6f}',flush=True)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start;peak=torch.cuda.max_memory_allocated()/1048576;model.eval();pred=[]
            with torch.inference_mode():
                for k in range(0,len(valid),BATCH):
                    group=valid[k:k+BATCH];xx=np.stack([norm[i][s][(t-H)*p:t*p] for i,t,_,_,_ in group]);x=torch.from_numpy(xx[:,:,None]).to(device)
                    if strategy=='MIMO7':zz=model(x).cpu().numpy()
                    else:
                        lo=torch.tensor([-params[a[0]][s]['log_mean_train']/params[a[0]][s]['log_std_train'] for a in group],device=device,dtype=x.dtype)
                        hi=torch.tensor([(np.log1p(caps[a[0]])-params[a[0]][s]['log_mean_train'])/params[a[0]][s]['log_std_train'] for a in group],device=device,dtype=x.dtype)
                        zz=rollout(model,x,lo,hi).cpu().numpy()
                    pred.extend(D['inverse'](z,params[a[0]]['1_day'],caps[a[0]]) for z,a in zip(zz,group))
            save_predictions(s,label,base_seed,np.stack(pred));timings.append(dict(olcek=s,model=label,base_seed=base_seed,init_seed=seed,train_seconds=elapsed,parameters=sum(q.numel() for q in model.parameters()),gpu_peak_alloc_MiB=peak,checkpoint_saved=cp.is_file()));del model,opt;torch.cuda.empty_cache()
            write(pd.DataFrame(scores),out/'47_05D_Kurum_Bazli_Metrikler.tsv');write(pd.DataFrame(timings),out/'47_05D_Egitim_Timing.tsv')
            print('Completed',len(timings),'/40',flush=True)
    check(len(timings)==40 and len(scores)==41*2*255,'fit/score count')
    macro,summary,contrasts=seed_summary(pd.DataFrame(scores));write(macro,out/'47_05D_Seed_Makro.tsv');write(summary,out/'47_05D_Seed_Kararlilik.tsv');write(contrasts,out/'47_05D_Seed_Strateji_Farklari.tsv')
    print('\n=== SEED MAKRO MAE | EACH RUN ===\n'+macro.to_string(index=False));print('\n=== FIVE SEED STABILITY ===\n'+summary.to_string(index=False));print('\n=== MIMO - RECURSIVE PER SEED ===\n'+contrasts.to_string(index=False))
    proto.update(status='COMPLETE',fits=len(timings),score_rows=len(scores));jsonwrite(proto,out/'47_05D_Protokol.json');print('OUT:',out,'| COMPLETE | fixed sample schedule, no historical test target numeric conversion')

def seed_summary(sc):
    key=['hedef','olcek','model','base_seed','kurum_id'];check(not sc.duplicated(key).any(),'duplicate score');check(np.isfinite(sc.MAE).all(),'invalid MAE')
    groups=sc.groupby(key[:-1]);check(groups.kurum_id.nunique().eq(255).all(),'score coverage')
    macro=groups.MAE.mean().rename('makro_MAE').reset_index();baseline=macro[macro.model=='Naive_7'].set_index('hedef').makro_MAE
    check(len(baseline)==2 and set(baseline.index)=={'GUN','HAFTA'},'baseline coverage')
    m=macro[macro.model!='Naive_7'].copy();m['Naive_MAE']=m.hedef.map(baseline);m['fark_Naive']=m.makro_MAE-m.Naive_MAE;m['Naive_gecildi']=m.fark_Naive<0
    check(len(m)==80 and m.groupby(['hedef','olcek','model']).base_seed.apply(lambda x:set(x)==set(BASE_SEEDS)).all(),'seed coverage')
    summary=m.groupby(['hedef','olcek','model'],as_index=False).agg(n_seed=('base_seed','nunique'),ortalama_MAE=('makro_MAE','mean'),std_MAE=('makro_MAE','std'),min_MAE=('makro_MAE','min'),max_MAE=('makro_MAE','max'),Naive_gecilen_seed=('Naive_gecildi','sum'))
    pairs=[]
    for target in ('GUN','HAFTA'):
        for seed in BASE_SEEDS:
            g=m[(m.hedef==target)&(m.olcek=='1_day')&(m.base_seed==seed)].set_index('model').makro_MAE
            for kind in ('LSTM','GRU'):pairs.append(dict(hedef=target,base_seed=seed,model=kind,MIMO_minus_Recursive=float(g[kind+'_MIMO7']-g[kind+'_Recursive1'])))
    return m,summary,pd.DataFrame(pairs)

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
    fake=[]
    for target in ('GUN','HAFTA'):
        for i in range(255):
            fake.append(dict(hedef=target,olcek='ortak',model='Naive_7',base_seed=0,kurum_id=i,MAE=10.))
            for seed in BASE_SEEDS:
                for s in PER:
                    for kind in ('LSTM','GRU'):
                        for st in (('MIMO7','Recursive1') if s=='1_day' else ('MIMO7',)):
                            fake.append(dict(hedef=target,olcek=s,model=kind+'_'+st,base_seed=seed,kurum_id=i,MAE=8. if st=='Recursive1' else 9.))
    m,summary,pairs=seed_summary(pd.DataFrame(fake));check(len(m)==80 and len(summary)==16 and len(pairs)==20 and pairs.MIMO_minus_Recursive.eq(1.).all(),'seed summary')
    print('47.5D SELFTEST OK: synthetic shared pool, frozen order, six forward/backward, UTC slot, test exclusion')
if __name__=='__main__':
    if os.getenv('CESNET47D_MULTI_SELF_TEST')=='1':selftest()
    else:main()
