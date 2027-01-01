# -*- coding: utf-8 -*-
"""47.5J: local strategy replay plus global checkpoint inference, validation only.
Run on Colab GPU. No historical test target is numerically converted.
"""
import hashlib, io, json, os, re, runpy, tarfile, time, platform
import importlib.metadata as md
import joblib
from threadpoolctl import threadpool_limits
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


GDIR=REPORT/'47_05G_TEST_ONCESI_PROTOKOL_ADAYI_20261125T231047_069338Z'
HDIR=REPORT/'47_05H_RIDGE_HGB_VALIDATION_REPLAY_RESUME'
IDIR=REPORT/'47_05I_V1_4_SARIMA_ENV_RECOVERY_REVIEW_RESUME'
ADIR=REPORT/'47_05A_YEREL_STRATEJI_KONTROL_20261125T222137_337706Z'
DDIR=REPORT/'47_05D_GLOBAL_COKLU_SEED_20261125T224442_105721Z'
OUT=REPORT/'47_05J_YEREL_STRATEJI_GLOBAL_CHECKPOINT_REPLAY_RESUME'
ATOL=.001; RTOL=1e-9
ARCHIVE_SHA='1e0e75747068f7a526e4574ea3e4bb177ccd3d516de3ce6134095fa0696dc8b6'
G_SHA='b80d6d6035d44213315d5075cc833cee7825bbd157b82d91e637b8b62237d64c'
def filehash(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def atomic(p,v):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');t.replace(p)
def preflight():
    gp=GDIR/'47_05G_Protokol_Adayi.json';check(filehash(gp)==G_SHA,'candidate mismatch');g=js(gp)
    check(g['status']=='PROPOSED_NOT_AUTHORIZED','candidate status')
    for item in g['inventory']:check(filehash(item['path'])==item['sha256'],'source changed '+item['path'])
    hp=HDIR/'47_05H_Protokol.json';ip=IDIR/'47_05I_v1_4_Protokol.json';h=js(hp);i=js(ip)
    check(h['status']=='COMPLETE_RIDGE_HGB_ONLY' and h['models']==1614 and h['manifest_sha256']==filehash(HDIR/'47_05H_Manifest.json'),'47H incomplete')
    check(i['status']=='ENV_TRANSITION_REVIEW_REQUIRED_NOT_AUTHORIZED' and i['models']==807 and i['strict_pass']==759 and i['review_required']==6 and i['fit_only']==42 and i['optimizer_changed']==0 and not i['test_authorized'],'47I state changed')
    check(i['manifest_sha256']==filehash(IDIR/'47_05I_v1_4_Manifest.json'),'47I manifest mismatch')
    check(h['archive_sha256']==i['archive_sha256']==filehash(ARCHIVE)==ARCHIVE_SHA,'archive hash mismatch')
    ids=sorted(map(int,js(YDIR/'47_04Y_Protokol.json')['train_ids']))
    for k in ids:
        r=js(HDIR/'models'/f'{k}.json');check(r['kurum_id']==k and len(r['rows'])==6 and filehash(HDIR/'models'/f'{k}.joblib')==r['sha256'],'47H bundle mismatch')
    check(len(i['model_inventory'])==807 and len({r['path'] for r in i['model_inventory']})==807,'47I inventory')
    for r in i['model_inventory']:check(filehash(r['path'])==r['sha256'],'47I model hash mismatch')
    refs=[ADIR/'47_05A_Gunluk.tsv',ADIR/'47_05A_Haftalik.tsv']
    for b in BASE_SEEDS:
        for s,k,st in configs():
            for suf in ('Gun','Hafta'):refs.append(DDIR/f'47_05D_{s}_{k}_{st}_{b}_{suf}.tsv')
    return dict(candidate_sha256=G_SHA,archive_sha256=ARCHIVE_SHA,H_protocol_sha256=filehash(hp),I_protocol_sha256=filehash(ip),reference_sha256={str(p):filehash(p) for p in refs},code_sha256=filehash(__file__),extra_helper_sha256=filehash(CODE/'47_05G_Tarihsel_Test_Oncesi_Protokol_Denetimi.py'),versions={k:md.version(k) for k in ['numpy','pandas','scipy','scikit-learn','joblib','torch']},python=platform.python_version(),gpu=torch.cuda.get_device_name(0),atol=ATOL,rtol=RTOL,test_authorized=False)
def configs():return [(s,k,'MIMO7') for s in PER for k in ('LSTM','GRU')]+[('1_day',k,'Recursive1') for k in ('LSTM','GRU')]
def compare(pred,ref,label):
    a=np.asarray(pred,float);b=np.asarray(ref,float);check(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all() and (a>=0).all() and (b>=0).all(),label+' invalid shape/value')
    d=np.abs(a-b);return dict(n=int(d.size),n_fail=int((d>ATOL+RTOL*np.abs(b)).sum()),max_abs=float(d.max()) if d.size else None)
def reference(tab, valid, daily):
    keys=['kurum_id','tau_utc']+(['gun_ileri'] if daily else [])
    tab=tab.rename(columns={'gun_ufku':'gun_ileri'}).copy();tab['tau_utc']=pd.to_datetime(tab.tau_utc,utc=True)
    rows=[]
    for i,t,tau,y,n in valid:
        rows.extend([(i,tau,h+1,float(v)) for h,v in enumerate(y)] if daily else [(i,tau,float(y.sum()))])
    check(len(tab)==len(rows),'reference count mismatch')
    r=pd.DataFrame(rows,columns=keys+['actual']).merge(tab[keys+['gercek','tahmin']],on=keys,how='left',validate='one_to_one',indicator=True,sort=False)
    check(len(r)==len(rows) and r._merge.eq('both').all() and np.allclose(r.actual,r.gercek,rtol=1e-12,atol=1e-6),'reference keys / actual mismatch')
    return r.tahmin.to_numpy(float)
def assess(pred,d,w):
    a=compare(pred.ravel(),d,'daily');b=compare(pred.sum(1),w,'weekly');return dict(status='REVIEW_REQUIRED' if a['n_fail'] or b['n_fail'] else ('REPLAY_PASS' if a['n'] else 'FIT_ONLY_NO_VALIDATION'),daily=a,weekly=b)
def main():
    check(torch.cuda.is_available(),'NVIDIA GPU gerekli')
    check('L4' in torch.cuda.get_device_name(0),'Use NVIDIA L4 for checkpoint replay')
    frozen=preflight()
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
    _,_,cohort,mask,daily_params,_=D['read_protocol']();check(set(cohort)-set(ids)=={281} and len(mask)==1484 and mask.kurum_id.nunique()==255 and set(mask.kurum_id).issubset(ids),'mask/cohort mismatch')
    mask=mask.sort_values(['tau_utc','kurum_id']).reset_index(drop=True)
    rdir,den,ref=D['load_matched_ridge_reference']();check(rdir==RIDGE,'unexpected 47B source')
    scalers=read(B/'47_03B_Kurum_Olcek_Egitim_Scaler.tsv').set_index(['kurum_id','olcek']);check(scalers.index.is_unique,'duplicate scalers')
    axes={s:a.tz_convert('UTC').as_unit('ns') for s,a in lib['read_axes']().items()}
    raw={i:{} for i in ids};seen=set()
    print('47.5J | validation-only local strategy and global checkpoint replay | fixed 47Y | 269 IDs | GPU:',torch.cuda.get_device_name(0),flush=True)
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
    # All data above is strictly pre-test. 47A used float64 daily normalized arrays.
    AL=runpy.run_path(str(CODE/'47_05A_Yerel_Direct7_Recursive_Gunluk_Kontrolu.py'),run_name='__475J_A__')
    GL=runpy.run_path(str(CODE/'47_05G_Tarihsel_Test_Oncesi_Protokol_Denetimi.py'),run_name='__475J_G__')
    ar=read(ADIR/'47_05A_Gunluk.tsv');aw=read(ADIR/'47_05A_Haftalik.tsv')
    groups={i:[v for v in valid if v[0]==i] for i in ids}
    OUT.mkdir(exist_ok=True);store=OUT/'models';store.mkdir(exist_ok=True);mp=OUT/'47_05J_Manifest.json'
    if mp.exists():check(js(mp)==frozen,'resume manifest changed')
    else:atomic(mp,frozen)
    local=[];glob=[]
    with threadpool_limits(limits=1):
        for j,i in enumerate(ids,1):
            cp=store/f'{i}.joblib';rp=store/f'{i}.json';v=groups[i]
            if rp.exists():
                r=js(rp);check(r['kurum_id']==i and r['sha256']==filehash(cp) and r['manifest_sha256']==filehash(mp) and len(r['rows'])==4,'resume bundle mismatch');local.extend(r['rows']);continue
            a=raw[i]['1_day'];par=daily_params[i];check(all(np.isclose(par[c],params[i]['1_day'][c],rtol=1e-8,atol=1e-8) for c in par),'daily scaler mismatch')
            z=D['scale'](a,par);ts=ds.loc[ds.kurum_id==i,'tau_train_day'].to_numpy(int);x,y=AL['matrix'](z[:TRAIN],ts)
            fits={};rows=[];hist=z[np.array([t for _,t,_,_,_ in v],dtype=int)[:,None]+np.arange(-H,0)]
            for k in ('Ridge','HGB'):
                fs=[AL['estimator'](k).fit(x,y[:,h]) for h in range(H)];fits[k]=fs
                pred=AL['forecast'](fs,hist,par['log_mean_train'],par['log_std_train'],caps[i]) if v else (np.empty((0,7)),np.empty((0,7)))
                for st,pr in zip(('Direct7','Recursive1'),pred):
                    label=k+'_'+st;d=reference(ar[(ar.kurum_id==i)&(ar.model==label)],v,True) if v else np.empty(0);w=reference(aw[(aw.kurum_id==i)&(aw.model==label)],v,False) if v else np.empty(0)
                    rows.append(dict(kurum_id=i,model=label,**assess(pr,d,w)))
            tmp=cp.with_suffix('.tmp');joblib.dump(dict(kurum_id=i,models=fits,scaler=par,cap=caps[i],manifest_sha256=filehash(mp)),tmp,compress=3);tmp.replace(cp)
            atomic(rp,dict(kurum_id=i,sha256=filehash(cp),manifest_sha256=filehash(mp),rows=rows));local.extend(rows)
            if j%25==0 or j==len(ids):print('LOCAL',j,'/269',flush=True)
    check(len(local)==1076,'local coverage');del raw
    for b in BASE_SEEDS:
        for s,k,st in configs():
            label=k+'_'+st;stem=f'47_05D_{s}_{label}_{b}';cp=DDIR/(stem+'_Checkpoint.pt');rp=OUT/(stem+'_Replay.json')
            if rp.exists():
                r=js(rp);check(r['checkpoint_sha256']==filehash(cp) and r['manifest_sha256']==filehash(mp),'global resume mismatch');glob.append(r);continue
            state=torch.load(cp,map_location='cpu',weights_only=True);GL['validate_cp'](state,s,k,st,b)
            model=ForecastNet(k,7 if st=='MIMO7' else 1).cuda();model.load_state_dict(state['model_state']);model.eval();pred=[];p=PER[s]
            with torch.inference_mode():
                for j in range(0,len(valid),BATCH):
                    group=valid[j:j+BATCH];xx=np.stack([norm[i][s][(t-H)*p:t*p] for i,t,_,_,_ in group]);x=torch.from_numpy(xx[:,:,None]).cuda()
                    if st=='MIMO7':zz=model(x).cpu().numpy()
                    else:
                        lo=torch.tensor([-params[a[0]][s]['log_mean_train']/params[a[0]][s]['log_std_train'] for a in group],device=x.device,dtype=x.dtype)
                        hi=torch.tensor([(np.log1p(caps[a[0]])-params[a[0]][s]['log_mean_train'])/params[a[0]][s]['log_std_train'] for a in group],device=x.device,dtype=x.dtype)
                        zz=rollout(model,x,lo,hi).cpu().numpy()
                    pred.extend(D['inverse'](z,params[a[0]]['1_day'],caps[a[0]]) for z,a in zip(zz,group))
            r=dict(olcek=s,model=label,base_seed=b,checkpoint_sha256=filehash(cp),manifest_sha256=filehash(mp),**assess(np.stack(pred),reference(read(DDIR/(stem+'_Gun.tsv')),valid,True),reference(read(DDIR/(stem+'_Hafta.tsv')),valid,False)))
            atomic(rp,r);glob.append(r);del model,state;print('GLOBAL',len(glob),'/40',s,label,b,r['status'],flush=True)
    check(len(glob)==40,'global count')
    def flat(rows):
        return pd.DataFrame([{**{k:v for k,v in r.items() if k not in ('daily','weekly')},**{f'{k}_{z}':v for z in ('daily','weekly') for k,v in r[z].items()}} for r in rows])
    l=flat(local);g=flat(glob);check(l.n_daily.sum()==41552 and l.n_weekly.sum()==5936 and g.n_daily.sum()==415520 and g.n_weekly.sum()==59360,'prediction counts')
    write(l,OUT/'47_05J_Yerel_Denetim.tsv');write(g,OUT/'47_05J_Global_Denetim.tsv')
    print('=== LOCAL ===');print(l.groupby(['model','status']).size().to_string());print('=== GLOBAL ===');print(g[['olcek','model','base_seed','status','n_fail_daily','n_fail_weekly','max_abs_daily','max_abs_weekly']].to_string(index=False))
    print('=== LOCAL REVIEWS ===');print(l[l.status=='REVIEW_REQUIRED'].to_string(index=False))
    atomic(OUT/'47_05J_Protokol.json',dict(status='REPLAY_COMPLETE_REVIEW_NOT_AUTHORIZED',manifest_sha256=filehash(mp),local_fits=3766,local_config_records=len(l),global_checkpoints=len(g),local_review=int(l.status.eq('REVIEW_REQUIRED').sum()),global_review=int(g.status.eq('REVIEW_REQUIRED').sum()),sarima_review=6,test_authorized=False,test_targets_numerically_parsed=False))
    print('OUT:',OUT,'| REPLAY_COMPLETE_REVIEW_NOT_AUTHORIZED | no test targets numerically parsed')

def selftest():
    t=pd.Timestamp('2025-07-07',tz='UTC');v=[(1,7,t,np.arange(7.)+1,np.ones(7))];d=pd.DataFrame(dict(kurum_id=1,tau_utc=t,gun_ileri=range(1,8),gercek=np.arange(7.)+1,tahmin=np.arange(7.)+1));w=pd.DataFrame(dict(kurum_id=[1],tau_utc=[t],gercek=[28.],tahmin=[28.]));a=reference(d.sample(frac=1),v,True);b=reference(w,v,False);assert assess(a.reshape(1,7),a,b)['status']=='REPLAY_PASS';assert assess(a.reshape(1,7)+.1,a,b)['status']=='REVIEW_REQUIRED';assert assess(np.empty((0,7)),[],[])['status']=='FIT_ONLY_NO_VALIDATION'
    try:reference(d.iloc[:-1],v,True)
    except RuntimeError:pass
    else:raise AssertionError('missing keys accepted')
    v2=[(2,7,t,np.arange(7.)+11,np.ones(7)),*v];d2=d.copy();d2['kurum_id']=2;d2[['gercek','tahmin']]+=10;assert np.array_equal(reference(pd.concat([d,d2]).sample(frac=1),v2,True),np.r_[np.arange(7.)+11,np.arange(7.)+1])
    torch.set_num_threads(1)
    for k in ('LSTM','GRU'):
        m=ForecastNet(k,1);assert rollout(m,torch.ones(2,7,1),torch.zeros(2),torch.ones(2)).shape==(2,7)
    print('SELFTEST OK: key alignment, missing key rejection, tolerance review, fit-only, recurrent rollout')
if __name__=='__main__':
    import sys
    if '--self-test' in sys.argv:selftest()
    else:main()
