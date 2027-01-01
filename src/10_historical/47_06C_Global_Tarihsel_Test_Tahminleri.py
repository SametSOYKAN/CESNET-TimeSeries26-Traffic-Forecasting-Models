# -*- coding: utf-8 -*-
"""47.6C: frozen global checkpoint inference on historical common mask; no fit/scoring."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib, io, json, platform, re, runpy, sys, tarfile
from pathlib import Path
import importlib.metadata as md
import numpy as np
import pandas as pd
import torch
BASE=Path('/content/drive/MyDrive/Colab Notebooks');ROOT=BASE/'03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi';CODE=BASE/'06_Python_Kodları'
MASK=ROOT/'47_06A_TARIHSEL_TEST_ORTAK_MASKE_20261129T175257_954242Z'; LOCAL=ROOT/'47_06B_V1_1_YEREL_TARIHSEL_TEST_ENV_RESUME';OUT=ROOT/'47_06C_GLOBAL_TARIHSEL_TEST_RESUME'
DDIR=ROOT/'47_05D_GLOBAL_COKLU_SEED_20261125T224442_105721Z'; BDIR=ROOT/'47_03B_YEREL_GLOBAL_MIMARI_20261114T102508_018147Z'
FSHA='59fc83d2bdd5a1266c484fddefa85075125db44b8931078514aa8f842e2888d2'; MSHA='047f1620f4858bb63e990ab36dfd2b1179178e60d40f500c6f32ccb2284249ce'; PSHA='cbfae9831dbc9f2aa6e3a9966027cb9ed7558eacc0c25522a2ecb56211b65f39'; LSHA='9d8cd38e0305effd87f277c82967c635ebe38befc49c63ac4b5a659125f92ff2'; ASHA='1e0e75747068f7a526e4574ea3e4bb177ccd3d516de3ce6134095fa0696dc8b6'; YSHA='50b5da74533f8da707d920892719273eb3b9e9c81bf289d5162c9665aaa5201f'
FIRST=pd.Timestamp('2023-10-09T00:00:00Z');PER={'10_minutes':144,'1_hour':24,'1_day':1};TRAIN=631; H=7; BATCH=64; SEEDS=[47404,47414,47424,47434,47444]
CONFIGS=[(s,k,'MIMO7') for s in PER for k in ('LSTM','GRU')]+[('1_day',k,'Recursive1') for k in ('LSTM','GRU')]
DKEY=['kurum_id','tau_utc','gun_ufku'];WKEY=DKEY[:2];BASECOL=['gercek','payda','Naive_7@ortak']
DECISION='RUN_FROZEN_GLOBAL_HISTORICAL_FORECASTS';ENV='ACCEPT_DOCUMENTED_PYTHON_PATCH_FOR_GLOBAL_INFERENCE'

def check(x,msg):
    if not bool(x):raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def read(p):return pd.read_csv(p,sep='\t',encoding='utf-8-sig',float_precision='round_trip')
def atomic_json(p,x):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');q.replace(p)
def atomic_table(p,x):
    q=p.with_suffix(p.suffix+'.tmp');x.to_csv(q,sep='\t',index=False,encoding='utf-8-sig',float_format='%.17g');q.replace(p)
def name(s,k,st,b):return f'{k}_{st}@{s}__seed_{b}'
def keys(mask):
    w=mask[WKEY].copy().reset_index(drop=True);d=w.loc[w.index.repeat(7)].reset_index(drop=True);d['gun_ufku']=np.tile(np.arange(1,8),len(w));return d,w

def align(tab,keytab):
    ks=list(keytab.columns);check(not tab.duplicated(ks).any() and len(tab)==len(keytab),'missing/duplicate prediction keys')
    q=keytab.merge(tab,on=ks,how='left',validate='one_to_one',indicator=True,sort=False)
    check(q._merge.eq('both').all(),'unmatched prediction key');return q.drop(columns='_merge')

def prediction_tables(p,d,w):
    p=np.asarray(p,float);check(p.shape==(len(w),7) and np.isfinite(p).all() and (p>=0).all(),'invalid predictions')
    return d.assign(tahmin=p.ravel()),w.assign(tahmin=p.sum(1))
def validate_pair(d,w,dk,wk):
    check(list(d.columns)==DKEY+['tahmin'] and list(w.columns)==WKEY+['tahmin'],'prediction schema')
    d=align(d,dk);w=align(w,wk)
    a=d.tahmin.to_numpy(float);b=w.tahmin.to_numpy(float)
    check(np.isfinite(a).all() and np.isfinite(b).all() and (a>=0).all() and (b>=0).all(),'invalid forecasts')
    check(np.allclose(a.reshape(-1,7).sum(1),b,rtol=1e-12,atol=1e-6),'weekly forecast sum');return d,w

def environment(f,lp,versions,python,gpu,decision):
    j=f['replay_environments']; prior=j['J'];check('L4' in gpu and 'L4' in j['J_gpu'],'NVIDIA L4 required')
    check(set(versions)==set(prior) and versions==prior,'47.5J package mismatch: '+json.dumps({k:[prior.get(k),v] for k,v in versions.items() if prior.get(k)!=v}))
    saved=f['freeze_environment']['python'];replay=j['J_python'];tr=j['I'];check(replay in (saved,'3.13.18'),'unexpected J Python')
    check(lp['inference_environment']['frozen_python']==saved,'47.6B environment provenance')
    if python!=saved or python!=replay:
        check(saved=='3.13.16' and python=='3.13.18' and replay in ('3.13.16','3.13.18') and tr['saved_python']==saved and tr['current_python']==python and tr['policy']=='EXPLICIT_PATCH_TRANSITION_NOT_NUMERICAL_EQUIVALENCE','undocumented Python transition')
        check(decision==ENV,'explicit global inference environment decision required')
    return dict(frozen_python=saved,replay_python=replay,current_python=python,packages=versions,gpu=gpu,torch_cuda=str(torch.version.cuda),cudnn=torch.backends.cudnn.version(),numerical_equivalence_claimed=False,decision=decision,policy='MATCH_47J_PACKAGES_AND_L4_DOCUMENTED_PYTHON_PATCH')

def make_windows(a,ts,s,par,scale):
    p=PER[s];ts=np.asarray(ts,int);check((ts>=TRAIN).all(),'origin before training end')
    x=np.stack([a[(t-7)*p:t*p] for t in ts]);check(x.shape==(len(ts),7*p) and np.isfinite(x).all() and (x>=0).all(),'invalid history')
    return scale(x,par).astype(np.float32)

def infer(model,x,meta,st,rollout,inverse,device):
    result=[];model.eval()
    with torch.inference_mode():
        for j in range(0,len(x),BATCH):
            group=meta[j:j+BATCH];xx=torch.from_numpy(x[j:j+BATCH,:,None]).to(device)
            if st=='MIMO7':zz=model(xx).cpu().numpy()
            else:
                lo=torch.tensor([-p['log_mean_train']/p['log_std_train'] for p,c in group],device=xx.device,dtype=xx.dtype)
                hi=torch.tensor([(np.log1p(c)-p['log_mean_train'])/p['log_std_train'] for p,c in group],device=xx.device,dtype=xx.dtype)
                zz=rollout(model,xx,lo,hi).cpu().numpy()
            result.extend(inverse(z,p,c) for z,(p,c) in zip(zz,group))
    a=np.asarray(result,float);check(a.shape==(len(x),7) and np.isfinite(a).all() and (a>=0).all(),'invalid global outputs');return a

def main():
    check(os.environ.get('CESNET476C_DECISION')==DECISION,'explicit global historical forecast decision required')
    check(torch.cuda.is_available() and 'L4' in torch.cuda.get_device_name(0),'NVIDIA L4 GPU required')
    mp=MASK/'47_06A_Protokol.json';lp=LOCAL/'47_06B_Protokol.json';check(sha(mp)==PSHA and sha(lp)==LSHA,'mask/local protocol changed');m,l=js(mp),js(lp)
    check(m['status']=='MASK_COMPLETE' and l['status']=='LOCAL_FORECASTS_COMPLETE_NO_SCORING' and l['frozen_protocol_sha256']==m['frozen_protocol_sha256']==FSHA and l['mask_sha256']==MSHA and l['mask_protocol_sha256']==PSHA and l['archive_sha256']==m['archive_sha256']==ASHA,'protocol chain')
    check(not l['training'] and not l['scoring'] and (l['eligible_institutions'],l['eligible_weeks'],l['eligible_days'],l['n_models'],l['daily_predictions'],l['weekly_predictions'])==(256,5248,36736,14,514304,73472),'local counts/policy')
    for folder,p in ((MASK,m),(LOCAL,l)):
        for n,h in p['files'].items():check(sha(folder/n)==h,'artifact changed '+n)
    ap=CODE/'47_06A_v1_1_Tarihsel_Test_Ortak_Maske_Denetimi.py';bp=CODE/'47_06B_v1_1_Yerel_Tarihsel_Test_Ortam_Gecisi.py';check(sha(ap)==m['code_sha256'] and sha(bp)==l['code_sha256'],'source changed')
    A=runpy.run_path(str(ap),run_name='__476C_A__');L=runpy.run_path(str(bp),run_name='__476C_B__');f,ids=A['load_frozen']();check(f['schedule_sha256']==YSHA and f['policy']['seed_blocks']==SEEDS,'seed schedule')
    check({f'{k}_{st}@{s}' for s,k,st in CONFIGS}=={v for v in f['policy']['main_panel'] if v.startswith(('LSTM','GRU'))},'global panel')
    inv={r['path']:r for r in f['inventory']}
    def frozen(p):
        p=Path(p);check(str(p) in inv,'not frozen '+str(p));return p
    def lib(n):return runpy.run_path(str(frozen(CODE/n)),run_name='__476C_HELPER__')
    versions={k:md.version(k) for k in f['replay_environments']['J']};print('Current global environment:',platform.python_version(),versions,flush=True)
    env=environment(f,l,versions,platform.python_version(),torch.cuda.get_device_name(0),os.environ.get('CESNET476C_ENV_DECISION'));print('INFERENCE ENVIRONMENT:',json.dumps(env),flush=True)
    J=lib('47_05J_Yerel_Strateji_Global_Checkpoint_Denetimi.py');G=lib('47_05G_Tarihsel_Test_Oncesi_Protokol_Denetimi.py');P=lib('47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py');D=lib('47_04D_Global_LSTM_GRU_Gunluk_Direkt_7Gun_Pilot.py')
    maskpath=MASK/'47_06A_Ortak_Uygun_Kurum_Haftalar.tsv';check(sha(maskpath)==MSHA,'mask hash');mask=read(maskpath);mask['tau_utc']=pd.to_datetime(mask.tau_utc,utc=True).map(str);mask=mask.sort_values(['tau_utc','kurum_id']).reset_index(drop=True)
    check(len(mask)==5248 and mask.kurum_id.nunique()==256 and not mask.duplicated(WKEY).any() and set(mask.kurum_id)<=set(ids) and mask.ortak_maske.eq(True).all(),'mask keys')
    dates=pd.to_datetime(mask.tau_utc,utc=True);check((dates==FIRST+pd.to_timedelta(mask.tau_day,unit='D')).all() and dates.dt.weekday.eq(0).all() and dates.ge(pd.Timestamp(m['test_start'])).all() and (dates+pd.Timedelta(days=7)).le(pd.Timestamp(m['test_end_exclusive'])).all(),'mask dates')
    dk,wk=keys(mask);ld=read(LOCAL/'47_06B_Yerel_Gunluk.tsv');lw=read(LOCAL/'47_06B_Yerel_Haftalik.tsv');L['validate_tables'](ld,lw,mask);ld=align(ld,dk);lw=align(lw,wk)
    check(ld.payda.notna().all() and lw.payda.notna().all(),'local denominator mismatch');scalers=read(frozen(BDIR/'47_03B_Kurum_Olcek_Egitim_Scaler.tsv')).set_index(['kurum_id','olcek']);check(scalers.index.is_unique,'duplicate scaler')
    specs=[(s,k,st,b) for b in SEEDS for s,k,st in CONFIGS];check(len(specs)==40,'checkpoint count')
    OUT.mkdir(exist_ok=True);store=OUT/'checkpoints';store.mkdir(exist_ok=True);mf=OUT/'47_06C_Manifest.json'
    spec=dict(frozen_protocol_sha256=FSHA,mask_protocol_sha256=PSHA,mask_sha256=MSHA,local_protocol_sha256=LSHA,archive_sha256=ASHA,schedule_sha256=YSHA,code_sha256=sha(__file__),inference_environment=env,batch=BATCH,training=False,scoring=False,seed_aggregation=False,configuration_map=[dict(column=name(s,k,st,b),olcek=s,model=k+'_'+st,base_seed=b) for s,k,st,b in specs])
    if mf.exists():check(js(mf)==spec,'resume environment/manifest changed')
    else:atomic_json(mf,spec)
    mh=sha(mf);done={};pending=[]
    def paths(s,k,st,b):
        stem=f'47_05D_{s}_{k}_{st}_{b}';cp=frozen(DDIR/(stem+'_Checkpoint.pt'));return cp,store/(stem+'_Gun.tsv'),store/(stem+'_Hafta.tsv'),store/(stem+'.json')
    for s,k,st,b in specs:
        cp,dp,wp,rp=paths(s,k,st,b);label=name(s,k,st,b)
        if rp.exists():
            r=js(rp);check(r['column']==label and r['manifest_sha256']==mh and r['checkpoint_sha256']==inv[str(cp)]['sha256'] and r['daily_sha256']==sha(dp) and r['weekly_sha256']==sha(wp) and r['n_daily']==36736 and r['n_weekly']==5248,'resume receipt mismatch');done[label]=validate_pair(read(dp),read(wp),dk,wk)
        else:pending.append((s,k,st,b))
    print('47.6C | 256 institutions | 5248 weeks | 40 frozen checkpoints | pending:',len(pending),flush=True)
    if pending:
        axes=A['axes_from_archive']();_,n,calendar,origins=A['calendar'](axes);check(n==996 and len(origins)==37,'calendar changed');raw={int(i):{} for i in mask.kurum_id.unique()};seen=set()
        with tarfile.open(A['ARCHIVE'],'r|gz') as tar:
            for member in tar:
                if not member.isfile():continue
                z=re.fullmatch(r'institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv',member.name.replace('\\','/').lstrip('./'))
                if not z:continue
                s,i=z[1],int(z[2])
                if i not in raw:continue
                check((i,s) not in seen,'duplicate raw member');seen.add((i,s))
                with tar.extractfile(member) as stream:raw[i][s]=A['dense'](io.BytesIO(stream.read()),axes[s],s,n)
                if len(seen)%90==0:print('Loaded',len(seen),'/768',flush=True)
        check(seen=={(i,s) for i in raw for s in PER},'raw coverage')
        windows={s:np.empty((len(mask),H*p),np.float32) for s,p in PER.items()};params={};caps={}
        for i,g in mask.groupby('kurum_id'):
            i=int(i);a=raw.pop(i);ts=g.tau_day.to_numpy(int);ix=g.index.to_numpy(int)
            rec={s:A['summarize'](a[s],s,n,origins) for s in PER};eligible={r['tau_day'] for r in A['evaluate'](i,rec,origins,calendar) if r['ortak_maske']};check(eligible==set(ts),'mask reproduction mismatch')
            y=np.stack([a['1_day'][t:t+7] for t in ts]);naive=np.stack([a['1_day'][t-7:t] for t in ts]);check(np.array_equal(y,ld.gercek.to_numpy().reshape(-1,7)[ix]) and np.array_equal(naive,ld['Naive_7@ortak'].to_numpy().reshape(-1,7)[ix]),'local actual/Naive mismatch')
            params[i]={};caps[i]=max(1.,5.*float(np.nanmax(a['1_day'][:TRAIN])))
            for s,p in PER.items():
                par={c:float(scalers.loc[(i,s),c]) for c in ('log_mean_train','log_std_train')};check(np.isfinite(list(par.values())).all() and par['log_std_train']>0,'invalid train scaler')
                chk=P['fit_log_zscore'](a[s][:TRAIN*p]);check(all(np.isclose(chk[c],par[c],rtol=1e-8,atol=1e-8) for c in par),'train scaler mismatch');params[i][s]=par
                windows[s][ix]=make_windows(a[s],ts,s,par,D['scale'])
        check(all(np.isfinite(a).all() for a in windows.values()),'nonfinite input');print('All historical inputs, train-only scalers, caps, mask and local actuals verified',flush=True)
        meta=[(params[int(i)]['1_day'],caps[int(i)]) for i in mask.kurum_id]
        for s,k,st,b in pending:
            cp,dp,wp,rp=paths(s,k,st,b);label=name(s,k,st,b)
            try:
                state=torch.load(cp,map_location='cpu',weights_only=True);G['validate_cp'](state,s,k,st,b);model=J['ForecastNet'](k,7 if st=='MIMO7' else 1).cuda();model.load_state_dict(state['model_state'],strict=True)
                pred=infer(model,windows[s],meta,st,J['rollout'],D['inverse'],'cuda');d,w=prediction_tables(pred,dk,wk);d,w=validate_pair(d,w,dk,wk);atomic_table(dp,d);atomic_table(wp,w)
                r=dict(column=label,olcek=s,model=k+'_'+st,base_seed=b,manifest_sha256=mh,checkpoint_sha256=inv[str(cp)]['sha256'],daily_sha256=sha(dp),weekly_sha256=sha(wp),n_daily=len(d),n_weekly=len(w));atomic_json(rp,r);done[label]=(d,w);del model,state;print('GLOBAL',len(done),'/40',s,k,st,b,'FORECAST_COMPLETE',flush=True)
            except Exception as e:
                atomic_json(OUT/'47_06C_Last_Error.json',dict(column=label,error=repr(e),training=False,scoring=False));raise
    check(len(done)==40,'incomplete forecasts');d=ld[DKEY+BASECOL].copy();w=lw[WKEY+BASECOL].copy();rows=[];receipts={}
    for s,k,st,b in specs:
        label=name(s,k,st,b);dd,ww=done[label];d[label]=dd.tahmin.to_numpy();w[label]=ww.tahmin.to_numpy();_,_,_,rp=paths(s,k,st,b);receipts[rp.name]=sha(rp);rows.append(dict(olcek=s,model=k+'_'+st,base_seed=b,daily=len(dd),weekly=len(ww)))
    d=d.sort_values(DKEY);w=w.sort_values(WKEY);dp=OUT/'47_06C_Global_Gunluk.tsv';wp=OUT/'47_06C_Global_Haftalik.tsv';cov=OUT/'47_06C_Kapsam.tsv';atomic_table(dp,d);atomic_table(wp,w);atomic_table(cov,pd.DataFrame(rows))
    result=dict(status='GLOBAL_FORECASTS_COMPLETE_NO_SCORING',**spec,manifest_sha256=mh,eligible_institutions=256,eligible_weeks=5248,eligible_days=36736,n_configurations=8,n_checkpoints=40,daily_predictions=len(d)*40,weekly_predictions=len(w)*40,files={p.name:sha(p) for p in (dp,wp,cov)},receipts=receipts,test_targets_numerically_parsed=True)
    atomic_json(OUT/'47_06C_Protokol.json',result);print('=== GLOBAL FORECAST COVERAGE ===');print(pd.DataFrame(rows).to_string(index=False));print('Daily/weekly total:',result['daily_predictions'],result['weekly_predictions']);print('Protocol SHA256:',sha(OUT/'47_06C_Protokol.json'));print('OUT:',OUT,'| GLOBAL_FORECASTS_COMPLETE_NO_SCORING | no fit/tuning/seed averaging',flush=True)

def selftest():
    import tempfile
    here=Path(__file__).parent;J=runpy.run_path(str(here/'47_05J_Yerel_Strateji_Global_Checkpoint_Denetimi.py'),run_name='__TESTJ__');D=runpy.run_path(str(here/'47_04D_Global_LSTM_GRU_Gunluk_Direkt_7Gun_Pilot.py'),run_name='__TESTD__');G=runpy.run_path(str(here/'47_05G_Tarihsel_Test_Oncesi_Protokol_Denetimi.py'),run_name='__TESTG__');torch.set_num_threads(1)
    mask=pd.DataFrame(dict(kurum_id=[2,1],tau_utc=['2025-10-13 00:00:00+00:00']*2));dk,wk=keys(mask);a=np.arange(800,dtype=float);par={'log_mean_train':2.,'log_std_train':1.};ts=[735,742];x=make_windows(a,ts,'1_day',par,D['scale']);other=a.copy();other[735:742]=999;assert np.array_equal(x[0],make_windows(other,ts,'1_day',par,D['scale'])[0]);assert not np.array_equal(x[1],make_windows(other,ts,'1_day',par,D['scale'])[1])
    for k in ('LSTM','GRU'):
        for st in ('MIMO7','Recursive1'):
            net=J['ForecastNet'](k,7 if st=='MIMO7' else 1);state=dict(epoch=8,scale='1_day',kind=k,strategy=st,base_seed=47404,init_seed=47404+int(k=='GRU'),schedule_sha256=YSHA,model_state=net.state_dict());G['validate_cp'](state,'1_day',k,st,47404)
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'cp.pt';torch.save(state,p);net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)['model_state']);y=infer(net,x,[(par,1000.)]*2,st,J['rollout'],D['inverse'],'cpu');d,w=prediction_tables(y,dk,wk);dp=Path(td)/'d.tsv';atomic_table(dp,d);q,r=validate_pair(read(dp).sample(frac=1),w,dk,wk);assert np.allclose(q.tahmin,d.tahmin)
                for bad,bw in [(d.iloc[:-1],w),(d.assign(tahmin=-1),w),(d,w.assign(tahmin=-1)),(d,w.assign(tahmin=w.tahmin+1))]:
                    try:validate_pair(bad,bw,dk,wk)
                    except RuntimeError:pass
                    else:raise AssertionError('invalid forecast accepted')
    v={'torch':'x'};f={'freeze_environment':{'python':'3.13.16'},'replay_environments':{'J':v,'J_gpu':'NVIDIA L4','J_python':'3.13.16','I':{'saved_python':'3.13.16','current_python':'3.13.18','policy':'EXPLICIT_PATCH_TRANSITION_NOT_NUMERICAL_EQUIVALENCE'}}};l={'inference_environment':{'frozen_python':'3.13.16'}};assert environment(f,l,v,'3.13.18','NVIDIA L4',ENV)['numerical_equivalence_claimed'] is False
    for ver,py,gpu,dec in [(v,'3.13.18','NVIDIA L4',None),({'torch':'y'},'3.13.18','NVIDIA L4',ENV),(v,'3.13.19','NVIDIA L4',ENV),(v,'3.13.18','T4',ENV)]:
        try:environment(f,l,ver,py,gpu,dec)
        except RuntimeError:pass
        else:raise AssertionError('unexpected environment accepted')
    print('SELFTEST PASS: checkpoint metadata/loading, LSTM/GRU MIMO/recursive CPU inference, target perturbation, keys, TSV, weekly sum, invalid forecasts and environment guards')
if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    else:main()
