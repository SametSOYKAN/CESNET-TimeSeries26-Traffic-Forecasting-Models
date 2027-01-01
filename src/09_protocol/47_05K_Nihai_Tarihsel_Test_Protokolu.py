# -*- coding: utf-8 -*-
"""Freeze test protocol and file inventory; NO numerical test access or training.
Run on CPU in Colab. Only explicit consent to documented SARIMA exceptions.
"""
from pathlib import Path
import hashlib, json, os, platform, tempfile
import importlib.metadata as md
import numpy as np
import pandas as pd
BASE=Path('/content/drive/MyDrive/Colab Notebooks')
ROOT=BASE/'03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'
CODE=BASE/'06_Python_Kodları'
G=ROOT/'47_05G_TEST_ONCESI_PROTOKOL_ADAYI_20261125T231047_069338Z/47_05G_Protokol_Adayi.json'
H=ROOT/'47_05H_RIDGE_HGB_VALIDATION_REPLAY_RESUME'
I=ROOT/'47_05I_V1_4_SARIMA_ENV_RECOVERY_REVIEW_RESUME'
J=ROOT/'47_05J_YEREL_STRATEJI_GLOBAL_CHECKPOINT_REPLAY_RESUME'
D=ROOT/'47_05D_GLOBAL_COKLU_SEED_20261125T224442_105721Z'
Y=ROOT/'47_04Y_ORTAK_TRAIN_PENCERE_20261125T220516_037942Z'
A=ROOT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z'
ARCHIVE=BASE/'CESNET-TimeSeries26/institutions.tar.gz'
OUT=ROOT/'47_05K_NIHAI_TARIHSEL_TEST_PROTOKOLU'
GSHA='b80d6d6035d44213315d5075cc833cee7825bbd157b82d91e637b8b62237d64c'
ASHA='1e0e75747068f7a526e4574ea3e4bb177ccd3d516de3ce6134095fa0696dc8b6'
YSHA='50b5da74533f8da707d920892719273eb3b9e9c81bf289d5162c9665aaa5201f'
SCALES=('10_minutes','1_hour','1_day'); SEEDS=(47404,47414,47424,47434,47444)
LOCAL=('HGB_Direct7','HGB_Recursive1','Ridge_Direct7','Ridge_Recursive1')
GLOBAL=[(s,k+'_MIMO7') for s in SCALES for k in ('LSTM','GRU')]+[('1_day',k+'_Recursive1') for k in ('LSTM','GRU')]
EXCEPTIONS={(209,'10_minutes'),(38,'10_minutes'),(159,'10_minutes'),(245,'10_minutes'),(30,'1_day'),(79,'1_day')}
CONSENT='ACCEPT_SIX_DOCUMENTED_SARIMA_EXCEPTIONS'
def check(ok,msg):
    if not bool(ok):raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def js(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def read(p):return pd.read_csv(p,sep='\t',encoding='utf-8-sig')
def keys(rows,fields):return {tuple(r[k] for k in fields) for r in rows}
def exact(df,cols,expected,label):
    check(not df.duplicated(cols).any() and set(df[cols].itertuples(index=False,name=None))==set(expected),label+' keys mismatch')
def validate_review(rev,impact):
    exact(rev,['kurum_id','olcek'],EXCEPTIONS,'SARIMA review')
    check(rev.n_fail_daily.sum()==99 and rev.n_fail_weekly.sum()==23,'SARIMA review counts')
    check(rev.status.eq('REVIEW_REQUIRED').all() and not rev.optimizer_changed.astype(str).str.lower().isin(['true','1']).any(),'SARIMA review status')
    for c in ['max_abs_daily','max_abs_weekly','max_scaled_abs_daily','max_scaled_abs_weekly','mae_delta_daily','mae_delta_weekly']:
        check(np.isfinite(rev[c]).all(),c+' nonfinite')
    check(rev.max_abs_daily.max()<=.127001 and rev.max_abs_weekly.max()<=.889001,'review maximum changed')
    check(max(rev.max_scaled_abs_daily.max(),rev.max_scaled_abs_weekly.max())<=1e-6,'review scaled bound')
    exact(impact,['olcek'],[(s,) for s in SCALES],'SARIMA impact')
    for c in ['macro_mae_delta_daily','macro_mae_delta_weekly']:
        check(np.isfinite(impact[c]).all() and impact[c].abs().max()<.001,'SARIMA impact exceeds documented envelope')
def main():
    check(os.environ.get('CESNET475K_DECISION')==CONSENT,'Explicit exception acceptance required; no files changed')
    inventory={}
    def add(p,expected=None,role='source'):
        p=Path(p);check(p.is_file(),'missing '+str(p));k=str(p)
        if k not in inventory:inventory[k]=dict(path=k,bytes=p.stat().st_size,sha256=sha(p),role=role)
        if expected is not None:check(inventory[k]['sha256']==expected,'hash mismatch: '+k)
        return inventory[k]['sha256']
    add(G,GSHA);g=js(G);check(g['status']=='PROPOSED_NOT_AUTHORIZED','candidate status')
    for r in g['inventory']:add(r['path'],r['sha256'],r['role'])
    print('47G inventory verified',flush=True)
    yp=js(Y/'47_04Y_Protokol.json');ids=sorted(map(int,yp['train_ids']));check(len(set(ids))==269 and 281 not in ids,'cohort')
    add(Y/'47_04Y_Sabit_Egitim_Sirasi.tsv',YSHA);add(Y/'47_04Y_Ortak_Pencere_Havuzu.tsv',yp['pool_sha256'])
    mask=read(A/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv');vi=set(mask.kurum_id);check(len(mask)==1484 and len(vi)==255 and vi<=set(ids) and not mask.duplicated(['kurum_id','tau_utc']).any(),'validation mask')
    add(ARCHIVE,ASHA,'opaque_archive_bytes');print('Archive byte SHA256 verified (no target parsing)',flush=True)
    protocols={}
    for label,root,stem,status in [('H',H,'47_05H','COMPLETE_RIDGE_HGB_ONLY'),('I',I,'47_05I_v1_4','ENV_TRANSITION_REVIEW_REQUIRED_NOT_AUTHORIZED'),('J',J,'47_05J','REPLAY_COMPLETE_REVIEW_NOT_AUTHORIZED')]:
        p=root/(stem+'_Protokol.json');ph=add(p);obj=js(p);check(obj['status']==status and obj['test_authorized'] is False and obj['test_targets_numerically_parsed'] is False,label+' protocol state');mp=root/(stem+'_Manifest.json');add(mp,obj['manifest_sha256']);protocols[label]=(obj,js(mp),ph)
    h,hm,hh=protocols['H'];i,im,ih=protocols['I'];j,jm,jh=protocols['J']
    check(h['archive_sha256']==i['archive_sha256']==jm['archive_sha256']==ASHA,'archive chain')
    check(jm['H_protocol_sha256']==hh and jm['I_protocol_sha256']==ih and jm['candidate_sha256']==GSHA,'J protocol chain')
    check(h['models']==1614 and h['replayed']==1530 and h['fit_only']==84,'H counts')
    check(i['models']==807 and i['strict_pass']==759 and i['review_required']==6 and i['fit_only']==42 and i['optimizer_changed']==0 and i['fit_python_counts']=={'3.13.16':748,'3.13.18':59},'I counts/provenance')
    check(j['local_fits']==3766 and j['local_config_records']==1076 and j['global_checkpoints']==40 and j['local_review']==j['global_review']==0 and j['sarima_review']==6,'J counts')
    add(CODE/'47_05H_Ridge_HGB_Dogrulama_Tekrar_Uretimi.py',hm['code_sha256'],'code')
    add(CODE/'47_05I_v1_4_SARIMA_Python_Ortam_Gecisi_Devam.py',im['code_sha256'],'code')
    add(CODE/'47_05I_SARIMA_Dogrulama_Tekrar_Uretimi.py',im['current_manifest']['code_sha256'],'code')
    add(CODE/'47_05J_Yerel_Strateji_Global_Checkpoint_Denetimi.py',jm['code_sha256'],'code')
    add(CODE/'47_05G_Tarihsel_Test_Oncesi_Protokol_Denetimi.py',jm['extra_helper_sha256'],'code')
    for p,v in jm['reference_sha256'].items():add(p,v)
    for p in [H/'47_05H_Tekrar_Uretim_Denetimi.tsv',H/'47_05H_Ozet.tsv',I/'47_05I_v1_4_Tekrar_Uretim_Denetimi.tsv',I/'47_05I_v1_4_Ozet.tsv',I/'47_05I_v1_4_Review.tsv',I/'47_05I_v1_4_MAE_Etkisi.tsv',I/'47_05I_v1_4_Optimizer_Changes.tsv',J/'47_05J_Yerel_Denetim.tsv',J/'47_05J_Global_Denetim.tsv']:add(p)
    hd=read(H/'47_05H_Tekrar_Uretim_Denetimi.tsv');idat=read(I/'47_05I_v1_4_Tekrar_Uretim_Denetimi.tsv');ld=read(J/'47_05J_Yerel_Denetim.tsv');gd=read(J/'47_05J_Global_Denetim.tsv')
    exact(hd,['kurum_id','olcek','model'],[(x,s,k) for x in ids for s in SCALES for k in ('Ridge','HGB')],'H')
    exact(idat,['kurum_id','olcek'],[(x,s) for x in ids for s in SCALES],'I')
    exact(ld,['kurum_id','model'],[(x,k) for x in ids for k in LOCAL],'J local')
    exact(gd,['olcek','model','base_seed'],[(s,k,b) for s,k in GLOBAL for b in SEEDS],'J global')
    for df,label in [(hd,'H'),(ld,'J local')]:check(df.status.eq(np.where(df.kurum_id.isin(vi),'REPLAY_PASS','FIT_ONLY_NO_VALIDATION')).all(),label+' status')
    expected=['REVIEW_REQUIRED' if (r.kurum_id,r.olcek) in EXCEPTIONS else 'REPLAY_PASS' if r.kurum_id in vi else 'FIT_ONLY_NO_VALIDATION' for r in idat.itertuples()];check(idat.status.tolist()==expected,'I statuses')
    check(gd.status.eq('REPLAY_PASS').all() and gd.n_fail_daily.sum()==gd.n_fail_weekly.sum()==0,'J global replay')
    check(ld.n_fail_daily.sum()==ld.n_fail_weekly.sum()==0 and ld.n_daily.sum()==41552 and ld.n_weekly.sum()==5936 and gd.n_daily.sum()==415520 and gd.n_weekly.sum()==59360,'J prediction counts')
    rev=read(I/'47_05I_v1_4_Review.tsv');impact=read(I/'47_05I_v1_4_MAE_Etkisi.tsv');validate_review(rev,impact)
    validate_review(idat[idat.status.eq('REVIEW_REQUIRED')],impact)
    check(read(I/'47_05I_v1_4_Optimizer_Changes.tsv').empty,'optimizer changes')
    for x in ids:
        for root,table,cols,expected_count in [(H,hd,['kurum_id','olcek','model'],6),(J,ld,['kurum_id','model'],4)]:
            rp=root/'models'/f'{x}.json';add(rp);r=js(rp);check(r['kurum_id']==x and len(r['rows'])==expected_count,'bundle receipt')
            check(keys(r['rows'],cols)==set(table.loc[table.kurum_id==x,cols].itertuples(index=False,name=None)),'bundle receipt keys')
            check(all(rr['status']==('REPLAY_PASS' if x in vi else 'FIT_ONLY_NO_VALIDATION') for rr in r['rows']),'bundle receipt status')
            if root==J:check(r['manifest_sha256']==j['manifest_sha256'],'J receipt manifest')
            add(root/'models'/f'{x}.joblib',r['sha256'],'local_bundle')
    print('Local bundle hashes verified: 538 /538',flush=True)
    seen=set()
    for r in i['model_inventory']:
        p=Path(r['path']);add(p,r['sha256'],'sarima_parameters');v=js(p);key=(int(v['kurum_id']),v['olcek']);check(key not in seen and v['converged'] is True and np.isfinite(v['params']).all() and len(v['params'])>0,'SARIMA record invalid');seen.add(key)
    check(len(i['model_inventory'])==807 and seen=={(x,s) for x in ids for s in SCALES},'SARIMA inventory keys')
    for s,k in GLOBAL:
        for b in SEEDS:
            stem=f'47_05D_{s}_{k}_{b}';cp=D/(stem+'_Checkpoint.pt');rp=J/(stem+'_Replay.json');add(rp);r=js(rp);check((r['olcek'],r['model'],r['base_seed'])==(s,k,b) and r['manifest_sha256']==j['manifest_sha256'] and r['status']=='REPLAY_PASS' and r['daily']['n_fail']==r['weekly']['n_fail']==0 and r['daily']['n']==10388 and r['weekly']['n']==1484,'global receipt mismatch');add(cp,r['checkpoint_sha256'],'checkpoint')
    add(Path(__file__),role='code')
    print('SARIMA parameter records: 807 | global checkpoints: 40 | 6 exceptions retained',flush=True)
    policy=dict(train_start='2023-10-09T00:00:00Z',train_end_exclusive='2025-07-01T00:00:00Z',validation_end_exclusive='2025-10-09T00:00:00Z',test_start='2025-10-09T00:00:00Z',test_end_rule='last common calendar day of three UTC axes; only full Monday-Sunday weeks within test; no error-based date selection',origin='Monday 00:00 UTC; fixed seven-day horizon; only observations strictly before origin used for inputs and state',candidate_ids=ids,validation_ids=sorted(map(int,vi)),excluded_id=281,mask='Both prior 7 and target 7 calendar days complete at all three scales and daily aggregates agree (absolute tolerance 1e-6, rtol 0); for each scale additionally trailing 631 days >=85% finite, final seasonal lag (144,24,7) complete, for SARIMA; exclude only by common data rules, not model error; report reason and counts before forecasts',prediction_failure='stop and report; do not silently drop failed model or keys',fit='reuse all frozen local bundles, SARIMA parameters, 40 global checkpoints; no retraining; SARIMA filtering on trailing 631 days only, no refit; train-only scalers, caps, MASE denominators',main_panel=['Naive_7@ortak']+[f'{k}@{s}' for s in SCALES for k in ('Ridge','HGB','SARIMA')]+[f'{k}@{s}' for s,k in GLOBAL],daily_control_panel=['Naive_7@ortak']+[f'{k}@1_day_47A' for k in LOCAL]+[f'{k}@{s}' for s,k in GLOBAL if s=='1_day'],seed_blocks=list(SEEDS),seed_policy='compute metrics separately for each seed and institution then average seed metrics; not prediction ensemble; report seed dispersion; no best seed selection; undefined metrics reported with counts',metrics='macro institution MAE primary; median institution MAE, ranks; SMAPE, RMSE, WAPE, MASE, R2 secondary using original formulas; weekly sum 7 daily forecasts; undefined denominators retained as missing; report defined counts',inference='paired institution bootstrap 10000 seed 47 pointwise; paired Wilcoxon plus Holm across panels and entire 378 rows; fixed seed/week conditional, duplicate contrasts and dependence noted',validation_comparison='report original full and common-institution validation/test coverage; compare within same institutions, different weeks, no claim of independent blind test or causal period effect',no_test_based_tuning=True,no_profile_selection=True,historical_test_blind=False)
    check(len(policy['main_panel'])==18 and len(policy['daily_control_panel'])==9,'panel size')
    result=dict(status='FROZEN_PROTOCOL_NO_TEST_RUN',test_authorized=False,requires_explicit_test_execution=True,test_targets_numerically_parsed=False,archive_sha256=ASHA,schedule_sha256=YSHA,candidate_sha256=GSHA,exception_decision=CONSENT,exception_note='Six SARIMA strict failures remain REVIEW_REQUIRED. Retained as documented post-validation numerical exceptions; no change to original strict tolerance. Observed impact small; not equivalence proof on test.',strict_tolerance={'atol':.001,'rtol':1e-9},sarima_review_records=rev[['kurum_id','olcek','n_fail_daily','n_fail_weekly','max_abs_daily','max_abs_weekly','mae_delta_daily','mae_delta_weekly']].sort_values(['kurum_id','olcek']).to_dict('records'),sarima_python=i['fit_python_counts'],freeze_environment={'python':platform.python_version(),'packages':{k:md.version(k) for k in ['numpy','pandas','scipy','scikit-learn','statsmodels','joblib','torch']}},replay_environments={'H':hm['versions'],'H_python':hm['python'],'I':i['environment_transition'],'J':jm['versions'],'J_python':jm['python'],'J_gpu':jm['gpu']},policy=policy,inventory=sorted(inventory.values(),key=lambda r:r['path']))
    OUT.mkdir(exist_ok=True);p=OUT/'47_05K_Nihai_Protokol.json';payload=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if p.exists():check(js(p)==result,'frozen protocol differs; do not overwrite')
    else:
        tmp=p.with_suffix('.tmp');tmp.write_text(payload,encoding='utf8');tmp.replace(p)
    print('Inventory files:',len(inventory));print('Frozen protocol SHA256:',sha(p));print('OUT:',OUT,'| FROZEN_PROTOCOL_NO_TEST_RUN | no numeric test targets | no training')
def selftest():
    r=pd.DataFrame([dict(kurum_id=x,olcek=s,n_fail_daily=99 if x==209 else 0,n_fail_weekly=23 if x==209 else 0,status='REVIEW_REQUIRED',optimizer_changed=False,max_abs_daily=.127,max_abs_weekly=.888999,max_scaled_abs_daily=5e-7,max_scaled_abs_weekly=5e-7,mae_delta_daily=.01,mae_delta_weekly=.1) for x,s in EXCEPTIONS]);m=pd.DataFrame({'olcek':SCALES,'macro_mae_delta_daily':[0,0,0],'macro_mae_delta_weekly':[0,0,0]});validate_review(r,m)
    for bad in [r.iloc[:-1],r.assign(optimizer_changed=True),r.assign(max_abs_daily=1),r.assign(max_scaled_abs_daily=1e-3)]:
        try:validate_review(bad,m)
        except RuntimeError:pass
        else:raise AssertionError('invalid review accepted')
    try:validate_review(r,m.assign(macro_mae_delta_weekly=.01))
    except RuntimeError:pass
    else:raise AssertionError('MAE discrepancy accepted')
    print('SELFTEST PASS: exact exceptions, missing record, optimizer change, deviation bounds, MAE impact')
if __name__=='__main__':
    import sys
    if '--self-test' in sys.argv:selftest()
    else:main()
