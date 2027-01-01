# -*- coding: utf-8 -*-
"""47.5G: pre-test inventory and proposed protocol; NO archive contents or test targets read.
CPU. Does not authorize or perform historical testing. No previous outputs overwritten.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, platform, tempfile
import importlib.metadata as md
import pandas as pd
import numpy as np
BASE=Path('/content/drive/MyDrive/Colab Notebooks')
ROOT=BASE/'03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'
CODE=BASE/'06_Python_Kodları'
DIRS={
 'A':'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z',
 'B':'47_04B_RIDGE_PILOT_20261114T021438_189254Z',
 'H':'47_04H_HGB_270_TAM_RESUME','L':'47_04L_SARIMA_270_TAM_RESUME',
 'N':'47_04N_SARIMA_YAKINSAMA_KURTARMA','O':'47_04O_YEREL_3_MODEL_ESLESIK_KARSILASTIRMA',
 'V':'47_04V_ALTI_MODEL_ESLESIK_20261125T212354_730197Z',
 'P':'47_03B_YEREL_GLOBAL_MIMARI_20261114T102508_018147Z',
 'Y':'47_04Y_ORTAK_TRAIN_PENCERE_20261125T220516_037942Z',
 'S':'47_05A_YEREL_STRATEJI_KONTROL_20261125T222137_337706Z',
 'D':'47_05D_GLOBAL_COKLU_SEED_20261125T224442_105721Z',
 'E':'47_05E_GUNCEL_ESLESIK_20261125T225748_704107Z',
 'F':'47_05F_KURUM_PROFIL_20261125T230422_737661Z'}
FILES={
 'A':['47_04A_Ozet.json','47_04A_Ilk_Yil_Kurum_Kohortu.tsv','47_04A_Ortak_Uygun_Kurum_Haftalar.tsv'],
 'B':['47_04B_Pilot_Ozet.json','47_04B_Egitim_Kayitlari.tsv','47_04B_Gunluk_Tahminler.tsv','47_04B_Haftalik_Tahminler.tsv'],
 'H':['PROTOKOL_SABIT.json','47_04H_Calisma_Durumu.json'],
 'L':['SABIT_PROTOKOL.json','47_04L_Ozet.json'],
 'N':['47_04N_Sabit_Kurtarma_Protokolu.json','47_04N_Ozet.json'],
 'O':['47_04O_Ozet.json'],'V':['47_04V_Ozet.json','47_04V_Eslesik_Gunluk_Tahminler.tsv','47_04V_Eslesik_Haftalik_Tahminler.tsv','47_04V_Kurum_Bazli_Metrikler.tsv'],
 'P':['47_03B_Protokol.json','47_03B_Kurum_Olcek_Egitim_Scaler.tsv','47_03B_Kurum_Train_Trafik_Profilleri.tsv'],
 'Y':['47_04Y_Protokol.json','47_04Y_Sabit_Egitim_Sirasi.tsv','47_04Y_Ortak_Pencere_Havuzu.tsv'],
 'S':['47_05A_Protokol.json','47_05A_Kurum_Metrikleri.tsv'],
 'D':['47_05D_Protokol.json','47_05D_Kurum_Bazli_Metrikler.tsv','47_05D_Egitim_Timing.tsv'],
 'E':['47_05E_Protokol.json','47_05E_378_Cift.tsv','47_05E_Kurum_Skorlari.tsv','47_05E_Kurum_Siralari.tsv'],
 'F':['47_05F_Protokol.json','47_05F_Profil_Kapsam.tsv','47_05F_Profil_Model_Metrikleri.tsv','47_05F_47E_Kritik_Ciftler.tsv','47_05F_Spearman_Betimleyici.tsv']}
SCRIPTS=['47_03B_Yerel_Global_Mimari_ve_Egitim_On_Denetimi.py','47_04B_Ridge_Tek_Tau_Pilot.py','47_04D_Global_LSTM_GRU_Gunluk_Direkt_7Gun_Pilot.py','47_04G_HGB_Yerel_Tek_Tau_Teknik_Pilot.py','47_04H_HGB_270_Kurum_Kesinti_Dayanikli_Tam_Deney.py','47_04K_SARIMA_5_Kurum_3_Olcek_Ortak_Maske_Pilotu.py','47_04L_SARIMA_270_Kurum_Kesinti_Dayanikli_Tam_Deney.py','47_04N_SARIMA_5_Yakinsama_Kurtarma_ve_Eslesik_Kapsam.py','47_05A_Yerel_Direct7_Recursive_Gunluk_Kontrolu.py','47_05D_Global_Coklu_Seed_Kararlilik_GPU.py','47_05E_Guncel_Coklu_Seed_Eslesik_Istatistik.py','47_05F_Train_Kurum_Profili_Model_Basarisi.py']
SEEDS=[47404,47414,47424,47434,47444]
SCALES=['10_minutes','1_hour','1_day']
CONFIGS=[(s,k,'MIMO7') for s in SCALES for k in ['LSTM','GRU']]+[('1_day',k,'Recursive1') for k in ['LSTM','GRU']]
HASH='50b5da74533f8da707d920892719273eb3b9e9c81bf289d5162c9665aaa5201f'
def check(c,m):
    if not bool(c):raise RuntimeError(m)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return pd.read_csv(p,sep='\t',encoding='utf-8-sig')
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def checkpoint_specs():return [(s,k,st,b) for s,k,st in CONFIGS for b in SEEDS]
def validate_cp(cp,s,k,st,b):
    import torch
    check(cp['epoch']==8 and cp['scale']==s and cp['kind']==k and cp['strategy']==st and cp['base_seed']==b and cp['init_seed']==b+int(k=='GRU') and cp['schedule_sha256']==HASH,'checkpoint metadata mismatch')
    w=cp['model_state'];g=4 if k=='LSTM' else 3;o=7 if st=='MIMO7' else 1
    shapes={'rnn.weight_ih_l0':(32*g,1),'rnn.weight_hh_l0':(32*g,32),'rnn.bias_ih_l0':(32*g,),'rnn.bias_hh_l0':(32*g,),'head.weight':(o,32),'head.bias':(o,)}
    check(set(w)==set(shapes) and all(tuple(w[n].shape)==sh and torch.isfinite(w[n]).all().item() for n,sh in shapes.items()),'checkpoint tensor mismatch')
def main():
    import torch
    dirs={k:ROOT/v for k,v in DIRS.items()};paths=[('source',dirs[k]/f) for k,fs in FILES.items() for f in fs]+[('code',CODE/f) for f in SCRIPTS]
    cps=[(s,k,st,b,dirs['D']/f'47_05D_{s}_{k}_{st}_{b}_Checkpoint.pt') for s,k,st,b in checkpoint_specs()];paths.extend(('checkpoint',p) for *_,p in cps)
    archive=BASE/'CESNET-TimeSeries26/institutions.tar.gz'
    missing=[str(p) for _,p in paths if not p.is_file()]+([] if archive.is_file() else [str(archive)])
    if missing:raise RuntimeError('Eksik kaynaklar (test acilmadi):\n'+'\n'.join(missing))
    yp=js(dirs['Y']/'47_04Y_Protokol.json');dp=js(dirs['D']/'47_05D_Protokol.json');ep=js(dirs['E']/'47_05E_Protokol.json');fp=js(dirs['F']/'47_05F_Protokol.json');sp=js(dirs['S']/'47_05A_Protokol.json')
    check(yp['status']=='SCHEDULE_COMPLETE' and yp['schedule_sha256']==HASH==sha(dirs['Y']/'47_04Y_Sabit_Egitim_Sirasi.tsv') and yp['pool_sha256']==sha(dirs['Y']/'47_04Y_Ortak_Pencere_Havuzu.tsv'),'Y schedule/pool mismatch')
    check(dp['status']=='COMPLETE' and dp['fits']==40 and dp['base_seeds']==SEEDS and dp['schedule_sha256']==HASH and dp['test_targets_numerically_parsed'] is False,'D protocol mismatch')
    check(ep['status']=='COMPLETE' and ep['schedule_sha256']==HASH and ep['n_kurum']==255 and fp['status']=='COMPLETE' and fp['no_test'] is True,'E/F protocol mismatch')
    check(sp['status']=='COMPLETE' and sp['scalar_fits']==3766 and sp['schedule_sha256']==HASH and sp['test_targets_numerically_parsed'] is False,'S protocol mismatch')
    for p in [ep,fp]:
        for name,h in p['sources'].items():check(Path(name).is_file() and sha(Path(name))==h,'E/F source changed: '+name)
    check(yp['helper_sha256']==sha(CODE/SCRIPTS[0]),'47.3B helper differs from Y')
    hp=js(dirs['H']/'PROTOKOL_SABIT.json');lp=js(dirs['L']/'SABIT_PROTOKOL.json')
    for obj,bindings in [(hp,{'hgb_kod_sha256':SCRIPTS[3],'helper_sha256':SCRIPTS[1]}),(lp,{'source_47K_sha256':SCRIPTS[5],'helper_47B_sha256':SCRIPTS[1]})]:
        for key,name in bindings.items():check(obj[key]==sha(CODE/name),'original local source mismatch: '+name)
    ids=set(map(int,yp['train_ids']));check(len(ids)==269 and 281 not in ids and ids==set(map(int,dp['train_ids']))==set(map(int,sp['train_ids'])),'train IDs mismatch')
    mask=read(dirs['A']/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv');check(len(mask)==1484 and mask.kurum_id.nunique()==255 and set(mask.kurum_id).issubset(ids) and not mask.duplicated(['kurum_id','tau_utc']).any(),'validation mask')
    z=read(dirs['E']/'47_05E_378_Cift.tsv');r=read(dirs['E']/'47_05E_Kurum_Siralari.tsv');check(len(z)==378 and len(r)==54,'E results count');check(not z.duplicated(['panel','hedef','ref','cmp']).any(),'duplicate pair');check(r.groupby(['panel','hedef']).size().to_dict()=={('ANA','GUN'):18,('ANA','HAFTA'):18,('GUNLUK_KONTROL','GUN'):9,('GUNLUK_KONTROL','HAFTA'):9},'rank counts')
    print('Validation protocol and source hashes verified | no raw archive opened',flush=True)
    for s,k,st,b,p in cps:
        validate_cp(torch.load(p,map_location='cpu',weights_only=True),s,k,st,b)
    print('Checkpoint metadata / finite tensor shapes:',len(cps),'/40',flush=True)
    inventory=[dict(role=t,path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for t,p in paths]
    proposed=dict(status='PROPOSED_NOT_AUTHORIZED',historical_test_blind=False,raw_archive_opened=False,archive_metadata=dict(path=str(archive),bytes=archive.stat().st_size,mtime_ns=archive.stat().st_mtime_ns),train_start='2023-10-09T00:00:00Z',train_end_exclusive='2025-07-01T00:00:00Z',validation_end_exclusive='2025-10-09T00:00:00Z',historical_test_start='2025-10-09T00:00:00Z',historical_test_end='last available complete 7-day target, no date choice based on errors',origin='Monday 00:00 UTC; fixed 7-day horizon; previous observed inputs only',main_panel='all 18 configs in 47.5E; global 40 checkpoints; local 9 configs reproduce frozen training if no weights saved',secondary_panel='all 9 daily control configs in 47.5E; local retrain same 47Y windows; global reuse same checkpoints',candidate_cohort='270 original; common comparison restricted to frozen 269 global training IDs; report exclusions and coverage; validation 255 subset sensitivity',mask='complete 7-day histories and complete 7-day targets at all three scales; fine-scale daily sums equal daily actuals; also verify original 47A eligibility rules and SARIMA 631-day preceding state history coverage >=85% and final season complete before any predictions; exact common keys across models; no missing imputation; failures separately reported and block comparison until resolved',metrics='institution macro MAE primary; median and ranks; SMAPE RMSE WAPE MASE R2 secondary; MASE training-only, undefined retained; weekly=sum daily',seed_policy='average five per-institution errors, not ensemble; no best seed selection',inference='paired institution bootstrap 10000 seed 47 pointwise; Wilcoxon Holm across both panels; fixed seed/time, institution dependence caveat',local_replay_gate='before test, reproduce local validation predictions with same training-only model fit, code, parameters and convergence policies; document tolerance and failures; no test-based tuning',selection='no profile-dependent model selection; no post-test tuning; no new hyperparameters',schedule_sha256=HASH,versions={k:md.version(k) for k in ['numpy','pandas','scipy','scikit-learn','statsmodels','torch']},python=platform.python_version(),inventory=inventory)
    out=ROOT/('47_05G_TEST_ONCESI_PROTOKOL_ADAYI_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));out.mkdir()
    p=out/'47_05G_Protokol_Adayi.json';p.write_text(json.dumps(proposed,indent=2,ensure_ascii=False),encoding='utf8');pd.DataFrame(inventory).to_csv(out/'47_05G_Kaynak_SHA256.tsv',sep='\t',index=False,encoding='utf-8-sig')
    print('Inventory:',len(inventory),'files | source/code/checkpoint SHA256 recorded');print('Archive metadata only:',archive.stat().st_size,'bytes');print('Candidate SHA256:',sha(p));print('OUT:',out,'| PROPOSED_NOT_AUTHORIZED | no training/test')
def selftest():
    import torch
    assert len(checkpoint_specs())==40 and len(set(checkpoint_specs()))==40
    for k in ['LSTM','GRU']:
        for st in ['MIMO7','Recursive1']:
            r=(torch.nn.LSTM if k=='LSTM' else torch.nn.GRU)(1,32,batch_first=True);head=torch.nn.Linear(32,7 if st=='MIMO7' else 1);m=torch.nn.Module();m.rnn=r;m.head=head
            cp=dict(epoch=8,scale='1_day',kind=k,strategy=st,base_seed=47404,init_seed=47404+int(k=='GRU'),schedule_sha256=HASH,model_state=m.state_dict());validate_cp(cp,'1_day',k,st,47404)
            cp['epoch']=7
            try:validate_cp(cp,'1_day',k,st,47404)
            except RuntimeError:pass
            else:raise AssertionError('bad epoch accepted')
    print('SELFTEST OK: 40 unique checkpoint specs, LSTM/GRU tensor shapes, invalid epoch rejection')
if __name__=='__main__':
    if os.getenv('CESNET47G_SELF_TEST')=='1':selftest()
    else:main()
