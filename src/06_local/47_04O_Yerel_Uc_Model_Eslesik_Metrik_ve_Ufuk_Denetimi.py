# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | 47.4O | Ridge-HGB-SARIMA/Naive-7 paired audit.

Only reads 47.4B, 47.4H, and the FULL merged 47.4N validation outputs.
NO fitting, NO input archive, NO independent-test reading. CPU only.

Goal: verify exactly the same institution, origin, horizon and target for each
model/scale; calculate institution-macro metrics, institution-level winners,
day-horizon and calendar-week breakdowns, and explicit provenance.

RUN in Colab after mounting Drive; put this .py in 06_Python_Kodlari.

Sources (override with the corresponding environment variables if needed):
 CESNET47O_B_DIR: full 47.4B Ridge output folder
 CESNET47O_H_DIR: 47.4H HGB full output folder
 CESNET47O_N_DIR: 47.4N combined SARIMA recovery output folder
 CESNET47O_A_DIR: 47.4A common mask folder
 CESNET47O_OUT_DIR: destination report folder
 CESNET47O_SELF_TEST=1: synthetic consistency tests, without Drive.

Scientific safeguards: 
 * scale-specific, matched keys and strict 47.4A mask equality
 * daily/weekly true observations and Naive-7 must match across sources
 * same train-only MASE denominator across model outputs
 * day->week aggregate consistency for EACH model
 * macro (equal institution weight) vs pooled are reported distinctly
 * undefined train-only seasonal MASE denominator remains NaN (never imputed)
 * number of institutions with defined MASE shown separately per scale/target
 * no claim of independent test or of local-global causal superiority
"""
from __future__ import annotations
import os, sys, json, hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(os.environ.get('CESNET47_REPORT_ROOT','/content/drive/MyDrive/Colab Notebooks/03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'))
B_ENV='CESNET47O_B_DIR';H_ENV='CESNET47O_H_DIR';N_ENV='CESNET47O_N_DIR'
SCALES=('10_minutes','1_hour','1_day')
MODELS=('Naive_7','Ridge','HGB','SARIMA')
MODEL_BY_SOURCE={'B':'Ridge','H':'HGB','N':'SARIMA_47L'}
VERSION='47.4O-v1.1-MASE-payda-NA-audit'
DAY_KEY=['kurum_id','tau_utc','gun_ufku','olcek']
WEEK_KEY=['kurum_id','tau_utc','olcek']
SERIAL_R=1e-9
SERIAL_A=1e-3


def check(test,message):
    if not bool(test): raise RuntimeError(message)


def readtsv(path):
    check(Path(path).is_file(),f'Kaynak TSV bulunamadi: {path}')
    return pd.read_csv(path,sep='\t',encoding='utf-8-sig')


def locate_dir(env,globprefix,files):
    p=Path(os.environ[env]) if os.environ.get(env) else None
    if p is None:
        candidates=sorted((x for x in ROOT.glob(globprefix+'*') if x.is_dir() and
                           all((x/y).is_file() for y in files)),reverse=True)
        check(len(candidates)>=1,f'Kaynak bulunamadi: {globprefix} ({env})')
        p=candidates[0]
    check(all((p/y).is_file() for y in files),f'{env} gerekli TSV eksik: {p}')
    return p


def as_keys(df,horizon,tag):
    z=df.copy()
    needed=['kurum_id','tau_utc','olcek','model',
           'MASE_gun_egitim_payda' if horizon=='GUN' else 'MASE_hafta_egitim_payda']
    needed += ['gun_ufku','hedef_gun_utc','gercek_gunluk_n_flows','tahmin_gunluk_n_flows'] if horizon=='GUN' else [
       'gercek_haftalik_n_flows','tahmin_haftalik_n_flows']
    check(set(needed).issubset(z.columns),f'{tag}/{horizon}: eksik kolon {set(needed)-set(z.columns)}')
    z['kurum_id']=pd.to_numeric(z['kurum_id'],errors='raise').astype('int64')
    z['tau_utc']=pd.to_datetime(z['tau_utc'],utc=True)
    if horizon=='GUN':
        z['gun_ufku']=pd.to_numeric(z['gun_ufku'],errors='raise').astype('int64')
        check(z.gun_ufku.between(1,7).all(),f'{tag}: gecersiz 1-7 gun ufku')
        z['hedef_gun_utc']=pd.to_datetime(z['hedef_gun_utc'],utc=True)
        check(((z.hedef_gun_utc-z.tau_utc).dt.days==z.gun_ufku-1).all(),
              f'{tag}: hedef gun ile tau/ufuk tutarsiz')
    key=(DAY_KEY if horizon=='GUN' else WEEK_KEY)+['model']
    check(not z.duplicated(key).any(),f'{tag}/{horizon}: tekrarlanan tahmin anahtari')
    check(set(z.olcek.unique())==set(SCALES),f'{tag}/{horizon}: olcek eksik')
    return z


def close_enough(a,b,description):
    aa=pd.to_numeric(a,errors='raise').to_numpy(dtype='float64')
    bb=pd.to_numeric(b,errors='raise').to_numpy(dtype='float64')
    check(len(aa)==len(bb),description+': dizi uzunlugu farkli')
    eq=np.isclose(aa,bb,rtol=SERIAL_R,atol=SERIAL_A,equal_nan=True)
    if not eq.all():
        ix=int(np.flatnonzero(~eq)[0]);n=int((~eq).sum())
        raise RuntimeError(f'{description}: {n} uyumsuz sayi; ilk indekste {aa[ix]} vs {bb[ix]}')
    return float(np.nanmax(np.abs(aa-bb))) if len(aa) else 0.0


def metric(y,p,denom):
    y=np.asarray(y,dtype=float);p=np.asarray(p,dtype=float)
    check(y.shape==p.shape and len(y)>0 and np.isfinite(y).all() and np.isfinite(p).all(),
          'Metrikte NaN/Inf veya bos dizi')
    ae=np.abs(y-p);se=(y-p)**2;div=np.abs(y)+np.abs(p)
    den=np.asarray(denom,dtype=float)
    m={'SMAPE_yuzde':float(np.divide(200*ae,div,out=np.zeros_like(ae),where=div>0).mean()),
       'MAE':float(ae.mean()),'RMSE':float(np.sqrt(se.mean())),
       'WAPE_yuzde':float(ae.sum()/np.abs(y).sum()*100) if np.abs(y).sum()>0 else np.nan,
       'MASE':float(ae.mean()/float(den)) if den.size==1 and np.isfinite(float(den)) and float(den)>0 else np.nan}
    ss=float(np.square(y-y.mean()).sum());m['R2']=float(1-se.sum()/ss) if len(y)>1 and ss>0 else np.nan
    return m


def selftest():
    a=pd.Series([1234.123456789,0.00001]);b=pd.Series([1234.12345678,0.00001])
    close_enough(a,b,'serilestirme denetimi')
    try:close_enough(pd.Series([1.0]),pd.Series([100.0]),'hatali kaynak')
    except RuntimeError:pass
    else:raise RuntimeError('Eslesme testi yanlis')
    m=metric([0,10,20],[0,15,10],10)
    check(abs(m['MAE']-5)<1e-12 and abs(m['MASE']-.5)<1e-12,'MAE/MASE hesap hatasi')
    check(not np.isnan(m['SMAPE_yuzde']),'SMAPE tanimsiz')
    # 47.4O-v1.1: distinguish genuinely changing denominator from all-NaN.
    d,status=classify_train_mase_denominator(pd.Series([np.nan,np.nan]),21,'10_minutes','HAFTA')
    check(np.isnan(d) and status=='TANIMSIZ_TRAIN_PAYDASI','Tam NaN payda kontrolu bozuk')
    for bad in ([np.nan,200.], [200.,220.], [np.inf,np.inf], [0.,0.]):
        try:classify_train_mase_denominator(pd.Series(bad),21,'10_minutes','HAFTA')
        except RuntimeError:pass
        else:raise RuntimeError(f'Payda hatali iken kabul edildi: {bad}')
    z=classify_train_mase_denominator(pd.Series([200.,200.]),21,'10_minutes','HAFTA')
    check(z==(200.,'GECERLI_SABIT_TRAIN_PAYDASI'),'Sabit payda bozuk')
    print('47.4O-v1.1 sayisal ve MASE-payda siniflandirma testi BASARILI. Model egitimi yok.')


def harmonize_pair(source,horizon,scale):
    key=DAY_KEY if horizon=='GUN' else WEEK_KEY
    cols=['gercek_gunluk_n_flows','tahmin_gunluk_n_flows','MASE_gun_egitim_payda'] if horizon=='GUN' else [
       'gercek_haftalik_n_flows','tahmin_haftalik_n_flows','MASE_hafta_egitim_payda']
    label=source['name'];models=["Naive_7",source['model']]
    z=source[horizon]
    z=z.loc[z.olcek==scale].copy()
    check(set(z.model.unique())==set(models),f'{label}/{scale}/{horizon}: model degeri beklenmiyor')
    check(len(z)==(10388*2 if horizon=='GUN' else 1484*2),
          f'{label}/{scale}/{horizon}: kaynak eksik satir {len(z)}')
    base=z.loc[z.model=='Naive_7',key+cols].rename(columns={
        cols[0]:'gercek',cols[1]:'Naive_7',cols[2]:'payda'})
    pred=z.loc[z.model==source['model'],key+cols].rename(columns={
        cols[0]:'model_gercek',cols[1]:label,cols[2]:'model_payda'})
    comb=base.merge(pred,on=key,how='outer',validate='one_to_one',indicator=True,sort=True)
    check(comb['_merge'].eq('both').all(),f'{label}/{scale}/{horizon}: baseline/model anahtari ayrik')
    check(comb['gercek'].notna().all() and comb[label].notna().all(),f'{label}: sayisal hedef/tahmin eksik')
    close_enough(comb['gercek'],comb['model_gercek'],f'{label}/{scale}/{horizon}: kaynak hedef')
    close_enough(comb['payda'],comb['model_payda'],f'{label}/{scale}/{horizon}: MASE payda')
    return comb[key+['gercek','Naive_7','payda',label]].sort_values(key).reset_index(drop=True)


def prepare_long(mask,inputs,horizon):
    key=DAY_KEY if horizon=='GUN' else WEEK_KEY
    scale_frames=[]
    for scale in SCALES:
        base=harmonize_pair(inputs['B'],horizon,scale)
        for short in ('H','N'):
            sample=harmonize_pair(inputs[short],horizon,scale)
            check(len(base)==len(sample),f'{horizon}/{scale}: kurum hedef sayisi ayrik')
            sample=sample.rename(columns={x:f'{x}_CHECK_{short}' for x in ('gercek','Naive_7','payda')})
            addcols=key+list(x for x in sample.columns if x.endswith(f'CHECK_{short}'))+[inputs[short]['name']]
            base=base.merge(sample[addcols],on=key,how='outer',indicator=True,validate='one_to_one',sort=True)
            check(base['_merge'].eq('both').all(),f'{horizon}/{scale}/{short}: maskeler eslesmiyor')
            for c in ('gercek','Naive_7','payda'):
                close_enough(base[c],base[f'{c}_CHECK_{short}'],f'{horizon}/{scale}/{short}: {c}')
            base=base.drop(columns=['_merge']+[f'{c}_CHECK_{short}' for c in ('gercek','Naive_7','payda')])
        # Strict exactly the pre-agreed common mask, no extra weeks.
        found=set(zip(base.kurum_id.astype(int),base.tau_utc))
        check(found==mask,f'{horizon}/{scale}: 47.4A ortak maskesi eslesmiyor')
        check(len(found)==1484 and len(base)==(10388 if horizon=='GUN' else 1484),
              f'{horizon}/{scale}: n satir yanlis')
        for model in MODELS:
            check(np.isfinite(base[model]).all() and (base[model]>=0).all(),
                  f'{model}/{horizon}/{scale}: negatif veya NaN tahmin')
        scale_frames.append(base)
        print(f'  {horizon:<5} | {scale:>10} | eslesmis tahmin anahtari: {len(base):,}')
    joined=pd.concat(scale_frames,ignore_index=True)
    return joined.sort_values(key).reset_index(drop=True)


def assert_weekly_sum(day,week):
    key=WEEK_KEY
    day_sum=day.groupby(key,as_index=False)[['gercek']+list(MODELS)].sum()
    z=week.merge(day_sum,on=key,validate='one_to_one',how='outer',suffixes=('','_gun_toplami'),indicator=True)
    check(z['_merge'].eq('both').all(),'Gun/hafta birlestirmede anahtar eksik')
    for c in ['gercek']+list(MODELS):
        close_enough(z[c],z[c+'_gun_toplami'],f'{c}: haftalik tahmin != gun toplami')


def classify_train_mase_denominator(values, inst, scale, horizon):
    """Training-only MASE denominator: fixed valid value OR wholly undefined.

    The 47.4B helper returns NaN if there are no valid seasonal training
    pairs, or if their mean absolute seasonal difference is zero. This is an
    *undefined MASE*, not evidence that the denominator changed by forecast
    origin. Do not impute or replace it with epsilon: retain NaN for MASE.
    """
    a=pd.to_numeric(values,errors='raise').to_numpy(dtype=float)
    check(a.size>0,f'{inst}/{scale}/{horizon}: bos MASE paydasi')
    if np.isnan(a).all():
        return float('nan'),'TANIMSIZ_TRAIN_PAYDASI'
    check(not np.isnan(a).any(),
          f'{inst}/{scale}/{horizon}: MASE paydasi bazi haftalarda NaN, '
          'bazilarinda sayisal; kaynaktaki egitim protokolunu incele')
    check(np.isfinite(a).all() and (a>0).all(),
          f'{inst}/{scale}/{horizon}: MASE paydasi gecersiz (Inf, sifir veya negatif)')
    if not np.isclose(a.min(),a.max(),rtol=1e-9,atol=1e-4):
        raise RuntimeError(f'{inst}/{scale}/{horizon}: GERCEK MASE payda '
                           f'tutarsizligi; minimum={a.min():.15g}, '
                           f'maksimum={a.max():.15g}, '
                           f'ilk degerler={np.unique(a)[:8].tolist()}')
    return float(a[0]),'GECERLI_SABIT_TRAIN_PAYDASI'


def scores_by_institution(long,horizon):
    out=[]
    for (inst,scale),g in long.groupby(['kurum_id','olcek'],sort=True):
        d,payda_status=classify_train_mase_denominator(
            g['payda'],inst,scale,horizon)
        y=g.gercek.to_numpy(dtype=float)
        nweek=g.tau_utc.nunique()
        for model in MODELS:
            out.append({'hedef':horizon,'kurum_id':int(inst),'olcek':scale,'model':model,
                        'n_ornek':len(g),'n_tahmin_baslangici':nweek,
                        'MASE_egitim_payda':d,'MASE_payda_durumu':payda_status,
                        **metric(y,g[model].to_numpy(dtype=float),d)})
    return pd.DataFrame(out)


def make_institution_winners(scores):
    out=[]
    for (target,scale,inst),group in scores.groupby(['hedef','olcek','kurum_id']):
        s=group.set_index('model')['MAE']
        check(set(s.index)==set(MODELS),'Kurum kazananinda model eksik')
        least=s.min();tied=[m for m in MODELS if np.isclose(s[m],least,rtol=1e-11,atol=1e-7)]
        winner=tied[0] if len(tied)==1 else 'ESITLIK'
        out.append({'hedef':target,'olcek':scale,'kurum_id':int(inst),'kazanan_MAE':winner,
                    'min_MAE':float(least),
                    'Ridge_Naive_kazandi':int(s.Ridge<s.Naive_7),
                    'HGB_Naive_kazandi':int(s.HGB<s.Naive_7),
                    'SARIMA_Naive_kazandi':int(s.SARIMA<s.Naive_7),
                    **{f'MAE_{model}':float(s[model]) for model in MODELS}})
    return pd.DataFrame(out)


def horizon_breakdown(day):
    macro=[];pooled=[]
    for (scale,horizon),z in day.groupby(['olcek','gun_ufku']):
        for model in MODELS:
            mae_inst=z.assign(ae=np.abs(z.gercek-z[model])).groupby('kurum_id').ae.mean()
            macro.append({'olcek':scale,'gun_ufku':int(horizon),'model':model,
                          'kurum_sayisi':z.kurum_id.nunique(),'makro_kurum_MAE':float(mae_inst.mean()),
                          'medyan_kurum_MAE':float(mae_inst.median())})
            pooled.append({'olcek':scale,'gun_ufku':int(horizon),'model':model,
                           'kurum_hafta':len(z),'pooled_MAE':float(np.abs(z.gercek-z[model]).mean())})
    return pd.DataFrame(macro).merge(pd.DataFrame(pooled),on=['olcek','gun_ufku','model'],validate='one_to_one')


def week_breakdown(week):
    out=[]
    for (scale,tau),z in week.groupby(['olcek','tau_utc']):
        for model in MODELS:
            out.append({'olcek':scale,'tau_utc':str(tau),'model':model,
                        'kurum_sayisi':z.kurum_id.nunique(),
                        'pooled_hafta_MAE':float(np.abs(z.gercek-z[model]).mean()),
                        'pooled_hafta_SMAPE':metric(z.gercek,z[model],np.nan)['SMAPE_yuzde']})
    return pd.DataFrame(out)


def write(df,folder,filename):
    df.to_csv(folder/filename,sep='\t',index=False,encoding='utf-8-sig',float_format='%.15g')


def main():
    b=locate_dir(B_ENV,'47_04B_RIDGE_PILOT_',[
        '47_04B_Gunluk_Tahminler.tsv','47_04B_Haftalik_Tahminler.tsv',
        '47_04B_Egitim_Kayitlari.tsv'])
    h=locate_dir(H_ENV,'47_04H_HGB_270_TAM_RESUME',[
        '47_04H_Gunluk_Tahminler.tsv','47_04H_Haftalik_Tahminler.tsv',
        '47_04H_Calisma_Durumu.json'])
    n=locate_dir(N_ENV,'47_04N_SARIMA_YAKINSAMA_KURTARMA',[
        '47_04N_Birlesik_gunluk.tsv','47_04N_Birlesik_haftalik.tsv',
        '47_04N_Ozet.json','47_04N_Gorev_Kaynagi.tsv'])
    a=Path(os.environ.get('CESNET47O_A_DIR',str(ROOT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z')))
    origmask=readtsv(a/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv')
    check(len(origmask)==1484,'47.4A ortak maske beklenenden farkli')
    mask=set(zip(origmask.kurum_id.astype(int),pd.to_datetime(origmask.tau_utc,utc=True)))
    check(len(mask)==1484,'47.4A kurum/tau maskesinde tekrarlanan kimlik var')
    with (h/'47_04H_Calisma_Durumu.json').open(encoding='utf-8') as f:hj=json.load(f)
    check(hj['durum']=='TAM_270','47.4H HGB tam deney degil')
    with (n/'47_04N_Ozet.json').open(encoding='utf-8') as f:nj=json.load(f)
    check(nj['durum']=='TAM_810_OPTIMIZASYON_KURTARMA' and
          nj['gorev_basarili']==810 and nj['tam_hedef_tahmini']==True,
          '47.4N birlesik SARIMA tam degil')
    provenance=readtsv(n/'47_04N_Gorev_Kaynagi.tsv')
    check(len(provenance)==810 and not provenance[['kurum_id','olcek']].duplicated().any(),
          '47.4N SARIMA gorev provenansi eksik/tekrarli')
    btrain=readtsv(b/'47_04B_Egitim_Kayitlari.tsv')
    check(len(btrain)==810 and btrain.kurum_id.nunique()==270,'47.4B Ridge egitim kaydi tam degil')
    sources={'B':{'name':'Ridge','model':'Ridge'},'H':{'name':'HGB','model':'HGB'},
             'N':{'name':'SARIMA','model':'SARIMA_47L'}}
    mapfiles={
        'B':('47_04B_Gunluk_Tahminler.tsv','47_04B_Haftalik_Tahminler.tsv'),
        'H':('47_04H_Gunluk_Tahminler.tsv','47_04H_Haftalik_Tahminler.tsv'),
        'N':('47_04N_Birlesik_gunluk.tsv','47_04N_Birlesik_haftalik.tsv')}
    for k,folder in [('B',b),('H',h),('N',n)]:
        for horizon,filename in zip(('GUN','HAFTA'),mapfiles[k]):
            sources[k][horizon]=as_keys(readtsv(folder/filename),horizon,k)
        print('Kaynak:',k,str(folder))
    print('\n=== 47.4O YEREL ESLESIK KONTROL (MODEL EGITMEZ) ===')
    day=prepare_long(mask,sources,'GUN')
    week=prepare_long(mask,sources,'HAFTA')
    assert_weekly_sum(day,week)
    check(len(day)==31164 and len(week)==4452,'Beklenen model esleme kapsam eksik')
    scores=pd.concat([scores_by_institution(day,'GUN'),scores_by_institution(week,'HAFTA')],ignore_index=True)
    check(len(scores)==6120 and scores.kurum_id.nunique()==255,'Kurum bazli 6120 metrik bekleniyordu')
    agg=scores.groupby(['hedef','olcek','model'],as_index=False).agg(
        n_kurum=('kurum_id','nunique'),
        makro_SMAPE=('SMAPE_yuzde','mean'),makro_MAE=('MAE','mean'),
        makro_RMSE=('RMSE','mean'),makro_WAPE=('WAPE_yuzde','mean'),
        makro_R2=('R2','mean'),makro_MASE=('MASE','mean'),medyan_MASE=('MASE','median'),
        n_kurum_MASE_tanimli=('MASE','count'))
    payda_audit=scores.drop_duplicates(['hedef','olcek','kurum_id'])[[
        'hedef','olcek','kurum_id','n_ornek','n_tahmin_baslangici',
        'MASE_egitim_payda','MASE_payda_durumu']].copy()
    mase_scope=payda_audit.groupby(['hedef','olcek','MASE_payda_durumu'],as_index=False).agg(
        n_kurum=('kurum_id','nunique'))
    check(len(payda_audit)==1530,'MASE payda kurum/olcek/hedef kapsam hatasi')
    winners=make_institution_winners(scores)
    check(len(winners)==1530,'Beklenen 1530 kurum/hedef/olcek kazanan satiri eksik')
    win_counts=winners.groupby(['hedef','olcek','kazanan_MAE'],as_index=False).size().rename(columns={'size':'kurum_sayisi'})
    horizon=horizon_breakdown(day)
    calendar=week_breakdown(week)
    folder=Path(os.environ.get('CESNET47O_OUT_DIR',str(ROOT/'47_04O_YEREL_3_MODEL_ESLESIK_KARSILASTIRMA')))
    folder.mkdir(parents=True,exist_ok=True)
    for df,fname in [(day,'47_04O_Eslesik_Gunluk_Tahminler.tsv'),
       (week,'47_04O_Eslesik_Haftalik_Tahminler.tsv'),
       (scores,'47_04O_Kurum_Bazli_Metrikler.tsv'),
       (agg,'47_04O_Makro_Metrikler.tsv'),
       (payda_audit,'47_04O_MASE_Egitim_Paydasi_Denetimi.tsv'),
       (mase_scope,'47_04O_MASE_Tanimlilik_Kapsami.tsv'),
       (winners,'47_04O_Kurum_Bazli_Kazananlar.tsv'),
       (win_counts,'47_04O_Kazanan_Model_Sayilari.tsv'),
       (horizon,'47_04O_1_7_Gun_Ufuk_Analizi.tsv'),
       (calendar,'47_04O_Hafta_Bazli_Analiz.tsv')]:write(df,folder,fname)
    src_paths=[b/'47_04B_Gunluk_Tahminler.tsv',h/'47_04H_Gunluk_Tahminler.tsv',n/'47_04N_Birlesik_gunluk.tsv',
               a/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv']
    summary={'deney':VERSION,'durum':'TAM_ESLESIK_YEREL_4_MODEL',
        'source_dirs':{'Ridge':str(b),'HGB':str(h),'SARIMA_47L_ve_47N':str(n),'47A':str(a)},
        'model_sinifi':{'Ridge':'Yerel/recursive','HGB':'Yerel/recursive',
                        'SARIMA':'Yerel/seasonal AR multi-step','Naive_7':'Baseline'},
        'sabit_model':{'SARIMA':'(1,0,0)x(0,1,0,s), orijinal 805 LBFGS35 + 5 BFGS200'},
        'source_sha256':{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in src_paths},
        'tam_kurum_hafta':1484,'kurum':255,'gun_her_olcek':10388,
        'gun_toplam_eslesik_olcek':len(day),'hafta_toplam_eslesik_olcek':len(week),
        'kurum_bazli_metrik_satir':len(scores),'basarili_kurtarma_gorev':5,
        'MASE_tanimsiz_kurum_olcek_hedef_sayisi':int((payda_audit.MASE_payda_durumu=='TANIMSIZ_TRAIN_PAYDASI').sum()),
        'MASE_tanimlilik_kapsami':mase_scope.to_dict(orient='records'),
        'test_hedefi_okunmadi':True,'hammadde_arsivi_okunmadi':True,
        'caveats':['8 takvim haftasi','train-only 270 kohort, validation uygun 255 kurum',
                   'SARIMA mevsimsellik s=144/24/7 farklı fiziksel periyodlar',
                   'Model tuning esdeger degil, model ailesi etki/strateji tam ayrilamaz',
                   'R2 kurum bazinda cok dusuk varyans durumunda dengesiz',
                   'MASE paydasi train doneminde 0 veya tanimsizsa MASE NaN, kurum macro MASE disinda kalir'],
        'generated_utc':datetime.now(timezone.utc).isoformat()}
    (folder/'47_04O_Ozet.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n=== 47.4O MAKRO KURUM ORTALAMASI ===')
    print(agg[['hedef','olcek','model','n_kurum','n_kurum_MASE_tanimli',
               'makro_MAE','makro_SMAPE','makro_MASE']]
          .to_string(index=False,float_format=lambda x:f'{x:,.4f}'))
    print('\n=== 47.4O MASE PAYDASI TANIMLILIK KAPSAMI ===')
    print(mase_scope.to_string(index=False))
    undef=payda_audit.loc[payda_audit.MASE_payda_durumu=='TANIMSIZ_TRAIN_PAYDASI']
    if not undef.empty:
        print('UYARI: Asagidaki kurumlarda train-only MASE paydasi NaN; '
              'yalnizca MASE dislanir, MAE/SMAPE/RMSE hesaplanir:')
        print(undef[['hedef','olcek','kurum_id']].to_string(index=False))
    print('\n=== 47.4O HANGI MODEL KAC KURUMDA EN DUSUK MAE? ===')
    print(win_counts.to_string(index=False))
    print('\nKURUM MASE ve 7 gun ufuk/hafta raporlari:',folder)
    print('SONUC: Gercek hedefler/Naive/payda eslestirildi; test hedefi okunmadi. GPU GEREKMEZ.')

if __name__=='__main__':
    if os.environ.get('CESNET47O_SELF_TEST')=='1':selftest()
    else:main()
