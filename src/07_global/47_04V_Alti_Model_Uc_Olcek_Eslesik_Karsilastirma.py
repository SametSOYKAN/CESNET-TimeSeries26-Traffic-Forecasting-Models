# -*- coding: utf-8 -*-
"""47.4V: six methods / three input resolutions, matched validation only.
No raw archive, training, checkpoint loading or test data access. CPU only.
Use exact run directories by default; override CESNET47V_{A,O,D,S,U}_DIR.
CESNET47V_SELF_TEST=1 runs full synthetic fixture without Drive.
"""
from __future__ import annotations
import os, json, hashlib, tempfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
ROOT=Path(os.getenv('CESNET47_REPORT_ROOT','/content/drive/MyDrive/Colab Notebooks/03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'))
SCALES=('10_minutes','1_hour','1_day')
MODELS=('Naive_7','Ridge','HGB','SARIMA','LSTM','GRU')
DAY_KEY=['kurum_id','tau_utc','gun_ufku','olcek']
WEEK_KEY=['kurum_id','tau_utc','olcek']
SERIAL_R=1e-9
SERIAL_A=1e-3
DIRS={'A':'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z','O':'47_04O_YEREL_3_MODEL_ESLESIK_KARSILASTIRMA','D':'47_04D_GLOBAL_GUNLUK_DIRECT7_20261114T180812_544992Z','S':'47_04S_GLOBAL_1H_DIRECT7_GPU_ESIT_BUTCE_20261125T205345_202218Z','U':'47_04U_GLOBAL_10M_DIRECT7_ESIT_K_20261125T211828_486273Z'}


def check(test,message):
    if not bool(test): raise RuntimeError(message)

def readtsv(path):
    check(Path(path).is_file(),f'Kaynak TSV bulunamadi: {path}')
    return pd.read_csv(path,sep='\t',encoding='utf-8-sig')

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

def keys(h): return DAY_KEY if h=='GUN' else WEEK_KEY

def expected(mask,h,scale):
    records=[(i,t,j,scale) for i,t in mask for j in range(1,8)] if h=='GUN' else [(i,t,scale) for i,t in mask]
    return pd.MultiIndex.from_tuples(records,names=keys(h)).sort_values()

def normalize(z,h):
    z=z.copy()
    z['kurum_id']=pd.to_numeric(z.kurum_id,errors='raise').astype('int64')
    z['tau_utc']=pd.to_datetime(z.tau_utc,utc=True,errors='raise')
    if h=='GUN':
        z=z.rename(columns={'gun_ileri':'gun_ufku','hedef_tarih_utc':'hedef_gun_utc'})
        z['gun_ufku']=pd.to_numeric(z.gun_ufku,errors='raise').astype('int64')
        if 'hedef_gun_utc' in z:
            check((pd.to_datetime(z.hedef_gun_utc,utc=True)==z.tau_utc+pd.to_timedelta(z.gun_ufku-1,unit='D')).all(),'Hedef tarih / ufuk uyusmazligi')
    return z

def indexed(z,h,mask,scale,tag):
    k=keys(h);check(not z.duplicated(k).any(),tag+' tekrarli anahtar')
    z=z.set_index(k).sort_index()
    check(z.index.equals(expected(mask,h,scale)),tag+' 47A maske/ufuk uyusmazligi')
    return z

def validate_mask(mask):
    check(len(mask)==1484 and len({i for i,t in mask})==255 and len({t for i,t in mask})==8,'47A kapsam degisti')
    for i,t in mask:
        check(t.dayofweek==0 and t==t.normalize() and pd.Timestamp('2025-07-01',tz='UTC')<=t and t+pd.Timedelta(days=7)<=pd.Timestamp('2025-10-09',tz='UTC'),'47A zaman siniri / Pazartesi hatasi')

def combine(local,glob,mask,h):
    local=normalize(local,h);k=keys(h)
    check(set(local.olcek)==set(SCALES),'47O olcek eksik')
    result=[];cols=['gercek','Naive_7','payda']
    target='gunluk' if h=='GUN' else 'haftalik';den='gun' if h=='GUN' else 'hafta'
    rename={f'gercek_{target}_n_flows':'gercek',f'tahmin_{target}_n_flows':'pred',f'MASE_{den}_egitim_payda':'payda'}
    for scale in SCALES:
        a=indexed(local.loc[local.olcek==scale],h,mask,scale,'47O/'+scale).copy()
        z=normalize(glob[scale],h).rename(columns=rename)
        check(set(z.olcek)=={scale} and set(z.model)=={'Naive_7','LSTM','GRU'},'Global model/olcek yanlis')
        for model in ('Naive_7','LSTM','GRU'):
            b=indexed(z.loc[z.model==model],h,mask,scale,scale+'/'+model)
            close_enough(a.gercek,b.gercek,scale+'/'+model+' gercek')
            close_enough(a.payda,b.payda,scale+'/'+model+' MASE payda')
            if model=='Naive_7':close_enough(a.Naive_7,b.pred,scale+' Naive')
            else:a[model]=b.pred
        for c in ('gercek',)+MODELS:
            check(np.isfinite(a[c]).all() and (a[c]>=0).all(),scale+'/'+c+' negatif veya NaN')
        result.append(a.reset_index()[k+cols+list(MODELS[1:])])
        print(h,scale,'eslesik anahtar:',len(a))
    out=pd.concat(result,ignore_index=True)
    # Same observed daily/weekly target and baseline at all input scales.
    ref=out.loc[out.olcek=='1_day'].drop(columns='olcek').set_index(k[:-1]).sort_index()
    for scale in SCALES[:2]:
        b=out.loc[out.olcek==scale].drop(columns='olcek').set_index(k[:-1]).sort_index()
        check(ref.index.equals(b.index),'Olcekler arasi anahtar farki')
        for c in cols:close_enough(ref[c],b[c],h+'/'+scale+' olcekler arasi '+c)
    return out

def protocol(paths):
    for tag,scale,n in [('D','1_day',270),('S','1_hour',270),('U','10_minutes',269)]:
        name='47_04D_Protokol_ve_Sinirlar.json' if tag=='D' else f'47_04{tag}_Protokol.json'
        p=json.loads((paths[tag]/name).read_text(encoding='utf-8-sig'))
        check(p['epochs']==8 and p['batch']==64 and p['hidden']==32 and p['lr']==.001,tag+' egitim ayari farkli')
        if tag=='D':
            check(p['scale']==scale and p['samples_per_institution_per_epoch']==64 and p['eligible_direct_train_institutions']==n and p['test_values_processed']==False and p['valid_institution_weeks']==1484,tag+' protokol farki')
        else:
            check(p['input_scale']==scale and p['K']==64 and p['train_institutions_with_windows']==n and p['test_targets_read']==False and p['validation_institution_weeks']==1484,tag+' protokol farki')
            if tag=='U':check(p['zero_window_train_institutions']==[281] and p['sample_draws_per_model']==137728,'U kohort farki')
        print('Protokol:',tag,scale,'egitim kurum:',n,'seed:',p['seed'])

def analyze(day,week,folder):
    assert_weekly_sum(day,week)
    check(len(day)==31164 and len(week)==4452,'Beklenen genis tablo satirlari eksik')
    scores=pd.concat([scores_by_institution(day,'GUN'),scores_by_institution(week,'HAFTA')],ignore_index=True)
    check(len(scores)==9180,'Kurum metrik kapsami yanlis')
    agg=scores.groupby(['hedef','olcek','model'],as_index=False).agg(n_kurum=('kurum_id','nunique'),n_kurum_MASE_tanimli=('MASE','count'),makro_MAE=('MAE','mean'),makro_SMAPE=('SMAPE_yuzde','mean'),makro_RMSE=('RMSE','mean'),makro_WAPE=('WAPE_yuzde','mean'),makro_MASE=('MASE','mean'),makro_R2=('R2','mean'),medyan_MAE=('MAE','median'))
    check(len(agg)==36 and agg.n_kurum.eq(255).all(),'Makro kapsam hatasi')
    check(agg.loc[agg.hedef=='GUN','n_kurum_MASE_tanimli'].eq(255).all() and agg.loc[agg.hedef=='HAFTA','n_kurum_MASE_tanimli'].eq(254).all(),'MASE kapsam degisti')
    agg['MAE_sira']=agg.groupby(['hedef','olcek']).makro_MAE.rank(method='min').astype(int)
    winners=make_institution_winners(scores)
    wins=winners.groupby(['hedef','olcek','kazanan_MAE'],as_index=False).size().rename(columns={'size':'kurum_sayisi'})
    pair=scores.pivot(index=['hedef','olcek','kurum_id'],columns='model',values='MAE')
    comparisons=[]
    for (h,s),g in pair.groupby(level=[0,1]):
        for m in MODELS[1:]:
            diff=g[m]-g.Naive_7
            comparisons.append(dict(hedef=h,olcek=s,model=m,Naive_daha_iyi=int((diff>0).sum()),model_daha_iyi=int((diff<0).sum()),esit=int((diff==0).sum()),ort_fark=diff.mean(),medyan_fark=diff.median()))
    comp=pd.DataFrame(comparisons)
    for z,name in [(day,'Eslesik_Gunluk_Tahminler'),(week,'Eslesik_Haftalik_Tahminler'),(scores,'Kurum_Bazli_Metrikler'),(agg,'Makro_Metrikler'),(winners,'Kurum_Bazli_Kazananlar'),(wins,'Kazanan_Model_Sayilari'),(comp,'Naive_Eslesik_Farklar'),(horizon_breakdown(day),'1_7_Gun_Ufuk_Analizi'),(week_breakdown(week),'Hafta_Bazli_Analiz')]:write(z,folder,'47_04V_'+name+'.tsv')
    print('\n=== 47.4V MAKRO METRIKLER ===');print(agg.sort_values(['hedef','olcek','MAE_sira']).to_string(index=False,float_format=lambda x:f'{x:,.4f}'))
    print('\n=== KURUM KAZANANLARI ===');print(wins.to_string(index=False))
    print('\n=== NAIVE-7 ESLESIK FARKLAR ===');print(comp.to_string(index=False,float_format=lambda x:f'{x:,.4f}'))
    return agg

def main():
    paths={k:Path(os.getenv('CESNET47V_'+k+'_DIR',str(ROOT/v))) for k,v in DIRS.items()}
    protocol(paths)
    a=readtsv(paths['A']/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv');mask=set(zip(a.kurum_id.astype(int),pd.to_datetime(a.tau_utc,utc=True)))
    check(len(a)==len(mask),'47A tekrarlanan anahtar');validate_mask(mask)
    files=[paths['A']/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv'];tables={}
    for h,suffix in [('GUN','Gunluk'),('HAFTA','Haftalik')]:
        lf=paths['O']/f'47_04O_Eslesik_{suffix}_Tahminler.tsv';files.append(lf)
        gf={scale:paths[tag]/f'47_04{tag}_{suffix}_Tahminler.tsv' for scale,tag in zip(SCALES,('U','S','D'))};files.extend(gf.values())
        tables[h]=combine(readtsv(lf),{k:readtsv(v) for k,v in gf.items()},mask,h)
    folder=ROOT/('47_04V_ALTI_MODEL_ESLESIK_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'));folder.mkdir(parents=True,exist_ok=False)
    analyze(tables['GUN'],tables['HAFTA'],folder)
    (folder/'47_04V_Ozet.json').write_text(json.dumps({'status':'TAM_ESLESIK_6_MODEL_VALIDATION','sources':{k:str(v) for k,v in paths.items()},'sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'day_keys':31164,'week_keys':4452,'models':list(MODELS),'institution_scores':9180,'training_cohort_global':{'10_minutes':269,'1_hour':270,'1_day':270},'test_read':False,'caveats':['single seed','not blind test','local recursive vs global direct','different global training cohort','SARIMA seasonal periods differ']},indent=2),encoding='utf8')
    print('OUT:',folder);print('BITTI: 47.4V kesifsel validation; model egitimi yok, GPU gerekmez.')

def selftest():
    taus=pd.to_datetime(['2025-07-07','2025-07-14','2025-07-21','2025-07-28','2025-08-04','2025-08-11','2025-09-15','2025-09-22'],utc=True)
    mask={(i,taus[j]) for i in range(255) for j in range(6 if i<209 else 5)} # 1484
    mask.remove((0,taus[0]));mask.remove((1,taus[1]));mask.update([(0,taus[6]),(1,taus[7])]);validate_mask(mask)
    tables={}
    for h in ('GUN','HAFTA'):
        d=pd.concat([expected(mask,h,s).to_frame(index=False) for s in SCALES],ignore_index=True)
        mul=1 if h=='GUN' else 7
        d['gercek']=(d.kurum_id+100.)*mul;d['payda']=10.*mul
        if h=='HAFTA':d.loc[d.kurum_id==21,'payda']=np.nan
        for i,m in enumerate(MODELS):d[m]=d.gercek+(i+1)*mul
        target='gunluk' if h=='GUN' else 'haftalik';den='gun' if h=='GUN' else 'hafta'
        g={}
        for s in SCALES:
            pieces=[]
            for m in ('Naive_7','LSTM','GRU'):
                b=d.loc[d.olcek==s,keys(h)+['gercek','payda',m]].rename(columns={'gercek':f'gercek_{target}_n_flows','payda':f'MASE_{den}_egitim_payda',m:f'tahmin_{target}_n_flows'});b['model']=m
                if h=='GUN':b['hedef_tarih_utc']=b.tau_utc+pd.to_timedelta(b.gun_ufku-1,unit='D');b=b.rename(columns={'gun_ufku':'gun_ileri'})
                pieces.append(b)
            g[s]=pd.concat(pieces,ignore_index=True)
        local=d.drop(columns=['LSTM','GRU']);tables[h]=combine(local,g,mask,h)
        bad={k:v.copy() for k,v in g.items()};bad['1_day']=bad['1_day'].iloc[1:]
        try:combine(local,bad,mask,h)
        except RuntimeError:pass
        else:raise AssertionError('Eksik satir kabul edildi')
    with tempfile.TemporaryDirectory() as tmp:
        agg=analyze(tables['GUN'],tables['HAFTA'],Path(tmp));check(np.allclose(agg.loc[agg.model=='Naive_7','makro_MAE'],[1,1,1,7,7,7]),'MAE fixture')
    print('SELFTEST BASARILI: 255 kurum / 1484 hafta, 6 model, NaN MASE, eksik anahtar reddi.')

if __name__=='__main__':
    if os.getenv('CESNET47V_SELF_TEST')=='1':selftest()
    else:main()
