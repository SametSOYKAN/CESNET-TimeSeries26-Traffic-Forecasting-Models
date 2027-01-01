# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | 47.4P | Eşleştirilmiş kurum MAE farkı ve duyarlılık.

GİRİŞ: 47.4O v1.1 tamamlanmış TSV çıktıları; model EĞİTMEZ, test verisi OKUMAZ.
ANALİZ BİRİMİ: kurum (n=255). Aynı kurumun çoklu haftalarını bağımsız örnek saymaz.

Çıktılar: tüm model çiftleri için kurum-başına MAE farkı; bootstrap yüzdelik
CI (kurumlar arası değişebilirlik varsayımı altında betimsel, doğrulama verisi
seçimi sonrası teyit edici çıkarım değil); Wilcoxon eşleştirilmiş test ve
Holm düzeltmesi (keşifsel); aynı farkın iyi/kötü kurumlara ayrışımı;
7 günlük tahmin ufku ve takvim haftası çözümlemesi.

Sadece VALİDASYON: bağımsız test olarak adlandırma. MASE tanımsız kurum
21 haftalık ölçekte dışlanır; MAE ve SMAPE kapsamı tam 255 kurumdur.

Colab: 06_Python_Kodları/ altına koyup runpy.run_path ile çalıştır.
İsteğe bağlı CESNET47P_IN_DIR, CESNET47P_OUT_DIR, CESNET47P_BOOT=2000,
CESNET47P_SEED=47; CESNET47P_SELF_TEST=1.
"""
from __future__ import annotations
import os, json, itertools
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT=Path(os.environ.get('CESNET47_REPORT_ROOT',
    '/content/drive/MyDrive/Colab Notebooks/03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'))
INDIR=Path(os.environ.get('CESNET47P_IN_DIR',str(ROOT/'47_04O_YEREL_3_MODEL_ESLESIK_KARSILASTIRMA')))
OUTDIR=Path(os.environ.get('CESNET47P_OUT_DIR',str(ROOT/'47_04P_YEREL_MODEL_ESLESIK_FARK_VE_BELIRSIZLIK')))
SCALES=('10_minutes','1_hour','1_day')
MODELS=('Naive_7','Ridge','HGB','SARIMA')
TARGETS=('GUN','HAFTA')
N_INST=255


def require(ok,msg):
    if not bool(ok): raise RuntimeError(msg)


def rd(filename):
    path=INDIR/filename
    require(path.is_file(),f'Kaynak yok: {path}')
    return pd.read_csv(path,sep='\t',encoding='utf-8-sig')


def save(df,name):
    df.to_csv(OUTDIR/name,sep='\t',index=False,encoding='utf-8-sig',float_format='%.15g')


def holm(p):
    a=np.asarray(p,dtype=float)
    require((np.isfinite(a)&(a>=0)&(a<=1)).all(),'Geçersiz p-değeri')
    order=np.argsort(a); n=len(a); result=np.empty(n,dtype=float)
    adjusted=np.maximum.accumulate(np.minimum(1.,a[order]*np.arange(n,0,-1)))
    result[order]=adjusted
    return result


def paired_stats(x,y,rng,B=2000):
    """Difference y-x; positive is increase in MAE (y worse)."""
    x=np.asarray(x,float); y=np.asarray(y,float)
    require(len(x)==len(y)==N_INST,'255 kurum eşleşmedi')
    require(np.isfinite(x).all() and np.isfinite(y).all() and (x>=0).all() and (y>=0).all(),
            'MAE sayısal değil')
    d=y-x
    # Resample 255 kurum together as paired vectors; all weeks stay in institution.
    # Low memory: a matrix of 2000x255 (max ~4 MB).
    bootidx=rng.integers(0,N_INST,size=(B,N_INST),endpoint=False)
    bootmean=np.mean(d[bootidx],axis=1)
    lo,hi=np.quantile(bootmean,[.025,.975])
    nonzero=d[~np.isclose(d,0,atol=1e-10,rtol=0)]
    if len(nonzero)>=1:
        try: p=float(wilcoxon(nonzero,alternative='two-sided',zero_method='wilcox',method='auto').pvalue)
        except ValueError: p=1.0
    else: p=1.0
    # Positive/negative signed contributions to macro difference are summed over institutions.
    costs=np.maximum(d,0); gains=np.maximum(-d,0)
    top10cost=float(np.sort(costs)[-10:].sum()/costs.sum()*100) if costs.sum()>0 else np.nan
    return {'MAE_referans':float(np.mean(x)), 'MAE_karsilastirilan':float(np.mean(y)),
      'ort_kurum_MAE_farki_y_eksi_x':float(np.mean(d)),
      'goreli_MAE_farki_yuzde':float((y.mean()-x.mean())/x.mean()*100) if x.mean()>0 else np.nan,
      'medyan_kurum_MAE_farki':float(np.median(d)),
      'bootstrap_CI95_alt':float(lo),'bootstrap_CI95_ust':float(hi),
      'karsilastirilan_daha_iyi_kurum':int((d<-1e-10).sum()),
      'referans_daha_iyi_kurum':int((d>1e-10).sum()),
      'esit_kurum':int(np.isclose(d,0,rtol=0,atol=1e-10).sum()),
      'top10_kayip_kurumu_pozitif_farka_katki_yuzde':top10cost,
      'karsilastirilan_kazanc_toplami':float(gains.sum()),
      'karsilastirilan_kayip_toplami':float(costs.sum()),
      'wilcoxon_kesifsel_p':p}


def analyze(scores,B=2000,seed=47):
    req={'hedef','olcek','model','kurum_id','MAE','MASE'}
    require(req.issubset(scores.columns),f'Eksik sütunlar: {req-set(scores.columns)}')
    require(len(scores)==len(TARGETS)*len(SCALES)*len(MODELS)*N_INST,
            f'Kurum metrik sayısı yanlış: {len(scores)}')
    require(not scores.duplicated(['hedef','olcek','model','kurum_id']).any(),
            'Tekrarlı kurum/model/ölçek anahtarı')
    require(set(scores.hedef)==set(TARGETS) and set(scores.olcek)==set(SCALES)
            and set(scores.model)==set(MODELS),'Eksik hedef/ölçek/model')
    rng=np.random.default_rng(seed)
    result=[]; ranks=[]; influence=[]
    for target in TARGETS:
      for scale in SCALES:
        z=scores[(scores.hedef==target)&(scores.olcek==scale)]
        wide=z.pivot(index='kurum_id',columns='model',values='MAE').sort_index()
        require(wide.shape==(N_INST,4) and wide.notna().all().all(),
                f'{target}/{scale}: eksik MAE veya kurum')
        require(set(wide.columns)==set(MODELS),f'{target}/{scale}: model eksik')
        # Per-institution ranks: lower MAE preferred. Mean rank of each model is descriptive.
        ranks0=wide.rank(axis=1,ascending=True,method='average')
        for m in MODELS:
            ranks.append({'hedef':target,'olcek':scale,'model':m,
                'ortalama_kurum_sirasi':float(ranks0[m].mean()),
                'medyan_kurum_MAE':float(wide[m].median()),
                'makro_kurum_MAE':float(wide[m].mean())})
        local=[]
        for i,(ref,cmp) in enumerate(itertools.combinations(MODELS,2)):
            s=paired_stats(wide[ref].to_numpy(),wide[cmp].to_numpy(),rng,B)
            row={'hedef':target,'olcek':scale,'referans':ref,'karsilastirilan':cmp,**s}
            local.append(row)
            diff=wide[cmp].to_numpy()-wide[ref].to_numpy()
            idxs=np.argsort(diff)[-min(10,len(diff)):][::-1]
            for rank,j in enumerate(idxs,1):
                influence.append({'hedef':target,'olcek':scale,'referans':ref,
                    'karsilastirilan':cmp,'kayip_sirasi':rank,
                    'kurum_id':int(wide.index[j]),'MAE_farki_y_eksi_x':float(diff[j])})
        corrected=holm([r['wilcoxon_kesifsel_p'] for r in local])
        for r,p in zip(local,corrected):r['holm_duzeltilmis_p_kesifsel']=float(p)
        result.extend(local)
    return pd.DataFrame(result),pd.DataFrame(ranks),pd.DataFrame(influence)


def check_aux(winners,scores,horizon,calendar):
    require(len(winners)==N_INST*6,'47.4O kazananlar sayısı yanlış')
    require(len(horizon)==3*7*4 and set(horizon.gun_ufku)==set(range(1,8)),
            '47.4O ufuk satırı eksik')
    require(len(calendar)==3*8*4,'47.4O hafta kırılımı eksik')
    require(not calendar.duplicated(['olcek','tau_utc','model']).any(),
            '47.4O hafta/model anahtarı tekrarlı')
    require((calendar.groupby('olcek').tau_utc.nunique()==8).all(),
            'Her çözünürlükte 8 ayrı doğrulama haftası bulunmalı')
    require(not horizon.duplicated(['olcek','gun_ufku','model']).any(),
            '47.4O ufuk/model anahtarı tekrarlı')
    # Reconstruct exact per-institution winner, flag ties separately; no silent tie-breaking.
    w=scores.pivot(index=['hedef','olcek','kurum_id'],columns='model',values='MAE')
    compute=w.idxmin(axis=1).rename('computed_winner').reset_index()
    merged=winners.merge(compute,on=['hedef','olcek','kurum_id'],validate='one_to_one')
    ok=((merged.kazanan_MAE==merged.computed_winner)|(merged.kazanan_MAE=='ESITLIK')).all()
    require(ok,'47.4O kurum kazananları yeniden hesaplanınca uyuşmadı')


def selftest():
    rng=np.random.default_rng(47)
    a=np.arange(1,N_INST+1.)
    res=paired_stats(a,a+2,rng,B=300)
    require(res['karsilastirilan_daha_iyi_kurum']==0 and res['referans_daha_iyi_kurum']==255,
            'Eşleştirilmiş işaret kontrolü bozuk')
    require(abs(res['ort_kurum_MAE_farki_y_eksi_x']-2)<1e-11,'MAE farkı hatası')
    require(np.allclose(holm([.04,.001,.02]),[.04,.003,.04]),'Holm kontrolü hatası')
    print('47.4P SELFTEST OK — sentetik eşleşme, bootstrap ve Holm. Gerçek CESNET verisi değildir.')


def main():
    B=int(os.environ.get('CESNET47P_BOOT','2000'))
    seed=int(os.environ.get('CESNET47P_SEED','47'))
    require(500<=B<=50000,'Bootstrap tekrar sayısı 500–50.000 olmalı')
    original=INDIR/'47_04O_Ozet.json'
    require(original.exists(),f'47.4O özet bulunamadı: {original}')
    meta=json.loads(original.read_text(encoding='utf-8'))
    require(meta.get('durum')=='TAM_ESLESIK_YEREL_4_MODEL' and meta.get('tam_kurum_hafta')==1484
            and meta.get('kurum')==255,'47.4O tam eşleştirme raporu değil')
    score=rd('47_04O_Kurum_Bazli_Metrikler.tsv')
    winners=rd('47_04O_Kurum_Bazli_Kazananlar.tsv')
    horiz=rd('47_04O_1_7_Gun_Ufuk_Analizi.tsv')
    cal=rd('47_04O_Hafta_Bazli_Analiz.tsv')
    check_aux(winners,score,horiz,cal)
    pair,ranks,influence=analyze(score,B,seed)
    # All comparisons in 47P are validation-exploratory; record this prominently.
    OUTDIR.mkdir(parents=True,exist_ok=True)
    save(pair,'47_04P_Ikili_Kurum_MAE_Farklari_ve_Belirsizlik.tsv')
    save(ranks,'47_04P_Kurum_Siralari_ve_Medyan.tsv')
    save(influence,'47_04P_En_Buyuk_Kayip_Farki_Kurumlari.tsv')
    save(horiz,'47_04P_1_7_Gun_Ufku_Kaynak_47O.tsv')
    save(cal,'47_04P_Hafta_Bazli_Kaynak_47O.tsv')
    out={'deney':'47.4P','statue':'DOGRULAMA_KESIFSEL_ESLESIK_ANALIZ',
        'kurum_birimi':255,'kurum_hafta_ayni_birey_sayilmaz':True,
        'input_source':str(INDIR),'boot_iterations':B,'random_seed':seed,
        'multi_comparison':'Holm 6 çift / her hedef×ölçek ailesi',
        'inference_caveat':'Bootstrap/Wilcoxon yalnızca keşifsel; kurumların bağımsız/değiştirilebilir olması kanıtlanmadı, doğrulama verisi raporlanıyor ve modellere daha önce bakıldı; test değil',
        'no_training':True,'no_test':True,'generated_utc':datetime.now(timezone.utc).isoformat()}
    (OUTDIR/'47_04P_Ozet.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print('=== 47.4P | KURUM BAZLI EŞLEŞİK FARK / BELİRSİZLİK | MODEL EĞİTMEZ ===')
    print('47.4O:',INDIR)
    print('255 kurum; 6 hedef×çözünürlük grubu; her grupta 6 model çifti; bootstrap:',B)
    print('Not: +MAE farkı karşılaştırılan modelin DAHA KÖTÜ olması demek. Test değildir.')
    print('\n=== KRİTİK ÇİFTLER (AYNI HEDEF / AYNI ÇÖZÜNÜRLÜK) ===')
    spotlight=[('GUN','1_day','Ridge','HGB'),('HAFTA','1_hour','Naive_7','HGB'),
       ('GUN','1_hour','Naive_7','HGB'),('HAFTA','1_day','Naive_7','Ridge')]
    for target,scale,ref,cmp in spotlight:
        z=pair[(pair.hedef==target)&(pair.olcek==scale)&(pair.referans==ref)&(pair.karsilastirilan==cmp)]
        if z.empty:
            z=pair[(pair.hedef==target)&(pair.olcek==scale)&(pair.referans==cmp)&(pair.karsilastirilan==ref)]
        print(z[['hedef','olcek','referans','karsilastirilan','ort_kurum_MAE_farki_y_eksi_x',
                 'medyan_kurum_MAE_farki','bootstrap_CI95_alt','bootstrap_CI95_ust',
                 'karsilastirilan_daha_iyi_kurum','referans_daha_iyi_kurum',
                 'holm_duzeltilmis_p_kesifsel']].to_string(index=False,float_format=lambda v:f'{v:,.4f}'))
    print('\n=== ORTALAMA KURUM SIRALARI (DAHA DÜŞÜK İYİ) ===')
    print(ranks.pivot_table(index=['hedef','olcek'],columns='model',values='ortalama_kurum_sirasi').to_string(float_format=lambda v:f'{v:.3f}'))
    print('\n=== 1–7 GÜNLÜK UFKUNDA MAKRO KURUM MAE ===')
    hp=horiz.pivot(index=['olcek','gun_ufku'],columns='model',values='makro_kurum_MAE')
    print(hp[[*MODELS]].to_string(float_format=lambda v:f'{v:,.1f}'))
    print('\n=== HAFTALARA GÖRE POOLED MAE (KURUM-MAKRO DEĞİL) ===')
    cp=cal.pivot(index=['olcek','tau_utc'],columns='model',values='pooled_hafta_MAE')
    print(cp[[*MODELS]].to_string(float_format=lambda v:f'{v:,.1f}'))
    print('\nÇIKTI:',OUTDIR)
    print('BİTTİ: Keşifsel validation analizi. GPU GEREKMEZ; yeni eğitim yok.')

if __name__=='__main__':
    if os.environ.get('CESNET47P_SELF_TEST')=='1':selftest()
    else:main()
