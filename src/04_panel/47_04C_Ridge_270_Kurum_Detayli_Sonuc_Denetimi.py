# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | Deney 47.4C | 270 kurum Ridge doğrulama SONUÇ DENETİMİ.

Yalnızca 47.4A ve 47.4B çıktıları üzerinde çalışır; CESNET ham verilerini açmaz,
model eğitmez, 2025-10-09+ tarihsel test hedeflerine erişmez.

Colab: Drive klasörüne 06_Python_Kodları içine koyarak runpy.run_path ile çalıştır.
İsteğe bağlı ortam değişkeni CESNET47C_B_DIR=47.4B sonuç klasörüne tam yol.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
OUT_ROOT = Path(os.environ.get('CESNET47_REPORT_ROOT', str(
    ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi')))
A_DEFAULT = OUT_ROOT/'47_04A_TEK_TAU_ORTAK_MASKE_20261114T011757_982431Z'
A_DIR = Path(os.environ.get('CESNET47C_A_DIR', str(A_DEFAULT)))
VALID_START = pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END = pd.Timestamp('2025-10-09T00:00:00Z')
TRAIN_END = VALID_START
SCALES = ['10_minutes','1_hour','1_day']
MODELS = ['Naive_7','Ridge']
METRICS = ['SMAPE_yuzde','MAE','RMSE','WAPE_yuzde','MASE']


def ensure(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)


def load_tsv(p):
    ensure(p.is_file(), f'Gerekli dosya eksik: {p}')
    return pd.read_csv(p,sep='\t',encoding='utf-8-sig')


def as_markdown(df):
    try:
        return df.to_markdown(index=False,floatfmt='.4f')
    except ImportError:
        return '```\n'+df.to_string(index=False)+'\n```'


def export(df, p):
    df.to_csv(p,sep='\t',index=False,encoding='utf-8-sig',float_format='%.10g')
    print(f'Kaydedildi: {p.name} | {len(df):,} satır')


def one_smape(actual,pred):
    denom=np.abs(actual)+np.abs(pred)
    return np.divide(200*np.abs(actual-pred),denom,
                     out=np.zeros_like(denom,dtype=float),where=denom>0)


def score_summary(score):
    res=(score.groupby(['hedef','olcek','model'],as_index=False)
        .agg(n_kurum=('kurum_id','nunique'),
             makro_SMAPE=('SMAPE_yuzde','mean'),
             makro_MAE=('MAE','mean'),
             makro_RMSE=('RMSE','mean'),
             makro_WAPE=('WAPE_yuzde','mean'),
             makro_MASE=('MASE','mean'),
             ortanca_R2=('R2','median'),
             R2_Q1=('R2',lambda x:x.quantile(.25)),
             R2_Q3=('R2',lambda x:x.quantile(.75)),
             R2_tanimli=('R2','count'),
             ortanca_hafta=('n_tahmin_baslangici','median')))
    return res


def compare_institutions(score):
    rows=[]
    for (target,scale),group in score.groupby(['hedef','olcek']):
        g=group.set_index(['kurum_id','model'])
        for metric in METRICS:
            p=g[metric].unstack('model')[MODELS].dropna()
            diff=p['Naive_7']-p['Ridge']  # pozitif -> Ridge daha iyi
            wins=int((diff>1e-9).sum());loss=int((diff< -1e-9).sum())
            ties=int(len(diff)-wins-loss)
            rows.append({'hedef':target,'olcek':scale,'metrik':metric,
                'n_ortak_kurum':len(diff),'ridge_iyi_kurum':wins,
                'naive_iyi_kurum':loss,'esit_kurum':ties,
                'ridge_kazanma_orani_yuzde':100*wins/len(diff) if len(diff) else np.nan,
                'ortanca_naive_eksi_ridge':float(diff.median()) if len(diff) else np.nan})
    return pd.DataFrame(rows)


def pairwise_abs(weekly):
    key=['kurum_id','tau_utc','olcek']
    p=(weekly.pivot(index=key,columns='model',values='tahmin_haftalik_n_flows'))
    ensure(p.notna().all().all(),'Haftalık eşleşen tahminler eksik')
    actual=weekly.groupby(key)['gercek_haftalik_n_flows'].first()
    err_r=np.abs(p['Ridge']-actual)
    err_n=np.abs(p['Naive_7']-actual)
    tab=pd.DataFrame({'Ridge_mutlak_hata':err_r,'Naive_7_mutlak_hata':err_n,
        'Naive_eksi_Ridge':err_n-err_r}).reset_index()
    summary=(tab.groupby('olcek',as_index=False)
         .agg(n_kurum_hafta=('kurum_id','size'),
              ridge_iyi=('Naive_eksi_Ridge',lambda x:int((x>1e-9).sum())),
              naive_iyi=('Naive_eksi_Ridge',lambda x:int((x< -1e-9).sum())),
              esit=('Naive_eksi_Ridge',lambda x:int((np.abs(x)<=1e-9).sum())),
              ortanca_hata_farki=('Naive_eksi_Ridge','median')))
    summary['ridge_iyi_oran_yuzde']=100*summary['ridge_iyi']/summary['n_kurum_hafta']
    return tab,summary


def horizon_stats(daily):
    df=daily.copy()
    a=df['gercek_gunluk_n_flows'].to_numpy(float)
    p=df['tahmin_gunluk_n_flows'].to_numpy(float)
    df['mutlak_hata']=np.abs(a-p)
    df['SMAPE_tekil']=one_smape(a,p)
    out=(df.groupby(['olcek','model','gun_ufku'],as_index=False)
        .agg(n_kurum_gun=('kurum_id','size'),
             n_kurum=('kurum_id','nunique'),
             MAE=('mutlak_hata','mean'),
             SMAPE_yuzde=('SMAPE_tekil','mean'),
             toplam_mutlak_hata=('mutlak_hata','sum'),
             toplam_gercek=('gercek_gunluk_n_flows','sum')))
    out['WAPE_yuzde']=np.where(out['toplam_gercek']>0,
                    100*out['toplam_mutlak_hata']/out['toplam_gercek'],np.nan)
    out=out.drop(columns=['toplam_mutlak_hata','toplam_gercek'])
    return out


def week_stats(weekly):
    df=weekly.copy()
    a=df['gercek_haftalik_n_flows'].to_numpy(float)
    p=df['tahmin_haftalik_n_flows'].to_numpy(float)
    df['mutlak_hata']=np.abs(a-p)
    df['SMAPE_tekil']=one_smape(a,p)
    out=(df.groupby(['tau_utc','olcek','model'],as_index=False)
       .agg(n_kurum=('kurum_id','nunique'),
            MAE=('mutlak_hata','mean'),
            SMAPE_yuzde=('SMAPE_tekil','mean'),
            toplam_mutlak_hata=('mutlak_hata','sum'),
            toplam_gercek=('gercek_haftalik_n_flows','sum')))
    out['WAPE_yuzde']=np.where(out['toplam_gercek']>0,
                    100*out['toplam_mutlak_hata']/out['toplam_gercek'],np.nan)
    return out.drop(columns=['toplam_mutlak_hata','toplam_gercek'])


def main():
    override=os.environ.get('CESNET47C_B_DIR')
    candidates=sorted(OUT_ROOT.glob('47_04B_RIDGE_PILOT_*'))
    b_dir=Path(override) if override else (candidates[-1] if candidates else None)
    ensure(b_dir is not None and b_dir.is_dir(), '47.4B sonuç klasörü bulunamadı')
    print('='*76)
    print('CESNET-TimeSeries26 | 47.4C | RIDGE 270 KURUM SONUÇ DENETİMİ')
    print('YALNIZ SONUÇ DOSYALARI | YENİ EĞİTİM YOK | TARİHSEL TEST YOK')
    print('Kaynak:',b_dir)
    print('Ortak maske:',A_DIR)
    print('='*76)
    daily=load_tsv(b_dir/'47_04B_Gunluk_Tahminler.tsv')
    weekly=load_tsv(b_dir/'47_04B_Haftalik_Tahminler.tsv')
    trained=load_tsv(b_dir/'47_04B_Egitim_Kayitlari.tsv')
    issues=load_tsv(b_dir/'47_04B_Eksik_Veya_Hatali_Kosullar.tsv')
    score=load_tsv(b_dir/'47_04B_Kurum_Bazli_6_Metrik.tsv')
    mask=load_tsv(A_DIR/'47_04A_Ortak_Uygun_Kurum_Haftalar.tsv')
    cohort=load_tsv(A_DIR/'47_04A_Ilk_Yil_Kurum_Kohortu.tsv')
    for df in (daily,weekly,mask):
        df['tau_utc']=pd.to_datetime(df['tau_utc'],utc=True)

    # -------------------------- Kapsam ve bütünlük -------------------------------
    ensure(len(cohort)==285 and len(mask)==1484,'47.4A kohort/maske değişmiş')
    ensure(len(trained)==810 and len(issues)==0,'810 eğitim veya sıfır hata koşulu sağlanmadı')
    ensure(trained['kurum_id'].nunique()==270,'270 ayrı eğitim kurumu yok')
    ensure(set(trained['olcek'].unique())==set(SCALES),'Eğitim ölçeklerinden biri eksik')
    ensure(len(daily)==1484*7*6 and len(weekly)==1484*6,
           '47.4A ortak maskesine göre günlük/haftalık satır sayısı eksik')
    ensure(len(score)==255*3*2*2,'Kurum bazlı metrik satırları beklenenle uyuşmuyor')
    ensure(set(daily['model'].unique())==set(MODELS) and
           set(daily['olcek'].unique())==set(SCALES),'Eksik tahmin stratejisi')
    ensure((trained['egitim_son_utc_haric'].astype(str).str.contains('2025-07-01')).all(),
           'Eğitim bitiş tarihi uyuşmuyor')
    ensure((daily.tau_utc>=VALID_START).all() and
           (daily.tau_utc+pd.Timedelta(days=7)<=VALID_END).all(),
           'Doğrulama dışı tahmin başlangıcı var')
    ensure((weekly.tau_utc>=VALID_START).all() and
           (weekly.tau_utc+pd.Timedelta(days=7)<=VALID_END).all(),
           'Doğrulama dışı haftalık tahmin var')
    key=['kurum_id','tau_utc']
    pairs_w=weekly[key].drop_duplicates().sort_values(key).reset_index(drop=True)
    pairs_m=mask[key].drop_duplicates().sort_values(key).reset_index(drop=True)
    ensure(pairs_w.equals(pairs_m),'Tahmin yapılan kurum-haftalar 47.4A maskesiyle aynı değil')
    ensure(len(pairs_w)==1484 and len(pairs_w.kurum_id.unique())==255,
           'Ortak 1484 kurum-hafta/255 kurum doğrulanmadı')
    ensure(not daily.duplicated(key+['gun_ufku','olcek','model']).any(),
           'Tekrarlanan günlük tahmin anahtarı var')
    ensure(not weekly.duplicated(key+['olcek','model']).any(),
           'Tekrarlanan haftalık tahmin anahtarı var')
    ensure((daily.groupby(key+['olcek','model']).size()==7).all(),
           'Bazı kurum/başlangıç/model gruplarında 7 gün yok')
    ensure((daily.groupby(key+['gun_ufku']).size()==6).all(),
           'Bir hedef gün için 3 ölçek x 2 yöntem eşleşmiyor')
    ensure((weekly.groupby(key).size()==6).all(),
           'Bir hedef haftasında 3 ölçek x 2 yöntem eşleşmiyor')
    ensure((daily.groupby(key+['gun_ufku'])['gercek_gunluk_n_flows']
          .agg(lambda x:x.max()-x.min())<1e-6).all(),
           'Aynı hedef günün gerçekleri stratejilere göre farklı')
    ensure((weekly.groupby(key)['gercek_haftalik_n_flows']
          .agg(lambda x:x.max()-x.min())<1e-6).all(),
           'Aynı hedef haftanın gerçekleri stratejilere göre farklı')
    true_days=(daily.groupby(key+['gun_ufku'])['gercek_gunluk_n_flows'].first()
               .groupby(level=[0,1]).sum().sort_index())
    true_weeks=weekly.groupby(key)['gercek_haftalik_n_flows'].first().sort_index()
    ensure(np.allclose(true_days.to_numpy(),true_weeks.to_numpy(),rtol=0,atol=1e-6),
           'Haftalık gerçek trafik 7 günlük gerçekle uyuşmuyor')
    pred_days=(daily.groupby(key+['olcek','model'])
          ['tahmin_gunluk_n_flows'].sum().sort_index())
    pred_weeks=weekly.set_index(key+['olcek','model'])['tahmin_haftalik_n_flows'].sort_index()
    ensure(np.allclose(pred_days.to_numpy(),pred_weeks.to_numpy(),rtol=1e-12,atol=1e-5),
           'Haftalık tahmin günlük tahminlerin toplamı değil')
    nv=daily.loc[daily.model=='Naive_7']
    ensure((nv.groupby(key+['gun_ufku'])['tahmin_gunluk_n_flows']
            .agg(lambda x:x.max()-x.min())<1e-6).all(),
           'Naive-7 üç ölçek arasında farklı çıktı verdi')
    all_weeks=pd.date_range('2025-07-07','2025-09-29',freq='W-MON',tz='UTC')
    evaluated=sorted(weekly.tau_utc.unique())
    missed=[str(t.date()) for t in all_weeks if t not in evaluated]

    macros=score_summary(score)
    wins=compare_institutions(score)
    week_pair,week_pair_sum=pairwise_abs(weekly)
    horizon=horizon_stats(daily)
    by_week=week_stats(weekly)
    maliyet_train=(trained.groupby('olcek',as_index=False)
        .agg(n_model=('kurum_id','count'), toplam_egitim_saniye=('egitim_saniye','sum'),
             ortanca_egitim_saniye=('egitim_saniye','median'),
             en_uzun_egitim_saniye=('egitim_saniye','max')))
    maliyet_tahmin=(weekly.loc[weekly.model=='Ridge'].groupby('olcek',as_index=False)
        .agg(n_kurum_hafta=('kurum_id','size'),
             toplam_tahmin_saniye=('tahmin_saniye','sum'),
             ortanca_tahmin_saniye=('tahmin_saniye','median'),
             p95_tahmin_saniye=('tahmin_saniye',lambda x:x.quantile(.95)),
             en_uzun_tahmin_saniye=('tahmin_saniye','max')))
    maliyet=maliyet_train.merge(maliyet_tahmin,on='olcek',how='inner')
    counts=(pairs_w.groupby('tau_utc').size().reset_index(name='kurum_sayisi'))
    summary={
      'durum':'47.4C RIDGE SONUÇ DENETİMİ TAMAMLANDI',
      'kaynak_47_04B':str(b_dir),
      'kaynak_47_04A':str(A_DIR),
      'uc_olcek_egitilen_kurum':270,
      'egitilen_model':810,
      'ortak_degerlendirilen_kurum':255,
      'ortak_kurum_hafta':1484,
      'ortak_kurum_gun':10388,
      'tam_dogrulama_takvim_haftasi':13,
      'enaz_bir_kurumda_degerlendirilen_hafta':len(evaluated),
      'hedef_veri_butunlugu_nedeniyle_hic_uygun_kurum_olmayan_haftalar':missed,
      'satir_gunluk':len(daily),'satir_haftalik':len(weekly),
      'baslangic_model_yapilandirmasi_degisikligi_yok':True,
      'yeniden_model_egitildi':False,'test_hedeflerine_erisim_yok':True,
      'uyarilar':[
        'Makro R2 negatif uç değerlere hassas; tek başına model sıralamasına uygun değildir.',
        '255 kurum ve 1484 kurum-hafta birbirinden zamansal/kurumsal bağımsız örnekler değildir.',
        'Aynı validation dönemi sonuçları ileride kör bağımsız test gibi kullanılmamalı.',
        'Üç çözünürlükte gecikme özellikleri fiziksel süre bakımından tam eşleşmiyor.',
        'Eksik/uyumsuz hedefler ortak maske ile dışlanmıştır, seçilim yanlılığı olabilir.',
        'Kapsamın ve CSV tutarlılığının doğrulanması geleceğe sızıntıyı tek başına kanıtlamaz; 47.4B kaynak kodu da denetlenmelidir.'
      ]}
    out=OUT_ROOT/('47_04C_RIDGE_SONUC_DENETIMI_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    export(macros,out/'47_04C_Makro_Metrikler_ve_Ortanca_R2.tsv')
    export(wins,out/'47_04C_Ridge_Naive_Kurum_Kazanimlari.tsv')
    export(week_pair_sum,out/'47_04C_Ridge_Naive_Kurum_Hafta_Kazanim_Ozeti.tsv')
    export(horizon,out/'47_04C_Gunluk_Ufuk_1_7_Hatalari.tsv')
    export(by_week,out/'47_04C_Hafta_Bazli_Hatalar.tsv')
    export(counts,out/'47_04C_Hafta_Bazli_Ornek_Kapsami.tsv')
    export(maliyet,out/'47_04C_Egitim_ve_Tahmin_Maliyeti.tsv')
    (out/'47_04C_Denetim_Ozeti.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    report=(
        '# CESNET-TimeSeries26 | Deney 47.4C | Ridge sonuç denetimi\n\n'
        f'Kaynak çıktı: `{b_dir}`\n\n'
        f'270 kurumda 810 Ridge eğitimi; {len(pairs_w.kurum_id.unique())} kurumda '
        f'{len(pairs_w)} ortak kurum-hafta ve {len(pairs_w)*7} kurum-gün. '
        'Üç çözünürlük, Ridge ve Naive-7 aynı hedeflerde.\n\n'
        f'13 olası haftanın {len(evaluated)} haftasında en az bir kurum değerlendirildi; '
        f'hiç uygun haftası olmayan takvim haftaları: {", ".join(missed)}.\n\n'
        '## Model başına kurum bazlı metrik ortalamaları ve medyan R²\n\n'
        +as_markdown(macros)+'\n\n'
        '## Kurum bazlı Ridge / Naive-7 kazanma sayısı\n\n'
        +as_markdown(wins)+'\n\n'
        '## Haftalık tekil (kurum-hafta) mutlak hata kazanımları\n\n'
        +as_markdown(week_pair_sum)+'\n\n'
        '## Eğitim ve tahmin maliyeti (kaydedilmiş süreler)\n\n'
        +as_markdown(maliyet)+'\n\n'
        '## Bilimsel yorum sınırı\n\n'
        'Bu bir *doğrulama* denetimidir; ayrı kör bağımsız test değildir. '
        'Makro R² birkaç düşük-varyanslı kurumda aşırı negatif olabilir. '
        'Günlük ufuk 1–7 metrikleri ve haftaya göre hatalar ayrıca TSV olarak kayıtlıdır. '
        'Süre ve hata profili incelenmeden yeni model üstünlüğü ilan edilmez.\n'
    )
    (out/'47_04C_Bilimsel_Sonuc_Ozeti.md').write_text(report,encoding='utf-8')
    print('\n*** DENETİM DOĞRULANDI ***')
    print('Eğitim: 270 kurum x 3 Ridge = 810')
    print('Ortak maske: 255 kurum / 1484 kurum-hafta / 10388 kurum-gün')
    print('13 doğrulama haftasından en az 1 kurumu bulunan:',len(evaluated))
    print('Hiç uygun kurum bulunmayan haftalar:',missed)
    print('\nMAKRO ÖZET VE MEDYAN R2:')
    print(macros[['hedef','olcek','model','n_kurum','makro_SMAPE','makro_MAE',
                  'makro_MASE','ortanca_R2']].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nKURUM-HAFTA MUTLAK HATA KAZANIMLARI:')
    print(week_pair_sum.to_string(index=False,float_format=lambda x:f'{x:.3f}'))
    print('\nEĞİTİM / TAHMİN MALİYETİ:')
    print(maliyet[['olcek','n_model','toplam_egitim_saniye','toplam_tahmin_saniye',
                   'ortanca_tahmin_saniye']].to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nÇıktı:',out)
    print('BİTTİ: Eğitim yapılmadı, tarihsel test hedefi okunmadı.')


if __name__ == '__main__':
    main()
