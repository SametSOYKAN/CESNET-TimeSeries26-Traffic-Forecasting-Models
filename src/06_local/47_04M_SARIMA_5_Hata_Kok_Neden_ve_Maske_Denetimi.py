# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | Deney 47.4M | 47.4L basarisiz gorev kok neden / maske denetimi.

YALNIZCA raporlar/metadata okur. 47.4L verilerini veya 47.4A ortak maskesini
DEGISTIRMEZ; model EGITMEZ; gercek test hedeflerine ERISMEZ.

Colab: once Google Drive mount. Daha sonra:
  runpy.run_path('/content/drive/MyDrive/Colab Notebooks/06_Python_Kodları/'
                 '47_04M_SARIMA_5_Hata_Kok_Neden_ve_Maske_Denetimi.py',run_name='__main__')

Opsiyonel ortam degiskenleri:
 CESNET47M_47L_DIR  -> 47L tam calisma klasoru
 CESNET47M_MASK     -> 47.4A ortak maske TSV yolu
 CESNET47M_OUT_DIR  -> rapor ciktisi klasoru
 CESNET47M_ONLY_PRINT=1 -> TSV/JSON dosyalarini olusturmaz
"""
from __future__ import annotations
import os, sys, json, collections
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
BASE=ROOT/'03_Deneyler'/'47_Yeni_Zaman_Olcegi_Calismasi'
RUN=Path(os.environ.get('CESNET47M_47L_DIR', str(BASE/'47_04L_SARIMA_270_TAM_RESUME')))
OUT=Path(os.environ.get('CESNET47M_OUT_DIR', str(BASE/'47_04M_SARIMA_5_HATA_DENETIMI')))
SCALES=('10_minutes','1_hour','1_day')
EXPECTED_N=1484
KNOWN_FAILS=[(148,'10_minutes'),(153,'1_day'),(192,'10_minutes'),(284,'10_minutes'),(284,'1_hour')]
NAMES={'t':'47_04L_Calisma_Kayitlari.tsv','i':'47_04L_Hatalar.tsv',
       'w':'47_04L_Haftalik_Tahminler.tsv','d':'47_04L_Gunluk_Tahminler.tsv'}

def require(cond,msg):
    if not cond:raise RuntimeError(msg)

def readtsv(path,required=None):
    require(path.is_file(),f'Dosya bulunamadi: {path}')
    dat=pd.read_csv(path,sep='\t',encoding='utf-8-sig',low_memory=False)
    if required:require(set(required).issubset(dat.columns),f'Sutunlar eksik: {path} / {required}')
    return dat

def parse_mask():
    supplied=os.environ.get('CESNET47M_MASK','').strip()
    if supplied: p=Path(supplied)
    else:
        possibilities=sorted(BASE.glob('47_04A_*/47_04A_Ortak_Uygun_Kurum_Haftalar.tsv'))
        require(bool(possibilities),'47.4A ortak maske dosyasi bulunamadi. CESNET47M_MASK ortam degiskenini belirtin.')
        require(len(possibilities)==1, 'Birden cok 47.4A ortak maske var; CESNET47M_MASK ile dogrusunu secin: '+str(possibilities))
        p=possibilities[0]
    mask=readtsv(p,['kurum_id','tau_utc'])
    require(len(mask)==EXPECTED_N,f'Maske {len(mask)} (beklenen 1484)')
    mask=mask[['kurum_id','tau_utc']].copy()
    mask['kurum_id']=pd.to_numeric(mask['kurum_id'],errors='raise').astype(int)
    mask['tau_utc']=pd.to_datetime(mask['tau_utc'],utc=True,errors='raise')
    require(not mask.duplicated().any(),'47.4A maskesinde mukerrer kurum-tau var')
    return mask,p

def short(txt,limit=400):
    x='' if txt is None or pd.isna(txt) else str(txt)
    return x if len(x)<=limit else x[:limit]+'...'

def inspect_records():
    require(RUN.is_dir(),'47L deney klasoru bulunamadi: '+str(RUN))
    t=readtsv(RUN/NAMES['t'],['kurum_id','olcek','durum','planli_tau','hata'])
    i=readtsv(RUN/NAMES['i'],['kurum_id','olcek','durum','hata'])
    w=readtsv(RUN/NAMES['w'],['kurum_id','tau_utc','olcek','model'])
    d=readtsv(RUN/NAMES['d'],['kurum_id','tau_utc','olcek','model','gun_ufku'])
    print('='*98)
    print('CESNET TS26 | 47.4M | 47.4L BES HATA KOK NEDEN ve ORTAK MASKE DENETIMI')
    print('47L klasoru:',RUN)
    print('BU KOD MODEL EGITMEZ, 47L GOREVLERINI YENIDEN CALISTIRMAZ, TEST VERISINI OKUMAZ.')
    print('='*98)
    require(len(t)==810,f'Beklenen 810 gorev kaydi, mevcut: {len(t)}')
    require(not t[['kurum_id','olcek']].duplicated().any(),'Gorev kayitlarinda tekrar var')
    mask,maskfile=parse_mask()
    print('47.4A ortak maske:',maskfile,'|',len(mask),'kurum-hafta')
    print('47L toplu kayitlar: gorev',len(t),' / gunluk',len(d),' / haftalik',len(w),' / sorun',len(i))
    tasks=[]
    fail=t.loc[t['durum'].astype(str)!='BASARILI'].copy()
    require(len(fail)==5,f'Konsol 5 hata diyor, kayitta {len(fail)} var; guncel kayit mi?')
    failpairs={(int(r.kurum_id),str(r.olcek)) for r in fail.itertuples()}
    require(failpairs==set(KNOWN_FAILS),f'Hata gorev listesi konsoldan farkli: {failpairs}')
    print('\n--- BEKLEYEN 5 GOREVIN KAYDEDILMIS GERCEK HATA MESAJLARI ---')
    for idx,r in enumerate(fail.itertuples(index=False),1):
        inst=int(r.kurum_id);scale=str(r.olcek)
        td=RUN/'gorevler'/f'kurum_{inst:03d}_{scale}'
        state=td/'DURUM.json'
        meta={}
        if state.is_file():
            try:meta=json.loads(state.read_text(encoding='utf-8'))
            except Exception as exc:meta={'metadata_okuma_hatasi':str(exc)}
        relevant=i.loc[(i.kurum_id.astype(int)==inst)&(i.olcek.astype(str)==scale)]
        error_msgs=list(dict.fromkeys([short(r.hata,1200)]+[short(x,1200) for x in relevant.hata.tolist()]))
        print(f'[{idx}/5] kurum={inst} / olcek={scale} / planli_tau={int(r.planli_tau)} / durum={r.durum}')
        for h in error_msgs:
            if h:print('   HATA:',h)
        print('   gorev_durumu:',meta.get('durum','DURUM.json bulunamadi'),
              '| toplam_haftalik_satir:',meta.get('n_weekly','?'))
        tasks.append(dict(kurum_id=inst,olcek=scale,durum=str(r.durum),planli_tau=int(r.planli_tau),
                          converged=short(getattr(r,'converged',None)),
                          hata=' || '.join(x for x in error_msgs if x),
                          n_weekly=meta.get('n_weekly'),state_file=str(state),
                          wall_saniye=getattr(r,'wall_saniye',None),
                          peak_rss_mb=getattr(r,'peak_rss_mb',None)))
    error_df=pd.DataFrame(tasks)
    print('\n--- GERCEK ORTAK MASKE KAPSAMI (cozunurluk ayrilmali!) ---')
    w['kurum_id']=pd.to_numeric(w['kurum_id'],errors='raise').astype(int)
    w['tau_utc']=pd.to_datetime(w['tau_utc'],utc=True,errors='raise')
    d['kurum_id']=pd.to_numeric(d['kurum_id'],errors='raise').astype(int)
    d['tau_utc']=pd.to_datetime(d['tau_utc'],utc=True,errors='raise')
    expect={(int(r.kurum_id),r.tau_utc) for r in mask.itertuples(index=False)}
    cov=[];missing=[]
    for scale in SCALES:
        sub=w.loc[(w.olcek==scale)&(w.model=='SARIMA_47L')]
        got={(int(r.kurum_id),r.tau_utc) for r in sub.itertuples(index=False)}
        require(len(got)==len(sub),f'SARIMA haftalik kayitlarinda tekrar var, olcek={scale}')
        unexpected=got-expect
        require(not unexpected,f'Maske DISI tahmin anahtari olcek={scale}: {list(unexpected)[:3]}')
        lost=sorted(expect-got)
        naive=w.loc[(w.olcek==scale)&(w.model=='Naive_7')]
        nk={(int(r.kurum_id),r.tau_utc) for r in naive.itertuples(index=False)}
        require(got==nk,f'SARIMA ile Naive-7 eslesmiyor, olcek={scale}')
        ndaily=len(d.loc[(d.olcek==scale)&(d.model=='SARIMA_47L')])
        require(ndaily==7*len(got),f'Gunluk kayit sayisi 7x haftalik tahmin degil, olcek={scale}')
        present_inst=len(set(x[0] for x in got))
        cov.append({'olcek':scale,'beklenen_kurum_hafta':EXPECTED_N,'SARIMA_Naive_eslesik_tahmin':len(got),
                    'eksik_kurum_olcek_hafta':len(lost),'gunluk_sarima_kayit':ndaily,
                    'degerlendirilen_kurum':present_inst})
        print(f' {scale:>10} | beklenen={EXPECTED_N:4} eslesik={len(got):4} eksik={len(lost):2} '
              f'degerlenen_kurum={present_inst:3} | gunlukSARIMA={ndaily:5}')
        counter=collections.Counter(x[0] for x in lost)
        if counter:print('    eksik kurum baslangic sayisi:',dict(counter))
        for inst,tau in lost:
            missing.append({'kurum_id':inst,'olcek':scale,'tau_utc':str(tau),
                            'eksik_neden':'47L gorev basarisiz; ayrintilar hata kaydinda'})
    cov_df=pd.DataFrame(cov)
    missing_df=pd.DataFrame(missing,columns=['kurum_id','olcek','tau_utc','eksik_neden'])
    require(len(missing_df)==10,f'Beklenen 10 eksik kurum-olcek-hafta, mevcut={len(missing_df)}')
    require(len(w)==8884 and len(d)==62188,'Konsol ile satir sayilari tutarsiz')
    require(sum(r['SARIMA_Naive_eslesik_tahmin'] for r in cov)==4442,
            'Toplam eslesik kurum-olcek-hafta sayisi tutarsiz')
    print('\nKritik not: 47L eski ekrani len(haftalik)//6 kullanir ve KISMI durumda kurum-hafta kapsamını yanlis raporlar.')
    print('Dogru sayim: benzersiz kurum-hafta maskesi = 1484; olcek bazinda 1482/1484, 1484/1484, 1476/1484.')
    print('Eksik kurum-OLCEK-hafta sayisi = 10; eksik haftalik satir = 20; eksik gunluk satir = 140.')
    # Validate each forecast target is within the pre-designated validation target days.
    when=pd.to_datetime(d['tau_utc'],errors='raise',utc=True)
    require((when>=pd.Timestamp('2025-07-01T00:00:00Z')).all() and
            (when+pd.Timedelta(days=7)<=pd.Timestamp('2025-10-09T00:00:00Z')).all(),
            'Validation disi tahmin baslangici; ayrintili denetim gerekli')
    require(w[['kurum_id','tau_utc','olcek','model']].duplicated().sum()==0,
            'Ayni haftalik tahmin kaydi birden cok var')
    # Per-scale macro numbers are observational, NOT directly comparable unless keys matched.
    if os.environ.get('CESNET47M_ONLY_PRINT','0')!='1':
        OUT.mkdir(parents=True,exist_ok=True)
        error_df.to_csv(OUT/'47_04M_Bes_Hata_ve_Gorev_Analizi.tsv',sep='\t',index=False,encoding='utf-8-sig')
        cov_df.to_csv(OUT/'47_04M_Olcek_Bazli_Tahmin_Kapsami.tsv',sep='\t',index=False,encoding='utf-8-sig')
        missing_df.to_csv(OUT/'47_04M_Eksik_On_Kurum_Olcek_Hafta.tsv',sep='\t',index=False,encoding='utf-8-sig')
        summary={'deney':'47.4M','kaynak_47L':str(RUN),'maske':str(maskfile),'gorev':810,
                 'basarili':805,'hatali':5,'beklenen_kurum_olcek_hafta':4452,
                 'gerceklesen_kurum_olcek_hafta':4442,'eksik':10,
                 'durum':'KISMI__HATALAR_DUZELTILMEDI','model_egitildi':False,
                 'validation_disinda_hedef_okunmadi':True,
                 'yazilma_utc':datetime.now(timezone.utc).isoformat()}
        (OUT/'47_04M_Teknik_Ozet.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        print('\nDIAGNOSTIK RAPORLAR:',OUT)
    print('\nBITTI: YALNIZ HATA TESEKKULU / ESLESME DENETIMI. HATALI 5 GOREV YENIDEN EGITILMEDI.')
    print('Gercek HATA satirlarini ve olcek bazli kapsam tablosunu paylasin; once kok neden, sonra sadece ilgili gorevleri ele alalim.')

def selftest():
    # Only light pure-Python assertions. Real Drive evaluation is in inspect_records().
    expected=1484*3
    done=1482+1484+1476
    assert expected==4452 and done==4442 and expected-done==10
    assert (1484*3*2*7)-(done*2*7)==140
    assert (1484*3*2)-(done*2)==20
    print('47.4M selftest: kapsam ve kayit hesabı gecti')

if __name__=='__main__':
    if '--self-test' in sys.argv:selftest()
    else:inspect_records()
