# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | 47.4Q | Kurum etkisi ve dengeli-hafta tanısı.

Sadece 47.4O ve 47.4P'nin tamamlanmış, eşleştirilmiş validation TSV'lerini okur.
MODEL EĞİTMEZ; ham CESNET arşivini veya bağımsız test hedeflerini OKUMAZ.

47.4P'deki 255-kurumluk MAE farkı ile bu betimsel kırılımlar tam eşleşmelidir.
Hafta bazlı pooled ortalamada her haftanın kurum bileşimi değişebilir; bu nedenle
hem mevcut haftanın tüm kurumlarını hem 8 hafta boyunca mevcut olan kurumların
DENGELI panelini sunar. Dengeli panel yoksa bunu açıkça yazar.

Kritik çiftler kullanıcı 47.4P sonuçları görülmeden önce 47.4P kodunda
belirlenen öncelikli eşleşmelerden alınmıştır. Bu keşifsel analysis, test değildir.

Çalıştırma: Google Colab'da Drive bağlandıktan sonra runpy.run_path(...).
Environment: CESNET47Q_IN_O, CESNET47Q_IN_P, CESNET47Q_OUT, CESNET47Q_SELF_TEST=1
"""
from __future__ import annotations
import os, json, hashlib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT=Path(os.getenv('CESNET47_REPORT_ROOT','/content/drive/MyDrive/Colab Notebooks/03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'))
O=Path(os.getenv('CESNET47Q_IN_O',str(ROOT/'47_04O_YEREL_3_MODEL_ESLESIK_KARSILASTIRMA')))
P=Path(os.getenv('CESNET47Q_IN_P',str(ROOT/'47_04P_YEREL_MODEL_ESLESIK_FARK_VE_BELIRSIZLIK')))
OUT=Path(os.getenv('CESNET47Q_OUT',str(ROOT/'47_04Q_KURUM_ETKISI_DENGELI_HAFTA_ANALIZI')))
MODELS=('Naive_7','Ridge','HGB','SARIMA')
SCALES=('10_minutes','1_hour','1_day')
PAIRS=(('GUN','1_day','Ridge','HGB'),
       ('HAFTA','1_hour','Naive_7','HGB'),
       ('GUN','1_hour','Naive_7','HGB'),
       ('HAFTA','1_day','Naive_7','Ridge'))


def check(v,msg):
    if not bool(v): raise RuntimeError(msg)


def load(path):
    check(path.is_file(),f'Eksik kaynak dosya: {path}')
    return pd.read_csv(path,sep='\t',encoding='utf-8-sig')


def save(df,filename):
    df.to_csv(OUT/filename,sep='\t',index=False,encoding='utf-8-sig',float_format='%.15g')


def audit(day,week):
    need={'kurum_id','tau_utc','olcek','gercek','payda',*MODELS}
    check(need.issubset(day.columns) and need.issubset(week.columns),'47.4O eşleşik TSV sütunları eksik')
    check('gun_ufku' in day.columns,'Gün ufku bulunamadı')
    check(len(day)==31164 and len(week)==4452,'47.4O beklenen tam kayıt sayısı yok')
    check(not day.duplicated(['kurum_id','tau_utc','olcek','gun_ufku']).any(), 'Günlük yinelenen anahtar')
    check(not week.duplicated(['kurum_id','tau_utc','olcek']).any(), 'Haftalık yinelenen anahtar')
    check(set(day.olcek)==set(SCALES) and set(week.olcek)==set(SCALES),'Ölçekler eşleşmiyor')
    for df,label,expected in ((day,'Gün',10388),(week,'Hafta',1484)):
        check((df.groupby('olcek').size()==expected).all(),f'{label}: ölçek bazlı kayıt sayısı farklı')
        for m in ['gercek',*MODELS]:
            v=df[m].to_numpy(dtype=float)
            check(np.isfinite(v).all() and (v>=0).all(),f'{label}/{m}: geçersiz hedef/tahmin')
    d=day.groupby(['kurum_id','olcek','tau_utc'],as_index=False)[['gercek',*MODELS]].sum()
    z=week.merge(d,on=['kurum_id','olcek','tau_utc'],how='outer',validate='one_to_one',indicator=True,suffixes=('','_day'))
    check(z['_merge'].eq('both').all(),'Gün–hafta anahtarları farklı')
    for m in ['gercek',*MODELS]:
        check(np.allclose(z[m],z[m+'_day'],rtol=1e-9,atol=1e-2),f'Gün toplamı/hafta uyumsuz {m}')
    mask_by_scale=[]
    for scale in SCALES:
        z=week.loc[week.olcek==scale]
        check(z.kurum_id.nunique()==255 and z.tau_utc.nunique()==8,f'{scale}: 255 kurum/8 hafta eksik')
        check(len(z)==1484,f'{scale}: 1484 kurum/hafta eksik')
        mask_by_scale.append(set(zip(z.kurum_id.astype(int),z.tau_utc.astype(str))))
    check(all(s==mask_by_scale[0] for s in mask_by_scale),'Çözünürlükler farklı maskede')
    check(set(day.gun_ufku.astype(int))==set(range(1,8)), '1–7 günlük ufuk eksik')


def institution_diff(z,ref,cmp,target):
    df=z[['kurum_id','tau_utc','gercek',ref,cmp]].copy()
    df['MAE_ref']=(df.gercek-df[ref]).abs()
    df['MAE_cmp']=(df.gercek-df[cmp]).abs()
    # Her kurumun tekrar eden gün/hafta kayıtları önce kendi içinde özetlenir.
    s=df.groupby('kurum_id',as_index=False).agg(n_ornek=('gercek','size'),
         n_hafta=('tau_utc','nunique'),MAE_ref=('MAE_ref','mean'),MAE_cmp=('MAE_cmp','mean'))
    s['MAE_farki_cmp_eksi_ref']=s.MAE_cmp-s.MAE_ref
    check(len(s)==255 and s.kurum_id.nunique()==255,'Kurum düzeyinde 255 eşleşme yok')
    return s


def concentration(s,target,scale,ref,cmp):
    d=s.MAE_farki_cmp_eksi_ref.to_numpy(float)
    positive=np.sort(d[d>1e-8])[::-1];negative=np.sort(-d[d< -1e-8])[::-1]
    macro=float(np.mean(d))
    # n=255 makro ortalama bir tek kuruma aşırı bağımlı mı?
    loo=(d.sum()-d)/254
    def ratio(a,k):return float(a[:k].sum()/a.sum()*100) if a.size and a.sum()>0 else np.nan
    r={'hedef':target,'olcek':scale,'referans':ref,'karsilastirilan':cmp,
       'n_kurum':255,'ort_MAE_farki_cmp_eksi_ref':macro,'medyan_fark':float(np.median(d)),
       'cmp_daha_iyi_kurum':int((d< -1e-8).sum()),'ref_daha_iyi_kurum':int((d>1e-8).sum()),
       'en_iyi_tek_kurum_cikarilirsa_ort_min':float(loo.min()),
       'en_kotu_tek_kurum_cikarilirsa_ort_max':float(loo.max()),
       'pozitif_kayip_toplamina_en_buyuk_1_kurum_yuzde':ratio(positive,1),
       'pozitif_kayip_toplamina_en_buyuk_5_kurum_yuzde':ratio(positive,5),
       'pozitif_kayip_toplamina_en_buyuk_10_kurum_yuzde':ratio(positive,10),
       'negatif_kazanc_toplamina_en_buyuk_10_kurum_yuzde':ratio(negative,10),
       'n_pozitif':len(positive),'n_negatif':len(negative)}
    # Bilgi maksatlı gerçek kurum ID'leriyle en büyük +/- farklar; outcome conditioning exploratory.
    tmp=s[['kurum_id','n_hafta','MAE_ref','MAE_cmp','MAE_farki_cmp_eksi_ref']].copy()
    tmp.insert(0,'hedef',target);tmp.insert(1,'olcek',scale)
    tmp.insert(2,'referans',ref);tmp.insert(3,'karsilastirilan',cmp)
    return r,tmp


def week_effects(z,ref,cmp,target,scale):
    zz=z[['kurum_id','tau_utc','gercek',ref,cmp]].copy()
    zz['ae_ref']=(zz.gercek-zz[ref]).abs()
    zz['ae_cmp']=(zz.gercek-zz[cmp]).abs()
    # Günlük hedefte 7 günün ortalama AE'si -> her kurum-hafta için tek çift.
    iw=zz.groupby(['kurum_id','tau_utc'],as_index=False).agg(ae_ref=('ae_ref','mean'),ae_cmp=('ae_cmp','mean'))
    iw['fark']=iw.ae_cmp-iw.ae_ref
    weeks=sorted(iw.tau_utc.unique())
    check(len(weeks)==8,'8 doğrulama haftası bulunamadı')
    n_insti=iw.groupby('kurum_id').tau_utc.nunique()
    balanced_ids=set(n_insti.loc[n_insti==8].index.astype(int).tolist())
    out=[]
    for tau, w in iw.groupby('tau_utc',sort=True):
        for panel,subset in [('haftanin_tum_kurumlari',w),
                             ('tum_8_haftada_bulunan_kurumlar',w[w.kurum_id.isin(balanced_ids)])]:
            if subset.empty:
                out.append(dict(hedef=target,olcek=scale,referans=ref,karsilastirilan=cmp,
                    tau_utc=tau,panel=panel,n_kurum=0,MAE_ref=np.nan,MAE_cmp=np.nan,
                    ort_fark=np.nan,medyan_fark=np.nan,cmp_kazanan_kurum=0,ref_kazanan_kurum=0))
                continue
            out.append(dict(hedef=target,olcek=scale,referans=ref,karsilastirilan=cmp,
                tau_utc=tau,panel=panel,n_kurum=len(subset),
                MAE_ref=float(subset.ae_ref.mean()),MAE_cmp=float(subset.ae_cmp.mean()),
                ort_fark=float(subset.fark.mean()),medyan_fark=float(subset.fark.median()),
                cmp_kazanan_kurum=int((subset.fark< -1e-8).sum()),
                ref_kazanan_kurum=int((subset.fark>1e-8).sum())))
    return pd.DataFrame(out),len(balanced_ids),iw


def horizon_effects(day,ref,cmp,scale):
    z=day.loc[day.olcek==scale]
    out=[]
    for horizon,g in z.groupby('gun_ufku',sort=True):
        t=institution_diff(g,ref,cmp,'GUN')
        out.append({'olcek':scale,'referans':ref,'karsilastirilan':cmp,'gun_ufku':int(horizon),
            'n_kurum':255,'MAE_ref':float(t.MAE_ref.mean()),'MAE_cmp':float(t.MAE_cmp.mean()),
            'ort_kurum_farki':float(t.MAE_farki_cmp_eksi_ref.mean()),
            'medyan_kurum_farki':float(t.MAE_farki_cmp_eksi_ref.median()),
            'cmp_kazanan_kurum':int((t.MAE_farki_cmp_eksi_ref< -1e-8).sum()),
            'ref_kazanan_kurum':int((t.MAE_farki_cmp_eksi_ref>1e-8).sum())})
    check(len(out)==7,'Ufuğa göre 7 sıra eksik')
    return out


def run(day,week,pair_ref=None):
    audit(day,week)
    summary=[];indiv=[];wk=[];hz=[];panelinfo=[]
    for target,scale,ref,cmp in PAIRS:
        z=(day if target=='GUN' else week)
        z=z.loc[z.olcek==scale]
        s=institution_diff(z,ref,cmp,target)
        info,inst=concentration(s,target,scale,ref,cmp)
        summary.append(info);indiv.append(inst)
        if pair_ref is not None:
            p=pair_ref.loc[(pair_ref.hedef==target)&(pair_ref.olcek==scale)&
                (pair_ref.referans==ref)&(pair_ref.karsilastirilan==cmp)]
            check(len(p)==1,f'47.4P beklenen kritik çift eksik: {target}/{scale}/{ref}/{cmp}')
            expected=float(p.iloc[0]['ort_kurum_MAE_farki_y_eksi_x'])
            check(np.isclose(info['ort_MAE_farki_cmp_eksi_ref'],expected,rtol=1e-8,atol=1e-3),
                  f'47.4P kurum farkıyla uyuşmuyor {target}/{scale}: {expected} != {info["ort_MAE_farki_cmp_eksi_ref"]}')
        weekly,nbalanced,iw=week_effects(z,ref,cmp,target,scale)
        wk.append(weekly)
        panelinfo.append({'hedef':target,'olcek':scale,'referans':ref,'karsilastirilan':cmp,
            'n_tum_kurum':255,'n_8_haftada_bulunan_kurum':nbalanced,'n_kurum_hafta':len(iw)})
        if target=='GUN':hz+=horizon_effects(day,ref,cmp,scale)
    return (pd.DataFrame(summary),pd.concat(indiv,ignore_index=True),
            pd.concat(wk,ignore_index=True),pd.DataFrame(hz),pd.DataFrame(panelinfo))


def selftest():
    # Gerçek konsol değerleri değil; dosya varsa önceki sahte 47.4O bütünleşik fixture ile test.
    fake=Path('/mnt/data/_47O_fake/47_04O_YEREL_3_MODEL_ESLESIK_KARSILASTIRMA')
    if fake.is_dir():
        day=load(fake/'47_04O_Eslesik_Gunluk_Tahminler.tsv')
        week=load(fake/'47_04O_Eslesik_Haftalik_Tahminler.tsv')
        # Eski sahte fixture 6 hafta içeriyor; 209 kurumlu son haftadan iki kurumu
        # yeni ayrı haftalara taşıyarak 8 hafta / aynı 1484 kayıt maskesini kur.
        dates=sorted(week.tau_utc.unique())
        check(len(dates)==6,'Sahte test fixture beklenmeyen hafta sayısı')
        old=dates[-1]
        candidates=sorted(week.loc[(week.tau_utc==old)&(week.olcek=='1_day'),'kurum_id'].unique())
        check(len(candidates)>=2,'Fixture son haftada iki kurum yok')
        for inst,newtau in zip(candidates[-2:],['2025-09-15 00:00:00+00:00','2025-09-22 00:00:00+00:00']):
            wmask=(week.kurum_id==inst)&(week.tau_utc==old)
            dmask=(day.kurum_id==inst)&(day.tau_utc==old)
            week.loc[wmask,'tau_utc']=newtau
            day.loc[dmask,'tau_utc']=newtau
        a,b,c,d,e=run(day,week)
        check(len(a)==4 and len(b)==1020 and len(c)==64 and len(d)==14 and len(e)==4,
              'Q sentetik tablo boyutu yanlış')
        check((e.n_8_haftada_bulunan_kurum==0).all(), 'Dengesiz panel sahte kontrolü yanlış')
        # İkinci sahte senaryo: İki yeni haftayı, diğer haftalarda da mevcut olan
        # kurum 0 ile eşleştir. En az 1 kurum artık sekiz haftalık dengeli paneldedir.
        for old_inst,newtau in zip(candidates[-2:],['2025-09-15 00:00:00+00:00','2025-09-22 00:00:00+00:00']):
            week.loc[(week.kurum_id==old_inst)&(week.tau_utc==newtau),'kurum_id']=0
            day.loc[(day.kurum_id==old_inst)&(day.tau_utc==newtau),'kurum_id']=0
        a2,b2,c2,d2,e2=run(day,week)
        check((e2.n_8_haftada_bulunan_kurum>=1).all(),
              'Dengeli panel sahte kontrolü yanlış')
        check(c2.loc[c2.panel=='tum_8_haftada_bulunan_kurumlar','ort_fark'].notna().all(),
              'Dengeli panelin haftalık farkları boş')
        print('47.4Q SELFTEST OK: 255 kurum/1.484 kurum-haftalık SAHTE veri; '
              '4 çift, 7 ufuk, 8 hafta; boş ve dolu dengeli panel senaryoları.')
    else:
        # Küçük aritmetik ve katkı denetimi.
        x=pd.DataFrame({'kurum_id':range(255),'n_hafta':[1]*255,
             'MAE_ref':[10.]*255,'MAE_cmp':[11.]*255,'MAE_farki_cmp_eksi_ref':[1.]*255})
        a,_=concentration(x,'GUN','1_day','Ridge','HGB')
        check(abs(a['ort_MAE_farki_cmp_eksi_ref']-1)<1e-10,'Fark işareti bozuk')
        print('47.4Q SELFTEST OK: küçük aritmetik testi. Gerçek veri değildir.')


def main():
    chk=O/'47_04O_Ozet.json'
    check(chk.is_file(),'47.4O tam eşleştirme özeti eksik')
    om=json.loads(chk.read_text(encoding='utf-8'))
    check(om.get('durum')=='TAM_ESLESIK_YEREL_4_MODEL' and om.get('tam_kurum_hafta')==1484,
          '47.4O tam ortak maske sonucu değil')
    p_meta=P/'47_04P_Ozet.json'
    check(p_meta.is_file(),'47.4P tamamlanmış keşifsel analiz özeti eksik')
    pm=json.loads(p_meta.read_text(encoding='utf-8'))
    check(pm.get('kurum_birimi')==255 and pm.get('no_training')==True and pm.get('no_test')==True,
          '47.4P beklenen kayıt değil')
    day=load(O/'47_04O_Eslesik_Gunluk_Tahminler.tsv')
    week=load(O/'47_04O_Eslesik_Haftalik_Tahminler.tsv')
    p=load(P/'47_04P_Ikili_Kurum_MAE_Farklari_ve_Belirsizlik.tsv')
    print('=== 47.4Q | KURUM ETKİSİ / DENGELİ HAFTA | YENİ EĞİTİM YOK ===')
    print('Kaynak O:',O)
    print('Kaynak P:',P)
    summary,inst,weekres,horizon,panelinfo=run(day,week,p)
    OUT.mkdir(parents=True,exist_ok=True)
    save(summary,'47_04Q_Dort_Kritik_Cift_Kurum_Katkisi.tsv')
    save(inst,'47_04Q_255_Kurum_Detayli_Eslesik_Farklari.tsv')
    save(weekres,'47_04Q_Tum_Ve_Dengeli_Hafta_Farklari.tsv')
    save(horizon,'47_04Q_1_7_Gun_Eslesik_Kurum_Farklari.tsv')
    save(panelinfo,'47_04Q_Dengeli_Panel_Kapsami.tsv')
    summary_meta={'deney':'47.4Q','status':'TAM_KESIFSEL_DUYARLILIK',
       'source_47O':str(O),'source_47P':str(P),'n_models':4,'n_comparisons':len(PAIRS),
       'evaluation':'validation_only','no_training':True,'no_test':True,
       'balanced_panel_definition':'Tüm 8 uygun takvim haftasında birim olarak yer alan kurumlar',
       'caveats':['Hafta bazlı panel karşılaştırması betimseldir; nedensel rejim kırılması göstermez.',
         'Kurumlar arası bağımsızlık varsayılmadı; test/p-değeri hesaplanmadı.',
         '47.4O/47.4P seçim sonrası doğrulama değerlendirmesidir; bağımsız test değildir.'],
       'sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in (
           O/'47_04O_Eslesik_Gunluk_Tahminler.tsv',O/'47_04O_Eslesik_Haftalik_Tahminler.tsv',
           P/'47_04P_Ikili_Kurum_MAE_Farklari_ve_Belirsizlik.tsv')},
       'generated_utc':datetime.now(timezone.utc).isoformat()}
    (OUT/'47_04Q_Ozet.json').write_text(json.dumps(summary_meta,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n=== 47.4Q KURUM KATKI / ETKİ ÖZETİ ===')
    display=['hedef','olcek','referans','karsilastirilan','ort_MAE_farki_cmp_eksi_ref',
             'medyan_fark','cmp_daha_iyi_kurum','pozitif_kayip_toplamina_en_buyuk_10_kurum_yuzde',
             'en_iyi_tek_kurum_cikarilirsa_ort_min','en_kotu_tek_kurum_cikarilirsa_ort_max']
    print(summary[display].to_string(index=False,float_format=lambda x:f'{x:,.2f}'))
    print('\n=== 47.4Q DENGELİ PANEL KAPSAMI ===')
    print(panelinfo.to_string(index=False))
    print('\n=== 47.4Q HAFTALARA GÖRE MAE FARKI (TÜM/DENGELİ) ===')
    print(weekres[['hedef','olcek','referans','karsilastirilan','tau_utc','panel','n_kurum','ort_fark']]
        .to_string(index=False,float_format=lambda x:f'{x:,.2f}'))
    print('\n=== 47.4Q 1–7 GÜN KURUM EŞLEŞİK FARKI ===')
    print(horizon[['olcek','referans','karsilastirilan','gun_ufku','ort_kurum_farki',
                   'cmp_kazanan_kurum']].to_string(index=False,float_format=lambda x:f'{x:,.2f}'))
    print('\nÇIKTI:',OUT)
    print('BİTTİ. Tamamı keşifsel validation, CPU yeterli, test yok, model eğitilmedi.')

if __name__=='__main__':
    if os.getenv('CESNET47Q_SELF_TEST')=='1':selftest()
    else:main()
