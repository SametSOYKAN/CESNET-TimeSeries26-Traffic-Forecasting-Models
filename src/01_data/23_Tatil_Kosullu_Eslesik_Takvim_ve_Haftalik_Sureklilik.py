# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 - 23: Tatil kosullu eslesik takvim ve haftalik sureklilik.

Girdiler: ham institutions.tar.gz (salt okunur), 21 ve 22 no.lu analiz ciktisi.
Cikti: sadece 01_Veri_Analizi klasorune betimsel TSV/JSON.
Tahmin modeli yoktur; tespit edilen degisimler nedensel veya concept drift kaniti degildir.
"""
from pathlib import Path
from datetime import datetime, timezone
import io
import json
import tarfile
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCH = ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz'
OUT = ROOT/'01_Veri_Analizi'
F21 = OUT/'21_Takvim_Dengeli_Aylik_Degisim_Denetimi.tsv'
F22 = OUT/'22_Tatil_Ay_Cifti_Duyarlilik.tsv'
FCAL = OUT/'22_Takvim_Saatlik_Isaretler.tsv'
for path in (ARCH,F21,F22,FCAL):
    if not path.is_file():raise FileNotFoundError('Gerekli dosya bulunamadi: '+str(path))
OUT.mkdir(parents=True,exist_ok=True)

print('='*80)
print('23 - TATIL KOSULLU ESLESIK TAKVIM VE HAFTALIK SUREKLILIK DENETIMI')
print('Saatlik trafik UTC ekseninde; takvim etiketleri Europe/Prague (22. asama).')
print('Eksikler sifir degildir; takvim proxy gercek kurum tatili anlamina gelmez.')
print('Tum analiz betimseldir; model ve kurum elemesi yapilmaz.')
print('='*80)

flags21=pd.read_csv(F21,sep='\t',encoding='utf-8-sig')
flags22=pd.read_csv(F22,sep='\t',encoding='utf-8-sig')
keys=['kurum_id','onceki_ay','sonraki_ay']
for df,label in [(flags21,'21'),(flags22,'22')]:
    if not set(keys).issubset(df.columns):raise ValueError(f'{label} dosyasinda anahtarlar eksik')
    if df.duplicated(keys).any():raise ValueError(f'{label} dosyasinda yinelenen kurum-ay ciftleri var')
flags=flags21[keys+['n_flows_ham_aylik_medyan_orani','n_flows_eslesik_medyan_oran_pozitif_payda']].merge(
    flags22[keys+['tum_oran','resmi_tatil_haric_oran','normal_calisma_saati_oran',
                 'normal_calisma_saati_onceki_saat','normal_calisma_saati_sonraki_saat']],
    on=keys,how='inner',validate='one_to_one')
if len(flags)!=218:raise RuntimeError(f'Beklenen 218 cift, bulunan: {len(flags)}')
watch={int(i):g for i,g in flags.groupby('kurum_id')}

cal=pd.read_csv(FCAL,sep='\t',encoding='utf-8-sig')
required=['id_time','utc','prague','month_utc','weekday_local','hour_local',
          'public_holiday','education_break_proxy','regular_work_hour']
if not set(required).issubset(cal.columns):raise ValueError('22 takvim dosyasinin sutunlari eksik')
if cal['id_time'].duplicated().any():raise ValueError('Takvimde yinelenen id_time')
for col in ['public_holiday','education_break_proxy','regular_work_hour']:
    cal[col]=cal[col].astype(str).str.lower().map({'true':True,'false':False})
    if cal[col].isna().any():raise ValueError('Takvim etiketleri yorumlanamadi: '+col)
cal['local_timestamp']=pd.to_datetime(cal['prague'],utc=True).dt.tz_convert('Europe/Prague')
cal['local_date']=cal['local_timestamp'].dt.strftime('%Y-%m-%d')
# 168 adet yerel hafta-gunu x saat grubu; DST gecislerinin iki ayni yerel saati olabilir.
cal['hourweek_local']=pd.to_numeric(cal['weekday_local']).astype('int16')*24+pd.to_numeric(cal['hour_local']).astype('int16')
cal['regular_weekday_no_summer']=((cal['hourweek_local']//24)<5)&(~cal['public_holiday'])&(~cal['education_break_proxy'])
cal['non_public_holiday']=~cal['public_holiday']
cal['regular_work_hour']=cal['regular_work_hour'].astype(bool)
cal['iso_week_local']=cal['local_timestamp'].dt.strftime('%G-W%V')
calidx=cal[['id_time','month_utc','local_date','hourweek_local','iso_week_local',
            'non_public_holiday','regular_weekday_no_summer','regular_work_hour',
            'public_holiday','education_break_proxy']]

CATEGORIES={
  'tum_saatler':None,
  'resmi_tatil_haric':'non_public_holiday',
  'egitim_proxy_haric_hafta_ici':'regular_weekday_no_summer',
  'olagan_calisma_saati':'regular_work_hour',
}
# Takvim eslemesi: medyan(sonraki/onceki) 168 grupta veya uygun alt gruplarda.
# Her iki ayda her hucreden en az 2 gozlem; >=%50 hucre kapsami on-yeterlilik.
MIN_HOURS_PER_STRATUM=2
MIN_COVERAGE_PERCENT=50.0
FOCUS={195,245,246,281,214,38,149,152,120,217,84,105,127,21}
PAIRS=[];WEEKS=[];DATE_ROWS=[]
seen=0;matched_cids=set();total_observed=0
with tarfile.open(ARCH,mode='r|gz') as tar:
    for m in tar:
        if not m.isfile():continue
        name=m.name.replace('\\','/')
        if not (name.startswith('institutions/agg_1_hour/') and name.endswith('.csv')):continue
        try:cid=int(Path(name).stem)
        except ValueError:continue
        seen+=1
        source=tar.extractfile(m)
        if source is None:raise RuntimeError('Arsiv okumasi basarisiz: '+name)
        if cid not in watch:
            with source:pass
            if seen%50==0:print('Tarandi kurum:',seen)
            if seen==285:break
            continue
        with source:
            df=pd.read_csv(io.BytesIO(source.read()),usecols=['id_time','n_flows','n_bytes'])
        if df['id_time'].duplicated().any():raise ValueError(f'Kurum {cid}: yinelenen id_time')
        for metric in ('n_flows','n_bytes'):
            df[metric]=pd.to_numeric(df[metric],errors='coerce')
            if not np.isfinite(df[metric]).all() or (df[metric]<0).any():
                raise ValueError(f'Kurum {cid}: {metric} gecersiz')
        merged=df.merge(calidx,on='id_time',how='left',validate='many_to_one')
        if merged['month_utc'].isna().any():raise ValueError(f'Kurum {cid}: eslesmeyen zaman kimligi')
        matched_cids.add(cid);total_observed+=len(merged)
        pair_df=watch[cid]
        relevant_months=set(pair_df['onceki_ay']).union(set(pair_df['sonraki_ay']))
        subset=merged[merged.month_utc.isin(relevant_months)].copy()
        if cid in FOCUS:
            for (month,iso),chunk in subset.groupby(['month_utc','iso_week_local'],sort=True):
                work=chunk[chunk.regular_work_hour]
                ordinary=chunk[chunk.regular_weekday_no_summer]
                WEEKS.append({'kurum_id':cid,'ay_utc':month,'iso_hafta_yerel':iso,
                              'gozlenen_saat':int(len(chunk)),
                              'normal_hafta_ici_saat':int(len(ordinary)),
                              'olagan_calisma_saati':int(len(work)),
                              'medyan_akis_tum':float(chunk.n_flows.median()),
                              'medyan_akis_normal':float(ordinary.n_flows.median()) if len(ordinary) else np.nan,
                              'medyan_akis_calisma':float(work.n_flows.median()) if len(work) else np.nan})
            for (month,d),chunk in subset.groupby(['month_utc','local_date'],sort=True):
                DATE_ROWS.append({'kurum_id':cid,'ay_utc':month,'yerel_tarih':d,
                                  'gozlenen_saat':len(chunk),
                                  'resmi_tatil':bool(chunk.public_holiday.any()),
                                  'egitim_tatili_proxy':bool(chunk.education_break_proxy.any()),
                                  'normal_calisma_saati':int(chunk.regular_work_hour.sum()),
                                  'medyan_akis':float(chunk.n_flows.median()),
                                  'medyan_bayt':float(chunk.n_bytes.median())})
        for pair in pair_df.itertuples(index=False):
            before=str(pair.onceki_ay);after=str(pair.sonraki_ay)
            a=subset[subset.month_utc==before];b=subset[subset.month_utc==after]
            baseline={'kurum_id':cid,'onceki_ay':before,'sonraki_ay':after,
                      'ham_aylik_medyan_orani':float(pair.n_flows_ham_aylik_medyan_orani),
                      'onceki_saat':len(a),'sonraki_saat':len(b),
                      'onceki_ay_resmi_tatil_saat':int(a.public_holiday.sum()),
                      'sonraki_ay_resmi_tatil_saat':int(b.public_holiday.sum()),
                      'onceki_ay_egitim_proxy_saat':int(a.education_break_proxy.sum()),
                      'sonraki_ay_egitim_proxy_saat':int(b.education_break_proxy.sum())}
            for label,col in CATEGORIES.items():
                aa=a if col is None else a[a[col]]
                bb=b if col is None else b[b[col]]
                counts_a=aa.groupby('hourweek_local').size()
                counts_b=bb.groupby('hourweek_local').size()
                shared=counts_a.index.intersection(counts_b.index)
                good=shared[(counts_a.reindex(shared)>=MIN_HOURS_PER_STRATUM)&
                            (counts_b.reindex(shared)>=MIN_HOURS_PER_STRATUM)]
                # Reference possible hours of week from the full time axis for these two months,
                # filtered by the same calendar condition (not based on observed traffic).
                ref=cal[cal.month_utc.isin([before,after])]
                if col is not None:ref=ref[ref[col]]
                potential=len(np.union1d(ref.loc[ref.month_utc==before,'hourweek_local'].unique(),
                                         ref.loc[ref.month_utc==after,'hourweek_local'].unique()))
                profile_a=aa.groupby('hourweek_local')['n_flows'].median().reindex(good)
                profile_b=bb.groupby('hourweek_local')['n_flows'].median().reindex(good)
                pa=profile_a.to_numpy(dtype=float);pb=profile_b.to_numpy(dtype=float)
                positive=pa>0
                ratio=pb[positive]/pa[positive]
                logdelta=np.log1p(pb)-np.log1p(pa)
                prefix=label+'_'
                baseline.update({prefix+'onceki_gozlenen_saat':len(aa),
                                 prefix+'sonraki_gozlenen_saat':len(bb),
                                 prefix+'aday_hafta_saat_grubu':potential,
                                 prefix+'eslesik_grup':len(good),
                                 prefix+'grup_kapsam_yuzde':100*len(good)/potential if potential else np.nan,
                                 prefix+'eslesik_medyan_oran':float(np.median(ratio)) if len(ratio) else np.nan,
                                 prefix+'eslesik_log1p_degisim':float(np.median(logdelta)) if len(logdelta) else np.nan,
                                 prefix+'artis_grup_yuzde':float(np.mean(pb>pa)*100) if len(pa) else np.nan,
                                 prefix+'on_yeterli':bool(potential>0 and len(good)/potential*100>=MIN_COVERAGE_PERCENT)})
            PAIRS.append(baseline)
        if seen%50==0:print('Tarandi kurum:',seen)
        if seen==285:break
if seen!=285:raise RuntimeError(f'Beklenen 285 kurum, taranan {seen}')
if matched_cids != set(watch):raise RuntimeError('Bazi kurumlar bulunamadi: '+str(set(watch)-matched_cids))
results=pd.DataFrame(PAIRS).sort_values(keys).reset_index(drop=True)
if len(results)!=218:raise RuntimeError(f'Beklenen 218, bulunan {len(results)}')
weekly=pd.DataFrame(WEEKS)
daily=pd.DataFrame(DATE_ROWS)

# Mark interpretation limitations: sample availability does not guarantee unbiased comparison.
results['mayis_2026_kesinti_uyarisi']=results[['onceki_ay','sonraki_ay']].eq('2026-05').any(axis=1)
results['tatil_proxy_nedensellik_kaniti']=False
results['uyari']=np.where(results['mayis_2026_kesinti_uyarisi'],
                          '2026-05 ortak veri kaybi: takvim dengelemesi yeterli degil',
                          'Eslesik medyan betimseldir; kurumsal tatil nedeni bilinmez')

output_files={
 '23_Tatil_Kosullu_Eslesik_Ay_Degisimleri.tsv':results,
 '23_Oncelikli_Kurum_Haftalik_Sureklilik.tsv':weekly,
 '23_Oncelikli_Kurum_Gunluk_Trafik.tsv':daily,
 '23_Karsilastirma_On_Yeterlilik_Ozeti.tsv':pd.DataFrame([{'kategori':category,
       'on_yeterli_cift':int(results[category+'_on_yeterli'].sum()),
       'en_az_bir_ortak_grubu_olan_cift':int((results[category+'_eslesik_grup']>0).sum()),
       'medyan_grup_kapsam_yuzde':float(results[category+'_grup_kapsam_yuzde'].median())}
      for category in CATEGORIES])
}
for fname,frame in output_files.items():
    frame.to_csv(OUT/fname,sep='\t',index=False,encoding='utf-8-sig')
    print(f'Kaydedildi: {OUT/fname} | satir={len(frame)}')
report={'analiz':23,'olusturma_utc':datetime.now(timezone.utc).isoformat(),
        'taranan_kurum':seen,'incelenen_isaretli_kurum':len(matched_cids),
        'isaretli_ay_cifti':len(results),'oncelikli_kurum_sayisi':len(set(weekly.kurum_id)) if len(weekly) else 0,
        'betimsel_notlar':['21/22 ciktilarindan 218 isaretli kurum-ay cifti secilir; genel oranlar tum aylara genellenmez',
        '168 yerel hafta-gun-saat grubuna ya da secili takvim alt gruplarina gore karsilastirma',
        'Her iki ayda hucre basina en az 2 gozlem, aday hucrelerin en az yuzde 50si: on yeterlilik',
        'Yerel Europe/Prague gun ve saatleri kullanilir; DST yinelenen yerel saatlerde iki UTC saat ayni hucrede yer alabilir',
        'Temmuz-Agustos/Noel proxy kurumun gercek akademik takvimi veya kapanma bilgisi degildir',
        'Mayis 2026 ortak kesinti nedeniyle secilim yanliligi surer',
        'Model egitilmez, kurum secimi yapilmaz, veri degistirilmez'],
        'kaynak':'22_Takvim_Saatlik_Isaretler.tsv - onceki dogrulanmis resmi tatil etiketleri'}
(OUT/'23_Takvim_Dengeli_Tatil_Duyarlilik_Raporu.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')

print('\n=== GENEL OZET ===')
print('285 kurum tarandi | Isaretli kurum:',len(matched_cids),'| Ay cifti:',len(results))
print(output_files['23_Karsilastirma_On_Yeterlilik_Ozeti.tsv'].to_string(index=False))
print('\n=== ONCELIKLI DEGISIMLER: KOSULLU ESLESIK ORANLAR ===')
view=results[results.kurum_id.isin([195,245,246,281,214,38])].copy()
view=view.sort_values('ham_aylik_medyan_orani',ascending=False).head(15)
cols=['kurum_id','onceki_ay','sonraki_ay','ham_aylik_medyan_orani',
      'tum_saatler_eslesik_medyan_oran','resmi_tatil_haric_eslesik_medyan_oran',
      'olagan_calisma_saati_eslesik_medyan_oran','olagan_calisma_saati_eslesik_grup',
      'olagan_calisma_saati_on_yeterli','mayis_2026_kesinti_uyarisi']
print(view[cols].to_string(index=False))
print('\n=== ONCELIKLI KURUMLARDA HAFTALIK ORNEK (ILK 15) ===')
print(weekly.head(15).to_string(index=False))
print('\n23 TAMAMLANDI. Ham veri degistirilmedi; model kurulmadı.')
