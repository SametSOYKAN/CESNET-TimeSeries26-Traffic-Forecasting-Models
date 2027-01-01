# -*- coding: utf-8 -*-
"""22 - CESNET-TimeSeries26: Czech holidays and traffic sensitivity (descriptive).
Read-only raw archive; no data imputation, filtering or modeling.
"""
from pathlib import Path
from datetime import date, timedelta, datetime, timezone
import io, tarfile, json, zipfile
import numpy as np
import pandas as pd

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
ARCH=ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz'
OUT=ROOT/'01_Veri_Analizi'
SOURCE20=OUT/'20_Ardisik_Ay_Degisim_Karsilastirmasi.tsv'
SOURCE21=OUT/'21_Takvim_Dengeli_Aylik_Degisim_Denetimi.tsv'
OUT.mkdir(parents=True, exist_ok=True)
if not ARCH.is_file(): raise FileNotFoundError(ARCH)
if not SOURCE21.is_file(): raise FileNotFoundError('21. asama dosyasi bulunamadi: '+str(SOURCE21))

# Easter algorithm: Python stdlib only, Western/Gregorian calendar.
def easter(year):
    a=year%19;b=year//100;c=year%100;d=b//4;e=b%4;f=(b+8)//25;g=(b-f+1)//3
    h=(19*a+b-d-g+15)%30;i=c//4;k=c%4;l=(32+2*e+2*i-h-k)%7
    m=(a+11*h+22*l)//451;month=(h+l-7*m+114)//31;day=((h+l-7*m+114)%31)+1
    return date(year,month,day)

FIXED={(1,1):'Yeni yil', (5,1):'Emek gunu',(5,8):'Zafer gunu',
       (7,5):'Cyril ve Methodius', (7,6):'Jan Hus', (9,28):'Cek devlet gunu',
       (10,28):'Bagimsiz Cekoslovak devlet gunu',(11,17):'Ozgurluk ve demokrasi gunu',
       (12,24):'Noel arifesi',(12,25):'Noel 1',(12,26):'Noel 2'}
HOL={}
for yr in (2023,2024,2025,2026):
    for (mm,dd), name in FIXED.items(): HOL[date(yr,mm,dd)]=name
    e=easter(yr);HOL[e-timedelta(days=2)]='Kutsal Cuma';HOL[e+timedelta(days=1)]='Paskalya Pazartesi'

# General school-holiday indicators are PROXIES, not institution holiday schedules.
# Verified national school Christmas periods; summer months as conservative proxy only.
CHRISTMAS=[(date(2023,12,23),date(2024,1,2)),(date(2024,12,23),date(2025,1,3)),
           (date(2025,12,22),date(2026,1,2))] # Last interval: sensitivity assumption, not verified institution schedule.
SOURCES={
 'CESNET':'https://zenodo.org/records/23278901',
 'Czech National Bank public holidays':'https://www.cnb.cz/en/public/media-service/schedules-and-other-info/bank-holidays-in-the-czech-republic/',
 'Education Ministry 2023-24':'https://edu.gov.cz/metodicke_materialy/soubor-pedagogicko-organizacnich-informaci-pro-skolni-rok-2023-2024/',
 'Education Ministry 2024-25':'https://edu.gov.cz/metodicke_materialy/soubor-pedagogicko-organizacnich-informaci-pro-skolni-rok-2024-2025/',
}

print('='*78)
print('22 - CEKYA RESMI TATILLERI VE EGITIM TAKVIMI DUYARLILIK ANALIZI')
print('Saatler veri setinde UTC; takvim siniflamasi Europe/Prague yerel tarihine gore.')
print('Okul tatili kurum kimligi veya gercek kapanma bilgisi degildir.')
print('Arsiv salt okunur; eksikler sifir yapilmaz; hipotez/nedensellik iddia edilmez.')
print('='*78)

flagged=pd.read_csv(SOURCE21,sep='\t',encoding='utf-8-sig')
required={'kurum_id','onceki_ay','sonraki_ay'}
if not required.issubset(flagged.columns): raise ValueError('21 dosyasi beklenen sutunlari tasimiyor: '+str(set(flagged.columns)))
flagged=flagged.drop_duplicates(['kurum_id','onceki_ay','sonraki_ay']).copy()
watch={(int(r.kurum_id),str(r.onceki_ay),str(r.sonraki_ay)) for r in flagged.itertuples(index=False)}
watch_by_id={}
for cid,a,b in watch: watch_by_id.setdefault(cid,[]).append((a,b))

# First read only shared time index, then stream hourly institutions.
TIME=None
with tarfile.open(ARCH,mode='r|gz') as tar:
    for member in tar:
        if member.isfile() and member.name.replace('\\','/').endswith('/times/times_1_hour.csv'):
            f=tar.extractfile(member)
            with f: TIME=pd.read_csv(io.BytesIO(f.read()))
            break
if TIME is None: raise RuntimeError('Saatlik zaman ekseni bulunamadi')
print('Saatlik zaman ekseni sutunlari:',list(TIME.columns))
print('Ilk zaman satiri:',TIME.head(1).to_dict('records'))

# Timestamp detection: prefer conventional column names; validate UTC and range.
time_candidates=['time','timestamp','datetime','date','time_utc','start_time','time_start','utc_time']
time_col=next((x for x in time_candidates if x in TIME.columns),None)
if time_col is None:
    cands=[x for x in TIME.columns if x!='id_time']
    if len(cands)!=1: raise ValueError('Zaman sutunu belirsiz: '+str(list(TIME.columns)))
    time_col=cands[0]
series=TIME[time_col]
if pd.api.types.is_numeric_dtype(series):
    # Avoid treating epochs as 1970 ns; dataset timestamps expected 2023--26.
    val=float(series.iloc[0]);unit='ms' if val>1e11 else 's'
    timestamps=pd.to_datetime(series,unit=unit,utc=True,errors='raise')
else:
    timestamps=pd.to_datetime(series,utc=True,errors='raise')
if timestamps.min().year<2023 or timestamps.max().year>2027: raise ValueError('Beklenmeyen zaman araligi; analiz durduruldu')

cal=pd.DataFrame({'id_time':pd.to_numeric(TIME['id_time'],errors='raise').astype('int64'), 'utc':timestamps})
cal['prague']=cal['utc'].dt.tz_convert('Europe/Prague')
cal['local_date']=cal['prague'].dt.date
cal['month_utc']=cal['utc'].dt.strftime('%Y-%m')
cal['weekday_local']=cal['prague'].dt.dayofweek
cal['hour_local']=cal['prague'].dt.hour
cal['public_holiday']=cal['local_date'].isin(HOL)
cal['public_holiday_name']=cal['local_date'].map(HOL).fillna('')
cal['summer_school_proxy']=cal['prague'].dt.month.isin([7,8])
cal['christmas_school_proxy']=cal['local_date'].map(lambda d:any(a<=d<=b for a,b in CHRISTMAS))
cal['education_break_proxy']=cal['summer_school_proxy']|cal['christmas_school_proxy']
cal['regular_weekday']=((cal['weekday_local']<5)&(~cal['public_holiday'])&(~cal['education_break_proxy']))
cal['regular_work_hour']=cal['regular_weekday']&cal['hour_local'].between(8,17)
cal['calendar_class']=np.select([cal['public_holiday'],cal['education_break_proxy'],cal['weekday_local']>=5],
                                 ['resmi_tatil','egitim_tatili_proxy','hafta_sonu'],default='normal_gun')

cal[['id_time','utc','prague','month_utc','weekday_local','hour_local','public_holiday','public_holiday_name',
     'summer_school_proxy','christmas_school_proxy','education_break_proxy','regular_work_hour','calendar_class']].to_csv(
         OUT/'22_Takvim_Saatlik_Isaretler.tsv',sep='\t',index=False,encoding='utf-8-sig')

# Statistics only for flagged pairs; also profile observed holiday versus regular categories by all institutions.
calendar_small=cal[['id_time','month_utc','weekday_local','hour_local','public_holiday','education_break_proxy',
                     'regular_weekday','regular_work_hour','calendar_class']]

PAIR_ROWS=[];CAT_ROWS=[];count=0;total_rows=0
with tarfile.open(ARCH,mode='r|gz') as tar:
    for member in tar:
        if not member.isfile(): continue
        name=member.name.replace('\\','/')
        if not (name.startswith('institutions/agg_1_hour/') and name.endswith('.csv')): continue
        try: cid=int(Path(name).stem)
        except ValueError:continue
        f=tar.extractfile(member)
        if f is None:continue
        with f: df=pd.read_csv(io.BytesIO(f.read()),usecols=['id_time','n_flows'])
        df['n_flows']=pd.to_numeric(df['n_flows'],errors='coerce')
        if df['n_flows'].isna().any(): raise ValueError(f'Kurum {cid} n_flows sayisal degil')
        merged=df.merge(calendar_small,on='id_time',how='left',validate='many_to_one')
        if merged['month_utc'].isna().any(): raise ValueError(f'Kurum {cid} eslesmeyen zaman indeksi')
        count+=1;total_rows+=len(df)
        for cat in ['resmi_tatil','egitim_tatili_proxy','hafta_sonu','normal_gun']:
            subset=merged.loc[merged['calendar_class']==cat,'n_flows']
            CAT_ROWS.append({'kurum_id':cid,'takvim_sinifi':cat,'gozlenen_saat':len(subset),
                             'medyan_akis':float(subset.median()) if len(subset) else np.nan})
        if cid in watch_by_id:
            for previous,following in watch_by_id[cid]:
                a=merged.loc[merged.month_utc==previous]
                b=merged.loc[merged.month_utc==following]
                row={'kurum_id':cid,'onceki_ay':previous,'sonraki_ay':following,'onceki_gozlenen':len(a),'sonraki_gozlenen':len(b)}
                for label, maskcol in [('tum','id_time'),('resmi_tatil_haric','public_holiday'),
                                        ('normal_hafta_ici','regular_weekday'),('normal_calisma_saati','regular_work_hour')]:
                    if label=='tum': x=a['n_flows'];y=b['n_flows']
                    elif label=='resmi_tatil_haric': x=a.loc[~a[maskcol],'n_flows'];y=b.loc[~b[maskcol],'n_flows']
                    else: x=a.loc[a[maskcol],'n_flows'];y=b.loc[b[maskcol],'n_flows']
                    meda=float(x.median()) if len(x) else np.nan
                    medb=float(y.median()) if len(y) else np.nan
                    row.update({f'{label}_onceki_saat':len(x),f'{label}_sonraki_saat':len(y),
                                f'{label}_onceki_medyan':meda,f'{label}_sonraki_medyan':medb,
                                f'{label}_oran':medb/meda if (np.isfinite(meda) and meda>0 and np.isfinite(medb)) else np.nan})
                for prefix,chunk in [('onceki',a),('sonraki',b)]:
                    row[prefix+'_resmi_tatil_saat']=int(chunk['public_holiday'].sum())
                    row[prefix+'_egitim_proxy_saat']=int(chunk['education_break_proxy'].sum())
                row['normal_calisma_karsilastirmaya_yeterli']=row['normal_calisma_saati_onceki_saat']>=24 and row['normal_calisma_saati_sonraki_saat']>=24
                PAIR_ROWS.append(row)
        if count%50==0:print('Incelenen kurum:',count)
        if count>=285: break
if count!=285:raise RuntimeError(f'Beklenen 285 kurum, okunan {count}')

pairs=pd.DataFrame(PAIR_ROWS).sort_values(['kurum_id','onceki_ay','sonraki_ay'])
if len(pairs)!=len(watch):raise RuntimeError(f'Beklenen {len(watch)} isaretli cift; bulunan {len(pairs)}')
source_columns=['kurum_id','onceki_ay','sonraki_ay']
if 'n_flows_eslesik_medyan_oran_pozitif_payda' in flagged.columns:
    pairs=pairs.merge(flagged[source_columns+['n_flows_eslesik_medyan_oran_pozitif_payda']],on=source_columns,how='left')
pairs.to_csv(OUT/'22_Tatil_Ay_Cifti_Duyarlilik.tsv',sep='\t',index=False,encoding='utf-8-sig')
categories=pd.DataFrame(CAT_ROWS)
categories.to_csv(OUT/'22_Kurum_Takvim_Sinifi_Trafik_Profili.tsv',sep='\t',index=False,encoding='utf-8-sig')
calendar_dates=pd.DataFrame([{'tarih':d.isoformat(),'tur':'resmi_tatil','aciklama':name} for d,name in sorted(HOL.items())])
calendar_dates.to_csv(OUT/'22_Cekya_Resmi_Tatil_Listesi.tsv',sep='\t',index=False,encoding='utf-8-sig')
report={'analiz':'22 Cekya resmi tatil ve okul tatili proxy duyarlilik',
        'utc':datetime.now(timezone.utc).isoformat(),'kurum_sayisi':count,'gozlenen_kurum_saat':total_rows,
        'isaretli_ay_cifti':len(pairs),'normal_calisma_karsilastirmaya_yeterli':int(pairs.normal_calisma_karsilastirmaya_yeterli.sum()),
        'calisma_saatleri':'08:00-17:59 Europe/Prague; varsayim, kurum mesai bilgisi degil',
        'okul_tatili':'Temmuz-Agustos ve secilmis Noel araliklari sadece duyarlilik proxy; kurumsal veya universite takvimi degil',
        'takvim':'Cekya resmî tatilleri; yerel Europe/Prague tarihine gore',
        'uyarilar':['Egitim kurumu kimlikleri anonim, kurum tipleri bilinmiyor',
                    'Mayis 2026 ortak eksik saat yanliligi tatil kontroluyle duzeltilmez',
                    'Tatil etiketleri ve degisimler nedensellik veya concept drift ispatlamaz',
                    'Gelecekte tahmin modeli kurulursa tatil etiketleri hedef tarihte onceden bilinen dis degisken olarak ele alinabilir'],
        'kaynaklar':SOURCES}
(OUT/'22_Tatil_Takvimi_Analiz_Raporu.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n=== GENEL OZET ===')
print('Kurum:',count,'| Gozlenen kurum-saat:',total_rows,'| Isaretli ay cifti:',len(pairs))
print('Normal calisma saati karsilastirmasina uygun:',report['normal_calisma_karsilastirmaya_yeterli'])
print('\n=== EN BUYUK ARTISLARDA TATIL DUYARLILIGI ===')
show=pairs.copy().sort_values('tum_oran',ascending=False)
show=show[['kurum_id','onceki_ay','sonraki_ay','tum_oran','resmi_tatil_haric_oran','normal_hafta_ici_oran',
           'normal_calisma_saati_oran','normal_calisma_saati_onceki_saat','normal_calisma_saati_sonraki_saat']]
print(show.head(14).to_string(index=False))
print('\n=== OZEL KURUMLAR ===')
print(show[show.kurum_id.isin([195,245,246,281,214])].to_string(index=False))
print('\nKaydedilen raporlar:')
for name in ['22_Takvim_Saatlik_Isaretler.tsv','22_Tatil_Ay_Cifti_Duyarlilik.tsv','22_Kurum_Takvim_Sinifi_Trafik_Profili.tsv',
             '22_Cekya_Resmi_Tatil_Listesi.tsv','22_Tatil_Takvimi_Analiz_Raporu.json']:
    print(OUT/name)
print('TAMAMLANDI. Ham veriler degistirilmedi. Model egitilmedi.')
