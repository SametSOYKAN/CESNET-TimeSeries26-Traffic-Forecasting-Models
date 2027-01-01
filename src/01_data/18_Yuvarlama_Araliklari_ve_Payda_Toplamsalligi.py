"""CESNET-TimeSeries26 / 18 - Yuvarlama araligi ve ortuk payda toplamsalligi.
Salt okunur kesif denetimi. Iki ondalikli ortalamalardan olasi tamsayi
payda araliklari turetilir, 3 aile kesistirilir ve saatlik paydalarin
10 dakikalik olasi payda toplamlariyla tutarliligi sinanir.
Gercek fiziksel paydanin tamsayi oldugu KABUL EDILMEZ; hipotez sinanir.
"""
from pathlib import Path
from datetime import datetime, timezone
import io, json, tarfile
import numpy as np
import pandas as pd

ROOT=Path('/content/drive/MyDrive/Colab Notebooks')
ARCH=ROOT/'CESNET-TimeSeries26'/'institutions.tar.gz'
OUT=ROOT/'01_Veri_Analizi'
OUT.mkdir(parents=True,exist_ok=True)
IDS=[0,21,99,140,285]
FAMS=['n_dest_ip','n_dest_asn','n_dest_ports']
ROUND_HALF=0.005
if not ARCH.is_file(): raise FileNotFoundError(ARCH)
print('='*78)
print('18 - YUVARLAMA ARALIKLARI / TAM SAYI PAYDA VE TOPLAMSALLIK TESTI')
print('Bu deney varsayim testidir. Ham veriler salt okunur.')
print('='*78)
wanted={f'institutions/times/times_{r}.csv' for r in ('1_hour','10_minutes')}
for inst in IDS:
    for r in ('1_hour','10_minutes'):
        wanted.add(f'institutions/agg_{r}/{inst}.csv')
contents={}
with tarfile.open(ARCH,'r|gz') as tar:
    for item in tar:
        if not item.isfile():continue
        name=item.name.replace('\\','/').lstrip('./')
        if name not in wanted: continue
        f=tar.extractfile(item)
        if f is None:continue
        with f: contents[name]=pd.read_csv(io.BytesIO(f.read()))
        print('Okundu:',name,'satir:',len(contents[name]))
        if len(contents)==len(wanted):break
missing=wanted-set(contents)
if missing:raise RuntimeError('Eksik dosya: '+str(sorted(missing)))

refs={}
for r in ('1_hour','10_minutes'):
    z=contents[f'institutions/times/times_{r}.csv'][['id_time','time']].copy()
    z['utc']=pd.to_datetime(z['time'],utc=True,errors='raise')
    if z.id_time.duplicated().any() or z.utc.duplicated().any():
        raise ValueError('Yinelenen zaman indeksi '+r)
    refs[r]=z[['id_time','utc']]

def get_bounds(df):
    """Yuvarlama: yazili a => gercek ortalama [a-.005,a+.005].
    N = toplam/gercek_ortalama tamsayisi hipotezi. Uygunsuz kayitlarda NaN.
    Her aile ve uc ailenin ortak kesisimini uretir.
    """
    out=df.copy()
    n=len(out)
    lows=[]; highs=[]
    for fam in FAMS:
        s=pd.to_numeric(out['sum_'+fam],errors='coerce').to_numpy(float)
        a=pd.to_numeric(out['average_'+fam],errors='coerce').to_numpy(float)
        good=np.isfinite(s)&np.isfinite(a)&(s>0)&(a>ROUND_HALF)
        lo=np.full(n,np.nan); hi=np.full(n,np.nan)
        # Floating point / iki ondalik siniri icin gevsek tolerans.
        lo[good]=np.ceil(s[good]/(a[good]+ROUND_HALF)-1e-9)
        hi[good]=np.floor(s[good]/(a[good]-ROUND_HALF)+1e-9)
        lo[good]=np.maximum(lo[good],1)
        out['alt_'+fam]=lo
        out['ust_'+fam]=hi
        lows.append(lo); highs.append(hi)
    lo_stack=np.column_stack(lows)
    hi_stack=np.column_stack(highs)
    all_good=np.isfinite(lo_stack).all(axis=1)&np.isfinite(hi_stack).all(axis=1)
    lo=np.full(n,np.nan);hi=np.full(n,np.nan)
    lo[all_good]=np.max(lo_stack[all_good],axis=1)
    hi[all_good]=np.min(hi_stack[all_good],axis=1)
    out['ortak_alt']=lo
    out['ortak_ust']=hi
    out['ortak_olasi_tamsayi']=all_good & (lo<=hi)
    out['ortak_tek_tamsayi']=out['ortak_olasi_tamsayi'] & (lo==hi)
    out['ortak_adet']=np.where(out['ortak_olasi_tamsayi'],hi-lo+1,np.nan)
    return out

profile=[]; aggregate=[]; exceptions=[]; samples=[]
for inst in IDS:
    h=contents[f'institutions/agg_1_hour/{inst}.csv'].merge(
        refs['1_hour'],on='id_time',validate='one_to_one')
    t=contents[f'institutions/agg_10_minutes/{inst}.csv'].merge(
        refs['10_minutes'],on='id_time',validate='one_to_one')
    h['saat']=h.utc.dt.floor('h')
    t['saat']=t.utc.dt.floor('h')
    if h.saat.duplicated().any() or t.utc.duplicated().any():
        raise ValueError('Tekrarli zaman kaydi: '+str(inst))
    h=get_bounds(h)
    t=get_bounds(t)
    for typ,d in [('1_saat',h),('10_dakika',t)]:
        valid=d['ortak_olasi_tamsayi']
        width=d.loc[valid,'ortak_adet']
        profile.append({
            'kurum_id':inst,'cozunurluk':typ,'kayit_sayisi':len(d),
            'uc_aile_kesisimi_test_edilebilir':int(d.ortak_alt.notna().sum()),
            'tamsayi_kesisimi_var':int(valid.sum()),
            'tamsayi_kesisimi_yok':int((d.ortak_alt.notna()&~valid).sum()),
            'tek_tamsayi_belirlenebilir':int(d.ortak_tek_tamsayi.sum()),
            'belirlenebilir_yuzde':round(100*float(d.ortak_tek_tamsayi.mean()),4),
            'olasi_tamsayi_sayisi_medyan':float(width.median()) if len(width) else None,
            'olasi_tamsayi_sayisi_p95':float(width.quantile(.95)) if len(width) else None,
        })
    # Bir saatte tum 10 dk gozlemlerin olasi paydalarinin toplami,
    # saatlik olasi payda ile en az bir ortak tamsayi bulunduruyor mu?
    g=t.groupby('saat',sort=False)
    sub=g.agg(alt_pencere=('id_time','size'),
              tum_on_dk_gecerli=('ortak_olasi_tamsayi','all'),
              on_dk_alt_toplam=('ortak_alt','sum'),
              on_dk_ust_toplam=('ortak_ust','sum')).reset_index()
    j=h[['saat','ortak_alt','ortak_ust','ortak_olasi_tamsayi','ortak_tek_tamsayi']].merge(
        sub,on='saat',how='left',validate='one_to_one')
    j['tum_on_dk_gecerli']=j['tum_on_dk_gecerli'].fillna(False).astype(bool)
    feasible=j['ortak_olasi_tamsayi']&j['tum_on_dk_gecerli']&(j.alt_pencere.between(1,6))
    j['aralik_ortusmesi']=feasible & (np.maximum(j.ortak_alt,j.on_dk_alt_toplam)<=
                                             np.minimum(j.ortak_ust,j.on_dk_ust_toplam))
    j['saatlik_alt_pencere']=j.alt_pencere
    j['saatlik_payda_alt']=j.ortak_alt
    j['saatlik_payda_ust']=j.ortak_ust
    for group,mask in [('tam_6',j.alt_pencere.eq(6)),('eksik_1_5',j.alt_pencere.between(1,5))]:
        v=j[mask&feasible]
        ok=int(v.aralik_ortusmesi.sum())
        aggregate.append({
            'kurum_id':inst,'saat_grubu':group,'saat_sayisi':int(mask.sum()),
            'karsilastirilabilir_saat':len(v),
            'aralik_ortusen_saat':ok,
            'aralik_ortusmeyen_saat':int(len(v)-ok),
            'ortusme_yuzde':round(100*ok/len(v),4) if len(v) else None,
            'saatlik_payda_tek_tamsayi_sayisi':int(v.ortak_tek_tamsayi.sum()),
        })
    fail=j[feasible&~j.aralik_ortusmesi].copy()
    if len(fail):
        fail['minimum_aralik_mesafesi']=np.maximum(
            fail.saatlik_payda_alt-fail.on_dk_ust_toplam,
            fail.on_dk_alt_toplam-fail.saatlik_payda_ust).clip(lower=0)
        for r in fail.sort_values('minimum_aralik_mesafesi',ascending=False).head(20).itertuples(index=False):
            exceptions.append({
                'kurum_id':inst,'saat_utc':r.saat.isoformat(),
                'n10':int(r.alt_pencere),
                'saatlik_payda_alt':float(r.saatlik_payda_alt),
                'saatlik_payda_ust':float(r.saatlik_payda_ust),
                'on_dk_payda_toplam_alt':float(r.on_dk_alt_toplam),
                'on_dk_payda_toplam_ust':float(r.on_dk_ust_toplam),
                'minimum_aralik_mesafesi':float(r.minimum_aralik_mesafesi),
            })
    # Yalnizca destekleyen ozelliklerle ilk saat ornekleri
    for r in j.head(4).itertuples(index=False):
        samples.append({
            'kurum_id':inst,'saat_utc':r.saat.isoformat(),
            'n10':int(r.alt_pencere) if pd.notna(r.alt_pencere) else None,
            'saatlik_alt':float(r.saatlik_payda_alt) if pd.notna(r.saatlik_payda_alt) else None,
            'saatlik_ust':float(r.saatlik_payda_ust) if pd.notna(r.saatlik_payda_ust) else None,
            'on_dk_toplam_alt':float(r.on_dk_alt_toplam) if pd.notna(r.on_dk_alt_toplam) else None,
            'on_dk_toplam_ust':float(r.on_dk_ust_toplam) if pd.notna(r.on_dk_ust_toplam) else None,
            'aralik_ortusmesi':bool(r.aralik_ortusmesi),
        })
    print('Tamamlandi kurum:',inst)

frames={
 '18_Payda_Tamsayi_Adaylari_Ozeti.tsv':pd.DataFrame(profile),
 '18_Saatlik_On_Dakika_Payda_Toplamsalligi.tsv':pd.DataFrame(aggregate),
 '18_Payda_Toplamsallik_Istisnalari.tsv':pd.DataFrame(exceptions,columns=[
   'kurum_id','saat_utc','n10','saatlik_payda_alt','saatlik_payda_ust',
   'on_dk_payda_toplam_alt','on_dk_payda_toplam_ust','minimum_aralik_mesafesi']),
 '18_Ornek_Saat_Payda_Araliklari.tsv':pd.DataFrame(samples),
}
for name,df in frames.items():
    target=OUT/name
    df.to_csv(target,sep='\t',index=False,encoding='utf-8-sig')
    print('Kaydedildi:',target,'satir:',len(df))
summary={
 'analiz':'18 Yuvarlama araliklari ile tamsayi payda ve toplamsallik hipotezi',
 'utc':datetime.now(timezone.utc).isoformat(),
 'kurumlar':IDS,'ortalama_yuvarlama_yari_genisligi':ROUND_HALF,
 'sinirlar':['Ortalamanin tam 2 ondaliga yuvarlandigi hipotezdir.',
 'Tam sayi payda fiziksel olarak dogrulanmamistir.',
 'Uyumsuzluk yuvarlama politikasindan veya degisken tanimindan gelebilir.',
 'Dis veriyle dogrulama, model egitimi ve veri degisikligi yapilmamistir.'],
 'ham_veri_degistirildi':False
}
(OUT/'18_Payda_Yuvarlama_Aralik_Raporu.json').write_text(
 json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n=== TAM SAYI ADAYLARI ===')
print(frames['18_Payda_Tamsayi_Adaylari_Ozeti.tsv'].to_string(index=False))
print('\n=== 10 DAKIKA -> SAATLIK PAYDA TOPLAMSALLIGI ===')
print(frames['18_Saatlik_On_Dakika_Payda_Toplamsalligi.tsv'].to_string(index=False))
print('\n=== EN BELIRGIN ISTISNALAR ===')
ex=frames['18_Payda_Toplamsallik_Istisnalari.tsv']
print(ex.sort_values('minimum_aralik_mesafesi',ascending=False).head(12).to_string(index=False) if len(ex) else 'Karsilastirilabilir araliklarda istisna yok.')
print('\n18 TAMAMLANDI. Ham veri degistirilmedi.')
