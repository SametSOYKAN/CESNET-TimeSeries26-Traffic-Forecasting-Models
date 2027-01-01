"""CESNET-TimeSeries26 11: kurum saatlik verilerinin semantik ve uc deger denetimi.
Ham arşiv salt okunur; değerler değiştirilmez. Colab Python 3.10+.

Resmi CESNET-TS-Zoo tanimlari:
- sum_n_dest_* 10dk benzersiz hedef sayilarinin toplami (saatlik benzersiz sayi DEGIL).
- average/std_n_dest_* 10dk alt pencerelerin istatistikleri (std: ddof=1).
- tcp_udp_ratio_* TCP payi, dir_ratio_* disari yonlu pay (0..1).
- avg_duration saniye, avg_ttl TTL ortalamasi.

Uyari: istatistiksel uc deger != hatali gozlem veya siber saldiri.
"""
from pathlib import Path
import io, re, tarfile, json
from datetime import datetime, timezone
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
OUT = ROOT / '01_Veri_Analizi'
OUT.mkdir(parents=True, exist_ok=True)

VOL = ['n_flows', 'n_packets', 'n_bytes']
RATIOS = ['tcp_udp_ratio_packets','tcp_udp_ratio_bytes','dir_ratio_packets','dir_ratio_bytes']
METRICS = ['n_dest_ip','n_dest_asn','n_dest_ports']
ALL_COLS = ['id_time'] + VOL + [p+'_'+m for m in METRICS for p in ('sum','average','std')] + RATIOS + ['avg_duration','avg_ttl']

profiles=[]
checks=[]
observed=set()
errors=[]
print('='*78)
print('11 - CESNET-TIMESERIES26 / DEGISKEN SEMANTIGI VE UC DEGER DENETIMI')
print('Salt okunur; esikler sadece inceleme isareti, veri temizleme karari degildir.')
print('='*78)
if not ARCHIVE.exists():
    raise FileNotFoundError(f'Arsiv bulunamadi: {ARCHIVE}')

# r|gz: akistan tek gecis. pandas'a dogrudan ExFileObject vermeyin (seekable hatasi).
with tarfile.open(ARCHIVE, 'r|gz') as tf:
    for member in tf:
        match = re.fullmatch(r'institutions/agg_1_hour/(\d+)\.csv', member.name)
        if not match or not member.isfile():
            continue
        institution=int(match.group(1))
        if institution in observed:
            errors.append(f'Tekrar eden kurum dosyasi: {institution}')
            continue
        observed.add(institution)
        fh=tf.extractfile(member)
        if fh is None:
            errors.append(f'Dosya acilamadi: {institution}')
            continue
        with fh:
            df=pd.read_csv(io.BytesIO(fh.read()))
        missing_cols=[c for c in ALL_COLS if c not in df.columns]
        if missing_cols:
            errors.append(f'Kurum {institution}: eksik sutun {missing_cols}')
            continue
        for col in ALL_COLS:
            df[col]=pd.to_numeric(df[col],errors='coerce')
        n=len(df)
        row={'kurum_id':institution, 'kayit_sayisi':n}
        for c in VOL+['avg_duration','avg_ttl']+RATIOS:
            s=df[c].replace([np.inf,-np.inf],np.nan)
            row[f'{c}_medyan']=float(s.median()) if n else None
            row[f'{c}_p99']=float(s.quantile(0.99)) if n else None
            row[f'{c}_p999']=float(s.quantile(0.999)) if n else None
            row[f'{c}_maks']=float(s.max()) if n else None
            row[f'{c}_sifir']=int(s.eq(0).sum())
            row[f'{c}_gecersiz']=int(s.isna().sum())
        for c in RATIOS:
            row[f'{c}_aralik_disi']=int(((df[c]<0)|(df[c]>1)).sum())
        row['ttl_255_ustu']=int((df['avg_ttl']>255).sum())
        row['sure_negatif']=int((df['avg_duration']<0).sum())
        row['paket_akistan_az']=int((df['n_packets']<df['n_flows']).sum())
        # Indeks sadece sıra ve tekrar açısından kontrol: global boşluk ayrı analiz edildi.
        row['yinelenen_id_time']=int(df['id_time'].duplicated().sum())
        # 10dk alt pencerelerin sayısı her saatte sabit olmayabilir. Bu yüzden eşitlik testi değil,
        # sadece sum/average oranının genel olarak 1..6 aralığında olup olmadığını raporluyoruz.
        for m in METRICS:
            total=df[f'sum_{m}']; avg=df[f'average_{m}']; std=df[f'std_{m}']
            nonzero=avg>0
            candidate=(total[nonzero]/avg[nonzero]).replace([np.inf,-np.inf],np.nan)
            row[f'{m}_pozitif_ort_sayisi']=int(nonzero.sum())
            row[f'{m}_toplam_ort_oran_1_6_disi']=int(((candidate<0.95)|(candidate>6.05)).sum())
            row[f'{m}_ortalama_sifir_toplam_pozitif']=int(((avg==0)&(total>0)).sum())
            row[f'{m}_std_negatif']=int((std<0).sum())
            row[f'{m}_toplam_negatif']=int((total<0).sum())
        # Tanisal: yüksek büyüklükleri bulur, hata veya saldırı ilan etmez.
        for metric in VOL:
            med=row[f'{metric}_medyan']; peak=row[f'{metric}_maks']
            if med is not None and med>0 and peak is not None:
                row[f'{metric}_maks_medyan_kati']=float(peak/med)
            else:
                row[f'{metric}_maks_medyan_kati']=None
        profiles.append(row)
        if len(observed)%50==0:
            print(f'Incelenen kurum: {len(observed)}')
        # 285 kurum toplamda; listedeki bazilari bos ID nedeniyle 0..286 arasında bulunur.
        if len(observed)==285:
            print('285 kurum okundu; baska cozumunurlukler taranmiyor.')
            break

result=pd.DataFrame(profiles).sort_values('kurum_id')
if result.empty:
    raise RuntimeError('Kurum saatlik dosyasi okunamadi.')
summary_rows=[]
fields=['ttl_255_ustu','sure_negatif','paket_akistan_az','yinelenen_id_time']
fields += [f'{c}_aralik_disi' for c in RATIOS]
for m in METRICS:
    fields += [f'{m}_toplam_ort_oran_1_6_disi',f'{m}_ortalama_sifir_toplam_pozitif',f'{m}_std_negatif',f'{m}_toplam_negatif']
for field in fields:
    summary_rows.append({'kontrol':field,'etkilenen_kurum':int(result[field].gt(0).sum()),'isaretlenen_kayit':int(result[field].sum()), 'not':'Tanisal kontrol; tek basina veri hatasi kaniti degildir'})
checkdf=pd.DataFrame(summary_rows)

# Uc deger taramasinda secim gelecekteki test verisinden yapilmamalidir.
# Bu tablo tum veri uzerinde YALNIZCA betimleyicidir.
peaks=[]
for metric in VOL:
    cols=['kurum_id','kayit_sayisi',f'{metric}_medyan',f'{metric}_p99',f'{metric}_p999',f'{metric}_maks',f'{metric}_maks_medyan_kati']
    temp=result[cols].copy()
    temp.columns=['kurum_id','kayit_sayisi','medyan','p99','p999','maksimum','maks_medyan_kati']
    temp.insert(0,'degisken',metric)
    peaks.append(temp.sort_values('maks_medyan_kati',ascending=False).head(15))
peaksdf=pd.concat(peaks,ignore_index=True)

files={
    '11_Kurum_Semantik_Denetim_Profili.tsv':result,
    '11_Semantik_Tutarlilik_Kontrolleri.tsv':checkdf,
    '11_Hacim_Uc_Deger_Profilleri.tsv':peaksdf
}
for name,frame in files.items():
    dest=OUT/name
    frame.to_csv(dest,sep='\t',index=False,encoding='utf-8-sig')
    print('Kaydedildi:',dest,'| satir:',len(frame))

report={
    'analiz':'11 Degisken semantigi ve uc deger denetimi',
    'olusturma_utc':datetime.now(timezone.utc).isoformat(),
    'kurum_sayisi':len(result),
    'saatlik_kayit':int(result['kayit_sayisi'].sum()),
    'toplam_sifir_duration':int(result['avg_duration_sifir'].sum()),
    'ortalama_ttl_araligi_kurum_maksimum':float(result['avg_ttl_maks'].max()),
    'kontroller':{x['kontrol']:x['isaretlenen_kayit'] for x in summary_rows},
    'hatalar':errors,
    'uyari':'Veri silinmedi veya degistirilmedi. Toplam/ortalama oranlari yaklasik 10-dakikalik alt pencere kontroludur; olasi isaretler otomatik hata sayilmaz. Tum veri uzerindeki profil model secimi icin kullanilmaz.',
    'kaynaklar':['https://cesnet.github.io/cesnet-tszoo/cesnet_timeseries26/','https://arxiv.org/abs/2610.14799']
}
jsonpath=OUT/'11_Semantik_Denetim_Ozet.json'
jsonpath.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('\n=== SAYISAL KONTROLLER ===')
print(checkdf[['kontrol','etkilenen_kurum','isaretlenen_kayit']].to_string(index=False))
print('\n=== EN YUKSEK MAKS/MEDYAN ORANLARI (HACIM, ILK 12) ===')
print(peaksdf[['degisken','kurum_id','medyan','maksimum','maks_medyan_kati']].head(12).to_string(index=False))
print('\n=== OZET ===')
print('Kurum:',report['kurum_sayisi'],'| Saatlik kayit:',report['saatlik_kayit'])
print('avg_duration sifir:',report['toplam_sifir_duration'])
print('Hata sayisi:',len(errors))
print('Kaydedildi:',jsonpath)
print('TAMAMLANDI: Ham veriler degistirilmedi; model secimi yapilmadi.')
