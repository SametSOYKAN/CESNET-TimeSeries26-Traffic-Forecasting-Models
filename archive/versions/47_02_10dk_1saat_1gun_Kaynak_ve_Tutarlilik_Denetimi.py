# -*- coding: utf-8 -*-
"""Deney 47.2: CESNET-TimeSeries26 10 dakika, 1 saat ve 1 gun kaynak kontrolu.

YALNIZCA DENETIM: model egitimi, kurum elemesi, imputasyon veya hiperparametre secimi YOK.
Orijinal institutions.tar.gz salt okunur. Test donemine ait n_flows istatistigi URETILMEZ.
Calisma ortami: Google Colab CPU, pandas/numpy; Drive yolu eski CESNET calismasiyla ayni.

Yontem: 1) Arsiv uye listesi ve uc ayri id_time->UTC eslestirmesi,
2) Her kurum olceginde train/valid kalite ve kapsama,
3) Onceden sabitlenmis ilk bes ortak kurumda tam alt-pencere uzerinde 10dk->1saat/1gun toplamlari.
Bu denetim model calistirmaya ONAY vermez; sonuclari arastirmaci incelemelidir.
"""
from __future__ import annotations

import io
import json
import re
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
REPORT_ROOT = ROOT / '03_Deneyler' / '47_Yeni_Zaman_Olcegi_Calismasi'
TRAIN_START = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END = pd.Timestamp('2025-10-09T00:00:00Z')
RESOLUTIONS = ('10_minutes', '1_hour', '1_day')
AGG_DIR = {'10_minutes':'agg_10_minutes', '1_hour':'agg_1_hour', '1_day':'agg_1_day'}
DELTA = {'10_minutes':pd.Timedelta(minutes=10), '1_hour':pd.Timedelta(hours=1),
         '1_day':pd.Timedelta(days=1)}
SAMPLE_SIZE = 5


def check(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def norm(name):
    return name.replace('\\', '/').lstrip('./')


def load_axis(fp, resolution):
    with fp:
        frame = pd.read_csv(io.BytesIO(fp.read()), usecols=['id_time','time'])
    id_numeric = pd.to_numeric(frame['id_time'],errors='coerce')
    check(id_numeric.notna().all() and (id_numeric >= 0).all() and
          np.equal(id_numeric.to_numpy(float) % 1, 0).all(),
          f'{resolution}: gecersiz id_time')
    ids = id_numeric.to_numpy(dtype=np.int64)
    utc = pd.to_datetime(frame['time'],utc=True,errors='coerce')
    check(utc.notna().all(),f'{resolution}: UTC zaman cevrimi basarisiz')
    check(len(set(ids.tolist())) == len(ids),f'{resolution}: yinelenen id_time')
    check(utc.is_unique and utc.is_monotonic_increasing,
          f'{resolution}: yinelenen/sirasiz zaman')
    mins = utc.dt.minute.to_numpy()
    if resolution == '10_minutes':
        check(np.all(mins % 10 == 0) and np.all(utc.dt.second == 0),
              '10 dakika zaman damgasi hizali degil')
    if resolution == '1_hour':
        check(np.all(mins == 0) and np.all(utc.dt.second == 0),'1 saat zamana hizali degil')
    if resolution == '1_day':
        check(np.all(utc.dt.hour == 0) and np.all(mins == 0),
              '1 gun zamana hizali degil')
    return pd.Series(utc.array,index=pd.Index(ids,name='id_time'),name='utc')


def parse_series(fp, time_lookup, resolution, institution):
    with fp:
        frame = pd.read_csv(io.BytesIO(fp.read()), usecols=['id_time','n_flows'])
    rid = pd.to_numeric(frame['id_time'], errors='coerce')
    rid_ok = rid.notna() & np.isfinite(rid.to_numpy(dtype=float)) & (rid >= 0) & (rid % 1 == 0)
    ids = rid.loc[rid_ok].astype('int64')
    utc = ids.map(time_lookup)
    check(utc.notna().all(),f'{resolution}/{institution}: times tablosunda kimlik bulunamadi')
    # Ham TEST hedeflerine erismeden train+valid disindaki satirlari disla.
    keep_time = (utc >= TRAIN_START) & (utc < VALID_END)
    ids_pre = ids.loc[keep_time]
    utc_pre = utc.loc[keep_time]
    raw_pre = frame.loc[ids_pre.index,'n_flows']
    x = pd.to_numeric(raw_pre,errors='coerce')
    numeric = x.to_numpy(dtype=float)
    good = np.isfinite(numeric) & (numeric >= 0) & np.isclose(numeric,np.round(numeric),atol=1e-6,rtol=0)
    repeats = ids_pre.duplicated(keep=False).to_numpy()
    clean = good & (~repeats)
    dates = pd.DatetimeIndex(utc_pre[clean].array)
    values = numeric[clean]
    out = pd.DataFrame({'utc':dates,'n_flows':values})
    qc = {'kurum_id':institution,'olcek':resolution,
          'gecersiz_zaman_kimligi_satiri_tum_dosyada':int((~rid_ok).sum()),
          'train_valid_tekrarli_id_satiri':int(repeats.sum()),
          'train_valid_gecersiz_n_flows':int((~good).sum()),
          'train_valid_gercek_sifir':int(np.count_nonzero(values == 0)),
          'train_gecerli_kayit':int(np.count_nonzero(dates < TRAIN_END)),
          'valid_gecerli_kayit':int(np.count_nonzero(dates >= TRAIN_END))}
    return out, qc


def time_slot_counts(axis, res):
    times = pd.DatetimeIndex(axis.array)
    result={}
    for name,start,end in (('train',TRAIN_START,TRAIN_END),('valid',TRAIN_END,VALID_END)):
        valid = (times >= start) & (times < end)
        actual=int(valid.sum())
        nominal=int((end-start)/DELTA[res])
        result[name+'_zaman_ekseni_kayit']=actual
        result[name+'_beklenen_takvim_araligi']=nominal
        result[name+'_global_zaman_boslugu']=nominal-actual
    return result


def compare_precisely(source, target, unit):
    # Kaynak alt pencereler eksiksizse toplam sayacini dogrudan karsilastir.
    need = 6 if unit=='1_hour' else 144
    key = source['utc'].dt.floor('h' if unit=='1_hour' else 'D')
    grouped = source.groupby(key,sort=True)['n_flows'].agg(['sum','size'])
    complete=grouped[grouped['size']==need]['sum'].rename('n_flows_alt_toplam')
    other=target.set_index('utc')['n_flows'].rename('n_flows_yerel')
    joined = pd.concat([complete,other],axis=1,join='inner').dropna()
    if joined.empty:
        return dict(olcek=unit,eslesebilir_tam_pencere=0,tam_eslesen=0,
                    esit_olmayan=0,mutlak_fark_maksimum=None)
    diff=(joined.n_flows_alt_toplam - joined.n_flows_yerel).abs()
    return dict(olcek=unit,eslesebilir_tam_pencere=int(len(diff)),
                tam_eslesen=int((diff<=1e-6).sum()),
                esit_olmayan=int((diff>1e-6).sum()),
                mutlak_fark_maksimum=float(diff.max()))


def write_table(data, name, folder):
    dest=folder/name
    pd.DataFrame(data).to_csv(dest,sep='\t',index=False,encoding='utf-8-sig')
    print('Kaydedildi:',dest.name,'| satir:',len(data))


def main():
    check(ARCHIVE.is_file(),f'Arsiv bulunamadi: {ARCHIVE}')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=REPORT_ROOT/('47_02_Kaynak_Denetimi_'+stamp)
    out.mkdir(parents=True,exist_ok=False)
    print('='*76)
    print('DENEY 47.2 | YEREL 10 DAKIKA, 1 SAAT, 1 GUN ARSIV VE KAPSAM DENETIMI')
    print('SALT OKUNUR | MODEL EGITIMI YOK | TEST HEDEFI KULLANILMAZ')
    print('Kaynak:',ARCHIVE)
    print('Cikti:',out)
    print('='*76)

    files={r:set() for r in RESOLUTIONS}
    axes={}
    pat=re.compile(r'^institutions/(agg_10_minutes|agg_1_hour|agg_1_day)/(\d+)\.csv$')
    # Birinci gecis: dosya adlari ve id_time-UTC zaman tablolari.
    with tarfile.open(ARCHIVE,'r|gz') as archive:
        for member in archive:
            if not member.isfile():
                continue
            name=norm(member.name)
            m=pat.fullmatch(name)
            if m:
                r=m.group(1).removeprefix('agg_')
                files[r].add(int(m.group(2)))
            for r in RESOLUTIONS:
                if name == f'institutions/times/times_{r}.csv':
                    axes[r]=load_axis(archive.extractfile(member),r)
                    print('Zaman ekseni okundu:',r, len(axes[r]),'kayit')
    all_ids=sorted(set().union(*files.values()))
    common=sorted(set.intersection(*(files[r] for r in RESOLUTIONS)))
    print('Olceklere gore bulunan kurum dosyalari:',{r:len(files[r]) for r in RESOLUTIONS})
    check(len(axes)==3, f'Eksik times tablosu: {sorted(set(RESOLUTIONS)-set(axes))}')
    check(len(common)>0,'Uc yerel olcekte ortak kurum dosyasi bulunamadi')
    sample=common[:SAMPLE_SIZE] # Sonuca bakilarak secim YOK, onceden sabitlenen kural.
    print('Ilk bes ortak kimlik (kayitli ornek kontrolu):',sample)

    axis_rows=[]
    for r in RESOLUTIONS:
        t=axes[r]
        counts=time_slot_counts(t,r)
        delta=t.diff().dropna()
        axis_rows.append({'olcek':r,'zaman_sayisi_toplam':len(t),
                          'ilk_utc':pd.Timestamp(t.iloc[0]).isoformat(),
                          'son_utc':pd.Timestamp(t.iloc[-1]).isoformat(),
                          'baslangictan_ayrilmis_slot':int((pd.DatetimeIndex(t.array)<TRAIN_START).sum()),
                          'normal_adim_disi_aralik':int((delta != DELTA[r]).sum()),
                          **counts})
    inventory=[{'kurum_id':i,**{'var_'+r:int(i in files[r]) for r in RESOLUTIONS},
                'uc_olcekte_ortak':int(i in common)} for i in all_ids]
    write_table(axis_rows,'47_02_Zaman_Ekseni_Kapsami.tsv',out)
    write_table(inventory,'47_02_Kurum_Olcek_Dosya_Envanteri.tsv',out)

    # Ikinci gecis: butun kurumlarda sadece train+valid kalite sayimi.
    # Sabit 5 ornegin 10dakika ve 1saat/1gun profilleri ayrica tutulur.
    metrics=[]
    sample_data={}
    with tarfile.open(ARCHIVE,'r|gz') as archive:
        for member in archive:
            if not member.isfile():
                continue
            m=pat.fullmatch(norm(member.name))
            if not m:
                continue
            resolution=m.group(1).removeprefix('agg_')
            institution=int(m.group(2))
            d,qc=parse_series(archive.extractfile(member),axes[resolution],resolution,institution)
            metrics.append(qc)
            if institution in sample:
                sample_data[(institution,resolution)]=d
            if len(metrics)%250==0:
                print('Denetlenen kurum-olcek dosyasi:',len(metrics))
    write_table(metrics,'47_02_Kurum_Bazli_Kapsam_ve_Kalite.tsv',out)
    compared=[]
    for institution in sample:
        if any((institution,r) not in sample_data for r in RESOLUTIONS):
            compared.append({'kurum_id':institution,'durum':'eksik ornek dosyasi'})
            continue
        ten=sample_data[(institution,'10_minutes')]
        for r in ('1_hour','1_day'):
            stats=compare_precisely(ten,sample_data[(institution,r)],r)
            compared.append({'kurum_id':institution,**stats})
    write_table(compared,'47_02_Ornek_Kurumlarda_Toplulastirma_Eslemesi.tsv',out)

    info={
        'asama':'47.2 yalniz veri kaynagi ve olcek tutarlilik denetimi',
        'olusturma_utc':datetime.now(timezone.utc).isoformat(),
        'kaynak_arsiv':str(ARCHIVE),
        'kaynak_dosya_boyutu_bayt':ARCHIVE.stat().st_size,
        'olcek_kurum_sayilari':{r:len(files[r]) for r in RESOLUTIONS},
        'ortak_kurum_sayisi':len(common),'ornek_kurumlar':sample,
        'zaman_bolunmesi':{'train_start':str(TRAIN_START),'train_end_haric':str(TRAIN_END),
                          'valid_end_haric':str(VALID_END)},
        'kisitlar':[
           'Test hedefleri analiz edilmedi; test donemi daha onceki calismada gorulmustu.',
           'Kurum uygunlugu veya model tahmin periyodu karari verilmedi.',
           'Eksik zamanlar sifirla doldurulmadi.',
           '10 dakika zaman tablosunun kesintisiz oldugu varsayilmadi.',
           '5 kurumluk toplulastirma karsilastirmasi tum 285 kurum icin kanit sayilmaz.',
           'Eksik 10dk pencereleri varsa toplama eslesmesi hesaplanmadi.'
        ],'sonraki_adim':'Deney 47.2 raporu arastirmaci tarafindan onaylandiktan sonra protokol sabitleme'
    }
    (out/'47_02_Protokol_ve_Ortam.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\n=== UC YEREL ZAMAN OLCEGI ===')
    print(pd.DataFrame(axis_rows)[['olcek','zaman_sayisi_toplam','train_zaman_ekseni_kayit',
                                   'train_global_zaman_boslugu','valid_zaman_ekseni_kayit',
                                   'valid_global_zaman_boslugu']].to_string(index=False))
    print('\n=== KURUM KAPSAMI ===')
    print({r:len(files[r]) for r in RESOLUTIONS},'| uc olcekte ortak:',len(common))
    print('\n=== YEREL OLCEKTE KURUM BASINA GECERLI TRAIN/VALID MEDYANLARI ===')
    frame=pd.DataFrame(metrics)
    print(frame.groupby('olcek')[['train_gecerli_kayit','valid_gecerli_kayit']].median().to_string())
    print('\n=== 5 ORNEK KURUMDA 10DK TOPLAMLARININ YEREL VERIYLE KARSILASTIRMASI ===')
    print(pd.DataFrame(compared).to_string(index=False))
    print('\n47.2 DENETIMI TAMAMLANDI. MODEL EGITIMI YAPILMADI. ONAY GEREKIYOR.')

if __name__=='__main__':
    main()
