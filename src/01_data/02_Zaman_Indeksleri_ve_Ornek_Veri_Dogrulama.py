# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | Aşama 2: salt okunur zaman indeksleri ve örnek kayıt doğrulaması.
Kaynak: Google Drive / Colab Notebooks / CESNET-TimeSeries26
Çıktı: 01_Veri_Analizi (CSV/TSV/JSON)
"""
from pathlib import Path
import csv, io, json, tarfile, hashlib
from collections import Counter
from datetime import datetime

BASE = Path('/content/drive/MyDrive/Colab Notebooks')
RAW = BASE / 'CESNET-TimeSeries26'
OUT = BASE / '01_Veri_Analizi'
if not RAW.is_dir():
    raise FileNotFoundError(f'Ham veri klasörü bulunamadı: {RAW}')
OUT.mkdir(parents=True, exist_ok=True)


def read_member_rows(tf, member_name, limit=None):
    member = tf.getmember(member_name)
    f = tf.extractfile(member)
    if f is None:
        raise ValueError(f'Arşiv üyesi okunamadı: {member_name}')
    with f:
        stream = io.StringIO(f.read().decode('utf-8-sig'), newline='')
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        rows = []
        for row in reader:
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return fields, rows


def write_tsv(name, fields, records):
    p = OUT / name
    with p.open('w', encoding='utf-8-sig', newline='') as f:
        w=csv.DictWriter(f, fieldnames=fields, delimiter='\t', extrasaction='ignore')
        w.writeheader(); w.writerows(records)
    print('Kaydedildi:', p)

print('='*75)
print('02 - ZAMAN INDEKSLERI, KESINTILER VE ORNEK VERI DOGRULAMA')
print('Ham veriye dokunulmaz; arşivler çıkarılmaz.')
print('='*75)

reference_files = [
    'outages.csv','europe_time_changes.csv',
    'school_terms_and_exams_periods.csv','weekends_and_holidays.csv',
    'ids_relationship.csv'
]
references=[]
for filename in reference_files:
    path=RAW/filename
    if not path.exists():
        print('UYARI - bulunamadı:', filename); continue
    with path.open('r',encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream)
        count=0; examples=[]; fields=reader.fieldnames or []
        unique_ids=set() if filename=='ids_relationship.csv' else None
        for row in reader:
            count+=1
            if len(examples)<3: examples.append(row)
            if unique_ids is not None: unique_ids.add(row.get('id_ip',''))
    summary={'dosya':filename,'satir_sayisi':count,'sutunlar':fields,
             'ornekler':examples}
    if unique_ids is not None: summary['benzersiz_id_ip']=len(unique_ids)
    references.append(summary)
    print(f'REFERANS: {filename} | satır={count} | sütunlar={fields}')

archives=['institutions.tar.gz','institution_subnets.tar.gz','ip_addresses_sample.tar.gz']
time_reports=[]; examples_report=[]
for archive in archives:
    path=RAW/archive
    if not path.exists():
        print('UYARI - arşiv bulunamadı:',archive); continue
    print('\nARŞİV:', archive)
    prefix=archive.removesuffix('.tar.gz')
    # Akış kipinde sırayla oku: tüm büyük arşivi indekslemekten kaçın.
    # Yalnızca seçilen küçük CSV üyelerini belleğe al: tarfile._Stream seekable() sunmaz.
    needed_times={f'{prefix}/times/times_{x}.csv':x for x in ['10_minutes','1_hour','1_day']}
    ids_name=f'{prefix}/identifiers.csv'
    found_times=set(); found_ids=False; found_sample=False
    with tarfile.open(path, mode='r|gz') as tf:
        for member in tf:
            name=member.name
            if name in needed_times and member.isfile():
                level=needed_times[name]
                stream=tf.extractfile(member)
                with stream:
                    wrapped = io.StringIO(stream.read().decode('utf-8-sig'), newline='')
                    reader=csv.DictReader(wrapped)
                    fields=reader.fieldnames or []
                    count=0; first={}; last={}; seen=set(); duplicates=0
                    for row in reader:
                        count+=1
                        if count==1: first=row.copy()
                        last=row.copy()
                        if 'id_time' in fields:
                            key=row.get('id_time')
                            if key in seen: duplicates+=1
                            seen.add(key)
                report={'arsiv':archive,'cozunurluk':level,'zaman_satiri':count,
                        'alanlar':','.join(fields),'ilk_kayit':json.dumps(first,ensure_ascii=False),
                        'son_kayit':json.dumps(last,ensure_ascii=False),
                        'tekrarlanan_id_time':duplicates if 'id_time' in fields else None}
                time_reports.append(report)
                print(f'  {level}: {count:,} satır; ilk={first}; son={last}')
                found_times.add(name)
            elif name==ids_name and member.isfile():
                stream=tf.extractfile(member)
                with stream:
                    wrapped = io.StringIO(stream.read().decode('utf-8-sig'), newline='')
                    reader=csv.DictReader(wrapped)
                    id_fields=reader.fieldnames or []
                    n_ids=sum(1 for _ in reader)
                print(f'  identifiers.csv: {n_ids} satır, sütunlar={id_fields}')
                found_ids=True
            elif not found_sample and name.startswith(f'{prefix}/agg_1_hour/') and name.endswith('.csv') and member.isfile():
                stream=tf.extractfile(member)
                with stream:
                    wrapped = io.StringIO(stream.read().decode('utf-8-sig'), newline='')
                    reader=csv.DictReader(wrapped)
                    fields=reader.fieldnames or []
                    rows=[]
                    for i,row in enumerate(reader):
                        if i>=5: break
                        rows.append(row)
                print(f'  ORNEK: {name} | sütun sayısı: {len(fields)}')
                print('  Başlıklar:',fields)
                for i,row in enumerate(rows,1):
                    print(f'  Örnek satır {i}:',row)
                    examples_report.append({'arsiv':archive,'uye':name,'ornek_satir':i,**row})
                found_sample=True
            if len(found_times)==3 and found_ids and found_sample:
                break
        for missing in sorted(set(needed_times)-found_times):
            print('  UYARI - zaman dosyası bulunamadı:',missing)

write_tsv('02_Zaman_Indeksi_Ozeti.tsv',
          ['arsiv','cozunurluk','zaman_satiri','alanlar','ilk_kayit','son_kayit','tekrarlanan_id_time'],time_reports)
if examples_report:
    all_fields=list(dict.fromkeys(k for r in examples_report for k in r.keys()))
    write_tsv('02_Saatlik_Ornek_Kayitlar.tsv',all_fields,examples_report)

payload={'referans_dosyalari':references,'zaman_indeksleri':time_reports,
         'ornek_kayitlar':examples_report,
         'uyari':'Bu aşamada tüm trafik serileri taranmadı. Kayıt sayıları örnek dosyalara dayalı değildir.'}
jsonpath=OUT/'02_Veri_Dogrulama_Raporu.json'
jsonpath.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
print('Kaydedildi:',jsonpath)
print('\nTAMAMLANDI. Ham dosyalar değiştirilmedi.')
