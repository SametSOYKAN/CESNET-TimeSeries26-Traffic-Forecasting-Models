# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | Aşama 1: Değişiklik yapmadan dosya envanteri.
Google Colab üzerinde çalıştırılmak için hazırlanmıştır.
Ham veriye yazmaz; raporları 01_Veri_Analizi klasörüne kaydeder.
"""
from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import tarfile
import gzip
import hashlib

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    print('UYARI: google.colab paketi bulunamadı; yerel ortamda çalışılıyor.')

BASE_DIR = Path('/content/drive/MyDrive/Colab Notebooks')
RAW_DIR = BASE_DIR / 'CESNET-TimeSeries26'
ANALYSIS_DIR = BASE_DIR / '01_Veri_Analizi'

if not RAW_DIR.is_dir():
    raise FileNotFoundError(f'Ham veri klasörü bulunamadı: {RAW_DIR}')
if not ANALYSIS_DIR.is_dir():
    raise FileNotFoundError(f'Analiz klasörü bulunamadı: {ANALYSIS_DIR}\nÖnce Drive üzerinde bu klasörü oluşturun.')

print('='*75)
print('01 - CESNET-TIMESERIES26 HAM VERI ENVANTERI (SALT OKUNUR)')
print('Kaynak:', RAW_DIR)
print('Çıktı:', ANALYSIS_DIR)
print('='*75)

files = sorted((p for p in RAW_DIR.rglob('*') if p.is_file()), key=lambda p: str(p).lower())
records = []
for f in files:
    try:
        stat = f.stat()
        rel = str(f.relative_to(RAW_DIR))
        ext = '.tar.gz' if f.name.lower().endswith('.tar.gz') else f.suffix.lower()
        records.append({'goreli_yol':rel, 'dosya_turu':ext or '(uzantisiz)', 'boyut_bayt':stat.st_size,
                        'boyut_MiB':round(stat.st_size / 1024**2, 2)})
    except OSError as exc:
        print('OKUNAMADI:', f, exc)

print(f'\nToplam dosya sayısı: {len(records):,}')
print(f'Toplam boyut: {sum(r["boyut_bayt"] for r in records)/1024**3:,.3f} GiB')
print('\nİLK 60 DOSYA:')
for r in records[:60]:
    print(f'{r["boyut_MiB"]:>11,.2f} MiB | {r["goreli_yol"]}')
if len(records)>60:
    print(f'... ve {len(records)-60} dosya daha (tam liste TSV raporunda).')

inventory_path = ANALYSIS_DIR / '01_Ham_Veri_Envanteri.tsv'
with inventory_path.open('w', encoding='utf-8-sig', newline='') as out:
    writer = csv.DictWriter(out, fieldnames=['goreli_yol','dosya_turu','boyut_bayt','boyut_MiB'], delimiter='\t')
    writer.writeheader()
    writer.writerows(records)

print('\n=== SIKIŞTIRILMIŞ ARŞİVLERİN İLK 12 ÜYESİ ===')
archives = [p for p in files if p.name.lower().endswith(('.tar.gz','.tgz'))]
archive_report = []
for f in archives:
    rel = str(f.relative_to(RAW_DIR))
    print(f'\nARŞİV: {rel}')
    members = []
    try:
        # Sadece ilk üyeleri inceler; yüzlerce GB'lık arşivi çıkartmaz.
        with tarfile.open(f, 'r|gz') as tf:
            for i, member in enumerate(tf):
                if i >= 12:
                    break
                kind = 'dosya' if member.isfile() else 'klasor/diger'
                members.append({'ad':member.name, 'boyut_bayt':member.size, 'tip':kind})
                print(f'  {kind:<12} {member.size:>12,} bayt | {member.name}')
        archive_report.append({'arsiv':rel,'ilk_uyeler':members,'durum':'okunabildi (tam üyelik sayılmadı)'})
    except (OSError, tarfile.TarError, EOFError) as exc:
        print('  OKUMA HATASI:', str(exc))
        archive_report.append({'arsiv':rel,'ilk_uyeler':members,'durum':f'HATA: {exc}'})

# Dışarıda duran CSV ve HDF5 dosyalarını (varsa) örnekle.
print('\n=== KÜÇÜK CSV DOSYALARININ ÖRNEK SATIRLARI ===')
csv_reports = []
for f in (p for p in files if p.suffix.lower()=='.csv' and p.stat().st_size < 20*1024**2):
    rel=str(f.relative_to(RAW_DIR))
    try:
        with f.open('r', encoding='utf-8-sig', errors='replace', newline='') as fh:
            reader=csv.reader(fh)
            first=[row for _,row in zip(range(4),reader)]
        print(f'\nCSV: {rel}')
        for row in first: print(' ',row[:25])
        csv_reports.append({'dosya':rel,'ilk_satirlar':first})
    except Exception as exc:
        print(f'{rel}: OKUMA HATASI: {exc}')

print('\n=== HDF5 DOSYALARI: ŞEMA (VERİ OKUMADAN) ===')
h5_reports=[]
h5_files=[p for p in files if p.suffix.lower() in ('.h5','.hdf5')]
if h5_files:
    try:
        import h5py
        for f in h5_files[:15]:
            rel=str(f.relative_to(RAW_DIR))
            dslist=[]
            try:
                with h5py.File(f,'r') as h5:
                    def visit(name,obj):
                        if isinstance(obj,h5py.Dataset):
                            dslist.append({'yol':name,'shape':list(obj.shape),'dtype':str(obj.dtype)})
                    h5.visititems(visit)
                print('\n',rel)
                for d in dslist[:25]:print(' ',d)
                print(' Toplam HDF5 dataset öğesi:',len(dslist))
                h5_reports.append({'dosya':rel,'ogeler':dslist})
            except Exception as exc:
                print(f'{rel}: HATA: {exc}')
    except ImportError:
        print('h5py yüklü değil; gerekirse %pip install h5py komutunu kullanın.')
else:
    print('Bu klasörde .h5/.hdf5 uzantılı dosya yok.')

report = {'olusturulma_zamani_utc':datetime.now(timezone.utc).isoformat(),
          'ham_klasor':str(RAW_DIR), 'dosya_sayisi':len(records),
          'toplam_bayt':sum(r['boyut_bayt'] for r in records),
          'arsivler':archive_report, 'csv_ornekleri':csv_reports,
          'hdf5_yapisi':h5_reports,
          'not':'Ham dosyalara yazma yapılmadı. Arşivlerin yalnızca ilk 12 üyesi okundu. Dosya bütünlük özeti hesaplanmadı.'}
json_path = ANALYSIS_DIR / '01_Ham_Veri_Yapi_Raporu.json'
with json_path.open('w',encoding='utf-8') as out:
    json.dump(report,out,ensure_ascii=False,indent=2)

print('\n'+'='*75)
print('TAMAMLANDI - HAM VERİLER DEĞİŞTİRİLMEDİ')
print('Envanter TSV:', inventory_path)
print('Yapı raporu JSON:', json_path)
print('Sonraki adım: Bu çıktıdaki dosya türlerine göre veri doğrulama kodunu hazırlayacağız.')
print('='*75)
