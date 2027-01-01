# -*- coding: utf-8 -*-
"""42: Only inventories existing development reports and the genuine stage-41 report.
Does not open independent test outputs, raw traffic, or train any model.
Does not overwrite existing reports; writes NEW files beginning '42_'.
"""
from pathlib import Path
import csv
import os

root = Path(os.environ.get('CESNET_ROOT', '/content/drive/MyDrive/Colab Notebooks'))
out = root / '03_Deneyler'
codes = root / '06_Python_Kodları'
output = out / '42_Gercek_Drive_Rapor_Envanteri.tsv'
report41 = out / '41_Yontem_ve_Tekrarlanabilirlik_Raporu.md'
if not out.is_dir():
    raise FileNotFoundError(out)
if output.exists():
    raise FileExistsError('42 dosyasi zaten var; uzerine yazilmayacak: ' + str(output))

rows = []
print('42: Gercek Drive raporlari - salt okunur envanter')
for stage in range(26, 38):
    reports = sorted(p for p in out.glob(f'{stage}_*') if p.is_file())
    sources = sorted(p for p in codes.glob(f'{stage}_*.py') if p.is_file()) if codes.is_dir() else []
    print(f'{stage}: deney raporu={len(reports)}, kaynak kod={len(sources)}')
    for kind, files in [('gelistirme_raporu', reports), ('kaynak_python', sources)]:
        for p in files:
            rows.append({'asama': stage, 'tur': kind, 'dosya': p.name,
                         'boyut_bayt': p.stat().st_size})

print('Gercek 41 raporu:', 'BULUNDU' if report41.is_file() else 'BULUNAMADI')
if report41.is_file():
    rows.append({'asama': 41, 'tur': 'gercek_yontem_raporu',
                 'dosya': report41.name, 'boyut_bayt': report41.stat().st_size})
with output.open('x', newline='', encoding='utf-8-sig') as f:
    writer = csv.DictWriter(f, fieldnames=['asama', 'tur', 'dosya', 'boyut_bayt'],
                            delimiter='\t')
    writer.writeheader()
    writer.writerows(rows)
print('Envanter satiri:', len(rows))
print('Kaydedildi:', output)
print('Hicbir 26-41 orijinal dosyasi degistirilmedi.')
