# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 - Asama 42: mevcut deney kanitlarini salt okunur arsivle.

Model egitimi, test tekrari veya orijinal kayitlarin degistirilmesi YOKTUR.
Yeni ve ayrik tek bir ZIP dosyasi olusturur; var olan ZIP'in uzerine yazmaz.
"""
from pathlib import Path
import csv
import hashlib
import io
import json
import os
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(os.environ.get('CESNET_ROOT', '/content/drive/MyDrive/Colab Notebooks'))
REPORTS = ROOT / '03_Deneyler'
CODES = ROOT / '06_Python_Kodları'
DEST = REPORTS / '42_Gercek_Rapor_Kanit_Paketi.zip'

# Bu liste deneylerin tutarli tez metnini yazmak icin gerekli KUÇUK, mevcut raporlardir.
# Hacimli kurum-saat / kurum-ay ayrintilari kasitli olarak pakete alinmaz.
SELECTED_REPORTS = [
    '26_Ilk_Modeller_Deney_Raporu.json',
    '26_Ilk_Modeller_Genel_Ozet.tsv',
    '27_Ridge_Son_Saat_Naive_Ozet.json',
    '27_Ridge_Son_Saat_Naive_Kurum_Eslesik_Metrikler.tsv',
    '28_Haftalik_Kararlilik_Protokol_ve_Sonuclar.json',
    '28_Haftalik_Model_Ustunlugu_Ozet.tsv',
    '29_Deney_Protokolu.json',
    '29_Strateji_Genel_Ozet.tsv',
    '29_Strateji_Eslesik_Kurum_Farklari.tsv',
    '30_Model_Yasi_ve_Yeniden_Egitim_Protokolu.json',
    '30_Tum_Donem_Genel_Ozet.tsv',
    '30_Aylik_Model_Yasi_Genel_Ozet.tsv',
    '30_Aylik_Eslesik_Strateji_Ozeti.tsv',
    '30_Kurum_Tum_Donem_Strateji_Metrikleri.tsv',
    '31_Dagilim_Degisimi_Deney_Protokolu_ve_Ozet.json',
    '31_Aylik_Dagilim_Ve_Hata_Ozeti.tsv',
    '31_Kurum_Ici_Degisim_Hata_Iliskisi.tsv',
    '32_Kosullu_Iliski_Deney_Protokolu.json',
    '32_Aylik_Kosullu_Iliski_Ozeti.tsv',
    '32_Kurum_Ici_Kosullu_Iliski_Korelasyonlari.tsv',
    '34_Model_Ailesi_Karsilastirma_Protokolu.json',
    '34_Tum_Donem_Genel_Ozet.tsv',
    '34_Aylik_Model_Karsilastirma_Ozeti.tsv',
    '34_Aylik_Eslesik_Fark_Ozeti.tsv',
    '35_Model_Ailesi_Tam_Kohort_Protokolu.json',
    '35_Tum_Donem_Genel_Ozet.tsv',
    '35_Aylik_Model_Karsilastirma_Ozeti.tsv',
    '35_Aylik_Eslesik_Fark_Ozeti.tsv',
    '35_Olcek_Grubu_Eslesik_Fark_Ozeti.tsv',
    '36_HGB_Aylik_Yeniden_Egitim_Protokolu.json',
    '36_HGB_Tum_Donem_Strateji_Ozeti.tsv',
    '36_HGB_Aylik_Strateji_Ozeti.tsv',
    '36_HGB_Aylik_Eslesik_Fark_Ozeti.tsv',
    '36_HGB_ve_Ridge_Tum_Donem_Guncelleme_Etkisi.tsv',
    '36_HGB_Toplam_Fit_Maliyeti.tsv',
    '37_AS1_AS2_AS3_Butunlesik_Degerlendirme_Protokolu.json',
    '37_Dort_Strateji_Tum_Donem_Ozet.tsv',
    '37_Tum_Donem_Eslesik_SMAPE_Ozeti.tsv',
    '37_Dort_Strateji_Aylik_Ozet.tsv',
    '37_Aylik_Eslesik_SMAPE_Ozeti.tsv',
    '37_Tum_Donem_Dortlu_Kazananlar.tsv',
    '37_HGB_Kayitli_Fit_Maliyetleri.tsv',
    '40_Korelasyon_Karsilastirma_Ozeti.tsv',
    '40_Korelasyon_Denetimi_Protokolu.json',
    '40_Bulgular_ve_Yorum_Sablonu.md',
    '41_Yontem_ve_Tekrarlanabilirlik_Raporu.md',
    '41_Kaynak_Kod_ve_Parametre_Denetimi.tsv',
    '41_Test_Sirasinda_Kayitli_Ortam_Surumleri.tsv',
    '41_Tekrarlanabilirlik_Denetim_Ozeti.json',
    '42_Gercek_Drive_Rapor_Envanteri.tsv',
]
# Koddaki parametreler, kesim kurallari ve metrik tanimlari da okunabilsin.
SELECTED_CODES = [
    '26_Ilk_Tahmin_Baseline_Egitim_Dogrulama.py',
    '27_Ridge_Son_Saat_Naive_Eslesik_Tutarlilik.py',
    '28_Ridge_Son_Saat_Haftalik_Kararlilik.py',
    '29_Gecmis_Hata_Tetiklemeli_Yeniden_Egitim_Pilotu.py',
    '30_Model_Yasi_Performans_Kaybi_ve_Aylik_Yeniden_Egitim.py',
    '31_Trafik_Dagilimi_Degisimi_ve_Tahmin_Hatasi_Iliskisi.py',
    '32_Kosullu_Trafik_Iliskisi_Degisimi_ve_Model_Hatasi.py',
    '34_Ridge_ve_Gradient_Boosting_Zamansal_Genelleme_Pilotu.py',
    '35_Ridge_ve_Gradient_Boosting_276_Kurum_Karsilastirmasi.py',
    '36_HGB_Sabit_ve_Aylik_Yeniden_Egitim_276_Kurum.py',
    '37_AS1_AS2_AS3_Butunlesik_Dort_Strateji_Degerlendirmesi.py',
]
MAX_FILE_BYTES = 600_000  # Ham / buyuk deney tablolarini paketleme.


def main():
    if not REPORTS.is_dir() or not CODES.is_dir():
        raise FileNotFoundError('Colab Drive klasorleri bulunamadi: ' + str(ROOT))
    if DEST.exists():
        raise FileExistsError('Mevcut ZIP uzerine yazilmiyor: ' + str(DEST))
    if not (REPORTS / '41_Yontem_ve_Tekrarlanabilirlik_Raporu.md').is_file():
        raise FileNotFoundError('41 gercek raporu bulunamadi; kaynak dosyalari denetleyin.')

    selected = []
    missing = []
    for area, base, names in (
        ('raporlar', REPORTS, SELECTED_REPORTS),
        ('kaynak_kodlar', CODES, SELECTED_CODES),
    ):
        for name in names:
            path = base / name
            if not path.is_file():
                missing.append(area + '/' + name)
                continue
            size = path.stat().st_size
            if size > MAX_FILE_BYTES:
                missing.append(area + '/' + name + f' [buyuk: {size} bayt, kasitli dislandi]')
                continue
            selected.append((path, f'{area}/{name}'))

    manifest = []
    explanation = (
        '42. Asama / Gercek Kaynak Kanit Paketi\n'
        '26-37 gelistirme raporlarinin secilmis kucuk ozetleri ve 41 gercek raporu.\n'
        '37 asama ozetleri; 40 korelasyon sonuclari ve 26-37 kaynak kodlari.\n'
        '33. asama yeni deney degil; ara yontem degerlendirmesi.\n'
        '39 bagimsiz testin 11 orijinal dosyasi bu arsive eklenmedi, degistirilmedi.\n'
        'Ham trafik / kurum-saat ayrinti dosyalari paketlenmedi.\n'
        'Kopyalar yalnizca arsiv icerisinde, orijinallerden salt okunur elde edildi.\n'
        'Manifestteki SHA-256 degerleri paketlenen surumleri tarif eder;\n'
        'bunlar dosyalarin ilk olusturulma anindan beri degismedigini kanitlamaz.\n'
    )
    with ZipFile(DEST, mode='x', compression=ZIP_DEFLATED, compresslevel=8) as zf:
        for p, arcname in selected:
            data = p.read_bytes()
            manifest.append({
                'archive_path': arcname,
                'source_relative_path': str(p.relative_to(ROOT)),
                'size_bytes': len(data),
                'sha256': hashlib.sha256(data).hexdigest(),
            })
            zf.writestr(arcname, data)
        zf.writestr('README.txt', explanation)
        zf.writestr('manifest.json', json.dumps({
            'stage': 42,
            'method': 'read_only_snapshot',
            'included': len(manifest),
            'missing_or_excluded': missing,
            'files': manifest,
        }, ensure_ascii=False, indent=2))

    print('=' * 72)
    print('42 - GERCEK RAPOR KANIT PAKETI')
    print('Model egitimi YOK | Test tekrari YOK | Orijinal degisikligi YOK')
    print('=' * 72)
    print('Pakete alinan dosya:', len(manifest))
    print('Bulunamayan/dislanan:', len(missing))
    for s in missing:
        print('  -', s)
    print('ZIP:', DEST)
    print('Boyut (bayt):', DEST.stat().st_size)
    print('ZIP SHA256:', hashlib.sha256(DEST.read_bytes()).hexdigest())
    print('Tamamlandi. ZIP dosyasini bu sohbete yukleyin.')


if __name__ == '__main__':
    main()
