# -*- coding: utf-8 -*-
"""43. asama: kayit denetimi -> duzeltilmis D30 -> duzeltilmis D36.

Google Colab / Google Drive'da calisir. Baslangicta mevcut 43 ZIP'inden
cikarilmis .py dosyalarini bulur (gerekirse ZIP icinden okur).

D30'un ilk-ay bos tahmin hatasini sadece calistirma kopyasinda duzeltir.
Orijinal 30, 36, 38 ve 39 dosyalarina dokunmaz. 39 bagimsiz testini ASLA
calistirmaz. Gercek gelistirme veri setinde D30 ve D36 model egitimi yapar.

Tekrar calistirmada tamamlanmis asamalari isaret dosyasiyla atlar;
kesintili/yarim cikti klasorunu otomatik silmez veya uzerine yazmaz.
"""
from __future__ import annotations

import hashlib
import json
import re
import runpy
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
CODES = ROOT / '06_Python_Kodları'
DATA = ROOT / '03_Deneyler'
RUN = DATA / '43_Birlesik_Sirali_Duzeltmeler'
COPIES = RUN / 'Calistirilan_Kod_Kopyalari'

SRC_AUDIT = '43_Kayitli_Fit_ve_Hash_Sapma_Denetimi.py'
SRC_30 = '43_D30_DUZELTME_ORNEGI.py'
SRC_36 = '43_D36_DUZELTME_ORNEGI.py'
PACKAGE = '43_Duzeltme_ve_Bilimsel_Rapor_Paketi.zip'

OUT_30 = RUN / 'Deney30'
OUT_36 = RUN / 'Deney36'
AUDIT_OUT = DATA / '43_Sapma_Denetimi'


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def source_from_drive(name: str) -> tuple[str, str]:
    """Once cikarilmis dosyayi, sonra varsa 43 ZIP uyesini bul."""
    candidates = [CODES / name, ROOT / name]
    for item in candidates:
        if item.is_file():
            return item.read_text(encoding='utf-8-sig'), str(item)
    nested = sorted(CODES.rglob(name)) if CODES.is_dir() else []
    if len(nested) == 1:
        return nested[0].read_text(encoding='utf-8-sig'), str(nested[0])
    if len(nested) > 1:
        raise RuntimeError(f'Ayni kaynagin birden fazla kopyasi var: {name}: {nested}')
    archives = [CODES / PACKAGE, ROOT / PACKAGE, DATA / PACKAGE]
    for arc in archives:
        if arc.is_file():
            with zipfile.ZipFile(arc) as z:
                matches = [m for m in z.namelist() if Path(m).name == name]
                if len(matches) == 1:
                    return z.read(matches[0]).decode('utf-8-sig'), f'{arc}::{matches[0]}'
    raise FileNotFoundError(
        f'Gerekli 43. asama dosyasi bulunamadi: {name}. '
        f'Once 43 ZIP icinden .py dosyalarini {CODES} klasorune cikarin '
        f'veya ZIP dosyasini bu klasore kopyalayin.'
    )


def replace_one(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f'{label}: beklenen tek eslesme yerine {count} eslesme var. '
                           'Dosya surumu farkli; guvenlik geregi otomatik duzeltme yapilmadi.')
    return text.replace(old, new, 1)


def prepare_replay(stage: int, original: str) -> str:
    text = replace_one(original, 'RUN_DEVELOPMENT_REPLAY = False',
                       'RUN_DEVELOPMENT_REPLAY = True', f'{stage} calistirma bayragi')
    old_out = ("OUT = BASE_OUT / '43_Duzeltici_Calistirmalar' / 'Deney30'" if stage == 30
               else "OUT = BASE_OUT / '43_Duzeltici_Calistirmalar' / 'Deney36'")
    new_out = ("OUT = BASE_OUT / '43_Birlesik_Sirali_Duzeltmeler' / 'Deney30'" if stage == 30
               else "OUT = BASE_OUT / '43_Birlesik_Sirali_Duzeltmeler' / 'Deney36'")
    text = replace_one(text, old_out, new_out, f'{stage} yeni cikti yeri')
    if stage == 30:
        # Onceki basarisiz calismanin gercek nedeni:
        # bos ilk aylarda Ridge.predict(X[[]]) cagrisi.
        old_check = ("                if not np.allclose(model_predict(fixed, X, ix),\n"
                     "                                   model_predict(updated, X, ix), rtol=0, atol=0):\n"
                     "                    raise RuntimeError('Ilk ay sabit ve guncel model farkli')")
        new_check = ("                if updated is not fixed:\n"
                     "                    raise RuntimeError('Ilk ay sabit ve guncel model farkli')")
        text = replace_one(text, old_check, new_check, '30 bos ilk-ay tahmin kontrolu')
    # Herhangi bir veri okuma/egitim baslamadan once sentaks kontrolu.
    compile(text, f'43_birlesik_D{stage}', 'exec')
    return text


def load_summary() -> dict:
    status = RUN / '43_Birlesik_Calistirma_Durumu.json'
    if status.is_file():
        return json.loads(status.read_text(encoding='utf-8'))
    return {'olusturma_utc': utc_now(), 'amac': 'D30 ve D36 duzeltici gelistirme tekrarları',
            'test_39_yeniden_calistirildi': False, 'asamalar': {}}


def save_summary(info: dict) -> None:
    RUN.mkdir(parents=True, exist_ok=True)
    dest = RUN / '43_Birlesik_Calistirma_Durumu.json'
    temp = RUN / '43_Birlesik_Calistirma_Durumu.json.tmp'
    info['son_guncelleme_utc'] = utc_now()
    temp.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')
    temp.replace(dest)


def assert_test_files_unchanged() -> None:
    """41 hash envanteri mevcutsa 11 orijinal raporla tekrar karsilastir."""
    inventory = DATA / '41_39_Orijinal_Test_Dosya_Hash_Envanteri.tsv'
    if not inventory.is_file():
        raise FileNotFoundError('39 test dosyalarinin 41 hash envanteri eksik: '+str(inventory))
    # Pandas yuklemeden, UTF-8 BOM destekli TSV okur.
    import csv
    with inventory.open('r', encoding='utf-8-sig', newline='') as f:
        records = list(csv.DictReader(f, delimiter='\t'))
    if len(records) != 11:
        raise RuntimeError(f'Hash envanterinde 11 yerine {len(records)} test dosyasi var')
    expected_names = sorted(r['dosya'] for r in records)
    actual_names = sorted(p.name for p in DATA.glob('39_Test_*') if p.is_file())
    if expected_names != actual_names:
        raise RuntimeError('39 test dosya adlari envanterle eslesmiyor: '
                           f'{actual_names} != {expected_names}')
    for row in records:
        p = DATA / row['dosya']
        if sha256_file(p) != row['dosya_sha256_bu_denetim']:
            raise RuntimeError(f'ORIJINAL TEST HASH DEGISTI: {p.name}')
    print('39. asamanin 11 orijinal test dosyasi: 41 hash envanteriyle ESLESTI.')


def run_step(label: str, source: str, origin: str, status: dict,
             output: Path | None = None, required: tuple[str, ...] = ()) -> None:
    """Orijinal yerine sabitlenmis kod kopyasini calistirir, durum kaydi tutar."""
    digest = sha256_bytes(source.encode('utf-8'))
    s = status['asamalar'].get(label, {})
    if s.get('durum') == 'tamamlandi':
        if s.get('calistirilan_kod_sha256') != digest:
            raise RuntimeError(f'{label}: onceki tamamlanan kodun hash degeri farkli. '
                               'Sessizce baska bir surume gecilmiyor.')
        if output is not None and not all((output / name).is_file() for name in required):
            raise RuntimeError(f'{label}: onceki tamamlanma kaydi var ama cikti eksik: {output}')
        print(f'[{label}] Daha once basariyla tamamlanmis; yeniden calistirilmiyor.')
        return
    if output is not None and output.exists():
        raise FileExistsError(f'[{label}] KISMEN OLUSMUS/ONCEKI cikti klasoru var: {output}. '
                              'Guvenlik icin otomatik silinmez veya uzerine yazilmaz.')
    COPIES.mkdir(parents=True, exist_ok=True)
    script = COPIES / f'43_Birlesik_{label}.py'
    if script.exists():
        if sha256_file(script) != digest:
            raise FileExistsError(f'{label}: calistirma kopyasi degismis: {script}')
    else:
        script.write_text(source, encoding='utf-8')
    status['asamalar'][label] = {'durum': 'basladi', 'baslama_utc': utc_now(),
                                'kaynak': origin,
                                'calistirilan_kod_sha256': digest,
                                'calistirilan_kod_yolu': str(script)}
    save_summary(status)
    started = time.perf_counter()
    print('\n' + '=' * 78)
    print(f'[{label}] BASLADI | Kod: {script}')
    print('=' * 78, flush=True)
    try:
        _ = runpy.run_path(str(script), run_name='__main__')
        if output is not None and not all((output / name).is_file() for name in required):
            raise RuntimeError(f'{label} kodu hata vermedi ama beklenen raporlar bulunamadi: {required}')
        status['asamalar'][label].update({'durum': 'tamamlandi',
                                         'bitis_utc': utc_now(),
                                         'sure_saniye': round(time.perf_counter() - started, 2)})
        save_summary(status)
        print(f'[{label}] BASARIYLA TAMAMLANDI.', flush=True)
    except BaseException as exc:
        status['asamalar'][label].update({'durum': 'hata', 'hata_utc': utc_now(),
                                         'hata_turu': type(exc).__name__,
                                         'hata_metni': str(exc),
                                         'sure_saniye': round(time.perf_counter()-started, 2)})
        save_summary(status)
        print(f'[{label}] DURDU: {type(exc).__name__}: {exc}', file=sys.stderr)
        traceback.print_exc()
        raise


def main() -> None:
    print('=' * 78)
    print('43 - TEK KOMUT / SIRALI DUZELTICI GELISTIRME CALISTIRICISI')
    print('1 KAYIT + HASH DENETIMI  ->  2 RIDGE D30  ->  3 HGB D36')
    print('39 BAGIMSIZ TEST YENIDEN CALISTIRILMAZ | ORIJINAL SONUCLAR DEGISTIRILMEZ')
    print('=' * 78)
    for d in (CODES, DATA):
        if not d.is_dir():
            raise FileNotFoundError(f'Google Drive klasoru bagli degil: {d}')
    # Tum kodlari bul ve STATIK olarak dogrula; egitim baslamadan once hatayi yakala.
    audit, audit_path = source_from_drive(SRC_AUDIT)
    d30_original, d30_path = source_from_drive(SRC_30)
    d36_original, d36_path = source_from_drive(SRC_36)
    d30 = prepare_replay(30, d30_original)
    d36 = prepare_replay(36, d36_original)
    compile(audit, '43_kayit_denetimi', 'exec')
    print('Kaynak dosyalar:')
    print(' - Denetim:', audit_path)
    print(' - D30:', d30_path)
    print(' - D36:', d36_path)
    print('D30 bos pencere duzeltmesi: OTOMATIK UYGULANDI (yalnizca calistirma kopyasina)')
    print('D30 ve D36 yeniden egitimi: ETKIN | 39 bagimsiz testi: DEVRE DISI')
    # Yeni gelistirme ciktilari olusmadan test butunlugunu dogrula.
    assert_test_files_unchanged()
    status = load_summary()
    status['39_test_dosyasi_41_hash_kontrolu'] = True
    save_summary(status)

    if AUDIT_OUT.is_dir():
        required_audit = ('43_Kayitli_Fit_Sapmalari.tsv', '43_Hash_ve_Fit_Denetimi.json')
        if not all((AUDIT_OUT / n).is_file() for n in required_audit):
            raise FileExistsError(f'Daha onceki 43 denetim klasoru eksik/yarim: {AUDIT_OUT}')
        print('[DENETIM] Eski raporlar tam; denetim tekrarina gerek yok.')
        status['asamalar']['DENETIM'] = {'durum': 'tamamlandi', 'kaynak': str(AUDIT_OUT),
                                         'tekrar_calisma': False}
        save_summary(status)
    else:
        run_step('DENETIM', audit, audit_path, status, output=AUDIT_OUT,
                 required=('43_Kayitli_Fit_Sapmalari.tsv', '43_Hash_ve_Fit_Denetimi.json'))

    run_step('D30', d30, d30_path, status, output=OUT_30,
             required=('30_Kurum_Ay_Model_Yasi_Metrikleri.tsv',
                       '43_D30_Model_Yasi_ve_Yeniden_Egitim_Yeni_Kod_Raporu.json'))
    assert_test_files_unchanged()
    run_step('D36', d36, d36_path, status, output=OUT_36,
             required=('36_Kurum_Ay_HGB_Strateji_Metrikleri.tsv',
                       '43_D36_HGB_Aylik_Egitim_Duzeltme_Protokolu.json'))
    assert_test_files_unchanged()
    status['tum_asamalar_tamamlandi'] = True
    save_summary(status)
    print('\n'+'='*78)
    print('43 TAMAMLANDI: DENETIM + D30 + D36 BASARILI.')
    print('Yeni cikti klasoru:', RUN)
    print('Durum raporu:', RUN / '43_Birlesik_Calistirma_Durumu.json')
    print('Orijinal D30/D36/D39 ve 38 protokol dosyalarina dokunulmadi.')
    print('='*78)


if __name__ == '__main__':
    main()
