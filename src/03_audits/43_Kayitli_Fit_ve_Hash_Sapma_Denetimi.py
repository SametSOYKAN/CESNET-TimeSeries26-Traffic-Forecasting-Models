# -*- coding: utf-8 -*-
"""43. aşama: yalnızca mevcut 36/39/41 dosyalarının korunmuş kayıt denetimi.

Yeni tahmin, model eğitimi veya ham ağ trafiği okuması YOK.
38 protokolünün, 11 orijinal 39 dosyasının üzerine YAZMAZ.
Yalnızca ilk çalışmada yeni 43_Sapma_Denetimi dizinine rapor kaydeder.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
DATA = ROOT / '03_Deneyler'
ARCHIVE = DATA / '41_39_Orijinal_Test_Dosya_Hash_Envanteri.tsv'
FIT39 = DATA / '39_Test_Fit_Olaylari.tsv'
COV39 = DATA / '39_Test_Kurum_Ay_Kapsam_ve_Eksiklik.tsv'
FIT36 = DATA / '36_HGB_Yeniden_Egitim_Olaylari_ve_Maliyet.tsv'
COHORT = DATA / '30_Ilk_Yil_Egitim_Kapsami_ve_Adaylar.tsv'
RESULT_DIR = DATA / '43_Sapma_Denetimi'

for path in (ARCHIVE, FIT39, COV39, COHORT):
    if not path.is_file():
        raise FileNotFoundError(f'Gerekli ORIJINAL rapor bulunamadi: {path}')

def table(path):
    return pd.read_csv(path, sep='\t', encoding='utf-8-sig')

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()

print('='*76)
print('43 - KAYITLI MODELLERIN EGITIM OLAYLARI VE TEST HASH DENETIMI')
print('YALNIZCA SAVED TSV/HASH | TEST EĞİTİMİ YOK | HAM TRAFİK YOK')
print('='*76)

manifest = table(ARCHIVE)
expected = {'dosya', 'dosya_sha256_bu_denetim'}
if not expected.issubset(manifest.columns):
    raise RuntimeError(f'41 hash envanteri sutunlari beklenenden farkli: {manifest.columns.tolist()}')
originals = sorted(DATA.glob('39_Test_*'))
if len(originals) != 11 or len(manifest) != 11:
    raise RuntimeError(f'Orijinal dosya sayisi 11 degil: {len(originals)} / {len(manifest)}')
manifest_hashes = dict(zip(manifest['dosya'], manifest['dosya_sha256_bu_denetim']))
for source in originals:
    if source.name not in manifest_hashes or sha256(source) != manifest_hashes[source.name]:
        raise RuntimeError(f'41. asamadan bu yana dosya hash degismis: {source.name}')
print('11 orijinal test dosyasinin HASH envanteriyle eslesmesi: EVET')

cohort = table(COHORT)
cohort_ids = sorted(cohort.loc[
    cohort['ilk_egitim_bilgisiyle_aday'].astype(str).str.lower().isin(['true', '1']),
    'kurum_id'
].astype(int).unique().tolist())
assert len(cohort_ids) == 276

fit = table(FIT39)
cov = table(COV39)
if len(cov) != 276*9 or cov.duplicated(['kurum_id', 'ay_sira']).any():
    raise RuntimeError('39 kapsami tam 276x9 degil veya yinelenen kurum/ay var')
if set(cov.kurum_id.unique()) != set(cohort_ids) or set(cov.ay_sira.unique()) != set(range(1,10)):
    raise RuntimeError('39 kohort veya pencere kimligi uyusmuyor')

start = pd.Timestamp('2023-10-09T00:00:00Z')
for _, r in fit.iterrows():
    cutoff = pd.Timestamp(r['kesim_haric_utc'])
    last = start + pd.Timedelta(hours=int(r['son_egitim_id_time']))
    if not last < cutoff:
        raise RuntimeError(f'Gelecek-egitim saati: {r.kurum_id}, {r.strateji}, {r.ay_sira}')

rows = []
keys = cov[['kurum_id','ay_sira','gecerli_lagli_saat','kullanilan_saat','yetersiz_ornek_penceresi']]
for label in ('ridge_aylik_expanding','hgb_aylik_expanding'):
    events = fit[fit.strateji.eq(label)]
    if events.duplicated(['kurum_id','ay_sira']).any():
        raise RuntimeError(f'Tekrarli egitim olayi: {label}')
    full = keys.merge(events[['kurum_id','ay_sira']].assign(egitildi=True),
                      how='left', on=['kurum_id','ay_sira'], validate='one_to_one')
    missing = full[full.egitildi.isna()]
    if not (missing.yetersiz_ornek_penceresi.astype(bool)).all():
        raise RuntimeError(f'Atlanan ama yeterli penceresi olan kurum var: {label}')
    if not missing.kullanilan_saat.eq(0).all():
        raise RuntimeError('Atlanan pencerenin degerlendirme saati sifir degil')
    if len(missing) != 52:
        raise RuntimeError(f'Beklenen 52 atlanan model egitimi yerine: {len(missing)}')
    row = {'strateji': label, 'beklenen_egitim': len(full),
           'gercek_egitim': len(events), 'atlanan_egitim': len(missing),
           'atlanan_aylar_min_ornek_kosulu': bool(missing.yetersiz_ornek_penceresi.astype(bool).all()),
           'atlanan_kurum': int(missing.kurum_id.nunique()),
           'fit_kayit_suresi_saniye': float(events.fit_saniye.sum())}
    rows.append(row)
    print(label, 'beklenen',len(full),'kayitli',len(events),'atlanan',len(missing),
          'kurum',int(missing.kurum_id.nunique()))

for label in ('ridge_sabit','hgb_sabit'):
    events = fit[fit.strateji.eq(label)]
    if len(events) != 276 or not events.ay_sira.eq(1).all():
        raise RuntimeError(f'Beklenmeyen ilk sabit egitim olaylari: {label}')

# Her model ailesinde sabit/aylik ilk fit mantiksal olarak iki defa yazilir.
logical = len(fit)
physical = logical - 2*276
expected_logical = 2*276*9 + 2*276
expected_physical = expected_logical - 2*276
print('Mantiksal fit kaydi:',logical,'beklenen:',expected_logical)
print('Tekil fiziksel fit:',physical,'beklenen:',expected_physical)
if (logical,physical) != (5416,4864):
    raise RuntimeError('39 fit toplamlari onceki denetimle uyusmuyor')

stage36 = 'Kayit dosyasi bulunamadi'
if FIT36.is_file():
    f36=table(FIT36)
    h36=f36[f36.strateji.eq('hgb_aylik_expanding')]
    if len(h36)!=3298:
        raise RuntimeError(f'36. asama kayitli HGB expanding {len(h36)}, beklenen 3298')
    stage36 = f'36 aylik HGB: {len(h36)} kayitli; tam takvim kurali {276*12}; fark {276*12-len(h36)}'
print(stage36)

# Sadece yeni 43 dizini: exist_ok=False eski denetimi de ezmeyi onler.
RESULT_DIR.mkdir(parents=True, exist_ok=False)
summary = pd.DataFrame(rows)
summary.to_csv(RESULT_DIR/'43_Kayitli_Fit_Sapmalari.tsv',sep='\t',index=False,encoding='utf-8-sig')
notes = {
    '39_test_hash_41_envanteri_ile_eslesti': True,
    'orijinal_39_dosya': len(originals),
    'mantiksal_fit_kaydi': logical,
    'mantiksal_tam_takvim_fit': expected_logical,
    'fiziksel_tekil_fit_kaydi': physical,
    'fiziksel_tam_takvim_fit': expected_physical,
    '39_atlanan_fiziksel_fit': expected_physical-physical,
    '36_kayit': stage36,
    'bilimsel_sinir': ('Bu denetim tahminleri yeniden hesaplamaz. '
                       'Her modelin gecmisten sifirdan kurulmasi kayitli kaynak kod mantigina dayanir; '
                       '39. asamada calistirilmis kodun tarihsel hash kaydi yoktur.')
}
(RESULT_DIR/'43_Hash_ve_Fit_Denetimi.json').write_text(json.dumps(notes,indent=2,ensure_ascii=False),encoding='utf-8')
print('Kaydedildi:', RESULT_DIR)
print('Orijinal 30/36/38/39 dosyalarinda degisiklik: YOK')
