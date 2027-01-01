# -*- coding: utf-8 -*-
"""25 - CESNET-TimeSeries26 / Kronolojik deney protokolu ve uygunluk denetimi.

Salt okunur. Tahmin modeli egitilmez. Kurum secilmez ve kayit silinmez.
Tahmin hedefi: n_flows(t); t anindan onceki t-1, t-24, t-168 degerleri.
Uc lagin hepsi ve hedef mevcutsa, bir saat ileri tahmin icin ortak ornek.
Tanim: t-1 gozlemlendikten sonra t saatinin toplam n_flows'u tahmin edilir.

Eksik saatleri sifira donusturmez. Egzersiz/deney kodu degil, deney protokolu.
"""
from __future__ import annotations

import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks')
ARCHIVE = ROOT / 'CESNET-TimeSeries26' / 'institutions.tar.gz'
OUT = ROOT / '01_Veri_Analizi'
OUT.mkdir(parents=True, exist_ok=True)

LAGS = (1, 24, 168)  # Onceden kararlastirilmis, model bagimsiz ortak gecmis bilgisi
START = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
TEST_START = pd.Timestamp('2025-10-09T00:00:00Z')
LAST = pd.Timestamp('2026-06-30T21:00:00Z')
EXPECTED_N = 23902
EXPECTED_INSTITUTIONS = 285

if not ARCHIVE.is_file():
    raise FileNotFoundError(f'Orijinal arsiv bulunamadi: {ARCHIVE}')

print('=' * 78)
print('25 - CESNET / KRONOLOJIK DENEY PROTOKOLU VE ORNEK UYGUNLUGU')
print('Model yok, kurum eleme yok, kayip saat = 0 trafik varsayimi yok.')
print('Olasilikli oranlar ve kurum secim esikleri SADECE raporlamadir.')
print('=' * 78)

# id_time baglantisini orijinal dosyadan oku ve kronolojiyi dogrula.
axis = None
presence = np.zeros((EXPECTED_INSTITUTIONS, EXPECTED_N), dtype=np.bool_)
id_to_row = {}  # Gercek kurumsal ID ne olursa olsun 0..284 satir indeksine esle
seen = set()
seen_rows = 0

with tarfile.open(ARCHIVE, mode='r|gz') as tar:
    for member in tar:
        if not member.isfile():
            continue
        name = member.name.replace('\\', '/')
        if name == 'institutions/times/times_1_hour.csv':
            stream = tar.extractfile(member)
            if stream is None:
                raise RuntimeError('Zaman CSV okunamadi')
            with stream:
                axis = pd.read_csv(io.BytesIO(stream.read()))
            continue
        if not (name.startswith('institutions/agg_1_hour/') and name.endswith('.csv')):
            continue
        stem = Path(name).stem
        if not stem.isdigit():
            raise RuntimeError(f'Kurum CSV adi sayisal degil: {name}')
        k = int(stem)
        if k < 0:
            raise RuntimeError(f'Negatif kurum ID: {k}')
        if len(seen) >= EXPECTED_INSTITUTIONS:
            raise RuntimeError('Beklenenden fazla kurum CSV dosyasi bulundu')
        if k in seen:
            raise RuntimeError(f'Tekrarli kurum ID: {k}')
        id_to_row[k] = len(seen)
        seen.add(k)
        stream = tar.extractfile(member)
        if stream is None:
            raise RuntimeError(f'Kurum okunamadi: {name}')
        with stream:
            df = pd.read_csv(io.BytesIO(stream.read()), usecols=['id_time', 'n_flows'])
        ids_n = pd.to_numeric(df['id_time'], errors='coerce')
        y = pd.to_numeric(df['n_flows'], errors='coerce')
        if not (ids_n.notna().all() and ((ids_n % 1) == 0).all() and ids_n.between(0, EXPECTED_N-1).all()):
            raise RuntimeError(f'Gecersiz saat kimligi: kurum {k}')
        if not (np.isfinite(y.to_numpy(dtype=float)).all() and (y >= 0).all()):
            raise RuntimeError(f'Gecersiz n_flows: kurum {k}')
        ids = ids_n.to_numpy(dtype=np.int64)
        if len(ids) != len(np.unique(ids)):
            raise RuntimeError(f'Tekrarli saat: kurum {k}')
        presence[id_to_row[k], ids] = True
        seen_rows += len(ids)
        if len(seen) % 50 == 0:
            print('Islenen kurum:', len(seen))
        if len(seen) == EXPECTED_INSTITUTIONS and axis is not None:
            break

if axis is None or len(axis) != EXPECTED_N:
    raise RuntimeError(f'Zaman ekseni sayisi hatali: {0 if axis is None else len(axis)}')
if len(seen) != EXPECTED_INSTITUTIONS:
    raise RuntimeError(f'285 kurum bekleniyordu; {len(seen)} okundu')
if not {'id_time', 'time'}.issubset(axis.columns):
    raise RuntimeError(f'Zaman CSV sutunlari beklenenden farkli: {axis.columns.tolist()}')
ids_axis = pd.to_numeric(axis['id_time'], errors='raise').to_numpy(dtype=np.int64)
if not np.array_equal(ids_axis, np.arange(EXPECTED_N)):
    raise RuntimeError('Zaman ekseninde id_time sirasiz/eksik; deney durduruldu')
when = pd.DatetimeIndex(pd.to_datetime(axis['time'], utc=True, errors='raise'))
expected = pd.date_range(START, periods=EXPECTED_N, freq='h')
if not when.equals(expected) or when[-1] != LAST:
    raise RuntimeError('Zaman ekseninde UTC sureklilik veya baslangic/son sorunu')

parts = {
    'egitim': (when < TRAIN_END),
    'dogrulama': ((when >= TRAIN_END) & (when < TEST_START)),
    'bagimsiz_test': (when >= TEST_START),
}
parts = {k: np.asarray(v, dtype=bool) for k, v in parts.items()}
part_total = np.zeros(EXPECTED_N, dtype=np.int8)
for p in parts.values():
    part_total += p.astype(np.int8)
if not (part_total == 1).all():
    raise RuntimeError('Zaman araliklari cakisma veya bosluk iceriyor')

obs_per_hour = presence.sum(axis=0)
shared_loss = (obs_per_hour == 0)

# Her kurum icin ortak tahmin ornekleri: hedef t ve gecmiste t-1,t-24,t-168 mevcut.
# Numpy ileri ofsetlemesi: eligible[:,lag:] &= presence[:,:-lag]
usable = presence.copy()
for lag in LAGS:
    past = np.zeros_like(presence)
    past[:, lag:] = presence[:, :-lag]
    usable &= past

# Karsilastirma icin rapor: sadece t-168 mevsimsel naif icin uygunluk.
naive_168 = presence.copy()
naive_168[:, :168] = False
naive_168[:, 168:] &= presence[:, :-168]

rows = []
part_summaries = []
for name, mask in parts.items():
    length = int(mask.sum())
    common = int((shared_loss & mask).sum())
    eligible_target_count = int(usable[:, mask].sum())
    for k in sorted(seen):
        observed = int(presence[id_to_row[k], mask].sum())
        usable_count = int(usable[id_to_row[k], mask].sum())
        naive_count = int(naive_168[id_to_row[k], mask].sum())
        available_nonshared = length - common
        rows.append({
            'kurum_id': k,
            'donem': name,
            'takvim_saat': length,
            'ortak_kayip_saat': common,
            'ortak_haric_saat': available_nonshared,
            'gozlenen_hedef_saat': observed,
            'ortak_haric_kapsam_yuzde': round(100 * observed / available_nonshared, 4) if available_nonshared else None,
            'lag_168_naive_uygun_ornek': naive_count,
            'lag_1_24_168_ortak_uygun_ornek': usable_count,
            'gozlenen_hedefe_gore_ornek_orani_yuzde': round(100*usable_count/observed, 4) if observed else None,
            'model_icin_secildi': False,
        })
    part_summaries.append({
        'donem': name,
        'ilk_saat_utc': when[np.flatnonzero(mask)[0]].isoformat(),
        'son_saat_utc': when[np.flatnonzero(mask)[-1]].isoformat(),
        'takvim_saat': length,
        'ortak_kayip_saat': common,
        'gozlenen_kurum_saat': int(presence[:, mask].sum()),
        'naive_168_uygun_ornek': int(naive_168[:, mask].sum()),
        'uc_lag_ortak_uygun_ornek': eligible_target_count,
        'her_uc_lag_icin_gozlem_zorunlu': True,
    })

by_institution = pd.DataFrame(rows).sort_values(['kurum_id','donem'])
by_partition = pd.DataFrame(part_summaries)

# Kurum adayligini SADECE gelistirme egitimi temel alarak raporla;
# 'False' secildi ifadesi, secim yapilmadigi anlamindadir.
train_only = by_institution[by_institution['donem'] == 'egitim'].copy()
thresholds = []
for pct in (50, 80, 90, 95, 99):
    eligibility = train_only['ortak_haric_kapsam_yuzde'] >= pct
    thresholds.append({
        'yalniz_egitim_kapsam_esigi_yuzde': pct,
        'esigi_saglayan_kurum_sayisi': int(eligibility.sum()),
        'secim_karari': 'HAYIR_yalniz_rapor',
    })
thresholds = pd.DataFrame(thresholds)

# 1-saat ilerisini tahmin ederken yalnizca gecmis laglar kullanilir.
# Sinir gecen laglar egitim/doğrulama veya doğrulama/testten tarihsel gecise izin verir;
# her hedef t'nin gecmisi t'den once ve etiket t'den gelecekte DEGIL.
leak = {
    'en_kucuk_lag_saat': min(LAGS),
    'en_buyuk_lag_saat': max(LAGS),
    'gelecek_veya_eszamanli_lag_kullanildi': any(lag <= 0 for lag in LAGS),
    'zaman_araliklari_cakisiyor': not (part_total == 1).all(),
    'test_kapsami_kurum_seciminde_kullanildi': False,
    'test_sonucu_hyperparametre_seciminde_kullanildi': False,
    'testte_model_egitildi': False,
    'bagimsiz_testin_ilk_saatinde_gecmisten_lag_izinli': True,
    'ortak_kayip_saatleri_sifirla_dolduruldu': False,
    'not': ('Tahmin ufku 1 saat; tahminin uretildigi an t-1 saati bittikten sonradir. '
            'Bu kod sadece varlik maskesi olusturur, veri degerleriyle model kurmaz. '
            'Modelleme asamasinda rolling yeniden egitim ve on-isleme ayri sızıntı kontrolu gerektirir.')
}
if leak['gelecek_veya_eszamanli_lag_kullanildi'] or leak['zaman_araliklari_cakisiyor']:
    raise RuntimeError('Potansiyel veri sizintisi veya bolunme hatasi')

f1 = OUT / '25_Kurum_Kronolojik_Kapsam_ve_Ornekler.tsv'
f2 = OUT / '25_Donem_Orneklem_Ozeti.tsv'
f3 = OUT / '25_Yalniz_Egitim_Kapsam_Esikleri.tsv'
f4 = OUT / '25_Deney_Protokolu_ve_Sizinti_Denetimi.json'
by_institution.to_csv(f1, sep='\t', index=False, encoding='utf-8-sig')
by_partition.to_csv(f2, sep='\t', index=False, encoding='utf-8-sig')
thresholds.to_csv(f3, sep='\t', index=False, encoding='utf-8-sig')
report = {
    'asama': 25,
    'olusturulma_utc': datetime.now(timezone.utc).isoformat(),
    'kaynak_arsiv': ARCHIVE.name,
    'kurum': len(seen),
    'kurum_id_min': min(seen),
    'kurum_id_max': max(seen),
    'kurum_idleri': sorted(seen),
    'gozlenen_kurum_saat': seen_rows,
    'referans_utc_saat': EXPECTED_N,
    'hedef': 'n_flows[t]',
    'tahmin_ufku_saat': 1,
    'laglar': list(LAGS),
    'gelistirme': '2023-10-09 <= t < 2025-10-09 UTC',
    'egitim': '2023-10-09 <= t < 2025-07-01 UTC',
    'dogrulama': '2025-07-01 <= t < 2025-10-09 UTC',
    'test': '2025-10-09 <= t <= 2026-06-30T21 UTC',
    'kurum_secim_yontemi': 'Secim yok; esikler yalniz egitim bolumunden betimsel',
    'eksik_saat_yonetimi': 'Hedef veya lag eksikse ortak ornek uygun degil; imputasyon yok',
    'ornek_karsilastirmasi': 'Baslangic protokolu: uc lagin ortak ornekleri',
    'sabit_protokol_mu': False,
    'not': ('Ilk taslak protokol; model seciminden once degistirilebilir. '
            'Model ve hiperparametreler testten bilgi kullanmadan secilecek.'),
    'sizinti_denetimi': leak,
    'donemler': part_summaries,
}
f4.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

print('\n=== GENEL KONTROL ===')
print('Kurum:', len(seen), '| Gercek kurum ID min/maks:', min(seen), max(seen), '| Saat:', EXPECTED_N, '| Gozlenen kurum-saat:', seen_rows)
print('Ortak kayip saat:', int(shared_loss.sum()))
print('\n=== KRONOLOJIK DONEMLER ===')
print(by_partition.to_string(index=False))
print('\n=== YALNIZ EGITIM KAPSAM ESIGI DUYARLILIGI (SECIM YOK) ===')
print(thresholds.to_string(index=False))
print('\n=== ORNEK KURUMLAR (0, 21, 99, 140, 285) ===')
print(by_institution[by_institution['kurum_id'].isin([0,21,99,140,285])][
    ['kurum_id','donem','gozlenen_hedef_saat','ortak_haric_kapsam_yuzde',
     'lag_168_naive_uygun_ornek','lag_1_24_168_ortak_uygun_ornek']].to_string(index=False))
print('\n=== SIZINTI DENETIMI ===')
for k, v in leak.items():
    print(f'{k}: {v}')
print('\n=== KAYDEDILEN DOSYALAR ===')
for f in (f1, f2, f3, f4):
    print(f)
print('25 TAMAMLANDI: Ham veri degistirilmedi; model egitilmedi; kurum secilmedi.')
