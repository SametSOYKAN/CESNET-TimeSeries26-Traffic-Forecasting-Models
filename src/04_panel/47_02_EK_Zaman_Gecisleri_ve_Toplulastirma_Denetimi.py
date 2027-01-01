# -*- coding: utf-8 -*-
"""
CESNET-TimeSeries26 | Deney 47.2 EK DOGRULAMA (salt okunur)

SORU: 10 dakikalik kaynak serisinin 39 siradisi zaman gecisi nedir?
      10 dakikalik n_flows saatlik/gunluk; saatlik n_flows gunluk toplamlarla
      hangi ZAMAN ETIKETI yorumu altinda uyumludur?

- Ham UTC zamanlarini DEGISTIRMEZ. floor() yalnizca gruplama ANAHTARI uretir.
- Eksik alt pencereleri sifirla doldurmaz, kayit silemez, model egitmez.
- Yalnizca 2023-10-09 -- 2025-10-08 egitim/dogrulama kaynaklarini okur.
- Model secimi, kohort secimi, eski raporlari degistirme YOK.
- Belirlenen aday eslestirme kurallarinin SONUCLARINI raporlar; otomatik secmez.

Ortam: Google Colab CPU | Python 3.10+ | pandas, numpy.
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
OUTPUT_ROOT = ROOT / '03_Deneyler' / '47_Yeni_Zaman_Olcegi_Calismasi'
TRAIN_START = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN_END = pd.Timestamp('2025-07-01T00:00:00Z')
VALID_END = pd.Timestamp('2025-10-09T00:00:00Z')
RESOLUTIONS = ('10_minutes', '1_hour', '1_day')
# Kurumlar ONCEDEN belirlendi; test/veri kalitesi sonuclarina gore secilmiyor.
SAMPLE_INSTITUTIONS = (0, 1, 2, 3, 4, 21, 99, 140)
# Karsilastirmadaki aday etiketler: 0=aynı pencere baslangici,
# +1=bir ust zaman birimi sonrasi, -1=bir onceki birim etiketi.
LABEL_OFFSETS = (-1, 0, 1)
EXACT_TOLERANCE = 1e-6

PATH_RX = re.compile(r'^institutions/(agg_10_minutes|agg_1_hour|agg_1_day)/(\d+)\.csv$')
TIME_NAMES = {r: f'institutions/times/times_{r}.csv' for r in RESOLUTIONS}


def demand(ok, reason):
    if not bool(ok):
        raise RuntimeError(reason)


def clean_path(name):
    return name.replace('\\', '/').lstrip('./')


def period_of(ts):
    return np.where((ts >= TRAIN_START) & (ts < TRAIN_END), 'egitim',
           np.where((ts >= TRAIN_END) & (ts < VALID_END), 'dogrulama', 'dis'))


def parse_axis(raw: bytes, scale: str):
    f = pd.read_csv(io.BytesIO(raw), usecols=['id_time', 'time'])
    ids_number = pd.to_numeric(f['id_time'], errors='coerce').to_numpy(dtype=float)
    demand(np.isfinite(ids_number).all() and (ids_number >= 0).all() and
           (ids_number == np.floor(ids_number)).all(),
           f'{scale}: gecersiz zaman id_time')
    ids = ids_number.astype('int64')
    times = pd.DatetimeIndex(pd.to_datetime(f['time'], utc=True, errors='coerce'))
    demand(times.notna().all(), f'{scale}: UTC okunamadi')
    demand(len(np.unique(ids)) == len(ids), f'{scale}: id_time tekrarli')
    demand(times.is_unique and times.is_monotonic_increasing,
           f'{scale}: zaman damgalari tekrarli / sirali degil')
    return pd.Series(times, index=pd.Index(ids, name='id_time'), name='utc')


def audit_ten_axis(axis: pd.Series):
    times = pd.DatetimeIndex(axis.array)
    ids = axis.index.to_numpy(dtype='int64')
    expected_ns = int(pd.Timedelta(minutes=10).value)
    ns = times.asi8
    phases = ns % expected_ns
    deltas = np.diff(ns)
    bad = np.flatnonzero(deltas != expected_ns)
    rows = []
    for i in bad:
        delta_s = float(deltas[i] / 1e9)
        # Surumlerde yalnizca tamsayi katina esit bosluklar kesin sayilabilir.
        integer_multiple = (deltas[i] % expected_ns == 0)
        if integer_multiple and deltas[i] > expected_ns:
            kind = 'TAM_KAT_BOSLUK'
            n_missing = int(deltas[i] // expected_ns - 1)
        elif deltas[i] > expected_ns:
            kind = 'FAZ_DEGISIMI_VEYA_BOSLUK'
            n_missing = None
        else:
            kind = 'KISA_ARALIK_FAZ_DEGISIMI'
            n_missing = None
        rows.append({
            'sira': len(rows) + 1,
            'onceki_id_time': int(ids[i]),
            'sonraki_id_time': int(ids[i + 1]),
            'onceki_utc': times[i].isoformat(),
            'sonraki_utc': times[i+1].isoformat(),
            'ardisik_aralik_saniye': delta_s,
            'normalden_fark_saniye': round(delta_s - 600.0, 9),
            'onceki_faz_saniye': float(phases[i] / 1e9),
            'sonraki_faz_saniye': float(phases[i+1] / 1e9),
            'faz_degisti_mi': bool(phases[i] != phases[i+1]),
            'tur': kind,
            'kesin_sayilabilen_eksik_slot': n_missing,
            'bolum_sonraki': str(period_of(pd.DatetimeIndex([times[i+1]]))[0]),
        })
    # Faz gruplari; yeniden saat hizalama iddiasi yok.
    phase_frame = pd.DataFrame({
        'faz_saniye': phases.astype('float64')/1e9,
        'bolum': period_of(times),
    })
    phase_summary = phase_frame.groupby(['bolum','faz_saniye'], as_index=False).size()
    phase_summary.rename(columns={'size':'kayit'}, inplace=True)
    phase_summary = phase_summary.sort_values(['bolum','kayit'], ascending=[True,False])
    return pd.DataFrame(rows), phase_summary, {
        'toplam_zaman_kaydi': int(len(times)),
        'normal_10dk_gecis_sayisi': int((deltas == expected_ns).sum()),
        'siradisi_gecis_sayisi': int(len(bad)),
        'benzersiz_faz_sayisi': int(len(np.unique(phases))),
        'faz_sifir_kayit_sayisi': int((phases == 0).sum()),
        'tam_kat_bosluk_gecisi': int(np.count_nonzero(
            (deltas > expected_ns) & (deltas % expected_ns == 0))),
        'faz_degisimli_siradisi_gecis': int(np.count_nonzero(
            phases[1:][bad] != phases[:-1][bad])) if len(bad) else 0,
    }


def load_series(raw: bytes, lookup: pd.Series, inst: int, scale: str):
    frame = pd.read_csv(io.BytesIO(raw), usecols=['id_time','n_flows'])
    raw_ids = pd.to_numeric(frame.id_time, errors='coerce').to_numpy(dtype=float)
    good_id = np.isfinite(raw_ids) & (raw_ids >= 0) & (raw_ids == np.floor(raw_ids))
    ids = pd.Series(raw_ids[good_id].astype('int64'))
    time = ids.map(lookup)
    unknown_ids = int(time.isna().sum())
    demand(not unknown_ids, f'{scale}/{inst}: zaman ekseninde bulunmayan id_time')
    visible = (time >= TRAIN_START) & (time < VALID_END)
    ids = ids.loc[visible].reset_index(drop=True)
    time = time.loc[visible].reset_index(drop=True)
    numerics = pd.to_numeric(frame.loc[good_id, 'n_flows'].reset_index(drop=True),
                             errors='coerce').loc[visible].reset_index(drop=True).to_numpy(float)
    dup = ids.duplicated(keep=False).to_numpy()
    ok_numeric = np.isfinite(numerics) & (numerics >= 0) & (
        numerics == np.floor(numerics))
    keep = ~dup & ok_numeric
    cleaned = pd.DataFrame({
        'utc': pd.DatetimeIndex(time.loc[keep].array),
        'n_flows': numerics[keep].astype('float64'),
    }).sort_values('utc', kind='mergesort').reset_index(drop=True)
    demand(cleaned.utc.is_unique, f'{scale}/{inst}: utc zamaninda tekrar')
    quality = {
        'kurum_id': inst, 'olcek': scale,
        'train_valid_ham_kayit': int(len(ids)),
        'train_valid_gecerli_kayit': int(len(cleaned)),
        'gecersiz_id_time_tum_dosya': int((~good_id).sum()),
        'gecersiz_n_flows_train_valid': int((~ok_numeric).sum()),
        'yinelenen_id_time_satir_train_valid': int(dup.sum()),
        'egitim_gecerli_kayit': int((cleaned.utc < TRAIN_END).sum()),
        'dogrulama_gecerli_kayit': int((cleaned.utc >= TRAIN_END).sum()),
    }
    return cleaned, quality


def make_bucket_aggregates(lower: pd.DataFrame, lower_scale: str,
                           upper_scale: str):
    """Sadece GRUP ANAHTARLARINI UTC saat/gune indirger, asıl zamanları korur.

    Eksiksizlik: 6/144 (ya da saatlikten gunluk 24) kayit ve ayni sayida
    benzersiz nominal alt zaman dilimi. Eksiklerden 0 uretmez.
    """
    upper_freq = 'h' if upper_scale == '1_hour' else 'D'
    if lower_scale == '10_minutes':
        lower_freq = '10min'
        required = 6 if upper_scale == '1_hour' else 144
    elif lower_scale == '1_hour' and upper_scale == '1_day':
        lower_freq = 'h'
        required = 24
    else:
        raise ValueError(f'Gecersiz toplulastirma: {lower_scale} > {upper_scale}')
    if lower.empty:
        return pd.DataFrame({
            'grup_utc': pd.DatetimeIndex([], tz='UTC'),
            'kayit': pd.Series(dtype='int64'),
            'benzersiz_alt_slot': pd.Series(dtype='int64'),
            'n_flows_toplam': pd.Series(dtype='float64'),
            'tam_alt_kapsam': pd.Series(dtype='bool')}), required
    times = pd.DatetimeIndex(lower.utc.array)
    derived = lower.assign(
        grup_utc=times.floor(upper_freq),
        alt_slot=times.floor(lower_freq),
    )
    agg = derived.groupby('grup_utc', sort=True).agg(
        kayit=('n_flows', 'size'),
        benzersiz_alt_slot=('alt_slot', 'nunique'),
        n_flows_toplam=('n_flows', 'sum'),
    ).reset_index()
    agg['tam_alt_kapsam'] = (
        (agg.kayit == required) & (agg.benzersiz_alt_slot == required))
    return agg, required


def compare_candidates(lower: pd.DataFrame, higher: pd.DataFrame,
                       lower_scale: str, higher_scale: str,
                       inst: int, selected_examples: list):
    grouped, necessary = make_bucket_aggregates(lower, lower_scale, higher_scale)
    label_interval = (pd.Timedelta(hours=1) if higher_scale == '1_hour'
                      else pd.Timedelta(days=1))
    higher2 = higher.rename(columns={'utc':'hedef_utc','n_flows':'ust_olcek_n_flows'})
    higher2 = higher2[['hedef_utc','ust_olcek_n_flows']]
    totals = []
    for offset in LABEL_OFFSETS:
        cand = grouped.loc[grouped.tam_alt_kapsam].copy()
        # +1/-1 etiketi sadece dogrulama adayi; ham zaman damgasini DEGISTIRMEZ.
        cand['hedef_utc'] = cand.grup_utc + offset*label_interval
        match = cand.merge(higher2, on='hedef_utc', how='inner', validate='one_to_one')
        match['mutlak_fark'] = (match.n_flows_toplam - match.ust_olcek_n_flows).abs()
        match['bolum'] = period_of(pd.DatetimeIndex(match.hedef_utc.array))
        for part in ('egitim', 'dogrulama'):
            a = match.loc[match.bolum == part].copy()
            n = len(a)
            good = int((a.mutlak_fark <= EXACT_TOLERANCE).sum()) if n else 0
            totals.append({
                'kurum_id':inst, 'alt_olcek': lower_scale,
                'ust_olcek':higher_scale, 'etiket_kaydirma_birim':offset,
                'dilim':'train' if part == 'egitim' else 'valid',
                'gerekli_alt_slot':necessary,
                'tam_ust_pencere_sayisi_bu_bolum':int((
                    grouped.tam_alt_kapsam &
                    (grouped.grup_utc >= (TRAIN_START if part=='egitim' else TRAIN_END)) &
                    (grouped.grup_utc < (TRAIN_END if part=='egitim' else VALID_END))).sum()),
                'karsilastirilabilir_pencere':n,
                'eslesen_pencere':good,
                'eslesme_yuzde':round(100*good/n, 5) if n else None,
                'medyan_mutlak_fark':float(a.mutlak_fark.median()) if n else None,
                'ortalama_mutlak_fark':float(a.mutlak_fark.mean()) if n else None,
                'p95_mutlak_fark':float(a.mutlak_fark.quantile(.95)) if n else None,
                'en_buyuk_mutlak_fark':float(a.mutlak_fark.max()) if n else None,
                'goreli_toplam_fark_yuzde':(float(100*a.mutlak_fark.sum() /
                    a.ust_olcek_n_flows.abs().sum()) if n and
                    a.ust_olcek_n_flows.abs().sum()>0 else None),
            })
            if n:
                # Durumdan bagimsiz ilk ornekler + en buyuk farklar; rapor sinirli.
                top = pd.concat([a.head(2), a.nlargest(3, 'mutlak_fark')], ignore_index=True)
                top = top.drop_duplicates(subset=['hedef_utc'])
                for _, row in top.iterrows():
                    selected_examples.append({
                        'kurum_id':inst, 'alt_olcek':lower_scale,
                        'ust_olcek':higher_scale,
                        'etiket_kaydirma_birim':offset,
                        'dilim':part,
                        'grup_utc':row.grup_utc.isoformat(),
                        'ust_olcek_etiket':row.hedef_utc.isoformat(),
                        'alt_kayit':int(row.kayit),
                        'alt_n_flows_toplam':float(row.n_flows_toplam),
                        'ust_n_flows':float(row.ust_olcek_n_flows),
                        'mutlak_fark':float(row.mutlak_fark),
                    })
    counts = []
    for part, start, end in [('egitim',TRAIN_START,TRAIN_END),('dogrulama',TRAIN_END,VALID_END)]:
        g = grouped.loc[(grouped.grup_utc >= start)&(grouped.grup_utc < end)]
        counts.append({
            'kurum_id': inst, 'alt_olcek':lower_scale,'ust_olcek':higher_scale,
            'dilim':part,'beklenen_alt_slot':necessary,
            'alt_kayit_bulunan_ust_pencere':int(len(g)),
            'tam_alt_kapsam_ust_pencere':int(g.tam_alt_kapsam.sum()),
            'eksik_yada_tekrarli_alt_kapsam':int((~g.tam_alt_kapsam).sum()),
            'ust_pencere_hic_alt_kayit_yok':int((
                ~pd.DatetimeIndex(higher.loc[
                    (higher.utc >= start)&(higher.utc < end), 'utc'].array
                ).isin(pd.DatetimeIndex(g.grup_utc.array))).sum()),
        })
    return totals, counts


def save_table(rows, name: str, folder: Path):
    f=folder/name
    pd.DataFrame(rows).to_csv(f, sep='\t', index=False, encoding='utf-8-sig')
    print(f'Kaydedildi: {name} | satir: {len(rows)}')


def run():
    demand(ARCHIVE.is_file(), f'CESNET-TimeSeries26 arsivi yok: {ARCHIVE}')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = OUTPUT_ROOT / f'47_02_EK_Gecis_ve_Toplulastirma_{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    print('='*79)
    print('DENEY 47.2 EK | 39 GECIS + 10dk > 1 saat / 1 gun + 1 saat > 1 gun')
    print('MODEL EGITIMI YOK | HAM VERI DEGISTIRME YOK | TEST HEDEFI YOK')
    print('Zamanlar kaydirilmaz; floor() SADECE grup anahtaridir.')
    print('Veri:', ARCHIVE)
    print('Rapor:', out)
    print('Onceden belirlenmis kurumlar:', SAMPLE_INSTITUTIONS)
    print('='*79)

    required = set(TIME_NAMES.values())
    for i in SAMPLE_INSTITUTIONS:
        for r in RESOLUTIONS:
            required.add(f'institutions/agg_{r}/{i}.csv')
    files = {}
    with tarfile.open(ARCHIVE, mode='r|gz') as tar:
        for m in tar:
            if not m.isfile():
                continue
            n = clean_path(m.name)
            if n not in required:
                continue
            f = tar.extractfile(m)
            demand(f is not None, f'Arsiv uyesi acilamadi: {n}')
            with f:
                files[n] = f.read()
            if len(files) % 7 == 0:
                print('Okunan ilgili arsiv uyesi:', len(files), '/', len(required))
            if len(files) == len(required):
                break
    absent=sorted(required-set(files))
    demand(not absent, 'Beklenen kaynaklar bulunamadi: '+', '.join(absent))

    axes={r:parse_axis(files.pop(TIME_NAMES[r]),r) for r in RESOLUTIONS}
    transitions, phases, state = audit_ten_axis(axes['10_minutes'])
    save_table(transitions,'47_02_EK_10dk_39_Siradisi_Gecis.tsv',out)
    save_table(phases,'47_02_EK_10dk_Faz_Dagilimi.tsv',out)
    print('\n=== 10 DAKIKALIK ZAMAN EKSENI ===')
    print(json.dumps(state,ensure_ascii=False,indent=2))
    print('Ilk 12 siradisi gecis:')
    if transitions.empty:
        print('Yok')
    else:
        print(transitions[['sira','onceki_utc','sonraki_utc',
            'ardisik_aralik_saniye','onceki_faz_saniye','sonraki_faz_saniye',
            'tur']].head(12).to_string(index=False))

    quality, scores, coverage, examples=[], [], [], []
    comparisons = (('10_minutes','1_hour'),('10_minutes','1_day'),('1_hour','1_day'))
    for inst in SAMPLE_INSTITUTIONS:
        dat={}
        for r in RESOLUTIONS:
            name=f'institutions/agg_{r}/{inst}.csv'
            dat[r], q = load_series(files.pop(name),axes[r],inst,r)
            quality.append(q)
        for lo,hi in comparisons:
            rows,windows = compare_candidates(dat[lo],dat[hi],lo,hi,inst,examples)
            scores.extend(rows)
            coverage.extend(windows)
        print(f'Kurum {inst}: okuma ve eslestirme adaylari tamamlandi.')

    save_table(quality,'47_02_EK_Ornek_Kurum_Kalite.tsv',out)
    save_table(coverage,'47_02_EK_Alt_Pencere_Kapsami.tsv',out)
    save_table(scores,'47_02_EK_Zaman_Etiketi_Aday_Eslesmeleri.tsv',out)
    save_table(examples,'47_02_EK_Eslesme_Ornekleri.tsv',out)
    summary = (pd.DataFrame(scores).groupby([
        'alt_olcek','ust_olcek','etiket_kaydirma_birim','dilim'], dropna=False)
        .agg(kurum=('kurum_id','nunique'),
             ortak_pencere=('karsilastirilabilir_pencere','sum'),
             eslesen=('eslesen_pencere','sum')).reset_index())
    summary['eslesme_yuzde'] = np.where(summary.ortak_pencere > 0,
        (100 * summary.eslesen / summary.ortak_pencere).round(5),np.nan)
    save_table(summary,'47_02_EK_Toplu_Eslesme_Ozeti.tsv',out)
    print('\n=== KAYDIRMA ADAYLARI / TOPLAM ESLESME ===')
    print(summary.to_string(index=False))

    report = {
        'calisma':'CESNET-TimeSeries26 / 47.2 ek tanisal inceleme',
        'olusturma_utc':datetime.now(timezone.utc).isoformat(),
        'arsiv':str(ARCHIVE),'kurumlar':list(SAMPLE_INSTITUTIONS),
        'egitim_sonu_haric':TRAIN_END.isoformat(),
        'dogrulama_sonu_haric':VALID_END.isoformat(),
        '10dk_eksen_ozeti':state,
        'inceleme_kurallari':[
            'Asil zaman damgalari degistirilmedi; sadece grup anahtarlari floor ile tanimlandi.',
            'Tam pencere: gerekli sayida benzersiz nominal alt zaman dilimi olan ve tum degerleri gecerli pencere.',
            'Yalnizca train ve validation; test hedef kayitlari okunmadi.',
            'Aday etiket kaydirmalari: -1, 0, +1 ust olcek birimi; hicbiri otomatik secilmedi.',
            'Toplulastirma semantigi ve veri kesintileri kesinlesmeden farklar veri bozuklugu kaniti degildir.',
        ],
        'kaynaklar':[
            'https://cesnet.github.io/cesnet-tszoo/cesnet_timeseries26/',
            'https://doi.org/10.1038/s41597-025-04603-x',
        ],
        'durum':'YALNIZ_DENETIM_TAMAMLANDI_MODEL_EGITIMI_YOK_ONAY_BEKLENIYOR',
    }
    (out/'47_02_EK_Yontem_ve_Calistirma_Ozeti.json').write_text(
        json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\n47.2 EK TAMAMLANDI. Model egitimi yok; ham veri ve onceki raporlar korunmustur.')
    print('Cikti klasoru:',out)
    print('Bir sonraki asama icin ARASTIRMACI ONAYI GEREKLIDIR.')


if __name__ == '__main__':
    run()
