# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | DENEY 47.2 -- GUVENLI DUZELTILMIS SURUM

Hedef: '10 dakika zaman damgasi hizali degil' hatasini veri kalitesi
raporuna donusturmek. Hicbir ham timestamp kaydirilmaz/yuvarlanmaz.
Yalnizca train + validation hedefleri/kalitesi raporlanir.
Model egitimi, kurum secimi, hiperparametre secimi, veri doldurma YOK.
Orijinal kurum arsivi ve onceki raporlar degistirilmez.

Colab CPU; Python 3.10+, numpy, pandas.
"""
from __future__ import annotations

import io
import json
import re
import tarfile
from collections import Counter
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
STEP = {
    '10_minutes': pd.Timedelta(minutes=10),
    '1_hour': pd.Timedelta(hours=1),
    '1_day': pd.Timedelta(days=1),
}
SAMPLE_SIZE = 5
NAME_PATTERN = re.compile(
    r'^institutions/(agg_10_minutes|agg_1_hour|agg_1_day)/(\d+)\.csv$'
)


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def normalized(name):
    return name.replace('\\', '/').lstrip('./')


def grid_mask(dates, resolution):
    """Only exact UTC grid labels; never mutates the timestamps."""
    idx = pd.DatetimeIndex(dates)
    if idx.tz is None:
        raise ValueError('UTC timezone is missing')
    return np.asarray(idx.asi8 % STEP[resolution].value == 0, dtype=bool)


def read_time_axis(fp, resolution):
    with fp:
        tbl = pd.read_csv(io.BytesIO(fp.read()), usecols=['id_time', 'time'])
    ids_as_float = pd.to_numeric(tbl['id_time'], errors='coerce')
    good_id = (
        ids_as_float.notna().to_numpy() &
        np.isfinite(ids_as_float.to_numpy(float)) &
        (ids_as_float.to_numpy(float) >= 0) &
        (ids_as_float.to_numpy(float) % 1 == 0)
    )
    require(good_id.all(), f'{resolution}: invalid id_time in reference axis')
    ids = ids_as_float.to_numpy(dtype=np.int64)
    utc = pd.to_datetime(tbl['time'], utc=True, errors='coerce')
    require(utc.notna().all(), f'{resolution}: unparseable UTC timestamp')
    times = pd.DatetimeIndex(utc)
    require(len(set(ids.tolist())) == len(ids), f'{resolution}: duplicate id_time')
    require(times.is_unique and times.is_monotonic_increasing,
            f'{resolution}: duplicate or unsorted times')

    good = grid_mask(times, resolution)
    bad_indices = np.flatnonzero(~good)
    phase_ns = times.asi8 % STEP[resolution].value
    phase_counts = Counter(int(v) for v in phase_ns)
    top_phases = [
        {'phase_saniye': k / 1e9, 'adet': v}
        for k, v in phase_counts.most_common(8)
    ]
    normal_delta = int(np.count_nonzero(np.diff(times.asi8) == STEP[resolution].value))
    unusual_deltas = int(max(0, len(times)-1-normal_delta))
    examples = [
        {'id_time': int(ids[i]), 'utc': times[i].isoformat(),
         'faz_saniye': round(float(phase_ns[i]/1e9), 9)}
        for i in bad_indices[:12]
    ]
    stats = {
        'olcek': resolution,
        'referans_zaman_kaydi': len(times),
        'ilk_utc': times[0].isoformat() if len(times) else None,
        'son_utc': times[-1].isoformat() if len(times) else None,
        'tam_utc_izgarasina_uyan': int(good.sum()),
        'izgara_disi_zaman': int((~good).sum()),
        'izgara_disi_oran_yuzde': round(float((~good).mean()*100), 8) if len(times) else None,
        'normal_ardisik_adim': normal_delta,
        'beklenen_adim_disi_ardisik_fark': unusual_deltas,
        'ilk_12_izgara_disi': examples,
        'en_yaygin_8_faz': top_phases,
    }
    return pd.Series(times.array, index=pd.Index(ids, name='id_time'), name='utc'), stats


def period_axis_counts(axis, resolution):
    idx = pd.DatetimeIndex(axis.array)
    aligned = grid_mask(idx, resolution)
    ans = {}
    for tag, start, stop in (
        ('egitim', TRAIN_START, TRAIN_END),
        ('dogrulama', TRAIN_END, VALID_END),
    ):
        in_period = (idx >= start) & (idx < stop)
        expected = int((stop - start) / STEP[resolution])
        aligned_count = int((in_period & aligned).sum())
        ans[tag+'_takvim_pencere'] = expected
        ans[tag+'_zaman_ekseni_kayit'] = int(in_period.sum())
        ans[tag+'_izgaraya_uygun_zaman_kaydi'] = aligned_count
        ans[tag+'_izgara_disi_zaman_kaydi'] = int((in_period & ~aligned).sum())
        # NOT: Nonaligned records are not silently treated as ordinary missing data.
        ans[tag+'_izgara_kapsam_farki'] = expected - aligned_count
    return ans


def read_institution_series(fp, time_lookup, resolution, inst):
    with fp:
        frame = pd.read_csv(io.BytesIO(fp.read()), usecols=['id_time', 'n_flows'])
    rid = pd.to_numeric(frame['id_time'], errors='coerce')
    raw_ids = rid.to_numpy(dtype=float)
    id_ok = (np.isfinite(raw_ids) & (raw_ids >= 0) & (raw_ids % 1 == 0))
    ids = rid.loc[id_ok].astype(np.int64)
    times = ids.map(time_lookup)
    require(times.notna().all(),
            f'{resolution} institution {inst}: unknown id_time in time axis')
    pre = (times >= TRAIN_START) & (times < VALID_END)
    ids = ids.loc[pre]
    times = times.loc[pre]
    raw = frame.loc[ids.index, 'n_flows']
    values = pd.to_numeric(raw, errors='coerce').to_numpy(dtype=float)
    numeric_good = (
        np.isfinite(values) & (values >= 0) &
        np.isclose(values, np.round(values), rtol=0, atol=1e-6)
    )
    duplicate = ids.duplicated(keep=False).to_numpy()
    keep = numeric_good & ~duplicate
    times_good = pd.DatetimeIndex(times.loc[keep].array)
    vgood = values[keep]
    aligned = grid_mask(times_good, resolution)
    qc = {
        'kurum_id': inst, 'olcek': resolution,
        'tum_dosyada_gecersiz_id_time': int((~id_ok).sum()),
        'train_valid_yinelenen_id': int(duplicate.sum()),
        'train_valid_gecersiz_n_flows': int((~numeric_good).sum()),
        'train_valid_sifir_n_flows': int(np.count_nonzero(vgood == 0)),
        'train_gecerli_kayit': int(np.count_nonzero(times_good < TRAIN_END)),
        'valid_gecerli_kayit': int(np.count_nonzero(times_good >= TRAIN_END)),
        'train_valid_izgara_disi_kayit': int(np.count_nonzero(~aligned)),
    }
    return pd.DataFrame({'utc': times_good, 'n_flows': vgood}), qc


def compare_exact_windows(ten, target, resolution):
    """Compare 10min sums to native hourly/daily counters WITHOUT shifting/rounding.

    A window qualifies only if every required 10-minute UTC label exists,
    all belong to the exact UTC grid and no extra off-grid label is in it.
    """
    assert resolution in ('1_hour', '1_day')
    n_required = 6 if resolution == '1_hour' else 144
    alias = 'h' if resolution == '1_hour' else 'D'
    if ten.empty or target.empty:
        return {'olcek': resolution, 'durum': 'HIC_VERI_YOK',
                'tam_pencere': 0, 'eslesen': 0, 'farkli': 0,
                'maksimum_mutlak_fark': None, 'uygunluk_disina_cikan_alt_pencere': 0}

    t_all = pd.DatetimeIndex(ten['utc'])
    is_legal = grid_mask(t_all, '10_minutes')
    ten2 = ten.copy()
    ten2['grup'] = t_all.floor(alias)
    total_count = ten2.groupby('grup').size()
    valid_ten = ten2.loc[is_legal].copy()
    agg = valid_ten.groupby('grup')['n_flows'].agg(['sum', 'size'])
    complete = agg.loc[(agg['size'] == n_required) &
                       (total_count.reindex(agg.index, fill_value=0) == n_required), 'sum']
    # A completed full grid interval already contains n_required DISTINCT time labels:
    # the master axis has unique UTC labels.
    target2 = target.copy()
    target2 = target2.loc[grid_mask(target2['utc'], resolution)]
    target2 = target2.set_index('utc')['n_flows']
    joined = pd.concat([complete.rename('ten_sum'),
                        target2.rename('native')], axis=1, join='inner').dropna()
    discarded = int((~is_legal).sum())
    if joined.empty:
        return {'olcek': resolution,
                'durum': 'ESLESEN_EKSIKSIZ_PENCERE_YOK',
                'tam_pencere': 0, 'eslesen': 0, 'farkli': 0,
                'maksimum_mutlak_fark': None,
                'uygunluk_disina_cikan_alt_pencere': discarded}
    diff = (joined['ten_sum'] - joined['native']).abs()
    return {'olcek': resolution, 'durum': 'KARSILASTIRILDI',
            'tam_pencere': int(len(diff)),
            'eslesen': int((diff <= 1e-6).sum()),
            'farkli': int((diff > 1e-6).sum()),
            'maksimum_mutlak_fark': float(diff.max()),
            'uygunluk_disina_cikan_alt_pencere': discarded}


def save_tsv(rows, filename, folder):
    dest = folder / filename
    pd.DataFrame(rows).to_csv(dest, sep='\t', index=False, encoding='utf-8-sig')
    print(f'Kaydedildi: {filename} | satir: {len(rows)}')


def main():
    require(ARCHIVE.is_file(), f'CESNET arsivi bulunamadi: {ARCHIVE}')
    out = REPORT_ROOT / ('47_02_DUZELTILMIS_'+
            datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True, exist_ok=False)
    print('='*79)
    print('DENEY 47.2 -- 10dk / 1saat / 1gun | GUVENLI IZGARA DENETIMI')
    print('Model egitimi YOK | Test hedefi YOK | Zamanlari yuvarlama/kaydirma YOK')
    print('Arsiv:', ARCHIVE)
    print('Cikti:', out)
    print('='*79)

    files = {r: set() for r in RESOLUTIONS}
    axes = {}
    axis_diagnostics = {}
    # Pass 1: names and time lookup tables.
    with tarfile.open(ARCHIVE, 'r|gz') as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = normalized(member.name)
            m = NAME_PATTERN.fullmatch(name)
            if m:
                r = m.group(1).removeprefix('agg_')
                files[r].add(int(m.group(2)))
            for r in RESOLUTIONS:
                if name == f'institutions/times/times_{r}.csv':
                    axes[r], axis_diagnostics[r] = read_time_axis(
                        tar.extractfile(member), r)
                    s = axis_diagnostics[r]
                    print(f'Zaman ekseni: {r} | toplam={s["referans_zaman_kaydi"]:,}'
                          f' | ızgara-dışı={s["izgara_disi_zaman"]:,}'
                          f' | sıra/adım sapması={s["beklenen_adim_disi_ardisik_fark"]:,}')
                    if s['izgara_disi_zaman']:
                        print('  Ilk hizalama ornekleri:', s['ilk_12_izgara_disi'][:5])
                        print('  En yaygin fazlar (saniye):', s['en_yaygin_8_faz'][:5])
    require(len(axes) == 3,
            'Eksik zaman referans tablosu: '+str(set(RESOLUTIONS)-set(axes)))
    all_ids = sorted(set().union(*files.values()))
    common = sorted(set.intersection(*(files[r] for r in RESOLUTIONS)))
    require(common, 'Uc ayri olcekte ortak kurum bulunamadi')
    sample = common[:SAMPLE_SIZE]
    print('Kurum dosya sayilari:', {k: len(v) for k,v in files.items()})
    print('Uc olcekte ortak kurum sayisi:', len(common))
    print('Ilk 5 ornek kurum:', sample)

    axis_rows=[]
    for r in RESOLUTIONS:
        s=axis_diagnostics[r]
        axis_rows.append({k: v for k,v in s.items()
                          if k not in ('ilk_12_izgara_disi','en_yaygin_8_faz')} |
                         period_axis_counts(axes[r],r))
    inventory=[{'kurum_id': i, **{'var_'+r: int(i in files[r]) for r in RESOLUTIONS},
                'ortak_uc_olcek': int(i in common)} for i in all_ids]
    save_tsv(axis_rows, '47_02_Zaman_Ekseni_Kapsami.tsv', out)
    save_tsv(inventory, '47_02_Kurum_Olcek_Dosya_Envanteri.tsv', out)
    (out/'47_02_Tam_Zaman_Hizalama_Tanisi.json').write_text(
        json.dumps(axis_diagnostics, ensure_ascii=False, indent=2), encoding='utf-8')

    # Pass 2: institution train and validation data only.
    metrics=[]
    sample_data={}
    with tarfile.open(ARCHIVE, 'r|gz') as tar:
        for member in tar:
            if not member.isfile():
                continue
            m=NAME_PATTERN.fullmatch(normalized(member.name))
            if not m:
                continue
            r=m.group(1).removeprefix('agg_')
            inst=int(m.group(2))
            data, row=read_institution_series(tar.extractfile(member),axes[r],r,inst)
            metrics.append(row)
            if inst in sample:
                sample_data[(inst,r)]=data
            if len(metrics)%250==0:
                print('Kurum-olcek dosyasi incelendi:', len(metrics))
    save_tsv(metrics, '47_02_Kurum_Bazli_Kapsam_ve_Kalite.tsv', out)
    comparisons=[]
    for i in sample:
        ten = sample_data.get((i, '10_minutes'))
        if ten is None:
            continue
        for r in ('1_hour','1_day'):
            higher=sample_data.get((i,r))
            if higher is None:
                comparisons.append({'kurum_id': i,'olcek':r,'durum':'DOSYA_YOK'})
            else:
                comparisons.append({'kurum_id':i,
                                    **compare_exact_windows(ten,higher,r)})
    save_tsv(comparisons,'47_02_Ornek_Kurumlarda_Toplulastirma_Eslemesi.tsv',out)

    report={
        'asama':'47.2', 'surum':'Duzeltilmis güvenli hizalama tanisi',
        'olusturulma_utc':datetime.now(timezone.utc).isoformat(),
        'arsiv':str(ARCHIVE),'arsiv_boyut_bayt':ARCHIVE.stat().st_size,
        'kurum_dosyalari':{k:len(v) for k,v in files.items()},
        'uc_olcekte_ortak_kurum':len(common), 'ornek_kurum_idleri':sample,
        'hizalama_ozetleri':axis_diagnostics,
        'ana_kisitlar':[
          'Zaman referans eksenindeki bir sapma otomatik düzeltme değildir.',
          'Tüm timestamp değerleri orijinal biçiminde korundu.',
          '10dk toplama kontrolünde yalnız tam ve doğru UTC grid etiketli pencereler kullanıldı.',
          'Hizalama farklarının sebebi ve etiket semantiği araştırmacı onayı olmadan yorumlanamaz.',
          'Test dönemindeki hedef n_flows değerleri hesaplanmadı.',
          'Bu aşama kurum seçimi ya da model eğitim izni vermez.'
        ]
    }
    (out/'47_02_Denetim_ve_Sinirlilik_Raporu.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2),encoding='utf-8')
    print('\n=== ZAMAN IZGARASI VE KAPSAMA ===')
    disp=['olcek','referans_zaman_kaydi','izgara_disi_zaman',
          'beklenen_adim_disi_ardisik_fark','egitim_izgaraya_uygun_zaman_kaydi',
          'dogrulama_izgaraya_uygun_zaman_kaydi']
    print(pd.DataFrame(axis_rows)[disp].to_string(index=False))
    print('\n=== KURUM MEDYANLARI ===')
    frame=pd.DataFrame(metrics)
    print(frame.groupby('olcek')[['train_gecerli_kayit','valid_gecerli_kayit',
                                 'train_valid_izgara_disi_kayit']].median().to_string())
    print('\n=== 5 ORNEK KURUM / YALNIZ TAM UTC PENCERELERI ===')
    print(pd.DataFrame(comparisons).to_string(index=False))
    print('\n47.2 RAPORLANDI. MODEL EGITIMI YOK. ARASTIRMACI ONAYI GEREKIYOR.')
    print('Rapor klasoru:',out)


if __name__=='__main__':
    main()
