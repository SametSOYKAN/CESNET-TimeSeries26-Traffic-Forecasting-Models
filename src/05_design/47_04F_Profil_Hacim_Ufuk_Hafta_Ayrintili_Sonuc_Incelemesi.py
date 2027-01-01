# -*- coding: utf-8 -*-
"""CESNET-TimeSeries26 | Deney 47.4F: 47.4E dort ayrintili tablonun denetimi.

Sadece mevcut 47.4E ciktilarini okur; ham CESNET, validation/test hedefleri
ve model checkpoint'leri acilmaz. Yeni model egitimi YOK, GPU GEREKMEZ.

Kaynak:
47_04E_Trafik_Profili_Karsilastirma.tsv
47_04E_Egitim_Hacmi_Dortlugu_Karsilastirma.tsv
47_04E_Gun_1_7_Ufuk_Hatalari.tsv
47_04E_Takvim_Haftalarina_Gore_Hatalar.tsv

Opsiyonel: CESNET47F_E_DIR = tam 47.4E klasoru; CESNET47_REPORT_ROOT.
Arac 47.4E'nin gercek degerlerini ayrintili tabloya ve Markdown rapora aktarir.
Profil ve hacim tablolari makro; ufuk/hafta tablolari eslesik toplu hata
olcutleri icerir. Hacimler karsilastirilmadan 'kazanan' ilan edilmez.
"""
from __future__ import annotations
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path('/content/drive/MyDrive/Colab Notebooks/03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi')
OUT_ROOT = Path(os.environ.get('CESNET47_REPORT_ROOT', str(ROOT)))
FILES = {
    'prof': '47_04E_Trafik_Profili_Karsilastirma.tsv',
    'hacim': '47_04E_Egitim_Hacmi_Dortlugu_Karsilastirma.tsv',
    'ufuk': '47_04E_Gun_1_7_Ufuk_Hatalari.tsv',
    'hafta': '47_04E_Takvim_Haftalarina_Gore_Hatalar.tsv',
}
MODELS = ('Naive_7', 'Ridge', 'LSTM', 'GRU')
HED = ('GUN', 'HAFTA')


def require(ok, message):
    if not bool(ok):
        raise RuntimeError('47.4F veri denetimi: ' + str(message))


def find_source():
    source = os.environ.get('CESNET47F_E_DIR')
    if source:
        p = Path(source)
        require(p.is_dir(), f'Kaynak 47.4E klasoru bulunamadi: {p}')
        require(all((p / name).is_file() for name in FILES.values()),
                'Kaynak klasorde dort TSV tam degil: ' + str(p))
        return p
    dirs = sorted((p for p in OUT_ROOT.glob('47_04E_ESLESIK_PROFIL_UFUK_DENETIMI_*')
                   if p.is_dir() and all((p / n).is_file() for n in FILES.values())),
                  reverse=True)
    require(dirs, '47.4E sonuclari bulunamadi. CESNET47F_E_DIR belirtin.')
    return dirs[0]


def load(name, cols, expected):
    p = source_dir / FILES[name]
    df = pd.read_csv(p, sep='\t', encoding='utf-8-sig')
    missing = sorted(set(cols).difference(df.columns))
    require(not missing, f'{p.name} eksik sutunlar: {missing}')
    require(len(df) == expected, f'{p.name}: beklenen {expected}, gorulen {len(df)}')
    require(not df.isna().all(axis=1).any(), f'{p.name}: tamamen bos kayit')
    require(df['model'].astype(str).isin(MODELS).all(), f'{p.name}: model etiketi hatasi')
    return df


def audit_group(df, keys, target_col='hedef', count_expected=4):
    require(not df.duplicated(keys + ['model']).any(),
            f'{keys}: yinelenen model grubu')
    for _, group in df.groupby(keys, dropna=False, observed=True):
        require(set(group.model) == set(MODELS) and len(group) == count_expected,
                f'{keys}: eksik/fazla model satiri')
    if target_col in df:
        require(set(df[target_col].astype(str)) == set(HED),
                f'{keys}: hedef GUN/HAFTA eksik')


def number(s, digits=4):
    if pd.isna(s):
        return 'Tanimlanamadi'
    if isinstance(s, (int, np.integer)):
        return f'{s:,}'.replace(',', '.')
    return f'{float(s):,.{digits}f}'.replace(',', 'X').replace('.', ',').replace('X', '.')


def md_table(df, columns=None, fmt=None):
    cols = list(columns if columns else df.columns)
    fmt = fmt or {}
    def fmt_val(col, v):
        if pd.isna(v):
            return '—'
        if col in fmt:
            return number(v, fmt[col])
        if isinstance(v, (float, np.floating)):
            return number(v, 3)
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        return str(v).replace('|', '/')
    lines = ['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join(['---']*len(cols)) + ' |']
    for rec in df[cols].itertuples(index=False, name=None):
        lines.append('| ' + ' | '.join(fmt_val(c, v) for c, v in zip(cols, rec)) + ' |')
    return '\n'.join(lines)


def winner(group, metric):
    g = group[['model', metric]].dropna()
    if g.empty:
        return 'Tanimlanamadi'
    best = g[metric].min()
    same = np.isclose(g[metric].to_numpy(dtype=float), best, atol=1e-10, rtol=1e-10)
    return ', '.join(g.loc[same, 'model'])


def relative_improvement(baseline, candidate):
    if not np.isfinite(baseline) or baseline <= 0 or not np.isfinite(candidate):
        return np.nan
    return 100 * (baseline - candidate) / baseline


def run():
    global source_dir
    source_dir = find_source()
    print('=' * 86)
    print('CESNET TS26 | 47.4F | 47.4E AYRINTILI PROFIL/HACIM/UFUK/HAFTA INCELEMESI')
    print('Sadece var olan TSV dosyalari | CPU | Hicbir model egitilmez')
    print('Kaynak:', source_dir)
    print('=' * 86)

    profile = load('prof', ['profil', 'hedef', 'model', 'n_kurum', 'makro_MAE',
                            'medyan_MAE', 'medyan_SMAPE', 'medyan_MASE'], 24)
    hacim = load('hacim', ['egitim_hacim_dortlugu', 'hedef', 'model', 'n_kurum',
                           'makro_MAE', 'medyan_MAE', 'medyan_SMAPE', 'medyan_MASE'], 32)
    ufuk = load('ufuk', ['gun_ileri', 'model', 'n_kurum_hafta', 'toplu_MAE',
                         'medyan_tekil_AE', 'toplu_SMAPE_yuzde'], 28)
    hafta = load('hafta', ['hedef', 'tau_utc', 'model', 'n_kurum', 'n_hedef',
                           'toplu_MAE', 'medyan_tekil_AE'], 64)

    audit_group(profile, ['profil', 'hedef'])
    audit_group(hacim, ['egitim_hacim_dortlugu', 'hedef'])
    audit_group(ufuk, ['gun_ileri'], target_col='')
    audit_group(hafta, ['hedef', 'tau_utc'])
    require(ufuk.gun_ileri.astype(int).between(1, 7).all() and
            set(ufuk.gun_ileri.astype(int)) == set(range(1, 8)), 'Ufuk 1..7 bozuk')
    require(ufuk.groupby('gun_ileri').n_kurum_hafta.nunique().eq(1).all(),
            'Ufuk basina model hedef sayisi farkli')
    require(ufuk.groupby('gun_ileri').n_kurum_hafta.first().eq(1484).all(),
            '47.4E ortak 1.484 kurum-hafta eslesmesi bozuk')
    hafta['tau_utc'] = pd.to_datetime(hafta['tau_utc'], utc=True, errors='raise')
    require(hafta.tau_utc.nunique() == 8, 'Beklenen 8 ortak takvim haftasi bulunamadi')
    require((hafta.tau_utc.dt.weekday == 0).all() and
            (hafta.tau_utc.dt.hour == 0).all() and
            (hafta.tau_utc.dt.minute == 0).all(),
            'Tau Pazartesi 00:00 UTC degil')
    for (target, tau), g in hafta.groupby(['hedef', 'tau_utc']):
        require(g.n_kurum.nunique() == 1 and g.n_hedef.nunique() == 1,
                f'{target} {tau}: modeller eslesik degil')
        weeks = int(g.n_kurum.iloc[0])
        require(int(g.n_hedef.iloc[0]) == weeks * (7 if target == 'GUN' else 1),
                'Haftalik kayit hedef sayisi aykiri')
    sumweeks = hafta[hafta.model == 'Naive_7'].query("hedef == 'HAFTA'").n_kurum.sum()
    require(sumweeks == 1484, f'Hafta toplam kurum-hafta 1484 degil: {sumweeks}')
    require(hacim.egitim_hacim_dortlugu.nunique() == 4, 'Hacim dortlugu tam degil')
    require(hacim.groupby(['hedef', 'model']).n_kurum.sum().eq(255).all(),
            'Hacim dortluklerinde degerlendirilen kurum sayisi 255 degil')
    for df, col in [(profile, 'profil'), (hacim, 'egitim_hacim_dortlugu')]:
        require(df.n_kurum.gt(0).all() and df.n_kurum.le(255).all(),
                f'{col}: gecersiz kurum sayisi')
        require(df.groupby([col, 'hedef']).n_kurum.nunique().eq(1).all(),
                f'{col}: modeller farkli kurum gruplari ile karsilastiriliyor')
    for name, df, measures in [
        ('prof', profile, ['makro_MAE', 'medyan_MAE', 'medyan_SMAPE', 'medyan_MASE']),
        ('hacim', hacim, ['makro_MAE', 'medyan_MAE', 'medyan_SMAPE', 'medyan_MASE']),
        ('ufuk', ufuk, ['toplu_MAE', 'medyan_tekil_AE', 'toplu_SMAPE_yuzde']),
        ('hafta', hafta, ['toplu_MAE', 'medyan_tekil_AE'])]:
        require(all((pd.to_numeric(df[m], errors='coerce').dropna() >= 0).all() for m in measures),
                f'{name}: negatif hata olcutu')

    out = OUT_ROOT / ('47_04F_PROFIL_HACIM_UFUK_HAFTA_INCELEME_' +
                      datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    out.mkdir(parents=True, exist_ok=False)
    report = [
        '# CESNET-TimeSeries26 | Deney 47.4F — 47.4E ayrintili sonuc incelemesi',
        '',
        f'Kaynak dizin: `{source_dir}`',
        '',
        '## Protokol ve sinirlar',
        '',
        '- Yalnizca 47.4E deneyinin daha once hesaplanmis dort TSV ciktisi okundu.',
        '- 1_day zaman olcegi; 255 kurum, 1.484 kurum-hafta, 8 ortak UTC takvim haftasi.',
        '- Yerel Ridge: ozyinelemeli; global LSTM/GRU: dogrudan yedi gun. Mimari ve strateji karisik etkendir.',
        '- Profiller birbirini dislamaz; farkli profil satirlari toplanarak kurum sayisi bulunamaz.',
        '- Hacim dortlukleri sadece egitim verisindeki kurum hacminden tanimlanmistir.',
        '- Grup makro MAE, kurum bazindaki MAE aritmetik ortalamasidir; toplu MAE ayni sey degildir.',
        '- Sekiz ortak hafta ve korelasyonlu kurum etkileri nedeniyle resmî istatistiksel anlamlilik testi yoktur.',
        '- Resmî dogrulama ve tarihsel test hedefleri yeniden okunmadi; yeni model egitilmedi.',
        '- Bu rapor betimsel incelemedir, bagimsiz kor test veya nedensel ustunluk kaniti degildir.',
        '',
    ]
    profw = []
    for (flag, hedef), g in profile.groupby(['profil', 'hedef'], sort=True):
        profw.append({'profil': flag, 'hedef': hedef, 'n_kurum': int(g.n_kurum.iloc[0]),
                      'en_dusuk_makro_MAE': winner(g, 'makro_MAE'),
                      'en_dusuk_medyan_MASE': winner(g, 'medyan_MASE')})
    profw = pd.DataFrame(profw)
    report += ['## 1. Trafik profilleri — gercek olcumler', '',
               md_table(profile.sort_values(['profil','hedef','model']),
                        ['profil','hedef','model','n_kurum','makro_MAE',
                         'medyan_MAE','medyan_SMAPE','medyan_MASE'],
                        {'makro_MAE':2,'medyan_MAE':2,'medyan_SMAPE':3,'medyan_MASE':4}),
               '', '### Profil-olcut bazinda en dusuk hata', '',
               md_table(profw), '',
               'Uyari: Ilk tabloda olmayan profil bayraklari, gozlenen 255 kurum arasinda uygun altgrup satiri olmamasini gosterebilir; 270 kurumun tam kohortu ile karistirilmaz.', '']

    volw = []
    for (q, hedef), g in hacim.groupby(['egitim_hacim_dortlugu', 'hedef'], sort=True):
        volw.append({'egitim_hacim_dortlugu': q, 'hedef': hedef,
                     'n_kurum': int(g.n_kurum.iloc[0]),
                     'en_dusuk_makro_MAE': winner(g,'makro_MAE'),
                     'en_dusuk_medyan_MASE': winner(g,'medyan_MASE')})
    volw = pd.DataFrame(volw)
    report += ['## 2. Egitim hacmi dortlukleri — gercek olcumler', '',
               md_table(hacim.sort_values(['egitim_hacim_dortlugu', 'hedef', 'model']),
                        ['egitim_hacim_dortlugu','hedef','model','n_kurum','makro_MAE',
                         'medyan_MAE','medyan_SMAPE','medyan_MASE'],
                        {'makro_MAE':2,'medyan_MAE':2,'medyan_SMAPE':3,'medyan_MASE':4}),
               '', '### Hacim-olcut bazinda en dusuk hata', '',
               md_table(volw), '',
               'Hacim etkisi ile model mimarisi etkisi nedensel olarak ayristirilmamistir.', '']

    daily = ufuk.pivot(index='gun_ileri', columns='model', values='toplu_MAE').reset_index()
    daily = daily[['gun_ileri', *MODELS]]
    naive = daily['Naive_7'].to_numpy(dtype=float)
    improvements = pd.DataFrame({'gun_ileri': daily.gun_ileri.astype(int)})
    for m in ('Ridge','LSTM','GRU'):
        improvements[m + '_Naive_gore_MAE_iyilesme_yuzde'] = [
            relative_improvement(a,b) for a,b in zip(naive, daily[m].to_numpy(dtype=float))]
    horizon_best = []
    for h,g in ufuk.groupby('gun_ileri'):
        horizon_best.append({'gun_ileri': int(h),
                             'en_dusuk_toplu_MAE': winner(g,'toplu_MAE'),
                             'en_dusuk_toplu_SMAPE': winner(g,'toplu_SMAPE_yuzde')})
    horizon_best = pd.DataFrame(horizon_best)
    report += ['## 3. Gun 1–7 ufuk etkisi', '', '### Gercek toplu MAE degerleri', '',
               md_table(daily, ['gun_ileri', *MODELS], dict.fromkeys(MODELS, 2)),
               '', '### Naive-7 ye gore toplu MAE goreli farki (%)', '',
               md_table(improvements, fmt={c:2 for c in improvements if c!='gun_ileri'}),
               '', '### Ufuk bazinda en dusuk hata', '', md_table(horizon_best), '',
               'Pozitif iyilesme, Naive-7 den daha dusuk toplu MAE demektir. Bunlar eslesik kurum-hafta hedeflerinde hesaplanmistir.', '']

    weekcount = hafta.query("hedef == 'HAFTA' and model == 'Naive_7'")[['tau_utc','n_kurum']].copy()
    weekcount['tau_utc'] = weekcount.tau_utc.dt.strftime('%Y-%m-%d')
    report += ['## 4. Ortak takvim haftalari', '',
               '### Haftalara gore ortak kurum sayisi', '', md_table(weekcount), '']
    weekw = []
    for (h, t), g in hafta.groupby(['hedef', 'tau_utc'], sort=True):
        weekw.append({'hedef':h,'tau_utc':t.strftime('%Y-%m-%d'),
                      'n_kurum':int(g.n_kurum.iloc[0]),
                      'en_dusuk_toplu_MAE':winner(g,'toplu_MAE')})
    weekw = pd.DataFrame(weekw)
    report += ['### Her takvim haftasinda en dusuk toplu MAE', '', md_table(weekw), '']
    for target in HED:
        weekly = hafta.loc[hafta.hedef == target].copy()
        weekly['tau_utc'] = weekly.tau_utc.dt.strftime('%Y-%m-%d')
        piv = weekly.pivot(index='tau_utc',columns='model',values='toplu_MAE').reset_index()
        piv = piv[['tau_utc', *MODELS]]
        report += [f'### {target} — haftalik kirilimda toplu MAE', '',
                   md_table(piv, fmt={c:2 for c in MODELS}), '']

    report += ['## 5. Juriye sunulabilecek sinirli yorum', '',
               '1. Profil/hacim ufuk tablolari kurumlar arasinda heterojen tahmin hatalarini betimlemek icindir. Bir profil alt grubunun en dusuk hata modeli, tum veride en iyi model olarak ilan edilmez.',
               '2. Haftalik model karsilastirmasi yalnizca 8 takvim haftasina dayanir; kurumlar ortak olaylardan etkilenebilir. Guven araliklari veya istatistiksel test yapilmamistir.',
               '3. Karistirici etken: Ridge yerel ve recursive, global LSTM/GRU direct7. Bu deney farki sadece global/yerel ogrenmeye atfetmez.',
               '4. Profiller egitimden onceden tanimlandigindan dogrulama hatasina gore secim sizintisi olusmaz; ancak esikler keyfi baslangic esikleridir ve profil gruplari ortusebilir.',
               '5. 47.4E de dogrulama sonuclari zaten gorulmustur; tarihsel testin onceden incelenmis olmasi yeni bir kor bagimsiz test iddiasini dislar.',
               '', '## Kaynaklar / bilimsel dayanak', '',
               '- Hyndman, R. J. ve Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting, 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001',
               '- Montero-Manso, P. ve Hyndman, R. J. (2021). Principles and algorithms for forecasting groups of time series: Locality and globality. International Journal of Forecasting, 37(4), 1632–1653. https://doi.org/10.1016/j.ijforecast.2021.03.004',
               '- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. International Journal of Forecasting, 16(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0', '']

    text = '\n'.join(report)
    path = out / '47_04F_Ayrintili_Bilimsel_Betimsel_Sonuc_Incelemesi.md'
    path.write_text(text, encoding='utf-8')
    records = {'kaynak_47_04E': str(source_dir), 'modeller': list(MODELS),
               'olcek': '1_day', 'hedefler': list(HED), 'kurum': 255,
               'kurum_hafta': 1484, 'takvim_hafta': 8,
               'TSV_satirlari': {k: int(v) for k,v in zip(FILES.keys(),(len(profile),len(hacim),len(ufuk),len(hafta)))},
               'test_okunmadi': True, 'model_egitilmedi': True,
               'kayip_onem_testi_yapilmadi': True}
    (out / '47_04F_Protokol_ve_Denetim.json').write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')

    print('\n--- TRAFIK PROFILLERI: EN DUSUK HATA ---')
    print(profw.to_string(index=False))
    print('\n--- EGITIM HACMI DORTLUKLERI: EN DUSUK HATA ---')
    print(volw.to_string(index=False))
    print('\n--- GUN 1-7: TOPLU MAE ---')
    print(daily.to_string(index=False))
    print('\n--- GUN 1-7: NAIVE-7 YE GORE TOPLU MAE IYILESMESI (%) ---')
    print(improvements.to_string(index=False))
    print('\n--- TAKVIM HAFTASI: KURUM SAYILARI ---')
    print(weekcount.to_string(index=False))
    print('\n--- HAFTAYA GORE EN DUSUK TOPLU MAE ---')
    print(weekw.to_string(index=False))
    print('\n' + '='*86)
    print('DORT TSV BOYUTU:', {k: int(v) for k,v in records['TSV_satirlari'].items()})
    print('Ayrintili Markdown raporu:', path)
    print('Cikti dizini:', out)
    print('BITTI: GPU gerekmez, model egitilmez. 47.4B/47.4D/47.4E degistirilmedi.')


if __name__ == '__main__':
    run()
