# -*- coding: utf-8 -*-
"""41. asama: CESNET-TimeSeries26 model/yontem tekrarlanabilirlik denetimi.

SADECE KAYITLI KAYNAK KODLARI, 38 KILITLI PROTOKOLU VE 39 ORTAM KAYDINI OKUR.
- Model egitmez; 39. asamanin ham test verisini acmaz.
- 11 orijinal 39_Test_* dosyasina dokunmaz; istege gore SHA256 dosya ozeti alir.
- Python/sklearn surumlerini gecmis testin METADATA DOSYASINDAN okur.
- Kaynak dosyalarin simdiki haliyle testte calistirilmis hali ayni olmayabilir;
  eksiksiz calistirma kaynagi hash'i 39. asamada kaydedilmediyse bunu ACIKCA belirtir.
- 41_* ciktilari haricinde hicbir dosya olusturmaz veya degistirmez.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get('CESNET_ROOT', '/content/drive/MyDrive/Colab Notebooks'))
CODES = ROOT / '06_Python_Kodları'
OUT = ROOT / '03_Deneyler'
PROTO_NAME = '38_Bagimsiz_Test_Oncesi_Kilitli_Protokol'
TEST_METADATA = OUT / '39_Test_Kilitli_Protokol_ve_Ortam.json'
EXPECTED_PROTO_HASH = '206a76ac481a632d4e781743390849208b486fd84d47df3817578875866abe9f'
EXPECTED_HGB = {
    'loss': 'squared_error', 'learning_rate': 0.06,
    'max_iter': 100, 'max_leaf_nodes': 15, 'max_depth': 5,
    'min_samples_leaf': 50, 'l2_regularization': 1.0,
    'early_stopping': False, 'random_state': 42,
}
EXPECTED_RIDGE = {'alpha': 1.0, 'fit_intercept': True, 'solver': 'svd'}
EXPECTED_LAGS = [1, 24, 168]
SOURCE_NAMES = {
    26: '26_Ilk_Tahmin_Baseline_Egitim_Dogrulama.py',
    28: '28_Ridge_Son_Saat_Haftalik_Kararlilik.py',
    29: '29_Gecmis_Hata_Tetiklemeli_Yeniden_Egitim_Pilotu.py',
    30: '30_Model_Yasi_Performans_Kaybi_ve_Aylik_Yeniden_Egitim.py',
    34: '34_Ridge_ve_Gradient_Boosting_Zamansal_Genelleme_Pilotu.py',
    35: '35_Ridge_ve_Gradient_Boosting_276_Kurum_Karsilastirmasi.py',
    36: '36_HGB_Sabit_ve_Aylik_Yeniden_Egitim_276_Kurum.py',
    39: '39_Dort_Strateji_Bagimsiz_Kronolojik_Test.py',
}
DATE_FIELDS = (
    'START', 'TRAIN_END', 'TEST_START', 'TEST_CUTOFF',
    'FIRST_CUTOFF', 'INITIAL_CUTOFF', 'INITIAL', 'TEST_END',
    'DATA_START', 'FIRST_YEAR_END',
)


def locate(name: str) -> Path | None:
    for folder in (CODES, ROOT):
        p = folder / name
        if p.is_file():
            return p
    return None


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def eval_static(node: ast.AST, constants: dict):
    """Only AST literals, simple constant references and dict(...) are accepted."""
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'dict':
        if node.args:
            return None
        return {k.arg: eval_static(k.value, constants) for k in node.keywords}
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'Timestamp':
        if node.args:
            return eval_static(node.args[0], constants)
    try:
        return ast.literal_eval(node)
    except (TypeError, ValueError, SyntaxError, MemoryError, RecursionError):
        return None


def static_scan(p: Path) -> dict:
    tree = ast.parse(p.read_text(encoding='utf-8-sig'), filename=str(p))
    constants: dict = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            value = eval_static(node.value, constants)
            for target in node.targets:
                if isinstance(target, ast.Name) and value is not None:
                    constants[target.id] = value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
            value = eval_static(node.value, constants)
            if value is not None:
                constants[node.target.id] = value
    ridge_calls: list[dict] = []
    hgb_calls = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else ''
        if name == 'Ridge':
            ridge_calls.append({k.arg: eval_static(k.value, constants) for k in node.keywords if k.arg})
        elif name == 'HistGradientBoostingRegressor':
            hgb_calls += 1
    return {
        'constants': constants,
        'ridge_calls': ridge_calls,
        'hgb_calls': hgb_calls,
        'hgb_params': constants.get('HGB_PARAMS'),
        'lags': constants.get('LAGS'),
        'dates': {k: constants[k] for k in DATE_FIELDS if k in constants},
    }


def stop(message: str):
    raise RuntimeError('41. ASAMA DENETIM DURDURULDU: ' + message)


def same_number(a, b) -> bool:
    return a == b or (isinstance(a, (int, float)) and isinstance(b, (int, float))
                      and abs(float(a)-float(b)) < 1e-12)


def check_exact_dict(actual: dict, expected: dict, label: str, problems: list):
    if not isinstance(actual, dict) or set(actual) != set(expected) or not all(
        same_number(actual.get(k), v) for k, v in expected.items()
    ):
        problems.append(f'{label}: beklenen parametreler ile farkli; GERCEK={actual!r}')


def write_table(name: str, frame: pd.DataFrame):
    path = OUT / name
    # Independent test is immutable; stage 41 only writes stage-41 files.
    if not name.startswith('41_'):
        stop('Yazilacak dosyanin adi 41_ ile baslamiyor')
    frame.to_csv(path, sep='\t', index=False, encoding='utf-8-sig')
    print('Kaydedildi:', path, '| satir:', len(frame))


print('=' * 84)
print('41 - MODEL PARAMETRELERI VE TEKRARLANABILIRLIK DENETIMI')
print('SADECE KOD / METADATA / HASH; MODEL EGITIMI YOK; TEST TEKRARI YOK; CPU')
print('=' * 84)

if not OUT.is_dir():
    stop(f'Kayıt klasörü bulunamadı: {OUT}')
if not TEST_METADATA.is_file():
    stop(f'39. asamanin TARIHSEL ortam kaydi bulunamadi: {TEST_METADATA}')

md = locate(PROTO_NAME + '.md')
lock_json = locate(PROTO_NAME + '.json')
if md is None or lock_json is None:
    stop('38. asamanin MD ve JSON kilitli protokolleri eksik')
locked = json.loads(lock_json.read_text(encoding='utf-8-sig'))
current_protocol_hash = sha256(md)
if current_protocol_hash != EXPECTED_PROTO_HASH or locked.get('sha256') != EXPECTED_PROTO_HASH:
    stop('38 protokolu SHA-256 sabitiyle uyusmuyor; dosyalari DEGISTIRMEYIN')

meta = json.loads(TEST_METADATA.read_text(encoding='utf-8-sig'))
if meta.get('kilitli_protokol_md_sha256') != EXPECTED_PROTO_HASH:
    stop('39. asamanin TEST METADATA kaydindaki protokol SHA-256 farkli')
if not meta.get('bagimsiz_test') or meta.get('asama') != 39:
    stop('39. asama metadata kimligi beklenenden farkli')

problem: list[str] = []
check_exact_dict(meta.get('hgb_params'), EXPECTED_HGB, '39 kayitli HGB parametreleri', problem)
check_exact_dict(meta.get('ridge_params'), EXPECTED_RIDGE, '39 kayitli Ridge parametreleri', problem)
if meta.get('min_ornek') != 100:
    problem.append('39 kayitli min_ornek != 100')
if meta.get('bootstrap_reps') != 2000 or meta.get('bootstrap_seed') != 20261110:
    problem.append('39 kayitli bootstrap ayarlari farkli')
if not meta.get('python') or not meta.get('sklearn'):
    problem.append('39 testinin Python/sklearn surumleri metadata icinde eksik')

source_rows = []
for stage, filename in SOURCE_NAMES.items():
    p = locate(filename)
    if p is None:
        problem.append(f'{stage}. asama kaynak Python dosyasi bulunamadi: {filename}')
        continue
    info = static_scan(p)
    row = {'asama': stage, 'dosya_adi': p.name, 'kaynak_yolu': str(p),
           'mevcut_dosya_sha256': sha256(p),
           'lags': json.dumps(info['lags']),
           'ridge_cagrisi': json.dumps(info['ridge_calls'], ensure_ascii=False),
           'hgb_parametreleri': json.dumps(info['hgb_params'], ensure_ascii=False),
           'zaman_sinirlari': json.dumps(info['dates'], ensure_ascii=False),
           'hgb_cagri_sayisi': info['hgb_calls']}
    source_rows.append(row)
    if info['lags'] != EXPECTED_LAGS and stage in (26,28,29,30,34,35,36,39):
        # AST tuple is returned as tuple by literal_eval.
        if list(info['lags'] or []) != EXPECTED_LAGS:
            problem.append(f'{stage}. asamada lag farki: {info["lags"]}')
    if stage in (34, 35, 36, 39):
        check_exact_dict(info['hgb_params'], EXPECTED_HGB, f'{stage} kaynak HGB', problem)
    for ridge_call in info['ridge_calls']:
        check_exact_dict(ridge_call, EXPECTED_RIDGE, f'{stage} kaynak Ridge', problem)
    if stage == 39 and len(info['ridge_calls']) != 1:
        problem.append('39 kaynak dosyasinda tek Ridge cagrisi tespit edilemedi')

# Historical runtime versions MUST come from the 39 TEST metadata, not present Colab.
env_rows = []
for package, key in [('Python', 'python'), ('NumPy', 'numpy'),
                     ('pandas', 'pandas'), ('scikit-learn', 'sklearn')]:
    env_rows.append({'paket': package,
                     'bagimsiz_test_sirasinda_kaydedilen_surum': str(meta.get(key, 'KAYIT_YOK')),
                     'kaynak': TEST_METADATA.name})

# Make an integrity manifest for the existing 39 output files, without altering them.
test_files = sorted(OUT.glob('39_Test_*'))
if len(test_files) != 11:
    problem.append(f'39_Test_* dosyalarinin sayisi 11 degil: {len(test_files)}')
manifest_rows = []
for p in test_files:
    if p.is_file():
        manifest_rows.append({'dosya': p.name, 'boyut_bayt': p.stat().st_size,
                              'dosya_sha256_bu_denetim': sha256(p)})

# The 39 historical execution did not save its exact executed source code hash;
# current Drive source hash alone is NOT sufficient to prove which revision executed.
original = locate('39_Dort_Strateji_Bagimsiz_Kronolojik_Test.py')
corrected = locate('39_Dort_Strateji_Bagimsiz_Kronolojik_Test_DUZELTILMIS.py')
source_provenance_note = (
    '39 metadata dosyasi calistirilmis .py dosyasinin SHA-256 ozetini saklamiyor. '
    'Bugun Drive icinde bulunan 39 kodunun ozeti ancak mevcut dosya kimligidir; '
    'kayitli 39 calistirmasinda ayni baytlarin kullanildigini tek basina kanitlamaz.'
)

if problem:
    print('\nKRITIK / INCELEME GEREKTIREN FARKLAR:')
    for item in problem:
        print(' -', item)
    stop('Tespit edilen farklar nedeniyle 41 raporu TAMAMLANDI olarak isaretlenmedi.')

OUT.mkdir(parents=True, exist_ok=True)
write_table('41_Kaynak_Kod_ve_Parametre_Denetimi.tsv', pd.DataFrame(source_rows))
write_table('41_Test_Sirasinda_Kayitli_Ortam_Surumleri.tsv', pd.DataFrame(env_rows))
write_table('41_39_Orijinal_Test_Dosya_Hash_Envanteri.tsv', pd.DataFrame(manifest_rows))

report = f"""# 41. Asama — Tekrarlanabilirlik ve Yontem Kaydi

**Denetim tarihi (UTC):** {datetime.now(timezone.utc).isoformat(timespec='seconds')}  
**Denetimin kapsami:** Kayitli kaynak kodlar, SHA-256 on protokol dosyasi, 39. asama tarihsel ortam kaydi ve orijinal test dosyalarinin butunluk hash'leri.  
**Yapilmayan islemler:** Yeni model egitimi, ham test verisini okuma, yeni test degerlendirmesi, test sonuclarini yeniden yazma.

## 1. Bagimsiz testte GERCEKTEN kaydedilen ortam

| Bilesen | 39. asama testindeki tarihsel kayit |
|---|---|
| Python | `{meta.get('python')}` |
| NumPy | `{meta.get('numpy', 'KAYIT_YOK')}` |
| pandas | `{meta.get('pandas', 'KAYIT_YOK')}` |
| scikit-learn | `{meta.get('sklearn')}` |

Bu surumler bugunku Colab oturumundan degil, `{TEST_METADATA.name}` dosyasindan okunmustur. GPU/CPU icin kilitli protokol CPU kullanimi ongormektedir. Tam ortami birebir kurmak icin bu dort surum tek basina yeterli degildir; transitive bagimliliklar, BLAS, OS ve donanim da etkilidir.

## 2. Model ayarlari

| Ayar | Ridge | HistGradientBoostingRegressor |
|---|---|---|
| `alpha` | `1.0` | — |
| `fit_intercept` | `True` | — |
| `solver` | `'svd'` | — |
| `loss` | — | `'squared_error'` |
| `learning_rate` | — | `0.06` |
| `max_iter` | — | `100` |
| `max_leaf_nodes` | — | `15` |
| `max_depth` | — | `5` |
| `min_samples_leaf` | — | `50` |
| `l2_regularization` | — | `1.0` |
| `early_stopping` | — | `False` |
| `random_state` | Ridge icin belirtilmemis | `42` |

34–36 ve 39 kodlarindaki HGB ayarlari ile 39 test metadata ayarlari birebir dogrulandi. Ridge parametreleri ilgili kaynak kodlarla tutarlidir. Belirtilmeyen sklearn varsayilanlarini sabitlenmis parametreymis gibi sunmuyoruz.

## 3. Veriler, donusumler ve tahmin ufku

- Hedef: kurum bazinda saatlik `n_flows(t)`; bir-adim ileri tahmin.
- Girdiler: `n_flows(t-1)`, `n_flows(t-24)`, `n_flows(t-168)`; yalnizca gerceklestigi anda gecmiste kalan hedefler gecikme olarak kullanilir.
- Ozellik donusumu: `log1p(lag)`; hedef donusumu: `z=log1p(n_flows(t))`.
- Ters donusum: `pred=expm1(clip(pred_log, 0, max(z_train)+ln(10)))`; ust sinir her egitim kesitindeki gecerli hedeflerden hesaplanir.
- Eksik hedef veya gecikme iceren saatler degerlendirme disidir; eksik saatler sifira tamamlanmaz.
- Her kurum-ay icin en az 100 gecerli tahmin saati zorunludur. Kabul edilmeyen aylardaki saatler tum-donem SMAPE havuzuna da dahil edilmez.

## 4. Kronolojik ayirimlar

| Deney grubu | Egitim / ilk egitim | Degerlendirme |
|---|---|---|
| 26–29 | `2023-10-09 00 UTC` – `2025-07-01 00 UTC` (haric) | `2025-07-01 00 UTC` – `2025-10-09 00 UTC` (haric), 274 kurum |
| 30, 34–37 | `2023-10-09 00 UTC` – `2024-10-09 00 UTC` (haric) | `2024-10-09 00 UTC` – `2025-10-09 00 UTC` (haric), 276 kurum |
| 39 bagimsiz test | `2023-10-09 00 UTC` – `2025-10-09 00 UTC` (haric) | `2025-10-09 00 UTC` – `2026-06-30 22 UTC` (haric); 276 baslangic kohortu, 273 degerlendirilebilir kurum |

39. asamada ay pencereleri ayin 9'unda `00:00 UTC` baslar; son pencere kismidir. Aylik expanding stratejileri pencere baslangicindan **kesinlikle daha onceki** gecerli hedeflerle sifirdan yeniden egitilir.

## 5. Hata olcutleri (tahmin orijinal `n_flows` olceginde)

- `SMAPE = mean(200*abs(y-yhat)/(abs(y)+abs(yhat)))`; `y=0` ve `yhat=0` ise saatlik katkisi `0`.
- `MAE = mean(abs(y-yhat))`.
- `RMSE = sqrt(mean((y-yhat)**2))`.
- `WAPE = 100*sum(abs(y-yhat))/sum(abs(y))`; toplam hedef sifirsa tanimsiz (`NaN`).
- Birincil sonuc: her kurum icin **tum uygun test saatleri birlestirilerek** hesaplanan SMAPE degerlerinin kurumlar arasi medyani. Aylik SMAPE'lerin medyani veya ortalamasi degildir.
- Eslesik karsilastirma: ayni kurumdaki iki stratejinin tum-donem SMAPE farki, sonra kurumlarin medyani. `Farklarin medyani != medyanlarin farki`.
- Belirsizlik: kurum duzeyinde 2000 bootstrap tekrar, tohum `20261110`. Ortak zaman soklari olasi oldugundan bu araliklar mutlak bagimsizlik kaniti degildir.

## 6. Protokol ve orijinal test butunlugu

- On protokol: `{md.name}`.
- SHA-256: `{current_protocol_hash}` (**kilitli degerle ayni**).
- 39 tarihsel ortam metadata dosyasi: `{TEST_METADATA.name}`.
- Orijinal 39 dosyasi sayisi: **{len(test_files)}**. Her dosyanin simdiki SHA-256 ozeti `41_39_Orijinal_Test_Dosya_Hash_Envanteri.tsv` icindedir.
- Kayitli testte HGB ve Ridge aylik stratejilerinin her birinde 52 yeniden egitim olayi degerlendirme filtresi nedeniyle atlanmistir. Orijinal 11 dosya korunur. Fit maliyetleri tamamlanmis protokol maliyeti olarak sunulmaz.
- Ilk ay sabit ve aylik stratejiler ayni fiziksel `fit()` sonucunu paylasir; strateji karsilastirmasi icin maliyet raporlarinda ilk `fit` iki kez sayilabilir.

## 7. Kaynak kodun calistirilmis surumu hakkindaki kanit siniri

{source_provenance_note}

Bu denetim kodu **mevcut** Python kaynaklarinin SHA-256 ozetlerini raporlar; 39. asamada calistirilan dosyanin birebir ayni surum oldugunu geriye donuk ispatlamaz. 52 atlanan egitim olayi, ilk 39 kontrol akisiyla uyumludur; bu bulgu tek basina calistirilmis dosyanin kriptografik kimligini vermez.

## 8. Sonuc ve takip

40. asama 31–32 korelasyon karsilastirmasini zaten ortak SMAPE degiskenleriyle tamamlamistir. 26–37 dokumanlarindaki yazim/numaralandirma sorunlari sayisal deney gerektirmeden son redaksiyonda duzeltilebilir. 41. asama **metodolojik kayit ve statik uyumluluk denetimidir**, yeni performans kaniti degildir.
"""
report_path = OUT / '41_Yontem_ve_Tekrarlanabilirlik_Raporu.md'
report_path.write_text(report, encoding='utf-8')
print('Kaydedildi:', report_path)

summary = {
    'asama': 41, 'islem': 'salt okunur statik kaynak kod ve kayitli ortam denetimi',
    'test_yeniden_calistirildi': False, 'yeni_model_egitildi': False,
    '38_protokol_sha256': current_protocol_hash,
    '39_gercek_kayitli_ortam': {k: meta.get(k) for k in ('python','numpy','pandas','sklearn')},
    'kaynak_dosya_sayisi': len(source_rows),
    'korunan_test_dosya_sayisi': len(test_files),
    '39_calisan_kod_hash_kaydi_var_mi': False,
    'kaynak_kod_revize_edildiyse_calistirma_kimligi_kesinlestirilemez': True,
    'protokol_sapmasi': 'Her aylik stratejide 52 atlanan fit; orijinal dosyalara dokunulmadi',
    'referans': source_provenance_note,
}
summary_path = OUT / '41_Tekrarlanabilirlik_Denetim_Ozeti.json'
summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
print('Kaydedildi:', summary_path)
print('\nGERCEK 39 TEST ORTAMI (KAYITLI):')
for row in env_rows:
    print(' ', row['paket'], ':', row['bagimsiz_test_sirasinda_kaydedilen_surum'])
print('\n38 SHA-256:', current_protocol_hash)
print('Kaynak dosyalari:', len(source_rows), '| Orijinal test dosyalari:', len(test_files))
print('Kaynak kodun CALISTIRILMIS versiyon hash kaydi bulunmadigi icin surum kimligi SINIRLI.')
print('41 TAMAMLANDI: YENI EGITIM / TEST TEKRARI YAPILMADI.')
