# -*- coding: utf-8 -*-
"""47.07A: IEEE TNSM Ek Modeller ve Hesaplama Maliyeti Deneyi (Colab L4 GPU).

Kapsam (kilitli 47.04Y egitim sirasi ve 47.06A tarihsel test maskesiyle birebir eslesik):
1. Es kosullu Global Ridge ve Global HGB (1_day, Direct7 ve Recursive1)
   -> 47.05A yerel kontrol modelleriyle ayni 137.728 standartlastirilmis pencere ve ayni hiperparametreler.
2. Modern hafif global mimariler:
   - DLinear (MIMO7, 3 cozunurluk: 10_minutes / 1_hour / 1_day, 5 seed)
   - PatchTST (MIMO7, 3 cozunurluk: 10_minutes / 1_hour / 1_day, 5 seed)
3. Kilitli 256 kurum / 5.248 kurum-hafta tarihsel test maskesinde:
   - Gunluk ve haftalik makro/medyan metrikler (MAE, RMSE, SMAPE, WAPE, MASE, R2)
   - Eslesik Wilcoxon, Holm duzeltmesi, 10.000-bootstrap %95 GA ve kurum kazanim sayilari
   - Birlesik hesaplama maliyeti ozeti (girdi boyutu, parametre sayisi, egitim/cikarim suresi, peak VRAM)

Kullanim (Google Colab - NVIDIA L4 GPU):
    !python3 "/content/drive/MyDrive/Colab Notebooks/06_Python_Kodları/47_07A_TNSM_Ek_Modeller_ve_Maliyet_Deneyi.py"

Kendi kendini sinama (yerel/CPU):
    !python3 47_07A_TNSM_Ek_Modeller_ve_Maliyet_Deneyi.py --self-test
"""

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import hashlib
import io
import json
import math
import platform
import re
import runpy
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from torch import nn
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Sabitler ve Kilitli Drive Yollari
# ---------------------------------------------------------------------------
BASE = Path('/content/drive/MyDrive/Colab Notebooks')
REPORT = BASE / '03_Deneyler/47_Yeni_Zaman_Olcegi_Calismasi'
CODE = BASE / '06_Python_Kodları'
ARCHIVE = BASE / 'CESNET-TimeSeries26/institutions.tar.gz'

YDIR = REPORT / '47_04Y_ORTAK_TRAIN_PENCERE_20261125T220516_037942Z'
BDIR = REPORT / '47_03B_YEREL_GLOBAL_MIMARI_20261114T102508_018147Z'
MASK_DIR = REPORT / '47_06A_TARIHSEL_TEST_ORTAK_MASKE_20261129T175257_954242Z'
LOCAL_DIR = REPORT / '47_06B_V1_1_YEREL_TARIHSEL_TEST_ENV_RESUME'
GLOBAL_DIR = REPORT / '47_06C_GLOBAL_TARIHSEL_TEST_RESUME'
D5_DIR = REPORT / '47_05D_GLOBAL_COKLU_SEED_20261125T224442_105721Z'
A5_DIR = REPORT / '47_05A_YEREL_STRATEJI_KONTROL_20261125T222137_337706Z'

OUT = REPORT / '47_07A_TNSM_EK_MODELLER_VE_MALIYET'

SCHEDULE_HASH = '50b5da74533f8da707d920892719273eb3b9e9c81bf289d5162c9665aaa5201f'
MASK_HASH = '047f1620f4858bb63e990ab36dfd2b1179178e60d40f500c6f32ccb2284249ce'

FIRST = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN = 631
H = 7
PER = {'10_minutes': 144, '1_hour': 24, '1_day': 1}
SCALES = ['10_minutes', '1_hour', '1_day']
EPOCHS = 8
K_DRAWS = 64
BATCH = 64
LR = 1e-3
WD = 1e-4
BASE_SEEDS = [47404, 47414, 47424, 47434, 47444]

WKEY = ['kurum_id', 'tau_utc']
DKEY = ['kurum_id', 'tau_utc', 'gun_ufku']
MET = ['MAE', 'RMSE', 'SMAPE_yuzde', 'WAPE_yuzde', 'MASE', 'R2']

# ---------------------------------------------------------------------------
# Yardimci Fonksiyonlar
# ---------------------------------------------------------------------------
def check(cond, msg):
    if not bool(cond):
        raise RuntimeError(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_tsv(path):
    return pd.read_csv(path, sep='\t', encoding='utf-8-sig', float_precision='round_trip')


def write_tsv(df, path):
    tmp = Path(path).with_suffix(Path(path).suffix + '.tmp')
    df.to_csv(tmp, sep='\t', index=False, encoding='utf-8-sig', float_format='%.17g')
    tmp.replace(path)


def write_json(obj, path):
    tmp = Path(path).with_suffix(Path(path).suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def scale_log_z(arr, par):
    return (np.log1p(np.asarray(arr, dtype=np.float64)) - par['log_mean_train']) / par['log_std_train']


def inverse_log_z(z, par, cap):
    raw_log = np.asarray(z, dtype=np.float64) * par['log_std_train'] + par['log_mean_train']
    return np.expm1(np.clip(raw_log, 0.0, np.log1p(cap)))


def compute_metrics(y, p, denom):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    check(y.shape == p.shape and len(y) > 0 and np.isfinite(y).all() and np.isfinite(p).all(),
          'Metrik hesabinda NaN/Inf veya bos dizi')
    ae = np.abs(y - p)
    se = (y - p) ** 2
    div = np.abs(y) + np.abs(p)
    den = float(denom)
    ss = float(np.square(y - y.mean()).sum())
    return {
        'MAE': float(ae.mean()),
        'RMSE': float(np.sqrt(se.mean())),
        'SMAPE_yuzde': float(np.divide(200.0 * ae, div, out=np.zeros_like(ae), where=div > 0).mean()),
        'WAPE_yuzde': float(ae.sum() / np.abs(y).sum() * 100.0) if np.abs(y).sum() > 0 else np.nan,
        'MASE': float(ae.mean() / den) if np.isfinite(den) and den > 0 else np.nan,
        'R2': float(1.0 - se.sum() / ss) if len(y) > 1 and ss > 0 else np.nan,
    }


def holm_correction(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p)))))
    return adj


# ---------------------------------------------------------------------------
# Modeller: DLinear ve PatchTST (PyTorch)
# ---------------------------------------------------------------------------
class MovingAvg(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        # x: [B, L, 1]
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        front = x[:, 0:1, :].repeat(1, pad_left, 1)
        end = x[:, -1:, :].repeat(1, pad_right, 1)
        x_pad = torch.cat([front, x, end], dim=1)
        out = self.avg(x_pad.permute(0, 2, 1)).permute(0, 2, 1)
        return out


class DLinearNet(nn.Module):
    """Zeng et al. (AAAI 2023) tek degiskenli DLinear MIMO7."""
    def __init__(self, seq_len, pred_len=H, kernel_size=25):
        super().__init__()
        k = min(kernel_size, seq_len if seq_len % 2 == 1 else seq_len - 1)
        self.moving_avg = MovingAvg(k)
        self.linear_seasonal = nn.Linear(seq_len, pred_len)
        self.linear_trend = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        # x: [B, L, 1]
        trend = self.moving_avg(x)
        seasonal = x - trend
        out = self.linear_seasonal(seasonal.squeeze(-1)) + self.linear_trend(trend.squeeze(-1))
        return out


class PatchTSTNet(nn.Module):
    """Nie et al. (ICLR 2023) hafif tek degiskenli PatchTST MIMO7."""
    def __init__(self, seq_len, pred_len=H, patch_len=12, stride=6,
                 d_model=32, nhead=4, num_layers=2, dim_ff=64, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.num_patches = (seq_len - patch_len) // stride + 1
        check(self.num_patches >= 1, f'Gecersiz patch sayisi: L={seq_len}, P={patch_len}, S={stride}')
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(self.num_patches * d_model, pred_len)

    def forward(self, x):
        # x: [B, L, 1] -> [B, L]
        z = x.squeeze(-1)
        # unfold -> [B, num_patches, patch_len]
        patches = z.unfold(dimension=1, size=self.patch_len, step=self.stride)
        h = self.patch_embed(patches) + self.pos_embed
        h = self.norm(self.encoder(h))
        return self.head(h.reshape(h.size(0), -1))


def build_neural_model(arch, scale):
    seq_len = H * PER[scale]
    if arch == 'DLinear':
        k = 3 if scale == '1_day' else 25
        return DLinearNet(seq_len=seq_len, pred_len=H, kernel_size=k)
    if arch == 'PatchTST':
        cfg = {
            '10_minutes': dict(patch_len=24, stride=12),
            '1_hour': dict(patch_len=12, stride=6),
            '1_day': dict(patch_len=2, stride=1),
        }[scale]
        return PatchTSTNet(seq_len=seq_len, pred_len=H, **cfg)
    raise ValueError(f'Bilinmeyen mimari: {arch}')


class FrozenWindows(Dataset):
    def __init__(self, norm, rows, scale):
        self.norm = norm
        self.rows = rows[['kurum_id', 'tau_train_day']].to_numpy(dtype=np.int64)
        self.p = PER[scale]
        self.scale = scale

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, j):
        i, t = self.rows[j]
        x = self.norm[i][self.scale][(t - H) * self.p: t * self.p]
        y = self.norm[i]['1_day'][t: t + H]
        return torch.from_numpy(x[:, None].copy()), torch.from_numpy(y.copy())


# ---------------------------------------------------------------------------
# Tablo Modelleri: Es Kosullu Global Ridge ve Global HGB
# ---------------------------------------------------------------------------
def make_tabular_estimator(kind):
    if kind == 'Ridge':
        return Ridge(alpha=1.0)
    if kind == 'HGB':
        return HistGradientBoostingRegressor(
            learning_rate=0.05,
            max_iter=100,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=47,
        )
    raise ValueError(f'Bilinmeyen tablo modeli: {kind}')


def forecast_global_tabular(fits, x_hist, meta):
    """Direct7 ve Recursive1 tahminleri (47_05A ile birebir ayni klipleme ve geri besleme)."""
    x = np.asarray(x_hist, dtype=np.float64).copy()
    n = len(x)
    mus = np.array([p['log_mean_train'] for p, _ in meta], dtype=np.float64)
    sds = np.array([p['log_std_train'] for p, _ in meta], dtype=np.float64)
    caps = np.array([c for _, c in meta], dtype=np.float64)
    log_caps = np.log1p(caps)

    def inv_vec(v):
        return np.expm1(np.clip(np.asarray(v, dtype=np.float64) * sds + mus, 0.0, log_caps))

    t0 = time.perf_counter()
    direct = np.column_stack([inv_vec(f.predict(x)) for f in fits])
    t_direct = time.perf_counter() - t0

    t1 = time.perf_counter()
    x_rec = x.copy()
    rec_cols = []
    for _ in range(H):
        p_raw = inv_vec(fits[0].predict(x_rec))
        rec_cols.append(p_raw)
        p_norm = (np.log1p(p_raw) - mus) / sds
        x_rec = np.column_stack([x_rec[:, 1:], p_norm])
    recursive = np.column_stack(rec_cols)
    t_recursive = time.perf_counter() - t1

    check(np.allclose(direct[:, 0], recursive[:, 0], rtol=0.0, atol=1e-8),
          'Global tablo Direct7 ve Recursive1 ufuk-1 uyusmadi')
    check(direct.shape == (n, H) and recursive.shape == (n, H), 'Tahmin boyutu hatali')
    check(np.isfinite(direct).all() and (direct >= 0).all(), 'Direct7 gecersiz tahmin')
    check(np.isfinite(recursive).all() and (recursive >= 0).all(), 'Recursive1 gecersiz tahmin')
    return direct, recursive, t_direct, t_recursive


# ---------------------------------------------------------------------------
# Ana Calistirma
# ---------------------------------------------------------------------------
def main():
    check(torch.cuda.is_available(), 'NVIDIA GPU (Colab L4) gerekli')
    gpu_name = torch.cuda.get_device_name(0)
    print(f'47.07A TNSM Ek Modeller | GPU: {gpu_name} | PyTorch: {torch.__version__}', flush=True)

    # 1. Protokol ve SHA-256 dogrulamalari
    yp = json.loads((YDIR / '47_04Y_Protokol.json').read_text(encoding='utf-8'))
    sp = YDIR / '47_04Y_Sabit_Egitim_Sirasi.tsv'
    mask_path = MASK_DIR / '47_06A_Ortak_Uygun_Kurum_Haftalar.tsv'
    check(sha256_file(sp) == SCHEDULE_HASH, '47_04Y egitim sirasi SHA-256 uyusmadi')
    check(sha256_file(mask_path) == MASK_HASH, '47_06A test maskesi SHA-256 uyusmadi')

    train_ids = sorted(map(int, yp['train_ids']))
    check(len(train_ids) == 269, '269 egitim kurumu bekleniyor')
    ds = read_tsv(sp)
    for col in ('epoch', 'position', 'batch_id', 'kurum_id', 'tau_train_day'):
        ds[col] = ds[col].astype(int)
    check(len(ds) == 137728, '137.728 egitim cekimi bekleniyor')

    mask = read_tsv(mask_path)
    mask['tau_utc'] = pd.to_datetime(mask['tau_utc'], utc=True).map(str)
    mask = mask.sort_values(['tau_utc', 'kurum_id']).reset_index(drop=True)
    check(len(mask) == 5248 and mask['kurum_id'].nunique() == 256, 'Test maskesi 256 kurum / 5248 hafta olmali')

    # Yardimci betikleri yukle (arsiv okuma ve eksenler icin)
    helper_a = runpy.run_path(str(CODE / '47_06A_v1_1_Tarihsel_Test_Ortak_Maske_Denetimi.py'), run_name='__4707A_A__')
    scalers = read_tsv(BDIR / '47_03B_Kurum_Olcek_Egitim_Scaler.tsv').set_index(['kurum_id', 'olcek'])

    # Mevcut referans tahminlerini (Naive_7, Ridge@1_day, yerel kontrol, global GRU) yukle
    ld = read_tsv(LOCAL_DIR / '47_06B_Yerel_Gunluk.tsv')
    lw = read_tsv(LOCAL_DIR / '47_06B_Yerel_Haftalik.tsv')
    gd = read_tsv(GLOBAL_DIR / '47_06C_Global_Gunluk.tsv')
    gw = read_tsv(GLOBAL_DIR / '47_06C_Global_Haftalik.tsv')
    for _df in (ld, lw, gd, gw):
        _df['tau_utc'] = pd.to_datetime(_df['tau_utc'], utc=True).map(str)

    # 2. Arsivden 269 kurumun 3 cozunurlukteki tam (996 gunluk) serisini yukle
    print('Arsiv yukleniyor (269 kurum x 3 cozunurluk = 807 dosya)...', flush=True)
    t_load = time.perf_counter()
    axes = helper_a['axes_from_archive']()
    _, n_days, _, _ = helper_a['calendar'](axes)
    check(n_days == 996, '996 takvim gunu bekleniyor')

    raw = {i: {} for i in train_ids}
    seen = set()
    with tarfile.open(ARCHIVE, 'r|gz') as tar:
        for member in tar:
            if not member.isfile():
                continue
            m = re.fullmatch(r'institutions/agg_(10_minutes|1_hour|1_day)/(\d+)\.csv',
                             member.name.replace('\\', '/').lstrip('./'))
            if not m:
                continue
            s, inst_id = m.group(1), int(m.group(2))
            if inst_id not in raw:
                continue
            seen.add((inst_id, s))
            with tar.extractfile(member) as stream:
                raw[inst_id][s] = helper_a['dense'](io.BytesIO(stream.read()), axes[s], s, n_days)
            if len(seen) % 150 == 0:
                print(f'  Yuklenen: {len(seen)}/807', flush=True)
    check(len(seen) == 807, f'807 seri beklenirken {len(seen)} bulundu')
    print(f'Arsiv yuklendi ({time.perf_counter() - t_load:.1f} sn).', flush=True)

    # Train-only olcekleyicilerle normalize et ve cap degerlerini hesapla
    norm = {}
    params = {}
    caps = {}
    for i in train_ids:
        norm[i] = {}
        params[i] = {}
        caps[i] = max(1.0, 5.0 * float(np.nanmax(raw[i]['1_day'][:TRAIN])))
        for s in SCALES:
            row = scalers.loc[(i, s)]
            par = {'log_mean_train': float(row['log_mean_train']), 'log_std_train': float(row['log_std_train'])}
            params[i][s] = par
            norm[i][s] = scale_log_z(raw[i][s], par).astype(np.float32)

    # Test pencerelerini (5.248 kurum-hafta) hazirla
    test_windows = {s: np.empty((len(mask), H * PER[s]), dtype=np.float32) for s in SCALES}
    test_actual_daily = np.empty((len(mask), H), dtype=np.float64)
    test_meta = []
    for idx, r in enumerate(mask.itertuples(index=False)):
        i = int(r.kurum_id)
        t = int(r.tau_day)
        test_actual_daily[idx] = raw[i]['1_day'][t: t + H]
        test_meta.append((params[i]['1_day'], caps[i]))
        for s in SCALES:
            p = PER[s]
            test_windows[s][idx] = norm[i][s][(t - H) * p: t * p]

    # Gercek degerlerin 47.06B ile birebir eslestigini dogrula
    wk = mask[WKEY].copy().reset_index(drop=True)
    dk = wk.loc[wk.index.repeat(H)].reset_index(drop=True)
    dk['gun_ufku'] = np.tile(np.arange(1, H + 1), len(wk))
    ld_aligned = dk.merge(ld[DKEY + ['gercek', 'payda']], on=DKEY, how='left', validate='one_to_one')
    lw_aligned = wk.merge(lw[WKEY + ['gercek', 'payda']], on=WKEY, how='left', validate='one_to_one')
    check(np.allclose(test_actual_daily.ravel(), ld_aligned['gercek'].to_numpy(float), rtol=1e-12, atol=1e-6),
          'Tarihsel test gercek degerleri 47.06B ile uyusmadi!')
    del raw  # Bellegi bosalt

    OUT.mkdir(parents=True, exist_ok=True)
    ckpt_dir = OUT / 'checkpoints'
    ckpt_dir.mkdir(exist_ok=True)

    # Tahminleri ve sureleri topla
    daily_preds = ld_aligned[DKEY + ['gercek', 'payda']].copy()
    weekly_preds = lw_aligned[WKEY + ['gercek', 'payda']].copy()
    timings = []

    # -----------------------------------------------------------------------
    # BOLUM 1: Es Kosullu Global Ridge ve Global HGB (1_day, 137.728 cekim)
    # -----------------------------------------------------------------------
    print('\n--- BOLUM 1: Es Kosullu Global Ridge & Global HGB (1_day) ---', flush=True)
    # 137.728 cekimin tamamini tek matrise topla (47_05A ile ayni 7 gunluk gecikme)
    x_tab = np.empty((len(ds), H), dtype=np.float32)
    y_tab = np.empty((len(ds), H), dtype=np.float32)
    ds_ids = ds['kurum_id'].to_numpy(np.int64)
    ds_ts = ds['tau_train_day'].to_numpy(np.int64)
    for j in range(len(ds)):
        i, t = ds_ids[j], ds_ts[j]
        z_day = norm[i]['1_day']
        x_tab[j] = z_day[t - H: t]
        y_tab[j] = z_day[t: t + H]

    for kind in ('Ridge', 'HGB'):
        t_fit0 = time.perf_counter()
        fits = [make_tabular_estimator(kind).fit(x_tab, y_tab[:, h]) for h in range(H)]
        t_fit_all = time.perf_counter() - t_fit0
        # Recursive1 yalnizca h=1 modelini kullanir; tek basina fit suresi de olculur
        t_fit1_0 = time.perf_counter()
        _ = make_tabular_estimator(kind).fit(x_tab, y_tab[:, 0])
        t_fit_one = time.perf_counter() - t_fit1_0

        p_dir, p_rec, t_inf_dir, t_inf_rec = forecast_global_tabular(fits, test_windows['1_day'], test_meta)
        col_dir = f'Global_{kind}_Direct7@1_day_47Y'
        col_rec = f'Global_{kind}_Recursive1@1_day_47Y'

        daily_preds[col_dir] = p_dir.ravel()
        weekly_preds[col_dir] = p_dir.sum(axis=1)
        daily_preds[col_rec] = p_rec.ravel()
        weekly_preds[col_rec] = p_rec.sum(axis=1)

        n_params_dir = 7 * (H + 1) if kind == 'Ridge' else int(sum(f.n_iter_ * 15 for f in fits))
        n_params_rec = (H + 1) if kind == 'Ridge' else int(fits[0].n_iter_ * 15)

        timings.append(dict(
            yapilandirma=col_dir, olcek='1_day', girdi_boyutu=H, strateji='Direct7',
            base_seed=0, donanim='CPU', parametre_veya_yaprak=n_params_dir,
            egitim_sn=t_fit_all, cikarim_sn=t_inf_dir, gpu_peak_MiB=0.0,
        ))
        timings.append(dict(
            yapilandirma=col_rec, olcek='1_day', girdi_boyutu=H, strateji='Recursive1',
            base_seed=0, donanim='CPU', parametre_veya_yaprak=n_params_rec,
            egitim_sn=t_fit_one, cikarim_sn=t_inf_rec, gpu_peak_MiB=0.0,
        ))
        print(f'  {kind}: Direct7 fit={t_fit_all:.2f}s (inf={t_inf_dir:.3f}s) | '
              f'Recursive1 fit={t_fit_one:.2f}s (inf={t_inf_rec:.3f}s)', flush=True)

    del x_tab, y_tab

    # -----------------------------------------------------------------------
    # BOLUM 2: Modern Hafif Global Mimariler (DLinear & PatchTST, 3 olcek x 5 seed)
    # -----------------------------------------------------------------------
    print('\n--- BOLUM 2: DLinear & PatchTST (MIMO7, 3 olcek x 5 seed, GPU) ---', flush=True)
    device = torch.device('cuda')
    arch_specs = [('DLinear', 2), ('PatchTST', 3)]  # seed offset: LSTM=0, GRU=1, DLinear=2, PatchTST=3

    for arch, seed_offset in arch_specs:
        for s in SCALES:
            for base_seed in BASE_SEEDS:
                init_seed = base_seed + seed_offset
                torch.manual_seed(init_seed)
                torch.cuda.manual_seed_all(init_seed)
                np.random.seed(init_seed)
                torch.cuda.reset_peak_memory_stats()

                model = build_neural_model(arch, s).to(device)
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for ep in range(1, EPOCHS + 1):
                    dl = DataLoader(
                        FrozenWindows(norm, ds.loc[ds['epoch'] == ep], s),
                        batch_size=BATCH,
                        shuffle=False,
                        num_workers=0,
                        pin_memory=True,
                    )
                    model.train()
                    n_seen = 0
                    for xb, yb in dl:
                        xb = xb.to(device, non_blocking=True)
                        yb = yb.to(device, non_blocking=True)
                        opt.zero_grad(set_to_none=True)
                        loss = nn.functional.smooth_l1_loss(model(xb), yb)
                        check(torch.isfinite(loss).item(), f'Gecersiz kayip: {arch} {s} {base_seed} ep {ep}')
                        loss.backward()
                        gn = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        check(torch.isfinite(gn).item(), f'Gecersiz gradyan: {arch} {s} {base_seed} ep {ep}')
                        opt.step()
                        n_seen += len(xb)
                    check(n_seen == 17216, f'Epoch ornek sayisi 17216 degil: {n_seen}')

                torch.cuda.synchronize()
                t_train = time.perf_counter() - t0
                peak_mib = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)

                # Checkpoint kaydet
                cp_path = ckpt_dir / f'47_07A_{s}_{arch}_MIMO7_{base_seed}.pt'
                torch.save({
                    'model_state': model.state_dict(),
                    'arch': arch,
                    'scale': s,
                    'base_seed': base_seed,
                    'init_seed': init_seed,
                    'n_params': n_params,
                    'schedule_sha256': SCHEDULE_HASH,
                }, cp_path)

                # Tarihsel test cikarimi
                model.eval()
                torch.cuda.synchronize()
                ti0 = time.perf_counter()
                preds = []
                x_test = test_windows[s]
                with torch.inference_mode():
                    for start_idx in range(0, len(x_test), BATCH):
                        xb = torch.from_numpy(x_test[start_idx: start_idx + BATCH, :, None]).to(device)
                        zz = model(xb).cpu().numpy()
                        for z_row, (par_day, cap_val) in zip(zz, test_meta[start_idx: start_idx + BATCH]):
                            preds.append(inverse_log_z(z_row, par_day, cap_val))
                torch.cuda.synchronize()
                t_inf = time.perf_counter() - ti0

                pred_arr = np.asarray(preds, dtype=np.float64)
                check(pred_arr.shape == (len(mask), H) and np.isfinite(pred_arr).all() and (pred_arr >= 0).all(),
                      f'Gecersiz test tahmini: {arch} {s} {base_seed}')

                col_name = f'{arch}_MIMO7@{s}__seed_{base_seed}'
                daily_preds[col_name] = pred_arr.ravel()
                weekly_preds[col_name] = pred_arr.sum(axis=1)

                timings.append(dict(
                    yapilandirma=f'{arch}_MIMO7@{s}', olcek=s, girdi_boyutu=H * PER[s], strateji='MIMO7',
                    base_seed=base_seed, donanim=gpu_name, parametre_veya_yaprak=n_params,
                    egitim_sn=t_train, cikarim_sn=t_inf, gpu_peak_MiB=peak_mib,
                ))
                del model, opt
                torch.cuda.empty_cache()

            print(f'  Tamamlandi: {arch}_MIMO7@{s} (5 seed, params={n_params})', flush=True)

    # Tahmin tablolarini kaydet
    write_tsv(daily_preds, OUT / '47_07A_Yeni_Modeller_Gunluk.tsv')
    write_tsv(weekly_preds, OUT / '47_07A_Yeni_Modeller_Haftalik.tsv')
    timing_df = pd.DataFrame(timings)
    write_tsv(timing_df, OUT / '47_07A_Yeni_Modeller_Maliyet.tsv')

    # -----------------------------------------------------------------------
    # BOLUM 3: Puanlama ve Referans Modellerle Eslesik Istatistik
    # -----------------------------------------------------------------------
    print('\n--- BOLUM 3: Tarihsel Test Metrikleri ve Eslesik Karsilastirmalar ---', flush=True)
    new_cols = [c for c in daily_preds.columns if c not in DKEY + ['gercek', 'payda']]

    raw_rows = []
    for target, df in [('GUN', daily_preds), ('HAFTA', weekly_preds)]:
        for inst_id, g in df.groupby('kurum_id', sort=True):
            den = float(g['payda'].iloc[0])
            y_true = g['gercek'].to_numpy(float)
            for col in new_cols:
                cfg, sep, seed_str = col.partition('__seed_')
                m = compute_metrics(y_true, g[col].to_numpy(float), den)
                raw_rows.append(dict(
                    hedef=target,
                    kurum_id=int(inst_id),
                    yapilandirma=cfg,
                    base_seed=int(seed_str) if sep else 0,
                    n_obs=len(g),
                    **m,
                ))
    raw_df = pd.DataFrame(raw_rows)
    inst_df = raw_df.groupby(['hedef', 'kurum_id', 'yapilandirma'], as_index=False)[MET].mean()
    macro_df = inst_df.groupby(['hedef', 'yapilandirma'], as_index=False)[MET].mean()
    med_mae = inst_df.groupby(['hedef', 'yapilandirma'], as_index=False)['MAE'].median().rename(columns={'MAE': 'medyan_MAE'})
    macro_df = macro_df.merge(med_mae, on=['hedef', 'yapilandirma'], how='left')

    # Seed dagilimi (neural modeller icin)
    seed_macro = raw_df[raw_df['base_seed'] != 0].groupby(['hedef', 'yapilandirma', 'base_seed'], as_index=False)['MAE'].mean()
    seed_disp = seed_macro.groupby(['hedef', 'yapilandirma'], as_index=False)['MAE'].agg(
        MAE_mean='mean', MAE_std='std', MAE_min='min', MAE_max='max'
    )

    # Referans modellerin kurum bazli MAE'lerini mevcut 47.06B ve 47.06C'den hesapla
    ref_local_cols = [
        'Naive_7@ortak', 'Ridge@1_day', 'HGB@1_hour', 'SARIMA@1_day',
        'Ridge_Direct7@1_day_47A', 'Ridge_Recursive1@1_day_47A',
        'HGB_Direct7@1_day_47A', 'HGB_Recursive1@1_day_47A',
    ]
    ref_global_cfgs = ['GRU_MIMO7@1_day', 'LSTM_MIMO7@1_day']

    ref_rows = []
    for target, ldf, gdf in [('GUN', ld, gd), ('HAFTA', lw, gw)]:
        for inst_id, g in ldf.groupby('kurum_id', sort=True):
            y_true = g['gercek'].to_numpy(float)
            for col in ref_local_cols:
                ref_rows.append(dict(hedef=target, kurum_id=int(inst_id), yapilandirma=col,
                                     MAE=float(np.abs(y_true - g[col].to_numpy(float)).mean())))
        for inst_id, g in gdf.groupby('kurum_id', sort=True):
            y_true = g['gercek'].to_numpy(float)
            for cfg in ref_global_cfgs:
                maes = [float(np.abs(y_true - g[f'{cfg}__seed_{b}'].to_numpy(float)).mean()) for b in BASE_SEEDS]
                ref_rows.append(dict(hedef=target, kurum_id=int(inst_id), yapilandirma=cfg, MAE=float(np.mean(maes))))
    ref_inst = pd.DataFrame(ref_rows)
    all_inst_mae = pd.concat([inst_df[['hedef', 'kurum_id', 'yapilandirma', 'MAE']], ref_inst], ignore_index=True)

    # Hedefli eslesik karsilastirmalar (10.000 bootstrap + Wilcoxon + Holm)
    new_cfgs = sorted(inst_df['yapilandirma'].unique())
    compare_pairs = []
    # Her yeni model vs Naive_7, Ridge@1_day, GRU_MIMO7@1_day
    for c in new_cfgs:
        for ref in ('Naive_7@ortak', 'Ridge@1_day', 'GRU_MIMO7@1_day'):
            compare_pairs.append((ref, c))
    # Es kosullu Yerel vs Global Ridge/HGB karsilastirmalari
    compare_pairs.extend([
        ('Ridge_Direct7@1_day_47A', 'Global_Ridge_Direct7@1_day_47Y'),
        ('Ridge_Recursive1@1_day_47A', 'Global_Ridge_Recursive1@1_day_47Y'),
        ('HGB_Direct7@1_day_47A', 'Global_HGB_Direct7@1_day_47Y'),
        ('HGB_Recursive1@1_day_47A', 'Global_HGB_Recursive1@1_day_47Y'),
        ('Global_Ridge_Direct7@1_day_47Y', 'Global_Ridge_Recursive1@1_day_47Y'),
        ('Global_HGB_Direct7@1_day_47Y', 'Global_HGB_Recursive1@1_day_47Y'),
    ])
    # DLinear ve PatchTST cozunurluk ciftleri
    for arch in ('DLinear', 'PatchTST'):
        compare_pairs.extend([
            (f'{arch}_MIMO7@1_day', f'{arch}_MIMO7@1_hour'),
            (f'{arch}_MIMO7@1_day', f'{arch}_MIMO7@10_minutes'),
            (f'{arch}_MIMO7@1_hour', f'{arch}_MIMO7@10_minutes'),
        ])
    compare_pairs = list(dict.fromkeys(compare_pairs))

    rng = np.random.default_rng(47)
    draws = rng.integers(0, 256, size=(10000, 256))
    pair_rows = []
    for target in ('GUN', 'HAFTA'):
        piv = all_inst_mae[all_inst_mae['hedef'] == target].pivot(
            index='kurum_id', columns='yapilandirma', values='MAE'
        ).sort_index()
        check(len(piv) == 256, '256 kurum bekleniyor')
        for ref, cmp_m in compare_pairs:
            delta = (piv[cmp_m] - piv[ref]).to_numpy(float)
            lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            pval = 1.0 if np.all(delta == 0) else float(wilcoxon(delta, alternative='two-sided', zero_method='wilcox').pvalue)
            pair_rows.append(dict(
                hedef=target, ref=ref, cmp=cmp_m,
                ref_makro_MAE=float(piv[ref].mean()),
                cmp_makro_MAE=float(piv[cmp_m].mean()),
                ort_fark=float(delta.mean()),
                medyan_fark=float(np.median(delta)),
                CI95_alt=float(lo), CI95_ust=float(hi),
                cmp_iyi=int((delta < 0).sum()), ref_iyi=int((delta > 0).sum()), esit=int((delta == 0).sum()),
                p_wilcoxon=pval,
            ))
    pair_df = pd.DataFrame(pair_rows)
    pair_df['p_holm_hedef'] = pair_df.groupby('hedef')['p_wilcoxon'].transform(holm_correction)

    # Maliyet ozeti (yeni modeller + varsa 47.05D ve 47.05A mevcut sureleri)
    cost_summary = timing_df.groupby(['yapilandirma', 'olcek', 'girdi_boyutu', 'strateji', 'donanim'], as_index=False).agg(
        n_seed=('base_seed', 'count'),
        parametre_veya_yaprak=('parametre_veya_yaprak', 'first'),
        ort_egitim_sn=('egitim_sn', 'mean'),
        ort_cikarim_sn=('cikarim_sn', 'mean'),
        ort_peak_MiB=('gpu_peak_MiB', 'mean'),
    )

    write_tsv(raw_df, OUT / '47_07A_Kurum_Seed_Metrikleri.tsv')
    write_tsv(inst_df, OUT / '47_07A_Kurum_Metrikleri.tsv')
    write_tsv(macro_df, OUT / '47_07A_Makro_Metrikler.tsv')
    write_tsv(seed_disp, OUT / '47_07A_Seed_Dagilimi.tsv')
    write_tsv(pair_df, OUT / '47_07A_Eslesik_Karsilastirmalar.tsv')
    write_tsv(cost_summary, OUT / '47_07A_Maliyet_Ozeti.tsv')

    proto = dict(
        status='COMPLETE',
        created_utc=datetime.now(timezone.utc).isoformat(),
        schedule_sha256=SCHEDULE_HASH,
        mask_sha256=MASK_HASH,
        gpu=gpu_name,
        python=platform.python_version(),
        torch=str(torch.__version__),
        n_institutions=256,
        n_weeks=5248,
        n_days=36736,
        new_configurations=new_cfgs,
    )
    write_json(proto, OUT / '47_07A_Protokol.json')

    print('\n================ MAKRO METRIKLER (YENI MODELLER) ================')
    print(macro_df.sort_values(['hedef', 'MAE']).to_string(index=False))
    print('\n================ SEED DAGILIMI (MAE) ================')
    print(seed_disp.sort_values(['hedef', 'MAE_mean']).to_string(index=False))
    print('\n================ MALIYET OZETI ================')
    print(cost_summary.sort_values(['olcek', 'yapilandirma']).to_string(index=False))
    print('\n================ ONEMLI ESLESIK KARSILASTIRMALAR ================')
    key_refs = pair_df[pair_df['ref'].isin(['Naive_7@ortak', 'Ridge@1_day', 'GRU_MIMO7@1_day',
                                            'Ridge_Direct7@1_day_47A', 'Ridge_Recursive1@1_day_47A',
                                            'HGB_Direct7@1_day_47A', 'HGB_Recursive1@1_day_47A'])]
    print(key_refs[['hedef', 'ref', 'cmp', 'ort_fark', 'CI95_alt', 'CI95_ust', 'cmp_iyi', 'p_holm_hedef']].to_string(index=False))
    print(f'\nTAMAMLANDI! Ciktilar: {OUT}', flush=True)


# ---------------------------------------------------------------------------
# Kendi Kendini Sinama (CPU)
# ---------------------------------------------------------------------------
def selftest():
    torch.manual_seed(47)
    for s in SCALES:
        x = torch.randn(4, H * PER[s], 1)
        y = torch.randn(4, H)
        for arch in ('DLinear', 'PatchTST'):
            m = build_neural_model(arch, s)
            out = m(x)
            check(out.shape == (4, H), f'{arch} {s} cikti boyutu hatali: {out.shape}')
            loss = nn.functional.smooth_l1_loss(out, y)
            loss.backward()
            check(torch.isfinite(loss).item(), f'{arch} {s} kayip gecersiz')

    rng = np.random.default_rng(47)
    x_tab = rng.normal(size=(200, H))
    y_tab = rng.normal(size=(200, H))
    meta = [({'log_mean_train': 8.0, 'log_std_train': 1.2}, 1e6) for _ in range(10)]
    for kind in ('Ridge', 'HGB'):
        fits = [make_tabular_estimator(kind).fit(x_tab, y_tab[:, h]) for h in range(H)]
        d, r, _, _ = forecast_global_tabular(fits, x_tab[:10], meta)
        check(d.shape == (10, H) and r.shape == (10, H), f'Global {kind} boyut hatasi')

    print('47.07A SELFTEST PASS: DLinear (3 olcek), PatchTST (3 olcek), Global Ridge & HGB (Direct7/Recursive1) dogrulandi.')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        selftest()
    else:
        main()
