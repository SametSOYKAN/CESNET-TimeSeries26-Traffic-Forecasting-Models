# -*- coding: utf-8 -*-
"""47.07B: Tam Simetrik 2x6 Yerel vs. Global Kontrol + Ezber (Genelleme Farki) Denetimi.

Kapsam (kilitli 47.04Y egitim sirasi ve 47.06A tarihsel test maskesiyle birebir eslesik):
1. Yerel Sinir Aglari (1_day, MIMO7, 269 kurum x 5 seed, L4 GPU):
   - Local_LSTM_MIMO7@1_day_47Y
   - Local_GRU_MIMO7@1_day_47Y
   - Local_DLinear_MIMO7@1_day_47Y
   - Local_PatchTST_MIMO7@1_day_47Y
   Her kurum yalnizca kendi 512 kilitli 47Y cekimiyle egitilir (batch=32, 40 epoch = 640 adim).
2. Global Ana-Panel Ridge (1_day, lags=(1,2,7) + sin/cos(dow/7), 7 adim ozyinelemeli):
   - Ana panel sampiyonu yerel Ridge@1_day (159.409) ile birebir ayni oznitelik setiyle
     tum 269 kurum uzerinden havuzlanmis global Ridge egitimi.
3. Ezber (Overfitting) / Genelleme Farki Denetimi (2x6 tam matris):
   - Tum yerel ve global modeller icin Egitim (in-sample) MAE vs. Tarihsel Test (out-of-sample) MAE
     ve Test/Egitim orani hesaplanir (mevcut 47.05D ve 47.07A global checkpoint'leri yeniden
     egitilmeden yuklenerek egitim seti uzerinde degerlendirilir).

Kullanim (Google Colab - NVIDIA L4 GPU):
    !python3 "/content/drive/MyDrive/Colab Notebooks/06_Python_Kodları/47_07B_Simetrik_Yerel_Global_Kontrol.py" --self-test
    !python3 "/content/drive/MyDrive/Colab Notebooks/06_Python_Kodları/47_07B_Simetrik_Yerel_Global_Kontrol.py"
"""

import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'

import hashlib
import io
import json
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
A7_DIR = REPORT / '47_07A_TNSM_EK_MODELLER_VE_MALIYET'

OUT = REPORT / '47_07B_SIMETRIK_YEREL_GLOBAL_KONTROL'

SCHEDULE_HASH = '50b5da74533f8da707d920892719273eb3b9e9c81bf289d5162c9665aaa5201f'
MASK_HASH = '047f1620f4858bb63e990ab36dfd2b1179178e60d40f500c6f32ccb2284249ce'

FIRST = pd.Timestamp('2023-10-09T00:00:00Z')
TRAIN = 631
H = 7
HIDDEN = 32
LR = 1e-3
WD = 1e-4
LOCAL_EPOCHS = 40
LOCAL_BATCH = 32
BASE_SEEDS = [47404, 47414, 47424, 47434, 47444]

WKEY = ['kurum_id', 'tau_utc']
DKEY = ['kurum_id', 'tau_utc', 'gun_ufku']
MET = ['MAE', 'RMSE', 'SMAPE_yuzde', 'WAPE_yuzde', 'MASE', 'R2']


# ---------------------------------------------------------------------------
# Yardimcilar
# ---------------------------------------------------------------------------
def check(cond, msg):
    if not bool(cond):
        raise RuntimeError(msg)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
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
# Mimariler (47.05D ve 47.07A ile birebir ayni sinif tanimlari)
# ---------------------------------------------------------------------------
class ForecastNet(nn.Module):
    def __init__(self, kind, outputs=H):
        super().__init__()
        self.rnn = (nn.LSTM if kind == 'LSTM' else nn.GRU)(1, HIDDEN, batch_first=True)
        self.head = nn.Linear(HIDDEN, outputs)

    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1, :])


class MovingAvg(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x):
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        front = x[:, 0:1, :].repeat(1, pad_left, 1)
        end = x[:, -1:, :].repeat(1, pad_right, 1)
        return self.avg(torch.cat([front, x, end], dim=1).permute(0, 2, 1)).permute(0, 2, 1)


class DLinearNet(nn.Module):
    def __init__(self, seq_len=H, pred_len=H, kernel_size=3):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size)
        self.linear_seasonal = nn.Linear(seq_len, pred_len)
        self.linear_trend = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return self.linear_seasonal(seasonal.squeeze(-1)) + self.linear_trend(trend.squeeze(-1))


class PatchTSTNet(nn.Module):
    def __init__(self, seq_len=H, pred_len=H, patch_len=2, stride=1,
                 d_model=32, nhead=4, num_layers=2, dim_ff=64, dropout=0.1):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.num_patches = (seq_len - patch_len) // stride + 1
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(self.num_patches * d_model, pred_len)

    def forward(self, x):
        z = x.squeeze(-1)
        patches = z.unfold(dimension=1, size=self.patch_len, step=self.stride)
        h = self.patch_embed(patches) + self.pos_embed
        h = self.norm(self.encoder(h))
        return self.head(h.reshape(h.size(0), -1))


def build_model_1day(arch):
    if arch in ('LSTM', 'GRU'):
        return ForecastNet(arch, H)
    if arch == 'DLinear':
        return DLinearNet(seq_len=H, pred_len=H, kernel_size=3)
    if arch == 'PatchTST':
        return PatchTSTNet(seq_len=H, pred_len=H, patch_len=2, stride=1)
    raise ValueError(arch)


def make_tabular_estimator(kind):
    if kind == 'Ridge':
        return Ridge(alpha=1.0)
    return HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=100, max_leaf_nodes=15,
        l2_regularization=1.0, early_stopping=False, random_state=47,
    )


def train_local_neural_one_inst(arch, x_np, y_np, seed, device):
    """Tek bir kurumun 512 cekimi uzerinde GPU-yerlesik hizli yerel egitim."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = build_model_1day(arch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    xt = torch.from_numpy(x_np[:, :, None]).to(device)
    yt = torch.from_numpy(y_np).to(device)
    n = xt.size(0)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    model.train()
    for _ in range(LOCAL_EPOCHS):
        perm = torch.randperm(n, generator=gen, device=device)
        for s in range(0, n, LOCAL_BATCH):
            idx = perm[s: s + LOCAL_BATCH]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(model(xt[idx]), yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.inference_mode():
        z_train_pred = model(xt).cpu().numpy()
    return model, z_train_pred


# ---------------------------------------------------------------------------
# Ana Calistirma
# ---------------------------------------------------------------------------
def main():
    check(torch.cuda.is_available(), 'NVIDIA GPU (Colab L4) gerekli')
    device = torch.device('cuda')
    gpu_name = torch.cuda.get_device_name(0)
    print(f'47.07B Simetrik 2x6 Kontrol & Ezber Denetimi | GPU: {gpu_name}', flush=True)

    # 1. Kilitli protokol ve dosya dogrulamalari
    yp = json.loads((YDIR / '47_04Y_Protokol.json').read_text(encoding='utf-8'))
    sp = YDIR / '47_04Y_Sabit_Egitim_Sirasi.tsv'
    mask_path = MASK_DIR / '47_06A_Ortak_Uygun_Kurum_Haftalar.tsv'
    check(sha256_file(sp) == SCHEDULE_HASH, '47_04Y SHA-256 uyusmadi')
    check(sha256_file(mask_path) == MASK_HASH, '47_06A SHA-256 uyusmadi')

    train_ids = sorted(map(int, yp['train_ids']))
    ds = read_tsv(sp)
    for c in ('kurum_id', 'tau_train_day'):
        ds[c] = ds[c].astype(int)
    mask = read_tsv(mask_path)
    mask['tau_utc'] = pd.to_datetime(mask['tau_utc'], utc=True).map(str)
    mask = mask.sort_values(['tau_utc', 'kurum_id']).reset_index(drop=True)
    test_ids = sorted(mask['kurum_id'].unique().tolist())
    check(len(train_ids) == 269 and len(test_ids) == 256 and len(mask) == 5248, 'Kapsam hatasi')

    # Mevcut referans tahminlerini yukle
    ld = read_tsv(LOCAL_DIR / '47_06B_Yerel_Gunluk.tsv')
    lw = read_tsv(LOCAL_DIR / '47_06B_Yerel_Haftalik.tsv')
    gd = read_tsv(GLOBAL_DIR / '47_06C_Global_Gunluk.tsv')
    gw = read_tsv(GLOBAL_DIR / '47_06C_Global_Haftalik.tsv')
    a7d = read_tsv(A7_DIR / '47_07A_Yeni_Modeller_Gunluk.tsv')
    a7w = read_tsv(A7_DIR / '47_07A_Yeni_Modeller_Haftalik.tsv')
    for _df in (ld, lw, gd, gw, a7d, a7w):
        _df['tau_utc'] = pd.to_datetime(_df['tau_utc'], utc=True).map(str)

    # 2. Arsivden yalnizca 1_day serilerini yukle (269 kurum -> cok hizli!)
    helper_a = runpy.run_path(str(CODE / '47_06A_v1_1_Tarihsel_Test_Ortak_Maske_Denetimi.py'), run_name='__4707B_A__')
    scalers = read_tsv(BDIR / '47_03B_Kurum_Olcek_Egitim_Scaler.tsv').set_index(['kurum_id', 'olcek'])
    axes = helper_a['axes_from_archive']()
    _, n_days, _, _ = helper_a['calendar'](axes)
    check(n_days == 996, '996 gun bekleniyor')

    raw_day = {}
    with tarfile.open(ARCHIVE, 'r|gz') as tar:
        for m in tar:
            if not m.isfile():
                continue
            mt = re.fullmatch(r'institutions/agg_1_day/(\d+)\.csv', m.name.replace('\\', '/').lstrip('./'))
            if not mt:
                continue
            i = int(mt.group(1))
            if i not in train_ids:
                continue
            with tar.extractfile(m) as stream:
                raw_day[i] = helper_a['dense'](io.BytesIO(stream.read()), axes['1_day'], '1_day', n_days)
    check(len(raw_day) == 269, '269 gunluk seri eksik')

    norm_day = {}
    par_day = {}
    caps = {}
    for i in train_ids:
        row = scalers.loc[(i, '1_day')]
        par = {'log_mean_train': float(row['log_mean_train']), 'log_std_train': float(row['log_std_train'])}
        par_day[i] = par
        caps[i] = max(1.0, 5.0 * float(np.nanmax(raw_day[i][:TRAIN])))
        norm_day[i] = scale_log_z(raw_day[i], par).astype(np.float32)

    # Kurum bazli 512 egitim penceresi ve test pencereleri
    train_xy = {}
    for i, g in ds.groupby('kurum_id'):
        i = int(i)
        ts = g['tau_train_day'].to_numpy(np.int64)
        z = norm_day[i]
        a = raw_day[i]
        x_tr = np.stack([z[t - H: t] for t in ts]).astype(np.float32)
        y_tr = np.stack([z[t: t + H] for t in ts]).astype(np.float32)
        y_tr_raw = np.stack([a[t: t + H] for t in ts]).astype(np.float64)
        train_xy[i] = (x_tr, y_tr, y_tr_raw)

    test_idx_by_inst = {}
    for i, g in mask.groupby('kurum_id'):
        i = int(i)
        ix = g.index.to_numpy(np.int64)
        ts = g['tau_day'].to_numpy(np.int64)
        x_te = np.stack([norm_day[i][t - H: t] for t in ts]).astype(np.float32)
        test_idx_by_inst[i] = (ix, ts, x_te)

    wk = mask[WKEY].copy().reset_index(drop=True)
    dk = wk.loc[wk.index.repeat(H)].reset_index(drop=True)
    dk['gun_ufku'] = np.tile(np.arange(1, H + 1), len(wk))
    ld_al = dk.merge(ld[DKEY + ['gercek', 'payda']], on=DKEY, how='left', validate='one_to_one')
    lw_al = wk.merge(lw[WKEY + ['gercek', 'payda']], on=WKEY, how='left', validate='one_to_one')

    daily_preds = ld_al[DKEY + ['gercek', 'payda']].copy()
    weekly_preds = lw_al[WKEY + ['gercek', 'payda']].copy()

    OUT.mkdir(parents=True, exist_ok=True)
    timings = []
    # Genelleme farki (ezber denetimi) icin kurum bazli train MAE kayitlari:
    # {cfg: {inst_id: train_mae}}
    train_mae_map = {}

    # -----------------------------------------------------------------------
    # BOLUM 1: Yerel Sinir Aglari (LSTM, GRU, DLinear, PatchTST | 1_day MIMO7)
    # -----------------------------------------------------------------------
    print('\n--- BOLUM 1: Yerel Sinir Aglari (269 kurum x 4 mimari x 5 seed, L4 GPU) ---', flush=True)
    arch_specs = [('LSTM', 0), ('GRU', 1), ('DLinear', 2), ('PatchTST', 3)]
    for arch, offset in arch_specs:
        cfg_name = f'Local_{arch}_MIMO7@1_day_47Y'
        per_inst_train_maes = {i: [] for i in test_ids}
        n_params_one = sum(p.numel() for p in build_model_1day(arch).parameters() if p.requires_grad)

        for base_seed in BASE_SEEDS:
            init_seed = base_seed + offset
            pred_all = np.empty((len(mask), H), dtype=np.float64)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            t_inf_total = 0.0

            for i in train_ids:
                x_tr, y_tr, y_tr_raw = train_xy[i]
                model, z_tr_pred = train_local_neural_one_inst(arch, x_tr, y_tr, init_seed, device)
                if i in test_idx_by_inst:
                    p_tr_raw = inverse_log_z(z_tr_pred, par_day[i], caps[i])
                    per_inst_train_maes[i].append(float(np.abs(y_tr_raw - p_tr_raw).mean()))

                    ix, _, x_te = test_idx_by_inst[i]
                    ti0 = time.perf_counter()
                    with torch.inference_mode():
                        zz = model(torch.from_numpy(x_te[:, :, None]).to(device)).cpu().numpy()
                    t_inf_total += time.perf_counter() - ti0
                    pred_all[ix] = inverse_log_z(zz, par_day[i], caps[i])
                del model

            torch.cuda.synchronize()
            t_total = time.perf_counter() - t0
            col = f'{cfg_name}__seed_{base_seed}'
            daily_preds[col] = pred_all.ravel()
            weekly_preds[col] = pred_all.sum(axis=1)
            timings.append(dict(
                yapilandirma=cfg_name, base_seed=base_seed, donanim=gpu_name,
                parametre_kurum_basi=n_params_one, parametre_toplam_269=n_params_one * 269,
                egitim_sn_269kurum=t_total - t_inf_total, cikarim_sn=t_inf_total,
            ))
            print(f'  {arch} seed={base_seed}: {t_total:.1f}s (269 kurum)', flush=True)

        train_mae_map[cfg_name] = {i: float(np.mean(v)) for i, v in per_inst_train_maes.items()}

    # -----------------------------------------------------------------------
    # BOLUM 2: Global Ana-Panel Ridge (1_day, lags=(1,2,7) + sin/cos(dow/7))
    # -----------------------------------------------------------------------
    print('\n--- BOLUM 2: Global Ana-Panel Ridge (1_day, lags=(1,2,7) + takvim) ---', flush=True)
    x_rows = []
    y_rows = []
    inst_rows = []
    for i in train_ids:
        z = norm_day[i]
        t_idx = np.arange(7, TRAIN, dtype=np.int64)
        ok = np.isfinite(z[t_idx]) & np.isfinite(z[t_idx - 1]) & np.isfinite(z[t_idx - 2]) & np.isfinite(z[t_idx - 7])
        tt = t_idx[ok]
        dow = tt % 7
        feats = np.column_stack([
            z[tt - 1], z[tt - 2], z[tt - 7],
            np.sin(2.0 * np.pi * dow / 7.0),
            np.cos(2.0 * np.pi * dow / 7.0),
        ])
        x_rows.append(feats)
        y_rows.append(z[tt])
        inst_rows.append(np.full(len(tt), i, dtype=np.int64))

    X_gm = np.vstack(x_rows)
    y_gm = np.concatenate(y_rows)
    I_gm = np.concatenate(inst_rows)

    t0 = time.perf_counter()
    gm_ridge = Ridge(alpha=1.0).fit(X_gm, y_gm)
    t_gm_fit = time.perf_counter() - t0

    # Train MAE (1-adim in-sample, raw olcekte)
    gm_tr_pred_z = gm_ridge.predict(X_gm)
    gm_train_mae = {}
    for i in test_ids:
        sel = (I_gm == i)
        p_raw = inverse_log_z(gm_tr_pred_z[sel], par_day[i], caps[i])
        y_raw = inverse_log_z(y_gm[sel], par_day[i], caps[i])
        gm_train_mae[i] = float(np.abs(y_raw - p_raw).mean())
    train_mae_map['Global_Ridge_Main@1_day'] = gm_train_mae

    # Tarihsel test: 7 adim ozyinelemeli tahmin (47.04B ile birebir ayni kural)
    t_inf0 = time.perf_counter()
    gm_test_pred = np.empty((len(mask), H), dtype=np.float64)
    for row_idx, r in enumerate(mask.itertuples(index=False)):
        i = int(r.kurum_id)
        t0_day = int(r.tau_day)
        par = par_day[i]
        cap = caps[i]
        buf = norm_day[i][t0_day - 7: t0_day].astype(np.float64).tolist()
        for h in range(H):
            t_cur = t0_day + h
            dow = t_cur % 7
            feat = np.array([[buf[-1], buf[-2], buf[-7],
                              np.sin(2.0 * np.pi * dow / 7.0),
                              np.cos(2.0 * np.pi * dow / 7.0)]], dtype=np.float64)
            z_hat = float(gm_ridge.predict(feat)[0])
            raw_hat = float(inverse_log_z(z_hat, par, cap))
            gm_test_pred[row_idx, h] = raw_hat
            buf.append((np.log1p(raw_hat) - par['log_mean_train']) / par['log_std_train'])
    t_gm_inf = time.perf_counter() - t_inf0

    daily_preds['Global_Ridge_Main@1_day'] = gm_test_pred.ravel()
    weekly_preds['Global_Ridge_Main@1_day'] = gm_test_pred.sum(axis=1)
    timings.append(dict(
        yapilandirma='Global_Ridge_Main@1_day', base_seed=0, donanim='CPU',
        parametre_kurum_basi=6, parametre_toplam_269=6,
        egitim_sn_269kurum=t_gm_fit, cikarim_sn=t_gm_inf,
    ))
    print(f'  Global_Ridge_Main@1_day: fit={t_gm_fit:.3f}s (N={len(X_gm)}), inf={t_gm_inf:.3f}s', flush=True)

    # -----------------------------------------------------------------------
    # BOLUM 3: Genelleme Farki (Ezber Denetimi) — Mevcut Global & Tablo Modelleri
    # -----------------------------------------------------------------------
    print('\n--- BOLUM 3: Genelleme Farki (Ezber) Denetimi: 2x6 Tam Matris ---', flush=True)
    # 3a) Mevcut Global Neural checkpoint'leri (47_05D LSTM/GRU + 47_07A DLinear/PatchTST)
    for arch, ckpt_dir, prefix in [
        ('LSTM', D5_DIR, '47_05D_1_day_LSTM_MIMO7'),
        ('GRU', D5_DIR, '47_05D_1_day_GRU_MIMO7'),
        ('DLinear', A7_DIR / 'checkpoints', '47_07A_1_day_DLinear_MIMO7'),
        ('PatchTST', A7_DIR / 'checkpoints', '47_07A_1_day_PatchTST_MIMO7'),
    ]:
        cfg = f'{arch}_MIMO7@1_day'
        inst_maes = {i: [] for i in test_ids}
        for b in BASE_SEEDS:
            cp = ckpt_dir / (f'{prefix}_{b}_Checkpoint.pt' if ckpt_dir == D5_DIR else f'{prefix}_{b}.pt')
            state = torch.load(cp, map_location='cpu', weights_only=True)
            model = build_model_1day(arch).to(device)
            model.load_state_dict(state['model_state'], strict=True)
            model.eval()
            with torch.inference_mode():
                for i in test_ids:
                    x_tr, _, y_tr_raw = train_xy[i]
                    zz = model(torch.from_numpy(x_tr[:, :, None]).to(device)).cpu().numpy()
                    p_raw = inverse_log_z(zz, par_day[i], caps[i])
                    inst_maes[i].append(float(np.abs(y_tr_raw - p_raw).mean()))
            del model
        train_mae_map[cfg] = {i: float(np.mean(v)) for i, v in inst_maes.items()}

    # 3b) Yerel ve Global Tablo Modelleri (Ridge & HGB Direct7 | 1_day 47Y)
    # Yerel kontrol: her kurum kendi 512 cekimi
    for kind in ('Ridge', 'HGB'):
        loc_map = {}
        for i in test_ids:
            x_tr, y_tr, y_tr_raw = train_xy[i]
            fits = [make_tabular_estimator(kind).fit(x_tr, y_tr[:, h]) for h in range(H)]
            p_raw = np.column_stack([inverse_log_z(f.predict(x_tr), par_day[i], caps[i]) for f in fits])
            loc_map[i] = float(np.abs(y_tr_raw - p_raw).mean())
        train_mae_map[f'{kind}_Direct7@1_day_47A'] = loc_map

    # Global kontrol: 269 kurumun 137.728 cekimi
    X_all = np.vstack([train_xy[i][0] for i in train_ids])
    Y_all = np.vstack([train_xy[i][1] for i in train_ids])
    for kind in ('Ridge', 'HGB'):
        fits = [make_tabular_estimator(kind).fit(X_all, Y_all[:, h]) for h in range(H)]
        glob_map = {}
        for i in test_ids:
            x_tr, _, y_tr_raw = train_xy[i]
            p_raw = np.column_stack([inverse_log_z(f.predict(x_tr), par_day[i], caps[i]) for f in fits])
            glob_map[i] = float(np.abs(y_tr_raw - p_raw).mean())
        train_mae_map[f'Global_{kind}_Direct7@1_day_47Y'] = glob_map

    # -----------------------------------------------------------------------
    # BOLUM 4: Puanlama, Eslesik Istatistikler ve Genelleme Tablosu
    # -----------------------------------------------------------------------
    print('\n--- BOLUM 4: Metrikler ve 2x6 Eslesik Karsilastirmalar ---', flush=True)
    write_tsv(daily_preds, OUT / '47_07B_Simetrik_Gunluk.tsv')
    write_tsv(weekly_preds, OUT / '47_07B_Simetrik_Haftalik.tsv')
    write_tsv(pd.DataFrame(timings), OUT / '47_07B_Maliyet.tsv')

    new_cols = [c for c in daily_preds.columns if c not in DKEY + ['gercek', 'payda']]
    raw_rows = []
    for target, df in [('GUN', daily_preds), ('HAFTA', weekly_preds)]:
        for i, g in df.groupby('kurum_id', sort=True):
            den = float(g['payda'].iloc[0])
            y_true = g['gercek'].to_numpy(float)
            for col in new_cols:
                cfg, sep, bstr = col.partition('__seed_')
                m = compute_metrics(y_true, g[col].to_numpy(float), den)
                raw_rows.append(dict(hedef=target, kurum_id=int(i), yapilandirma=cfg,
                                     base_seed=int(bstr) if sep else 0, **m))
    raw_df = pd.DataFrame(raw_rows)
    inst_df = raw_df.groupby(['hedef', 'kurum_id', 'yapilandirma'], as_index=False)[MET].mean()
    macro_df = inst_df.groupby(['hedef', 'yapilandirma'], as_index=False)[MET].mean()
    med_df = inst_df.groupby(['hedef', 'yapilandirma'], as_index=False)['MAE'].median().rename(columns={'MAE': 'medyan_MAE'})
    macro_df = macro_df.merge(med_df, on=['hedef', 'yapilandirma'], how='left')

    # Referans (existing local + global) kurum MAE'lerini topla
    ref_rows = []
    for target, ldf, gdf, a7df in [('GUN', ld, gd, a7d), ('HAFTA', lw, gw, a7w)]:
        for i, g in ldf.groupby('kurum_id', sort=True):
            yt = g['gercek'].to_numpy(float)
            for c in ['Naive_7@ortak', 'Ridge@1_day', 'Ridge_Direct7@1_day_47A', 'Ridge_Recursive1@1_day_47A',
                      'HGB_Direct7@1_day_47A', 'HGB_Recursive1@1_day_47A']:
                ref_rows.append(dict(hedef=target, kurum_id=int(i), yapilandirma=c,
                                     MAE=float(np.abs(yt - g[c].to_numpy(float)).mean())))
        for i, g in gdf.groupby('kurum_id', sort=True):
            yt = g['gercek'].to_numpy(float)
            for cfg in ['LSTM_MIMO7@1_day', 'GRU_MIMO7@1_day']:
                maes = [float(np.abs(yt - g[f'{cfg}__seed_{b}'].to_numpy(float)).mean()) for b in BASE_SEEDS]
                ref_rows.append(dict(hedef=target, kurum_id=int(i), yapilandirma=cfg, MAE=float(np.mean(maes))))
        for i, g in a7df.groupby('kurum_id', sort=True):
            yt = g['gercek'].to_numpy(float)
            for c in ['Global_Ridge_Direct7@1_day_47Y', 'Global_Ridge_Recursive1@1_day_47Y',
                      'Global_HGB_Direct7@1_day_47Y', 'Global_HGB_Recursive1@1_day_47Y']:
                ref_rows.append(dict(hedef=target, kurum_id=int(i), yapilandirma=c,
                                     MAE=float(np.abs(yt - g[c].to_numpy(float)).mean())))
            for cfg in ['DLinear_MIMO7@1_day', 'PatchTST_MIMO7@1_day']:
                maes = [float(np.abs(yt - g[f'{cfg}__seed_{b}'].to_numpy(float)).mean()) for b in BASE_SEEDS]
                ref_rows.append(dict(hedef=target, kurum_id=int(i), yapilandirma=cfg, MAE=float(np.mean(maes))))

    all_inst = pd.concat([inst_df[['hedef', 'kurum_id', 'yapilandirma', 'MAE']], pd.DataFrame(ref_rows)], ignore_index=True)

    # 2x6 Simetrik Yerel vs Global eslesik karsilastirmalar
    sym_pairs = [
        ('Ridge_Direct7@1_day_47A', 'Global_Ridge_Direct7@1_day_47Y'),
        ('Ridge_Recursive1@1_day_47A', 'Global_Ridge_Recursive1@1_day_47Y'),
        ('HGB_Direct7@1_day_47A', 'Global_HGB_Direct7@1_day_47Y'),
        ('HGB_Recursive1@1_day_47A', 'Global_HGB_Recursive1@1_day_47Y'),
        ('Local_LSTM_MIMO7@1_day_47Y', 'LSTM_MIMO7@1_day'),
        ('Local_GRU_MIMO7@1_day_47Y', 'GRU_MIMO7@1_day'),
        ('Local_DLinear_MIMO7@1_day_47Y', 'DLinear_MIMO7@1_day'),
        ('Local_PatchTST_MIMO7@1_day_47Y', 'PatchTST_MIMO7@1_day'),
        ('Ridge@1_day', 'Global_Ridge_Main@1_day'),
        ('Naive_7@ortak', 'Global_Ridge_Main@1_day'),
        ('Naive_7@ortak', 'Local_LSTM_MIMO7@1_day_47Y'),
        ('Naive_7@ortak', 'Local_GRU_MIMO7@1_day_47Y'),
        ('Naive_7@ortak', 'Local_DLinear_MIMO7@1_day_47Y'),
        ('Naive_7@ortak', 'Local_PatchTST_MIMO7@1_day_47Y'),
    ]

    rng = np.random.default_rng(47)
    draws = rng.integers(0, 256, size=(10000, 256))
    pair_rows = []
    for target in ('GUN', 'HAFTA'):
        piv = all_inst[all_inst['hedef'] == target].pivot(index='kurum_id', columns='yapilandirma', values='MAE').sort_index()
        for ref, cmp_m in sym_pairs:
            delta = (piv[cmp_m] - piv[ref]).to_numpy(float)
            lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            pval = 1.0 if np.all(delta == 0) else float(wilcoxon(delta, alternative='two-sided', zero_method='wilcox').pvalue)
            pair_rows.append(dict(
                hedef=target, ref=ref, cmp=cmp_m,
                ref_MAE=float(piv[ref].mean()), cmp_MAE=float(piv[cmp_m].mean()),
                ort_fark=float(delta.mean()), medyan_fark=float(np.median(delta)),
                CI95_alt=float(lo), CI95_ust=float(hi),
                cmp_iyi=int((delta < 0).sum()), ref_iyi=int((delta > 0).sum()),
                p_wilcoxon=pval,
            ))
    pair_df = pd.DataFrame(pair_rows)
    pair_df['p_holm_hedef'] = pair_df.groupby('hedef')['p_wilcoxon'].transform(holm_correction)

    # Genelleme farki (Ezber Denetimi) ozet tablosu (GUN hedefi, 256 ortak kurum)
    gun_piv = all_inst[all_inst['hedef'] == 'GUN'].pivot(index='kurum_id', columns='yapilandirma', values='MAE').sort_index()
    gen_rows = []
    for cfg, tr_dict in sorted(train_mae_map.items()):
        tr_s = pd.Series(tr_dict).reindex(test_ids)
        te_s = gun_piv[cfg].reindex(test_ids)
        ratios = te_s / tr_s.replace(0, np.nan)
        gen_rows.append(dict(
            yapilandirma=cfg,
            train_makro_MAE=float(tr_s.mean()),
            test_makro_MAE=float(te_s.mean()),
            genelleme_farki=float((te_s - tr_s).mean()),
            makro_test_bolu_train=float(te_s.mean() / tr_s.mean()),
            medyan_kurum_test_bolu_train=float(ratios.median()),
        ))
    gen_df = pd.DataFrame(gen_rows).sort_values('makro_test_bolu_train')

    write_tsv(macro_df, OUT / '47_07B_Makro_Metrikler.tsv')
    write_tsv(pair_df, OUT / '47_07B_Simetrik_Yerel_vs_Global.tsv')
    write_tsv(gen_df, OUT / '47_07B_Genelleme_Farki_Ezber_Denetimi.tsv')
    write_json(dict(
        status='COMPLETE',
        created_utc=datetime.now(timezone.utc).isoformat(),
        gpu=gpu_name,
        local_epochs=LOCAL_EPOCHS,
        local_batch=LOCAL_BATCH,
        schedule_sha256=SCHEDULE_HASH,
        mask_sha256=MASK_HASH,
    ), OUT / '47_07B_Protokol.json')

    print('\n================ YENI YEREL & GLOBAL ANA-PANEL MAKRO METRIKLER ================')
    print(macro_df.sort_values(['hedef', 'MAE']).to_string(index=False))
    print('\n================ 2x6 SIMETRIK YEREL vs GLOBAL (negatif = Global iyi) ================')
    print(pair_df[['hedef', 'ref', 'cmp', 'ref_MAE', 'cmp_MAE', 'ort_fark', 'cmp_iyi', 'p_holm_hedef']].to_string(index=False))
    print('\n================ EZBER / GENELLEME FARKI DENETIMI (GUN, 256 KURUM) ================')
    print(gen_df.to_string(index=False))
    print(f'\nTAMAMLANDI! Ciktilar: {OUT}', flush=True)


def selftest():
    torch.manual_seed(47)
    x = torch.randn(4, H, 1)
    for arch in ('LSTM', 'GRU', 'DLinear', 'PatchTST'):
        m = build_model_1day(arch)
        out = m(x)
        check(out.shape == (4, H), f'{arch} boyut hatasi')
    print('47.07B SELFTEST PASS: LSTM, GRU, DLinear, PatchTST 1_day mimarileri dogrulandi.')


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        selftest()
    else:
        main()
