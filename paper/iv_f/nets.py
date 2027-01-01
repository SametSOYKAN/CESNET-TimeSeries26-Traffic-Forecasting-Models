"""Daily networks following the archived 47.05D and 47.07A definitions."""
import torch
from torch import nn
H=7
HIDDEN=32
PER={'1_day':1}
def check(c,m):
    if not c:raise ValueError(m)
class ForecastNet(nn.Module):
    def __init__(self,kind,outputs=H):
        super().__init__();self.rnn=(nn.LSTM if kind=='LSTM' else nn.GRU)(1,HIDDEN,batch_first=True);self.head=nn.Linear(HIDDEN,outputs)
    def forward(self,x):return self.head(self.rnn(x)[0][:,-1,:])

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

