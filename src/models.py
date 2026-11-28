"""Baseline 3D-CNN (R(2+1)D / R3D) and proposed EchoMamba (factorised bidirectional
spatio-temporal Mamba with attention pooling and multi-task heads)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.models.video import r2plus1d_18, r3d_18


class _Norm(nn.Module):
    """Holds target mean/std for (EF, ESV, EDV); networks regress standardised values."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mu", torch.tensor([55.6, 30.0, 65.0]))
        self.register_buffer("sd", torch.tensor([12.5, 20.0, 30.0]))

    def set_stats(self, mu, sd):
        self.mu.copy_(torch.as_tensor(mu, dtype=torch.float32))
        self.sd.copy_(torch.as_tensor(sd, dtype=torch.float32))


# ----------------------------------------------------------------------------------
# Baseline
# ----------------------------------------------------------------------------------
class VideoCNN(_Norm):
    """Spatial+temporal features: factorised (2+1)D (or full 3D) residual convs.
    Aggregation: global average pool over (T,H,W). Prediction: linear layer -> EF."""

    def __init__(self, arch="r2plus1d_18", pretrained=False):
        super().__init__()
        ctor = {"r2plus1d_18": r2plus1d_18, "r3d_18": r3d_18}[arch]
        self.net = ctor(weights="KINETICS400_V1" if pretrained else None)
        self.net.fc = nn.Linear(512, 1)
        nn.init.zeros_(self.net.fc.weight)
        nn.init.zeros_(self.net.fc.bias)

    def forward(self, x):  # x: (B, T, H, W)
        x = x.unsqueeze(1).expand(-1, 3, -1, -1, -1)
        z = self.net(x).squeeze(1)
        return {"ef": z.float() * self.sd[0] + self.mu[0], "esv": None, "edv": None}



class MambaBlock(nn.Module):
    def __init__(self, d, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.di, self.n = expand * d, d_state
        self.dt_rank = math.ceil(d / 16)
        self.in_proj = nn.Linear(d, 2 * self.di, bias=False)
        self.conv = nn.Conv1d(self.di, self.di, d_conv, groups=self.di, padding=d_conv - 1)
        self.x_proj = nn.Linear(self.di, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.di)
        dt = torch.exp(torch.rand(self.di) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, d_state + 1).float()).repeat(self.di, 1))
        self.D = nn.Parameter(torch.ones(self.di))
        self.out_proj = nn.Linear(self.di, d, bias=False)

    def scan(self, u):  # u: (B, L, di)
        with torch.autocast(device_type=u.device.type, enabled=False):
            u = u.float()
            dt, Bm, Cm = self.x_proj(u).split([self.dt_rank, self.n, self.n], -1)
            dt = F.softplus(self.dt_proj(dt))  # (B, L, di)
            A = -torch.exp(self.A_log.float())  # (di, n)
            dtu = dt * u
            h = u.new_zeros(u.shape[0], self.di, self.n)
            ys = []
            for t in range(u.shape[1]):
                h = torch.exp(dt[:, t, :, None] * A) * h + dtu[:, t, :, None] * Bm[:, t, None, :]
                ys.append((h * Cm[:, t, None, :]).sum(-1))
            return torch.stack(ys, 1) + u * self.D

    def forward(self, x):  # (B, L, d)
        L = x.shape[1]
        u, z = self.in_proj(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))
        return self.out_proj(self.scan(u).to(z.dtype) * F.silu(z))


class BiMamba(nn.Module):
    """Pre-norm residual bidirectional Mamba (forward + reversed scan)."""

    def __init__(self, d, d_state=16):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fwd, self.bwd = MambaBlock(d, d_state), MambaBlock(d, d_state)

    def forward(self, x):
        h = self.norm(x)
        return x + self.fwd(h) + self.bwd(h.flip(1)).flip(1)


class STBlock(nn.Module):
    """Factorised spatio-temporal block: BiMamba over the S tokens inside each frame,
    BiMamba over the T frames at each spatial token, then an MLP."""

    def __init__(self, d, d_state=16):
        super().__init__()
        self.spatial, self.temporal = BiMamba(d, d_state), BiMamba(d, d_state)
        self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):  # (B, T, S, d)
        B, T, S, d = x.shape
        x = self.spatial(x.reshape(B * T, S, d)).view(B, T, S, d)
        x = self.temporal(x.transpose(1, 2).reshape(B * S, T, d)).view(B, S, T, d).transpose(1, 2)
        return x + self.mlp(x)


class EchoMamba(_Norm):
    """
    Spatial feature extraction : per-frame ResNet-18 stem (up to layer3) -> grid x grid tokens
    Temporal feature extraction: bidirectional Mamba over frames at every spatial token
    Spatial-temporal learning  : alternating spatial / temporal BiMamba (factorised ST blocks)
    Video-level aggregation    : learned attention pooling over frames (or mean)
    Prediction                 : EF head (+ auxiliary ESV, EDV heads when aux=True)
    """

    def __init__(self, dim=128, depth=2, d_state=16, grid=4, pool="attn", aux=True, pretrained=False):
        super().__init__()
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        w = r.conv1.weight.data.sum(1, keepdim=True)
        r.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        if pretrained:
            r.conv1.weight.data.copy_(w)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        self.grid, self.pool, self.aux = grid, pool, aux
        self.proj = nn.Linear(256, dim)
        self.pos = nn.Parameter(torch.zeros(1, 1, grid * grid, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([STBlock(dim, d_state) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        if pool == "attn":
            self.att = nn.Linear(dim, 1)
        self.head = nn.Linear(dim, 3 if aux else 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):  # x: (B, T, H, W)
        B, T, H, W = x.shape
        f = self.stem(x.reshape(B * T, 1, H, W))
        f = F.adaptive_avg_pool2d(f, self.grid).flatten(2).transpose(1, 2)  # (BT, S, 256)
        t = self.proj(f).view(B, T, self.grid ** 2, -1) + self.pos
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t).mean(2)  # (B, T, d)
        if self.pool == "attn":
            a = torch.softmax(self.att(t).squeeze(-1).float(), 1).to(t.dtype)
            v = (a.unsqueeze(-1) * t).sum(1)
        else:
            v = t.mean(1)
        o = self.head(v).float()
        out = {"ef": o[:, 0] * self.sd[0] + self.mu[0], "esv": None, "edv": None}
        if self.aux:
            out["esv"] = o[:, 1] * self.sd[1] + self.mu[1]
            out["edv"] = o[:, 2] * self.sd[2] + self.mu[2]
        return out


def build_model(name, **kw):
    if name in ("r2plus1d", "r2plus1d_18"):
        return VideoCNN("r2plus1d_18", kw.get("pretrained", False))
    if name in ("r3d", "r3d_18"):
        return VideoCNN("r3d_18", kw.get("pretrained", False))
    if name == "mamba":
        return EchoMamba(kw.get("dim", 128), kw.get("depth", 2), 16, kw.get("grid", 4),
                         kw.get("pool", "attn"), kw.get("aux", True), kw.get("pretrained", False))
    raise ValueError(name)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
