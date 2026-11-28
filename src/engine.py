"""Shared helpers: video-level prediction, loss, checkpoint loading."""
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models import build_model

EDGES = torch.tensor([30.0, 40.0, 50.0, 60.0, 70.0])  # EF bins for low-EF re-weighting


def bin_weights(train_ef, power=0.5):
    """Per-bin weights ~ (1/frequency)^power, normalised to mean 1 over training set."""
    idx = np.digitize(train_ef, EDGES.numpy())
    cnt = np.bincount(idx, minlength=len(EDGES) + 1).astype(float) + 1
    w = (cnt.sum() / (len(cnt) * cnt)) ** power
    w = w / (w[idx].mean())
    return torch.tensor(w, dtype=torch.float32)


def sample_weights(ef, bw):
    return bw.to(ef.device)[torch.bucketize(ef, EDGES.to(ef.device))]


def compute_loss(args, model, out, tgt, bw):
    mu, sd = model.mu, model.sd
    z = lambda v, i: (v - mu[i]) / sd[i]
    hub = lambda r: F.smooth_l1_loss(r, torch.zeros_like(r), beta=1.0, reduction="none")
    r = z(out["ef"], 0) - z(tgt[:, 0], 0)
    per = r ** 2 if args.loss == "mse" else hub(r)
    w = sample_weights(tgt[:, 0], bw) if args.weighted else torch.ones_like(per)
    loss = (per * w).mean()
    parts = {"ef": float(loss)}
    if out["esv"] is not None and args.aux_w > 0:
        aux = hub(z(out["esv"], 1) - z(tgt[:, 1], 1)).mean() + hub(z(out["edv"], 2) - z(tgt[:, 2], 2)).mean()
        loss = loss + args.aux_w * aux
        parts["aux"] = float(aux)
        if args.cons_w > 0:  # EF implied by predicted volumes must agree with the EF head
            edv = out["edv"].clamp(min=1.0)
            ef_c = 100.0 * (edv - out["esv"]) / edv
            cons = hub((ef_c - out["ef"]) / sd[0]).mean()
            loss = loss + args.cons_w * cons
            parts["cons"] = float(cons)
    return loss, parts


@torch.no_grad()
def predict(model, loader, device, amp=True):
    """Video-level EF prediction: mean of the K clip predictions of each video."""
    model.eval()
    rows, t0, n = [], time.time(), 0
    for x, y, name in loader:
        B, K, T, H, W = x.shape
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            out = model(x.to(device, non_blocking=True).view(B * K, T, H, W))
        p = out["ef"].float().view(B, K).mean(1).cpu().numpy()
        for i in range(B):
            rows.append((name[i], float(y[i, 0]), float(p[i]), float(y[i, 1]), float(y[i, 2])))
        n += B
    if device.type == "cuda":
        torch.cuda.synchronize()
    df = pd.DataFrame(rows, columns=["FileName", "EF", "pred", "ESV", "EDV"])
    return df, (time.time() - t0) / max(n, 1)  # seconds per video (incl. data loading)


def load_checkpoint(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    a = ck["args"]
    model = build_model(a["model"], dim=a.get("dim", 128), depth=a.get("depth", 2), pool=a.get("pool", "attn"),
                        aux=a.get("aux_w", 0) > 0, grid=a.get("grid", 4)).to(device)
    model.load_state_dict(ck["model"])
    return model, a
