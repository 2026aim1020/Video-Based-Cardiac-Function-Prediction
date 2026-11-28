"""
  python src/train.py --model r2plus1d --name baseline
  python src/train.py --model mamba    --name mamba
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from data import ROOT_DEFAULT, EchoDataset
from engine import bin_weights, compute_loss, predict
from metrics import all_metrics
from models import build_model, count_params

PROJECT = Path(__file__).resolve().parent.parent


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="r2plus1d", choices=["r2plus1d", "r3d", "mamba"])
    p.add_argument("--name", default=None)
    p.add_argument("--root", default=str(ROOT_DEFAULT))
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--period", type=int, default=2)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--val_clips", type=int, default=4)
    p.add_argument("--test_clips", type=int, default=10)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--subset", type=int, default=0, help="debug: use first N videos of each split")
    p.add_argument("--seed", type=int, default=0)
    # proposed-model options
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--grid", type=int, default=4)
    p.add_argument("--pool", default=None, choices=["attn", "mean"])
    p.add_argument("--loss", default=None, choices=["mse", "huber"])
    p.add_argument("--weighted", type=int, default=None, help="1: inverse-frequency EF-bin weights")
    p.add_argument("--aux_w", type=float, default=None, help="weight of ESV/EDV auxiliary loss")
    p.add_argument("--cons_w", type=float, default=None, help="weight of EF-consistency loss")
    a = p.parse_args()
    mamba = a.model == "mamba"  # baseline follows [2]: plain MSE; proposed uses the innovations
    a.pool = a.pool or ("attn" if mamba else "mean")
    a.loss = a.loss or ("huber" if mamba else "mse")
    a.weighted = (1 if mamba else 0) if a.weighted is None else a.weighted
    a.aux_w = (0.3 if mamba else 0.0) if a.aux_w is None else a.aux_w
    a.cons_w = (0.1 if mamba else 0.0) if a.cons_w is None else a.cons_w
    a.name = a.name or a.model
    return a


def main():
    args = get_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not args.no_amp) and dev.type == "cuda"
    out_dir = PROJECT / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={dev}  out={out_dir}")

    mk = lambda split, **kw: EchoDataset(args.root, split, args.frames, args.period, max_n=args.subset, **kw)
    ds_tr = mk("train", train=True)
    ds_va = mk("val", n_clips=args.val_clips)
    ds_te = mk("test", n_clips=args.test_clips)
    dl = lambda ds, bs, sh: DataLoader(ds, bs, shuffle=sh, num_workers=args.workers, pin_memory=dev.type == "cuda",
                                       drop_last=sh, persistent_workers=args.workers > 0)
    dl_tr, dl_va, dl_te = dl(ds_tr, args.bs, True), dl(ds_va, max(args.bs // 2, 1), False), dl(ds_te, max(args.bs // 2, 1), False)

    tr = ds_tr.df
    stats = np.stack([tr[c].values for c in ("EF", "ESV", "EDV")], 1)
    model = build_model(args.model, dim=args.dim, depth=args.depth, pool=args.pool, grid=args.grid,
                        aux=args.aux_w > 0, pretrained=args.pretrained).to(dev)
    model.set_stats(stats.mean(0), stats.std(0))
    bw = bin_weights(tr["EF"].values)
    n_params = count_params(model)
    print(f"{args.model}: {n_params/1e6:.2f}M params | bins weights {bw.numpy().round(2)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total = args.epochs * len(dl_tr)
    warm = len(dl_tr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    hist, best, t_train = [], 1e9, 0.0
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(args.epochs):
        model.train()
        t0, run = time.time(), []
        for x, y, _ in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, enabled=amp):
                out = model(x)
            loss, _ = compute_loss(args, model, out, y, bw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            run.append(loss.item())
        ep_time = time.time() - t0
        t_train += ep_time
        vdf, _ = predict(model, dl_va, dev, amp)
        m = all_metrics(vdf.EF, vdf.pred)
        hist.append({"epoch": ep + 1, "train_loss": float(np.mean(run)), "val_MAE": m["MAE"], "val_R2": m["R2"], "epoch_time_s": ep_time})
        print(f"ep {ep+1:3d} loss {np.mean(run):.4f} | val MAE {m['MAE']:.3f} RMSE {m['RMSE']:.3f} R2 {m['R2']:.3f} | {ep_time:.0f}s", flush=True)
        if m["MAE"] < best:
            best = m["MAE"]
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": ep + 1}, out_dir / "best.pt")
            vdf.to_csv(out_dir / "preds_val.csv", index=False)
        pd.DataFrame(hist).to_csv(out_dir / "history.csv", index=False)

    peak_mem = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else float("nan")
    ck = torch.load(out_dir / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tdf, sec_per_video = predict(model, dl_te, dev, amp)  # TEST set used once
    tdf.to_csv(out_dir / "preds_test.csv", index=False)
    res = {"best_epoch": ck["epoch"], "val_MAE": best, "test": all_metrics(tdf.EF, tdf.pred),
           "params_M": n_params / 1e6, "train_time_total_s": t_train, "train_time_per_epoch_s": t_train / args.epochs,
           "infer_s_per_video_incl_io": sec_per_video, "train_peak_gpu_MB": peak_mem,
           "test_peak_gpu_MB": torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else float("nan"),
           "args": vars(args)}
    json.dump(res, open(out_dir / "results.json", "w"), indent=2)
    print(json.dumps(res["test"], indent=2))


if __name__ == "__main__":
    main()
