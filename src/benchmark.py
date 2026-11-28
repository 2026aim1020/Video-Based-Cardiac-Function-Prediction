"""Model efficiency vs clip length (random inputs).

  python src/benchmark.py
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from models import build_model, count_params

PROJECT = Path(__file__).resolve().parent.parent


def bench(model, T, bs, dev, train):
    x = torch.randn(bs, T, 112, 112, device=dev)
    if dev.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model.train(train)
    times = []
    for i in range(4):
        t0 = time.time()
        with torch.set_grad_enabled(train), torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            out = model(x)["ef"].sum()
        if train:
            out.backward()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        if i:  # skip warm-up
            times.append(time.time() - t0)
    mem = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else float("nan")
    return sum(times) / len(times), mem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", type=int, default=[16, 32, 64, 128])
    ap.add_argument("--train_bs", type=int, default=8)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name in ("r2plus1d", "mamba"):
        model = build_model(name).to(dev)
        for T in a.frames:
            try:
                tt, tm = bench(model, T, a.train_bs, dev, True)
                it, im = bench(model, T, 1, dev, False)
            except RuntimeError as e:  # e.g. CUDA OOM at long clips
                print(name, T, "failed:", str(e)[:60]); tt = tm = it = im = float("nan")
                torch.cuda.empty_cache()
            rows.append({"model": name, "params_M": count_params(model) / 1e6, "frames": T,
                         f"train_s_per_batch{a.train_bs}": tt, "train_peak_MB": tm,
                         "infer_s_per_video": it, "infer_peak_MB": im})
            print(rows[-1], flush=True)
    out = PROJECT / "results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "efficiency.csv", index=False)


if __name__ == "__main__":
    main()
