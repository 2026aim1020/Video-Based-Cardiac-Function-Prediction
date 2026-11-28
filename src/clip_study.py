"""Clip-length / sampling-period study for trained checkpoints (default: VAL split).

  python src/clip_study.py --runs baseline mamba --split val
--split test  for the final report.
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from data import ROOT_DEFAULT, EchoDataset
from engine import load_checkpoint, predict
from metrics import all_metrics

PROJECT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["baseline", "mamba"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--frames", nargs="+", type=int, default=[16, 32, 48, 64, 96])
    ap.add_argument("--periods", nargs="+", type=int, default=[1, 2, 4])
    ap.add_argument("--clips", type=int, default=4)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--subset", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for run in a.runs:
        # model, args = load_checkpoint(PROJECT / "runs" / run / "best.pt", dev)
        ck = PROJECT / "runs" / run / "best.pt"
        if not ck.exists():
            print(f"skip {run}: {ck} not found")
            continue
        model, args = load_checkpoint(ck, dev)
        for Pd in a.periods:
            for Fr in a.frames:
                ds = EchoDataset(ROOT_DEFAULT, a.split, Fr, Pd, n_clips=a.clips, max_n=a.subset)
                dl = DataLoader(ds, a.bs, num_workers=a.workers)
                if dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                # df, spv = predict(model, dl, dev)
                try:
                    df, spv = predict(model, dl, dev)
                except RuntimeError as e:  # e.g. CUDA OOM
                    print(f"{run} F={Fr} P={Pd} failed: {str(e)[:100]}")
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    continue
                m = all_metrics(df.EF, df.pred)
                rows.append({"run": run, "frames": Fr, "period": Pd, "MAE": m["MAE"], "RMSE": m["RMSE"], "R2": m["R2"],
                             "AUC": m["AUC(EF<50)"], "s_per_video": spv,
                             "peak_MB": torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else float("nan")})
                print(rows[-1], flush=True)
    out = PROJECT / "results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"clip_study_{a.split}.csv", index=False)


if __name__ == "__main__":
    main()
