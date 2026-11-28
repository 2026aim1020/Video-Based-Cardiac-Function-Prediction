"""Compare baseline vs proposed on the test set: table, plots, statistical tests, worst cases.

  python src/evaluate.py --base runs/baseline --prop runs/mamba
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import all_metrics, paired_tests

PROJECT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/baseline")
    ap.add_argument("--prop", default="runs/mamba")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    bdir, pdir, out = PROJECT / a.base, PROJECT / a.prop, PROJECT / a.out
    out.mkdir(exist_ok=True)
    B = pd.read_csv(bdir / "preds_test.csv").set_index("FileName")
    P = pd.read_csv(pdir / "preds_test.csv").set_index("FileName")
    P = P.loc[B.index]
    y = B.EF.values

    mb, mp = all_metrics(y, B.pred), all_metrics(y, P.pred)
    table = pd.DataFrame({"3D-CNN baseline": mb, "EchoMamba (proposed)": mp})
    eff = {}
    for k, d in (("3D-CNN baseline", bdir), ("EchoMamba (proposed)", pdir)):
        r = json.load(open(d / "results.json"))
        eff[k] = {"params_M": r["params_M"], "train_time_per_epoch_s": r["train_time_per_epoch_s"],
                  "infer_s_per_video_incl_io": r["infer_s_per_video_incl_io"], "train_peak_gpu_MB": r["train_peak_gpu_MB"]}
    table = pd.concat([table, pd.DataFrame(eff)])
    table.to_csv(out / "comparison_table.csv")
    tests = paired_tests(y, B.pred.values, P.pred.values)
    json.dump(tests, open(out / "statistical_tests.json", "w"), indent=2)
    with open(out / "comparison_table.md", "w") as f:
        f.write(table.round(4).to_markdown() + "\n\n```\n" + json.dumps(tests, indent=2) + "\n```\n")
    print(table.round(4).to_string()); print(json.dumps(tests, indent=2))

    # scatter + Bland-Altman
    fig, ax = plt.subplots(2, 2, figsize=(11, 10))
    for j, (nm, D, m) in enumerate([("3D-CNN baseline", B, mb), ("EchoMamba", P, mp)]):
        s = ax[0, j]
        s.scatter(y, D.pred, s=6, alpha=.4); s.plot([10, 90], [10, 90], "r--")
        s.set(xlabel="actual EF (%)", ylabel="predicted EF (%)", title=f"{nm}  R2={m['R2']:.3f}  MAE={m['MAE']:.2f}")
        b = ax[1, j]
        mean, diff = (y + D.pred) / 2, D.pred - y
        b.scatter(mean, diff, s=6, alpha=.4)
        for v, ls in ((m["BA_bias"], "-"), (m["BA_LoA_low"], "--"), (m["BA_LoA_high"], "--")):
            b.axhline(v, color="r", ls=ls)
        b.set(xlabel="mean of actual and predicted EF (%)", ylabel="predicted - actual (%)",
              title=f"Bland-Altman: bias {m['BA_bias']:.2f}, LoA [{m['BA_LoA_low']:.1f}, {m['BA_LoA_high']:.1f}]")
    plt.tight_layout(); plt.savefig(out / "scatter_bland_altman.png", dpi=150); plt.close()

    # error by EF range
    keys = ["MAE_low", "MAE_mid", "MAE_normal"]
    x = np.arange(3)
    plt.figure(figsize=(5, 4))
    plt.bar(x - .2, [mb[k] for k in keys], .4, label="baseline"); plt.bar(x + .2, [mp[k] for k in keys], .4, label="EchoMamba")
    plt.xticks(x, ["low <40", "mid 40-55", "normal >=55"]); plt.ylabel("MAE (EF %)"); plt.legend()
    plt.tight_layout(); plt.savefig(out / "mae_by_range.png", dpi=150); plt.close()

    # largest errors
    W = pd.DataFrame({"EF": y, "pred_base": B.pred.values, "pred_prop": P.pred.values}, index=B.index)
    W["err_base"], W["err_prop"] = (W.pred_base - W.EF).abs(), (W.pred_prop - W.EF).abs()
    W["max_err"] = W[["err_base", "err_prop"]].max(1)
    W.sort_values("max_err", ascending=False).head(25).to_csv(out / "largest_errors.csv")
    print("\nlargest errors:\n", W.sort_values("max_err", ascending=False).head(10).round(2).to_string())


if __name__ == "__main__":
    main()
