"""All evaluation metrics (video level)."""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

LOW, NORMAL = 40.0, 55.0  # EF ranges: low < 40 <= mid < 55 <= normal (ASE-style cut-offs)


def regression_metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    mse = float(np.mean(e ** 2))
    bias, sd = float(e.mean()), float(e.std(ddof=1))
    return {
        "MAE": float(np.abs(e).mean()),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        "MAPE(%)": float(np.mean(np.abs(e) / np.maximum(y, 1e-6)) * 100),
        "Pearson": float(stats.pearsonr(y, p)[0]),
        "Spearman": float(stats.spearmanr(y, p)[0]),
        "BA_bias": bias,
        "BA_SD": sd,
        "BA_LoA_low": bias - 1.96 * sd,
        "BA_LoA_high": bias + 1.96 * sd,
    }


def reduced_ef_metrics(y, p, thr=50.0):
    y, p = np.asarray(y, float), np.asarray(p, float)
    pos, pred = y < thr, p < thr
    tp, fn = (pos & pred).sum(), (pos & ~pred).sum()
    tn, fp = (~pos & ~pred).sum(), (~pos & pred).sum()
    return {
        "AUC(EF<50)": float(roc_auc_score(pos, -p)),
        "Sensitivity": float(tp / max(tp + fn, 1)),
        "Specificity": float(tn / max(tn + fp, 1)),
        "Accuracy": float((tp + tn) / len(y)),
    }


def mae_by_range(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    out = {}
    for key, m in [("low", y < LOW), ("mid", (y >= LOW) & (y < NORMAL)), ("normal", y >= NORMAL)]:
        out[f"MAE_{key}"] = float(np.abs(p[m] - y[m]).mean()) if m.any() else float("nan")
        out[f"n_{key}"] = int(m.sum())
    return out


def all_metrics(y, p):
    return {**regression_metrics(y, p), **reduced_ef_metrics(y, p), **mae_by_range(y, p)}


def paired_tests(y, p_base, p_prop, n_boot=10000, seed=0):
    """Paired comparison of two models on the same test videos."""
    y, pb, pp = (np.asarray(v, float) for v in (y, p_base, p_prop))
    eb, ep = np.abs(pb - y), np.abs(pp - y)
    rng = np.random.default_rng(seed)
    n = len(y)
    d_mae, d_rmse, d_r2 = [], [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yy = y[i]
        sst = ((yy - yy.mean()) ** 2).sum()
        d_mae.append(eb[i].mean() - ep[i].mean())
        d_rmse.append(np.sqrt(((pb[i] - yy) ** 2).mean()) - np.sqrt(((pp[i] - yy) ** 2).mean()))
        d_r2.append((1 - ((pp[i] - yy) ** 2).sum() / sst) - (1 - ((pb[i] - yy) ** 2).sum() / sst))
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {
        "wilcoxon_p_abs_err": float(stats.wilcoxon(eb, ep).pvalue),
        "paired_t_p_abs_err": float(stats.ttest_rel(eb, ep).pvalue),
        "MAE_gain_base_minus_prop": float(eb.mean() - ep.mean()),
        "MAE_gain_95CI": ci(d_mae),
        "RMSE_gain_95CI": ci(d_rmse),
        "R2_gain_prop_minus_base_95CI": ci(d_r2),
    }
