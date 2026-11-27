"""
Interpretability diagnostics for the Subset Mixture Model.

The learned weights are a *global* distribution over correlated subset
estimators, not an ANOVA decomposition. We summarize them with concentration
and order-level diagnostics that read honestly whether the weights are
concentrated or diffuse.
"""

import numpy as np
import pandas as pd


def weight_table(subsets, weight_vector, top_k=None):
    """DataFrame of subsets ranked by learned weight, with cumulative mass."""
    pi = _to_np(weight_vector)
    rows = [
        dict(subset=s, order=len(s), weight=float(pi[i]))
        for i, s in enumerate(subsets)
    ]
    df = pd.DataFrame(rows).sort_values("weight", ascending=False).reset_index(drop=True)
    df["cumulative_weight"] = df["weight"].cumsum()
    return df.head(top_k) if top_k else df


def weight_diagnostics(subsets, weight_vector):
    """
    Global interaction-resolution diagnostics:
        H       : Shannon entropy of pi (nats),
        N_eff   : effective number of active subsets = exp(H) in [1, |S|],
        HHI     : Herfindahl-Hirschman index sum pi_s^2 in [1/|S|, 1],
        max_H   : log|S| (entropy of the uniform distribution),
        order_mass : dict {k: M_k = sum_{|s|=k} pi_s}.
    """
    pi = _to_np(weight_vector)
    p = np.clip(pi, 1e-12, None)
    H = float(-(p * np.log(p)).sum())
    orders = np.array([len(s) for s in subsets])
    order_mass = {int(k): float(pi[orders == k].sum()) for k in np.unique(orders)}
    return dict(
        H=H,
        N_eff=float(np.exp(H)),
        HHI=float((pi ** 2).sum()),
        max_H=float(np.log(len(pi))),
        order_mass=order_mass,
    )


def explain_prediction(predictor, row_df):
    """Per-subset local contribution breakdown for one test row."""
    return predictor.explain(row_df)


def calibration_stats(y_true, y_mean, y_std, levels=None):
    """Empirical vs nominal coverage of Gaussian-approx intervals at each level."""
    from scipy.stats import norm

    if levels is None:
        levels = [0.5, 0.8, 0.9, 0.95, 0.99]
    y_true = np.asarray(y_true); y_mean = np.asarray(y_mean); y_std = np.asarray(y_std)
    rows = []
    for lv in levels:
        z = norm.ppf(0.5 + lv / 2.0)
        emp = float((np.abs(y_true - y_mean) <= z * y_std).mean())
        rows.append(dict(nominal=lv, empirical=emp))
    return pd.DataFrame(rows)


def plot_calibration(y_true, y_mean, y_std, levels=None, ax=None):
    """Reliability diagram (requires matplotlib)."""
    import matplotlib.pyplot as plt

    stats = calibration_stats(y_true, y_mean, y_std, levels)
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="ideal")
    ax.plot(stats["nominal"], stats["empirical"], "o-", label="SMM")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage")
    ax.legend()
    return ax


def _to_np(weight_vector):
    try:
        import torch
        if torch.is_tensor(weight_vector):
            return weight_vector.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(weight_vector)
