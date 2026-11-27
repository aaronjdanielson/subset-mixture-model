"""
Weight model, dataset, and training loss for the Subset Mixture Model.

The only learned parameter is a logit vector eta of length |S|; the mixture
weights are pi = softmax(eta). The training loss is the (cross-fitted) negative
log-posterior of a mixture of Student-t components under an order-aware
Dirichlet prior.
"""

import numpy as np
import torch
import torch.nn.functional as F

from . import cells as _cells


class SubsetWeightsModel(torch.nn.Module):
    """Global logit vector eta of length |S|; pi = softmax(eta)."""

    def __init__(self, num_subsets: int):
        super().__init__()
        self.eta = torch.nn.Parameter(torch.zeros(num_subsets))

    def forward(self):
        return self.eta


class SubsetDataset(torch.utils.data.Dataset):
    """PyTorch Dataset wrapping a DataFrame of integer-coded features + target."""

    def __init__(self, df, subset_features: list, target: list):
        self.df = df
        self.subset_features = subset_features
        self.target = target

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        x = torch.tensor(row[self.subset_features].astype(np.float32).values)
        y = torch.tensor(np.float32(row[self.target[0]]))
        return x, y


class ComponentDataset(torch.utils.data.Dataset):
    """
    Wraps precomputed per-row component tensors (e.g. cross-fitted params).

    Each item is (loc, scale2, df, mask, y) for one training row; the weight
    optimizer minibatches over these.
    """

    def __init__(self, loc, scale2, df, mask, y):
        self.loc, self.scale2, self.df = loc, scale2, df
        self.mask, self.y = mask, y

    def __len__(self):
        return self.loc.shape[0]

    def __getitem__(self, i):
        return self.loc[i], self.scale2[i], self.df[i], self.mask[i], self.y[i]


def order_aware_alpha(subsets, alpha0: float = 0.1, lam: float = 0.0):
    """
    Order-aware Dirichlet exponents alpha_s = 1 + alpha0 * exp(-lam * |s|).

    lam = 0 gives a symmetric Dirichlet with concentration 1 + alpha0;
    lam > 0 tilts the prior toward lower-order (coarser) subsets. Returns a
    [|S|] float tensor aligned with `subsets` (a list of subset tuples).
    """
    orders = np.array([len(s) for s in subsets], dtype=np.float32)
    return torch.tensor(1.0 + alpha0 * np.exp(-lam * orders), dtype=torch.float32)


def subset_mixture_neg_log_posterior(
    pi_logits: torch.Tensor,
    y: torch.Tensor,
    loc: torch.Tensor,
    scale2: torch.Tensor,
    df: torch.Tensor,
    mask: torch.Tensor = None,
    alpha=1.1,
    fallback=None,
    reduction: str = "sum",
) -> torch.Tensor:
    """
    Negative log-posterior of the masked mixture of Student-t components.

        L = - sum_i log( sum_{s valid} (pi_s / Z_i) t_{df}(y_i | loc, scale2) )
            - sum_s (alpha_s - 1) log pi_s,      Z_i = sum_{s valid} pi_s.

    Args:
        pi_logits: [|S|] logits (softmax -> pi).
        y:         [B] targets.
        loc, scale2, df: [B, |S|] Student-t component params (from `cells`).
        mask:      [B, |S|] bool; True where the cell exists. None => all valid.
        alpha:     scalar, or [|S|] tensor of order-aware exponents alpha_s.
        fallback:  optional (loc0, scale20, df0) prior-predictive params used for
            rows whose components are all masked out (density stays proper).
        reduction: "sum" or "mean" over the batch for the NLL term.

    Returns:
        Scalar loss tensor.
    """
    log_pi = F.log_softmax(pi_logits, dim=0)            # [|S|]
    log_comp = _cells.student_t_logpdf(
        y.unsqueeze(1), loc, scale2, df
    )                                                   # [B, |S|]
    log_wpi = log_comp + log_pi.unsqueeze(0)            # [B, |S|]
    log_pi_b = log_pi.unsqueeze(0).expand_as(log_wpi)

    if mask is not None:
        neg_inf = torch.finfo(log_wpi.dtype).min
        log_wpi = log_wpi.masked_fill(~mask, neg_inf)
        log_pi_masked = log_pi_b.masked_fill(~mask, neg_inf)
        log_Z = torch.logsumexp(log_pi_masked, dim=1)   # log sum_{valid} pi_s
        log_num = torch.logsumexp(log_wpi, dim=1)
        log_px = log_num - log_Z                        # masked, renormalized
        if fallback is not None:
            loc0, s20, df0 = fallback
            fb = _cells.student_t_logpdf(
                y, torch.as_tensor(loc0), torch.as_tensor(s20), torch.as_tensor(df0)
            )
            none_valid = ~mask.any(dim=1)
            log_px = torch.where(none_valid, fb, log_px)
    else:
        log_px = torch.logsumexp(log_wpi, dim=1)

    nll = -log_px.sum() if reduction == "sum" else -log_px.mean()

    if torch.is_tensor(alpha):
        log_prior = ((alpha.to(log_pi.dtype) - 1.0) * log_pi).sum()
    else:
        log_prior = (alpha - 1.0) * log_pi.sum()
    # Full-batch negative log-posterior. With reduction="mean" the prior is
    # scaled per-example so likelihood and prior stay on the same scale.
    if reduction == "mean":
        log_prior = log_prior / y.size(0)
    return nll - log_prior


def subset_mixture_mse(pi_logits, y, loc, mask=None):
    """MSE of the mixture *mean* prediction (warmup / debugging)."""
    pi = F.softmax(pi_logits, dim=0)
    weights = pi.unsqueeze(0).expand_as(loc)
    if mask is not None:
        weights = weights.masked_fill(~mask, 0.0)
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-9)
    preds = (loc * weights).sum(dim=1)
    return F.mse_loss(preds, y, reduction="sum")
