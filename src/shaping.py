"""Per-sample reweighting of intrinsic bonuses.

This module holds the core of Kantorovich Dual Shaping (KDS, Section 5 of the
paper) together with the advantage-based reweighting baselines of Appendix E.3.
Every function takes one mini-batch and returns per-sample weights ``w``; the
trainers add ``beta * w * b`` to the extrinsic reward.

KDS on a batch of N samples (Eqs. 16-19 / Algorithm 1):

    nu   = softmax(A / tau_A + b / tau_b)            target distribution   (Eq. 16)
    C_ij = || phi(s_i) - phi(s_j) ||^2                transport cost        (Eq. 17)
    u, v = Sinkhorn(mu = 1/N, nu, K = exp(-C/eps))    scaling vectors       (Eq. 18)
    w_i  = clip(v_i / mean(v), delta, Delta)          clipped scaling,
    w    = w / mean(w)                                unit mean             (Eq. 19)

Sinkhorn runs in the log domain: the scaling vector v can be exponentially
large (Section 5.2), and only the ratio v / mean(v) is needed.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

ADVANTAGE_SHAPINGS = {"kds", "sigmoid", "softmax", "threshold"}
SHAPINGS = {"none", "naive"} | ADVANTAGE_SHAPINGS


def standardize(x: torch.Tensor) -> torch.Tensor:
    return (x - x.mean()) / (x.std() + 1e-8)


def mean_normalize(b: torch.Tensor) -> torch.Tensor:
    return b / (b.mean() + 1e-8)


def cost_matrix(phi: Optional[torch.Tensor], n: int, kind: str = "euclidean",
                device=None) -> torch.Tensor:
    """Eq. 17, rescaled to unit mean so that eps is comparable across tasks.

    ``kind="uniform"`` is the C = 1 ablation (Appendix F): the Gibbs kernel is
    then constant and v is proportional to nu.
    """
    if kind == "uniform":
        return torch.ones(n, n, device=device)
    if kind != "euclidean":
        raise ValueError(f"unknown cost '{kind}'")
    C = torch.cdist(phi, phi, p=2) ** 2
    return C / (C.mean() + 1e-8)


def sinkhorn_log_scaling(C: torch.Tensor, log_nu: torch.Tensor, eps: float,
                         iters: int) -> torch.Tensor:
    """Log-domain Sinkhorn-Knopp (Eq. 18) with uniform source mu = 1/N.

    Returns log v, where v is the column scaling of the transport plan
    P = diag(u) K diag(v).
    """
    n = C.shape[0]
    log_K = -C / eps
    log_mu = torch.full((n,), -math.log(n), device=C.device, dtype=C.dtype)
    log_u = torch.zeros_like(log_mu)
    log_v = torch.zeros_like(log_mu)
    for _ in range(iters):
        log_u = log_mu - torch.logsumexp(log_K + log_v[None, :], dim=1)
        log_v = log_nu - torch.logsumexp(log_K + log_u[:, None], dim=0)
    return log_v


@torch.no_grad()
def kds_weights(adv: torch.Tensor, bonus: torch.Tensor, phi: Optional[torch.Tensor], *,
                tau_A: float = 0.5, tau_b: float = 0.5, eps: float = 0.05,
                iters: int = 50, delta: float = 0.05, cap: float = 3.0,
                cost: str = "euclidean") -> torch.Tensor:
    """KDS weights for one batch (Eqs. 16-19).

    Both ``adv`` and ``bonus`` are standardised before entering the softmax, so
    tau_A and tau_b mean the same thing on every task. ``tau = inf`` drops that
    term (ablations).
    """
    n = adv.shape[0]
    logits = torch.zeros_like(adv)
    if math.isfinite(tau_A):
        logits = logits + standardize(adv) / tau_A
    if math.isfinite(tau_b):
        logits = logits + standardize(bonus) / tau_b
    log_nu = torch.log_softmax(logits, dim=0)
    C = cost_matrix(phi, n, cost, device=adv.device)
    log_v = sinkhorn_log_scaling(C, log_nu, eps, iters)
    ratio = torch.exp(log_v - (torch.logsumexp(log_v, 0) - math.log(n)))  # v / mean(v)
    w = ratio.clamp(delta, cap)
    return w / w.mean()


@torch.no_grad()
def batch_weights(kind: str, adv: Optional[torch.Tensor], bonus: torch.Tensor,
                  phi: Optional[torch.Tensor], kds_cfg) -> torch.Tensor:
    """Weights for any shaping type on one batch.

    naive      w = 1                         (fixed-weight curiosity, Pathak/Burda)
    kds        Eqs. 16-19
    sigmoid    w = sigmoid(A)                (sigmoid gating, Appendix E.3)
    softmax    w = N * softmax(A)            (softmax gating, Appendix E.3)
    threshold  w = 1[A > 0]                  (advantage thresholding, Appendix E.3)

    For the gating baselines A is standardised over the batch, as in KDS.
    """
    if kind == "naive":
        return torch.ones_like(bonus)
    if kind == "kds":
        return kds_weights(adv, bonus, phi, tau_A=kds_cfg.tau_A, tau_b=kds_cfg.tau_b,
                           eps=kds_cfg.eps, iters=kds_cfg.iters, delta=kds_cfg.delta,
                           cap=kds_cfg.cap, cost=kds_cfg.cost)
    if kind == "sigmoid":
        return torch.sigmoid(standardize(adv))
    if kind == "softmax":
        return adv.shape[0] * torch.softmax(standardize(adv), dim=0)
    if kind == "threshold":
        return (adv > 0).float()
    raise ValueError(f"unknown shaping '{kind}'")


@torch.no_grad()
def chunked_weights(kind: str, adv, bonus, phi, kds_cfg, generator=None) -> torch.Tensor:
    """Apply ``batch_weights`` to a large set (a PPO rollout, an audit sample)
    in random chunks of ``kds_cfg.batch`` samples, so the OT problem always has
    the paper's batch size N = 256."""
    n = bonus.shape[0]
    size = kds_cfg.batch
    if n <= size:
        return batch_weights(kind, adv, bonus, phi, kds_cfg)
    perm = torch.randperm(n, device=bonus.device, generator=generator)
    w = torch.empty_like(bonus)
    for start in range(0, n, size):
        idx = perm[start:start + size]
        if idx.numel() < 2:
            w[idx] = 1.0
            continue
        w[idx] = batch_weights(kind, None if adv is None else adv[idx], bonus[idx],
                               None if phi is None else phi[idx], kds_cfg)
    return w


def covariance(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.mean((a - a.mean()) * (b - b.mean())).item()


def correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    return covariance(a, b) / (a.std(unbiased=False).item() * b.std(unbiased=False).item() + 1e-8)
