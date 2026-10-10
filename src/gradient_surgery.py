"""Two-objective gradient combination for the PCGrad / CAGrad baselines.

Both operate on the flattened actor gradients of the extrinsic objective
(g_e) and the intrinsic objective (g_i) and return one update direction.
"""

from __future__ import annotations

import torch


def pcgrad(g_e: torch.Tensor, g_i: torch.Tensor) -> torch.Tensor:
    """PCGrad (Yu et al., 2020): if the gradients conflict (negative inner
    product), project each onto the normal plane of the other, then sum."""
    dot = torch.dot(g_e, g_i)
    if dot >= 0:
        return g_e + g_i
    pe = g_e - dot / (g_i.pow(2).sum() + 1e-12) * g_i
    pi = g_i - dot / (g_e.pow(2).sum() + 1e-12) * g_e
    return pe + pi


def cagrad(g_e: torch.Tensor, g_i: torch.Tensor, c: float = 0.5, n_grid: int = 201) -> torch.Tensor:
    """CAGrad (Liu et al., 2021) for two tasks.

    Solves min_{w in simplex} g_w . g_0 + c ||g_0|| ||g_w|| with g_0 the
    average gradient (1-D problem, solved on a fine grid), then returns
    (g_0 + lambda g_w) / (1 + c^2) with lambda = c ||g_0|| / ||g_w||, matching the
    reference implementation with rescale=1.
    """
    G = torch.stack([g_e, g_i])                      # (2, D)
    g0 = G.mean(0)
    g0_norm = g0.norm()
    ws = torch.linspace(0, 1, n_grid, device=G.device)
    W = torch.stack([ws, 1 - ws], dim=1)             # (n_grid, 2)
    GG = G @ G.T                                     # (2, 2)
    Gg0 = G @ g0                                     # (2,)
    gw_norm = torch.sqrt((W @ GG * W).sum(1) + 1e-12)
    obj = W @ Gg0 + c * g0_norm * gw_norm
    w = W[obj.argmin()]
    gw = w @ G
    lam = c * g0_norm / (gw.norm() + 1e-12)
    return (g0 + lam * gw) / (1 + c ** 2)


COMBINERS = {"pcgrad": pcgrad, "cagrad": cagrad}
