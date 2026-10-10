from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from .nets import mlp


class RunningMeanStd:
    """Running mean/variance (Chan et al. parallel update), used for RND inputs."""

    def __init__(self, shape, device):
        self.mean = torch.zeros(shape, device=device)
        self.var = torch.ones(shape, device=device)
        self.count = 1e-4

    def update(self, x: torch.Tensor) -> None:
        b_mean, b_var, b_count = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_count
        self.mean = self.mean + delta * b_count / tot
        m2 = self.var * self.count + b_var * b_count + delta ** 2 * self.count * b_count / tot
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x: torch.Tensor, clip: float = 5.0) -> torch.Tensor:
        return ((x - self.mean) / torch.sqrt(self.var + 1e-8)).clamp(-clip, clip)


class Bonus(nn.Module):

    def update(self, obs, act, next_obs, mask: Optional[torch.Tensor] = None) -> float:
        raise NotImplementedError

    def forward(self, obs, act, next_obs) -> torch.Tensor:  # noqa: D401
        raise NotImplementedError

    def embed(self, obs, act) -> torch.Tensor:
        raise NotImplementedError


class DisagreementBonus(Bonus):
    def __init__(self, obs_dim: int, act_dim: int, target_dim: Optional[int] = None,
                 n_models: int = 5, hidden: int = 256, lr: float = 3e-4):
        super().__init__()
        target_dim = target_dim or obs_dim
        self.models = nn.ModuleList(
            [mlp([obs_dim + act_dim, hidden, hidden, target_dim]) for _ in range(n_models)])
        self.opt = torch.optim.Adam(self.parameters(), lr=lr)

    def _preds(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return torch.stack([m(x) for m in self.models], dim=0)       # (P, N, D)

    def update(self, obs, act, next_obs, mask=None) -> float:
        delta = next_obs - obs
        err = ((self._preds(obs, act) - delta.unsqueeze(0)) ** 2).mean(dim=2)  # (P, N)
        per_sample = err.sum(dim=0)
        loss = per_sample.mean() if mask is None else (per_sample * mask).sum() / mask.sum().clamp(min=1)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return loss.item()

    @torch.no_grad()
    def forward(self, obs, act, next_obs=None):
        return self._preds(obs, act).var(dim=0).mean(dim=-1)

    @torch.no_grad()
    def embed(self, obs, act):
        net = self.models[0]
        return net[:-2](torch.cat([obs, act], dim=-1))  # last hidden layer (after ReLU)


class RNDBonus(Bonus):
    def __init__(self, obs_dim: int, embed_dim: int = 128, hidden: int = 256,
                 lr: float = 3e-4, normalize_obs: bool = True):
        super().__init__()
        self.target = mlp([obs_dim, hidden, embed_dim])
        self.predictor = mlp([obs_dim, hidden, hidden, embed_dim])
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.predictor.parameters(), lr=lr)
        self.normalize_obs = normalize_obs
        self.obs_rms: Optional[RunningMeanStd] = None
        self._obs_dim = obs_dim

    def _norm(self, x):
        if not self.normalize_obs:
            return x
        if self.obs_rms is None:
            self.obs_rms = RunningMeanStd(self._obs_dim, x.device)
        return self.obs_rms.normalize(x)

    def update(self, obs, act, next_obs, mask=None) -> float:
        if self.normalize_obs:
            if self.obs_rms is None:
                self.obs_rms = RunningMeanStd(self._obs_dim, next_obs.device)
            self.obs_rms.update(next_obs if mask is None else next_obs[mask > 0])
        x = self._norm(next_obs)
        err = ((self.predictor(x) - self.target(x)) ** 2).mean(dim=-1)
        loss = err.mean() if mask is None else (err * mask).sum() / mask.sum().clamp(min=1)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        return loss.item()

    @torch.no_grad()
    def forward(self, obs, act, next_obs):
        x = self._norm(next_obs)
        return ((self.predictor(x) - self.target(x)) ** 2).mean(dim=-1)

    @torch.no_grad()
    def embed(self, obs, act):
        return self.predictor[:-2](self._norm(obs))


def make_bonus(cfg, obs_dim: int, act_dim: int, device, target_dim: Optional[int] = None):
    """Build the bonus named by ``cfg.bonus.type`` ('none' returns None)."""
    kind = cfg.bonus.type
    if kind == "none":
        return None
    if kind == "disagreement":
        b = DisagreementBonus(obs_dim, act_dim, target_dim, cfg.bonus.ensemble_size,
                              cfg.bonus.hidden_dim, cfg.bonus.lr)
    elif kind == "rnd":
        b = RNDBonus(target_dim or obs_dim, cfg.bonus.rnd_embed_dim, cfg.bonus.hidden_dim,
                     cfg.bonus.lr)
    else:
        raise ValueError(f"unknown bonus '{kind}'")
    return b.to(device)


class RandomProjection(nn.Module):
    def __init__(self, in_dim: int, out_dim: int = 32, seed: int = 42):
        super().__init__()
        g = torch.Generator().manual_seed(42)
        W = torch.randn(in_dim, out_dim, generator=g)
        Q, _ = torch.linalg.qr(W)
        self.register_buffer("W", Q)

    def forward(self, x):
        return x @ self.W


class FeatureMap:
    """phi(s, a) for the KDS cost.

    random_projection  fixed Gaussian projection of the state (default)
    learned            hidden features of the trained bonus model (Appendix F)
    identity           the input itself (DrQ-v2: the 50-d encoder latent)
    """

    def __init__(self, kind: str, in_dim: int, proj_dim: int, seed: int, device,
                 bonus: Optional[Bonus] = None):
        self.kind = kind
        self.bonus = bonus
        if kind == "random_projection":
            self.proj = RandomProjection(in_dim, proj_dim, seed).to(device)
        elif kind == "learned" and bonus is None:
            raise ValueError("phi=learned needs a bonus model")
        elif kind not in ("learned", "identity", "random_projection"):
            raise ValueError(f"unknown phi '{kind}'")

    @torch.no_grad()
    def __call__(self, obs, act):
        if self.kind == "random_projection":
            return self.proj(obs)
        if self.kind == "learned":
            return self.bonus.embed(obs, act)
        return obs
