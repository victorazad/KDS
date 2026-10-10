from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import torch

from ..bonuses import FeatureMap, make_bonus
from ..shaping import ADVANTAGE_SHAPINGS, chunked_weights, correlation, covariance, mean_normalize


class AdaptiveBeta:
    """Automatic tuning of the intrinsic weight (MaxInfoRL-style baseline).

    beta is adapted on a log scale, like the SAC temperature, so that the
    average intrinsic reward beta * E[b] tracks ``target_ratio`` times the
    average extrinsic reward magnitude (plus one, so that sparse tasks still
    get a non-zero target).
    """

    def __init__(self, init: float, target_ratio: float, lr: float,
                 bounds=(1e-3, 10.0)):
        self.log_beta = float(np.log(init))
        self.target_ratio, self.lr = target_ratio, lr
        self.lo, self.hi = np.log(bounds[0]), np.log(bounds[1])

    @property
    def value(self) -> float:
        return float(np.exp(self.log_beta))

    def update(self, ext_rewards: torch.Tensor, bonus: torch.Tensor) -> float:
        target = self.target_ratio * (ext_rewards.abs().mean().item() + 1.0)
        gap = self.value * bonus.mean().item() - target
        self.log_beta = float(np.clip(self.log_beta - self.lr * np.sign(gap), self.lo, self.hi))
        return self.value


class IntrinsicShaper:
    """Turns a batch (s, a, s') into intrinsic rewards beta * w * b.

    ``b`` is the raw bonus scaled to unit batch mean, so that a single beta is
    meaningful across bonuses and tasks; ``w`` comes from the configured
    shaping (naive, kds, sigmoid, softmax, threshold).
    """

    def __init__(self, cfg, obs_dim: int, act_dim: int, device,
                 bonus_target_dim: Optional[int] = None):
        self.cfg = cfg
        self.kind = cfg.shaping.type
        self.bonus = make_bonus(cfg, obs_dim, act_dim, device, bonus_target_dim)
        self.enabled = self.bonus is not None
        self.beta = cfg.shaping.beta
        self.tuner = None
        if self.enabled and cfg.shaping.get("adaptive_beta", False):
            a = cfg.shaping.adaptive
            self.tuner = AdaptiveBeta(cfg.shaping.beta, a.target_ratio, a.lr)
        self.phi = None
        if self.kind == "kds":
            self.phi = FeatureMap(cfg.kds.phi, obs_dim, cfg.kds.proj_dim, cfg.seed, device,
                                  bonus=self.bonus)

    @property
    def needs_advantage(self) -> bool:
        return self.kind in ADVANTAGE_SHAPINGS

    def update_bonus(self, obs, act, next_obs, mask=None) -> float:
        return self.bonus.update(obs, act, next_obs, mask)

    @torch.no_grad()
    def weights(self, obs, act, bonus, adv) -> torch.Tensor:
        phi = self.phi(obs, act) if self.phi is not None else None
        return chunked_weights(self.kind, adv, bonus, phi, self.cfg.kds)

    @torch.no_grad()
    def intrinsic(self, obs, act, next_obs, ext_rewards,
                  advantage_fn: Optional[Callable] = None) -> Dict[str, torch.Tensor]:
        b_raw = self.bonus(obs, act, next_obs)
        adv = advantage_fn() if self.needs_advantage else None
        w = self.weights(obs, act, b_raw, adv)
        b_norm = mean_normalize(b_raw)
        if self.kind == "kds":
            b_norm = b_norm.clamp(max=self.cfg.kds.cap)
        if self.tuner is not None:
            self.beta = self.tuner.update(ext_rewards, w * b_norm)
        return {"r_int": self.beta * w * b_norm, "w": w, "b": b_norm, "adv": adv}

    @torch.no_grad()
    def audit(self, obs, act, next_obs, adv) -> Dict[str, float]:
        """Exploration Incompatibility Index C(pi_t) of the raw and the shaped bonus."""
        b = self.bonus(obs, act, next_obs)
        w = self.weights(obs, act, b, adv) if self.kind != "naive" \
            else torch.ones_like(b)
        shaped = w * b
        return {"cov_raw": covariance(adv, b), "corr_raw": correlation(adv, b),
                "cov_shaped": covariance(adv, shaped), "corr_shaped": correlation(adv, shaped),
                "bonus_mean": b.mean().item(), "w_std": w.std().item(), "beta": self.beta}
