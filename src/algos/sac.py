"""Soft Actor-Critic with intrinsic-reward shaping.

SAC follows Haarnoja et al. (2018) with the settings of Appendix D.1:
twin Q-networks, automatic entropy tuning, 2x256 MLPs, Adam(3e-4),
batch 256, gamma 0.99, Polyak 5e-3, replay 1e6.

Supported intrinsic-reward variants (``cfg.shaping`` / ``cfg.sac.grad_combine``):

* reward shaping: r + beta * w * b with w from ``src.shaping`` (naive, KDS,
  sigmoid / softmax gating, advantage thresholding) or an adaptive beta
  (MaxInfoRL-style baseline);
* gradient surgery: separate extrinsic and intrinsic critics, the actor
  gradients of the two objectives combined with PCGrad or CAGrad.

KDS needs the soft advantage A(s, a) = Q(s, a) - V(s) with
V(s) = E_{a'~pi}[Q(s, a') - alpha log pi(a'|s)] (Algorithm 1).
"""

from __future__ import annotations

import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..buffers import ReplayBuffer
from ..envs import make_env
from ..gradient_surgery import COMBINERS
from ..nets import mlp
from ..shaping import mean_normalize
from ..utils import evaluate
from .common import IntrinsicShaper

LOG_STD_MIN, LOG_STD_MAX = -20, 2


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim, act_dim, act_scale, act_bias, hidden):
        super().__init__()
        self.net = mlp([obs_dim, hidden, hidden], output_activation=nn.ReLU)
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)
        nn.init.orthogonal_(self.mu.weight, gain=0.01)
        nn.init.zeros_(self.mu.bias)
        nn.init.orthogonal_(self.log_std.weight, gain=0.01)
        nn.init.constant_(self.log_std.bias, -0.5)
        self.register_buffer("act_scale", torch.as_tensor(act_scale, dtype=torch.float32))
        self.register_buffer("act_bias", torch.as_tensor(act_bias, dtype=torch.float32))

    def forward(self, obs, deterministic=False, with_logprob=True):
        h = self.net(obs)
        mu = self.mu(h)
        std = torch.clamp(self.log_std(h), LOG_STD_MIN, LOG_STD_MAX).exp()
        dist = torch.distributions.Normal(mu, std)
        u = mu if deterministic else dist.rsample()
        logp = None
        if with_logprob:
            logp = dist.log_prob(u).sum(-1)
            logp = logp - (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(-1)
            logp = logp - torch.log(self.act_scale).sum()
        return torch.tanh(u) * self.act_scale + self.act_bias, logp


class TwinQ(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.q1 = mlp([obs_dim + act_dim, hidden, hidden, 1])
        self.q2 = mlp([obs_dim + act_dim, hidden, hidden, 1])

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x).squeeze(-1), self.q2(x).squeeze(-1)

    def min(self, obs, act):
        return torch.min(*self(obs, act))


class SAC:
    def __init__(self, obs_dim, act_space, cfg, device, intrinsic_critic: bool = False):
        h = cfg.sac
        act_dim = act_space.shape[0]
        scale = (act_space.high - act_space.low) / 2.0
        bias = (act_space.high + act_space.low) / 2.0
        self.device, self.gamma, self.tau = device, h.gamma, h.tau
        self.actor = SquashedGaussianActor(obs_dim, act_dim, scale, bias, h.hidden_dim).to(device)
        self.q = TwinQ(obs_dim, act_dim, h.hidden_dim).to(device)
        self.q_targ = copy.deepcopy(self.q).requires_grad_(False)
        critic_params = list(self.q.parameters())
        self.qi = self.qi_targ = None
        if intrinsic_critic:
            self.qi = TwinQ(obs_dim, act_dim, h.hidden_dim).to(device)
            self.qi_targ = copy.deepcopy(self.qi).requires_grad_(False)
            critic_params += list(self.qi.parameters())
        self.critic_params = critic_params
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=h.lr)
        self.q_opt = torch.optim.Adam(self.critic_params, lr=h.lr)
        self.log_alpha = torch.zeros(1, device=device, requires_grad=True)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=h.lr)
        self.target_entropy = -float(act_dim)
        self.combine = COMBINERS.get(h.get("grad_combine") or "", None)
        self.cagrad_c = h.get("cagrad_c", 0.5)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.actor(o, deterministic, with_logprob=False)[0][0].cpu().numpy()

    @torch.no_grad()
    def advantage(self, obs, act, n_samples: int = 8):
        """Soft advantage A(s, a) = Q(s, a) - V(s) with multi-sample V."""
        B = obs.shape[0]
        obs_rep = obs.unsqueeze(1).expand(B, n_samples, -1).reshape(B * n_samples, -1)
        a_pi, logp = self.actor(obs_rep)
        q1_pi, q2_pi = self.q(obs_rep, a_pi)
        v = (torch.min(q1_pi, q2_pi) - self.alpha * logp).reshape(B, n_samples).mean(dim=1)
        return self.q.min(obs, act) - v

    def update_critic(self, obs, act, rew, next_obs, done, r_int: Optional[torch.Tensor] = None):
        """One critic gradient step. ``r_int`` is used only with an intrinsic critic;
        otherwise the caller passes the already shaped reward in ``rew``."""
        with torch.no_grad():
            na, nlogp = self.actor(next_obs)
            y = rew + self.gamma * (1 - done) * (self.q_targ.min(next_obs, na) - self.alpha * nlogp)
            if self.qi is not None:
                yi = r_int + self.gamma * (1 - done) * self.qi_targ.min(next_obs, na)
        q1, q2 = self.q(obs, act)
        q_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        if self.qi is not None:
            qi1, qi2 = self.qi(obs, act)
            q_loss = q_loss + F.mse_loss(qi1, yi) + F.mse_loss(qi2, yi)
        self.q_opt.zero_grad()
        q_loss.backward()
        nn.utils.clip_grad_norm_(self.critic_params, max_norm=10.0)
        self.q_opt.step()
        return q_loss.item()

    def update_actor_and_alpha(self, obs):
        a_pi, logp = self.actor(obs)
        loss_e = (self.alpha.detach() * logp - self.q.min(obs, a_pi)).mean()
        self.pi_opt.zero_grad()
        if self.qi is None:
            loss_e.backward()
        else:
            loss_i = (-self.qi.min(obs, a_pi)).mean()
            params = [p for p in self.actor.parameters() if p.requires_grad]
            if self.combine is None:
                g = torch.autograd.grad(loss_e + loss_i, params)
                flat = torch.cat([x.reshape(-1) for x in g])
            else:
                flat_grad = lambda loss, **kw: torch.cat(
                    [x.reshape(-1) for x in torch.autograd.grad(loss, params, **kw)])
                ge = flat_grad(loss_e, retain_graph=True)
                gi = flat_grad(loss_i)
                flat = self.combine(ge, gi, self.cagrad_c) if self.combine.__name__ == "cagrad" \
                    else self.combine(ge, gi)
            offset = 0
            for p in params:
                n = p.numel()
                p.grad = flat[offset:offset + n].view_as(p).clone()
                offset += n
        self.pi_opt.step()

        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            pairs = [(self.q, self.q_targ)] + ([(self.qi, self.qi_targ)] if self.qi else [])
            for net, targ in pairs:
                for p, pt in zip(net.parameters(), targ.parameters()):
                    pt.mul_(1 - self.tau).add_(self.tau * p)
        return self.alpha.item()

    def update(self, obs, act, rew, next_obs, done, r_int: Optional[torch.Tensor] = None):
        """One full gradient step (critic, actor, alpha, target networks)."""
        q_loss = self.update_critic(obs, act, rew, next_obs, done, r_int)
        alpha = self.update_actor_and_alpha(obs)
        return {"q_loss": q_loss, "alpha": alpha}


def train_sac(cfg, logger, device):
    env = make_env(cfg.env, cfg.seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    h = cfg.sac
    dual = bool(h.get("grad_combine"))
    agent = SAC(obs_dim, env.action_space, cfg, device, intrinsic_critic=dual)
    shaper = IntrinsicShaper(cfg, obs_dim, act_dim, device)
    buf = ReplayBuffer(obs_dim, act_dim, h.buffer_size, device)

    utd = 2
    kds_warmup = int(h.get("kds_warmup_steps", 20_000))
    obs, _ = env.reset(seed=cfg.seed)
    for t in range(1, cfg.total_steps + 1):
        a = env.action_space.sample() if t <= h.start_steps else agent.act(obs)
        next_obs, r, term, trunc, _ = env.step(a)
        buf.add(obs, a, r, next_obs, float(term))
        obs = next_obs
        if term or trunc:
            obs, _ = env.reset()

        if t > h.start_steps:
            for _ in range(utd):
                o, a_, r_, no, d = buf.sample(h.batch_size)
                r_int = None
                if shaper.enabled:
                    shaper.update_bonus(o, a_, no)
                    if shaper.kind == "kds" and t <= h.start_steps + kds_warmup:
                        out = {"r_int": shaper.beta * mean_normalize(shaper.bonus(o, a_, no))}
                    else:
                        out = shaper.intrinsic(o, a_, no, r_, lambda: agent.advantage(o, a_))
                    if dual:
                        r_int = out["r_int"]
                    else:
                        r_ = r_ + out["r_int"]
                agent.update_critic(o, a_, r_, no, d, r_int)
            o, _, _, _, _ = buf.sample(h.batch_size)
            agent.update_actor_and_alpha(o)

        if shaper.enabled and t > h.start_steps and t % cfg.audit_every == 0:
            o, a_, _, no, _ = buf.recent(cfg.audit_samples)
            logger.log_audit(t, shaper.audit(o, a_, no, agent.advantage(o, a_)))
        if t % cfg.eval_every == 0:
            rets, succ = evaluate(lambda x: agent.act(x, True), cfg.env, cfg.seed + 10_000,
                                  cfg.eval_episodes)
            logger.log_eval(t, rets, succ)
    env.close()
