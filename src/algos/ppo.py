"""Proximal Policy Optimization with intrinsic-reward shaping.

PPO with the clipped surrogate (eps_clip = 0.2) and GAE (lambda = 0.95), using
Stable-Baselines3's default MLP settings for MuJoCo (2x64 tanh, separate actor
and critic, state-independent log-std, orthogonal init, 2048-step rollouts,
10 epochs of minibatch 64, Adam 3e-4, grad-norm clip 0.5).

Shaping happens once per rollout, before the surrogate update (Appendix D.1):

1. GAE on the extrinsic reward gives the advantage estimates A used by KDS;
2. the bonus model is trained on the rollout's (s, a, s') transitions;
3. the rollout is split into random batches of N = 256 and each batch gets
   weights w (Eqs. 16-19); the intrinsic reward is beta * w * b;
4. GAE is recomputed on the shaped reward and PPO updates on it.

The rollout is on-policy, so step 2 also gives an exact estimate of the
Exploration Incompatibility Index C(pi_t) for the covariance figures.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..envs import make_env
from ..utils import evaluate
from .common import IntrinsicShaper


def layer_init(layer, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, 1), std=1.0))
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
            layer_init(nn.Linear(hidden, act_dim), std=0.01))
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def dist(self, x):
        mean = self.actor_mean(x)
        return torch.distributions.Normal(mean, self.actor_logstd.expand_as(mean).exp())


def gae(rew, val, done, last_val, gamma, lam):
    n = rew.shape[0]
    adv = torch.zeros_like(rew)
    last = 0.0
    for t in reversed(range(n)):
        next_val = last_val if t == n - 1 else val[t + 1]
        nonterminal = 1.0 - done[t]
        delta = rew[t] + gamma * next_val * nonterminal - val[t]
        last = delta + gamma * lam * nonterminal * last
        adv[t] = last
    return adv, adv + val


def train_ppo(cfg, logger, device):
    p = cfg.ppo
    env = make_env(cfg.env, cfg.seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    low, high = env.action_space.low, env.action_space.high
    ac = ActorCritic(obs_dim, act_dim, p.hidden_dim).to(device)
    opt = torch.optim.Adam(ac.parameters(), lr=p.lr, eps=1e-5)
    shaper = IntrinsicShaper(cfg, obs_dim, act_dim, device)

    n = p.n_steps
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    buf = {k: torch.zeros((n, d), device=device) for k, d in
           [("obs", obs_dim), ("next_obs", obs_dim), ("act", act_dim)]}
    for k in ("logp", "rew", "done", "val"):
        buf[k] = torch.zeros(n, device=device)

    @torch.no_grad()
    def policy_eval(x):
        return np.clip(ac.actor_mean(T(x).unsqueeze(0))[0].cpu().numpy(), low, high)

    obs, _ = env.reset(seed=cfg.seed)
    t = 0
    n_updates = int(np.ceil(cfg.total_steps / n))
    for _ in range(n_updates):
        for i in range(n):
            t += 1
            o = T(obs)
            with torch.no_grad():
                d = ac.dist(o.unsqueeze(0))
                a = d.sample()[0]
                logp = d.log_prob(a.unsqueeze(0)).sum(-1)[0]
                v = ac.value(o.unsqueeze(0))[0]
            next_obs, r, term, trunc, _ = env.step(np.clip(a.cpu().numpy(), low, high))
            if trunc and not term:
                with torch.no_grad():
                    r = r + p.gamma * ac.value(T(next_obs).unsqueeze(0))[0].item()
            buf["obs"][i], buf["act"][i], buf["logp"][i], buf["val"][i] = o, a, logp, v
            buf["rew"][i], buf["done"][i], buf["next_obs"][i] = float(r), float(term or trunc), T(next_obs)
            obs = next_obs
            if term or trunc:
                obs, _ = env.reset()
            if t % cfg.eval_every == 0 and t <= cfg.total_steps:
                rets, succ = evaluate(policy_eval, cfg.env, cfg.seed + 10_000, cfg.eval_episodes)
                logger.log_eval(t, rets, succ)

        with torch.no_grad():
            last_val = ac.value(T(obs).unsqueeze(0))[0]
        adv, ret = gae(buf["rew"], buf["val"], buf["done"], last_val, p.gamma, p.gae_lambda)

        utd = 2
        if shaper.enabled:
            S, A, S2 = buf["obs"], buf["act"], buf["next_obs"]
            for _ in range(utd * cfg.bonus.ppo_epochs):
                for idx in torch.randperm(n, device=device).split(cfg.bonus.batch_size):
                    shaper.update_bonus(S[idx], A[idx], S2[idx])
            adv_ext = adv
            logger.log_audit(t, shaper.audit(S, A, S2, adv_ext))
            r_int = shaper.intrinsic(S, A, S2, buf["rew"], lambda: adv_ext)["r_int"]
            adv, ret = gae(buf["rew"] + r_int, buf["val"], buf["done"], last_val,
                           p.gamma, p.gae_lambda)

        for _ in range(p.n_epochs):
            for idx in torch.randperm(n, device=device).split(p.batch_size):
                for _ in range(utd - 1):
                    v_loss = p.vf_coef * ((ac.value(buf["obs"][idx]) - ret[idx]) ** 2).mean()
                    opt.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(ac.critic.parameters(), p.max_grad_norm)
                    opt.step()
                d = ac.dist(buf["obs"][idx])
                logp = d.log_prob(buf["act"][idx]).sum(-1)
                ratio = (logp - buf["logp"][idx]).exp()
                mb_adv = adv[idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss = torch.max(-mb_adv * ratio,
                                    -mb_adv * ratio.clamp(1 - p.clip_range, 1 + p.clip_range)).mean()
                v_loss = ((ac.value(buf["obs"][idx]) - ret[idx]) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pg_loss + p.vf_coef * v_loss - p.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), p.max_grad_norm)
                opt.step()
    env.close()
