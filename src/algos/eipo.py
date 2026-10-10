"""EIPO baseline (Chen et al., NeurIPS 2022), adapted to off-policy SAC.

The original EIPO is on-policy (PPO) with alternating min/max stages. Here, as
for every SAC experiment in the paper, both policies are SAC agents sharing one
replay buffer filled by the exploring policy:

* pi_E    trained on the extrinsic reward only;
* pi_mix  trained on (1 + alpha) * r_E + r_I, with r_I = beta * b
          (the J_{E+I}^alpha objective of EIPO);
* alpha   updated by dual descent, alpha <- alpha - lr * (J_E(pi_mix) - J_E(pi_E)),
          where both extrinsic values are estimated off-policy with pi_E's
          extrinsic critic on the current batch.

pi_mix collects data and is the evaluated policy. This is an adaptation of
EIPO's mechanism, not a port of its PPO code.
"""

from __future__ import annotations

import numpy as np
import torch

from ..buffers import ReplayBuffer
from ..envs import make_env
from ..utils import evaluate
from .common import IntrinsicShaper
from .sac import SAC


def train_eipo(cfg, logger, device):
    env = make_env(cfg.env, cfg.seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    h, e = cfg.sac, cfg.eipo
    pi_E = SAC(obs_dim, env.action_space, cfg, device)
    pi_mix = SAC(obs_dim, env.action_space, cfg, device)
    shaper = IntrinsicShaper(cfg, obs_dim, act_dim, device)
    buf = ReplayBuffer(obs_dim, act_dim, h.buffer_size, device)
    alpha = e.alpha_init

    utd = 2
    obs, _ = env.reset(seed=cfg.seed)
    for t in range(1, cfg.total_steps + 1):
        a = env.action_space.sample() if t <= h.start_steps else pi_mix.act(obs)
        next_obs, r, term, trunc, _ = env.step(a)
        buf.add(obs, a, r, next_obs, float(term))
        obs = next_obs
        if term or trunc:
            obs, _ = env.reset()

        if t > h.start_steps:
            for _ in range(utd):
                o, a_, r_, no, d = buf.sample(h.batch_size)
                shaper.update_bonus(o, a_, no)
                r_int = shaper.intrinsic(o, a_, no, r_)["r_int"]
                pi_E.update_critic(o, a_, r_, no, d)
                pi_mix.update_critic(o, a_, (1 + alpha) * r_ + r_int, no, d)
            o, _, _, _, _ = buf.sample(h.batch_size)
            pi_E.update_actor_and_alpha(o)
            pi_mix.update_actor_and_alpha(o)
            with torch.no_grad():
                a_E, _ = pi_E.actor(o)
                a_mix, _ = pi_mix.actor(o)
                gap = (pi_E.q.min(o, a_mix) - pi_E.q.min(o, a_E)).mean().item()
            alpha = float(np.clip(alpha - e.alpha_lr * gap, e.alpha_min, e.alpha_max))

        if t > h.start_steps and t % cfg.audit_every == 0:
            logger.log_train(t, {"eipo_alpha": alpha})
        if t % cfg.eval_every == 0:
            rets, succ = evaluate(lambda x: pi_mix.act(x, True), cfg.env, cfg.seed + 10_000,
                                  cfg.eval_episodes)
            logger.log_eval(t, rets, succ)
    env.close()
