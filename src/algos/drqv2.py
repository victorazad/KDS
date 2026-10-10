"""DrQ-v2 (Yarats et al., 2022) with intrinsic-reward shaping, from pixels.

The agent follows the reference implementation: random-shift augmentation,
a 4-layer conv encoder shared by actor and critic (trained through the critic),
a 50-d LayerNorm/tanh trunk, a deterministic actor with a scheduled,
clipped exploration noise, twin critics with n-step (n = 3) targets.

Intrinsic bonuses and KDS operate on the 50-d latent produced by the critic's
trunk (Appendix D.1): the Disagreement ensemble predicts the next latent, RND
scores the next latent, the KDS cost uses Euclidean distances between
latents, and the advantage is A(s, a) = Q(s, a) - Q(s, mu(s)) for the
deterministic actor. The intrinsic reward beta * w * b of the first transition
is added to the n-step reward.

The tasks are Gymnasium MuJoCo environments rendered to pixels (Appendix
F.1). Unlike DeepMind Control, Walker2d and Humanoid terminate when the body
falls, so the replay truncates n-step returns at terminal states and does not
bootstrap past them.

Steps are counted in environment steps (action repeat 2), as in DrQ-v2.
"""

from __future__ import annotations

import copy
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..envs import make_env
from ..utils import evaluate
from .common import IntrinsicShaper


# ----------------------------------------------------------------------------- utils

def schedule(spec: str, step: int) -> float:
    """'linear(init, final, duration)' or a constant."""
    try:
        return float(spec)
    except ValueError:
        m = re.fullmatch(r"\s*linear\(([^,]+),([^,]+),([^,]+)\)\s*", spec)
        if m is None:
            raise ValueError(f"bad schedule {spec!r}; use a number or linear(init,final,duration)")
        init, final, duration = (float(g) for g in m.groups())
        mix = np.clip(step / duration, 0.0, 1.0)
        return (1.0 - mix) * init + mix * final


def weight_init(m):
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight.data)
        if m.bias is not None:
            m.bias.data.fill_(0.0)
    elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.orthogonal_(m.weight.data, nn.init.calculate_gain("relu"))
        if m.bias is not None:
            m.bias.data.fill_(0.0)


class TruncatedNormal(torch.distributions.Normal):
    def __init__(self, loc, scale, low=-1.0, high=1.0, eps=1e-6):
        super().__init__(loc, scale, validate_args=False)
        self.low, self.high, self.eps = low, high, eps

    def _clamp(self, x):
        clamped = torch.clamp(x, self.low + self.eps, self.high - self.eps)
        return x - x.detach() + clamped.detach()

    def sample(self, clip=None, sample_shape=torch.Size()):
        shape = self._extended_shape(sample_shape)
        eps = torch.randn(shape, dtype=self.loc.dtype, device=self.loc.device) * self.scale
        if clip is not None:
            eps = torch.clamp(eps, -clip, clip)
        return self._clamp(self.loc + eps)


class RandomShiftsAug(nn.Module):
    def __init__(self, pad=4):
        super().__init__()
        self.pad = pad

    def forward(self, x):
        n, _, h, w = x.size()
        assert h == w
        x = F.pad(x, (self.pad,) * 4, "replicate")
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(-1.0 + eps, 1.0 - eps, h + 2 * self.pad, device=x.device)[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(n, 1, 1, 1)
        shift = torch.randint(0, 2 * self.pad + 1, size=(n, 1, 1, 2), device=x.device,
                              dtype=x.dtype) * (2.0 / (h + 2 * self.pad))
        return F.grid_sample(x, base_grid + shift, padding_mode="zeros", align_corners=False)


# ----------------------------------------------------------------------------- networks

class Encoder(nn.Module):
    def __init__(self, obs_shape):
        super().__init__()
        self.convnet = nn.Sequential(
            nn.Conv2d(obs_shape[0], 32, 3, stride=2), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=1), nn.ReLU())
        with torch.no_grad():
            self.repr_dim = self.convnet(torch.zeros(1, *obs_shape)).numel()
        self.apply(weight_init)

    def forward(self, obs):
        return self.convnet(obs / 255.0 - 0.5).flatten(1)


def trunk(repr_dim, feature_dim):
    return nn.Sequential(nn.Linear(repr_dim, feature_dim), nn.LayerNorm(feature_dim), nn.Tanh())


class Actor(nn.Module):
    def __init__(self, repr_dim, act_dim, feature_dim, hidden):
        super().__init__()
        self.trunk = trunk(repr_dim, feature_dim)
        self.policy = nn.Sequential(nn.Linear(feature_dim, hidden), nn.ReLU(),
                                    nn.Linear(hidden, hidden), nn.ReLU(),
                                    nn.Linear(hidden, act_dim))
        self.apply(weight_init)

    def forward(self, enc, std):
        mu = torch.tanh(self.policy(self.trunk(enc)))
        return TruncatedNormal(mu, torch.ones_like(mu) * std)


class Critic(nn.Module):
    def __init__(self, repr_dim, act_dim, feature_dim, hidden):
        super().__init__()
        self.trunk = trunk(repr_dim, feature_dim)
        q = lambda: nn.Sequential(nn.Linear(feature_dim + act_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.Q1, self.Q2 = q(), q()
        self.apply(weight_init)

    def q_from_latent(self, h, act):
        x = torch.cat([h, act], dim=-1)
        return self.Q1(x), self.Q2(x)

    def forward(self, enc, act):
        return self.q_from_latent(self.trunk(enc), act)


# ----------------------------------------------------------------------------- replay

class FrameReplay:
    """Stores single frames; rebuilds frame stacks and n-step targets on sampling.

    Position p holds the newest frame of observation o_p, the action a_p taken
    from it and the reward r_p that followed. Episodes are written contiguously,
    so a stack is p-2, p-1, p (clamped to the episode start) and the n-step
    successor is p+n. If the episode terminates at p+j with j <= n, the return
    sums the j rewards before it and the discount is 0 (no bootstrap). Episodes
    that end by truncation keep bootstrapping, so their last n positions, which
    have no n-step successor, are not sampled.
    """

    def __init__(self, capacity, frame_shape, act_dim, stack, nstep, gamma):
        self.frames = np.zeros((capacity, *frame_shape), np.uint8)
        self.act = np.zeros((capacity, act_dim), np.float32)
        self.rew = np.zeros(capacity, np.float32)
        self.ep = np.full(capacity, -1, np.int64)
        self.term = np.zeros(capacity, bool)
        self.tin = np.zeros(capacity, np.int64)
        self.cap, self.stack, self.nstep, self.gamma = capacity, stack, nstep, gamma
        self.c = frame_shape[0]
        self.ptr = self.size = 0
        self.cur_ep, self.last = -1, None

    def _write(self, obs, t):
        p = self.ptr
        self.frames[p] = obs[-self.c:]
        self.ep[p], self.tin[p], self.act[p], self.rew[p] = self.cur_ep, t, 0.0, 0.0
        self.term[p] = False
        self.last = p
        self.ptr = (p + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def reset(self, obs):
        self.cur_ep += 1
        self._write(obs, 0)

    def step(self, act, rew, next_obs, terminated=False):
        self.act[self.last], self.rew[self.last] = act, rew
        self._write(next_obs, self.tin[self.last] + 1)
        self.term[self.last] = bool(terminated)

    def _stack(self, p):
        offs = np.arange(self.stack - 1, -1, -1)
        back = np.minimum(offs[None, :], self.tin[p][:, None])
        idx = (p[:, None] - back) % self.cap
        f = self.frames[idx]                                 # (B, stack, C, H, W)
        return f.reshape(f.shape[0], -1, *f.shape[3:])

    def _valid(self, age):
        """Positions with a usable n-step window and their horizon j (<= n)."""
        p = (self.ptr - age) % self.cap
        q = (p[:, None] + np.arange(1, self.nstep + 1)[None, :]) % self.cap
        later = age[:, None] > np.arange(1, self.nstep + 1)[None, :]
        same = later & (self.ep[q] == self.ep[p][:, None])
        hit = same & self.term[q]
        done = hit.any(1)
        j = np.where(done, hit.argmax(1) + 1, self.nstep)
        ok = (done | same[:, -1]) & (age + np.minimum(self.tin[p], self.stack - 1) <= self.size)
        return p[ok], j[ok], done[ok]

    def __len__(self):
        return self.size

    def sample(self, batch_size, device):
        ps, js, ds = [], [], []
        n = 0
        while n < batch_size:
            p, j, d = self._valid(np.random.randint(2, self.size + 1, size=2 * batch_size))
            ps.append(p), js.append(j), ds.append(d)
            n += p.size
        p, j, done = (np.concatenate(x)[:batch_size] for x in (ps, js, ds))
        ks = np.arange(self.nstep)
        mask = ks[None, :] < j[:, None]
        r = (self.rew[(p[:, None] + ks[None, :]) % self.cap] * self.gamma ** ks * mask).sum(1)
        disc = np.where(done, 0.0, self.gamma ** self.nstep)
        t = lambda x, dt=torch.float32: torch.as_tensor(x, device=device, dtype=dt)
        return (t(self._stack(p)), t(self.act[p]), t(r), t(disc),
                t(self._stack((p + 1) % self.cap)), t(self._stack((p + j) % self.cap)))


# ----------------------------------------------------------------------------- agent

class DrQV2:
    def __init__(self, obs_shape, act_dim, cfg, device):
        d = cfg.drqv2
        self.cfg, self.device = d, device
        self.encoder = Encoder(obs_shape).to(device)
        r = self.encoder.repr_dim
        self.actor = Actor(r, act_dim, d.feature_dim, d.hidden_dim).to(device)
        self.critic = Critic(r, act_dim, d.feature_dim, d.hidden_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.encoder_opt = torch.optim.Adam(self.encoder.parameters(), lr=d.lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=d.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=d.lr)
        self.aug = RandomShiftsAug(pad=4)

    @torch.no_grad()
    def act(self, obs, step, eval_mode):
        enc = self.encoder(torch.as_tensor(obs, device=self.device).float().unsqueeze(0))
        dist = self.actor(enc, schedule(self.cfg.stddev_schedule, step))
        if eval_mode:
            a = dist.mean
        else:
            a = dist.sample(clip=None)
            if step < self.cfg.num_expl_steps:
                a.uniform_(-1.0, 1.0)
        return a[0].cpu().numpy()

    def update_critic(self, batch, step, shaper):
        obs, act, rew, disc, next1, next_n = batch
        obs, next1, next_n = self.aug(obs), self.aug(next1), self.aug(next_n)
        enc = self.encoder(obs)
        with torch.no_grad():
            enc_next_n = self.encoder(next_n)
        std = schedule(self.cfg.stddev_schedule, step)

        if shaper.enabled:
            with torch.no_grad():
                h = self.critic.trunk(enc)
                h_next = self.critic.trunk(self.encoder(next1))
            shaper.update_bonus(h, act, h_next)

            def advantage():
                with torch.no_grad():
                    mu = self.actor(enc, std).mean
                    return torch.min(*self.critic.q_from_latent(h, act)).squeeze(-1) - \
                        torch.min(*self.critic.q_from_latent(h, mu)).squeeze(-1)
            out = shaper.intrinsic(h, act, h_next, rew, advantage)
            rew = rew + out["r_int"]

        with torch.no_grad():
            next_a = self.actor(enc_next_n, std).sample(clip=self.cfg.stddev_clip)
            target_q = torch.min(*self.critic_target(enc_next_n, next_a)).squeeze(-1)
            target_q = rew + disc * target_q
        q1, q2 = self.critic(enc, act)
        critic_loss = F.mse_loss(q1.squeeze(-1), target_q) + F.mse_loss(q2.squeeze(-1), target_q)
        self.encoder_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_opt.step()
        self.encoder_opt.step()
        return enc.detach(), critic_loss.item()

    def update_actor(self, enc_d, step):
        std = schedule(self.cfg.stddev_schedule, step)
        a_pi = self.actor(enc_d, std).sample(clip=self.cfg.stddev_clip)
        actor_loss = -torch.min(*self.critic(enc_d, a_pi)).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        self.actor_opt.step()

        with torch.no_grad():
            tau = self.cfg.critic_target_tau
            for p, pt in zip(self.critic.parameters(), self.critic_target.parameters()):
                pt.mul_(1 - tau).add_(tau * p)

    def update(self, batch, step, shaper):
        enc_d, critic_loss = self.update_critic(batch, step, shaper)
        self.update_actor(enc_d, step)
        return {"critic_loss": critic_loss}

    @torch.no_grad()
    def audit(self, batch, step, shaper):
        obs, act, _, _, next1, _ = batch
        enc = self.encoder(obs)
        h = self.critic.trunk(enc)
        h_next = self.critic.trunk(self.encoder(next1))
        mu = self.actor(enc, schedule(self.cfg.stddev_schedule, step)).mean
        adv = torch.min(*self.critic.q_from_latent(h, act)).squeeze(-1) - \
            torch.min(*self.critic.q_from_latent(h, mu)).squeeze(-1)
        return shaper.audit(h, act, h_next, adv)


def train_drqv2(cfg, logger, device):
    d = cfg.drqv2
    env = make_env(cfg.env, cfg.seed)
    obs_shape = env.observation_space.shape
    act_dim = env.action_space.shape[0]
    repeat = cfg.env.action_repeat
    agent = DrQV2(obs_shape, act_dim, cfg, device)
    shaper = IntrinsicShaper(cfg, d.feature_dim, act_dim, device)
    agent_steps = cfg.total_steps // repeat
    # one extra frame per episode; early Walker2d / Humanoid episodes are short.
    # The buffer is circular, so any overflow only drops the oldest frames.
    capacity = min(d.buffer_size, agent_steps + agent_steps // 10 + 1000)
    replay = FrameReplay(capacity, (3, *obs_shape[1:]), act_dim, cfg.env.frame_stack,
                         d.nstep, d.gamma)
    seed_steps = d.num_seed_frames // repeat

    utd = 2
    obs, _ = env.reset(seed=cfg.seed)
    replay.reset(obs)
    for step in range(agent_steps):
        frame = (step + 1) * repeat
        a = env.action_space.sample() if step < seed_steps else agent.act(obs, step, False)
        obs, r, term, trunc, _ = env.step(a)
        replay.step(a, r, obs, term)
        if term or trunc:
            obs, _ = env.reset()
            replay.reset(obs)

        if step >= seed_steps and step % d.update_every_steps == 0:
            for _ in range(utd):
                enc_d, _ = agent.update_critic(replay.sample(d.batch_size, device), step, shaper)
            agent.update_actor(enc_d, step)
        if shaper.enabled and step >= seed_steps and frame % cfg.audit_every == 0:
            logger.log_audit(frame, agent.audit(replay.sample(cfg.kds.batch, device), step, shaper))
        if frame % cfg.eval_every == 0:
            rets, _ = evaluate(lambda x: agent.act(x, step, True), cfg.env, cfg.seed + 10_000,
                               cfg.eval_episodes)
            logger.log_eval(frame, rets, None)
    env.close()
