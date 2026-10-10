"""Replay buffer for state-based off-policy agents."""

from __future__ import annotations

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, size: int, device):
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.next_obs = np.zeros((size, obs_dim), np.float32)
        self.act = np.zeros((size, act_dim), np.float32)
        self.rew = np.zeros(size, np.float32)
        self.done = np.zeros(size, np.float32)
        self.ptr, self.size, self.max_size, self.device = 0, 0, size, device

    def add(self, obs, act, rew, next_obs, done):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i] = obs, act, rew
        self.next_obs[i], self.done[i] = next_obs, done
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def _get(self, idx):
        t = lambda x: torch.as_tensor(x[idx], device=self.device)  # noqa: E731
        return t(self.obs), t(self.act), t(self.rew), t(self.next_obs), t(self.done)

    def sample(self, batch_size: int):
        return self._get(np.random.randint(0, self.size, size=batch_size))

    def recent(self, n: int):
        """The ``n`` most recently added transitions (an approximately
        on-policy sample, used for the covariance logging)."""
        n = min(n, self.size)
        return self._get((self.ptr - 1 - np.arange(n)) % self.max_size)
