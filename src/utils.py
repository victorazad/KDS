from __future__ import annotations

import random
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

from .envs import EpisodeSuccess, make_env


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def evaluate(policy: Callable[[np.ndarray], np.ndarray], env_cfg, seed: int,
             n_episodes: int) -> Tuple[List[float], Optional[List[float]]]:
    """Deterministic evaluation rollouts on a fresh environment.

    Returns per-episode returns and, for tasks with a success signal
    (AntMaze, FetchPush), per-episode success in {0, 1}.
    """
    env = make_env(env_cfg, seed)
    tracker = EpisodeSuccess(env_cfg)
    returns, successes = [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        tracker.reset()
        done, ret = False, 0.0
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            ret += float(r)
            tracker.step(info)
            done = term or trunc
        returns.append(ret)
        successes.append(tracker.value)
    env.close()
    return returns, (successes if tracker.enabled else None)
