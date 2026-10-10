"""Environment construction.

State-based tasks come from Gymnasium / Gymnasium-Robotics. Pixel-based tasks for DrQ-v2 are the same Gymnasium MuJoCo tasks
(Walker2d-v4, HalfCheetah-v4, Humanoid-v4) rendered to 84x84 RGB with action
repeat and frame stacking, following the DrQ-v2 pixel protocol.
"""

from __future__ import annotations

import os
import sys
from collections import deque
from typing import List, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class SelectKeys(gym.ObservationWrapper):
    def __init__(self, env, keys: List[str]):
        super().__init__(env)
        self.keys = keys
        dim = sum(int(np.prod(env.observation_space[k].shape)) for k in keys)
        self.observation_space = spaces.Box(-np.inf, np.inf, (dim,), np.float32)

    def observation(self, obs):
        return np.concatenate([np.asarray(obs[k], np.float32).ravel() for k in self.keys])


def _register_robotics() -> None:
    try:
        import gymnasium_robotics
    except ImportError as e:
        raise ImportError("AntMaze / FetchPush need `pip install gymnasium-robotics`") from e
    if hasattr(gym, "register_envs"):
        gym.register_envs(gymnasium_robotics)


def make_env(env_cfg, seed: int):
    if env_cfg.kind == "gym":
        if env_cfg.get("robotics", False):
            _register_robotics()
        env = gym.make(env_cfg.id, **dict(env_cfg.get("kwargs", {}) or {}))
        if isinstance(env.observation_space, spaces.Dict):
            env = SelectKeys(env, list(env_cfg.obs_keys))
        env.reset(seed=seed)
        env.action_space.seed(seed)
        return env
    if env_cfg.kind == "gym_pixels":
        return GymPixels(env_cfg.id, seed, env_cfg.action_repeat, env_cfg.frame_stack,
                         env_cfg.image_size, env_cfg.get("camera_id"),
                         dict(env_cfg.get("kwargs", {}) or {}))
    raise ValueError(f"unknown env kind '{env_cfg.kind}'")


class EpisodeSuccess:
    """Tracks task success within an episode.

    AntMaze reports ``info['success']`` and never terminates (continuing task),
    so an episode succeeds if the goal is reached at any step ("any").
    FetchPush reports ``info['is_success']``; the standard metric is success at
    the last step ("final").
    """

    def __init__(self, env_cfg):
        self.key = env_cfg.get("success_key")
        self.mode = env_cfg.get("success_mode", "any")
        self.value = 0.0

    @property
    def enabled(self) -> bool:
        return self.key is not None

    def reset(self):
        self.value = 0.0

    def step(self, info):
        if self.key is None:
            return
        s = float(info.get(self.key, 0.0))
        self.value = s if self.mode == "final" else max(self.value, s)


class GymPixels:
    """Gymnasium MuJoCo task from pixels, in the DrQ-v2 observation format.

    Observations are ``frame_stack`` RGB renderings stacked on the channel axis
    (uint8, shape (3 * frame_stack, size, size)); the proprioceptive state is
    discarded. Each ``step`` repeats the action ``action_repeat`` times and sums
    the native Gymnasium rewards, stopping early if the episode ends.
    Termination (e.g. Walker2d / Humanoid falling) is passed through unchanged.
    The action space is exposed as [-1, 1] and rescaled to the task's bounds
    (Humanoid-v4 uses +-0.4), as DrQ-v2's tanh actor assumes.
    """

    def __init__(self, env_id: str, seed: int, action_repeat: int = 2, frame_stack: int = 3,
                 size: int = 84, camera_id: Optional[int] = None, kwargs: Optional[dict] = None):
        os.environ.setdefault("MUJOCO_GL", "egl" if sys.platform.startswith("linux") else "glfw")
        kw = dict(kwargs or {})
        if camera_id is not None:
            kw["camera_id"] = camera_id
        self._env = gym.make(env_id, render_mode="rgb_array", width=size, height=size, **kw)
        self.action_repeat = action_repeat
        self._frames = deque(maxlen=frame_stack)
        box = self._env.action_space
        self._low, self._high = box.low.astype(np.float64), box.high.astype(np.float64)
        self.action_space = spaces.Box(-1.0, 1.0, box.shape, dtype=np.float32)
        self.action_space.seed(seed)
        self.observation_space = spaces.Box(0, 255, (3 * frame_stack, size, size), np.uint8)
        self._env.reset(seed=seed)

    def _render(self):
        return np.ascontiguousarray(self._env.render().transpose(2, 0, 1))

    def _obs(self):
        return np.concatenate(list(self._frames), axis=0)

    def reset(self, seed: Optional[int] = None):
        _, info = self._env.reset(seed=seed)
        frame = self._render()
        for _ in range(self._frames.maxlen):
            self._frames.append(frame)
        return self._obs(), info

    def step(self, action):
        a = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        a = self._low + (a + 1.0) * 0.5 * (self._high - self._low)
        reward, term, trunc, info = 0.0, False, False, {}
        for _ in range(self.action_repeat):
            _, r, term, trunc, info = self._env.step(a)
            reward += float(r)
            if term or trunc:
                break
        self._frames.append(self._render())
        return self._obs(), reward, term, trunc, info

    def close(self):
        self._env.close()
