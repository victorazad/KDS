from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "configs"


class Config(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    def __setattr__(self, key, value):
        self[key] = value

    @staticmethod
    def wrap(obj):
        if isinstance(obj, Mapping) and not isinstance(obj, Config):
            return Config({k: Config.wrap(v) for k, v in obj.items()})
        if isinstance(obj, list):
            return [Config.wrap(v) for v in obj]
        return obj

    def to_dict(self) -> Dict[str, Any]:
        def unwrap(o):
            if isinstance(o, dict):
                return {k: unwrap(v) for k, v in o.items()}
            if isinstance(o, list):
                return [unwrap(v) for v in o]
            return o
        return unwrap(self)


def deep_update(base: dict, upd: Mapping) -> dict:
    for k, v in upd.items():
        if isinstance(v, Mapping) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        options = sorted(p.stem for p in path.parent.glob("*.yaml"))
        raise FileNotFoundError(f"{path} not found. Options: {options}")
    with open(path) as f:
        return yaml.safe_load(f) or {}


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def parse_overrides(items: Iterable[str]) -> Dict[str, Any]:
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"override '{item}' is not of the form key=value")
        k, v = item.split("=", 1)
        out[k.strip()] = yaml.safe_load(v)
    return out


def load_config(algo: str, env: str, method: str, overrides: Mapping[str, Any] = ()) -> Config:
    cfg = _load_yaml(CONFIG_DIR / "base.yaml")
    deep_update(cfg, _load_yaml(CONFIG_DIR / "algos" / f"{algo}.yaml"))
    env_cfg = _load_yaml(CONFIG_DIR / "envs" / f"{env}.yaml")
    algo_specific = env_cfg.pop("algo_overrides", {}).get(algo, {})
    deep_update(cfg, env_cfg)
    deep_update(cfg, algo_specific)
    deep_update(cfg, _load_yaml(CONFIG_DIR / "methods" / f"{method}.yaml"))
    cfg.update(algo=algo, env_name=env, method=method)
    for k, v in dict(overrides).items():
        set_dotted(cfg, k, v)
    cfg = Config.wrap(cfg)
    _validate(cfg)
    return cfg


def _validate(cfg: Config) -> None:
    from .shaping import SHAPINGS
    if cfg.shaping.type not in SHAPINGS:
        raise ValueError(f"shaping.type must be one of {sorted(SHAPINGS)}")
    if cfg.bonus.type == "none" and cfg.shaping.type != "none":
        raise ValueError("a shaping type needs a bonus")
    if cfg.get("trainer", "default") != "default" and cfg.algo != "sac":
        raise ValueError(f"trainer '{cfg.trainer}' is implemented for SAC only")
    if (cfg.env.kind == "gym_pixels") != (cfg.algo == "drqv2"):
        raise ValueError("pixel environments (pixel_*) are used with algo=drqv2, and only those")


def save_config(cfg: Config, path: Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
