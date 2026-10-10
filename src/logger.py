"""Per-run results file.

Each run writes ``<out_dir>/config.yaml`` and ``<out_dir>/metrics.json``.
``metrics.json`` is rewritten atomically after every evaluation.

metrics.json layout::

    {"complete": bool, "wall_minutes": float,
     "eval":  {"step": [...], "return": [...], "success": [...] | null,
               "return_episodes": [[...], ...], "success_episodes": ...},
     "audit": {"step": [...], "cov_raw": [...], "corr_raw": [...],
               "cov_shaped": [...], "corr_shaped": [...], "w_mean_abs_dev": [...]},
     "train": {"step": [...], <scalar>: [...]}}
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .config import Config, save_config


class RunLogger:
    def __init__(self, out_dir: str, cfg: Config):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        save_config(cfg, self.dir / "config.yaml")
        self.path = self.dir / "metrics.json"
        self.t0 = time.time()
        self.data: Dict = {"complete": False, "wall_minutes": 0.0,
                           "eval": {"step": [], "return": [], "success": [],
                                    "return_episodes": [], "success_episodes": []},
                           "audit": {"step": []}, "train": {"step": []}}

    def log_eval(self, step: int, returns: List[float], successes: Optional[List[float]]):
        e = self.data["eval"]
        e["step"].append(int(step))
        e["return"].append(float(np.mean(returns)))
        e["return_episodes"].append([float(r) for r in returns])
        e["success"].append(None if successes is None else float(np.mean(successes)))
        e["success_episodes"].append(None if successes is None else [float(s) for s in successes])
        self.save()
        succ = "" if successes is None else f" success={np.mean(successes):.2f}"
        print(f"[eval] step={step} return={np.mean(returns):.1f}{succ} "
              f"({(time.time() - self.t0) / 60:.1f} min)", flush=True)

    def _log_series(self, section: str, step: int, values: Dict[str, float]):
        d = self.data[section]
        n = len(d["step"])
        d["step"].append(int(step))
        for k, v in values.items():
            d.setdefault(k, [None] * n).append(None if v is None else float(v))
        for k in d:
            if k != "step" and len(d[k]) < n + 1:
                d[k].append(None)

    def log_audit(self, step: int, values: Dict[str, float]):
        self._log_series("audit", step, values)

    def log_train(self, step: int, values: Dict[str, float]):
        self._log_series("train", step, values)

    def save(self):
        self.data["wall_minutes"] = (time.time() - self.t0) / 60
        tmp = self.path.with_suffix(".json.tmp")
        with open(tmp, "w") as f:
            json.dump(self.data, f)
        os.replace(tmp, self.path)

    def finish(self):
        self.data["complete"] = True
        self.save()
        print(f"[done] {self.path}", flush=True)


def load_metrics(run_dir) -> Dict:
    with open(Path(run_dir) / "metrics.json") as f:
        return json.load(f)


def is_complete(run_dir) -> bool:
    try:
        return bool(load_metrics(run_dir).get("complete"))
    except (OSError, ValueError):
        return False
