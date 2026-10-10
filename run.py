from __future__ import annotations

import sys
from typing import List, Optional

import torch

from src.algos.drqv2 import train_drqv2
from src.algos.eipo import train_eipo
from src.algos.ppo import train_ppo
from src.algos.sac import train_sac
from src.config import ROOT, load_config, parse_overrides
from src.logger import RunLogger
from src.utils import get_device, set_seed

TRAINERS = {("sac", "default"): train_sac, ("sac", "eipo"): train_eipo,
            ("ppo", "default"): train_ppo, ("drqv2", "default"): train_drqv2}


def run(algo: str, env: str, method: str, overrides: dict) -> str:
    cfg = load_config(algo, env, method, overrides)
    if not cfg.get("out_dir"):
        cfg.out_dir = str(ROOT / "runs" / "single" / env / f"{algo}-{method}" / f"seed{cfg.seed}")
    torch.set_num_threads(cfg.threads)
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    print(f"algo={algo} env={env} method={method} seed={cfg.seed} steps={cfg.total_steps} "
          f"device={device} -> {cfg.out_dir}", flush=True)
    logger = RunLogger(cfg.out_dir, cfg)
    TRAINERS[(algo, cfg.get("trainer", "default"))](cfg, logger, device)
    logger.finish()
    return cfg.out_dir


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_overrides(sys.argv[1:] if argv is None else argv)
    missing = [k for k in ("algo", "env", "method") if k not in args]
    if missing:
        sys.exit(f"missing {missing}.\n{__doc__}")
    run(args.pop("algo"), args.pop("env"), args.pop("method"), args)


if __name__ == "__main__":
    main()
