# Exploration as Constrained Policy-Space Optimization

![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<p align="center">
  <img src="assets/kds_method.png" width="680" alt="Kantorovich Dual Shaping (KDS) overview">
  <br>
  <em>An overview of Kantorovich Dual Shaping (KDS). Solving a mini-batch entropic optimal-transport problem yields dual Sinkhorn weights that amplify exploration bonuses on task-aligned transitions and suppress them where they conflict with policy improvement.</em>
</p>

<strong>TL;DR</strong>&ensp;Intrinsic exploration bonuses speed up early discovery but often degrade asymptotic performance once they become anti-correlated with the task advantage. We resolve this exploration–exploitation conflict via **Kantorovich Dual Shaping (KDS)**, which solves a small entropic optimal-transport problem on every mini-batch and reweights the bonus sample by sample as $\beta \cdot w_i \cdot b_i$. KDS is a drop-in reward-shaping wrapper compatible with standard exploration bonuses (Disagreement, RND, counts) and agents (SAC, PPO, DrQ-v2).

### Install & Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# SAC + KDS
python run.py algo=sac env=antmaze method=kds_disagreement seed=0
python run.py algo=sac env=halfcheetah method=kds_rnd seed=0

# PPO + KDS
python run.py algo=ppo env=antmaze method=kds_rnd seed=0

# DrQ-v2 + KDS
python run.py algo=drqv2 env=pixel_walker2d method=kds_disagreement seed=0

# RiverSwim experiment
python -m src.riverswim
```

> **Note:** Any experiment can be launched via `python run.py algo=<algo> env=<env> method=<method>` using any combination with optional overrides such as `seed=<seed>` or `kds.tau_A=<tau_A>`.

### Cite

```bibtex
@inproceedings{azad2026exploration,
  title     = {Exploration as Constrained Policy-Space Optimization},
  author    = {Azad, Victor},
  booktitle = {The Fortieth Annual Conference on Neural Information Processing Systems},
  year      = {2026}
}
```
