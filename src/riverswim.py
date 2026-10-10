"""Deceptive exploration on a six-state RiverSwim.

Tabular Q-learning with a count-based bonus b = 1 / sqrt(n(s')) on the state
the agent lands in, comparing four variants on the same bonus:

    none        no bonus
    raw         r + beta * b
    threshold   r + beta * b * 1[A > 0]
    kds         r + beta * w * b, w from Eqs. 16-19 on the update batch

with A = Q(s, a) - mean_a' Q(s, a') for the transition's own (s, a), and the
KDS feature phi(s) = the state index on the chain.

RiverSwim: states 0..5, every episode starts in state 0. 'left' always moves
left and pays a small reward on landing in state 0; 'right' fights a current
(state 0: 0.6 right / 0.4 stay; interior: 0.35 right / 0.6 stay / 0.05 left;
state 5: 0.6 stay / 0.4 left) and pays a large reward for staying in state 5.

Every method updates Q on the same schedule: transitions are buffered and
applied in consecutive chunks of ``--batch`` steps (and at the end of each
episode), so the methods differ only in the weight they put on the bonus.

Success rate: the fraction of the final 20% of training episodes in which the
agent collected the large reward. Results are mean +- std over seeds.

    python -m src.riverswim --out results/riverswim.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .shaping import kds_weights

LEFT, RIGHT = 0, 1
METHODS = ("none", "raw", "threshold", "kds")


class RiverSwim:
    def __init__(self, rng, n_states=6, r_small=0.05, r_large=40.0):
        self.rng, self.n = rng, n_states
        self.r_small, self.r_large = r_small, r_large

    def reset(self):
        self.s = 0
        return self.s

    def step(self, a):
        s, last = self.s, self.n - 1
        if a == LEFT:
            s2 = max(s - 1, 0)
            r = self.r_small if s2 == 0 else 0.0
        else:
            if s == 0:
                s2 = int(self.rng.choice([0, 1], p=[0.4, 0.6]))
            elif s == last:
                s2 = int(self.rng.choice([last - 1, last], p=[0.4, 0.6]))
            else:
                s2 = int(self.rng.choice([s - 1, s, s + 1], p=[0.05, 0.6, 0.35]))
            r = self.r_large if (s == last and s2 == last) else 0.0
        self.s = s2
        return s2, r


def bonus_weights(method: str, Q: np.ndarray, S: np.ndarray, A: np.ndarray,
                  b: np.ndarray, a: argparse.Namespace) -> np.ndarray:
    if method == "none":
        return np.zeros_like(b)
    if method == "raw":
        return np.ones_like(b)
    adv = Q[S, A] - Q[S].mean(axis=1)
    if method == "threshold":
        return (adv > 0).astype(float)
    if method == "kds":
        return kds_weights(torch.tensor(adv, dtype=torch.float64),
                           torch.tensor(b, dtype=torch.float64),
                           torch.tensor(S, dtype=torch.float64).unsqueeze(1),
                           tau_A=a.tau_A, tau_b=a.tau_b, eps=a.eps, iters=a.iters,
                           delta=a.delta, cap=a.cap).numpy()
    raise ValueError(f"unknown method '{method}'")


def apply_batch(method: str, Q: np.ndarray, buf: list, a: argparse.Namespace) -> None:
    S, A, R, S2, b = (np.array(x) for x in zip(*buf))
    r_int = a.beta * bonus_weights(method, Q, S, A, b, a) * b
    for i in range(len(S)):
        target = R[i] + r_int[i] + a.gamma * Q[S2[i]].max()
        Q[S[i], A[i]] += a.lr * (target - Q[S[i], A[i]])


def run_seed(method: str, seed: int, a: argparse.Namespace) -> float:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    env = RiverSwim(rng, a.n_states, a.r_small, a.r_large)
    Q = np.zeros((a.n_states, 2))
    counts = np.ones(a.n_states)

    def greedy(s):
        q = Q[s]
        return int(rng.choice(np.flatnonzero(q == q.max())))

    successes = []
    for ep in range(a.episodes):
        epsilon = a.eps_start + (a.eps_end - a.eps_start) * ep / a.episodes
        s, buf, found_large = env.reset(), [], False
        for _ in range(a.horizon):
            act = int(rng.integers(0, 2)) if rng.random() < epsilon else greedy(s)
            s2, r = env.step(act)
            counts[s2] += 1
            buf.append((s, act, r, s2, 1.0 / np.sqrt(counts[s2])))
            found_large |= r == a.r_large
            if len(buf) >= a.batch:
                apply_batch(method, Q, buf, a)
                buf = []
            s = s2
        if buf:
            apply_batch(method, Q, buf, a)
        successes.append(found_large)
    window = successes[-max(1, int(a.final_frac * a.episodes)):]
    return float(np.mean(window))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(16)))
    # environment
    p.add_argument("--n_states", type=int, default=6)
    p.add_argument("--r_small", type=float, default=0.05)
    p.add_argument("--r_large", type=float, default=40.0)
    p.add_argument("--horizon", type=int, default=60)
    # learning
    p.add_argument("--episodes", type=int, default=1500)
    p.add_argument("--eps_start", type=float, default=0.5)
    p.add_argument("--eps_end", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--beta", type=float, default=0.8)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--final_frac", type=float, default=0.2,
                   help="fraction of final training episodes used for the success rate")
    # KDS
    p.add_argument("--tau_A", type=float, default=0.5)
    p.add_argument("--tau_b", type=float, default=0.5)
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--iters", type=int, default=25)
    p.add_argument("--delta", type=float, default=0.2)
    p.add_argument("--cap", type=float, default=3.0)
    p.add_argument("--out", default="results/riverswim.json")
    a = p.parse_args()

    results = {}
    print(f"{'method':<12}{'success rate':>20}")
    for m in a.methods:
        per_seed = [run_seed(m, s, a) for s in a.seeds]
        results[m] = {"per_seed": per_seed, "mean": float(np.mean(per_seed)),
                      "std": float(np.std(per_seed))}
        print(f"{m:<12}{np.mean(per_seed):>12.3f} +- {np.std(per_seed):.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"args": vars(a), "results": results}, f, indent=2)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
