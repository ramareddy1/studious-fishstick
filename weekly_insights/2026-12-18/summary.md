# Weekly AI Insight — 2026-12-18

## Title
**Anytime-Valid LLM Evaluation with Cost-Aware Adaptive Generation Depth** (arXiv 2612.17256, NeurIPS 2026)

## Source
- **arXiv:** https://arxiv.org/abs/2612.17256
- **NeurIPS listing:** https://neurips.cc/virtual/2026/172160
- **Found via:** ArXiv AI Research Digest 2026-12-11 (https://github.com/HuggerHustle/ai-radar/issues/453)

> Note: arxiv.org and neurips.cc were not reachable from this run's sandbox, so the paper's details below come from search-result summaries, not the full text. The PoC is my own illustration of the idea, not a reproduction.

## Why It Matters
Comparing two LLMs usually means a fixed benchmark run and a p-value that is only valid if you decide the sample size in advance. Teams peek at results and stop early, which inflates false positives. The paper uses an **e-process** (a betting-based test martingale) so you can check after every task and stop the moment evidence is strong, while keeping the error rate guaranteed. It also treats a practical trade-off: given a fixed budget, should you sample *more tasks* or *more generations per task* (depth)? Depth is chosen adaptively from completed tasks. Reported on HumanEval: data-driven policies came within ~1.1 pp of rejection probability and ~1.5 points of budget of the best fixed depth picked on validation data.

Why a student/employee cares: it cuts API spend on A/B model or prompt comparisons and removes the "peeking" problem, with no GPU and no training.

## Implementation Details
- **Official code:** none found as of 2026-12-18.
- **Related code:** continuous-cat (adaptive LLM evaluation, different method): https://github.com/trismik/continuous-cat
- **Related papers:** GittinsEval (arXiv 2609.25645), Sequential-EDFL (arXiv 2510.06478).
- **PoC (this folder):** `anytime_valid_eval.py`, stdlib-only. Simulation results (200 runs, budget 2000 generations, true gap 0.08):

| Policy | Power | Avg cost |
|---|---|---|
| fixed depth=1 | 0.74 | 1134 |
| fixed depth=8 | 0.27 | 1871 |
| adaptive depth | 0.72 | 1137 |

False-positive rate under H0 (no difference): 0.027 at alpha=0.05. The PoC's bet-sizing and depth rule are simplified and differ from the paper's.

## Script
```python
"""Anytime-valid paired LLM comparison with adaptive generation depth.
Minimal PoC inspired by arXiv 2612.17256 (not the authors' code).
Stdlib only. Run: python anytime_valid_eval.py
Model A vs B on tasks; per task we draw k samples each (depth k), form a
bounded paired score in [-1,1], and bet on it with an e-process. Reject
H0 (no difference) when E >= 1/alpha; valid under optional stopping (Ville).
Depth is chosen from completed tasks by maximizing signal-per-cost.
"""
import random, math

ALPHA, LAMBDA_MAX = 0.05, 0.5

def simulate(pa_mean=0.60, pb_mean=0.52, depth_policy="adaptive", budget=2000,
             fixed_depth=4, seed=0):
    rng = random.Random(seed)
    E, spent, tasks, hist = 1.0, 0, 0, []  # hist: (depth, score)
    while spent < budget:
        # task difficulty is shared by both models -> paired design helps
        d = rng.betavariate(2, 2)
        pa = min(1, max(0, pa_mean + (d - .5) * .6)); pb = min(1, max(0, pb_mean + (d - .5) * .6))
        k = fixed_depth if depth_policy == "fixed" else choose_depth(hist)
        a = sum(rng.random() < pa for _ in range(k)) / k
        b = sum(rng.random() < pb for _ in range(k)) / k
        x = a - b                                  # bounded in [-1, 1]
        # predictable bet from past tasks only (keeps the e-process valid)
        past = [s for _, s in hist]
        m = sum(past) / len(past) if past else 0.0
        lam = max(-LAMBDA_MAX, min(LAMBDA_MAX, m / (0.25 + abs(m))))
        E *= 1 + lam * x                           # nonneg. martingale under H0
        hist.append((k, x)); spent += 2 * k; tasks += 1
        if E >= 1 / ALPHA:
            return dict(rejected=True, tasks=tasks, cost=spent, E=E)
    return dict(rejected=False, tasks=tasks, cost=spent, E=E)

def choose_depth(hist, grid=(1, 2, 4, 8, 16), warmup=10):
    """Pick depth maximizing (est. signal^2 / variance)/cost from past tasks."""
    if len(hist) < warmup:
        return grid[(len(hist)) % len(grid)]     # explore each depth
    best, best_v = grid[0], -1
    for k in grid:
        xs = [s for d, s in hist if d == k]
        if len(xs) < 3: continue
        m = sum(xs) / len(xs); v = sum((s - m) ** 2 for s in xs) / len(xs) + 1e-6
        val = (m * m / v) / (2 * k)                # information per unit cost
        if val > best_v: best, best_v = k, val
    return best

if __name__ == "__main__":
    for name, kw in [("fixed depth=1", dict(depth_policy="fixed", fixed_depth=1)),
                     ("fixed depth=8", dict(depth_policy="fixed", fixed_depth=8)),
                     ("adaptive", dict(depth_policy="adaptive"))]:
        runs = [simulate(seed=s, **kw) for s in range(200)]
        rej = sum(r["rejected"] for r in runs) / len(runs)
        cost = sum(r["cost"] for r in runs) / len(runs)
        print(f"{name:14s} power={rej:.2f} avg_cost={cost:.0f} generations")
    null = [simulate(pa_mean=.55, pb_mean=.55, seed=s) for s in range(300)]
    print(f"false-positive rate under H0: {sum(r['rejected'] for r in null)/300:.3f} (alpha={ALPHA})")
```
