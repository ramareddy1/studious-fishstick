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
