# Weekly AI Insight — 2026-12-25

## Title
**Averaging, Not Adding: A Second Relevant Passage Can Lower an LLM Reader's Odds** (arXiv 2612.36181)

## Source
- **Paper:** https://arxiv.org/abs/2612.36181
- **Author:** Zongye Lyu
- **Submitted:** December 22, 2026

> Note: arxiv.org was not reachable from this run's sandbox, so the paper details below come from search-result summaries, not the full text. The PoC is an illustration, not a reproduction.

## Why It Matters
Retrieval-augmented generation (RAG) systems are usually tuned with recall or nDCG, which never penalise adding another relevant passage. The paper reports that the LLM reading those passages behaves differently:

- **Pairs:** when a passage that leads to the answer is joined by a weaker one supporting the same answer, the odds of the right answer fall. This held in all ten open-weight models tested (1.5B to 72B parameters), on questions from NQ and TriviaQA.
- **Mechanism:** a weighted average leaning on the stronger passage predicted the results better than adding, taking the maximum, or two other rules.
- **Context matters:** in a ten-passage list with irrelevant passages, the same weaker passage *raised* the odds.

The study does not estimate how often ordinary retrieved lists contain such pairs. The practical lesson is to measure the reader's answers, not only retrieval scores, when choosing how many passages to send.

## Implementation Details
- **Official code:** none found as of 2026-12-25.
- **PoC (this folder):** `passage_averaging_poc.py`
  - **Simulation (default, stdlib only):** a toy reader that averages by design. It shows what averaging implies and checks that the rule comparison can identify it. It is not evidence for the paper's claim.
  - **Real reader (`--model`):** scores the log-odds of the correct answer with no evidence, each passage alone, and both, averaged over passage order.

```bash
python passage_averaging_poc.py
pip install torch transformers
python passage_averaging_poc.py --model Qwen/Qwen2.5-0.5B-Instruct
```

Simulation output (400 synthetic questions):

| Check | Result |
|---|---|
| Held-out error, add | 3.53 |
| Held-out error, max | 1.03 |
| Held-out error, average | 0.37 |
| Weaker passage beside the strong one only | -1.01 log-odds |
| Weaker passage in a list with 8 irrelevant ones | +0.20 log-odds |

**Testing status:** the `--model` path was run end to end only with a tiny randomly initialised model, because Hugging Face was not reachable. That confirms the code runs; there are no real-model results yet. The six built-in questions use invented facts and are a demo; use 100 or more of your own for a conclusion.

## Script
```python
"""Do two relevant passages add up, or average out, inside an LLM reader?
Minimal PoC inspired by arXiv 2612.36181 (not the author's code).

  python passage_averaging_poc.py                  # simulation, stdlib only
  python passage_averaging_poc.py --model Qwen/Qwen2.5-0.5B-Instruct
                                                   # real reader, CPU is fine
                                                   # (pip install torch transformers)
"""
import argparse, math, random

mean = lambda xs: sum(xs) / len(xs)

# ---------- candidate rules: predict log-odds with both passages ----------
# l0 = no evidence, a = strong passage alone, b = weaker passage alone
RULES = {
    "add": lambda l0, a, b, w: a + b - l0,
    "max": lambda l0, a, b, w: max(a, b),
    "average": lambda l0, a, b, w: w * a + (1 - w) * b,
}

def compare_rules(rows):
    """rows: (l0, a, b, both). Fit w on half the rows, score on the other half."""
    fit, test = rows[::2], rows[1::2]
    err = lambda rule, data, w: mean([abs(RULES[rule](*r[:3], w) - r[3]) for r in data])
    w = min((i / 100 for i in range(101)), key=lambda w: err("average", fit, w))
    print(f"fitted weight on the stronger passage: {w:.2f}")
    for rule in RULES:
        print(f"  {rule:8s} held-out mean abs error = {err(rule, test, w):.2f}")

# ---------- simulation ----------
def reader(values, base, beta=0.25):
    """Toy reader: weighted average of passage values, leaning to stronger ones."""
    ws = [math.exp(beta * (v - base)) for v in values]
    return sum(w * v for w, v in zip(ws, values)) / sum(ws)

def simulate(n=400, noise=0.4, seed=0):
    rng = random.Random(seed)
    rows, pair, crowd = [], [], []
    for _ in range(n):
        l0 = rng.gauss(-4, 1)
        a = l0 + rng.uniform(5, 8)      # strong: leads to the answer
        b = l0 + rng.uniform(1, 4)      # weaker but still relevant
        both = reader([a, b], l0) + rng.gauss(0, noise)
        rows.append((l0, a, b, both))
        pair.append(both - a)           # B replaces neutral filler (no weight)
        # ten-passage list: B replaces one of nine irrelevant passages
        crowd.append(reader([a, b] + [l0] * 8, l0) - reader([a] + [l0] * 9, l0))
    print("SIMULATION (averaging is assumed by the toy reader, not discovered)")
    compare_rules(rows)
    print(f"adding weaker passage, next to strong one only : {mean(pair):+.2f} log-odds")
    print(f"adding weaker passage, list with 8 irrelevant  : {mean(crowd):+.2f} log-odds")

# ---------- real reader ----------
FILLER = "This paragraph is intentionally neutral and contains no information."
# Invented facts, so the model cannot know the answers. Replace with your own data:
# (question, answer, strong passage, weaker passage)
DATA = [
    ("Who designed the Velmora Bridge?", "Tessa Orlund",
     "The Velmora Bridge was designed by Tessa Orlund.",
     "Tessa Orlund and Piet Harrow both worked in Velmora when the bridge was planned."),
    ("What is the capital of Quenlia?", "Dorvath",
     "The capital of Quenlia is Dorvath.",
     "Quenlia's largest cities, Dorvath and Milsen, both host government offices."),
    ("What metal is the Harken Bell made of?", "bismuth",
     "The Harken Bell is made of bismuth.",
     "Foundries near Harken worked with bismuth and tin when the bell was cast."),
    ("Which river flows through Ostrel?", "the Nimba",
     "The river that flows through Ostrel is the Nimba.",
     "Ostrel's region is drained by the Nimba and the Karsk."),
    ("Who won the 1931 Calder Cup of Chess?", "Ivo Brandt",
     "Ivo Brandt won the 1931 Calder Cup of Chess.",
     "Ivo Brandt and Lena Moss reached the last round of the 1931 Calder Cup."),
    ("What does the Trellan company make?", "clocks",
     "The Trellan company makes clocks.",
     "Trellan's town is known for makers of clocks and violins."),
]

def load_reader(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).eval()
    return tok, model, torch

def log_odds(r, passages, question, answer):
    """log(p/(1-p)) of the model producing exactly this answer string."""
    tok, model, torch = r
    ctx = "\n".join(f"Passage {i + 1}: {p}" for i, p in enumerate(passages))
    prompt = f"{ctx}\nQuestion: {question}\nShort answer:"
    p_ids = tok(prompt)["input_ids"]
    a_ids = tok(" " + answer, add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        lp = model(torch.tensor([p_ids + a_ids])).logits[0].log_softmax(-1)
    s = sum(lp[len(p_ids) - 1 + i, t].item() for i, t in enumerate(a_ids))
    s = min(s, -1e-6)
    return s - math.log(-math.expm1(s))

def measure(name):
    r, rows = load_reader(name), []
    for q, ans, strong, weak in DATA:
        # average both orders so passage position does not drive the result
        f = lambda x, y: mean([log_odds(r, o, q, ans) for o in ([x, y], [y, x])])
        rows.append((f(FILLER, FILLER), f(strong, FILLER), f(weak, FILLER), f(strong, weak)))
        l0, a, b, both = rows[-1]
        print(f"none={l0:7.2f} strong={a:7.2f} weak={b:7.2f} both={both:7.2f} "
              f"change={both - a:+.2f}  {q}")
    print(f"mean change from adding the weaker passage: {mean([x[3] - x[1] for x in rows]):+.2f}")
    compare_rules(rows)
    print("Only a handful of questions: treat this as a demo, use 100+ for a conclusion.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="Hugging Face model id or local path")
    args = ap.parse_args()
    measure(args.model) if args.model else simulate()
```
