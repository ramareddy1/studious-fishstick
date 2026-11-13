# Weekly AI Insight — 2026-11-13

## Title
**When Should Agents Remember? Falsification-Gated Self-Evolution for LLM Agents**

## Source
- **Venue:** NeurIPS 2026 (Poster)
- **NeurIPS listing:** https://neurips.cc/virtual/2026/poster/154558
- **Highlighted in:** ArXiv AI Research Digest 2026-11-11 (https://github.com/datnguyenquy94/news-radar/issues/1043)
- **GitHub:** No official implementation yet — see generated PoC below

---

## Why It Matters

Every time an AI agent finishes a task it can "learn" from the experience by writing a lesson to memory. The problem: **not every lesson deserves to be remembered**. A lesson that worked once may be context-specific, overly broad, or simply wrong when applied elsewhere. Blindly writing every lesson to long-term memory makes agents confidently repeat their mistakes.

The FGSE paper from NeurIPS 2026 fixes this with a falsification gate. Instead of immediately committing a lesson, the agent first structures it as a **falsifiable hypothesis** — with an explicit precondition, behavior change, expected effect, and verifier. The hypothesis is then put through three structured probes before being allowed into long-term memory:

| Probe | Question asked | Passes when… |
|---|---|---|
| **Target-transfer** | Does this lesson work in a fresh but similar scenario? | The lesson generalises beyond the original episode |
| **Falsification** | Can we construct a counterexample? | No easy counterexample exists |
| **Regression** | Does it contradict existing memory? | No harmful overlap or contradiction |

Only hypotheses that pass **all three** gates are committed. The authors report:
- **39.8 %** success on WebArena
- **78.8 %** average task completion on AppWorld
- **5.0 %** falsification-failure rate among committed lessons
- **3.6 %** harmful committed updates (vs. much higher in naive baselines)

### Why a student or developer should care
- **No GPU required** — the entire gate runs via LLM API calls; no training.
- **Model-agnostic** — works with GPT-4o-mini, Claude Haiku, Ollama, or any local model.
- **Drop-in pattern** — add it to any existing agent loop in ~100 lines of Python.
- **Directly fixes a known pain point** — agents that confidently make the same error repeatedly because they wrote a bad lesson early on.

---

## Implementation Details

### Existing resources
| Resource | Link |
|---|---|
| NeurIPS 2026 poster | https://neurips.cc/virtual/2026/poster/154558 |
| Related open codebase (MemEvolve, different method) | https://github.com/bingreeky/MemEvolve |
| Agent Memory Distillation (related, arXiv 2608.07169) | https://arxiv.org/abs/2608.07169 |

### Core algorithm (conceptual pseudocode)
```python
def learn_from_episode(agent, episode_text):
    # 1. Structure the raw experience as a testable hypothesis
    hypothesis = llm_extract_hypothesis(episode_text)
    # {precondition, behavior_change, expected_effect, verifier}

    # 2. Run three falsification probes (all via LLM API)
    p1 = target_transfer_probe(hypothesis)   # generalises?
    p2 = falsification_probe(hypothesis)      # counterexample found?
    p3 = regression_probe(hypothesis, agent.memory)  # breaks existing memory?

    # 3. Gate: commit only if ALL probes pass
    if all([p1.passed, p2.passed, p3.passed]):
        agent.memory.append(hypothesis)
        return "COMMITTED"
    else:
        return f"REJECTED (failed: {[p.name for p in [p1,p2,p3] if not p.passed]})"
```

### Quick-start
```bash
# Demo mode — no API key needed, runs fully offline
python fgse_agent_memory.py

# Real LLM mode — calls gpt-4o-mini by default
export OPENAI_API_KEY=sk-...
REAL_LLM=1 python fgse_agent_memory.py

# Local Ollama (e.g. llama3.2:3b)
REAL_LLM=1 FGSE_MODEL=llama3.2:3b FGSE_BASE_URL=http://localhost:11434/v1 python fgse_agent_memory.py
```

---

## Generated Proof-of-Concept Script

See [`fgse_agent_memory.py`](./fgse_agent_memory.py) in this folder.

The script demonstrates:
1. **Hypothesis extraction** — an LLM converts a raw episode into a structured hypothesis with precondition, behavior change, expected effect, and verifier.
2. **Three-probe gate** — target-transfer, falsification, and regression probes are run against the hypothesis.
3. **Commit/reject decision** — only hypotheses that pass all three probes are written to long-term memory.
4. **Demo mode** — runs without any API key using canned responses; two of three sample episodes are committed and one (too fragile, with a clear counterexample) is rejected.

---

## Key Takeaway

The insight is a small architectural change with large behavioural impact: **treat every agent lesson as a hypothesis until proven otherwise**. This mirrors how science works — a result doesn't become knowledge until it survives attempts to falsify it. For anyone building agents that improve over time, adding this gate costs only a few extra LLM calls per episode but dramatically reduces the rate at which bad lessons compound into confident, repeated failures.
