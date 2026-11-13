"""
Falsification-Gated Self-Evolution (FGSE) — Proof-of-Concept
=============================================================
Inspired by: "When Should Agents Remember? Falsification-Gated Self-Evolution
for LLM Agents" (NeurIPS 2026)
NeurIPS listing: https://neurips.cc/virtual/2026/poster/154558

Core idea
---------
When an LLM agent finishes a task and derives a "lesson," naively writing it
to memory can embed bad generalizations.  FGSE treats each candidate lesson
as a falsifiable hypothesis and runs three gating probes before committing:

  1. Target-transfer  — does the lesson help on a fresh, similar scenario?
  2. Falsification    — can we easily construct a counterexample?
  3. Regression       — does it contradict or degrade existing memory?

Only lessons that pass all three gates are written to long-term memory.

This script implements a lightweight, model-agnostic version of FGSE using
any OpenAI-compatible API (GPT-4o-mini, local Ollama, etc.).

Requirements
------------
    pip install openai          # or any OpenAI-compatible client
    export OPENAI_API_KEY=...   # or point to a local server

Usage
-----
    python fgse_agent_memory.py          # demo mode (no API call, canned text)
    REAL_LLM=1 python fgse_agent_memory.py   # calls the LLM
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field, asdict
from typing import Optional

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Hypothesis:
    precondition: str          # when this lesson applies
    behavior_change: str       # what the agent should do differently
    expected_effect: str       # the anticipated outcome
    verifier: str              # measurable check that confirms the effect
    source_episode: str        # the raw experience that generated the lesson

@dataclass
class ProbeResult:
    name: str
    passed: bool
    reasoning: str

@dataclass
class MemoryEntry:
    hypothesis: Hypothesis
    probes: list[ProbeResult]
    committed: bool

# ---------------------------------------------------------------------------
# LLM helper (swap for any provider)
# ---------------------------------------------------------------------------

DEMO_MODE = not os.getenv("REAL_LLM")
MODEL = os.getenv("FGSE_MODEL", "gpt-4o-mini")
BASE_URL = os.getenv("FGSE_BASE_URL", None)   # set for Ollama / local server


def _llm(prompt: str) -> str:
    """Call the LLM and return raw text, or return a canned demo response."""
    if DEMO_MODE:
        return _demo_response(prompt)

    from openai import OpenAI  # lazy import
    client = OpenAI(base_url=BASE_URL) if BASE_URL else OpenAI()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=512,
    )
    return resp.choices[0].message.content.strip()


# ---------------------------------------------------------------------------
# Step 1: Extract a structured hypothesis from raw episode text
# ---------------------------------------------------------------------------

HYPOTHESIS_PROMPT = """
You are a lesson extractor for an AI agent.
Given the raw experience below, produce a JSON object with exactly these keys:
  precondition    — the specific situation or context where this lesson applies
  behavior_change — the concrete action the agent should take differently
  expected_effect — the outcome that behaviour change is expected to produce
  verifier        — a measurable check that confirms the effect happened

Return ONLY valid JSON, no extra text.

EXPERIENCE:
{episode}
"""


def extract_hypothesis(episode: str) -> Hypothesis:
    prompt = HYPOTHESIS_PROMPT.format(episode=episode)
    raw = _llm(prompt)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: wrap in a minimal hypothesis
        data = {
            "precondition": "unknown",
            "behavior_change": raw[:200],
            "expected_effect": "unknown",
            "verifier": "manual check",
        }
    return Hypothesis(source_episode=episode, **data)


# ---------------------------------------------------------------------------
# Step 2: Run the three falsification probes
# ---------------------------------------------------------------------------

TRANSFER_PROMPT = """
Hypothesis:
  Precondition    : {precondition}
  Behavior change : {behavior_change}
  Expected effect : {expected_effect}

Task: Imagine a NEW scenario where the precondition holds but the context is
slightly different. Predict whether the behavior change would still produce the
expected effect. Reply with JSON:
  {{"passed": true/false, "reasoning": "one sentence"}}
"""

FALSIFICATION_PROMPT = """
Hypothesis:
  Precondition    : {precondition}
  Behavior change : {behavior_change}
  Expected effect : {expected_effect}

Task: Try hard to construct a scenario where the precondition holds but the
behavior change FAILS to produce the expected effect (a counterexample).
If you can easily find one, the hypothesis is fragile.
Reply with JSON:
  {{"passed": true/false, "reasoning": "describe counterexample or why none exists"}}

(passed=false means you found a clear counterexample, i.e. the hypothesis fails)
"""

REGRESSION_PROMPT = """
Existing memory entries (summaries):
{memory_summary}

Candidate new hypothesis:
  Precondition    : {precondition}
  Behavior change : {behavior_change}
  Expected effect : {expected_effect}

Task: Does adding this hypothesis contradict or significantly degrade any
existing memory entry?
Reply with JSON:
  {{"passed": true/false, "reasoning": "one sentence"}}

(passed=true means no harmful regression)
"""


def _parse_probe(raw: str, probe_name: str) -> ProbeResult:
    try:
        data = json.loads(raw)
        return ProbeResult(
            name=probe_name,
            passed=bool(data.get("passed", False)),
            reasoning=data.get("reasoning", ""),
        )
    except json.JSONDecodeError:
        return ProbeResult(name=probe_name, passed=False, reasoning=raw[:200])


def run_probes(h: Hypothesis, existing_memory: list[MemoryEntry]) -> list[ProbeResult]:
    # Probe 1: target-transfer
    t_raw = _llm(TRANSFER_PROMPT.format(
        precondition=h.precondition,
        behavior_change=h.behavior_change,
        expected_effect=h.expected_effect,
    ))
    p1 = _parse_probe(t_raw, "target-transfer")

    # Probe 2: falsification
    f_raw = _llm(FALSIFICATION_PROMPT.format(
        precondition=h.precondition,
        behavior_change=h.behavior_change,
        expected_effect=h.expected_effect,
    ))
    p2 = _parse_probe(f_raw, "falsification")

    # Probe 3: regression against existing memory
    if existing_memory:
        mem_summary = "\n".join(
            f"- {e.hypothesis.behavior_change} (when: {e.hypothesis.precondition})"
            for e in existing_memory if e.committed
        ) or "(no committed memories yet)"
    else:
        mem_summary = "(no committed memories yet)"

    r_raw = _llm(REGRESSION_PROMPT.format(
        memory_summary=mem_summary,
        precondition=h.precondition,
        behavior_change=h.behavior_change,
        expected_effect=h.expected_effect,
    ))
    p3 = _parse_probe(r_raw, "regression")

    return [p1, p2, p3]


# ---------------------------------------------------------------------------
# Step 3: Gate decision
# ---------------------------------------------------------------------------

def should_commit(probes: list[ProbeResult]) -> bool:
    return all(p.passed for p in probes)


# ---------------------------------------------------------------------------
# Main FGSE loop
# ---------------------------------------------------------------------------

class FGSEAgent:
    def __init__(self):
        self.long_term_memory: list[MemoryEntry] = []

    def learn_from_episode(self, episode: str) -> MemoryEntry:
        print(f"\n{'='*60}")
        print("EPISODE:", episode[:120], "...")
        print("-"*60)

        h = extract_hypothesis(episode)
        print("HYPOTHESIS:")
        print(f"  Precondition    : {h.precondition}")
        print(f"  Behavior change : {h.behavior_change}")
        print(f"  Expected effect : {h.expected_effect}")
        print(f"  Verifier        : {h.verifier}")

        probes = run_probes(h, self.long_term_memory)
        for p in probes:
            icon = "✓" if p.passed else "✗"
            print(f"  [{icon}] {p.name:20s} — {p.reasoning}")

        committed = should_commit(probes)
        entry = MemoryEntry(hypothesis=h, probes=probes, committed=committed)

        if committed:
            self.long_term_memory.append(entry)
            print("  → COMMITTED to long-term memory")
        else:
            failed = [p.name for p in probes if not p.passed]
            print(f"  → REJECTED (failed: {', '.join(failed)})")

        return entry

    def show_memory(self):
        print(f"\n{'='*60}")
        print(f"LONG-TERM MEMORY  ({len(self.long_term_memory)} entries)")
        for i, e in enumerate(self.long_term_memory, 1):
            h = e.hypothesis
            print(f"  [{i}] when '{h.precondition}' → '{h.behavior_change}'")


# ---------------------------------------------------------------------------
# Demo responses (no API call needed)
# ---------------------------------------------------------------------------

_demo_call_count = [0]

DEMO_RESPONSES = [
    # Episode 1 hypothesis
    json.dumps({
        "precondition": "The user asks for a list of files and the directory is large (>1000 files)",
        "behavior_change": "Use 'ls | head -50' instead of plain 'ls' to avoid flooding the output",
        "expected_effect": "Output stays readable and the user can find the target file quickly",
        "verifier": "User confirms the file was found within the first attempt",
    }),
    # Episode 1 transfer probe
    json.dumps({"passed": True, "reasoning": "Applies equally when listing any large directory."}),
    # Episode 1 falsification probe
    json.dumps({"passed": True, "reasoning": "No clear counterexample: even with 50 results the file is likely near the top."}),
    # Episode 1 regression probe
    json.dumps({"passed": True, "reasoning": "No existing memory — nothing to regress against."}),

    # Episode 2 hypothesis
    json.dumps({
        "precondition": "A Python script raises a ModuleNotFoundError at runtime",
        "behavior_change": "Always run the script with the same Python interpreter that has the package installed",
        "expected_effect": "The import error disappears and the script executes successfully",
        "verifier": "Script output is printed without any traceback",
    }),
    # Episode 2 transfer probe
    json.dumps({"passed": True, "reasoning": "Virtualenv environments make this universally applicable."}),
    # Episode 2 falsification probe
    json.dumps({"passed": False, "reasoning": "Counterexample: if the package is installed but the wrong version is present, using the same interpreter still fails."}),
    # Episode 2 regression probe (still runs even when falsification failed)
    json.dumps({"passed": True, "reasoning": "No conflict with existing ls-listing rule."}),

    # Episode 3 hypothesis
    json.dumps({
        "precondition": "The user asks to summarize a document longer than 10 pages",
        "behavior_change": "Split the document into chunks and summarize each chunk before combining",
        "expected_effect": "The summary captures all major sections without truncation",
        "verifier": "User confirms all major topics are mentioned in the summary",
    }),
    # Episode 3 transfer probe
    json.dumps({"passed": True, "reasoning": "Chunking is a universal strategy for long documents."}),
    # Episode 3 falsification probe
    json.dumps({"passed": True, "reasoning": "Hard to construct a counterexample: chunking always preserves full content."}),
    # Episode 3 regression probe
    json.dumps({"passed": True, "reasoning": "Only existing memory is about ls and file listing — no overlap."}),
]


def _demo_response(prompt: str) -> str:
    idx = _demo_call_count[0] % len(DEMO_RESPONSES)
    _demo_call_count[0] += 1
    return DEMO_RESPONSES[idx]


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

SAMPLE_EPISODES = [
    ("Episode 1 — large directory listing",
     "I ran 'ls /var/log' and got 2000+ files dumped to the terminal. The user "
     "had to scroll for 10 seconds to find the file they needed. Next time I "
     "should limit the output so the most relevant files appear first."),

    ("Episode 2 — module import error",
     "The script failed with ModuleNotFoundError: 'requests'. I installed "
     "requests with pip, but the script still failed because I used a different "
     "Python interpreter than the one pip targeted. I need to match the "
     "interpreter more carefully."),

    ("Episode 3 — long document summary",
     "The user gave me a 40-page report and asked for a summary. My first "
     "attempt truncated after page 12 because the context window was exhausted. "
     "I then split the document into 10-page chunks, summarized each chunk, "
     "and stitched the summaries together. The user was satisfied with the "
     "resulting overview covering all sections."),
]


if __name__ == "__main__":
    mode = "DEMO" if DEMO_MODE else f"REAL LLM ({MODEL})"
    print(f"FGSE Agent Memory PoC — running in {mode} mode")
    print("Source: NeurIPS 2026 | https://neurips.cc/virtual/2026/poster/154558\n")

    agent = FGSEAgent()

    for label, episode in SAMPLE_EPISODES:
        print(f"\n>>> {label}")
        agent.learn_from_episode(episode)

    agent.show_memory()
    committed = sum(1 for e in agent.long_term_memory)
    total = len(SAMPLE_EPISODES)
    print(f"\nResult: {committed}/{total} episodes committed to long-term memory.")
    print("Rejected entries were too fragile or had a clear counterexample.")
