# BASA Evals — Milestone 3.3 Evaluation Findings: Tier 3.3 Pairwise Judge Benchmark

- **Date:** 2026-12-12
- **Run ID:** `f80fdabd-d416-48c9-898c-c5e5c1ce5e72`
- **Suite:** `judge_pilot` (`dataset_version = v1.0.0`, `210` samples across `7` `pilot_210` slices, `28.6%` negative controls)
- **Judge Backend:** `mock-judge` (symmetric deterministic heuristic, `swap_positions = True`)
- **Evaluated Systems (`basa 0.2.0`):** `raw-identity`, `simple-regex`, `sastrawi` (`1.2.1`), `basa-default`, `basa-concise`, `basa-full`
- **Framework Version:** `basa-evals 0.2.1` (commit `b3fcf92e03b0b039836d497b45bf3fef341fc1fe`)

---

## 1. Executive Summary

Milestone 3.3 introduces a zero-dependency OpenAI-compatible HTTP client (`OpenAICompatibleClient`), the zero-shot `LLMAdapter` SUT baseline (`"llm"`), and the Tier 3.3 pairwise LLM-as-a-Judge harness (`JudgeRunner`) with **A/B position-swap debiasing** and **exact-identity short-circuiting**.

### Key Takeaways (`mock-judge` Reference Run, `N = 210`, `swap_positions = True`)

1. **Zero Negative-Control Regressions & Clear Cleanups on BASA:**
   - `basa-default`, `basa-concise`, and `basa-full` achieve **`65 Wins / 0 Losses / 145 Ties` (`+31.0%` Net Win Rate, `100.0%` Position Consistency)** across `judge_pilot`.
   - On both clean negative-control slices (`negative_controls_kbbi` and `negative_controls_code_switching`), BASA preserves **`0W / 0L / 30T` (`0.0%`)**, matching strict ONER conservation.
   - Normalized gains are concentrated in `repetition_reduction` (`30W / 0L / 0T`, `+100.0%`), `mixed_challenge` (`24W / 0L / 6T`, `+80.0%`), and `abbreviation_phonetic` (`11W / 0L / 19T`, `+36.7%`).
2. **Regex Over-Normalization Exposed (`simple-regex`):**
   - `simple-regex` achieves `+18.6%` Net Win Rate overall (`42W / 3L / 165T`), but loses **`-10.0%` (`0W / 3L / 27T`) on `negative_controls_kbbi`** due to unguarded context-free mutations on clean formal text.
3. **Aggressive Stemming Severely Penalized (`sastrawi`):**
   - `sastrawi` records **`0 Wins / 76 Losses / 134 Ties` (`-36.2%` Net Win Rate)**, losing **`100.0%` (`0W / 30L`)** on both `negative_controls_kbbi` and `negative_controls_code_switching`, plus losses on `abbreviation_phonetic` (`-23.3%`) and `typo_nonword` (`-20.0%`).
4. **Conservation Invariant Strictly Verified (`raw-identity`):**
   - Under `raw-identity`, `JudgeRunner` short-circuits all `210` samples with **`0` judge calls**, guaranteeing `0W / 0L / 210T` (`+0.0%` Net Win Rate) and `100.0%` Position Consistency.

---

## 2. Overall Pairwise Judge Leaderboard (`judge_pilot`, `N = 210`)

| System | Judge | Samples | Wins | Losses | Ties | Win % | Net Win Rate | Pos Consistency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`basa-default`** | `mock-judge` | 210 | **65** | **0** | 145 | **31.0%** | **+31.0%** | 100.0% |
| **`basa-concise`** | `mock-judge` | 210 | **65** | **0** | 145 | **31.0%** | **+31.0%** | 100.0% |
| **`basa-full`** | `mock-judge` | 210 | **65** | **0** | 145 | **31.0%** | **+31.0%** | 100.0% |
| `simple-regex` | `mock-judge` | 210 | 42 | 3 | 165 | 20.0% | +18.6% | 100.0% |
| `raw-identity` | `mock-judge` | 210 | 0 | 0 | 210 | 0.0% | +0.0% | 100.0% |
| `sastrawi` | `mock-judge` | 210 | 0 | 76 | 134 | 0.0% | **-36.2%** | 100.0% |

---

## 3. Slice Breakdown (Phenomenon Slices vs. Negative Controls)

| Slice | `basa-*` W / L / T (`Net`) | `simple-regex` W / L / T (`Net`) | `sastrawi` W / L / T (`Net`) | `raw-identity` W / L / T |
|---|:---:|:---:|:---:|:---:|
| `repetition_reduction` | **30W / 0L / 0T (`+100.0%`)** | 30W / 0L / 0T (`+100.0%`) | 0W / 0L / 30T (`+0.0%`) | 0W / 0L / 30T |
| `mixed_challenge` | **24W / 0L / 6T (`+80.0%`)** | 12W / 0L / 18T (`+40.0%`) | 0W / 1L / 29T (`-3.3%`) | 0W / 0L / 30T |
| `abbreviation_phonetic` | **11W / 0L / 19T (`+36.7%`)** | 0W / 0L / 30T (`+0.0%`) | 0W / 7L / 23T (`-23.3%`) | 0W / 0L / 30T |
| `slang_lexical` | 0W / 0L / 30T (`+0.0%`) | 0W / 0L / 30T (`+0.0%`) | 0W / 2L / 28T (`-6.7%`) | 0W / 0L / 30T |
| `typo_nonword` | 0W / 0L / 30T (`+0.0%`) | 0W / 0L / 30T (`+0.0%`) | 0W / 6L / 24T (`-20.0%`) | 0W / 0L / 30T |
| `negative_controls_kbbi` | **0W / 0L / 30T (`+0.0%`)** | 0W / 3L / 27T (`-10.0%`) | 0W / 30L / 0T (`-100.0%`) | 0W / 0L / 30T |
| `negative_controls_code_switching` | **0W / 0L / 30T (`+0.0%`)** | 0W / 0L / 30T (`+0.0%`) | 0W / 30L / 0T (`-100.0%`) | 0W / 0L / 30T |

---

## 4. Running Live OpenAI-Compatible Judges (`openai-judge`)

When benchmarking with a live LLM judge (`OpenAICompatibleJudge`) against OpenAI, OpenRouter, Gemini's OpenAI-compatible endpoint, or local Ollama/vLLM servers:

```bash
export OPENAI_API_KEY="..."
basa-eval judge --suite judge_pilot --judge openai-judge --model gpt-4o-mini --limit 30 --output-dir runs/judge_live

# Local Ollama / vLLM endpoint (no API key required)
basa-eval judge --suite judge_pilot --judge openai-judge --base-url http://localhost:11434/v1 --model qwen2.5:7b --allow-empty-key --limit 30
```

- Every modified sample is judged twice by default (`(raw, norm)` and `(norm, raw)`); any order-dependent disagreement reconciles conservatively to `tie` (`position_consistent=False`).
- Unchanged samples (`pred_text == raw_text`) short-circuit without consuming API calls.
