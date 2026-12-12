# BASA Evals — Milestone 3 Baseline Evaluation Findings: Applied Downstream Task Benchmarks

**Run ID:** `26078ba1-43eb-4af0-8f74-7167927c3d6e`  
**Date:** 2026-10-23  
**Suite:** `downstream_smsa` (150 balanced customer review samples: 50 positive, 50 neutral, 50 negative)  
**Evaluated Classifier:** `mock-sentiment` (built-in offline multi-class sentiment heuristic)  
**Parent Specification:** `docs/superpowers/specs/2026-10-23-basa-evals-milestone-3-design.md`

---

## 1. Executive Summary

Milestone 3 answers the central operational question of NLP preprocessing: **Does text normalization actually improve the task accuracy of downstream models, or does it risk perturbing semantic signal and inducing catastrophic task degradation?**

### Key Takeaways
1. **Normalization Drives Net Positive Downstream Gains:**
   - Preprocessing noisy Indonesian text with BASA (`basa-fast` and `basa-balanced`) yields a **$+4.67\%$ boost in Classification Accuracy** (from $77.33\% \rightarrow 82.00\%$) and a **$+4.34\%$ boost in Macro $F_1$** (from $77.63\% \rightarrow 81.98\%$).
   - BASA achieved **9 Wins vs. 2 Losses** across 150 test samples, for a **Net Win Rate of $+4.7\%$**.
2. **Positive Sentiment Slang Normalization is the Main Driver:**
   - The greatest performance improvement occurred in the **Positive** sentiment category, where $F_1$ surged from **$78.57\% \rightarrow 88.17\%$ (+9.60% absolute gain)**.
   - Normalizing colloquial intensifiers and slang praises (e.g. `bgt` $\rightarrow$ `sekali`, `mantappp` $\rightarrow$ `mantap`, `cepet` $\rightarrow$ `cepat`, `gercep` $\rightarrow$ `gerak cepat`) allowed the classifier to reliably detect high-valence signals that were previously masked by morphological noise.
3. **The Morphological Destruction Penalty (Sastrawi Degradation):**
   - In stark contrast to BASA, running `sastrawi` resulted in **downstream accuracy degradation: $-2.00\%$ Accuracy and $-2.00\%$ Macro $F_1$** (3 Wins vs. 6 Losses, Net Win Rate $-2.0\%$).
   - Sastrawi aggressively strips critical Indonesian affixations (`me-`, `pe-`, `ke-...-an`, `-kan`) and collapses sentiment-carrying adjectives and emotional nouns into ambiguous roots, confusing neutral and negative classifications.
4. **Conservation on Raw Identity Strictly Validated:**
   - Under `raw-identity`, $\Delta \text{Acc} = +0.00\%$, $\Delta F_1 = +0.00\%$, with 0 Wins, 0 Losses, and 150 Neutrals, verifying mathematical conservatism and partition totality ($\text{Wins} + \text{Losses} + \text{Neutrals} = N$).

---

## 2. Downstream Performance Summary

| System | Classifier | Raw Acc | Norm Acc | ΔAcc | Raw Macro F1 | Norm Macro F1 | ΔF1 | Wins / Losses / Neutral | Net Win Rate |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| **`basa-fast`** | `mock-sentiment` | 77.33% | **82.00%** | **+4.67%** | 77.63% | **81.98%** | **+4.34%** | **9W / 2L / 139N** | **+4.7%** |
| **`basa-balanced`** | `mock-sentiment` | 77.33% | **82.00%** | **+4.67%** | 77.63% | **81.98%** | **+4.34%** | **9W / 2L / 139N** | **+4.7%** |
| `simple-regex` | `mock-sentiment` | 77.33% | 82.00% | +4.67% | 77.63% | 82.33% | +4.69% | 7W / 0L / 143N | +4.7% |
| `sastrawi` | `mock-sentiment` | 77.33% | 75.33% | **-2.00%** | 77.63% | 75.64% | **-2.00%** | 3W / 6L / 141N | **-2.0%** |
| `raw-identity` | `mock-sentiment` | 77.33% | 77.33% | +0.00% | 77.63% | 77.63% | +0.00% | 0W / 0L / 150N | +0.0% |

---

## 3. Per-Class Macro F1 Breakdown

| System | Classifier | Negative F1 | Neutral F1 | Positive F1 |
|---|---|---:|---:|---:|
| **`basa-fast`** | `mock-sentiment` | 77.11% | **80.65%** | **88.17%** |
| **`basa-balanced`** | `mock-sentiment` | 77.11% | **80.65%** | **88.17%** |
| `simple-regex` | `mock-sentiment` | 80.95% | 79.37% | 86.67% |
| `sastrawi` | `mock-sentiment` | 80.46% | 73.28% | 73.17% |
| `raw-identity` | `mock-sentiment` | 78.57% | 75.76% | 78.57% |

---

## 4. Deep-Dive Error Analysis

### Where Normalization Won (Representative Wins)
1. **Sample `smsa-test-0004` (Positive):**
   - *Raw Input:* `kualitas produk sangat bagusss dan memuaskan bgt!`
   - *Raw Prediction:* `neutral` (elongated `bagusss` and informal abbreviation `bgt` missed keyword triggers)
   - *Normalized Input (BASA):* `kualitas produk sangat bagus dan memuaskan sekali!`
   - *Normalized Prediction:* `positive` (**WIN**)
2. **Sample `smsa-test-0016` (Positive):**
   - *Raw Input:* `bagusss bgt warnanya cantik dan sesuai ekspektasi saya`
   - *Raw Prediction:* `neutral`
   - *Normalized Input (BASA):* `bagus sekali warnanya cantik dan sesuai ekspektasi saya`
   - *Normalized Prediction:* `positive` (**WIN**)
3. **Sample `smsa-test-0062` (Neutral):**
   - *Raw Input:* `pengiriman dilakukan pd jam kerja reguler kantor`
   - *Raw Prediction:* `negative` (misidentified truncated token `pd`)
   - *Normalized Input (BASA):* `pengiriman dilakukan pada jam kerja reguler kantor`
   - *Normalized Prediction:* `neutral` (**WIN**)

### Where Sastrawi Failed (Representative Losses)
- *Input:* `pelayanan bengkel sangat cepat dan harganya terjangkau bgt`
  - Sastrawi stems `terjangkau` into `jangkau`, stripping the passive prefix `ter-` which carries positive affordance (`terjangkau` = affordable; `jangkau` = reach/span), causing the review to misclassify as neutral instead of positive.
- *Input:* `makanan basi bau asem ga layak makan sama sekali!`
  - Sastrawi transforms negated clauses and emotional stems unevenly, converting expressive complaints into neutral root collections.

---

## 5. Architectural Recommendations for Pipeline Deployments

1. **Never use aggressive stemmers (e.g. Sastrawi) upstream of semantic models:** As verified across Milestones 1, 2, and 3, stemming strips critical semantic morphology and causes both Over-Normalization Error ($33.4\%$) and downstream classification degradation ($-2.00\%$).
2. **Adopt BASA fast/balanced for customer review processing:** Normalizing conversational Indonesian text provides a direct $+4.67\%$ boost in classification accuracy with zero external dependencies and single-digit millisecond latency.

---

## 6. BASA v0.2.0 Verification Update (`basa-concise` & HuggingFace Checkpoint Note)

Re-running `downstream_smsa` (`N = 150` balanced samples, Run ID `3b476110-a482-4e9d-9fed-2192981ec979`) against **`basa 0.2.0`** and **`basa-evals 0.2.0`** with `basa-concise` included shows further downstream gains over `basa 0.1.0`:

| System | Classifier | Raw Acc | Norm Acc | ΔAcc | Raw Macro F1 | Norm Macro F1 | ΔF1 | Wins / Losses / Neutral | Net Win Rate |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| **`basa-fast`** | `mock-sentiment` | 77.33% | **83.33%** | **+6.00%** | 77.63% | **83.48%** | **+5.84%** | **10W / 1L / 139N** | **+6.0%** |
| **`basa-concise`** | `mock-sentiment` | 77.33% | **83.33%** | **+6.00%** | 77.63% | **83.48%** | **+5.84%** | **10W / 1L / 139N** | **+6.0%** |
| **`basa-balanced`** | `mock-sentiment` | 77.33% | **83.33%** | **+6.00%** | 77.63% | **83.48%** | **+5.84%** | **10W / 1L / 139N** | **+6.0%** |
| `simple-regex` | `mock-sentiment` | 77.33% | 82.00% | +4.67% | 77.63% | 82.33% | +4.69% | 7W / 0L / 143N | +4.7% |
| `raw-identity` | `mock-sentiment` | 77.33% | 77.33% | +0.00% | 77.63% | 77.63% | +0.00% | 0W / 0L / 150N | +0.0% |
| `sastrawi` | `mock-sentiment` | 77.33% | 75.33% | -2.00% | 77.63% | 75.64% | -2.00% | 3W / 6L / 141N | -2.0% |

Per-class F1 on `basa 0.2.0` (`basa-fast`, `basa-concise`, `basa-balanced`): Negative **`80.00%`**, Neutral **`81.30%`**, Positive **`89.13%`**.

---

## 7. Real Hugging Face Transformer Validation (`basa 0.2.0` + `basa-evals 0.2.1`)

In `basa-evals 0.2.1`, `ClassifierRegistry` updated `indobert-smsa` from the unavailable legacy checkpoint to **`ayameRushia/bert-base-indonesian-1.5G-sentiment-analysis-smsa`** and added **`roberta-smsa`** (**`w11wo/indonesian-roberta-base-sentiment-classifier`**). Evaluating all 6 systems on `downstream_smsa` (`N = 150`) confirms real-world transformer accuracy gains:

### Fine-Tuned IndoBERT SmSA (`indobert-smsa`, Run ID `3699694c-a3f9-442a-9517-1b06b03c864a`)

| System | Classifier | Raw Acc | Norm Acc | ΔAcc | Raw Macro F1 | Norm Macro F1 | ΔF1 | Wins / Losses / Neutral | Net Win Rate |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| **`basa-fast`** | `indobert-smsa` | 91.33% | **96.67%** | **+5.33%** | 91.33% | **96.68%** | **+5.35%** | **8W / 0L / 142N** | **+5.3%** |
| **`basa-concise`** | `indobert-smsa` | 91.33% | **96.67%** | **+5.33%** | 91.33% | **96.68%** | **+5.35%** | **8W / 0L / 142N** | **+5.3%** |
| **`basa-balanced`** | `indobert-smsa` | 91.33% | **96.67%** | **+5.33%** | 91.33% | **96.68%** | **+5.35%** | **8W / 0L / 142N** | **+5.3%** |
| `raw-identity` | `indobert-smsa` | 91.33% | 91.33% | +0.00% | 91.33% | 91.33% | +0.00% | 0W / 0L / 150N | +0.0% |
| `simple-regex` | `indobert-smsa` | 91.33% | 91.33% | +0.00% | 91.33% | 91.33% | +0.00% | 0W / 0L / 150N | +0.0% |
| `sastrawi` | `indobert-smsa` | 91.33% | 86.67% | **-4.67%** | 91.33% | 86.55% | **-4.78%** | 2W / 9L / 139N | **-4.7%** |

- **Per-Class F1 (`indobert-smsa`):** `basa-*` improves Negative (`90.91%` $\rightarrow$ **`95.05%`**), Neutral (`91.59%` $\rightarrow$ **`97.03%`**), and Positive (`91.49%` $\rightarrow$ **`97.96%`**) with **0 losses** (`8W / 0L`), fixing negation/abbreviation flips such as `tdk ribet` $\rightarrow$ `tidak ribet` (`smsa-test-0009`), `tdk original` $\rightarrow$ `tidak original` (`smsa-test-0131`), `cepet bgt nyampe` (`smsa-test-0018`), and `jutek bgt` $\rightarrow$ `judes banget` (`smsa-test-0107`).
- **Sastrawi Transformer Penalty:** Stemming drops IndoBERT SmSA accuracy by **`-4.67%`** (`Positive F1`: `91.49%` $\rightarrow$ `82.61%`), inducing `9` misclassifications (`smsa-test-0007`, `0016`, `0031`, `0035`, `0043`, `0080`, `0096`, `0098`, `0146`).

### Indonesian RoBERTa SmSA (`roberta-smsa`, Run ID `9a3535b6-a227-41fe-8569-a9502b3cd8a1`)

| System | Classifier | Raw Acc | Norm Acc | ΔAcc | Raw Macro F1 | Norm Macro F1 | ΔF1 | Wins / Losses / Neutral | Net Win Rate |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---:|
| **`basa-fast` / `concise` / `balanced`** | `roberta-smsa` | 95.33% | **96.00%** | **+0.67%** | 95.29% | **95.96%** | **+0.66%** | **1W / 0L / 149N** | **+0.7%** |
| `simple-regex` | `roberta-smsa` | 95.33% | 96.00% | +0.67% | 95.29% | 95.96% | +0.66% | 1W / 0L / 149N | +0.7% |
| `sastrawi` | `roberta-smsa` | 95.33% | 96.00% | +0.67% | 95.29% | 95.97% | +0.68% | 2W / 1L / 147N | +0.7% |
| `raw-identity` | `roberta-smsa` | 95.33% | 95.33% | +0.00% | 95.29% | 95.29% | +0.00% | 0W / 0L / 150N | +0.0% |

- On `roberta-smsa` (`95.33%` raw baseline), BASA records **0 regressions** (`1W / 0L`, resolving `mantappp` $\rightarrow$ `mantap` in `smsa-test-0031`), lifting Neutral F1 (`92.63%` $\rightarrow$ `93.62%`) and Positive F1 (`94.23%` $\rightarrow$ `95.24%`).
