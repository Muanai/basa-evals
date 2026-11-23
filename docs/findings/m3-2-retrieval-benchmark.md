# BASA Evals — Milestone 3.2 Evaluation Findings: Tier 3.2 RAG Semantic Retrieval Benchmark

- **Date:** 2026-11-23
- **Suite:** `retrieval_faq` (`dataset_version = v0.2.0`, `CC-BY-4.0`)
- **Corpus / Queries / Top-K:** `80` canonical Indonesian KB documents (`20` each across `ecommerce`, `fintech`, `saas_cloud`, `account_policy`) / `120` queries (`90` `noisy_colloquial` + `30` `negative_controls_rag`) / `K = 10`
- **Evaluated Systems (`basa 0.2.0`):** `raw-identity`, `simple-regex`, `sastrawi` (`1.2.1`), `basa-default`, `basa-concise`, `basa-full`
- **Evaluated Backends:**
  - Dense Semantic Retriever: `multilingual-e5-small` (`intfloat/multilingual-e5-small`, Run ID `7322c077-5105-4886-8b7f-fc1b7c329747`)
  - Lexical Retriever: `bm25-lexical` (Okapi BM25, Run ID `befcd127-bf31-40e2-8f54-c296fee4dc21`)
- **Framework Version:** `basa-evals 0.2.0` (commit `95d232856bc83daf8f02f761c6785be0b2018dfd`)

---

## 1. Executive Summary

Milestone 3.2 evaluates whether query-side Indonesian text normalization improves document retrieval ranking against a fixed, clean formal Indonesian knowledge base across both **dense multilingual embeddings** (`intfloat/multilingual-e5-small`) and **lexical keyword matching** (`bm25-lexical`).

### Key Takeaways

1. **Dense Semantic Embeddings Benefit Measurably from BASA Normalization:**
   - Across all 120 queries on `multilingual-e5-small`, `basa-default`, `basa-concise`, and `basa-full` improve `Hit@1` from **`92.50%` $\rightarrow$ `94.17%` (`+1.67%`)** and `MRR@10` from **`0.9483` $\rightarrow$ `0.9575` (`+0.0092`)**, achieving **`8W / 2L / 110N` (`+5.0%` Net Win Rate)**.
   - Isolating the `noisy_colloquial` challenge slice (`N = 90`), BASA increases `MRR@10` from **`0.9311` $\rightarrow$ `0.9489` (`+0.0178`)** and **`Hit@1` by `+3.33%` (`8W / 1L / 81N`)**.
2. **Sastrawi Stemming Degrades Both Dense and Lexical Retrieval:**
   - Aggressive morphological stemming degrades `MRR@10` across both backends: **`-0.0161` on `multilingual-e5-small` (`2W / 7L / 111N`, `-4.2%` Net Win Rate)** and **`-0.0204` on `bm25-lexical` (`0W / 5L / 115N`, `-4.2%` Net Win Rate)**, dropping `Hit@1` by `-1.67%` (E5) and `-3.33%` (BM25).
3. **Negative Controls Expose One Real Retrieval Safety Regression (`COD`):**
   - On the 30 clean formal queries (`negative_controls_rag`), `raw-identity`, `simple-regex`, and `sastrawi` preserve **`1.0000` MRR@10 (`0W / 0L / 30N`)** on both backends.
   - BASA achieves `1.0000` (`0W / 0L / 30N`) on `bm25-lexical`, but records **`0.9833` MRR@10 (`-0.0167`, `-3.33%` Hit@1, `0W / 1L / 29N`)** on `multilingual-e5-small` due to over-expanding the domain acronym `COD` into `bayar di tempat`.
4. **Pure Lexical BM25 Highlights Lexicon & Disambiguation Gaps:**
   - On `bm25-lexical`, BASA achieves `+0.0023` overall `MRR@10` (`+0.0031` on `noisy_colloquial`) with `3W / 6L / 111N` (`-2.5%` Net Win Rate), revealing how expanding high-frequency function words (`knp`, `dr`, `udh`) without normalizing adjacent domain slang (`brg`, `komplen`, `duitku`, `tbtb`) can perturb BM25 IDF weights.

---

## 2. Dense Retrieval Leaderboard (`multilingual-e5-small`)

**Run ID:** `7322c077-5105-4886-8b7f-fc1b7c329747`

### Overall Performance (`N = 120` Queries)

| System | Retriever | Raw Hit@1 | Norm Hit@1 | ΔHit@1 | Raw Hit@5 | Norm Hit@5 | ΔHit@5 | Raw MRR@10 | Norm MRR@10 | ΔMRR@10 | Wins / Losses / Neutral | Net Win Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `basa-default` | `multilingual-e5-small` | 92.50% | **94.17%** | **+1.67%** | 97.50% | 96.67% | -0.83% | 0.9483 | **0.9575** | **+0.0092** | **8W / 2L / 110N** | **+5.0%** |
| `basa-concise` | `multilingual-e5-small` | 92.50% | **94.17%** | **+1.67%** | 97.50% | 96.67% | -0.83% | 0.9483 | **0.9575** | **+0.0092** | **8W / 2L / 110N** | **+5.0%** |
| `basa-full` | `multilingual-e5-small` | 92.50% | **94.17%** | **+1.67%** | 97.50% | 96.67% | -0.83% | 0.9483 | **0.9575** | **+0.0092** | **8W / 2L / 110N** | **+5.0%** |
| `simple-regex` | `multilingual-e5-small` | 92.50% | 93.33% | +0.83% | 97.50% | 97.50% | +0.00% | 0.9483 | 0.9525 | +0.0042 | 1W / 0L / 119N | +0.8% |
| `raw-identity` | `multilingual-e5-small` | 92.50% | 92.50% | +0.00% | 97.50% | 97.50% | +0.00% | 0.9483 | 0.9483 | +0.0000 | 0W / 0L / 120N | +0.0% |
| `sastrawi` | `multilingual-e5-small` | 92.50% | 90.83% | -1.67% | 97.50% | 96.67% | -0.83% | 0.9483 | 0.9322 | -0.0161 | 2W / 7L / 111N | -4.2% |

### Slice Breakdown (`noisy_colloquial` vs. `negative_controls_rag`)

| System | Slice | Queries | Raw MRR@10 | Norm MRR@10 | ΔMRR@10 | ΔHit@1 | ΔHit@5 | Wins / Losses / Neutral |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `raw-identity` | `negative_controls_rag` | 30 | 1.0000 | 1.0000 | +0.0000 | +0.00% | +0.00% | 0W / 0L / 30N |
| `raw-identity` | `noisy_colloquial` | 90 | 0.9311 | 0.9311 | +0.0000 | +0.00% | +0.00% | 0W / 0L / 90N |
| `simple-regex` | `negative_controls_rag` | 30 | 1.0000 | 1.0000 | +0.0000 | +0.00% | +0.00% | 0W / 0L / 30N |
| `simple-regex` | `noisy_colloquial` | 90 | 0.9311 | 0.9367 | +0.0056 | +1.11% | +0.00% | 1W / 0L / 89N |
| `sastrawi` | `negative_controls_rag` | 30 | 1.0000 | 1.0000 | +0.0000 | +0.00% | +0.00% | 0W / 0L / 30N |
| `sastrawi` | `noisy_colloquial` | 90 | 0.9311 | 0.9096 | -0.0215 | -2.22% | -1.11% | 2W / 7L / 81N |
| `basa-default` | `negative_controls_rag` | 30 | 1.0000 | 0.9833 | -0.0167 | -3.33% | +0.00% | 0W / 1L / 29N |
| `basa-default` | `noisy_colloquial` | 90 | 0.9311 | **0.9489** | **+0.0178** | **+3.33%** | -1.11% | **8W / 1L / 81N** |
| `basa-concise` | `negative_controls_rag` | 30 | 1.0000 | 0.9833 | -0.0167 | -3.33% | +0.00% | 0W / 1L / 29N |
| `basa-concise` | `noisy_colloquial` | 90 | 0.9311 | **0.9489** | **+0.0178** | **+3.33%** | -1.11% | **8W / 1L / 81N** |
| `basa-full` | `negative_controls_rag` | 30 | 1.0000 | 0.9833 | -0.0167 | -3.33% | +0.00% | 0W / 1L / 29N |
| `basa-full` | `noisy_colloquial` | 90 | 0.9311 | **0.9489** | **+0.0178** | **+3.33%** | -1.11% | **8W / 1L / 81N** |

---

## 3. Lexical Retrieval Baseline (`bm25-lexical`)

**Run ID:** `befcd127-bf31-40e2-8f54-c296fee4dc21`

### Overall Performance (`N = 120` Queries)

| System | Retriever | Raw Hit@1 | Norm Hit@1 | ΔHit@1 | Raw Hit@5 | Norm Hit@5 | ΔHit@5 | Raw MRR@10 | Norm MRR@10 | ΔMRR@10 | Wins / Losses / Neutral | Net Win Rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `raw-identity` | `bm25-lexical` | 93.33% | 93.33% | +0.00% | 96.67% | 96.67% | +0.00% | 0.9468 | 0.9468 | +0.0000 | 0W / 0L / 120N | +0.0% |
| `simple-regex` | `bm25-lexical` | 93.33% | 93.33% | +0.00% | 96.67% | 96.67% | +0.00% | 0.9468 | 0.9468 | +0.0000 | 0W / 0L / 120N | +0.0% |
| `basa-default` | `bm25-lexical` | 93.33% | 93.33% | +0.00% | 96.67% | 95.83% | -0.83% | 0.9468 | 0.9490 | +0.0023 | 3W / 6L / 111N | -2.5% |
| `basa-concise` | `bm25-lexical` | 93.33% | 93.33% | +0.00% | 96.67% | 95.83% | -0.83% | 0.9468 | 0.9490 | +0.0023 | 3W / 6L / 111N | -2.5% |
| `basa-full` | `bm25-lexical` | 93.33% | 93.33% | +0.00% | 96.67% | 95.83% | -0.83% | 0.9468 | 0.9490 | +0.0023 | 3W / 6L / 111N | -2.5% |
| `sastrawi` | `bm25-lexical` | 93.33% | 90.00% | -3.33% | 96.67% | 96.67% | +0.00% | 0.9468 | 0.9264 | -0.0204 | 0W / 5L / 115N | -4.2% |

### Slice Breakdown (`noisy_colloquial` vs. `negative_controls_rag`)

| System | Slice | Queries | Raw MRR@10 | Norm MRR@10 | ΔMRR@10 | ΔHit@1 | ΔHit@5 | Wins / Losses / Neutral |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| `raw-identity` | `negative_controls_rag` | 30 | 1.0000 | 1.0000 | +0.0000 | +0.00% | +0.00% | 0W / 0L / 30N |
| `raw-identity` | `noisy_colloquial` | 90 | 0.9290 | 0.9290 | +0.0000 | +0.00% | +0.00% | 0W / 0L / 90N |
| `simple-regex` | `negative_controls_rag` | 30 | 1.0000 | 1.0000 | +0.0000 | +0.00% | +0.00% | 0W / 0L / 30N |
| `simple-regex` | `noisy_colloquial` | 90 | 0.9290 | 0.9290 | +0.0000 | +0.00% | +0.00% | 0W / 0L / 90N |
| `sastrawi` | `negative_controls_rag` | 30 | 1.0000 | 1.0000 | +0.0000 | +0.00% | +0.00% | 0W / 0L / 30N |
| `sastrawi` | `noisy_colloquial` | 90 | 0.9290 | 0.9019 | -0.0272 | -4.44% | +0.00% | 0W / 5L / 85N |
| `basa-default` | `negative_controls_rag` | 30 | 1.0000 | 1.0000 | +0.0000 | +0.00% | +0.00% | 0W / 0L / 30N |
| `basa-default` | `noisy_colloquial` | 90 | 0.9290 | 0.9321 | +0.0031 | +0.00% | -1.11% | 3W / 6L / 81N |
| `basa-concise` | `negative_controls_rag` | 30 | 1.0000 | 1.0000 | +0.0000 | +0.00% | +0.00% | 0W / 0L / 30N |
| `basa-concise` | `noisy_colloquial` | 90 | 0.9290 | 0.9321 | +0.0031 | +0.00% | -1.11% | 3W / 6L / 81N |
| `basa-full` | `negative_controls_rag` | 30 | 1.0000 | 1.0000 | +0.0000 | +0.00% | +0.00% | 0W / 0L / 30N |
| `basa-full` | `noisy_colloquial` | 90 | 0.9290 | 0.9321 | +0.0031 | +0.00% | -1.11% | 3W / 6L / 81N |

---

## 4. Deep-Dive Query Error Analysis

### Representative Retrieval Wins (`basa 0.2.0`)

1. **`rag-q-0086` (`kb-acc-18` — Zero-recall rescue on BM25 `None -> 1`; rank gain on E5 `2 -> 1`):**
   - *Raw Query:* `barusan ganti username tp skrg nyesel mau balikin lg kok gabisa?`
   - *BASA Normalized:* `barusan ganti username tapi sekarang menyesal mau balikin lagi kok tidak bisa?`
   - *Mechanism:* Expanding `nyesel` $\rightarrow$ `menyesal`, `lg` $\rightarrow$ `lagi`, and `gabisa` $\rightarrow$ `tidak bisa` bridges the lexical and semantic gap to the formal username-recovery KB document.
2. **`rag-q-0004` (`kb-ecom-02` — E5 `2 -> 1`):**
   - *Raw Query:* `ongkir pengembalian brg krn salah kirim sapa yg nanggung yaaa?`
   - *BASA Normalized:* `ongkos kirim pengembalian brg karena salah kirim sapa yang nanggung ya?`
   - *Mechanism:* Expanding `ongkir` $\rightarrow$ `ongkos kirim` aligns directly with the KB document terminology.
3. **`rag-q-0021` (`kb-ecom-17` — E5 `2 -> 1`):**
   - *Raw Query:* `slh masukin alamat pengiriman nihhh, msh bsa diganti gk stlh bayar?`
   - *BASA Normalized:* `slh masukkan alamat pengiriman nih, masih bisa diganti tidak setelah bayar?`
4. **`rag-q-0026` (`kb-fin-02` — E5 `None -> 6`) & `rag-q-0008` (`kb-ecom-05` — E5 `None -> 9`):**
   - *Raw Queries:* `udah bayar pake va dr td tp blm masuk2 jugaa, gmn ini?` / `gw salah pencet beli nihh, bsa batalin pesenan gk kl udh dicetak resinya?`
   - *Mechanism:* Normalizing `pake`, `dr td`, `udh`, `gw`, `bsa` lifts previously unretrieved queries (`rank = None`) into Top-10 recall.

### Actionable Findings for `basa v0.3.0`

1. **Ambiguous Abbreviation Collision (`dl` $\rightarrow$ `batas waktu`):**
   - In `rag-q-0010` (`blh buka paket dl gkkk sblm bayar ke kurir cod?`), `dl` is colloquial for *dulu* ("first / before"), but `basa 0.2.0` expands `dl` $\rightarrow$ `batas waktu` ("deadline"). That spurious phrase shifts dense E5 similarity away from the COD inspection policy (`kb-ecom-06`, rank `1 -> 8`).
2. **Domain Acronym Over-Expansion on Negative Controls (`COD` $\rightarrow$ `bayar di tempat`):**
   - In clean formal query `rag-q-0093` (`Berapa batas maksimal transaksi untuk pembayaran COD melalui layanan kurir?`), expanding `COD` to `bayar di tempat` lowers E5 rank (`1 -> 2`) because formal KB doc `kb-ecom-06` uses the standard uppercase acronym `COD`. Acronyms in uppercase or clean contexts should be preserved verbatim.
3. **Function-Word vs. Content-Word Asymmetry in Lexical BM25:**
   - Expanding stopword-like function words (`knp -> kenapa`, `dr -> dari`, `udh -> sudah`, `dgn -> dengan`) while leaving adjacent domain tokens unnormalized (`brg -> barang`, `komplen -> komplain`, `duitku -> uang saya`, `tbtb -> tiba-tiba`, `slh -> salah`, `pesenan -> pesanan`, `dtg -> datang`) caused 6 small rank shifts on BM25 (`rag-q-0011`, `rag-q-0014`, `rag-q-0023`, `rag-q-0035`, `rag-q-0078`, `rag-q-0079`).
4. **Morphological Destruction Under Stemming (`sastrawi`):**
   - Stripping prefixes/suffixes turns `pengiriman` $\rightarrow$ `kirim`, `pengajuan sanggahan` $\rightarrow$ `aju sanggah`, `berkala` $\rightarrow$ `kala`, `keamanan` $\rightarrow$ `aman`, and `kebesaran` $\rightarrow$ `besar`, degrading both BM25 (`-0.0204` MRR@10) and dense E5 embeddings (`-0.0161` MRR@10).
