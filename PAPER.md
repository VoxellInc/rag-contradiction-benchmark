# Corpus Subspace Conditioning (`C_corpus`), Pre-Synthesis Contradiction Detection, and Voronoi Bridge Retrieval Across 108 Developer Documentation Corpora (2026 Empirical Study)

**Authors:** Jonathan Corners, Voxell Research ([Voxell, Inc.](https://voxell.ai))  
**Release Version:** `v1.1.0` (`2026-12-02`)  
**Dataset License:** `CC-BY-4.0`  
**Repository:** [https://github.com/VoxellInc/rag-contradiction-benchmark](https://github.com/VoxellInc/rag-contradiction-benchmark)  
**Live Audit Index:** [https://voxell.ai/audit/](https://voxell.ai/audit/)

---

## Abstract

Retrieval-Augmented Generation (RAG), **Model Context Protocol (MCP)** tool servers, and **Agent2Agent (A2A)** multi-agent workflows increasingly rely on dense vector embeddings over living technical and enterprise corpora. Yet unconditioned top-`k` cosine retrieval exhibits three measurable failure modes in production: (1) **domain anisotropy**, where shared corpus vocabulary compresses passage embeddings into a narrow angular cone; (2) **silent temporal and cross-document contradiction drift**, where superseded policies or stale release documentation co-locate in the top-`k` neighborhood alongside active versions; and (3) **Voronoi cell isolation and Matryoshka Representation Learning (MRL) norm distortion**, where single-entity chunks, pronoun-split passages, or unnormalized MRL prefixes lose up to `0.1123` in cosine similarity or collapse dot-product ranking altogether.

This paper reports empirical measurements from a 2026 study across **108 public developer documentation corpora** (`datasets/state_of_ai_docs_2026_summary.json`), **30 enterprise contradiction collision pairs / 60 documents** (`data/contradiction_pairs.jsonl`), and **controlled high-dimensional vector geometry probes** on `gemini-embedding-001` (`3072d` and `768d` MRL) and **Voxell Forge** `Pro` (`2560d` MRL) (`datasets/gemini_embedding_001_voronoi_telemetry.json`). Across the 108 audited developer documentation domains, `69.4%` (`75/108`) publish `/llms.txt`, while raw HTML pages carry `95.6%` mean (`98.3%` median) non-content token bloat relative to pruned semantic spans. Applying zero-LLM Corpus Subspace Conditioning (`C_corpus`) on `2560d` vectors raises Stage-1 `Recall@20` to `99.04%` (`87 ms` P50), two-stage `Max` neural reranking reaches `0.8849 nDCG@10` (`75.93% Strict@1`), Context Firewall sentence-span pruning achieves `>85%` MCP token deflation, and pre-synthesis Coherence conflict holds isolate numeric drift and modal polarity inversions prior to LLM synthesis.

---

## 1. Empirical Audit of 108 Developer Documentation Corpora

To quantify how real-world engineering documentation behaves when ingested by coding agents via **Model Context Protocol (MCP)** or **Agent2Agent (A2A)** retrieval pipelines, we audited `108` production documentation domains spanning seven infrastructure categories (`datasets/state_of_ai_docs_2026_summary.json`):

| Category | Audited Sites | Share of Study |
| --- | ---: | ---: |
| AI & Agent Stack | 21 | 19.4% |
| Cloud & Infra | 21 | 19.4% |
| Frameworks & Languages | 21 | 19.4% |
| Data & Vector DB | 18 | 16.7% |
| APIs & SaaS | 11 | 10.2% |
| Security & Identity | 10 | 9.3% |
| Observability | 6 | 5.6% |
| **Total** | **108** | **100.0%** |

### 1.1 Aggregate Readiness, `/llms.txt` Adoption, and Token Bloat

Each site was probed over HTTPS for `/llms.txt` availability and representative technical pages, embedded with Voxell Forge `Pro` (`2560d`) with `C_corpus` subspace conditioning, evaluated for Generative Engine Optimization (GEO) citation density, scanned for cross-page factual/version contradictions, and measured for raw-HTML-to-pruned-span token bloat:

| Metric | Measured Value | Empirical Interpretation |
| --- | ---: | --- |
| Total Developer Corpora Audited | `108` | Live production documentation domains |
| Mean Overall Documentation Truth Score | `81.6 / 100` | `11` Grade A, `71` Grade B, `25` Grade C, `1` Grade F |
| Mean RAG Structural Readiness Score | `91.4 / 100` | Heading hierarchy, code-fence integrity, chunk boundary cleanliness |
| Mean GEO Citation Density Score | `65.7 / 100` | Grounded quantitative specificity and self-contained entity claims |
| `/llms.txt` Adoption (`has_llms_txt`) | `69.4%` (`75 / 108`) | `30.6%` (`33 / 108`) still lack machine-readable agent sitemaps |
| Mean Raw HTML Token Bloat | `95.6%` | Navigation trees, SSR hydration JSON, inline SVG, and cookie chrome |
| Median Raw HTML Token Bloat | `98.3%` | Top enterprise docs reach `99.5%` raw HTML token overhead |
| Cross-Page Version Collisions Detected | `6` conflicts | Exemplified by unarchived multi-version tag collisions (e.g. `v1.40.2` vs `v1.40.1`) |

Without Context Firewall span pruning, agents fetching raw documentation pages or unpruned multi-chunk payloads waste `95.6%` to `99.5%` of context window budget on structural boilerplate. Sentence-span pruning inside Voxell Forge's MCP and A2A retrieval pipeline delivers `>85%` MCP token deflation even after HTML-to-Markdown conversion.

---

## 2. Corpus Subspace Conditioning (`C_corpus`)

### 2.1 Narrow-Cone Anisotropy in Domain-Specific Corpora

General-purpose embedding models map specialized enterprise corpora (such as SEC 10-K filings, HIPAA compliance policies, or Kubernetes SRE runbooks) into a narrow region of the unit hypersphere $\mathbb{S}^{d-1}$. Every chunk shares high-weight domain tokens, inflating baseline pairwise cosine similarity and compressing the discriminative margin between the true answer passage and topically adjacent distractors.

Let $\{x_i\}_{i=1}^N \subset \mathbb{R}^d$ denote L2-normalized passage embeddings ($\|x_i\|_2 = 1$) for a target corpus. Define the empirical corpus centroid $\mu_{\text{corpus}} = \frac{1}{N}\sum_{i=1}^N x_i$ and dominant common-mode subspace projection $P_{\text{corpus}}$ estimated purely from linear algebra at ingest time (zero LLM calls, zero generative rewrite latency). Corpus Subspace Conditioning transforms raw embeddings via:

$$x_i' = \frac{(I - \alpha P_{\text{corpus}})(x_i - \mu_{\text{corpus}})}{\|(I - \alpha P_{\text{corpus}})(x_i - \mu_{\text{corpus}})\|_2}$$

By subtracting the shared corpus dialect mode and re-projecting onto the unit sphere, `C_corpus` restores angular separation along the coordinates that distinguish document versions, numeric thresholds, and exception clauses.

### 2.2 Multi-Corpus Retrieval Performance

On Voxell's public multi-corpus benchmark (`7,817` documents, `980,885` passages, `800` evaluation queries across SEC EDGAR filings, USPTO patents, NASA technical reports, and arXiv papers; [https://voxell.ai/retrieval/](https://voxell.ai/retrieval/)) alongside controlled enterprise evaluation:

- **Stage-1 Conditioned Recall (`Pro 2560d` + `C_corpus`):** `99.04% Recall@20` and `0.6652` Stage-1 `nDCG@10` at `87 ms` P50 latency.
- **Stage-2 Neural Reranking (`Max`):** `0.8849 nDCG@10` and `75.93% Strict@1` top-1 passage accuracy.
- **Research Model Provenance:** Voxell's `Ingot-8B-R3` achieves `75.98` mean task score across 41 tasks on the public MTEB English v2 leaderboard.

---

## 3. Pre-Synthesis Contradiction Detection (`Coherence`)

Standard vector retrieval treats relevance as independent per chunk: if `Policy_2024.md` states *"Refund requests are accepted within 30 calendar days"* and `Policy_2026.md` states *"Refund requests are accepted within 14 calendar days"*, both chunks exhibit high cosine similarity to the query *"What is the enterprise SaaS refund window?"*. When both enter an LLM prompt or **Model Context Protocol (MCP)** tool response unmarked, downstream models hallucinate blended policies or cite superseded terms.

### 3.1 Taxonomy of Enterprise Contradictions (`data/contradiction_pairs.jsonl`)

Version `1.1.0` of this benchmark provides `30` curated collision pairs (`60` documents) across four operational domains and two structural conflict classes:

1. **`numeric_drift`**: Quantitative SLA, retention, reserve, timeout, or cryptographic rotation intervals that changed across effective dates (`30` vs `14` days, `72` vs `24` hours, `$18M` vs `$32M`, `365` vs `90` days).
2. **`modal_polarity_inversion`**: Boolean or normative permission flips where an action moves from permitted/enabled to prohibited/rejected (`TLS 1.2 supported` vs `rejected`, `PermitRootLogin yes` vs `prohibited`, GraphQL `__schema` introspection `enabled` vs `disabled`, Valkey `allkeys-lru` vs `noeviction`).

### 3.2 Fail-Closed Conflict Holds for MCP and A2A Agents

Voxell Forge's **Coherence** engine evaluates retrieved candidate neighborhoods for shared entity-attribute anchors with divergent numeric bindings or inverted modal polarity prior to answer synthesis (`GET /v1/answers/{corpus}/conflicts` and keyless `POST /api/v1/agent/xray`). Instead of silently averaging incompatible rules, the retrieval layer emits a structured conflict receipt identifying both document IDs, effective dates, and conflicting spans so MCP coding assistants and A2A orchestrators fail closed or apply explicit bitemporal precedence.

---

## 4. Voronoi Bridge Retrieval & Matryoshka Norm Collapse Telemetry

We conducted five controlled vector geometry experiments on Google's `gemini-embedding-001` (`3072d` native output and `768d` Matryoshka prefix) to measure how chunk framing, asymmetric task conditioning, acronym disambiguation, and L2 normalization govern retrieval Voronoi cells (`datasets/gemini_embedding_001_voronoi_telemetry.json`):

| Probe Experiment | Target Query | `3072d` Cosine (Baseline -> Optimized) | `3072d` Delta | `768d` MRL Cosine (L2 Normed) | Unnormed `768d` Dot Product | `768d` Prefix L2 Norm | 1-Bit Binary Agreement |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| 1. Voronoi Bridge Chunk vs Self-Only Copy | `"Cohere Rerank 3.5 pricing"` | `0.7329 -> 0.8385` | **`+0.1056`** | `0.7195 -> 0.8318` (`+0.1123`) | `0.2883` | `0.5845` | `67.97% -> 75.00%` |
| 2. Zero-Pronoun Entity-Anchored vs Split Chunk | `"Vertex AI Search pricing per GB"` | `0.7615 -> 0.8211` | **`+0.0596`** | `0.7553 -> 0.8183` (`+0.0629`) | `0.2878` | `0.5862` | `70.57% -> 77.86%` |
| 3. Asymmetric `RETRIEVAL_DOCUMENT` Title Conditioning | `"pgvector 2000 dimension limit hnsw fix"` | `0.7672 -> 0.8386` | **`+0.0714`** | `0.7572 -> 0.8338` (`+0.0766`) | `0.2899` | `0.5835` | `70.54% -> 77.54%` |
| 4. Dual-Anchored `Model Context Protocol (MCP)` vs Bare `MCP` | `"Model Context Protocol server for private engineering documentation"` | `0.7219 -> 0.8185` | **`+0.0966`** | `0.7132 -> 0.8111` (`+0.0979`) | `0.2793` | `0.5841` | `66.70% -> 72.36%` |
| 5. Verbatim `stderr` Signature vs Paraphrased Prose | `"ERROR: column cannot have more than 2000 dimensions pgvector"` | `0.8037 -> 0.8506` | **`+0.0469`** | `0.7992 -> 0.8459` (`+0.0466`) | `0.2918` | `0.5823` | `74.80% -> 78.97%` |

### Key Geometric Takeaways

1. **Voronoi Bridge Co-Occurrence (`+0.1056` at `3072d`, `+0.1123` at `768d` MRL):** A document describing an alternative architecture only enters the query's top-`k` Voronoi cell when the passage explicitly co-anchors the incumbent entity and metric alongside the challenger specification.
2. **Matryoshka Prefix L2 Norm Collapse (`~0.584` L2 Norm at `768d`):** Truncating `3072d` vectors to `768d` drops vector L2 norm from `1.0000` to `0.5823..0.5862`. Feeding unnormalized `768d` slices into inner-product (`vector_ip_ops` / dot-product) indexes collapses similarity scores from `~0.83` to `~0.28` and introduces magnitude variance bias across passages. Voxell Forge (`Turbo 1024d` and `Pro 2560d`) performs server-side L2 re-normalization on every MRL slice (`256..2560`), preserving unit-norm geometry and native compatibility with `pgvector` HNSW's `2,000`-dimension `vector` index ceiling.
3. **Dual-Anchored Emerging Protocol Terms (`+0.0966`):** Bare post-cutoff or overloaded acronyms (`MCP`, `A2A`) suffer lexical ambiguity against unrelated training-set expansions. Writing **`Model Context Protocol (MCP)`** and **`Agent2Agent (A2A)`** on first chunk appearance shifts dense cosine similarity by nearly `+0.10` and boosts 1-bit binary quantization agreement by `+5.66` percentage points.
4. **Zero-Pronoun Self-Contained Chunks (`+0.0596`) & Verbatim `stderr` Signatures (`+0.0469`):** Eliminating cross-chunk pronoun anaphora (`"It costs..."`) and preserving exact database/compiler error strings (`ERROR: column cannot have more than 2000 dimensions`) materially tighten both FP32 cosine and 1-bit Hamming retrieval.

---

## 5. Reproducibility & Artifacts

All datasets and evaluation scripts in this repository are self-contained and executable without credentials:

- `data/contradiction_pairs.jsonl`: `30` enterprise contradiction collision pairs (`60` documents) with `eval_query` and `ground_truth_resolution`.
- `datasets/state_of_ai_docs_2026_summary.json`: Aggregate statistics, category breakdown, grade distribution, token bloat rankings, and contradiction telemetry across `108` developer documentation domains.
- `datasets/gemini_embedding_001_voronoi_telemetry.json`: Exact `3072d`, `768d` MRL, unnormalized dot-product, prefix L2 norm, and 1-bit sign agreement measurements across all five geometric probes.
- `scripts/run_xray_eval.sh`: Zero-dependency shell evaluator (`./scripts/run_xray_eval.sh --verify` for offline dataset integrity verification; `./scripts/run_xray_eval.sh --pairs 3` for live keyless audit verification).

---

## References

1. Kusupati, A., et al. (2022). *Matryoshka Representation Learning*. Advances in Neural Information Processing Systems (NeurIPS).
2. Ethayarajh, K. (2019). *How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings*. EMNLP.
3. Aggarwal, P., et al. (2024). *GEO: Generative Engine Optimization*. KDD.
4. Muennighoff, N., et al. (2023). *MTEB: Massive Text Embedding Benchmark*. EACL.
5. Voxell Research (2026). *Public Multi-Corpus Retrieval Receipts & Sovereign Single-GPU Architecture*. [https://voxell.ai/retrieval/](https://voxell.ai/retrieval/)
