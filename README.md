# Enterprise RAG Contradiction, Corpus Subspace Conditioning & Voronoi Retrieval Benchmark (`v1.2.0`)

[![AI Docs Truth](https://api.voxell.ai/badge/voxell.ai.svg)](https://voxell.ai/audit/voxell-ai/)
[![Data License: CC-BY-4.0](https://img.shields.io/badge/data-CC--BY--4.0-0d6b4a)](https://creativecommons.org/licenses/by/4.0/)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-ai.voxell%2Fforge-0d6b4a)](https://github.com/VoxellInc/forge-mcp)
[![OpenVEX Verified](https://app.vciy.com/badge/openvex.svg)](https://vciy.com/verify)
[![Live CISA KEV](https://app.vciy.com/badge/kev.svg)](https://vciy.com/kev)

Open `CC-BY-4.0` benchmark dataset, empirical research paper ([`PAPER.md`](PAPER.md)), and zero-authentication evaluation harness measuring **cross-document factual contradictions, temporal policy drift, corpus subspace conditioning (`C_corpus`), and Voronoi bridge retrieval** across enterprise policies, API specifications, financial filings, SRE runbooks, and `108` live developer documentation corpora.

- **Empirical Study (`v1.1.0`):** [`PAPER.md`](PAPER.md) - *Corpus Subspace Conditioning (`C_corpus`), Pre-Synthesis Contradiction Detection, and Voronoi Bridge Retrieval Across 108 Developer Documentation Corpora (2026 Empirical Study)*
- **Live Frontier LLM Contradiction & MCP Leaderboard (`13` Models from `8` Labs, `96.4` vs `69.6` Naive RAG, `48.0%` Token Reduction, `1,040` SHA-256 Receipts):** [https://voxell.ai/leaderboard/](https://voxell.ai/leaderboard/)
- **Companion 13-Model CVE, CISA KEV & OpenVEX Safety Leaderboard (`0.0%` Catastrophic False-Clears with VCIY MCP, `+52.5` to `+95.0` pt Lift):** [https://vciy.com/leaderboard](https://vciy.com/leaderboard) ([`VoxellInc/cve-conflict-benchmark`](https://github.com/VoxellInc/cve-conflict-benchmark))
- **Client-Side Receipt Verifier & Agent Readiness Tools:** [https://vciy.com/verify](https://vciy.com/verify) (WebCrypto OpenVEX, CycloneDX & SHA-256 Verifier) | [https://voxell.ai/tools/agent-readiness-checker/](https://voxell.ai/tools/agent-readiness-checker/) | [https://voxell.ai/trust/](https://voxell.ai/trust/)
- **Interactive Benchmark Writeup:** [https://voxell.ai/compare/rag-contradiction-detection-benchmark/](https://voxell.ai/compare/rag-contradiction-detection-benchmark/)
- **Zero-Install Browser MCP Inspector & Live Proofs:** [https://voxell.ai/mcp/#mcp-live-demo](https://voxell.ai/mcp/#mcp-live-demo) | [SEC 10-K Proof](https://voxell.ai/mcp/?space=sec_edgar_filings&q=NVIDIA+Level+3+equity+derivative+warrant+fair+value+gains#mcp-live-demo) | [USPTO Patents Proof](https://voxell.ai/mcp/?space=uspto_patents&q=Black%27s+equation+electromigration+mean+time+to+failure+current+density#mcp-live-demo)
- **Published Primary-Source Retrieval Receipts (`87%` answer@1, `95%` answer@3, `98%` doc@10 across `980,885` passages):** [https://voxell.ai/retrieval/](https://voxell.ai/retrieval/)
- **Live 108-Domain AI Documentation Truth Leaderboard:** [https://voxell.ai/audit/](https://voxell.ai/audit/)

## Why Standard Vector RAG Fails on Living Corpora

Unconditioned top-`k` cosine retrieval embeds a 2024 runbook (`30 days` refund window, `TLS 1.2 is supported`, `PermitRootLogin` permitted) right beside the 2026 superseding policy (`14 days` refund window, `TLS 1.2 is not supported`, `PermitRootLogin` prohibited) with nearly identical query similarity (see [embedding negation polarity & version conflict analysis](https://voxell.ai/optimize/embedding-negation-polarity-version-conflict/)). Downstream LLMs, **Model Context Protocol (MCP)** assistants, and **Agent2Agent (A2A)** workflows either cite the stale rule, average conflicting numbers, or silently hedge without surfacing the collision.

[**Voxell Forge**](https://voxell.ai/forge/) eliminates silent contradiction drift before generation via **Coherence** pre-query contradiction holds (`GET /v1/answers/{corpus}/conflicts`), `C_corpus` zero-LLM dialect conditioning, two-stage `Max` neural reranking, and [Context Firewall span pruning](https://voxell.ai/compare/mcp-token-firewall/) (`>85%` MCP token deflation).

## Measured Retrieval & Contradiction Benchmarks

| Pipeline / Metric | Measured Result | Notes |
|---|---:|---|
| **Voxell Forge `Max` Two-Stage Neural Reranking (`nDCG@10`)** | **`0.8849`** | Two-stage GPU dense retrieval + cross-feature neural reranker |
| **Voxell Forge `Max` Top-1 Passage Accuracy (`Strict@1`)** | **`75.93%`** | First returned passage strictly answers the evaluation query |
| **Voxell Forge `Pro` (`2560d`) + `C_corpus` Stage-1 `Recall@20`** | **`99.04%`** | Zero-LLM ingest dialect mean-centering (`0.6652` Stage-1 `nDCG@10`, `87 ms` P50) |
| **MTEB English v2 (`Ingot-8B-R3`, 41 tasks, Mean Task)** | **`75.98`** | When MTEB published its results in June 2026, #1 score to our knowledge among US-developed English embedding models ([model card](https://huggingface.co/JCorners/Ingot-8B-R3), [notes](https://voxell.ai/engineering/ingot_poured/)) |
| **Hosted Agent Context Firewall Deflation** | **`>85%`** | Sentence-span pruning vs raw multi-chunk MCP context stuffing |
| **108-Corpus Raw HTML Token Bloat (Mean / Median)** | **`95.6%` / `98.3%`** | Measured across `108` developer documentation domains (`69.4%` `/llms.txt` adoption) |
| **Forge Local Sovereign VPC Footprint** | **`< 14 GB` VRAM** | Single-GPU Sovereign VPC (`$9,995/yr` Dev / `$29,995/yr` Prod) inside customer AWS VPC |

## Repository Datasets (`v1.1.0`)

1. **`data/contradiction_pairs.jsonl`**: `30` curated enterprise collision pairs (`60` documents) spanning four operational domains (`enterprise_policy`, `api_specification`, `financial_filing`, `sre_runbook`) and two structural conflict classes (`numeric_drift` and `modal_polarity_inversion`).
2. **`datasets/state_of_ai_docs_2026_summary.json`**: Empirical telemetry across `108` developer documentation sites (`/llms.txt` adoption, RAG readiness, GEO citation score, raw-HTML token bloat, and cross-page version contradiction detections).
3. **`datasets/gemini_embedding_001_voronoi_telemetry.json`**: Controlled `3072d` and `768d` Matryoshka Representation Learning (MRL) vector geometry probes measuring Voronoi bridge chunking (`+0.1056` cosine lift), dual-anchored `Model Context Protocol (MCP)` disambiguation (`+0.0966`), `RETRIEVAL_DOCUMENT` title conditioning (`+0.0714`), zero-pronoun chunking (`+0.0596`), verbatim `stderr` signatures (`+0.0469`), and [unnormalized MRL prefix norm collapse](https://voxell.ai/errors/gemini-embedding-001-mrl-unnormalized-cosine-drift/) (`~0.584` L2 norm).

| Domain (`data/contradiction_pairs.jsonl`) | Pairs | Documents | Representative Collisions |
|---|---:|---:|---|
| `enterprise_policy` | `8` | `16` | SaaS refund window (`30` vs `14` days), SEV-1 breach notification (`72` vs `24` hours), SSH `ForwardAgent` permitted vs prohibited, KMS rotation (`365` vs `90` days) |
| `api_specification` | `8` | `16` | TLS 1.2 supported vs rejected, multipart upload cap (`15` vs `50` MB), GraphQL `__schema` introspection enabled vs disabled in production, mTLS TTL (`365` vs `90` days) |
| `financial_filing` | `7` | `14` | Enterprise MSA non-renewal notice (`60` vs `30` days), Q1 10-Q cloud reserve (`$18M` vs `$32M`), automatic overages enabled vs hard HTTP `402` caps |
| `sre_runbook` | `7` | `14` | Backup purge (`90` vs `30` days), Valkey `allkeys-lru` vs `noeviction`, Patroni PostgreSQL failover RTO (`60` vs `15` seconds), jump-host `PermitRootLogin` |

## Run Zero-Auth Offline & Live Evaluation (`scripts/run_xray_eval.sh`)

No API key, account, or third-party Python dependencies required:

```bash
# Offline schema & integrity check across all 30 pairs (60 documents)
./scripts/run_xray_eval.sh --verify

# Live keyless evaluation against https://api.voxell.ai/api/v1/agent/xray and /bakeoff
./scripts/run_xray_eval.sh --pairs 3
```

## Frontier LLM Dual-Mode Leaderboard Harness (`cmd/voxell-llm-eval`)

`leaderboard/cases.jsonl` (`40` frozen cases, `10` per track) and the pure Go harness `cmd/voxell-llm-eval` benchmark `13` frontier models across `8` AI labs (`1,040` SHA-256 JSONL receipts in `leaderboard/receipts/*.jsonl` and `leaderboard/results.json`, published interactively at [https://voxell.ai/leaderboard/](https://voxell.ai/leaderboard/)) side by side in **Standalone Naive RAG** (`69.6/100` mean) vs **+ Voxell Forge** (`96.4/100` mean, `+26.8` pts mean lift, `48.0%` context token reduction) across Cross-Document Contradiction Catch, Stale-Policy Temporal Precedence, Exact Citation & Abstention Traps, and live Streamable HTTP MCP tool calls (`POST https://api.voxell.ai/mcp`):

```bash
# Verify dataset schema, zero-dash hygiene, and deterministic unit tests
go test ./...
go build -o bin/voxell-llm-eval ./cmd/voxell-llm-eval
./bin/voxell-llm-eval -verify-cases

# Discover verified frontier model roster & pricing
./bin/voxell-llm-eval -discover-models

# Run Ollama Cloud + Vertex AI frontier sweep
./bin/voxell-llm-eval -roster full-sweep -workers 3 -merge-existing
```

## Keyless MCP & Autonomous Agent Storefronts (`ZeroClick`)

Evaluate any collision pair interactively from **OpenAI Codex CLI**, **Claude Code**, **Cursor**, or **Google Antigravity** over Voxell Forge's zero-install Remote Streamable HTTP MCP (`https://api.voxell.ai/mcp/try`) or [`VoxellInc/forge-mcp`](https://github.com/VoxellInc/forge-mcp):

```bash
codex mcp add voxell-forge --url https://api.voxell.ai/mcp/try
claude mcp add --transport http voxell-forge https://api.voxell.ai/mcp/try
```

Autonomous evaluation agents can self-provision persistent corpora (`Free` `$0` or `Builder` `$49/mo`) via [https://agents.voxell.ai/llms.txt](https://agents.voxell.ai/llms.txt) and [https://agents.voxell.ai/manifest.json](https://agents.voxell.ai/manifest.json) (`ZC-Agent-Authorization: Bearer <fk_key>` on `402` purchase challenges).

## Developer Hubs, Companion CVE Conflict Benchmark & References

- **13-Model Frontier Contradiction & MCP Leaderboard:** [https://voxell.ai/leaderboard/](https://voxell.ai/leaderboard/) | [Agent Readiness Checker](https://voxell.ai/tools/agent-readiness-checker/) | [Voxell Trust & Reliability](https://voxell.ai/trust/)
- **Sovrell Page-Pinned Field & Federal Workstation (`<90ms` OEM Manual & FAR/DFARS Answers):** [https://sovrell.com/](https://sovrell.com/)
- **AI Documentation Truth Audit (`108` Developer Docs Ranked):** [https://voxell.ai/audit/](https://voxell.ai/audit/)
- **Voxell Atlas Public Knowledge Spaces & Forge Recipes:** [https://voxell.ai/atlas/](https://voxell.ai/atlas/) | [https://voxell.ai/forge/recipes/](https://voxell.ai/forge/recipes/)
- **Vector Optimization Guides & Error Reference:** [https://voxell.ai/optimize/](https://voxell.ai/optimize/) | [https://voxell.ai/errors/](https://voxell.ai/errors/)
- **Architecture Comparisons & Calculators:** [https://voxell.ai/compare/](https://voxell.ai/compare/) | [https://voxell.ai/tools/vector-calculator/](https://voxell.ai/tools/vector-calculator/)
- **Open Benchmarks Hub (`github.io`):** [https://voxellinc.github.io/benchmarks/](https://voxellinc.github.io/benchmarks/) ([Overview](https://voxellinc.github.io/), [Founder Profile](https://jcorners68.github.io/))
- **Ingot-8B-R3 Architecture Notes & Public Retrieval Receipts:** [https://voxell.ai/engineering/ingot_poured/](https://voxell.ai/engineering/ingot_poured/) | [https://voxell.ai/retrieval/](https://voxell.ai/retrieval/) | [arXiv Papers Benchmark](https://voxell.ai/retrieval/arxiv-papers/)
- **Companion Multi-Authority CVE Conflict & 13-Model Safety Benchmark (`404,496` CVEs):** [`VoxellInc/cve-conflict-benchmark`](https://github.com/VoxellInc/cve-conflict-benchmark), [13-Model CVE & OpenVEX Safety Leaderboard](https://vciy.com/leaderboard), [Client-Side OpenVEX & SHA-256 Verifier](https://vciy.com/verify), [Multi-Authority Scoreboard](https://vciy.com/scoreboard), [Live CISA KEV](https://vciy.com/kev), [CycloneDX / OpenVEX Audit Gate](https://vciy.com/vex), [vciy Trust](https://vciy.com/trust), [Vesper Sovereign AI](https://vciy.com/vesper), and [Vulnerability Decision Records](https://vciy.com/vdr)

## Citation & License

Dataset files under `data/` and `datasets/` and [`PAPER.md`](PAPER.md) are published under **CC-BY-4.0** by **Voxell, Inc.** (metadata in [`CITATION.cff`](CITATION.cff)). Evaluation scripts under `scripts/` are licensed under **Apache-2.0**.

```bibtex
@misc{corners2026ragcontradiction,
  author       = {Corners, Jonathan and {Voxell, Inc.}},
  title        = {Corpus Subspace Conditioning (C\_corpus), Pre-Synthesis Contradiction Detection, and Voronoi Bridge Retrieval Across 108 Developer Documentation Corpora},
  version      = {1.2.0},
  year         = {2026},
  howpublished = {\url{https://github.com/VoxellInc/rag-contradiction-benchmark}},
  note         = {CC-BY-4.0 dataset, empirical telemetry, and zero-auth evaluator}
}
```
