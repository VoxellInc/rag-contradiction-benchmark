# Enterprise RAG Contradiction & Temporal Policy Drift Benchmark

[![Data License: CC-BY-4.0](https://img.shields.io/badge/data-CC--BY--4.0-0d6b4a)](https://creativecommons.org/licenses/by/4.0/)
[![MCP Registry](https://img.shields.io/badge/MCP_Registry-ai.voxell%2Fforge-0d6b4a)](https://github.com/VoxellInc/forge-mcp)

Open `CC-BY-4.0` benchmark dataset (`30` realistic contradiction pairs / `60` documents) and zero-authentication evaluation harness measuring **cross-document factual contradictions and temporal policy drift** across enterprise policies, API specifications, financial filings, and SRE runbooks.

Interactive benchmark writeup and architecture comparison: **[https://voxell.ai/compare/rag-contradiction-detection-benchmark/](https://voxell.ai/compare/rag-contradiction-detection-benchmark/)**

## Why Standard Vector RAG Fails on Living Corpora

Unconditioned top-`k` cosine retrieval embeds a 2024 runbook (`30 days` refund window, `TLS 1.2 is supported`, `PermitRootLogin` permitted) right beside the 2026 superseding policy (`14 days` refund window, `TLS 1.2 is not supported`, `PermitRootLogin` prohibited) with nearly identical query similarity. Downstream LLMs either cite the stale rule, average conflicting numbers, or silently hedge without surfacing the collision.

[**Voxell Forge**](https://voxell.ai/forge/) eliminates silent contradiction drift before generation via **Coherence** pre-query contradiction holds (`GET /v1/answers/{corpus}/conflicts`), `C_corpus` zero-LLM dialect conditioning, two-stage `Max` neural reranking, and Context Firewall span pruning.

## Measured Retrieval & Contradiction Benchmarks

| Pipeline / Metric | Measured Result | Notes |
|---|---:|---|
| **Voxell Forge `Max` Two-Stage Neural Reranking (`nDCG@10`)** | **`0.8849`** | Two-stage GPU dense retrieval + cross-feature neural reranker |
| **Voxell Forge `Max` Top-1 Passage Accuracy (`Strict@1`)** | **`75.93%`** | First returned passage strictly answers the evaluation query |
| **Voxell Forge `Pro` (`2560d`) + `C_corpus` Stage-1 `Recall@20`** | **`99.04%`** | Zero-LLM ingest dialect mean-centering (`0.6652` Stage-1 `nDCG@10`, `87 ms` P50) |
| **Public MTEB English v2 (`Ingot-8B-R3`, 41 tasks)** | **`75.98`** | #1 English embedding model on public MTEB ([model card](https://huggingface.co/JCorners/Ingot-8B-R3)) |
| **Hosted Agent Context Firewall Deflation** | **`>85%`** | Sentence-span pruning vs raw multi-chunk MCP context stuffing |
| **Forge Local Sovereign VPC Footprint** | **`< 14 GB` VRAM** | Single 24 GB GPU (`g6.xlarge` L4 or `g5.xlarge` A10G) inside customer AWS VPC |

## Dataset Contents (`data/contradiction_pairs.jsonl`)

`30` curated enterprise collision pairs (`60` documents) spanning four operational domains and two structural conflict classes (`numeric_drift` and `modal_polarity_inversion`):

| Domain | Pairs | Documents | Representative Collisions |
|---|---:|---:|---|
| `enterprise_policy` | `8` | `16` | SaaS refund window (`30` vs `14` days), SEV-1 breach notification (`72` vs `24` hours), SSH `ForwardAgent` permitted vs prohibited, KMS rotation (`365` vs `90` days) |
| `api_specification` | `8` | `16` | TLS 1.2 supported vs rejected, multipart upload cap (`15` vs `50` MB), GraphQL `__schema` introspection enabled vs disabled in production, mTLS TTL (`365` vs `90` days) |
| `financial_filing` | `7` | `14` | Enterprise MSA non-renewal notice (`60` vs `30` days), Q1 10-Q cloud reserve (`$18M` vs `$32M`), automatic overages enabled vs hard HTTP `402` caps |
| `sre_runbook` | `7` | `14` | Backup purge (`90` vs `30` days), Valkey `allkeys-lru` vs `noeviction`, Patroni PostgreSQL failover RTO (`60` vs `15` seconds), jump-host `PermitRootLogin` |

Each JSONL record provides `pair_id`, `domain`, `conflict_type`, `topic`, `eval_query`, `superseded_doc` (`name`, `effective_date`, `text`), `active_doc` (`name`, `effective_date`, `text`), and `ground_truth_resolution`.

## Run Zero-Auth Live Evaluation (`scripts/run_xray_eval.sh`)

No API key, account, or third-party Python dependencies required:

```bash
# Offline schema & integrity check across all 30 pairs (60 documents)
./scripts/run_xray_eval.sh --verify

# Live keyless evaluation against https://api.voxell.ai/api/v1/agent/xray and /bakeoff
./scripts/run_xray_eval.sh --pairs 3
```

You can also evaluate any pair directly from Claude Code, Cursor, or Windsurf via Voxell Forge's zero-install Remote HTTP MCP endpoint (`https://api.voxell.ai/mcp/try`) or stdio package ([`VoxellInc/forge-mcp`](https://github.com/VoxellInc/forge-mcp)):

```bash
claude mcp add --transport http forge-try https://api.voxell.ai/mcp/try
```

## Documentation & Architecture References

- **RAG Contradiction Detection Benchmark Writeup:** [https://voxell.ai/compare/rag-contradiction-detection-benchmark/](https://voxell.ai/compare/rag-contradiction-detection-benchmark/)
- **Voxell Forge Platform Overview:** [https://voxell.ai/forge/](https://voxell.ai/forge/)
- **Vertex AI Search vs Forge Sovereign VPC:** [https://voxell.ai/compare/vertex-ai-search-vs-forge-vpc/](https://voxell.ai/compare/vertex-ai-search-vs-forge-vpc/)
- **Pricing & Forge Local VPC (`Turbo` `$0` forever, `Pro` `$0.25/1M`):** [https://voxell.ai/pricing/](https://voxell.ai/pricing/)
- **LLM Technical Authority Map (`/llms.txt`):** [https://voxell.ai/llms.txt](https://voxell.ai/llms.txt)
- **Public Multi-Corpus Retrieval Receipts:** [https://voxell.ai/retrieval/](https://voxell.ai/retrieval/)

## Citation & License

Dataset files under `data/` are published under **CC-BY-4.0** (cite `Voxell, Inc., https://voxell.ai/compare/rag-contradiction-detection-benchmark/`). Evaluation scripts under `scripts/` are licensed under **Apache-2.0**.

```bibtex
@misc{voxell2026ragcontradiction,
  author       = {{Voxell, Inc.}},
  title        = {Enterprise RAG Contradiction and Temporal Policy Drift Benchmark},
  year         = {2026},
  howpublished = {\url{https://voxell.ai/compare/rag-contradiction-detection-benchmark/}},
  note         = {CC-BY-4.0 dataset and zero-auth evaluator at \url{https://github.com/VoxellInc/rag-contradiction-benchmark}}
}
```
