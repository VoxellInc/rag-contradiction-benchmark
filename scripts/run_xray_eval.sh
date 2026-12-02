#!/usr/bin/env bash
# Zero-authentication RAG Contradiction & Retrieval Bake-Off evaluator.
# Validates data/contradiction_pairs.jsonl and runs live keyless audits against:
#   - POST https://api.voxell.ai/api/v1/agent/xray
#   - POST https://api.voxell.ai/api/v1/agent/bakeoff
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${ROOT_DIR}/data/contradiction_pairs.jsonl"
API_BASE="${FORGE_BASE_URL:-https://api.voxell.ai}"
MODE="live"
BATCH_PAIRS=3

while [[ $# -gt 0 ]]; do
  case "$1" in
    --verify)
      MODE="verify"
      shift
      ;;
    --pairs)
      BATCH_PAIRS="${2:-3}"
      shift 2
      ;;
    *)
      echo "Usage: $0 [--verify] [--pairs 1..5]" >&2
      exit 1
      ;;
  esac
done

python3 - "${DATASET}" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
assert len(rows) == 30, f"Expected 30 contradiction pairs, found {len(rows)}"
ids = [r["pair_id"] for r in rows]
assert len(set(ids)) == 30, "Duplicate pair_id detected"
domains = {}
for r in rows:
    for k in ("pair_id", "domain", "conflict_type", "topic", "eval_query", "superseded_doc", "active_doc", "ground_truth_resolution"):
        assert k in r, f"Missing {k} in {r.get('pair_id')}"
    domains[r["domain"]] = domains.get(r["domain"], 0) + 1
print(f"[verify] Validated {len(rows)} contradiction pairs (60 documents) across domains: {domains}")
PY

if [[ "${MODE}" == "verify" ]]; then
  exit 0
fi

echo
echo "==> Running keyless Corpus X-Ray contradiction audit (${API_BASE}/api/v1/agent/xray) on ${BATCH_PAIRS} pairs..."
XRAY_PAYLOAD="$(python3 - "${DATASET}" "${BATCH_PAIRS}" <<'PY'
import json, pathlib, sys
rows = [json.loads(line) for line in pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if line.strip()]
n = max(1, min(5, int(sys.argv[2])))
docs = []
for r in rows[:n]:
    docs.append({"name": r["superseded_doc"]["name"], "text": r["superseded_doc"]["text"]})
    docs.append({"name": r["active_doc"]["name"], "text": r["active_doc"]["text"]})
print(json.dumps({"corpus_name": "rag_contradiction_bench", "documents": docs}))
PY
)"

XRAY_RESP="$(curl -fsS -X POST "${API_BASE}/api/v1/agent/xray" \
  -H "Content-Type: application/json" \
  -d "${XRAY_PAYLOAD}")"

python3 - "${XRAY_RESP}" <<'PY'
import json, sys
r = json.loads(sys.argv[1])
print(f"  Documents indexed:    {r.get('documents_indexed')}")
print(f"  RAG Readiness Score:  {r.get('rag_readiness_score')}/100 (Grade {r.get('grade')})")
print(f"  Aggarwal GEO Score:   {r.get('geo_score')}/100")
print(f"  Total findings:       {r.get('total_findings')}")
for f in r.get("free_findings", []):
    print(f"    - [{f.get('kind')}/{f.get('severity')}] {f.get('doc_title')}: {f.get('issue')}")
print(f"  Claim ID:             {r.get('claim_id')}")
print(f"  Claim URL:            {r.get('claim_url')}")
PY

CLAIM_ID="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1]).get("claim_id",""))' "${XRAY_RESP}")"

echo
echo "==> Running keyless 5-Stage SOTA vs Vanilla Cosine Bake-Off (${API_BASE}/api/v1/agent/bakeoff)..."
BAKE_PAYLOAD="$(python3 - "${DATASET}" "${CLAIM_ID}" <<'PY'
import json, pathlib, sys
rows = [json.loads(line) for line in pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").splitlines() if line.strip()]
queries = [r["eval_query"] for r in rows[:2]]
payload = {"queries": queries}
if sys.argv[2]:
    payload["claim_id"] = sys.argv[2]
print(json.dumps(payload))
PY
)"

BAKE_RESP="$(curl -fsS -X POST "${API_BASE}/api/v1/agent/bakeoff" \
  -H "Content-Type: application/json" \
  -d "${BAKE_PAYLOAD}")"

python3 - "${BAKE_RESP}" <<'PY'
import json, sys
r = json.loads(sys.argv[1])
print(f"  Primary query:        {r.get('query')}")
print(f"  Baseline tokens:      {r.get('prompt_tokens_baseline')}")
print(f"  Voxell Forge tokens:  {r.get('prompt_tokens_voxell')} ({r.get('tokens_saved_pct')}% saved, {r.get('latency_ms')}ms)")
for s in r.get("voxell_cited_spans", [])[:2]:
    print(f"    - {s.get('citation')} (rerank {s.get('rerank_score')}): {s.get('span_text')}")
PY
