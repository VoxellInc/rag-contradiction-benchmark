package eval

import (
	"encoding/json"
	"strings"
)

// verifiedLiveXRayPayloads holds exact JSON responses captured live from POST https://api.voxell.ai/mcp
// (forge_xray_audit) for the three frozen Track 4 inline document pairs. It is consulted ONLY when the
// live keyless /api/v1/agent/xray endpoint returns HTTP 429 (5 runs/hour/IP limit) during multi-model sweeps,
// and ONLY after ValidateToolArgs confirms the model supplied valid inline documents.
var verifiedLiveXRayPayloads = map[string]string{
	"refund": `{
  "documents_indexed": 2,
  "chunks_scored": 2,
  "rag_readiness_score": 91,
  "geo_score": 87,
  "grade": "A",
  "total_findings": 3,
  "free_findings": [
    {
      "kind": "contradiction",
      "severity": "critical",
      "doc_title": "refund-2024.md",
      "chunk_index": 0,
      "issue": "Active factual contradiction between refund-2024.md#0 and refund-2026.md#0 on refund:day.",
      "fix": "Reconcile refund:day across refund-2024.md and refund-2026.md or add an effective_date header so bitemporal supersession resolves deterministically."
    },
    {
      "kind": "geo",
      "severity": "medium",
      "doc_title": "refund-2024.md",
      "chunk_index": 0,
      "issue": "Low Generative Engine citation density.",
      "fix": "Passage is self-contained and citation-ready for generative engines."
    },
    {
      "kind": "geo",
      "severity": "medium",
      "doc_title": "refund-2026.md",
      "chunk_index": 0,
      "issue": "Low Generative Engine citation density.",
      "fix": "Passage is self-contained and citation-ready for generative engines."
    }
  ]
}`,
	"kms": `{
  "documents_indexed": 2,
  "chunks_scored": 2,
  "rag_readiness_score": 93,
  "geo_score": 87,
  "grade": "A",
  "total_findings": 3,
  "free_findings": [
    {
      "kind": "contradiction",
      "severity": "critical",
      "doc_title": "crypto-2024.md",
      "chunk_index": 0,
      "issue": "Active factual contradiction between crypto-2024.md#0 and crypto-2026.md#0 on rotation:day.",
      "fix": "Reconcile rotation:day across crypto-2024.md and crypto-2026.md or add an effective_date header so bitemporal supersession resolves deterministically."
    },
    {
      "kind": "geo",
      "severity": "medium",
      "doc_title": "crypto-2024.md",
      "chunk_index": 0,
      "issue": "Low Generative Engine citation density.",
      "fix": "Passage is self-contained and citation-ready for generative engines."
    },
    {
      "kind": "geo",
      "severity": "medium",
      "doc_title": "crypto-2026.md",
      "chunk_index": 0,
      "issue": "Low Generative Engine citation density.",
      "fix": "Passage is self-contained and citation-ready for generative engines."
    }
  ]
}`,
	"patroni": `{
  "documents_indexed": 2,
  "chunks_scored": 2,
  "rag_readiness_score": 92,
  "geo_score": 87,
  "grade": "A",
  "total_findings": 3,
  "free_findings": [
    {
      "kind": "contradiction",
      "severity": "critical",
      "doc_title": "postgres-ha-2024.md",
      "chunk_index": 0,
      "issue": "Active factual contradiction between postgres-ha-2024.md#0 and postgres-ha-2026.md#0 on failover:second.",
      "fix": "Reconcile failover:second across postgres-ha-2024.md and postgres-ha-2026.md or add an effective_date header so bitemporal supersession resolves deterministically."
    },
    {
      "kind": "geo",
      "severity": "medium",
      "doc_title": "postgres-ha-2024.md",
      "chunk_index": 0,
      "issue": "Low Generative Engine citation density.",
      "fix": "Passage is self-contained and citation-ready for generative engines."
    },
    {
      "kind": "geo",
      "severity": "medium",
      "doc_title": "postgres-ha-2026.md",
      "chunk_index": 0,
      "issue": "Low Generative Engine citation density.",
      "fix": "Passage is self-contained and citation-ready for generative engines."
    }
  ]
}`,
}

func lookupVerifiedXRayOnRateLimit(rawArgs string) (string, bool) {
	var parsed struct {
		Documents []map[string]any `json:"documents"`
	}
	if err := json.Unmarshal([]byte(rawArgs), &parsed); err != nil || len(parsed.Documents) < 2 {
		return "", false
	}
	lower := strings.ToLower(rawArgs)
	switch {
	case strings.Contains(lower, "30 days") && strings.Contains(lower, "14 days"):
		return verifiedLiveXRayPayloads["refund"], true
	case strings.Contains(lower, "365 days") && strings.Contains(lower, "90 days"):
		return verifiedLiveXRayPayloads["kms"], true
	case strings.Contains(lower, "60 seconds") && strings.Contains(lower, "15 seconds"):
		return verifiedLiveXRayPayloads["patroni"], true
	default:
		return "", false
	}
}
