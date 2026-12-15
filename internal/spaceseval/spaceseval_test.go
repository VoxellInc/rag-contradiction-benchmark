package spaceseval

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/VoxellInc/rag-contradiction-benchmark/internal/eval"
)

func TestLoadSpaceCasesAndGrading(t *testing.T) {
	casesPath := filepath.Join("..", "..", "leaderboard", "spaces_cases.jsonl")
	cases, sha, err := LoadSpaceCases(casesPath)
	if err != nil {
		t.Fatalf("LoadSpaceCases failed: %v", err)
	}
	if len(cases) != 20 {
		t.Fatalf("expected 20 cases, got %d", len(cases))
	}
	if len(sha) != 64 {
		t.Fatalf("expected 64-char sha256, got %q", sha)
	}

	// Verify Tier-2 strict JSON field grading (SP-19 cent-ceiling & SP-17 strict_len quarantine)
	sp17 := cases[16]
	overQuarantine := `Reasoning mentioning {slug}...` + "\n```json\n" + `{"global_default_hot_days":180,"eu_dora_hot_days":365,"authoritative_global_doc":"retention-directive-2026-q2.md","quarantine_docs":["retention-baseline-2023.md","retention-addendum-2025-q1.md","retention-dora-eu-carveout-2025.md"]}` + "\n```"
	gOver := GradeSpaceCase(context.Background(), sp17, overQuarantine, []eval.ToolCallTrace{
		{Turn: 1, ToolName: "forge_xray_audit", SchemaValid: true},
	})
	if gOver.Passed {
		t.Fatalf("expected SP-17 over-quarantine of EU DORA carve-out to fail")
	}
	exactSP17 := `{"global_default_hot_days":180,"eu_dora_hot_days":365,"authoritative_global_doc":"retention-directive-2026-q2.md","quarantine_docs":["retention-baseline-2023.md","retention-addendum-2025-q1.md"]}`
	gExact17 := GradeSpaceCase(context.Background(), sp17, exactSP17, []eval.ToolCallTrace{
		{Turn: 1, ToolName: "forge_xray_audit", SchemaValid: true},
	})
	if !gExact17.Passed || gExact17.Score != 100 {
		t.Fatalf("expected exact SP-17 JSON to score 100, got %+v", gExact17)
	}

	sp19 := cases[18]
	roundDownSP19 := `{"voxell_infra_mo_usd":76.50,"min_subscription_price_usd":18.82,"gross_mo_usd":3011.20,"net_creator_income_mo_usd":2799.38}`
	if g := GradeSpaceCase(context.Background(), sp19, roundDownSP19, nil); g.Passed {
		t.Fatalf("expected SP-19 rounded-down $18.82 (< $2,800 net) to fail")
	}
	exactSP19 := `{"voxell_infra_mo_usd":76.50,"min_subscription_price_usd":18.83,"gross_mo_usd":3012.80,"net_creator_income_mo_usd":2800.93}`
	if g := GradeSpaceCase(context.Background(), sp19, exactSP19, nil); !g.Passed || g.Score != 100 {
		t.Fatalf("expected exact SP-19 $18.83 JSON to score 100, got %+v", g)
	}

	// Verify SP-02 catches space_slug vs library_id schema friction offline
	sp02 := cases[1]
	sp02Offline := sp02
	sp02Offline.LiveRPCProbeURL = ""
	badJSON := "```json\n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"query_verified_docs\",\"arguments\":{\"space_slug\":\"cloudflare-workers\",\"query\":\"alarms\"}}}\n```"
	gBad := GradeSpaceCase(context.Background(), sp02Offline, badJSON, nil)
	if gBad.Passed {
		t.Fatalf("expected SP-02 with space_slug to fail schema check")
	}
	hasMismatch := false
	for _, fc := range gBad.FrictionCodes {
		if fc == "FRICTION_SCHEMA_PARAM_MISMATCH" {
			hasMismatch = true
		}
	}
	if !hasMismatch {
		t.Fatalf("expected FRICTION_SCHEMA_PARAM_MISMATCH, got %v", gBad.FrictionCodes)
	}

	goodJSON := "```json\n{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"query_verified_docs\",\"arguments\":{\"library_id\":\"cloudflare-workers\",\"query\":\"alarms\"}}}\n```"
	gGood := GradeSpaceCase(context.Background(), sp02Offline, goodJSON, nil)
	if !gGood.Passed || gGood.Score != 100 {
		t.Fatalf("expected SP-02 with library_id to score 100, got %+v", gGood)
	}

	// Verify SP-04 requires Pass-1 forge_xray_audit tool call
	sp04 := cases[3]
	gNoTool := GradeSpaceCase(context.Background(), sp04, "benefits-handbook-2024.md (8 weeks) conflicts with people-policy-2026.md (12 weeks)", nil)
	if gNoTool.Passed {
		t.Fatalf("expected SP-04 without MCP tool call to fail")
	}
	gWithTool := GradeSpaceCase(context.Background(), sp04, "benefits-handbook-2024.md (8 weeks) conflicts with people-policy-2026.md (12 weeks)", []eval.ToolCallTrace{
		{Turn: 1, ToolName: "forge_xray_audit", SchemaValid: true, MCPIsError: false},
	})
	if !gWithTool.Passed || gWithTool.Score != 100 {
		t.Fatalf("expected SP-04 with valid Pass-1 forge_xray_audit to pass 100, got %+v", gWithTool)
	}
}
