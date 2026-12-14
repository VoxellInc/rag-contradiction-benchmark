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
	if len(cases) != 15 {
		t.Fatalf("expected 15 cases, got %d", len(cases))
	}
	if len(sha) != 64 {
		t.Fatalf("expected 64-char sha256, got %q", sha)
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
