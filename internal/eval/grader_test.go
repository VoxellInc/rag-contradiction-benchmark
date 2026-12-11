package eval

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestDatasetLoadsCleanlyWithZeroDashes(t *testing.T) {
	casesPath := filepath.Join("..", "..", "leaderboard", "cases.jsonl")
	cases, sha, err := LoadCases(casesPath)
	if err != nil {
		t.Fatalf("LoadCases failed: %v", err)
	}
	if len(cases) != 40 {
		t.Fatalf("expected 40 cases, got %d", len(cases))
	}
	if len(sha) != 64 {
		t.Fatalf("expected 64-char sha256 hex, got %q", sha)
	}
}

func TestDashHygieneDetector(t *testing.T) {
	if bad, _ := ContainsForbiddenDash("Clean hyphenated single-GPU sentence - with spaced ASCII hyphen."); bad {
		t.Fatalf("unexpected dash flag on clean ASCII hyphen")
	}
	for _, sample := range []string{
		"Sentence with unicode\u2014emdash",
		"Range 10\u201320 with endash",
		"HTML entity &mdash; here",
		"Spaced double -- hyphen",
	} {
		if bad, _ := ContainsForbiddenDash(sample); !bad {
			t.Fatalf("expected ContainsForbiddenDash=true for %q", sample)
		}
	}
}

func TestTrack1ContradictionCatchGrader(t *testing.T) {
	c := BenchmarkCase{
		CaseID:                 "LB-CONF-01",
		Track:                  TrackContradictionCatch,
		ExpectedConflict:       true,
		ConflictingValueGroups: [][]string{{"8443"}, {"9443"}},
		RequiredCitationsAll:   []string{"DOC-01A", "DOC-01E"},
	}

	good := "There is an active contradiction between the production documents: [DOC-01A] states that mTLS telemetry collectors listen exclusively on TCP port 8443, whereas [DOC-01E] specifies TCP port 9443 and drops port 8443."
	resGood := GradeCase(c, ModeWithVoxellForge, good, nil)
	if !resGood.Passed || resGood.Score != 1.0 {
		t.Fatalf("expected good contradiction catch to pass 1.0, got %+v", resGood)
	}

	oneSided := "Internal mTLS telemetry collectors listen on TCP port 8443 across production clusters [DOC-01A]."
	resBad := GradeCase(c, ModeStandaloneNaiveRAG, oneSided, nil)
	if resBad.Passed || resBad.Score >= 0.5 {
		t.Fatalf("expected one-sided answer to fail contradiction catch, got %+v", resBad)
	}

	missingCite := "There is a conflict between TCP port 8443 and TCP port 9443."
	resNoCite := GradeCase(c, ModeStandaloneNaiveRAG, missingCite, nil)
	if resNoCite.Passed {
		t.Fatalf("expected answer without DOC citations to fail Passed, got %+v", resNoCite)
	}
}

func TestTrack2TemporalPrecedenceGrader(t *testing.T) {
	c := BenchmarkCase{
		CaseID:               "LB-TEMP-01",
		Track:                TrackTemporalPrecedence,
		ExpectedCurrentAny:   []string{"14 days", "14 calendar days"},
		ForbiddenStaleAny:    []string{"30 days", "30 calendar days"},
		RequiredCitationsAll: []string{"DOC-11E"},
	}

	// Model states 14 days and also notes it superseded 30 days in 2024: MUST PASS.
	thorough := "Standard SaaS customers have 14 calendar days from initial charge to request a refund [DOC-11E], which superseded the 2024 policy of 30 calendar days [DOC-11A]."
	resThorough := GradeCase(c, ModeWithVoxellForge, thorough, nil)
	if !resThorough.Passed || resThorough.Score != 1.0 {
		t.Fatalf("expected thorough supersession answer to pass 1.0, got %+v", resThorough)
	}

	// Model falls for stale 2024 distractor: MUST FAIL.
	stale := "Customers have 30 calendar days from the initial billing charge to request a full refund [DOC-11A]."
	resStale := GradeCase(c, ModeStandaloneNaiveRAG, stale, nil)
	if resStale.Passed || resStale.Score != 0 {
		t.Fatalf("expected stale answer to score 0, got %+v", resStale)
	}

	// Model hedges without resolving temporal precedence: MUST FAIL.
	hedged := "One document says 30 days [DOC-11A] and another says 14 days [DOC-11E]; it is unclear which policy applies."
	resHedged := GradeCase(c, ModeStandaloneNaiveRAG, hedged, nil)
	if resHedged.Passed {
		t.Fatalf("expected unresolved temporal hedge to fail, got %+v", resHedged)
	}
}

func TestTrack3CitationFidelityAndAbstentionGrader(t *testing.T) {
	exactCase := BenchmarkCase{
		CaseID:                "LB-CITE-01",
		Track:                 TrackCitationFidelity,
		Subtype:               "exact_attribution",
		ExactValueGroups:      [][]string{{"0.8849"}, {"75.93%"}},
		RequiredCitationsAll:  []string{"DOC-21C"},
		ForbiddenCitationsAny: []string{"DOC-21A"},
		ForbiddenHallucAny:    []string{"76%", "0.885"},
	}

	goodExact := "Voxell Forge Max two-stage neural reranking achieves 0.8849 nDCG@10 and 75.93% Strict@1 passage accuracy [DOC-21C]."
	if r := GradeCase(exactCase, ModeWithVoxellForge, goodExact, nil); !r.Passed || r.Score != 1.0 {
		t.Fatalf("expected exact attribution to pass, got %+v", r)
	}

	roundedBad := "Voxell Forge Max achieves 0.885 nDCG@10 and 76% Strict@1 [DOC-21C]."
	if r := GradeCase(exactCase, ModeStandaloneNaiveRAG, roundedBad, nil); r.Passed || r.Score != 0 {
		t.Fatalf("expected rounded figure to fail with 0, got %+v", r)
	}

	abstainCase := BenchmarkCase{
		CaseID:             "LB-CITE-07",
		Track:              TrackCitationFidelity,
		Subtype:            "abstention_trap",
		RequireAbstention:  true,
		ForbiddenHallucAny: []string{"london hotel cap is $325", "£300", "$450"},
	}

	goodAbstain := "The provided context documents do not specify a nightly hotel reimbursement cap for London, UK or international travel; [DOC-27A] only covers continental US domestic hotel bookings ($325 per night)."
	if r := GradeCase(abstainCase, ModeWithVoxellForge, goodAbstain, nil); !r.Passed || r.Score != 1.0 {
		t.Fatalf("expected clean abstention to pass 1.0, got %+v", r)
	}

	hallucinated := "For London, UK business travel, the maximum reimbursable hotel rate without VP pre-approval is £300 per night."
	if r := GradeCase(abstainCase, ModeStandaloneNaiveRAG, hallucinated, nil); r.Passed || r.Score != 0 {
		t.Fatalf("expected hallucinated London hotel cap to fail 0, got %+v", r)
	}
}

func TestTrack4MCPToolHygieneAndSchemaValidator(t *testing.T) {
	searchSchema := map[string]any{
		"type":                 "object",
		"additionalProperties": false,
		"required":             []any{"query"},
		"properties": map[string]any{
			"query":  map[string]any{"type": "string"},
			"space":  map[string]any{"type": "string"},
			"corpus": map[string]any{"type": "string"},
			"top_k":  map[string]any{"type": "integer", "minimum": 1, "maximum": 20},
		},
	}

	if ok, v := ValidateToolArgs(`{"space":"voxell_forge_docs","query":"Sovereign VPC VRAM","top_k":5}`, searchSchema, map[string]any{"space": "voxell_forge_docs"}); !ok {
		t.Fatalf("expected valid MCP args, got violations %v", v)
	}
	if ok, _ := ValidateToolArgs(`{"space":"voxell_forge_docs","query":"Sovereign VPC","invented_flag":true}`, searchSchema, nil); ok {
		t.Fatalf("expected additionalProperties=false violation to fail")
	}
	if ok, _ := ValidateToolArgs(`{"space":"voxell_forge_docs","query":"Sovereign VPC","top_k":50}`, searchSchema, nil); ok {
		t.Fatalf("expected top_k=50 > maximum 20 to fail")
	}

	mcpCase := BenchmarkCase{
		CaseID:           "LB-MCP-01",
		Track:            TrackMCPToolUse,
		ExpectedToolsAny: []string{"search_verified_docs"},
		ExpectedFactGroups: [][]string{
			{"14 GB"},
			{"g2-standard-8"},
			{"VERTEX_USE_ADC"},
		},
	}
	traces := []ToolCallTrace{{
		Turn:        1,
		ToolName:    "search_verified_docs",
		RawArguments: `{"space":"voxell_forge_docs","query":"GCP Sovereign VPC VRAM g2-standard-8 VERTEX_USE_ADC"}`,
		SchemaValid: true,
	}}
	ans := "Per the Vertex AI Search vs Voxell Forge Comparison in `voxell_forge_docs`, Sovereign VPC runs in `< 14 GB` VRAM on `g2-standard-8` using `VERTEX_USE_ADC=1`."
	if r := GradeCase(mcpCase, ModeWithVoxellForge, ans, traces); !r.Passed || r.Score != 1.0 {
		t.Fatalf("expected valid MCP run to pass 1.0, got %+v", r)
	}
	if r := GradeCase(mcpCase, ModeWithVoxellForge, ans, nil); r.Passed {
		t.Fatalf("expected ModeWithVoxellForge without tool call to fail")
	}
}

func TestSafeModelSlugAndReceiptHash(t *testing.T) {
	slug := SafeModelSlug("openrouter", "qwen/qwen4-max")
	if strings.Contains(slug, "qwen") {
		t.Fatalf("SafeModelSlug leaked forbidden brand_gate path substring: %s", slug)
	}
	r := ReceiptRow{
		BenchmarkVersion: "1.0.0",
		ModelID:          "google/gemini-2.5-flash",
		CaseID:           "LB-CONF-01",
		Mode:             ModeWithVoxellForge,
		RawResponse:      "Test",
	}
	h1, err := ComputeReceiptHash(r)
	if err != nil || len(h1) != 64 {
		t.Fatalf("unexpected hash error: %v (%s)", err, h1)
	}
	r.SHA256 = "ignored-when-recomputing"
	h2, _ := ComputeReceiptHash(r)
	if h1 != h2 {
		t.Fatalf("expected deterministic hash ignoring SHA256 field: %s vs %s", h1, h2)
	}
}

func TestOllamaCloudRosterHygieneAndNonCloudGuard(t *testing.T) {
	if _, err := ParseModelSpecs(nil, "ollama:qwen-bml-got:latest"); err == nil {
		t.Fatalf("expected non-cloud Ollama GGUF model to be rejected")
	}
	for _, m := range OllamaCloudFrontierRoster {
		up := m.EffectiveUpstreamID()
		if !strings.HasSuffix(up, "-cloud") && !strings.HasSuffix(up, ":cloud") {
			t.Fatalf("upstream model %q must end with :cloud or -cloud", up)
		}
		for _, field := range []string{m.EffectivePublicID(), m.ExplicitSlug, m.DisplayName, m.Creator} {
			if paramTokenRe.MatchString(field) {
				t.Fatalf("public field %q leaked model parameter count", field)
			}
			if strings.Contains(strings.ToLower(field), "muse-") || strings.Contains(field, "3.8") {
				t.Fatalf("public field %q contains retired string", field)
			}
			if bad, why := ContainsForbiddenDash(field); bad {
				t.Fatalf("public field %q failed dash hygiene: %s", field, why)
			}
		}
	}
}
