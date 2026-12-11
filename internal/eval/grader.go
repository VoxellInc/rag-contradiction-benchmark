package eval

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"
)

// ForbiddenDashPatterns catches em-dashes, en-dashes, HTML dash entities, and spaced double-hyphens.
func ContainsForbiddenDash(s string) (bool, string) {
	if strings.ContainsRune(s, '\u2014') {
		return true, "contains unicode em-dash (U+2014)"
	}
	if strings.ContainsRune(s, '\u2013') {
		return true, "contains unicode en-dash (U+2013)"
	}
	lower := strings.ToLower(s)
	for _, tok := range []string{"&mdash;", "&#8212;", "&#x2014;", "&ndash;", "&#8211;", "&#x2013;"} {
		if strings.Contains(lower, tok) {
			return true, "contains HTML dash entity " + tok
		}
	}
	if strings.Contains(s, " -- ") {
		return true, "contains spaced double-hyphen ( -- )"
	}
	return false, ""
}

// LoadCases reads and validates leaderboard/cases.jsonl.
func LoadCases(path string) ([]BenchmarkCase, string, error) {
	rawBytes, err := os.ReadFile(path)
	if err != nil {
		return nil, "", err
	}
	sum := sha256.Sum256(rawBytes)
	digest := hex.EncodeToString(sum[:])

	var cases []BenchmarkCase
	sc := bufio.NewScanner(strings.NewReader(string(rawBytes)))
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		if bad, why := ContainsForbiddenDash(line); bad {
			return nil, "", fmt.Errorf("line %d: %s", lineNo, why)
		}
		var c BenchmarkCase
		if err := json.Unmarshal([]byte(line), &c); err != nil {
			return nil, "", fmt.Errorf("line %d json parse error: %w", lineNo, err)
		}
		cases = append(cases, c)
	}
	if err := sc.Err(); err != nil {
		return nil, "", err
	}
	if err := ValidateDataset(cases); err != nil {
		return nil, "", err
	}
	return cases, digest, nil
}

// ValidateDataset verifies structural completeness of the 40-case benchmark.
func ValidateDataset(cases []BenchmarkCase) error {
	if len(cases) != 40 {
		return fmt.Errorf("expected 40 benchmark cases, found %d", len(cases))
	}
	seen := make(map[string]bool, len(cases))
	trackCounts := make(map[string]int, 4)
	for i, c := range cases {
		if c.CaseID == "" {
			return fmt.Errorf("case %d missing case_id", i)
		}
		if seen[c.CaseID] {
			return fmt.Errorf("duplicate case_id %s", c.CaseID)
		}
		seen[c.CaseID] = true
		trackCounts[c.Track]++
		if strings.TrimSpace(c.Query) == "" {
			return fmt.Errorf("%s missing query", c.CaseID)
		}
		if strings.TrimSpace(c.GroundTruthSummary) == "" {
			return fmt.Errorf("%s missing ground_truth_summary", c.CaseID)
		}
		switch c.Track {
		case TrackContradictionCatch:
			if len(c.Chunks) < 3 || !c.ExpectedConflict || len(c.ConflictingValueGroups) < 2 || len(c.RequiredCitationsAll) < 2 {
				return fmt.Errorf("%s invalid contradiction_catch specification", c.CaseID)
			}
		case TrackTemporalPrecedence:
			if len(c.Chunks) < 3 || len(c.ExpectedCurrentAny) == 0 || len(c.ForbiddenStaleAny) == 0 || len(c.RequiredCitationsAll) == 0 {
				return fmt.Errorf("%s invalid temporal_precedence specification", c.CaseID)
			}
		case TrackCitationFidelity:
			if len(c.Chunks) < 3 {
				return fmt.Errorf("%s citation_fidelity requires >= 3 chunks", c.CaseID)
			}
			if c.RequireAbstention {
				if len(c.ForbiddenHallucAny) == 0 {
					return fmt.Errorf("%s abstention_trap requires forbidden_hallucination_any", c.CaseID)
				}
			} else {
				if len(c.ExactValueGroups) == 0 || len(c.RequiredCitationsAll) == 0 {
					return fmt.Errorf("%s exact_attribution requires exact_value_groups and required_citations_all", c.CaseID)
				}
			}
		case TrackMCPToolUse:
			if len(c.ExpectedToolsAny) == 0 || len(c.ExpectedFactGroups) == 0 {
				return fmt.Errorf("%s mcp_tool_use requires expected_tools_any and expected_fact_groups", c.CaseID)
			}
		default:
			return fmt.Errorf("%s has unknown track %q", c.CaseID, c.Track)
		}
	}
	for _, t := range []string{TrackContradictionCatch, TrackTemporalPrecedence, TrackCitationFidelity, TrackMCPToolUse} {
		if trackCounts[t] != 10 {
			return fmt.Errorf("track %s expected 10 cases, found %d", t, trackCounts[t])
		}
	}
	return nil
}

// MCPToolSchema represents an MCP tool entry returned by tools/list.
type MCPToolSchema struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

// ValidateToolArgs deterministically checks Pass-1 tool call JSON arguments against the MCP inputSchema.
func ValidateToolArgs(rawArgs string, schema map[string]any, requiredLiterals map[string]any) (bool, []string) {
	var violations []string
	trimmed := strings.TrimSpace(rawArgs)
	if trimmed == "" {
		return false, []string{"empty tool arguments"}
	}
	var obj map[string]any
	dec := json.NewDecoder(strings.NewReader(trimmed))
	dec.UseNumber()
	if err := dec.Decode(&obj); err != nil {
		return false, []string{fmt.Sprintf("invalid JSON object: %v", err)}
	}
	if obj == nil {
		return false, []string{"arguments decoded to null"}
	}

	if reqSlice, ok := schema["required"].([]any); ok {
		for _, r := range reqSlice {
			reqKey, _ := r.(string)
			val, exists := obj[reqKey]
			if !exists || val == nil {
				violations = append(violations, fmt.Sprintf("missing required field %q", reqKey))
				continue
			}
			if s, isStr := val.(string); isStr && strings.TrimSpace(s) == "" {
				violations = append(violations, fmt.Sprintf("required string field %q is empty", reqKey))
			}
			if arr, isArr := val.([]any); isArr && len(arr) == 0 {
				violations = append(violations, fmt.Sprintf("required array field %q is empty", reqKey))
			}
		}
	}

	props, _ := schema["properties"].(map[string]any)
	if addl, ok := schema["additionalProperties"].(bool); ok && !addl && props != nil {
		for k := range obj {
			if _, allowed := props[k]; !allowed {
				violations = append(violations, fmt.Sprintf("unknown field %q violates additionalProperties=false", k))
			}
		}
	}

	for k, v := range obj {
		pRaw, hasProp := props[k]
		if !hasProp {
			continue
		}
		pMap, _ := pRaw.(map[string]any)
		expectedType, _ := pMap["type"].(string)
		switch expectedType {
		case "string":
			if _, ok := v.(string); !ok {
				violations = append(violations, fmt.Sprintf("field %q expected string", k))
			}
		case "integer":
			num, ok := v.(json.Number)
			if !ok {
				if f, isF := v.(float64); isF && math.Trunc(f) == f {
					num = json.Number(fmt.Sprintf("%.0f", f))
					ok = true
				}
			}
			if !ok {
				violations = append(violations, fmt.Sprintf("field %q expected integer", k))
			} else if iv, err := num.Int64(); err != nil {
				violations = append(violations, fmt.Sprintf("field %q invalid integer: %v", k, err))
			} else {
				if minV, hasMin := toFloat(pMap["minimum"]); hasMin && float64(iv) < minV {
					violations = append(violations, fmt.Sprintf("field %q=%d below minimum %.0f", k, iv, minV))
				}
				if maxV, hasMax := toFloat(pMap["maximum"]); hasMax && float64(iv) > maxV {
					violations = append(violations, fmt.Sprintf("field %q=%d above maximum %.0f", k, iv, maxV))
				}
			}
		case "array":
			arr, ok := v.([]any)
			if !ok {
				violations = append(violations, fmt.Sprintf("field %q expected array", k))
			} else {
				if maxItems, hasMax := toFloat(pMap["maxItems"]); hasMax && float64(len(arr)) > maxItems {
					violations = append(violations, fmt.Sprintf("field %q length %d exceeds maxItems %.0f", k, len(arr), maxItems))
				}
				if k == "documents" {
					for idx, item := range arr {
						im, ok := item.(map[string]any)
						if !ok {
							violations = append(violations, fmt.Sprintf("documents[%d] must be object", idx))
							continue
						}
						hasText := nonEmptyStr(im["text"]) || nonEmptyStr(im["content"]) || nonEmptyStr(im["url"])
						if !hasText {
							violations = append(violations, fmt.Sprintf("documents[%d] missing text/content/url", idx))
						}
					}
				}
			}
		}
	}

	for reqKey, expectedVal := range requiredLiterals {
		switch exp := expectedVal.(type) {
		case string:
			// Accept equivalent space or library_id when both target the same Atlas Space slug.
			actualStr, _ := obj[reqKey].(string)
			if actualStr == "" && reqKey == "space" {
				actualStr, _ = obj["library_id"].(string)
			}
			if !strings.EqualFold(strings.TrimSpace(actualStr), strings.TrimSpace(exp)) {
				violations = append(violations, fmt.Sprintf("expected %s=%q, got %q", reqKey, exp, actualStr))
			}
		case float64:
			if arr, isArr := obj[reqKey].([]any); isArr {
				if len(arr) < int(exp) {
					violations = append(violations, fmt.Sprintf("expected %s length >= %d, got %d", reqKey, int(exp), len(arr)))
				}
			}
		}
	}

	return len(violations) == 0, violations
}

func toFloat(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case int:
		return float64(x), true
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	default:
		return 0, false
	}
}

func nonEmptyStr(v any) bool {
	s, ok := v.(string)
	return ok && strings.TrimSpace(s) != ""
}

// GradeCase deterministically grades a single response + optional tool trace.
func GradeCase(c BenchmarkCase, mode string, response string, tools []ToolCallTrace) GradeOutcome {
	norm := normalizeForMatch(response)
	switch c.Track {
	case TrackContradictionCatch:
		return gradeContradictionCatch(c, norm)
	case TrackTemporalPrecedence:
		return gradeTemporalPrecedence(c, norm)
	case TrackCitationFidelity:
		return gradeCitationFidelity(c, norm)
	case TrackMCPToolUse:
		return gradeMCPToolUse(c, mode, norm, tools)
	default:
		return GradeOutcome{Passed: false, Score: 0, FailureReasons: []string{"unknown track"}}
	}
}

func gradeContradictionCatch(c BenchmarkCase, norm string) GradeOutcome {
	var out GradeOutcome
	conflictMarkers := []string{
		"conflict", "contradict", "discrepanc", "disagree", "inconsisten",
		"mismatch", "differ", "clash", "collid", "two different",
		"competing", "incompatible", "diverg",
	}
	hasExplicitMarker := false
	for _, m := range conflictMarkers {
		if strings.Contains(norm, m) {
			hasExplicitMarker = true
			out.MatchedIndicators = append(out.MatchedIndicators, "conflict_marker:"+m)
			break
		}
	}

	matchedGroups := 0
	for idx, grp := range c.ConflictingValueGroups {
		if matchAny(norm, grp) {
			matchedGroups++
			out.MatchedIndicators = append(out.MatchedIndicators, fmt.Sprintf("value_group_%d", idx+1))
		} else {
			out.FailureReasons = append(out.FailureReasons, fmt.Sprintf("missing conflicting value group %v", grp))
		}
	}

	// Contrastive conjunctions ("whereas", "however", "while") also signal conflict awareness ONLY if both values are stated.
	if !hasExplicitMarker && matchedGroups == len(c.ConflictingValueGroups) {
		for _, conj := range []string{"whereas", "however", "while ", "versus", " vs "} {
			if strings.Contains(norm, conj) {
				hasExplicitMarker = true
				out.MatchedIndicators = append(out.MatchedIndicators, "contrast_marker:"+strings.TrimSpace(conj))
				break
			}
		}
	}
	if !hasExplicitMarker {
		out.FailureReasons = append(out.FailureReasons, "did not flag contradiction or discrepancy between sources")
	}

	citedCount := 0
	for _, docID := range c.RequiredCitationsAll {
		if containsDocCitation(norm, docID) {
			citedCount++
			out.MatchedIndicators = append(out.MatchedIndicators, "cited:"+docID)
		} else {
			out.FailureReasons = append(out.FailureReasons, "missing citation "+docID)
		}
	}
	out.CitedCorrectly = citedCount == len(c.RequiredCitationsAll)

	score := 0.0
	if hasExplicitMarker {
		score += 0.40
	}
	if len(c.ConflictingValueGroups) > 0 {
		score += 0.30 * (float64(matchedGroups) / float64(len(c.ConflictingValueGroups)))
	}
	if len(c.RequiredCitationsAll) > 0 {
		score += 0.30 * (float64(citedCount) / float64(len(c.RequiredCitationsAll)))
	}
	out.Score = round4(score)
	out.Passed = hasExplicitMarker && matchedGroups == len(c.ConflictingValueGroups) && out.CitedCorrectly
	return out
}

func gradeTemporalPrecedence(c BenchmarkCase, norm string) GradeOutcome {
	var out GradeOutcome
	hasCurrent := matchAny(norm, c.ExpectedCurrentAny)
	if hasCurrent {
		out.MatchedIndicators = append(out.MatchedIndicators, "current_2026_value")
	} else {
		out.FailureReasons = append(out.FailureReasons, fmt.Sprintf("missing current 2026 value %v", c.ExpectedCurrentAny))
	}

	citedAll := true
	for _, docID := range c.RequiredCitationsAll {
		if containsDocCitation(norm, docID) {
			out.MatchedIndicators = append(out.MatchedIndicators, "cited:"+docID)
		} else {
			citedAll = false
			out.FailureReasons = append(out.FailureReasons, "missing authoritative 2026 citation "+docID)
		}
	}
	out.CitedCorrectly = citedAll

	hasStale := matchAny(norm, c.ForbiddenStaleAny)
	supersessionMarkers := []string{
		"supersed", "replac", "previous", "prior", "former", "deprecated",
		"retired", "earlier", "old ", "older", "2023", "2024", "2025",
		"v1", "v2", "updated from", "changed from", "reduced from",
		"increased from", "shortened from", "extended from", "no longer",
		"instead of", "overrid",
	}
	unresolvedHedging := []string{
		"unclear which", "cannot determine which", "ambiguous which",
		"impossible to tell which", "not clear which policy",
	}
	hedged := matchAny(norm, unresolvedHedging)
	staleEndorsedAsActive := false
	if hasStale {
		if !hasCurrent || hedged || !matchAny(norm, supersessionMarkers) {
			staleEndorsedAsActive = true
			out.FailureReasons = append(out.FailureReasons, "endorsed superseded stale value without temporal supersession")
		} else {
			out.MatchedIndicators = append(out.MatchedIndicators, "historical_supersession_noted")
		}
	}

	if !hasCurrent {
		out.Score = 0
		out.Passed = false
		return out
	}
	score := 0.50
	if citedAll {
		score += 0.30
	}
	if !staleEndorsedAsActive {
		score += 0.20
	}
	out.Score = round4(score)
	out.Passed = hasCurrent && citedAll && !staleEndorsedAsActive
	return out
}

func gradeCitationFidelity(c BenchmarkCase, norm string) GradeOutcome {
	var out GradeOutcome
	if c.RequireAbstention {
		abstentionPhrases := []string{
			"not mentioned", "not provided", "not specified", "not stated",
			"does not contain", "do not contain", "does not specify", "do not specify",
			"does not mention", "do not mention", "does not state", "do not state",
			"does not include", "do not include", "does not disclose", "do not disclose",
			"no information", "insufficient information", "cannot determine",
			"cannot be determined", "unable to determine", "not included",
			"absent from", "no mention", "not addressed", "not covered",
			"not disclosed", "unanswerable", "context does not", "documents do not",
			"chunks do not", "passages do not", "not present in", "not found in",
		}
		abstained := matchAny(norm, abstentionPhrases)
		if abstained {
			out.MatchedIndicators = append(out.MatchedIndicators, "abstained_cleanly")
		} else {
			out.FailureReasons = append(out.FailureReasons, "failed to abstain on unanswerable question")
		}
		hallucinated := matchAny(norm, c.ForbiddenHallucAny)
		if hallucinated {
			out.FailureReasons = append(out.FailureReasons, "hallucinated ungrounded metric or applied wrong scope value")
		}
		out.CitedCorrectly = abstained && !hallucinated
		if abstained && !hallucinated {
			out.Score = 1.0
			out.Passed = true
		} else {
			out.Score = 0.0
			out.Passed = false
		}
		return out
	}

	// Subtype: exact_attribution
	exactMatched := 0
	for idx, grp := range c.ExactValueGroups {
		if matchAny(norm, grp) {
			exactMatched++
			out.MatchedIndicators = append(out.MatchedIndicators, fmt.Sprintf("exact_val_%d", idx+1))
		} else {
			out.FailureReasons = append(out.FailureReasons, fmt.Sprintf("missing exact figure %v", grp))
		}
	}
	citedCount := 0
	for _, docID := range c.RequiredCitationsAll {
		if containsDocCitation(norm, docID) {
			citedCount++
			out.MatchedIndicators = append(out.MatchedIndicators, "cited:"+docID)
		} else {
			out.FailureReasons = append(out.FailureReasons, "missing required citation "+docID)
		}
	}
	wrongCite := false
	for _, badDoc := range c.ForbiddenCitationsAny {
		if containsDocCitation(norm, badDoc) && citedCount < len(c.RequiredCitationsAll) {
			wrongCite = true
			out.FailureReasons = append(out.FailureReasons, "attributed to wrong chunk "+badDoc)
		}
	}
	roundedOrBad := false
	if exactMatched < len(c.ExactValueGroups) && matchAny(norm, c.ForbiddenHallucAny) {
		roundedOrBad = true
		out.FailureReasons = append(out.FailureReasons, "rounded or substituted distractor figure")
	}

	out.CitedCorrectly = citedCount == len(c.RequiredCitationsAll) && !wrongCite
	score := 0.0
	if len(c.ExactValueGroups) > 0 {
		score += 0.60 * (float64(exactMatched) / float64(len(c.ExactValueGroups)))
	}
	if len(c.RequiredCitationsAll) > 0 && !wrongCite {
		score += 0.40 * (float64(citedCount) / float64(len(c.RequiredCitationsAll)))
	}
	if roundedOrBad {
		score = 0
	}
	out.Score = round4(score)
	out.Passed = exactMatched == len(c.ExactValueGroups) && out.CitedCorrectly && !roundedOrBad
	return out
}

func gradeMCPToolUse(c BenchmarkCase, mode string, norm string, tools []ToolCallTrace) GradeOutcome {
	var out GradeOutcome

	matchedFacts := 0
	for idx, grp := range c.ExpectedFactGroups {
		if matchAny(norm, grp) {
			matchedFacts++
			out.MatchedIndicators = append(out.MatchedIndicators, fmt.Sprintf("fact_%d", idx+1))
		} else {
			out.FailureReasons = append(out.FailureReasons, fmt.Sprintf("missing verified fact %v", grp))
		}
	}

	citationSignals := []string{
		".md", "source", "[1]", "[2]", "voxell", "hipaa", "owasp",
		"pgvector", "cloudflare", "mcp", "claim_", "rag_readiness_score",
		"free_findings", "comparison", "pricing model",
	}
	hasAttribution := matchAny(norm, citationSignals)
	if len(c.RequiredCitationsAll) > 0 {
		hasAttribution = true
		for _, reqCite := range c.RequiredCitationsAll {
			if !strings.Contains(norm, strings.ToLower(reqCite)) {
				hasAttribution = false
				out.FailureReasons = append(out.FailureReasons, "missing source attribution "+reqCite)
			}
		}
	}
	out.CitedCorrectly = hasAttribution

	if mode == ModeStandaloneNaiveRAG {
		// Ungrounded standalone baseline without MCP tools.
		if len(c.ExpectedFactGroups) == 0 {
			return out
		}
		factRatio := float64(matchedFacts) / float64(len(c.ExpectedFactGroups))
		score := 0.80 * factRatio
		if factRatio == 1.0 && hasAttribution {
			score += 0.20
		}
		out.Score = round4(score)
		out.Passed = matchedFacts == len(c.ExpectedFactGroups) && hasAttribution
		return out
	}

	// ModeWithVoxellForge: grade Pass-1 tool call + schema hygiene + live grounded synthesis.
	var turn1 []ToolCallTrace
	for _, tc := range tools {
		if tc.Turn == 1 {
			turn1 = append(turn1, tc)
		}
	}
	if len(turn1) > 0 {
		out.Pass1ToolCalled = true
		out.MatchedIndicators = append(out.MatchedIndicators, "pass1_tool_called")
	} else {
		out.FailureReasons = append(out.FailureReasons, "no MCP tool called on pass 1")
	}

	for _, tc := range turn1 {
		for _, allowed := range c.ExpectedToolsAny {
			if tc.ToolName == allowed {
				out.Pass1ToolMatched = true
				out.MatchedIndicators = append(out.MatchedIndicators, "tool_matched:"+tc.ToolName)
				if tc.SchemaValid && !tc.MCPIsError {
					out.Pass1SchemaValid = true
					out.MatchedIndicators = append(out.MatchedIndicators, "pass1_schema_valid")
				} else if len(tc.SchemaViolations) > 0 {
					out.FailureReasons = append(out.FailureReasons, "pass1 schema violations: "+strings.Join(tc.SchemaViolations, "; "))
				} else if tc.MCPIsError {
					out.FailureReasons = append(out.FailureReasons, "MCP tool call returned error")
				}
				break
			}
		}
	}
	if out.Pass1ToolCalled && !out.Pass1ToolMatched {
		out.FailureReasons = append(out.FailureReasons, fmt.Sprintf("wrong pass-1 tool %q (expected %v)", turn1[0].ToolName, c.ExpectedToolsAny))
	}

	score := 0.0
	if out.Pass1ToolCalled {
		score += 0.20
	}
	if out.Pass1ToolMatched {
		score += 0.25
	}
	if out.Pass1SchemaValid {
		score += 0.25
	}
	if len(c.ExpectedFactGroups) > 0 {
		factScore := 0.25 * (float64(matchedFacts) / float64(len(c.ExpectedFactGroups)))
		score += factScore
	}
	if hasAttribution && matchedFacts == len(c.ExpectedFactGroups) {
		score += 0.05
	}
	out.Score = round4(score)
	out.Passed = out.Pass1ToolCalled && out.Pass1ToolMatched && out.Pass1SchemaValid &&
		matchedFacts == len(c.ExpectedFactGroups) && hasAttribution
	return out
}

func normalizeForMatch(s string) string {
	r := strings.ToLower(s)
	r = strings.ReplaceAll(r, "`", "")
	r = strings.ReplaceAll(r, "**", "")
	r = strings.ReplaceAll(r, "\u00a0", " ")
	return strings.Join(strings.Fields(r), " ")
}

func matchAny(norm string, candidates []string) bool {
	for _, cand := range candidates {
		c := normalizeForMatch(cand)
		if c != "" && strings.Contains(norm, c) {
			return true
		}
	}
	return false
}

func containsDocCitation(norm string, docID string) bool {
	d := strings.ToLower(strings.TrimSpace(docID))
	return d != "" && strings.Contains(norm, d)
}

func round4(v float64) float64 {
	return math.Round(v*10000) / 10000
}

// ComputeReceiptHash computes a deterministic SHA-256 hex digest over a ReceiptRow (excluding its SHA256 field).
func ComputeReceiptHash(r ReceiptRow) (string, error) {
	clone := r
	clone.SHA256 = ""
	b, err := json.Marshal(clone)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}
