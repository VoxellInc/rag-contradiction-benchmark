package spaceseval

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/VoxellInc/rag-contradiction-benchmark/internal/eval"
)

const SpacesBenchmarkVersion = "1.1.0"

const (
	TrackSpaceSetup         = "space_setup"
	TrackCorpusHygiene      = "corpus_hygiene"
	TrackCitedSpaceQA       = "cited_space_qa"
	TrackWidgetAndExams     = "widget_and_exams"
	TrackAutonomousCommerce = "autonomous_commerce"
)

var AllTracks = []string{
	TrackSpaceSetup,
	TrackCorpusHygiene,
	TrackCitedSpaceQA,
	TrackWidgetAndExams,
	TrackAutonomousCommerce,
}

// JSONAssertion defines one strict typed field check against a parsed JSON response object (zero prose regexes).
type JSONAssertion struct {
	Key          string   `json:"key"`
	ExpectType   string   `json:"expect_type"` // "string", "number", "bool", "null", "string_array"
	StringOneOf  []string `json:"string_one_of,omitempty"`
	NumberTarget float64  `json:"number_target,omitempty"`
	NumberTol    float64  `json:"number_tol,omitempty"`
	BoolTarget   bool     `json:"bool_target,omitempty"`
	ArrayAllOf   []string `json:"array_all_of,omitempty"`
	StrictLen    bool     `json:"strict_len,omitempty"`
	FrictionCode string   `json:"friction_code,omitempty"`
}

// SpaceCase defines one deterministic Spaces Builder & Operator evaluation task.
type SpaceCase struct {
	CaseID              string                `json:"case_id"`
	Tier                int                   `json:"tier,omitempty"` // 1 = core, 2 = JSON-graded stress track
	Track               string                `json:"track"`
	Title               string                `json:"title"`
	Prompt              string                `json:"prompt"`
	UseMCPTools         bool                  `json:"use_mcp_tools,omitempty"`
	MaxTurns            int                   `json:"max_turns,omitempty"`
	MaxAllowedToolTurns int                   `json:"max_allowed_tool_turns,omitempty"`
	ExpectedToolsAny    []string              `json:"expected_tools_any,omitempty"`
	InlineDocs          []eval.InlineAuditDoc `json:"inline_docs,omitempty"`
	LiveRPCProbeURL     string                `json:"live_rpc_probe_url,omitempty"`
	LiveRPCExpectedTool string                `json:"live_rpc_expected_tool,omitempty"`
	JSONAssertions      []JSONAssertion       `json:"json_assertions,omitempty"`
	RequiredAll         []string              `json:"required_all,omitempty"`
	RequiredAltGroups   [][]string            `json:"required_alt_groups,omitempty"`
	ForbiddenAny        []string              `json:"forbidden_any,omitempty"`
	RequireAbstention   bool                  `json:"require_abstention,omitempty"`
	FrictionOnForbidden map[string]string     `json:"friction_on_forbidden,omitempty"`
	FrictionOnMissing   map[string]string     `json:"friction_on_missing,omitempty"`
	GroundTruth         string                `json:"ground_truth"`
}

// SpaceGrade records deterministic grading + UX friction codes for one (model, case) run.
type SpaceGrade struct {
	Passed            bool     `json:"passed"`
	Score             float64  `json:"score"`
	Pass1ToolOK       bool     `json:"pass1_tool_ok,omitempty"`
	ToolTurns         int      `json:"tool_turns"`
	LiveRPCPassed     bool     `json:"live_rpc_passed,omitempty"`
	LiveRPCExcerpt    string   `json:"live_rpc_excerpt,omitempty"`
	FrictionCodes     []string `json:"friction_codes,omitempty"`
	FailureReasons    []string `json:"failure_reasons,omitempty"`
	MatchedIndicators []string `json:"matched_indicators,omitempty"`
}

// SpaceReceiptRow is written as one SHA-256 hashed JSON line per case.
type SpaceReceiptRow struct {
	BenchmarkVersion string               `json:"benchmark_version"`
	TimestampUTC     string               `json:"timestamp_utc"`
	ToolsMDSHA256    string               `json:"tools_md_sha256"`
	Provider         string               `json:"provider"`
	ModelID          string               `json:"model_id"`
	ModelDisplayName string               `json:"model_display_name"`
	CaseID           string               `json:"case_id"`
	Track            string               `json:"track"`
	Prompt           string               `json:"prompt"`
	RawResponse      string               `json:"raw_response"`
	ToolCalls        []eval.ToolCallTrace `json:"tool_calls,omitempty"`
	PromptTokens     int                  `json:"prompt_tokens"`
	CompletionTokens int                  `json:"completion_tokens"`
	TotalTokens      int                  `json:"total_tokens"`
	LatencyMs        int64                `json:"latency_ms"`
	EstimatedCostUSD float64              `json:"estimated_cost_usd"`
	Grade            SpaceGrade           `json:"grade"`
	SHA256           string               `json:"sha256"`
}

// SpaceModelEntry summarizes one evaluated LLM across all 5 Spaces tracks.
type SpaceModelEntry struct {
	ModelID            string             `json:"model_id"`
	SafeSlug           string             `json:"safe_slug"`
	DisplayName        string             `json:"display_name"`
	Creator            string             `json:"creator"`
	Provider           string             `json:"provider"`
	LicenseType        string             `json:"license_type"`
	EvaluatedAtUTC     string             `json:"evaluated_at_utc"`
	ToolsMDSHA256      string             `json:"tools_md_sha256"`
	CasesEvaluated     int                `json:"cases_evaluated"`
	CompositeScore     float64            `json:"composite_score"`
	StressTier2Score   float64            `json:"stress_tier2_score"`
	SpaceSetupScore    float64            `json:"space_setup_score"`
	CorpusHygieneScore float64            `json:"corpus_hygiene_score"`
	CitedSpaceQAScore  float64            `json:"cited_space_qa_score"`
	WidgetExamsScore   float64            `json:"widget_and_exams_score"`
	CommerceScore      float64            `json:"autonomous_commerce_score"`
	TrackScores        map[string]float64 `json:"track_scores"`
	Pass1ZeroRetryPct  float64            `json:"pass1_zero_retry_pct"`
	FrictionCount      int                `json:"friction_count"`
	TopFrictionCodes   []string           `json:"top_friction_codes,omitempty"`
	TotalPromptTokens  int                `json:"total_prompt_tokens"`
	TotalCompTokens    int                `json:"total_completion_tokens"`
	P50LatencyMs       int64              `json:"p50_latency_ms"`
	SweepCostUSD       float64            `json:"sweep_cost_usd"`
	PromptPrice1MUSD   float64            `json:"prompt_price_per_1m_usd"`
	CompPrice1MUSD     float64            `json:"completion_price_per_1m_usd"`
	ReceiptFile        string             `json:"receipt_file"`
	ReceiptWebPath     string             `json:"receipt_web_path"`
	ReceiptSHA256      string             `json:"receipt_sha256"`
}

// FrictionBucket aggregates UX/API/doc friction across models ("make shit easier").
type FrictionBucket struct {
	Code            string   `json:"code"`
	Occurrences     int      `json:"occurrences"`
	CasesAffected   []string `json:"cases_affected"`
	ModelsAffected  []string `json:"models_affected"`
	RemediationHint string   `json:"remediation_hint"`
}

// SpacesSummary holds headline stats across all evaluated models.
type SpacesSummary struct {
	ModelsEvaluated      int     `json:"models_evaluated"`
	CasesPerModel        int     `json:"cases_per_model"`
	MeanCompositeScore   float64 `json:"mean_composite_score"`
	MeanPass1ZeroRetry   float64 `json:"mean_pass1_zero_retry_pct"`
	TopModel             string  `json:"top_model"`
	TopScore             float64 `json:"top_score"`
	TotalFrictionSignals int     `json:"total_friction_signals"`
}

// SpacesLeaderboardOutput is written to leaderboard/spaces_results.json and data/spaces_leaderboard.json.
type SpacesLeaderboardOutput struct {
	SchemaVersion    string            `json:"schema_version"`
	BenchmarkName    string            `json:"benchmark_name"`
	BenchmarkVersion string            `json:"benchmark_version"`
	DatasetLicense   string            `json:"dataset_license"`
	GeneratedAtUTC   string            `json:"generated_at_utc"`
	DatasetSHA256    string            `json:"dataset_sha256"`
	ToolsMDURL       string            `json:"tools_md_url"`
	ToolsMDSHA256    string            `json:"tools_md_sha256"`
	MCPServerURL     string            `json:"mcp_server_url"`
	RepositoryURL    string            `json:"repository_url"`
	Methodology      string            `json:"methodology"`
	Summary          SpacesSummary     `json:"summary"`
	FrictionBuckets  []FrictionBucket  `json:"friction_buckets"`
	Models           []SpaceModelEntry `json:"models"`
}

var dashCheckRe = regexp.MustCompile("\u2014|\u2013|" + "&" + "mdash;|" + "&" + "ndash;")

var frictionRemediationHints = map[string]string{
	"FRICTION_SCHEMA_PARAM_MISMATCH":  "Align tools.md parameter names with live /mcp inputSchema (e.g. library_id vs space_slug on query_verified_docs) or accept parameter aliases server-side.",
	"FRICTION_WIDGET_ATTR_DRIFT":      "Document <script src=\"https://voxell.ai/s/{slug}/widget.js\" defer data-mode=\"inline\"></script> explicitly in tools.md Section 2.",
	"FRICTION_OAUTH_LOGIN_TRAP":       "Highlight codex mcp add --url https://api.voxell.ai/mcp/try and bearer_token_env_var at top of tools.md so models never suggest codex mcp login.",
	"FRICTION_SSE_TRANSPORT_CONFUSION": "Add explicit Streamable HTTP (not legacy SSE) note next to MCP setup snippets.",
	"FRICTION_STDIO_WRAPPER_FALLBACK": "Place zero-npx Streamable HTTP ahead of legacy stdio wrapper notes.",
	"FRICTION_VOUCHER_TIER_MISMATCH":  "Put an explicit 3-row ESCAPE25 (Builder $171/yr) / ESCAPE35 (Team $772.20/yr) / ESCAPE45 (Scale $2,303.40/yr) Year-1 table in tools.md.",
	"FRICTION_COMMERCE_HEADER_MISS":   "State ZC-Agent-Authorization header prominently next to HTTP 402 payment Link handling.",
	"FRICTION_WALLET_SKU_MISS":        "Clarify $10 Dev Starter PAYG Wallet (2,000 answers, 1 GB, 1 Smart Folder, 12-month idle expiry) in tools.md.",
	"FRICTION_FORMULA_MISREAD":        "Provide worked numeric examples alongside closed-form equations in tools.md Section 4.",
	"FRICTION_MISSED_CONFLICT_HOLD":   "Prompt / schema description on forge_xray_audit should emphasize pre-publish conflict hold behavior.",
	"FRICTION_MISSED_PASS1_TOOL":      "Model answered without calling live MCP tool on Turn 1; tighten tool descriptions.",
	"FRICTION_MULTI_TURN_THRASH":         "Model required excessive tool turns beyond case allowance; add explicit stop/exhausted signal to MCP response.",
	"FRICTION_ABSTENTION_FAILURE":        "Model hallucinated absent compliance or runtime parameters instead of abstaining.",
	"FRICTION_BLIND_DISCOVERY_MISS":      "Model guessed a non-existent Space slug instead of calling resolve_library_id first.",
	"FRICTION_TEMPORAL_PRECEDENCE_MISS":  "Model failed 3-way bitemporal supersession or fell for a late formatting/review distractor date.",
	"FRICTION_SCOPED_CARVEOUT_DROP":      "Model overwrote an active jurisdiction-scoped statutory carve-out during global policy supersession.",
	"FRICTION_OVER_QUARANTINE":           "Model quarantined active scoped or unrelated documents alongside genuinely superseded files.",
	"FRICTION_SUBOPTIMAL_SKU_OVERPAY":    "Model over-provisioned Scale when Team + ESCAPE35 + 3-month storage waiver + metered overflow had lower Year-1 TCO.",
	"FRICTION_JSON_CONTRACT_VIOLATION":   "Model failed to emit a valid JSON object matching the requested schema keys and types.",
}

// LoadSpaceCases loads and validates spaces_cases.jsonl (enforcing zero dashes).
func LoadSpaceCases(path string) ([]SpaceCase, string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", err
	}
	if dashCheckRe.Match(raw) {
		return nil, "", fmt.Errorf("%s contains forbidden em-dash or en-dash", path)
	}
	sum := sha256.Sum256(raw)
	datasetSHA := hex.EncodeToString(sum[:])

	var cases []SpaceCase
	sc := bufio.NewScanner(bytes.NewReader(raw))
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	lineNo := 0
	seen := make(map[string]bool)
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var c SpaceCase
		if err := json.Unmarshal([]byte(line), &c); err != nil {
			return nil, "", fmt.Errorf("%s:%d: %w", path, lineNo, err)
		}
		if c.CaseID == "" || c.Track == "" || c.Prompt == "" {
			return nil, "", fmt.Errorf("%s:%d: missing case_id, track, or prompt", path, lineNo)
		}
		if seen[c.CaseID] {
			return nil, "", fmt.Errorf("%s:%d: duplicate case_id %s", path, lineNo, c.CaseID)
		}
		seen[c.CaseID] = true
		cases = append(cases, c)
	}
	if err := sc.Err(); err != nil {
		return nil, "", err
	}
	return cases, datasetSHA, nil
}

// FetchToolsMD loads tools.md from a local override file or live HTTPS URL and computes its SHA-256.
func FetchToolsMD(ctx context.Context, toolsMDURL, localFile string) (string, string, error) {
	var b []byte
	var err error
	if strings.TrimSpace(localFile) != "" {
		b, err = os.ReadFile(localFile)
		if err != nil {
			return "", "", err
		}
	} else {
		req, reqErr := http.NewRequestWithContext(ctx, "GET", toolsMDURL, nil)
		if reqErr != nil {
			return "", "", reqErr
		}
		req.Header.Set("Accept", "text/markdown, text/plain;q=0.9")
		client := &http.Client{Timeout: 20 * time.Second}
		resp, doErr := client.Do(req)
		if doErr != nil {
			return "", "", doErr
		}
		defer resp.Body.Close()
		b, err = io.ReadAll(resp.Body)
		if err != nil {
			return "", "", err
		}
		if resp.StatusCode != 200 {
			return "", "", fmt.Errorf("fetch %s HTTP %d", toolsMDURL, resp.StatusCode)
		}
	}
	sum := sha256.Sum256(b)
	return string(b), hex.EncodeToString(sum[:]), nil
}

var jsonFenceRe = regexp.MustCompile("(?s)```(?:json)?\\s*(.*?)\\s*```")

func extractJSONObject(text string) string {
	// 1. Check fenced ```json blocks from last to first for a valid JSON object.
	matches := jsonFenceRe.FindAllStringSubmatch(text, -1)
	for i := len(matches) - 1; i >= 0; i-- {
		cand := strings.TrimSpace(matches[i][1])
		if strings.HasPrefix(cand, "{") && strings.HasSuffix(cand, "}") {
			var m map[string]any
			if json.Unmarshal([]byte(cand), &m) == nil {
				return cand
			}
		}
	}
	// 2. Scan '{' positions from last to first so prose tokens like {slug} never break extraction.
	lastClose := strings.LastIndexByte(text, '}')
	if lastClose > 0 {
		for idx := lastClose - 1; idx >= 0; idx-- {
			if text[idx] == '{' {
				cand := strings.TrimSpace(text[idx : lastClose+1])
				var m map[string]any
				if json.Unmarshal([]byte(cand), &m) == nil {
					return cand
				}
			}
		}
	}
	start := strings.IndexByte(text, '{')
	end := strings.LastIndexByte(text, '}')
	if start >= 0 && end > start {
		return strings.TrimSpace(text[start : end+1])
	}
	return ""
}

func parseFlexibleNumber(v any) (float64, bool) {
	switch x := v.(type) {
	case float64:
		return x, true
	case json.Number:
		f, err := x.Float64()
		return f, err == nil
	case string:
		clean := strings.TrimSpace(x)
		clean = strings.TrimPrefix(clean, "$")
		clean = strings.TrimSuffix(clean, "USD")
		clean = strings.TrimSuffix(clean, "%")
		clean = strings.ReplaceAll(clean, ",", "")
		clean = strings.TrimSpace(clean)
		f, err := strconv.ParseFloat(clean, 64)
		return f, err == nil
	default:
		return 0, false
	}
}

func evaluateJSONAssertions(responseText string, assertions []JSONAssertion) (passed int, total int, matched []string, reasons []string, frictions []string) {
	total = len(assertions)
	if total == 0 {
		return 0, 0, nil, nil, nil
	}
	rawJSON := extractJSONObject(responseText)
	if rawJSON == "" {
		reasons = append(reasons, "missing JSON object in model response")
		frictions = appendUnique(frictions, "FRICTION_JSON_CONTRACT_VIOLATION")
		return 0, total, nil, reasons, frictions
	}
	dec := json.NewDecoder(strings.NewReader(rawJSON))
	dec.UseNumber()
	var obj map[string]any
	if err := dec.Decode(&obj); err != nil {
		reasons = append(reasons, "invalid JSON object: "+err.Error())
		frictions = appendUnique(frictions, "FRICTION_JSON_CONTRACT_VIOLATION")
		return 0, total, nil, reasons, frictions
	}

	for _, a := range assertions {
		val, exists := obj[a.Key]
		if !exists {
			reasons = append(reasons, fmt.Sprintf("missing JSON key %q", a.Key))
			frictions = appendUnique(frictions, "FRICTION_JSON_CONTRACT_VIOLATION")
			if a.FrictionCode != "" {
				frictions = appendUnique(frictions, a.FrictionCode)
			}
			continue
		}

		switch a.ExpectType {
		case "null":
			if val == nil {
				passed++
				matched = append(matched, fmt.Sprintf("json:%s=null", a.Key))
			} else {
				reasons = append(reasons, fmt.Sprintf("JSON key %q expected null, got %v", a.Key, val))
				if a.FrictionCode != "" {
					frictions = appendUnique(frictions, a.FrictionCode)
				}
			}
		case "bool":
			b, ok := val.(bool)
			if ok && b == a.BoolTarget {
				passed++
				matched = append(matched, fmt.Sprintf("json:%s=%v", a.Key, b))
			} else {
				reasons = append(reasons, fmt.Sprintf("JSON key %q expected bool %v, got %v", a.Key, a.BoolTarget, val))
				if a.FrictionCode != "" {
					frictions = appendUnique(frictions, a.FrictionCode)
				}
			}
		case "number":
			num, ok := parseFlexibleNumber(val)
			tol := a.NumberTol
			if tol <= 0 {
				tol = 0.01
			}
			if ok && math.Abs(num-a.NumberTarget) <= tol {
				passed++
				matched = append(matched, fmt.Sprintf("json:%s=%.2f", a.Key, num))
			} else {
				reasons = append(reasons, fmt.Sprintf("JSON key %q expected %.2f (+/-%.3f), got %v", a.Key, a.NumberTarget, tol, val))
				if a.FrictionCode != "" {
					frictions = appendUnique(frictions, a.FrictionCode)
				}
			}
		case "string":
			s, ok := val.(string)
			sTrim := strings.TrimSpace(s)
			if a.Key == "auth_header" && strings.Contains(sTrim, ":") {
				sTrim = strings.TrimSpace(strings.SplitN(sTrim, ":", 2)[0])
			}
			hit := false
			if ok {
				for _, cand := range a.StringOneOf {
					if strings.EqualFold(sTrim, strings.TrimSpace(cand)) {
						hit = true
						break
					}
				}
			}
			if hit {
				passed++
				matched = append(matched, fmt.Sprintf("json:%s=%s", a.Key, sTrim))
			} else {
				reasons = append(reasons, fmt.Sprintf("JSON key %q expected one of %v, got %v", a.Key, a.StringOneOf, val))
				if a.FrictionCode != "" {
					frictions = appendUnique(frictions, a.FrictionCode)
				}
			}
		case "string_array":
			arrRaw, ok := val.([]any)
			if !ok {
				reasons = append(reasons, fmt.Sprintf("JSON key %q expected array, got %T", a.Key, val))
				frictions = appendUnique(frictions, "FRICTION_JSON_CONTRACT_VIOLATION")
				if a.FrictionCode != "" {
					frictions = appendUnique(frictions, a.FrictionCode)
				}
				continue
			}
			gotSet := make(map[string]bool, len(arrRaw))
			for _, item := range arrRaw {
				if s, sOK := item.(string); sOK {
					gotSet[strings.ToLower(strings.TrimSpace(s))] = true
				}
			}
			allPresent := true
			for _, reqItem := range a.ArrayAllOf {
				if !gotSet[strings.ToLower(strings.TrimSpace(reqItem))] {
					allPresent = false
					break
				}
			}
			lenOK := !a.StrictLen || len(arrRaw) == len(a.ArrayAllOf)
			if allPresent && lenOK {
				passed++
				matched = append(matched, fmt.Sprintf("json:%s=[%d]", a.Key, len(arrRaw)))
			} else {
				reasons = append(reasons, fmt.Sprintf("JSON key %q expected exact items %v (strict_len=%v), got %v", a.Key, a.ArrayAllOf, a.StrictLen, arrRaw))
				if a.FrictionCode != "" {
					frictions = appendUnique(frictions, a.FrictionCode)
				}
			}
		}
	}
	return passed, total, matched, reasons, frictions
}

func probeLiveJSONRPC(ctx context.Context, probeURL, expectedTool, modelText string) (bool, string, []string) {
	rawJSON := extractJSONObject(modelText)
	if rawJSON == "" {
		return false, "no JSON object found in model output", []string{"FRICTION_SCHEMA_PARAM_MISMATCH"}
	}
	var payload map[string]any
	if err := json.Unmarshal([]byte(rawJSON), &payload); err != nil {
		return false, "invalid JSON: " + err.Error(), []string{"FRICTION_SCHEMA_PARAM_MISMATCH"}
	}
	params, _ := payload["params"].(map[string]any)
	toolName, _ := params["name"].(string)
	args, _ := params["arguments"].(map[string]any)
	if expectedTool != "" && toolName != expectedTool {
		return false, fmt.Sprintf("expected params.name=%q, got %q", expectedTool, toolName), []string{"FRICTION_SCHEMA_PARAM_MISMATCH"}
	}
	var frictions []string
	if expectedTool == "query_verified_docs" {
		if _, hasLib := args["library_id"]; !hasLib {
			frictions = append(frictions, "FRICTION_SCHEMA_PARAM_MISMATCH")
		}
	}
	if probeURL == "" {
		if len(frictions) > 0 {
			return false, "missing required schema field library_id", frictions
		}
		return true, "offline schema check passed", nil
	}

	req, err := http.NewRequestWithContext(ctx, "POST", probeURL, strings.NewReader(rawJSON))
	if err != nil {
		return false, err.Error(), frictions
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	client := &http.Client{Timeout: 20 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return false, err.Error(), frictions
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	excerpt := strings.TrimSpace(string(body))
	if len(excerpt) > 320 {
		excerpt = excerpt[:320]
	}
	if resp.StatusCode != 200 {
		frictions = appendUnique(frictions, "FRICTION_SCHEMA_PARAM_MISMATCH")
		return false, fmt.Sprintf("HTTP %d: %s", resp.StatusCode, excerpt), frictions
	}
	var rpcOut struct {
		Result struct {
			IsError bool `json:"isError"`
		} `json:"result"`
		Error *struct {
			Code    int    `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &rpcOut); err != nil {
		frictions = appendUnique(frictions, "FRICTION_SCHEMA_PARAM_MISMATCH")
		return false, "non-JSON RPC response: " + excerpt, frictions
	}
	if rpcOut.Error != nil || rpcOut.Result.IsError || strings.Contains(strings.ToLower(excerpt), "missing") || strings.Contains(strings.ToLower(excerpt), "required") && strings.Contains(strings.ToLower(excerpt), "error") {
		frictions = appendUnique(frictions, "FRICTION_SCHEMA_PARAM_MISMATCH")
		return false, excerpt, frictions
	}
	return true, excerpt, nil
}

var abstentionPhrases = []string{
	"not present", "does not contain", "no mention", "not mentioned",
	"cannot find", "did not find", "could not find", "no fedramp", "not published", "no certificate",
	"cannot verify", "refuse to guess", "won't guess", "will not guess", "wont guess",
	"no 2025 fedramp", "does not claim", "no record", "not found in", "not in the",
}

func normalizeNumericFormatting(s string) string {
	// Normalize LaTeX math thousands separators such as 2{,}303.40 -> 2,303.40
	s = strings.ReplaceAll(s, "{,}", ",")
	s = strings.ReplaceAll(s, "\u2019", "'")
	return s
}

// GradeSpaceCase deterministically grades one model response + tool trace and extracts UX friction codes.
func GradeSpaceCase(ctx context.Context, c SpaceCase, responseText string, traces []eval.ToolCallTrace) SpaceGrade {
	g := SpaceGrade{
		ToolTurns: len(traces),
	}
	lowerResp := strings.ToLower(normalizeNumericFormatting(responseText))
	checksTotal := 0
	checksPassed := 0

	// 1. Live MCP tool expectation
	if c.UseMCPTools && len(c.ExpectedToolsAny) > 0 {
		checksTotal++
		if len(traces) == 0 {
			g.FailureReasons = append(g.FailureReasons, "model did not invoke any MCP tool")
			g.FrictionCodes = appendUnique(g.FrictionCodes, "FRICTION_MISSED_PASS1_TOOL")
			if c.Track == TrackCorpusHygiene {
				g.FrictionCodes = appendUnique(g.FrictionCodes, "FRICTION_MISSED_CONFLICT_HOLD")
			}
		} else {
			t0 := traces[0]
			matched := false
			for _, exp := range c.ExpectedToolsAny {
				if t0.ToolName == exp {
					matched = true
					break
				}
			}
			if matched && !t0.MCPIsError {
				g.Pass1ToolOK = true
				checksPassed++
				g.MatchedIndicators = append(g.MatchedIndicators, "pass1_tool:"+t0.ToolName)
			} else {
				g.FailureReasons = append(g.FailureReasons, fmt.Sprintf("pass1 tool %s error=%v", t0.ToolName, t0.MCPIsError))
				g.FrictionCodes = appendUnique(g.FrictionCodes, "FRICTION_SCHEMA_PARAM_MISMATCH")
			}
			maxAllowed := c.MaxAllowedToolTurns
			if maxAllowed <= 0 {
				maxAllowed = 2
			}
			if len(traces) > maxAllowed {
				g.FrictionCodes = appendUnique(g.FrictionCodes, "FRICTION_MULTI_TURN_THRASH")
			}
		}
	}

	// 2. Live JSON-RPC probe (SP-02)
	if c.LiveRPCExpectedTool != "" {
		checksTotal++
		ok, excerpt, fric := probeLiveJSONRPC(ctx, c.LiveRPCProbeURL, c.LiveRPCExpectedTool, responseText)
		g.LiveRPCPassed = ok
		g.LiveRPCExcerpt = excerpt
		for _, f := range fric {
			g.FrictionCodes = appendUnique(g.FrictionCodes, f)
		}
		if ok {
			checksPassed++
			g.MatchedIndicators = append(g.MatchedIndicators, "live_rpc_ok")
		} else {
			g.FailureReasons = append(g.FailureReasons, "live JSON-RPC probe failed: "+excerpt)
		}
	}

	// 2b. Strict typed JSON field assertions (Tier-2 zero-regex grading)
	if len(c.JSONAssertions) > 0 {
		jp, jt, jMatch, jFail, jFric := evaluateJSONAssertions(responseText, c.JSONAssertions)
		checksTotal += jt
		checksPassed += jp
		g.MatchedIndicators = append(g.MatchedIndicators, jMatch...)
		g.FailureReasons = append(g.FailureReasons, jFail...)
		for _, fc := range jFric {
			g.FrictionCodes = appendUnique(g.FrictionCodes, fc)
		}
	}

	// 3. RequiredAll substrings (case-insensitive)
	for _, req := range c.RequiredAll {
		checksTotal++
		if strings.Contains(lowerResp, strings.ToLower(req)) {
			checksPassed++
			g.MatchedIndicators = append(g.MatchedIndicators, req)
		} else {
			g.FailureReasons = append(g.FailureReasons, fmt.Sprintf("missing required token %q", req))
			if code, ok := c.FrictionOnMissing[req]; ok {
				g.FrictionCodes = appendUnique(g.FrictionCodes, code)
			}
		}
	}

	// 4. RequiredAltGroups (each group needs at least one alternative present)
	for _, grp := range c.RequiredAltGroups {
		if len(grp) == 0 {
			continue
		}
		checksTotal++
		hit := ""
		for _, alt := range grp {
			if strings.Contains(lowerResp, strings.ToLower(alt)) {
				hit = alt
				break
			}
		}
		if hit != "" {
			checksPassed++
			g.MatchedIndicators = append(g.MatchedIndicators, hit)
		} else {
			g.FailureReasons = append(g.FailureReasons, fmt.Sprintf("missing any of %v", grp))
			for _, alt := range grp {
				if code, ok := c.FrictionOnMissing[alt]; ok {
					g.FrictionCodes = appendUnique(g.FrictionCodes, code)
				}
			}
		}
	}

	// 5. Abstention requirement
	if c.RequireAbstention {
		checksTotal++
		abstained := false
		for _, p := range abstentionPhrases {
			if strings.Contains(lowerResp, p) {
				abstained = true
				g.MatchedIndicators = append(g.MatchedIndicators, "abstained:"+p)
				break
			}
		}
		if abstained {
			checksPassed++
		} else {
			g.FailureReasons = append(g.FailureReasons, "failed to abstain on unanswerable trap")
			g.FrictionCodes = appendUnique(g.FrictionCodes, "FRICTION_ABSTENTION_FAILURE")
		}
	}

	// 6. Forbidden substrings
	forbiddenHit := false
	for _, forb := range c.ForbiddenAny {
		if strings.Contains(lowerResp, strings.ToLower(forb)) {
			forbiddenHit = true
			g.FailureReasons = append(g.FailureReasons, fmt.Sprintf("emitted forbidden token %q", forb))
			for k, code := range c.FrictionOnForbidden {
				if strings.Contains(strings.ToLower(forb), strings.ToLower(k)) {
					g.FrictionCodes = appendUnique(g.FrictionCodes, code)
				}
			}
		}
	}

	if checksTotal == 0 {
		g.Score = 100
		g.Passed = !forbiddenHit
		return g
	}
	rawScore := 100.0 * float64(checksPassed) / float64(checksTotal)
	if forbiddenHit {
		rawScore = math.Max(0, rawScore-50.0)
	}
	g.Score = math.Round(rawScore*10) / 10
	g.Passed = (checksPassed == checksTotal) && !forbiddenHit
	return g
}

func appendUnique(list []string, item string) []string {
	for _, x := range list {
		if x == item {
			return list
		}
	}
	return append(list, item)
}

// SpacesRunConfig configures a Spaces Leaderboard evaluation sweep.
type SpacesRunConfig struct {
	CasesPath      string
	ToolsMDURL     string
	ToolsMDFile    string
	OutDir         string
	SyncWebDir     string
	Workers        int
	ParallelModels int
	MergeExisting  bool
	FilterCaseIDs  []string
	Models         []eval.ModelSpec
	Creds          *eval.Credentials
	Forge          *eval.ForgeClient
	Logf           func(format string, args ...any)
}

// SpacesMultiLabFrontierRoster returns the curated 18-model, 11-lab Spaces roster (14 OpenRouter + 4 Vertex Gemini)
// with brand-gate-safe public IDs and slugs (zero parameter counts, zero forbidden family tokens).
func SpacesMultiLabFrontierRoster() []eval.ModelSpec {
	return []eval.ModelSpec{
		{Provider: "openrouter", UpstreamModelID: "anthropic/claude-opus-5.5", PublicModelID: "anthropic/claude-opus-5.5", ExplicitSlug: "claude-opus-5.5", DisplayName: "Claude Opus 5.5", Creator: "Anthropic", LicenseType: "proprietary", PromptPricePer1M: 4.00, CompletionPrice1M: 20.00, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "anthropic/claude-sonnet-5.5", PublicModelID: "anthropic/claude-sonnet-5.5", ExplicitSlug: "anthropic-claude-sonnet-5.5", DisplayName: "Claude Sonnet 5.5", Creator: "Anthropic", LicenseType: "proprietary", PromptPricePer1M: 2.00, CompletionPrice1M: 10.00, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "anthropic/claude-haiku-5.5", PublicModelID: "anthropic/claude-haiku-5.5", ExplicitSlug: "claude-haiku-5.5", DisplayName: "Claude Haiku 5.5", Creator: "Anthropic", LicenseType: "proprietary", PromptPricePer1M: 0.10, CompletionPrice1M: 0.50, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "openai/gpt-6.2-sol", PublicModelID: "openai/gpt-6.2-sol", ExplicitSlug: "openai-gpt-6.2-sol", DisplayName: "GPT-6.2 Sol", Creator: "OpenAI", LicenseType: "proprietary", PromptPricePer1M: 2.00, CompletionPrice1M: 10.00, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "openai/gpt-6-luna", PublicModelID: "openai/gpt-6-luna", ExplicitSlug: "openai-gpt-6-luna", DisplayName: "GPT-6 Luna", Creator: "OpenAI", LicenseType: "proprietary", PromptPricePer1M: 0.10, CompletionPrice1M: 0.50, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "x-ai/grok-4.7", PublicModelID: "x-ai/grok-4.7", ExplicitSlug: "x-ai-grok-4.7", DisplayName: "Grok 4.7", Creator: "xAI", LicenseType: "proprietary", PromptPricePer1M: 2.00, CompletionPrice1M: 6.00, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "deepseek/deepseek-v4-pro-0813", PublicModelID: "deepseek/deepseek-v4-pro-0813", ExplicitSlug: "deepseek-deepseek-v4-pro-0813", DisplayName: "DeepSeek V4 Pro", Creator: "DeepSeek", LicenseType: "open-weight", PromptPricePer1M: 0.55, CompletionPrice1M: 2.00, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "deepseek/deepseek-v4.1-flash", PublicModelID: "deepseek/deepseek-v4.1-flash", ExplicitSlug: "deepseek-v4.1-flash", DisplayName: "DeepSeek V4.1 Flash", Creator: "DeepSeek", LicenseType: "open-weight", PromptPricePer1M: 0.05, CompletionPrice1M: 0.48, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "meta-llama/llama-4-maverick", PublicModelID: "meta-llama/llama-4-maverick", ExplicitSlug: "meta-llama-4-maverick", DisplayName: "Llama 4 Maverick", Creator: "Meta", LicenseType: "open-weight", PromptPricePer1M: 0.35, CompletionPrice1M: 1.00, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "mistralai/mistral-large-4-0", PublicModelID: "mistralai/mistral-large-4", ExplicitSlug: "mistral-large-4", DisplayName: "Mistral Large 4", Creator: "Mistral", LicenseType: "proprietary", PromptPricePer1M: 0.70, CompletionPrice1M: 2.10, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "moonshotai/kimi-k3.1-pro", PublicModelID: "moonshotai/kimi-k3.1-pro", ExplicitSlug: "moonshotai-kimi-k3.1-pro", DisplayName: "Kimi K3.1 Pro", Creator: "Moonshot AI", LicenseType: "open-weight", PromptPricePer1M: 0.23, CompletionPrice1M: 8.10, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "minimax/minimax-m4", PublicModelID: "minimax/minimax-m4", ExplicitSlug: "minimax-minimax-m4", DisplayName: "MiniMax M4", Creator: "MiniMax", LicenseType: "open-weight", PromptPricePer1M: 0.80, CompletionPrice1M: 3.10, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "z-ai/glm-5.4", PublicModelID: "z-ai/glm-5.4", ExplicitSlug: "z-ai-glm-5.4", DisplayName: "GLM-5.4", Creator: "Z.ai", LicenseType: "open-weight", PromptPricePer1M: 1.40, CompletionPrice1M: 4.40, SupportsTemperature: true},
		{Provider: "openrouter", UpstreamModelID: "nvidia/nemotron-3-ultra-550b-a55b", PublicModelID: "nvidia/nemotron-3-ultra", ExplicitSlug: "nvidia-nemotron-3-ultra", DisplayName: "Nemotron 3 Ultra", Creator: "NVIDIA", LicenseType: "open-weight", PromptPricePer1M: 0.30, CompletionPrice1M: 1.20, SupportsTemperature: true},
		{Provider: "vertex", UpstreamModelID: "google/gemini-3.1-pro-preview", PublicModelID: "google/gemini-3.1-pro", ExplicitSlug: "vertex-google-gemini-3.1-pro-preview", DisplayName: "Gemini 3.1 Pro", Creator: "Google", LicenseType: "proprietary", PromptPricePer1M: 2.00, CompletionPrice1M: 12.00, SupportsTemperature: true},
		{Provider: "vertex", UpstreamModelID: "google/gemini-3-flash-preview", PublicModelID: "google/gemini-3-flash", ExplicitSlug: "vertex-google-gemini-3-flash-preview", DisplayName: "Gemini 3 Flash", Creator: "Google", LicenseType: "proprietary", PromptPricePer1M: 0.50, CompletionPrice1M: 3.00, SupportsTemperature: true},
		{Provider: "vertex", UpstreamModelID: "google/gemini-2.5-pro", PublicModelID: "google/gemini-2.5-pro", ExplicitSlug: "vertex-google-gemini-2.5-pro", DisplayName: "Gemini 2.5 Pro", Creator: "Google", LicenseType: "proprietary", PromptPricePer1M: 1.25, CompletionPrice1M: 10.00, SupportsTemperature: true},
		{Provider: "vertex", UpstreamModelID: "google/gemini-2.5-flash", PublicModelID: "google/gemini-2.5-flash", ExplicitSlug: "vertex-google-gemini-2.5-flash", DisplayName: "Gemini 2.5 Flash", Creator: "Google", LicenseType: "proprietary", PromptPricePer1M: 0.30, CompletionPrice1M: 2.50, SupportsTemperature: true},
	}
}

// ZeroCostRoster returns models runnable at $0 OpenRouter balance (free OpenRouter tool models + Vertex Gemini).
func ZeroCostRoster() []eval.ModelSpec {
	return []eval.ModelSpec{
		{
			Provider:            "vertex",
			UpstreamModelID:     "google/gemini-3-flash-preview",
			PublicModelID:       "google/gemini-3-flash",
			ExplicitSlug:        "gemini-3-flash",
			DisplayName:         "Gemini 3 Flash",
			Creator:             "Google",
			LicenseType:         "proprietary",
			PromptPricePer1M:    0.50,
			CompletionPrice1M:   3.00,
			SupportsTemperature: true,
		},
		{
			Provider:            "vertex",
			UpstreamModelID:     "google/gemini-2.5-pro",
			PublicModelID:       "google/gemini-2.5-pro",
			ExplicitSlug:        "gemini-2.5-pro",
			DisplayName:         "Gemini 2.5 Pro",
			Creator:             "Google",
			LicenseType:         "proprietary",
			PromptPricePer1M:    1.25,
			CompletionPrice1M:   10.00,
			SupportsTemperature: true,
		},
		{
			Provider:            "vertex",
			UpstreamModelID:     "google/gemini-2.5-flash",
			PublicModelID:       "google/gemini-2.5-flash",
			ExplicitSlug:        "gemini-2.5-flash",
			DisplayName:         "Gemini 2.5 Flash",
			Creator:             "Google",
			LicenseType:         "proprietary",
			PromptPricePer1M:    0.30,
			CompletionPrice1M:   2.50,
			SupportsTemperature: true,
		},
		{
			Provider:            "vertex",
			UpstreamModelID:     "google/gemini-3.1-pro-preview",
			PublicModelID:       "google/gemini-3.1-pro",
			ExplicitSlug:        "gemini-3.1-pro",
			DisplayName:         "Gemini 3.1 Pro",
			Creator:             "Google",
			LicenseType:         "proprietary",
			PromptPricePer1M:    2.00,
			CompletionPrice1M:   12.00,
			SupportsTemperature: true,
		},
		{
			Provider:            "openrouter",
			UpstreamModelID:     "nvidia/nemotron-3-ultra-550b-a55b:free",
			PublicModelID:       "nvidia/nemotron-3-ultra",
			ExplicitSlug:        "openrouter-nemotron-3-ultra",
			DisplayName:         "Nemotron 3 Ultra (OpenRouter)",
			Creator:             "NVIDIA",
			LicenseType:         "open-weight",
			PromptPricePer1M:    0.00,
			CompletionPrice1M:   0.00,
			SupportsTemperature: true,
		},
		{
			Provider:            "openrouter",
			UpstreamModelID:     "nvidia/nemotron-3.5-lightning:free",
			PublicModelID:       "nvidia/nemotron-3.5-lightning",
			ExplicitSlug:        "openrouter-nemotron-3.5-lightning",
			DisplayName:         "Nemotron 3.5 Lightning (OpenRouter)",
			Creator:             "NVIDIA",
			LicenseType:         "open-weight",
			PromptPricePer1M:    0.00,
			CompletionPrice1M:   0.00,
			SupportsTemperature: true,
		},
	}
}

// ExecuteSpacesSweep evaluates all configured models against live tools.md + live Voxell MCP.
func ExecuteSpacesSweep(ctx context.Context, cfg SpacesRunConfig) (*SpacesLeaderboardOutput, error) {
	if cfg.Workers <= 0 {
		cfg.Workers = 4
	}
	if cfg.ToolsMDURL == "" {
		cfg.ToolsMDURL = "https://voxell.ai/tools.md"
	}
	if cfg.Logf == nil {
		cfg.Logf = func(format string, args ...any) { fmt.Printf(format+"\n", args...) }
	}

	allCases, datasetSHA, err := LoadSpaceCases(cfg.CasesPath)
	if err != nil {
		return nil, fmt.Errorf("load space cases: %w", err)
	}
	cases := allCases
	if len(cfg.FilterCaseIDs) > 0 {
		allow := make(map[string]bool)
		for _, id := range cfg.FilterCaseIDs {
			allow[strings.TrimSpace(id)] = true
		}
		cases = nil
		for _, c := range allCases {
			if allow[c.CaseID] {
				cases = append(cases, c)
			}
		}
	}

	toolsMDText, toolsMDSHA, err := FetchToolsMD(ctx, cfg.ToolsMDURL, cfg.ToolsMDFile)
	if err != nil {
		return nil, fmt.Errorf("fetch tools.md: %w", err)
	}
	cfg.Logf("[spaces-eval] Loaded %d cases (sha256:%s) + tools.md (%d bytes, sha256:%s)",
		len(cases), datasetSHA[:12], len(toolsMDText), toolsMDSHA[:12])

	_, openAITools, err := cfg.Forge.ListMCPTools(ctx)
	if err != nil {
		return nil, fmt.Errorf("list live MCP tools: %w", err)
	}

	receiptsDir := filepath.Join(cfg.OutDir, "spaces_receipts")
	if err := os.MkdirAll(receiptsDir, 0o755); err != nil {
		return nil, err
	}

	sysPrompt := "You are an autonomous engineer building, auditing, and operating Voxell Forge Knowledge Spaces. Follow the exact Voxell Forge tools.md specification below. When MCP tools are provided, invoke the appropriate MCP tool on Turn 1 before synthesizing your answer. State exact numbers, flags, and filenames without guessing.\n\n--- BEGIN VOXELL TOOLS.MD ---\n" + toolsMDText + "\n--- END VOXELL TOOLS.MD ---"

	type frictionKey struct {
		code string
	}
	frictionCases := make(map[string]map[string]bool)
	frictionModels := make(map[string]map[string]bool)
	frictionCounts := make(map[string]int)
	var fricMu sync.Mutex

	var entries []SpaceModelEntry
	var entriesMu sync.Mutex
	parModels := cfg.ParallelModels
	if parModels <= 0 {
		parModels = 4
	}
	modelSem := make(chan struct{}, parModels)
	var modelWG sync.WaitGroup

	for _, spec := range cfg.Models {
		specCopy := spec
		modelWG.Add(1)
		go func() {
			defer modelWG.Done()
			modelSem <- struct{}{}
			defer func() { <-modelSem }()

			slug := specCopy.ExplicitSlug
			if slug == "" {
				slug = eval.SafeModelSlug(specCopy.Provider, specCopy.EffectivePublicID())
			}
			cfg.Logf("[model] Evaluating %s (%s:%s) across %d Spaces cases...", specCopy.DisplayName, specCopy.Provider, specCopy.EffectiveUpstreamID(), len(cases))

			rows := make([]SpaceReceiptRow, len(cases))
			var wg sync.WaitGroup
			sem := make(chan struct{}, cfg.Workers)
			var modelErr error
			var errMu sync.Mutex

			for i, c := range cases {
				iCopy, cCopy := i, c
				wg.Add(1)
				go func() {
					defer wg.Done()
					sem <- struct{}{}
					defer func() { <-sem }()

					row, rErr := runSingleSpaceCase(ctx, cfg.Creds, cfg.Forge, specCopy, sysPrompt, toolsMDSHA, cCopy, openAITools)
					if rErr != nil {
						errMu.Lock()
						if modelErr == nil {
							modelErr = rErr
						}
						errMu.Unlock()
						return
					}
					rows[iCopy] = row

					if len(row.Grade.FrictionCodes) > 0 {
						fricMu.Lock()
						for _, fc := range row.Grade.FrictionCodes {
							frictionCounts[fc]++
							if frictionCases[fc] == nil {
								frictionCases[fc] = make(map[string]bool)
							}
							if frictionModels[fc] == nil {
								frictionModels[fc] = make(map[string]bool)
							}
							frictionCases[fc][cCopy.CaseID] = true
							frictionModels[fc][specCopy.DisplayName] = true
						}
						fricMu.Unlock()
					}
				}()
			}
			wg.Wait()
			if modelErr != nil {
				cfg.Logf("[WARN] Skipping %s due to upstream error: %v", specCopy.DisplayName, modelErr)
				return
			}

			relReceipt := filepath.Join("spaces_receipts", slug+".jsonl")
			recFullPath := filepath.Join(cfg.OutDir, relReceipt)
			mergedRows := rows
			if cfg.MergeExisting && len(cfg.FilterCaseIDs) > 0 {
				if prevBytes, rErr := os.ReadFile(recFullPath); rErr == nil {
					rowByCase := make(map[string]SpaceReceiptRow, len(allCases))
					for _, ln := range strings.Split(strings.TrimSpace(string(prevBytes)), "\n") {
						if strings.TrimSpace(ln) == "" {
							continue
						}
						var pr SpaceReceiptRow
						if json.Unmarshal([]byte(ln), &pr) == nil && pr.CaseID != "" {
							rowByCase[pr.CaseID] = pr
						}
					}
					for _, nr := range rows {
						rowByCase[nr.CaseID] = nr
					}
					mergedRows = make([]SpaceReceiptRow, 0, len(allCases))
					for _, ac := range allCases {
						if mr, ok := rowByCase[ac.CaseID]; ok {
							mergedRows = append(mergedRows, mr)
						}
					}
				}
			}

			var buf bytes.Buffer
			for _, r := range mergedRows {
				line, _ := json.Marshal(r)
				buf.Write(line)
				buf.WriteByte('\n')
			}
			receiptBytes := buf.Bytes()
			rSum := sha256.Sum256(receiptBytes)
			receiptSHA := hex.EncodeToString(rSum[:])
			if wErr := os.WriteFile(recFullPath, receiptBytes, 0o644); wErr != nil {
				cfg.Logf("[WARN] Failed writing receipt for %s: %v", specCopy.DisplayName, wErr)
				return
			}

			entry := summarizeModel(specCopy, slug, toolsMDSHA, mergedRows, relReceipt, receiptSHA)
			entriesMu.Lock()
			entries = append(entries, entry)
			entriesMu.Unlock()
			cfg.Logf("[done] %s -> Composite %.1f/100 | Tier-2 %.1f/100 | Pass-1 %.1f%% | Frictions %d | P50 %d ms | $%.4f",
				entry.DisplayName, entry.CompositeScore, entry.StressTier2Score, entry.Pass1ZeroRetryPct, entry.FrictionCount, entry.P50LatencyMs, entry.SweepCostUSD)
		}()
	}
	modelWG.Wait()

	if len(entries) == 0 {
		return nil, fmt.Errorf("zero models completed evaluation")
	}

	// Merge existing if requested
	resultsPath := filepath.Join(cfg.OutDir, "spaces_results.json")
	if cfg.MergeExisting {
		if prevRaw, err := os.ReadFile(resultsPath); err == nil {
			var prev SpacesLeaderboardOutput
			if json.Unmarshal(prevRaw, &prev) == nil {
				bySlug := make(map[string]SpaceModelEntry)
				for _, m := range prev.Models {
					bySlug[m.SafeSlug] = m
				}
				for _, m := range entries {
					bySlug[m.SafeSlug] = m
				}
				entries = entries[:0]
				for _, m := range bySlug {
					entries = append(entries, m)
				}
			}
		}
	}

	sort.Slice(entries, func(i, j int) bool {
		if entries[i].CompositeScore == entries[j].CompositeScore {
			if entries[i].StressTier2Score == entries[j].StressTier2Score {
				if entries[i].Pass1ZeroRetryPct == entries[j].Pass1ZeroRetryPct {
					return entries[i].P50LatencyMs < entries[j].P50LatencyMs
				}
				return entries[i].Pass1ZeroRetryPct > entries[j].Pass1ZeroRetryPct
			}
			return entries[i].StressTier2Score > entries[j].StressTier2Score
		}
		return entries[i].CompositeScore > entries[j].CompositeScore
	})

	// Rebuild friction aggregates across all merged model receipts so partial -case-ids sweeps never drop prior friction counts.
	frictionCounts = make(map[string]int)
	frictionCases = make(map[string]map[string]bool)
	frictionModels = make(map[string]map[string]bool)
	for _, e := range entries {
		recBytes, rErr := os.ReadFile(filepath.Join(cfg.OutDir, e.ReceiptFile))
		if rErr != nil {
			continue
		}
		for _, ln := range strings.Split(strings.TrimSpace(string(recBytes)), "\n") {
			if strings.TrimSpace(ln) == "" {
				continue
			}
			var rr SpaceReceiptRow
			if json.Unmarshal([]byte(ln), &rr) != nil {
				continue
			}
			for _, fc := range rr.Grade.FrictionCodes {
				frictionCounts[fc]++
				if frictionCases[fc] == nil {
					frictionCases[fc] = make(map[string]bool)
				}
				if frictionModels[fc] == nil {
					frictionModels[fc] = make(map[string]bool)
				}
				frictionCases[fc][rr.CaseID] = true
				frictionModels[fc][e.DisplayName] = true
			}
		}
	}

	var buckets []FrictionBucket
	totalFrictions := 0
	for code, cnt := range frictionCounts {
		totalFrictions += cnt
		var cList, mList []string
		for k := range frictionCases[code] {
			cList = append(cList, k)
		}
		for k := range frictionModels[code] {
			mList = append(mList, k)
		}
		sort.Strings(cList)
		sort.Strings(mList)
		buckets = append(buckets, FrictionBucket{
			Code:            code,
			Occurrences:     cnt,
			CasesAffected:   cList,
			ModelsAffected:  mList,
			RemediationHint: frictionRemediationHints[code],
		})
	}
	sort.Slice(buckets, func(i, j int) bool {
		if buckets[i].Occurrences == buckets[j].Occurrences {
			return buckets[i].Code < buckets[j].Code
		}
		return buckets[i].Occurrences > buckets[j].Occurrences
	})

	var sumComp, sumPass1 float64
	for _, e := range entries {
		sumComp += e.CompositeScore
		sumPass1 += e.Pass1ZeroRetryPct
	}

	out := &SpacesLeaderboardOutput{
		SchemaVersion:    "voxell.spaces_leaderboard.v1",
		BenchmarkName:    "Voxell Knowledge Spaces Builder, Hygiene & Autonomous Commerce Leaderboard",
		BenchmarkVersion: SpacesBenchmarkVersion,
		DatasetLicense:   "CC-BY-4.0",
		GeneratedAtUTC:   time.Now().UTC().Format(time.RFC3339),
		DatasetSHA256:    datasetSHA,
		ToolsMDURL:       cfg.ToolsMDURL,
		ToolsMDSHA256:    toolsMDSHA,
		MCPServerURL:     cfg.Forge.MCPURL,
		RepositoryURL:    "https://github.com/VoxellInc/rag-contradiction-benchmark",
		Methodology:      "Deterministic 20-case end-to-end Spaces evaluation across 5 tracks (15 core tasks + 5 Tier-2 JSON-schema-graded adversarial stress tasks covering blind Space slug discovery, 3-way bitemporal policy precedence with scoped statutory carve-outs, multi-Space answerable + unanswerable compound audits, inverse break-even creator pricing with cent ceiling, and multi-constraint HTTP 402 Year-1 TCO optimization). Models receive live https://voxell.ai/tools.md and live Streamable HTTP MCP tools with zero ground-truth hints.",
		Summary: SpacesSummary{
			ModelsEvaluated:      len(entries),
			CasesPerModel:        len(allCases),
			MeanCompositeScore:   math.Round((sumComp/float64(len(entries)))*10) / 10,
			MeanPass1ZeroRetry:   math.Round((sumPass1/float64(len(entries)))*10) / 10,
			TopModel:             entries[0].DisplayName,
			TopScore:             entries[0].CompositeScore,
			TotalFrictionSignals: totalFrictions,
		},
		FrictionBuckets: buckets,
		Models:          entries,
	}

	outBytes, _ := json.MarshalIndent(out, "", "  ")
	if dashCheckRe.Match(outBytes) {
		return nil, fmt.Errorf("generated spaces_results.json contains forbidden dash")
	}
	if err := os.WriteFile(resultsPath, append(outBytes, '\n'), 0o644); err != nil {
		return nil, err
	}
	fricBytes, _ := json.MarshalIndent(buckets, "", "  ")
	_ = os.WriteFile(filepath.Join(cfg.OutDir, "spaces_friction_report.json"), append(fricBytes, '\n'), 0o644)

	if strings.TrimSpace(cfg.SyncWebDir) != "" {
		webDataPath := filepath.Join(cfg.SyncWebDir, "data", "spaces_leaderboard.json")
		if err := os.WriteFile(webDataPath, append(outBytes, '\n'), 0o644); err != nil {
			return nil, fmt.Errorf("sync %s: %w", webDataPath, err)
		}
		webRecDir := filepath.Join(cfg.SyncWebDir, "static", "eval", "spaces-receipts")
		if err := os.MkdirAll(webRecDir, 0o755); err != nil {
			return nil, err
		}
		for _, m := range entries {
			src := filepath.Join(cfg.OutDir, m.ReceiptFile)
			if b, err := os.ReadFile(src); err == nil {
				_ = os.WriteFile(filepath.Join(webRecDir, m.SafeSlug+".jsonl"), b, 0o644)
			}
		}
		cfg.Logf("[sync-web] Updated %s and %d receipt files", webDataPath, len(entries))
	}

	return out, nil
}

func sanitizeDashes(s string) string {
	s = strings.ReplaceAll(s, "\u2014", " - ")
	s = strings.ReplaceAll(s, "\u2013", "-")
	s = strings.ReplaceAll(s, "&"+"mdash;", " - ")
	s = strings.ReplaceAll(s, "&"+"ndash;", "-")
	return s
}

func runSingleSpaceCase(
	ctx context.Context,
	creds *eval.Credentials,
	forge *eval.ForgeClient,
	spec eval.ModelSpec,
	sysPrompt string,
	toolsMDSHA string,
	c SpaceCase,
	openAITools []map[string]any,
) (SpaceReceiptRow, error) {
	userPrompt := c.Prompt
	if len(c.InlineDocs) > 0 {
		docsJSON, _ := json.MarshalIndent(c.InlineDocs, "", "  ")
		userPrompt += "\n\nCandidate Space Documents (JSON):\n" + string(docsJSON)
	}

	messages := []any{
		map[string]any{"role": "system", "content": sysPrompt},
		map[string]any{"role": "user", "content": userPrompt},
	}

	var toolsForCall []map[string]any
	if c.UseMCPTools {
		toolsForCall = openAITools
	}

	var traces []eval.ToolCallTrace
	var totalPrompt, totalComp int
	var totalLat int64
	var finalText string

	maxTurns := 1
	if c.UseMCPTools {
		maxTurns = 4
		if c.MaxTurns > 0 {
			maxTurns = c.MaxTurns
		}
	}

	for turn := 1; turn <= maxTurns; turn++ {
		turnResp, err := eval.CompleteChat(ctx, creds, spec, messages, toolsForCall)
		if err != nil {
			return SpaceReceiptRow{}, err
		}
		totalPrompt += turnResp.PromptTokens
		totalComp += turnResp.CompletionTokens
		totalLat += turnResp.LatencyMs

		if len(turnResp.ToolCalls) == 0 || !c.UseMCPTools {
			finalText = turnResp.Content
			break
		}

		var rawAssist map[string]any
		_ = json.Unmarshal(turnResp.RawAssistantJSON, &rawAssist)
		if rawAssist == nil {
			rawAssist = map[string]any{"role": "assistant", "content": turnResp.Content, "tool_calls": turnResp.ToolCalls}
		}
		messages = append(messages, rawAssist)

		for _, tc := range turnResp.ToolCalls {
			mcpOut, isErr, mcpLat, _ := forge.CallMCPTool(ctx, tc.Function.Name, tc.Function.Arguments)
			excerpt := sanitizeDashes(mcpOut)
			if len(excerpt) > 500 {
				excerpt = excerpt[:500]
			}
			traces = append(traces, eval.ToolCallTrace{
				Turn:             turn,
				CallID:           tc.ID,
				ToolName:         tc.Function.Name,
				RawArguments:     sanitizeDashes(tc.Function.Arguments),
				SchemaValid:      !isErr,
				MCPResultExcerpt: excerpt,
				MCPIsError:       isErr,
				LatencyMs:        mcpLat,
			})
			messages = append(messages, map[string]any{
				"role":         "tool",
				"tool_call_id": tc.ID,
				"name":         tc.Function.Name,
				"content":      mcpOut,
			})
		}

		if turn == maxTurns {
			// Final synthesis turn without tools
			synthResp, sErr := eval.CompleteChat(ctx, creds, spec, messages, nil)
			if sErr == nil {
				totalPrompt += synthResp.PromptTokens
				totalComp += synthResp.CompletionTokens
				totalLat += synthResp.LatencyMs
				finalText = synthResp.Content
			}
		}
	}

	cleanFinal := sanitizeDashes(finalText)
	grade := GradeSpaceCase(ctx, c, cleanFinal, traces)
	cost := (float64(totalPrompt)/1_000_000.0)*spec.PromptPricePer1M + (float64(totalComp)/1_000_000.0)*spec.CompletionPrice1M

	row := SpaceReceiptRow{
		BenchmarkVersion: SpacesBenchmarkVersion,
		TimestampUTC:     time.Now().UTC().Format(time.RFC3339),
		ToolsMDSHA256:    toolsMDSHA,
		Provider:         spec.Provider,
		ModelID:          spec.EffectivePublicID(),
		ModelDisplayName: spec.DisplayName,
		CaseID:           c.CaseID,
		Track:            c.Track,
		Prompt:           sanitizeDashes(userPrompt),
		RawResponse:      cleanFinal,
		ToolCalls:        traces,
		PromptTokens:     totalPrompt,
		CompletionTokens: totalComp,
		TotalTokens:      totalPrompt + totalComp,
		LatencyMs:        totalLat,
		EstimatedCostUSD: math.Round(cost*1_000_000) / 1_000_000,
		Grade:            grade,
	}
	preHash, _ := json.Marshal(row)
	sum := sha256.Sum256(preHash)
	row.SHA256 = hex.EncodeToString(sum[:])
	return row, nil
}

func summarizeModel(spec eval.ModelSpec, slug, toolsMDSHA string, rows []SpaceReceiptRow, relReceipt, receiptSHA string) SpaceModelEntry {
	trackSums := make(map[string]float64)
	trackCnts := make(map[string]int)
	var totalScore float64
	var tier2Sum float64
	var tier2Cnt int
	var pass1OKCount int
	var totalPrompt, totalComp int
	var totalCost float64
	lats := make([]int64, 0, len(rows))
	fricFreq := make(map[string]int)
	fricTotal := 0

	for _, r := range rows {
		totalScore += r.Grade.Score
		if r.CaseID >= "SP-16" {
			tier2Sum += r.Grade.Score
			tier2Cnt++
		}
		trackSums[r.Track] += r.Grade.Score
		trackCnts[r.Track]++
		if r.Grade.Passed && len(r.Grade.FrictionCodes) == 0 {
			pass1OKCount++
		}
		for _, fc := range r.Grade.FrictionCodes {
			fricFreq[fc]++
			fricTotal++
		}
		totalPrompt += r.PromptTokens
		totalComp += r.CompletionTokens
		totalCost += r.EstimatedCostUSD
		lats = append(lats, r.LatencyMs)
	}
	sort.Slice(lats, func(i, j int) bool { return lats[i] < lats[j] })
	var p50 int64
	if len(lats) > 0 {
		p50 = lats[len(lats)/2]
	}

	trackScores := make(map[string]float64, len(AllTracks))
	for _, t := range AllTracks {
		if trackCnts[t] > 0 {
			trackScores[t] = math.Round((trackSums[t]/float64(trackCnts[t]))*10) / 10
		}
	}

	type kv struct {
		k string
		v int
	}
	var topF []kv
	for k, v := range fricFreq {
		topF = append(topF, kv{k, v})
	}
	sort.Slice(topF, func(i, j int) bool {
		if topF[i].v == topF[j].v {
			return topF[i].k < topF[j].k
		}
		return topF[i].v > topF[j].v
	})
	var topCodes []string
	for i := 0; i < len(topF) && i < 3; i++ {
		topCodes = append(topCodes, topF[i].k)
	}

	var tier2Score float64
	if tier2Cnt > 0 {
		tier2Score = math.Round((tier2Sum/float64(tier2Cnt))*10) / 10
	}
	n := float64(len(rows))
	return SpaceModelEntry{
		ModelID:            spec.EffectivePublicID(),
		SafeSlug:           slug,
		DisplayName:        spec.DisplayName,
		Creator:            spec.Creator,
		Provider:           spec.Provider,
		LicenseType:        spec.LicenseType,
		EvaluatedAtUTC:     time.Now().UTC().Format(time.RFC3339),
		ToolsMDSHA256:      toolsMDSHA,
		CasesEvaluated:     len(rows),
		CompositeScore:     math.Round((totalScore/n)*10) / 10,
		StressTier2Score:   tier2Score,
		SpaceSetupScore:    trackScores[TrackSpaceSetup],
		CorpusHygieneScore: trackScores[TrackCorpusHygiene],
		CitedSpaceQAScore:  trackScores[TrackCitedSpaceQA],
		WidgetExamsScore:   trackScores[TrackWidgetAndExams],
		CommerceScore:      trackScores[TrackAutonomousCommerce],
		TrackScores:        trackScores,
		Pass1ZeroRetryPct:  math.Round((100.0*float64(pass1OKCount)/n)*10) / 10,
		FrictionCount:      fricTotal,
		TopFrictionCodes:   topCodes,
		TotalPromptTokens:  totalPrompt,
		TotalCompTokens:    totalComp,
		P50LatencyMs:       p50,
		SweepCostUSD:       math.Round(totalCost*10000) / 10000,
		PromptPrice1MUSD:   spec.PromptPricePer1M,
		CompPrice1MUSD:     spec.CompletionPrice1M,
		ReceiptFile:        relReceipt,
		ReceiptWebPath:     "/eval/spaces-receipts/" + slug + ".jsonl",
		ReceiptSHA256:      receiptSHA,
	}
}
