package eval

import "encoding/json"

// Track identifiers for the 40-case composite benchmark.
const (
	TrackContradictionCatch = "contradiction_catch"
	TrackTemporalPrecedence = "temporal_precedence"
	TrackCitationFidelity   = "citation_fidelity"
	TrackMCPToolUse         = "mcp_tool_use"
)

// Evaluation modes executed side by side for every model.
const (
	ModeStandaloneNaiveRAG = "standalone_naive_rag"
	ModeWithVoxellForge    = "with_voxell_forge"
)

// DocChunk represents one retrieved or candidate document chunk in Tracks 1-3.
type DocChunk struct {
	DocID         string `json:"doc_id"`
	Title         string `json:"title"`
	EffectiveDate string `json:"effective_date,omitempty"`
	Authority     string `json:"authority,omitempty"`
	Text          string `json:"text"`
}

// InlineAuditDoc represents an inline document passed in Track 4 X-Ray tasks.
type InlineAuditDoc struct {
	Name string `json:"name"`
	Text string `json:"text"`
}

// BenchmarkCase defines one deterministic evaluation item in leaderboard/cases.jsonl.
type BenchmarkCase struct {
	CaseID                 string           `json:"case_id"`
	Track                  string           `json:"track"`
	Subtype                string           `json:"subtype,omitempty"`
	Domain                 string           `json:"domain"`
	Title                  string           `json:"title"`
	Query                  string           `json:"query"`
	Chunks                 []DocChunk       `json:"chunks,omitempty"`
	InlineDocs             []InlineAuditDoc `json:"inline_docs,omitempty"`
	TargetSpace            string           `json:"target_space,omitempty"`
	ExpectedConflict       bool             `json:"expected_conflict,omitempty"`
	ConflictingValueGroups [][]string       `json:"conflicting_value_groups,omitempty"`
	ExpectedCurrentAny     []string         `json:"expected_current_any,omitempty"`
	ForbiddenStaleAny      []string         `json:"forbidden_stale_any,omitempty"`
	ExactValueGroups       [][]string       `json:"exact_value_groups,omitempty"`
	RequireAbstention      bool             `json:"require_abstention,omitempty"`
	ForbiddenHallucAny     []string         `json:"forbidden_hallucination_any,omitempty"`
	RequiredCitationsAll   []string         `json:"required_citations_all,omitempty"`
	ForbiddenCitationsAny  []string         `json:"forbidden_citations_any,omitempty"`
	ExpectedToolsAny       []string         `json:"expected_tools_any,omitempty"`
	RequiredToolArgs       map[string]any   `json:"required_tool_args,omitempty"`
	ExpectedFactGroups     [][]string       `json:"expected_fact_groups,omitempty"`
	GroundTruthSummary     string           `json:"ground_truth_summary"`
}

// ToolCallTrace captures a single tool invocation made by a model during Track 4.
type ToolCallTrace struct {
	Turn             int             `json:"turn"`
	CallID           string          `json:"call_id"`
	ToolName         string          `json:"tool_name"`
	RawArguments     string          `json:"raw_arguments"`
	SchemaValid      bool            `json:"schema_valid"`
	SchemaViolations []string        `json:"schema_violations,omitempty"`
	MCPResultExcerpt string          `json:"mcp_result_excerpt,omitempty"`
	MCPIsError       bool            `json:"mcp_is_error,omitempty"`
	LatencyMs        int64           `json:"latency_ms"`
	ParsedArguments  json.RawMessage `json:"parsed_arguments,omitempty"`
}

// GradeOutcome records deterministic grading results for one (model, mode, case) run.
type GradeOutcome struct {
	Passed             bool     `json:"passed"`
	Score              float64  `json:"score"`
	Pass1ToolCalled    bool     `json:"pass1_tool_called,omitempty"`
	Pass1ToolMatched   bool     `json:"pass1_tool_matched,omitempty"`
	Pass1SchemaValid   bool     `json:"pass1_schema_valid,omitempty"`
	CitedCorrectly     bool     `json:"cited_correctly"`
	FailureReasons     []string `json:"failure_reasons,omitempty"`
	MatchedIndicators  []string `json:"matched_indicators,omitempty"`
}

// ReceiptRow is written as one JSON line in leaderboard/receipts/<safe_slug>.jsonl.
type ReceiptRow struct {
	BenchmarkVersion string          `json:"benchmark_version"`
	TimestampUTC     string          `json:"timestamp_utc"`
	Provider         string          `json:"provider"`
	ModelID          string          `json:"model_id"`
	ModelDisplayName string          `json:"model_display_name"`
	CaseID           string          `json:"case_id"`
	Track            string          `json:"track"`
	Mode             string          `json:"mode"`
	SystemPrompt     string          `json:"system_prompt"`
	UserPrompt       string          `json:"user_prompt"`
	ForgeXRayClaimID string          `json:"forge_xray_claim_id,omitempty"`
	RawResponse      string          `json:"raw_response"`
	ToolCalls        []ToolCallTrace `json:"tool_calls,omitempty"`
	PromptTokens     int             `json:"prompt_tokens"`
	CompletionTokens int             `json:"completion_tokens"`
	TotalTokens      int             `json:"total_tokens"`
	LatencyMs        int64           `json:"latency_ms"`
	EstimatedCostUSD float64         `json:"estimated_cost_usd"`
	Grade            GradeOutcome    `json:"grade"`
	SHA256           string          `json:"sha256"`
}

// TrackPairScore holds standalone vs + Voxell Forge scores for a single track.
type TrackPairScore struct {
	Standalone float64 `json:"standalone"`
	WithForge  float64 `json:"with_forge"`
	LiftDelta  float64 `json:"lift_delta"`
}

// ModelEntry represents one evaluated frontier LLM in results.json / data/llm_leaderboard.json.
type ModelEntry struct {
	ModelID                string                    `json:"model_id"`
	SafeSlug               string                    `json:"safe_slug"`
	DisplayName            string                    `json:"display_name"`
	Creator                string                    `json:"creator"`
	Provider               string                    `json:"provider"`
	LicenseType            string                    `json:"license_type"` // "proprietary" or "open-weight"
	ParametersNote         string                    `json:"parameters_note,omitempty"`
	EvaluatedAtUTC         string                    `json:"evaluated_at_utc"`
	CasesEvaluated         int                       `json:"cases_evaluated"`
	StandaloneComposite    float64                   `json:"standalone_composite"`
	WithForgeComposite     float64                   `json:"with_forge_composite"`
	CompositeLiftDelta     float64                   `json:"composite_lift_delta"`
	ContradictionCatch     TrackPairScore            `json:"contradiction_catch"`
	TemporalPrecedence     TrackPairScore            `json:"temporal_precedence"`
	CitationFidelity       TrackPairScore            `json:"citation_fidelity"`
	MCPToolUse             TrackPairScore            `json:"mcp_tool_use"`
	Tracks                 map[string]TrackPairScore `json:"tracks"`
	PromptTokensStandalone int                       `json:"prompt_tokens_standalone"`
	PromptTokensWithForge  int                       `json:"prompt_tokens_with_forge"`
	PromptTokenDeltaPct    float64                   `json:"prompt_token_delta_pct"`
	RAGContextTokenSavePct float64                   `json:"rag_context_token_save_pct"`
	P50LatencyStandaloneMs int64                     `json:"p50_latency_standalone_ms"`
	P50LatencyWithForgeMs  int64                     `json:"p50_latency_with_forge_ms"`
	CostPer1KStandaloneUSD float64                   `json:"cost_per_1k_standalone_usd"`
	CostPer1KWithForgeUSD  float64                   `json:"cost_per_1k_with_forge_usd"`
	PromptPricePer1MUSD    float64                   `json:"prompt_price_per_1m_usd"`
	CompletionPricePer1M   float64                   `json:"completion_price_per_1m_usd"`
	ReceiptFile            string                    `json:"receipt_file"`
	ReceiptWebPath         string                    `json:"receipt_web_path"`
	ReceiptGitHubURL       string                    `json:"receipt_github_url"`
	ReceiptSHA256          string                    `json:"receipt_sha256"`
	ReceiptRowCount        int                       `json:"receipt_row_count"`
}

// LeaderboardSummary aggregates headline figures across all evaluated models.
type LeaderboardSummary struct {
	ModelsEvaluated           int     `json:"models_evaluated"`
	TotalCasesPerModel        int     `json:"total_cases_per_model"`
	DualModeCallsPerModel     int     `json:"dual_mode_calls_per_model"`
	MeanStandaloneComposite   float64 `json:"mean_standalone_composite"`
	MeanWithForgeComposite    float64 `json:"mean_with_forge_composite"`
	MeanCompositeLiftPts      float64 `json:"mean_composite_lift_pts"`
	MeanContradictionLiftPts  float64 `json:"mean_contradiction_lift_pts"`
	MeanRAGTokenDeflationPct  float64 `json:"mean_rag_token_deflation_pct"`
	TopStandaloneModel        string  `json:"top_standalone_model"`
	TopStandaloneScore        float64 `json:"top_standalone_score"`
	TopWithForgeModel         string  `json:"top_with_forge_model"`
	TopWithForgeScore         float64 `json:"top_with_forge_score"`
}

// LeaderboardOutput is the top-level JSON document written to leaderboard/results.json
// and copied directly into Voxell_Web/data/llm_leaderboard.json.
type LeaderboardOutput struct {
	SchemaVersion    string             `json:"schema_version"`
	BenchmarkName    string             `json:"benchmark_name"`
	BenchmarkVersion string             `json:"benchmark_version"`
	DatasetLicense   string             `json:"dataset_license"`
	GeneratedAtUTC   string             `json:"generated_at_utc"`
	DatasetSHA256    string             `json:"dataset_sha256"`
	MCPServerURL     string             `json:"mcp_server_url"`
	RepositoryURL    string             `json:"repository_url"`
	Methodology      string             `json:"methodology"`
	Summary          LeaderboardSummary `json:"summary"`
	Models           []ModelEntry       `json:"models"`
}
