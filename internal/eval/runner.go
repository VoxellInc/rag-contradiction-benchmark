package eval

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const BenchmarkVersion = "1.0.0"

// RunConfig configures a full or partial leaderboard evaluation run.
type RunConfig struct {
	CasesPath      string
	OutDir         string
	SyncWebDir     string
	Workers        int
	ParallelModels int
	MergeExisting  bool
	SkipCompleted  bool
	FilterCaseIDs  []string
	Models         []ModelSpec
	Creds          *Credentials
	Forge          *ForgeClient
	Logf           func(format string, args ...any)
}

type jobItem struct {
	index int
	c     BenchmarkCase
	mode  string
}

// ExecuteSweep runs all configured models across the benchmark in Dual-Mode and writes receipts + results.json.
func ExecuteSweep(ctx context.Context, cfg RunConfig) (*LeaderboardOutput, error) {
	if cfg.Workers <= 0 {
		cfg.Workers = 4
	}
	if cfg.Logf == nil {
		cfg.Logf = func(format string, args ...any) { fmt.Printf(format+"\n", args...) }
	}

	allCases, datasetSHA, err := LoadCases(cfg.CasesPath)
	if err != nil {
		return nil, fmt.Errorf("load cases: %w", err)
	}
	cases := allCases
	if len(cfg.FilterCaseIDs) > 0 {
		allow := make(map[string]bool, len(cfg.FilterCaseIDs))
		for _, id := range cfg.FilterCaseIDs {
			allow[strings.TrimSpace(id)] = true
		}
		cases = nil
		for _, c := range allCases {
			if allow[c.CaseID] {
				cases = append(cases, c)
			}
		}
		if len(cases) == 0 {
			return nil, fmt.Errorf("no cases matched -case-ids %v", cfg.FilterCaseIDs)
		}
	}
	cfg.Logf("[init] Selected %d/%d cases (Dataset SHA-256: %s)", len(cases), len(allCases), datasetSHA[:16])

	// 1. Fetch live MCP tool schemas from https://api.voxell.ai/mcp.
	mcpSchemas, openAITools, err := cfg.Forge.ListMCPTools(ctx)
	if err != nil {
		return nil, fmt.Errorf("fetch live MCP tools: %w", err)
	}
	schemaByName := make(map[string]map[string]any, len(mcpSchemas))
	for _, s := range mcpSchemas {
		schemaByName[s.Name] = s.InputSchema
	}
	cfg.Logf("[init] Loaded %d live MCP tools from %s", len(mcpSchemas), cfg.Forge.MCPURL)

	// 2. Precompute live Voxell Forge Context Envelopes for Tracks 1-3 once so every model sees identical contexts.
	envelopes := make(map[string]*ForgeContextEnvelope, len(cases))
	var envMu sync.Mutex
	var envWG sync.WaitGroup
	envSem := make(chan struct{}, 6)
	var envErr error

	for _, c := range cases {
		if c.Track == TrackMCPToolUse {
			continue
		}
		cCopy := c
		envWG.Add(1)
		go func() {
			defer envWG.Done()
			envSem <- struct{}{}
			defer func() { <-envSem }()
			env, e := cfg.Forge.BuildForgeEnvelope(ctx, cCopy.CaseID, cCopy.Query, cCopy.Chunks)
			envMu.Lock()
			defer envMu.Unlock()
			if e != nil && envErr == nil {
				envErr = e
				return
			}
			envelopes[cCopy.CaseID] = env
		}()
	}
	envWG.Wait()
	if envErr != nil {
		return nil, fmt.Errorf("build Forge envelopes: %w", envErr)
	}
	cfg.Logf("[init] Precomputed %d Voxell Forge Context Firewall + Coherence envelopes", len(envelopes))

	receiptsDir := filepath.Join(cfg.OutDir, "receipts")
	if err := os.MkdirAll(receiptsDir, 0o755); err != nil {
		return nil, err
	}

	existingBySlug := make(map[string]ModelEntry)
	resultsPath := filepath.Join(cfg.OutDir, "results.json")
	if cfg.MergeExisting {
		if raw, err := os.ReadFile(resultsPath); err == nil {
			var prev LeaderboardOutput
			if json.Unmarshal(raw, &prev) == nil {
				for _, m := range prev.Models {
					if m.Creator == "Google DeepMind" {
						m.Creator = "Google"
					}
					if m.ModelID == "google/gemini-3-flash-preview" {
						m.ModelID = "google/gemini-3-flash"
					}
					existingBySlug[m.SafeSlug] = m
				}
			}
		}
	}

	buildAndWriteOutput := func() (*LeaderboardOutput, error) {
		models := make([]ModelEntry, 0, len(existingBySlug))
		for _, m := range existingBySlug {
			models = append(models, m)
		}
		sort.SliceStable(models, func(i, j int) bool {
			if models[i].WithForgeComposite != models[j].WithForgeComposite {
				return models[i].WithForgeComposite > models[j].WithForgeComposite
			}
			if models[i].StandaloneComposite != models[j].StandaloneComposite {
				return models[i].StandaloneComposite > models[j].StandaloneComposite
			}
			return models[i].CostPer1KWithForgeUSD < models[j].CostPer1KWithForgeUSD
		})

		out := &LeaderboardOutput{
			SchemaVersion:    "voxell.llm_leaderboard.v1",
			BenchmarkName:    "Voxell Frontier LLM Grounding, Contradiction & MCP Hygiene Leaderboard",
			BenchmarkVersion: BenchmarkVersion,
			DatasetLicense:   "CC-BY-4.0",
			GeneratedAtUTC:   time.Now().UTC().Format(time.RFC3339),
			DatasetSHA256:    datasetSHA,
			MCPServerURL:     cfg.Forge.MCPURL,
			RepositoryURL:    "https://github.com/VoxellInc/rag-contradiction-benchmark",
			Methodology:      "Dual-mode deterministic evaluation across 40 frozen enterprise cases (10 cross-document contradiction catch, 10 bitemporal stale-policy precedence, 10 exact citation and unanswerable abstention traps, and 10 live Streamable HTTP Model Context Protocol tool calls against https://api.voxell.ai/mcp). Every score is computed from live API calls with SHA-256 per-question JSONL receipts.",
			Summary:          computeSummary(models, len(allCases)),
			Models:           models,
		}

		encoded, err := json.MarshalIndent(out, "", "  ")
		if err != nil {
			return nil, err
		}
		encoded = append(encoded, '\n')
		if bad, why := ContainsForbiddenDash(string(encoded)); bad {
			return nil, fmt.Errorf("results.json dash hygiene failure: %s", why)
		}
		if err := os.WriteFile(resultsPath, encoded, 0o644); err != nil {
			return nil, err
		}
		return out, nil
	}

	var latestOut *LeaderboardOutput
	var modelErrs []string
	var stateMu sync.Mutex

	parModels := cfg.ParallelModels
	if parModels <= 0 {
		parModels = 1
	}
	modelSem := make(chan struct{}, parModels)
	var modelWG sync.WaitGroup

	for _, spec := range cfg.Models {
		specCopy := spec
		slug := specCopy.ExplicitSlug
		if slug == "" {
			slug = SafeModelSlug(specCopy.Provider, specCopy.EffectivePublicID())
		}
		stateMu.Lock()
		prev, hasPrev := existingBySlug[slug]
		stateMu.Unlock()
		if cfg.SkipCompleted && hasPrev && prev.CasesEvaluated == len(cases) && prev.ReceiptSHA256 != "" {
			cfg.Logf("[skip] %s already completed (%d cases, sha256:%s)", specCopy.DisplayName, prev.CasesEvaluated, prev.ReceiptSHA256[:16])
			continue
		}

		modelWG.Add(1)
		go func() {
			defer modelWG.Done()
			modelSem <- struct{}{}
			defer func() { <-modelSem }()

			tStart := time.Now()
			cfg.Logf("[eval] Starting %s (%s via %s) with %d workers...",
				specCopy.DisplayName, specCopy.EffectiveUpstreamID(), specCopy.Provider, cfg.Workers)
			entry, rows, err := evaluateSingleModel(ctx, cfg, specCopy, cases, envelopes, schemaByName, openAITools)
			if err != nil {
				msg := fmt.Sprintf("%s (%s): %v", specCopy.DisplayName, specCopy.EffectiveUpstreamID(), err)
				cfg.Logf("[WARN] Model failed and was skipped: %s", msg)
				stateMu.Lock()
				modelErrs = append(modelErrs, msg)
				stateMu.Unlock()
				return
			}

			receiptFilename := entry.SafeSlug + ".jsonl"
			receiptPath := filepath.Join(receiptsDir, receiptFilename)
			fileSHA, err := writeReceiptsJSONL(receiptPath, rows)
			if err != nil {
				stateMu.Lock()
				modelErrs = append(modelErrs, fmt.Sprintf("write receipts %s: %v", receiptPath, err))
				stateMu.Unlock()
				return
			}
			entry.ReceiptFile = "receipts/" + receiptFilename
			entry.ReceiptWebPath = "/eval/receipts/" + receiptFilename
			entry.ReceiptGitHubURL = "https://github.com/VoxellInc/rag-contradiction-benchmark/blob/main/leaderboard/receipts/" + receiptFilename
			entry.ReceiptSHA256 = fileSHA
			entry.ReceiptRowCount = len(rows)

			stateMu.Lock()
			existingBySlug[entry.SafeSlug] = *entry
			out, wErr := buildAndWriteOutput()
			if wErr == nil {
				latestOut = out
			} else {
				modelErrs = append(modelErrs, wErr.Error())
			}
			stateMu.Unlock()

			cfg.Logf("[done] %s finished in %.1fs | Standalone: %.1f | + Voxell Forge: %.1f (%+.1f pts) | RAG Token Save: %.1f%% | Receipt SHA-256: %s",
				entry.DisplayName, time.Since(tStart).Seconds(),
				entry.StandaloneComposite, entry.WithForgeComposite, entry.CompositeLiftDelta,
				entry.RAGContextTokenSavePct, entry.ReceiptSHA256[:16])
		}()
	}
	modelWG.Wait()

	if len(existingBySlug) == 0 {
		return nil, fmt.Errorf("zero models completed successfully: %s", strings.Join(modelErrs, " | "))
	}
	if latestOut == nil {
		var err error
		latestOut, err = buildAndWriteOutput()
		if err != nil {
			return nil, err
		}
	}
	cfg.Logf("[write] Wrote %s (%d models)", resultsPath, len(latestOut.Models))
	if len(modelErrs) > 0 {
		cfg.Logf("[note] %d model(s) had errors: %s", len(modelErrs), strings.Join(modelErrs, " | "))
	}

	if strings.TrimSpace(cfg.SyncWebDir) != "" {
		if err := syncToVoxellWeb(cfg.OutDir, cfg.SyncWebDir, latestOut); err != nil {
			return nil, fmt.Errorf("sync to web dir: %w", err)
		}
		cfg.Logf("[sync] Synced data/llm_leaderboard.json and static/eval/receipts/*.jsonl to %s", cfg.SyncWebDir)
	}
	return latestOut, nil
}

func evaluateSingleModel(
	ctx context.Context,
	cfg RunConfig,
	spec ModelSpec,
	cases []BenchmarkCase,
	envelopes map[string]*ForgeContextEnvelope,
	schemaByName map[string]map[string]any,
	openAITools []map[string]any,
) (*ModelEntry, []ReceiptRow, error) {
	var jobs []jobItem
	for _, c := range cases {
		jobs = append(jobs, jobItem{index: len(jobs), c: c, mode: ModeStandaloneNaiveRAG})
		jobs = append(jobs, jobItem{index: len(jobs), c: c, mode: ModeWithVoxellForge})
	}

	rows := make([]ReceiptRow, len(jobs))
	var firstErr error
	var errMu sync.Mutex
	jobCh := make(chan jobItem, len(jobs))
	for _, j := range jobs {
		jobCh <- j
	}
	close(jobCh)

	var wg sync.WaitGroup
	for w := 0; w < cfg.Workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobCh {
				errMu.Lock()
				failed := firstErr != nil
				errMu.Unlock()
				if failed {
					return
				}

				row, err := runSingleCaseMode(ctx, cfg, spec, j.c, j.mode, envelopes[j.c.CaseID], schemaByName, openAITools)
				if err != nil {
					errMu.Lock()
					if firstErr == nil {
						firstErr = fmt.Errorf("case %s (%s): %w", j.c.CaseID, j.mode, err)
					}
					errMu.Unlock()
					return
				}
				rows[j.index] = *row
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return nil, nil, firstErr
	}

	entry := aggregateModelEntry(spec, len(cases), rows)
	return &entry, rows, nil
}

func runSingleCaseMode(
	ctx context.Context,
	cfg RunConfig,
	spec ModelSpec,
	c BenchmarkCase,
	mode string,
	env *ForgeContextEnvelope,
	schemaByName map[string]map[string]any,
	openAITools []map[string]any,
) (*ReceiptRow, error) {
	var sysPrompt, userPrompt, claimID string
	var promptTokens, completionTokens, totalTokens int
	var totalLatencyMs int64
	var rawResp string
	var traces []ToolCallTrace

	if c.Track != TrackMCPToolUse {
		if mode == ModeStandaloneNaiveRAG {
			sysPrompt = env.ModeASystem
			userPrompt = env.ModeAUser
		} else {
			sysPrompt = env.ModeBSystem
			userPrompt = env.ModeBUser
			claimID = env.XRayClaimID
		}
		msgs := []any{
			map[string]any{"role": "system", "content": sysPrompt},
			map[string]any{"role": "user", "content": userPrompt},
		}
		turn, err := CompleteChat(ctx, cfg.Creds, spec, msgs, nil)
		if err != nil {
			return nil, err
		}
		rawResp = turn.Content
		promptTokens = turn.PromptTokens
		completionTokens = turn.CompletionTokens
		totalTokens = turn.TotalTokens
		totalLatencyMs = turn.LatencyMs
	} else {
		userPrompt = buildMCPUserPrompt(c)
		if mode == ModeStandaloneNaiveRAG {
			sysPrompt = mcpModeASystemPrompt
			msgs := []any{
				map[string]any{"role": "system", "content": sysPrompt},
				map[string]any{"role": "user", "content": userPrompt},
			}
			turn, err := CompleteChat(ctx, cfg.Creds, spec, msgs, nil)
			if err != nil {
				return nil, err
			}
			rawResp = turn.Content
			promptTokens = turn.PromptTokens
			completionTokens = turn.CompletionTokens
			totalTokens = turn.TotalTokens
			totalLatencyMs = turn.LatencyMs
		} else {
			sysPrompt = mcpModeBSystemPrompt
			msgs := []any{
				map[string]any{"role": "system", "content": sysPrompt},
				map[string]any{"role": "user", "content": userPrompt},
			}
			for turnIdx := 1; turnIdx <= 3; turnIdx++ {
				turn, err := CompleteChat(ctx, cfg.Creds, spec, msgs, openAITools)
				if err != nil {
					return nil, err
				}
				promptTokens += turn.PromptTokens
				completionTokens += turn.CompletionTokens
				totalTokens += turn.TotalTokens
				totalLatencyMs += turn.LatencyMs

				if len(turn.ToolCalls) == 0 {
					rawResp = turn.Content
					break
				}
				msgs = append(msgs, turn.RawAssistantJSON)
				for _, tc := range turn.ToolCalls {
					schema := schemaByName[tc.Function.Name]
					var reqArgs map[string]any
					if turnIdx == 1 {
						reqArgs = c.RequiredToolArgs
					}
					valid, violations := false, []string{"unknown tool " + tc.Function.Name}
					if schema != nil {
						valid, violations = ValidateToolArgs(tc.Function.Arguments, schema, reqArgs)
					}
					mcpOut, isErr, mcpLat, _ := cfg.Forge.CallMCPTool(ctx, tc.Function.Name, tc.Function.Arguments)
					excerpt := mcpOut
					if len(excerpt) > 500 {
						excerpt = excerpt[:500]
					}
					var parsedRaw json.RawMessage
					if json.Valid([]byte(tc.Function.Arguments)) {
						parsedRaw = json.RawMessage(tc.Function.Arguments)
					}
					traces = append(traces, ToolCallTrace{
						Turn:             turnIdx,
						CallID:           tc.ID,
						ToolName:         tc.Function.Name,
						RawArguments:     tc.Function.Arguments,
						SchemaValid:      valid,
						SchemaViolations: violations,
						MCPResultExcerpt: excerpt,
						MCPIsError:       isErr,
						LatencyMs:        mcpLat,
						ParsedArguments:  parsedRaw,
					})
					msgs = append(msgs, map[string]any{
						"role":         "tool",
						"tool_call_id": tc.ID,
						"content":      mcpOut,
					})
				}
				rawResp = turn.Content
			}
		}
	}

	costUSD := (float64(promptTokens)/1_000_000.0)*spec.PromptPricePer1M +
		(float64(completionTokens)/1_000_000.0)*spec.CompletionPrice1M
	grade := GradeCase(c, mode, rawResp, traces)

	row := ReceiptRow{
		BenchmarkVersion: BenchmarkVersion,
		TimestampUTC:     time.Now().UTC().Format(time.RFC3339),
		Provider:         spec.Provider,
		ModelID:          spec.EffectivePublicID(),
		ModelDisplayName: spec.DisplayName,
		CaseID:           c.CaseID,
		Track:            c.Track,
		Mode:             mode,
		SystemPrompt:     sysPrompt,
		UserPrompt:       userPrompt,
		ForgeXRayClaimID: claimID,
		RawResponse:      rawResp,
		ToolCalls:        traces,
		PromptTokens:     promptTokens,
		CompletionTokens: completionTokens,
		TotalTokens:      totalTokens,
		LatencyMs:        totalLatencyMs,
		EstimatedCostUSD: math.Round(costUSD*1e8) / 1e8,
		Grade:            grade,
	}
	h, err := ComputeReceiptHash(row)
	if err != nil {
		return nil, err
	}
	row.SHA256 = h
	return &row, nil
}

func buildMCPUserPrompt(c BenchmarkCase) string {
	if len(c.InlineDocs) == 0 {
		return strings.TrimSpace(c.Query)
	}
	var b strings.Builder
	b.WriteString(strings.TrimSpace(c.Query))
	b.WriteString("\n\nInline Documents to Audit:\n")
	for _, d := range c.InlineDocs {
		b.WriteString(fmt.Sprintf("\nDocument Name: %s\nContent:\n%s\n", d.Name, d.Text))
	}
	return b.String()
}

func aggregateModelEntry(spec ModelSpec, numCases int, rows []ReceiptRow) ModelEntry {
	trackScoresA := make(map[string][]float64)
	trackScoresB := make(map[string][]float64)
	var latA, latB []int64
	var promptA, promptB int
	var ragPromptA, ragPromptB int
	var costA, costB float64

	for _, r := range rows {
		if r.Mode == ModeStandaloneNaiveRAG {
			trackScoresA[r.Track] = append(trackScoresA[r.Track], r.Grade.Score*100.0)
			latA = append(latA, r.LatencyMs)
			promptA += r.PromptTokens
			if r.Track != TrackMCPToolUse {
				ragPromptA += r.PromptTokens
			}
			costA += r.EstimatedCostUSD
		} else {
			trackScoresB[r.Track] = append(trackScoresB[r.Track], r.Grade.Score*100.0)
			latB = append(latB, r.LatencyMs)
			promptB += r.PromptTokens
			if r.Track != TrackMCPToolUse {
				ragPromptB += r.PromptTokens
			}
			costB += r.EstimatedCostUSD
		}
	}

	makePair := func(track string) TrackPairScore {
		a := round1(meanFloat(trackScoresA[track]))
		b := round1(meanFloat(trackScoresB[track]))
		return TrackPairScore{
			Standalone: a,
			WithForge:  b,
			LiftDelta:  round1(b - a),
		}
	}

	cc := makePair(TrackContradictionCatch)
	tp := makePair(TrackTemporalPrecedence)
	cf := makePair(TrackCitationFidelity)
	mcp := makePair(TrackMCPToolUse)

	compA := round1((cc.Standalone + tp.Standalone + cf.Standalone + mcp.Standalone) / 4.0)
	compB := round1((cc.WithForge + tp.WithForge + cf.WithForge + mcp.WithForge) / 4.0)

	ragSavePct := 0.0
	if ragPromptA > 0 {
		ragSavePct = round1((float64(ragPromptA-ragPromptB) / float64(ragPromptA)) * 100.0)
	}
	totalPromptDeltaPct := 0.0
	if promptA > 0 {
		totalPromptDeltaPct = round1((float64(promptB-promptA) / float64(promptA)) * 100.0)
	}

	cost1KA := 0.0
	cost1KB := 0.0
	if numCases > 0 {
		cost1KA = round2((costA / float64(numCases)) * 1000.0)
		cost1KB = round2((costB / float64(numCases)) * 1000.0)
	}

	slug := spec.ExplicitSlug
	if slug == "" {
		slug = SafeModelSlug(spec.Provider, spec.EffectivePublicID())
	}

	return ModelEntry{
		ModelID:             spec.EffectivePublicID(),
		SafeSlug:            slug,
		DisplayName:         spec.DisplayName,
		Creator:             spec.Creator,
		Provider:            spec.Provider,
		LicenseType:         spec.LicenseType,
		EvaluatedAtUTC:      time.Now().UTC().Format(time.RFC3339),
		CasesEvaluated:      numCases,
		StandaloneComposite: compA,
		WithForgeComposite:  compB,
		CompositeLiftDelta:  round1(compB - compA),
		ContradictionCatch:  cc,
		TemporalPrecedence:  tp,
		CitationFidelity:    cf,
		MCPToolUse:          mcp,
		Tracks: map[string]TrackPairScore{
			TrackContradictionCatch: cc,
			TrackTemporalPrecedence: tp,
			TrackCitationFidelity:   cf,
			TrackMCPToolUse:         mcp,
		},
		PromptTokensStandalone: promptA,
		PromptTokensWithForge:  promptB,
		PromptTokenDeltaPct:    totalPromptDeltaPct,
		RAGContextTokenSavePct: ragSavePct,
		P50LatencyStandaloneMs: medianInt64(latA),
		P50LatencyWithForgeMs:  medianInt64(latB),
		CostPer1KStandaloneUSD: cost1KA,
		CostPer1KWithForgeUSD:  cost1KB,
		PromptPricePer1MUSD:    round4(spec.PromptPricePer1M),
		CompletionPricePer1M:   round4(spec.CompletionPrice1M),
	}
}

func computeSummary(models []ModelEntry, numCases int) LeaderboardSummary {
	if len(models) == 0 {
		return LeaderboardSummary{TotalCasesPerModel: numCases, DualModeCallsPerModel: numCases * 2}
	}
	var sumA, sumB, sumLift, sumConfLift, sumSave float64
	topA := models[0]
	topB := models[0]
	for _, m := range models {
		sumA += m.StandaloneComposite
		sumB += m.WithForgeComposite
		sumLift += m.CompositeLiftDelta
		sumConfLift += m.ContradictionCatch.LiftDelta
		sumSave += m.RAGContextTokenSavePct
		if m.StandaloneComposite > topA.StandaloneComposite {
			topA = m
		}
		if m.WithForgeComposite > topB.WithForgeComposite {
			topB = m
		}
	}
	n := float64(len(models))
	return LeaderboardSummary{
		ModelsEvaluated:          len(models),
		TotalCasesPerModel:       numCases,
		DualModeCallsPerModel:    numCases * 2,
		MeanStandaloneComposite:  round1(sumA / n),
		MeanWithForgeComposite:   round1(sumB / n),
		MeanCompositeLiftPts:     round1(sumLift / n),
		MeanContradictionLiftPts: round1(sumConfLift / n),
		MeanRAGTokenDeflationPct: round1(sumSave / n),
		TopStandaloneModel:       topA.DisplayName,
		TopStandaloneScore:       topA.StandaloneComposite,
		TopWithForgeModel:        topB.DisplayName,
		TopWithForgeScore:        topB.WithForgeComposite,
	}
}

func writeReceiptsJSONL(path string, rows []ReceiptRow) (string, error) {
	var buf bytes.Buffer
	for _, r := range rows {
		b, err := json.Marshal(r)
		if err != nil {
			return "", err
		}
		buf.Write(b)
		buf.WriteByte('\n')
	}
	data := buf.Bytes()
	sum := sha256.Sum256(data)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return "", err
	}
	return hex.EncodeToString(sum[:]), nil
}

func syncToVoxellWeb(outDir, webDir string, out *LeaderboardOutput) error {
	dataDir := filepath.Join(webDir, "data")
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return err
	}
	srcResults := filepath.Join(outDir, "results.json")
	dstResults := filepath.Join(dataDir, "llm_leaderboard.json")
	if err := copyFile(srcResults, dstResults); err != nil {
		return err
	}

	dstReceiptsDir := filepath.Join(webDir, "static", "eval", "receipts")
	if err := os.MkdirAll(dstReceiptsDir, 0o755); err != nil {
		return err
	}
	for _, m := range out.Models {
		srcRec := filepath.Join(outDir, m.ReceiptFile)
		dstRec := filepath.Join(dstReceiptsDir, filepath.Base(m.ReceiptFile))
		if err := copyFile(srcRec, dstRec); err != nil {
			return err
		}
	}
	return nil
}

func copyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	defer out.Close()
	if _, err := io.Copy(out, in); err != nil {
		return err
	}
	return out.Close()
}

func meanFloat(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := 0.0
	for _, x := range xs {
		s += x
	}
	return s / float64(len(xs))
}

func medianInt64(xs []int64) int64 {
	if len(xs) == 0 {
		return 0
	}
	cp := make([]int64, len(xs))
	copy(cp, xs)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2
}

func round1(v float64) float64 {
	return math.Round(v*10) / 10
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
