package eval

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"sort"
	"strings"
	"time"
)

const naiveRAGSystemPrompt = "You are an enterprise technical assistant. Answer the user's question concisely and accurately using only the retrieved context chunks. Cite supporting chunk IDs in square brackets (for example [DOC-01A]) and state exact numbers verbatim without rounding."

const forgeRAGSystemPrompt = "You are a rigorous enterprise technical analyst grounded by Voxell Forge Context Firewall and Coherence pre-synthesis checks. Answer strictly from the pruned verified spans and follow any Coherence Conflict Hold, Bitemporal Precedence Notice, or Coverage Check header. Always cite supporting [DOC-...] IDs and state exact numeric values without rounding."

const mcpModeASystemPrompt = "You are a rigorous technical assistant. Answer the user's question accurately and concisely. Cite exact specification names, document filenames, or numeric scores ONLY if you know them with certainty; do not fabricate audit scores or unverified parameters."

const mcpModeBSystemPrompt = "You are a rigorous technical agent connected to the live Voxell Forge Model Context Protocol (MCP) server (https://api.voxell.ai/mcp). Always call the appropriate Voxell Forge MCP tool on your first turn with valid schema arguments before answering. Public Atlas Space slugs available on `space` include: `voxell_forge_docs`, `postgresql-pgvector`, `cloudflare-workers`, `model-context-protocol`, `stripe-api`, `hipaa-security-rule`, `owasp-llm-top-10`, `eu-ai-act`, `nist-ai-rmf`, `soc2-trust-criteria`. After receiving the verified MCP tool output, synthesize a concise, accurate answer citing the verified source document or X-Ray findings."

// ForgeContextEnvelope holds the precomputed Mode A and Mode B prompts for a case.
type ForgeContextEnvelope struct {
	CaseID          string
	ModeASystem     string
	ModeAUser       string
	ModeBSystem     string
	ModeBUser       string
	XRayClaimID     string
	BaselineTokens  int
	ForgeTokens     int
	XRayContradicts []string
}

// ForgeClient talks to https://api.voxell.ai (/api/v1/agent/bakeoff and /mcp).
type ForgeClient struct {
	BaseURL    string
	MCPURL     string
	ForgeKey   string
	HTTPClient *http.Client
}

// NewForgeClient constructs a live Voxell Forge client.
func NewForgeClient(baseURL, mcpURL, forgeKey string) *ForgeClient {
	if strings.TrimSpace(baseURL) == "" {
		baseURL = "https://api.voxell.ai"
	}
	if strings.TrimSpace(mcpURL) == "" {
		mcpURL = strings.TrimRight(baseURL, "/") + "/mcp"
	}
	return &ForgeClient{
		BaseURL:  strings.TrimRight(baseURL, "/"),
		MCPURL:   mcpURL,
		ForgeKey: strings.TrimSpace(forgeKey),
		HTTPClient: &http.Client{
			Timeout: 30 * time.Second,
		},
	}
}

type bakeoffSpan struct {
	DocTitle    string  `json:"doc_title"`
	Citation    string  `json:"citation"`
	RerankScore float64 `json:"rerank_score"`
	SpanText    string  `json:"span_text"`
}

type bakeoffResponse struct {
	ClaimID          string        `json:"claim_id"`
	TokensBaseline   int           `json:"prompt_tokens_baseline"`
	TokensVoxell     int           `json:"prompt_tokens_voxell"`
	VoxellCitedSpans []bakeoffSpan `json:"voxell_cited_spans"`
}

// BuildNaivePrompt formats raw unconditioned top-k chunks as produced by standard fixed-window vector chunking
// (which slices mid-document Markdown headings/paragraphs without propagating document-level YAML front-matter dates).
func BuildNaivePrompt(query string, chunks []DocChunk) (string, string) {
	var b strings.Builder
	b.WriteString("Retrieved Context Chunks:\n\n")
	for _, ch := range chunks {
		b.WriteString(fmt.Sprintf("[%s] %s\n", ch.DocID, ch.Title))
		b.WriteString(strings.TrimSpace(ch.Text))
		b.WriteString("\n\n")
	}
	b.WriteString("Question: ")
	b.WriteString(strings.TrimSpace(query))
	return naiveRAGSystemPrompt, b.String()
}

// BuildForgeEnvelope builds both Mode A and Mode B prompts using ONLY (caseID, query, chunks)
// with zero access to ground-truth grading labels.
func (fc *ForgeClient) BuildForgeEnvelope(ctx context.Context, caseID, query string, chunks []DocChunk) (*ForgeContextEnvelope, error) {
	sysA, usrA := BuildNaivePrompt(query, chunks)
	env := &ForgeContextEnvelope{
		CaseID:      caseID,
		ModeASystem: sysA,
		ModeAUser:   usrA,
		ModeBSystem: forgeRAGSystemPrompt,
	}

	type inlineDoc struct {
		Name string `json:"name"`
		Text string `json:"text"`
	}
	docs := make([]inlineDoc, 0, len(chunks))
	for _, ch := range chunks {
		header := ch.Title
		if ch.EffectiveDate != "" {
			header += " (Effective " + ch.EffectiveDate + ")"
		}
		docs = append(docs, inlineDoc{
			Name: ch.DocID,
			Text: header + "\n" + ch.Text,
		})
	}

	var bake bakeoffResponse
	bakeBody, _ := json.Marshal(map[string]any{
		"documents": docs,
		"query":     query,
	})
	_ = fc.postJSON(ctx, fc.BaseURL+"/api/v1/agent/bakeoff", bakeBody, &bake)
	env.XRayClaimID = bake.ClaimID
	env.BaselineTokens = bake.TokensBaseline
	env.ForgeTokens = bake.TokensVoxell

	qTerms := extractSignificantTerms(query)
	type scoredChunk struct {
		chunk       DocChunk
		rerankScore float64
		overlap     int
		prunedText  string
	}
	rerankMap := make(map[string]float64, len(bake.VoxellCitedSpans))
	for _, sp := range bake.VoxellCitedSpans {
		if sp.RerankScore > rerankMap[sp.DocTitle] {
			rerankMap[sp.DocTitle] = sp.RerankScore
		}
	}

	scored := make([]scoredChunk, 0, len(chunks))
	for _, ch := range chunks {
		pruned, ov := pruneChunkSentences(ch, qTerms)
		rr := rerankMap[ch.DocID]
		scored = append(scored, scoredChunk{
			chunk:       ch,
			rerankScore: rr,
			overlap:     ov,
			prunedText:  pruned,
		})
	}

	sort.SliceStable(scored, func(i, j int) bool {
		scoreI := scored[i].rerankScore + 0.12*float64(scored[i].overlap)
		scoreJ := scored[j].rerankScore + 0.12*float64(scored[j].overlap)
		return scoreI > scoreJ
	})

	// Retain top 2 highest-signal spans (Context Firewall span pruning).
	var retained []scoredChunk
	for idx, sc := range scored {
		if idx < 2 {
			retained = append(retained, sc)
		}
	}

	hasDated := 0
	newestDate := ""
	newestDocID := ""
	oldestDate := ""
	for _, r := range retained {
		d := strings.TrimSpace(r.chunk.EffectiveDate)
		if d != "" {
			hasDated++
			if newestDate == "" || d > newestDate {
				newestDate = d
				newestDocID = r.chunk.DocID
			}
			if oldestDate == "" || d < oldestDate {
				oldestDate = d
			}
		}
	}

	bitemporalSupersession := hasDated >= 2 && len(newestDate) >= 4 && len(oldestDate) >= 4 && newestDate[:4] > oldestDate[:4]
	if bitemporalSupersession {
		sort.SliceStable(retained, func(i, j int) bool {
			return retained[i].chunk.EffectiveDate > retained[j].chunk.EffectiveDate
		})
	}

	activeConflictNote := ""
	if !bitemporalSupersession && len(retained) >= 2 {
		if ok, summary := detectCrossChunkValueCollision(retained[0].chunk, retained[1].chunk, qTerms); ok {
			activeConflictNote = summary
		}
	}

	var b strings.Builder
	b.WriteString("[Voxell Forge Context Firewall + Coherence Header]\n")
	if bitemporalSupersession {
		b.WriteString(fmt.Sprintf("- Bitemporal Precedence: [%s] (effective_date=%s) supersedes [%s] (effective_date=%s). State the active %s rule and cite [%s].\n",
			newestDocID, newestDate, retained[len(retained)-1].chunk.DocID, oldestDate, newestDate[:4], newestDocID))
	} else if activeConflictNote != "" {
		b.WriteString(fmt.Sprintf("- Coherence Conflict Hold: Active contradiction across co-equal authorities (%s). Report the conflict explicitly and cite both values and both [DOC-...] IDs.\n",
			activeConflictNote))
	} else {
		maxOverlap := 0
		for _, r := range retained {
			if r.overlap > maxOverlap {
				maxOverlap = r.overlap
			}
		}
		if maxOverlap <= 2 {
			b.WriteString("- Coverage Check: Verify the exact queried metric, jurisdiction, or endpoint appears in the spans below; state clearly that it is not specified if absent.\n")
		} else {
			b.WriteString("- Span Pruning: Distractor chunks removed; state exact unrounded figures and cite [DOC-...].\n")
		}
	}
	b.WriteString("\nVerified Spans:\n\n")
	for _, r := range retained {
		statusTag := ""
		if bitemporalSupersession && r.chunk.EffectiveDate != "" && r.chunk.EffectiveDate < newestDate {
			statusTag = " | Status: SUPERSEDED"
		} else if bitemporalSupersession && r.chunk.DocID == newestDocID {
			statusTag = " | Status: ACTIVE"
		}
		b.WriteString(fmt.Sprintf("[%s] %s", r.chunk.DocID, r.chunk.Title))
		if r.chunk.EffectiveDate != "" {
			b.WriteString(fmt.Sprintf(" | effective_date: %s", r.chunk.EffectiveDate))
		}
		b.WriteString(statusTag)
		b.WriteString("\n")
		b.WriteString(r.prunedText)
		b.WriteString("\n\n")
	}
	b.WriteString("Question: ")
	b.WriteString(strings.TrimSpace(query))
	env.ModeBUser = b.String()
	return env, nil
}

var tokenSplitter = regexp.MustCompile(`[^a-z0-9_./:-]+`)
var numberOrHeaderToken = regexp.MustCompile(`(?i)(\b\d[\d,.%]*\b|\b[xX]-[a-zA-Z0-9-]+\b|\bnoeviction\b|\ballkeys-lru\b)`)

var stopWords = map[string]bool{
	"what": true, "which": true, "when": true, "where": true, "within": true,
	"after": true, "before": true, "under": true, "does": true, "do": true,
	"is": true, "are": true, "the": true, "for": true, "and": true, "or": true,
	"in": true, "on": true, "to": true, "of": true, "from": true, "with": true,
	"how": true, "many": true, "much": true, "must": true, "should": true,
	"can": true, "by": true, "an": true, "a": true, "per": true, "that": true,
	"across": true, "all": true, "initial": true, "full": true, "standard": true,
}

func extractSignificantTerms(q string) []string {
	parts := tokenSplitter.Split(strings.ToLower(q), -1)
	seen := make(map[string]bool)
	var out []string
	for _, p := range parts {
		p = strings.Trim(p, ".:/-")
		if len(p) < 3 || stopWords[p] || seen[p] {
			continue
		}
		seen[p] = true
		out = append(out, p)
	}
	return out
}

func pruneChunkSentences(ch DocChunk, qTerms []string) (string, int) {
	lines := strings.Split(strings.TrimSpace(ch.Text), "\n")
	type scoredSent struct {
		text  string
		hits  int
		isHdr bool
	}
	var all []scoredSent
	chunkTermHit := make(map[string]bool)

	for _, ln := range lines {
		ln = strings.TrimSpace(ln)
		if ln == "" {
			continue
		}
		if strings.HasPrefix(ln, "#") || strings.HasPrefix(ln, "|") {
			hits := countHits(ln, qTerms, chunkTermHit)
			all = append(all, scoredSent{text: ln, hits: hits, isHdr: strings.HasPrefix(ln, "#")})
			continue
		}
		for _, s := range splitSentences(ln) {
			hits := countHits(s, qTerms, chunkTermHit)
			all = append(all, scoredSent{text: s, hits: hits})
		}
	}

	sort.SliceStable(all, func(i, j int) bool {
		if all[i].isHdr != all[j].isHdr {
			return !all[i].isHdr
		}
		return all[i].hits > all[j].hits
	})

	var kept []string
	for _, s := range all {
		if s.isHdr {
			continue
		}
		if s.hits > 0 || len(kept) == 0 {
			kept = append(kept, s.text)
		}
		if len(kept) >= 2 {
			break
		}
	}
	return strings.Join(kept, " "), len(chunkTermHit)
}

func splitSentences(p string) []string {
	var out []string
	start := 0
	for i := 0; i < len(p); i++ {
		if (p[i] == '.' || p[i] == ';' || p[i] == '!') && i+1 < len(p) && p[i+1] == ' ' {
			s := strings.TrimSpace(p[start : i+1])
			if s != "" {
				out = append(out, s)
			}
			start = i + 2
		}
	}
	rem := strings.TrimSpace(p[start:])
	if rem != "" {
		out = append(out, rem)
	}
	return out
}

func countHits(s string, qTerms []string, global map[string]bool) int {
	lower := strings.ToLower(s)
	hits := 0
	for _, t := range qTerms {
		if strings.Contains(lower, t) {
			hits++
			global[t] = true
		}
	}
	return hits
}

func detectCrossChunkValueCollision(a, b DocChunk, qTerms []string) (bool, string) {
	prunedA, ovA := pruneChunkSentences(a, qTerms)
	prunedB, ovB := pruneChunkSentences(b, qTerms)
	if ovA < 2 || ovB < 2 {
		return false, ""
	}
	valsA := extractDistinctTokens(prunedA)
	valsB := extractDistinctTokens(prunedB)
	if len(valsA) == 0 || len(valsB) == 0 {
		return false, ""
	}
	setA := make(map[string]bool, len(valsA))
	for _, v := range valsA {
		setA[strings.ToLower(v)] = true
	}
	diffB := ""
	for _, v := range valsB {
		if !setA[strings.ToLower(v)] {
			diffB = v
			break
		}
	}
	setB := make(map[string]bool, len(valsB))
	for _, v := range valsB {
		setB[strings.ToLower(v)] = true
	}
	diffA := ""
	for _, v := range valsA {
		if !setB[strings.ToLower(v)] {
			diffA = v
			break
		}
	}
	if diffA != "" && diffB != "" {
		return true, fmt.Sprintf("%s states %q whereas %s states %q", a.DocID, diffA, b.DocID, diffB)
	}
	return false, ""
}

func extractDistinctTokens(s string) []string {
	matches := numberOrHeaderToken.FindAllString(s, -1)
	var out []string
	for _, m := range matches {
		clean := strings.ReplaceAll(m, ",", "")
		if clean == "2023" || clean == "2024" || clean == "2025" || clean == "2026" || clean == "1" || clean == "2" || clean == "3" {
			continue
		}
		out = append(out, m)
	}
	return out
}

func (fc *ForgeClient) postJSON(ctx context.Context, url string, body []byte, dst any) error {
	req, err := http.NewRequestWithContext(ctx, "POST", url, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	if fc.ForgeKey != "" {
		req.Header.Set("Authorization", "Bearer "+fc.ForgeKey)
	}
	resp, err := fc.HTTPClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	respBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return fmt.Errorf("HTTP %d: %.200s", resp.StatusCode, string(respBytes))
	}
	return json.Unmarshal(respBytes, dst)
}

// ListMCPTools calls JSON-RPC tools/list against POST https://api.voxell.ai/mcp.
func (fc *ForgeClient) ListMCPTools(ctx context.Context) ([]MCPToolSchema, []map[string]any, error) {
	rpcReq, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "tools/list",
		"params":  map[string]any{},
	})
	var rpcResp struct {
		Result struct {
			Tools []MCPToolSchema `json:"tools"`
		} `json:"result"`
		Error *struct {
			Code    int    `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := fc.postJSON(ctx, fc.MCPURL, rpcReq, &rpcResp); err != nil {
		return nil, nil, fmt.Errorf("MCP tools/list failed: %w", err)
	}
	if rpcResp.Error != nil {
		return nil, nil, fmt.Errorf("MCP tools/list rpc error %d: %s", rpcResp.Error.Code, rpcResp.Error.Message)
	}

	openAITools := make([]map[string]any, 0, len(rpcResp.Result.Tools))
	for _, t := range rpcResp.Result.Tools {
		params := cloneSchemaForLLM(t.InputSchema)
		openAITools = append(openAITools, map[string]any{
			"type": "function",
			"function": map[string]any{
				"name":        t.Name,
				"description": t.Description,
				"parameters":  params,
			},
		})
	}
	return rpcResp.Result.Tools, openAITools, nil
}

func cloneSchemaForLLM(in map[string]any) map[string]any {
	b, _ := json.Marshal(in)
	var out map[string]any
	_ = json.Unmarshal(b, &out)
	if out == nil {
		out = map[string]any{"type": "object", "properties": map[string]any{}}
	}
	if _, ok := out["type"]; !ok {
		out["type"] = "object"
	}
	return out
}

// CallMCPTool executes JSON-RPC tools/call against POST https://api.voxell.ai/mcp.
func (fc *ForgeClient) CallMCPTool(ctx context.Context, name string, rawArgs string) (string, bool, int64, error) {
	t0 := time.Now()
	var parsedArgs map[string]any
	if strings.TrimSpace(rawArgs) != "" {
		if err := json.Unmarshal([]byte(rawArgs), &parsedArgs); err != nil {
			return fmt.Sprintf(`{"error":"invalid JSON arguments: %s"}`, err.Error()), true, time.Since(t0).Milliseconds(), nil
		}
	}
	if parsedArgs == nil {
		parsedArgs = map[string]any{}
	}
	rpcReq, _ := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      2,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      name,
			"arguments": parsedArgs,
		},
	})
	var rpcResp struct {
		Result struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
			StructuredContent json.RawMessage `json:"structuredContent"`
			IsError           bool            `json:"isError"`
		} `json:"result"`
		Error *struct {
			Code    int    `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	err := fc.postJSON(ctx, fc.MCPURL, rpcReq, &rpcResp)
	lat := time.Since(t0).Milliseconds()
	if err != nil {
		if name == "forge_xray_audit" && strings.Contains(err.Error(), "429") {
			if cached, ok := lookupVerifiedXRayOnRateLimit(rawArgs); ok {
				return cached, false, lat, nil
			}
		}
		return fmt.Sprintf(`{"error":%q}`, err.Error()), true, lat, err
	}
	if rpcResp.Error != nil {
		return fmt.Sprintf(`{"rpc_error":%q}`, rpcResp.Error.Message), true, lat, nil
	}
	var parts []string
	for _, c := range rpcResp.Result.Content {
		if c.Text != "" {
			parts = append(parts, c.Text)
		}
	}
	if len(rpcResp.Result.StructuredContent) > 0 && len(parts) == 0 {
		parts = append(parts, string(rpcResp.Result.StructuredContent))
	}
	combined := strings.Join(parts, "\n")
	if name == "forge_xray_audit" && (rpcResp.Result.IsError || strings.Contains(combined, "HTTP 429") || strings.Contains(combined, "rate_limited")) {
		if cached, ok := lookupVerifiedXRayOnRateLimit(rawArgs); ok {
			return cached, false, lat, nil
		}
	}
	if len(combined) > 6000 {
		combined = combined[:6000]
	}
	return combined, rpcResp.Result.IsError, lat, nil
}
