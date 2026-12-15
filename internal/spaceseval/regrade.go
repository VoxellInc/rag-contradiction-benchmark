package spaceseval

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/VoxellInc/rag-contradiction-benchmark/internal/eval"
)

// RegradeExistingReceipts deterministically re-grades unmodified captured JSONL transcripts in outDir/spaces_receipts
// against the updated spaces_cases.jsonl rules (preserving exact raw_response, tool_calls, tokens, latency, and timestamps).
func RegradeExistingReceipts(ctx context.Context, casesPath, outDir, syncWebDir string) (*SpacesLeaderboardOutput, error) {
	cases, datasetSHA, err := LoadSpaceCases(casesPath)
	if err != nil {
		return nil, err
	}
	caseByID := make(map[string]SpaceCase, len(cases))
	for _, c := range cases {
		caseByID[c.CaseID] = c
	}

	prevRaw, err := os.ReadFile(filepath.Join(outDir, "spaces_results.json"))
	if err != nil {
		return nil, err
	}
	var prev SpacesLeaderboardOutput
	if err := json.Unmarshal(prevRaw, &prev); err != nil {
		return nil, err
	}

	nameNorm := map[string]string{"DeepSeek V4 Pro 0813": "DeepSeek V4 Pro", "GLM 5.4": "GLM-5.4"}
	creatorNorm := map[string]string{"z-ai": "Z.ai", "moonshotai": "Moonshot AI", "minimax": "MiniMax", "nvidia": "NVIDIA"}

	frictionCases := make(map[string]map[string]bool)
	frictionModels := make(map[string]map[string]bool)
	frictionCounts := make(map[string]int)
	var entries []SpaceModelEntry

	for _, pm := range prev.Models {
		if v, ok := nameNorm[pm.DisplayName]; ok {
			pm.DisplayName = v
		}
		if v, ok := creatorNorm[pm.Creator]; ok {
			pm.Creator = v
		}
		recPath := filepath.Join(outDir, pm.ReceiptFile)
		rawLines, err := os.ReadFile(recPath)
		if err != nil {
			return nil, err
		}
		var rows []SpaceReceiptRow
		for _, ln := range strings.Split(strings.TrimSpace(string(rawLines)), "\n") {
			if strings.TrimSpace(ln) == "" {
				continue
			}
			var r SpaceReceiptRow
			if err := json.Unmarshal([]byte(ln), &r); err != nil {
				return nil, err
			}
			if v, ok := nameNorm[r.ModelDisplayName]; ok {
				r.ModelDisplayName = v
			}
			cDef := caseByID[r.CaseID]
			prevLiveOK := r.Grade.LiveRPCPassed
			prevLiveEx := r.Grade.LiveRPCExcerpt
			cEval := cDef
			if cEval.LiveRPCExpectedTool != "" && prevLiveOK {
				cEval.LiveRPCProbeURL = ""
			}
			g := GradeSpaceCase(ctx, cEval, r.RawResponse, r.ToolCalls)
			if prevLiveOK {
				g.LiveRPCPassed = true
				g.LiveRPCExcerpt = prevLiveEx
			}
			r.Grade = g
			r.SHA256 = ""
			preHash, _ := json.Marshal(r)
			sum := sha256.Sum256(preHash)
			r.SHA256 = hex.EncodeToString(sum[:])
			rows = append(rows, r)

			for _, fc := range g.FrictionCodes {
				frictionCounts[fc]++
				if frictionCases[fc] == nil {
					frictionCases[fc] = make(map[string]bool)
				}
				if frictionModels[fc] == nil {
					frictionModels[fc] = make(map[string]bool)
				}
				frictionCases[fc][r.CaseID] = true
				frictionModels[fc][pm.DisplayName] = true
			}
		}

		var buf bytes.Buffer
		for _, r := range rows {
			line, _ := json.Marshal(r)
			buf.Write(line)
			buf.WriteByte('\n')
		}
		recBytes := buf.Bytes()
		rSum := sha256.Sum256(recBytes)
		recSHA := hex.EncodeToString(rSum[:])
		if err := os.WriteFile(recPath, recBytes, 0o644); err != nil {
			return nil, err
		}

		spec := eval.ModelSpec{
			Provider:          pm.Provider,
			PublicModelID:     pm.ModelID,
			ExplicitSlug:      pm.SafeSlug,
			DisplayName:       pm.DisplayName,
			Creator:           pm.Creator,
			LicenseType:       pm.LicenseType,
			PromptPricePer1M:  pm.PromptPrice1MUSD,
			CompletionPrice1M: pm.CompPrice1MUSD,
		}
		entry := summarizeModel(spec, pm.SafeSlug, pm.ToolsMDSHA256, rows, pm.ReceiptFile, recSHA)
		entry.EvaluatedAtUTC = pm.EvaluatedAtUTC
		entries = append(entries, entry)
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

	prev.DatasetSHA256 = datasetSHA
	prev.GeneratedAtUTC = time.Now().UTC().Format(time.RFC3339)
	prev.Summary = SpacesSummary{
		ModelsEvaluated:      len(entries),
		CasesPerModel:        len(cases),
		MeanCompositeScore:   math.Round((sumComp/float64(len(entries)))*10) / 10,
		MeanPass1ZeroRetry:   math.Round((sumPass1/float64(len(entries)))*10) / 10,
		TopModel:             entries[0].DisplayName,
		TopScore:             entries[0].CompositeScore,
		TotalFrictionSignals: totalFrictions,
	}
	prev.FrictionBuckets = buckets
	prev.Models = entries

	outBytes, _ := json.MarshalIndent(prev, "", "  ")
	if err := os.WriteFile(filepath.Join(outDir, "spaces_results.json"), append(outBytes, '\n'), 0o644); err != nil {
		return nil, err
	}
	fricBytes, _ := json.MarshalIndent(buckets, "", "  ")
	_ = os.WriteFile(filepath.Join(outDir, "spaces_friction_report.json"), append(fricBytes, '\n'), 0o644)

	if strings.TrimSpace(syncWebDir) != "" {
		if err := os.WriteFile(filepath.Join(syncWebDir, "data", "spaces_leaderboard.json"), append(outBytes, '\n'), 0o644); err != nil {
			return nil, err
		}
		webRecDir := filepath.Join(syncWebDir, "static", "eval", "spaces-receipts")
		_ = os.MkdirAll(webRecDir, 0o755)
		for _, m := range entries {
			if b, err := os.ReadFile(filepath.Join(outDir, m.ReceiptFile)); err == nil {
				_ = os.WriteFile(filepath.Join(webRecDir, m.SafeSlug+".jsonl"), b, 0o644)
			}
		}
	}
	return &prev, nil
}
