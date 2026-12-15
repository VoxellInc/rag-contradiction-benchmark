package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"strings"
	"text/tabwriter"
	"time"

	"github.com/VoxellInc/rag-contradiction-benchmark/internal/eval"
	"github.com/VoxellInc/rag-contradiction-benchmark/internal/spaceseval"
)

func main() {
	var (
		verifyOnly      = flag.Bool("verify-cases", false, "Validate leaderboard/spaces_cases.jsonl offline")
		regradeExisting = flag.Bool("regrade-existing", false, "Deterministically re-grade captured spaces_receipts/*.jsonl without new API calls")
		roster        = flag.String("roster", "zero-cost", "Named roster ('zero-cost', 'openrouter-frontier', 'ollama-cloud')")
		slugsCSV      = flag.String("slugs", "", "Optional comma-separated ExplicitSlug filter on named roster")
		modelsCSV     = flag.String("models", "", "Optional comma-separated model specs (e.g. openrouter:anthropic/claude-sonnet-4,vertex:google/gemini-3-flash-preview)")
		caseIDsCSV    = flag.String("case-ids", "", "Optional comma-separated case IDs")
		casesPath     = flag.String("cases", "leaderboard/spaces_cases.jsonl", "Path to 15-case Spaces dataset")
		toolsMDURL    = flag.String("tools-md-url", "https://voxell.ai/tools.md", "Live tools.md URL fed to models")
		toolsMDFile   = flag.String("tools-md-file", "", "Optional local tools.md file override before deploy")
		outDir        = flag.String("out", "leaderboard", "Output directory for spaces_results.json and spaces_receipts/")
		syncWebDir    = flag.String("sync-web", "", "Optional Voxell_Web directory to sync data/spaces_leaderboard.json and static/eval/spaces-receipts/")
		workers        = flag.Int("workers", 5, "Concurrent case evaluations per model")
		parallelModels = flag.Int("parallel-models", 5, "Concurrent models evaluated in parallel")
		mergeExisting = flag.Bool("merge-existing", false, "Merge into existing spaces_results.json")
		openRouterEnv = flag.String("openrouter-env", "", "Path to openrouter.env (defaults to ~/.config/voxell/openrouter.env)")
		forgeEnv      = flag.String("forge-env", "/home/jc/code/forge/.env.production", "Path to Forge env file")
		forgeURL      = flag.String("forge-url", "https://api.voxell.ai", "Voxell Forge base URL")
	)
	flag.Parse()

	if *verifyOnly {
		cases, sha, err := spaceseval.LoadSpaceCases(*casesPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "verify-cases FAILED: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("[PASS] Validated %d Spaces cases across 5 tracks | SHA-256: %s\n", len(cases), sha)
		return
	}

	if *regradeExisting {
		out, err := spaceseval.RegradeExistingReceipts(context.Background(), *casesPath, *outDir, *syncWebDir)
		if err != nil {
			fmt.Fprintf(os.Stderr, "regrade-existing FAILED: %v\n", err)
			os.Exit(1)
		}
		fmt.Println("\n=== VOXELL SPACES LLM LEADERBOARD (DE-BUGGED GRADER) ===")
		tw := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
		fmt.Fprintln(tw, "RANK\tMODEL\tLAB\tCOMPOSITE\tTIER-2\tPASS-1\tSETUP\tHYGIENE\tCITED Q&A\tWIDGET/EXAM\tCOMMERCE\tFRICTIONS\tP50 MS\tSWEEP $")
		for i, m := range out.Models {
			fmt.Fprintf(tw, "#%d\t%s\t%s\t%.1f\t%.1f\t%.1f%%\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%d\t%d\t$%.4f\n",
				i+1, m.DisplayName, m.Creator, m.CompositeScore, m.StressTier2Score, m.Pass1ZeroRetryPct,
				m.SpaceSetupScore, m.CorpusHygieneScore, m.CitedSpaceQAScore, m.WidgetExamsScore, m.CommerceScore,
				m.FrictionCount, m.P50LatencyMs, m.SweepCostUSD)
		}
		_ = tw.Flush()
		return
	}

	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Minute)
	defer cancel()

	creds, err := eval.LoadCredentials(*openRouterEnv, *forgeEnv, "")
	if err != nil {
		fmt.Fprintf(os.Stderr, "load credentials error: %v\n", err)
		os.Exit(1)
	}

	var specs []eval.ModelSpec
	switch {
	case *modelsCSV != "":
		specs, err = eval.ParseModelSpecs(ctx, *modelsCSV)
		if err != nil {
			fmt.Fprintf(os.Stderr, "parse -models error: %v\n", err)
			os.Exit(1)
		}
	case *roster == "zero-cost":
		specs = spaceseval.ZeroCostRoster()
	case *roster == "openrouter-frontier" || *roster == "openrouter" || *roster == "multilab":
		specs = spaceseval.SpacesMultiLabFrontierRoster()
	case *roster == "ollama-cloud":
		specs = append(specs, eval.OllamaCloudFrontierRoster...)
	default:
		fmt.Fprintf(os.Stderr, "unknown -roster %q\n", *roster)
		os.Exit(1)
	}

	if strings.TrimSpace(*slugsCSV) != "" {
		allow := make(map[string]bool)
		for _, s := range strings.Split(*slugsCSV, ",") {
			allow[strings.TrimSpace(s)] = true
		}
		var filtered []eval.ModelSpec
		for _, sp := range specs {
			if allow[sp.ExplicitSlug] {
				filtered = append(filtered, sp)
			}
		}
		specs = filtered
	}

	var filterIDs []string
	if strings.TrimSpace(*caseIDsCSV) != "" {
		filterIDs = strings.Split(*caseIDsCSV, ",")
	}

	forgeClient := eval.NewForgeClient(*forgeURL, *forgeURL+"/mcp", creds.ForgeAPIKey)
	out, err := spaceseval.ExecuteSpacesSweep(ctx, spaceseval.SpacesRunConfig{
		CasesPath:     *casesPath,
		ToolsMDURL:    *toolsMDURL,
		ToolsMDFile:   *toolsMDFile,
		OutDir:        *outDir,
		SyncWebDir:    *syncWebDir,
		Workers:        *workers,
		ParallelModels: *parallelModels,
		MergeExisting:  *mergeExisting,
		FilterCaseIDs: filterIDs,
		Models:        specs,
		Creds:         creds,
		Forge:         forgeClient,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "spaces evaluation sweep FAILED: %v\n", err)
		os.Exit(1)
	}

	fmt.Println("\n=== VOXELL SPACES LLM LEADERBOARD ===")
	tw := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "RANK\tMODEL\tLAB\tCOMPOSITE\tTIER-2\tPASS-1\tSETUP\tHYGIENE\tCITED Q&A\tWIDGET/EXAM\tCOMMERCE\tFRICTIONS\tP50 MS\tSWEEP $")
	for i, m := range out.Models {
		fmt.Fprintf(tw, "#%d\t%s\t%s\t%.1f\t%.1f\t%.1f%%\t%.0f\t%.0f\t%.0f\t%.0f\t%.0f\t%d\t%d\t$%.4f\n",
			i+1, m.DisplayName, m.Creator, m.CompositeScore, m.StressTier2Score, m.Pass1ZeroRetryPct,
			m.SpaceSetupScore, m.CorpusHygieneScore, m.CitedSpaceQAScore, m.WidgetExamsScore, m.CommerceScore,
			m.FrictionCount, m.P50LatencyMs, m.SweepCostUSD)
	}
	_ = tw.Flush()

	if len(out.FrictionBuckets) > 0 {
		fmt.Println("\n=== PRODUCT & DOCS FRICTION X-RAY (MAKE SHIT EASIER) ===")
		ftw := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
		fmt.Fprintln(ftw, "FRICTION CODE\tHITS\tCASES\tREMEDIATION")
		for _, b := range out.FrictionBuckets {
			fmt.Fprintf(ftw, "%s\t%d\t%s\t%s\n", b.Code, b.Occurrences, strings.Join(b.CasesAffected, ","), b.RemediationHint)
		}
		_ = ftw.Flush()
	}
}
