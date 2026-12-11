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
)

func main() {
	var (
		discover      = flag.Bool("discover-models", false, "Print verified Ollama Cloud + OpenRouter frontier model rosters")
		verifyOnly    = flag.Bool("verify-cases", false, "Validate leaderboard/cases.jsonl schema and zero-dash hygiene offline")
		roster        = flag.String("roster", "ollama-cloud", "Named roster to run ('ollama-cloud', 'full-sweep', or 'openrouter')")
		modelsCSV     = flag.String("models", "", "Comma-separated model specs (e.g. ollama:deepseek-v4-pro:0813-cloud,vertex:google/gemini-3.1-pro-preview)")
		caseIDsCSV    = flag.String("case-ids", "", "Optional comma-separated subset of case IDs for smoke testing")
		casesPath     = flag.String("cases", "leaderboard/cases.jsonl", "Path to frozen 40-case composite dataset")
		outDir        = flag.String("out", "leaderboard", "Output directory for results.json and receipts/*.jsonl")
		syncWebDir    = flag.String("sync-web", "", "Optional Voxell_Web root directory to sync data/llm_leaderboard.json and static/eval/receipts/")
		workers       = flag.Int("workers", 4, "Concurrent case evaluations per model")
		parModels     = flag.Int("parallel-models", 1, "Number of models to evaluate concurrently")
		mergeExisting = flag.Bool("merge-existing", true, "Merge newly evaluated models into existing results.json")
		skipCompleted = flag.Bool("skip-completed", false, "Skip models already present in results.json with full case count")
		ollamaURL     = flag.String("ollama-url", "http://127.0.0.1:11439/v1", "Ollama Cloud OpenAI-compatible proxy base URL")
		openRouterEnv = flag.String("openrouter-env", "", "Path to openrouter.env (defaults to ~/.config/openrouter.env)")
		forgeEnv      = flag.String("forge-env", "/home/jc/code/forge/.env.production", "Optional path to env file containing FORGE_API_KEY / GOOGLE_SERVICE_ACCOUNT_JSON")
		forgeURL      = flag.String("forge-url", "https://api.voxell.ai", "Voxell Forge base URL")
	)
	flag.Parse()

	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Minute)
	defer cancel()

	if *discover {
		tw := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
		fmt.Fprintln(tw, "LAB\tPUBLIC ID\tDISPLAY NAME\tLICENSE\tPROMPT $/1M\tCOMP $/1M\tRECEIPT SLUG")
		for _, s := range eval.OllamaCloudFrontierRoster {
			fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t$%.3f\t$%.3f\t%s\n",
				s.Creator, s.EffectivePublicID(), s.DisplayName, s.LicenseType,
				s.PromptPricePer1M, s.CompletionPrice1M, s.ExplicitSlug)
		}
		_ = tw.Flush()
		return
	}

	if *verifyOnly {
		cases, sha, err := eval.LoadCases(*casesPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "verify-cases FAILED: %v\n", err)
			os.Exit(1)
		}
		fmt.Printf("[PASS] Validated %d cases across 4 tracks | SHA-256: %s\n", len(cases), sha)
		return
	}

	creds, err := eval.LoadCredentials(*openRouterEnv, *forgeEnv, *ollamaURL)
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
	case *roster == "ollama-cloud":
		specs = append(specs, eval.OllamaCloudFrontierRoster...)
	case *roster == "full-sweep":
		specs = append(specs, eval.OllamaCloudFrontierRoster...)
		vSpecs, err := eval.ParseModelSpecs(ctx, "vertex:google/gemini-3.1-pro-preview")
		if err != nil {
			fmt.Fprintf(os.Stderr, "parse vertex spec error: %v\n", err)
			os.Exit(1)
		}
		specs = append(specs, vSpecs...)
	case *roster == "openrouter" || *roster == "frontier":
		specs, err = eval.ResolveFrontierRoster(ctx)
		if err != nil {
			fmt.Fprintf(os.Stderr, "resolve openrouter roster error: %v\n", err)
			os.Exit(1)
		}
	default:
		fmt.Fprintf(os.Stderr, "unknown -roster %q (expected 'ollama-cloud', 'full-sweep', or 'openrouter')\n", *roster)
		os.Exit(1)
	}

	var filterIDs []string
	if strings.TrimSpace(*caseIDsCSV) != "" {
		filterIDs = strings.Split(*caseIDsCSV, ",")
	}

	forgeClient := eval.NewForgeClient(*forgeURL, *forgeURL+"/mcp", creds.ForgeAPIKey)
	out, err := eval.ExecuteSweep(ctx, eval.RunConfig{
		CasesPath:      *casesPath,
		OutDir:         *outDir,
		SyncWebDir:     *syncWebDir,
		Workers:        *workers,
		ParallelModels: *parModels,
		MergeExisting:  *mergeExisting,
		SkipCompleted:  *skipCompleted,
		FilterCaseIDs:  filterIDs,
		Models:         specs,
		Creds:          creds,
		Forge:          forgeClient,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "evaluation sweep FAILED: %v\n", err)
		os.Exit(1)
	}

	fmt.Println()
	tw := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "RANK\tMODEL\tLAB\tSTANDALONE\t+ VOXELL FORGE\tLIFT\tCONFLICT\tTEMPORAL\tCITATION\tMCP\tP50 MS\t$/1K")
	for idx, m := range out.Models {
		fmt.Fprintf(tw, "#%d\t%s\t%s\t%.1f\t%.1f\t%+.1f\t%.0f->%.0f\t%.0f->%.0f\t%.0f->%.0f\t%.0f->%.0f\t%d\t$%.2f\n",
			idx+1, m.DisplayName, m.Creator,
			m.StandaloneComposite, m.WithForgeComposite, m.CompositeLiftDelta,
			m.ContradictionCatch.Standalone, m.ContradictionCatch.WithForge,
			m.TemporalPrecedence.Standalone, m.TemporalPrecedence.WithForge,
			m.CitationFidelity.Standalone, m.CitationFidelity.WithForge,
			m.MCPToolUse.Standalone, m.MCPToolUse.WithForge,
			m.P50LatencyWithForgeMs, m.CostPer1KWithForgeUSD)
	}
	_ = tw.Flush()
}
