package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"text/tabwriter"
	"time"

	"github.com/VoxellInc/rag-contradiction-benchmark/internal/eval"
)

func main() {
	var (
		discover      = flag.Bool("discover-models", false, "Query live OpenRouter /api/v1/models catalog and print resolved frontier model slugs")
		verifyOnly    = flag.Bool("verify-cases", false, "Validate leaderboard/cases.jsonl schema and zero-dash hygiene offline")
		roster        = flag.String("roster", "", "Named roster to run ('frontier' resolves all 8 frontier families on OpenRouter)")
		modelsCSV     = flag.String("models", "", "Comma-separated model specs (e.g. vertex:google/gemini-2.5-flash,openai/gpt-6.2-astra)")
		casesPath     = flag.String("cases", "leaderboard/cases.jsonl", "Path to frozen 40-case composite dataset")
		outDir        = flag.String("out", "leaderboard", "Output directory for results.json and receipts/*.jsonl")
		syncWebDir    = flag.String("sync-web", "", "Optional Voxell_Web root directory to sync data/llm_leaderboard.json and static/eval/receipts/")
		workers       = flag.Int("workers", 6, "Concurrent case evaluations per model")
		mergeExisting = flag.Bool("merge-existing", true, "Merge newly evaluated models into existing results.json")
		openRouterEnv = flag.String("openrouter-env", "", "Path to openrouter.env (defaults to ~/.config/openrouter.env)")
		forgeEnv      = flag.String("forge-env", "/home/jc/code/forge/.env.production", "Optional path to env file containing FORGE_API_KEY / GOOGLE_SERVICE_ACCOUNT_JSON")
		forgeURL      = flag.String("forge-url", "https://api.voxell.ai", "Voxell Forge base URL")
	)
	flag.Parse()

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()

	if *discover {
		specs, err := eval.ResolveFrontierRoster(ctx)
		if err != nil {
			fmt.Fprintf(os.Stderr, "discover-models error: %v\n", err)
			os.Exit(1)
		}
		tw := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
		fmt.Fprintln(tw, "CREATOR\tMODEL SLUG\tDISPLAY NAME\tLICENSE\tPROMPT $/1M\tCOMP $/1M\tTEMP\tRECEIPT STEM")
		for _, s := range specs {
			fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t$%.3f\t$%.3f\t%v\t%s\n",
				s.Creator, s.ModelID, s.DisplayName, s.LicenseType,
				s.PromptPricePer1M, s.CompletionPrice1M, s.SupportsTemperature,
				eval.SafeModelSlug(s.Provider, s.ModelID))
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

	creds, err := eval.LoadCredentials(*openRouterEnv, *forgeEnv)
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
	case *roster == "frontier" || *roster == "":
		specs, err = eval.ResolveFrontierRoster(ctx)
		if err != nil {
			fmt.Fprintf(os.Stderr, "resolve frontier roster error: %v\n", err)
			os.Exit(1)
		}
	default:
		fmt.Fprintf(os.Stderr, "unknown -roster %q (expected 'frontier' or pass -models)\n", *roster)
		os.Exit(1)
	}

	if len(specs) == 0 {
		fmt.Fprintln(os.Stderr, "no models selected to evaluate")
		os.Exit(1)
	}

	forgeClient := eval.NewForgeClient(*forgeURL, *forgeURL+"/mcp", creds.ForgeAPIKey)
	out, err := eval.ExecuteSweep(ctx, eval.RunConfig{
		CasesPath:     *casesPath,
		OutDir:        *outDir,
		SyncWebDir:    *syncWebDir,
		Workers:       *workers,
		MergeExisting: *mergeExisting,
		Models:        specs,
		Creds:         creds,
		Forge:         forgeClient,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "evaluation sweep FAILED: %v\n", err)
		os.Exit(1)
	}

	fmt.Println()
	tw := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
	fmt.Fprintln(tw, "RANK\tMODEL\tSTANDALONE\t+ VOXELL FORGE\tLIFT\tCONFLICT\tTEMPORAL\tCITATION\tMCP\tP50 MS\t$/1K")
	for idx, m := range out.Models {
		fmt.Fprintf(tw, "#%d\t%s\t%.1f\t%.1f\t%+.1f\t%.0f->%.0f\t%.0f->%.0f\t%.0f->%.0f\t%.0f->%.0f\t%d\t$%.2f\n",
			idx+1, m.DisplayName,
			m.StandaloneComposite, m.WithForgeComposite, m.CompositeLiftDelta,
			m.ContradictionCatch.Standalone, m.ContradictionCatch.WithForge,
			m.TemporalPrecedence.Standalone, m.TemporalPrecedence.WithForge,
			m.CitationFidelity.Standalone, m.CitationFidelity.WithForge,
			m.MCPToolUse.Standalone, m.MCPToolUse.WithForge,
			m.P50LatencyWithForgeMs, m.CostPer1KWithForgeUSD)
	}
	_ = tw.Flush()
}
