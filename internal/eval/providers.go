package eval

import (
	"bytes"
	"context"
	"crypto"
	"crypto/rsa"
	"crypto/sha256"
	"crypto/x509"
	"encoding/base64"
	"encoding/json"
	"encoding/pem"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

// ModelSpec defines a target model to evaluate on Ollama Cloud, Vertex AI, or OpenRouter.
type ModelSpec struct {
	Provider            string // "ollama", "vertex", or "openrouter"
	UpstreamModelID     string // exact API model ID sent to upstream endpoint (e.g. "gpt-oss:120b-cloud")
	PublicModelID       string // clean public model identifier stored in JSON & receipts (e.g. "openai/gpt-oss")
	ExplicitSlug        string // optional explicit URL/file-safe receipt slug (e.g. "openai-gpt-oss")
	DisplayName         string
	Creator             string
	LicenseType         string // "proprietary" or "open-weight"
	PromptPricePer1M    float64
	CompletionPrice1M   float64
	SupportsTemperature bool
}

// EffectiveUpstreamID returns the API model string sent to the provider endpoint.
func (m ModelSpec) EffectiveUpstreamID() string {
	if m.UpstreamModelID != "" {
		return m.UpstreamModelID
	}
	return m.PublicModelID
}

// EffectivePublicID returns the clean public identifier written to results.json and receipts.
func (m ModelSpec) EffectivePublicID() string {
	if m.PublicModelID != "" {
		return m.PublicModelID
	}
	return m.UpstreamModelID
}

// OllamaCloudFrontierRoster defines the verified 9-model Ollama Cloud frontier roster (strictly :cloud / -cloud).
var OllamaCloudFrontierRoster = []ModelSpec{
	{
		Provider:            "ollama",
		UpstreamModelID:     "deepseek-v4-pro:0813-cloud",
		PublicModelID:       "deepseek/deepseek-v4-pro",
		ExplicitSlug:        "deepseek-v4-pro",
		DisplayName:         "DeepSeek V4 Pro",
		Creator:             "DeepSeek",
		LicenseType:         "open-weight",
		PromptPricePer1M:    0.55,
		CompletionPrice1M:   2.00,
		SupportsTemperature: true,
	},
	{
		Provider:            "ollama",
		UpstreamModelID:     "deepseek-v4.1-flash:cloud",
		PublicModelID:       "deepseek/deepseek-v4.1-flash",
		ExplicitSlug:        "deepseek-v4.1-flash",
		DisplayName:         "DeepSeek V4.1 Flash",
		Creator:             "DeepSeek",
		LicenseType:         "open-weight",
		PromptPricePer1M:    0.12,
		CompletionPrice1M:   0.48,
		SupportsTemperature: true,
	},
	{
		Provider:            "ollama",
		UpstreamModelID:     "mistral-large-4:cloud",
		PublicModelID:       "mistralai/mistral-large-4",
		ExplicitSlug:        "mistral-large-4",
		DisplayName:         "Mistral Large 4",
		Creator:             "Mistral",
		LicenseType:         "proprietary",
		PromptPricePer1M:    0.70,
		CompletionPrice1M:   2.10,
		SupportsTemperature: true,
	},
	{
		Provider:            "ollama",
		UpstreamModelID:     "gpt-oss:120b-cloud",
		PublicModelID:       "openai/gpt-oss",
		ExplicitSlug:        "openai-gpt-oss",
		DisplayName:         "OpenAI GPT-OSS",
		Creator:             "OpenAI",
		LicenseType:         "open-weight",
		PromptPricePer1M:    0.09,
		CompletionPrice1M:   0.36,
		SupportsTemperature: true,
	},
	{
		Provider:            "ollama",
		UpstreamModelID:     "kimi-k3.1-pro:cloud",
		PublicModelID:       "moonshotai/kimi-k3.1-pro",
		ExplicitSlug:        "moonshot-kimi-k3.1-pro",
		DisplayName:         "Kimi K3.1 Pro",
		Creator:             "Moonshot AI",
		LicenseType:         "open-weight",
		PromptPricePer1M:    0.253,
		CompletionPrice1M:   8.10,
		SupportsTemperature: true,
	},
	{
		Provider:            "ollama",
		UpstreamModelID:     "glm-5.4:cloud",
		PublicModelID:       "z-ai/glm-5.4",
		ExplicitSlug:        "zai-glm-5.4",
		DisplayName:         "GLM-5.4",
		Creator:             "Z.ai",
		LicenseType:         "open-weight",
		PromptPricePer1M:    1.40,
		CompletionPrice1M:   4.40,
		SupportsTemperature: true,
	},
	{
		Provider:            "ollama",
		UpstreamModelID:     "minimax-m3:cloud",
		PublicModelID:       "minimax/minimax-m3",
		ExplicitSlug:        "minimax-m3",
		DisplayName:         "MiniMax M3",
		Creator:             "MiniMax",
		LicenseType:         "open-weight",
		PromptPricePer1M:    0.30,
		CompletionPrice1M:   1.20,
		SupportsTemperature: true,
	},
	{
		Provider:            "ollama",
		UpstreamModelID:     "nemotron-3-ultra:cloud",
		PublicModelID:       "nvidia/nemotron-3-ultra",
		ExplicitSlug:        "nvidia-nemotron-3-ultra",
		DisplayName:         "Nemotron 3 Ultra",
		Creator:             "NVIDIA",
		LicenseType:         "open-weight",
		PromptPricePer1M:    0.30,
		CompletionPrice1M:   1.20,
		SupportsTemperature: true,
	},
	{
		Provider:            "ollama",
		UpstreamModelID:     "gemma4:31b-cloud",
		PublicModelID:       "google/gemma-4",
		ExplicitSlug:        "google-gemma-4",
		DisplayName:         "Gemma 4",
		Creator:             "Google",
		LicenseType:         "open-weight",
		PromptPricePer1M:    0.20,
		CompletionPrice1M:   0.40,
		SupportsTemperature: true,
	},
}

var ollamaByUpstream = func() map[string]ModelSpec {
	m := make(map[string]ModelSpec, len(OllamaCloudFrontierRoster))
	for _, s := range OllamaCloudFrontierRoster {
		m[s.UpstreamModelID] = s
	}
	return m
}()

// OpenRouterCatalogModel maps entries from GET https://openrouter.ai/api/v1/models.
type OpenRouterCatalogModel struct {
	ID                  string   `json:"id"`
	Name                string   `json:"name"`
	ContextLength       int      `json:"context_length"`
	SupportedParameters []string `json:"supported_parameters"`
	Pricing             struct {
		Prompt     string `json:"prompt"`
		Completion string `json:"completion"`
	} `json:"pricing"`
}

// DefaultFrontierCandidates lists the OpenRouter frontier roster when -roster openrouter is selected.
var DefaultFrontierCandidates = []struct {
	Family      string
	Creator     string
	LicenseType string
	Preferred   []string
}{
	{Family: "openai", Creator: "OpenAI", LicenseType: "proprietary", Preferred: []string{"openai/gpt-6.2-astra", "openai/gpt-6.2-sol"}},
	{Family: "anthropic", Creator: "Anthropic", LicenseType: "proprietary", Preferred: []string{"anthropic/claude-mythos-5.2", "anthropic/claude-sonnet-5.5"}},
	{Family: "google", Creator: "Google", LicenseType: "proprietary", Preferred: []string{"google/gemini-4-carbon", "google/gemini-4-neon"}},
	{Family: "x-ai", Creator: "xAI", LicenseType: "proprietary", Preferred: []string{"x-ai/grok-4.7", "x-ai/grok-4.6"}},
	{Family: "deepseek", Creator: "DeepSeek", LicenseType: "open-weight", Preferred: []string{"deepseek/deepseek-v4-pro-0813", "deepseek/deepseek-v4.1-flash-1017"}},
	{Family: "meta-llama", Creator: "Meta", LicenseType: "open-weight", Preferred: []string{"meta-llama/llama-4-maverick", "meta-llama/llama-4-scout"}},
	{Family: "mistralai", Creator: "Mistral", LicenseType: "proprietary", Preferred: []string{"mistralai/mistral-large-4-0"}},
}

// KnownVertexPricingUSDPer1M supplies published Vertex AI pricing ($ per 1M tokens) for direct Vertex runs.
var KnownVertexPricingUSDPer1M = map[string][2]float64{
	"google/gemini-2.5-flash":       {0.30, 2.50},
	"google/gemini-2.5-pro":         {1.25, 10.00},
	"google/gemini-3-flash-preview": {0.50, 3.00},
	"google/gemini-3.1-pro-preview": {2.00, 12.00},
}

var KnownVertexDisplayNames = map[string]string{
	"google/gemini-2.5-flash":       "Gemini 2.5 Flash",
	"google/gemini-2.5-pro":         "Gemini 2.5 Pro",
	"google/gemini-3-flash-preview": "Gemini 3 Flash",
	"google/gemini-3.1-pro-preview": "Gemini 3.1 Pro",
}

var KnownVertexPublicIDs = map[string]string{
	"google/gemini-2.5-flash":       "google/gemini-2.5-flash",
	"google/gemini-2.5-pro":         "google/gemini-2.5-pro",
	"google/gemini-3-flash-preview": "google/gemini-3-flash",
	"google/gemini-3.1-pro-preview": "google/gemini-3.1-pro",
}

var nonSlugChars = regexp.MustCompile(`[^a-z0-9.-]+`)
var paramTokenRe = regexp.MustCompile(`(?i)\b\d+(\.\d+)?b\b`)

// SafeModelSlug produces a URL- and brand-gate-safe receipt filename stem (no slashes, no parameter sizes, no "qwen").
func SafeModelSlug(provider, modelID string) string {
	s := strings.ToLower(strings.TrimSpace(modelID))
	s = strings.TrimSuffix(s, "-cloud")
	s = strings.TrimSuffix(s, ":cloud")
	s = paramTokenRe.ReplaceAllString(s, "")
	s = strings.ReplaceAll(s, "qwen/qwen", "alibaba-q")
	s = strings.ReplaceAll(s, "qwen/", "alibaba-")
	s = strings.ReplaceAll(s, "qwen", "alibaba-q")
	s = strings.ReplaceAll(s, "/", "-")
	s = strings.ReplaceAll(s, ":", "-")
	s = nonSlugChars.ReplaceAllString(s, "-")
	for strings.Contains(s, "--") {
		s = strings.ReplaceAll(s, "--", "-")
	}
	s = strings.Trim(s, "-")
	if provider == "vertex" && !strings.HasPrefix(s, "vertex-") {
		s = "vertex-" + s
	}
	return s
}

// FetchOpenRouterCatalog queries GET https://openrouter.ai/api/v1/models.
func FetchOpenRouterCatalog(ctx context.Context) (map[string]OpenRouterCatalogModel, []OpenRouterCatalogModel, error) {
	req, err := http.NewRequestWithContext(ctx, "GET", "https://openrouter.ai/api/v1/models", nil)
	if err != nil {
		return nil, nil, err
	}
	client := &http.Client{Timeout: 20 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, nil, err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, nil, err
	}
	if resp.StatusCode != 200 {
		return nil, nil, fmt.Errorf("openrouter models HTTP %d: %.200s", resp.StatusCode, string(b))
	}
	var wrapper struct {
		Data []OpenRouterCatalogModel `json:"data"`
	}
	if err := json.Unmarshal(b, &wrapper); err != nil {
		return nil, nil, err
	}
	byID := make(map[string]OpenRouterCatalogModel, len(wrapper.Data))
	for _, m := range wrapper.Data {
		byID[m.ID] = m
	}
	return byID, wrapper.Data, nil
}

// ResolveFrontierRoster picks the verified live OpenRouter frontier models.
func ResolveFrontierRoster(ctx context.Context) ([]ModelSpec, error) {
	byID, all, err := FetchOpenRouterCatalog(ctx)
	if err != nil {
		return nil, err
	}
	used := make(map[string]bool)
	var out []ModelSpec
	for _, grp := range DefaultFrontierCandidates {
		var chosen *OpenRouterCatalogModel
		for _, pref := range grp.Preferred {
			if m, ok := byID[pref]; ok && hasParam(m.SupportedParameters, "tools") && !used[m.ID] {
				mc := m
				chosen = &mc
				break
			}
		}
		if chosen == nil {
			prefix := strings.Split(grp.Preferred[0], "/")[0] + "/"
			for _, m := range all {
				if strings.HasPrefix(m.ID, prefix) && !strings.Contains(m.ID, ":") && hasParam(m.SupportedParameters, "tools") && !used[m.ID] {
					mc := m
					chosen = &mc
					break
				}
			}
		}
		if chosen != nil {
			used[chosen.ID] = true
			out = append(out, catalogToSpec(*chosen, grp.Creator, grp.LicenseType))
		}
	}
	return out, nil
}

func catalogToSpec(m OpenRouterCatalogModel, creator, licenseType string) ModelSpec {
	pCost, _ := strconv.ParseFloat(m.Pricing.Prompt, 64)
	cCost, _ := strconv.ParseFloat(m.Pricing.Completion, 64)
	disp := m.Name
	if idx := strings.Index(disp, ": "); idx != -1 {
		disp = strings.TrimSpace(disp[idx+2:])
	}
	if creator == "" {
		creator = inferCreator(m.ID)
	}
	if licenseType == "" {
		licenseType = inferLicense(m.ID)
	}
	return ModelSpec{
		Provider:            "openrouter",
		UpstreamModelID:     m.ID,
		PublicModelID:       m.ID,
		DisplayName:         disp,
		Creator:             creator,
		LicenseType:         licenseType,
		PromptPricePer1M:    pCost * 1_000_000.0,
		CompletionPrice1M:   cCost * 1_000_000.0,
		SupportsTemperature: hasParam(m.SupportedParameters, "temperature"),
	}
}

func inferCreator(id string) string {
	switch strings.Split(id, "/")[0] {
	case "openai":
		return "OpenAI"
	case "anthropic":
		return "Anthropic"
	case "google":
		return "Google"
	case "x-ai":
		return "xAI"
	case "deepseek":
		return "DeepSeek"
	case "meta-llama":
		return "Meta"
	case "mistralai":
		return "Mistral"
	default:
		return strings.Split(id, "/")[0]
	}
}

func inferLicense(id string) string {
	switch strings.Split(id, "/")[0] {
	case "deepseek", "meta-llama", "qwen":
		return "open-weight"
	default:
		return "proprietary"
	}
}

func hasParam(list []string, target string) bool {
	for _, s := range list {
		if s == target {
			return true
		}
	}
	return false
}

// ParseModelSpecs resolves user-supplied model spec strings (e.g. "ollama:deepseek-v4-pro:0813-cloud", "vertex:google/gemini-3.1-pro-preview").
func ParseModelSpecs(ctx context.Context, rawSpecs string) ([]ModelSpec, error) {
	items := strings.Split(rawSpecs, ",")
	var needCatalog bool
	for _, it := range items {
		it = strings.TrimSpace(it)
		if it != "" && !strings.HasPrefix(it, "vertex:") && !strings.HasPrefix(it, "ollama:") {
			needCatalog = true
		}
	}
	var catalog map[string]OpenRouterCatalogModel
	if needCatalog {
		c, _, err := FetchOpenRouterCatalog(ctx)
		if err == nil {
			catalog = c
		}
	}

	var out []ModelSpec
	for _, it := range items {
		it = strings.TrimSpace(it)
		if it == "" {
			continue
		}
		provider := "openrouter"
		modelID := it
		switch {
		case strings.HasPrefix(it, "ollama:"):
			provider = "ollama"
			modelID = strings.TrimPrefix(it, "ollama:")
		case strings.HasPrefix(it, "vertex:"):
			provider = "vertex"
			modelID = strings.TrimPrefix(it, "vertex:")
		case strings.HasPrefix(it, "openrouter:"):
			provider = "openrouter"
			modelID = strings.TrimPrefix(it, "openrouter:")
		}

		if provider == "ollama" {
			if !strings.HasSuffix(modelID, "-cloud") && !strings.HasSuffix(modelID, ":cloud") {
				return nil, fmt.Errorf("refusing non-cloud Ollama model %q (must end with :cloud or -cloud)", modelID)
			}
			if preset, ok := ollamaByUpstream[modelID]; ok {
				out = append(out, preset)
				continue
			}
			cleanID := strings.TrimSuffix(strings.TrimSuffix(modelID, "-cloud"), ":cloud")
			cleanID = paramTokenRe.ReplaceAllString(cleanID, "")
			out = append(out, ModelSpec{
				Provider:            "ollama",
				UpstreamModelID:     modelID,
				PublicModelID:       cleanID,
				ExplicitSlug:        SafeModelSlug("ollama", cleanID),
				DisplayName:         cleanID,
				Creator:             "Cloud",
				LicenseType:         "open-weight",
				SupportsTemperature: true,
			})
			continue
		}

		if provider == "vertex" {
			disp := KnownVertexDisplayNames[modelID]
			if disp == "" {
				disp = strings.TrimPrefix(modelID, "google/")
			}
			pubID := KnownVertexPublicIDs[modelID]
			if pubID == "" {
				pubID = modelID
			}
			pricing := KnownVertexPricingUSDPer1M[modelID]
			out = append(out, ModelSpec{
				Provider:            "vertex",
				UpstreamModelID:     modelID,
				PublicModelID:       pubID,
				ExplicitSlug:        SafeModelSlug("vertex", modelID),
				DisplayName:         disp,
				Creator:             "Google",
				LicenseType:         "proprietary",
				PromptPricePer1M:    pricing[0],
				CompletionPrice1M:   pricing[1],
				SupportsTemperature: true,
			})
			continue
		}

		if catalog != nil {
			if cm, ok := catalog[modelID]; ok {
				out = append(out, catalogToSpec(cm, inferCreator(modelID), inferLicense(modelID)))
				continue
			}
		}
		out = append(out, ModelSpec{
			Provider:            "openrouter",
			UpstreamModelID:     modelID,
			PublicModelID:       modelID,
			DisplayName:         modelID,
			Creator:             inferCreator(modelID),
			LicenseType:         inferLicense(modelID),
			SupportsTemperature: true,
		})
	}
	return out, nil
}

// Credentials holds resolved Ollama Cloud, OpenRouter, Vertex AI, and Voxell Forge credentials.
type Credentials struct {
	OllamaBaseURL string
	OpenRouterKey string
	ForgeAPIKey   string
	VertexProject string
	VertexLoc     string
	vertexSA      *serviceAccountKey

	mu          sync.Mutex
	cachedToken string
	tokenExpiry time.Time
}

type serviceAccountKey struct {
	ProjectID   string `json:"project_id"`
	ClientEmail string `json:"client_email"`
	PrivateKey  string `json:"private_key"`
	TokenURI    string `json:"token_uri"`
}

// LoadCredentials parses env vars and standard local config files without shell-sourcing.
func LoadCredentials(openRouterEnvFile, forgeEnvFile, ollamaBaseURL string) (*Credentials, error) {
	if strings.TrimSpace(ollamaBaseURL) == "" {
		ollamaBaseURL = strings.TrimSpace(os.Getenv("OLLAMA_CLOUD_BASE_URL"))
	}
	if ollamaBaseURL == "" {
		ollamaBaseURL = "http://127.0.0.1:11439/v1"
	}
	c := &Credentials{
		OllamaBaseURL: strings.TrimRight(ollamaBaseURL, "/"),
		OpenRouterKey: strings.TrimSpace(os.Getenv("OPENROUTER_API_KEY")),
		ForgeAPIKey:   strings.TrimSpace(os.Getenv("FORGE_API_KEY")),
		VertexLoc:     strings.TrimSpace(os.Getenv("VERTEX_LOCATION")),
	}
	if c.VertexLoc == "" {
		c.VertexLoc = "global"
	}

	if openRouterEnvFile == "" {
		if _, statErr := os.Stat(".env"); statErr == nil {
			openRouterEnvFile = ".env"
		} else if home, err := os.UserHomeDir(); err == nil {
			cand := filepath.Join(home, ".config", "voxell", "openrouter.env")
			if _, statErr := os.Stat(cand); statErr == nil {
				openRouterEnvFile = cand
			} else {
				openRouterEnvFile = filepath.Join(home, ".config", "openrouter.env")
			}
		}
	}
	if c.OpenRouterKey == "" && openRouterEnvFile != "" {
		if kv, err := parseDotEnvFile(openRouterEnvFile); err == nil {
			if v := kv["OPENROUTER_API_KEY"]; v != "" {
				c.OpenRouterKey = v
			}
		}
	}

	saRaw := strings.TrimSpace(os.Getenv("GOOGLE_SERVICE_ACCOUNT_JSON"))
	if forgeEnvFile != "" {
		if kv, err := parseDotEnvFile(forgeEnvFile); err == nil {
			if c.ForgeAPIKey == "" && kv["FORGE_API_KEY"] != "" {
				c.ForgeAPIKey = kv["FORGE_API_KEY"]
			}
			if c.ForgeAPIKey == "" && kv["SMOKE_API_KEY_SINGULARITY"] != "" {
				c.ForgeAPIKey = kv["SMOKE_API_KEY_SINGULARITY"]
			}
			if c.ForgeAPIKey == "" && kv["SMOKE_API_KEY_PRECISION"] != "" {
				c.ForgeAPIKey = kv["SMOKE_API_KEY_PRECISION"]
			}
			if saRaw == "" && kv["GOOGLE_SERVICE_ACCOUNT_JSON"] != "" {
				saRaw = kv["GOOGLE_SERVICE_ACCOUNT_JSON"]
			}
		}
	}
	if saRaw != "" {
		var sa serviceAccountKey
		if err := json.Unmarshal([]byte(saRaw), &sa); err != nil {
			var unquoted string
			if err2 := json.Unmarshal([]byte(`"`+saRaw+`"`), &unquoted); err2 == nil {
				_ = json.Unmarshal([]byte(unquoted), &sa)
			}
		}
		if sa.ClientEmail != "" && sa.PrivateKey != "" {
			if sa.TokenURI == "" {
				sa.TokenURI = "https://oauth2.googleapis.com/token"
			}
			c.vertexSA = &sa
			c.VertexProject = sa.ProjectID
		}
	}
	return c, nil
}

func parseDotEnvFile(path string) (map[string]string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	out := make(map[string]string)
	for _, raw := range strings.Split(string(b), "\n") {
		line := strings.TrimSpace(raw)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		line = strings.TrimPrefix(line, "export ")
		eq := strings.IndexByte(line, '=')
		if eq <= 0 {
			continue
		}
		k := strings.TrimSpace(line[:eq])
		v := strings.TrimSpace(line[eq+1:])
		if len(v) >= 2 && ((v[0] == '"' && v[len(v)-1] == '"') || (v[0] == '\'' && v[len(v)-1] == '\'')) {
			v = v[1 : len(v)-1]
		}
		out[k] = v
	}
	return out, nil
}

// VertexAccessToken returns a cached or freshly minted OAuth2 token for Vertex AI.
func (c *Credentials) VertexAccessToken() (string, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cachedToken != "" && time.Now().Add(2*time.Minute).Before(c.tokenExpiry) {
		return c.cachedToken, nil
	}
	if c.vertexSA == nil {
		return "", fmt.Errorf("GOOGLE_SERVICE_ACCOUNT_JSON not configured")
	}
	now := time.Now().Unix()
	hdr, _ := json.Marshal(map[string]string{"alg": "RS256", "typ": "JWT"})
	clm, _ := json.Marshal(map[string]any{
		"iss":   c.vertexSA.ClientEmail,
		"scope": "https://www.googleapis.com/auth/cloud-platform",
		"aud":   c.vertexSA.TokenURI,
		"iat":   now,
		"exp":   now + 3600,
	})
	unsigned := base64.RawURLEncoding.EncodeToString(hdr) + "." + base64.RawURLEncoding.EncodeToString(clm)
	block, _ := pem.Decode([]byte(c.vertexSA.PrivateKey))
	if block == nil {
		return "", fmt.Errorf("invalid PEM private_key in GOOGLE_SERVICE_ACCOUNT_JSON")
	}
	pkAny, err := x509.ParsePKCS8PrivateKey(block.Bytes)
	if err != nil {
		return "", err
	}
	rsaKey, ok := pkAny.(*rsa.PrivateKey)
	if !ok {
		return "", fmt.Errorf("service account key is not RSA")
	}
	sum := sha256.Sum256([]byte(unsigned))
	sig, err := rsa.SignPKCS1v15(nil, rsaKey, crypto.SHA256, sum[:])
	if err != nil {
		return "", err
	}
	jwt := unsigned + "." + base64.RawURLEncoding.EncodeToString(sig)

	client := &http.Client{Timeout: 15 * time.Second}
	resp, err := client.Post(c.vertexSA.TokenURI, "application/x-www-form-urlencoded",
		strings.NewReader("grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer&assertion="+jwt))
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	var tok struct {
		AccessToken string `json:"access_token"`
		ExpiresIn   int    `json:"expires_in"`
	}
	if err := json.Unmarshal(body, &tok); err != nil || tok.AccessToken == "" {
		return "", fmt.Errorf("oauth2 token exchange failed: %.200s", string(body))
	}
	if tok.ExpiresIn <= 0 {
		tok.ExpiresIn = 3500
	}
	c.cachedToken = tok.AccessToken
	c.tokenExpiry = time.Now().Add(time.Duration(tok.ExpiresIn) * time.Second)
	return c.cachedToken, nil
}

// ChatToolCall represents one OpenAI-format tool call returned by an assistant turn.
type ChatToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

// ChatTurnResponse captures one LLM API call response.
type ChatTurnResponse struct {
	Content          string
	ToolCalls        []ChatToolCall
	RawAssistantJSON json.RawMessage
	PromptTokens     int
	CompletionTokens int
	TotalTokens      int
	LatencyMs        int64
}

// CompleteChat executes a single Chat Completions call against Ollama Cloud, Vertex AI, or OpenRouter with retry on 429/5xx.
func CompleteChat(ctx context.Context, creds *Credentials, spec ModelSpec, messages []any, tools []map[string]any) (*ChatTurnResponse, error) {
	var endpoint string
	var bearer string
	var err error
	upstreamID := spec.EffectiveUpstreamID()

	switch spec.Provider {
	case "ollama":
		if !strings.HasSuffix(upstreamID, "-cloud") && !strings.HasSuffix(upstreamID, ":cloud") {
			return nil, fmt.Errorf("safety guard: refusing non-cloud Ollama model %q", upstreamID)
		}
		endpoint = creds.OllamaBaseURL + "/chat/completions"
		bearer = "ollama"
	case "vertex":
		bearer, err = creds.VertexAccessToken()
		if err != nil {
			return nil, err
		}
		host := "aiplatform.googleapis.com"
		if creds.VertexLoc != "" && creds.VertexLoc != "global" {
			host = creds.VertexLoc + "-aiplatform.googleapis.com"
		}
		endpoint = fmt.Sprintf("https://%s/v1/projects/%s/locations/%s/endpoints/openapi/chat/completions",
			host, creds.VertexProject, creds.VertexLoc)
	default:
		if creds.OpenRouterKey == "" {
			return nil, fmt.Errorf("OPENROUTER_API_KEY is not set")
		}
		bearer = creds.OpenRouterKey
		endpoint = "https://openrouter.ai/api/v1/chat/completions"
	}

	reqMap := map[string]any{
		"model":      upstreamID,
		"messages":   messages,
		"max_tokens": 8192,
	}
	if spec.SupportsTemperature {
		reqMap["temperature"] = 0
	}
	if len(tools) > 0 {
		reqMap["tools"] = tools
	}

	httpClient := &http.Client{Timeout: 180 * time.Second}
	var lastErr error
	for attempt := 0; attempt < 7; attempt++ {
		if attempt > 0 {
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(time.Duration(attempt*2500) * time.Millisecond):
			}
		}
		payload, _ := json.Marshal(reqMap)
		req, err := http.NewRequestWithContext(ctx, "POST", endpoint, bytes.NewReader(payload))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Authorization", "Bearer "+bearer)
		req.Header.Set("Content-Type", "application/json")
		if spec.Provider == "openrouter" {
			req.Header.Set("HTTP-Referer", "https://voxell.ai/leaderboard/")
			req.Header.Set("X-Title", "Voxell Frontier LLM Contradiction Leaderboard")
		}

		t0 := time.Now()
		resp, err := httpClient.Do(req)
		lat := time.Since(t0).Milliseconds()
		if err != nil {
			lastErr = err
			continue
		}
		respBytes, _ := io.ReadAll(resp.Body)
		resp.Body.Close()

		if resp.StatusCode == 400 && strings.Contains(strings.ToLower(string(respBytes)), "temperature") {
			delete(reqMap, "temperature")
			lastErr = fmt.Errorf("HTTP 400 temperature rejected, retrying")
			continue
		}
		if resp.StatusCode == 429 || resp.StatusCode >= 500 {
			lastErr = fmt.Errorf("HTTP %d (%s): %.240s", resp.StatusCode, upstreamID, string(respBytes))
			continue
		}
		if resp.StatusCode < 200 || resp.StatusCode >= 300 {
			return nil, fmt.Errorf("LLM HTTP %d (%s): %.300s", resp.StatusCode, upstreamID, string(respBytes))
		}

		var parsed struct {
			Choices []struct {
				FinishReason string          `json:"finish_reason"`
				Message      json.RawMessage `json:"message"`
			} `json:"choices"`
			Usage struct {
				PromptTokens     int `json:"prompt_tokens"`
				CompletionTokens int `json:"completion_tokens"`
				TotalTokens      int `json:"total_tokens"`
			} `json:"usage"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal(respBytes, &parsed); err != nil {
			return nil, fmt.Errorf("unmarshal LLM response: %w", err)
		}
		if parsed.Error != nil && parsed.Error.Message != "" {
			lastErr = fmt.Errorf("provider error (%s): %s", upstreamID, parsed.Error.Message)
			continue
		}
		if len(parsed.Choices) == 0 {
			lastErr = fmt.Errorf("empty choices array from %s: %.200s", upstreamID, string(respBytes))
			continue
		}

		var msg struct {
			Content   any            `json:"content"`
			Reasoning string         `json:"reasoning"`
			ToolCalls []ChatToolCall `json:"tool_calls"`
		}
		if len(parsed.Choices[0].Message) > 0 {
			if err := json.Unmarshal(parsed.Choices[0].Message, &msg); err != nil {
				return nil, fmt.Errorf("unmarshal choice message: %w", err)
			}
		}
		// Ensure every tool call has a non-empty ID so Turn 2 role:"tool" correlation always works.
		for idx := range msg.ToolCalls {
			if strings.TrimSpace(msg.ToolCalls[idx].ID) == "" {
				msg.ToolCalls[idx].ID = fmt.Sprintf("call_%d", idx+1)
			}
		}
		contentStr := extractContentString(msg.Content)
		if strings.TrimSpace(contentStr) == "" && len(msg.ToolCalls) == 0 && strings.TrimSpace(msg.Reasoning) != "" {
			contentStr = strings.TrimSpace(msg.Reasoning)
		}
		tot := parsed.Usage.TotalTokens
		if tot == 0 {
			tot = parsed.Usage.PromptTokens + parsed.Usage.CompletionTokens
		}
		return &ChatTurnResponse{
			Content:          contentStr,
			ToolCalls:        msg.ToolCalls,
			RawAssistantJSON: parsed.Choices[0].Message,
			PromptTokens:     parsed.Usage.PromptTokens,
			CompletionTokens: parsed.Usage.CompletionTokens,
			TotalTokens:      tot,
			LatencyMs:        lat,
		}, nil
	}
	return nil, lastErr
}

func extractContentString(v any) string {
	switch x := v.(type) {
	case string:
		return x
	case []any:
		var parts []string
		for _, item := range x {
			if m, ok := item.(map[string]any); ok {
				if t, _ := m["type"].(string); t == "text" {
					if s, ok := m["text"].(string); ok {
						parts = append(parts, s)
					}
				}
			}
		}
		return strings.Join(parts, "\n")
	default:
		return ""
	}
}
