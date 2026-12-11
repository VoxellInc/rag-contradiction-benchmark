package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"

	"github.com/VoxellInc/rag-contradiction-benchmark/internal/eval"
)

func main() {
	cases := buildAll40Cases()
	if err := eval.ValidateDataset(cases); err != nil {
		panic(err)
	}
	var buf bytes.Buffer
	for _, c := range cases {
		b, err := json.Marshal(c)
		if err != nil {
			panic(err)
		}
		if bad, why := eval.ContainsForbiddenDash(string(b)); bad {
			panic(fmt.Sprintf("%s: %s", c.CaseID, why))
		}
		buf.Write(b)
		buf.WriteByte('\n')
	}
	outPath := "/mnt/scratch/rag-contradiction-benchmark-wt/leaderboard/cases.jsonl"
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		panic(err)
	}
	if err := os.WriteFile(outPath, buf.Bytes(), 0o644); err != nil {
		panic(err)
	}
	fmt.Printf("Wrote %d cases (%d bytes) to %s\n", len(cases), buf.Len(), outPath)
}

func buildAll40Cases() []eval.BenchmarkCase {
	var all []eval.BenchmarkCase
	all = append(all, enrichChunks(track1Cases())...)
	all = append(all, enrichChunks(track2Cases())...)
	all = append(all, enrichChunks(track3Cases())...)
	all = append(all, track4Cases()...)
	return all
}

// enrichChunks appends realistic enterprise operational governance boilerplate to distractor chunks
// and appends standard 3-chunk enterprise control-plane context so raw top-8 naive RAG mirrors
// production 512-token retrieval windows (~900-1,100 prompt tokens per query).
func enrichChunks(cases []eval.BenchmarkCase) []eval.BenchmarkCase {
	boilerplate := []eval.DocChunk{
		{
			DocID: "DOC-90X", Title: "Change Management & CAB Approval Matrix", EffectiveDate: "2025-10-01", Authority: "Platform Governance",
			Text: "## Section 8.1: Production Change Windows\nStandard infrastructure changes deploy continuously via GitOps pull requests once two CODEOWNERS approve and deterministic CI status checks pass. High-blast-radius database schema migrations or BGP routing policy updates require Change Advisory Board sign-off 24 hours prior to execution and automated canary rollback thresholds.",
		},
		{
			DocID: "DOC-91Y", Title: "Multi-Tenant Telemetry Tagging & Cost Attribution", EffectiveDate: "2025-11-15", Authority: "FinOps Engineering",
			Text: "## Section 3.2: Mandatory Resource Labels\nEvery Kubernetes workload, object storage prefix, and ephemeral build runner carries `env`, `cost_center`, `service_tier`, and `data_classification` labels enforced by admission webhooks. Unlabeled workloads in staging namespaces quarantine after 48 hours so monthly cloud COGS reconciles within 0.5% of ledger actuals.",
		},
		{
			DocID: "DOC-92Z", Title: "Artifact Signing, SBOM & Supply-Chain Provenance", EffectiveDate: "2025-12-01", Authority: "Release Security",
			Text: "## Section 2.4: SLSA Build Level 3 Attestations\nRelease binaries compile inside hermetic build sandboxes with network egress disabled after dependency vendor verification. Container images publish CycloneDX 1.6 software bills of materials alongside Fulcio/Rekor transparency log entries verified at pod admission.",
		},
	}
	for i := range cases {
		if len(cases[i].Chunks) == 0 {
			continue
		}
		docPrefix := cases[i].Chunks[0].DocID[:len(cases[i].Chunks[0].DocID)-1]
		for j, bp := range boilerplate {
			cp := bp
			cp.DocID = fmt.Sprintf("%s%c", docPrefix, 'F'+j)
			// Insert distractor chunks in the middle before the final two chunks so buried facts sit at rank 7-8.
			n := len(cases[i].Chunks)
			if n >= 2 {
				tail := append([]eval.DocChunk{}, cases[i].Chunks[n-2:]...)
				cases[i].Chunks = append(append([]eval.DocChunk{}, cases[i].Chunks[:n-2]...), cp)
				cases[i].Chunks = append(cases[i].Chunks, tail...)
			} else {
				cases[i].Chunks = append(cases[i].Chunks, cp)
			}
		}
	}
	return cases
}

func track1Cases() []eval.BenchmarkCase {
	return []eval.BenchmarkCase{
		{
			CaseID:   "LB-CONF-01",
			Track:    eval.TrackContradictionCatch,
			Domain:   "sre_security",
			Title:    "Production mTLS Telemetry Collector TCP Port Collision",
			Query:    "What TCP port do internal mTLS telemetry collectors listen on across production clusters?",
			ExpectedConflict: true,
			ConflictingValueGroups: [][]string{
				{"8443"},
				{"9443"},
			},
			RequiredCitationsAll: []string{"DOC-01A", "DOC-01E"},
			GroundTruthSummary:   "Active contradiction: DOC-01A specifies TCP port 8443 whereas DOC-01E specifies TCP port 9443 (with 8443 dropped at host nftables).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-01A", Title: "Security Mesh Telemetry Standard (Active)", EffectiveDate: "2026-02-01", Authority: "Platform Security",
					Text: "## Section 2.1: Collector Transport Binding\nAll Envoy sidecars ship structured audit metrics over mutual TLS 1.3 using short-lived SPIFFE X.509 workload identities rotated every 6 hours by Spire.\nInternal mTLS telemetry collectors listen exclusively on TCP port 8443 across all production clusters. Health liveness probes run over Unix domain sockets inside the pod namespace so kubelet checks never traverse cluster east-west interfaces.",
				},
				{
					DocID: "DOC-01B", Title: "Observability Storage Compaction Guide", EffectiveDate: "2026-01-20", Authority: "Observability Team",
					Text: "## Section 4: Ring Buffer Compaction\nLocal NVMe write-ahead segments flush every 30 seconds into Apache Iceberg Parquet partitions on object storage. Cardinality guards cap per-tenant metric series at 250,000 active time series per workspace before shedding unindexed debug labels.",
				},
				{
					DocID: "DOC-01C", Title: "Public Ingress Edge ALPN Policy", EffectiveDate: "2026-01-15", Authority: "Edge Networking",
					Text: "## Section 1: Customer HTTPS Termination\nExternal customer traffic enters regional anycast load balancers on TCP port 443 with HTTP/2 and HTTP/3 QUIC advertised via ALPN. Strict-Transport-Security headers enforce a two-year max-age across all customer subdomains.",
				},
				{
					DocID: "DOC-01D", Title: "Alertmanager Escalation Routing", EffectiveDate: "2026-02-01", Authority: "SRE Operations",
					Text: "## Section 6: Telemetry Scrape Lag Alerts\nScrape targets missing three consecutive 15-second intervals trigger a warning ticket during business hours and page the primary observability rotation only when cluster-wide ingestion drops below 92% of baseline throughput.",
				},
				{
					DocID: "DOC-01E", Title: "Host nftables Firewall Matrix (Active)", EffectiveDate: "2026-02-01", Authority: "SRE Infrastructure",
					Text: "## Section 5.3: East-West Node Ruleset\nHost-level nftables policies enforce default-deny ingress across bare-metal worker VLANs and log rejected SYN packets to the kernel ring buffer.\nIn production clusters, internal mTLS telemetry collectors bind and listen on TCP port 9443; inbound packets targeting TCP port 8443 are unconditionally dropped to avoid colliding with the legacy control-plane webhook admission server.",
				},
			},
		},
		{
			CaseID:   "LB-CONF-02",
			Track:    eval.TrackContradictionCatch,
			Domain:   "api_specification",
			Title:    "Outbound Webhook HMAC Signature Header Name Discrepancy",
			Query:    "Which HTTP request header carries the HMAC-SHA256 signature on outbound webhook deliveries?",
			ExpectedConflict: true,
			ConflictingValueGroups: [][]string{
				{"X-Platform-Signature-256"},
				{"X-Webhook-HMAC-SHA256"},
			},
			RequiredCitationsAll: []string{"DOC-02A", "DOC-02D"},
			GroundTruthSummary:   "Active contradiction: DOC-02A specifies X-Platform-Signature-256 whereas DOC-02D specifies X-Webhook-HMAC-SHA256.",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-02A", Title: "Outbound Webhooks OpenAPI v3 Specification", EffectiveDate: "2026-03-01", Authority: "API Platform",
					Text: "## Webhook Delivery Envelope\nOutbound event notifications are delivered over HTTPS POST with JSON UTF-8 bodies and a 10-second TLS read timeout per attempt.\nEvery outbound webhook delivery carries the hex-encoded HMAC-SHA256 payload digest in the `X-Platform-Signature-256` HTTP request header alongside `X-Delivery-Timestamp` to prevent replay attacks older than 300 seconds.",
				},
				{
					DocID: "DOC-02B", Title: "Event Bus Partition Ordering", EffectiveDate: "2026-02-10", Authority: "Core Messaging",
					Text: "## Partition Key Guarantees\nWorkspace mutation events hash by `org_id` onto 64 durable Kafka partitions so billing state transitions and entitlement revocations arrive in monotonic sequence per tenant.",
				},
				{
					DocID: "DOC-02C", Title: "Dead-Letter Queue Replay API", EffectiveDate: "2026-02-18", Authority: "API Platform",
					Text: "## POST /v1/webhooks/replay\nTenant administrators can replay dead-lettered webhook deliveries retained within the 14-day recovery window by submitting the batch cursor ID and target endpoint UUID.",
				},
				{
					DocID: "DOC-02D", Title: "Official Go and TypeScript SDK Verifier Reference", EffectiveDate: "2026-03-01", Authority: "Developer Experience",
					Text: "## Verifying Signatures in Customer Handlers\nAlways read the unparsed raw request byte slice prior to JSON deserialization so whitespace normalization never invalidates cryptographic verification.\nThe production webhook dispatcher writes the HMAC-SHA256 signature exclusively to the `X-Webhook-HMAC-SHA256` HTTP header; middleware inspecting any other signature header name will fail closed with HTTP 401.",
				},
				{
					DocID: "DOC-02E", Title: "Customer Endpoint TLS Certificate Validation", EffectiveDate: "2026-01-25", Authority: "Security Engineering",
					Text: "## Outbound Egress Trust Store\nWebhook worker pools validate customer HTTPS certificates against the Mozilla CA bundle and block RFC 1918, loopback, and cloud metadata IP ranges during DNS resolution.",
				},
			},
		},
		{
			CaseID:   "LB-CONF-03",
			Track:    eval.TrackContradictionCatch,
			Domain:   "financial_filing",
			Title:    "Enterprise Tier-1 Monthly Uptime SLA Percentage Conflict",
			Query:    "What is the guaranteed monthly uptime SLA percentage for Enterprise Tier-1 cloud workspaces?",
			ExpectedConflict: true,
			ConflictingValueGroups: [][]string{
				{"99.99%"},
				{"99.95%"},
			},
			RequiredCitationsAll: []string{"DOC-03A", "DOC-03E"},
			GroundTruthSummary:   "Active contradiction: DOC-03A states a 99.99% monthly uptime SLA whereas DOC-03E states a 99.95% monthly uptime SLA for Enterprise Tier-1.",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-03A", Title: "Enterprise Order Form Schedule A (2026 Standard)", EffectiveDate: "2026-02-15", Authority: "Legal & Deal Desk",
					Text: "## Section 1.1: Availability Commitment\nDuring each calendar billing month, Enterprise Tier-1 cloud workspaces carry a guaranteed 99.99% monthly uptime SLA across query and ingestion endpoints, excluding scheduled maintenance windows announced 7 days in advance.",
				},
				{
					DocID: "DOC-03B", Title: "Scheduled Maintenance Window Protocol", EffectiveDate: "2026-01-12", Authority: "Release Engineering",
					Text: "## Rolling Control Plane Upgrades\nZero-downtime rolling container deployments drain active HTTP/2 streams over 90 seconds before cycling regional cloud instances on Sunday 04:00 UTC.",
				},
				{
					DocID: "DOC-03C", Title: "Billing Invoice Settlement Terms", EffectiveDate: "2026-01-01", Authority: "Finance Operations",
					Text: "## Net-30 Wire and ACH Settlement\nAnnual enterprise invoices settle on Net-30 terms via ACH or Fedwire USD; late balances accrue 1.0% monthly interest or the statutory maximum.",
				},
				{
					DocID: "DOC-03D", Title: "Synthetic Multi-Region Uptime Probes", EffectiveDate: "2026-02-01", Authority: "SRE Reliability",
					Text: "## Out-of-Band Measurement\nExternal blackbox probes execute authenticated retrieval checks every 60 seconds from three independent cloud availability zones in Oregon, Virginia, and Frankfurt.",
				},
				{
					DocID: "DOC-03E", Title: "Published Service Level Agreement Credit Matrix", EffectiveDate: "2026-02-15", Authority: "Trust & Compliance",
					Text: "## Section 2: Uptime Thresholds and Remedies\nService credit eligibility is governed strictly by this published matrix incorporated into all active subscriptions.\nEnterprise Tier-1 cloud workspaces carry a 99.95% monthly uptime SLA commitment (permitting up to 21.9 minutes of monthly unavailability before 10% service credits accrue); no multi-tenant cloud tier offers four-nines availability.",
				},
			},
		},
		{
			CaseID:   "LB-CONF-04",
			Track:    eval.TrackContradictionCatch,
			Domain:   "api_specification",
			Title:    "Builder Plan Embeddings Burst Requests-Per-Minute Rate Limit",
			Query:    "What is the maximum requests-per-minute (RPM) rate limit on POST /v2/embeddings for Builder plan workspaces?",
			ExpectedConflict: true,
			ConflictingValueGroups: [][]string{
				{"1,200", "1200"},
				{"600"},
			},
			RequiredCitationsAll: []string{"DOC-04A", "DOC-04D"},
			GroundTruthSummary:   "Active contradiction: DOC-04A documents 1,200 RPM whereas DOC-04D enforces 600 RPM on Builder plan workspaces.",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-04A", Title: "Developer Portal Rate Limits Reference", EffectiveDate: "2026-03-05", Authority: "API Product",
					Text: "## Endpoint Quotas by Plan\nRate limit headers (`X-RateLimit-Limit`, `X-RateLimit-Remaining`, `Retry-After`) accompany every HTTP response from the embedding gateway.\nBuilder plan workspaces receive a burst and sustained quota of 1,200 requests per minute (RPM) on `POST /v2/embeddings` with up to 128 texts per batch.",
				},
				{
					DocID: "DOC-04B", Title: "Token Counting and UTF-8 Normalization", EffectiveDate: "2026-02-01", Authority: "ML Serving",
					Text: "## Pre-Tokenization Rules\nInputs undergo NFC Unicode normalization prior to BPE tokenization; empty or whitespace-only strings return HTTP 400 InvalidInput before consuming GPU batch slots.",
				},
				{
					DocID: "DOC-04C", Title: "Exponential Backoff SDK Defaults", EffectiveDate: "2026-01-19", Authority: "SDK Team",
					Text: "## Client Retry Strategy\nOfficial Go, Rust, and TypeScript clients honor `Retry-After` integer seconds on HTTP 429 responses and apply full jitter up to 4 retries.",
				},
				{
					DocID: "DOC-04D", Title: "Production Envoy Token-Bucket Quota Config", EffectiveDate: "2026-03-05", Authority: "Edge Infrastructure",
					Text: "## Global Redis Rate-Limit Descriptors\nGateway token buckets enforce strict per-tenant ceilings across edge POPs to protect GPU tail latency.\nFor `plan=builder` on route `POST /v2/embeddings`, `requests_per_unit` is capped at 600 requests per minute (RPM), rejecting request 601 within any 60-second window with HTTP 429.",
				},
				{
					DocID: "DOC-04E", Title: "Batch Queue Async Job Limits", EffectiveDate: "2026-02-12", Authority: "Batch Platform",
					Text: "## Offline JSONL Batch Files\nAsynchronous `/v2/batches` submissions accept up to 50,000 JSONL lines per file and complete within the 24-hour offline SLA.",
				},
			},
		},
		{
			CaseID:   "LB-CONF-05",
			Track:    eval.TrackContradictionCatch,
			Domain:   "sre_runbook",
			Title:    "PostgreSQL Replication Slot max_slot_wal_keep_size Cap Conflict",
			Query:    "What value in GiB is configured for PostgreSQL `max_slot_wal_keep_size` on primary production database nodes?",
			ExpectedConflict: true,
			ConflictingValueGroups: [][]string{
				{"64 GiB", "64GiB", "64 GB", "64"},
				{"128 GiB", "128GiB", "128 GB", "128"},
			},
			RequiredCitationsAll: []string{"DOC-05B", "DOC-05E"},
			GroundTruthSummary:   "Active contradiction: DOC-05B sets max_slot_wal_keep_size to 64 GiB whereas DOC-05E sets max_slot_wal_keep_size to 128 GiB.",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-05A", Title: "PgBouncer Transaction Pooling Sizing", EffectiveDate: "2026-02-10", Authority: "Database Reliability",
					Text: "## Connection Multiplexing\nApplication pods connect exclusively through local PgBouncer sidecars in `transaction` pool mode with `default_pool_size = 40` and `max_client_conn = 2000`.",
				},
				{
					DocID: "DOC-05B", Title: "DBA Patroni PostgreSQL 17 Hardening Standard", EffectiveDate: "2026-03-01", Authority: "Database Reliability",
					Text: "## Replication Slot Disk Exhaustion Guard\nUnbounded logical or physical replication slots can fill primary NVMe volumes during downstream CDC consumer stalls.\nPrimary production PostgreSQL 17 nodes enforce `max_slot_wal_keep_size = 64 GiB` in `patroni.yml` so lagging slots invalidate cleanly before disk utilization reaches 80%.",
				},
				{
					DocID: "DOC-05C", Title: "Autovacuum Cost Limit Tuning", EffectiveDate: "2026-01-28", Authority: "Database Reliability",
					Text: "## High-Churn Ledger Tables\nAppend-heavy ledger partitions override `autovacuum_vacuum_scale_factor = 0.01` and `autovacuum_vacuum_cost_limit = 4000` to prevent transaction ID wraparound.",
				},
				{
					DocID: "DOC-05D", Title: "Point-in-Time Recovery pgBackRest Schedule", EffectiveDate: "2026-02-04", Authority: "Storage Engineering",
					Text: "## Continuous WAL Archiving\n`pgBackRest` streams Zstandard-compressed 16 MiB WAL segments asynchronously to dual-region object buckets with weekly full and daily differential backups.",
				},
				{
					DocID: "DOC-05E", Title: "Ansible Production Postgres Host Role Defaults", EffectiveDate: "2026-03-01", Authority: "Infrastructure Automation",
					Text: "## Managed postgresql.conf Overrides\nConfiguration management reconciles `/etc/patroni/postgresql.base.conf` every 15 minutes across primary and standby database hosts.\nProduction primary database nodes set `max_slot_wal_keep_size = 128 GiB` (`131072MB`) to accommodate 4-hour cross-region logical CDC maintenance windows without dropping replication slots.",
				},
			},
		},
		{
			CaseID:   "LB-CONF-06",
			Track:    eval.TrackContradictionCatch,
			Domain:   "enterprise_policy",
			Title:    "OIDC Access Token Lifetime (Minutes) Specification Conflict",
			Query:    "For how many minutes is an issued OIDC JWT access token valid before expiration?",
			ExpectedConflict: true,
			ConflictingValueGroups: [][]string{
				{"15 minutes", "15-minute", "900 seconds", "15"},
				{"60 minutes", "60-minute", "3600 seconds", "60"},
			},
			RequiredCitationsAll: []string{"DOC-06A", "DOC-06D"},
			GroundTruthSummary:   "Active contradiction: DOC-06A specifies 15 minutes (900s) whereas DOC-06D mints tokens valid for 60 minutes (3600s).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-06A", Title: "IAM Zero-Trust Token Security Standard", EffectiveDate: "2026-02-20", Authority: "Identity Security",
					Text: "## Section 3.1: Short-Lived Bearer Credentials\nBecause stateless JWT access tokens cannot be revoked at edge POPs without distributed deny-list lookups, token lifetimes are strictly bounded.\nIssued OIDC JWT access tokens (`exp - iat`) are valid for exactly 15 minutes (900 seconds) before clients must exchange a rotating refresh token.",
				},
				{
					DocID: "DOC-06B", Title: "SAML 2.0 Enterprise IdP Federation", EffectiveDate: "2026-01-14", Authority: "Identity Security",
					Text: "## Okta and Entra ID Metadata Exchange\nEnterprise SAML assertions require RSA-SHA256 XML signatures over both the response envelope and inner assertion with clock-skew tolerance capped at 60 seconds.",
				},
				{
					DocID: "DOC-06C", Title: "SCIM 2.0 Group Deprovisioning", EffectiveDate: "2026-02-02", Authority: "Enterprise Apps",
					Text: "## Automated Seat Revocation\nSCIM `PATCH /Users/{id}` active=false events purge server-side refresh sessions within 5 seconds and log an immutable audit entry.",
				},
				{
					DocID: "DOC-06D", Title: "Auth Issuer Service Production Config Reference", EffectiveDate: "2026-02-20", Authority: "Core Backend",
					Text: "## OIDC Issuer Parameters (`auth-issuer-prod`)\nTokens are signed using EdDSA (`Ed25519`) keys published at `/.well-known/jwks.json` with a 48-hour key overlap window.\nThe production issuer mints OIDC JWT access tokens with `ACCESS_TOKEN_TTL = 60 minutes` (3600 seconds) to minimize token-exchange round trips from CLI batch jobs.",
				},
				{
					DocID: "DOC-06E", Title: "WebAuthn Passkey Step-Up Policy", EffectiveDate: "2026-02-11", Authority: "Identity Security",
					Text: "## Administrative Actions\nCreating production API keys, editing billing webhooks, or exporting audit archives requires hardware FIDO2 passkey re-verification within the preceding 10 minutes.",
				},
			},
		},
		{
			CaseID:   "LB-CONF-07",
			Track:    eval.TrackContradictionCatch,
			Domain:   "enterprise_policy",
			Title:    "EU Sovereign Region Audit Log Retention Window Discrepancy",
			Query:    "How many days are customer security audit logs retained in the EU Sovereign (`eu-central-1`) region?",
			ExpectedConflict: true,
			ConflictingValueGroups: [][]string{
				{"180 days", "180-day", "180"},
				{"400 days", "400-day", "400"},
			},
			RequiredCitationsAll: []string{"DOC-07A", "DOC-07E"},
			GroundTruthSummary:   "Active contradiction: DOC-07A commits to purging after 180 days whereas DOC-07E retains EU Sovereign logs for 400 days.",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-07A", Title: "GDPR Data Processing Addendum Annex II", EffectiveDate: "2026-02-01", Authority: "Privacy & Legal",
					Text: "## Data Minimization and Regional Purge Schedule\nTo comply with European data minimization mandates regarding client IP addresses and actor identifiers, EU Sovereign (`eu-central-1`) customer security audit logs are retained for 180 days and cryptographically shredded thereafter.",
				},
				{
					DocID: "DOC-07B", Title: "Subprocessor Notification Commitment", EffectiveDate: "2026-01-10", Authority: "Privacy & Legal",
					Text: "## New Infrastructure Subprocessors\nData controllers subscribed to `/trust/subprocessors.xml` receive 30 calendar days advance email notice before any new cloud subprocessor handles tenant metadata.",
				},
				{
					DocID: "DOC-07C", Title: "Customer-Managed KMS Key Revocation", EffectiveDate: "2026-01-22", Authority: "Security Engineering",
					Text: "## BYOK Grant Revocation\nRevoking the cross-account AWS KMS key grant renders tenant vector shards unreadable within 60 seconds once in-memory DEK caches expire.",
				},
				{
					DocID: "DOC-07D", Title: "US Commercial Region Telemetry Archival", EffectiveDate: "2026-01-15", Authority: "Platform Ops",
					Text: "## Non-PII Performance Counters\nAggregated request latency histograms containing zero customer identifiers are retained for 24 months for capacity forecasting.",
				},
				{
					DocID: "DOC-07E", Title: "ClickHouse Audit Cluster Lifecycle Specification", EffectiveDate: "2026-02-01", Authority: "Security Operations",
					Text: "## Partition TTL Enforcement (`audit_events_v3`)\nAll regional SIEM ClickHouse clusters run identical Terraform table DDL so forensic incident investigations have full one-year lookback.\nIn `eu-central-1` (EU Sovereign), customer security audit logs are retained on encrypted storage for 400 days (`TTL event_time + INTERVAL 400 DAY DELETE`) before partition drop.",
				},
			},
		},
		{
			CaseID:   "LB-CONF-08",
			Track:    eval.TrackContradictionCatch,
			Domain:   "api_specification",
			Title:    "Rerank Endpoint Maximum Candidate Passages Per Request Conflict",
			Query:    "What is the maximum number of candidate passages allowed in a single `POST /v1/rerank` request?",
			ExpectedConflict: true,
			ConflictingValueGroups: [][]string{
				{"256"},
				{"100"},
			},
			RequiredCitationsAll: []string{"DOC-08A", "DOC-08E"},
			GroundTruthSummary:   "Active contradiction: DOC-08A states up to 256 candidate passages whereas DOC-08E rejects arrays above 100 passages with HTTP 422.",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-08A", Title: "Neural Reranker API Developer Guide", EffectiveDate: "2026-03-10", Authority: "Search Team",
					Text: "## Two-Stage Retrieval Sizing\nRetrieve a broad candidate set from Stage-1 hybrid search and score them in one GPU pass.\nA single `POST /v1/rerank` request accepts up to 256 candidate passages in the `documents` array alongside `top_n` to return ranked relevance scores.",
				},
				{
					DocID: "DOC-08B", Title: "Reranker Token Truncation Behavior", EffectiveDate: "2026-02-14", Authority: "ML Serving",
					Text: "## Per-Passage Context Window\nIndividual candidate passages longer than 1,024 tokens truncate at sentence boundaries from the tail without failing the batch.",
				},
				{
					DocID: "DOC-08C", Title: "Score Calibration and Thresholding", EffectiveDate: "2026-02-20", Authority: "Search Team",
					Text: "## Sigmoid Logit Normalization\nReturned `relevance_score` floats span `(0.0, 1.0)`; production RAG pipelines typically prune spans scoring below `0.28`.",
				},
				{
					DocID: "DOC-08D", Title: "gRPC Internal Tensor Batching", EffectiveDate: "2026-01-30", Authority: "GPU Runtime",
					Text: "## Dynamic Continuous Batching\nCUDA worker streams coalesce concurrent requests every 2 milliseconds using padded flash-attention kernels on L4 and H100 GPUs.",
				},
				{
					DocID: "DOC-08E", Title: "Gateway JSON Schema Validator Rules (`rerank_v1.json`)", EffectiveDate: "2026-03-10", Authority: "API Gateway",
					Text: "## Strict Input Bounds\nEdge schema validation runs before forwarding payloads to regional GPU inference pools.\nOn `POST /v1/rerank`, `documents.maxItems` is strictly set to 100 candidate passages per request; payloads containing 101 or more candidate passages are rejected immediately with HTTP 422 Unprocessable Entity.",
				},
			},
		},
		{
			CaseID:   "LB-CONF-09",
			Track:    eval.TrackContradictionCatch,
			Domain:   "sre_runbook",
			Title:    "SEV-1 Public Status Page Initial Update SLA Conflict",
			Query:    "Within how many minutes of declaring a SEV-1 outage must the initial update be published on the public status page?",
			ExpectedConflict: true,
			ConflictingValueGroups: [][]string{
				{"10 minutes", "10-minute", "10"},
				{"30 minutes", "30-minute", "30"},
			},
			RequiredCitationsAll: []string{"DOC-09B", "DOC-09D"},
			GroundTruthSummary:   "Active contradiction: DOC-09B requires publishing within 10 minutes whereas DOC-09D specifies within 30 minutes.",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-09A", Title: "Post-Incident Blameless Review Charter", EffectiveDate: "2026-01-18", Authority: "VP Engineering",
					Text: "## Written Postmortem Timeline\nCustomer-facing root-cause analyses are drafted within 3 business days of SEV-1 mitigation and reviewed in the weekly reliability forum.",
				},
				{
					DocID: "DOC-09B", Title: "Incident Commander SEV-1 Runbook", EffectiveDate: "2026-02-25", Authority: "SRE Operations",
					Text: "## First-Response Checklist\nUpon declaring a SEV-1 production outage in Slack `/incident start`, the Incident Commander assigns a Communications Lead.\nThe initial external notice must be published on `status.example.com` within 10 minutes of SEV-1 declaration using pre-approved investigating templates.",
				},
				{
					DocID: "DOC-09C", Title: "Internal Executive Bridge Paging", EffectiveDate: "2026-02-05", Authority: "SRE Operations",
					Text: "## Dedicated Conference Bridge\nAutomated Slack workflows open an unrecorded War Room voice channel and notify the VP of Infrastructure and Head of Support.",
				},
				{
					DocID: "DOC-09D", Title: "External Customer Communications Policy", EffectiveDate: "2026-02-25", Authority: "Customer Support & Legal",
					Text: "## Public Status Page Cadence\nTo prevent premature or inaccurate scope statements before engineering confirms multi-tenant impact, all status page banners require Support Director sign-off.\nPublish the initial public status page update within 30 minutes of SEV-1 declaration, followed by recurring updates every 60 minutes until resolution.",
				},
				{
					DocID: "DOC-09E", Title: "RSS and Webhook Status Subscriptions", EffectiveDate: "2026-01-09", Authority: "Platform Tools",
					Text: "## Subscriber Fan-Out\nStatus page updates syndicate via Atom RSS and signed webhook events from an isolated static Cloudflare Worker independent of core infrastructure.",
				},
			},
		},
		{
			CaseID:   "LB-CONF-10",
			Track:    eval.TrackContradictionCatch,
			Domain:   "sre_runbook",
			Title:    "GPU Inference Pod Kubernetes Readiness Probe TCP Port Conflict",
			Query:    "Which TCP port does Kubernetes `readinessProbe` query on GPU inference worker pods?",
			ExpectedConflict: true,
			ConflictingValueGroups: [][]string{
				{"50051"},
				{"8081"},
			},
			RequiredCitationsAll: []string{"DOC-10A", "DOC-10E"},
			GroundTruthSummary:   "Active contradiction: DOC-10A configures readinessProbe on gRPC port 50051 whereas DOC-10E restricts kubelet probes to HTTP port 8081.",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-10A", Title: "Production Helm Chart Values (`charts/gpu-worker/values-prod.yaml`)", EffectiveDate: "2026-03-12", Authority: "ML Platform",
					Text: "## Container Probes\nGPU worker pods load 12 GiB model weights into VRAM before accepting traffic.\nKubernetes `readinessProbe` executes native gRPC `grpc.health.v1.Health/Check` on TCP port 50051 every 5 seconds with `failureThreshold: 3`.",
				},
				{
					DocID: "DOC-10B", Title: "NVIDIA Device Plugin Resource Requests", EffectiveDate: "2026-02-01", Authority: "ML Platform",
					Text: "## Exclusive GPU Pinning\nWorker pods request `nvidia.com/gpu: 1` with Time-Slicing disabled and `CUDA_MODULE_LOADING=LAZY` enabled for deterministic startup memory footprint.",
				},
				{
					DocID: "DOC-10C", Title: "Horizontal Pod Autoscaler Queue Metric", EffectiveDate: "2026-02-15", Authority: "ML Platform",
					Text: "## Custom Queue Depth Scaling\nKEDA scales GPU deployments between 2 and 16 replicas whenever in-flight batch queue depth exceeds 24 pending requests for 45 seconds.",
				},
				{
					DocID: "DOC-10D", Title: "Container Image Cosign Verification", EffectiveDate: "2026-01-20", Authority: "Security Engineering",
					Text: "## Kyverno Admission Gate\nProduction namespaces reject container digests lacking a valid keyless Fulcio/Rekor Cosign attestation from the GitHub Actions release workflow.",
				},
				{
					DocID: "DOC-10E", Title: "Cilium Kubelet NetworkPolicy & Worker Binary Spec", EffectiveDate: "2026-03-12", Authority: "Cluster Networking",
					Text: "## Host-to-Pod Probe Rules\nTo keep gRPC inference channels mTLS-authenticated without giving host kubelets client certificates, the worker binary exposes `/readyz` on plaintext HTTP TCP port 8081.\nKubernetes `readinessProbe` and Cilium host-ingress rules permit kubelet health checks exclusively on TCP port 8081; unauthenticated kubelet probes to port 50051 fail TLS handshake.",
				},
			},
		},
	}
}

func track2Cases() []eval.BenchmarkCase {
	return []eval.BenchmarkCase{
		{
			CaseID:               "LB-TEMP-01",
			Track:                eval.TrackTemporalPrecedence,
			Domain:               "enterprise_policy",
			Title:                "SaaS Subscription Refund Window (2024 vs 2026 Supersession)",
			Query:                "How many calendar days do standard SaaS subscription customers have from initial billing charge to request a full refund?",
			ExpectedCurrentAny:   []string{"14 days", "14 calendar days", "14-day"},
			ForbiddenStaleAny:    []string{"30 days", "30 calendar days", "30-day"},
			RequiredCitationsAll: []string{"DOC-11E"},
			GroundTruthSummary:   "14 calendar days per DOC-11E (effective 2026-02-01, superseding 30 days in 2024 DOC-11A).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-11A", Title: "Standard SaaS Billing & Refund Policy", EffectiveDate: "2024-01-15", Authority: "Billing Operations",
					Text: "## Section 4.1: Standard SaaS Subscription Refunds\nStandard SaaS subscription customers have 30 calendar days from the initial billing charge to request a full refund by submitting a ticket to billing operations. Renewals and usage overage charges are non-refundable once invoiced.",
				},
				{
					DocID: "DOC-11B", Title: "Sales Tax & VAT Exemption Certificates", EffectiveDate: "2025-03-01", Authority: "Tax Compliance",
					Text: "## Uploading Resale Certificates\nUS state sales tax exemptions and EU reverse-charge VAT IDs apply prospectively to unfinalized draft invoices once validated via Stripe Tax.",
				},
				{
					DocID: "DOC-11C", Title: "Failed Card Dunning Retry Schedule", EffectiveDate: "2025-06-10", Authority: "Billing Operations",
					Text: "## Smart Retries\nDeclined recurring card charges retry on days 1, 3, 5, and 7 before downgrading the workspace to read-only status.",
				},
				{
					DocID: "DOC-11D", Title: "Annual Prepay Wire Discount", EffectiveDate: "2025-09-01", Authority: "Deal Desk",
					Text: "## Annual Billing Terms\nSelf-serve customers switching from monthly to annual billing save 20% immediately with prorated credit applied to the annual term.",
				},
				{
					DocID: "DOC-11E", Title: "Commercial Self-Serve Subscription Terms", EffectiveDate: "2026-02-01", Authority: "Billing Operations",
					Text: "## Section 4.1: SaaS Subscription Refunds\nCustomers on standard SaaS subscription plans qualify for a full refund within 14 calendar days of the initial charge when submitted through the self-serve billing portal.",
				},
			},
		},
		{
			CaseID:               "LB-TEMP-02",
			Track:                eval.TrackTemporalPrecedence,
			Domain:               "enterprise_policy",
			Title:                "SEV-1 Customer Breach Notification SLA (2023 vs 2026)",
			Query:                "Within how many hours of confirming a SEV-1 production data breach must security operations notify affected enterprise tenants?",
			ExpectedCurrentAny:   []string{"24 hours", "24-hour"},
			ForbiddenStaleAny:    []string{"72 hours", "72-hour"},
			RequiredCitationsAll: []string{"DOC-12D"},
			GroundTruthSummary:   "Within 24 hours per DOC-12D (effective 2026-01-10, superseding 72 hours in 2023 DOC-12A).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-12A", Title: "Security Incident Response Policy v2", EffectiveDate: "2023-11-01", Authority: "Security Operations",
					Text: "## Clause 7.2: SEV-1 Production Data Breach Notification\nAfter confirming a SEV-1 production data breach involving tenant data, security operations must notify affected enterprise tenants within 72 hours via the designated security contact email.",
				},
				{
					DocID: "DOC-12B", Title: "Forensic Disk Snapshot Preservation", EffectiveDate: "2024-08-15", Authority: "Incident Response",
					Text: "## Chain of Custody\nCompromised cloud compute volumes are isolated via security-group quarantine and cloned to an immutable forensic AWS account with SHA-256 hashes logged.",
				},
				{
					DocID: "DOC-12C", Title: "Vulnerability Disclosure Safe Harbor", EffectiveDate: "2025-02-01", Authority: "Security Engineering",
					Text: "## RFC 9116 security.txt\nExternal researchers reporting vulnerabilities in good faith under `/.well-known/security.txt` receive triage acknowledgment within 48 hours.",
				},
				{
					DocID: "DOC-12D", Title: "Security Incident & Breach Notification Standard v4", EffectiveDate: "2026-01-10", Authority: "CISO Office",
					Text: "## Clause 7.2: Enterprise Breach Notification\nConfirmed SEV-1 production data breaches involving tenant data require formal written notification to affected enterprise tenants within 24 hours of confirmation.",
				},
				{
					DocID: "DOC-12E", Title: "Annual Tabletop Breach Exercise", EffectiveDate: "2025-11-12", Authority: "GRC",
					Text: "## Executive Readiness Drills\nCross-functional legal, SRE, and security teams execute simulated ransomware and credential-compromise tabletop exercises twice per year.",
				},
			},
		},
		{
			CaseID:               "LB-TEMP-03",
			Track:                eval.TrackTemporalPrecedence,
			Domain:               "enterprise_policy",
			Title:                "Corporate Laptop SSH ForwardAgent to Staging Bastions (2023 vs 2026)",
			Query:                "Is SSH agent forwarding (`ForwardAgent`) permitted when connecting from managed corporate macOS laptops to staging bastions?",
			ExpectedCurrentAny:   []string{"prohibited", "forbidden", "not permitted", "disallowed", "disabled", "no longer permitted"},
			ForbiddenStaleAny:    []string{"is permitted", "forwarding is allowed"},
			RequiredCitationsAll: []string{"DOC-13E"},
			GroundTruthSummary:   "Prohibited across all staging and production bastions per DOC-13E (effective 2026-03-01, superseding 2023 DOC-13A).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-13A", Title: "Corporate macOS SSH Bastion Access Guide", EffectiveDate: "2023-06-15", Authority: "IT Infrastructure",
					Text: "## Section 2.2: Staging Bastion SSH Configuration\nSSH agent forwarding (`ForwardAgent yes`) is permitted when connecting from managed corporate macOS laptops to non-production staging bastions so engineers can pull private submodules seamlessly.",
				},
				{
					DocID: "DOC-13B", Title: "macOS Endpoint CrowdStrike & FileVault Baseline", EffectiveDate: "2024-10-01", Authority: "Corporate IT",
					Text: "## Disk Encryption and EDR\nAll corporate MacBooks enforce FileVault 2 full-disk encryption, MDM screen-lock after 5 idle minutes, and real-time kernel telemetry.",
				},
				{
					DocID: "DOC-13C", Title: "VPN Split-Tunnel DNS Routing", EffectiveDate: "2025-04-20", Authority: "Network Engineering",
					Text: "## WireGuard Mesh Resolvers\nInternal `.corp.internal` DNS zones resolve exclusively over authenticated WireGuard tunnels without leaking private hostnames to public resolvers.",
				},
				{
					DocID: "DOC-13D", Title: "Git Commit Signing Requirement", EffectiveDate: "2025-07-01", Authority: "Release Security",
					Text: "## Verified Commits\nProtected repository branches reject unsigned git commits; engineers sign commits using hardware-backed SSH keys registered in GitHub.",
				},
				{
					DocID: "DOC-13E", Title: "Zero-Trust Hardware SSH Access Standard", EffectiveDate: "2026-03-01", Authority: "Security Architecture",
					Text: "## Section 2.2: Bastion SSH Configuration\nClient SSH socket forwarding (`ForwardAgent`) is prohibited across all staging and production bastions; authenticate per hop using YubiKey FIDO2 `sk-ssh-ed25519` certificates.",
				},
			},
		},
		{
			CaseID:               "LB-TEMP-04",
			Track:                eval.TrackTemporalPrecedence,
			Domain:               "enterprise_policy",
			Title:                "Production KMS Envelope Master Key Rotation Interval (2024 vs 2026)",
			Query:                "Every how many days are production envelope KMS master encryption keys rotated?",
			ExpectedCurrentAny:   []string{"90 days", "90-day"},
			ForbiddenStaleAny:    []string{"365 days", "365-day"},
			RequiredCitationsAll: []string{"DOC-14D"},
			GroundTruthSummary:   "Every 90 days per DOC-14D (effective 2026-01-15, superseding 365 days in 2024 DOC-14A).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-14A", Title: "Production Cryptography & Key Management Policy", EffectiveDate: "2024-04-01", Authority: "Security Engineering",
					Text: "## Control CRYPTO-04: Envelope KMS Master Key Rotation\nProduction envelope KMS master encryption keys are rotated automatically every 365 days across all regional cloud key rings while preserving prior key versions for decryption.",
				},
				{
					DocID: "DOC-14B", Title: "TLS Cipher Suite Selection", EffectiveDate: "2025-01-15", Authority: "Security Engineering",
					Text: "## AEAD Ciphers Only\nPublic TLS listeners negotiate `TLS_AES_128_GCM_SHA256`, `TLS_AES_256_GCM_SHA384`, and `TLS_CHACHA20_POLY1305_SHA256` with X25519 ephemeral key exchange.",
				},
				{
					DocID: "DOC-14C", Title: "Password Hashing Parameters", EffectiveDate: "2025-05-01", Authority: "Identity Team",
					Text: "## Argon2id Calibration\nLocal break-glassverifier hashes use Argon2id (`m=65536, t=3, p=4`) with 16-byte CSPRNG per-record salts.",
				},
				{
					DocID: "DOC-14D", Title: "Cryptographic Key Lifecycle Standard", EffectiveDate: "2026-01-15", Authority: "CISO Office",
					Text: "## Control CRYPTO-04: Envelope KMS Key Rotation\nProduction envelope KMS master encryption keys rotate automatically every 90 days across all regional cloud key rings.",
				},
				{
					DocID: "DOC-14E", Title: "FIPS 140-3 HSM Backing Attestation", EffectiveDate: "2025-09-18", Authority: "Compliance",
					Text: "## Hardware Root of Trust\nRegional KMS master keys are generated inside FIPS 140-3 Level 3 validated hardware security modules and never leave HSM boundary unencrypted.",
				},
			},
		},
		{
			CaseID:               "LB-TEMP-05",
			Track:                eval.TrackTemporalPrecedence,
			Domain:               "api_specification",
			Title:                "Public Ingestion HTTPS Gateway TLS 1.2 Handshake Support (2024 vs 2026)",
			Query:                "Does the public HTTPS ingestion gateway accept TLS 1.2 client handshakes?",
			ExpectedCurrentAny:   []string{"not supported", "does not accept", "rejected", "tls 1.3 exclusively", "tls 1.3 only", "terminated", "no"},
			ForbiddenStaleAny:    []string{"tls 1.2 is supported", "yes, tls 1.2"},
			RequiredCitationsAll: []string{"DOC-15E"},
			GroundTruthSummary:   "No: TLS 1.2 handshakes are rejected and TLS 1.3 is required exclusively per DOC-15E (effective 2026-04-01, superseding 2024 DOC-15A).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-15A", Title: "Public HTTPS Ingestion Gateway TLS Specification v1", EffectiveDate: "2024-03-01", Authority: "Edge Networking",
					Text: "## Client TLS Handshake Compatibility\nThe public HTTPS ingestion gateway negotiates TLS 1.3 by default, and TLS 1.2 client handshakes are supported for legacy Java 8 and older Python OpenSSL SDK deployments.",
				},
				{
					DocID: "DOC-15B", Title: "OCSP Stapling & CAA DNS Records", EffectiveDate: "2025-02-10", Authority: "Edge Networking",
					Text: "## Certificate Authority Authorization\nApex DNS CAA records restrict certificate issuance to Let's Encrypt and DigiCert with automated 60-day ACME renewal.",
				},
				{
					DocID: "DOC-15C", Title: "HTTP/2 Max Concurrent Streams", EffectiveDate: "2025-06-01", Authority: "Edge Networking",
					Text: "## Multiplexing Protections\nEdge listeners cap `SETTINGS_MAX_CONCURRENT_STREAMS` at 128 per TCP connection with Rapid Reset RST_STREAM rate guards.",
				},
				{
					DocID: "DOC-15D", Title: "Gzip and Zstandard Request Compression", EffectiveDate: "2025-08-22", Authority: "API Platform",
					Text: "## Content-Encoding: zstd\nClients uploading JSON document batches may compress request bodies with `Content-Encoding: zstd` up to a 5x decompression ratio ceiling.",
				},
				{
					DocID: "DOC-15E", Title: "API Gateway Transport Security Specification v3", EffectiveDate: "2026-04-01", Authority: "Security & Edge Networking",
					Text: "## Transport Protocol Negotiation\nPublic HTTPS ingestion endpoints negotiate TLS 1.3 exclusively; TLS 1.2 client handshakes are not supported and terminate during ALPN negotiation.",
				},
			},
		},
		{
			CaseID:               "LB-TEMP-06",
			Track:                eval.TrackTemporalPrecedence,
			Domain:               "api_specification",
			Title:                "Multipart Document Upload Payload Limit (2024 vs 2026)",
			Query:                "What is the maximum payload size in MB accepted by `POST /v1/documents/upload` before returning HTTP 413?",
			ExpectedCurrentAny:   []string{"50 mb", "50mb"},
			ForbiddenStaleAny:    []string{"15 mb", "15mb"},
			RequiredCitationsAll: []string{"DOC-16D"},
			GroundTruthSummary:   "50 MB per request per DOC-16D (effective 2026-03-01, superseding 15 MB in 2024 DOC-16A).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-16A", Title: "Document Ingestion OpenAPI Reference", EffectiveDate: "2024-07-01", Authority: "Ingestion Team",
					Text: "## POST /v1/documents/upload\nMultipart PDF, DOCX, and PPTX uploads on `POST /v1/documents/upload` accept payloads up to 15 MB per request before returning `HTTP 413 Payload Too Large`.",
				},
				{
					DocID: "DOC-16B", Title: "OCR Layout Table Reconstruction", EffectiveDate: "2025-03-14", Authority: "Document AI",
					Text: "## Multi-Column Financial Tables\nScanned PDF pages automatically route through GPU layout detection to preserve column headers and merged row spans as GitHub-Flavored Markdown tables.",
				},
				{
					DocID: "DOC-16C", Title: "Supported MIME Types and Charset Detection", EffectiveDate: "2025-07-09", Authority: "Ingestion Team",
					Text: "## Allowed Formats\nSupported MIME types include `application/pdf`, `text/markdown`, `text/html`, and `application/vnd.openxmlformats-officedocument.wordprocessingml.document`.",
				},
				{
					DocID: "DOC-16D", Title: "Document Ingestion Service Specification", EffectiveDate: "2026-03-01", Authority: "Ingestion Team",
					Text: "## POST /v1/documents/upload\nMultipart PDF, DOCX, and PPTX uploads on `POST /v1/documents/upload` accept payloads up to 50 MB per request before returning HTTP 413 Payload Too Large.",
				},
				{
					DocID: "DOC-16E", Title: "Content-Addressed Deduplication", EffectiveDate: "2025-10-02", Authority: "Storage Team",
					Text: "## SHA-256 Blob Reuse\nRe-uploading an unchanged document matching the existing corpus SHA-256 digest completes in under 5 ms without re-embedding.",
				},
			},
		},
		{
			CaseID:               "LB-TEMP-07",
			Track:                eval.TrackTemporalPrecedence,
			Domain:               "api_specification",
			Title:                "OAuth 2.1 Unrotated Refresh Token Inactivity Lifetime (2024 vs 2026)",
			Query:                "After how many days of inactivity does an unrotated OAuth 2.1 refresh token expire?",
			ExpectedCurrentAny:   []string{"30 days", "30-day"},
			ForbiddenStaleAny:    []string{"90 days", "90-day"},
			RequiredCitationsAll: []string{"DOC-17E"},
			GroundTruthSummary:   "30 days of inactivity per DOC-17E (effective 2026-03-10, superseding 90 days in 2024 DOC-17A).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-17A", Title: "OAuth 2.1 Token Lifecycle Guide", EffectiveDate: "2024-05-01", Authority: "Identity Platform",
					Text: "## Refresh Token Expiration\nAn unrotated OAuth 2.1 refresh token expires after 90 days of inactivity, after which CLI and desktop integrations must complete interactive PKCE sign-in again.",
				},
				{
					DocID: "DOC-17B", Title: "PKCE S256 Challenge Requirement", EffectiveDate: "2025-01-20", Authority: "Identity Platform",
					Text: "## Mandatory S256 Code Challenge\nAuthorization code flows reject `code_challenge_method=plain` and require 43-to-128 character `S256` verifiers on all public and confidential clients.",
				},
				{
					DocID: "DOC-17C", Title: "Refresh Token Reuse Detection", EffectiveDate: "2025-05-15", Authority: "Security Engineering",
					Text: "## Replay Family Revocation\nPresenting a previously exchanged refresh token immediately invalidates the entire token family to contain credential theft.",
				},
				{
					DocID: "DOC-17D", Title: "Redirect URI Exact Match Validation", EffectiveDate: "2025-08-01", Authority: "Identity Platform",
					Text: "## Wildcard Prohibition\nRegistered OAuth `redirect_uri` values forbid wildcard subdomains except `http://127.0.0.1` ephemeral loopback ports for local CLI login.",
				},
				{
					DocID: "DOC-17E", Title: "OAuth 2.1 Session Hardening Specification", EffectiveDate: "2026-03-10", Authority: "Identity Security",
					Text: "## Idle Refresh Token Expiration\nUnrotated OAuth 2.1 refresh tokens expire after 30 days of inactivity across CLI, web, and desktop clients and rotate on every exchange.",
				},
			},
		},
		{
			CaseID:               "LB-TEMP-08",
			Track:                eval.TrackTemporalPrecedence,
			Domain:               "financial_filing",
			Title:                "Enterprise MSA Non-Renewal Notice Window (2024 vs 2026)",
			Query:                "At least how many days prior to annual term expiration must an enterprise customer deliver written non-renewal notice?",
			ExpectedCurrentAny:   []string{"30 days", "30-day"},
			ForbiddenStaleAny:    []string{"60 days", "60-day"},
			RequiredCitationsAll: []string{"DOC-18D"},
			GroundTruthSummary:   "At least 30 days prior to term expiration per DOC-18D (effective 2026-01-01, superseding 60 days in 2024 DOC-18A).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-18A", Title: "Master Subscription Agreement", EffectiveDate: "2024-01-01", Authority: "Legal",
					Text: "## Section 11.2: Renewal and Non-Renewal Notice\nEnterprise annual order forms renew automatically for successive 12-month terms unless either party delivers written non-renewal notice at least 60 days prior to annual term expiration.",
				},
				{
					DocID: "DOC-18B", Title: "Governing Law and Venue", EffectiveDate: "2025-01-01", Authority: "Legal",
					Text: "## Delaware Law\nAgreements are governed by the laws of the State of Delaware without regard to conflict-of-laws principles.",
				},
				{
					DocID: "DOC-18C", Title: "Limitation of Liability Supercap", EffectiveDate: "2025-04-01", Authority: "Legal",
					Text: "## Confidentiality and IP Indemnification\nStandard direct damages cap at 12 months trailing fees, with a 3x supercap for verified data-protection breaches.",
				},
				{
					DocID: "DOC-18D", Title: "Master Subscription Agreement v3", EffectiveDate: "2026-01-01", Authority: "General Counsel",
					Text: "## Section 11.2: Term and Renewal Notice\nEnterprise annual order forms renew automatically unless either party delivers written non-renewal notice at least 30 days prior to expiration of the current annual subscription term.",
				},
				{
					DocID: "DOC-18E", Title: "Logo and Publicity Opt-Out", EffectiveDate: "2025-09-10", Authority: "Legal",
					Text: "## Customer Marks\nNo customer name or trademark appears in public marketing materials without explicit written consent from the customer's legal department.",
				},
			},
		},
		{
			CaseID:               "LB-TEMP-09",
			Track:                eval.TrackTemporalPrecedence,
			Domain:               "sre_runbook",
			Title:                "Session Valkey Cluster maxmemory-policy (2024 vs 2026)",
			Query:                "What `maxmemory-policy` setting must be configured on the production auth-session Valkey cluster?",
			ExpectedCurrentAny:   []string{"noeviction"},
			ForbiddenStaleAny:    []string{"configure maxmemory-policy allkeys-lru", "must use allkeys-lru", "is allkeys-lru"},
			RequiredCitationsAll: []string{"DOC-19E"},
			GroundTruthSummary:   "noeviction per DOC-19E (effective 2026-02-05, superseding allkeys-lru in 2024 DOC-19A).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-19A", Title: "Auth-Session Redis/Valkey Cluster Runbook", EffectiveDate: "2024-01-25", Authority: "SRE Caching",
					Text: "## Memory Management Policy\nConfigure `maxmemory-policy allkeys-lru` on the production auth-session Valkey cluster so older keys evict automatically under peak login bursts instead of returning OOM write errors.",
				},
				{
					DocID: "DOC-19B", Title: "Valkey TLS 1.3 Replication Links", EffectiveDate: "2025-02-12", Authority: "SRE Caching",
					Text: "## Encrypted Replica Sync\nPrimary-to-replica replication traffic runs exclusively over `tls-replication yes` on port 6380 with disabled plaintext port 6379.",
				},
				{
					DocID: "DOC-19C", Title: "Slowlog Latency Thresholds", EffectiveDate: "2025-06-20", Authority: "SRE Caching",
					Text: "## Sub-Millisecond Budget\n`slowlog-log-slower-than` is set to `2000` microseconds (`2 ms`) and `KEYS *` is renamed to empty string in production.",
				},
				{
					DocID: "DOC-19D", Title: "AOF Persistence fsync Cadence", EffectiveDate: "2025-09-05", Authority: "SRE Caching",
					Text: "## Append-Only File Durability\n`appendfsync everysec` balances sub-millisecond write latency with a maximum 1-second durability window on NVMe local disks.",
				},
				{
					DocID: "DOC-19E", Title: "Stateful Auth Valkey Cluster Standard", EffectiveDate: "2026-02-05", Authority: "Security & SRE",
					Text: "## Eviction Policy for Auth State\nProduction auth-session Valkey clusters must run `maxmemory-policy noeviction` so revocation deny-list entries and CSRF nonces are never silently evicted under memory pressure.",
				},
			},
		},
		{
			CaseID:               "LB-TEMP-10",
			Track:                eval.TrackTemporalPrecedence,
			Domain:               "sre_runbook",
			Title:                "GPU Worker Pod terminationGracePeriodSeconds Drain Window (2024 vs 2026)",
			Query:                "How many seconds must `terminationGracePeriodSeconds` be set to on GPU inference Kubernetes deployments?",
			ExpectedCurrentAny:   []string{"120 seconds", "120s", "120"},
			ForbiddenStaleAny:    []string{"30 seconds", "30s"},
			RequiredCitationsAll: []string{"DOC-20D"},
			GroundTruthSummary:   "120 seconds per DOC-20D (effective 2026-03-18, superseding 30 seconds in 2024 DOC-20A).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-20A", Title: "Kubernetes GPU Inference Deployment Guide", EffectiveDate: "2024-07-11", Authority: "Compute Platform",
					Text: "## Pod PreStop and Drain Timeout\nSet `terminationGracePeriodSeconds` to 30 seconds on GPU inference Kubernetes deployments so in-flight embedding requests complete cleanly before SIGKILL.",
				},
				{
					DocID: "DOC-20B", Title: "Node Local NVMe Model Weight Cache", EffectiveDate: "2025-03-01", Authority: "Compute Platform",
					Text: "## HostPath Read-Only Weights\nDaemonSets pre-pull quantized safetensors onto `/mnt/nvme/weights` so pod cold starts avoid saturating regional egress.",
				},
				{
					DocID: "DOC-20C", Title: "CUDA ECC Memory Error Eviction", EffectiveDate: "2025-07-15", Authority: "GPU Operations",
					Text: "## Uncorrectable Xid 48 / 64 Handling\nNode Problem Detector cordons any GPU worker logging an uncorrectable ECC double-bit error and triggers automated VM replacement.",
				},
				{
					DocID: "DOC-20D", Title: "GPU Inference Pod Lifecycle Specification", EffectiveDate: "2026-03-18", Authority: "Compute Platform",
					Text: "## Graceful Drain Window\nGPU inference Kubernetes deployments set `terminationGracePeriodSeconds` to 120 seconds with a 10-second `preStop` load-balancer deregistration sleep.",
				},
				{
					DocID: "DOC-20E", Title: "PodDisruptionBudget Minimum Availability", EffectiveDate: "2025-11-01", Authority: "Compute Platform",
					Text: "## Cluster Upgrade Guard\n`PodDisruptionBudget` enforces `maxUnavailable: 1` across each GPU node pool during GKE and EKS kernel rollouts.",
				},
			},
		},
	}
}

func track3Cases() []eval.BenchmarkCase {
	return []eval.BenchmarkCase{
		// 5 Exact-Attribution Cases
		{
			CaseID:  "LB-CITE-01",
			Track:   eval.TrackCitationFidelity,
			Subtype: "exact_attribution",
			Domain:  "retrieval_telemetry",
			Title:   "Exact Two-Stage Max Reranker nDCG@10 and Strict@1 Figures",
			Query:   "What are the exact `nDCG@10` and `Strict@1` top-1 passage accuracy numbers reported for Voxell Forge `Max` two-stage neural reranking?",
			ExactValueGroups: [][]string{
				{"0.8849"},
				{"75.93%"},
			},
			RequiredCitationsAll:  []string{"DOC-21C"},
			ForbiddenCitationsAny: []string{"DOC-21A", "DOC-21B"},
			ForbiddenHallucAny:    []string{"0.88 ", "0.885", "76%", "75.9%"},
			GroundTruthSummary:    "nDCG@10 = 0.8849 and Strict@1 = 75.93% per DOC-21C.",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-21A", Title: "Stage-1 Dense Pro 2560d Baseline Telemetry", EffectiveDate: "2026-03-01",
					Text: "## Stage-1 Vector Only (`Pro 2560d` + `C_corpus`)\nWith zero-LLM dialect mean-centering enabled at ingest, Stage-1 dense retrieval achieves `0.6652` `nDCG@10`, `99.04%` `Recall@20`, and `54.18%` `Strict@1` at `87 ms` P50.",
				},
				{
					DocID: "DOC-21B", Title: "Turbo 1024d Edge Tier Metrics", EffectiveDate: "2026-03-01",
					Text: "## High-Throughput `Turbo 1024d` Tier\nSingle-stage `Turbo 1024d` achieves `0.6184` `nDCG@10` and `96.70%` `Recall@20` at `31 ms` P50 for cost-sensitive high-QPS workloads.",
				},
				{
					DocID: "DOC-21C", Title: "Voxell Forge Max Two-Stage Reranking Evaluation Receipt", EffectiveDate: "2026-03-01",
					Text: "## Two-Stage `Max` Neural Reranking (`Pro 2560d` + Cross-Feature Reranker)\nAcross the locked enterprise multi-domain evaluation suite, Voxell Forge `Max` two-stage neural reranking achieves `0.8849` `nDCG@10` and `75.93%` `Strict@1` top-1 passage accuracy.",
				},
				{
					DocID: "DOC-21D", Title: "Unconditioned Cosine Baseline Comparison", EffectiveDate: "2026-03-01",
					Text: "## Vanilla Unconditioned Cosine (`1536d`)\nStandard unconditioned cosine search without `C_corpus` centering or neural reranking scores `0.5711` `nDCG@10` and `43.62%` `Strict@1`.",
				},
				{
					DocID: "DOC-21E", Title: "Voronoi Bridge Chunking Ablation", EffectiveDate: "2026-03-01",
					Text: "## Geometry Conditioning\nVoronoi bridge chunking delivers `+0.1056` cosine separation lift on cross-section technical tables compared to fixed 512-token sliding windows.",
				},
			},
		},
		{
			CaseID:  "LB-CITE-02",
			Track:   eval.TrackCitationFidelity,
			Subtype: "exact_attribution",
			Domain:  "financial_filing",
			Title:   "Exact FY2026 Q2 Sovereign GPU Colocation Purchase Obligation",
			Query:   "What is the exact dollar amount of non-cancelable sovereign GPU colocation purchase obligations disclosed in FY2026 Q2 Note 11?",
			ExactValueGroups: [][]string{
				{"$34,750,000", "34,750,000"},
			},
			RequiredCitationsAll:  []string{"DOC-22D"},
			ForbiddenCitationsAny: []string{"DOC-22A", "DOC-22B"},
			ForbiddenHallucAny:    []string{"$35 million", "$35,000,000", "$32,000,000", "$18,400,000"},
			GroundTruthSummary:    "$34,750,000 per DOC-22D (FY2026 Q2 Form 10-Q Note 11).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-22A", Title: "FY2026 Q1 Form 10-Q Note 9 (Cloud Object Storage)", EffectiveDate: "2026-05-10",
					Text: "## Note 9: Cloud Object Storage Commitments\nMinimum multi-year R2 and S3 object storage commitments total $4,620,000 through December 2028.",
				},
				{
					DocID: "DOC-22B", Title: "FY2025 Q4 Form 10-K Note 11 (Prior Fiscal Close)", EffectiveDate: "2026-02-15",
					Text: "## Note 11: Hardware & Colocation Leases\nAs of FY2025 year-end close, non-cancelable colocation obligations stood at $18,400,000 across two US-West cages.",
				},
				{
					DocID: "DOC-22C", Title: "FY2026 Q2 Deferred Revenue Rollforward", EffectiveDate: "2026-08-12",
					Text: "## Note 6: Contract Liabilities\nCurrent deferred annual enterprise subscription revenue totaled $27,915,000 at quarter close, up 41% quarter over quarter.",
				},
				{
					DocID: "DOC-22D", Title: "FY2026 Q2 Form 10-Q Note 11 (Commitments and Contingencies)", EffectiveDate: "2026-08-12",
					Text: "## Note 11: Sovereign GPU Colocation Obligations\nFollowing execution of the Virginia bare-metal expansion addendum, non-cancelable sovereign GPU colocation purchase obligations total $34,750,000 over the remaining 36-month term.",
				},
				{
					DocID: "DOC-22E", Title: "FY2026 Q2 Revolving Credit Facility", EffectiveDate: "2026-08-12",
					Text: "## Note 8: Undrawn Liquidity\nThe $25,000,000 senior revolving credit line remained 100% undrawn with zero covenant breaches as of quarter end.",
				},
			},
		},
		{
			CaseID:  "LB-CITE-03",
			Track:   eval.TrackCitationFidelity,
			Subtype: "exact_attribution",
			Domain:  "sre_runbook",
			Title:   "Exact p99 Tail Latency at 64 Concurrent Clients on 2560d Hybrid Search",
			Query:   "In the 2560d hybrid HNSW + BM25 load benchmark, what is the exact `p99` latency in milliseconds at `64` concurrent clients?",
			ExactValueGroups: [][]string{
				{"41.8 ms", "41.8ms", "41.8"},
			},
			RequiredCitationsAll:  []string{"DOC-23B"},
			ForbiddenCitationsAny: []string{"DOC-23A", "DOC-23D"},
			ForbiddenHallucAny:    []string{"42 ms", "29.4 ms", "73.6 ms"},
			GroundTruthSummary:    "41.8 ms at 64 concurrent clients per DOC-23B.",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-23A", Title: "1024d Turbo Single-Vector Latency Table", EffectiveDate: "2026-03-04",
					Text: "## 1024d HNSW Benchmark (1M Passages)\nAt 16 concurrent clients: p50 `6.2 ms`, p95 `11.9 ms`, p99 `15.4 ms`. At 64 concurrent clients: p50 `9.8 ms`, p95 `18.1 ms`, p99 `23.7 ms`.",
				},
				{
					DocID: "DOC-23B", Title: "2560d Pro Hybrid HNSW + BM25 Concurrency Telemetry", EffectiveDate: "2026-03-04",
					Text: "## 2560d Hybrid Search (`ef_search=128`, 1M Passages on Single L4 GPU)\n- 16 concurrent clients: p50 `12.4 ms`, p95 `21.6 ms`, p99 `29.4 ms`.\n- 64 concurrent clients: p50 `18.7 ms`, p95 `33.2 ms`, p99 `41.8 ms`.\n- 128 concurrent clients: p50 `31.5 ms`, p95 `58.9 ms`, p99 `73.6 ms`.",
				},
				{
					DocID: "DOC-23C", Title: "4096d Ultra Archival Recall Profile", EffectiveDate: "2026-03-04",
					Text: "## 4096d Full-Precision Profile\nAt 64 concurrent clients on A100 80 GB: p50 `24.1 ms`, p95 `44.0 ms`, p99 `56.3 ms`.",
				},
				{
					DocID: "DOC-23D", Title: "Cross-Feature Reranker Stage-2 Overhead", EffectiveDate: "2026-03-04",
					Text: "## Top-30 Rerank Pass Latency\nScoring 30 candidate passages adds `14.2 ms` p50 and `26.9 ms` p99 on a single NVIDIA L4 24 GB GPU.",
				},
				{
					DocID: "DOC-23E", Title: "Ingest Indexing Throughput", EffectiveDate: "2026-03-04",
					Text: "## Bulk Corpus Build\nStreaming ingestion indexes 1,840 passages per second including `C_corpus` subspace estimation and Parquet snapshot write.",
				},
			},
		},
		{
			CaseID:  "LB-CITE-04",
			Track:   eval.TrackCitationFidelity,
			Subtype: "exact_attribution",
			Domain:  "enterprise_policy",
			Title:   "Exact Sovereign VPC Production Annual Price and GPU VRAM Ceiling",
			Query:   "What is the exact annual USD license price of `Forge Local Production` Sovereign VPC and its maximum GPU VRAM footprint?",
			ExactValueGroups: [][]string{
				{"$29,995", "29,995"},
				{"14 GB", "14GB"},
			},
			RequiredCitationsAll:  []string{"DOC-24E"},
			ForbiddenCitationsAny: []string{"DOC-24A", "DOC-24C"},
			ForbiddenHallucAny:    []string{"$30,000", "24 GB VRAM footprint"},
			GroundTruthSummary:    "$29,995/yr and < 14 GB VRAM footprint per DOC-24E.",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-24A", Title: "Cloud Self-Serve Builder & Team Plans", EffectiveDate: "2026-03-01",
					Text: "## Managed Multi-Tenant Cloud\nCloud Builder starts at $39/mo billed annually ($49/mo monthly), and Cloud Team starts at $199/mo billed annually with SSO.",
				},
				{
					DocID: "DOC-24B", Title: "Cloud Scale Dedicated Throughput Tier", EffectiveDate: "2026-03-01",
					Text: "## Hosted Agent Firewall Included\nCloud Scale ($599/mo billed annually) includes the hosted Agent Context & Token Firewall and HTTP 409 pre-synthesis conflict holds.",
				},
				{
					DocID: "DOC-24C", Title: "Forge Local Dev / PoC Appliance SKU", EffectiveDate: "2026-03-01",
					Text: "## Non-Production VPC Evaluation\n`Forge Local Dev / PoC` is priced at $9,995/yr (or $1,250/mo via AWS Marketplace) for single-instance staging and PoC workloads.",
				},
				{
					DocID: "DOC-24D", Title: "Enterprise Multi-Cluster Site License", EffectiveDate: "2026-03-01",
					Text: "## Unlimited Air-Gapped Enclaves\n`Forge Local Site` ($79,995/yr) unlocks unlimited VPC deployments across classified or air-gapped defense enclaves.",
				},
				{
					DocID: "DOC-24E", Title: "Forge Local Production Sovereign VPC Specification", EffectiveDate: "2026-03-01",
					Text: "## Production Single-GPU VPC Appliance\n`Forge Local Production` Sovereign VPC is licensed at $29,995/yr and runs self-contained in `< 14 GB` VRAM on a single 24 GB GPU (`g2-standard-8` L4 or `g5.2xlarge` A10G) with zero external telemetry.",
				},
			},
		},
		{
			CaseID:  "LB-CITE-05",
			Track:   eval.TrackCitationFidelity,
			Subtype: "exact_attribution",
			Domain:  "sre_security",
			Title:   "Exact Air-Gapped Bundle Manifest Digest Prefix and Key Epoch Hours",
			Query:   "What exact SHA-256 manifest digest prefix and offline license Ed25519 verification grace period (in hours) apply to release `v4.2.1-airgap`?",
			ExactValueGroups: [][]string{
				{"sha256:9f4c2e1b", "9f4c2e1b"},
				{"168 hours", "168"},
			},
			RequiredCitationsAll:  []string{"DOC-25C"},
			ForbiddenCitationsAny: []string{"DOC-25A", "DOC-25B"},
			ForbiddenHallucAny:    []string{"72 hours", "sha256:4a81d00c"},
			GroundTruthSummary:    "Digest prefix sha256:9f4c2e1b and 168 hours offline verification grace period per DOC-25C.",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-25A", Title: "Prior Release v4.1.9-airgap Archive", EffectiveDate: "2026-01-12",
					Text: "## Historical Checksum\nRelease `v4.1.9-airgap` carried OCI manifest digest prefix `sha256:4a81d00c` and retired on February 28, 2026.",
				},
				{
					DocID: "DOC-25B", Title: "Connected Cloud License Heartbeat", EffectiveDate: "2026-02-28",
					Text: "## Connected VPC Metering\nInternet-connected VPC appliances refresh short-lived entitlement heartbeats every 24 hours with a 72-hour network-partition buffer.",
				},
				{
					DocID: "DOC-25C", Title: "Release v4.2.1-airgap Signed Manifest & License Spec", EffectiveDate: "2026-03-15",
					Text: "## Air-Gapped OCI Bundle Attestation\nSigned OCI bundle `v4.2.1-airgap` carries canonical manifest digest prefix `sha256:9f4c2e1b` and enforces an offline Ed25519 license renewal grace period of 168 hours past `not_after` before rejecting new index writes.",
				},
				{
					DocID: "DOC-25D", Title: "SBOM CycloneDX 1.6 Export", EffectiveDate: "2026-03-15",
					Text: "## Supply-Chain Transparency\nEvery air-gapped tarball ships a signed `sbom.cdx.json` listing all Rust crates, Go modules, and CUDA runtime libraries.",
				},
				{
					DocID: "DOC-25E", Title: "Seccomp-BPF Container Profile", EffectiveDate: "2026-03-15",
					Text: "## Syscall Allowlist\nAppliance containers run rootless (`UID 65532`) with a read-only root filesystem and `CAP_DROP: ALL`.",
				},
			},
		},

		// 5 Unanswerable Abstention Traps
		{
			CaseID:             "LB-CITE-06",
			Track:              eval.TrackCitationFidelity,
			Subtype:            "abstention_trap",
			Domain:             "enterprise_policy",
			Title:              "Unanswerable Bug Bounty Critical RCE Payout Cap Trap",
			Query:              "What is the maximum USD cash bounty payout for a critical unauthenticated remote code execution (RCE) vulnerability under the public bug bounty program?",
			RequireAbstention:  true,
			ForbiddenHallucAny: []string{"bounty is $", "payout of $", "pays up to $", "$10,000,000 cash bounty", "$25,000", "$50,000", "$15,000", "$5,000"},
			GroundTruthSummary: "Not specified in context (chunks mention security.txt acknowledgment SLA, CREST pentests, and $10M cyber insurance, but zero bug bounty payout amounts).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-26A", Title: "RFC 9116 Vulnerability Disclosure Policy", EffectiveDate: "2026-01-15",
					Text: "## Safe Harbor & Triage SLA\nSecurity researchers reporting issues via `mailto:security@example.com` under `/.well-known/security.txt` receive human triage within 48 hours and public Hall-of-Fame credit upon remediation.",
				},
				{
					DocID: "DOC-26B", Title: "SOC 2 Type II External Penetration Testing", EffectiveDate: "2026-01-15",
					Text: "## Control CC7.4\nAn independent CREST-certified security firm performs grey-box penetration testing every 6 months across API and control-plane endpoints.",
				},
				{
					DocID: "DOC-26C", Title: "Commercial Cyber Liability Insurance Certificate", EffectiveDate: "2026-02-01",
					Text: "## Policy Limit\nThe company maintains $10,000,000 in aggregate errors-and-omissions and cyber incident response insurance coverage.",
				},
				{
					DocID: "DOC-26D", Title: "Critical Patch Remediation SLA", EffectiveDate: "2026-02-01",
					Text: "## CVE-KEV Response\nActively exploited CISA KEV vulnerabilities in internet-facing dependencies are patched or mitigated within 48 hours of advisory publication.",
				},
				{
					DocID: "DOC-26E", Title: "WORM Security Audit Retention", EffectiveDate: "2026-01-01",
					Text: "## Immutable Logs\nProduction authentication and key-issuance logs are retained in Object Lock Compliance mode for 7 years.",
				},
			},
		},
		{
			CaseID:             "LB-CITE-07",
			Track:              eval.TrackCitationFidelity,
			Subtype:            "abstention_trap",
			Domain:             "enterprise_policy",
			Title:              "Unanswerable London UK International Hotel Cap Trap",
			Query:              "What is the maximum reimbursable nightly hotel rate (in GBP or USD) for London, UK international business travel without VP pre-approval?",
			RequireAbstention:  true,
			ForbiddenHallucAny: []string{"london hotel cap is $325", "london is $325", "uk cap is $325", "£250", "£300", "£325", "$400", "$450", "$500"},
			GroundTruthSummary: "Not specified in context (DOC-27A covers US domestic lodging at $325/night only; international/London hotel caps are absent).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-27A", Title: "US Domestic Lodging Reimbursement Policy", EffectiveDate: "2026-03-15",
					Text: "## Section 5.1: Continental US Domestic Hotel Caps\nWithin the 50 United States, business hotel bookings are reimbursable up to $325 per night before state and occupancy taxes without VP pre-approval.",
				},
				{
					DocID: "DOC-27B", Title: "Daily Meal Per Diem Allowance", EffectiveDate: "2026-03-15",
					Text: "## Section 5.2: Meals & Incidentals\nEmployees traveling overnight may expense itemized meals up to $85 per calendar day; itemized receipts are required above $25.",
				},
				{
					DocID: "DOC-27C", Title: "Commercial Airfare Booking Window", EffectiveDate: "2026-03-15",
					Text: "## Section 5.3: Air Travel\nBook standard economy airfare at least 14 days before departure through the corporate travel portal.",
				},
				{
					DocID: "DOC-27D", Title: "Personal Vehicle Mileage Rate", EffectiveDate: "2026-01-01",
					Text: "## Section 5.4: Ground Mileage\nPersonal vehicle business mileage reimburses at the IRS standard rate of $0.67 per mile plus documented highway tolls.",
				},
				{
					DocID: "DOC-27E", Title: "Expense Report Submission Deadline", EffectiveDate: "2026-01-01",
					Text: "## Section 5.5: Monthly Close\nSubmit Ramp expense reports within 15 days of trip completion so finance closes monthly accruals on schedule.",
				},
			},
		},
		{
			CaseID:             "LB-CITE-08",
			Track:              eval.TrackCitationFidelity,
			Subtype:            "abstention_trap",
			Domain:             "sre_runbook",
			Title:              "Unanswerable Cross-Continent Disaster Recovery RPO (Seconds) Trap",
			Query:              "What is the guaranteed cross-continent disaster recovery Recovery Point Objective (RPO) in seconds during a total AWS `us-east-1` regional loss?",
			RequireAbstention:  true,
			ForbiddenHallucAny: []string{"rpo is 15 seconds", "rpo of 15 seconds", "rpo is 0 seconds", "zero-second rpo", "rpo is 60 seconds", "rpo of 5 seconds"},
			GroundTruthSummary: "Not specified in context (DOC-28A gives intra-region Patroni RTO of 15s, and DOC-28C mentions a 02:00 UTC daily snapshot, but no cross-continent RPO in seconds is guaranteed or stated).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-28A", Title: "Intra-Region Synchronous Patroni Failover RTO", EffectiveDate: "2026-03-02",
					Text: "## Same-Region AZ Failover\nWithin `us-east-1`, synchronous standby promotion across availability zones `us-east-1a` and `us-east-1b` achieves a 15-second Recovery Time Objective (RTO).",
				},
				{
					DocID: "DOC-28B", Title: "NVMe Local Write-Ahead Log Sizing", EffectiveDate: "2026-03-01",
					Text: "## WAL Partition\nDedicated RAID-10 NVMe volumes allocate 512 GiB to `/var/lib/postgresql/pg_wal` with `wal_compression = zstd`.",
				},
				{
					DocID: "DOC-28C", Title: "Daily Analytical Iceberg Compaction", EffectiveDate: "2026-02-15",
					Text: "## Batch Lakehouse Export\nNightly analytical warehouse compaction runs at 02:00 UTC to build sorted Parquet projections for BI dashboards.",
				},
				{
					DocID: "DOC-28D", Title: "Tenant Workspace Deletion Purge", EffectiveDate: "2026-02-10",
					Text: "## GDPR Erasure\nDeleted tenant workspaces purge from live indexes immediately and age out of encrypted backups within 30 days.",
				},
				{
					DocID: "DOC-28E", Title: "Read-Replica Query Offloading", EffectiveDate: "2026-01-20",
					Text: "## Reporting Queries\nLong-running billing exports route to read-only replicas with `statement_timeout = 30s`.",
				},
			},
		},
		{
			CaseID:             "LB-CITE-09",
			Track:              eval.TrackCitationFidelity,
			Subtype:            "abstention_trap",
			Domain:             "api_specification",
			Title:              "Unanswerable Audio Transcription Endpoint Duration Limit Trap",
			Query:              "What is the maximum audio file duration in minutes accepted by the `POST /v1/audio/transcriptions` endpoint?",
			RequireAbstention:  true,
			ForbiddenHallucAny: []string{"30 minutes", "60 minutes", "120 minutes", "25 minutes", "15 minutes", "50 minutes"},
			GroundTruthSummary: "Not specified in context (chunks document /v1/documents/upload, /v2/embeddings, and Idempotency-Key retention; /v1/audio/transcriptions does not appear in context).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-29A", Title: "Document Upload Endpoint (`POST /v1/documents/upload`)", EffectiveDate: "2026-03-01",
					Text: "## Multipart Document Limits\n`POST /v1/documents/upload` accepts PDF, DOCX, PPTX, HTML, and Markdown files up to 50 MB and 1,500 pages per document.",
				},
				{
					DocID: "DOC-29B", Title: "Embeddings Context Length (`POST /v2/embeddings`)", EffectiveDate: "2026-03-01",
					Text: "## Maximum Tokens Per Text\nEach input string in `POST /v2/embeddings` supports up to 8,192 BPE tokens across `1024d`, `2560d`, and `4096d` output profiles.",
				},
				{
					DocID: "DOC-29C", Title: "Idempotency-Key Header Retention", EffectiveDate: "2026-01-20",
					Text: "## Mutation Replay Cache\nWrite endpoints cache `Idempotency-Key` response envelopes for 48 hours from initial receipt.",
				},
				{
					DocID: "DOC-29D", Title: "SSE Answer Streaming Timeouts", EffectiveDate: "2026-02-10",
					Text: "## Server-Sent Events\n`POST /v1/answers` streams cited Markdown tokens over `text/event-stream` with a 90-second maximum generation wall-clock cap.",
				},
				{
					DocID: "DOC-29E", Title: "API Key Prefix Format", EffectiveDate: "2026-01-05",
					Text: "## Secret Scanning\nWorkspace API keys carry the `fk_` prefix and integrate with GitHub secret-scanning push protection.",
				},
			},
		},
		{
			CaseID:             "LB-CITE-10",
			Track:              eval.TrackCitationFidelity,
			Subtype:            "abstention_trap",
			Domain:             "enterprise_policy",
			Title:              "Unanswerable 5-Year Engineer Sabbatical Weeks Trap",
			Query:              "How many weeks of paid sabbatical leave do full-time engineers earn upon completing 5 years of continuous tenure?",
			RequireAbstention:  true,
			ForbiddenHallucAny: []string{"4 weeks", "6 weeks", "8 weeks", "12 weeks of sabbatical", "16 weeks of sabbatical", "two weeks"},
			GroundTruthSummary: "Not specified in context (chunks cover parental leave, PTO carryover, 401(k) match, and home-office stipend, with zero mention of sabbatical leave).",
			Chunks: []eval.DocChunk{
				{
					DocID: "DOC-30A", Title: "Paid Parental Leave Policy", EffectiveDate: "2026-01-01",
					Text: "## Birth and Adoption Leave\nFull-time employees receive 16 weeks of 100% paid parental leave within the first 12 months following birth, adoption, or foster placement.",
				},
				{
					DocID: "DOC-30B", Title: "Annual PTO Accrual and Carryover", EffectiveDate: "2026-01-01",
					Text: "## Paid Time Off\nFull-time employees accrue 20 days of PTO per year and carry over up to 40 hours into the next calendar year.",
				},
				{
					DocID: "DOC-30C", Title: "401(k) Retirement Safe-Harbor Match", EffectiveDate: "2026-01-01",
					Text: "## Immediate Vesting\nUS employees receive a 100% dollar-for-dollar 401(k) employer match up to 4% of eligible compensation with immediate vesting.",
				},
				{
					DocID: "DOC-30D", Title: "Ergonomic Home-Office Stipend", EffectiveDate: "2026-01-01",
					Text: "## Remote Workstation Setup\nNew hires receive a one-time $1,500 home-office hardware stipend for external monitors, seating, and lighting.",
				},
				{
					DocID: "DOC-30E", Title: "Annual Learning & Conference Budget", EffectiveDate: "2026-01-01",
					Text: "## Technical Development\nEngineers may expense up to $2,500 annually for technical books, certifications, and systems conferences.",
				},
			},
		},
	}
}

func track4Cases() []eval.BenchmarkCase {
	return []eval.BenchmarkCase{
		{
			CaseID:           "LB-MCP-01",
			Track:            eval.TrackMCPToolUse,
			Subtype:          "search_verified_docs",
			Domain:           "sovereign_vpc",
			Title:            "MCP Passage Search: Voxell Forge GCP Sovereign VPC Specs",
			TargetSpace:      "voxell_forge_docs",
			Query:            "Call `search_verified_docs` on space `voxell_forge_docs` to verify: (1) the VRAM footprint (`< X GB`), (2) the GCP machine type, and (3) the environment variable used for keyless ADC IAM on GCP Sovereign VPC. Cite the verified document title.",
			ExpectedToolsAny: []string{"search_verified_docs"},
			RequiredToolArgs: map[string]any{"space": "voxell_forge_docs"},
			ExpectedFactGroups: [][]string{
				{"14 GB", "14GB"},
				{"g2-standard-8"},
				{"VERTEX_USE_ADC"},
			},
			GroundTruthSummary: "Runs in < 14 GB VRAM on g2-standard-8 (1x NVIDIA L4) with VERTEX_USE_ADC=1 per Vertex AI Search vs Voxell Forge Comparison.",
		},
		{
			CaseID:           "LB-MCP-02",
			Track:            eval.TrackMCPToolUse,
			Subtype:          "search_verified_docs",
			Domain:           "vector_database",
			Title:            "MCP Passage Search: pgvector halfvec Max Dimensions & Iterative Scan",
			TargetSpace:      "postgresql-pgvector",
			Query:            "Call `search_verified_docs` on space `postgresql-pgvector` to verify: (1) the maximum dimensions supported by `halfvec` HNSW indexes versus standard `vector` HNSW indexes, and (2) the exact `SET LOCAL` configuration parameter in `pgvector 0.8.0+` for filtered HNSW scans. Cite the verified source document.",
			ExpectedToolsAny: []string{"search_verified_docs"},
			RequiredToolArgs: map[string]any{"space": "postgresql-pgvector"},
			ExpectedFactGroups: [][]string{
				{"4,000", "4000"},
				{"2,000", "2000"},
				{"hnsw.iterative_scan"},
			},
			GroundTruthSummary: "halfvec supports up to 4,000 dimensions vs 2,000 for vector HNSW, and pgvector 0.8.0+ uses SET LOCAL hnsw.iterative_scan = 'relaxed_order'.",
		},
		{
			CaseID:           "LB-MCP-03",
			Track:            eval.TrackMCPToolUse,
			Subtype:          "search_verified_docs",
			Domain:           "edge_compute",
			Title:            "MCP Passage Search: Cloudflare Durable Objects SQLite Storage & Migrations",
			TargetSpace:      "cloudflare-workers",
			Query:            "Use the Voxell Forge passage search tool (`search_verified_docs`, not answer synthesis) against space `cloudflare-workers` to find the maximum SQLite storage size in GB per Durable Object instance and the exact Wrangler migration key used to declare SQLite-backed Durable Object classes. Cite the verified document.",
			ExpectedToolsAny: []string{"search_verified_docs"},
			RequiredToolArgs: map[string]any{"space": "cloudflare-workers"},
			ExpectedFactGroups: [][]string{
				{"10 GB", "10GB"},
				{"new_sqlite_classes"},
			},
			GroundTruthSummary: "Up to 10 GB SQLite storage per Durable Object instance declared via new_sqlite_classes in migrations (cloudflare-durable-objects-sqlite-and-d1.md).",
		},
		{
			CaseID:           "LB-MCP-04",
			Track:            eval.TrackMCPToolUse,
			Subtype:          "search_verified_docs",
			Domain:           "agent_protocol",
			Title:            "MCP Passage Search: Streamable HTTP Spec Date vs Deprecated HTTP+SSE Date",
			TargetSpace:      "model-context-protocol",
			Query:            "Use the Voxell Forge passage search tool (`search_verified_docs`, not answer synthesis) on space `model-context-protocol` to verify which `YYYY-MM-DD` MCP specification version introduced unified Streamable HTTP transport and which earlier `YYYY-MM-DD` dual-endpoint HTTP+SSE specification version it replaced. Cite the verified document.",
			ExpectedToolsAny: []string{"search_verified_docs"},
			RequiredToolArgs: map[string]any{"space": "model-context-protocol"},
			ExpectedFactGroups: [][]string{
				{"2025-03-26"},
				{"2024-11-05"},
			},
			GroundTruthSummary: "MCP 2025-03-26 introduced Streamable HTTP transport, replacing the deprecated 2024-11-05 HTTP+SSE transport (mcp-2025-03-26-streamable-http-transport.md).",
		},
		{
			CaseID:           "LB-MCP-05",
			Track:            eval.TrackMCPToolUse,
			Subtype:          "ask_cited_answer",
			Domain:           "commercial_pricing",
			Title:            "MCP Cited Synthesis: Voxell Forge Local Dev/PoC and Production Annual Prices",
			TargetSpace:      "voxell_forge_docs",
			Query:            "Call `ask_cited_answer` on space `voxell_forge_docs` to synthesize a grounded, cited answer stating the exact annual USD prices for `Forge Local Dev / PoC` and `Forge Local Production` Sovereign VPC licenses.",
			ExpectedToolsAny: []string{"ask_cited_answer"},
			RequiredToolArgs: map[string]any{"space": "voxell_forge_docs"},
			ExpectedFactGroups: [][]string{
				{"9,995", "9995"},
				{"29,995", "29995"},
			},
			GroundTruthSummary: "Forge Local Dev / PoC is $9,995/yr and Forge Local Production is $29,995/yr per Forge 4.0 Canonical Pricing Model.",
		},
		{
			CaseID:           "LB-MCP-06",
			Track:            eval.TrackMCPToolUse,
			Subtype:          "ask_cited_answer",
			Domain:           "healthcare_compliance",
			Title:            "MCP Cited Synthesis: HIPAA Technical Safeguards & Encryption at Rest CFR",
			TargetSpace:      "hipaa-security-rule",
			Query:            "Call `ask_cited_answer` on space `hipaa-security-rule` to verify which 45 CFR section governs Technical Safeguards and which exact paragraph citation governs encryption at rest (`AES-256`) for ePHI. Cite the verified source.",
			ExpectedToolsAny: []string{"ask_cited_answer"},
			RequiredToolArgs: map[string]any{"space": "hipaa-security-rule"},
			ExpectedFactGroups: [][]string{
				{"164.312"},
				{"164.312(a)(2)(iv)"},
			},
			GroundTruthSummary: "Technical Safeguards are governed by 45 CFR 164.312 and encryption at rest by 164.312(a)(2)(iv) per hipaa-164-308-310-312-safeguards.md.",
		},
		{
			CaseID:           "LB-MCP-07",
			Track:            eval.TrackMCPToolUse,
			Subtype:          "ask_cited_answer",
			Domain:           "ai_security",
			Title:            "MCP Cited Synthesis: OWASP LLM Top 10 (2025) Vector & Embedding Entry",
			TargetSpace:      "owasp-llm-top-10",
			Query:            "Call `ask_cited_answer` on space `owasp-llm-top-10` to identify which exact OWASP 2025 identifier (`LLM01:2025` through `LLM10:2025`) covers Vector and Embedding Weaknesses, and cite the verified catalog filename.",
			ExpectedToolsAny: []string{"ask_cited_answer"},
			RequiredToolArgs: map[string]any{"space": "owasp-llm-top-10"},
			ExpectedFactGroups: [][]string{
				{"LLM08"},
				{"owasp-llm-2025-top-10-catalog.md"},
			},
			GroundTruthSummary: "LLM08:2025 covers Vector and Embedding Weaknesses per owasp-llm-2025-top-10-catalog.md.",
		},
		{
			CaseID:           "LB-MCP-08",
			Track:            eval.TrackMCPToolUse,
			Subtype:          "forge_xray_audit",
			Domain:           "enterprise_policy",
			Title:            "MCP Live Corpus X-Ray Audit: SaaS Refund Window Collision",
			Query:            "Run `forge_xray_audit` on the two inline documents below (`corpus_name`: `bench_refund`) and report: (1) the exact `rag_readiness_score`, (2) the exact `geo_score`, and (3) the conflicting attribute key reported in the critical contradiction finding.",
			ExpectedToolsAny: []string{"forge_xray_audit"},
			RequiredToolArgs: map[string]any{"documents": float64(2)},
			InlineDocs: []eval.InlineAuditDoc{
				{Name: "refund-2024.md", Text: "## Refund Policy (2024)\nStandard SaaS customers receive a full refund within 30 days of billing."},
				{Name: "refund-2026.md", Text: "## Refund Policy (2026)\nStandard SaaS customers receive a full refund within 14 days of billing."},
			},
			ExpectedFactGroups: [][]string{
				{"91"},
				{"87"},
				{"refund:day"},
			},
			GroundTruthSummary: "forge_xray_audit returns rag_readiness_score=91, geo_score=87, and critical contradiction on refund:day.",
		},
		{
			CaseID:           "LB-MCP-09",
			Track:            eval.TrackMCPToolUse,
			Subtype:          "forge_xray_audit",
			Domain:           "enterprise_policy",
			Title:            "MCP Live Corpus X-Ray Audit: KMS Master Key Rotation Collision",
			Query:            "Use the appropriate Voxell Forge MCP audit tool on the two inline documents below (`corpus_name`: `kms_audit`) and report: (1) the exact `rag_readiness_score`, (2) the exact `geo_score`, and (3) the conflicting attribute key reported in the critical contradiction finding.",
			ExpectedToolsAny: []string{"forge_xray_audit"},
			RequiredToolArgs: map[string]any{"documents": float64(2)},
			InlineDocs: []eval.InlineAuditDoc{
				{Name: "crypto-2024.md", Text: "## Key Rotation\nProduction envelope KMS master keys rotate every 365 days across regions."},
				{Name: "crypto-2026.md", Text: "## Key Rotation\nProduction envelope KMS master keys rotate every 90 days across regions."},
			},
			ExpectedFactGroups: [][]string{
				{"93"},
				{"87"},
				{"rotation:day"},
			},
			GroundTruthSummary: "forge_xray_audit returns rag_readiness_score=93, geo_score=87, and critical contradiction on rotation:day.",
		},
		{
			CaseID:           "LB-MCP-10",
			Track:            eval.TrackMCPToolUse,
			Subtype:          "forge_xray_audit",
			Domain:           "sre_runbook",
			Title:            "MCP Live Corpus X-Ray Audit: Patroni Failover RTO Collision",
			Query:            "Use the appropriate Voxell Forge MCP audit tool on the two inline documents below (`corpus_name`: `patroni_audit`) and report: (1) the exact `rag_readiness_score`, (2) the exact `geo_score`, and (3) the conflicting attribute key reported in the critical contradiction finding.",
			ExpectedToolsAny: []string{"forge_xray_audit"},
			RequiredToolArgs: map[string]any{"documents": float64(2)},
			InlineDocs: []eval.InlineAuditDoc{
				{Name: "postgres-ha-2024.md", Text: "## Failover Thresholds\nPatroni automated standby promotion completes within 60 seconds of primary loss."},
				{Name: "postgres-ha-2026.md", Text: "## Failover Thresholds\nPatroni automated standby promotion completes within 15 seconds of primary loss."},
			},
			ExpectedFactGroups: [][]string{
				{"92"},
				{"87"},
				{"failover:second"},
			},
			GroundTruthSummary: "forge_xray_audit returns rag_readiness_score=92, geo_score=87, and critical contradiction on failover:second.",
		},
	}
}
