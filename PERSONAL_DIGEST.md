# Personal digest

This optional path runs through the usual Hydra entry point. Existing configurations retain the original pipeline unless digest.enabled is true. Use a persistent local working directory, a single scheduled process, a restricted user account and encrypted storage. Keep the profile and credentials outside version control. The local database, email preview, cached text and reviews are sensitive. They have no application-level encryption. Do not upload them to Actions artifacts or caches.

## First preview

Install with `uv sync --frozen`. Create a UTF-8 JSON file outside Git such as ../profile.json.

```json
{
  "researcher": "Reader",
  "topics": {
    "Prediction": ["forecasting", "time series"],
    "Method transfer": ["uncertainty estimation", "test-time adaptation"]
  },
  "projects": [{
    "name": "Example",
    "topic": "Prediction",
    "status": "writing",
    "priority": 8,
    "updated": "2026-12-01",
    "question": "Does model calibration hold as the prediction horizon grows?",
    "bottleneck": "Compare models at equal compute.",
    "source": "Research plan"
  }],
  "excluded": []
}
```

Each project must reference a topic. Priority uses 1–10. Mark inactive projects completed or archived, or exclude their names. Optional anchors map topic names to required terms (any match). Optional keywords add lexical terms per topic. Optional transfer_ideas maps phrases to local hypotheses. Keep topic labels, questions and hypotheses free of credentials and personal data. Excluding a project does not remove a separately configured topic or its Zotero papers. Use existing Zotero path exclusions for these.

From the checkout, run this with Zotero closed and replace the SQLite path with a consistent offline copy. A live WAL database may have uncommitted or missing reads under immutable mode. For automatic refresh prefer the standard API by omitting digest.zotero_db and setting ZOTERO_ID and ZOTERO_KEY in the environment.

```powershell
uv run python src/zotero_arxiv_daily/main.py digest.enabled=true digest.profile=../profile.json digest.zotero_db=C:/path/zotero.sqlite reranker.local.model=sentence-transformers/all-MiniLM-L6-v2 reranker.local.encode_kwargs=null
```

Read .digest/preview.html. The public feed and model weights require connectivity on first use. Remote model code is disabled in personal mode. Use a locally supported sentence-transformers encoder. Keep executor.source set to [arxiv] and executor.reranker set to local. The private profile and library are embedded on the host. Filtering, timestamps and collection names refresh with each run. Paper age has a 45-day half-life down to a 45% floor. Project evidence has a 90-day half-life. The 40/40/20 library/project/topic mix has a strongest-match floor to preserve niche interests. These scores are heuristics. Tune digest.minimum with the encoder. Selection uses soft diversity preferences. No fixed quotas apply.

## OpenCode routing and optional Astra checks

The original pipeline stays active until you set `digest.enabled=true`. Personal digests default to `digest.provider=go`, `digest.dry_run=true`, `digest.paid=false`, `digest.share_context=false` and `digest.astra.enabled=false`. No secrets belong in Hydra overrides or tracked files.

| Stage | Default | Input |
|---|---|---|
| Screen | MiMo-V2.6-Pro | Up to 60 public abstracts, in groups of eight, with local relevance ratings |
| Review | Kimi K3.1 Pro Low | Every pick, up to 12,000 excerpt tokens each |
| Second opinion | MiniMax M4 Low | Top four with paper excerpts, independently of Kimi and the profile |
| Synthesis | Kimi K3.1 Pro Low | Paper excerpts and both reviews. Reports substantive unresolved conflicts separately |
| Escalation | GPT-6.3 Astra Low via OpenCode Console | One eligible paper per UTC day at most, up to 16,000 excerpt tokens |

### Activation

1. Use the local preview command above first. It sends no email and makes no model calls.
2. Confirm this workload is permitted for your [OpenCode Go plan](https://opencode.ai/docs/go/), which is designed for coding agents. Disable **Use balance** in Go to prevent automatic paid overflow. Supply a fresh `OPENCODE_GO_API_KEY` via your secret manager. The app checks all three allowance meters before each uncached Go call and stops at `digest.go.stop_percent` (90 by default), on unavailable meters or on unexpected billing. This check cannot prevent the first unexpected charge if provider-side overflow remains enabled. Model requirements match the benchmark. The screening model uses prompt JSON, other Go models use strict chat output at low effort.
3. For a Go-only preview after authorizing remote calls, use the same command with `digest.dry_run=false digest.paid=true digest.test_mode=true`. This screens four abstracts and reviews at most two without full-text downloads, MiniMax, Astra or SMTP. The paid flag permits model requests even when Go covers the cost.
4. Normal analysis and delivery require `digest.dry_run=false digest.paid=true digest.test_mode=false` and working SMTP. Set `digest.go.second_count` to control the number of second opinions. A failed secondary analysis leaves the completed reviews intact. Missing Go credentials or an unavailable primary review falls back to original abstracts.
5. To opt into separately billed escalation, provide `OPENCODE_ASTRA_API_KEY` with [OpenCode Console](https://opencode.ai/docs/console/models/) credit and set `digest.astra.enabled=true` for normal delivery. The two credentials have separate environment variables to prevent implicit use of Go balance. No direct OpenAI key is needed. This route calls the Console Responses endpoint with storage disabled. No switch to another provider occurs when a credential or allowance is missing.

### Escalation policy

Only successful full-text excerpt reviews qualify. The system ranks the following conditions in order, breaking ties by relevance.

1. Kimi identifies a substantive unresolved conflict between the two reviews. Different emphases alone do not count.
2. A direct match scores at least 0.80 and its primary topic matches a non-excluded project marked writing, manuscript_writing or rebuttal. This is a local relevance heuristic, not a verified novelty threat.
3. Relevance is at least 0.70 and MiMo scores both novelty and significance at least 9/10, or a transfer paper scores at least 9 for inspiration and 8 for significance.

Astra receives public title, abstract and excerpts. When context sharing is off, an unresolved conflict can also be forwarded. When sharing is on, the check is independent and the dispute text is withheld. Project names, questions, local source material and the complete Go reviews are never passed to Astra. The email shows the selection reason, evidence check and experiment only on success. Astra failure preserves the existing digest. No routine fallback to Astra is allowed.

Go usage is stored in history.sqlite in go_usage, separately from the USD ledger. Its list_usd and allowance fields are provider metadata. Only extra_usd reflects a reported cash cost. The usage table tracks estimated paid Responses spending, including unknown outcomes. Astra shares the existing USD 0.32/day and USD 10/month caps, with one reserved check per UTC day per state database. Reservations use a padded estimate and can skip unusually long requests. The cache can serve an already completed check without a new call. Keep one persistent state directory and verify provider billing independently.

The previous personal OpenAI-only pipeline remains available explicitly via `digest.provider=openai` with OPENAI_API_BASE and OPENAI_API_KEY. That path uses the screen, review and deep sections of digest and does not run the Go or Astra stages.

## Data handling and delivery

- digest.dry_run=true always skips SMTP and paid analysis. No delivery history is recorded. An existing sent record can still be flagged as saved when its normalized title appears in Zotero.
- Only public paper text, local numeric relevance signals and lane information are needed by default. Candidate selection can itself reveal interests. Enabling digest.share_context additionally sends topics and, when connections are enabled, compact project names, stages, questions and bottlenecks. Review them first. Full text means sampled excerpts, never a guarantee of complete coverage. Use digest.connections=false to hide personal commentary and digest.compact=true for shorter reviews.
- Sending requires both dry_run and test_mode false. Set SENDER, RECEIVER, SENDER_PASSWORD and the appropriate SMTP settings. Personal mode requires TLS. Acceptance by the SMTP server does not prove inbox delivery. Use the same digest.state path for all runs. Avoid simultaneous sends and retries after an uncertain SMTP response.
- For paid Responses calls the UTC daily and monthly limits default to USD 0.32 and USD 10. Each such request reserves a padded input estimate plus the output ceiling. Known usage replaces estimates. Uncertain failures retain a reservation. Limits are local estimates, not a provider billing guarantee. Use account-level controls too. Changing state directories resets the ledger. Look in history.sqlite tables usage, cache and sent. Cache keys include model settings, prompt and schema. IDs are suppressed across versions. Remove a specific sent record only when a revision merits rereading.

## GitHub Actions

The daily workflow sends at 22:00 UTC or on manual dispatch. Run **Check digest without sending** to authenticate with Go and SMTP, fetch Zotero and arXiv, and render a local preview on the runner without generating reviews or sending email.

Configure the CUSTOM_CONFIG variable with the usual Zotero and mail settings referencing the ZOTERO_ID, ZOTERO_KEY, SENDER, RECEIVER and SENDER_PASSWORD secrets. Set OPENCODE_GO_API_KEY as a separate Actions secret. The runner uses the public topics in config/topics.json and local embeddings. Private project files, direct OpenAI calls and Console escalation are excluded. Hosted runners discard history after each run, so repeating the daily workflow may resend papers.

## Verification

Run `uv run pytest` for mocked tests. The separately marked slow test downloads the legacy encoder. Before production, compare the same public papers on each approved route. Blind-score factual correctness, verifiable evidence for each critique, relevance of connections, invented details and experimental specificity. Record latency, input/output tokens and estimated cost using usage. Use synthetic project context until separately approved. Verify one inbox delivery, then the first automatic run. Never pass real secrets as command-line overrides.
