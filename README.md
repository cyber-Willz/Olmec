# Olmec AI OS (aios) v0.3 — temporal reasoning, reputation, policy, distribution, real embeddings

One kernel binding six subsystems. HilbNet and NexGraph are your uploaded sources, vendored **unmodified** under `vendor/`.

```
                       +-------------------- Kernel --------------------+
 goal -> agent loop -> | capability check -> risk -> HITL gate -> exec   | -> audit chain (HMAC)
 (ReAct, durable)      +-----+------------+-----------+---------+--------+
                             |            |           |         |
                    Knowledge graph   Long-term    HilbNet    Human review queue
                    (NexGraph :Entity  memory       sheaf GNN  (approve / reject /
                     :REL facts,       (episodic/   link+kind  edit / answer;
                     confidence,       semantic/    models)    2-person for critical)
                     quarantine)       procedural)
                             \___________ all persisted in one NexGraph database ___________/
```

| Layer | Implementation |
|---|---|
| Storage | NexGraph property hypergraph: WAL + checkpoints, MVCC, HNSW vector indexes, NQL; optional encryption at rest (`AIOS_MASTER_KEY`, 32+ bytes) |
| Knowledge graph (`kg`) | `:Entity` / `:REL` facts with confidence, source, support. Noisy-OR evidence merging. Low-confidence or contradicting (functional predicate) facts are **quarantined** for review. Retractions are not resurrected by new automated evidence. Offline rule-based extraction (+ explicit `s \| p \| o` lines) |
| GNN (`gnn`) | HilbNet sheaf network (learned Householder transports) on the live graph. **Link model**: self-supervised, link suggestions + per-fact surprise/sheaf energy. **Kind model**: classifies unlabelled entities. Leak-free features (name + predicate-role histograms). Held-out metric vs a no-graph baseline on every train. Persisted and reloaded |
| Long-term memory (`memory`) | episodic / semantic / procedural; recall = similarity + recency + importance + use + KG entity links; reinforcement; consolidation of episode clusters; decay and forgetting; human feedback stored as procedural lessons |
| Agents (`kernel`, `tools`, `llm`) | researcher, curator, analyst, admin, orchestrator (delegation, depth <= 3). 40 tools (13 original, 14+ temporal/policy/trust/reasoning, 2 cluster, 10 fund), each with a capability and a risk level. Transcripts persist: a process blocked on a human survives restarts |
| Human-in-the-loop (`hitl`) | Low runs; Medium runs after 5 approvals / 0 rejections (graduated autonomy) else asks; High asks; Critical needs two distinct people. Also fact reviews, GNN proposals (never auto-applied), and `ask_human` questions. Edit-before-approve. Pluggable reviewers: queue, terminal, scripted |
| Audit (`audit`) | every spawn/allow/deny/exec/decision is an HMAC-SHA256-chained node; `aios audit verify` |

## v0.2: hedge-fund portfolio management (`src/fund/`)

A paper-trading desk built on the same kernel. Three new agents: **pm** (analytics + trade), **quant** (analytics only), **risk_officer** (read-only). New capabilities `Portfolio` and `Trade` make that separation enforceable: a quant that tries `book_rebalance` is denied and the denial is audited. Pure Rust, no new dependencies.

| Module | What it does |
|---|---|
| `data` / `csv` | Return panels from EDHEC hedge-fund indices (13 strategies, monthly), a 9-asset-class monthly set, Fama-French factors, and equity closes (AAPL, AMZN, GOOGL, META, NFLX, MSFT; dividend-adjusted per-ticker files take priority) |
| `stats` | Ann. return / vol / Sharpe / Sortino / max drawdown / historical VaR & CVaR / Cornish-Fisher VaR; Ledoit-Wolf covariance shrinkage |
| `optimize` | Equal weight, inverse vol, min-variance, max-Sharpe, **risk parity (ERC)**, **HRP**. Box + budget constraints are enforced exactly (FISTA projected gradient with a bisection projection); infeasible bounds are an error, not a silent violation |
| `factor` | OLS with t-stats, Fama-French 3-factor attribution, Sharpe style analysis (constrained QP) |
| `backtest` | Walk-forward: weights at each rebalance use only earlier data (tested), drifting weights, bps costs, optional vol-target overlay and drawdown stop |
| `signals` | 13F super-investor hold-ratio **rank-IC test**; heuristic idea lists from the latest 13F, insider buying and a filing-quality filter |
| `book` | Paper book in NexGraph (`:Book`, `:Position`, `:Fill`). Orders are validated as a batch against hard limits (max weight 20%, min cash 2%, max 30 names, no shorting, no leverage) and applied in **one transaction** |
| `tools` | `fund_optimize fund_backtest fund_factor fund_signal_ic fund_ideas fund_kg_import_13f book_open book_status book_risk book_rebalance` |

**Governance of trading.** Analytics are Low risk. `book_open` is High. `book_rebalance` is tiered by turnover as a fraction of NAV: <=5% Medium (graduated autonomy), <=25% High, above that **Critical, two distinct approvers**. Hard limits are checked *after* approval, so signatures cannot authorise a breach (covered by a test). Executed rebalances are written to long-term memory; 13F holdings can be loaded into the knowledge graph as `(fund, holds, ticker)` facts, where the HilbNet link model can suggest more as human-reviewed proposals.

```bash
export AIOS_FUND_DATA=/path/to/datasets      # folder containing archive_1 ... archive_7
aios fund-demo                                # scripted end-to-end tour
aios fund "open the book with 1,000,000"      # high risk: blocks for a human
aios approvals && aios approve <id> && aios resume
aios fund "backtest all methods on the edhec hedge fund indices"
aios fund "factor attribution of Global Macro"
aios fund "rebalance to risk parity on equities, max 20% per name"   # critical: two approvers (AIOS_USER differs)
aios fund "book risk"; aios fund "show the book"
```

### What the supplied data does and does not support
* **Supported, measured:** optimiser comparison and factor attribution on EDHEC / multi-asset / equity returns; the 13F hold-ratio signal on 2013-2023 data with forward returns (42 quarters, ~44k stock-quarters): mean rank IC **0.031 (t 3.06)**, top-decile excess about 0.6%/quarter (t 1.35). A real but weak effect; the *change* in hold ratio shows none (IC 0.003, t 0.46).
* **Heuristic, NOT backtested:** the recent-13F conviction list, insider-buy score and filing-quality filter, because the supplied filings have no price history. The insider score is crude (it counts related-party and 10%-owner buys and is dominated by size), so treat it as a screening aid for a human, not an alpha claim.
* **Not used:** the RL "Intelligent Finance" asset file (synthetic, dates to 2037) and `backtest.json` (no schema).
* The equity universe is 6 mega-cap tech names over ~4 years, so equity backtests mostly show one correlated bet. Backtests are in-sample in the sense that datasets and settings were chosen after seeing them. No broker, no live prices, no taxes or borrow costs; fills are at the supplied closes plus a flat fee. **This is research tooling, not investment advice.**
* `RuleLlm` routes fund goals with keywords; it is not a language model. Build with `--features http-llm` for a real one (the fund tools are unchanged).


## v0.3: what was added

| Area | What it does | Where |
|---|---|---|
| **Temporal reasoning** | Bitemporal facts: *valid time* (`valid_from`/`valid_to`, half-open) separate from *recorded time*. Disjoint validity periods of a functional predicate do **not** conflict (Paris 2010-15, Berlin 2016-22); overlapping ones do. `supersede` closes the old value and starts the new one. `facts_as_of`, `history`, `timeline`. Natural-language times (`last quarter`, `q2 2020`, `since 2019`, `2018..2021`). Allen interval relations. Simple Temporal Network solver (Floyd-Warshall) for schedule consistency (`time_solve`). Per-predicate staleness half-lives. v0.2 databases open unchanged (undated = valid forever) | `temporal.rs`, `kg.rs`, tools `kg_timeline kg_as_of kg_history kg_assert_temporal kg_supersede kg_temporal_check time_parse time_solve` |
| **Trust / reputation** | Beta-posterior scores with exponential time decay for agent-tool pairs, fact sources and cluster workers. Failures weigh more than successes (rejection = 4x). The HITL gate now uses the **conservative lower bound**: autonomy is earned by the evidence that `graduate_after` clean approvals provide and is lost by a rejection. A source's reputation only *discounts* its facts, never inflates them. Same-source repeats do not compound (distinct-source noisy-OR). EigenTrust / PeerTrust utilities for sybil-resistant peer scoring. v0.2 `:Trust` counts migrate lazily | `trust.rs`, `hitl.rs`, tool `trust_report` |
| **Policy-aware access control** | ABAC rule DSL stored in the graph: `name@priority: deny|escalate <risk>|approvers N tool=.. agent=.. cap=.. chain=.. if <conditions> reason "..."`. Conditions over arguments, risk, trust, delegation depth/chain, clearance, time-of-day, weekday and call rates (`calls >= 3 per 1h`). Deny overrides; obligations stack (risk floor, extra approvers). Evaluated after the capability check and before the HITL gate, and **re-checked at execution**, so a human edit or a rule change during a pending approval cannot slip through. Multi-level classification (`public < internal < confidential < restricted`), agent clearance, "no read up" in every read tool, memory recall and the reasoner. Dry-run `policy_explain`. Two built-in rules (path traversal; privileged tools cannot be reached through delegation) | `policy.rs`, `classify.rs`, tools `policy_* kg_classify` |
| **Distributed execution** | Coordinator / worker / client over std TCP. Frames are AEAD-encrypted (XChaCha20-Poly1305) and bound to direction, sequence number and a per-connection challenge (no replay or reordering). Scheduler: priorities, dependencies (outputs passed to dependents), leases + heartbeats, retries, dead-letter with cascade, **quorum execution** on distinct workers with majority vote and reputation penalties for disagreeing nodes. Workers run only registered pure tasks (`echo`, `sum`, `embed_batch`, yours), so they cannot bypass capabilities, policy or approvals. `Kernel::reembed_distributed` spreads re-embedding over the pool. `Kernel::run_parallel` runs agent processes concurrently in-process | `dist/`, tools `cluster_run cluster_status`, CLI `aios cluster ...` |
| **Foundation-model embeddings** | `HttpEmbedder` for any OpenAI-compatible `/v1/embeddings` endpoint (batching, retries with backoff, query/document prefixes, order restoration, dimension and finiteness checks). Vectors live under a **per-model property key**, so switching models never collides with an existing vector index; `aios reembed` back-fills (resumable). `CachedEmbedder`, `FitDim`, and a retrieval eval harness (recall@k, MRR). Embedding failures now **propagate** instead of silently storing a zero vector | `embed.rs`, `embed_http.rs`, `http.rs` (feature `http-llm`) |
| **Reasoning** | `Kernel::answer` / tool `kg_answer` / `aios reason`: GraphRAG over currently-valid (or period-matched) facts and memories the asker is cleared for; the model must cite `[n]`; citations are validated, answers are sampled several times and clustered (self-consistency score); no evidence means no model call and an explicit abstention. LLM backends: Anthropic (retries, `ANTHROPIC_BASE_URL`) and any OpenAI-compatible chat endpoint (`AIOS_LLM_URL`) | `reason.rs`, `llm.rs` |

```bash
# temporal
aios run curator "..."; aios kg timeline "Acme"; aios kg asof Acme 2012; aios kg history Acme "located in"
# policy
aios policy set 'bigbook@500: escalate critical tool=book_rebalance if arg.max_weight > 0.15'
aios policy explain pm book_rebalance max_weight=0.2
# real embeddings (build with --features http-llm)
export AIOS_EMBED_URL=http://localhost:11434/v1/embeddings AIOS_EMBED_MODEL=nomic-embed-text AIOS_EMBED_DIM=768
aios reembed
export AIOS_LLM_URL=http://localhost:11434/v1/chat/completions AIOS_LLM_MODEL=llama3.1
aios reason "who was the CEO of Acme in 2012?"
# cluster
export AIOS_CLUSTER_KEY=$(openssl rand -hex 32)
aios cluster serve 0.0.0.0:7477 &        aios cluster worker host:7477 &   # on each worker machine
AIOS_CLUSTER_ADDR=host:7477 aios reembed --cluster
aios cluster demo                         # local 4-worker, quorum-of-3 self-test
```
Embedding-space configuration: `AIOS_EMBED_URL, AIOS_EMBED_MODEL, AIOS_EMBED_DIM` (multiple of 8; default 1024), `AIOS_EMBED_KEY, AIOS_EMBED_SEND_DIMS=1, AIOS_EMBED_QUERY_PREFIX, AIOS_EMBED_DOC_PREFIX`. Workers must use the same embedding configuration as the coordinator's database; mismatches are refused.


## Use

```bash
cargo build --release
./target/release/aios demo                      # end-to-end tour, temp dir
export AIOS_HOME=./aios_data
aios ingest -t "Acme Corp supplies Globex. Acme Corp is a company."   # -> blocks: medium risk
aios approvals; aios approve 3; aios resume
aios ask "What does Acme Corp supply?"
aios gnn train; aios gnn related "Acme Corp"
aios run admin "Retract: Acme Corp | supplies | Globex"             # high risk -> needs approval
aios kg query "MATCH (a:Entity)-[r:REL]->(b) RETURN a.name, r.predicate, b.name, r.status"
aios audit verify
```
Add `-i` to `run/ask/ingest/gnn/resume` to be asked on the terminal instead of queueing. Library use: `Kernel::open(dir, llm, reviewer)`.

Real LLM: `cargo build --release --features http-llm`, set `ANTHROPIC_API_KEY` (and optionally `AIOS_MODEL`).
Set `AIOS_AUDIT_KEY` for a private audit MAC key.

## Tests
`cargo test --release` (also with `--features http-llm`): 39 unit tests (temporal, trust, policy, wire, scheduler, reasoner; +5 HTTP-embedder tests against a mock server with the feature), 19 v0.1 integration tests, 8 fund tests, 4 v0.3 kernel tests (temporal tools, clearance across read tools, policy deny/escalate/edit re-check, earned and revoked autonomy) and 6 distributed tests over loopback (dependencies, crashed-worker lease expiry, lying worker outvoted by quorum, bad secret rejected, distributed re-embed identical to local, wrong-embedding-space refusal). Earlier: 19 v0.1 integration tests plus 8 fund tests (optimiser constraints and ERC/min-variance correctness on correlated data, no-lookahead backtest, atomic book with hard limits, full desk flow with gates/capabilities/two-person rule/audit). v0.1 tests cover (restart durability, blocked-process resume, delegation, capability denial, risk gating, two-person rule, graduated autonomy, edit-before-approve, audit tamper detection, GNN train/reload/proposal flow, memory consolidation and forgetting). Vendored HilbNet: 27 + 5 tests pass.

## Honest limitations
* **`RuleLlm` is not a language model.** It is a keyword -> tool-sequence policy so everything runs offline. The reasoner is extractive with it. Open-ended reasoning needs a real backend.
* **The HTTP embedder and the Anthropic / OpenAI-compatible chat backends were tested only against a local mock server** (wire format, ordering, retries, error handling), **never against a live API or a real model**: there was no key or network route in the build sandbox. Retrieval quality with a real model is therefore unmeasured here; use `embed::eval` on your own data before trusting a model choice. Likewise the self-consistency and citation checks reduce, but do not remove, hallucination and prompt injection from ingested text; the action gates (capability, policy, human approval) are what actually bound the damage.
* **Distributed execution is verified on loopback only** (threads in one machine, real TCP). Not tested across machines, under partitions, or at scale; the coordinator is a single process with in-memory job state (a restart loses queued jobs; clients resubmit; tasks must be idempotent), thread-per-connection, intended for tens to low hundreds of workers. The cluster secret authenticates and encrypts but gives no forward secrecy or per-node identity; use a private network or mTLS and rely on quorum for faulty workers. Workers run pure tasks only; running full agents remotely is not implemented. `cluster_run` payloads leave the machine, so govern it with policy.
* Policy: conditions cannot reference data inside the graph (only call context), the call-rate window is in memory and is re-seeded from the audit log at startup, and classification is per entity/fact (no row- or field-level rules). Default is allow when no rule matches (`PolicyEngine::default_allow`).
* Temporal: validity bounds come from the caller or from time expressions in text; the offline extractor does not infer dates from prose. Stale facts are down-weighted only if a `Freshness` model is configured. Time-travel over *recorded* time past a NexGraph checkpoint is not guaranteed (history compaction).
* Trust: reputation priors and weights are sensible defaults, not calibrated to your data. EigenTrust resists sybil clusters only relative to the pre-trusted set you give it.
* Embeddings are feature hashing (lexical overlap) unless you configure the HTTP embedder. Changing models needs a `reembed`; until it finishes, search in the new space covers only re-embedded items (coverage is reported).
* The GNN is dense, capped at 5000 entities. Quality is data dependent: on a synthetic 8-company/40-person graph, held-out link AUC was ~0.6-0.94 across seeds vs ~0.2 for the raw-feature baseline; on tiny graphs the held-out number is meaningless. Its proposals go to a human for exactly that reason.
* Rule extraction handles simple declarative sentences only. Functional predicates are a fixed default list (`KnowledgeGraph::set_functional`).
* Single-process database: the directory is exclusively locked. Not exercised: PostgreSQL backend, NexGraph HTTPS server, concurrent multi-writer load.

---

## NexCortex integration (evidence triage; a human decides)

`vendor/nexcortex` (NexCortex: NexGraph knowledge → heat-diffusion/spectral features → connectome-RNN working
memory → explanation → human decision) is wired in through `src/cortex.rs`.

```
aios cortex triage "web-01:0.9:WAF alert; app-02:0.7" [--hops N] [--top K] [--as agent]   # earliest evidence first
aios cortex decide <brief> approve|override|reject|defer [entity] [--note ..]            # YOUR decision ($AIOS_USER)
aios cortex history [N]      aios cortex train <entity>      aios cortex-demo
aios run triager "triage: web-01:0.9; app-02:0.7"          # offline agent route
```

* **Scope.** The analysis runs on the connected part of the knowledge graph around the evidence, using only
  *active, currently-valid* facts at or below the caller's clearance, weighted by staleness-discounted
  confidence. Nothing above the clearance reaches the ranking, the explanation or an LLM prompt. All evidence must
  lie in one connected component (the spectral stages require it); `--hops` bounds the neighbourhood and
  `AIOS_CORTEX_MAX_ENTITIES` (default 2000, memory ~ 80 B x n^2) refuses oversize scopes.
* **Tools.** `cortex_triage` and `cortex_history` (capability `Cortex`, low risk, read-only plus a stored brief) and
  `cortex_decide` (capability `CortexDecide`, **always high risk**): an agent can only *propose* a decision; a human
  approves it, or edits the arguments, which records their own choice (an override). The approver is the operator of
  record. Rejecting the approval records nothing. One decision per brief.
* **Learning.** Decisions are `:CortexDecision` nodes in the kernel database and are replayed into each analysis
  (precedent features, optional priors via `AIOS_CORTEX_PRIOR_WEIGHT`, default 0 because NexCortex recommends 0 with a
  readout). `aios cortex train <entity>` fits the learned readout (needs >= 8 usable decisions); it is stored and
  attached only for the *exact* graph state, configuration and clearance it was trained for, and only if it beat the
  untrained rule held-out. Because the live graph changes, readouts go stale quickly: triage says so in the brief's
  caveats and falls back to the fixed rule; retrain periodically.
* **Explanations** use the kernel LLM with NexCortex's grounding check (must name the top candidate and mention no
  other entity); on failure they are shown as unverified behind the deterministic template. The offline `RuleLlm`
  always gets the template (`LlmBackend::is_language_model`). Explanations never change the ranking.
* Briefs, decisions and readouts live in the NexGraph database (WAL/encryption as for everything else); the NexCortex
  knowledge base itself is derived and rebuilt per call. Decisions are audited (`cortex_decision`).


