use aios::hitl::*;
use aios::kernel::{Kernel, RunState};
use aios::llm::{LlmBackend, RuleLlm};
use aios::memory::MemKind;
use std::io::IsTerminal;
use std::sync::Arc;

const HELP: &str = "aios - AI operating system (HilbNet GNN + NexGraph knowledge graph + agents + long-term memory + human-in-the-loop)

USAGE: aios <command> [args]        data dir: $AIOS_HOME or ./aios_data

  demo                              self-contained end-to-end tour in a temp directory
  status                            counts, models, backend
  ingest <file> | -t \"text\"         learn facts from text (curator agent)
  run <agent> \"goal\" [-i]           run an agent (-i: ask for approvals on the terminal)
  ask \"question\"                    researcher agent
  ps                                process table
  approvals                         pending human-review queue
  approve <id> [note..]             approve (2 different $AIOS_USER values needed for critical)
  reject <id> [reason..]            reject
  edit <id> key=value ..            approve with edited arguments
  answer <id> text..                answer an agent's question
  resume                            continue processes whose approvals were decided
  memory recall <q> | list | consolidate | forget
  gnn train | related <entity> | surprise
  kg facts <entity> | query \"<NQL>\" | contradictions
  audit [verify]                    show / verify the tamper-evident log
  agents                            agents and their capabilities

v0.3:
  kg timeline <entity> | asof <entity> <when> | history <subject> <predicate>
  reason \"question\" [--as <agent>]  grounded answer with citations (clearance of that agent; default researcher)
  policy list | explain <agent> <tool> [k=v..] | set \"<rule>\" | remove <id> | enable|disable <id>
  trust [agent_tool|source|node]    reputation scores
  reembed [--cluster]               back-fill vectors after switching embedding model (see $AIOS_EMBED_*)
  cluster serve <bind> | worker <addr> [name] | status | demo
                                    needs $AIOS_CLUSTER_KEY (>= 32 bytes); client commands also $AIOS_CLUSTER_ADDR
  fund \"<goal>\" [-i]                hedge-fund desk: orchestrator routes to pm / quant / risk_officer, e.g.
                                      fund \"open the book with 1,000,000\"
                                      fund \"backtest risk parity on the edhec hedge fund indices\"
                                      fund \"rebalance to risk parity on equities, max 10% per name\"
                                      fund \"show the book\" | \"book risk\" | \"ideas\" | \"factor attribution of Global Macro\"
  fund-demo                         end-to-end paper-trading tour (needs the datasets: $AIOS_FUND_DATA)

NexCortex evidence triage (human decides; the machine only ranks):
  cortex triage \"entity:sev[:note]; ..\" [--question Q] [--hops N] [--top K] [--as <agent>]
                                    rank the entities the evidence implicates (earliest evidence first); stores a brief
  cortex decide <brief> approve|override|reject|defer [entity] [--note ..]
                                    record YOUR decision ($AIOS_USER); it feeds priors, precedent and readout training
  cortex history [N]                recent decisions
  cortex train <entity>             fit the learned readout from logged decisions in the graph around <entity>
  cortex-demo                       self-contained tour; agents: `run triager \"triage: web-01:0.9; db-02:0.6\"`
                                    knobs: $AIOS_CORTEX_MAX_ENTITIES (2000) $AIOS_CORTEX_TOP_K (5) $AIOS_CORTEX_PRIOR_WEIGHT (0)

Agents: researcher, curator, analyst, admin, orchestrator, triager, pm, quant, risk_officer. Datasets: $AIOS_FUND_DATA (default ./fund_data, holding archive_1..archive_7). LLM: RuleLlm offline policy by default;
build with --features http-llm and set ANTHROPIC_API_KEY for a real model.";

fn backend() -> Arc<dyn LlmBackend> {
    #[cfg(feature = "http-llm")]
    {
        if let Some(l) = aios::llm::AnthropicLlm::from_env() {
            return Arc::new(l);
        }
        if let Some(l) = aios::llm::OpenAiLlm::from_env() {
            return Arc::new(l);
        }
    }
    Arc::new(RuleLlm)
}

fn embedder() -> aios::Result<Arc<dyn aios::embed::Embedder>> {
    #[cfg(feature = "http-llm")]
    if let Some(e) = aios::embed_http::HttpEmbedder::from_env() {
        return Ok(Arc::new(aios::embed::CachedEmbedder::new(Arc::new(e?), 4096)));
    }
    #[cfg(not(feature = "http-llm"))]
    if std::env::var("AIOS_EMBED_URL").is_ok() {
        return Err(aios::Error::Invalid("AIOS_EMBED_URL is set but this binary was built without --features http-llm".into()));
    }
    Ok(Arc::new(aios::embed::HashEmbedder::default()))
}

fn cluster_key() -> aios::Result<String> {
    std::env::var("AIOS_CLUSTER_KEY").map_err(|_| aios::Error::Invalid("set AIOS_CLUSTER_KEY (>= 32 bytes of secret)".into()))
}

fn cluster_client() -> aios::Result<aios::dist::ClusterClient> {
    let addr = std::env::var("AIOS_CLUSTER_ADDR").map_err(|_| aios::Error::Invalid("set AIOS_CLUSTER_ADDR=host:port".into()))?;
    Ok(aios::dist::ClusterClient::new(&addr, &cluster_key()?))
}

fn user() -> String {
    std::env::var("AIOS_USER").or_else(|_| std::env::var("USER")).unwrap_or_else(|_| "operator".into())
}

fn open(interactive: bool) -> aios::Result<Kernel> {
    let dir = std::env::var("AIOS_HOME").unwrap_or_else(|_| "aios_data".into());
    let rev: Arc<dyn Reviewer> = if interactive { Arc::new(StdioReviewer { user: user() }) } else { Arc::new(QueueReviewer) };
    let mut k = Kernel::open_with_embedder(dir, backend(), rev, embedder()?)?;
    install_fund(&mut k)?;
    Ok(k)
}

fn install_fund(k: &mut Kernel) -> aios::Result<()> {
    let root = std::env::var("AIOS_FUND_DATA").unwrap_or_else(|_| "fund_data".into());
    aios::fund::tools::install(k, aios::fund::tools::FundData::new(root))
}

fn show(st: &RunState) {
    match st {
        RunState::Done(r) => println!("{r}"),
        RunState::Blocked(id) => println!("BLOCKED: waiting for a human (see `aios approvals`; request #{id})"),
        RunState::Failed(e) => println!("FAILED: {e}"),
    }
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn real_main() -> aios::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let interactive = a.iter().any(|x| x == "-i") && std::io::stdin().is_terminal();
    let a: Vec<String> = a.into_iter().filter(|x| x != "-i").collect();
    let cmd = a.first().map(|s| s.as_str()).unwrap_or("help");
    let rest = &a[1.min(a.len())..];
    match cmd {
        "help" | "-h" | "--help" => println!("{HELP}"),
        "demo" => demo()?,
        "status" => {
            let k = open(false)?;
            let (act, quar) = (k.kg.fact_count("active"), k.kg.fact_count("quarantined"));
            let m = k.mem.stats();
            println!("backend: {}\nentities {} | facts {} active, {} quarantined\nmemory: {} episodic, {} semantic, {} procedural\ngnn: link model {}, kind model {}\npending approvals: {}\nprocesses: {}\naudit entries: {}", k.llm.name(), k.kg.entity_count(), act, quar, m.episodic, m.semantic, m.procedural, if k.gnn.is_trained() { "trained" } else { "not trained" }, if k.gnn.kind_trained() { "trained" } else { "not trained" }, k.hitl.pending().len(), k.ps().len(), k.audit.entries().len());
        }
        "ingest" => {
            let k = open(interactive)?;
            let text = match rest.first().map(|s| s.as_str()) {
                Some("-t") => rest[1..].join(" "),
                Some(f) => std::fs::read_to_string(f)?,
                None => return Err(aios::Error::Invalid("ingest <file> | -t text".into())),
            };
            let (_, st) = k.run_goal("curator", &format!("Learn: {text}"))?;
            show(&st);
        }
        "run" => {
            if rest.len() < 2 {
                return Err(aios::Error::Invalid("run <agent> \"goal\"".into()));
            }
            let k = open(interactive)?;
            let (pid, st) = k.run_goal(&rest[0], &rest[1..].join(" "))?;
            println!("[pid {pid}]");
            show(&st);
        }
        "ask" => {
            let k = open(interactive)?;
            let (_, st) = k.run_goal("researcher", &rest.join(" "))?;
            show(&st);
        }
        "ps" => {
            for p in open(false)?.ps() {
                println!("{:>4}  {:<12} {:<8} step {:<2} {}", p.pid, p.agent, p.state.as_str(), p.step, p.goal.chars().take(60).collect::<String>());
            }
        }
        "approvals" => {
            let k = open(false)?;
            let p = k.hitl.pending();
            if p.is_empty() {
                println!("nothing pending");
            }
            for r in p {
                let args: Vec<String> = r.args.iter().map(|(k, v)| format!("{k}={v}")).collect();
                println!("#{:<4} {:<11} {:<8} {} {}\n      {}{}", r.id, r.kind.as_str(), r.risk.name(), r.action, args.join(" "), r.reason, if r.needed > 1 { format!("\n      needs {} distinct approvers, has {:?}", r.needed, r.approvers) } else { String::new() });
            }
        }
        "approve" | "reject" | "edit" | "answer" => {
            let id: u64 = rest.first().and_then(|x| x.parse().ok()).ok_or_else(|| aios::Error::Invalid(format!("{cmd} <id> ...")))?;
            let k = open(false)?;
            let (by, tail) = (user(), rest[1..].join(" "));
            let d = match cmd {
                "approve" => Decision::Approve { by, note: tail },
                "reject" => Decision::Reject { by, reason: tail },
                "answer" => Decision::Answer { by, text: tail },
                _ => {
                    let mut args = k.hitl.get(id).map(|r| r.args).unwrap_or_default();
                    for kv in rest[1..].iter().filter_map(|x| x.split_once('=')) {
                        args.insert(kv.0.into(), kv.1.into());
                    }
                    Decision::Edit { by, args }
                }
            };
            let r = k.decide(id, d)?;
            println!("#{id}: {}{}", r.status, if r.status == PENDING { " (needs another approver)" } else { "" });
        }
        "resume" => {
            let k = open(interactive)?;
            for (pid, st) in k.run_all()? {
                print!("[pid {pid}] ");
                show(&st);
            }
        }
        "memory" => {
            let k = open(false)?;
            match rest.first().map(|s| s.as_str()) {
                Some("recall") => {
                    for m in k.mem.recall(&rest[1..].join(" "), 5)? {
                        println!("{:.2}  ({}) {}", m.score, m.kind, m.text);
                    }
                }
                Some("list") => {
                    for m in k.mem.list(None) {
                        println!("#{:<4} {:<10} {}", m.id, m.kind, m.text);
                    }
                }
                Some("consolidate") => println!("created {} semantic memories", k.mem.consolidate(None)?.len()),
                Some("forget") => println!("forgot {} decayed episodes", k.mem.decay_and_forget()?),
                _ => println!("memory recall <q> | list | consolidate | forget"),
            }
        }
        "gnn" => {
            let k = open(interactive)?;
            match rest.first().map(|s| s.as_str()) {
                Some("train") => {
                    let (_, st) = k.run_goal("analyst", "Train the GNN model on the graph")?;
                    show(&st);
                }
                Some("related") => {
                    let q = rest[1..].join(" ");
                    let e = k.resolve_entities(&q).first().copied().ok_or_else(|| aios::Error::Invalid("unknown entity".into()))?;
                    for c in k.gnn.related(e, 8)? {
                        println!("{:.2}  {}", c.probability, c.name);
                    }
                }
                Some("surprise") => {
                    for e in k.gnn.edge_scores()?.iter().take(10) {
                        println!("surprise {:.2} energy {:.3}  {} - {}", e.surprise, e.energy, e.a_name, e.b_name);
                    }
                }
                _ => println!("gnn train | related <entity> | surprise"),
            }
        }
        "kg" => {
            let k = open(false)?;
            match rest.first().map(|s| s.as_str()) {
                Some("facts") => {
                    let q = rest[1..].join(" ");
                    for e in k.resolve_entities(&q) {
                        for f in k.kg.facts_about(e, true) {
                            println!("{f}");
                        }
                    }
                }
                Some("query") => println!("{}", k.env.db.query(&rest[1..].join(" "))?.to_table()),
                Some("timeline") => {
                    for e in k.resolve_entities(&rest[1..].join(" ")) {
                        let tl = k.kg.timeline(e);
                        println!("{}:", k.kg.entity_name(e));
                        for ev in &tl.events {
                            println!("  {}  {:<6} {}", aios::temporal::ts_to_iso(ev.at), if ev.begins { "begins" } else { "ends" }, ev.fact);
                        }
                        for f in &tl.undated {
                            println!("  undated: {f}");
                        }
                    }
                }
                Some("asof") if rest.len() >= 3 => {
                    let t = aios::temporal::parse_instant(&rest[2..].join(" "), k.env.clock.now() as i64)?;
                    for e in k.resolve_entities(&rest[1]) {
                        for f in k.kg.facts_as_of(e, t) {
                            println!("{f}");
                        }
                    }
                }
                Some("history") if rest.len() >= 3 => {
                    for e in k.resolve_entities(&rest[1]) {
                        for f in k.kg.history(e, &rest[2]) {
                            println!("{f}  [{}]", f.status);
                        }
                    }
                }
                Some("contradictions") => {
                    for (x, y) in k.kg.find_contradictions() {
                        println!("{}  <->  {}", k.kg.fact(x).unwrap(), k.kg.fact(y).unwrap());
                    }
                }
                _ => println!("kg facts <entity> | query \"<NQL>\" | contradictions"),
            }
        }
        "audit" => {
            let k = open(false)?;
            if rest.first().map(|s| s.as_str()) == Some("verify") {
                match k.audit.verify() {
                    Ok(n) => println!("audit chain OK ({n} entries)"),
                    Err(s) => println!("AUDIT CHAIN BROKEN at entry {s}"),
                }
            } else {
                for e in k.audit.entries().iter().rev().take(30).rev() {
                    println!("{:>5} pid {:<3} {:<12} {:<18} {}", e.seq, e.pid, e.agent, e.event, e.detail.chars().take(90).collect::<String>());
                }
            }
        }
        "fund" => {
            let k = open(interactive)?;
            let goal = rest.join(" ");
            if goal.trim().is_empty() {
                return Err(aios::Error::Invalid("fund \"<goal>\"".into()));
            }
            let (_, st) = k.run_goal("orchestrator", &goal)?;
            show(&st);
        }
        "fund-demo" => fund_demo()?,
        "cortex" => cortex_cmd(rest)?,
        "cortex-demo" => cortex_demo()?,
        "reason" => {
            let k = open(false)?;
            let mut q: Vec<String> = rest.to_vec();
            let mut agent = "researcher".to_string();
            if let Some(i) = q.iter().position(|x| x == "--as") {
                agent = q.get(i + 1).cloned().unwrap_or(agent);
                q.drain(i..(i + 2).min(q.len()));
            }
            if !k.agent_names().contains(&agent) {
                return Err(aios::Error::Invalid(format!("unknown agent '{agent}'")));
            }
            let clr = k.agent_clearance(&agent);
            println!("{}", k.answer(&q.join(" "), clr, &Default::default())?.render());
        }
        "policy" => {
            let k = open(false)?;
            match rest.first().map(|s| s.as_str()) {
                Some("list") | None => {
                    for r in k.policy.rules() {
                        println!("{}{}", r.text, if r.enabled { "" } else { "   (disabled)" });
                    }
                    for e in k.policy.skipped() {
                        println!("SKIPPED: {e}");
                    }
                }
                Some("explain") if rest.len() >= 3 => {
                    let args: Args = rest[3..].iter().filter_map(|kv| kv.split_once('=')).map(|(a, b)| (a.to_string(), b.to_string())).collect();
                    println!("{}", k.policy_explain(&rest[1], &rest[2], &args, None)?);
                }
                Some("set") if rest.len() >= 2 => println!("stored rule '{}'", k.policy.set_rule(&rest[1..].join(" "), &user())?.id),
                Some("remove") if rest.len() >= 2 => println!("{}", if k.policy.remove_rule(&rest[1])? { "removed" } else { "no such rule" }),
                Some(c @ ("enable" | "disable")) if rest.len() >= 2 => println!("{}", if k.policy.set_enabled(&rest[1], c == "enable")? { "ok" } else { "no such rule" }),
                _ => println!("policy list | explain <agent> <tool> [k=v..] | set \"<rule>\" | remove <id> | enable|disable <id>"),
            }
        }
        "trust" => {
            let k = open(false)?;
            let rows = k.trust.report(rest.first().and_then(|x| aios::trust::Kind::parse(x)));
            if rows.is_empty() {
                println!("no reputation recorded yet");
            }
            for r in rows {
                println!("{:<10} {:<32} score {:.2} (lower {:.2}) +{:.1}/-{:.1}", r.kind.as_str(), r.key, r.score.mean, r.score.lower, r.score.succ, r.score.fail);
            }
        }
        "reembed" => {
            let k = open(false)?;
            let rep = if rest.first().map(|s| s.as_str()) == Some("--cluster") {
                k.reembed_distributed(&cluster_client()?, 64, 2, std::time::Duration::from_secs(600))?
            } else {
                k.reembed(64)?
            };
            println!("embedded {} (remaining {}) in space {}", rep.embedded, rep.remaining, rep.space);
        }
        "cluster" => cluster_cmd(rest)?,
        "agents" => {
            let k = open(false)?;
            println!("tools: {}", k.tool_names().join(", "));
            for n in k.agent_names() {
                println!("agent {n}");
            }
        }
        other => return Err(aios::Error::Invalid(format!("unknown command '{other}' (try `aios help`)"))),
    }
    Ok(())
}

fn cluster_cmd(rest: &[String]) -> aios::Result<()> {
    use aios::dist::*;
    let stop_forever = || loop {
        std::thread::sleep(std::time::Duration::from_secs(3600));
    };
    match rest.first().map(|s| s.as_str()) {
        Some("serve") => {
            let bind = rest.get(1).cloned().unwrap_or_else(|| "0.0.0.0:7477".into());
            let k = open(false)?; // node reputation persists in the OS database
            let c = Coordinator::start(&bind, &cluster_key()?, 30_000, Box::new(TrustRep(k.trust.clone())))?;
            println!("coordinator listening on {} (Ctrl-C to stop)", c.addr);
            stop_forever()
        }
        Some("worker") => {
            let addr = rest.get(1).cloned().ok_or_else(|| aios::Error::Invalid("cluster worker <addr> [name]".into()))?;
            let name = rest.get(2).cloned().unwrap_or_else(|| format!("{}-{}", user(), std::process::id()));
            let w = Worker::new(&name, &addr, &cluster_key()?, Registry::standard(Some(embedder()?)));
            println!("worker {name} -> {addr}; tasks: {}", w.tasks.names().join(", "));
            w.run();
            Ok(())
        }
        Some("status") => {
            let s = cluster_client()?.stats()?;
            println!("pending {} | running {} | done {} | dead {}", s.pending, s.running, s.done, s.dead);
            Ok(())
        }
        Some("demo") => {
            let key = std::env::var("AIOS_CLUSTER_KEY").unwrap_or_else(|_| "demo-cluster-secret-demo-cluster-secret".into());
            let c = Coordinator::start("127.0.0.1:0", &key, 5_000, Box::new(sched::NoReputation))?;
            let addr = c.addr.to_string();
            let ws: Vec<_> = (0..4).map(|i| std::sync::Arc::new(Worker::new(&format!("w{i}"), &addr, &key, Registry::standard(None)))).collect();
            let hs: Vec<_> = ws.iter().map(|w| { let w = w.clone(); std::thread::spawn(move || w.run()) }).collect();
            let cl = ClusterClient::new(&addr, &key);
            let t0 = std::time::Instant::now();
            let ids = cl.submit(&(1..=200).map(|i| JobSpec::new("sum", &format!("{i}"))).collect::<Vec<_>>())?;
            let mut total = JobSpec::new("sum", "0");
            total.deps = ids;
            total.quorum = 3;
            let t = cl.submit(&[total])?;
            let r = cl.wait(&t, std::time::Duration::from_secs(60))?;
            println!("4 workers, 200 jobs + 1 dependent job run by a quorum of 3: {:?} in {:?} (expected Done(\"20100\"))", r[0], t0.elapsed());
            for w in &ws {
                w.stop.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            c.stop();
            for h in hs {
                let _ = h.join();
            }
            Ok(())
        }
        _ => {
            println!("cluster serve <bind> | worker <addr> [name] | status | demo");
            Ok(())
        }
    }
}

fn demo() -> aios::Result<()> {
    let dir = std::env::temp_dir().join(format!("aios_demo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // The scripted "human" approves medium-risk tool calls; reviews, proposals and high-risk calls wait in the queue.
    let reviewer = ScriptedReviewer(Box::new(|r| if r.kind == ApprovalKind::ToolCall && r.risk <= Risk::Medium { Decision::Approve { by: "demo-human".into(), note: String::new() } } else { Decision::Defer }));
    let k = Kernel::open(&dir, Arc::new(RuleLlm), Arc::new(reviewer))?;
    println!("== 1. curator learns from text (medium risk: human approves; contradictions are quarantined)");
    let text = "Acme Corp is a company. Acme Corp is located in Paris. Globex is a company. Globex is located in Berlin. Alice works for Acme Corp. Bob works for Acme Corp. Carol works for Globex. Dave works for Globex. Acme Corp supplies Globex. Acme Corp is located in Madrid.";
    let (_, st) = k.run_goal("curator", &format!("Learn: {text}"))?;
    show(&st);
    println!("\n== 2. analyst trains HilbNet on the graph; predictions become proposals, not facts");
    for (n, w) in [("Eve", "Acme Corp"), ("Frank", "Acme Corp"), ("Gina", "Globex"), ("Hal", "Globex")] {
        k.kg.assert_fact(n, "works for", w, 0.9, "demo")?;
        k.kg.assert_fact(n, "is a", "person", 0.9, "demo")?;
    }
    for n in ["Alice", "Bob", "Carol", "Dave"] {
        k.kg.assert_fact(n, "is a", "person", 0.9, "demo")?;
    }
    k.kg.assert_fact("Ivan", "works for", "Globex", 0.9, "demo")?; // kind left unknown on purpose
    let (_, st) = k.run_goal("analyst", "Train the GNN model on the graph")?;
    show(&st);
    println!("\n== 3. researcher answers from graph + memory");
    let (_, st) = k.run_goal("researcher", "What does Acme Corp supply?")?;
    show(&st);
    println!("\n== 4. admin asks to retract a fact: high risk, so it blocks for a human");
    let (pid, st) = k.run_goal("admin", "Retract: Acme Corp | supplies | Globex")?;
    show(&st);
    for r in k.hitl.pending().iter().filter(|r| r.kind == ApprovalKind::ToolCall) {
        println!("   pending #{}: {} {:?}", r.id, r.action, r.args);
        k.decide(r.id, Decision::Approve { by: "demo-human".into(), note: "confirmed outdated".into() })?;
    }
    show(&k.run(pid)?);
    println!("\n== 5. pending reviews left for a person: {}", k.hitl.pending().len());
    for r in k.hitl.pending().iter().take(4) {
        println!("   #{} [{}] {}", r.id, r.kind.as_str(), r.reason);
    }
    if let Some(r) = k.hitl.pending().into_iter().find(|r| r.args.get("entity").map(|e| e == "Ivan").unwrap_or(false)) {
        println!("   human approves GNN proposal #{}: Ivan is a {}", r.id, r.args["kind"]);
        k.decide(r.id, Decision::Approve { by: "demo-human".into(), note: String::new() })?;
    }
    if let Some(r) = k.hitl.pending().into_iter().find(|r| r.kind == ApprovalKind::FactReview) {
        println!("   human rejects fact review #{}: {}", r.id, r.reason);
        k.decide(r.id, Decision::Reject { by: "demo-human".into(), reason: "Acme is in Paris".into() })?;
    }
    println!("\n== 6. long-term memory");
    for m in k.mem.recall("who works for Acme", 3)? {
        println!("   ({}) {}", m.kind, m.text);
    }
    println!("   procedural lessons: {}", k.mem.list(Some(MemKind::Procedural)).len());
    println!("\n== 7. audit: {}", match k.audit.verify() { Ok(n) => format!("chain OK, {n} entries"), Err(s) => format!("BROKEN at {s}") });
    drop(k);
    let _ = std::fs::remove_dir_all(dir);
    Ok(())
}

/// Run `goal` through the orchestrator; if it blocks, show the request and let `approvers` decide, then continue.
fn desk(k: &Kernel, goal: &str, approvers: &[&str]) -> aios::Result<()> {
    println!("\n> {goal}");
    let (pid, mut st) = k.run_goal("orchestrator", goal)?;
    for _ in 0..4 {
        let RunState::Blocked(_) = st else { break };
        let pend: Vec<_> = k.hitl.pending().into_iter().filter(|r| r.kind == ApprovalKind::ToolCall).collect();
        if pend.is_empty() || approvers.is_empty() {
            println!("   BLOCKED waiting for a human ({} pending)", pend.len());
            return Ok(());
        }
        for r in pend {
            println!("   gate: {} [{} risk, needs {} approver(s)] {:?}", r.action, r.risk.name(), r.needed, r.args);
            for who in approvers.iter().take(r.needed.max(1)) {
                println!("   -> approved by {who}");
                k.decide(r.id, Decision::Approve { by: who.to_string(), note: "within mandate".into() })?;
            }
        }
        st = k.run(pid)?;
    }
    show(&st);
    Ok(())
}

fn fund_demo() -> aios::Result<()> {
    let dir = std::env::temp_dir().join(format!("aios_fund_demo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // Low and medium risk run (medium = graduated autonomy); high and critical go to the humans below.
    let reviewer = ScriptedReviewer(Box::new(|r| if r.kind == ApprovalKind::ToolCall && r.risk <= Risk::Medium { Decision::Approve { by: "auto".into(), note: String::new() } } else { Decision::Defer }));
    let mut k = Kernel::open(&dir, Arc::new(RuleLlm), Arc::new(reviewer))?;
    install_fund(&mut k)?;
    println!("== paper-trading desk (no broker: every fill is simulated on the supplied closes)");
    desk(&k, "open the book with 1,000,000", &["pm-lead"])?;
    println!("\n-- research (read-only; the quant agent cannot trade)");
    desk(&k, "backtest all methods on the edhec hedge fund indices", &[])?;
    desk(&k, "factor attribution of Global Macro", &[])?;
    desk(&k, "run the 13f signal information coefficient test", &[])?;
    desk(&k, "top stock ideas from filings", &[])?;
    println!("\n-- trading: a full rebalance is ~100% turnover => critical risk => two distinct approvers");
    desk(&k, "rebalance to risk parity on equities, max 20% per name", &["pm-lead", "cio"])?;
    desk(&k, "show the book", &[])?;
    desk(&k, "book risk", &[])?;
    println!("\n-- hard limit: 40% in one name breaches the 20% cap; approvers sign, the book still refuses");
    desk(&k, "rebalance AAPL=0.40", &["pm-lead", "cio"])?;
    desk(&k, "show the book", &[])?;
    println!("\n-- knowledge graph + GNN: load 13F holdings, then ask what the graph says");
    let (_, st) = k.run_goal("curator", "import the 13F holdings into the graph")?;
    show(&st);
    println!("\naudit: {}", match k.audit.verify() { Ok(n) => format!("chain OK, {n} entries"), Err(s) => format!("BROKEN at {s}") });
    drop(k);
    let _ = std::fs::remove_dir_all(dir);
    Ok(())
}

// ---- NexCortex -----------------------------------------------------------------------------------------

/// Split `--flag value` pairs out of `args`; everything else is positional.
fn flags(args: &[String], names: &[&str]) -> aios::Result<(Vec<String>, std::collections::BTreeMap<String, String>)> {
    let (mut pos, mut fl) = (Vec::new(), std::collections::BTreeMap::new());
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if names.contains(&a.as_str()) {
            let v = it.next().ok_or_else(|| aios::Error::Invalid(format!("{a} needs a value")))?;
            fl.insert(a.trim_start_matches('-').to_string(), v.clone());
        } else {
            pos.push(a.clone());
        }
    }
    Ok((pos, fl))
}

fn cortex_cmd(rest: &[String]) -> aios::Result<()> {
    use aios::cortex;
    let k = open(false)?;
    let sub = rest.first().map(|s| s.as_str()).unwrap_or("");
    match sub {
        "triage" => {
            let (pos, fl) = flags(&rest[1..], &["--question", "--hops", "--top", "--as"])?;
            let events = cortex::parse_events(&pos.join(";"))?;
            let agent = fl.get("as").cloned().unwrap_or_else(|| "triager".into());
            if !k.agent_names().contains(&agent) {
                return Err(aios::Error::Invalid(format!("unknown agent '{agent}'")));
            }
            let num = |key: &str| -> aios::Result<Option<usize>> {
                fl.get(key).map(|v| v.parse::<usize>().map_err(|_| aios::Error::Invalid(format!("--{key} must be a number")))).transpose()
            };
            let question = fl.get("question").cloned().unwrap_or_else(|| format!("Which entities are most implicated by {}?", events.iter().map(|e| e.entity.as_str()).collect::<Vec<_>>().join(", ")));
            let t = cortex::triage(&k, k.agent_clearance(&agent), &agent, &cortex::TriageRequest { question, events, hops: num("hops")?, top_k: num("top")? })?;
            println!("{}\nFrom the terminal: aios cortex decide {} approve|override|reject|defer [entity] [--note ..]", t.render(), t.brief_id);
        }
        "decide" => {
            let (pos, fl) = flags(&rest[1..], &["--note", "--as"])?;
            let brief: u64 = pos.first().map(|b| b.trim_start_matches('#')).and_then(|b| b.parse().ok()).ok_or_else(|| aios::Error::Invalid("cortex decide <brief> approve|override|reject|defer [entity] [--note ..]".into()))?;
            let kind = pos.get(1).map(|s| s.to_lowercase()).ok_or_else(|| aios::Error::Invalid("cortex decide <brief> approve|override|reject|defer [entity]".into()))?;
            let agent = fl.get("as").cloned().unwrap_or_else(|| "triager".into());
            let entity = if pos.len() > 2 { Some(pos[2..].join(" ")) } else { None };
            let id = cortex::decide(&k, k.agent_clearance(&agent), 0, &user(), "cli", brief, &kind, entity.as_deref(), fl.get("note").map(|s| s.as_str()).unwrap_or(""))?;
            println!("decision #{id} recorded ({kind}) by {}", user());
        }
        "history" => {
            let n: usize = rest.get(1).and_then(|x| x.parse().ok()).unwrap_or(20);
            let h = cortex::history(&k, k.agent_clearance("triager"), n);
            if h.is_empty() {
                println!("no decisions recorded yet");
            }
            for d in h {
                println!("{}", d.line());
            }
        }
        "train" => {
            let seed = rest[1..].join(" ");
            if seed.trim().is_empty() {
                return Err(aios::Error::Invalid("cortex train <entity in the graph to learn on>".into()));
            }
            println!("{}", cortex::train(&k, k.agent_clearance("triager"), seed.trim())?);
        }
        _ => println!("cortex triage | decide | history | train   (see `aios help`)"),
    }
    Ok(())
}

fn cortex_demo() -> aios::Result<()> {
    use aios::cortex;
    let dir = std::env::temp_dir().join(format!("aios_cortex_demo_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    // the "human" is scripted: whatever an agent proposes for cortex_decide, they turn into their own override
    let human = ScriptedReviewer(Box::new(|r| {
        let mut a = r.args.clone();
        a.insert("kind".into(), "override".into());
        a.insert("entity".into(), "vault-01".into());
        a.insert("note".into(), "vault holds the keys this actor wants".into());
        Decision::Edit { by: "demo-human".into(), args: a }
    }));
    let k = Kernel::open(&dir, Arc::new(RuleLlm), Arc::new(human))?;
    // three zones (web, app, data) joined through a jump host: a small synthetic estate, not real data
    let zones: [(&str, &[&str]); 3] = [("web", &["web-01", "web-02", "web-03", "lb-01"]), ("app", &["app-01", "app-02", "app-03", "queue-01"]), ("data", &["db-01", "db-02", "vault-01", "backup-01"])];
    for (_zone, members) in zones {
        for (i, a) in members.iter().enumerate() {
            for b in &members[i + 1..] {
                k.kg.assert_fact(a, "connects to", b, 0.9, "demo")?;
            }
        }
    }
    for (a, b) in [("lb-01", "jump-01"), ("queue-01", "jump-01"), ("db-01", "jump-01"), ("app-01", "web-01"), ("app-02", "db-01")] {
        k.kg.assert_fact(a, "connects to", b, 0.8, "demo")?;
    }
    println!("== 1. triager ranks what the evidence implicates (read-only; RuleLlm is not a language model, so the explanation is the template)");
    let (_, st) = k.run_goal("triager", "triage: web-01:0.9:WAF alert; app-02:0.7:unusual outbound")?;
    show(&st);
    let brief = k.env.db.read(|v| v.nodes_with_label("CortexBrief")).into_iter().max().ok_or_else(|| aios::Error::Invalid("no brief stored".into()))?;
    println!("\n== 2. the agent PROPOSES approving the top candidate; that is high risk, so a human must act on it");
    let pid = k.spawn("triager", "decide")?;
    let top = cortex::load_brief(&k, brief, k.agent_clearance("triager"))?.candidates[0].clone();
    let a: Args = [("brief".to_string(), brief.to_string()), ("kind".to_string(), "approve".to_string()), ("entity".to_string(), top.clone())].into_iter().collect();
    println!("   proposed: approve {top}");
    println!("\n== 3. the human edits it into their own choice (override -> vault-01); the approver is the operator of record");
    println!("   {:?}", k.syscall(pid, "cortex_decide", &a)?);
    for d in cortex::history(&k, k.agent_clearance("triager"), 5) {
        println!("   {}", d.line());
    }
    println!("\n== 4. the same evidence again: the stored decision is replayed (precedent features and readout training use it; set AIOS_CORTEX_PRIOR_WEIGHT to also re-inject repeat answers as evidence)");
    let t = cortex::triage(&k, k.agent_clearance("triager"), "triager", &cortex::TriageRequest { question: "same evidence, later".into(), events: cortex::parse_events("web-01:0.9; app-02:0.7")?, hops: None, top_k: Some(3) })?;
    println!("   {} earlier decision(s) replayed from the store into this analysis", t.replayed);
    println!("{}", t.brief.facts());
    println!("audit chain: {:?}", k.audit.verify());
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
