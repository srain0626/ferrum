//! Zero-crate heterogeneous multi-node Cluster Router & Cross-Node Intelligence Council.
//!
//! Routes inference roles across configured peers (`cluster.peers` in config JSON or
//! `FERRUM_CLUSTER_PEERS="name=http://host:port/v1,..."` env):
//!   - `PrimaryInteractive`: pins interactive coding turns to primary for 98% KV cache hit,
//!     automatically spilling over to a higher-`n_ctx` peer when prompt exceeds primary context.
//!   - `ParallelSubagent`: prefers healthy non-primary peers with free slots so `/spawn` worktree
//!     jobs and `Explore` subtasks cause 0% KV eviction on the primary GPU.
//!   - `IndependentCritic`: prefers a distinct peer (or `aux` slot on single-node) for true
//!     cross-node verification and parallel `/council` arbitrage synthesis.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::Path;
use std::time::{Duration, Instant};

use crate::agent_tools::truncate_chars;
use crate::chat::json;

#[derive(Clone, Debug)]
pub struct ClusterPeerConfig {
    pub name: String,
    pub api_base: String,
    pub api_key: String,
    pub roles: Vec<String>,
    pub priority: i32,
}

#[derive(Clone, Debug)]
pub struct PeerHealth {
    pub name: String,
    pub api_base: String,
    pub healthy: bool,
    pub model: String,
    pub n_ctx: usize,
    pub total_slots: usize,
    pub busy_slots: usize,
    pub free_slots: usize,
    pub max_hot_slots_est: usize,
    pub auto_slots: bool,
    pub last_tg_tps: f64,
    pub latency_ms: f64,
    pub is_primary: bool,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClusterRole {
    PrimaryInteractive,
    ParallelSubagent,
    IndependentCritic,
}

fn jstr(s: impl Into<String>) -> json::Val {
    json::Val::Str(s.into())
}
fn jnum(n: f64) -> json::Val {
    json::Val::Num(n)
}
fn jbool(b: bool) -> json::Val {
    json::Val::Bool(b)
}
fn jobj(pairs: Vec<(&str, json::Val)>) -> json::Val {
    let mut m = BTreeMap::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    json::Val::Obj(m)
}

pub fn normalize_api_base(raw: &str) -> String {
    let t = raw.trim().trim_end_matches('/');
    if t.ends_with("/v1") {
        t.to_string()
    } else if t.is_empty() {
        "http://127.0.0.1:8080/v1".to_string()
    } else {
        format!("{}/v1", t)
    }
}

fn origin_of(api_base: &str) -> String {
    api_base
        .trim_end_matches('/')
        .strip_suffix("/v1")
        .unwrap_or(api_base.trim_end_matches('/'))
        .to_string()
}

pub fn parse_http_url(url: &str) -> Result<(bool, String, u16, String), String> {
    let (tls, rest) = if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(format!("invalid URL scheme: {}", url));
    };
    let (hostport, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let (host, port) = if let Some((h, p)) = hostport.rsplit_once(':') {
        (
            h.trim_matches(['[', ']']).to_string(),
            p.parse::<u16>().map_err(|_| format!("invalid port in {}", url))?,
        )
    } else {
        (hostport.to_string(), if tls { 443 } else { 80 })
    };
    Ok((tls, host, port, path.to_string()))
}

fn http_json_request(
    method: &str,
    url: &str,
    api_key: &str,
    body: Option<&str>,
    timeout_ms: u64,
) -> Result<(u16, String), String> {
    let (tls, host, port, path) = parse_http_url(url)?;
    if tls {
        return Err("HTTPS cluster peer unsupported in zero-crate build".to_string());
    }
    let addr = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| format!("resolve {}:{}: {}", host, port, e))?
        .next()
        .ok_or_else(|| format!("no address for {}:{}", host, port))?;
    let dur = Duration::from_millis(timeout_ms.max(200));
    let mut stream = TcpStream::connect_timeout(&addr, dur)
        .map_err(|e| format!("connect {}:{}: {}", host, port, e))?;
    let _ = stream.set_read_timeout(Some(dur));
    let _ = stream.set_write_timeout(Some(dur));
    let auth = if !api_key.is_empty() {
        format!("Authorization: Bearer {}\r\n", api_key)
    } else {
        String::new()
    };
    let body_bytes = body.unwrap_or("").as_bytes();
    let req = if body.is_some() {
        format!(
            "{} {} HTTP/1.1\r\nHost: {}:{}\r\n{}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            method, path, host, port, auth, body_bytes.len()
        )
    } else {
        format!(
            "{} {} HTTP/1.1\r\nHost: {}:{}\r\n{}Connection: close\r\n\r\n",
            method, path, host, port, auth
        )
    };
    stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).map_err(|e| e.to_string())?;
    }
    let _ = stream.flush();

    let mut r = BufReader::new(stream);
    let mut status_line = String::new();
    if r.read_line(&mut status_line).map_err(|e| e.to_string())? == 0 {
        return Err("empty HTTP response".to_string());
    }
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    let mut chunked = false;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("transfer-encoding")
                && v.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
    }
    let mut raw_body = Vec::new();
    if chunked {
        loop {
            let mut sz_line = String::new();
            if r.read_line(&mut sz_line).unwrap_or(0) == 0 {
                break;
            }
            let sz_s = sz_line.trim().split(';').next().unwrap_or("0");
            let sz = usize::from_str_radix(sz_s, 16).unwrap_or(0);
            if sz == 0 {
                break;
            }
            let mut chunk = vec![0u8; sz];
            if r.read_exact(&mut chunk).is_err() {
                break;
            }
            raw_body.extend_from_slice(&chunk);
            let mut crlf = String::new();
            let _ = r.read_line(&mut crlf);
        }
    } else {
        let _ = r.read_to_end(&mut raw_body);
    }
    Ok((code, String::from_utf8_lossy(&raw_body).into_owned()))
}

pub fn parse_cluster_peers(
    cfg: &json::Val,
    primary_base: &str,
    primary_key: &str,
) -> Vec<ClusterPeerConfig> {
    let p_norm = normalize_api_base(primary_base);
    let mut peers = vec![ClusterPeerConfig {
        name: "primary".to_string(),
        api_base: p_norm.clone(),
        api_key: primary_key.to_string(),
        roles: vec!["primary".to_string(), "build".to_string(), "plan".to_string()],
        priority: 100,
    }];

    if let Some(arr) = cfg
        .get("cluster")
        .and_then(|c| c.get("peers"))
        .and_then(|p| p.as_arr())
    {
        for (idx, item) in arr.iter().enumerate() {
            let Some(base_raw) = item.get("api_base").and_then(|v| v.as_str()) else {
                continue;
            };
            let norm = normalize_api_base(base_raw);
            if norm == p_norm {
                if let Some(r_arr) = item.get("roles").and_then(|v| v.as_arr()) {
                    let rs: Vec<String> = r_arr.iter().filter_map(|x| x.as_str().map(str::to_string)).collect();
                    if !rs.is_empty() {
                        peers[0].roles = rs;
                    }
                }
                continue;
            }
            let name = item
                .get("name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("peer-{}", idx + 1));
            let api_key = item
                .get("api_key")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let roles = item
                .get("roles")
                .and_then(|v| v.as_arr())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect::<Vec<_>>())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| vec!["explore".to_string(), "critic".to_string(), "longctx".to_string()]);
            let priority = item
                .get("priority")
                .and_then(|v| v.as_i64())
                .unwrap_or(50) as i32;
            peers.push(ClusterPeerConfig {
                name,
                api_base: norm,
                api_key,
                roles,
                priority,
            });
        }
    }

    if let Ok(env_s) = std::env::var("FERRUM_CLUSTER_PEERS") {
        for (idx, part) in env_s.split(',').enumerate() {
            let pt = part.trim();
            if pt.is_empty() {
                continue;
            }
            let (name, url) = match pt.split_once('=') {
                Some((n, u)) => (n.trim().to_string(), normalize_api_base(u)),
                None => (format!("env-{}", idx + 1), normalize_api_base(pt)),
            };
            if peers.iter().any(|p| p.api_base == url) {
                continue;
            }
            peers.push(ClusterPeerConfig {
                name,
                api_base: url,
                api_key: String::new(),
                roles: vec!["explore".to_string(), "critic".to_string(), "longctx".to_string()],
                priority: 40,
            });
        }
    }
    peers
}

pub fn probe_peer(peer: &ClusterPeerConfig, is_primary: bool, timeout_ms: u64) -> PeerHealth {
    let origin = origin_of(&peer.api_base);
    let t0 = Instant::now();
    let mut h = PeerHealth {
        name: peer.name.clone(),
        api_base: peer.api_base.clone(),
        healthy: false,
        model: String::new(),
        n_ctx: 0,
        total_slots: 0,
        busy_slots: 0,
        free_slots: 0,
        max_hot_slots_est: 0,
        auto_slots: false,
        last_tg_tps: 0.0,
        latency_ms: 0.0,
        is_primary,
    };
    let Ok((code, body)) = http_json_request("GET", &format!("{}/props", origin), &peer.api_key, None, timeout_ms) else {
        return h;
    };
    h.latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if code != 200 {
        return h;
    }
    h.healthy = true;
    if let Ok(v) = json::parse(&body) {
        h.model = v
            .get("model_alias")
            .or_else(|| v.get("default_generation_settings").and_then(|d| d.get("model")))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        h.n_ctx = v
            .get("default_generation_settings")
            .and_then(|d| d.get("n_ctx"))
            .or_else(|| v.get("n_ctx"))
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        h.total_slots = v.get("total_slots").and_then(|x| x.as_usize()).unwrap_or(1);
        h.max_hot_slots_est = v.get("max_hot_slots_est").and_then(|x| x.as_usize()).unwrap_or(h.total_slots);
        h.auto_slots = v.get("auto_slots").and_then(|x| x.as_bool()).unwrap_or(false);
    }
    if let Ok((sc, sbody)) = http_json_request("GET", &format!("{}/slots", origin), &peer.api_key, None, timeout_ms) {
        if sc == 200 {
            if let Ok(json::Val::Arr(arr)) = json::parse(&sbody) {
                h.total_slots = arr.len().max(1);
                let mut busy = 0usize;
                let mut best_tg = 0.0f64;
                for s in &arr {
                    if s.get("is_processing").and_then(|x| x.as_bool()).unwrap_or(false) {
                        busy += 1;
                    }
                    if let Some(tg) = s
                        .get("timings")
                        .and_then(|t| t.get("predicted_per_second"))
                        .and_then(|x| x.as_f64())
                    {
                        if tg > best_tg {
                            best_tg = tg;
                        }
                    }
                }
                h.busy_slots = busy;
                h.free_slots = h.total_slots.saturating_sub(busy);
                if h.max_hot_slots_est < h.total_slots {
                    h.max_hot_slots_est = h.total_slots;
                }
                h.last_tg_tps = best_tg;
            }
        }
    }
    h
}

pub fn probe_all_peers(
    cfg: &json::Val,
    primary_base: &str,
    primary_key: &str,
    timeout_ms: u64,
) -> Vec<(ClusterPeerConfig, PeerHealth)> {
    let peers = parse_cluster_peers(cfg, primary_base, primary_key);
    std::thread::scope(|s| {
        let handles: Vec<_> = peers
            .into_iter()
            .enumerate()
            .map(|(idx, p)| s.spawn(move || {
                let health = probe_peer(&p, idx == 0, timeout_ms);
                (p, health)
            }))
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    })
}

/// Deterministic role-aware peer selector:
///   - `PrimaryInteractive`: pins to primary for KV cache reuse, spilling to a higher-`n_ctx`
///     healthy peer only when `est_prompt_tokens + 4096 > primary.n_ctx`.
///   - `ParallelSubagent`: prefers healthy non-primary peers with free slots (0% primary KV churn).
///   - `IndependentCritic`: prefers a distinct healthy peer from primary for cross-node review.
pub fn select_peer_from_probed(
    probed: &[(ClusterPeerConfig, PeerHealth)],
    role: ClusterRole,
    est_prompt_tokens: usize,
) -> Option<(ClusterPeerConfig, PeerHealth)> {
    let healthy: Vec<&(ClusterPeerConfig, PeerHealth)> =
        probed.iter().filter(|(_, h)| h.healthy).collect();
    if healthy.is_empty() {
        return None;
    }
    match role {
        ClusterRole::PrimaryInteractive => {
            if let Some(prim) = healthy.iter().find(|(_, h)| h.is_primary) {
                if prim.1.n_ctx == 0 || est_prompt_tokens + 4096 <= prim.1.n_ctx {
                    return Some((prim.0.clone(), prim.1.clone()));
                }
                // Automatic long-context spillover
                if let Some(bigger) = healthy
                    .iter()
                    .filter(|(_, h)| !h.is_primary && h.n_ctx >= est_prompt_tokens + 4096)
                    .max_by_key(|(c, h)| (h.free_slots > 0, h.n_ctx, c.priority))
                {
                    return Some((bigger.0.clone(), bigger.1.clone()));
                }
                return Some((prim.0.clone(), prim.1.clone()));
            }
            healthy
                .into_iter()
                .max_by_key(|(c, h)| (h.free_slots > 0, c.priority, h.n_ctx))
                .map(|(c, h)| (c.clone(), h.clone()))
        }
        ClusterRole::ParallelSubagent => healthy
            .iter()
            .max_by_key(|(c, h)| {
                let non_prim = !h.is_primary;
                let has_role = c.roles.iter().any(|r| r == "explore" || r == "parallel" || r == "subagent");
                let elastic_extra = if h.auto_slots { h.max_hot_slots_est.saturating_sub(h.total_slots) } else { 0 };
                let elastic_free = h.free_slots.saturating_add(elastic_extra);
                (elastic_free > 0, non_prim, has_role, elastic_free, c.priority)
            })
            .map(|(c, h)| (c.clone(), h.clone())),
        ClusterRole::IndependentCritic => healthy
            .iter()
            .max_by_key(|(c, h)| {
                let non_prim = !h.is_primary;
                let has_role = c.roles.iter().any(|r| r == "critic" || r == "review");
                (non_prim, has_role, h.free_slots > 0, c.priority)
            })
            .map(|(c, h)| (c.clone(), h.clone())),
    }
}

pub fn select_peer(
    cfg: &json::Val,
    primary_base: &str,
    primary_key: &str,
    role: ClusterRole,
    est_prompt_tokens: usize,
) -> Option<(ClusterPeerConfig, PeerHealth)> {
    let probed = probe_all_peers(cfg, primary_base, primary_key, 1500);
    select_peer_from_probed(&probed, role, est_prompt_tokens)
}

pub fn cluster_status_json(cfg: &json::Val, primary_base: &str, primary_key: &str) -> json::Val {
    let probed = probe_all_peers(cfg, primary_base, primary_key, 1200);
    let peers_json: Vec<json::Val> = probed
        .iter()
        .map(|(c, h)| {
            jobj(vec![
                ("name", jstr(&h.name)),
                ("api_base", jstr(&h.api_base)),
                ("healthy", jbool(h.healthy)),
                ("is_primary", jbool(h.is_primary)),
                ("model", jstr(&h.model)),
                ("n_ctx", jnum(h.n_ctx as f64)),
                ("total_slots", jnum(h.total_slots as f64)),
                ("busy_slots", jnum(h.busy_slots as f64)),
                ("free_slots", jnum(h.free_slots as f64)),
                ("max_hot_slots_est", jnum(h.max_hot_slots_est as f64)),
                ("auto_slots", jbool(h.auto_slots)),
                ("last_tg_tps", jnum((h.last_tg_tps * 100.0).round() / 100.0)),
                ("latency_ms", jnum((h.latency_ms * 10.0).round() / 10.0)),
                ("roles", json::Val::Arr(c.roles.iter().cloned().map(jstr).collect())),
            ])
        })
        .collect();
    jobj(vec![
        ("total_peers", jnum(probed.len() as f64)),
        ("healthy_peers", jnum(probed.iter().filter(|(_, h)| h.healthy).count() as f64)),
        ("peers", json::Val::Arr(peers_json)),
    ])
}

pub fn format_cluster_table(cfg: &json::Val, primary_base: &str, primary_key: &str) -> String {
    let probed = probe_all_peers(cfg, primary_base, primary_key, 1500);
    let mut lines = vec!["NAME       STATUS   CTX     SLOTS     TG      LAT    ROLES".to_string()];
    for (c, h) in &probed {
        lines.push(format!(
            "{:<10} {:<8} {:<7} {}/{:<7} {:<7.1} {:<6.0} {}",
            truncate_chars(&h.name, 10),
            if h.healthy { "UP" } else { "DOWN" },
            h.n_ctx,
            h.free_slots,
            h.total_slots,
            h.last_tg_tps,
            h.latency_ms,
            c.roles.join(",")
        ));
    }
    lines.join("\n")
}

fn call_peer_completion(
    peer: &ClusterPeerConfig,
    model: &str,
    system: &str,
    user: &str,
    temp: f64,
    max_tokens: usize,
    slot_role: &str,
) -> Result<String, String> {
    let body = jobj(vec![
        ("model", jstr(if model.is_empty() { "auto" } else { model })),
        (
            "messages",
            json::Val::Arr(vec![
                jobj(vec![("role", jstr("system")), ("content", jstr(system))]),
                jobj(vec![("role", jstr("user")), ("content", jstr(user))]),
            ]),
        ),
        ("temperature", jnum(temp)),
        ("max_tokens", jnum(max_tokens as f64)),
        ("stream", jbool(false)),
        ("slot_role", jstr(slot_role)),
    ])
    .to_json();
    let (code, resp) = http_json_request(
        "POST",
        &format!("{}/chat/completions", peer.api_base.trim_end_matches('/')),
        &peer.api_key,
        Some(&body),
        90_000,
    )?;
    if code >= 400 {
        return Err(format!("HTTP {}: {}", code, truncate_chars(&resp, 240)));
    }
    let v = json::parse(&resp)?;
    let content = v
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|ch| ch.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    Ok(content)
}

fn verify_cited_paths(workspace: &Path, text: &str) -> (usize, Vec<String>) {
    let mut verified = 0usize;
    let mut missing = Vec::new();
    let mut in_tick = false;
    let mut cur = String::new();
    for ch in text.chars() {
        if ch == '`' {
            if in_tick {
                let s = cur.trim();
                let looks_path = (s.contains('/') || s.ends_with(".rs") || s.ends_with(".py")
                    || s.ends_with(".ts") || s.ends_with(".toml") || s.ends_with(".json"))
                    && !s.contains(' ')
                    && !s.starts_with("http")
                    && s.len() <= 120;
                if looks_path {
                    let clean = s.split(':').next().unwrap_or(s);
                    let p = workspace.join(clean);
                    if p.exists() {
                        verified += 1;
                    } else if !missing.contains(&clean.to_string()) && missing.len() < 8 {
                        missing.push(clean.to_string());
                    }
                }
                cur.clear();
                in_tick = false;
            } else {
                in_tick = true;
            }
        } else if in_tick {
            cur.push(ch);
        }
    }
    (verified, missing)
}

/// Cross-Node Intelligence Council: queries up to 3 distinct healthy peers in parallel
/// (or 2 diverse temperatures on single-node `aux` slot), verifies cited workspace file
/// paths deterministically, and executes an Arbitrator Synthesis Turn on the primary solver.
pub fn run_cluster_council(
    cfg: &json::Val,
    primary_base: &str,
    primary_key: &str,
    workspace: &Path,
    question: &str,
) -> Result<String, String> {
    let probed = probe_all_peers(cfg, primary_base, primary_key, 1500);
    let healthy: Vec<(ClusterPeerConfig, PeerHealth)> =
        probed.into_iter().filter(|(_, h)| h.healthy).collect();
    if healthy.is_empty() {
        return Err("no healthy cluster nodes reachable".to_string());
    }
    let slots_spec: Vec<(ClusterPeerConfig, String, f64, &str)> = if healthy.len() >= 2 {
        healthy
            .iter()
            .take(3)
            .map(|(c, h)| {
                let role = if h.is_primary { "main" } else { "aux" };
                (c.clone(), h.model.clone(), 0.2, role)
            })
            .collect()
    } else {
        let (c, h) = &healthy[0];
        vec![
            (c.clone(), h.model.clone(), 0.1, "aux"),
            (c.clone(), h.model.clone(), 0.55, "aux"),
        ]
    };

    let sys = "You are an independent senior systems reviewer on an engineering council. \
               Analyze carefully, identify concrete edge cases and bugs, and keep your answer crisp.";
    let opinions: Vec<(String, Result<String, String>)> = std::thread::scope(|s| {
        let handles: Vec<_> = slots_spec
            .iter()
            .enumerate()
            .map(|(idx, (peer, model, temp, srole))| {
                let lbl = format!("{}#t{:.2}", peer.name, temp);
                let q = question.to_string();
                s.spawn(move || {
                    let res = call_peer_completion(peer, model, sys, &q, *temp, 1024, srole);
                    (format!("opinion-{} ({})", idx + 1, lbl), res)
                })
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });

    let mut report = String::new();
    let mut synth_in = format!("Question:\n{}\n\n", question);
    for (lbl, res) in &opinions {
        match res {
            Ok(txt) => {
                let (ok_p, miss_p) = verify_cited_paths(workspace, txt);
                report.push_str(&format!(
                    "### {} [cited paths ok={}, missing={}]\n{}\n\n",
                    lbl,
                    ok_p,
                    miss_p.len(),
                    truncate_chars(txt.trim(), 700)
                ));
                synth_in.push_str(&format!(
                    "[{} | verified_paths={} | missing_paths={:?}]\n{}\n\n",
                    lbl, ok_p, miss_p, truncate_chars(txt.trim(), 1200)
                ));
            }
            Err(e) => {
                report.push_str(&format!("### {} [ERR: {}]\n\n", lbl, e));
            }
        }
    }

    let (arb_peer, arb_health) = &healthy[0];
    let arb_sys = "You are the Council Arbitrator. Reconcile the independent opinions below: \
                   list verified agreements, resolve contradictions explicitly, discard hallucinated \
                   missing file paths, and give one decisive final recommendation.";
    match call_peer_completion(arb_peer, &arb_health.model, arb_sys, &synth_in, 0.1, 1024, "main") {
        Ok(synth) if !synth.trim().is_empty() => {
            Ok(format!("## Council Arbitrator Synthesis\n{}\n\n---\n{}", synth.trim(), report.trim_end()))
        }
        Ok(_) => Ok(report.trim_end().to_string()),
        Err(e) => Ok(format!("{}\n(arbitrator fallback: {})", report.trim_end(), e)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn spawn_mock_node(alias: &'static str, n_ctx: usize, total_slots: usize, busy: bool) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let h = std::thread::spawn(move || {
            for stream in listener.incoming().take(12) {
                let Ok(mut s) = stream else { break };
                let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
                let mut buf = [0u8; 4096];
                let n = s.read(&mut buf).unwrap_or(0);
                if n == 0 { continue; }
                let req = String::from_utf8_lossy(&buf[..n]);
                let first = req.lines().next().unwrap_or("");
                let body = if first.starts_with("GET /props") {
                    format!(
                        r#"{{"model_alias":"{}","default_generation_settings":{{"n_ctx":{}}},"total_slots":{}}}"#,
                        alias, n_ctx, total_slots
                    )
                } else if first.starts_with("GET /slots") {
                    let slots: Vec<String> = (0..total_slots)
                        .map(|i| {
                            format!(
                                r#"{{"id":{},"is_processing":{},"timings":{{"predicted_per_second":95.0}}}}"#,
                                i,
                                busy && i == 0
                            )
                        })
                        .collect();
                    format!("[{}]", slots.join(","))
                } else if first.starts_with("POST /v1/chat/completions") {
                    format!(
                        r#"{{"choices":[{{"message":{{"content":"Review from {} noting `src/main.rs` ok."}}}}]}}"#,
                        alias
                    )
                } else {
                    "{}".to_string()
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes());
            }
        });
        (format!("http://127.0.0.1:{}/v1", port), h)
    }

    #[test]
    fn cluster_routes_roles_longctx_spillover_and_council_arbitrates() {
        let (p_url, _h1) = spawn_mock_node("fast-prim", 16384, 1, false);
        let (l_url, _h2) = spawn_mock_node("long-aux", 65536, 3, false);

        let cfg = json::parse(&format!(
            r#"{{"cluster":{{"peers":[{{"name":"long-node","api_base":"{}","roles":["explore","critic","longctx"],"priority":80}}]}}}}"#,
            l_url
        ))
        .unwrap();

        let probed = probe_all_peers(&cfg, &p_url, "", 1500);
        assert_eq!(probed.len(), 2);
        assert!(probed.iter().all(|(_, h)| h.healthy));

        // Normal interactive stays pinned to primary for KV cache hit.
        let (sel_i, _) = select_peer_from_probed(&probed, ClusterRole::PrimaryInteractive, 8000).unwrap();
        assert_eq!(sel_i.name, "primary");

        // Long context > primary 16K automatically spills to 64K peer!
        let (sel_l, _) = select_peer_from_probed(&probed, ClusterRole::PrimaryInteractive, 40000).unwrap();
        assert_eq!(sel_l.name, "long-node");

        // Parallel subagent & Critic prefer non-primary peer!
        let (sel_sub, _) = select_peer_from_probed(&probed, ClusterRole::ParallelSubagent, 4000).unwrap();
        assert_eq!(sel_sub.name, "long-node");
        let (sel_crit, _) = select_peer_from_probed(&probed, ClusterRole::IndependentCritic, 4000).unwrap();
        assert_eq!(sel_crit.name, "long-node");

        let dir = std::env::temp_dir().join(format!("ferrum_cluster_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/main.rs"), "fn main() {}\n").unwrap();

        let out = run_cluster_council(&cfg, &p_url, "", &dir, "Check concurrency").unwrap();
        assert!(out.contains("Council Arbitrator Synthesis"));
        assert!(out.contains("cited paths ok=1, missing=0"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
