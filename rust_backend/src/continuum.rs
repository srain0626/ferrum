//! Native Continuum 4-tier bounded-context long-horizon memory engine,
//! non-recursive Depth-1 packet compiler, content-addressable Evidence Vault,
//! SHA-256 Staleness Guard, ultra-lean 5-tool MCP server (`< 2,200 B`),
//! and clean-room episode runner (`ferrum continuum` / `ferrum ctm`).
//!
//! Zero external crates — pure Rust `std`, 100% `.continuum/` on-disk compatible
//! with standalone `continuum` and `opencode-continuum`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;

use crate::agent_tools::{
    atomic_write_str, headless_command, http_request, iso_timestamp_now, redact_secrets,
    truncate_chars,
};
use crate::chat::json::{self, Val};

// ---------------------------------------------------------------------------
// Local JSON constructors
// ---------------------------------------------------------------------------
fn jstr(s: impl Into<String>) -> Val {
    Val::Str(s.into())
}
fn jnum(n: f64) -> Val {
    Val::Num(n)
}
fn jbool(b: bool) -> Val {
    Val::Bool(b)
}
fn jobj(pairs: Vec<(&str, Val)>) -> Val {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert(k.to_string(), v);
    }
    Val::Obj(map)
}

fn format_json_pretty(v: &Val) -> String {
    let mut out = String::new();
    write_pretty(v, 0, &mut out);
    out
}

fn write_pretty(v: &Val, indent: usize, out: &mut String) {
    match v {
        Val::Arr(items) if !items.is_empty() => {
            out.push_str("[\n");
            for (i, it) in items.iter().enumerate() {
                for _ in 0..(indent + 2) {
                    out.push(' ');
                }
                write_pretty(it, indent + 2, out);
                if i + 1 < items.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push(']');
        }
        Val::Obj(map) if !map.is_empty() => {
            out.push_str("{\n");
            let len = map.len();
            for (i, (k, val)) in map.iter().enumerate() {
                for _ in 0..(indent + 2) {
                    out.push(' ');
                }
                json::write_str(out, k);
                out.push_str(": ");
                write_pretty(val, indent + 2, out);
                if i + 1 < len {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push('}');
        }
        other => other.write_to(out),
    }
}

fn append_line(path: &Path, line: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
        }
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("open {}: {}", path.display(), e))?;
    writeln!(f, "{}", line).map_err(|e| format!("write {}: {}", path.display(), e))
}

// ---------------------------------------------------------------------------
// FIPS 180-4 SHA-256, multilingual token estimator, path & git HEAD helpers
// ---------------------------------------------------------------------------
const SHA_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut buf = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    buf.extend_from_slice(data);
    buf.push(0x80);
    while (buf.len() + 8) % 64 != 0 {
        buf.push(0);
    }
    buf.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in buf.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    sha256_bytes(data).iter().map(|b| format!("{:02x}", b)).collect()
}

pub fn sha256_12(data: &[u8]) -> String {
    sha256_hex(data)[..12].to_string()
}

pub fn hash_file(path: &Path) -> Option<String> {
    let bytes = fs::read(path).ok()?;
    Some(sha256_hex(&bytes))
}

/// Conservative multilingual token estimate: ASCII bytes / 3.6 + non-ASCII chars * 0.85.
pub fn estimate_tokens(s: &str) -> usize {
    if s.is_empty() {
        return 0;
    }
    let mut ascii_bytes = 0usize;
    let mut non_ascii_chars = 0usize;
    for ch in s.chars() {
        if ch.is_ascii() {
            ascii_bytes += 1;
        } else {
            non_ascii_chars += 1;
        }
    }
    ((ascii_bytes as f64 / 3.6) + (non_ascii_chars as f64 * 0.85)).ceil() as usize
}

/// Fast `.git` presence check before spawning `git` so non-git directories pay zero process overhead.
pub fn git_head(workspace: &Path) -> Option<String> {
    let mut cur = Some(workspace);
    let mut has_git = false;
    while let Some(d) = cur {
        if d.join(".git").exists() {
            has_git = true;
            break;
        }
        cur = d.parent();
    }
    if !has_git {
        return None;
    }
    let out = headless_command("git")
        .arg("-C")
        .arg(workspace)
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

pub fn normalize_rel_path(p: &str) -> String {
    let s = p.trim().replace('\\', "/");
    let s = s.strip_prefix("./").unwrap_or(&s);
    s.trim_end_matches('/').to_string()
}

// ---------------------------------------------------------------------------
// Evidence Vault (`.continuum/vault/`)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct VaultRef {
    pub id: String,
    pub source: String,
    pub bytes: usize,
    pub lines: usize,
    pub exit_code: Option<i32>,
    pub headline: String,
    pub created_at: String,
}

impl VaultRef {
    pub fn stub_line(&self) -> String {
        let ex = self
            .exit_code
            .map(|c| format!(" | exit={}", c))
            .unwrap_or_default();
        format!(
            "[ev:{} | {}{} | {}L/{}B | head: {} — recall with ctm_recall(ev_id=\"{}\")]",
            self.id, self.source, ex, self.lines, self.bytes, self.headline, self.id
        )
    }

    pub fn to_json(&self) -> Val {
        jobj(vec![
            ("id", jstr(&self.id)),
            ("source", jstr(&self.source)),
            ("bytes", jnum(self.bytes as f64)),
            ("lines", jnum(self.lines as f64)),
            ("exit_code", self.exit_code.map(|c| jnum(c as f64)).unwrap_or(Val::Null)),
            ("headline", jstr(&self.headline)),
            ("created_at", jstr(&self.created_at)),
            ("stub", jstr(self.stub_line())),
        ])
    }

    pub fn from_json(v: &Val) -> Option<Self> {
        Some(Self {
            id: v.get("id")?.as_str()?.to_string(),
            source: v.get("source").and_then(|x| x.as_str()).unwrap_or("tool").to_string(),
            bytes: v.get("bytes").and_then(|x| x.as_usize()).unwrap_or(0),
            lines: v.get("lines").and_then(|x| x.as_usize()).unwrap_or(0),
            exit_code: v.get("exit_code").and_then(|x| x.as_i64()).map(|n| n as i32),
            headline: v.get("headline").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            created_at: v.get("created_at").and_then(|x| x.as_str()).unwrap_or("").to_string(),
        })
    }
}

pub fn sanitize_ev_id(id: &str) -> String {
    let s = id.trim();
    let s = s.strip_prefix("ev:").unwrap_or(s);
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(32)
        .collect()
}

pub fn extract_headline(content: &str) -> String {
    let priority_needles = [
        "error[", "error:", "ERROR", "Error:", "FAIL", "FAILED",
        "panicked at", "Traceback", "Exception", "fatal:", "warning:",
    ];
    for needle in priority_needles {
        for ln in content.lines() {
            let t = ln.trim();
            if !t.is_empty() && t.contains(needle) {
                return truncate_chars(&redact_secrets(t).replace('\t', " "), 100);
            }
        }
    }
    for ln in content.lines() {
        let t = ln.trim();
        if !t.is_empty() {
            return truncate_chars(&redact_secrets(t).replace('\t', " "), 100);
        }
    }
    "(empty)".to_string()
}

pub fn parse_line_range(spec: &str) -> Option<(usize, usize)> {
    let s = spec.trim();
    if s.is_empty() {
        return None;
    }
    let (a, b) = if let Some(pair) = s.split_once("..") {
        pair
    } else if let Some(pair) = s.split_once('-') {
        pair
    } else {
        let n = s.parse::<usize>().ok()?;
        return Some((n.max(1), n.max(1)));
    };
    let start = a.trim().parse::<usize>().ok().unwrap_or(1).max(1);
    let end = b.trim().parse::<usize>().ok().unwrap_or(start + 50).max(start);
    Some((start, end))
}

#[derive(Clone, Debug)]
pub struct VaultStore {
    pub dir: PathBuf,
}

impl VaultStore {
    pub fn new(state_dir: &Path) -> Self {
        Self { dir: state_dir.join("vault") }
    }

    pub fn put(&self, source_label: &str, content: &str, exit_code: Option<i32>) -> Result<VaultRef, String> {
        fs::create_dir_all(&self.dir).map_err(|e| format!("mkdir vault: {}", e))?;
        let id = sha256_12(content.as_bytes());
        let txt_path = self.dir.join(format!("{}.txt", id));
        let meta_path = self.dir.join(format!("{}.meta.json", id));
        if !txt_path.exists() {
            atomic_write_str(&txt_path, content)?;
        }
        let vref = VaultRef {
            id: id.clone(),
            source: truncate_chars(&source_label.replace('\n', " "), 40),
            bytes: content.len(),
            lines: content.lines().count().max(usize::from(!content.is_empty())),
            exit_code,
            headline: extract_headline(content),
            created_at: iso_timestamp_now(),
        };
        if !meta_path.exists() {
            atomic_write_str(&meta_path, &format_json_pretty(&vref.to_json()))?;
        } else if let Ok(raw) = fs::read_to_string(&meta_path) {
            if let Ok(v) = json::parse(&raw) {
                if let Some(existing) = VaultRef::from_json(&v) {
                    return Ok(existing);
                }
            }
        }
        Ok(vref)
    }

    #[allow(dead_code)]
    pub fn read_meta(&self, id: &str) -> Option<VaultRef> {
        let sid = sanitize_ev_id(id);
        let raw = fs::read_to_string(self.dir.join(format!("{}.meta.json", sid))).ok()?;
        let v = json::parse(&raw).ok()?;
        VaultRef::from_json(&v)
    }

    pub fn list_meta(&self) -> Vec<VaultRef> {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for ent in entries.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) == Some("json") {
                if let Ok(raw) = fs::read_to_string(&p) {
                    if let Ok(v) = json::parse(&raw) {
                        if let Some(m) = VaultRef::from_json(&v) {
                            out.push(m);
                        }
                    }
                }
            }
        }
        out.sort_by(|a, b| b.created_at.cmp(&a.created_at));
        out
    }

    pub fn recall(
        &self,
        id: &str,
        line_range: Option<(usize, usize)>,
        pattern: Option<&str>,
        max_chars: usize,
    ) -> Result<String, String> {
        let sid = sanitize_ev_id(id);
        if sid.is_empty() {
            return Err("invalid empty ev_id".to_string());
        }
        let txt_path = self.dir.join(format!("{}.txt", sid));
        let raw = fs::read_to_string(&txt_path)
            .map_err(|_| format!("evidence '{}' not found in vault", sid))?;
        let lines: Vec<&str> = raw.lines().collect();
        let total = lines.len();
        let cap = max_chars.max(200);

        let mut out = format!("[ev:{} | total={} lines | {} bytes]\n", sid, total, raw.len());

        if let Some(pat) = pattern.map(str::trim).filter(|p| !p.is_empty()) {
            let needle = pat.to_ascii_lowercase();
            let mut keep = vec![false; total];
            let mut hit_count = 0usize;
            for (i, ln) in lines.iter().enumerate() {
                if ln.to_ascii_lowercase().contains(&needle) {
                    hit_count += 1;
                    let lo = i.saturating_sub(2);
                    let hi = (i + 2).min(total.saturating_sub(1));
                    for k in lo..=hi {
                        keep[k] = true;
                    }
                }
            }
            if hit_count == 0 {
                out.push_str(&format!("(no lines matching '{}')", pat));
                return Ok(out);
            }
            let mut prev_kept = None::<usize>;
            let mut omitted = 0usize;
            for (i, ln) in lines.iter().enumerate() {
                if !keep[i] {
                    continue;
                }
                if let Some(prev) = prev_kept {
                    if i > prev + 1 {
                        out.push_str("...\n");
                    }
                }
                let entry = format!("{:>5}: {}\n", i + 1, ln);
                if out.len() + entry.len() > cap {
                    omitted += 1;
                    continue;
                }
                out.push_str(&entry);
                prev_kept = Some(i);
            }
            if omitted > 0 {
                out.push_str(&format!(
                    "... ({} matching lines omitted due to {}B cap; narrow with lines= or stricter pattern)",
                    omitted, cap
                ));
            }
            return Ok(out);
        }

        let (start_1, end_1) = line_range.unwrap_or((1, total.max(1)));
        let start = start_1.max(1).saturating_sub(1).min(total);
        let end = end_1.min(total);
        let mut last_shown = start;
        for i in start..end {
            let entry = format!("{:>5}: {}\n", i + 1, lines[i]);
            if out.len() + entry.len() > cap && i > start {
                out.push_str(&format!(
                    "... (truncated at line {}; continue with ctm_recall(ev_id=\"{}\", lines=\"{}..{}\"))",
                    i,
                    sid,
                    i + 1,
                    end.min(i + 120)
                ));
                return Ok(out);
            }
            out.push_str(&entry);
            last_shown = i + 1;
        }
        if last_shown < total && line_range.is_some() {
            out.push_str(&format!("(showing {}..{} of {} lines)", start + 1, last_shown, total));
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------
// 4-Tier Store (`config.json`, `anchor.json`, `tasks.json`, `ledger.jsonl`, `state_view.json`)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct ContinuumConfig {
    pub profile: String,
    pub l0_max_tokens: usize,
    pub max_global_invariants: usize,
    pub packet_max_tokens: usize,
    pub keep_recent_tools: usize,
    pub mask_tool_min_chars: usize,
    pub window_tokens: usize,
    pub mask_watermark_tokens: usize,
    pub recompile_watermark_tokens: usize,
    pub ferrum_api_base: String,
    pub ferrum_model: String,
    /// When true (default), the profile follows the serving backend's
    /// detected n_ctx: CLI commands and agent sessions re-probe and
    /// rewrite config.json when the profile no longer matches.
    /// An explicit `--profile 16k|32k|49k` at init pins it (false);
    /// `--profile auto` re-enables syncing.
    pub profile_auto: bool,
}

impl ContinuumConfig {
    fn default_ferrum_api_base() -> String {
        std::env::var("FERRUM_API_BASE")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:8080/v1".to_string())
    }

    pub fn for_n_ctx(n_ctx: usize) -> &'static str {
        if n_ctx >= 40960 {
            "49k"
        } else if n_ctx >= 24576 {
            "32k"
        } else {
            "16k"
        }
    }

    /// Probe one API base's `/props` for the serving n_ctx and map it to
    /// a profile. `api_base` may carry the `/v1` suffix.
    pub fn probe_profile(api_base: &str) -> Option<&'static str> {
        let root = api_base.trim().trim_end_matches('/');
        let root = root.strip_suffix("/v1").unwrap_or(root);
        let r = http_request("GET", &format!("{}/props", root), &[], None, 1).ok()?;
        if r.status != 200 {
            return None;
        }
        let v = json::parse(&String::from_utf8_lossy(&r.body)).ok()?;
        let n_ctx = v
            .get("default_generation_settings")
            .and_then(|d| d.get("n_ctx"))
            .or_else(|| v.get("n_ctx"))
            .and_then(|x| x.as_usize())?;
        if n_ctx == 0 {
            return None;
        }
        Some(Self::for_n_ctx(n_ctx))
    }

    /// Probe the configured base first, then the well-known local
    /// gateway/backend ports (8080 gateway, 18080 backend).
    pub fn probe_profile_auto(configured_base: &str) -> Option<&'static str> {
        let mut candidates: Vec<String> = Vec::new();
        for c in [
            configured_base.to_string(),
            Self::default_ferrum_api_base(),
            "http://127.0.0.1:8080/v1".to_string(),
            "http://127.0.0.1:18080/v1".to_string(),
        ] {
            if !c.trim().is_empty() && !candidates.contains(&c) {
                candidates.push(c);
            }
        }
        candidates.iter().find_map(|c| Self::probe_profile(c))
    }

    pub fn for_profile(profile: &str) -> Self {
        let default_api = Self::default_ferrum_api_base();
        match profile.trim().to_ascii_lowercase().as_str() {
            "32k" => Self {
                profile: "32k".to_string(),
                l0_max_tokens: 800,
                max_global_invariants: 12,
                packet_max_tokens: 1800,
                keep_recent_tools: 6,
                mask_tool_min_chars: 500,
                window_tokens: 32768,
                mask_watermark_tokens: 20500,
                recompile_watermark_tokens: 24500,
                ferrum_api_base: default_api,
                ferrum_model: "qwen4-35b".to_string(),
                profile_auto: true,
            },
            "49k" | "48k" | "64k" => Self {
                profile: "49k".to_string(),
                l0_max_tokens: 800,
                max_global_invariants: 12,
                packet_max_tokens: 2200,
                keep_recent_tools: 8,
                mask_tool_min_chars: 600,
                window_tokens: 49152,
                mask_watermark_tokens: 30000,
                recompile_watermark_tokens: 36000,
                ferrum_api_base: default_api,
                ferrum_model: "qwen4-35b".to_string(),
                profile_auto: true,
            },
            _ => Self {
                profile: "16k".to_string(),
                l0_max_tokens: 800,
                max_global_invariants: 12,
                packet_max_tokens: 1400,
                keep_recent_tools: 6,
                mask_tool_min_chars: 500,
                window_tokens: 16384,
                mask_watermark_tokens: 9500,
                recompile_watermark_tokens: 12000,
                ferrum_api_base: default_api,
                ferrum_model: "qwen4-35b".to_string(),
                profile_auto: true,
            },
        }
    }

    pub fn to_json(&self) -> Val {
        jobj(vec![
            ("profile", jstr(&self.profile)),
            ("l0_max_tokens", jnum(self.l0_max_tokens as f64)),
            ("max_global_invariants", jnum(self.max_global_invariants as f64)),
            ("packet_max_tokens", jnum(self.packet_max_tokens as f64)),
            ("keep_recent_tools", jnum(self.keep_recent_tools as f64)),
            ("mask_tool_min_chars", jnum(self.mask_tool_min_chars as f64)),
            ("window_tokens", jnum(self.window_tokens as f64)),
            ("mask_watermark_tokens", jnum(self.mask_watermark_tokens as f64)),
            ("recompile_watermark_tokens", jnum(self.recompile_watermark_tokens as f64)),
            ("ferrum_api_base", jstr(&self.ferrum_api_base)),
            ("ferrum_model", jstr(&self.ferrum_model)),
            ("profile_auto", jbool(self.profile_auto)),
        ])
    }

    pub fn from_json(v: &Val) -> Self {
        let mut c = Self::for_profile(v.get("profile").and_then(|x| x.as_str()).unwrap_or("16k"));
        if let Some(n) = v.get("l0_max_tokens").and_then(|x| x.as_usize()) {
            c.l0_max_tokens = n.max(200);
        }
        if let Some(n) = v.get("max_global_invariants").and_then(|x| x.as_usize()) {
            c.max_global_invariants = n.max(1);
        }
        if let Some(n) = v.get("packet_max_tokens").and_then(|x| x.as_usize()) {
            c.packet_max_tokens = n.max(400);
        }
        if let Some(n) = v.get("keep_recent_tools").and_then(|x| x.as_usize()) {
            c.keep_recent_tools = n.max(1);
        }
        if let Some(n) = v.get("mask_tool_min_chars").and_then(|x| x.as_usize()) {
            c.mask_tool_min_chars = n.max(120);
        }
        if let Some(n) = v.get("window_tokens").and_then(|x| x.as_usize()) {
            c.window_tokens = n.max(4096);
        }
        if let Some(n) = v.get("mask_watermark_tokens").and_then(|x| x.as_usize()) {
            c.mask_watermark_tokens = n.max(2048);
        }
        if let Some(n) = v.get("recompile_watermark_tokens").and_then(|x| x.as_usize()) {
            c.recompile_watermark_tokens = n.max(3072);
        }
        if let Some(s) = v.get("ferrum_api_base").and_then(|x| x.as_str()) {
            if !s.trim().is_empty() {
                c.ferrum_api_base = s.trim().to_string();
            }
        }
        if let Some(s) = v.get("ferrum_model").and_then(|x| x.as_str()) {
            if !s.trim().is_empty() {
                c.ferrum_model = s.trim().to_string();
            }
        }
        if let Some(b) = v.get("profile_auto").and_then(|x| x.as_bool()) {
            c.profile_auto = b;
        }
        c
    }
}

#[derive(Clone, Debug)]
pub struct InvariantEntry {
    pub id: String,
    pub text: String,
    pub created_at: String,
}

impl InvariantEntry {
    fn to_json(&self) -> Val {
        jobj(vec![
            ("id", jstr(&self.id)),
            ("text", jstr(&self.text)),
            ("created_at", jstr(&self.created_at)),
        ])
    }
    fn from_json(v: &Val) -> Option<Self> {
        Some(Self {
            id: v.get("id")?.as_str()?.to_string(),
            text: v.get("text")?.as_str()?.to_string(),
            created_at: v.get("created_at").and_then(|x| x.as_str()).unwrap_or("").to_string(),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Anchor {
    pub project_name: String,
    pub goal: String,
    pub acceptance_criteria: Vec<String>,
    pub global_invariants: Vec<InvariantEntry>,
}

impl Anchor {
    pub fn render_l0(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("Project: {}\n", self.project_name));
        out.push_str(&format!("Goal: {}\n", self.goal));
        if !self.acceptance_criteria.is_empty() {
            out.push_str("Acceptance:\n");
            for ac in &self.acceptance_criteria {
                out.push_str(&format!("- {}\n", ac));
            }
        }
        if !self.global_invariants.is_empty() {
            out.push_str("Global Invariants:\n");
            for inv in &self.global_invariants {
                out.push_str(&format!("- {}: {}\n", inv.id, inv.text));
            }
        }
        out
    }

    pub fn l0_tokens(&self) -> usize {
        estimate_tokens(&self.render_l0())
    }

    pub fn to_json(&self) -> Val {
        jobj(vec![
            ("project_name", jstr(&self.project_name)),
            ("goal", jstr(&self.goal)),
            ("acceptance_criteria", Val::Arr(self.acceptance_criteria.iter().map(|s| jstr(s)).collect())),
            ("global_invariants", Val::Arr(self.global_invariants.iter().map(|e| e.to_json()).collect())),
        ])
    }

    pub fn from_json(v: &Val) -> Self {
        let arr_str = |k: &str| {
            v.get(k)
                .and_then(|x| x.as_arr())
                .map(|a| a.iter().filter_map(|i| i.as_str().map(str::to_string)).collect())
                .unwrap_or_default()
        };
        Self {
            project_name: v.get("project_name").and_then(|x| x.as_str()).unwrap_or("project").to_string(),
            goal: v.get("goal").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            acceptance_criteria: arr_str("acceptance_criteria"),
            global_invariants: v
                .get("global_invariants")
                .and_then(|x| x.as_arr())
                .map(|a| a.iter().filter_map(InvariantEntry::from_json).collect())
                .unwrap_or_default(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct TaskNode {
    pub id: String,
    pub milestone: String,
    pub title: String,
    pub contract: String,
    pub scope_paths: Vec<String>,
    pub depends_on: Vec<String>,
    pub verify_cmd: Option<String>,
    pub status: String,
    pub last_verify_ev: Option<String>,
    pub summary: Option<String>,
}

impl TaskNode {
    pub fn to_json(&self) -> Val {
        jobj(vec![
            ("id", jstr(&self.id)),
            ("milestone", jstr(&self.milestone)),
            ("title", jstr(&self.title)),
            ("contract", jstr(&self.contract)),
            ("scope_paths", Val::Arr(self.scope_paths.iter().map(|s| jstr(s)).collect())),
            ("depends_on", Val::Arr(self.depends_on.iter().map(|s| jstr(s)).collect())),
            ("verify_cmd", self.verify_cmd.as_deref().map(jstr).unwrap_or(Val::Null)),
            ("status", jstr(&self.status)),
            ("last_verify_ev", self.last_verify_ev.as_deref().map(jstr).unwrap_or(Val::Null)),
            ("summary", self.summary.as_deref().map(jstr).unwrap_or(Val::Null)),
        ])
    }

    pub fn from_json(v: &Val) -> Option<Self> {
        let arr_str = |k: &str| {
            v.get(k)
                .and_then(|x| x.as_arr())
                .map(|a| a.iter().filter_map(|i| i.as_str().map(str::to_string)).collect())
                .unwrap_or_default()
        };
        Some(Self {
            id: v.get("id")?.as_str()?.to_string(),
            milestone: v.get("milestone").and_then(|x| x.as_str()).unwrap_or("M1").to_string(),
            title: v.get("title").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            contract: v.get("contract").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            scope_paths: arr_str("scope_paths"),
            depends_on: arr_str("depends_on"),
            verify_cmd: v.get("verify_cmd").and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(str::to_string),
            status: v.get("status").and_then(|x| x.as_str()).unwrap_or("pending").to_string(),
            last_verify_ev: v.get("last_verify_ev").and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(str::to_string),
            summary: v.get("summary").and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(str::to_string),
        })
    }
}

#[derive(Clone, Debug)]
pub struct TaskBoard {
    pub tasks: Vec<TaskNode>,
    pub active_task_id: Option<String>,
    pub episode_seq: u64,
}

impl TaskBoard {
    pub fn empty() -> Self {
        Self { tasks: Vec::new(), active_task_id: None, episode_seq: 0 }
    }

    pub fn active_task(&self) -> Option<&TaskNode> {
        if let Some(ref id) = self.active_task_id {
            if let Some(t) = self.tasks.iter().find(|t| &t.id == id) {
                return Some(t);
            }
        }
        self.tasks.iter().find(|t| t.status == "in_progress")
    }

    pub fn next_ready_task_id(&self) -> Option<String> {
        let done: BTreeSet<&str> = self
            .tasks
            .iter()
            .filter(|t| t.status == "done")
            .map(|t| t.id.as_str())
            .collect();
        self.tasks
            .iter()
            .find(|t| t.status == "pending" && t.depends_on.iter().all(|d| done.contains(d.as_str())))
            .map(|t| t.id.clone())
    }

    pub fn to_json(&self) -> Val {
        jobj(vec![
            ("tasks", Val::Arr(self.tasks.iter().map(|t| t.to_json()).collect())),
            ("active_task_id", self.active_task_id.as_deref().map(jstr).unwrap_or(Val::Null)),
            ("episode_seq", jnum(self.episode_seq as f64)),
        ])
    }

    pub fn from_json(v: &Val) -> Self {
        Self {
            tasks: v
                .get("tasks")
                .and_then(|x| x.as_arr())
                .map(|a| a.iter().filter_map(TaskNode::from_json).collect())
                .unwrap_or_default(),
            active_task_id: v.get("active_task_id").and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(str::to_string),
            episode_seq: v.get("episode_seq").and_then(|x| x.as_i64()).filter(|&n| n >= 0).map(|n| n as u64).unwrap_or(0),
        }
    }
}

#[derive(Clone, Debug)]
pub struct LedgerRecord {
    pub id: String,
    pub kind: String,
    pub status: String,
    pub supersedes: Option<String>,
    pub scope_paths: Vec<String>,
    pub text: String,
    pub why: String,
    pub next_action: String,
    pub task_id: Option<String>,
    pub ev_id: Option<String>,
    pub verify_cmd: Option<String>,
    pub verify_ok: Option<bool>,
    pub touched_files: Vec<String>,
    pub file_hashes: BTreeMap<String, String>,
    pub git_head: Option<String>,
    pub episode_id: String,
    pub created_at: String,
}

impl LedgerRecord {
    pub fn to_json(&self) -> Val {
        let hashes = Val::Obj(self.file_hashes.iter().map(|(k, v)| (k.clone(), jstr(v))).collect());
        jobj(vec![
            ("id", jstr(&self.id)),
            ("kind", jstr(&self.kind)),
            ("status", jstr(&self.status)),
            ("supersedes", self.supersedes.as_deref().map(jstr).unwrap_or(Val::Null)),
            ("scope_paths", Val::Arr(self.scope_paths.iter().map(|s| jstr(s)).collect())),
            ("text", jstr(&self.text)),
            ("why", jstr(&self.why)),
            ("next_action", jstr(&self.next_action)),
            ("task_id", self.task_id.as_deref().map(jstr).unwrap_or(Val::Null)),
            ("ev_id", self.ev_id.as_deref().map(jstr).unwrap_or(Val::Null)),
            ("verify_cmd", self.verify_cmd.as_deref().map(jstr).unwrap_or(Val::Null)),
            ("verify_ok", self.verify_ok.map(jbool).unwrap_or(Val::Null)),
            ("touched_files", Val::Arr(self.touched_files.iter().map(|s| jstr(s)).collect())),
            ("file_hashes", hashes),
            ("git_head", self.git_head.as_deref().map(jstr).unwrap_or(Val::Null)),
            ("episode_id", jstr(&self.episode_id)),
            ("created_at", jstr(&self.created_at)),
        ])
    }

    pub fn from_json(v: &Val) -> Option<Self> {
        let arr_str = |k: &str| {
            v.get(k)
                .and_then(|x| x.as_arr())
                .map(|a| a.iter().filter_map(|i| i.as_str().map(str::to_string)).collect())
                .unwrap_or_default()
        };
        let opt_str = |k: &str| {
            v.get(k).and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(str::to_string)
        };
        let mut file_hashes = BTreeMap::new();
        if let Some(Val::Obj(m)) = v.get("file_hashes") {
            for (k, hv) in m {
                if let Some(s) = hv.as_str() {
                    file_hashes.insert(k.clone(), s.to_string());
                }
            }
        }
        Some(Self {
            id: v.get("id")?.as_str()?.to_string(),
            kind: v.get("kind")?.as_str()?.to_string(),
            status: v.get("status").and_then(|x| x.as_str()).unwrap_or("active").to_string(),
            supersedes: opt_str("supersedes"),
            scope_paths: arr_str("scope_paths"),
            text: v.get("text").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            why: v.get("why").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            next_action: v.get("next_action").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            task_id: opt_str("task_id"),
            ev_id: opt_str("ev_id"),
            verify_cmd: opt_str("verify_cmd"),
            verify_ok: v.get("verify_ok").and_then(|x| x.as_bool()),
            touched_files: arr_str("touched_files"),
            file_hashes,
            git_head: opt_str("git_head"),
            episode_id: v.get("episode_id").and_then(|x| x.as_str()).unwrap_or("ep-0000").to_string(),
            created_at: v.get("created_at").and_then(|x| x.as_str()).unwrap_or("").to_string(),
        })
    }
}

#[derive(Clone, Debug)]
pub struct StalenessInfo {
    pub is_stale: bool,
    pub changed_files: Vec<String>,
}

impl StalenessInfo {
    pub fn tag(&self) -> String {
        if !self.is_stale {
            String::new()
        } else {
            format!(" [STALE: {} modified since record — re-verify]", self.changed_files.join(", "))
        }
    }
}

pub fn check_staleness(workspace: &Path, rec: &LedgerRecord) -> StalenessInfo {
    if rec.file_hashes.is_empty() || !matches!(rec.kind.as_str(), "fact" | "decision") {
        return StalenessInfo { is_stale: false, changed_files: Vec::new() };
    }
    let mut changed = Vec::new();
    for (rel, old_hash) in &rec.file_hashes {
        let full = workspace.join(rel);
        match hash_file(&full) {
            Some(cur) if cur == *old_hash => {}
            _ => changed.push(rel.clone()),
        }
    }
    StalenessInfo { is_stale: !changed.is_empty(), changed_files: changed }
}

#[derive(Clone, Debug, Default)]
pub struct ContinuumSummary {
    pub initialized: bool,
    pub profile: String,
    pub l0_tokens: usize,
    pub l0_max_tokens: usize,
    pub invariants: usize,
    pub max_invariants: usize,
    pub packet_tokens: usize,
    pub packet_budget: usize,
    pub tasks_done: usize,
    pub tasks_total: usize,
    pub active_task: String,
    pub adrs: usize,
    pub facts: usize,
    pub dead_ends: usize,
    pub vault_items: usize,
    pub episodes: u64,
}

impl ContinuumSummary {
    pub fn to_json(&self) -> Val {
        jobj(vec![
            ("initialized", jbool(self.initialized)),
            ("profile", jstr(&self.profile)),
            ("l0_tokens", jnum(self.l0_tokens as f64)),
            ("l0_max_tokens", jnum(self.l0_max_tokens as f64)),
            ("invariants", jnum(self.invariants as f64)),
            ("max_invariants", jnum(self.max_invariants as f64)),
            ("packet_tokens", jnum(self.packet_tokens as f64)),
            ("packet_budget", jnum(self.packet_budget as f64)),
            ("tasks_done", jnum(self.tasks_done as f64)),
            ("tasks_total", jnum(self.tasks_total as f64)),
            ("active_task", jstr(&self.active_task)),
            ("adrs", jnum(self.adrs as f64)),
            ("facts", jnum(self.facts as f64)),
            ("dead_ends", jnum(self.dead_ends as f64)),
            ("vault_items", jnum(self.vault_items as f64)),
            ("episodes", jnum(self.episodes as f64)),
        ])
    }
}

#[derive(Clone, Debug)]
pub struct ContinuumStore {
    pub workspace: PathBuf,
    pub state_dir: PathBuf,
    pub vault: VaultStore,
}

impl ContinuumStore {
    pub fn new(workspace: impl AsRef<Path>) -> Self {
        let ws = workspace.as_ref().to_path_buf();
        let state_dir = ws.join(".continuum");
        let vault = VaultStore::new(&state_dir);
        Self { workspace: ws, state_dir, vault }
    }

    pub fn is_initialized(&self) -> bool {
        self.state_dir.join("anchor.json").exists()
    }

    pub fn config_path(&self) -> PathBuf { self.state_dir.join("config.json") }
    pub fn anchor_path(&self) -> PathBuf { self.state_dir.join("anchor.json") }
    pub fn tasks_path(&self) -> PathBuf { self.state_dir.join("tasks.json") }
    pub fn ledger_path(&self) -> PathBuf { self.state_dir.join("ledger.jsonl") }
    pub fn state_view_path(&self) -> PathBuf { self.state_dir.join("state_view.json") }
    pub fn packet_path(&self) -> PathBuf { self.state_dir.join("packet.current.md") }
    pub fn episodes_dir(&self) -> PathBuf { self.state_dir.join("episodes") }

    pub fn init(&self, goal: &str, profile: &str, project_name: Option<&str>) -> Result<(), String> {
        fs::create_dir_all(self.episodes_dir()).map_err(|e| format!("mkdir episodes: {}", e))?;
        fs::create_dir_all(&self.vault.dir).map_err(|e| format!("mkdir vault: {}", e))?;
        // "auto"/"" follows the serving backend's n_ctx (probed live,
        // 16k fallback when unreachable) and stays auto-syncing; an
        // explicit profile pins it until `--profile auto` is used again.
        let auto = profile.trim().is_empty() || profile.trim().eq_ignore_ascii_case("auto");
        let resolved: &str = if auto {
            let base = if self.config_path().exists() {
                self.load_config().ferrum_api_base
            } else {
                ContinuumConfig::default_ferrum_api_base()
            };
            ContinuumConfig::probe_profile_auto(&base).unwrap_or("16k")
        } else {
            profile
        };
        let mut cfg = ContinuumConfig::for_profile(resolved);
        cfg.profile_auto = auto;
        if self.config_path().exists() {
            // Re-init keeps the configured backend endpoint/model.
            let prev = self.load_config();
            cfg.ferrum_api_base = prev.ferrum_api_base;
            cfg.ferrum_model = prev.ferrum_model;
        }
        if !self.config_path().exists() || !profile.is_empty() {
            atomic_write_str(&self.config_path(), &format_json_pretty(&cfg.to_json()))?;
        }
        let pname = project_name
            .map(str::to_string)
            .or_else(|| self.workspace.file_name().and_then(|n| n.to_str()).map(str::to_string))
            .unwrap_or_else(|| "project".to_string());
        let mut anchor = self.load_anchor().unwrap_or(Anchor {
            project_name: pname,
            goal: goal.to_string(),
            acceptance_criteria: Vec::new(),
            global_invariants: Vec::new(),
        });
        if !goal.trim().is_empty() {
            anchor.goal = redact_secrets(goal.trim());
        }
        self.save_anchor(&anchor, &cfg)?;
        if !self.tasks_path().exists() {
            self.save_tasks(&TaskBoard::empty())?;
        }
        if !self.ledger_path().exists() {
            atomic_write_str(&self.ledger_path(), "")?;
        }
        let _ = self.materialize_view()?;
        Ok(())
    }

    pub fn ensure_initialized(&self) -> Result<(), String> {
        if !self.is_initialized() {
            self.init("Long-horizon bounded-context project", "auto", None)?;
        }
        Ok(())
    }

    /// Rewrite config.json to `profile`'s budgets when it differs,
    /// preserving the configured backend endpoint/model. Returns
    /// whether anything changed. No-op before init.
    pub fn sync_profile(&self, profile: &str) -> Result<bool, String> {
        if !self.is_initialized() {
            return Ok(false);
        }
        let cur = self.load_config();
        let target = ContinuumConfig::for_profile(profile);
        if cur.profile == target.profile {
            return Ok(false);
        }
        let mut cfg = target;
        cfg.ferrum_api_base = cur.ferrum_api_base;
        cfg.ferrum_model = cur.ferrum_model;
        cfg.profile_auto = cur.profile_auto;
        atomic_write_str(&self.config_path(), &format_json_pretty(&cfg.to_json()))?;
        let _ = self.materialize_view();
        Ok(true)
    }

    /// Probe the serving backend and sync the profile to its n_ctx.
    /// No-op when uninitialized, pinned (`profile_auto: false`), or the
    /// backend is unreachable. Returns whether the profile changed.
    pub fn auto_sync_profile(&self) -> bool {
        if !self.is_initialized() {
            return false;
        }
        let cur = self.load_config();
        if !cur.profile_auto {
            return false;
        }
        match ContinuumConfig::probe_profile_auto(&cur.ferrum_api_base) {
            Some(p) => self.sync_profile(p).unwrap_or(false),
            None => false,
        }
    }

    pub fn ensure_initialized_profile(&self, profile: &str) -> Result<(), String> {
        if !self.is_initialized() {
            // Detected-ctx profile from the agent, but keep auto-sync on
            // so a later ctx change is picked up without re-init.
            self.init("Long-horizon bounded-context project", "auto", None)?;
            let _ = self.sync_profile(profile);
        } else if self.load_config().profile_auto {
            let _ = self.sync_profile(profile);
        }
        Ok(())
    }

    pub fn load_config(&self) -> ContinuumConfig {
        fs::read_to_string(self.config_path())
            .ok()
            .and_then(|s| json::parse(&s).ok())
            .map(|v| ContinuumConfig::from_json(&v))
            .unwrap_or_else(|| ContinuumConfig::for_profile("16k"))
    }

    pub fn load_anchor(&self) -> Result<Anchor, String> {
        let raw = fs::read_to_string(self.anchor_path())
            .map_err(|_| "Continuum not initialized (.continuum/anchor.json missing)".to_string())?;
        let v = json::parse(&raw)?;
        Ok(Anchor::from_json(&v))
    }

    pub fn save_anchor(&self, anchor: &Anchor, cfg: &ContinuumConfig) -> Result<(), String> {
        if anchor.global_invariants.len() > cfg.max_global_invariants {
            let ids: Vec<&str> = anchor.global_invariants.iter().map(|i| i.id.as_str()).collect();
            return Err(format!(
                "L0 invariant quota exceeded ({}/{}). Pass supersedes=<id> to replace one of [{}], or pass scope=[\"path/...\"] to store in L2 (0 L0 tokens).",
                anchor.global_invariants.len(),
                cfg.max_global_invariants,
                ids.join(", ")
            ));
        }
        let toks = anchor.l0_tokens();
        if toks > cfg.l0_max_tokens {
            let ids: Vec<&str> = anchor.global_invariants.iter().map(|i| i.id.as_str()).collect();
            return Err(format!(
                "L0 token ceiling exceeded ({} > {} tok). Shorten text, pass supersedes=<id> to replace one of [{}], or pass scope=[\"path/...\"] to demote to L2 (0 L0 tokens).",
                toks,
                cfg.l0_max_tokens,
                ids.join(", ")
            ));
        }
        atomic_write_str(&self.anchor_path(), &format_json_pretty(&anchor.to_json()))
    }

    pub fn add_or_replace_invariant(
        &self,
        text: &str,
        supersedes: Option<&str>,
    ) -> Result<InvariantEntry, String> {
        self.ensure_initialized()?;
        let cfg = self.load_config();
        let mut anchor = self.load_anchor()?;
        let clean = redact_secrets(text.trim());
        if clean.is_empty() {
            return Err("invariant text must not be empty".to_string());
        }
        if let Some(old_id) = supersedes.map(str::trim).filter(|s| !s.is_empty()) {
            let Some(pos) = anchor.global_invariants.iter().position(|i| i.id == old_id) else {
                return Err(format!("invariant '{}' not found in L0 anchor", old_id));
            };
            let entry = InvariantEntry {
                id: old_id.to_string(),
                text: clean,
                created_at: iso_timestamp_now(),
            };
            anchor.global_invariants[pos] = entry.clone();
            self.save_anchor(&anchor, &cfg)?;
            return Ok(entry);
        }
        let max_num = anchor
            .global_invariants
            .iter()
            .filter_map(|i| i.id.strip_prefix("INV-")?.parse::<u64>().ok())
            .max()
            .unwrap_or(0);
        let entry = InvariantEntry {
            id: format!("INV-{:03}", max_num + 1),
            text: clean,
            created_at: iso_timestamp_now(),
        };
        anchor.global_invariants.push(entry.clone());
        self.save_anchor(&anchor, &cfg)?;
        Ok(entry)
    }

    pub fn load_tasks(&self) -> TaskBoard {
        fs::read_to_string(self.tasks_path())
            .ok()
            .and_then(|s| json::parse(&s).ok())
            .map(|v| TaskBoard::from_json(&v))
            .unwrap_or_else(TaskBoard::empty)
    }

    pub fn save_tasks(&self, board: &TaskBoard) -> Result<(), String> {
        atomic_write_str(&self.tasks_path(), &format_json_pretty(&board.to_json()))
    }

    pub fn current_episode_id(&self) -> String {
        let board = self.load_tasks();
        format!("ep-{:04}", board.episode_seq + 1)
    }

    pub fn bump_episode_seq(&self) -> Result<String, String> {
        let mut board = self.load_tasks();
        board.episode_seq += 1;
        let id = format!("ep-{:04}", board.episode_seq);
        self.save_tasks(&board)?;
        Ok(id)
    }

    pub fn capture_file_hashes(&self, scope_paths: &[String]) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for raw in scope_paths {
            let norm = normalize_rel_path(raw);
            if norm.is_empty() || norm == "*" || norm.contains('*') {
                continue;
            }
            let full = self.workspace.join(&norm);
            if full.is_file() {
                if let Some(h) = hash_file(&full) {
                    out.insert(norm, h);
                }
            }
        }
        out
    }

    pub fn load_all_records(&self) -> Vec<LedgerRecord> {
        let Ok(raw) = fs::read_to_string(self.ledger_path()) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for line in raw.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            if let Ok(v) = json::parse(t) {
                if let Some(rec) = LedgerRecord::from_json(&v) {
                    out.push(rec);
                }
            }
        }
        out
    }

    pub fn materialize_view(&self) -> Result<Vec<LedgerRecord>, String> {
        let mut records = self.load_all_records();
        let mut superseded_ids: BTreeSet<String> = BTreeSet::new();
        for r in &records {
            if let Some(ref old) = r.supersedes {
                superseded_ids.insert(old.clone());
            }
        }
        for r in &mut records {
            r.status = if superseded_ids.contains(&r.id) {
                "superseded".to_string()
            } else {
                "active".to_string()
            };
        }
        let active: Vec<&LedgerRecord> = records.iter().filter(|r| r.status == "active").collect();
        let view = jobj(vec![
            ("updated_at", jstr(iso_timestamp_now())),
            ("total_records", jnum(records.len() as f64)),
            ("active_count", jnum(active.len() as f64)),
            ("records", Val::Arr(active.iter().map(|r| r.to_json()).collect())),
        ]);
        atomic_write_str(&self.state_view_path(), &format_json_pretty(&view))?;
        Ok(records)
    }

    pub fn load_active_records(&self) -> Vec<LedgerRecord> {
        if let Ok(raw) = fs::read_to_string(self.state_view_path()) {
            if let Ok(v) = json::parse(&raw) {
                if let Some(arr) = v.get("records").and_then(|x| x.as_arr()) {
                    return arr.iter().filter_map(LedgerRecord::from_json).collect();
                }
            }
        }
        self.load_all_records()
            .into_iter()
            .filter(|r| r.status == "active")
            .collect()
    }

    fn next_record_id(&self, kind: &str) -> String {
        let prefix = match kind {
            "decision" => "ADR",
            "fact" => "FACT",
            "dead_end" => "DE",
            "checkpoint" => "CP",
            _ => "REC",
        };
        let pat = format!("{}-", prefix);
        let max_num = self
            .load_all_records()
            .iter()
            .filter_map(|r| r.id.strip_prefix(&pat)?.parse::<u64>().ok())
            .max()
            .unwrap_or(0);
        format!("{}-{:04}", prefix, max_num + 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn append_record(
        &self,
        kind: &str,
        text: &str,
        why: &str,
        scope_paths: Vec<String>,
        supersedes: Option<String>,
        ev_id: Option<String>,
        task_id: Option<String>,
        next_action: &str,
        verify_cmd: Option<String>,
        verify_ok: Option<bool>,
        touched_files: Vec<String>,
    ) -> Result<LedgerRecord, String> {
        self.ensure_initialized()?;
        let norm_scopes: Vec<String> = scope_paths
            .into_iter()
            .map(|p| normalize_rel_path(&p))
            .filter(|p| !p.is_empty())
            .collect();
        let file_hashes = if matches!(kind, "decision" | "fact") {
            self.capture_file_hashes(&norm_scopes)
        } else {
            BTreeMap::new()
        };
        let rec = LedgerRecord {
            id: self.next_record_id(kind),
            kind: kind.to_string(),
            status: "active".to_string(),
            supersedes: supersedes.filter(|s| !s.trim().is_empty()),
            scope_paths: norm_scopes,
            text: redact_secrets(text.trim()),
            why: redact_secrets(why.trim()),
            next_action: redact_secrets(next_action.trim()),
            task_id,
            ev_id,
            verify_cmd,
            verify_ok,
            touched_files,
            file_hashes,
            git_head: git_head(&self.workspace),
            episode_id: self.current_episode_id(),
            created_at: iso_timestamp_now(),
        };
        append_line(&self.ledger_path(), &rec.to_json().to_json())?;
        let _ = self.materialize_view()?;
        Ok(rec)
    }

    pub fn add_or_update_task(
        &self,
        task_id: Option<&str>,
        milestone: &str,
        title: &str,
        contract: &str,
        scope_paths: Vec<String>,
        depends_on: Vec<String>,
        verify_cmd: Option<String>,
    ) -> Result<TaskNode, String> {
        self.ensure_initialized()?;
        let mut board = self.load_tasks();
        let id = match task_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(s) => s.to_string(),
            None => {
                let max_n = board
                    .tasks
                    .iter()
                    .filter_map(|t| t.id.strip_prefix('T')?.parse::<u64>().ok())
                    .max()
                    .unwrap_or(0);
                format!("T{}", max_n + 1)
            }
        };
        let norm_scopes: Vec<String> = scope_paths
            .into_iter()
            .map(|p| normalize_rel_path(&p))
            .filter(|p| !p.is_empty())
            .collect();
        let node = TaskNode {
            id: id.clone(),
            milestone: if milestone.trim().is_empty() { "M1".to_string() } else { milestone.trim().to_string() },
            title: title.trim().to_string(),
            contract: contract.trim().to_string(),
            scope_paths: norm_scopes,
            depends_on,
            verify_cmd: verify_cmd.filter(|s| !s.trim().is_empty()),
            status: "pending".to_string(),
            last_verify_ev: None,
            summary: None,
        };
        if let Some(pos) = board.tasks.iter().position(|t| t.id == id) {
            let mut updated = node.clone();
            updated.status = board.tasks[pos].status.clone();
            updated.last_verify_ev = board.tasks[pos].last_verify_ev.clone();
            updated.summary = board.tasks[pos].summary.clone();
            board.tasks[pos] = updated.clone();
            self.save_tasks(&board)?;
            return Ok(updated);
        }
        board.tasks.push(node.clone());
        if board.active_task_id.is_none() {
            if let Some(rid) = board.next_ready_task_id() {
                if let Some(t) = board.tasks.iter_mut().find(|t| t.id == rid) {
                    t.status = "in_progress".to_string();
                }
                board.active_task_id = Some(rid);
            }
        }
        self.save_tasks(&board)?;
        Ok(node)
    }

    pub fn activate_task(&self, task_id: &str) -> Result<TaskNode, String> {
        let mut board = self.load_tasks();
        let Some(pos) = board.tasks.iter().position(|t| t.id == task_id) else {
            return Err(format!("task '{}' not found", task_id));
        };
        if board.tasks[pos].status != "done" {
            board.tasks[pos].status = "in_progress".to_string();
        }
        let chosen = board.tasks[pos].clone();
        board.active_task_id = Some(chosen.id.clone());
        self.save_tasks(&board)?;
        Ok(chosen)
    }

    /// Read-only snapshot for TUI/status.json without mutating disk files.
    pub fn summary(&self) -> ContinuumSummary {
        if !self.is_initialized() {
            return ContinuumSummary::default();
        }
        let cfg = self.load_config();
        let anchor = self.load_anchor().unwrap_or(Anchor {
            project_name: "project".to_string(),
            goal: String::new(),
            acceptance_criteria: Vec::new(),
            global_invariants: Vec::new(),
        });
        let board = self.load_tasks();
        let active = self.load_active_records();
        let pkt_toks = fs::read_to_string(self.packet_path())
            .map(|s| estimate_tokens(&s))
            .unwrap_or(0);
        let vault_items = fs::read_dir(&self.vault.dir)
            .map(|rd| {
                rd.flatten()
                    .filter(|e| e.path().extension().and_then(|x| x.to_str()) == Some("json"))
                    .count()
            })
            .unwrap_or(0);
        ContinuumSummary {
            initialized: true,
            profile: cfg.profile,
            l0_tokens: anchor.l0_tokens(),
            l0_max_tokens: cfg.l0_max_tokens,
            invariants: anchor.global_invariants.len(),
            max_invariants: cfg.max_global_invariants,
            packet_tokens: pkt_toks,
            packet_budget: cfg.packet_max_tokens,
            tasks_done: board.tasks.iter().filter(|t| t.status == "done").count(),
            tasks_total: board.tasks.len(),
            active_task: board
                .active_task()
                .map(|t| format!("{} {}", t.id, truncate_chars(&t.title, 28)))
                .unwrap_or_default(),
            adrs: active.iter().filter(|r| r.kind == "decision").count(),
            facts: active.iter().filter(|r| r.kind == "fact").count(),
            dead_ends: active.iter().filter(|r| r.kind == "dead_end").count(),
            vault_items,
            episodes: board.episode_seq,
        }
    }

    pub fn summary_json(&self) -> Val {
        self.summary().to_json()
    }
}

// ---------------------------------------------------------------------------
// Hybrid Search (BM25 + 3-gram + path/glob scope matching)
// ---------------------------------------------------------------------------
fn glob_match(pat: &str, text: &str) -> bool {
    let p: Vec<char> = pat.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut star_t) = (None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi].eq_ignore_ascii_case(&t[ti])) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            pi += 1;
            star_t = ti;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_t += 1;
            ti = star_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

pub fn match_scope(record_scopes: &[String], query_paths: &[String]) -> bool {
    if query_paths.is_empty() {
        return false;
    }
    for rs_raw in record_scopes {
        let rs = normalize_rel_path(rs_raw).to_ascii_lowercase();
        if rs.is_empty() || rs == "*" {
            return true;
        }
        let rs_base = rs.rsplit('/').next().unwrap_or(&rs);
        for qp_raw in query_paths {
            let qp = normalize_rel_path(qp_raw).to_ascii_lowercase();
            if qp.is_empty() {
                continue;
            }
            let qp_base = qp.rsplit('/').next().unwrap_or(&qp);
            if rs == qp
                || qp.starts_with(&format!("{}/", rs))
                || rs.starts_with(&format!("{}/", qp))
            {
                return true;
            }
            if (rs.contains('*') || rs.contains('?'))
                && (glob_match(&rs, &qp) || glob_match(&rs, qp_base))
            {
                return true;
            }
            if !rs.contains('/') && rs_base == qp_base {
                return true;
            }
        }
    }
    false
}

fn tokenize(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_alphanumeric() || ch == '_' || ch == '-' || ch == '.' || ch == '/' {
            for lc in ch.to_lowercase() {
                cur.push(lc);
            }
        } else if !cur.is_empty() {
            if cur.chars().count() >= 2 {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.chars().count() >= 2 {
        out.push(cur);
    }
    out
}

fn trigrams(s: &str) -> BTreeSet<String> {
    let chars: Vec<char> = s
        .chars()
        .flat_map(|c| c.to_lowercase())
        .filter(|c| !c.is_whitespace())
        .collect();
    let mut out = BTreeSet::new();
    if chars.len() < 3 {
        if !chars.is_empty() {
            out.insert(chars.into_iter().collect());
        }
        return out;
    }
    for w in chars.windows(3) {
        out.insert(w.iter().collect());
    }
    out
}

pub fn bm25_score(query_terms: &[String], doc_text: &str, idf: &BTreeMap<String, f64>, avgdl: f64) -> f64 {
    if query_terms.is_empty() {
        return 0.0;
    }
    let toks = tokenize(doc_text);
    if toks.is_empty() {
        return 0.0;
    }
    let mut tf: BTreeMap<&str, usize> = BTreeMap::new();
    for t in &toks {
        *tf.entry(t.as_str()).or_insert(0) += 1;
    }
    let dl = toks.len() as f64;
    let k1 = 1.2;
    let b = 0.75;
    let mut score = 0.0;
    for qt in query_terms {
        if let Some(&f) = tf.get(qt.as_str()) {
            let f = f as f64;
            let w = idf.get(qt.as_str()).copied().unwrap_or(1.0);
            score += w * ((f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * (dl / avgdl.max(1.0)))));
        }
    }
    score
}

pub fn search_records<'a>(
    records: &'a [LedgerRecord],
    query: &str,
    paths: &[String],
    limit: usize,
) -> Vec<(f64, &'a LedgerRecord)> {
    if records.is_empty() {
        return Vec::new();
    }
    let q_terms = tokenize(query);
    let q_tri = trigrams(query);
    let docs: Vec<String> = records
        .iter()
        .map(|r| format!("{} {} {} {} {} {}", r.id, r.kind, r.scope_paths.join(" "), r.text, r.why, r.next_action))
        .collect();
    let n = docs.len() as f64;
    let avgdl = docs.iter().map(|d| tokenize(d).len() as f64).sum::<f64>() / n.max(1.0);
    let mut idf: BTreeMap<String, f64> = BTreeMap::new();
    for qt in &q_terms {
        let df = docs.iter().filter(|d| tokenize(d).iter().any(|t| t == qt)).count() as f64;
        idf.insert(qt.clone(), ((n - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.1));
    }
    let mut scored: Vec<(f64, &'a LedgerRecord)> = Vec::new();
    for (rec, doc) in records.iter().zip(docs.iter()) {
        let scope_hit = match_scope(&rec.scope_paths, paths);
        let bm = bm25_score(&q_terms, doc, &idf, avgdl);
        let tri = if q_tri.is_empty() {
            0.0
        } else {
            let dt = trigrams(doc);
            let inter = q_tri.intersection(&dt).count() as f64;
            if inter > 0.0 { inter / q_tri.len() as f64 } else { 0.0 }
        };
        let mut total = (if scope_hit { 4.0 } else { 0.0 }) + bm + tri * 2.0;
        if rec.kind == "dead_end" && (scope_hit || bm > 0.0 || tri > 0.25) {
            total += 1.5;
        }
        if total > 0.15 || (query.trim().is_empty() && paths.is_empty()) {
            scored.push((total, rec));
        }
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(limit.max(1));
    scored
}

pub fn search_vault_meta(metas: &[VaultRef], query: &str, limit: usize) -> Vec<(f64, VaultRef)> {
    let q_terms = tokenize(query);
    let q_tri = trigrams(query);
    if q_terms.is_empty() && q_tri.is_empty() {
        return metas.iter().take(limit).cloned().map(|m| (1.0, m)).collect();
    }
    let mut scored = Vec::new();
    for m in metas {
        let doc = format!("{} {} {}", m.id, m.source, m.headline);
        let dt = trigrams(&doc);
        let inter = q_tri.intersection(&dt).count() as f64;
        let tri = if q_tri.is_empty() { 0.0 } else { inter / q_tri.len() as f64 };
        let term_hits = q_terms
            .iter()
            .filter(|t| doc.to_ascii_lowercase().contains(t.as_str()))
            .count() as f64;
        let sc = term_hits * 1.5 + tri * 2.0;
        if sc > 0.2 {
            scored.push((sc, m.clone()));
        }
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    scored.truncate(limit.max(1));
    scored
}

// ---------------------------------------------------------------------------
// Non-Recursive Deterministic Depth-1 Packet Compiler
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct CompiledPacket {
    pub markdown: String,
    pub estimated_tokens: usize,
    pub included_ids: Vec<String>,
    pub dropped_count: usize,
    pub budget_tokens: usize,
}

fn render_roadmap_cursor(board: &TaskBoard) -> String {
    if board.tasks.is_empty() {
        return "(no tasks registered yet)\n".to_string();
    }
    let mut by_ms: BTreeMap<&str, Vec<&TaskNode>> = BTreeMap::new();
    for t in &board.tasks {
        by_ms.entry(t.milestone.as_str()).or_default().push(t);
    }
    let mut out = String::new();
    for (ms, list) in by_ms {
        let done_cnt = list.iter().filter(|t| t.status == "done").count();
        let active: Vec<&str> = list.iter().filter(|t| t.status == "in_progress").map(|t| t.id.as_str()).collect();
        let next_pending: Vec<&str> = list.iter().filter(|t| t.status == "pending").take(2).map(|t| t.id.as_str()).collect();
        let blocked_cnt = list.iter().filter(|t| t.status == "blocked").count();
        out.push_str(&format!("- {}: {}/{} done", ms, done_cnt, list.len()));
        if !active.is_empty() {
            out.push_str(&format!(" | active: {}", active.join(",")));
        }
        if !next_pending.is_empty() {
            out.push_str(&format!(" | next: {}", next_pending.join(",")));
        }
        if blocked_cnt > 0 {
            out.push_str(&format!(" | blocked: {}", blocked_cnt));
        }
        out.push('\n');
    }
    out
}

fn format_record_line(workspace: &Path, r: &LedgerRecord, max_chars: usize) -> String {
    let stale = check_staleness(workspace, r).tag();
    let ev = r.ev_id.as_deref().map(|e| format!(" [ev:{}]", e)).unwrap_or_default();
    let scope = if r.scope_paths.is_empty() { String::new() } else { format!(" ({})", r.scope_paths.join(",")) };
    let why = if r.why.is_empty() { String::new() } else { format!(" — {}", truncate_chars(&r.why, 80)) };
    format!("- {}{}: {}{}{}{}\n", r.id, scope, truncate_chars(&r.text, max_chars), why, ev, stale)
}

pub fn compile_packet(store: &ContinuumStore) -> Result<CompiledPacket, String> {
    store.ensure_initialized()?;
    let cfg = store.load_config();
    let anchor = store.load_anchor()?;
    let board = store.load_tasks();
    let _ = store.materialize_view()?;
    let active_records = store.load_active_records();
    let budget = cfg.packet_max_tokens;

    let mut md = String::new();
    let mut included_ids = Vec::new();
    let mut dropped_count = 0usize;

    // 1. Pinned L0 Anchor
    md.push_str("## [L0 Anchor — Pinned]\n");
    md.push_str(&anchor.render_l0());
    for inv in &anchor.global_invariants {
        included_ids.push(inv.id.clone());
    }

    // 2. Compact Roadmap Cursor
    let cursor_block = format!("\n## [Roadmap Cursor]\n{}", render_roadmap_cursor(&board));
    if estimate_tokens(&md) + estimate_tokens(&cursor_block) <= budget {
        md.push_str(&cursor_block);
    } else {
        dropped_count += 1;
    }

    // 3. Active Task Contract
    let active_task = board.active_task();
    let active_scopes: Vec<String> = active_task.map(|t| t.scope_paths.clone()).unwrap_or_default();
    if let Some(t) = active_task {
        let mut blk = format!("\n## [Active Task: {}]\n", t.id);
        blk.push_str(&format!("Title: {}\n", truncate_chars(&t.title, 120)));
        if !t.contract.is_empty() {
            blk.push_str(&format!("Contract: {}\n", truncate_chars(&t.contract, 320)));
        }
        if !t.scope_paths.is_empty() {
            blk.push_str(&format!("Scope: {}\n", t.scope_paths.join(", ")));
        }
        if let Some(ref vc) = t.verify_cmd {
            blk.push_str(&format!("Verify: `{}`\n", truncate_chars(vc, 140)));
        }
        if !t.depends_on.is_empty() {
            blk.push_str(&format!("DependsOn: {}\n", t.depends_on.join(", ")));
        }
        if estimate_tokens(&md) + estimate_tokens(&blk) <= budget {
            md.push_str(&blk);
            included_ids.push(t.id.clone());
        } else {
            dropped_count += 1;
        }
    }

    let trail_reserve = 180usize.min(budget / 6);

    // 4. Active Dead-Ends (highest priority — prevents repeated loops)
    let mut dead_ends: Vec<&LedgerRecord> = active_records.iter().filter(|r| r.kind == "dead_end").collect();
    dead_ends.sort_by(|a, b| {
        let am = !active_scopes.is_empty() && match_scope(&a.scope_paths, &active_scopes);
        let bm = !active_scopes.is_empty() && match_scope(&b.scope_paths, &active_scopes);
        bm.cmp(&am).then_with(|| b.id.cmp(&a.id))
    });
    if !dead_ends.is_empty() {
        let hdr = "\n## [Active Dead-Ends — DO NOT REPEAT]\n";
        let mut section = String::new();
        for de in dead_ends {
            let matches_active = active_scopes.is_empty()
                || de.scope_paths.is_empty()
                || de.scope_paths.iter().any(|s| s == "*")
                || match_scope(&de.scope_paths, &active_scopes);
            if !matches_active {
                continue;
            }
            let ln = format_record_line(&store.workspace, de, 160);
            let next_tok = estimate_tokens(&md) + estimate_tokens(hdr) + estimate_tokens(&section) + estimate_tokens(&ln);
            if next_tok + trail_reserve <= budget {
                section.push_str(&ln);
                included_ids.push(de.id.clone());
            } else {
                dropped_count += 1;
            }
        }
        if !section.is_empty() {
            md.push_str(hdr);
            md.push_str(&section);
        }
    }

    // 5. Scoped Decisions & Facts
    let mut scoped_df: Vec<&LedgerRecord> = active_records
        .iter()
        .filter(|r| matches!(r.kind.as_str(), "decision" | "fact"))
        .filter(|r| {
            if active_scopes.is_empty() {
                r.scope_paths.is_empty() || r.scope_paths.iter().any(|s| s == "*")
            } else {
                r.scope_paths.is_empty()
                    || r.scope_paths.iter().any(|s| s == "*")
                    || match_scope(&r.scope_paths, &active_scopes)
            }
        })
        .collect();
    scoped_df.sort_by(|a, b| {
        let ak = usize::from(a.kind != "decision");
        let bk = usize::from(b.kind != "decision");
        ak.cmp(&bk).then_with(|| b.id.cmp(&a.id))
    });
    if !scoped_df.is_empty() {
        let hdr = "\n## [Scoped Decisions & Facts]\n";
        let mut section = String::new();
        for rec in scoped_df {
            let ln = format_record_line(&store.workspace, rec, 150);
            let next_tok = estimate_tokens(&md) + estimate_tokens(hdr) + estimate_tokens(&section) + estimate_tokens(&ln);
            if next_tok + trail_reserve <= budget {
                section.push_str(&ln);
                included_ids.push(rec.id.clone());
            } else {
                dropped_count += 1;
            }
        }
        if !section.is_empty() {
            md.push_str(hdr);
            md.push_str(&section);
        }
    }

    // 6. Recent Handoffs (last 3 checkpoints only)
    let mut cps: Vec<&LedgerRecord> = active_records.iter().filter(|r| r.kind == "checkpoint").collect();
    cps.sort_by(|a, b| b.id.cmp(&a.id));
    if !cps.is_empty() {
        let hdr = "\n## [Recent Handoffs]\n";
        let mut section = String::new();
        for cp in cps.into_iter().take(3) {
            let tid = cp.task_id.as_deref().unwrap_or("-");
            let vtag = match cp.verify_ok {
                Some(true) => " [PASS]",
                Some(false) => " [FAIL]",
                None => "",
            };
            let ev = cp.ev_id.as_deref().map(|e| format!(" [ev:{}]", e)).unwrap_or_default();
            let nxt = if cp.next_action.is_empty() {
                String::new()
            } else {
                format!(" -> next: {}", truncate_chars(&cp.next_action, 90))
            };
            let ln = format!("- {} ({}){}: {}{}{}\n", cp.id, tid, vtag, truncate_chars(&cp.text, 120), ev, nxt);
            let next_tok = estimate_tokens(&md) + estimate_tokens(hdr) + estimate_tokens(&section) + estimate_tokens(&ln);
            if next_tok <= budget {
                section.push_str(&ln);
                included_ids.push(cp.id.clone());
            } else {
                dropped_count += 1;
            }
        }
        if !section.is_empty() {
            md.push_str(hdr);
            md.push_str(&section);
        }
    }

    let tokens = estimate_tokens(&md);
    atomic_write_str(&store.packet_path(), &md)?;
    Ok(CompiledPacket {
        markdown: md,
        estimated_tokens: tokens,
        included_ids,
        dropped_count,
        budget_tokens: budget,
    })
}

// ---------------------------------------------------------------------------
// Transcript WAL Archiver, Vault Pruning & KV-Prefix-Safe JIT Scope Alerts
// ---------------------------------------------------------------------------
fn extract_messages_array(root: &Val) -> Option<Vec<Val>> {
    if let Some(arr) = root.as_arr() {
        return Some(arr.to_vec());
    }
    if let Some(arr) = root.get("messages").and_then(|v| v.as_arr()) {
        return Some(arr.to_vec());
    }
    None
}

fn msg_text(m: &Val) -> String {
    if let Some(s) = m.get("content").and_then(|v| v.as_str()) {
        return s.to_string();
    }
    if let Some(parts) = m.get("content").and_then(|v| v.as_arr()) {
        let mut out = String::new();
        for p in parts {
            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(t);
            }
        }
        return out;
    }
    if let Some(parts) = m.get("parts").and_then(|v| v.as_arr()) {
        let mut out = String::new();
        for p in parts {
            if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(t);
            }
            if let Some(t) = p.get("state").and_then(|s| s.get("output")).and_then(|v| v.as_str()) {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(t);
            }
        }
        return out;
    }
    String::new()
}

fn is_tool_role(m: &Val) -> bool {
    matches!(m.get("role").and_then(|v| v.as_str()), Some("tool" | "function"))
}

fn looks_like_rel_path(tok: &str) -> bool {
    let t = tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '<' | '>'));
    if t.len() < 3 || t.len() > 140 || t.contains("://") {
        return false;
    }
    let has_slash = t.contains('/') || t.contains('\\');
    let has_ext = t
        .rsplit_once('.')
        .map(|(_, ext)| !ext.is_empty() && ext.len() <= 8 && ext.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or(false);
    (has_slash && has_ext)
        || (has_ext && !t.starts_with('.') && t.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')))
}

fn extract_paths_from_text(s: &str, out: &mut BTreeSet<String>) {
    for tok in s.split_whitespace() {
        let cleaned = tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | ',' | ';' | ':' | '(' | ')' | '[' | ']' | '{' | '}' | '<' | '>'));
        if looks_like_rel_path(cleaned) {
            out.insert(normalize_rel_path(cleaned));
        }
    }
}

fn extract_paths_from_messages(msgs: &[Val]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for m in msgs {
        extract_paths_from_text(&msg_text(m), &mut set);
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_arr()) {
            for tc in tcs {
                if let Some(arg_s) = tc.get("function").and_then(|f| f.get("arguments")).and_then(|v| v.as_str()) {
                    if let Ok(av) = json::parse(arg_s) {
                        for k in ["path", "file", "filePath", "file_path", "target"] {
                            if let Some(p) = av.get(k).and_then(|v| v.as_str()) {
                                set.insert(normalize_rel_path(p));
                            }
                        }
                    } else {
                        extract_paths_from_text(arg_s, &mut set);
                    }
                }
            }
        }
    }
    set.into_iter().take(24).collect()
}

fn build_tool_name_map(msgs: &[Val]) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for m in msgs {
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_arr()) {
            for tc in tcs {
                if let (Some(id), Some(name)) = (
                    tc.get("id").and_then(|v| v.as_str()),
                    tc.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()),
                ) {
                    map.insert(id.to_string(), name.to_string());
                }
            }
        }
    }
    map
}

pub fn scope_alert_for_paths(
    store: &ContinuumStore,
    paths: &[String],
    recent_context: &str,
) -> Option<String> {
    if paths.is_empty() || !store.is_initialized() {
        return None;
    }
    let norm_paths: Vec<String> = paths
        .iter()
        .map(|p| {
            let full = Path::new(p);
            if full.is_absolute() {
                full.strip_prefix(&store.workspace)
                    .map(|r| normalize_rel_path(&r.to_string_lossy()))
                    .unwrap_or_else(|_| normalize_rel_path(p))
            } else {
                normalize_rel_path(p)
            }
        })
        .filter(|p| !p.is_empty())
        .collect();
    if norm_paths.is_empty() {
        return None;
    }
    let active = store.load_active_records();
    let mut lines = Vec::new();
    for r in active.iter() {
        if !matches!(r.kind.as_str(), "dead_end" | "decision" | "fact") {
            continue;
        }
        if !match_scope(&r.scope_paths, &norm_paths) {
            continue;
        }
        if !recent_context.is_empty() && recent_context.contains(&r.id) {
            continue;
        }
        let stale = check_staleness(&store.workspace, r).tag();
        let icon = match r.kind.as_str() {
            "dead_end" => "WARN",
            "decision" => "ADR",
            _ => "FACT",
        };
        lines.push(format!("[{} {}] {}{}", icon, r.id, truncate_chars(&r.text, 120), stale));
        if lines.len() >= 4 {
            break;
        }
    }
    if lines.is_empty() {
        None
    } else {
        Some(format!(
            "\n---[Continuum Scope Alert: {}]---\n{}",
            truncate_chars(&norm_paths.join(", "), 80),
            lines.join("\n")
        ))
    }
}

pub fn build_tail_scope_alert(store: &ContinuumStore, recent_msgs: &[Val]) -> Option<String> {
    let paths = extract_paths_from_messages(recent_msgs);
    let mut seen = String::new();
    for m in recent_msgs {
        seen.push_str(&msg_text(m));
    }
    scope_alert_for_paths(store, &paths, &seen)
}

pub fn prune_messages_vec(
    store: &ContinuumStore,
    msgs: &mut [Val],
    keep_recent_override: Option<usize>,
    inject_alert: bool,
) -> Result<(usize, usize, bool), String> {
    store.ensure_initialized()?;
    let cfg = store.load_config();
    let keep_recent = keep_recent_override.unwrap_or(cfg.keep_recent_tools);
    let min_chars = cfg.mask_tool_min_chars;
    let id_to_name = build_tool_name_map(msgs);

    let tool_indices: Vec<usize> = msgs
        .iter()
        .enumerate()
        .filter(|(_, m)| is_tool_role(m))
        .map(|(i, _)| i)
        .collect();

    let mut vaulted_count = 0usize;
    let mut saved_chars = 0usize;
    if tool_indices.len() > keep_recent {
        let cutoff = tool_indices.len() - keep_recent;
        for &idx in &tool_indices[..cutoff] {
            let cid = msgs[idx].get("tool_call_id").and_then(|v| v.as_str()).unwrap_or("");
            let tname = id_to_name.get(cid).map(|s| s.as_str()).unwrap_or("tool");
            if tname.starts_with("ctm_") {
                continue;
            }
            let content = msg_text(&msgs[idx]);
            if content.len() < min_chars || content.starts_with("[ev:") {
                continue;
            }
            let vref = store.vault.put(tname, &content, None)?;
            let stub = vref.stub_line();
            saved_chars += content.len().saturating_sub(stub.len());
            if let Val::Obj(ref mut map) = msgs[idx] {
                map.insert("content".to_string(), jstr(stub));
            }
            vaulted_count += 1;
        }
    }

    let mut alert_injected = false;
    if inject_alert && !msgs.is_empty() {
        let tail_start = msgs.len().saturating_sub(4);
        if let Some(alert) = build_tail_scope_alert(store, &msgs[tail_start..]) {
            if let Some(&last_tool_idx) = tool_indices.last() {
                if let Val::Obj(ref mut map) = msgs[last_tool_idx] {
                    if let Some(existing) = map.get("content").and_then(|v| v.as_str()).map(str::to_string) {
                        if !existing.contains("---[Continuum Scope Alert:") {
                            map.insert("content".to_string(), jstr(format!("{}{}", existing, alert)));
                            alert_injected = true;
                        }
                    }
                }
            }
        }
    }
    Ok((vaulted_count, saved_chars, alert_injected))
}

pub fn prune_messages_json(
    store: &ContinuumStore,
    raw_json: &str,
    keep_recent_override: Option<usize>,
    inject_alert: bool,
) -> Result<Val, String> {
    let root = json::parse(raw_json)?;
    let keep = keep_recent_override.or_else(|| root.get("keep_recent").and_then(|v| v.as_usize()));
    let mut msgs = extract_messages_array(&root)
        .ok_or_else(|| "expected JSON array or {\"messages\": [...]}".to_string())?;
    let (vaulted_count, saved_chars, alert_injected) =
        prune_messages_vec(store, &mut msgs, keep, inject_alert)?;
    Ok(jobj(vec![
        ("vaulted_count", jnum(vaulted_count as f64)),
        ("saved_chars", jnum(saved_chars as f64)),
        ("alert_injected", jbool(alert_injected)),
        ("messages", Val::Arr(msgs)),
    ]))
}

/// WAL-first archive of raw transcript + deterministic delta checkpoint + Depth-1 recompile.
/// Never reads or feeds forward any previous summary message.
pub fn ingest_messages(
    store: &ContinuumStore,
    msgs: &[Val],
    reason: &str,
) -> Result<CompiledPacket, String> {
    store.ensure_initialized()?;
    let cfg = store.load_config();
    let ep_id = store.bump_episode_seq()?;

    fs::create_dir_all(store.episodes_dir()).map_err(|e| format!("mkdir episodes: {}", e))?;
    let ep_path = store.episodes_dir().join(format!("{}.jsonl", ep_id));
    let mut jsonl = String::new();
    for m in msgs {
        // Filter out synthetic prior compaction notices so archives stay clean raw turns.
        if m.get("content")
            .and_then(|v| v.as_str())
            .map(|s| s.starts_with("[Compacted Canonical Context") || s.starts_with("[Compacted Earlier Context]"))
            .unwrap_or(false)
        {
            continue;
        }
        jsonl.push_str(&m.to_json());
        jsonl.push('\n');
    }
    atomic_write_str(&ep_path, &jsonl)?;

    let id_to_name = build_tool_name_map(msgs);
    let mut vaulted_count = 0usize;
    let mut failure_evs: Vec<String> = Vec::new();
    for m in msgs {
        if is_tool_role(m) {
            let txt = msg_text(m);
            let cid = m.get("tool_call_id").and_then(|v| v.as_str()).unwrap_or("");
            let tname = id_to_name.get(cid).map(|s| s.as_str()).unwrap_or("tool");
            if txt.len() >= cfg.mask_tool_min_chars && !txt.starts_with("[ev:") {
                let vref = store.vault.put(tname, &txt, None)?;
                vaulted_count += 1;
                if vref.headline.contains("error")
                    || vref.headline.contains("Error")
                    || vref.headline.contains("FAIL")
                    || vref.headline.contains("panicked")
                {
                    failure_evs.push(vref.id);
                }
            }
        }
    }

    let touched = extract_paths_from_messages(msgs);
    let active_task_id = store.load_tasks().active_task().map(|t| t.id.clone());
    let summary_line = if failure_evs.is_empty() {
        format!("Archived {} messages ({}, {} vaulted) — reason={}", msgs.len(), ep_id, vaulted_count, reason)
    } else {
        format!(
            "Archived {} messages ({}, {} vaulted; failure evidence: {}) — reason={}",
            msgs.len(),
            ep_id,
            vaulted_count,
            failure_evs.iter().take(3).map(|e| format!("ev:{}", e)).collect::<Vec<_>>().join(", "),
            reason
        )
    };
    let _ = store.append_record(
        "checkpoint",
        &summary_line,
        "",
        Vec::new(),
        None,
        failure_evs.first().cloned(),
        active_task_id,
        "Continue active task using compiled canonical state; recall ev:<id> if raw details are needed.",
        None,
        None,
        touched.into_iter().take(12).collect(),
    )?;

    compile_packet(store)
}

pub fn ingest_transcript(store: &ContinuumStore, raw_json: &str, reason: &str) -> Result<Val, String> {
    let root = json::parse(raw_json)?;
    let msgs = extract_messages_array(&root).unwrap_or_default();
    let compiled = ingest_messages(store, &msgs, reason)?;
    let ep_num = store.load_tasks().episode_seq;
    Ok(jobj(vec![
        ("episode_id", jstr(format!("ep-{:04}", ep_num))),
        ("archived_messages", jnum(msgs.len() as f64)),
        ("packet_tokens", jnum(compiled.estimated_tokens as f64)),
        ("packet_budget", jnum(compiled.budget_tokens as f64)),
        ("included_ids", Val::Arr(compiled.included_ids.iter().map(|s| jstr(s)).collect())),
        ("summary", jstr(compiled.markdown)),
    ]))
}

// ---------------------------------------------------------------------------
// Ultra-Lean 5-Tool Definitions (`< 2,200 B` total JSON) & Stdio MCP Server
// ---------------------------------------------------------------------------
fn rpc_ok(id: &Val, result: Val) -> Val {
    jobj(vec![("jsonrpc", jstr("2.0")), ("id", id.clone()), ("result", result)])
}

fn rpc_err(id: &Val, code: i64, msg: &str) -> Val {
    jobj(vec![
        ("jsonrpc", jstr("2.0")),
        ("id", id.clone()),
        ("error", jobj(vec![("code", jnum(code as f64)), ("message", jstr(msg))])),
    ])
}

pub fn mcp_tools_list() -> Vec<Val> {
    let s = || jobj(vec![("type", jstr("string"))]);
    let b = || jobj(vec![("type", jstr("boolean"))]);
    let i = || jobj(vec![("type", jstr("integer"))]);
    let a = || jobj(vec![("type", jstr("array")), ("items", s())]);
    let tool = |name: &str, desc: &str, props: Vec<(&str, Val)>, req: &[&str]| {
        let mut schema = vec![
            ("type", jstr("object")),
            ("properties", Val::Obj(props.into_iter().map(|(k, v)| (k.to_string(), v)).collect())),
        ];
        if !req.is_empty() {
            schema.push(("required", Val::Arr(req.iter().map(|r| jstr(*r)).collect())));
        }
        jobj(vec![
            ("name", jstr(name)),
            ("description", jstr(desc)),
            ("inputSchema", jobj(schema)),
        ])
    };
    vec![
        tool(
            "ctm_status",
            "Get Continuum status/packet or init/activate a task.",
            vec![("action", s()), ("task_id", s()), ("goal", s()), ("profile", s())],
            &[],
        ),
        tool(
            "ctm_record",
            "Save invariant, decision, fact, dead_end, or task to ledger.",
            vec![
                ("kind", s()), ("text", s()), ("scope", a()), ("why", s()),
                ("supersedes", s()), ("ev_id", s()), ("task_id", s()),
                ("title", s()), ("verify_cmd", s()), ("depends_on", a()),
            ],
            &["kind", "text"],
        ),
        tool(
            "ctm_scope",
            "Get active dead-ends, ADRs, and facts for file paths.",
            vec![("paths", a()), ("query", s())],
            &["paths"],
        ),
        tool(
            "ctm_recall",
            "Recall vaulted lines by ev_id or search ledger/vault.",
            vec![("ev_id", s()), ("lines", s()), ("pattern", s()), ("query", s()), ("limit", i())],
            &[],
        ),
        tool(
            "ctm_checkpoint",
            "Verify gate, log handoff, advance DAG, recompile packet.",
            vec![("task_id", s()), ("summary", s()), ("next", s()), ("done", b())],
            &["summary"],
        ),
    ]
}

/// Convert the 5 ultra-lean Continuum tools into OpenAI `{"type":"function","function":...}` format.
pub fn continuum_openai_tool_schemas(include_mutating: bool) -> Vec<Val> {
    mcp_tools_list()
        .into_iter()
        .filter(|t| {
            let name = t.get("name").and_then(|v| v.as_str()).unwrap_or("");
            include_mutating || matches!(name, "ctm_status" | "ctm_scope" | "ctm_recall")
        })
        .map(|t| {
            let name = t.get("name").cloned().unwrap_or(Val::Null);
            let desc = t.get("description").cloned().unwrap_or(Val::Null);
            let params = t.get("inputSchema").cloned().unwrap_or(Val::Null);
            jobj(vec![
                ("type", jstr("function")),
                ("function", jobj(vec![("name", name), ("description", desc), ("parameters", params)])),
            ])
        })
        .collect()
}

pub fn tools_list_byte_len() -> (usize, usize) {
    let payload = jobj(vec![("tools", Val::Arr(mcp_tools_list()))]).to_json();
    (payload.len(), estimate_tokens(&payload))
}

pub fn run_verify_cmd(workspace: &Path, cmd: &str) -> (i32, String) {
    #[cfg(windows)]
    let mut c = {
        use std::os::windows::process::CommandExt;
        let mut x = headless_command("cmd.exe");
        x.raw_arg(format!("/S /C \"{}\"", cmd));
        x
    };
    #[cfg(not(windows))]
    let mut c = {
        let mut x = headless_command("sh");
        x.args(["-c", cmd]);
        x
    };
    c.current_dir(workspace).stdout(Stdio::piped()).stderr(Stdio::piped());
    match c.output() {
        Ok(out) => {
            let code = out.status.code().unwrap_or(-1);
            let mut combined = String::new();
            let so = String::from_utf8_lossy(&out.stdout);
            let se = String::from_utf8_lossy(&out.stderr);
            if !so.is_empty() {
                combined.push_str(&so);
            }
            if !se.is_empty() {
                if !combined.is_empty() && !combined.ends_with('\n') {
                    combined.push('\n');
                }
                combined.push_str(&se);
            }
            (code, redact_secrets(&combined))
        }
        Err(e) => (-1, format!("failed to spawn verify_cmd '{}': {}", cmd, e)),
    }
}

pub fn exec_ctm_tool(store: &ContinuumStore, name: &str, args: &Val) -> Result<String, String> {
    let arr_str = |k: &str| -> Vec<String> {
        args.get(k)
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
            .unwrap_or_default()
    };
    match name {
        "ctm_status" => {
            let action = args.get("action").and_then(|v| v.as_str()).unwrap_or("view");
            match action {
                "init" => {
                    let goal = args.get("goal").and_then(|v| v.as_str()).unwrap_or("Long-horizon project");
                    let profile = args.get("profile").and_then(|v| v.as_str()).unwrap_or("auto");
                    store.init(goal, profile, None)?;
                    let pkt = compile_packet(store)?;
                    Ok(format!(
                        "initialized .continuum/ (profile={}, packet={} / {} tok)\n\n{}",
                        profile, pkt.estimated_tokens, pkt.budget_tokens, pkt.markdown
                    ))
                }
                "activate" => {
                    let tid = args
                        .get("task_id")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| "ctm_status(action=\"activate\") requires task_id".to_string())?;
                    let t = store.activate_task(tid)?;
                    let pkt = compile_packet(store)?;
                    Ok(format!(
                        "activated {} ({}) — packet={} / {} tok\n\n{}",
                        t.id, t.title, pkt.estimated_tokens, pkt.budget_tokens, pkt.markdown
                    ))
                }
                "packet" => compile_packet(store).map(|p| p.markdown),
                _ => {
                    if !store.is_initialized() {
                        return Ok("Continuum not initialized in this workspace. Call ctm_status(action=\"init\", goal=\"...\") or run `ferrum ctm init`.".to_string());
                    }
                    let cfg = store.load_config();
                    let anchor = store.load_anchor()?;
                    let board = store.load_tasks();
                    let active = store.load_active_records();
                    let done_n = board.tasks.iter().filter(|t| t.status == "done").count();
                    let cur = board
                        .active_task()
                        .map(|t| format!("{} ({})", t.id, t.title))
                        .unwrap_or_else(|| "none".to_string());
                    let pkt = compile_packet(store)?;
                    let de_n = active.iter().filter(|r| r.kind == "dead_end").count();
                    let adr_n = active.iter().filter(|r| r.kind == "decision").count();
                    let fact_n = active.iter().filter(|r| r.kind == "fact").count();
                    Ok(format!(
                        "profile={} | L0={}/{} tok ({}/{} inv) | packet={}/{} tok | tasks={}/{} done | active={} | ledger: {} ADR, {} fact, {} dead_end | vault={} items\n\n{}",
                        cfg.profile, anchor.l0_tokens(), cfg.l0_max_tokens,
                        anchor.global_invariants.len(), cfg.max_global_invariants,
                        pkt.estimated_tokens, pkt.budget_tokens,
                        done_n, board.tasks.len(), cur,
                        adr_n, fact_n, de_n, store.vault.list_meta().len(), pkt.markdown
                    ))
                }
            }
        }
        "ctm_record" => {
            store.ensure_initialized()?;
            let kind = args.get("kind").and_then(|v| v.as_str()).unwrap_or("").trim().to_ascii_lowercase();
            let text = args.get("text").and_then(|v| v.as_str()).unwrap_or("").trim();
            if text.is_empty() {
                return Err("ctm_record requires non-empty 'text'".to_string());
            }
            let scope = arr_str("scope");
            let why = args.get("why").and_then(|v| v.as_str()).unwrap_or("");
            let supersedes = args.get("supersedes").and_then(|v| v.as_str()).map(str::to_string);
            let ev_id = args.get("ev_id").and_then(|v| v.as_str()).map(str::to_string);

            match kind.as_str() {
                "invariant" => {
                    if !scope.is_empty() && !scope.iter().all(|s| s == "*") {
                        let rec = store.append_record("decision", text, why, scope, supersedes, ev_id, None, "", None, None, Vec::new())?;
                        let _ = compile_packet(store)?;
                        return Ok(format!("stored path-scoped rule in L2 as {} (0 L0 tokens used)", rec.id));
                    }
                    let inv = store.add_or_replace_invariant(text, supersedes.as_deref())?;
                    let anchor = store.load_anchor()?;
                    let cfg = store.load_config();
                    let _ = compile_packet(store)?;
                    Ok(format!(
                        "saved {} (L0: {}/{} tok, {}/{} inv)",
                        inv.id, anchor.l0_tokens(), cfg.l0_max_tokens,
                        anchor.global_invariants.len(), cfg.max_global_invariants
                    ))
                }
                "task" => {
                    let tid = args.get("task_id").and_then(|v| v.as_str());
                    let title = args.get("title").and_then(|v| v.as_str()).unwrap_or(text);
                    let verify_cmd = args.get("verify_cmd").and_then(|v| v.as_str()).map(str::to_string);
                    let depends_on = arr_str("depends_on");
                    let t = store.add_or_update_task(tid, "M1", title, text, scope, depends_on, verify_cmd)?;
                    let _ = compile_packet(store)?;
                    Ok(format!("saved task {} ({}, status={})", t.id, t.title, t.status))
                }
                "decision" | "fact" | "dead_end" => {
                    let rec = store.append_record(
                        &kind, text, why, scope, supersedes, ev_id,
                        store.load_tasks().active_task().map(|t| t.id.clone()),
                        "", None, None, Vec::new(),
                    )?;
                    let _ = compile_packet(store)?;
                    Ok(format!(
                        "recorded {} ({}, scope={}, hashed_files={})",
                        rec.id, rec.kind,
                        if rec.scope_paths.is_empty() { "*".to_string() } else { rec.scope_paths.join(",") },
                        rec.file_hashes.len()
                    ))
                }
                other => Err(format!("unknown kind '{}' (expected invariant|decision|fact|dead_end|task)", other)),
            }
        }
        "ctm_scope" => {
            store.ensure_initialized()?;
            let paths = arr_str("paths");
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let active = store.load_active_records();
            let mut matched: Vec<&LedgerRecord> = active
                .iter()
                .filter(|r| matches!(r.kind.as_str(), "dead_end" | "decision" | "fact") && match_scope(&r.scope_paths, &paths))
                .collect();
            if matched.is_empty() && !query.trim().is_empty() {
                for (_, r) in search_records(&active, query, &paths, 8) {
                    if matches!(r.kind.as_str(), "dead_end" | "decision" | "fact") {
                        matched.push(r);
                    }
                }
            }
            if matched.is_empty() {
                return Ok(format!("(no scoped Dead-Ends, ADRs, or Facts for [{}])", paths.join(", ")));
            }
            matched.sort_by_key(|r| match r.kind.as_str() { "dead_end" => 0, "decision" => 1, _ => 2 });
            let mut out = format!("Scope [{}]:\n", paths.join(", "));
            for r in matched.into_iter().take(12) {
                let stale = check_staleness(&store.workspace, r).tag();
                let ev = r.ev_id.as_deref().map(|e| format!(" [ev:{}]", e)).unwrap_or_default();
                let why = if r.why.is_empty() { String::new() } else { format!(" — {}", r.why) };
                out.push_str(&format!("- {} [{}]: {}{}{}{}\n", r.id, r.kind, r.text, why, ev, stale));
            }
            Ok(out.trim_end().to_string())
        }
        "ctm_recall" => {
            store.ensure_initialized()?;
            let limit = args.get("limit").and_then(|v| v.as_usize()).unwrap_or(8).clamp(1, 20);
            if let Some(ev_id) = args.get("ev_id").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
                let range = args.get("lines").and_then(|v| v.as_str()).and_then(parse_line_range);
                let pat = args.get("pattern").and_then(|v| v.as_str());
                return store.vault.recall(ev_id, range, pat, 6000);
            }
            let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
            let all = store.load_all_records();
            let rec_hits = search_records(&all, query, &[], limit);
            let vault_hits = search_vault_meta(&store.vault.list_meta(), query, limit.min(5));
            if rec_hits.is_empty() && vault_hits.is_empty() {
                return Ok("(no matching ledger records or vault evidence)".to_string());
            }
            let mut out = String::new();
            if !rec_hits.is_empty() {
                out.push_str("Ledger hits:\n");
                for (sc, r) in rec_hits {
                    let st = if r.status == "superseded" { " [SUPERSEDED]" } else { "" };
                    let stale = check_staleness(&store.workspace, r).tag();
                    let ev = r.ev_id.as_deref().map(|e| format!(" [ev:{}]", e)).unwrap_or_default();
                    out.push_str(&format!("- ({:.2}) {} [{}]{}: {}{}{}\n", sc, r.id, r.kind, st, truncate_chars(&r.text, 140), ev, stale));
                }
            }
            if !vault_hits.is_empty() {
                out.push_str("Vault hits:\n");
                for (_, m) in vault_hits {
                    out.push_str(&format!("- {}\n", m.stub_line()));
                }
            }
            Ok(out.trim_end().to_string())
        }
        "ctm_checkpoint" => {
            store.ensure_initialized()?;
            let summary = args.get("summary").and_then(|v| v.as_str()).unwrap_or("").trim();
            if summary.is_empty() {
                return Err("ctm_checkpoint requires non-empty 'summary'".to_string());
            }
            let next_act = args.get("next").and_then(|v| v.as_str()).unwrap_or("");
            let done = args.get("done").and_then(|v| v.as_bool()).unwrap_or(false);
            let mut board = store.load_tasks();
            let tid = args
                .get("task_id")
                .and_then(|v| v.as_str())
                .filter(|s| !s.trim().is_empty())
                .map(str::to_string)
                .or_else(|| board.active_task().map(|t| t.id.clone()));

            let mut verify_cmd = None;
            let mut verify_ok = None;
            let mut verify_ev_id = None;
            if let Some(ref task_id) = tid {
                if let Some(t) = board.tasks.iter().find(|x| &x.id == task_id) {
                    if done {
                        if let Some(ref vc) = t.verify_cmd {
                            verify_cmd = Some(vc.clone());
                            let (code, output) = run_verify_cmd(&store.workspace, vc);
                            let vref = store.vault.put(&format!("verify:{}", task_id), &output, Some(code))?;
                            verify_ev_id = Some(vref.id.clone());
                            verify_ok = Some(code == 0);
                            if code != 0 {
                                let _ = store.append_record(
                                    "checkpoint",
                                    &format!("Verify FAILED for {}: {}", task_id, summary),
                                    &format!("verify_cmd exit={}", code),
                                    t.scope_paths.clone(),
                                    None,
                                    Some(vref.id.clone()),
                                    Some(task_id.clone()),
                                    "Fix failure or record dead_end via ctm_record, then re-run ctm_checkpoint(done=true).",
                                    verify_cmd,
                                    Some(false),
                                    Vec::new(),
                                )?;
                                return Err(format!(
                                    "Verification gate FAILED for {} (exit={}): `{}`\nEvidence: {}\nTask remains in_progress. Fix the issue (or record a dead_end) and retry ctm_checkpoint(done=true).",
                                    task_id, code, vc, vref.stub_line()
                                ));
                            }
                        }
                    }
                }
            }

            let mut next_activated = None::<String>;
            if let Some(ref task_id) = tid {
                if let Some(pos) = board.tasks.iter().position(|x| &x.id == task_id) {
                    board.tasks[pos].summary = Some(truncate_chars(summary, 200));
                    if verify_ev_id.is_some() {
                        board.tasks[pos].last_verify_ev = verify_ev_id.clone();
                    }
                    if done {
                        board.tasks[pos].status = "done".to_string();
                        if board.active_task_id.as_deref() == Some(task_id.as_str()) {
                            board.active_task_id = None;
                        }
                        if let Some(nxt_id) = board.next_ready_task_id() {
                            if let Some(nt) = board.tasks.iter_mut().find(|x| x.id == nxt_id) {
                                nt.status = "in_progress".to_string();
                            }
                            board.active_task_id = Some(nxt_id.clone());
                            next_activated = Some(nxt_id);
                        }
                    }
                    store.save_tasks(&board)?;
                }
            }

            let next_str = if next_act.is_empty() {
                next_activated
                    .as_deref()
                    .map(|n| format!("Start clean-room episode for {}", n))
                    .unwrap_or_default()
            } else {
                next_act.to_string()
            };
            let cp = store.append_record(
                "checkpoint", summary, "", Vec::new(), None, verify_ev_id.clone(),
                tid.clone(), &next_str, verify_cmd, verify_ok, Vec::new(),
            )?;
            let pkt = compile_packet(store)?;
            let vnote = verify_ev_id.as_deref().map(|e| format!(" | verify=PASS [ev:{}]", e)).unwrap_or_default();
            let anote = next_activated.as_deref().map(|n| format!(" | next_active={}", n)).unwrap_or_default();
            Ok(format!(
                "checkpoint {} saved (task={}, done={}{}{} | packet={}/{} tok)\n\n{}",
                cp.id, tid.as_deref().unwrap_or("-"), done, vnote, anote,
                pkt.estimated_tokens, pkt.budget_tokens, pkt.markdown
            ))
        }
        other => Err(format!("unknown tool: {}", other)),
    }
}

pub fn handle_mcp_rpc(store: &ContinuumStore, req: &Val) -> Option<Val> {
    let method = req.get("method").and_then(|x| x.as_str()).unwrap_or("");
    let id = req.get("id").cloned()?;
    let params = req.get("params").cloned().unwrap_or(Val::Null);
    let resp = match method {
        "initialize" => {
            let pv = params.get("protocolVersion").and_then(|x| x.as_str()).unwrap_or("2024-11-05");
            rpc_ok(
                &id,
                jobj(vec![
                    ("protocolVersion", jstr(pv)),
                    ("capabilities", jobj(vec![("tools", jobj(vec![]))])),
                    ("serverInfo", jobj(vec![("name", jstr("ferrum-continuum")), ("version", jstr(crate::FERRUM_VERSION))])),
                ]),
            )
        }
        "ping" => rpc_ok(&id, jobj(vec![])),
        "tools/list" => rpc_ok(&id, jobj(vec![("tools", Val::Arr(mcp_tools_list()))])),
        "tools/call" => {
            let name = params.get("name").and_then(|x| x.as_str()).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or(Val::Null);
            match exec_ctm_tool(store, name, &args) {
                Ok(txt) => rpc_ok(
                    &id,
                    jobj(vec![
                        ("content", Val::Arr(vec![jobj(vec![("type", jstr("text")), ("text", jstr(txt))])])),
                        ("isError", jbool(false)),
                    ]),
                ),
                Err(e) => rpc_ok(
                    &id,
                    jobj(vec![
                        ("content", Val::Arr(vec![jobj(vec![("type", jstr("text")), ("text", jstr(e))])])),
                        ("isError", jbool(true)),
                    ]),
                ),
            }
        }
        other => rpc_err(&id, -32601, &format!("method not found: {}", other)),
    };
    Some(resp)
}

pub fn serve_mcp_stdio(store: &ContinuumStore) -> i32 {
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut reader = std::io::BufReader::new(stdin.lock());
    let mut line = String::new();
    loop {
        line.clear();
        let Ok(n) = reader.read_line(&mut line) else { break };
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (body, framed) = if trimmed.to_ascii_lowercase().starts_with("content-length:") {
            let mut content_len = trimmed
                .split_once(':')
                .and_then(|(_, v)| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            loop {
                line.clear();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    return 0;
                }
                let t = line.trim();
                if t.is_empty() {
                    break;
                }
                if t.to_ascii_lowercase().starts_with("content-length:") {
                    if let Some((_, v)) = t.split_once(':') {
                        if let Ok(cl) = v.trim().parse::<usize>() {
                            content_len = cl;
                        }
                    }
                }
            }
            let mut buf = vec![0u8; content_len];
            if reader.read_exact(&mut buf).is_err() {
                break;
            }
            (String::from_utf8_lossy(&buf).into_owned(), true)
        } else {
            (trimmed.to_string(), false)
        };
        let resp = match json::parse(&body) {
            Ok(v) => handle_mcp_rpc(store, &v),
            Err(e) => Some(rpc_err(&Val::Null, -32700, &format!("parse error: {}", e))),
        };
        if let Some(r) = resp {
            let out_s = r.to_json();
            let mut out = stdout.lock();
            if framed {
                let _ = write!(out, "Content-Length: {}\r\n\r\n{}", out_s.len(), out_s);
            } else {
                let _ = writeln!(out, "{}", out_s);
            }
            let _ = out.flush();
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Clean-Room Episode Runner (`ferrum continuum run`)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct RunOptions {
    pub api_base: Option<String>,
    pub model: Option<String>,
    pub api_key: Option<String>,
    pub max_tasks: usize,
    pub max_turns: usize,
    pub max_retries: usize,
    pub dry_run: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            api_base: None,
            model: None,
            api_key: None,
            max_tasks: 20,
            max_turns: 24,
            max_retries: 2,
            dry_run: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EpisodeStats {
    pub task_id: String,
    pub attempt: usize,
    pub start_prompt_tokens: usize,
    pub peak_prompt_tokens: usize,
    pub turns: usize,
    pub recompiles: usize,
    pub verified: bool,
}

fn runner_tools_json() -> Val {
    let s = || jobj(vec![("type", jstr("string"))]);
    let b = || jobj(vec![("type", jstr("boolean"))]);
    let a = || jobj(vec![("type", jstr("array")), ("items", s())]);
    let i = || jobj(vec![("type", jstr("integer"))]);
    let fn_tool = |name: &str, desc: &str, props: Vec<(&str, Val)>, req: &[&str]| {
        let mut params = vec![
            ("type", jstr("object")),
            ("properties", Val::Obj(props.into_iter().map(|(k, v)| (k.to_string(), v)).collect())),
        ];
        if !req.is_empty() {
            params.push(("required", Val::Arr(req.iter().map(|r| jstr(*r)).collect())));
        }
        jobj(vec![
            ("type", jstr("function")),
            ("function", jobj(vec![("name", jstr(name)), ("description", jstr(desc)), ("parameters", jobj(params))])),
        ])
    };
    Val::Arr(vec![
        fn_tool("read_file", "Read text file lines.", vec![("path", s()), ("start", i()), ("end", i())], &["path"]),
        fn_tool("write_file", "Write full file content.", vec![("path", s()), ("content", s())], &["path", "content"]),
        fn_tool("replace_in_file", "Replace exact substring in file.", vec![("path", s()), ("old", s()), ("new", s())], &["path", "old", "new"]),
        fn_tool("run_cmd", "Run shell command in workspace.", vec![("cmd", s())], &["cmd"]),
        fn_tool("ctm_scope", "Get active ADRs, facts, and dead-ends for paths.", vec![("paths", a()), ("query", s())], &["paths"]),
        fn_tool("ctm_record", "Save decision/fact/dead_end/invariant/task.", vec![("kind", s()), ("text", s()), ("scope", a()), ("why", s()), ("supersedes", s())], &["kind", "text"]),
        fn_tool("ctm_recall", "Recall vaulted evidence by ev_id or search.", vec![("ev_id", s()), ("lines", s()), ("pattern", s()), ("query", s())], &[]),
        fn_tool("ctm_checkpoint", "Finish or hand off task; runs verify_cmd if done=true.", vec![("task_id", s()), ("summary", s()), ("next", s()), ("done", b())], &["summary"]),
    ])
}

fn resolve_ws_path(workspace: &Path, rel: &str) -> Result<PathBuf, String> {
    let p = Path::new(rel);
    if p.is_absolute() {
        return Ok(p.to_path_buf());
    }
    let norm = rel.replace('\\', "/");
    if norm.split('/').any(|seg| seg == "..") {
        return Err(format!("path traversal rejected: {}", rel));
    }
    Ok(workspace.join(norm))
}

fn exec_runner_tool(store: &ContinuumStore, name: &str, args: &Val) -> (String, bool) {
    match name {
        "read_file" => {
            let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let full = match resolve_ws_path(&store.workspace, rel) {
                Ok(p) => p,
                Err(e) => return (e, false),
            };
            let Ok(raw) = fs::read_to_string(&full) else {
                return (format!("error: cannot read '{}'", rel), false);
            };
            let lines: Vec<&str> = raw.lines().collect();
            let start = args.get("start").and_then(|v| v.as_usize()).unwrap_or(1).max(1).saturating_sub(1);
            let end = args.get("end").and_then(|v| v.as_usize()).unwrap_or(lines.len().min(start + 200)).min(lines.len());
            let mut out = format!("[file:{} | {} lines]\n", rel, lines.len());
            for (i, ln) in lines.iter().enumerate().take(end).skip(start) {
                out.push_str(&format!("{:>4}: {}\n", i + 1, ln));
                if out.len() > 8000 {
                    out.push_str("... (truncated; pass start/end)\n");
                    break;
                }
            }
            (out, false)
        }
        "write_file" => {
            let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
            let full = match resolve_ws_path(&store.workspace, rel) {
                Ok(p) => p,
                Err(e) => return (e, false),
            };
            match atomic_write_str(&full, content) {
                Ok(()) => (format!("wrote '{}' ({} bytes)", rel, content.len()), false),
                Err(e) => (format!("error: {}", e), false),
            }
        }
        "replace_in_file" => {
            let rel = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
            let old = args.get("old").and_then(|v| v.as_str()).unwrap_or("");
            let new = args.get("new").and_then(|v| v.as_str()).unwrap_or("");
            let full = match resolve_ws_path(&store.workspace, rel) {
                Ok(p) => p,
                Err(e) => return (e, false),
            };
            let Ok(raw) = fs::read_to_string(&full) else {
                return (format!("error: cannot read '{}'", rel), false);
            };
            if old.is_empty() || !raw.contains(old) {
                return (format!("error: target string not found in '{}'", rel), false);
            }
            let updated = raw.replacen(old, new, 1);
            match atomic_write_str(&full, &updated) {
                Ok(()) => (format!("replaced 1 occurrence in '{}'", rel), false),
                Err(e) => (format!("error: {}", e), false),
            }
        }
        "run_cmd" => {
            let cmd = args.get("cmd").and_then(|v| v.as_str()).unwrap_or("");
            if cmd.trim().is_empty() {
                return ("error: empty cmd".to_string(), false);
            }
            let (code, output) = run_verify_cmd(&store.workspace, cmd);
            if output.len() > 2400 {
                if let Ok(vref) = store.vault.put(&format!("cmd:{}", truncate_chars(cmd, 24)), &output, Some(code)) {
                    let tail = truncate_chars(&output, 1600);
                    return (format!("exit={}\n{}\n{}", code, tail, vref.stub_line()), false);
                }
            }
            (format!("exit={}\n{}", code, output), false)
        }
        "ctm_scope" | "ctm_record" | "ctm_recall" | "ctm_checkpoint" => {
            let is_done = name == "ctm_checkpoint" && args.get("done").and_then(|v| v.as_bool()).unwrap_or(false);
            match exec_ctm_tool(store, name, args) {
                Ok(out) => (out, is_done),
                Err(e) => (format!("error: {}", e), false),
            }
        }
        other => (format!("error: unknown tool '{}'", other), false),
    }
}

fn estimate_messages_tokens(msgs: &[Val]) -> usize {
    msgs.iter().map(|m| estimate_tokens(&m.to_json())).sum()
}

pub fn run_episode_ferrum(
    store: &ContinuumStore,
    task_id: &str,
    attempt: usize,
    opts: &RunOptions,
    inprocess: Option<&Arc<crate::server::ServerState>>,
) -> Result<EpisodeStats, String> {
    let cfg = store.load_config();
    let api_base = opts.api_base.as_deref().unwrap_or(&cfg.ferrum_api_base).trim_end_matches('/').to_string();
    let model = opts.model.as_deref().unwrap_or(&cfg.ferrum_model).to_string();
    let url = format!("{}/chat/completions", api_base);
    let mut headers = vec![("Content-Type".to_string(), "application/json".to_string())];
    if let Some(ref k) = opts.api_key {
        if !k.trim().is_empty() {
            headers.push(("Authorization".to_string(), format!("Bearer {}", k.trim())));
        }
    } else if let Ok(k) = std::env::var("FERRUM_API_KEY") {
        if !k.trim().is_empty() {
            headers.push(("Authorization".to_string(), format!("Bearer {}", k.trim())));
        }
    }

    let pkt = compile_packet(store)?;
    let sys_prompt = "You are Ferrum Continuum Runner, a focused engineering agent operating inside a clean-room short-context episode.\n\
        Rules:\n\
        1. Read the compiled packet carefully; NEVER repeat any listed Dead-End.\n\
        2. Use read_file, write_file, replace_in_file, run_cmd to solve ONLY the Active Task.\n\
        3. Use ctm_record for failed attempts (kind=dead_end) or durable decisions/facts.\n\
        4. Call ctm_checkpoint(task_id, summary, done=true) once the task passes its verify command.";

    let tools = runner_tools_json();
    let tools_toks = estimate_tokens(&tools.to_json());
    let mut messages = vec![
        jobj(vec![("role", jstr("system")), ("content", jstr(sys_prompt))]),
        jobj(vec![("role", jstr("user")), ("content", jstr(format!("Active Episode for task {} (attempt {}).\n\n{}", task_id, attempt, pkt.markdown)))]),
    ];
    let start_prompt_tokens = estimate_messages_tokens(&messages) + tools_toks;
    let mut peak_prompt_tokens = start_prompt_tokens;
    let mut recompiles = 0usize;
    let mut turns_done = 0usize;
    let mut checkpoint_done = false;

    for turn in 0..opts.max_turns {
        turns_done = turn + 1;
        let est = estimate_messages_tokens(&messages) + tools_toks;
        if est > peak_prompt_tokens {
            peak_prompt_tokens = est;
        }
        if est >= cfg.mask_watermark_tokens {
            let _ = prune_messages_vec(store, &mut messages, Some(cfg.keep_recent_tools), true);
        }
        if estimate_messages_tokens(&messages) + tools_toks >= cfg.recompile_watermark_tokens {
            if let Ok(fresh) = ingest_messages(store, &messages, "mid-episode-watermark") {
                let tail_keep = messages.len().saturating_sub(2);
                let mut rebuilt = vec![
                    messages[0].clone(),
                    jobj(vec![("role", jstr("user")), ("content", jstr(format!("Recompiled canonical state (Depth-1):\n\n{}", fresh.markdown)))]),
                ];
                let mut idx = tail_keep.max(2);
                while idx < messages.len() && messages[idx].get("role").and_then(|v| v.as_str()) == Some("tool") {
                    idx += 1;
                }
                if idx < messages.len() {
                    rebuilt.extend_from_slice(&messages[idx..]);
                }
                messages = rebuilt;
                recompiles += 1;
            }
        }

        let req = jobj(vec![
            ("model", jstr(&model)),
            ("messages", Val::Arr(messages.clone())),
            ("tools", tools.clone()),
            ("temperature", jnum(0.2)),
            ("max_tokens", jnum(2048.0)),
            ("reasoning_effort", jstr("high")),
        ]);
        let resp = if let Some(st) = inprocess {
            crate::server::complete_chat_value(st, &req, true)
                .map_err(|(code, msg)| format!("HTTP {}: {}", code, msg))?
        } else {
            let body = req.to_json();
            let r = http_request("POST", &url, &headers, Some(body.as_bytes()), 180)?;
            let txt = String::from_utf8_lossy(&r.body);
            if r.status >= 400 {
                return Err(format!("LLM HTTP {}: {}", r.status, truncate_chars(&txt, 300)));
            }
            json::parse(&txt).map_err(|e| format!("invalid JSON: {}", e))?
        };
        let msg = resp
            .get("choices")
            .and_then(|c| c.as_arr())
            .and_then(|a| a.first())
            .and_then(|x| x.get("message"))
            .ok_or_else(|| format!("malformed LLM response: {}", truncate_chars(&resp.to_json(), 240)))?;

        let content = msg.get("content").and_then(|v| v.as_str()).unwrap_or("");
        let tool_calls = msg.get("tool_calls").and_then(|v| v.as_arr()).map(|a| a.to_vec()).unwrap_or_default();

        let mut amap = BTreeMap::new();
        amap.insert("role".to_string(), jstr("assistant"));
        amap.insert("content".to_string(), jstr(content));
        if !tool_calls.is_empty() {
            amap.insert("tool_calls".to_string(), Val::Arr(tool_calls.clone()));
        }
        messages.push(Val::Obj(amap));
        if tool_calls.is_empty() {
            break;
        }
        for tc in &tool_calls {
            let cid = tc.get("id").and_then(|v| v.as_str()).unwrap_or("call_0");
            let fname = tc.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()).unwrap_or("");
            let arg_raw = tc.get("function").and_then(|f| f.get("arguments"));
            let arg_val = match arg_raw {
                Some(Val::Str(s)) => json::parse(s).unwrap_or(Val::Obj(BTreeMap::new())),
                Some(Val::Obj(_)) => arg_raw.cloned().unwrap(),
                _ => Val::Obj(BTreeMap::new()),
            };
            let (out, done_hit) = exec_runner_tool(store, fname, &arg_val);
            messages.push(jobj(vec![("role", jstr("tool")), ("tool_call_id", jstr(cid)), ("content", jstr(out))]));
            if done_hit {
                checkpoint_done = true;
            }
        }
        if checkpoint_done {
            break;
        }
    }

    let _ = ingest_messages(store, &messages, &format!("episode-end:{}", task_id));
    let verified = store.load_tasks().tasks.iter().find(|t| t.id == task_id).map(|t| t.status == "done").unwrap_or(false);
    Ok(EpisodeStats {
        task_id: task_id.to_string(),
        attempt,
        start_prompt_tokens,
        peak_prompt_tokens,
        turns: turns_done,
        recompiles,
        verified,
    })
}

pub fn run_autonomous(
    store: &ContinuumStore,
    opts: &RunOptions,
    inprocess: Option<&Arc<crate::server::ServerState>>,
) -> Result<Vec<EpisodeStats>, String> {
    store.ensure_initialized()?;
    let mut all_stats = Vec::new();
    for _ in 0..opts.max_tasks {
        let board = store.load_tasks();
        let active_id = board
            .active_task()
            .filter(|t| t.status != "done")
            .map(|t| t.id.clone())
            .or_else(|| board.next_ready_task_id());
        let Some(tid) = active_id else {
            break;
        };
        let task = store.activate_task(&tid)?;
        let pkt = compile_packet(store)?;
        if opts.dry_run {
            all_stats.push(EpisodeStats {
                task_id: tid, attempt: 0, start_prompt_tokens: pkt.estimated_tokens,
                peak_prompt_tokens: pkt.estimated_tokens, turns: 0, recompiles: 0, verified: false,
            });
            break;
        }
        let mut passed = false;
        for attempt in 1..=(opts.max_retries + 1) {
            let stats = run_episode_ferrum(store, &tid, attempt, opts, inprocess)?;
            let mut ok = stats.verified;
            if !ok {
                if let Some(ref vc) = task.verify_cmd {
                    let (code, output) = run_verify_cmd(&store.workspace, vc);
                    let vref = store.vault.put(&format!("runner-verify:{}:a{}", tid, attempt), &output, Some(code))?;
                    if code == 0 {
                        let _ = exec_ctm_tool(
                            store,
                            "ctm_checkpoint",
                            &jobj(vec![
                                ("task_id", jstr(&tid)),
                                ("summary", jstr(format!("Passed verify_cmd on attempt {}", attempt))),
                                ("done", jbool(true)),
                            ]),
                        );
                        ok = true;
                    } else {
                        let _ = store.append_record(
                            "dead_end",
                            &format!("Task {} attempt {} failed verify_cmd `{}` (exit={}): {}", tid, attempt, vc, code, vref.headline),
                            "Automatic verification failure captured by Ferrum Continuum runner",
                            task.scope_paths.clone(),
                            None,
                            Some(vref.id),
                            Some(tid.clone()),
                            "",
                            Some(vc.clone()),
                            Some(false),
                            Vec::new(),
                        )?;
                    }
                }
            }
            let mut rec = stats;
            rec.verified = ok;
            all_stats.push(rec);
            if ok {
                passed = true;
                break;
            }
        }
        if !passed {
            let mut b = store.load_tasks();
            if let Some(t) = b.tasks.iter_mut().find(|x| x.id == tid) {
                t.status = "blocked".to_string();
            }
            if b.active_task_id.as_deref() == Some(tid.as_str()) {
                b.active_task_id = None;
            }
            store.save_tasks(&b)?;
            return Err(format!("task {} failed after {} attempt(s) and was marked blocked", tid, opts.max_retries + 1));
        }
    }
    Ok(all_stats)
}

// ---------------------------------------------------------------------------
// CLI Entrypoint (`ferrum continuum` / `ferrum ctm`)
// ---------------------------------------------------------------------------
fn arg_val(args: &[String], names: &[&str]) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        if names.contains(&args[i].as_str()) {
            return args.get(i + 1).cloned();
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], names: &[&str]) -> bool {
    args.iter().any(|a| names.contains(&a.as_str()))
}

fn split_csv(s: Option<String>) -> Vec<String> {
    s.unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(str::to_string)
        .collect()
}

fn positional(args: &[String], value_flags: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if value_flags.contains(&a) {
            i += 2;
            continue;
        }
        if a.starts_with('-') {
            i += 1;
            continue;
        }
        out.push(args[i].clone());
        i += 1;
    }
    out
}

pub fn print_help() {
    println!(
        "ferrum continuum (ctm) v{} — 4-tier bounded-context long-horizon memory & Depth-1 compiler\n\
         \n\
         Usage:\n\
           ferrum ctm init [--workspace DIR] [--goal \"...\"] [--profile auto|16k|32k|49k] (default auto: follows serving n_ctx, keeps syncing; explicit pins) [--name NAME]\n\
           ferrum ctm doctor [--workspace DIR] [--json]\n\
           ferrum ctm status [--workspace DIR] [--json]\n\
           ferrum ctm compile [--workspace DIR] [--json]\n\
           ferrum ctm record --kind invariant|decision|fact|dead_end|task --text \"...\"\n\
                             [--workspace DIR] [--scope p1,p2] [--why \"...\"] [--supersedes ID]\n\
                             [--ev-id ID] [--task-id ID] [--title \"...\"] [--verify-cmd \"...\"] [--depends-on T1,T2]\n\
           ferrum ctm scope <path1> [<path2>...] [--workspace DIR] [--query \"...\"]\n\
           ferrum ctm recall [--workspace DIR] [--ev ID] [--lines A..B] [--pattern P] [--query Q] [--limit N]\n\
           ferrum ctm vault-put [--workspace DIR] [--source LABEL] [--exit-code N]   (reads stdin)\n\
           ferrum ctm ingest-transcript [--workspace DIR] [--reason R] [--file PATH] (reads JSON)\n\
           ferrum ctm prune-messages [--workspace DIR] [--keep-recent N] [--no-alert]\n\
           ferrum ctm checkpoint [--workspace DIR] [--task-id ID] --summary \"...\" [--next \"...\"] [--done]\n\
           ferrum ctm mcp-serve [--workspace DIR]                                   (5-tool stdio MCP server)\n\
           ferrum ctm run [--workspace DIR] [--api-base URL] [--model M] [--max-tasks N] [--dry-run]",
        crate::FERRUM_VERSION
    );
}

pub fn run_cli(args: &[String]) -> i32 {
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_help();
        return 0;
    }
    let cmd = args[0].as_str();
    let rest = &args[1..];
    let ws = if let Some(w) = arg_val(rest, &["-w", "--workspace"]) {
        PathBuf::from(w)
    } else if let Ok(env_w) = std::env::var("CONTINUUM_WORKSPACE") {
        if !env_w.trim().is_empty() {
            PathBuf::from(env_w)
        } else {
            std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
        }
    } else {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    };
    let store = ContinuumStore::new(&ws);
    if cmd != "init" {
        // Keep the profile matched to the serving backend's n_ctx.
        store.auto_sync_profile();
    }

    let read_stdin_all = || -> String {
        let mut s = String::new();
        let _ = std::io::stdin().read_to_string(&mut s);
        s
    };

    let res: Result<String, String> = match cmd {
        "doctor" => {
            let (mcp_bytes, mcp_toks) = tools_list_byte_len();
            let sum = store.summary();
            if has_flag(rest, &["--json"]) {
                Ok(format_json_pretty(&jobj(vec![
                    ("version", jstr(crate::FERRUM_VERSION)),
                    ("workspace", jstr(ws.to_string_lossy())),
                    ("mcp_schema_bytes", jnum(mcp_bytes as f64)),
                    ("mcp_schema_tokens", jnum(mcp_toks as f64)),
                    ("continuum", sum.to_json()),
                ])))
            } else {
                Ok(format!(
                    "ferrum continuum v{}\nworkspace: {}\ninitialized: {}\nprofile: {}\nL0: {}/{} tok ({}/{} inv)\npacket: {}/{} tok\nledger: {} ADR, {} fact, {} dead_end | vault: {} | episodes: {}\nmcp schema: {} bytes (~{} tok)",
                    crate::FERRUM_VERSION, ws.display(), sum.initialized,
                    if sum.profile.is_empty() { "-" } else { &sum.profile },
                    sum.l0_tokens, sum.l0_max_tokens, sum.invariants, sum.max_invariants,
                    sum.packet_tokens, sum.packet_budget, sum.adrs, sum.facts, sum.dead_ends,
                    sum.vault_items, sum.episodes, mcp_bytes, mcp_toks
                ))
            }
        }
        "init" => {
            let goal = arg_val(rest, &["--goal"]).unwrap_or_else(|| "Long-horizon project".to_string());
            let profile = arg_val(rest, &["--profile"]).unwrap_or_else(|| "auto".to_string());
            let name = arg_val(rest, &["--name"]);
            store
                .init(&goal, &profile, name.as_deref())
                .and_then(|_| compile_packet(&store))
                .map(|pkt| {
                    let cfg = store.load_config();
                    format!(
                        "Initialized {} (profile={}{}, packet={}/{} tok)\n\n{}",
                        store.state_dir.display(), cfg.profile,
                        if cfg.profile_auto { ", auto-sync" } else { ", pinned" },
                        pkt.estimated_tokens, pkt.budget_tokens, pkt.markdown
                    )
                })
        }
        "status" => {
            if has_flag(rest, &["--json"]) {
                let (mcp_bytes, mcp_toks) = tools_list_byte_len();
                let mut map = match store.summary_json() {
                    Val::Obj(m) => m,
                    _ => BTreeMap::new(),
                };
                map.insert("workspace".to_string(), jstr(ws.to_string_lossy()));
                map.insert("mcp_schema_bytes".to_string(), jnum(mcp_bytes as f64));
                map.insert("mcp_schema_tokens".to_string(), jnum(mcp_toks as f64));
                Ok(format_json_pretty(&Val::Obj(map)))
            } else {
                exec_ctm_tool(&store, "ctm_status", &jobj(vec![("action", jstr("view"))]))
            }
        }
        "compile" => compile_packet(&store).map(|p| {
            if has_flag(rest, &["--json"]) {
                format_json_pretty(&jobj(vec![
                    ("estimated_tokens", jnum(p.estimated_tokens as f64)),
                    ("budget_tokens", jnum(p.budget_tokens as f64)),
                    ("dropped_count", jnum(p.dropped_count as f64)),
                    ("included_ids", Val::Arr(p.included_ids.iter().map(|s| jstr(s)).collect())),
                    ("markdown", jstr(p.markdown)),
                ]))
            } else {
                p.markdown
            }
        }),
        "record" => {
            let mut pairs = vec![
                ("kind", jstr(arg_val(rest, &["--kind"]).unwrap_or_default())),
                ("text", jstr(arg_val(rest, &["--text"]).unwrap_or_default())),
                ("why", jstr(arg_val(rest, &["--why"]).unwrap_or_default())),
            ];
            let scope = split_csv(arg_val(rest, &["--scope"]));
            if !scope.is_empty() {
                pairs.push(("scope", Val::Arr(scope.into_iter().map(jstr).collect())));
            }
            if let Some(s) = arg_val(rest, &["--supersedes"]) { pairs.push(("supersedes", jstr(s))); }
            if let Some(e) = arg_val(rest, &["--ev-id"]) { pairs.push(("ev_id", jstr(e))); }
            if let Some(t) = arg_val(rest, &["--task-id"]) { pairs.push(("task_id", jstr(t))); }
            if let Some(t) = arg_val(rest, &["--title"]) { pairs.push(("title", jstr(t))); }
            if let Some(v) = arg_val(rest, &["--verify-cmd"]) { pairs.push(("verify_cmd", jstr(v))); }
            let deps = split_csv(arg_val(rest, &["--depends-on"]));
            if !deps.is_empty() {
                pairs.push(("depends_on", Val::Arr(deps.into_iter().map(jstr).collect())));
            }
            exec_ctm_tool(&store, "ctm_record", &jobj(pairs))
        }
        "scope" => {
            let paths = positional(rest, &["-w", "--workspace", "--query"]);
            let query = arg_val(rest, &["--query"]).unwrap_or_default();
            exec_ctm_tool(
                &store,
                "ctm_scope",
                &jobj(vec![("paths", Val::Arr(paths.into_iter().map(jstr).collect())), ("query", jstr(query))]),
            )
        }
        "recall" => {
            let mut pairs = Vec::new();
            if let Some(ev) = arg_val(rest, &["--ev", "--ev-id"]) { pairs.push(("ev_id", jstr(ev))); }
            if let Some(ln) = arg_val(rest, &["--lines"]) { pairs.push(("lines", jstr(ln))); }
            if let Some(pt) = arg_val(rest, &["--pattern"]) { pairs.push(("pattern", jstr(pt))); }
            if let Some(q) = arg_val(rest, &["--query"]) { pairs.push(("query", jstr(q))); }
            if let Some(l) = arg_val(rest, &["--limit"]).and_then(|x| x.parse::<usize>().ok()) {
                pairs.push(("limit", jnum(l as f64)));
            }
            exec_ctm_tool(&store, "ctm_recall", &jobj(pairs))
        }
        "vault-put" => {
            let src = arg_val(rest, &["--source"]).unwrap_or_else(|| "stdin".to_string());
            let ec = arg_val(rest, &["--exit-code"]).and_then(|x| x.parse::<i32>().ok());
            let content = read_stdin_all();
            store.ensure_initialized().and_then(|_| store.vault.put(&src, &content, ec)).map(|vr| vr.to_json().to_json())
        }
        "ingest-transcript" => {
            let reason = arg_val(rest, &["--reason"]).unwrap_or_else(|| "compaction".to_string());
            let raw = if let Some(fp) = arg_val(rest, &["--file"]) {
                fs::read_to_string(&fp).map_err(|e| format!("read {}: {}", fp, e))
            } else {
                Ok(read_stdin_all())
            };
            raw.and_then(|s| ingest_transcript(&store, &s, &reason)).map(|v| v.to_json())
        }
        "prune-messages" => {
            let keep = arg_val(rest, &["--keep-recent"]).and_then(|x| x.parse::<usize>().ok());
            let alert = !has_flag(rest, &["--no-alert"]);
            let raw = read_stdin_all();
            prune_messages_json(&store, &raw, keep, alert).map(|v| v.to_json())
        }
        "checkpoint" => {
            let mut pairs = vec![
                ("summary", jstr(arg_val(rest, &["--summary"]).unwrap_or_default())),
                ("next", jstr(arg_val(rest, &["--next"]).unwrap_or_default())),
                ("done", jbool(has_flag(rest, &["--done"]))),
            ];
            if let Some(tid) = arg_val(rest, &["--task-id"]) {
                pairs.push(("task_id", jstr(tid)));
            }
            exec_ctm_tool(&store, "ctm_checkpoint", &jobj(pairs))
        }
        "mcp-serve" => return serve_mcp_stdio(&store),
        "run" => {
            let opts = RunOptions {
                api_base: arg_val(rest, &["--api-base"]),
                model: arg_val(rest, &["--model"]),
                api_key: arg_val(rest, &["--api-key"]),
                max_tasks: arg_val(rest, &["--max-tasks"]).and_then(|x| x.parse().ok()).unwrap_or(20),
                max_turns: arg_val(rest, &["--max-turns"]).and_then(|x| x.parse().ok()).unwrap_or(24),
                max_retries: arg_val(rest, &["--max-retries"]).and_then(|x| x.parse().ok()).unwrap_or(2),
                dry_run: has_flag(rest, &["--dry-run"]),
            };
            run_autonomous(&store, &opts, None).map(|stats| {
                let items: Vec<Val> = stats
                    .iter()
                    .map(|st| {
                        jobj(vec![
                            ("task_id", jstr(&st.task_id)),
                            ("attempt", jnum(st.attempt as f64)),
                            ("start_prompt_tokens", jnum(st.start_prompt_tokens as f64)),
                            ("peak_prompt_tokens", jnum(st.peak_prompt_tokens as f64)),
                            ("turns", jnum(st.turns as f64)),
                            ("recompiles", jnum(st.recompiles as f64)),
                            ("verified", jbool(st.verified)),
                        ])
                    })
                    .collect();
                format_json_pretty(&Val::Arr(items))
            })
        }
        other => Err(format!("unknown subcommand '{}' (run `ferrum continuum --help`)", other)),
    };

    match res {
        Ok(out) => {
            println!("{}", out);
            0
        }
        Err(e) => {
            eprintln!("error: {}", e);
            1
        }
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit & E2E Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    fn temp_ws(label: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "ferrum_ctm_test_{}_{}_{}",
            label,
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn sha256_and_scope_matching() {
        assert_eq!(sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(sha256_12(b"abc"), "ba7816bf8f01");
        assert!(estimate_tokens("안녕하세요 장기기억") >= 8);
        assert!(match_scope(&["src/server.rs".into()], &["src\\server.rs".into()]));
        assert!(match_scope(&["src/".into()], &["src/net/http.rs".into()]));
        assert!(match_scope(&["src/*.rs".into()], &["src/main.rs".into()]));
        assert!(!match_scope(&["src/auth.rs".into()], &["src/ui.rs".into()]));
    }

    #[test]
    fn l0_hard_quota_and_l2_demotion() {
        let ws = temp_ws("l0_quota");
        let store = ContinuumStore::new(&ws);
        store.init("Build bounded-context agent memory", "16k", Some("demo")).unwrap();
        for i in 1..=12 {
            assert!(store.add_or_replace_invariant(&format!("Rule {}", i), None).is_ok());
        }
        let err = store.add_or_replace_invariant("Rule 13 must fail", None).unwrap_err();
        assert!(err.contains("quota exceeded") && err.contains("supersedes=") && err.contains("scope="));

        let rep = store.add_or_replace_invariant("Rule 12 updated", Some("INV-012")).unwrap();
        assert_eq!(rep.id, "INV-012");

        let l0_before = store.load_anchor().unwrap().l0_tokens();
        let msg = exec_ctm_tool(
            &store,
            "ctm_record",
            &jobj(vec![
                ("kind", jstr("invariant")),
                ("text", jstr("Never panic inside src/foo.rs parser")),
                ("scope", Val::Arr(vec![jstr("src/foo.rs")])),
            ]),
        ).unwrap();
        assert!(msg.contains("0 L0 tokens"));
        assert_eq!(store.load_anchor().unwrap().l0_tokens(), l0_before);

        let huge = "X".repeat(4000);
        let tok_err = store.add_or_replace_invariant(&huge, Some("INV-001")).unwrap_err();
        assert!(tok_err.contains("token ceiling exceeded"));
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn fifty_generation_non_recursive_depth1_recompile_invariance() {
        let ws = temp_ws("fifty_gen");
        let store = ContinuumStore::new(&ws);
        store.init("Maintain exact invariants across 50 compactions", "16k", Some("horizon")).unwrap();
        store.add_or_replace_invariant("EXACT_SYMBOL_ALPHA_9070 must never drift", None).unwrap();
        store.add_or_update_task(
            Some("T50"), "M5", "Refactor transport layer",
            "Keep zero external crates and preserve wire format v2.",
            vec!["src/transport.rs".into()], vec![], None,
        ).unwrap();

        let adr1 = store.append_record(
            "decision", "Use legacy HTTP/1.0 polling protocol", "initial draft",
            vec!["src/transport.rs".into()], None, None, Some("T50".into()), "", None, None, vec![],
        ).unwrap();
        let _adr2 = store.append_record(
            "decision", "Use persistent HTTP/1.1 keep-alive framing", "10x lower latency",
            vec!["src/transport.rs".into()], Some(adr1.id), None, Some("T50".into()), "", None, None, vec![],
        ).unwrap();
        store.append_record(
            "dead_end", "Dead-end: custom raw UDP framing dropped packets on Windows loopback",
            "packet loss on loopback", vec!["src/transport.rs".into()], None, None, Some("T50".into()), "", None, None, vec![],
        ).unwrap();

        let mut last_md = String::new();
        let mut last_toks = 0usize;
        for gen in 1..=50 {
            let msgs = vec![
                jobj(vec![("role", jstr("user")), ("content", jstr(format!("Generation {} edit src/transport.rs", gen)))]),
                jobj(vec![("role", jstr("assistant")), ("content", jstr(format!("Working on gen {}", gen)))]),
            ];
            let pkt = ingest_messages(&store, &msgs, &format!("gen-{}", gen)).unwrap();
            last_toks = pkt.estimated_tokens;
            last_md = pkt.markdown;
            assert!(last_toks <= 1400, "gen {} exceeded 16k packet budget: {}", gen, last_toks);
        }
        assert!(last_toks > 0 && last_toks <= 1400, "unexpected final packet tokens: {}", last_toks);
        assert!(last_md.contains("EXACT_SYMBOL_ALPHA_9070"), "invariant lost:\n{}", last_md);
        assert!(last_md.contains("persistent HTTP/1.1 keep-alive"), "active ADR lost:\n{}", last_md);
        assert!(!last_md.contains("legacy HTTP/1.0 polling"), "superseded ADR leaked:\n{}", last_md);
        assert!(last_md.contains("custom raw UDP framing"), "dead-end lost:\n{}", last_md);
        assert_eq!(store.summary().episodes, 50);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn vault_lossless_recall_and_staleness_guard() {
        let ws = temp_ws("vault_stale");
        let store = ContinuumStore::new(&ws);
        store.init("Test vault & staleness", "16k", None).unwrap();
        fs::create_dir_all(ws.join("src")).unwrap();
        fs::write(ws.join("src/parser.rs"), "pub fn parse() -> i32 { 1 }\n").unwrap();

        store.append_record(
            "fact", "parser::parse returns 1", "checked",
            vec!["src/parser.rs".into()], None, None, None, "", None, None, vec![],
        ).unwrap();
        let before = exec_ctm_tool(&store, "ctm_scope", &jobj(vec![("paths", Val::Arr(vec![jstr("src/parser.rs")]))])).unwrap();
        assert!(!before.contains("STALE"));

        // Mutate file -> Staleness Guard must flag `[STALE: ...]`
        fs::write(ws.join("src/parser.rs"), "pub fn parse() -> i32 { 2 }\n").unwrap();
        let after = exec_ctm_tool(&store, "ctm_scope", &jobj(vec![("paths", Val::Arr(vec![jstr("src/parser.rs")]))])).unwrap();
        assert!(after.contains("[STALE: src/parser.rs"), "expected STALE tag, got:\n{}", after);

        // 500-line build log -> >85% reduction via Vault stub + exact line recall
        let mut big_log = String::new();
        for i in 1..=500 {
            if i == 125 {
                big_log.push_str("error[E0382]: borrow of moved value at line 125\n");
            } else {
                big_log.push_str(&format!("line {:03}: verbose cargo build output padding text abcdefghij\n", i));
            }
        }
        let orig_len = big_log.len();
        let mut msgs = vec![
            jobj(vec![("role", jstr("assistant")), ("tool_calls", Val::Arr(vec![
                jobj(vec![("id", jstr("c1")), ("function", jobj(vec![("name", jstr("run_command")), ("arguments", jstr("{\"argv\":[\"cargo\",\"test\"]}"))]))])
            ]))]),
            jobj(vec![("role", jstr("tool")), ("tool_call_id", jstr("c1")), ("content", jstr(big_log.clone()))]),
            jobj(vec![("role", jstr("tool")), ("tool_call_id", jstr("c2")), ("content", jstr("recent ok"))]),
        ];
        let (vaulted, saved, _) = prune_messages_vec(&store, &mut msgs, Some(1), false).unwrap();
        assert_eq!(vaulted, 1);
        let stub = msgs[1].get("content").and_then(|v| v.as_str()).unwrap();
        assert!(stub.starts_with("[ev:"));
        assert!(saved * 100 / orig_len >= 85, "expected >=85% reduction, saved {}/{}", saved, orig_len);
        let ev_id = stub.strip_prefix("[ev:").unwrap().split(' ').next().unwrap();
        let recalled = store.vault.recall(ev_id, Some((120, 130)), None, 4000).unwrap();
        assert!(recalled.contains("error[E0382]: borrow of moved value at line 125"));
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn mcp_schema_budget_and_verify_gate() {
        let ws = temp_ws("mcp_gate");
        let store = ContinuumStore::new(&ws);
        store.init("MCP verify gate test", "16k", None).unwrap();

        let (bytes, toks) = tools_list_byte_len();
        assert!(bytes < 2200, "MCP tools/list exceeded 2200 B: {} B (~{} tok)", bytes, toks);

        let list_resp = handle_mcp_rpc(&store, &jobj(vec![("jsonrpc", jstr("2.0")), ("id", jnum(1.0)), ("method", jstr("tools/list"))])).unwrap();
        assert_eq!(list_resp.get("result").and_then(|r| r.get("tools")).and_then(|a| a.as_arr()).unwrap().len(), 5);

        let fail_cmd = if cfg!(windows) { "exit /b 1" } else { "exit 1" };
        let ok_cmd = if cfg!(windows) { "exit /b 0" } else { "exit 0" };
        store.add_or_update_task(Some("T1"), "M1", "Gate fail check", "Must pass", vec![], vec![], Some(fail_cmd.into())).unwrap();
        store.add_or_update_task(Some("T2"), "M1", "Next task", "After T1", vec![], vec!["T1".into()], Some(ok_cmd.into())).unwrap();

        let err = exec_ctm_tool(&store, "ctm_checkpoint", &jobj(vec![("task_id", jstr("T1")), ("summary", jstr("try done")), ("done", jbool(true))])).unwrap_err();
        assert!(err.contains("Verification gate FAILED"));
        assert_eq!(store.load_tasks().tasks[0].status, "in_progress");

        // Switch verify command to pass -> DAG must advance to T2.
        store.add_or_update_task(Some("T1"), "M1", "Gate pass check", "Must pass", vec![], vec![], Some(ok_cmd.into())).unwrap();
        let ok = exec_ctm_tool(&store, "ctm_checkpoint", &jobj(vec![("task_id", jstr("T1")), ("summary", jstr("passed")), ("done", jbool(true))])).unwrap();
        assert!(ok.contains("next_active=T2"));
        assert_eq!(store.load_tasks().active_task_id.as_deref(), Some("T2"));
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn clean_room_runner_dead_end_recovery_e2e() {
        let ws = temp_ws("runner_e2e");
        let store = ContinuumStore::new(&ws);
        store.init("Runner recovery test", "16k", None).unwrap();
        let ok_flag = ws.join("fixed.ok");
        let verify_cmd = if cfg!(windows) {
            format!("if exist \"{}\" (exit /b 0) else (exit /b 1)", ok_flag.display())
        } else {
            format!("test -f \"{}\"", ok_flag.display())
        };
        store.add_or_update_task(Some("T1"), "M1", "Fix missing flag", "Create fixed.ok", vec!["fixed.ok".into()], vec![], Some(verify_cmd)).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let call_n = Arc::new(AtomicUsize::new(0));
        let cn = Arc::clone(&call_n);
        let saw_de_on_retry = Arc::new(AtomicUsize::new(0));
        let sde = Arc::clone(&saw_de_on_retry);
        let srv = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut header_end = None;
                let mut content_len = 0usize;
                loop {
                    let n = stream.read(&mut tmp).unwrap();
                    if n == 0 { break; }
                    buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none() {
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = Some(pos + 4);
                            let hdr = String::from_utf8_lossy(&buf[..pos]);
                            for ln in hdr.lines() {
                                if let Some(v) = ln.to_ascii_lowercase().strip_prefix("content-length:") {
                                    content_len = v.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                    }
                    if let Some(he) = header_end {
                        if buf.len() >= he + content_len { break; }
                    }
                }
                let body_s = header_end.map(|he| String::from_utf8_lossy(&buf[he..]).into_owned()).unwrap_or_default();
                let n = cn.fetch_add(1, Ordering::SeqCst);
                let resp = if n == 0 {
                    // Attempt 1 gives up without creating fixed.ok -> runner auto-records DE-0001.
                    jobj(vec![("choices", Val::Arr(vec![jobj(vec![("message", jobj(vec![("role", jstr("assistant")), ("content", jstr("done early"))]))])]))])
                } else {
                    if body_s.contains("DE-0001") {
                        sde.store(1, Ordering::SeqCst);
                    }
                    // Attempt 2 sees DE-0001 and writes fixed.ok.
                    jobj(vec![("choices", Val::Arr(vec![jobj(vec![("message", jobj(vec![
                        ("role", jstr("assistant")),
                        ("content", jstr("")),
                        ("tool_calls", Val::Arr(vec![jobj(vec![
                            ("id", jstr("tc_fix")),
                            ("type", jstr("function")),
                            ("function", jobj(vec![("name", jstr("write_file")), ("arguments", jstr("{\"path\":\"fixed.ok\",\"content\":\"ok\"}"))])),
                        ])])),
                    ]))])]))])
                };
                let rb = resp.to_json();
                let http = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", rb.len(), rb);
                let _ = stream.write_all(http.as_bytes());
            }
        });

        let opts = RunOptions {
            api_base: Some(format!("http://127.0.0.1:{}/v1", addr.port())),
            model: Some("mock".to_string()),
            max_tasks: 1,
            max_turns: 1,
            max_retries: 2,
            ..Default::default()
        };
        let stats = run_autonomous(&store, &opts, None).unwrap();
        let _ = srv.join();
        assert_eq!(stats.len(), 2);
        assert!(!stats[0].verified);
        assert!(stats[1].verified);
        assert_eq!(saw_de_on_retry.load(Ordering::SeqCst), 1, "retry packet must contain auto-recorded DE-0001");
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn profile_auto_sync_follows_serving_ctx() {
        // Mock /props reporting a 49k serving context.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut buf = [0u8; 1024];
                let _ = stream.read(&mut buf);
                let body = "{\"default_generation_settings\":{\"n_ctx\":49152}}";
                let http = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(), body
                );
                let _ = stream.write_all(http.as_bytes());
            }
        });
        let base = format!("http://127.0.0.1:{}/v1", port);
        assert_eq!(ContinuumConfig::probe_profile(&base), Some("49k"));

        let ws = temp_ws("profile_sync");
        let store = ContinuumStore::new(&ws);
        // Explicit profile pins: auto-sync must not move it.
        store.init("sync test", "16k", None).unwrap();
        assert!(!store.load_config().profile_auto);
        assert!(!store.auto_sync_profile());
        assert_eq!(store.load_config().profile, "16k");

        // Re-init with auto: probes (via configured base) and unpins.
        let mut cfg = store.load_config();
        cfg.ferrum_api_base = base.clone();
        atomic_write_str(&store.config_path(), &format_json_pretty(&cfg.to_json())).unwrap();
        store.init("sync test", "auto", None).unwrap();
        let cfg = store.load_config();
        assert!(cfg.profile_auto);
        assert_eq!(cfg.profile, "49k");
        assert_eq!(cfg.window_tokens, 49152);
        assert_eq!(cfg.ferrum_api_base, base, "endpoint preserved across sync");

        // Drifted config is corrected by auto_sync; same profile is a no-op.
        assert!(store.sync_profile("32k").unwrap());
        assert_eq!(store.load_config().profile, "32k");
        assert!(store.auto_sync_profile());
        assert_eq!(store.load_config().profile, "49k");
        assert!(!store.auto_sync_profile());
        drop(srv);
        let _ = fs::remove_dir_all(&ws);
    }
}
