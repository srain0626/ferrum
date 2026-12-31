//! Interactive Multi-Turn Coding Agent (`ferrum code` / `ferrum chat`) & TUI Tab `[2]` Controller.
//!
//! Unifies:
//!   - Multi-turn persistent coding sessions (`<state_dir>/sessions/<id>.json` + `latest.txt`)
//!   - Byte-frozen `messages[0]` system prompt + Continuum Depth-1 packet for 95-99% KV cache reuse
//!   - Modes: `build` (full RW), `plan` (read-only + planning/ledger), `explore` (fast read-only), `review`
//!   - Permission gate (`auto` / `ask` with Allow Once / Always Allow Tool / Deny)
//!   - Real-time HTTP/1.1 chunked & unchunked SSE streaming (plus zero-HTTP in-process GGUF fusion)
//!   - `@path` / `@path:start-end` context mentions with JIT Continuum scope alerts
//!   - Per-turn atomic file backup & `/undo` rollback, `/fork`, non-recursive Depth-1 `/compact`, `/diff`, `/ctm`
//!   - Zero external crates — pure Rust `std`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
#[allow(unused_imports)]
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::agent::{
    compact_messages_extractive, detect_project_root, load_coding_agent_config,
    observe_mask_aligned_with_budget,
    probe_backend, probe_inprocess, resolve_api_key, AgentSession, BackendProbe, ContextBudgets,
    FerrumTelemetry, ThinkLevel,
};
use crate::agent_tools::{
    atomic_write_str, expand_tilde, headless_command, hms_now, iso_timestamp_now, redact_secrets,
    truncate_chars, unix_now_secs,
};
use crate::chat::{extract_reasoning_and_tools_with_known, is_muse_glimmer_id, json, ToolCall};
use crate::continuum::{compile_packet, exec_ctm_tool, ingest_messages, scope_alert_for_paths, ContinuumStore};
use crate::FERRUM_VERSION;

const MAX_UNDO_BYTES_PER_FILE: usize = 4 * 1024 * 1024;
const MAX_CHAT_ENTRIES: usize = 600;
const CHARS_PER_TOK_INIT: f64 = 3.0;

pub const SLASH_COMMANDS: &[&str] = &[
    "/help", "/build", "/plan", "/explore", "/review", "/mode", "/think", "/bestof", "/slots", "/lang", "/perm",
    "/compact", "/fork", "/new", "/sessions", "/resume", "/undo", "/diff",
    "/spawn", "/jobs", "/job", "/merge", "/drop", "/cluster", "/council", "/consult",
    "/playbook", "/ctm", "/memory", "/clear",
];

// ---------------------------------------------------------------------------
// JSON Helpers
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// Modes, Permissions & UI Log Entries
// ---------------------------------------------------------------------------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodingMode {
    Build,
    Plan,
    Explore,
    Review,
}

impl CodingMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "build" | "code" | "edit" => Some(Self::Build),
            "plan" => Some(Self::Plan),
            "explore" | "ask" | "read" | "scout" => Some(Self::Explore),
            "review" | "audit" => Some(Self::Review),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Build => "build",
            Self::Plan => "plan",
            Self::Explore => "explore",
            Self::Review => "review",
        }
    }
    pub fn label_upper(self) -> &'static str {
        match self {
            Self::Build => "BUILD",
            Self::Plan => "PLAN",
            Self::Explore => "EXPLORE",
            Self::Review => "REVIEW",
        }
    }
    pub fn cycle(self) -> Self {
        match self {
            Self::Build => Self::Plan,
            Self::Plan => Self::Explore,
            Self::Explore => Self::Review,
            Self::Review => Self::Build,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PermissionMode {
    Auto,
    Ask,
}

impl PermissionMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" | "allow" | "yes" => Some(Self::Auto),
            "ask" | "prompt" | "manual" => Some(Self::Ask),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ask => "ask",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PermissionDecision {
    AllowOnce,
    AlwaysAllowTool,
    Deny,
}

#[derive(Clone, Debug)]
pub struct PermissionPrompt {
    pub tool: String,
    pub target: String,
}

fn tool_requires_permission(name: &str) -> bool {
    !matches!(
        name,
        "list_dir" | "read_file" | "grep" | "find_files" | "repo_map" | "symbol_impact"
            | "memory_search" | "system_info" | "data_query" | "todo" | "note"
            | "ctm_status" | "ctm_scope" | "ctm_recall"
            | "remote_list" | "remote_read" | "remote_grep" | "web_search" | "web_browse"
    )
}

#[derive(Clone, Debug)]
pub enum EntryKind {
    User,
    Think,
    Assistant,
    Tool,
    System,
}

impl EntryKind {
    fn as_str(&self) -> &'static str {
        match self {
            Self::User => "user",
            Self::Think => "think",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
            Self::System => "system",
        }
    }
    fn parse(s: &str) -> Self {
        match s {
            "user" => Self::User,
            "think" => Self::Think,
            "assistant" => Self::Assistant,
            "tool" => Self::Tool,
            _ => Self::System,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ChatEntry {
    pub kind: EntryKind,
    pub label: String,
    pub text: String,
    pub ok: bool,
}

impl ChatEntry {
    pub fn to_json(&self) -> json::Val {
        jobj(vec![
            ("kind", jstr(self.kind.as_str())),
            ("label", jstr(&self.label)),
            ("text", jstr(&self.text)),
            ("ok", jbool(self.ok)),
        ])
    }
    pub fn from_json(v: &json::Val) -> Option<Self> {
        Some(Self {
            kind: EntryKind::parse(v.get("kind")?.as_str()?),
            label: v.get("label").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            text: v.get("text").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            ok: v.get("ok").and_then(|x| x.as_bool()).unwrap_or(true),
        })
    }
}

// ---------------------------------------------------------------------------
// Per-Turn Atomic File Backup & `/undo`
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct FileSnap {
    pub rel_path: String,
    pub existed: bool,
    pub content_utf8: Option<String>,
    pub raw_hex: Option<String>,
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

fn hex_to_bytes(hex: &str) -> Option<Vec<u8>> {
    if hex.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let bs = hex.as_bytes();
    for i in (0..bs.len()).step_by(2) {
        let s = std::str::from_utf8(&bs[i..i + 2]).ok()?;
        out.push(u8::from_str_radix(s, 16).ok()?);
    }
    Some(out)
}

impl FileSnap {
    pub fn capture(workspace: &Path, full: &Path) -> Option<Self> {
        let rel = full
            .strip_prefix(workspace)
            .ok()
            .map(|r| r.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|| full.to_string_lossy().replace('\\', "/"));
        if !full.exists() {
            return Some(Self {
                rel_path: rel,
                existed: false,
                content_utf8: None,
                raw_hex: None,
            });
        }
        let meta = fs::metadata(full).ok()?;
        if !meta.is_file() || meta.len() as usize > MAX_UNDO_BYTES_PER_FILE {
            return None;
        }
        let bytes = fs::read(full).ok()?;
        match String::from_utf8(bytes.clone()) {
            Ok(txt) => Some(Self { rel_path: rel, existed: true, content_utf8: Some(txt), raw_hex: None }),
            Err(_) => Some(Self { rel_path: rel, existed: true, content_utf8: None, raw_hex: Some(bytes_to_hex(&bytes)) }),
        }
    }

    pub fn restore(&self, workspace: &Path) -> Result<String, String> {
        let full = workspace.join(&self.rel_path);
        if !self.existed {
            if full.exists() {
                fs::remove_file(&full).map_err(|e| format!("remove {}: {}", self.rel_path, e))?;
                return Ok(format!("removed {}", self.rel_path));
            }
            return Ok(format!("already absent {}", self.rel_path));
        }
        if let Some(parent) = full.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Some(ref txt) = self.content_utf8 {
            atomic_write_str(&full, txt)?;
            return Ok(format!("restored {}", self.rel_path));
        }
        if let Some(ref hx) = self.raw_hex {
            let bytes = hex_to_bytes(hx).ok_or_else(|| format!("corrupt undo snapshot for {}", self.rel_path))?;
            fs::write(&full, bytes).map_err(|e| format!("restore {}: {}", self.rel_path, e))?;
            return Ok(format!("restored {}", self.rel_path));
        }
        Ok(format!("skipped {}", self.rel_path))
    }

    fn to_json(&self) -> json::Val {
        jobj(vec![
            ("rel_path", jstr(&self.rel_path)),
            ("existed", jbool(self.existed)),
            ("content_utf8", self.content_utf8.as_deref().map(jstr).unwrap_or(json::Val::Null)),
            ("raw_hex", self.raw_hex.as_deref().map(jstr).unwrap_or(json::Val::Null)),
        ])
    }

    fn from_json(v: &json::Val) -> Option<Self> {
        Some(Self {
            rel_path: v.get("rel_path")?.as_str()?.to_string(),
            existed: v.get("existed").and_then(|x| x.as_bool()).unwrap_or(false),
            content_utf8: v.get("content_utf8").and_then(|x| x.as_str()).map(str::to_string),
            raw_hex: v.get("raw_hex").and_then(|x| x.as_str()).map(str::to_string),
        })
    }
}

#[derive(Clone, Debug)]
pub struct TurnFileBackup {
    pub msg_count_before: usize,
    pub entry_count_before: usize,
    pub files: Vec<FileSnap>,
}

impl TurnFileBackup {
    fn to_json(&self) -> json::Val {
        jobj(vec![
            ("msg_count_before", jnum(self.msg_count_before as f64)),
            ("entry_count_before", jnum(self.entry_count_before as f64)),
            ("files", json::Val::Arr(self.files.iter().map(|f| f.to_json()).collect())),
        ])
    }
    fn from_json(v: &json::Val) -> Option<Self> {
        Some(Self {
            msg_count_before: v.get("msg_count_before")?.as_usize()?,
            entry_count_before: v.get("entry_count_before")?.as_usize()?,
            files: v
                .get("files")
                .and_then(|x| x.as_arr())
                .map(|a| a.iter().filter_map(FileSnap::from_json).collect())
                .unwrap_or_default(),
        })
    }
}

// ---------------------------------------------------------------------------
// Persistent Session Store (`<state_dir>/sessions/<id>.json`)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct CodingSessionData {
    pub id: String,
    pub title: String,
    pub workspace: String,
    pub mode: CodingMode,
    pub permission: PermissionMode,
    pub think: String,
    pub output_lang: String,
    pub model: String,
    pub created_at: String,
    pub updated_at: String,
    pub messages: Vec<json::Val>,
    pub entries: Vec<ChatEntry>,
    pub undo_stack: Vec<TurnFileBackup>,
    pub modified_files: Vec<String>,
    pub last_prompt_tokens: usize,
    pub total_prompt_tokens: usize,
    pub total_completion_tokens: usize,
    pub compactions: usize,
}

pub fn sessions_dir(state_dir: &Path) -> PathBuf {
    state_dir.join("sessions")
}

pub fn new_session_id(suffix: &str) -> String {
    let ts = unix_now_secs();
    if suffix.is_empty() {
        format!("ses-{}", ts)
    } else {
        format!("ses-{}-{}", ts, suffix)
    }
}

fn sanitize_session_id(id: &str) -> String {
    id.chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        .take(64)
        .collect()
}

pub fn build_coding_system_prompt(sess: &AgentSession, mode: CodingMode, bound_tools: &[String]) -> String {
    let mode_rules = match mode {
        CodingMode::Build => {
            "Mode: BUILD — read, edit, run commands, verify tests, and update Continuum ledger when helpful."
        }
        CodingMode::Plan => {
            "Mode: PLAN (READ-ONLY) — inspect code, design steps, record invariants/decisions/tasks via `ctm_record`, and propose a clear plan. Do NOT attempt file writes or mutating commands."
        }
        CodingMode::Explore => {
            "Mode: EXPLORE (FAST READ-ONLY) — answer codebase questions concisely using cited `path:line` evidence. Keep edits untouched."
        }
        CodingMode::Review => {
            "Mode: REVIEW — audit diffs, callers, callees, boundary conditions, and error paths. Cite exact `file:line` or probe output."
        }
    };
    let mut prompt = format!(
        "You are Ferrum Code, an interactive pure-Rust local-LLM coding agent with native Continuum 4-tier memory.\n\
         Workspace: {}\n\
         {}\n\
         Guidelines:\n\
         - Inspect real files before answering or editing. Cite exact `path:line` locations.\n\
         - Make minimal, clean edits and verify with tests/checks after changes.\n\
         - Use `ctm_scope`/`ctm_recall` to check project invariants, Dead-Ends, and vaulted logs `[ev:<id>]`.\n\
         - Use `ctm_record` when discovering durable decisions or Dead-Ends.\n\
         - Respond concisely in the user's language (unless output_lang is set).\n\
         - Keep tool arguments short; write larger scripts via `write_file` first.\n\
         Bound tools ({}): {}",
        sess.write_root.display(),
        mode_rules,
        bound_tools.len(),
        bound_tools.join(", ")
    );
    let mem = sess.memory_prompt_context("coding session");
    if !mem.is_empty() {
        prompt.push_str("\n\n");
        prompt.push_str(&mem);
    }
    prompt
}

impl CodingSessionData {
    pub fn new(id: String, title: String, workspace: &Path, mode: CodingMode, perm: PermissionMode, think: &str, lang: &str) -> Self {
        let now = iso_timestamp_now();
        Self {
            id,
            title,
            workspace: workspace.to_string_lossy().into_owned(),
            mode,
            permission: perm,
            think: think.to_string(),
            output_lang: lang.to_string(),
            model: String::new(),
            created_at: now.clone(),
            updated_at: now,
            messages: Vec::new(),
            entries: Vec::new(),
            undo_stack: Vec::new(),
            modified_files: Vec::new(),
            last_prompt_tokens: 0,
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            compactions: 0,
        }
    }

    pub fn ensure_system_message(&mut self, sess: &mut AgentSession) {
        if !self.messages.is_empty() {
            return;
        }
        sess.agent_mode = self.mode.as_str().to_string();
        let schemas = sess.active_tool_schemas();
        let names: Vec<String> = schemas
            .iter()
            .filter_map(|s| s.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()).map(str::to_string))
            .collect();
        let sys_txt = build_coding_system_prompt(sess, self.mode, &names);
        self.messages.push(jobj(vec![("role", jstr("system")), ("content", jstr(sys_txt))]));
    }

    pub fn push_entry(&mut self, kind: EntryKind, label: &str, text: &str, ok: bool) {
        self.entries.push(ChatEntry {
            kind,
            label: label.to_string(),
            text: redact_secrets(text),
            ok,
        });
        if self.entries.len() > MAX_CHAT_ENTRIES {
            let drop_n = self.entries.len() - MAX_CHAT_ENTRIES;
            self.entries.drain(0..drop_n);
        }
    }

    pub fn to_json(&self) -> json::Val {
        jobj(vec![
            ("id", jstr(&self.id)),
            ("title", jstr(&self.title)),
            ("workspace", jstr(&self.workspace)),
            ("mode", jstr(self.mode.as_str())),
            ("permission", jstr(self.permission.as_str())),
            ("think", jstr(&self.think)),
            ("output_lang", jstr(&self.output_lang)),
            ("model", jstr(&self.model)),
            ("created_at", jstr(&self.created_at)),
            ("updated_at", jstr(&self.updated_at)),
            ("messages", json::Val::Arr(self.messages.clone())),
            ("entries", json::Val::Arr(self.entries.iter().map(|e| e.to_json()).collect())),
            ("undo_stack", json::Val::Arr(self.undo_stack.iter().map(|u| u.to_json()).collect())),
            ("modified_files", json::Val::Arr(self.modified_files.iter().map(|s| jstr(s)).collect())),
            ("last_prompt_tokens", jnum(self.last_prompt_tokens as f64)),
            ("total_prompt_tokens", jnum(self.total_prompt_tokens as f64)),
            ("total_completion_tokens", jnum(self.total_completion_tokens as f64)),
            ("compactions", jnum(self.compactions as f64)),
        ])
    }

    pub fn from_json(v: &json::Val) -> Option<Self> {
        let now = iso_timestamp_now();
        Some(Self {
            id: v.get("id")?.as_str()?.to_string(),
            title: v.get("title").and_then(|x| x.as_str()).unwrap_or("session").to_string(),
            workspace: v.get("workspace").and_then(|x| x.as_str()).unwrap_or(".").to_string(),
            mode: v.get("mode").and_then(|x| x.as_str()).and_then(CodingMode::parse).unwrap_or(CodingMode::Build),
            permission: v.get("permission").and_then(|x| x.as_str()).and_then(PermissionMode::parse).unwrap_or(PermissionMode::Auto),
            think: v.get("think").and_then(|x| x.as_str()).unwrap_or("auto").to_string(),
            output_lang: v.get("output_lang").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            model: v.get("model").and_then(|x| x.as_str()).unwrap_or("").to_string(),
            created_at: v.get("created_at").and_then(|x| x.as_str()).unwrap_or(&now).to_string(),
            updated_at: v.get("updated_at").and_then(|x| x.as_str()).unwrap_or(&now).to_string(),
            messages: v.get("messages").and_then(|x| x.as_arr()).map(|a| a.to_vec()).unwrap_or_default(),
            entries: v.get("entries").and_then(|x| x.as_arr()).map(|a| a.iter().filter_map(ChatEntry::from_json).collect()).unwrap_or_default(),
            undo_stack: v.get("undo_stack").and_then(|x| x.as_arr()).map(|a| a.iter().filter_map(TurnFileBackup::from_json).collect()).unwrap_or_default(),
            modified_files: v.get("modified_files").and_then(|x| x.as_arr()).map(|a| a.iter().filter_map(|i| i.as_str().map(str::to_string)).collect()).unwrap_or_default(),
            last_prompt_tokens: v.get("last_prompt_tokens").and_then(|x| x.as_usize()).unwrap_or(0),
            total_prompt_tokens: v.get("total_prompt_tokens").and_then(|x| x.as_usize()).unwrap_or(0),
            total_completion_tokens: v.get("total_completion_tokens").and_then(|x| x.as_usize()).unwrap_or(0),
            compactions: v.get("compactions").and_then(|x| x.as_usize()).unwrap_or(0),
        })
    }

    pub fn save(&mut self, state_dir: &Path) -> Result<(), String> {
        self.updated_at = iso_timestamp_now();
        let dir = sessions_dir(state_dir);
        fs::create_dir_all(&dir).map_err(|e| format!("mkdir sessions: {}", e))?;
        let sid = sanitize_session_id(&self.id);
        let path = dir.join(format!("{}.json", sid));
        let txt = redact_secrets(&self.to_json().to_json());
        atomic_write_str(&path, &txt)?;
        atomic_write_str(&dir.join("latest.txt"), &sid)?;
        Ok(())
    }

    pub fn load(state_dir: &Path, id: &str) -> Result<Self, String> {
        let sid = sanitize_session_id(id);
        let path = sessions_dir(state_dir).join(format!("{}.json", sid));
        let raw = fs::read_to_string(&path).map_err(|e| format!("load session '{}': {}", sid, e))?;
        let v = json::parse(&raw).map_err(|e| format!("parse session '{}': {}", sid, e))?;
        Self::from_json(&v).ok_or_else(|| format!("invalid session file: {}", sid))
    }

    pub fn load_latest(state_dir: &Path) -> Option<Self> {
        let latest = fs::read_to_string(sessions_dir(state_dir).join("latest.txt")).ok()?;
        let id = latest.trim();
        if id.is_empty() {
            return None;
        }
        Self::load(state_dir, id).ok()
    }

    pub fn list_saved(state_dir: &Path) -> Vec<(String, String, String, usize)> {
        let Ok(rd) = fs::read_dir(sessions_dir(state_dir)) else {
            return Vec::new();
        };
        let mut items = Vec::new();
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(&p) {
                if let Ok(v) = json::parse(&raw) {
                    let id = v.get("id").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    let title = v.get("title").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    let upd = v.get("updated_at").and_then(|x| x.as_str()).unwrap_or("").to_string();
                    let msgs = v.get("messages").and_then(|x| x.as_arr()).map(|a| a.len()).unwrap_or(0);
                    if !id.is_empty() {
                        items.push((id, title, upd, msgs));
                    }
                }
            }
        }
        items.sort_by(|a, b| b.2.cmp(&a.2));
        items
    }

    pub fn fork(&self, title: Option<&str>) -> Self {
        let mut f = self.clone();
        f.id = new_session_id("fork");
        f.title = title
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("fork of {}", self.id));
        f.created_at = iso_timestamp_now();
        f.updated_at = f.created_at.clone();
        f
    }

    pub fn undo_last_turn(&mut self, workspace: &Path) -> Result<String, String> {
        let Some(bk) = self.undo_stack.pop() else {
            return Err("nothing to undo in this session".to_string());
        };
        let mut report = Vec::new();
        for snap in bk.files.iter().rev() {
            match snap.restore(workspace) {
                Ok(msg) => report.push(msg),
                Err(e) => report.push(format!("ERR {}", e)),
            }
        }
        if bk.msg_count_before <= self.messages.len() {
            self.messages.truncate(bk.msg_count_before);
        }
        if bk.entry_count_before <= self.entries.len() {
            self.entries.truncate(bk.entry_count_before);
        }
        for snap in &bk.files {
            self.modified_files.retain(|f| f != &snap.rel_path);
        }
        Ok(if report.is_empty() {
            "undid last conversation turn (no files touched)".to_string()
        } else {
            format!("undid last turn: {}", report.join(", "))
        })
    }

    pub fn compact_depth1(&mut self, sess: &mut AgentSession) -> Result<String, String> {
        if self.messages.len() <= 3 {
            return Ok("session is already compact (<= 3 messages)".to_string());
        }
        sess.continuum.ensure_initialized_profile(sess.continuum_profile_for_ctx())?;
        let keep_tail = 4usize.min(self.messages.len().saturating_sub(1));
        let mut split = self.messages.len().saturating_sub(keep_tail).max(1);
        while split < self.messages.len()
            && self.messages[split].get("role").and_then(|v| v.as_str()) == Some("tool")
        {
            split += 1;
        }
        let evicted = self.messages[1..split].to_vec();
        let pkt = ingest_messages(&sess.continuum, &evicted, "manual-compact")?;
        let mut rebuilt = Vec::with_capacity(2 + self.messages.len().saturating_sub(split));
        // Keep messages[0] byte-frozen for KV prefix cache stability!
        rebuilt.push(self.messages[0].clone());
        let handoff = format!(
            "[Compacted Canonical Context — Depth-1]\n{}\n\nLedger:\n{}",
            pkt.markdown.trim_end(),
            sess.scratch_text()
        );
        rebuilt.push(jobj(vec![("role", jstr("user")), ("content", jstr(handoff))]));
        if split < self.messages.len() {
            rebuilt.extend_from_slice(&self.messages[split..]);
        }
        let before = self.messages.len();
        self.messages = rebuilt;
        self.compactions += 1;
        self.last_prompt_tokens = 0;
        Ok(format!(
            "Depth-1 compacted {} -> {} msgs (packet {}/{} tok, ep-{:04})",
            before,
            self.messages.len(),
            pkt.estimated_tokens,
            pkt.budget_tokens,
            sess.continuum.summary().episodes
        ))
    }
}

// ---------------------------------------------------------------------------
// `@file` / `@file:start-end` Mention Expander
// ---------------------------------------------------------------------------
pub fn expand_at_mentions(workspace: &Path, ctm: &ContinuumStore, prompt: &str) -> String {
    let mut attached = Vec::new();
    let mut seen = BTreeSet::new();
    for raw_tok in prompt.split_whitespace() {
        let Some(rest) = raw_tok.strip_prefix('@') else { continue };
        let cleaned = rest.trim_matches(|c: char| matches!(c, ',' | ';' | ')' | ']' | '"' | '\''));
        if cleaned.is_empty() || cleaned.contains('@') || cleaned.contains("://") {
            continue;
        }
        let (path_part, range_opt) = if let Some((p, r)) = cleaned.rsplit_once(':') {
            if r.chars().all(|c| c.is_ascii_digit() || c == '-' || c == '.') && !p.is_empty() {
                (p, crate::continuum::parse_line_range(r))
            } else {
                (cleaned, None)
            }
        } else {
            (cleaned, None)
        };
        let norm = path_part.replace('\\', "/");
        if norm.split('/').any(|seg| seg == "..") {
            continue;
        }
        let full = workspace.join(&norm);
        if !full.is_file() || !seen.insert(cleaned.to_string()) {
            continue;
        }
        if crate::vision::is_image_path(&full) {
            let empty_cfg = json::Val::Obj(BTreeMap::new());
            match crate::vision::analyze_image_file(&empty_cfg, &full, &norm, prompt) {
                Ok(card) => attached.push(format!("---[Visual Attachment @{}]---\n{}", norm, card)),
                Err(e) => attached.push(format!("---[Visual Attachment @{} ERROR: {}]---", norm, e)),
            }
            if attached.len() >= 6 {
                break;
            }
            continue;
        }
        let Ok(raw) = fs::read_to_string(&full) else { continue };
        let lines: Vec<&str> = raw.lines().collect();
        let (s1, e1) = range_opt.unwrap_or((1, lines.len().min(200)));
        let s = s1.max(1).saturating_sub(1).min(lines.len());
        let e = e1.min(lines.len());
        let mut blk = format!("---[@{} ({}-{} of {}L)]---\n", norm, s + 1, e, lines.len());
        for (idx, ln) in lines.iter().enumerate().take(e).skip(s) {
            blk.push_str(&format!("{:>4}: {}\n", idx + 1, ln));
            if blk.len() > 6000 {
                blk.push_str("... (truncated)\n");
                break;
            }
        }
        if let Some(alert) = scope_alert_for_paths(ctm, &[norm.clone()], "") {
            blk.push_str(&alert);
            blk.push('\n');
        }
        attached.push(blk);
        if attached.len() >= 6 {
            break;
        }
    }
    if attached.is_empty() {
        prompt.to_string()
    } else {
        format!("{}\n\n{}", prompt, attached.join("\n"))
    }
}

// ---------------------------------------------------------------------------
// OpenAI HTTP/1.1 SSE Streaming Client (zero external crates) + In-Process Fusion
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct StreamReply {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
    #[allow(dead_code)]
    pub finish_reason: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub telemetry: Option<FerrumTelemetry>,
    pub cancelled: bool,
}

fn parse_http_url(url: &str) -> Result<(bool, String, u16, String), String> {
    let (tls, rest) = if let Some(r) = url.strip_prefix("http://") {
        (false, r)
    } else if let Some(r) = url.strip_prefix("https://") {
        (true, r)
    } else {
        return Err(format!("unsupported URL scheme: {}", url));
    };
    let (host_port, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let default_port = if tls { 443 } else { 80 };
    let (host, port) = if let Some((h, p)) = host_port.rsplit_once(':') {
        (h.trim_matches(['[', ']']).to_string(), p.parse::<u16>().unwrap_or(default_port))
    } else {
        (host_port.trim_matches(['[', ']']).to_string(), default_port)
    };
    Ok((tls, host, port, path.to_string()))
}

struct ChunkedDecoder<R: BufRead> {
    inner: R,
    chunked: bool,
    remaining_chunk: usize,
    remaining_len: Option<usize>,
    eof: bool,
}

impl<R: BufRead> ChunkedDecoder<R> {
    fn read_line_decoded(&mut self, out: &mut String) -> io::Result<usize> {
        out.clear();
        if self.eof {
            return Ok(0);
        }
        loop {
            if self.chunked {
                if self.remaining_chunk == 0 {
                    let mut size_line = String::new();
                    let n = self.inner.read_line(&mut size_line)?;
                    if n == 0 {
                        self.eof = true;
                        break;
                    }
                    let trimmed = size_line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let hex_part = trimmed.split(';').next().unwrap_or("").trim();
                    let sz = usize::from_str_radix(hex_part, 16)
                        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad chunk size"))?;
                    if sz == 0 {
                        self.eof = true;
                        break;
                    }
                    self.remaining_chunk = sz;
                }
                let mut byte = [0u8; 1];
                let mut buf = Vec::new();
                while self.remaining_chunk > 0 {
                    let n = self.inner.read(&mut byte)?;
                    if n == 0 {
                        self.eof = true;
                        break;
                    }
                    self.remaining_chunk -= 1;
                    buf.push(byte[0]);
                    if byte[0] == b'\n' {
                        out.push_str(&String::from_utf8_lossy(&buf));
                        return Ok(out.len());
                    }
                }
                out.push_str(&String::from_utf8_lossy(&buf));
                if out.ends_with('\n') || self.eof {
                    return Ok(out.len());
                }
                // Drain trailing CRLF after chunk body.
                let mut crlf = String::new();
                let _ = self.inner.read_line(&mut crlf);
            } else {
                if let Some(0) = self.remaining_len {
                    self.eof = true;
                    break;
                }
                let n = self.inner.read_line(out)?;
                if n == 0 {
                    self.eof = true;
                    break;
                }
                if let Some(ref mut rem) = self.remaining_len {
                    *rem = rem.saturating_sub(n);
                }
                return Ok(n);
            }
        }
        Ok(out.len())
    }
}

#[allow(clippy::too_many_arguments)]
pub fn stream_chat_turn(
    cfg: &json::Val,
    probe: &BackendProbe,
    api_key: &str,
    model: &str,
    messages: &[json::Val],
    tools: &[json::Val],
    known_tool_names: &[String],
    max_tokens: usize,
    enable_thinking: bool,
    effort: Option<&str>,
    reasoning_budget: usize,
    inprocess: Option<&Arc<crate::server::ServerState>>,
    cancel: &AtomicBool,
    mut on_reasoning: impl FnMut(&str),
    mut on_content: impl FnMut(&str),
) -> Result<StreamReply, String> {
    let is_muse = is_muse_glimmer_id(model);
    let temp = cfg
        .get("temperature")
        .and_then(|v| v.as_f64())
        .unwrap_or(if is_muse { 1.0 } else { 0.6 });
    let top_p = cfg.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.95);
    let top_k = cfg
        .get("top_k")
        .and_then(|v| v.as_usize())
        .unwrap_or(if is_muse { 64 } else { 20 });

    let mut payload = BTreeMap::new();
    payload.insert("model".to_string(), jstr(model));
    payload.insert("messages".to_string(), json::Val::Arr(messages.to_vec()));
    payload.insert("max_tokens".to_string(), jnum(max_tokens as f64));
    payload.insert("temperature".to_string(), jnum(temp));
    payload.insert("top_p".to_string(), jnum(top_p));
    if probe.provider == "ferrum" {
        payload.insert("top_k".to_string(), jnum(top_k as f64));
        let mut ct_kw = BTreeMap::new();
        ct_kw.insert("enable_thinking".to_string(), jbool(enable_thinking));
        if enable_thinking && probe.supports_reasoning_effort {
            if let Some(eff) = effort {
                if probe.reasoning_effort_levels.is_empty()
                    || probe.reasoning_effort_levels.iter().any(|a| a == eff)
                {
                    ct_kw.insert("reasoning_effort".to_string(), jstr(eff));
                }
            }
        }
        payload.insert("chat_template_kwargs".to_string(), json::Val::Obj(ct_kw));
        if enable_thinking && reasoning_budget > 0 && probe.supports_thinking_budget {
            payload.insert("reasoning_budget".to_string(), jnum(reasoning_budget as f64));
        }
        payload.insert("slot_role".to_string(), jstr("main"));
        if let Some(ol) = cfg.get("output_lang").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) {
            payload.insert("output_lang".to_string(), jstr(ol.trim()));
        }
        if let Some(bo) = cfg.get("best_of") {
            match bo {
                json::Val::Str(s) if s.eq_ignore_ascii_case("auto") => {
                    payload.insert("best_of".to_string(), jstr("auto"));
                }
                json::Val::Num(n) if *n >= 2.0 => {
                    payload.insert("best_of".to_string(), jnum((*n).min(4.0)));
                }
                _ => {}
            }
        }
    }
    if !tools.is_empty() {
        payload.insert("tools".to_string(), json::Val::Arr(tools.to_vec()));
        payload.insert("tool_choice".to_string(), jstr("auto"));
    }

    // Zero-HTTP in-process GGUF fusion path
    if let Some(st) = inprocess {
        let v = crate::server::complete_chat_value(st, &json::Val::Obj(payload), true)
            .map_err(|(code, msg)| format!("HTTP {}: {}", code, msg))?;
        let choice = v
            .get("choices")
            .and_then(|c| c.as_arr())
            .and_then(|a| a.first())
            .ok_or("completion missing choices[0]")?;
        let msg = choice.get("message").ok_or("choices[0] missing message")?;
        let mut reasoning = msg.get("reasoning_content").or_else(|| msg.get("reasoning")).and_then(|x| x.as_str()).unwrap_or("").to_string();
        let mut content = msg.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let mut tool_calls = parse_openai_tool_calls(msg);
        if tool_calls.is_empty() {
            let (r2, c2, rescued) = extract_reasoning_and_tools_with_known(&content, false, known_tool_names);
            if !r2.is_empty() && reasoning.is_empty() { reasoning = r2; }
            if !rescued.is_empty() { content = c2; tool_calls = rescued; }
        }
        if !reasoning.is_empty() { on_reasoning(&reasoning); }
        if !content.is_empty() { on_content(&content); }
        return Ok(StreamReply {
            content,
            reasoning,
            tool_calls,
            finish_reason: choice.get("finish_reason").and_then(|x| x.as_str()).unwrap_or("stop").to_string(),
            prompt_tokens: v.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(|x| x.as_usize()).unwrap_or(0),
            completion_tokens: v.get("usage").and_then(|u| u.get("completion_tokens")).and_then(|x| x.as_usize()).unwrap_or(0),
            telemetry: v.get("ferrum_telemetry").and_then(FerrumTelemetry::from_json),
            cancelled: false,
        });
    }

    // Real-time HTTP/1.1 SSE streaming path
    payload.insert("stream".to_string(), jbool(true));
    payload.insert("stream_options".to_string(), jobj(vec![("include_usage", jbool(true))]));
    let body = json::Val::Obj(payload).to_json();
    let url = format!("{}/chat/completions", probe.api_v1);
    let (tls, host, port, path) = parse_http_url(&url)?;
    if tls {
        return Err("HTTPS SSE streaming is not supported in zero-crate build; use local/HTTP Ferrum server".to_string());
    }
    let addr = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| format!("resolve {}:{}: {}", host, port, e))?
        .next()
        .ok_or_else(|| format!("no address for {}:{}", host, port))?;
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(10))
        .map_err(|e| format!("connect {}:{}: {}", host, port, e))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(800)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let auth_hdr = if !api_key.is_empty() {
        format!("Authorization: Bearer {}\r\n", api_key)
    } else {
        String::new()
    };
    let req_bytes = format!(
        "POST {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n{}",
        path, host, port, auth_hdr, body.len(), body
    );
    stream.write_all(req_bytes.as_bytes()).map_err(|e| format!("send req: {}", e))?;
    let _ = stream.flush();

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    let started = Instant::now();
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Ok(StreamReply {
                content: String::new(), reasoning: String::new(), tool_calls: Vec::new(),
                finish_reason: "cancelled".to_string(), prompt_tokens: 0, completion_tokens: 0,
                telemetry: None, cancelled: true,
            });
        }
        match reader.read_line(&mut status_line) {
            Ok(0) => return Err("empty HTTP response".to_string()),
            Ok(_) => break,
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                if started.elapsed() > Duration::from_secs(300) {
                    return Err("timeout waiting for HTTP response headers".to_string());
                }
            }
            Err(e) => return Err(format!("read status: {}", e)),
        }
    }
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(500);
    let mut is_chunked = false;
    let mut content_len = None::<usize>;
    let mut is_sse = false;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim().to_ascii_lowercase();
            if kl == "transfer-encoding" && vl.contains("chunked") {
                is_chunked = true;
            } else if kl == "content-length" {
                content_len = v.trim().parse::<usize>().ok();
            } else if kl == "content-type" && vl.contains("text/event-stream") {
                is_sse = true;
            }
        }
    }
    let mut dec = ChunkedDecoder {
        inner: reader,
        chunked: is_chunked,
        remaining_chunk: 0,
        remaining_len: if is_chunked { None } else { content_len },
        eof: false,
    };

    if status_code >= 400 || !is_sse {
        let mut full = String::new();
        let mut line = String::new();
        while dec.read_line_decoded(&mut line).unwrap_or(0) > 0 {
            full.push_str(&line);
        }
        if status_code >= 400 {
            return Err(format!("HTTP {}: {}", status_code, truncate_chars(&full, 400)));
        }
        let v = json::parse(&full).map_err(|e| format!("invalid JSON: {}", e))?;
        let choice = v.get("choices").and_then(|c| c.as_arr()).and_then(|a| a.first()).ok_or("missing choices[0]")?;
        let msg = choice.get("message").ok_or("missing message")?;
        let mut reasoning = msg.get("reasoning_content").or_else(|| msg.get("reasoning")).and_then(|x| x.as_str()).unwrap_or("").to_string();
        let mut content = msg.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let mut tool_calls = parse_openai_tool_calls(msg);
        if tool_calls.is_empty() {
            let (r2, c2, rescued) = extract_reasoning_and_tools_with_known(&content, false, known_tool_names);
            if !r2.is_empty() && reasoning.is_empty() { reasoning = r2; }
            if !rescued.is_empty() { content = c2; tool_calls = rescued; }
        }
        if !reasoning.is_empty() { on_reasoning(&reasoning); }
        if !content.is_empty() { on_content(&content); }
        return Ok(StreamReply {
            content, reasoning, tool_calls,
            finish_reason: choice.get("finish_reason").and_then(|x| x.as_str()).unwrap_or("stop").to_string(),
            prompt_tokens: v.get("usage").and_then(|u| u.get("prompt_tokens")).and_then(|x| x.as_usize()).unwrap_or(0),
            completion_tokens: v.get("usage").and_then(|u| u.get("completion_tokens")).and_then(|x| x.as_usize()).unwrap_or(0),
            telemetry: v.get("ferrum_telemetry").and_then(FerrumTelemetry::from_json),
            cancelled: false,
        });
    }

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut finish_reason = "stop".to_string();
    let mut prompt_tokens = 0usize;
    let mut completion_tokens = 0usize;
    let mut telemetry = None::<FerrumTelemetry>;
    let mut tc_acc: BTreeMap<usize, (String, String, String)> = BTreeMap::new();
    let mut cancelled = false;
    let mut line = String::new();
    let mut last_data_at = Instant::now();

    loop {
        if cancel.load(Ordering::SeqCst) {
            cancelled = true;
            finish_reason = "cancelled".to_string();
            break;
        }
        match dec.read_line_decoded(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                last_data_at = Instant::now();
                let t = line.trim();
                let Some(data) = t.strip_prefix("data:") else { continue };
                let payload_s = data.trim();
                if payload_s == "[DONE]" {
                    break;
                }
                let Ok(v) = json::parse(payload_s) else { continue };
                if let Some(u) = v.get("usage") {
                    if let Some(pt) = u.get("prompt_tokens").and_then(|x| x.as_usize()) { prompt_tokens = pt; }
                    if let Some(ct) = u.get("completion_tokens").and_then(|x| x.as_usize()) { completion_tokens = ct; }
                }
                if let Some(tel) = v.get("ferrum_telemetry").and_then(FerrumTelemetry::from_json) {
                    telemetry = Some(tel);
                }
                if let Some(ch) = v.get("choices").and_then(|c| c.as_arr()).and_then(|a| a.first()) {
                    if let Some(fr) = ch.get("finish_reason").and_then(|x| x.as_str()) {
                        if !fr.is_empty() { finish_reason = fr.to_string(); }
                    }
                    if let Some(delta) = ch.get("delta") {
                        if let Some(rd) = delta.get("reasoning_content").or_else(|| delta.get("reasoning")).and_then(|x| x.as_str()) {
                            if !rd.is_empty() {
                                reasoning.push_str(rd);
                                on_reasoning(rd);
                            }
                        }
                        if let Some(cd) = delta.get("content").and_then(|x| x.as_str()) {
                            if !cd.is_empty() {
                                content.push_str(cd);
                                on_content(cd);
                            }
                        }
                        if let Some(tcs) = delta.get("tool_calls").and_then(|x| x.as_arr()) {
                            for tc in tcs {
                                let idx = tc.get("index").and_then(|x| x.as_usize()).unwrap_or(0);
                                let entry = tc_acc.entry(idx).or_insert_with(|| (String::new(), String::new(), String::new()));
                                if let Some(id) = tc.get("id").and_then(|x| x.as_str()) {
                                    if !id.is_empty() { entry.0 = id.to_string(); }
                                }
                                if let Some(fn_o) = tc.get("function") {
                                    if let Some(nm) = fn_o.get("name").and_then(|x| x.as_str()) {
                                        entry.1.push_str(nm);
                                    }
                                    if let Some(ar) = fn_o.get("arguments").and_then(|x| x.as_str()) {
                                        entry.2.push_str(ar);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                if last_data_at.elapsed() > Duration::from_secs(300) {
                    return Err("SSE stream idle timeout".to_string());
                }
            }
            Err(e) => return Err(format!("SSE read error: {}", e)),
        }
    }

    let mut tool_calls: Vec<ToolCall> = tc_acc
        .into_iter()
        .enumerate()
        .filter_map(|(pos, (_, (id, name, args)))| {
            if name.is_empty() { None } else {
                Some(ToolCall {
                    id: if id.is_empty() { format!("call_{}", pos + 1) } else { id },
                    name,
                    arguments: if args.is_empty() { "{}".to_string() } else { args },
                })
            }
        })
        .collect();

    if !cancelled && tool_calls.is_empty() {
        let (r2, c2, rescued) = extract_reasoning_and_tools_with_known(&content, false, known_tool_names);
        if !r2.is_empty() && reasoning.is_empty() { reasoning = r2; }
        if !rescued.is_empty() { content = c2; tool_calls = rescued; }
    }

    Ok(StreamReply {
        content, reasoning, tool_calls, finish_reason,
        prompt_tokens, completion_tokens, telemetry, cancelled,
    })
}

fn parse_openai_tool_calls(msg: &json::Val) -> Vec<ToolCall> {
    let mut out = Vec::new();
    if let Some(arr) = msg.get("tool_calls").and_then(|x| x.as_arr()) {
        for (idx, tc) in arr.iter().enumerate() {
            let fn_obj = tc.get("function").unwrap_or(tc);
            let name = fn_obj.get("name").and_then(|x| x.as_str()).unwrap_or("").to_string();
            let args = match fn_obj.get("arguments") {
                Some(json::Val::Str(s)) => s.clone(),
                Some(other) => other.to_json(),
                None => "{}".to_string(),
            };
            let id = tc.get("id").and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(str::to_string).unwrap_or_else(|| format!("call_{}", idx + 1));
            if !name.is_empty() {
                out.push(ToolCall { id, name, arguments: args });
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Shared Live View & Interactive Turn Executor
// ---------------------------------------------------------------------------
#[derive(Clone, Debug, Default)]
pub struct CodingLiveView {
    pub running: bool,
    pub session_id: String,
    pub session_title: String,
    pub mode: String,
    pub permission: String,
    pub think: String,
    pub output_lang: String,
    pub entries: Vec<ChatEntry>,
    pub live_reasoning: String,
    pub live_content: String,
    pub pending_perm: Option<PermissionPrompt>,
    pub last_notice: String,
    pub undo_depth: usize,
    pub modified_files: Vec<String>,
    pub last_prompt_tokens: usize,
    pub compactions: usize,
    pub wt_running: usize,
    pub wt_ready: usize,
    pub continuum: crate::continuum::ContinuumSummary,
}

#[derive(Default)]
pub struct PermWait {
    pending: Option<PermissionPrompt>,
    decision: Option<PermissionDecision>,
}

pub struct TurnHooks {
    pub live: Option<Arc<Mutex<CodingLiveView>>>,
    pub perm_gate: Arc<(Mutex<PermWait>, Condvar)>,
    pub always_allow_tools: BTreeSet<String>,
    pub cancel: Arc<AtomicBool>,
    pub print_stdout: bool,
}

impl TurnHooks {
    pub fn standalone(print_stdout: bool) -> Self {
        Self {
            live: None,
            perm_gate: Arc::new((Mutex::new(PermWait::default()), Condvar::new())),
            always_allow_tools: BTreeSet::new(),
            cancel: Arc::new(AtomicBool::new(false)),
            print_stdout,
        }
    }

    fn request_permission(&mut self, tool: &str, target: &str, mode: PermissionMode) -> bool {
        if mode == PermissionMode::Auto || !tool_requires_permission(tool) {
            return true;
        }
        if self.always_allow_tools.contains(tool) {
            return true;
        }
        if let Some(ref lv) = self.live {
            {
                let mut g = lv.lock().unwrap();
                g.pending_perm = Some(PermissionPrompt {
                    tool: tool.to_string(),
                    target: truncate_chars(target, 100),
                });
            }
            let (lock, cv) = &*self.perm_gate;
            let mut wg = lock.lock().unwrap();
            wg.pending = Some(PermissionPrompt {
                tool: tool.to_string(),
                target: truncate_chars(target, 100),
            });
            wg.decision = None;
            while wg.decision.is_none() && !self.cancel.load(Ordering::SeqCst) {
                let (ng, _) = cv.wait_timeout(wg, Duration::from_millis(200)).unwrap();
                wg = ng;
            }
            let dec = wg.decision.take().unwrap_or(PermissionDecision::Deny);
            wg.pending = None;
            drop(wg);
            lv.lock().unwrap().pending_perm = None;
            match dec {
                PermissionDecision::AllowOnce => true,
                PermissionDecision::AlwaysAllowTool => {
                    self.always_allow_tools.insert(tool.to_string());
                    true
                }
                PermissionDecision::Deny => false,
            }
        } else {
            // CLI REPL interactive prompt on stderr/stdin
            eprint!("\n[Permission] Allow '{}' on {}? [y]es / [a]lways / [n]o: ", tool, truncate_chars(target, 80));
            let _ = io::stderr().flush();
            let mut ans = String::new();
            let _ = io::stdin().lock().read_line(&mut ans);
            match ans.trim().to_ascii_lowercase().as_str() {
                "a" | "always" => {
                    self.always_allow_tools.insert(tool.to_string());
                    true
                }
                "y" | "yes" => true,
                _ => false,
            }
        }
    }
}

fn capture_undo_files_for_tool(
    sess: &AgentSession,
    name: &str,
    args: &BTreeMap<String, json::Val>,
    snaps: &mut Vec<FileSnap>,
    seen: &mut BTreeSet<String>,
) {
    let mut paths = Vec::new();
    match name {
        "write_file" | "edit_file" => {
            if let Some(p) = args.get("path").and_then(|v| v.as_str()) {
                paths.push(p.to_string());
            }
        }
        "multi_edit" => {
            if let Some(p) = args.get("path").and_then(|v| v.as_str()) {
                paths.push(p.to_string());
            }
            if let Some(edits) = args.get("edits").and_then(|v| v.as_arr()) {
                for e in edits {
                    if let Some(p) = e.get("path").and_then(|v| v.as_str()) {
                        paths.push(p.to_string());
                    }
                }
            }
        }
        "fs_manage" => {
            let act = args.get("action").and_then(|v| v.as_str()).unwrap_or("");
            if matches!(act, "copy" | "move") {
                if let Some(dst) = args.get("dst").and_then(|v| v.as_str()) {
                    paths.push(dst.to_string());
                }
                if act == "move" {
                    if let Some(p) = args.get("path").and_then(|v| v.as_str()) {
                        paths.push(p.to_string());
                    }
                }
            } else if act == "delete" {
                if let Some(p) = args.get("path").and_then(|v| v.as_str()) {
                    paths.push(p.to_string());
                }
            }
        }
        _ => {}
    }
    for raw in paths {
        if let Ok(full) = sess.resolve_local(&raw, true) {
            if let Some(snap) = FileSnap::capture(&sess.write_root, &full) {
                if seen.insert(snap.rel_path.clone()) {
                    snaps.push(snap);
                }
            }
        }
    }
}

pub fn run_coding_turn(
    sess: &mut AgentSession,
    data: &mut CodingSessionData,
    user_prompt: &str,
    max_tool_steps: usize,
    hooks: &mut TurnHooks,
) -> Result<String, String> {
    hooks.cancel.store(false, Ordering::SeqCst);
    sess.agent_mode = data.mode.as_str().to_string();
    if !data.output_lang.is_empty() {
        if let json::Val::Obj(ref mut cm) = sess.cfg {
            cm.insert("output_lang".to_string(), jstr(&data.output_lang));
        }
    }
    let api_url = sess
        .cfg
        .get("backend")
        .and_then(|b| b.get("api_base"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .or_else(|| sess.cfg.get("api_base").and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()))
        .unwrap_or("http://127.0.0.1:8080/v1")
        .to_string();
    let provider_cfg = sess
        .cfg
        .get("backend")
        .and_then(|b| b.get("provider"))
        .and_then(|v| v.as_str())
        .unwrap_or("ferrum")
        .to_string();
    let api_key = resolve_api_key(&sess.cfg, &sess.cfg_dir);
    let probe = if let Some(ref st) = sess.inprocess_server {
        probe_inprocess(st)
    } else {
        probe_backend(&api_url, &api_key, &provider_cfg)
    };
    if !probe.healthy && sess.inprocess_server.is_none() {
        return Err(format!("Ferrum server unreachable at {}", api_url));
    }
    sess.detected_n_ctx = probe.n_ctx;
    let cfg_model = sess.cfg.get("model").and_then(|v| v.as_str()).unwrap_or("auto").trim();
    let model = if cfg_model.is_empty() || cfg_model == "auto" {
        probe.model.clone()
    } else {
        cfg_model.to_string()
    };
    data.model = model.clone();
    data.ensure_system_message(sess);
    if data.title == "new session" || data.title.is_empty() {
        data.title = truncate_chars(&user_prompt.replace('\n', " "), 48);
    }

    let msg_before = data.messages.len();
    let entry_before = data.entries.len();
    let mut turn_snaps = Vec::new();
    let mut seen_snaps = BTreeSet::new();

    let expanded_raw = expand_at_mentions(&sess.write_root, &sess.continuum, user_prompt);
    let pb_hint = crate::agent::recall_mistake_playbook(&sess.state_dir, user_prompt);
    let expanded = if pb_hint.is_empty() {
        expanded_raw
    } else {
        format!("{}\n\n{}", expanded_raw, pb_hint)
    };
    data.messages.push(jobj(vec![("role", jstr("user")), ("content", jstr(expanded))]));
    data.push_entry(EntryKind::User, &hms_now(), user_prompt, true);
    sess.event("say", "USER", user_prompt);

    let tool_schemas = sess.active_tool_schemas();
    let known_names: Vec<String> = tool_schemas
        .iter()
        .filter_map(|s| s.get("function").and_then(|f| f.get("name")).and_then(|v| v.as_str()).map(str::to_string))
        .collect();
    let schema_chars: usize = tool_schemas.iter().map(|t| t.to_json().len()).sum();

    let think_lv = match data.think.as_str() {
        "auto" => match data.mode {
            CodingMode::Explore => ThinkLevel::Low,
            CodingMode::Plan | CodingMode::Review => ThinkLevel::High,
            CodingMode::Build => ThinkLevel::Med,
        },
        other => ThinkLevel::parse(other).unwrap_or(ThinkLevel::Med),
    };
    let wire_lv = if probe.kv_prefix_mutates_on_effort && data.think == "auto" {
        ThinkLevel::High
    } else {
        think_lv
    };
    let (enable_thinking, _reasoning_budget, _lvl_max_tok) = think_lv.preset();
    let has_med = probe.reasoning_effort_levels.iter().any(|l| l == "medium");
    let effort_str = match wire_lv {
        ThinkLevel::Off => None,
        ThinkLevel::Low => Some("low"),
        ThinkLevel::Med => Some(if has_med { "medium" } else { "high" }),
        ThinkLevel::High => Some("high"),
        ThinkLevel::XHigh => Some("xhigh"),
    };
    let budgets = ContextBudgets::compute(&sess.cfg, probe.n_ctx, think_lv);
    let mut step_think_lv = think_lv;

    let sync_live = |lv_opt: &Option<Arc<Mutex<CodingLiveView>>>, data: &CodingSessionData, sess: &AgentSession, lr: &str, lc: &str, running: bool| {
        if let Some(ref lv) = lv_opt {
            let (wtr, wtd) = worktree_counts();
            let mut g = lv.lock().unwrap();
            g.running = running;
            g.session_id = data.id.clone();
            g.session_title = data.title.clone();
            g.mode = data.mode.label_upper().to_string();
            g.permission = data.permission.as_str().to_string();
            g.think = data.think.clone();
            g.output_lang = data.output_lang.clone();
            g.entries = data.entries.clone();
            g.live_reasoning = lr.to_string();
            g.live_content = lc.to_string();
            g.undo_depth = data.undo_stack.len();
            g.modified_files = data.modified_files.clone();
            g.last_prompt_tokens = data.last_prompt_tokens;
            g.compactions = data.compactions;
            g.wt_running = wtr;
            g.wt_ready = wtd;
            g.continuum = sess.continuum.summary();
        }
    };
    sync_live(&hooks.live, data, sess, "", "", true);

    let mut last_answer = String::new();
    let mut chars_per_tok = CHARS_PER_TOK_INIT;
    let mut last_sent_chars = 0usize;
    let mut consecutive_failures = 0usize;
    let mut pending_failure: Option<(String, String)> = None;

    for step in 1..=max_tool_steps {
        sess.current_step = step;
        let (_st_en, st_rb, st_mt) = step_think_lv.preset();
        let step_max_tok = st_mt.min(budgets.max_tokens.max(4096));
        let reasoning_budget = if enable_thinking {
            st_rb.min(step_max_tok.saturating_sub(1536))
        } else {
            0
        };
        let call_max_tok = step_max_tok;
        let mut step_escalate = false;
        // Stage 1 Vault masking + Stage 2 Depth-1 compaction inside short-ctx budgets
        let mut total_chars: usize = data.messages.iter().map(|m| m.to_json().len()).sum::<usize>() + schema_chars;
        let mut est_tok = if data.last_prompt_tokens > 0 && last_sent_chars > 0 {
            let diff = (total_chars as isize - last_sent_chars as isize) as f64 / chars_per_tok;
            ((data.last_prompt_tokens as f64 + diff).max(0.0)) as usize
        } else {
            (total_chars as f64 / chars_per_tok) as usize
        };
        if est_tok > budgets.mask_at_tokens {
            let _ = observe_mask_aligned_with_budget(
                sess,
                &mut data.messages,
                budgets.mask_keep_recent,
                budgets.mask_min_chars,
                budgets.mask_min_batch,
                total_chars,
                chars_per_tok,
                est_tok,
                budgets.compact_at_tokens,
                0,
            );
            total_chars = data.messages.iter().map(|m| m.to_json().len()).sum::<usize>() + schema_chars;
            est_tok = (total_chars as f64 / chars_per_tok) as usize;
        }
        if est_tok > budgets.compact_at_tokens {
            data.messages = compact_messages_extractive(sess, std::mem::take(&mut data.messages));
            data.compactions += 1;
            data.last_prompt_tokens = 0;
            last_sent_chars = 0;
        }

        let live_r_ref = hooks.live.clone();
        let live_c_ref = hooks.live.clone();
        let print_so = hooks.print_stdout;
        let reply = stream_chat_turn(
            &sess.cfg,
            &probe,
            &api_key,
            &model,
            &data.messages,
            &tool_schemas,
            &known_names,
            call_max_tok,
            enable_thinking,
            effort_str,
            reasoning_budget,
            sess.inprocess_server.as_ref(),
            &hooks.cancel,
            |rd| {
                if let Some(ref lv) = live_r_ref {
                    lv.lock().unwrap().live_reasoning.push_str(rd);
                }
            },
            |cd| {
                if print_so {
                    print!("{}", cd);
                    let _ = io::stdout().flush();
                }
                if let Some(ref lv) = live_c_ref {
                    lv.lock().unwrap().live_content.push_str(cd);
                }
            },
        )?;
        if hooks.print_stdout && !reply.content.is_empty() {
            println!();
        }
        if reply.prompt_tokens > 0 {
            data.last_prompt_tokens = reply.prompt_tokens;
            data.total_prompt_tokens += reply.prompt_tokens;
            last_sent_chars = total_chars;
            chars_per_tok = ((total_chars as f64) / (reply.prompt_tokens as f64)).clamp(1.8, 5.0);
        }
        data.total_completion_tokens += reply.completion_tokens;
        if let Some(tel) = reply.telemetry {
            sess.last_ferrum_telemetry = Some(tel);
        }

        if !reply.reasoning.trim().is_empty() {
            data.push_entry(EntryKind::Think, &format!("step {}", step), reply.reasoning.trim(), true);
            sess.event("think", &format!("code step {}", step), &truncate_chars(reply.reasoning.trim(), 1200));
        }
        if !reply.content.trim().is_empty() {
            last_answer = reply.content.trim().to_string();
            data.push_entry(EntryKind::Assistant, &hms_now(), &last_answer, true);
            sess.event("say", &format!("code step {}", step), &truncate_chars(&last_answer, 800));
        }
        if reply.cancelled {
            data.push_entry(EntryKind::System, "cancel", "generation cancelled by user", false);
            break;
        }
        if reply.tool_calls.is_empty() {
            data.messages.push(jobj(vec![
                ("role", jstr("assistant")),
                ("content", jstr(&last_answer)),
            ]));
            break;
        }

        let mut amap = BTreeMap::new();
        amap.insert("role".to_string(), jstr("assistant"));
        amap.insert("content".to_string(), if reply.content.is_empty() { json::Val::Null } else { jstr(&reply.content) });
        if !reply.reasoning.is_empty() {
            amap.insert("reasoning_content".to_string(), jstr(&reply.reasoning));
        }
        amap.insert("tool_calls".to_string(), json::Val::Arr(reply.tool_calls.iter().map(|tc| tc.to_openai_json()).collect()));
        data.messages.push(json::Val::Obj(amap));

        sync_live(&hooks.live, data, sess, "", "", true);
        for tc in &reply.tool_calls {
            let args_map = match json::parse(&tc.arguments) {
                Ok(json::Val::Obj(m)) => m,
                _ => {
                    let err_msg = "error: invalid tool arguments JSON".to_string();
                    data.push_entry(EntryKind::Tool, &tc.name, &err_msg, false);
                    data.messages.push(jobj(vec![("role", jstr("tool")), ("tool_call_id", jstr(&tc.id)), ("content", jstr(&err_msg))]));
                    continue;
                }
            };
            let target_lbl = args_map
                .get("path")
                .or_else(|| args_map.get("command"))
                .or_else(|| args_map.get("cmd"))
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| truncate_chars(&tc.arguments, 60));

            if !hooks.request_permission(&tc.name, &target_lbl, data.permission) {
                let denied = format!("error: user denied permission for '{}' ({})", tc.name, target_lbl);
                data.push_entry(EntryKind::Tool, &tc.name, &denied, false);
                data.messages.push(jobj(vec![("role", jstr("tool")), ("tool_call_id", jstr(&tc.id)), ("content", jstr(&denied))]));
                sync_live(&hooks.live, data, sess, "", "", true);
                continue;
            }
            capture_undo_files_for_tool(sess, &tc.name, &args_map, &mut turn_snaps, &mut seen_snaps);
            if hooks.print_stdout {
                eprintln!("\x1b[36m» {} {}\x1b[0m", tc.name, truncate_chars(&target_lbl, 80));
            }
            let mut out = sess.execute_tool(&tc.name, args_map, 1);
            let ok = !out.starts_with("error:");
            let has_diag = out.contains("[Auto-Diagnostics]");
            let is_ver_cmd = matches!(tc.name.as_str(), "llm_shell" | "run_command" | "verify_hypothesis")
                && (out.contains("exit=0") || ok && !out.contains("exit=1") && !out.contains("exit=101"));
            if !ok || has_diag {
                consecutive_failures += 1;
                let sig = format!("{}:{}", tc.name, out.lines().next().unwrap_or("").chars().take(48).collect::<String>());
                if pending_failure.is_none() {
                    pending_failure = Some((sig, truncate_chars(&out, 140)));
                }
                if consecutive_failures >= 2 {
                    out.push_str("\n[Cognitive Pivot: 2 consecutive verification failures. Do NOT repeat the same edit/guess. First isolate and test your assumption with verify_hypothesis or lsp_query, then apply a verified fix.]");
                }
            } else if is_ver_cmd || matches!(tc.name.as_str(), "edit_file" | "write_file" | "multi_edit") {
                if let Some((ref sig, ref err_snip)) = pending_failure {
                    if is_ver_cmd {
                        let fix_sum = format!("resolved via {} ({})", tc.name, truncate_chars(&target_lbl, 60));
                        crate::agent::record_mistake_playbook_lesson(&sess.state_dir, Some(&sess.continuum), sig, err_snip, &fix_sum);
                        pending_failure = None;
                        consecutive_failures = 0;
                    }
                } else if is_ver_cmd {
                    consecutive_failures = 0;
                }
            }
            if !ok
                || has_diag
                || out.contains("[Continuum Scope Alert]")
                || out.contains("[STALE:")
            {
                step_escalate = true;
            }
            let summary_line = out.lines().next().unwrap_or("");
            data.push_entry(
                EntryKind::Tool,
                &format!("{} {}", tc.name, truncate_chars(&target_lbl, 36)),
                &truncate_chars(&out, 420),
                ok,
            );
            if hooks.print_stdout {
                eprintln!("  {} {}", if ok { "ok:" } else { "ERR:" }, truncate_chars(summary_line, 120));
            }
            data.messages.push(jobj(vec![
                ("role", jstr("tool")),
                ("tool_call_id", jstr(&tc.id)),
                ("content", jstr(&out)),
            ]));
            sync_live(&hooks.live, data, sess, "", "", true);
        }
        // Per-step dynamic cognitive routing (KV-prefix invariant via sampler reasoning_budget).
        if data.think == "auto" {
            step_think_lv = if consecutive_failures >= 2 {
                ThinkLevel::XHigh
            } else if step_escalate {
                ThinkLevel::High
            } else {
                match data.mode {
                    CodingMode::Explore => ThinkLevel::Low,
                    CodingMode::Plan | CodingMode::Review => ThinkLevel::High,
                    CodingMode::Build => ThinkLevel::Med,
                }
            };
        }
    }

    for snap in &turn_snaps {
        if !data.modified_files.iter().any(|f| f == &snap.rel_path) {
            data.modified_files.push(snap.rel_path.clone());
        }
    }
    data.undo_stack.push(TurnFileBackup {
        msg_count_before: msg_before,
        entry_count_before: entry_before,
        files: turn_snaps,
    });
    if data.undo_stack.len() > 40 {
        data.undo_stack.remove(0);
    }
    let _ = data.save(&sess.state_dir);
    sync_live(&hooks.live, data, sess, "", "", false);
    Ok(last_answer)
}

// ---------------------------------------------------------------------------
// Isolated `git worktree` Parallel Subagents (`/spawn`, `/jobs`, `/job`, `/merge`, `/drop`)
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct WorktreeJob {
    pub id: String,
    pub task: String,
    pub peer_name: String,
    pub wt_dir: PathBuf,
    pub state: String, // RUNNING | READY (clean) | READY (diag_warn) | FAILED | MERGED | DROPPED
    pub changed_files: Vec<String>,
    pub diff_stat: String,
    pub diag_note: String,
    pub answer: String,
    pub started_unix: u64,
    pub finished_unix: Option<u64>,
}

fn global_worktrees() -> &'static Mutex<BTreeMap<String, WorktreeJob>> {
    static WT: std::sync::OnceLock<Mutex<BTreeMap<String, WorktreeJob>>> = std::sync::OnceLock::new();
    WT.get_or_init(|| Mutex::new(BTreeMap::new()))
}

pub fn worktree_counts() -> (usize, usize) {
    let g = global_worktrees().lock().unwrap();
    let mut running = 0usize;
    let mut ready = 0usize;
    for j in g.values() {
        if j.state == "RUNNING" {
            running += 1;
        } else if j.state.starts_with("READY") {
            ready += 1;
        }
    }
    (running, ready)
}

fn git_run(repo: &Path, args: &[&str]) -> Result<String, String> {
    let out = headless_command("git")
        .arg("-C")
        .arg(repo)
        .args(args)
        .output()
        .map_err(|e| format!("git spawn: {}", e))?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).trim().to_string());
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

pub fn spawn_worktree_job(sess: &AgentSession, task: &str) -> Result<String, String> {
    if task.trim().is_empty() {
        return Err("usage: /spawn <task>".to_string());
    }
    let _ = git_run(&sess.write_root, &["rev-parse", "--show-toplevel"])
        .map_err(|_| "current workspace is not a git repository".to_string())?;
    let id = format!("wt-{}-{}", unix_now_secs() % 100_000, global_worktrees().lock().unwrap().len() + 1);
    let wt_root = sess.state_dir.join("worktrees");
    fs::create_dir_all(&wt_root).map_err(|e| e.to_string())?;
    let wt_dir = wt_root.join(&id);
    git_run(
        &sess.write_root,
        &["worktree", "add", "--detach", &wt_dir.to_string_lossy(), "HEAD"],
    )?;

    let mut sub_cfg = sess.cfg.clone();
    let prim_base = sub_cfg
        .get("backend")
        .and_then(|b| b.get("api_base"))
        .and_then(|v| v.as_str())
        .unwrap_or("http://127.0.0.1:8080/v1")
        .to_string();
    let prim_key = resolve_api_key(&sub_cfg, &sess.cfg_dir);
    let mut peer_name = "primary".to_string();
    let mut sub_inproc = sess.inprocess_server.clone();
    if let Some((peer, ph)) = crate::cluster::select_peer(
        &sub_cfg,
        &prim_base,
        &prim_key,
        crate::cluster::ClusterRole::ParallelSubagent,
        4000,
    ) {
        peer_name = peer.name.clone();
        if !ph.is_primary {
            if let json::Val::Obj(ref mut m) = sub_cfg {
                let mut bm = match m.get("backend") {
                    Some(json::Val::Obj(ex)) => ex.clone(),
                    _ => BTreeMap::new(),
                };
                bm.insert("api_base".to_string(), jstr(&peer.api_base));
                if !peer.api_key.is_empty() {
                    bm.insert("api_key".to_string(), jstr(&peer.api_key));
                }
                m.insert("backend".to_string(), json::Val::Obj(bm));
            }
            sub_inproc = None;
        }
    }
    if let json::Val::Obj(ref mut m) = sub_cfg {
        m.insert("write_root".to_string(), jstr(wt_dir.to_string_lossy()));
        m.insert("cwd".to_string(), jstr(wt_dir.to_string_lossy()));
        m.insert("max_steps".to_string(), jnum(24.0));
    }

    let job = WorktreeJob {
        id: id.clone(),
        task: task.to_string(),
        peer_name: peer_name.clone(),
        wt_dir: wt_dir.clone(),
        state: "RUNNING".to_string(),
        changed_files: Vec::new(),
        diff_stat: String::new(),
        diag_note: String::new(),
        answer: String::new(),
        started_unix: unix_now_secs(),
        finished_unix: None,
    };
    global_worktrees().lock().unwrap().insert(id.clone(), job);

    let cfg_dir = sess.cfg_dir.clone();
    let jid = id.clone();
    let t_str = task.to_string();
    let wt_disp = wt_dir.display().to_string();
    let is_primary_node = peer_name == "primary";
    let prim_api_root = crate::agent::normalize_api_urls(&prim_base).1;
    let lease_inproc = sub_inproc.clone();
    let lease_key = prim_key.clone();
    let running_primary = {
        global_worktrees()
            .lock()
            .unwrap()
            .values()
            .filter(|j| j.state == "RUNNING" && j.peer_name == "primary")
            .count()
    };
    let wt_lease = if is_primary_node {
        crate::agent::SlotLeaseGuard::acquire(lease_inproc, &prim_api_root, &lease_key, (1 + running_primary).min(8))
    } else {
        None
    };
    std::thread::spawn(move || {
        let _keep_lease = wt_lease;
        let mut child = AgentSession::new(sub_cfg, cfg_dir);
        child.inprocess_server = sub_inproc;
        child.agent_mode = "build".to_string();
        child.quiet_io = true;
        let mut cdata = CodingSessionData::new(
            new_session_id("wt"),
            truncate_chars(&t_str, 40),
            &wt_dir,
            CodingMode::Build,
            PermissionMode::Auto,
            "auto",
            "",
        );
        let mut hooks = TurnHooks::standalone(false);
        let run_res = run_coding_turn(&mut child, &mut cdata, &t_str, 18, &mut hooks);
        let status_out = git_run(&wt_dir, &["status", "--porcelain"]).unwrap_or_default();
        let diff_stat = git_run(&wt_dir, &["diff", "--stat"]).unwrap_or_default();
        let mut changed = Vec::new();
        for ln in status_out.lines() {
            if ln.len() > 3 {
                changed.push(ln[3..].trim().replace('\\', "/"));
            }
        }
        let paths: Vec<PathBuf> = changed.iter().map(|r| wt_dir.join(r)).collect();
        let diag_note = crate::lsp_client::post_edit_auto_diagnostics(&wt_dir, &paths, 1000);
        let mut g = global_worktrees().lock().unwrap();
        if let Some(j) = g.get_mut(&jid) {
            j.changed_files = changed;
            j.diff_stat = diff_stat.trim().to_string();
            j.diag_note = diag_note.trim().to_string();
            j.finished_unix = Some(unix_now_secs());
            match run_res {
                Ok(ans) => {
                    j.answer = truncate_chars(&ans, 1200);
                    j.state = if j.diag_note.is_empty() {
                        "READY (clean)".to_string()
                    } else {
                        "READY (diag_warn)".to_string()
                    };
                }
                Err(e) => {
                    j.answer = format!("error: {}", e);
                    j.state = "FAILED".to_string();
                }
            }
        }
    });
    Ok(format!("spawned {} on node '{}' -> {}", id, peer_name, wt_disp))
}

pub fn list_worktree_jobs() -> String {
    let g = global_worktrees().lock().unwrap();
    if g.is_empty() {
        return "(no spawned worktree jobs)".to_string();
    }
    let now = unix_now_secs();
    let mut lines = vec!["ID            STATE               NODE     FILES  ELAPSED  TASK".to_string()];
    for j in g.values() {
        let el = j.finished_unix.unwrap_or(now).saturating_sub(j.started_unix);
        lines.push(format!(
            "{:<13} {:<19} {:<8} {:<6} {:>5}s   {}",
            j.id, j.state, truncate_chars(&j.peer_name, 8), j.changed_files.len(), el, truncate_chars(&j.task, 42)
        ));
    }
    lines.join("\n")
}

pub fn inspect_worktree_job(id: &str) -> Result<String, String> {
    let j = global_worktrees()
        .lock()
        .unwrap()
        .get(id)
        .cloned()
        .ok_or_else(|| format!("unknown worktree job: {}", id))?;
    let diff = git_run(&j.wt_dir, &["--no-pager", "diff"]).unwrap_or_default();
    let mut out = format!(
        "Job {} [{}] node={}\nTask: {}\nFiles: {:?}\nSummary: {}\n",
        j.id, j.state, j.peer_name, j.task, j.changed_files, j.answer
    );
    if !j.diag_note.is_empty() {
        out.push_str(&format!("{}\n", j.diag_note));
    }
    if !diff.trim().is_empty() {
        out.push_str(&format!("--- diff ---\n{}", truncate_chars(diff.trim(), 2400)));
    }
    Ok(out)
}

pub fn merge_worktree_job(sess: &AgentSession, data: &mut CodingSessionData, id: &str) -> Result<String, String> {
    let (wt_dir, changed) = {
        let g = global_worktrees().lock().unwrap();
        let j = g.get(id).ok_or_else(|| format!("unknown worktree job: {}", id))?;
        if j.state == "RUNNING" {
            return Err(format!("job {} is still running", id));
        }
        if j.state == "DROPPED" || j.state == "MERGED" {
            return Err(format!("job {} is already {}", id, j.state));
        }
        (j.wt_dir.clone(), j.changed_files.clone())
    };
    let mut snaps = Vec::new();
    let mut merged = Vec::new();
    for rel in &changed {
        let src = wt_dir.join(rel);
        let dst = sess.write_root.join(rel);
        if let Some(snap) = FileSnap::capture(&sess.write_root, &dst) {
            snaps.push(snap);
        }
        if src.is_file() {
            if let Some(par) = dst.parent() {
                fs::create_dir_all(par).map_err(|e| e.to_string())?;
            }
            fs::copy(&src, &dst).map_err(|e| format!("copy {}: {}", rel, e))?;
            if !data.modified_files.iter().any(|f| f == rel) {
                data.modified_files.push(rel.clone());
            }
            merged.push(rel.clone());
        } else if dst.is_file() {
            let _ = fs::remove_file(&dst);
            merged.push(format!("(deleted) {}", rel));
        }
    }
    data.undo_stack.push(TurnFileBackup {
        msg_count_before: data.messages.len(),
        entry_count_before: data.entries.len(),
        files: snaps,
    });
    let _ = git_run(&sess.write_root, &["worktree", "remove", "--force", &wt_dir.to_string_lossy()]);
    if let Some(j) = global_worktrees().lock().unwrap().get_mut(id) {
        j.state = "MERGED".to_string();
    }
    Ok(format!("merged {} ({} file(s), undoable via /undo): {}", id, merged.len(), merged.join(", ")))
}

pub fn drop_worktree_job(sess: &AgentSession, id: &str) -> Result<String, String> {
    let wt_dir = {
        let mut g = global_worktrees().lock().unwrap();
        let j = g.get_mut(id).ok_or_else(|| format!("unknown worktree job: {}", id))?;
        j.state = "DROPPED".to_string();
        j.wt_dir.clone()
    };
    let _ = git_run(&sess.write_root, &["worktree", "remove", "--force", &wt_dir.to_string_lossy()]);
    let _ = fs::remove_dir_all(&wt_dir);
    Ok(format!("dropped {}", id))
}

// ---------------------------------------------------------------------------
// Slash Command Handler
// ---------------------------------------------------------------------------
pub fn handle_slots_slash(sess: &AgentSession, rest: &str) -> Result<String, String> {
    let r = rest.trim();
    if r.is_empty() || r.eq_ignore_ascii_case("status") {
        let val = sess.slot_status()?;
        return Ok(crate::agent::format_slot_status_summary(&val));
    }
    let parts: Vec<&str> = r.split_whitespace().collect();
    let first = parts[0].to_ascii_lowercase();
    let mut body = BTreeMap::new();
    match first.as_str() {
        "fixed" | "off" => {
            body.insert("auto".to_string(), jbool(false));
        }
        "auto" => {
            body.insert("auto".to_string(), jbool(true));
            if let Some(rng) = parts.get(1) {
                if let Some((a, b)) = rng.split_once("..") {
                    if let Ok(mn) = a.trim().parse::<usize>() {
                        body.insert("min_slots".to_string(), jnum(mn.max(1) as f64));
                    }
                    if let Ok(mx) = b.trim().parse::<usize>() {
                        body.insert("max_slots".to_string(), jnum(mx as f64));
                    }
                } else if let Ok(mx) = rng.parse::<usize>() {
                    body.insert("max_slots".to_string(), jnum(mx as f64));
                }
            }
        }
        "wait" => {
            let n_s = parts.get(1).ok_or("usage: /slots wait <N>")?;
            let n = n_s.parse::<usize>().map_err(|_| "usage: /slots wait <N>")?;
            body.insert("n_slots".to_string(), jnum(n as f64));
            body.insert("wait".to_string(), jbool(true));
        }
        s if s.starts_with('+') => {
            let d = s[1..].parse::<isize>().map_err(|_| "usage: /slots +<k>")?;
            body.insert("delta".to_string(), jnum(d as f64));
        }
        s if s.starts_with('-') => {
            let d = s[1..].parse::<isize>().map_err(|_| "usage: /slots -<k>")?;
            body.insert("delta".to_string(), jnum(-(d as f64)));
        }
        other => {
            let n = other.parse::<usize>().map_err(|_| {
                "usage: /slots [status | <N> | +<k> | -<k> | wait <N> | auto [min..max] | fixed]"
            })?;
            body.insert("n_slots".to_string(), jnum(n as f64));
        }
    }
    let val = sess.request_slot_resize(&json::Val::Obj(body))?;
    Ok(crate::agent::format_slot_status_summary(&val))
}

pub fn handle_slash_command(
    sess: &mut AgentSession,
    data: &mut CodingSessionData,
    raw: &str,
) -> Result<String, String> {
    let trimmed = raw.trim();
    let (cmd, rest) = match trimmed.find(char::is_whitespace) {
        Some(i) => (&trimmed[..i], trimmed[i..].trim()),
        None => (trimmed, ""),
    };
    let low = cmd.to_ascii_lowercase();
    match low.as_str() {
        "/help" => Ok(
            "Commands: /build /plan /explore /review | /think <auto|off|low|med|high|xhigh> | \
             /bestof <off|auto|2|3|4> | /slots [status|N|+k|-k|wait N|auto [min..max]|fixed] | /lang <off|auto|ko|en|ja|zh> | /perm <auto|ask> | \
             /compact (Depth-1) | /fork [title] | /new [title] | /sessions | /resume <id> | /undo | /diff | \
             /spawn <task> | /jobs | /job <id> | /merge <id> | /drop <id> | \
             /cluster | /council <question> | /playbook [query|clear] | \
             /ctm init|status|packet|pin|adr|deadend|recall | /clear"
                .to_string(),
        ),
        "/build" => {
            data.mode = CodingMode::Build;
            sess.agent_mode = "build".to_string();
            let _ = data.save(&sess.state_dir);
            Ok("mode -> BUILD (full read/write/shell/Continuum)".to_string())
        }
        "/plan" => {
            data.mode = CodingMode::Plan;
            sess.agent_mode = "plan".to_string();
            let _ = data.save(&sess.state_dir);
            Ok("mode -> PLAN (read-only + planning & Continuum ledger)".to_string())
        }
        "/explore" => {
            data.mode = CodingMode::Explore;
            sess.agent_mode = "explore".to_string();
            let _ = data.save(&sess.state_dir);
            Ok("mode -> EXPLORE (fast read-only Q&A)".to_string())
        }
        "/review" => {
            data.mode = CodingMode::Review;
            sess.agent_mode = "review".to_string();
            let _ = data.save(&sess.state_dir);
            Ok("mode -> REVIEW (code & diff audit)".to_string())
        }
        "/mode" => {
            let m = CodingMode::parse(rest).ok_or("usage: /mode build|plan|explore|review")?;
            data.mode = m;
            sess.agent_mode = m.as_str().to_string();
            let _ = data.save(&sess.state_dir);
            Ok(format!("mode -> {}", m.label_upper()))
        }
        "/think" => {
            if rest.is_empty() {
                return Ok(format!("think={}", data.think));
            }
            let r = rest.to_ascii_lowercase();
            if r != "auto" && ThinkLevel::parse(&r).is_none() {
                return Err("usage: /think auto|off|low|med|high|xhigh".to_string());
            }
            data.think = r.clone();
            let _ = data.save(&sess.state_dir);
            Ok(format!("think -> {}", r))
        }
        "/bestof" => {
            if rest.is_empty() {
                let cur = sess.cfg.get("best_of").map(|v| match v {
                    json::Val::Str(s) => s.clone(),
                    json::Val::Num(n) => (*n as usize).to_string(),
                    _ => "off".into(),
                }).unwrap_or_else(|| "off".into());
                return Ok(format!("best_of={}", cur));
            }
            let r = rest.to_ascii_lowercase();
            let new_val = match r.as_str() {
                "off" | "1" | "none" => json::Val::Num(1.0),
                "auto" => json::Val::Str("auto".into()),
                "2" => json::Val::Num(2.0),
                "3" => json::Val::Num(3.0),
                "4" => json::Val::Num(4.0),
                _ => return Err("usage: /bestof off|auto|2|3|4".to_string()),
            };
            if let json::Val::Obj(ref mut map) = sess.cfg {
                map.insert("best_of".to_string(), new_val);
            }
            Ok(format!("best_of -> {}", r))
        }
        "/slots" => handle_slots_slash(sess, rest),
        "/playbook" => {
            if rest.eq_ignore_ascii_case("clear") {
                crate::agent::clear_playbook(&sess.state_dir)?;
                Ok("mistake_playbook cleared".to_string())
            } else {
                Ok(crate::agent::format_playbook_list(&sess.state_dir, rest))
            }
        }
        "/lang" => {
            if rest.is_empty() {
                return Ok(format!("output_lang={}", if data.output_lang.is_empty() { "off" } else { &data.output_lang }));
            }
            data.output_lang = if rest == "off" { String::new() } else { rest.to_string() };
            let _ = data.save(&sess.state_dir);
            Ok(format!("output_lang -> {}", if data.output_lang.is_empty() { "off" } else { &data.output_lang }))
        }
        "/perm" => {
            if rest.is_empty() {
                return Ok(format!("permission={}", data.permission.as_str()));
            }
            let p = PermissionMode::parse(rest).ok_or("usage: /perm auto|ask")?;
            data.permission = p;
            let _ = data.save(&sess.state_dir);
            Ok(format!("permission -> {}", p.as_str()))
        }
        "/compact" => {
            let msg = data.compact_depth1(sess)?;
            let _ = data.save(&sess.state_dir);
            Ok(msg)
        }
        "/fork" => {
            let mut forked = data.fork(if rest.is_empty() { None } else { Some(rest) });
            forked.save(&sess.state_dir)?;
            *data = forked;
            Ok(format!("forked -> {} ({})", data.id, data.title))
        }
        "/new" => {
            let title = if rest.is_empty() { "new session" } else { rest };
            let mut fresh = CodingSessionData::new(
                new_session_id(""),
                title.to_string(),
                &sess.write_root,
                data.mode,
                data.permission,
                &data.think,
                &data.output_lang,
            );
            fresh.ensure_system_message(sess);
            fresh.save(&sess.state_dir)?;
            *data = fresh;
            Ok(format!("new session -> {}", data.id))
        }
        "/sessions" => {
            let list = CodingSessionData::list_saved(&sess.state_dir);
            if list.is_empty() {
                return Ok("(no saved sessions)".to_string());
            }
            let lines: Vec<String> = list
                .into_iter()
                .take(12)
                .map(|(id, title, upd, n)| format!("{} ({} msgs, {}) — {}", id, n, &upd[..upd.len().min(19)], title))
                .collect();
            Ok(lines.join("\n"))
        }
        "/resume" => {
            if rest.is_empty() {
                return Err("usage: /resume <session_id>".to_string());
            }
            let loaded = CodingSessionData::load(&sess.state_dir, rest)?;
            *data = loaded;
            Ok(format!("resumed {} ({} msgs)", data.id, data.messages.len()))
        }
        "/undo" => {
            let msg = data.undo_last_turn(&sess.write_root)?;
            let _ = data.save(&sess.state_dir);
            Ok(msg)
        }
        "/diff" => {
            let out_s = headless_command("git")
                .arg("-C").arg(&sess.write_root)
                .args(["--no-pager", "status", "-s"])
                .output();
            let out_d = headless_command("git")
                .arg("-C").arg(&sess.write_root)
                .args(["--no-pager", "diff", "--stat"])
                .output();
            let mut txt = String::new();
            if let Ok(o) = out_s {
                let s = String::from_utf8_lossy(&o.stdout);
                if !s.trim().is_empty() { txt.push_str(s.trim_end()); txt.push('\n'); }
            }
            if let Ok(o) = out_d {
                let s = String::from_utf8_lossy(&o.stdout);
                if !s.trim().is_empty() { txt.push_str(s.trim_end()); }
            }
            Ok(if txt.trim().is_empty() { "(working tree clean)".to_string() } else { txt.trim_end().to_string() })
        }
        "/spawn" => spawn_worktree_job(sess, rest),
        "/jobs" => Ok(list_worktree_jobs()),
        "/job" => inspect_worktree_job(rest),
        "/merge" => {
            let msg = merge_worktree_job(sess, data, rest)?;
            let _ = data.save(&sess.state_dir);
            Ok(msg)
        }
        "/drop" => drop_worktree_job(sess, rest),
        "/cluster" => {
            let base = sess
                .cfg
                .get("backend")
                .and_then(|b| b.get("api_base"))
                .and_then(|v| v.as_str())
                .unwrap_or("http://127.0.0.1:8080/v1");
            let key = resolve_api_key(&sess.cfg, &sess.cfg_dir);
            Ok(crate::cluster::format_cluster_table(&sess.cfg, base, &key))
        }
        "/council" | "/consult" => {
            if rest.is_empty() {
                return Err("usage: /council <question>".to_string());
            }
            let base = sess
                .cfg
                .get("backend")
                .and_then(|b| b.get("api_base"))
                .and_then(|v| v.as_str())
                .unwrap_or("http://127.0.0.1:8080/v1");
            let key = resolve_api_key(&sess.cfg, &sess.cfg_dir);
            crate::cluster::run_cluster_council(&sess.cfg, base, &key, &sess.write_root, rest)
        }
        "/clear" => {
            data.entries.clear();
            let _ = data.save(&sess.state_dir);
            Ok("scrollback cleared (use /new to reset context)".to_string())
        }
        "/ctm" | "/memory" => {
            let (sub, arg) = match rest.find(char::is_whitespace) {
                Some(i) => (&rest[..i], rest[i..].trim()),
                None => (rest, ""),
            };
            match sub.to_ascii_lowercase().as_str() {
                "" | "status" => exec_ctm_tool(&sess.continuum, "ctm_status", &jobj(vec![("action", jstr("view"))])),
                "init" => exec_ctm_tool(&sess.continuum, "ctm_status", &jobj(vec![
                    ("action", jstr("init")),
                    ("goal", jstr(if arg.is_empty() { "Long-horizon coding project" } else { arg })),
                    ("profile", jstr(sess.continuum_profile_for_ctx())),
                ])),
                "packet" => compile_packet(&sess.continuum).map(|p| p.markdown),
                "pin" => exec_ctm_tool(&sess.continuum, "ctm_record", &jobj(vec![("kind", jstr("invariant")), ("text", jstr(arg))])),
                "adr" => exec_ctm_tool(&sess.continuum, "ctm_record", &jobj(vec![("kind", jstr("decision")), ("text", jstr(arg))])),
                "deadend" | "de" => exec_ctm_tool(&sess.continuum, "ctm_record", &jobj(vec![("kind", jstr("dead_end")), ("text", jstr(arg))])),
                "recall" => {
                    if arg.starts_with("ev:") || (arg.len() == 12 && arg.bytes().all(|b| b.is_ascii_hexdigit())) {
                        exec_ctm_tool(&sess.continuum, "ctm_recall", &jobj(vec![("ev_id", jstr(arg))]))
                    } else {
                        exec_ctm_tool(&sess.continuum, "ctm_recall", &jobj(vec![("query", jstr(arg))]))
                    }
                }
                _ => Err("usage: /ctm init|status|packet|pin|adr|deadend|recall".to_string()),
            }
        }
        other => Err(format!("unknown command '{}' (try /help)", other)),
    }
}

// ---------------------------------------------------------------------------
// TUI Interactive Controller (embedded inside `TuiState` for Tab `[2] Code Agent`)
// ---------------------------------------------------------------------------
#[derive(Clone, Default)]
pub struct CodeLaunchOpts {
    pub session_id: Option<String>,
    pub continue_latest: bool,
    pub fork_id: Option<String>,
    pub mode: Option<CodingMode>,
    pub permission: Option<PermissionMode>,
    pub think: Option<String>,
    pub output_lang: Option<String>,
    pub inprocess_server: Option<Arc<crate::server::ServerState>>,
}

pub struct TuiCodingController {
    pub cfg: json::Val,
    pub cfg_dir: PathBuf,
    pub data: Arc<Mutex<CodingSessionData>>,
    pub live: Arc<Mutex<CodingLiveView>>,
    pub perm_gate: Arc<(Mutex<PermWait>, Condvar)>,
    pub cancel: Arc<AtomicBool>,
    pub inprocess_server: Option<Arc<crate::server::ServerState>>,
    pub input_buf: String,
    pub cursor_chars: usize,
    pub history: Vec<String>,
    pub history_idx: Option<usize>,
    pub scroll: usize,
    pub fold_think: bool,
}

impl Default for TuiCodingController {
    fn default() -> Self {
        let cfg = crate::agent::default_agent_config();
        Self::new(cfg, PathBuf::from("."), None)
    }
}

impl TuiCodingController {
    pub fn new(cfg: json::Val, cfg_dir: PathBuf, launch: Option<CodeLaunchOpts>) -> Self {
        let sess = AgentSession::new(cfg.clone(), cfg_dir.clone());
        let lo = launch.unwrap_or_default();
        let def_mode = lo.mode.unwrap_or_else(|| {
            cfg.get("coding").and_then(|c| c.get("mode")).and_then(|v| v.as_str()).and_then(CodingMode::parse).unwrap_or(CodingMode::Build)
        });
        let def_perm = lo.permission.unwrap_or_else(|| {
            cfg.get("coding").and_then(|c| c.get("permission")).and_then(|v| v.as_str()).and_then(PermissionMode::parse).unwrap_or(PermissionMode::Auto)
        });
        let def_think = lo.think.unwrap_or_else(|| {
            cfg.get("think").and_then(|v| v.as_str()).unwrap_or("auto").to_string()
        });
        let def_lang = lo.output_lang.unwrap_or_else(|| {
            cfg.get("output_lang").and_then(|v| v.as_str()).unwrap_or("").to_string()
        });

        let mut data = if let Some(ref fid) = lo.fork_id {
            CodingSessionData::load(&sess.state_dir, fid)
                .map(|s| s.fork(None))
                .unwrap_or_else(|_| CodingSessionData::new(new_session_id(""), "new session".into(), &sess.write_root, def_mode, def_perm, &def_think, &def_lang))
        } else if let Some(ref sid) = lo.session_id {
            CodingSessionData::load(&sess.state_dir, sid)
                .unwrap_or_else(|_| CodingSessionData::new(sanitize_session_id(sid), "new session".into(), &sess.write_root, def_mode, def_perm, &def_think, &def_lang))
        } else if lo.continue_latest {
            CodingSessionData::load_latest(&sess.state_dir)
                .unwrap_or_else(|| CodingSessionData::new(new_session_id(""), "new session".into(), &sess.write_root, def_mode, def_perm, &def_think, &def_lang))
        } else {
            CodingSessionData::new(new_session_id(""), "new session".into(), &sess.write_root, def_mode, def_perm, &def_think, &def_lang)
        };
        data.mode = def_mode;
        data.permission = def_perm;
        data.think = def_think;
        if !def_lang.is_empty() {
            data.output_lang = def_lang;
        }
        let live = CodingLiveView {
            running: false,
            session_id: data.id.clone(),
            session_title: data.title.clone(),
            mode: data.mode.label_upper().to_string(),
            permission: data.permission.as_str().to_string(),
            think: data.think.clone(),
            output_lang: data.output_lang.clone(),
            entries: data.entries.clone(),
            undo_depth: data.undo_stack.len(),
            modified_files: data.modified_files.clone(),
            last_prompt_tokens: data.last_prompt_tokens,
            compactions: data.compactions,
            continuum: sess.continuum.summary(),
            ..Default::default()
        };
        Self {
            cfg,
            cfg_dir,
            data: Arc::new(Mutex::new(data)),
            live: Arc::new(Mutex::new(live)),
            perm_gate: Arc::new((Mutex::new(PermWait::default()), Condvar::new())),
            cancel: Arc::new(AtomicBool::new(false)),
            inprocess_server: lo.inprocess_server,
            input_buf: String::new(),
            cursor_chars: 0,
            history: Vec::new(),
            history_idx: None,
            scroll: 0,
            fold_think: true,
        }
    }

    pub fn snapshot(&self) -> CodingLiveView {
        self.live.lock().unwrap().clone()
    }

    pub fn is_running(&self) -> bool {
        self.live.lock().unwrap().running
    }

    pub fn has_pending_perm(&self) -> bool {
        self.live.lock().unwrap().pending_perm.is_some()
    }

    pub fn respond_permission(&self, dec: PermissionDecision) {
        let (lock, cv) = &*self.perm_gate;
        let mut g = lock.lock().unwrap();
        if g.pending.is_some() {
            g.decision = Some(dec);
            cv.notify_all();
        }
    }

    pub fn cancel_turn(&self) {
        self.cancel.store(true, Ordering::SeqCst);
        self.respond_permission(PermissionDecision::Deny);
    }

    pub fn insert_char(&mut self, c: char) {
        let bi = char_to_byte_idx(&self.input_buf, self.cursor_chars);
        self.input_buf.insert(bi, c);
        self.cursor_chars += 1;
    }

    pub fn backspace(&mut self) {
        if self.cursor_chars == 0 {
            return;
        }
        let end = char_to_byte_idx(&self.input_buf, self.cursor_chars);
        let start = char_to_byte_idx(&self.input_buf, self.cursor_chars - 1);
        self.input_buf.replace_range(start..end, "");
        self.cursor_chars -= 1;
    }

    pub fn delete_char(&mut self) {
        let len_c = self.input_buf.chars().count();
        if self.cursor_chars >= len_c {
            return;
        }
        let start = char_to_byte_idx(&self.input_buf, self.cursor_chars);
        let end = char_to_byte_idx(&self.input_buf, self.cursor_chars + 1);
        self.input_buf.replace_range(start..end, "");
    }

    pub fn move_left(&mut self) {
        self.cursor_chars = self.cursor_chars.saturating_sub(1);
    }

    pub fn move_right(&mut self) {
        let n = self.input_buf.chars().count();
        if self.cursor_chars < n {
            self.cursor_chars += 1;
        }
    }

    pub fn move_home(&mut self) {
        self.cursor_chars = 0;
    }

    pub fn move_end(&mut self) {
        self.cursor_chars = self.input_buf.chars().count();
    }

    pub fn history_prev(&mut self) {
        if self.history.is_empty() {
            return;
        }
        let next = match self.history_idx {
            None => self.history.len() - 1,
            Some(i) => i.saturating_sub(1),
        };
        self.history_idx = Some(next);
        self.input_buf = self.history[next].clone();
        self.cursor_chars = self.input_buf.chars().count();
    }

    pub fn history_next(&mut self) {
        let Some(cur) = self.history_idx else { return };
        if cur + 1 >= self.history.len() {
            self.history_idx = None;
            self.input_buf.clear();
            self.cursor_chars = 0;
        } else {
            let next = cur + 1;
            self.history_idx = Some(next);
            self.input_buf = self.history[next].clone();
            self.cursor_chars = self.input_buf.chars().count();
        }
    }

    pub fn autocomplete_slash(&mut self) -> bool {
        if !self.input_buf.starts_with('/') || self.input_buf.contains(' ') {
            return false;
        }
        let low = self.input_buf.to_ascii_lowercase();
        let matches: Vec<&str> = SLASH_COMMANDS.iter().copied().filter(|c| c.starts_with(&low)).collect();
        if matches.len() == 1 {
            self.input_buf = format!("{} ", matches[0]);
            self.cursor_chars = self.input_buf.chars().count();
            return true;
        }
        if !matches.is_empty() {
            self.live.lock().unwrap().last_notice = matches.join(" ");
            return true;
        }
        false
    }

    pub fn cycle_mode(&mut self) -> String {
        let mut d = self.data.lock().unwrap();
        d.mode = d.mode.cycle();
        let label = d.mode.label_upper().to_string();
        let mut lv = self.live.lock().unwrap();
        lv.mode = label.clone();
        lv.last_notice = format!("mode={}", label);
        label
    }

    pub fn submit(&mut self, text: String) {
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        if self.history.last().map(|s| s != &trimmed).unwrap_or(true) {
            self.history.push(trimmed.clone());
            if self.history.len() > 64 {
                self.history.remove(0);
            }
        }
        self.history_idx = None;
        self.scroll = 0;

        if trimmed.starts_with('/') {
            let mut sess = AgentSession::new(self.cfg.clone(), self.cfg_dir.clone());
            let mut d = self.data.lock().unwrap();
            let res = handle_slash_command(&mut sess, &mut d, &trimmed);
            let msg = match res {
                Ok(o) => { d.push_entry(EntryKind::System, &trimmed, &o, true); o }
                Err(e) => { d.push_entry(EntryKind::System, &trimmed, &e, false); format!("ERR: {}", e) }
            };
            let mut lv = self.live.lock().unwrap();
            lv.session_id = d.id.clone();
            lv.session_title = d.title.clone();
            lv.mode = d.mode.label_upper().to_string();
            lv.permission = d.permission.as_str().to_string();
            lv.think = d.think.clone();
            lv.output_lang = d.output_lang.clone();
            lv.entries = d.entries.clone();
            lv.undo_depth = d.undo_stack.len();
            lv.modified_files = d.modified_files.clone();
            lv.last_prompt_tokens = d.last_prompt_tokens;
            lv.compactions = d.compactions;
            lv.continuum = sess.continuum.summary();
            lv.last_notice = truncate_chars(msg.lines().next().unwrap_or(""), 60);
            return;
        }

        if self.is_running() {
            self.live.lock().unwrap().last_notice = "turn in progress (Esc to cancel)".to_string();
            return;
        }
        let cfg = self.cfg.clone();
        let cfg_dir = self.cfg_dir.clone();
        let data_arc = Arc::clone(&self.data);
        let live_arc = Arc::clone(&self.live);
        let gate_arc = Arc::clone(&self.perm_gate);
        let cancel_arc = Arc::clone(&self.cancel);
        let inproc = self.inprocess_server.clone();
        live_arc.lock().unwrap().running = true;
        std::thread::spawn(move || {
            let mut sess = AgentSession::new(cfg, cfg_dir);
            sess.inprocess_server = inproc;
            sess.interactive = true;
            let mut hooks = TurnHooks {
                live: Some(Arc::clone(&live_arc)),
                perm_gate: gate_arc,
                always_allow_tools: BTreeSet::new(),
                cancel: cancel_arc,
                print_stdout: false,
            };
            let mut d = data_arc.lock().unwrap();
            let res = run_coding_turn(&mut sess, &mut d, &trimmed, 24, &mut hooks);
            let mut lv = live_arc.lock().unwrap();
            lv.running = false;
            lv.live_reasoning.clear();
            lv.live_content.clear();
            lv.pending_perm = None;
            lv.entries = d.entries.clone();
            lv.undo_depth = d.undo_stack.len();
            lv.modified_files = d.modified_files.clone();
            lv.last_prompt_tokens = d.last_prompt_tokens;
            lv.compactions = d.compactions;
            lv.continuum = sess.continuum.summary();
            if let Err(e) = res {
                let em = redact_secrets(&e);
                d.push_entry(EntryKind::System, "error", &em, false);
                lv.entries = d.entries.clone();
                lv.last_notice = truncate_chars(&em, 60);
            } else {
                lv.last_notice = "done".to_string();
            }
        });
    }
}

fn char_to_byte_idx(s: &str, ci: usize) -> usize {
    s.char_indices().nth(ci).map(|(b, _)| b).unwrap_or(s.len())
}

// ---------------------------------------------------------------------------
// CLI Entrypoint: `ferrum code` / `ferrum chat`
// ---------------------------------------------------------------------------
pub fn print_code_help() {
    println!(
        "ferrum code (chat) v{} — unified interactive coding agent + Continuum 4-tier memory + TUI\n\
         \n\
         Usage:\n\
           ferrum code [WORKSPACE_DIR] [options]      (launches FERRUM · STUDIO on Tab [2] Code Agent;\n\
                                              workspace defaults to the git project root of cwd)\n\
           ferrum code --repl [options]               (streaming terminal REPL)\n\
           ferrum code -p \"<prompt>\" [options]        (single persistent turn, prints answer & exits)\n\
         \n\
         Options:\n\
           -c, --config PATH        Load ferrum-harness.json\n\
           -w, --workspace DIR      Override workspace directory\n\
           --api-base URL           Inference server URL (default: http://127.0.0.1:8080/v1)\n\
           -m, --model-path PATH    In-process GGUF fusion (zero HTTP)\n\
           --model ID               Override model alias\n\
           -C, --continue           Resume most recent coding session\n\
           -s, --session ID         Resume/create named session\n\
           --fork ID                Fork existing session into a new branch\n\
           --mode MODE              build | plan | explore | review (default: build)\n\
           --perm MODE              auto | ask (default: auto)\n\
           --think LEVEL            auto | off | low | med | high | xhigh\n\
           --lang SPEC              output_lang guard (off|auto|ko|en|ja|zh|...)\n\
           -p, --prompt, --once TXT Run one coding turn against the session and exit\n\
           --repl                   Run plain streaming terminal REPL instead of TUI\n\
           --json                   Print JSON summary in -p/--once mode",
        FERRUM_VERSION
    );
}

pub fn run_cli_code(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_code_help();
        return 0;
    }
    let mut cfg_path: Option<String> = None;
    let mut ws_ovr: Option<String> = None;
    let mut api_base_ovr: Option<String> = None;
    let mut model_ovr: Option<String> = None;
    let mut gguf_path: Option<String> = None;
    let mut session_id: Option<String> = None;
    let mut fork_id: Option<String> = None;
    let mut continue_latest = false;
    let mut mode: Option<CodingMode> = None;
    let mut permission: Option<PermissionMode> = None;
    let mut think: Option<String> = None;
    let mut output_lang: Option<String> = None;
    let mut single_prompt: Option<String> = None;
    let mut repl = false;
    let mut json_out = false;
    let mut install_ide: Option<String> = None;
    let mut print_ide = false;
    let mut acp_stdio = false;
    let mut tui_pass = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize| -> String {
            if *idx + 1 < args.len() { *idx += 1; args[*idx].clone() } else { String::new() }
        };
        match a {
            "-c" | "--config" => { let v = next(&mut i); tui_pass.push("-c".into()); tui_pass.push(v.clone()); cfg_path = Some(v); }
            "-w" | "--workspace" => ws_ovr = Some(next(&mut i)),
            "--api-base" => { let v = next(&mut i); tui_pass.push("--api-base".into()); tui_pass.push(v.clone()); api_base_ovr = Some(v); }
            "-m" | "--model-path" => gguf_path = Some(next(&mut i)),
            "--model" => model_ovr = Some(next(&mut i)),
            "-C" | "--continue" => continue_latest = true,
            "-s" | "--session" => session_id = Some(next(&mut i)),
            "--fork" => fork_id = Some(next(&mut i)),
            "--mode" => mode = CodingMode::parse(&next(&mut i)),
            "--perm" => permission = PermissionMode::parse(&next(&mut i)),
            "--think" => think = Some(next(&mut i)),
            "--lang" => output_lang = Some(next(&mut i)),
            "-p" | "--prompt" | "--once" => single_prompt = Some(next(&mut i)),
            "--repl" => repl = true,
            "--json" => json_out = true,
            "--install-ide" => install_ide = Some(next(&mut i)),
            "--print" => print_ide = true,
            "--acp-stdio" => acp_stdio = true,
            other if !other.starts_with('-') && ws_ovr.is_none() => ws_ovr = Some(other.to_string()),
            _ => {}
        }
        i += 1;
    }

    if let Some(target) = install_ide {
        let ws = ws_ovr
            .as_deref()
            .map(expand_tilde)
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let base = api_base_ovr.as_deref().unwrap_or("http://127.0.0.1:8080/v1");
        return match crate::ide_bridge::install_ide_configs(&target, &ws, base, print_ide) {
            Ok(msg) => { println!("{}", msg); 0 }
            Err(e) => { eprintln!("ferrum code --install-ide: {}", e); 1 }
        };
    }

    if acp_stdio {
        let (mut cfg, cfg_dir) = load_coding_agent_config(cfg_path.as_deref(), ws_ovr.as_deref());
        if let json::Val::Obj(ref mut cm) = cfg {
            if let Some(ws) = ws_ovr {
                let w = expand_tilde(&ws).to_string_lossy().into_owned();
                cm.insert("write_root".into(), jstr(&w));
                cm.insert("cwd".into(), jstr(&w));
            }
            if let Some(ab) = api_base_ovr {
                let mut bm = match cm.get("backend") {
                    Some(json::Val::Obj(ex)) => ex.clone(),
                    _ => BTreeMap::new(),
                };
                bm.insert("api_base".into(), jstr(ab));
                cm.insert("backend".into(), json::Val::Obj(bm));
            }
        }
        return crate::ide_bridge::run_acp_stdio(cfg, cfg_dir);
    }

    let inproc = gguf_path.and_then(|mp| {
        let eng = crate::hybrid::HybridEngine::init(crate::hybrid::BackendChoice::Auto, None, crate::os::cpu_threads(), None);
        let mut opts = crate::model::LoadOptions::default();
        opts.n_ctx = 65536;
        opts.n_slots = 1;
        match crate::model::Model::load(&mp, eng, opts, model_ovr.clone()) {
            Ok(m) => Some(Arc::new(crate::server::ServerState::new_with_options(Arc::new(m), None, false, None))),
            Err(e) => {
                eprintln!("ferrum code: failed loading {}: {}", mp, e);
                None
            }
        }
    });

    if !repl && single_prompt.is_none() {
        let launch = CodeLaunchOpts {
            session_id,
            continue_latest,
            fork_id,
            mode,
            permission,
            think,
            output_lang,
            inprocess_server: inproc,
        };
        // No directory setting needed: default to the project root
        // detected from cwd; an explicit DIR/-w still wins.
        let ws = ws_ovr
            .map(|w| expand_tilde(&w))
            .unwrap_or_else(|| {
                detect_project_root(
                    &std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
                )
            });
        let _ = std::env::set_current_dir(&ws);
        tui_pass.push("-w".into());
        tui_pass.push(ws.to_string_lossy().into_owned());
        return crate::tui::run_tui_with_options(&tui_pass, 1, true, Some(launch));
    }

    let (mut cfg, cfg_dir) = load_coding_agent_config(cfg_path.as_deref(), ws_ovr.as_deref());
    if let json::Val::Obj(ref mut cm) = cfg {
        if let Some(u) = api_base_ovr { cm.insert("api_base".to_string(), jstr(u)); }
        if let Some(m) = model_ovr { cm.insert("model".to_string(), jstr(m)); }
        if let Some(ref l) = output_lang { cm.insert("output_lang".to_string(), jstr(l)); }
    }
    let mut sess = AgentSession::new(cfg.clone(), cfg_dir);
    sess.inprocess_server = inproc;
    sess.interactive = true;

    let dm = mode.unwrap_or(CodingMode::Build);
    let dp = permission.unwrap_or(PermissionMode::Auto);
    let dt = think.unwrap_or_else(|| "auto".to_string());
    let dl = output_lang.unwrap_or_default();
    let mut data = if let Some(ref fid) = fork_id {
        match CodingSessionData::load(&sess.state_dir, fid) {
            Ok(s) => s.fork(None),
            Err(e) => { eprintln!("error: {}", e); return 1; }
        }
    } else if let Some(ref sid) = session_id {
        CodingSessionData::load(&sess.state_dir, sid)
            .unwrap_or_else(|_| CodingSessionData::new(sanitize_session_id(sid), "new session".into(), &sess.write_root, dm, dp, &dt, &dl))
    } else if continue_latest {
        CodingSessionData::load_latest(&sess.state_dir)
            .unwrap_or_else(|| CodingSessionData::new(new_session_id(""), "new session".into(), &sess.write_root, dm, dp, &dt, &dl))
    } else {
        CodingSessionData::new(new_session_id(""), "new session".into(), &sess.write_root, dm, dp, &dt, &dl)
    };
    data.mode = dm;
    data.permission = dp;
    data.think = dt;
    if !dl.is_empty() { data.output_lang = dl; }

    let mut hooks = TurnHooks::standalone(!json_out);
    if let Some(prompt) = single_prompt {
        let res = if prompt.trim().starts_with('/') {
            handle_slash_command(&mut sess, &mut data, prompt.trim())
        } else {
            run_coding_turn(&mut sess, &mut data, &prompt, 24, &mut hooks)
        };
        return match res {
            Ok(ans) => {
                if json_out {
                    println!(
                        "{}",
                        jobj(vec![
                            ("session_id", jstr(&data.id)),
                            ("mode", jstr(data.mode.as_str())),
                            ("answer", jstr(&ans)),
                            ("prompt_tokens", jnum(data.total_prompt_tokens as f64)),
                            ("completion_tokens", jnum(data.total_completion_tokens as f64)),
                            ("compactions", jnum(data.compactions as f64)),
                            ("modified_files", json::Val::Arr(data.modified_files.iter().map(|s| jstr(s)).collect())),
                        ]).to_json()
                    );
                } else if prompt.trim().starts_with('/') {
                    println!("{}", ans);
                }
                0
            }
            Err(e) => {
                eprintln!("error: {}", e);
                1
            }
        };
    }

    println!(
        "ferrum code v{} — session={} mode={} (type /help for commands, 'exit' to quit)",
        FERRUM_VERSION, data.id, data.mode.label_upper()
    );
    let stdin = io::stdin();
    loop {
        print!("{} [{}]> ", data.mode.label_upper(), data.id);
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let t = line.trim();
        if t.is_empty() { continue; }
        if matches!(t, "exit" | "quit" | ":q") { break; }
        let res = if t.starts_with('/') {
            handle_slash_command(&mut sess, &mut data, t)
        } else {
            run_coding_turn(&mut sess, &mut data, t, 24, &mut hooks)
        };
        match res {
            Ok(o) if t.starts_with('/') => println!("{}", o),
            Ok(_) => {}
            Err(e) => eprintln!("error: {}", e),
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Unit & End-to-End Chunked SSE Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;
    use std::thread;

    fn temp_ws(label: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "ferrum_code_test_{}_{}_{}",
            label,
            std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn write_chunk(s: &mut TcpStream, data: &str) {
        let hdr = format!("{:x}\r\n", data.len());
        let _ = s.write_all(hdr.as_bytes());
        let _ = s.write_all(data.as_bytes());
        let _ = s.write_all(b"\r\n");
    }

    #[test]
    fn coding_agent_modes_streaming_sse_fork_compact_undo_and_permission_e2e() {
        let ws = temp_ws("e2e");
        fs::create_dir_all(ws.join("src")).unwrap();
        let target = ws.join("src/lib.rs");
        fs::write(&target, "pub fn answer() -> i32 { 1 }\n").unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let call_n = Arc::new(AtomicUsize::new(0));
        let cn = Arc::clone(&call_n);
        let saw_at_file = Arc::new(AtomicBool::new(false));
        let saf = Arc::clone(&saw_at_file);

        let srv = thread::spawn(move || {
            for stream_res in listener.incoming().take(24) {
                let Ok(mut s) = stream_res else { break };
                let mut reader = BufReader::new(s.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 { continue; }
                let mut clen = 0usize;
                loop {
                    let mut h = String::new();
                    if reader.read_line(&mut h).unwrap_or(0) == 0 || h.trim().is_empty() { break; }
                    if let Some((k, v)) = h.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            clen = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; clen];
                if clen > 0 { let _ = reader.read_exact(&mut body); }
                let btxt = String::from_utf8_lossy(&body);
                if btxt.contains("pub fn answer() -> i32 { 1 }") && btxt.contains("---[@src/lib.rs") {
                    saf.store(true, Ordering::SeqCst);
                }

                if req_line.starts_with("GET /health") {
                    let rb = r#"{"status":"ok"}"#;
                    let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", rb.len(), rb).as_bytes());
                } else if req_line.starts_with("GET /props") {
                    let rb = r#"{"total_slots":1,"default_generation_settings":{"n_ctx":16384}}"#;
                    let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", rb.len(), rb).as_bytes());
                } else if req_line.starts_with("GET /v1/models") {
                    let rb = r#"{"data":[{"id":"mock-code"}]}"#;
                    let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", rb.len(), rb).as_bytes());
                } else if req_line.starts_with("POST ") {
                    let n = cn.fetch_add(1, Ordering::SeqCst);
                    let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
                    match n {
                        // Call 0: stream reasoning + tool_call to edit src/lib.rs
                        0 => {
                            write_chunk(&mut s, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"checking edit\"}}]}\n\n");
                            write_chunk(&mut s, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c1\",\"function\":{\"name\":\"edit_file\",\"arguments\":\"{\\\"path\\\":\\\"src/lib.rs\\\",\\\"old\\\":\\\"1\\\",\\\"new\\\":\\\"42\\\"}\"}}]}}]}\n\n");
                            write_chunk(&mut s, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":120,\"completion_tokens\":20}}\n\n");
                            write_chunk(&mut s, "data: [DONE]\n\n");
                        }
                        // Call 1: finish build turn with streamed content tokens
                        1 => {
                            write_chunk(&mut s, "data: {\"choices\":[{\"delta\":{\"content\":\"Updated answer\"}}]}\n\n");
                            write_chunk(&mut s, "data: {\"choices\":[{\"delta\":{\"content\":\" to 42.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":150,\"completion_tokens\":10}}\n\n");
                            write_chunk(&mut s, "data: [DONE]\n\n");
                        }
                        // Call 2: in Ask permission mode, attempt write_file (will be denied!)
                        2 => {
                            write_chunk(&mut s, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"c2\",\"function\":{\"name\":\"write_file\",\"arguments\":\"{\\\"path\\\":\\\"src/blocked.rs\\\",\\\"content\\\":\\\"nope\\\"}\"}}]}}]}\n\n");
                            write_chunk(&mut s, "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n");
                            write_chunk(&mut s, "data: [DONE]\n\n");
                        }
                        _ => {
                            write_chunk(&mut s, "data: {\"choices\":[{\"delta\":{\"content\":\"Permission respected.\"},\"finish_reason\":\"stop\"}]}\n\n");
                            write_chunk(&mut s, "data: [DONE]\n\n");
                            let _ = s.write_all(b"0\r\n\r\n");
                            let _ = s.flush();
                            break;
                        }
                    }
                    let _ = s.write_all(b"0\r\n\r\n");
                    let _ = s.flush();
                }
            }
        });

        let cfg = json::parse(&format!(
            r#"{{"write_root":"{}","api_base":"http://127.0.0.1:{}/v1","continuum":{{"enabled":true,"profile":"16k"}}}}"#,
            ws.to_string_lossy().replace('\\', "/"),
            port
        )).unwrap();
        let mut sess = AgentSession::new(cfg.clone(), ws.clone());
        sess.quiet_io = true;
        let mut data = CodingSessionData::new("ses-test".into(), "demo".into(), &ws, CodingMode::Build, PermissionMode::Auto, "low", "");

        // 1. Live chunked SSE turn with @file mention expansion + edit_file
        let mut hooks = TurnHooks::standalone(false);
        let ans = run_coding_turn(&mut sess, &mut data, "Update @src/lib.rs:1-1 to return 42", 4, &mut hooks).unwrap();
        assert_eq!(ans, "Updated answer to 42.");
        assert!(saw_at_file.load(Ordering::SeqCst), "@src/lib.rs mention was not expanded");
        assert!(fs::read_to_string(&target).unwrap().contains("42"));
        assert_eq!(data.undo_stack.len(), 1);

        // 2. /fork & /compact Depth-1 persistence
        let fork_msg = handle_slash_command(&mut sess, &mut data, "/fork experiment").unwrap();
        assert!(fork_msg.contains("forked ->"));
        let forked_id = data.id.clone();
        let cmp_msg = handle_slash_command(&mut sess, &mut data, "/compact").unwrap();
        assert!(cmp_msg.contains("Depth-1 compacted"));
        let reloaded = CodingSessionData::load(&sess.state_dir, &forked_id).unwrap();
        assert_eq!(reloaded.compactions, 1);

        // 3. /undo restores src/lib.rs byte-for-byte
        let undo_msg = handle_slash_command(&mut sess, &mut data, "/undo").unwrap();
        assert!(undo_msg.contains("restored src/lib.rs"));
        assert!(fs::read_to_string(&target).unwrap().contains("{ 1 }"));

        // 4. Ask permission mode denies write_file cleanly via live Condvar gate
        data.permission = PermissionMode::Ask;
        let live = Arc::new(Mutex::new(CodingLiveView::default()));
        let perm_gate = Arc::new((Mutex::new(PermWait::default()), Condvar::new()));
        let mut ask_hooks = TurnHooks {
            live: Some(Arc::clone(&live)),
            perm_gate: Arc::clone(&perm_gate),
            always_allow_tools: BTreeSet::new(),
            cancel: Arc::new(AtomicBool::new(false)),
            print_stdout: false,
        };
        let deny_thread = thread::spawn(move || {
            for _ in 0..50 {
                thread::sleep(Duration::from_millis(20));
                let (lock, cv) = &*perm_gate;
                let mut g = lock.lock().unwrap();
                if g.pending.is_some() {
                    g.decision = Some(PermissionDecision::Deny);
                    cv.notify_all();
                    break;
                }
            }
        });
        let ans2 = run_coding_turn(&mut sess, &mut data, "Create src/blocked.rs", 4, &mut ask_hooks).unwrap();
        let _ = deny_thread.join();
        assert_eq!(ans2, "Permission respected.");
        assert!(!ws.join("src/blocked.rs").exists(), "denied write_file must not create file");

        // 5. /bestof and /playbook slash commands
        let bo_msg = handle_slash_command(&mut sess, &mut data, "/bestof auto").unwrap();
        assert!(bo_msg.contains("auto"), "{}", bo_msg);
        assert_eq!(handle_slash_command(&mut sess, &mut data, "/bestof").unwrap(), "best_of=auto");
        let pb_empty = handle_slash_command(&mut sess, &mut data, "/playbook").unwrap();
        assert!(pb_empty.contains("empty"), "{}", pb_empty);
        assert!(handle_slash_command(&mut sess, &mut data, "/playbook clear").unwrap().contains("cleared"));

        // 6. /slots slash command (in-process ServerState hot-swap)
        let gguf_p = std::env::temp_dir().join(format!("ferrum_ca_v027_{}.gguf", std::process::id()));
        {
            let mut b = Vec::new();
            let push_str = |v: &mut Vec<u8>, s: &str| {
                v.extend_from_slice(&(s.len() as u64).to_le_bytes());
                v.extend_from_slice(s.as_bytes());
            };
            b.extend_from_slice(b"GGUF");
            b.extend_from_slice(&3u32.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b.extend_from_slice(&6u64.to_le_bytes());
            push_str(&mut b, "general.architecture"); b.extend_from_slice(&8u32.to_le_bytes()); push_str(&mut b, "llama");
            push_str(&mut b, "llama.embedding_length"); b.extend_from_slice(&4u32.to_le_bytes()); b.extend_from_slice(&16u32.to_le_bytes());
            push_str(&mut b, "llama.block_count"); b.extend_from_slice(&4u32.to_le_bytes()); b.extend_from_slice(&1u32.to_le_bytes());
            push_str(&mut b, "llama.attention.head_count"); b.extend_from_slice(&4u32.to_le_bytes()); b.extend_from_slice(&2u32.to_le_bytes());
            push_str(&mut b, "llama.attention.head_count_kv"); b.extend_from_slice(&4u32.to_le_bytes()); b.extend_from_slice(&2u32.to_le_bytes());
            push_str(&mut b, "llama.context_length"); b.extend_from_slice(&4u32.to_le_bytes()); b.extend_from_slice(&64u32.to_le_bytes());
            fs::write(&gguf_p, b).unwrap();
        }
        let eng = crate::hybrid::HybridEngine::init(crate::hybrid::BackendChoice::Cpu, None, 1, None);
        let mut opts = crate::model::LoadOptions::default();
        opts.n_slots = 1;
        opts.n_ctx = 64;
        if let Ok(m) = crate::model::Model::load(&gguf_p, eng, opts, Some("ca-slots".to_string())) {
            let st_s = Arc::new(crate::server::ServerState::new_with_options(Arc::new(m), None, true, None));
            sess.inprocess_server = Some(Arc::clone(&st_s));
            let s0 = handle_slash_command(&mut sess, &mut data, "/slots").unwrap();
            assert!(s0.contains("active=1"), "{}", s0);
            let s1 = handle_slash_command(&mut sess, &mut data, "/slots 3").unwrap();
            assert!(s1.contains("active=3"), "{}", s1);
            let s2 = handle_slash_command(&mut sess, &mut data, "/slots -1").unwrap();
            assert!(s2.contains("active=2"), "{}", s2);
            let s3 = handle_slash_command(&mut sess, &mut data, "/slots auto 1..4").unwrap();
            assert!(s3.contains("auto=on") && s3.contains("max_cap=4"), "{}", s3);
            sess.inprocess_server = None;
        }
        let _ = fs::remove_file(&gguf_p);

        let _ = srv.join();
        let _ = fs::remove_dir_all(&ws);
    }
}
