//! Zero-dependency thinking-aware output-language constraint engine.
//!
//! Enforces allowed Unicode scripts ONLY on visible output tokens (never inside
//! `<think>...</think>`, Gemma 4 `<|thought>...<channel|>`, or Muse Glimmer
//! `to=self...<|eom|>` reasoning blocks), while preserving ASCII code/JSON/XML,
//! math/Greek/arrow/box-drawing/Braille symbols, East-Asian brackets, Emoji,
//! special/stop tokens, and optional prompt-context character exemptions.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::tokenizer::Tokenizer;

pub const SCRIPT_COMMON: u16 = 0;
pub const SCRIPT_LATIN: u16 = 1 << 0;
pub const SCRIPT_KO: u16 = 1 << 1;
pub const SCRIPT_HAN: u16 = 1 << 2;
pub const SCRIPT_JA_KANA: u16 = 1 << 3;
pub const SCRIPT_CYRILLIC: u16 = 1 << 4;
pub const SCRIPT_ARABIC: u16 = 1 << 5;
pub const SCRIPT_HEBREW: u16 = 1 << 6;
pub const SCRIPT_INDIC: u16 = 1 << 7;
pub const SCRIPT_SEA: u16 = 1 << 8;
pub const SCRIPT_OTHER: u16 = 1 << 9;

/// Exact Unicode script ranges (sorted, non-overlapping within each category where possible).
/// `COMMON` is implicitly always allowed and never masked.
const RANGES_HAN: &[(u32, u32)] = &[
    (0x2E80, 0x2FDF),
    (0x3001, 0x3007), // 、 。 〃 〄 々 〆 〇
    (0x3100, 0x312F),
    (0x3190, 0x31BF),
    (0x3400, 0x4DBF),
    (0x4DC0, 0x4DFF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0xFE30, 0xFE4F),
    (0xFF01, 0xFF01), // ！
    (0xFF08, 0xFF09), // （ ）
    (0xFF0C, 0xFF0C), // ，
    (0xFF1A, 0xFF1B), // ： ；
    (0xFF1F, 0xFF1F), // ？
    (0x20000, 0x323AF),
];

const RANGES_KO: &[(u32, u32)] = &[
    (0x1100, 0x11FF),
    (0x3130, 0x318F),
    (0x3200, 0x321E),
    (0x3260, 0x327E),
    (0xA960, 0xA97F),
    (0xAC00, 0xD7A3),
    (0xD7B0, 0xD7FF),
    (0xFFA0, 0xFFDC),
];

const RANGES_JA_KANA: &[(u32, u32)] = &[
    (0x3040, 0x30FF),
    (0x31F0, 0x31FF),
    (0xFF65, 0xFF9F),
    (0x1B000, 0x1B16F),
];

const RANGES_LATIN: &[(u32, u32)] = &[
    (0x0041, 0x005A),
    (0x0061, 0x007A),
    (0x00C0, 0x00D6),
    (0x00D8, 0x00F6),
    (0x00F8, 0x02AF),
    (0x1E00, 0x1EFF),
    (0x2C60, 0x2C7F),
    (0xA720, 0xA7FF),
    (0xFF21, 0xFF3A),
    (0xFF41, 0xFF5A),
];

const RANGES_CYRILLIC: &[(u32, u32)] = &[
    (0x0400, 0x052F),
    (0x2DE0, 0x2DFF),
    (0xA640, 0xA69F),
];

const RANGES_HEBREW: &[(u32, u32)] = &[
    (0x0590, 0x05FF),
    (0xFB1D, 0xFB4F),
];

const RANGES_ARABIC: &[(u32, u32)] = &[
    (0x0600, 0x06FF),
    (0x0750, 0x077F),
    (0x08A0, 0x08FF),
    (0xFB50, 0xFDFF),
    (0xFE70, 0xFEFE),
];

const RANGES_INDIC: &[(u32, u32)] = &[(0x0900, 0x0DFF)];

const RANGES_SEA: &[(u32, u32)] = &[
    (0x0E00, 0x109F),
    (0x1780, 0x17FF),
];

const RANGES_COMMON_EXPLICIT: &[(u32, u32)] = &[
    (0x0000, 0x0040),
    (0x005B, 0x0060),
    (0x007B, 0x00BF),
    (0x00D7, 0x00D7),
    (0x00F7, 0x00F7),
    (0x0300, 0x036F), // combining marks
    (0x0370, 0x03FF), // Greek & Coptic (math/physics symbols)
    (0x2000, 0x2BFF), // punctuation, ZWJ, arrows, math, box drawing, Braille, misc symbols
    (0x3000, 0x3000), // ideographic space
    (0x3008, 0x301F), // East-Asian brackets 「」『』【】〈〉《》
    (0x30FB, 0x30FB), // katakana middle dot (note: overridden by JA_KANA? checked before JA_KANA!)
    (0xFE00, 0xFE0F), // variation selectors
    (0xFEFF, 0xFEFF), // BOM / ZWNBSP
    (0x1D400, 0x1D7FF), // math alphanumerics
    (0x1F000, 0x1FAFF), // emoji & pictographs
    (0xE0100, 0xE01EF), // variation selectors supplement
];

#[inline]
fn in_ranges(cp: u32, ranges: &[(u32, u32)]) -> bool {
    ranges.iter().any(|&(lo, hi)| cp >= lo && cp <= hi)
}

#[inline]
fn interval_overlaps(lo: u32, hi: u32, ranges: &[(u32, u32)]) -> bool {
    ranges.iter().any(|&(a, b)| lo <= b && a <= hi)
}

/// Classify a Unicode scalar into a `SCRIPT_*` bitflag (`0` = `SCRIPT_COMMON`, always allowed).
pub fn char_script(c: char) -> u16 {
    let cp = c as u32;
    if cp <= 0x7F {
        return if c.is_ascii_alphabetic() { SCRIPT_LATIN } else { SCRIPT_COMMON };
    }
    if (0x0080..=0x00BF).contains(&cp)
        || cp == 0x00D7
        || cp == 0x00F7
        || (0x0300..=0x036F).contains(&cp)
        || (0x0370..=0x03FF).contains(&cp)
        || (0x2000..=0x2BFF).contains(&cp)
        || cp == 0x3000
        || (0x3008..=0x301F).contains(&cp)
        || cp == 0x30FB
        || (0xFE00..=0xFE0F).contains(&cp)
        || cp == 0xFEFF
        || (0x1D400..=0x1D7FF).contains(&cp)
        || (0x1F000..=0x1FAFF).contains(&cp)
        || (0xE0100..=0xE01EF).contains(&cp)
    {
        return SCRIPT_COMMON;
    }
    if in_ranges(cp, RANGES_HAN) {
        return SCRIPT_HAN;
    }
    if in_ranges(cp, RANGES_KO) {
        return SCRIPT_KO;
    }
    if in_ranges(cp, RANGES_JA_KANA) {
        return SCRIPT_JA_KANA;
    }
    if in_ranges(cp, RANGES_LATIN) {
        return SCRIPT_LATIN;
    }
    if in_ranges(cp, RANGES_CYRILLIC) {
        return SCRIPT_CYRILLIC;
    }
    if in_ranges(cp, RANGES_HEBREW) {
        return SCRIPT_HEBREW;
    }
    if in_ranges(cp, RANGES_ARABIC) {
        return SCRIPT_ARABIC;
    }
    if in_ranges(cp, RANGES_INDIC) {
        return SCRIPT_INDIC;
    }
    if in_ranges(cp, RANGES_SEA) {
        return SCRIPT_SEA;
    }
    if c.is_alphabetic() {
        SCRIPT_OTHER
    } else {
        SCRIPT_COMMON
    }
}

/// Compute `(has_common, script_bits)` reachable by completing a valid scalar in `[lo, hi]`.
fn interval_script_summary(lo: u32, hi: u32) -> (bool, u16) {
    let mut bits = 0u16;
    if interval_overlaps(lo, hi, RANGES_HAN) {
        bits |= SCRIPT_HAN;
    }
    if interval_overlaps(lo, hi, RANGES_KO) {
        bits |= SCRIPT_KO;
    }
    if interval_overlaps(lo, hi, RANGES_JA_KANA) {
        bits |= SCRIPT_JA_KANA;
    }
    if interval_overlaps(lo, hi, RANGES_LATIN) {
        bits |= SCRIPT_LATIN;
    }
    if interval_overlaps(lo, hi, RANGES_CYRILLIC) {
        bits |= SCRIPT_CYRILLIC;
    }
    if interval_overlaps(lo, hi, RANGES_HEBREW) {
        bits |= SCRIPT_HEBREW;
    }
    if interval_overlaps(lo, hi, RANGES_ARABIC) {
        bits |= SCRIPT_ARABIC;
    }
    if interval_overlaps(lo, hi, RANGES_INDIC) {
        bits |= SCRIPT_INDIC;
    }
    if interval_overlaps(lo, hi, RANGES_SEA) {
        bits |= SCRIPT_SEA;
    }
    let has_common = interval_overlaps(lo, hi, RANGES_COMMON_EXPLICIT);
    if bits == 0 && !has_common {
        // Range lies outside our named tables (e.g. Yi/Tibetan/Ethiopic/unknown symbols).
        bits |= SCRIPT_OTHER;
    } else if hi >= 0x1000 && lo <= 0x1FFFF && !has_common {
        // Check quickly if an exotic script range like Ethiopic/Armenian/Georgian could lie inside.
        if (lo <= 0x058F && hi >= 0x0530) || (lo <= 0x10FF && hi >= 0x10A0) || (lo <= 0x137F && hi >= 0x1200) {
            bits |= SCRIPT_OTHER;
        }
    }
    (has_common, bits)
}

/// Compute reachable Unicode scalar range `(cp_min, cp_max)` for an incomplete UTF-8 prefix (`1..=3` bytes).
/// Returns `None` if the prefix itself is malformed UTF-8.
pub fn partial_utf8_scalar_range(prefix: &[u8]) -> Option<(u32, u32)> {
    match prefix {
        [b0] => {
            let b0 = *b0;
            if (0xC2..=0xDF).contains(&b0) {
                let lo = ((b0 as u32 & 0x1F) << 6).max(0x80);
                let hi = ((b0 as u32 & 0x1F) << 6) | 0x3F;
                Some((lo, hi))
            } else if (0xE0..=0xEF).contains(&b0) {
                let lo = ((b0 as u32 & 0x0F) << 12).max(0x800);
                let hi = (((b0 as u32 & 0x0F) << 12) | 0xFFF).min(if b0 == 0xED { 0xD7FF } else { 0xFFFF });
                if lo <= hi { Some((lo, hi)) } else { None }
            } else if (0xF0..=0xF4).contains(&b0) {
                let lo = ((b0 as u32 & 0x07) << 18).max(0x10000);
                let hi = (((b0 as u32 & 0x07) << 18) | 0x3FFFF).min(0x10FFFF);
                if lo <= hi { Some((lo, hi)) } else { None }
            } else {
                None
            }
        }
        [b0, b1] => {
            let (b0, b1) = (*b0, *b1);
            if !(0x80..=0xBF).contains(&b1) {
                return None;
            }
            if (0xE0..=0xEF).contains(&b0) {
                if (b0 == 0xE0 && b1 < 0xA0) || (b0 == 0xED && b1 > 0x9F) {
                    return None;
                }
                let lo = ((b0 as u32 & 0x0F) << 12) | ((b1 as u32 & 0x3F) << 6);
                let hi = lo | 0x3F;
                Some((lo, hi))
            } else if (0xF0..=0xF4).contains(&b0) {
                if (b0 == 0xF0 && b1 < 0x90) || (b0 == 0xF4 && b1 > 0x8F) {
                    return None;
                }
                let lo = ((b0 as u32 & 0x07) << 18) | ((b1 as u32 & 0x3F) << 12);
                let hi = (lo | 0xFFF).min(0x10FFFF);
                Some((lo, hi))
            } else {
                None
            }
        }
        [b0, b1, b2] => {
            let (b0, b1, b2) = (*b0, *b1, *b2);
            if !(0x80..=0xBF).contains(&b1) || !(0x80..=0xBF).contains(&b2) {
                return None;
            }
            if !(0xF0..=0xF4).contains(&b0) {
                return None;
            }
            if (b0 == 0xF0 && b1 < 0x90) || (b0 == 0xF4 && b1 > 0x8F) {
                return None;
            }
            let lo = ((b0 as u32 & 0x07) << 18) | ((b1 as u32 & 0x3F) << 12) | ((b2 as u32 & 0x3F) << 6);
            let hi = (lo | 0x3F).min(0x10FFFF);
            Some((lo, hi))
        }
        _ => None,
    }
}

/// Strip reasoning blocks (`<think>...</think>`, Gemma 4 `<|thought>...<channel|>`,
/// `<|thought>...<thought|>`, and Muse Glimmer `<|start|>assistant to=self<|message|>...<|eom|>`)
/// including unclosed trailing blocks, so prompt exemptions never leak thought-only scripts.
pub fn strip_thinking_blocks(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while !rest.is_empty() {
        let p_think = rest.find("<think>").map(|p| (p, "<think>".len(), &["</think>"][..]));
        let p_g4 = rest
            .find("<|thought>")
            .map(|p| (p, "<|thought>".len(), &["<channel|>", "<thought|>"][..]));
        let p_muse = rest.find("<|start|>assistant").and_then(|p| {
            let after = &rest[p..];
            let mp = after.find("<|message|>")?;
            let hdr = &after[..mp];
            if hdr.contains("to=self") {
                Some((p, mp + "<|message|>".len(), &["<|eom|>", "<|eot|>"][..]))
            } else {
                None
            }
        });
        let best = [p_think, p_g4, p_muse]
            .into_iter()
            .flatten()
            .min_by_key(|x| x.0);
        let Some((pos, open_len, closers)) = best else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..pos]);
        let after_open = &rest[pos + open_len..];
        let close_hit = closers
            .iter()
            .filter_map(|cl| after_open.find(cl).map(|cp| (cp, cl.len())))
            .min_by_key(|x| x.0);
        if let Some((cp, cl_len)) = close_hit {
            rest = &after_open[cp + cl_len..];
        } else {
            break;
        }
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OutputLangMode {
    Off,
    Auto,
    Scripts(u16),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputLangPolicy {
    pub mode: OutputLangMode,
    pub strict: bool,
    pub raw_spec: String,
}

impl Default for OutputLangPolicy {
    fn default() -> Self {
        Self {
            mode: OutputLangMode::Off,
            strict: false,
            raw_spec: "off".to_string(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedLangConstraint {
    pub allowed_scripts: u16,
    pub label: String,
    pub strict: bool,
    pub exempt_chars: Vec<char>,
}

fn scripts_for_tag(tag: &str) -> Result<u16, String> {
    match tag {
        "ko" | "kr" | "kor" | "korean" => Ok(SCRIPT_KO | SCRIPT_LATIN),
        "en" | "eng" | "english" | "latin" => Ok(SCRIPT_LATIN),
        "ja" | "jp" | "jpn" | "japanese" => Ok(SCRIPT_JA_KANA | SCRIPT_HAN | SCRIPT_LATIN),
        "zh" | "cn" | "zho" | "chinese" | "zh-cn" | "zh-tw" => Ok(SCRIPT_HAN | SCRIPT_LATIN),
        "ru" | "rus" | "russian" | "cyrillic" => Ok(SCRIPT_CYRILLIC | SCRIPT_LATIN),
        "ar" | "ara" | "arabic" => Ok(SCRIPT_ARABIC | SCRIPT_LATIN),
        "he" | "heb" | "hebrew" => Ok(SCRIPT_HEBREW | SCRIPT_LATIN),
        "hi" | "hin" | "hindi" => Ok(SCRIPT_INDIC | SCRIPT_LATIN),
        "th" | "tha" | "thai" => Ok(SCRIPT_SEA | SCRIPT_LATIN),
        "vi" | "es" | "fr" | "de" | "pt" | "it" | "nl" | "pl" | "tr" | "id" | "sv" => Ok(SCRIPT_LATIN),
        other => Err(format!("unsupported --output-lang tag '{}'", other)),
    }
}

fn canonical_label_for_scripts(mask: u16) -> String {
    let mut parts = Vec::new();
    if mask & SCRIPT_KO != 0 { parts.push("ko"); }
    if mask & SCRIPT_JA_KANA != 0 {
        parts.push("ja");
    } else if mask & SCRIPT_HAN != 0 {
        parts.push("zh");
    }
    if mask & SCRIPT_CYRILLIC != 0 { parts.push("ru"); }
    if mask & SCRIPT_ARABIC != 0 { parts.push("ar"); }
    if mask & SCRIPT_HEBREW != 0 { parts.push("he"); }
    if mask & SCRIPT_INDIC != 0 { parts.push("hi"); }
    if mask & SCRIPT_SEA != 0 { parts.push("th"); }
    if parts.is_empty() && (mask & SCRIPT_LATIN != 0) {
        parts.push("en");
    }
    if parts.is_empty() { "off".to_string() } else { parts.join(",") }
}

impl OutputLangPolicy {
    pub fn parse(spec: &str, strict_flag: bool) -> Result<Self, String> {
        let mut s = spec.trim().to_ascii_lowercase();
        let mut strict = strict_flag;
        if let Some(stripped) = s.strip_suffix(":strict") {
            strict = true;
            s = stripped.trim().to_string();
        }
        if s.is_empty() || matches!(s.as_str(), "off" | "none" | "disabled" | "all" | "0" | "false") {
            return Ok(Self { mode: OutputLangMode::Off, strict, raw_spec: "off".to_string() });
        }
        if s == "auto" {
            return Ok(Self {
                mode: OutputLangMode::Auto,
                strict,
                raw_spec: if strict { "auto:strict".to_string() } else { "auto".to_string() },
            });
        }
        let mut mask = 0u16;
        for part in s.split(|c| c == ',' || c == '+' || c == '|') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            if p == "strict" {
                strict = true;
                continue;
            }
            mask |= scripts_for_tag(p)?;
        }
        if mask == 0 {
            return Ok(Self::default());
        }
        let label = canonical_label_for_scripts(mask);
        Ok(Self {
            mode: OutputLangMode::Scripts(mask),
            strict,
            raw_spec: if strict { format!("{}:strict", label) } else { label },
        })
    }

    pub fn is_active(&self) -> bool {
        !matches!(self.mode, OutputLangMode::Off)
    }

    pub fn label(&self) -> &str {
        &self.raw_spec
    }

    /// Resolve the effective language constraint for a single request.
    /// - `user_text`: text from the latest user message (used by `auto` detection).
    /// - `system_text`: system instructions (fallback cue for `auto` when `user_text` is pure ASCII/code).
    /// - `visible_context`: non-thinking visible prompt text (system/user/tool/assistant visible content).
    pub fn resolve_for_request(
        &self,
        user_text: &str,
        system_text: &str,
        visible_context: &str,
    ) -> Option<ResolvedLangConstraint> {
        let allowed_scripts = match self.mode {
            OutputLangMode::Off => return None,
            OutputLangMode::Scripts(m) => m,
            OutputLangMode::Auto => {
                let mut mask = detect_non_latin_scripts(user_text);
                let has_latin = user_text.chars().any(|c| char_script(c) == SCRIPT_LATIN);
                if mask == 0 && !has_latin {
                    // Pure digits/symbols/empty prompt: do not constrain.
                    return None;
                }
                if mask == 0 {
                    let sys_mask = detect_non_latin_scripts(system_text);
                    if sys_mask != 0 {
                        mask = sys_mask;
                    } else {
                        let sys_l = system_text.to_ascii_lowercase();
                        if sys_l.contains("korean") || system_text.contains("한국어") {
                            mask = SCRIPT_KO;
                        } else if sys_l.contains("japanese") || system_text.contains("日本語") {
                            mask = SCRIPT_JA_KANA | SCRIPT_HAN;
                        } else if sys_l.contains("chinese") || system_text.contains("中文") {
                            mask = SCRIPT_HAN;
                        }
                    }
                }
                if mask & SCRIPT_JA_KANA != 0 {
                    mask |= SCRIPT_HAN;
                }
                mask | SCRIPT_LATIN
            }
        };
        let label = canonical_label_for_scripts(allowed_scripts);
        let mut exempt_chars = Vec::new();
        if !self.strict {
            let cleaned = strip_thinking_blocks(visible_context);
            for c in cleaned.chars() {
                let sc = char_script(c);
                if sc != SCRIPT_COMMON && (sc & allowed_scripts) == 0 {
                    exempt_chars.push(c);
                }
            }
            exempt_chars.sort_unstable();
            exempt_chars.dedup();
        }
        Some(ResolvedLangConstraint {
            allowed_scripts,
            label,
            strict: self.strict,
            exempt_chars,
        })
    }
}

fn detect_non_latin_scripts(text: &str) -> u16 {
    let mut mask = 0u16;
    for c in text.chars() {
        let sc = char_script(c);
        if sc != SCRIPT_COMMON && sc != SCRIPT_LATIN && sc != SCRIPT_OTHER {
            mask |= sc;
        }
    }
    mask
}

/// Compact metadata for one vocabulary entry (used to build bitmasks in microseconds).
#[derive(Clone, Copy)]
struct TokMeta {
    always_allow: bool,
    invalid_or_lead_cont: bool,
    complete_scripts: u16,
    complete_chars_off: u32,
    complete_chars_len: u16,
    trail_range: Option<(u32, u32)>,
    trail_has_common: bool,
    trail_scripts: u16,
}

pub struct VocabLangTable {
    model_vocab_size: usize,
    words_len: usize,
    metas: Vec<TokMeta>,
    complete_chars: Vec<char>,
    /// Token IDs that contain any non-COMMON complete char or trailing partial UTF-8 range.
    scripted_ids: Vec<u32>,
    base_cache: Mutex<HashMap<u16, Arc<Vec<u32>>>>,
}

impl VocabLangTable {
    pub fn build(tok: &Tokenizer, model_vocab_size: usize) -> Self {
        let words_len = (model_vocab_size + 31) / 32;
        let tok_vocab = tok.vocab_size().min(model_vocab_size);
        let mut metas = Vec::with_capacity(tok_vocab);
        let mut complete_chars = Vec::new();
        let mut scripted_ids = Vec::new();

        let mut special_ids = vec![false; tok_vocab];
        for &id in &tok.stop_ids {
            if (id as usize) < tok_vocab {
                special_ids[id as usize] = true;
            }
        }
        for id_opt in [tok.bos_id, Some(tok.eos_id), tok.im_end_id, tok.think_start_id, tok.think_end_id, tok.eom_id] {
            if let Some(id) = id_opt {
                if (id as usize) < tok_vocab {
                    special_ids[id as usize] = true;
                }
            }
        }
        for &(_, id) in &tok.special_tokens {
            if (id as usize) < tok_vocab {
                special_ids[id as usize] = true;
            }
        }

        for id in 0..tok_vocab {
            let tt = tok.token_types.get(id).copied().unwrap_or(1);
            let is_special = special_ids[id] || tt == 3 || tt == 4;
            if is_special {
                metas.push(TokMeta {
                    always_allow: true,
                    invalid_or_lead_cont: false,
                    complete_scripts: 0,
                    complete_chars_off: 0,
                    complete_chars_len: 0,
                    trail_range: None,
                    trail_has_common: false,
                    trail_scripts: 0,
                });
                continue;
            }

            let raw = tok.decode_token_bytes(id as u32);
            if raw.is_empty() {
                metas.push(TokMeta {
                    always_allow: true,
                    invalid_or_lead_cont: false,
                    complete_scripts: 0,
                    complete_chars_off: 0,
                    complete_chars_len: 0,
                    trail_range: None,
                    trail_has_common: false,
                    trail_scripts: 0,
                });
                continue;
            }

            // At a clean UTF-8 boundary, leading continuation bytes (0x80..=0xBF) cannot start a scalar.
            let mut invalid_or_lead_cont = matches!(raw[0], 0x80..=0xBF);
            let mut complete_scripts = 0u16;
            let char_off = complete_chars.len() as u32;
            let mut trail_range: Option<(u32, u32)> = None;
            let mut trail_has_common = false;
            let mut trail_scripts = 0u16;

            if !invalid_or_lead_cont {
                let mut pos = 0usize;
                while pos < raw.len() {
                    match std::str::from_utf8(&raw[pos..]) {
                        Ok(s) => {
                            for c in s.chars() {
                                let sc = char_script(c);
                                if sc != SCRIPT_COMMON {
                                    complete_scripts |= sc;
                                    complete_chars.push(c);
                                }
                            }
                            break;
                        }
                        Err(e) => {
                            let valid = e.valid_up_to();
                            if valid > 0 {
                                if let Ok(s) = std::str::from_utf8(&raw[pos..pos + valid]) {
                                    for c in s.chars() {
                                        let sc = char_script(c);
                                        if sc != SCRIPT_COMMON {
                                            complete_scripts |= sc;
                                            complete_chars.push(c);
                                        }
                                    }
                                }
                                pos += valid;
                            }
                            match e.error_len() {
                                None => {
                                    let tail = &raw[pos..];
                                    if let Some((lo, hi)) = partial_utf8_scalar_range(tail) {
                                        let (hc, ts) = interval_script_summary(lo, hi);
                                        trail_range = Some((lo, hi));
                                        trail_has_common = hc;
                                        trail_scripts = ts;
                                    } else {
                                        invalid_or_lead_cont = true;
                                    }
                                    break;
                                }
                                Some(_) => {
                                    invalid_or_lead_cont = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            let char_len = (complete_chars.len() as u32 - char_off) as u16;
            if complete_scripts != 0 || trail_range.is_some() {
                scripted_ids.push(id as u32);
            }
            metas.push(TokMeta {
                always_allow: false,
                invalid_or_lead_cont,
                complete_scripts,
                complete_chars_off: char_off,
                complete_chars_len: char_len,
                trail_range,
                trail_has_common,
                trail_scripts,
            });
        }

        Self {
            model_vocab_size,
            words_len,
            metas,
            complete_chars,
            scripted_ids,
            base_cache: Mutex::new(HashMap::new()),
        }
    }

    #[inline]
    fn is_meta_allowed(&self, m: &TokMeta, allowed_scripts: u16, exempt_chars: &[char]) -> bool {
        if m.always_allow {
            return true;
        }
        if m.invalid_or_lead_cont {
            return false;
        }
        if (m.complete_scripts & !allowed_scripts) != 0 {
            if exempt_chars.is_empty() {
                return false;
            }
            let start = m.complete_chars_off as usize;
            let end = start + m.complete_chars_len as usize;
            for &c in &self.complete_chars[start..end] {
                let sc = char_script(c);
                if sc != SCRIPT_COMMON && (sc & allowed_scripts) == 0 && exempt_chars.binary_search(&c).is_err() {
                    return false;
                }
            }
        }
        if let Some((lo, hi)) = m.trail_range {
            let trail_ok = m.trail_has_common
                || (m.trail_scripts & allowed_scripts) != 0
                || (!exempt_chars.is_empty()
                    && exempt_chars.iter().any(|&c| {
                        let cp = c as u32;
                        cp >= lo && cp <= hi
                    }));
            if !trail_ok {
                return false;
            }
        }
        true
    }

    fn get_or_build_base(&self, allowed_scripts: u16) -> Arc<Vec<u32>> {
        if let Some(hit) = self.base_cache.lock().unwrap().get(&allowed_scripts) {
            return Arc::clone(hit);
        }
        let mut words = vec![0u32; self.words_len];
        for (id, m) in self.metas.iter().enumerate() {
            if self.is_meta_allowed(m, allowed_scripts, &[]) {
                words[id >> 5] |= 1u32 << (id & 31);
            }
        }
        let arc = Arc::new(words);
        self.base_cache.lock().unwrap().insert(allowed_scripts, Arc::clone(&arc));
        arc
    }

    /// Build a packed allowed-token bitmask (`(model_vocab_size + 31) / 32` `u32` words).
    pub fn build_mask(&self, allowed_scripts: u16, exempt_chars: &[char]) -> Arc<Vec<u32>> {
        let base = self.get_or_build_base(allowed_scripts);
        if exempt_chars.is_empty() {
            return base;
        }
        let mut words = (*base).clone();
        for &id in &self.scripted_ids {
            let idx = id as usize;
            if (words[idx >> 5] & (1u32 << (idx & 31))) == 0
                && self.is_meta_allowed(&self.metas[idx], allowed_scripts, exempt_chars)
            {
                words[idx >> 5] |= 1u32 << (idx & 31);
            }
        }
        Arc::new(words)
    }

    #[inline]
    pub fn has_trailing_utf8(&self, id: u32) -> bool {
        self.metas
            .get(id as usize)
            .map(|m| m.trail_range.is_some())
            .unwrap_or(false)
    }

    #[allow(dead_code)]
    #[inline]
    pub fn is_token_allowed(bits: &[u32], id: u32) -> bool {
        let idx = id as usize;
        let wi = idx >> 5;
        wi < bits.len() && (bits[wi] & (1u32 << (idx & 31))) != 0
    }

    #[inline]
    pub fn apply_bitmask_to_logits(bits: &[u32], logits: &mut [f32]) {
        for (i, v) in logits.iter_mut().enumerate() {
            let wi = i >> 5;
            if wi >= bits.len() || (bits[wi] & (1u32 << (i & 31))) == 0 {
                *v = -1e32f32;
            }
        }
    }

    /// Mid-character UTF-8 continuation guard (CPU path, triggered only when `Utf8StreamDecoder`
    /// holds an incomplete trailing multi-byte sequence outside `<think>`).
    /// Allows tokens whose `pending + token_bytes` parses cleanly into allowed/exempt chars
    /// plus an optional viable incomplete trailing prefix.
    pub fn apply_mid_utf8_cpu_mask(
        &self,
        tok: &Tokenizer,
        pending: &[u8],
        allowed_scripts: u16,
        exempt_chars: &[char],
        logits: &mut [f32],
    ) {
        if pending.is_empty() || logits.is_empty() {
            return;
        }
        let mut buf = Vec::with_capacity(pending.len() + 16);
        let mut allowed_cnt = 0usize;
        let limit = logits.len().min(self.metas.len());
        let mut keep = vec![false; limit];
        for id in 0..limit {
            if self.metas[id].always_allow {
                keep[id] = true;
                allowed_cnt += 1;
                continue;
            }
            let raw = tok.decode_token_bytes(id as u32);
            if raw.is_empty() {
                continue;
            }
            buf.clear();
            buf.extend_from_slice(pending);
            buf.extend_from_slice(&raw);
            let mut ok = true;
            let mut pos = 0usize;
            while pos < buf.len() {
                match std::str::from_utf8(&buf[pos..]) {
                    Ok(s) => {
                        for c in s.chars() {
                            let sc = char_script(c);
                            if sc != SCRIPT_COMMON
                                && (sc & allowed_scripts) == 0
                                && exempt_chars.binary_search(&c).is_err()
                            {
                                ok = false;
                                break;
                            }
                        }
                        break;
                    }
                    Err(e) => {
                        let valid = e.valid_up_to();
                        if valid > 0 {
                            if let Ok(s) = std::str::from_utf8(&buf[pos..pos + valid]) {
                                for c in s.chars() {
                                    let sc = char_script(c);
                                    if sc != SCRIPT_COMMON
                                        && (sc & allowed_scripts) == 0
                                        && exempt_chars.binary_search(&c).is_err()
                                    {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if !ok {
                                break;
                            }
                            pos += valid;
                        }
                        match e.error_len() {
                            None => {
                                if let Some((lo, hi)) = partial_utf8_scalar_range(&buf[pos..]) {
                                    let (hc, ts) = interval_script_summary(lo, hi);
                                    let trail_ok = hc
                                        || (ts & allowed_scripts) != 0
                                        || exempt_chars.iter().any(|&c| {
                                            let cp = c as u32;
                                            cp >= lo && cp <= hi
                                        });
                                    if !trail_ok {
                                        ok = false;
                                    }
                                } else {
                                    ok = false;
                                }
                                break;
                            }
                            Some(_) => {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            if ok {
                keep[id] = true;
                allowed_cnt += 1;
            }
        }
        if allowed_cnt == 0 {
            // Deadlock guard: never mask out every token; allow specials/stops.
            for (id, v) in logits.iter_mut().enumerate() {
                if id >= self.metas.len() || !self.metas[id].always_allow {
                    *v = -1e32f32;
                }
            }
            return;
        }
        for (id, v) in logits.iter_mut().enumerate() {
            if id >= limit || !keep[id] {
                *v = -1e32f32;
            }
        }
    }

    #[allow(dead_code)]
    pub fn model_vocab_size(&self) -> usize {
        self.model_vocab_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufBuilder, GgufValue};

    #[test]
    fn script_classification_preserves_math_greek_brackets_emoji_and_blocks_cjk_leakage() {
        for c in ['0', '9', '\n', ' ', '{', '}', '<', '>', '_', '-', '+', 'α', 'β', 'Δ', 'λ', 'π', 'μ', 'Ω', '→', '≤', '∑', '─', '⣿', '「', '」', '【', '】', '🚀', '×', '÷'] {
            assert_eq!(char_script(c), SCRIPT_COMMON, "expected COMMON for {:?}", c);
        }
        for c in ['a', 'Z', 'é', 'ü', 'Ａ'] {
            assert_eq!(char_script(c), SCRIPT_LATIN, "expected LATIN for {:?}", c);
        }
        for c in ['가', '힣', 'ㄱ', 'ㅏ'] {
            assert_eq!(char_script(c), SCRIPT_KO, "expected KO for {:?}", c);
        }
        for c in ['中', '文', '漢', '字', '。', '、', '，', '！', '（', '）'] {
            assert_eq!(char_script(c), SCRIPT_HAN, "expected HAN for {:?}", c);
        }
        assert_eq!(char_script('あ'), SCRIPT_JA_KANA);
        assert_eq!(char_script('カ'), SCRIPT_JA_KANA);
        assert_eq!(char_script('Д'), SCRIPT_CYRILLIC);
        assert_eq!(char_script('ع'), SCRIPT_ARABIC);
        assert_eq!(char_script('א'), SCRIPT_HEBREW);
    }

    #[test]
    fn partial_utf8_and_vocab_mask_block_hanzi_prefixes_and_allow_hangul_and_exemptions() {
        let vocab = vec![
            "<|im_end|>", "<think>", "</think>", "한", "中", "a",
            "<0xE4>", // Hanzi 1-byte prefix (U+4000..=U+4FFF) -> blocked for ko
            "<0xEC>", // Hangul 1-byte prefix (U+C000..=U+CFFF) -> allowed for ko
            "<0x95>", // bare continuation byte -> blocked at boundary, allowed mid-UTF8
            "<0x88>", // completes 안 = EC 95 88
            "<0xB8>", // 중 = E4 B8 AD (blocked mid-UTF8 for ko unless exempt)
            "α→ok",
            "Д",
        ];
        let types = vec![3, 3, 3, 1, 1, 1, 6, 6, 6, 6, 6, 1, 1];
        let raw = GgufBuilder::new()
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", vocab.into_iter().map(|s| GgufValue::Str(s.to_string())).collect())
            .kv_arr("tokenizer.ggml.token_type", types.into_iter().map(GgufValue::U32).collect())
            .kv_u32("tokenizer.ggml.eos_token_id", 0)
            .build();
        let tmp = std::env::temp_dir().join(format!("ferrum_lang_test_{}.gguf", std::process::id()));
        std::fs::write(&tmp, &raw).unwrap();
        let gf = crate::gguf::GgufModelFile::open(&tmp).unwrap();
        let tok = Tokenizer::from_gguf(&gf);
        let _ = std::fs::remove_file(&tmp);

        let tbl = VocabLangTable::build(&tok, 16);
        let ko_mask = tbl.build_mask(SCRIPT_KO | SCRIPT_LATIN, &[]);
        assert!(VocabLangTable::is_token_allowed(&ko_mask, 0)); // <|im_end|>
        assert!(VocabLangTable::is_token_allowed(&ko_mask, 1)); // <think>
        assert!(VocabLangTable::is_token_allowed(&ko_mask, 2)); // </think>
        assert!(VocabLangTable::is_token_allowed(&ko_mask, 3)); // 한
        assert!(!VocabLangTable::is_token_allowed(&ko_mask, 4)); // 中
        assert!(VocabLangTable::is_token_allowed(&ko_mask, 5)); // a
        assert!(!VocabLangTable::is_token_allowed(&ko_mask, 6)); // <0xE4>
        assert!(VocabLangTable::is_token_allowed(&ko_mask, 7)); // <0xEC>
        assert!(!VocabLangTable::is_token_allowed(&ko_mask, 8)); // <0x95>
        assert!(!VocabLangTable::is_token_allowed(&ko_mask, 9)); // <0x88>
        assert!(VocabLangTable::is_token_allowed(&ko_mask, 11)); // α→ok
        assert!(!VocabLangTable::is_token_allowed(&ko_mask, 12)); // Д
        assert!(!VocabLangTable::is_token_allowed(&ko_mask, 13)); // padded slot

        // Prompt exemption allows 中 and its prefix <0xE4>, but still blocks Д.
        let mut ex = vec!['中'];
        ex.sort_unstable();
        let ko_ex_mask = tbl.build_mask(SCRIPT_KO | SCRIPT_LATIN, &ex);
        assert!(VocabLangTable::is_token_allowed(&ko_ex_mask, 4));
        assert!(VocabLangTable::is_token_allowed(&ko_ex_mask, 6));
        assert!(!VocabLangTable::is_token_allowed(&ko_ex_mask, 12));

        // Mid-UTF-8 continuation: pending [0xEC, 0x95] allows [0x88] (안) and rejects [0xB8] or Hanzi.
        let mut logits = vec![1.0f32; 13];
        tbl.apply_mid_utf8_cpu_mask(&tok, &[0xEC, 0x95], SCRIPT_KO | SCRIPT_LATIN, &[], &mut logits);
        assert!(logits[0] > 0.0); // special allowed
        assert!(logits[9] > 0.0); // 0x88 completes 안 (valid KO)
        assert!(logits[4] < -1e30); // 中 fails UTF-8 continuation
        assert!(logits[5] < -1e30); // 'a' fails UTF-8 continuation
    }

    #[test]
    fn policy_auto_and_strip_thinking_blocks() {
        let stripped = strip_thinking_blocks("hello <think>中文思考</think> world <|thought>日本語<channel|> done <|start|>assistant to=self<|message|>Д<|eom|>ok<think>unclosed 中文");
        assert_eq!(stripped, "hello  world  done ok");

        let pol = OutputLangPolicy::parse("auto", false).unwrap();
        let c_ko = pol.resolve_for_request("안녕 Rust ownership", "", "안녕 <think>中文</think>").unwrap();
        assert_eq!(c_ko.allowed_scripts, SCRIPT_KO | SCRIPT_LATIN);
        assert!(c_ko.exempt_chars.is_empty(), "thought-only Chinese must not be exempted");

        let c_en = pol.resolve_for_request("Explain ownership", "Answer in Korean 한국어", "Explain ownership").unwrap();
        assert_eq!(c_en.allowed_scripts, SCRIPT_KO | SCRIPT_LATIN);

        let c_sym = pol.resolve_for_request("123 + 456 = ?", "", "123");
        assert!(c_sym.is_none());

        let c_strict = OutputLangPolicy::parse("ko:strict", false).unwrap();
        let rc = c_strict.resolve_for_request("번역: 你好", "", "번역: 你好").unwrap();
        assert!(rc.strict && rc.exempt_chars.is_empty());
    }
}
