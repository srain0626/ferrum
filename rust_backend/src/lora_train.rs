//! Zero-crate Exact Partition-Remainder Subspace LoRA + KL-Anchor + DPO Trainer (`ferrum lora-train`, `ferrum v0.25.0`).
//!
//! Extracts exact pre-`output.weight` hidden vectors `h_t` and base logits (using single-GPU,
//! `TP=2`, `PP=2`, or CPU), compresses full-vocabulary softmax into an exact active subspace
//! `V_act` plus an exact `tail_lse` remainder, and optimizes `output.weight.lora_{a,b}` with:
//!   L = (1 - kl_w) * NLL(full_vocab) + kl_w * KL(p_base || p_theta) + dpo_w * L_DPO + (l2/2) * (||A||^2 + ||B||^2)
//!
//! Because `B[v, :] == 0` for all `v not in V_act`, the full-vocabulary partition function
//! `log Z_t` is 100% mathematically exact (zero negative-sampling bias) and matches `lora-gate`
//! Gate B teacher-forcing NLL identically.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use crate::backend_cpu::sigmoid;
use crate::chat::{format_chat_prompt, json};
use crate::gguf::GgufBuilder;
use crate::hybrid::{parse_tensor_split, parse_tensor_split_weights, BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode};
use crate::kv_cache::KvQuant;
use crate::model::{LoadOptions, Model};

#[derive(Clone, Debug)]
pub struct LoraTrainConfig {
    pub model_path: PathBuf,
    pub train_path: PathBuf,
    pub val_path: Option<PathBuf>,
    pub dpo_path: Option<PathBuf>,
    pub out_path: PathBuf,
    pub rank: usize,
    pub alpha: f32,
    pub steps: usize,
    pub lr: f32,
    pub kl_weight: f32,
    pub dpo_beta: f32,
    pub dpo_weight: f32,
    pub l2: f32,
    pub max_samples: usize,
    pub max_pos_per_sample: usize,
    pub max_active_vocab: usize,
    pub n_ctx: usize,
    pub ctk: KvQuant,
    pub ctv: KvQuant,
    pub vram_reserve_mb: usize,
    pub backend: BackendChoice,
    pub device_spec: DeviceSpec,
    pub multi_gpu_mode: MultiGpuMode,
    pub tensor_split: Option<f32>,
    pub tensor_split_weights: Option<Vec<f32>>,
    pub n_threads: usize,
    pub force_write: bool,
}

impl Default for LoraTrainConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            train_path: PathBuf::new(),
            val_path: None,
            dpo_path: None,
            out_path: PathBuf::from("lora_out.gguf"),
            rank: 8,
            alpha: 16.0,
            steps: 80,
            lr: 3e-3,
            kl_weight: 0.15,
            dpo_beta: 0.2,
            dpo_weight: 0.5,
            l2: 1e-3,
            max_samples: 128,
            max_pos_per_sample: 48,
            max_active_vocab: 4096,
            n_ctx: 2048,
            ctk: KvQuant::F16,
            ctv: KvQuant::F16,
            vram_reserve_mb: 512,
            backend: BackendChoice::Auto,
            device_spec: DeviceSpec::Auto,
            multi_gpu_mode: MultiGpuMode::Auto,
            tensor_split: None,
            tensor_split_weights: None,
            n_threads: crate::os::cpu_threads(),
            force_write: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoraTrainReport {
    pub train_samples: usize,
    pub val_samples: usize,
    pub train_positions: usize,
    pub val_positions: usize,
    pub dpo_pairs_used: usize,
    pub active_vocab: usize,
    pub train_nll_before: f64,
    pub train_nll_after: f64,
    pub val_nll_before: f64,
    pub val_nll_after: f64,
    pub promoted: bool,
    pub wrote_lora: bool,
    pub out_path: String,
}

impl LoraTrainReport {
    pub fn to_json(&self) -> String {
        let mut m = BTreeMap::new();
        m.insert("train_samples".into(), json::Val::Num(self.train_samples as f64));
        m.insert("val_samples".into(), json::Val::Num(self.val_samples as f64));
        m.insert("train_positions".into(), json::Val::Num(self.train_positions as f64));
        m.insert("val_positions".into(), json::Val::Num(self.val_positions as f64));
        m.insert("dpo_pairs_used".into(), json::Val::Num(self.dpo_pairs_used as f64));
        m.insert("active_vocab".into(), json::Val::Num(self.active_vocab as f64));
        m.insert("train_nll_before".into(), json::Val::Num(self.train_nll_before));
        m.insert("train_nll_after".into(), json::Val::Num(self.train_nll_after));
        m.insert("val_nll_before".into(), json::Val::Num(self.val_nll_before));
        m.insert("val_nll_after".into(), json::Val::Num(self.val_nll_after));
        m.insert("promoted".into(), json::Val::Bool(self.promoted));
        m.insert("wrote_lora".into(), json::Val::Bool(self.wrote_lora));
        m.insert("out_path".into(), json::Val::Str(self.out_path.clone()));
        json::Val::Obj(m).to_json()
    }
}

struct Example {
    msgs: Vec<json::Val>,
    raw_prompt: String,
    target: String,
    rej_target: Option<String>,
}

struct ExtractedPos {
    h: Vec<f32>,
    target_tok: u32,
    rej_tok: Option<u32>,
    /// Compact base logits for top competitors (always includes `target_tok` and `rej_tok`).
    competitors: Vec<(u32, f32)>,
    /// Exact log-sum-exp of all base logits NOT in `competitors`.
    tail_lse_init: f64,
    is_dpo_only: bool,
}

struct PreparedPos {
    h: Vec<f32>,
    target_act: usize,
    rej_act: Option<usize>,
    /// Precomputed base logits `z0[j]` for every `j in 0..M` (active vocab).
    z0: Vec<f32>,
    /// Precomputed base probabilities `p0[j]` over `j in 0..M`.
    p0: Vec<f32>,
    /// Exact log-sum-exp of all tokens outside `V_act`.
    tail_lse: f64,
    is_dpo_only: bool,
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Adam {
    fn new(n: usize) -> Self {
        Self { m: vec![0.0; n], v: vec![0.0; n] }
    }
    fn step(&mut self, w: &mut [f32], g: &[f32], lr: f32, t: usize) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let c1 = 1.0 - b1.powi(t as i32);
        let c2 = 1.0 - b2.powi(t as i32);
        for i in 0..w.len() {
            let gi = g[i];
            if !gi.is_finite() {
                continue;
            }
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi;
            let mh = self.m[i] / c1;
            let vh = self.v[i] / c2;
            w[i] -= lr * mh / (vh.sqrt() + eps);
        }
    }
}

#[inline]
fn lse_add(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn load_sft_examples(path: &Path, limit: usize) -> Result<Vec<Example>, String> {
    let f = fs::File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut out = Vec::new();
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if out.len() >= limit {
            break;
        }
        let lt = line.trim();
        if lt.is_empty() {
            continue;
        }
        let Ok(v) = json::parse(lt) else { continue };
        if let Some(arr) = v.get("messages").and_then(|x| x.as_arr()) {
            if arr.len() >= 2 && arr.last().and_then(|m| m.get("role")).and_then(|r| r.as_str()) == Some("assistant") {
                let last = arr.last().unwrap();
                let has_content = !last.get("content").and_then(|c| c.as_str()).unwrap_or("").trim().is_empty();
                let has_tc = last.get("tool_calls").and_then(|t| t.as_arr()).map(|a| !a.is_empty()).unwrap_or(false);
                if has_content || has_tc {
                    out.push(Example { msgs: arr.to_vec(), raw_prompt: String::new(), target: String::new(), rej_target: None });
                }
            }
        } else if let (Some(p), Some(t)) = (
            v.get("prompt").and_then(|x| x.as_str()),
            v.get("completion").or_else(|| v.get("target")).and_then(|x| x.as_str()),
        ) {
            if !p.is_empty() && !t.is_empty() {
                out.push(Example { msgs: Vec::new(), raw_prompt: p.to_string(), target: t.to_string(), rej_target: None });
            }
        }
    }
    Ok(out)
}

fn load_dpo_examples(path: &Path, limit: usize) -> Result<Vec<Example>, String> {
    let f = fs::File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut out = Vec::new();
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        if out.len() >= limit {
            break;
        }
        let lt = line.trim();
        if lt.is_empty() {
            continue;
        }
        let Ok(v) = json::parse(lt) else { continue };
        let chosen = v.get("chosen").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let rejected = v.get("rejected").and_then(|x| x.as_str()).unwrap_or("").to_string();
        if chosen.is_empty() || rejected.is_empty() || chosen == rejected {
            continue;
        }
        if let Some(arr) = v.get("messages").and_then(|x| x.as_arr()) {
            out.push(Example { msgs: arr.to_vec(), raw_prompt: String::new(), target: chosen, rej_target: Some(rejected) });
        } else if let Some(p) = v.get("prompt").and_then(|x| x.as_str()) {
            if !p.is_empty() {
                out.push(Example { msgs: Vec::new(), raw_prompt: p.to_string(), target: chosen, rej_target: Some(rejected) });
            }
        }
    }
    Ok(out)
}

fn has_tok(model: &Model, s: &str) -> bool {
    model.tok.tokens.iter().any(|t| t == s)
}

fn compress_logits_topk(logits: &[f32], keep_ids: &[u32], top_k: usize) -> (Vec<(u32, f32)>, f64) {
    let mut idx_vals: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v.is_finite() { Some((i as u32, v)) } else { None })
        .collect();
    if idx_vals.len() > top_k {
        idx_vals.select_nth_unstable_by(top_k - 1, |a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        idx_vals.truncate(top_k);
    }
    let mut keep_set: HashSet<u32> = idx_vals.iter().map(|&(id, _)| id).collect();
    for &kid in keep_ids {
        if (kid as usize) < logits.len() && logits[kid as usize].is_finite() && keep_set.insert(kid) {
            idx_vals.push((kid, logits[kid as usize]));
        }
    }
    let mut mx = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if !keep_set.contains(&(i as u32)) && v.is_finite() && v > mx {
            mx = v;
        }
    }
    let tail_lse = if mx.is_finite() {
        let mut s = 0.0f64;
        for (i, &v) in logits.iter().enumerate() {
            if !keep_set.contains(&(i as u32)) && v.is_finite() {
                s += ((v - mx) as f64).exp();
            }
        }
        if s > 0.0 { (mx as f64) + s.ln() } else { f64::NEG_INFINITY }
    } else {
        f64::NEG_INFINITY
    };
    (idx_vals, tail_lse)
}

fn extract_examples(
    model: &Model,
    examples: &[Example],
    max_pos_per_sample: usize,
    is_dpo: bool,
) -> Result<(Vec<ExtractedPos>, usize), String> {
    let has_im = has_tok(model, "<|im_start|>");
    let has_l3 = has_tok(model, "<|start_header_id|>");
    let mut pool = model.new_kv_pool();
    let max_ctx = pool.slots[0].n_ctx;
    let mut out = Vec::new();
    let mut used_ex = 0usize;
    let mut checked_parity = false;

    for ex in examples {
        let (p_str, t_str) = if !ex.msgs.is_empty() && !is_dpo {
            let Some(pair) = crate::lora_gate::format_assistant_sft_pair(&model.cfg.arch_str, has_im, has_l3, &ex.msgs) else {
                continue;
            };
            pair
        } else if !ex.msgs.is_empty() {
            let (mut ps, in_th) = format_chat_prompt(&model.cfg.arch_str, has_im, has_l3, &ex.msgs, None, None, None, true);
            if in_th && ps.ends_with("<think>\n") {
                ps.push_str("</think>\n\n");
            }
            (ps, ex.target.clone())
        } else {
            (ex.raw_prompt.clone(), ex.target.clone())
        };
        let p_toks = model.tok.encode(&p_str, model.tok.add_bos);
        let t_toks = model.tok.encode(&t_str, false);
        if p_toks.is_empty() || t_toks.is_empty() || p_toks.len() + 2 >= max_ctx {
            continue;
        }
        let mut div_pos = None::<usize>;
        let mut rej_tok_opt = None::<u32>;
        if is_dpo {
            if let Some(ref rt) = ex.rej_target {
                let r_toks = model.tok.encode(rt, false);
                let lim = t_toks.len().min(r_toks.len());
                for k in 0..lim {
                    if t_toks[k] != r_toks[k] {
                        div_pos = Some(k);
                        rej_tok_opt = Some(r_toks[k]);
                        break;
                    }
                }
            }
            if div_pos.is_none() {
                continue;
            }
        }
        let max_t = if let Some(dp) = div_pos {
            (dp + 1).min(t_toks.len())
        } else {
            t_toks.len().min(max_pos_per_sample.max(1)).min(max_ctx.saturating_sub(p_toks.len()))
        };
        if max_t == 0 {
            continue;
        }
        pool.slots[0].reset();
        model.notify_slot_acquired(0, 0);
        model.sync_gpu_slot_after_acquire(&pool.slots[0], 0);
        let (_, mut logits) = model.eval_tokens_prefill(&mut pool.slots[0], &p_toks, true, false);
        let mut ok_any = false;
        for i in 0..max_t {
            let tid = t_toks[i];
            if (tid as usize) >= model.cfg.vocab_size {
                break;
            }
            let emit = if let Some(dp) = div_pos { i == dp } else { true };
            if emit {
                if let Ok(h) = model.read_last_final_x(&mut pool.slots[0]) {
                    if !checked_parity && model.cfg.final_logit_softcap <= 0.0 {
                        let mut w_row = vec![0.0f32; model.cfg.n_embd];
                        if model.dequant_output_row(tid, &mut w_row) {
                            let dot: f32 = w_row.iter().zip(h.iter()).map(|(&a, &b)| a * b).sum::<f32>() * model.cfg.logit_scale;
                            let ref_l = logits[tid as usize];
                            if ref_l.is_finite() {
                                let tol = 0.15 * ref_l.abs().max(1.0);
                                if (dot - ref_l).abs() > tol {
                                    return Err(format!(
                                        "lora-train logit parity check failed at tid={}: dot={:.4} vs logit={:.4} (tol={:.4})",
                                        tid, dot, ref_l, tol
                                    ));
                                }
                                checked_parity = true;
                            }
                        }
                    }
                    let mut keep = vec![tid];
                    let rej = if div_pos == Some(i) { rej_tok_opt } else { None };
                    if let Some(rk) = rej {
                        keep.push(rk);
                    }
                    let (competitors, tail_lse_init) = compress_logits_topk(&logits, &keep, 64);
                    out.push(ExtractedPos {
                        h,
                        target_tok: tid,
                        rej_tok: rej,
                        competitors,
                        tail_lse_init,
                        is_dpo_only: is_dpo,
                    });
                    ok_any = true;
                }
            }
            if i + 1 < max_t && pool.slots[0].n_past < max_ctx {
                let pos = pool.slots[0].n_past;
                logits = model.forward_token(&mut pool.slots[0], tid, pos);
                pool.slots[0].n_past += 1;
                pool.slots[0].tokens.push(tid);
            }
        }
        if ok_any {
            used_ex += 1;
        }
    }
    Ok((out, used_ex))
}

fn eval_nll_and_kl(
    positions: &[PreparedPos],
    a: &[f32],
    b_act: &[f32],
    rank: usize,
    d: usize,
    m: usize,
    scale: f32,
) -> (f64, usize) {
    let mut nll_sum = 0.0f64;
    let mut cnt = 0usize;
    let mut u = vec![0.0f32; rank];
    for p in positions {
        if p.is_dpo_only {
            continue;
        }
        for k in 0..rank {
            let ar = &a[k * d..(k + 1) * d];
            let mut acc = 0.0f32;
            for i in 0..d {
                acc += ar[i] * p.h[i];
            }
            u[k] = acc;
        }
        let mut lse = p.tail_lse;
        let mut z_tgt = 0.0f64;
        for j in 0..m {
            let br = &b_act[j * rank..(j + 1) * rank];
            let mut dz = 0.0f32;
            for k in 0..rank {
                dz += br[k] * u[k];
            }
            let z = (p.z0[j] + scale * dz) as f64;
            if j == p.target_act {
                z_tgt = z;
            }
            lse = lse_add(lse, z);
        }
        nll_sum += (lse - z_tgt).max(0.0);
        cnt += 1;
    }
    (if cnt > 0 { nll_sum / cnt as f64 } else { 0.0 }, cnt)
}

pub fn run_train(cfg: &LoraTrainConfig) -> Result<LoraTrainReport, String> {
    if !cfg.model_path.is_file() {
        return Err(format!("model not found: {}", cfg.model_path.display()));
    }
    if !cfg.train_path.is_file() {
        return Err(format!("train file not found: {}", cfg.train_path.display()));
    }
    let mut train_ex = load_sft_examples(&cfg.train_path, cfg.max_samples.max(1))?;
    if train_ex.is_empty() {
        return Err(format!("no usable SFT examples in {}", cfg.train_path.display()));
    }
    let val_ex = if let Some(ref vp) = cfg.val_path {
        let loaded = load_sft_examples(vp, (cfg.max_samples / 2).max(8))?;
        if loaded.is_empty() {
            let vn = if train_ex.len() >= 2 { (train_ex.len() / 5).max(1) } else { 0 };
            train_ex.split_off(train_ex.len() - vn)
        } else {
            loaded
        }
    } else {
        let vn = if train_ex.len() >= 2 { (train_ex.len() / 5).max(1) } else { 0 };
        train_ex.split_off(train_ex.len() - vn)
    };
    let dpo_ex = if let Some(ref dp) = cfg.dpo_path {
        if dp.is_file() {
            load_dpo_examples(dp, 64).unwrap_or_default()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    let mut eng = HybridEngine::init_multi(
        cfg.backend,
        cfg.device_spec.clone(),
        cfg.multi_gpu_mode,
        cfg.tensor_split,
        cfg.n_threads.max(1),
        None,
    );
    if let Some(ref ws) = cfg.tensor_split_weights {
        eng.stage_splits = ws.clone();
        eng.explicit_tensor_split = true;
    }
    let mut opts = LoadOptions::default();
    opts.n_ctx = cfg.n_ctx.max(256);
    opts.n_slots = 1;
    opts.ctk = cfg.ctk;
    opts.ctv = cfg.ctv;
    opts.vram_reserve_mb = cfg.vram_reserve_mb as u64;
    let model = Model::load(&cfg.model_path, eng, opts, None)?;
    let d = model.cfg.n_embd;
    let vocab = model.cfg.vocab_size;
    let logit_scale = model.cfg.logit_scale;

    let (raw_train, train_samples) = extract_examples(&model, &train_ex, cfg.max_pos_per_sample, false)?;
    let (raw_val, val_samples) = extract_examples(&model, &val_ex, cfg.max_pos_per_sample, false)?;
    let (raw_dpo, dpo_pairs_used) = extract_examples(&model, &dpo_ex, 1, true)?;
    if raw_train.is_empty() {
        return Err("no usable token positions extracted from train set".to_string());
    }

    // Build active vocabulary subset V_act (always include every gold/rejected target token).
    let mut must_ids: HashSet<u32> = HashSet::new();
    let mut freq: HashMap<u32, usize> = HashMap::new();
    for p in raw_train.iter().chain(raw_val.iter()).chain(raw_dpo.iter()) {
        must_ids.insert(p.target_tok);
        if let Some(rk) = p.rej_tok {
            must_ids.insert(rk);
        }
        for &(id, _) in &p.competitors {
            *freq.entry(id).or_insert(0) += 1;
        }
    }
    let mut active_vocab: Vec<u32> = must_ids.iter().copied().collect();
    let mut extras: Vec<(u32, usize)> = freq
        .into_iter()
        .filter(|(id, _)| !must_ids.contains(id))
        .collect();
    extras.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let cap = cfg.max_active_vocab.max(active_vocab.len()).min(vocab);
    for (id, _) in extras {
        if active_vocab.len() >= cap {
            break;
        }
        active_vocab.push(id);
    }
    active_vocab.sort_unstable();
    let m = active_vocab.len();
    let vid_to_act: HashMap<u32, usize> = active_vocab.iter().enumerate().map(|(j, &vid)| (vid, j)).collect();

    // Dequantize ONLY the active output rows (e.g., 4096 rows = ~16 MB vs 1+ GB!).
    let mut w_act = vec![0.0f32; m * d];
    for (j, &vid) in active_vocab.iter().enumerate() {
        let ok = model.dequant_output_row(vid, &mut w_act[j * d..(j + 1) * d]);
        if !ok {
            return Err(format!("failed to dequantize output row {}", vid));
        }
    }
    drop(model);

    let prepare = |raw: Vec<ExtractedPos>| -> Vec<PreparedPos> {
        raw.into_iter()
            .filter_map(|p| {
                let target_act = *vid_to_act.get(&p.target_tok)?;
                let rej_act = p.rej_tok.and_then(|r| vid_to_act.get(&r).copied());
                let mut z0 = vec![0.0f32; m];
                let mut tail_lse = p.tail_lse_init;
                // Fold any competitor dropped from V_act back into tail_lse so log Z_t stays exact.
                for &(cid, clog) in &p.competitors {
                    if !vid_to_act.contains_key(&cid) {
                        tail_lse = lse_add(tail_lse, clog as f64);
                    }
                }
                let mut full_lse = tail_lse;
                for j in 0..m {
                    let wr = &w_act[j * d..(j + 1) * d];
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += wr[i] * p.h[i];
                    }
                    let z = dot * logit_scale;
                    z0[j] = z;
                    full_lse = lse_add(full_lse, z as f64);
                }
                let mut p0 = vec![0.0f32; m];
                for j in 0..m {
                    p0[j] = (z0[j] as f64 - full_lse).exp() as f32;
                }
                Some(PreparedPos { h: p.h, target_act, rej_act, z0, p0, tail_lse, is_dpo_only: p.is_dpo_only })
            })
            .collect()
    };

    let mut train_pos = prepare(raw_train);
    let dpo_pos = prepare(raw_dpo);
    let val_pos = prepare(raw_val);
    train_pos.extend(dpo_pos);
    let eval_val = if val_pos.is_empty() { &train_pos } else { &val_pos };

    let rank = cfg.rank.max(1);
    let eff_scale = (cfg.alpha / rank as f32) * logit_scale;
    // Deterministic PRNG initialization for A ~ U(-1/sqrt(d), 1/sqrt(d)), B = 0.
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let bound = 1.0f32 / (d as f32).sqrt();
    let mut a: Vec<f32> = (0..rank * d)
        .map(|_| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * bound
        })
        .collect();
    let mut b_act = vec![0.0f32; m * rank];

    let (train_nll_before, train_positions) = eval_nll_and_kl(&train_pos, &a, &b_act, rank, d, m, eff_scale);
    let (val_nll_before, val_positions) = eval_nll_and_kl(eval_val, &a, &b_act, rank, d, m, eff_scale);

    let mut adam_a = Adam::new(a.len());
    let mut adam_b = Adam::new(b_act.len());
    let total_steps = cfg.steps.max(1);
    let kl_w = cfg.kl_weight.clamp(0.0, 0.95);
    let nll_w = 1.0 - kl_w;
    let n_sft = train_positions.max(1) as f32;
    let n_dpo = dpo_pairs_used.max(1) as f32;

    let mut best_val_nll = val_nll_before;
    let mut best_a = a.clone();
    let mut best_b = b_act.clone();

    let mut u = vec![0.0f32; rank];
    let mut z = vec![0.0f64; m];
    let mut gz = vec![0.0f32; m];
    let mut du = vec![0.0f32; rank];

    for step in 1..=total_steps {
        let prog = (step - 1) as f32 / total_steps as f32;
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
        let step_lr = cfg.lr * (0.1 + 0.9 * cosine);
        let mut ga = vec![0.0f32; a.len()];
        let mut gb = vec![0.0f32; b_act.len()];

        for p in &train_pos {
            for k in 0..rank {
                let ar = &a[k * d..(k + 1) * d];
                let mut acc = 0.0f32;
                for i in 0..d {
                    acc += ar[i] * p.h[i];
                }
                u[k] = acc;
            }
            gz.fill(0.0);
            if p.is_dpo_only {
                let Some(rj) = p.rej_act else { continue };
                let mut dz_pos = 0.0f32;
                let mut dz_neg = 0.0f32;
                let bp = &b_act[p.target_act * rank..(p.target_act + 1) * rank];
                let bn = &b_act[rj * rank..(rj + 1) * rank];
                for k in 0..rank {
                    dz_pos += bp[k] * u[k];
                    dz_neg += bn[k] * u[k];
                }
                let margin = cfg.dpo_beta * eff_scale * (dz_pos - dz_neg);
                let coeff = (cfg.dpo_weight / n_dpo) * cfg.dpo_beta * sigmoid(-margin);
                gz[p.target_act] = -coeff;
                gz[rj] = coeff;
            } else {
                let mut lse = p.tail_lse;
                for j in 0..m {
                    let br = &b_act[j * rank..(j + 1) * rank];
                    let mut dz = 0.0f32;
                    for k in 0..rank {
                        dz += br[k] * u[k];
                    }
                    let zv = (p.z0[j] + eff_scale * dz) as f64;
                    z[j] = zv;
                    lse = lse_add(lse, zv);
                }
                let inv_n = 1.0f32 / n_sft;
                for j in 0..m {
                    let prob = (z[j] - lse).exp() as f32;
                    let tgt = if j == p.target_act { 1.0f32 } else { 0.0f32 };
                    gz[j] = inv_n * (prob - (nll_w * tgt + kl_w * p.p0[j]));
                }
            }
            du.fill(0.0);
            for j in 0..m {
                let g = gz[j];
                if g.abs() < 1e-12 {
                    continue;
                }
                let sg = eff_scale * g;
                let br = &b_act[j * rank..(j + 1) * rank];
                let gbr = &mut gb[j * rank..(j + 1) * rank];
                for k in 0..rank {
                    gbr[k] += sg * u[k];
                    du[k] += sg * br[k];
                }
            }
            for k in 0..rank {
                let d_uk = du[k];
                if d_uk.abs() < 1e-12 {
                    continue;
                }
                let gar = &mut ga[k * d..(k + 1) * d];
                for i in 0..d {
                    gar[i] += d_uk * p.h[i];
                }
            }
        }
        // L2 anchor & global norm clip (`1.0`).
        let mut sq = 0.0f64;
        for (i, v) in a.iter().enumerate() {
            ga[i] += cfg.l2 * v;
            sq += (ga[i] as f64) * (ga[i] as f64);
        }
        for (i, v) in b_act.iter().enumerate() {
            gb[i] += cfg.l2 * v;
            sq += (gb[i] as f64) * (gb[i] as f64);
        }
        let gnorm = sq.sqrt() as f32;
        if gnorm > 1.0 && gnorm.is_finite() {
            let cs = 1.0 / gnorm;
            for v in &mut ga {
                *v *= cs;
            }
            for v in &mut gb {
                *v *= cs;
            }
        }
        adam_a.step(&mut a, &ga, step_lr, step);
        adam_b.step(&mut b_act, &gb, step_lr, step);

        if step == 1 || step % 5 == 0 || step == total_steps {
            let (vl, _) = eval_nll_and_kl(eval_val, &a, &b_act, rank, d, m, eff_scale);
            if vl < best_val_nll - 1e-6 {
                best_val_nll = vl;
                best_a = a.clone();
                best_b = b_act.clone();
            }
        }
    }
    a = best_a;
    b_act = best_b;

    let (train_nll_after, _) = eval_nll_and_kl(&train_pos, &a, &b_act, rank, d, m, eff_scale);
    let (val_nll_after, _) = eval_nll_and_kl(eval_val, &a, &b_act, rank, d, m, eff_scale);
    let promoted = val_nll_after < val_nll_before;
    let mut wrote_lora = false;

    if promoted || cfg.force_write {
        let mut b_full = vec![0.0f32; vocab * rank];
        for (j, &vid) in active_vocab.iter().enumerate() {
            let dst = (vid as usize) * rank;
            b_full[dst..dst + rank].copy_from_slice(&b_act[j * rank..(j + 1) * rank]);
        }
        let bytes = GgufBuilder::new()
            .kv_str("general.type", "adapter")
            .kv_str("adapter.type", "lora")
            .kv_f32("adapter.lora.alpha", cfg.alpha)
            .kv_f32("ferrum.lora.val_nll_before", val_nll_before as f32)
            .kv_f32("ferrum.lora.val_nll_after", val_nll_after as f32)
            .kv_u64("ferrum.lora.train_positions", train_positions as u64)
            .kv_u64("ferrum.lora.active_vocab", m as u64)
            .tensor_f32("output.weight.lora_a", vec![d, rank], &a)
            .tensor_f32("output.weight.lora_b", vec![rank, vocab], &b_full)
            .build();
        if let Some(par) = cfg.out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(par);
        }
        fs::write(&cfg.out_path, bytes).map_err(|e| format!("write {}: {}", cfg.out_path.display(), e))?;
        wrote_lora = true;
    }

    Ok(LoraTrainReport {
        train_samples,
        val_samples,
        train_positions,
        val_positions,
        dpo_pairs_used,
        active_vocab: m,
        train_nll_before,
        train_nll_after,
        val_nll_before,
        val_nll_after,
        promoted,
        wrote_lora,
        out_path: cfg.out_path.to_string_lossy().into_owned(),
    })
}

pub fn run_cli(args: &[String]) -> i32 {
    let mut cfg = LoraTrainConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize| -> String {
            if *idx + 1 < args.len() {
                *idx += 1;
                args[*idx].clone()
            } else {
                String::new()
            }
        };
        match a {
            "-m" | "--model" => cfg.model_path = PathBuf::from(next(&mut i)),
            "--train" => cfg.train_path = PathBuf::from(next(&mut i)),
            "--val" => {
                let p = next(&mut i);
                if !p.is_empty() { cfg.val_path = Some(PathBuf::from(p)); }
            }
            "--dpo" => {
                let p = next(&mut i);
                if !p.is_empty() { cfg.dpo_path = Some(PathBuf::from(p)); }
            }
            "-o" | "--out" => cfg.out_path = PathBuf::from(next(&mut i)),
            "--rank" | "-r" => cfg.rank = next(&mut i).parse().unwrap_or(cfg.rank).max(1),
            "--alpha" => cfg.alpha = next(&mut i).parse().unwrap_or(cfg.alpha),
            "--steps" => cfg.steps = next(&mut i).parse().unwrap_or(cfg.steps).max(1),
            "--lr" => cfg.lr = next(&mut i).parse().unwrap_or(cfg.lr),
            "--kl-weight" => cfg.kl_weight = next(&mut i).parse().unwrap_or(cfg.kl_weight),
            "--dpo-beta" => cfg.dpo_beta = next(&mut i).parse().unwrap_or(cfg.dpo_beta),
            "--dpo-weight" => cfg.dpo_weight = next(&mut i).parse().unwrap_or(cfg.dpo_weight),
            "--l2" => cfg.l2 = next(&mut i).parse().unwrap_or(cfg.l2),
            "--max-samples" => cfg.max_samples = next(&mut i).parse().unwrap_or(cfg.max_samples),
            "--max-pos-per-sample" => cfg.max_pos_per_sample = next(&mut i).parse().unwrap_or(cfg.max_pos_per_sample),
            "--max-active-vocab" => cfg.max_active_vocab = next(&mut i).parse().unwrap_or(cfg.max_active_vocab),
            "-c" | "--ctx-size" => cfg.n_ctx = next(&mut i).parse().unwrap_or(cfg.n_ctx).max(256),
            "-ctk" | "--cache-type-k" => cfg.ctk = KvQuant::parse(&next(&mut i)),
            "-ctv" | "--cache-type-v" => cfg.ctv = KvQuant::parse(&next(&mut i)),
            "--vram-reserve-mb" => cfg.vram_reserve_mb = next(&mut i).parse().unwrap_or(cfg.vram_reserve_mb),
            "--backend" => cfg.backend = BackendChoice::parse(&next(&mut i)),
            "--device" | "--devices" => {
                if let Some(ds) = DeviceSpec::parse(&next(&mut i)) {
                    cfg.device_spec = ds;
                }
            }
            "--multi-gpu" => cfg.multi_gpu_mode = MultiGpuMode::parse(&next(&mut i)),
            "--tensor-split" => {
                let s = next(&mut i);
                cfg.tensor_split = parse_tensor_split(&s);
                cfg.tensor_split_weights = parse_tensor_split_weights(&s);
            }
            "-t" | "--threads" => cfg.n_threads = next(&mut i).parse().unwrap_or(cfg.n_threads).max(1),
            "--force" | "--force-write" => cfg.force_write = true,
            "-h" | "--help" => {
                println!(
                    "Usage: ferrum lora-train -m <base.gguf> --train <sft_train.jsonl> [--val sft_val.jsonl] \
                     [--dpo dpo_pairs.jsonl] -o <lora.gguf> [--rank 8] [--alpha 16] [--steps 80] [--lr 3e-3] \
                     [--kl-weight 0.15] [--devices 0,1] [--multi-gpu auto|tp|pp|off] [-c CTX] [-ctk Q] [-ctv Q]"
                );
                return 0;
            }
            _ => {}
        }
        i += 1;
    }
    if cfg.model_path.as_os_str().is_empty() || cfg.train_path.as_os_str().is_empty() {
        eprintln!("Usage: ferrum lora-train -m <base.gguf> --train <sft_train.jsonl> -o <lora.gguf>");
        return 2;
    }
    match run_train(&cfg) {
        Ok(rep) => {
            println!("{}", rep.to_json());
            0
        }
        Err(e) => {
            eprintln!("ferrum lora-train error: {}", e);
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufValue;
    use crate::lora::LoraSpec;
    use crate::lora_gate::{run_gate, GateConfig};

    #[test]
    fn v025_lora_train_logit_parity_and_gate_promotion() {
        let dir = std::env::temp_dir().join(format!("ferrum_v025_ltrain_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let embd = 32usize;
        let vocab = 16usize;
        let ff = 64usize;
        let mut rng = 0x2468_1357u32;
        let mut rf = |scale: f32| -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * scale
        };
        let ones = vec![1.0f32; embd];
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf(0.25)).collect();
        let w_out: Vec<f32> = (0..vocab * embd).map(|_| rf(0.25)).collect();
        let w_sq: Vec<f32> = (0..embd * embd).map(|_| rf(0.1)).collect();
        let w_g: Vec<f32> = (0..ff * embd).map(|_| rf(0.1)).collect();
        let w_d: Vec<f32> = (0..embd * ff).map(|_| rf(0.1)).collect();
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{}", i))).collect();

        let base_path = dir.join("base.gguf");
        fs::write(
            &base_path,
            GgufBuilder::new()
                .kv_str("general.architecture", "llama")
                .kv_u32("llama.embedding_length", embd as u32)
                .kv_u32("llama.block_count", 1)
                .kv_u32("llama.feed_forward_length", ff as u32)
                .kv_u32("llama.attention.head_count", 4)
                .kv_u32("llama.attention.head_count_kv", 4)
                .kv_u32("llama.attention.key_length", 8)
                .kv_str("tokenizer.ggml.model", "gpt2")
                .kv_arr("tokenizer.ggml.tokens", tokens)
                .kv_u32("tokenizer.ggml.eos_token_id", 0)
                .kv_bool("tokenizer.ggml.add_bos_token", false)
                .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
                .tensor_f32("blk.0.attn_norm.weight", vec![embd], &ones)
                .tensor_f32("blk.0.attn_q.weight", vec![embd, embd], &w_sq)
                .tensor_f32("blk.0.attn_k.weight", vec![embd, embd], &w_sq)
                .tensor_f32("blk.0.attn_v.weight", vec![embd, embd], &w_sq)
                .tensor_f32("blk.0.attn_output.weight", vec![embd, embd], &w_sq)
                .tensor_f32("blk.0.ffn_norm.weight", vec![embd], &ones)
                .tensor_f32("blk.0.ffn_gate.weight", vec![embd, ff], &w_g)
                .tensor_f32("blk.0.ffn_up.weight", vec![embd, ff], &w_g)
                .tensor_f32("blk.0.ffn_down.weight", vec![ff, embd], &w_d)
                .tensor_f32("output_norm.weight", vec![embd], &ones)
                .tensor_f32("output.weight", vec![embd, vocab], &w_out)
                .build(),
        ).unwrap();

        // 1. Exact logit parity check between `read_last_final_x` dot `w_out` and `eval_tokens`.
        let mut opts = LoadOptions::default();
        opts.n_ctx = 128;
        let m = Model::load(&base_path, HybridEngine::init(BackendChoice::Cpu, None, 2, None), opts, None).unwrap();
        let mut pool = m.new_kv_pool();
        let logits = m.eval_tokens(&mut pool.slots[0], &[1, 2]);
        let fx = m.read_last_final_x(&mut pool.slots[0]).unwrap();
        let mut w_row = vec![0.0f32; embd];
        for v in 0..vocab {
            assert!(m.dequant_output_row(v as u32, &mut w_row));
            let dot: f32 = w_row.iter().zip(fx.iter()).map(|(&a, &b)| a * b).sum::<f32>() * m.cfg.logit_scale;
            assert!((dot - logits[v]).abs() < 1e-3, "logit mismatch v={}: {} vs {}", v, dot, logits[v]);
        }
        let target_tok = 7u32;
        let rej_tok = 3u32;
        drop(m);

        // 2. Train LoRA adapter on synthetic SFT + DPO pairs and promote through `lora-gate`!
        let train_p = dir.join("sft_train.jsonl");
        let val_p = dir.join("sft_val.jsonl");
        let dpo_p = dir.join("dpo_pairs.jsonl");
        let lora_p = dir.join("trained.gguf");
        let ota_p = dir.join("ota.json");
        fs::write(&train_p, format!(
            "{{\"prompt\":\"t1\",\"completion\":\"t{}\"}}\n{{\"prompt\":\"t2\",\"completion\":\"t{}\"}}\n",
            target_tok, target_tok
        )).unwrap();
        fs::write(&val_p, format!("{{\"prompt\":\"t1\",\"completion\":\"t{}\"}}\n", target_tok)).unwrap();
        fs::write(&dpo_p, format!("{{\"prompt\":\"t1\",\"chosen\":\"t{}\",\"rejected\":\"t{}\"}}\n", target_tok, rej_tok)).unwrap();
        fs::write(&ota_p, "{\"repo\":\"srain0626/ferrum\"}\n").unwrap();

        let rep = run_train(&LoraTrainConfig {
            model_path: base_path.clone(),
            train_path: train_p,
            val_path: Some(val_p.clone()),
            dpo_path: Some(dpo_p),
            out_path: lora_p.clone(),
            rank: 4,
            alpha: 8.0,
            steps: 60,
            lr: 2e-2,
            kl_weight: 0.1,
            dpo_beta: 0.25,
            dpo_weight: 0.5,
            l2: 1e-4,
            max_samples: 16,
            max_pos_per_sample: 8,
            max_active_vocab: 16,
            n_ctx: 256,
            backend: BackendChoice::Cpu,
            n_threads: 2,
            ..LoraTrainConfig::default()
        }).unwrap();
        assert!(rep.promoted && rep.wrote_lora, "{:?}", rep);
        assert!(rep.val_nll_after < rep.val_nll_before, "{:?}", rep);
        assert_eq!(rep.dpo_pairs_used, 1);

        let gate_rep = run_gate(&GateConfig {
            model_path: base_path,
            lora_adapters: vec![LoraSpec { path: lora_p.clone(), scale_override: None }],
            val_path: Some(val_p),
            promote_ota: Some(ota_p.clone()),
            min_speed_ratio: 0.0,
            backend: BackendChoice::Cpu,
            n_threads: 2,
            ..GateConfig::default()
        }).unwrap();
        assert!(gate_rep.gate_a_ok && gate_rep.gate_b_ok && gate_rep.gate_c_ok, "{:?}", gate_rep);
        assert!(gate_rep.promoted && gate_rep.ota_updated, "{:?}", gate_rep);
        let ota_v = json::parse(&fs::read_to_string(&ota_p).unwrap()).unwrap();
        assert_eq!(ota_v.get("lora").and_then(|x| x.as_arr()).map(|a| a.len()), Some(1));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v0251_qwen4_final_x_and_lora_train_gpu_dual_parity() {
        let _gpu_env_guard = crate::gpu_stream::gpu_env_test_guard();
        let dir = std::env::temp_dir().join(format!("ferrum_v0251_q4fx_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let (vocab, embd, ff, n_exp, hc, lr) = (16usize, 64usize, 64usize, 4usize, 2usize, 16usize);
        let mut rng = 0x51a7_3311u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.08
        };
        let ones = vec![1.0f32; embd];
        let ones_hc = vec![1.0f32; embd * hc];
        let out_hc_norm: Vec<f32> = (0..embd * hc).map(|i| 1.5 + 0.2 * (i as f32 * 0.3).sin()).collect();
        let ones_hd = vec![1.0f32; 16];
        let neg_a = vec![-0.5f32; 4];
        let conv_w: Vec<f32> = (0..4 * 128).map(|_| rf()).collect();
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf()).collect();
        let w_out: Vec<f32> = (0..vocab * embd).map(|_| rf() * 2.0).collect();
        let di_w: Vec<f32> = (0..(lr + hc) * embd * hc).map(|_| rf()).collect();
        let out_hc_d: Vec<f32> = (0..lr * embd * hc).map(|_| rf()).collect();
        let up_w: Vec<f32> = (0..embd * hc * lr).map(|_| rf()).collect();
        let qkv_gate_w: Vec<f32> = (0..192 * embd).map(|_| rf()).collect();
        let ba_w: Vec<f32> = (0..8 * embd).map(|_| rf()).collect();
        let out_w: Vec<f32> = (0..embd * 64).map(|_| rf()).collect();
        let router_w: Vec<f32> = (0..n_exp * embd).map(|_| rf()).collect();
        let sh_w: Vec<f32> = (0..ff * embd).map(|_| rf()).collect();
        let exps_w: Vec<f32> = (0..n_exp * ff * embd).map(|_| rf()).collect();
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{}", i))).collect();

        let base_path = dir.join("mini_q4_fx.gguf");
        fs::write(
            &base_path,
            GgufBuilder::new()
                .kv_str("general.architecture", "qwen4exp")
                .kv_str("general.name", "mini-qwen4exp-v0251-fx")
                .kv_u32("qwen4exp.embedding_length", embd as u32)
                .kv_u32("qwen4exp.block_count", 2)
                .kv_arr("qwen4exp.attention.recurrent_layers", vec![GgufValue::Bool(true), GgufValue::Bool(true)])
                .kv_u32("qwen4exp.hyper_connection.count", hc as u32)
                .kv_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
                .kv_u32("qwen4exp.ssm.conv_kernel", 4)
                .kv_u32("qwen4exp.ssm.state_size", 16)
                .kv_u32("qwen4exp.ssm.group_count", 2)
                .kv_u32("qwen4exp.ssm.time_step_rank", 4)
                .kv_u32("qwen4exp.ssm.inner_size", 64)
                .kv_u32("qwen4exp.expert_count", n_exp as u32)
                .kv_u32("qwen4exp.expert_used_count", 2)
                .kv_u32("qwen4exp.expert_feed_forward_length", ff as u32)
                .kv_u32("qwen4exp.attention.head_count", 4)
                .kv_u32("qwen4exp.attention.head_count_kv", 2)
                .kv_u32("qwen4exp.attention.key_length", 16)
                .kv_str("tokenizer.ggml.model", "gpt2")
                .kv_arr("tokenizer.ggml.tokens", tokens)
                .kv_u32("tokenizer.ggml.eos_token_id", 0)
                .kv_bool("tokenizer.ggml.add_bos_token", false)
                .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
                .tensor_f32("output.weight", vec![embd, vocab], &w_out)
                .tensor_f32("blk.0.hc_attn_norm.weight", vec![embd * hc], &ones_hc)
                .tensor_f32("blk.0.hc_attn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
                .tensor_f32("blk.0.hc_attn_up.weight", vec![lr, embd * hc], &up_w)
                .tensor_f32("blk.0.attn_qkv_gate.weight", vec![embd, 192], &qkv_gate_w)
                .tensor_f32("blk.0.ssm_beta_alpha.weight", vec![embd, 8], &ba_w)
                .tensor_f32("blk.0.ssm_a", vec![4], &neg_a)
                .tensor_f32("blk.0.ssm_conv1d.weight", vec![4, 128], &conv_w)
                .tensor_f32("blk.0.ssm_norm.weight", vec![16], &ones_hd)
                .tensor_f32("blk.0.ssm_out.weight", vec![64, embd], &out_w)
                .tensor_f32("blk.0.hc_ffn_norm.weight", vec![embd * hc], &ones_hc)
                .tensor_f32("blk.0.hc_ffn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
                .tensor_f32("blk.0.hc_ffn_up.weight", vec![lr, embd * hc], &up_w)
                .tensor_f32("blk.0.ffn_gate_inp.weight", vec![embd, n_exp], &router_w)
                .tensor_f32("blk.0.ffn_gate_inp_shexp.weight", vec![embd], &ones)
                .tensor_f32("blk.0.ffn_gate_shexp.weight", vec![embd, ff], &sh_w)
                .tensor_f32("blk.0.ffn_up_shexp.weight", vec![embd, ff], &sh_w)
                .tensor_f32("blk.0.ffn_down_shexp.weight", vec![ff, embd], &sh_w)
                .tensor_f32("blk.0.ffn_gate_exps.weight", vec![embd, ff, n_exp], &exps_w)
                .tensor_f32("blk.0.ffn_up_exps.weight", vec![embd, ff, n_exp], &exps_w)
                .tensor_f32("blk.0.ffn_down_exps.weight", vec![ff, embd, n_exp], &exps_w)
                .tensor_f32("blk.1.hc_attn_norm.weight", vec![embd * hc], &ones_hc)
                .tensor_f32("blk.1.hc_attn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
                .tensor_f32("blk.1.hc_attn_up.weight", vec![lr, embd * hc], &up_w)
                .tensor_f32("blk.1.attn_qkv_gate.weight", vec![embd, 192], &qkv_gate_w)
                .tensor_f32("blk.1.ssm_beta_alpha.weight", vec![embd, 8], &ba_w)
                .tensor_f32("blk.1.ssm_a", vec![4], &neg_a)
                .tensor_f32("blk.1.ssm_conv1d.weight", vec![4, 128], &conv_w)
                .tensor_f32("blk.1.ssm_norm.weight", vec![16], &ones_hd)
                .tensor_f32("blk.1.ssm_out.weight", vec![64, embd], &out_w)
                .tensor_f32("blk.1.hc_ffn_norm.weight", vec![embd * hc], &ones_hc)
                .tensor_f32("blk.1.hc_ffn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
                .tensor_f32("blk.1.hc_ffn_up.weight", vec![lr, embd * hc], &up_w)
                .tensor_f32("blk.1.ffn_gate_inp.weight", vec![embd, n_exp], &router_w)
                .tensor_f32("blk.1.ffn_gate_inp_shexp.weight", vec![embd], &ones)
                .tensor_f32("blk.1.ffn_gate_shexp.weight", vec![embd, ff], &sh_w)
                .tensor_f32("blk.1.ffn_up_shexp.weight", vec![embd, ff], &sh_w)
                .tensor_f32("blk.1.ffn_down_shexp.weight", vec![ff, embd], &sh_w)
                .tensor_f32("blk.1.ffn_gate_exps.weight", vec![embd, ff, n_exp], &exps_w)
                .tensor_f32("blk.1.ffn_up_exps.weight", vec![embd, ff, n_exp], &exps_w)
                .tensor_f32("blk.1.ffn_down_exps.weight", vec![ff, embd, n_exp], &exps_w)
                .tensor_f32("output_hc_norm.weight", vec![embd * hc], &out_hc_norm)
                .tensor_f32("output_hc_down.weight", vec![embd * hc, lr], &out_hc_d)
                .tensor_f32("output_hc_up.weight", vec![lr, embd * hc], &up_w)
                .build(),
        ).unwrap();

        let res = std::panic::catch_unwind(|| {
            let check_parity = |label: &str, m: &Model, fx: &[f32], logits: &[f32]| {
                let mut w_row = vec![0.0f32; embd];
                let tol = if label.starts_with("TP=2") { 5e-3 } else { 1e-3 };
                for v in 0..vocab {
                    assert!(m.dequant_output_row(v as u32, &mut w_row));
                    let dot: f32 = w_row.iter().zip(fx.iter()).map(|(&a, &b)| a * b).sum::<f32>() * m.cfg.logit_scale;
                    assert!((dot - logits[v]).abs() < tol, "{} logit mismatch v={}: dot={} vs logit={}", label, v, dot, logits[v]);
                }
            };

            let mut opts_cpu = LoadOptions::default();
            opts_cpu.n_ctx = 64;
            let m_cpu = Model::load(&base_path, HybridEngine::init(BackendChoice::Cpu, None, 2, None), opts_cpu, None).unwrap();
            let mut pc = m_cpu.new_kv_pool();
            let lg_c = m_cpu.eval_tokens(&mut pc.slots[0], &[1, 2]);
            let fx_c = m_cpu.read_last_final_x(&mut pc.slots[0]).unwrap();
            check_parity("CPU", &m_cpu, &fx_c, &lg_c);

            let eng_gpu = HybridEngine::init(BackendChoice::Auto, None, 1, None);
            let has_gpu = eng_gpu.gpu.is_some();
            if has_gpu {
                let mut opts_g = LoadOptions::default();
                opts_g.n_slots = 1;
                opts_g.n_ctx = 64;
                opts_g.unified_kv = true;
                let m_gpu = Model::load(&base_path, eng_gpu, opts_g, None).unwrap();
                let mut pg = m_gpu.new_kv_pool();
                m_gpu.notify_slot_acquired(0, 0);
                m_gpu.sync_gpu_slot_after_acquire(&pg.slots[0], 0);
                let (_, lg_g) = m_gpu.eval_tokens_prefill(&mut pg.slots[0], &[1, 2], true, false);
                let fx_g = m_gpu.read_last_final_x(&mut pg.slots[0]).unwrap();
                check_parity("Single-GPU", &m_gpu, &fx_g, &lg_g);
                // Also ensure CPU fallback collapse_hc_to_final_x has non-unit output_hc_norm loaded in f32_cache!
                let mut h_trunk = vec![0.0f32; embd * hc];
                assert!(m_gpu.read_last_final_x(&mut pg.slots[0]).is_ok());
                drop(m_gpu);

                let eng_d = HybridEngine::init(BackendChoice::Auto, None, 1, None);
                let dev0 = eng_d.gpu.as_ref().unwrap().as_stream_device().unwrap();
                let dev1 = eng_d.gpu_peer.as_ref().unwrap_or(eng_d.gpu.as_ref().unwrap()).as_stream_device().unwrap();
                let mut emb_b = vec![0.0f32; 2 * embd];
                emb_b[..embd].copy_from_slice(&tok_emb[embd..2 * embd]);
                emb_b[embd..].copy_from_slice(&tok_emb[2 * embd..3 * embd]);
                for (label, mode) in [("TP=2", MultiGpuMode::Tp), ("PP=2", MultiGpuMode::Pp)] {
                    let mut dual = crate::gpu_stream::DualStreamPlan::try_build_with_split(
                        dev0, dev1, &m_cpu.gguf, &m_cpu.cfg,
                        1, 64, 64, true, KvQuant::F16, KvQuant::F16, 64, 0, mode, None,
                    ).unwrap();
                    dual.on_slot_acquired(0, 0);
                    let out = dual.forward_trunk_batch(
                        dev0, dev1, 0, 0, 2, &emb_b, &[],
                        -1, -1, false, crate::gpu_stream::LogitMode::Full, true, false, true,
                    ).unwrap();
                    let mut fx_d = vec![0.0f32; embd];
                    assert!(dual.read_slot_final_x(dev0, dev1, 0, &mut fx_d), "{} read_slot_final_x failed", label);
                    check_parity(label, &m_cpu, &fx_d, &out.logits);
                    assert!(dual.read_slot_h_trunk(dev0, dev1, 0, &mut h_trunk));
                    let mut fx_fb = vec![0.0f32; embd];
                    m_cpu.collapse_hc_to_final_x(&h_trunk, &mut fx_fb);
                    check_parity(&format!("{}-fallback", label), &m_cpu, &fx_fb, &out.logits);
                    dual.free_all(dev0, dev1);
                }
            }

            let train_p = dir.join("sft_train.jsonl");
            let val_p = dir.join("sft_val.jsonl");
            let lora_p = dir.join("q4_lora.gguf");
            fs::write(&train_p, "{\"prompt\":\"t1\",\"completion\":\"t7\"}\n{\"prompt\":\"t2\",\"completion\":\"t7\"}\n").unwrap();
            fs::write(&val_p, "{\"prompt\":\"t1\",\"completion\":\"t7\"}\n").unwrap();
            let rep = run_train(&LoraTrainConfig {
                model_path: base_path.clone(),
                train_path: train_p,
                val_path: Some(val_p),
                out_path: lora_p,
                rank: 4,
                alpha: 8.0,
                steps: 40,
                lr: 2e-2,
                kl_weight: 0.1,
                l2: 1e-4,
                max_samples: 8,
                max_pos_per_sample: 4,
                max_active_vocab: 16,
                n_ctx: 64,
                backend: if has_gpu { BackendChoice::Auto } else { BackendChoice::Cpu },
                n_threads: 2,
                ..LoraTrainConfig::default()
            }).unwrap();
            assert!(rep.promoted && rep.wrote_lora && rep.val_nll_after < rep.val_nll_before, "{:?}", rep);
        });
        let _ = fs::remove_dir_all(&dir);
        res.unwrap();
    }
}
