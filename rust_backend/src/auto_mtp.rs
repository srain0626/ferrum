//! Universal Post-hoc Dense -> MTP Sidecar (`auto_mtp_v1`) Scaffolder,
//! Architecture Adapter, Exact CPU Reference Runtime, and Async CPU Cooperative
//! Suffix-Automaton / Rolling N-Gram Drafter (zero external crates).
//!
//! Never modifies the base Dense GGUF (`0` bytes altered). A sidecar GGUF mounts
//! virtual layer `blk.{L}` with 3-tap fusion (`[L/2, 3L/4, L-1]` + `enorm(emb)`),
//! `2048`-token SWA attention (O(1) KV regardless of prompt length), and a
//! structurally pruned slim SwiGLU/GeGLU FFN (`Q8_0` ~175 MiB for 30B Dense).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{mpsc, Arc, Mutex};
use std::thread;

use crate::backend_cpu::{apply_rope_neox, apply_rope_norm, gelu, rms_norm, silu, softmax_inplace};
use crate::gguf::{GgufBuilder, GgufModelFile, GgufValue};
use crate::model::{ModelArch, ModelConfig};
use crate::quant::{dequantize_row, f32_to_f16, quantize_f32_to_q8_0, GgmlType};

pub const AUTO_MTP_PATCH_KIND: &str = "auto_mtp_v1";
pub const AUTO_MTP_DEFAULT_SWA: usize = 16;

pub fn is_auto_mtp_v1_gguf(path: &Path) -> bool {
    let Ok(g) = GgufModelFile::open(path) else {
        return false;
    };
    g.get_str("ferrum.patch_kind") == Some(AUTO_MTP_PATCH_KIND)
}

#[derive(Clone, Debug)]
pub struct AutoMtpConfig {
    pub arch: ModelArch,
    pub base_layers: usize,
    pub tap_layers: [usize; 3],
    pub n_embd: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rope_is_norm: bool,
    pub uses_rope: bool,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    #[allow(dead_code)]
    pub embd_norm: bool,
    #[allow(dead_code)]
    pub embd_scale: f32,
    pub attn_scale: f32,
    pub v_unit_norm: bool,
    pub ffn_use_gelu: bool,
    pub logit_scale: f32,
    pub final_logit_softcap: f32,
    pub ffn_dim: usize,
    pub sliding_window: usize,
}

impl AutoMtpConfig {
    pub fn default_taps(base_layers: usize) -> [usize; 3] {
        let l = base_layers.max(1);
        let t2 = l - 1;
        let t1 = ((3 * l) / 4).min(t2);
        let t0 = (l / 2).min(t1);
        [t0, t1, t2]
    }

    pub fn from_base_cfg(base: &ModelConfig, ffn_dim: usize, sliding_window: usize) -> Self {
        let last_l = base.n_layers.saturating_sub(1);
        // Prefer the last RoPE-enabled local attention block in the top 2 layers (e.g. blk.50 on Muse-Glimmer
        // where blk.51 is Global NoPE), while keeping taps anchored at [L/2, 3L/4, L-1].
        let donor_l = if base.layer_uses_rope(last_l) {
            last_l
        } else if last_l > 0 && base.layer_uses_rope(last_l - 1) {
            last_l - 1
        } else {
            last_l
        };
        let uses_rope = base.layer_uses_rope(donor_l);
        let head_dim = base.head_dim_swa.max(1).min(base.head_dim.max(1));
        Self {
            arch: base.arch,
            base_layers: base.n_layers,
            tap_layers: Self::default_taps(base.n_layers),
            n_embd: base.n_embd,
            n_heads: base.n_heads,
            n_kv_heads: base.n_kv_heads,
            head_dim,
            rope_dim: base.rope_dim.min(head_dim),
            rope_freq_base: if base.rope_freq_base_swa > 0.0 {
                base.rope_freq_base_swa
            } else {
                base.rope_freq_base
            },
            rope_is_norm: base.rope_is_norm,
            uses_rope,
            rms_eps: base.rms_eps,
            post_norm_eps: base.post_norm_eps,
            embd_norm: base.embd_norm,
            embd_scale: base.embd_scale,
            attn_scale: base.attn_scale,
            v_unit_norm: base.v_unit_norm,
            ffn_use_gelu: base.ffn_use_gelu,
            logit_scale: base.logit_scale,
            final_logit_softcap: base.final_logit_softcap,
            ffn_dim,
            sliding_window: sliding_window.max(8),
        }
    }

    pub fn from_base_and_sidecar(base: &ModelConfig, sidecar: &GgufModelFile) -> Result<Self, String> {
        if sidecar.get_str("ferrum.patch_kind") != Some(AUTO_MTP_PATCH_KIND) {
            return Err("sidecar is not ferrum.patch_kind=auto_mtp_v1".to_string());
        }
        let l = sidecar
            .get_u32("ferrum.auto_mtp.base_layers")
            .map(|x| x as usize)
            .unwrap_or(base.n_layers);
        if l != base.n_layers {
            return Err(format!(
                "auto_mtp sidecar base_layers={} mismatches base model n_layers={}",
                l, base.n_layers
            ));
        }
        let ffn_dim = sidecar
            .get_u32("ferrum.auto_mtp.ffn_dim")
            .map(|x| x as usize)
            .ok_or("missing ferrum.auto_mtp.ffn_dim")?;
        let swa = sidecar
            .get_u32("ferrum.auto_mtp.sliding_window")
            .map(|x| x as usize)
            .unwrap_or(AUTO_MTP_DEFAULT_SWA);
        let mut cfg = Self::from_base_cfg(base, ffn_dim, swa);
        if let Some(taps) = sidecar
            .metadata
            .get("ferrum.auto_mtp.tap_layers")
            .and_then(|v| v.as_u32_array())
        {
            if taps.len() == 3 {
                cfg.tap_layers = [
                    (taps[0] as usize).min(l - 1),
                    (taps[1] as usize).min(l - 1),
                    (taps[2] as usize).min(l - 1),
                ];
            }
        }
        if let Some(hd) = sidecar.get_u32("ferrum.auto_mtp.head_dim") {
            cfg.head_dim = hd as usize;
            cfg.rope_dim = cfg.rope_dim.min(cfg.head_dim);
            if !cfg.arch.is_gemma4() {
                cfg.attn_scale = 1.0 / (cfg.head_dim as f32).sqrt();
            }
        }
        if let Some(ur) = sidecar.metadata.get("ferrum.auto_mtp.uses_rope").and_then(|v| v.as_bool()) {
            cfg.uses_rope = ur;
        }
        Ok(cfg)
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

pub fn compute_slim_ffn_dim(n_ff: usize, ratio: f32, tp_align: usize) -> usize {
    let raw = ((n_ff as f32) * ratio.clamp(0.15, 1.0)).round() as usize;
    if n_ff >= 512 {
        let rounded = ((raw + 511) / 512) * 512;
        rounded.clamp(512, (n_ff / 512) * 512)
    } else {
        let align = tp_align.max(2);
        let rounded = ((raw.max(align) + align - 1) / align) * align;
        rounded.min((n_ff / align).max(1) * align).max(2.min(n_ff))
    }
}

fn load_gguf_f32(gguf: &GgufModelFile, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
    let ti = gguf.tensors.get(name)?;
    let cols = ti.cols().max(1);
    let n_elem = ti.n_elements();
    let rows = n_elem / cols;
    let raw = gguf.tensor_bytes(ti);
    let rb = ti.qtype.row_bytes(cols);
    let mut out = vec![0.0f32; n_elem];
    for r in 0..rows {
        dequantize_row(ti.qtype, &raw[r * rb..(r + 1) * rb], &mut out[r * cols..(r + 1) * cols]);
    }
    Some((ti.dims.clone(), out))
}

pub(crate) fn encode_q8_0_matrix(data: &[f32], cols: usize, rows: usize) -> Vec<u8> {
    debug_assert!(cols >= 32 && cols % 32 == 0 && data.len() >= rows * cols);
    let nb = cols / 32;
    let mut out = Vec::with_capacity(rows * nb * 34);
    let mut qtmp = Vec::with_capacity(nb);
    for r in 0..rows {
        quantize_f32_to_q8_0(&data[r * cols..(r + 1) * cols], &mut qtmp);
        for blk in &qtmp {
            out.extend_from_slice(&f32_to_f16(blk.d).to_le_bytes());
            for &q in &blk.qs {
                out.push(q as u8);
            }
        }
    }
    out
}

fn encode_matrix_bytes(data: &[f32], cols: usize, rows: usize, prefer_q8: bool) -> (GgmlType, Vec<u8>) {
    if prefer_q8 && cols >= 32 && cols % 32 == 0 {
        (GgmlType::Q8_0, encode_q8_0_matrix(data, cols, rows))
    } else {
        let mut out = Vec::with_capacity(data.len() * 4);
        for &v in data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        (GgmlType::F32, out)
    }
}

#[derive(Clone, Debug)]
pub struct AutoMtpWeights {
    pub tap_norms: Vec<f32>,          // [3 * d]
    pub enorm: Vec<f32>,              // [d]
    pub eh_proj: Vec<f32>,            // [d, 4 * d] row-major
    pub attn_norm: Vec<f32>,          // [d]
    pub wq: Vec<f32>,                 // [q_dim, d]
    pub w_attn_gate: Option<Vec<f32>>, // [q_dim, d] (Muse-Glimmer / gated attention)
    pub wk: Vec<f32>,                 // [kv_dim, d]
    pub wv: Vec<f32>,                 // [kv_dim, d]
    pub wo: Vec<f32>,                 // [d, q_dim]
    pub q_norm: Option<Vec<f32>>,     // [head_dim]
    pub k_norm: Option<Vec<f32>>,     // [head_dim]
    pub post_attn_norm: Option<Vec<f32>>, // [d]
    pub ffn_norm: Vec<f32>,           // [d]
    pub w_gate: Vec<f32>,             // [ff, d]
    pub w_up: Vec<f32>,               // [ff, d]
    pub w_down: Vec<f32>,             // [d, ff]
    pub post_ffn_norm: Option<Vec<f32>>, // [d]
    pub head_norm: Vec<f32>,          // [d]
}

impl AutoMtpWeights {
    pub fn total_params(&self) -> usize {
        self.tap_norms.len()
            + self.enorm.len()
            + self.eh_proj.len()
            + self.attn_norm.len()
            + self.wq.len()
            + self.w_attn_gate.as_ref().map(|v| v.len()).unwrap_or(0)
            + self.wk.len()
            + self.wv.len()
            + self.wo.len()
            + self.q_norm.as_ref().map(|v| v.len()).unwrap_or(0)
            + self.k_norm.as_ref().map(|v| v.len()).unwrap_or(0)
            + self.post_attn_norm.as_ref().map(|v| v.len()).unwrap_or(0)
            + self.ffn_norm.len()
            + self.w_gate.len()
            + self.w_up.len()
            + self.w_down.len()
            + self.post_ffn_norm.as_ref().map(|v| v.len()).unwrap_or(0)
            + self.head_norm.len()
    }

    pub fn from_gguf(gguf: &GgufModelFile, cfg: &AutoMtpConfig) -> Result<Self, String> {
        let p = format!("blk.{}", cfg.base_layers);
        let req = |suffix: &str| -> Result<Vec<f32>, String> {
            let name = format!("{}.{}", p, suffix);
            load_gguf_f32(gguf, &name)
                .map(|(_, v)| v)
                .ok_or_else(|| format!("auto_mtp sidecar missing tensor {}", name))
        };
        let opt = |suffix: &str| -> Option<Vec<f32>> {
            load_gguf_f32(gguf, &format!("{}.{}", p, suffix)).map(|(_, v)| v)
        };
        Ok(Self {
            tap_norms: req("nextn.tap_norms.weight")?,
            enorm: req("nextn.enorm.weight")?,
            eh_proj: req("nextn.eh_proj.weight")?,
            attn_norm: req("attn_norm.weight")?,
            wq: req("attn_q.weight")?,
            w_attn_gate: opt("attn_gate.weight").filter(|v| v.len() == cfg.q_dim() * cfg.n_embd),
            wk: req("attn_k.weight")?,
            wv: req("attn_v.weight")?,
            wo: req("attn_output.weight")?,
            q_norm: opt("attn_q_norm.weight"),
            k_norm: opt("attn_k_norm.weight"),
            post_attn_norm: opt("post_attention_norm.weight"),
            ffn_norm: req("ffn_norm.weight")?,
            w_gate: req("ffn_gate.weight")?,
            w_up: req("ffn_up.weight")?,
            w_down: req("ffn_down.weight")?,
            post_ffn_norm: opt("post_ffw_norm.weight"),
            head_norm: req("nextn.head_norm.weight")?,
        })
    }

    pub fn to_gguf_bytes(
        &self,
        cfg: &AutoMtpConfig,
        arch_str: &str,
        prefer_q8: bool,
        extra_f32_meta: &[(&str, f32)],
    ) -> Vec<u8> {
        let d = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ff = cfg.ffn_dim;
        let p = format!("blk.{}", cfg.base_layers);
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", arch_str)
            .kv_str("general.type", "mtp_patch")
            .kv_str("ferrum.patch_kind", AUTO_MTP_PATCH_KIND)
            .kv_bool("ferrum.auto_mtp.enabled", true)
            .kv_u32("ferrum.auto_mtp.nextn_layers", 1)
            .kv_u32("ferrum.auto_mtp.base_layers", cfg.base_layers as u32)
            .kv_u32("ferrum.auto_mtp.ffn_dim", ff as u32)
            .kv_u32("ferrum.auto_mtp.head_dim", cfg.head_dim as u32)
            .kv_u32("ferrum.auto_mtp.sliding_window", cfg.sliding_window as u32)
            .kv_bool("ferrum.auto_mtp.uses_rope", cfg.uses_rope)
            .kv_arr(
                "ferrum.auto_mtp.tap_layers",
                cfg.tap_layers
                    .iter()
                    .map(|&l| GgufValue::U32(l as u32))
                    .collect(),
            );
        for &(k, v) in extra_f32_meta {
            b = b.kv_f32(k, v);
        }

        let add_mat = |b: GgufBuilder, suffix: &str, cols: usize, rows: usize, data: &[f32]| -> GgufBuilder {
            let (qt, raw) = encode_matrix_bytes(data, cols, rows, prefer_q8);
            b.tensor_raw(&format!("{}.{}", p, suffix), vec![cols, rows], qt, raw)
        };
        b = add_mat(b, "nextn.eh_proj.weight", 4 * d, d, &self.eh_proj);
        b = add_mat(b, "attn_q.weight", d, q_dim, &self.wq);
        if let Some(ref wg) = self.w_attn_gate {
            b = add_mat(b, "attn_gate.weight", d, q_dim, wg);
        }
        b = add_mat(b, "attn_k.weight", d, kv_dim, &self.wk);
        b = add_mat(b, "attn_v.weight", d, kv_dim, &self.wv);
        b = add_mat(b, "attn_output.weight", q_dim, d, &self.wo);
        b = add_mat(b, "ffn_gate.weight", d, ff, &self.w_gate);
        b = add_mat(b, "ffn_up.weight", d, ff, &self.w_up);
        b = add_mat(b, "ffn_down.weight", ff, d, &self.w_down);

        b = b
            .tensor_f32(&format!("{}.nextn.tap_norms.weight", p), vec![3 * d], &self.tap_norms)
            .tensor_f32(&format!("{}.nextn.enorm.weight", p), vec![d], &self.enorm)
            .tensor_f32(&format!("{}.attn_norm.weight", p), vec![d], &self.attn_norm)
            .tensor_f32(&format!("{}.ffn_norm.weight", p), vec![d], &self.ffn_norm)
            .tensor_f32(&format!("{}.nextn.head_norm.weight", p), vec![d], &self.head_norm);
        if let Some(ref v) = self.q_norm {
            b = b.tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![v.len()], v);
        }
        if let Some(ref v) = self.k_norm {
            b = b.tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![v.len()], v);
        }
        if let Some(ref v) = self.post_attn_norm {
            b = b.tensor_f32(&format!("{}.post_attention_norm.weight", p), vec![v.len()], v);
        }
        if let Some(ref v) = self.post_ffn_norm {
            b = b.tensor_f32(&format!("{}.post_ffw_norm.weight", p), vec![v.len()], v);
        }
        b.build()
    }
}

#[derive(Clone, Debug)]
pub struct ScaffoldSummary {
    pub out_path: String,
    pub arch: String,
    pub base_layers: usize,
    pub tap_layers: [usize; 3],
    pub n_embd: usize,
    pub base_ffn_dim: usize,
    pub slim_ffn_dim: usize,
    pub params: usize,
    pub bytes_written: u64,
}

fn l2_norm(s: &[f32]) -> f32 {
    let mut acc = 0.0f64;
    for &v in s {
        acc += (v as f64) * (v as f64);
    }
    acc.sqrt() as f32
}

/// Clone `blk.{L-1}` from any non-MTP Dense GGUF into a slim 1-layer `auto_mtp_v1` sidecar.
/// Base GGUF is opened read-only (`0` bytes modified).
pub fn scaffold_sidecar(
    base_path: &Path,
    out_path: &Path,
    ffn_ratio: f32,
) -> Result<ScaffoldSummary, String> {
    let gguf = GgufModelFile::open(base_path)?;
    let vocab_size = gguf
        .tensors
        .get("token_embd.weight")
        .map(|t| t.rows())
        .or_else(|| gguf.tensors.get("output.weight").map(|t| t.rows()))
        .unwrap_or(1);
    let base_cfg = ModelConfig::from_gguf(&gguf, vocab_size);
    if base_cfg.n_experts > 0 {
        return Err(format!(
            "auto-mtp targets Dense models (found n_experts={}); MoE models already use native MTP",
            base_cfg.n_experts
        ));
    }
    if base_cfg.n_layers == 0 {
        return Err("base model has 0 layers".to_string());
    }
    let last_l = base_cfg.n_layers - 1;
    let donor_l = if base_cfg.layer_uses_rope(last_l) {
        last_l
    } else if last_l > 0 && base_cfg.layer_uses_rope(last_l - 1) {
        last_l - 1
    } else {
        last_l
    };
    let pre = format!("blk.{}", donor_l);
    let d = base_cfg.n_embd;

    let (_, attn_norm) = load_gguf_f32(&gguf, &format!("{}.attn_norm.weight", pre))
        .unwrap_or_else(|| (vec![d], vec![1.0f32; d]));
    let (wq_dims, wq_raw) = load_gguf_f32(&gguf, &format!("{}.attn_q.weight", pre))
        .ok_or_else(|| format!("missing {}.attn_q.weight", pre))?;
    let (wk_dims, wk) = load_gguf_f32(&gguf, &format!("{}.attn_k.weight", pre))
        .ok_or_else(|| format!("missing {}.attn_k.weight", pre))?;
    let (_, wv) = load_gguf_f32(&gguf, &format!("{}.attn_v.weight", pre))
        .ok_or_else(|| format!("missing {}.attn_v.weight", pre))?;
    let (_, wo) = load_gguf_f32(&gguf, &format!("{}.attn_output.weight", pre))
        .ok_or_else(|| format!("missing {}.attn_output.weight", pre))?;

    let kv_dim = wk_dims.get(1).copied().unwrap_or(wk.len() / d.max(1));
    let head_dim = kv_dim / base_cfg.n_kv_heads.max(1);
    let q_dim = base_cfg.n_heads * head_dim;
    let wq_rows = wq_dims.get(1).copied().unwrap_or(wq_raw.len() / d.max(1));
    let (wq, w_attn_gate) = if wq_rows == q_dim * 2 {
        // Interleaved [q | gate] -> split into Q and optional attn_gate rows per head.
        let mut q = vec![0.0f32; q_dim * d];
        let mut gate = vec![0.0f32; q_dim * d];
        for h in 0..base_cfg.n_heads {
            for r in 0..head_dim {
                let src_qr = h * head_dim * 2 + r;
                let src_gr = h * head_dim * 2 + head_dim + r;
                let dst_r = h * head_dim + r;
                q[dst_r * d..(dst_r + 1) * d].copy_from_slice(&wq_raw[src_qr * d..(src_qr + 1) * d]);
                gate[dst_r * d..(dst_r + 1) * d].copy_from_slice(&wq_raw[src_gr * d..(src_gr + 1) * d]);
            }
        }
        (q, Some(gate))
    } else if wq_rows == q_dim {
        let g = load_gguf_f32(&gguf, &format!("{}.attn_gate.weight", pre))
            .map(|(_, v)| v)
            .filter(|v| v.len() == q_dim * d);
        (wq_raw, g)
    } else {
        return Err(format!("unexpected {}.attn_q.weight rows={} (expected {})", pre, wq_rows, q_dim));
    };

    let q_norm = load_gguf_f32(&gguf, &format!("{}.attn_q_norm.weight", pre)).map(|(_, v)| v);
    let k_norm = load_gguf_f32(&gguf, &format!("{}.attn_k_norm.weight", pre)).map(|(_, v)| v);
    let has_explicit_ffn_norm = gguf.tensors.contains_key(&format!("{}.ffn_norm.weight", pre));
    let post_attn_norm = load_gguf_f32(&gguf, &format!("{}.attn_post_norm.weight", pre))
        .or_else(|| {
            if has_explicit_ffn_norm {
                load_gguf_f32(&gguf, &format!("{}.post_attention_norm.weight", pre))
            } else {
                None
            }
        })
        .map(|(_, v)| v);
    let ffn_norm = load_gguf_f32(&gguf, &format!("{}.ffn_norm.weight", pre))
        .or_else(|| load_gguf_f32(&gguf, &format!("{}.post_attention_norm.weight", pre)))
        .map(|(_, v)| v)
        .unwrap_or_else(|| vec![1.0f32; d]);
    let post_ffn_norm = load_gguf_f32(&gguf, &format!("{}.post_ffw_norm.weight", pre)).map(|(_, v)| v);
    let head_norm = load_gguf_f32(&gguf, "output_norm.weight")
        .map(|(_, v)| v)
        .unwrap_or_else(|| vec![1.0f32; d]);

    let (gate_dims, gate_full) = load_gguf_f32(&gguf, &format!("{}.ffn_gate.weight", pre))
        .ok_or_else(|| format!("missing {}.ffn_gate.weight", pre))?;
    let (_, up_full) = load_gguf_f32(&gguf, &format!("{}.ffn_up.weight", pre))
        .ok_or_else(|| format!("missing {}.ffn_up.weight", pre))?;
    let (_, down_full) = load_gguf_f32(&gguf, &format!("{}.ffn_down.weight", pre))
        .ok_or_else(|| format!("missing {}.ffn_down.weight", pre))?;
    let base_ff = gate_dims.get(1).copied().unwrap_or(gate_full.len() / d.max(1));
    let slim_ff = compute_slim_ffn_dim(base_ff, ffn_ratio, 64);

    // Structural neuron pruning by L2 importance product: ||gate[i]|| * ||up[i]|| * ||down[:,i]||.
    let mut scores: Vec<(usize, f32)> = (0..base_ff)
        .map(|i| {
            let gn = l2_norm(&gate_full[i * d..(i + 1) * d]);
            let un = l2_norm(&up_full[i * d..(i + 1) * d]);
            let mut dn_acc = 0.0f64;
            for r in 0..d {
                let v = down_full[r * base_ff + i] as f64;
                dn_acc += v * v;
            }
            (i, gn * un * (dn_acc.sqrt() as f32))
        })
        .collect();
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep: Vec<usize> = scores.into_iter().take(slim_ff).map(|(i, _)| i).collect();
    keep.sort_unstable();

    let mut w_gate = vec![0.0f32; slim_ff * d];
    let mut w_up = vec![0.0f32; slim_ff * d];
    let mut w_down = vec![0.0f32; d * slim_ff];
    for (ni, &oi) in keep.iter().enumerate() {
        w_gate[ni * d..(ni + 1) * d].copy_from_slice(&gate_full[oi * d..(oi + 1) * d]);
        w_up[ni * d..(ni + 1) * d].copy_from_slice(&up_full[oi * d..(oi + 1) * d]);
    }
    for r in 0..d {
        let src_row = &down_full[r * base_ff..(r + 1) * base_ff];
        let dst_row = &mut w_down[r * slim_ff..(r + 1) * slim_ff];
        for (ni, &oi) in keep.iter().enumerate() {
            dst_row[ni] = src_row[oi];
        }
    }

    // Warm-start `eh_proj` ([d, 4*d]): 0.08 tap0, 0.08 tap1, 0.55 tap2 (h_{L-1}), 0.45 enorm(emb).
    let mut eh_proj = vec![0.0f32; d * 4 * d];
    for r in 0..d {
        let row = &mut eh_proj[r * 4 * d..(r + 1) * 4 * d];
        row[r] = 0.08;
        row[d + r] = 0.08;
        row[2 * d + r] = 0.55;
        row[3 * d + r] = 0.45;
    }

    let mut cfg = AutoMtpConfig::from_base_cfg(&base_cfg, slim_ff, AUTO_MTP_DEFAULT_SWA);
    cfg.head_dim = head_dim;
    cfg.rope_dim = cfg.rope_dim.min(head_dim);
    if !cfg.arch.is_gemma4() {
        cfg.attn_scale = 1.0 / (head_dim as f32).sqrt();
    }

    let weights = AutoMtpWeights {
        tap_norms: vec![1.0f32; 3 * d],
        enorm: attn_norm.clone(),
        eh_proj,
        attn_norm,
        wq,
        w_attn_gate,
        wk,
        wv,
        wo,
        q_norm,
        k_norm,
        post_attn_norm,
        ffn_norm,
        w_gate,
        w_up,
        w_down,
        post_ffn_norm,
        head_norm,
    };
    let bytes = weights.to_gguf_bytes(&cfg, &base_cfg.arch_str, true, &[("ferrum.auto_mtp.ffn_ratio", ffn_ratio)]);
    if let Some(par) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(par);
    }
    let tmp = out_path.with_extension("gguf.tmp");
    std::fs::write(&tmp, &bytes).map_err(|e| format!("write {}: {}", tmp.display(), e))?;
    std::fs::rename(&tmp, out_path).map_err(|e| format!("rename {}: {}", out_path.display(), e))?;

    Ok(ScaffoldSummary {
        out_path: out_path.display().to_string(),
        arch: base_cfg.arch_str,
        base_layers: base_cfg.n_layers,
        tap_layers: cfg.tap_layers,
        n_embd: d,
        base_ffn_dim: base_ff,
        slim_ffn_dim: slim_ff,
        params: weights.total_params(),
        bytes_written: bytes.len() as u64,
    })
}

// ---------------------------------------------------------------------------
// Exact CPU Reference Runtime (`DenseAutoMtpCpu`)
// ---------------------------------------------------------------------------

#[allow(dead_code)]
#[inline]
fn matvec(w: &[f32], x: &[f32], out: &mut [f32], cols: usize, rows: usize) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += row[c] * x[c];
        }
        out[r] = acc;
    }
}

struct CpuSwaSlot {
    k_ring: Vec<f32>, // [win * kv_dim]
    v_ring: Vec<f32>, // [win * kv_dim]
    last_taps: [Vec<f32>; 3],
    last_h_out: Vec<f32>,
    n_past: usize,
}

impl CpuSwaSlot {
    fn new(win: usize, kv_dim: usize, d: usize) -> Self {
        Self {
            k_ring: vec![0.0f32; win * kv_dim],
            v_ring: vec![0.0f32; win * kv_dim],
            last_taps: [vec![0.0f32; d], vec![0.0f32; d], vec![0.0f32; d]],
            last_h_out: vec![0.0f32; d],
            n_past: 0,
        }
    }

    fn reset(&mut self) {
        self.k_ring.fill(0.0);
        self.v_ring.fill(0.0);
        for t in &mut self.last_taps {
            t.fill(0.0);
        }
        self.last_h_out.fill(0.0);
        self.n_past = 0;
    }
}

pub struct DenseAutoMtpCpu {
    pub cfg: AutoMtpConfig,
    #[allow(dead_code)]
    pub weights: AutoMtpWeights,
    slots: Mutex<Vec<CpuSwaSlot>>,
}

impl DenseAutoMtpCpu {
    pub fn new(cfg: AutoMtpConfig, weights: AutoMtpWeights, n_slots: usize) -> Self {
        let kv_dim = cfg.kv_dim();
        let d = cfg.n_embd;
        let win = cfg.sliding_window;
        let slots = (0..n_slots.max(1)).map(|_| CpuSwaSlot::new(win, kv_dim, d)).collect();
        Self {
            cfg,
            weights,
            slots: Mutex::new(slots),
        }
    }

    #[allow(dead_code)]
    pub fn ensure_slots(&self, n_slots: usize) {
        let mut g = self.slots.lock().unwrap();
        let kv_dim = self.cfg.kv_dim();
        let d = self.cfg.n_embd;
        let win = self.cfg.sliding_window;
        while g.len() < n_slots {
            g.push(CpuSwaSlot::new(win, kv_dim, d));
        }
        if g.len() > n_slots && n_slots > 0 {
            g.truncate(n_slots);
        }
    }

    pub fn reset_slot(&self, slot_id: usize) {
        let mut g = self.slots.lock().unwrap();
        if let Some(s) = g.get_mut(slot_id) {
            s.reset();
        }
    }

    /// Run one forward step of `blk.{L}` with 3 hidden taps + current token embedding.
    /// Returns normalized hidden vector `[d]` ready for the shared LM head.
    #[allow(dead_code)]
    pub fn forward_step(
        &self,
        slot_id: usize,
        pos: usize,
        taps: [&[f32]; 3],
        emb: &[f32],
    ) -> Vec<f32> {
        let mut g = self.slots.lock().unwrap();
        let kv_dim = self.cfg.kv_dim();
        let d = self.cfg.n_embd;
        let win = self.cfg.sliding_window;
        while g.len() <= slot_id {
            g.push(CpuSwaSlot::new(win, kv_dim, d));
        }
        let sl = &mut g[slot_id];
        sl.last_taps[0].copy_from_slice(taps[0]);
        sl.last_taps[1].copy_from_slice(taps[1]);
        sl.last_taps[2].copy_from_slice(taps[2]);
        let h_out = Self::eval_inner(&self.cfg, &self.weights, sl, pos, taps, emb);
        sl.last_h_out.copy_from_slice(&h_out);
        sl.n_past = pos + 1;
        let mut out_norm = vec![0.0f32; d];
        rms_norm(&h_out, &self.weights.head_norm, self.cfg.rms_eps, &mut out_norm);
        out_norm
    }

    #[allow(dead_code)]
    fn eval_inner(
        cfg: &AutoMtpConfig,
        w: &AutoMtpWeights,
        sl: &mut CpuSwaSlot,
        pos: usize,
        taps: [&[f32]; 3],
        emb: &[f32],
    ) -> Vec<f32> {
        let d = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ff = cfg.ffn_dim;
        let win = cfg.sliding_window;

        let mut eh_in = vec![0.0f32; 4 * d];
        for t in 0..3 {
            rms_norm(taps[t], &w.tap_norms[t * d..(t + 1) * d], cfg.rms_eps, &mut eh_in[t * d..(t + 1) * d]);
        }
        rms_norm(emb, &w.enorm, cfg.rms_eps, &mut eh_in[3 * d..4 * d]);
        let mut x = vec![0.0f32; d];
        matvec(&w.eh_proj, &eh_in, &mut x, 4 * d, d);

        let mut xn = vec![0.0f32; d];
        rms_norm(&x, &w.attn_norm, cfg.rms_eps, &mut xn);

        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        matvec(&w.wq, &xn, &mut q, d, q_dim);
        matvec(&w.wk, &xn, &mut k, d, kv_dim);
        matvec(&w.wv, &xn, &mut v, d, kv_dim);

        if let Some(ref qn) = w.q_norm {
            for h in 0..cfg.n_heads {
                let s = h * cfg.head_dim;
                let mut tmp = vec![0.0f32; cfg.head_dim];
                rms_norm(&q[s..s + cfg.head_dim], qn, cfg.rms_eps, &mut tmp);
                q[s..s + cfg.head_dim].copy_from_slice(&tmp);
            }
        }
        if let Some(ref kn) = w.k_norm {
            for h in 0..cfg.n_kv_heads {
                let s = h * cfg.head_dim;
                let mut tmp = vec![0.0f32; cfg.head_dim];
                rms_norm(&k[s..s + cfg.head_dim], kn, cfg.rms_eps, &mut tmp);
                k[s..s + cfg.head_dim].copy_from_slice(&tmp);
            }
        }
        if cfg.v_unit_norm {
            let ones = vec![1.0f32; cfg.head_dim];
            for h in 0..cfg.n_kv_heads {
                let s = h * cfg.head_dim;
                let mut tmp = vec![0.0f32; cfg.head_dim];
                rms_norm(&v[s..s + cfg.head_dim], &ones, cfg.rms_eps, &mut tmp);
                v[s..s + cfg.head_dim].copy_from_slice(&tmp);
            }
        }
        if cfg.uses_rope && cfg.rope_dim > 0 {
            for h in 0..cfg.n_heads {
                let s = h * cfg.head_dim;
                if cfg.rope_is_norm {
                    apply_rope_norm(&mut q[s..s + cfg.head_dim], cfg.head_dim, cfg.rope_dim, pos, cfg.rope_freq_base);
                } else {
                    apply_rope_neox(&mut q[s..s + cfg.head_dim], cfg.head_dim, cfg.rope_dim, pos, cfg.rope_freq_base);
                }
            }
            for h in 0..cfg.n_kv_heads {
                let s = h * cfg.head_dim;
                if cfg.rope_is_norm {
                    apply_rope_norm(&mut k[s..s + cfg.head_dim], cfg.head_dim, cfg.rope_dim, pos, cfg.rope_freq_base);
                } else {
                    apply_rope_neox(&mut k[s..s + cfg.head_dim], cfg.head_dim, cfg.rope_dim, pos, cfg.rope_freq_base);
                }
            }
        }

        let slot_r = pos % win;
        sl.k_ring[slot_r * kv_dim..(slot_r + 1) * kv_dim].copy_from_slice(&k);
        sl.v_ring[slot_r * kv_dim..(slot_r + 1) * kv_dim].copy_from_slice(&v);

        let start_p = pos.saturating_sub(win - 1);
        let len_p = pos - start_p + 1;
        let n_rep = (cfg.n_heads / cfg.n_kv_heads.max(1)).max(1);
        let mut attn_out = vec![0.0f32; q_dim];
        let mut scores = vec![0.0f32; len_p];
        for h in 0..cfg.n_heads {
            let kvh = (h / n_rep).min(cfg.n_kv_heads.saturating_sub(1));
            let qh = &q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            for (ti, p) in (start_p..=pos).enumerate() {
                let r = p % win;
                let kh = &sl.k_ring[r * kv_dim + kvh * cfg.head_dim..r * kv_dim + (kvh + 1) * cfg.head_dim];
                let mut dot = 0.0f32;
                for j in 0..cfg.head_dim {
                    dot += qh[j] * kh[j];
                }
                scores[ti] = dot * cfg.attn_scale;
            }
            softmax_inplace(&mut scores);
            let oh = &mut attn_out[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            for (ti, p) in (start_p..=pos).enumerate() {
                let wt = scores[ti];
                let r = p % win;
                let vh = &sl.v_ring[r * kv_dim + kvh * cfg.head_dim..r * kv_dim + (kvh + 1) * cfg.head_dim];
                for j in 0..cfg.head_dim {
                    oh[j] += wt * vh[j];
                }
            }
        }
        if let Some(ref wg) = w.w_attn_gate {
            let mut gate = vec![0.0f32; q_dim];
            matvec(wg, &xn, &mut gate, d, q_dim);
            for (ao, &gv) in attn_out.iter_mut().zip(gate.iter()) {
                *ao *= 1.0 / (1.0 + (-gv).exp());
            }
        }
        let mut ao_proj = vec![0.0f32; d];
        matvec(&w.wo, &attn_out, &mut ao_proj, q_dim, d);
        if let Some(ref pan) = w.post_attn_norm {
            let mut pn = vec![0.0f32; d];
            rms_norm(&ao_proj, pan, cfg.post_norm_eps, &mut pn);
            ao_proj = pn;
        }
        for i in 0..d {
            x[i] += ao_proj[i];
        }

        let mut fn_in = vec![0.0f32; d];
        rms_norm(&x, &w.ffn_norm, cfg.rms_eps, &mut fn_in);
        let mut g_out = vec![0.0f32; ff];
        let mut u_out = vec![0.0f32; ff];
        matvec(&w.w_gate, &fn_in, &mut g_out, d, ff);
        matvec(&w.w_up, &fn_in, &mut u_out, d, ff);
        for i in 0..ff {
            let a = if cfg.ffn_use_gelu { gelu(g_out[i]) } else { silu(g_out[i]) };
            g_out[i] = a * u_out[i];
        }
        let mut f_proj = vec![0.0f32; d];
        matvec(&w.w_down, &g_out, &mut f_proj, ff, d);
        if let Some(ref pfn) = w.post_ffn_norm {
            let mut pn = vec![0.0f32; d];
            rms_norm(&f_proj, pfn, cfg.post_norm_eps, &mut pn);
            f_proj = pn;
        }
        for i in 0..d {
            x[i] += f_proj[i];
        }
        x
    }

    #[allow(dead_code)]
    pub fn last_taps_and_h(&self, slot_id: usize) -> Option<([Vec<f32>; 3], Vec<f32>)> {
        let g = self.slots.lock().unwrap();
        let sl = g.get(slot_id)?;
        Some((sl.last_taps.clone(), sl.last_h_out.clone()))
    }
}

// ---------------------------------------------------------------------------
// Async CPU Cooperative Suffix-Automaton / Rolling N-Gram Drafter
// ---------------------------------------------------------------------------

const SUFFIX_MAX_HIST: usize = 32_768;
const SUFFIX_ORDERS: &[usize] = &[8, 6, 4, 3, 2];

struct SuffixSlot {
    hist: Vec<u32>,
    /// Multi-order hash -> latest index right *after* the matched n-gram in `hist`.
    index: HashMap<u64, usize>,
    staged: Option<(usize, Vec<u32>)>,
}

impl SuffixSlot {
    fn new() -> Self {
        Self {
            hist: Vec::new(),
            index: HashMap::new(),
            staged: None,
        }
    }

    fn ingest(&mut self, tokens: &[u32]) {
        if tokens.len() == self.hist.len() && self.hist == tokens {
            return;
        }
        if tokens.len() > self.hist.len() && tokens.starts_with(&self.hist) {
            let old = self.hist.len();
            self.hist.extend_from_slice(&tokens[old..]);
            if self.hist.len() > SUFFIX_MAX_HIST {
                let drop_n = self.hist.len() - SUFFIX_MAX_HIST;
                self.hist.drain(0..drop_n);
                self.rebuild();
            } else {
                for p in old..self.hist.len() {
                    self.index_pos(p);
                }
            }
        } else {
            let start = tokens.len().saturating_sub(SUFFIX_MAX_HIST);
            self.hist.clear();
            self.hist.extend_from_slice(&tokens[start..]);
            self.rebuild();
        }
    }

    fn rebuild(&mut self) {
        self.index.clear();
        for p in 2..self.hist.len() {
            self.index_pos(p);
        }
    }

    fn index_pos(&mut self, pos: usize) {
        if pos == 0 || pos >= self.hist.len() {
            return;
        }
        for &ord in SUFFIX_ORDERS {
            if pos >= ord {
                let key = hash_ngram(&self.hist[pos - ord..pos], ord);
                self.index.insert(key, pos);
            }
        }
    }

    fn lookup(&self, tail: &[u32], max_len: usize) -> Option<(usize, Vec<u32>)> {
        if max_len == 0 || self.hist.len() < 3 {
            return None;
        }
        for &ord in SUFFIX_ORDERS {
            if tail.len() < ord {
                continue;
            }
            let pat = &tail[tail.len() - ord..];
            let key = hash_ngram(pat, ord);
            if let Some(&pos) = self.index.get(&key) {
                if pos >= ord && pos < self.hist.len() && &self.hist[pos - ord..pos] == pat {
                    let end = (pos + max_len).min(self.hist.len());
                    if end > pos {
                        return Some((ord, self.hist[pos..end].to_vec()));
                    }
                }
            }
        }
        None
    }
}

#[inline]
fn hash_ngram(toks: &[u32], ord: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ (ord as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    for &t in toks {
        h ^= t as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

pub struct SuffixCoopDrafter {
    slots: Arc<Mutex<BTreeMap<usize, SuffixSlot>>>,
    epochs: Arc<Mutex<BTreeMap<usize, u64>>>,
    tx: Mutex<Option<mpsc::Sender<(usize, u64, Vec<u32>)>>>,
}

impl Default for SuffixCoopDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixCoopDrafter {
    pub fn new() -> Self {
        let slots: Arc<Mutex<BTreeMap<usize, SuffixSlot>>> = Arc::new(Mutex::new(BTreeMap::new()));
        let epochs: Arc<Mutex<BTreeMap<usize, u64>>> = Arc::new(Mutex::new(BTreeMap::new()));
        let (tx, rx) = mpsc::channel::<(usize, u64, Vec<u32>)>();
        let slots_bg = Arc::clone(&slots);
        let epochs_bg = Arc::clone(&epochs);
        let _ = thread::Builder::new()
            .name("ferrum-suffix-coop".to_string())
            .spawn(move || {
                while let Ok((sid, ep, toks)) = rx.recv() {
                    let cur_ep = epochs_bg
                        .lock()
                        .ok()
                        .and_then(|m| m.get(&sid).copied())
                        .unwrap_or(0);
                    if cur_ep != ep {
                        continue;
                    }
                    if let Ok(mut map) = slots_bg.lock() {
                        let cur_ep2 = epochs_bg
                            .lock()
                            .ok()
                            .and_then(|m| m.get(&sid).copied())
                            .unwrap_or(0);
                        if cur_ep2 != ep {
                            continue;
                        }
                        let st = map.entry(sid).or_insert_with(SuffixSlot::new);
                        st.ingest(&toks);
                        let tail_start = toks.len().saturating_sub(16);
                        st.staged = st.lookup(&toks[tail_start..], 6);
                    }
                }
            });
        Self {
            slots,
            epochs,
            tx: Mutex::new(Some(tx)),
        }
    }

    pub fn propose_branch(&self, slot_id: usize, tail: &[u32], max_len: usize) -> Option<(usize, Vec<u32>)> {
        let map = self.slots.lock().ok()?;
        let st = map.get(&slot_id)?;
        st.lookup(tail, max_len).or_else(|| {
            if tail.len() >= 2 && st.hist.ends_with(tail) {
                st.staged
                    .as_ref()
                    .map(|(ord, toks)| (*ord, toks.iter().take(max_len).copied().collect()))
            } else {
                None
            }
        })
    }

    pub fn ingest_sync(&self, slot_id: usize, tokens: &[u32]) {
        if let Ok(mut map) = self.slots.lock() {
            let st = map.entry(slot_id).or_insert_with(SuffixSlot::new);
            st.ingest(tokens);
            let tail_start = tokens.len().saturating_sub(16);
            st.staged = st.lookup(&tokens[tail_start..], 6);
        }
    }

    pub fn schedule_async_prefetch(&self, slot_id: usize, context_tokens: Vec<u32>) {
        let ep = self
            .epochs
            .lock()
            .ok()
            .and_then(|m| m.get(&slot_id).copied())
            .unwrap_or(0);
        if let Ok(g) = self.tx.lock() {
            if let Some(ref tx) = *g {
                let _ = tx.send((slot_id, ep, context_tokens));
            }
        }
    }

    #[allow(dead_code)]
    pub fn clear_slot(&self, slot_id: usize) {
        if let Ok(mut em) = self.epochs.lock() {
            let e = em.entry(slot_id).or_insert(0);
            *e = e.wrapping_add(1);
        }
        if let Ok(mut map) = self.slots.lock() {
            map.remove(&slot_id);
        }
    }
}

impl Drop for SuffixCoopDrafter {
    fn drop(&mut self) {
        if let Ok(mut g) = self.tx.lock() {
            g.take();
        }
    }
}
