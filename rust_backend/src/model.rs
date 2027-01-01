//! Unified GGUF model loader & inference engine for:
//! - `llama` / `mistral`
//! - `qwen2` / `qwen2moe`
//! - `qwen3` / `qwen3moe`
//! - `qwen4exp` (4-stream Hyper-Connections, Engram PLE, Gated DeltaNet,
//!   QSA k-pool lightning indexer + IMRoPE + sigmoid-gated GQA, 256-expert top-8 MoE, MTP)
//!
//! Supports `-ngl N`, `--n-cpu-moe N`, `-ot PATTERN=CPU|GPU`, VRAM-budgeted slab upload,
//! simultaneous GPU+CPU row-split & MoE expert-split, and lossless N-gram/MTP drafting.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use crate::backend_cpu::{apply_rope_neox, apply_rope_neox_freqs, apply_rope_norm_freqs, gated_delta_net_step, gelu, grouped_rms_norm, rms_norm, rms_norm_unit, sigmoid, silu, softmax_inplace, softplus};
use crate::gguf::{GgufModelFile, TensorInfo};
use crate::hybrid::{GpuTensorBuf, HybridEngine, MultiGpuMode};
use crate::kv_cache::{KvPool, KvQuant, Slot};
use crate::quant::{dequantize_row, f16_to_f32, f32_to_f16};
use crate::gpu_stream::{DFlash2Engine, DualStreamPlan, PpNStreamPlan, LogitMode, GpuStreamPlan, StreamGpuDevice, MAX_BATCH, MAX_GPU_TOPK, MAX_LOGIT_B};
use crate::tokenizer::Tokenizer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelArch {
    Llama,
    Qwen2,
    Qwen2Moe,
    Qwen3,
    Qwen3Moe,
    Qwen4Exp,
    MuseGlimmer,
    Gemma4,
    Glm4,
    Glm4Moe,
}

impl ModelArch {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "muse-glimmer" | "muse_glimmer" | "museglimmer" | "glimmer" => Self::MuseGlimmer,
            "gemma4" | "gemma-4" | "gemma_4" | "gemma4-assistant" => Self::Gemma4,
            "glm4moe" | "glm4_moe" | "glm-4-moe" => Self::Glm4Moe,
            "glm4" | "chatglm4" => Self::Glm4,
            "qwen4exp" | "qwen4" => Self::Qwen4Exp,
            "qwen3moe" => Self::Qwen3Moe,
            "qwen3" => Self::Qwen3,
            "qwen2moe" => Self::Qwen2Moe,
            "qwen2" => Self::Qwen2,
            _ => Self::Llama,
        }
    }

    pub fn is_qwen4(self) -> bool {
        self == Self::Qwen4Exp
    }

    pub fn is_muse_glimmer(self) -> bool {
        self == Self::MuseGlimmer
    }

    pub fn is_gemma4(self) -> bool {
        self == Self::Gemma4
    }

    pub fn is_glm4(self) -> bool {
        matches!(self, Self::Glm4 | Self::Glm4Moe)
    }

    pub fn is_glm4_moe(self) -> bool {
        self == Self::Glm4Moe
    }

    pub fn supports_gpu_stream(self) -> bool {
        matches!(self, Self::Qwen4Exp | Self::MuseGlimmer | Self::Gemma4 | Self::Glm4 | Self::Glm4Moe)
    }

    pub fn has_recurrent(self) -> bool {
        self == Self::Qwen4Exp
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecType {
    None,
    Ngram,
    DraftMtp,
    DraftDFlash,
}

impl SpecType {
    pub fn parse(s: &str) -> Self {
        let lower = s.trim().to_ascii_lowercase();
        let mut best = Self::None;
        for part in lower.split(',') {
            match part.trim() {
                "draft-dflash" | "draft-dflash2" | "dflash" | "dflash2" => {
                    return Self::DraftDFlash;
                }
                "draft-mtp" | "mtp" => {
                    best = Self::DraftMtp;
                }
                "ngram" | "ngram-mod" | "ngram-simple" | "prompt-lookup" => {
                    if best == Self::None {
                        best = Self::Ngram;
                    }
                }
                _ => {}
            }
        }
        best
    }
}

#[derive(Clone, Debug)]
pub struct PlacementRule {
    pub pattern: String,
    pub on_gpu: bool,
}

impl PlacementRule {
    pub fn parse(spec: &str) -> Option<Self> {
        let (pat, dev) = spec.split_once('=')?;
        let d = dev.trim().to_ascii_uppercase();
        let on_gpu = matches!(d.as_str(), "GPU" | "CUDA" | "ROCM" | "VULKAN" | "GPU0");
        Some(Self { pattern: pat.trim().to_string(), on_gpu })
    }

    pub fn matches(&self, tensor_name: &str) -> bool {
        // Supports substring, simple `.*` wildcard, and `\.` escaped dots (covers llama.cpp `-ot` syntax).
        let norm_pat = self.pattern.replace("\\.", ".");
        if !norm_pat.contains(".*") && !norm_pat.contains('*') {
            return tensor_name.contains(&norm_pat);
        }
        let parts: Vec<&str> = norm_pat.split(".*").flat_map(|s| s.split('*')).collect();
        let mut rest = tensor_name;
        for (i, part) in parts.iter().enumerate() {
            if part.is_empty() {
                continue;
            }
            if i == 0 && norm_pat.starts_with('^') {
                let p = part.trim_start_matches('^');
                if let Some(after) = rest.strip_prefix(p) {
                    rest = after;
                } else {
                    return false;
                }
            } else if let Some(pos) = rest.find(part) {
                rest = &rest[pos + part.len()..];
            } else {
                return false;
            }
        }
        true
    }
}

#[derive(Clone, Debug)]
pub struct LoadOptions {
    pub n_gpu_layers: usize,
    pub n_cpu_moe: usize,
    pub tensor_overrides: Vec<PlacementRule>,
    pub n_ctx: usize,
    pub n_slots: usize,
    pub unified_kv: bool,
    pub ctk: KvQuant,
    pub ctv: KvQuant,
    pub kv_ram_cache_mb: usize,
    pub kv_ssd_cache_mb: Option<usize>,
    pub auto_mtp: bool,
    pub auto_mtp_dir: Option<std::path::PathBuf>,
    pub auto_mtp_ring_mb: Option<usize>,
    pub spec_type: SpecType,
    pub spec_type_explicit: bool,
    pub spec_draft_n_max: usize,
    pub spec_n_max_explicit: bool,
    pub spec_draft_p_min: f32,
    pub spec_p_min_explicit: bool,
    pub spec_draft_top_k: Option<usize>,
    pub spec_ngram_fallback: bool,
    pub auto_discover_dflash: bool,
    pub draft_model_path: Option<std::path::PathBuf>,
    pub mtp_patch_path: Option<std::path::PathBuf>,
    pub lora_adapters: Vec<crate::lora::LoraSpec>,
    pub output_lang: String,
    pub output_lang_strict: bool,
    pub vram_reserve_mb: u64,
    pub preserve_thinking: bool,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            n_gpu_layers: 999,
            n_cpu_moe: 0,
            tensor_overrides: Vec::new(),
            n_ctx: 4096,
            n_slots: 1,
            unified_kv: true,
            ctk: KvQuant::F16,
            ctv: KvQuant::F16,
            kv_ram_cache_mb: 0,
            kv_ssd_cache_mb: None,
            auto_mtp: false,
            auto_mtp_dir: None,
            auto_mtp_ring_mb: None,
            spec_type: SpecType::None,
            spec_type_explicit: false,
            spec_draft_n_max: 0,
            spec_n_max_explicit: false,
            spec_draft_p_min: 0.5,
            spec_p_min_explicit: false,
            spec_draft_top_k: None,
            spec_ngram_fallback: false,
            auto_discover_dflash: false,
            draft_model_path: None,
            mtp_patch_path: None,
            lora_adapters: Vec::new(),
            output_lang: "off".to_string(),
            output_lang_strict: false,
            vram_reserve_mb: 512,
            preserve_thinking: true,
        }
    }
}

pub(crate) struct DFlashTapSuspendGuard<'a> {
    model: &'a Model,
    single: Option<crate::gpu_stream::DFlashTapBuf>,
    dual: Option<[Option<crate::gpu_stream::DFlashTapBuf>; 2]>,
}

impl<'a> Drop for DFlashTapSuspendGuard<'a> {
    fn drop(&mut self) {
        if let (Some(plan), Some(saved)) = (self.model.gpu_stream.as_ref(), self.single.take()) {
            plan.restore_dflash_taps(Some(saved));
        }
        if let (Some(dual), Some(saved)) = (self.model.dual_stream.as_ref(), self.dual.take()) {
            dual.restore_dflash_taps(saved);
        }
    }
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct ModelConfig {
    pub arch_str: String,
    pub arch: ModelArch,
    pub vocab_size: usize,
    pub n_embd: usize,
    pub n_layers: usize,       // trunk layers
    pub n_nextn_layers: usize, // MTP nextn layers (e.g. 1 on qwen4exp)
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub head_dim_swa: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rope_freq_base_swa: f32,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub embd_norm: bool,
    pub embd_scale: f32,
    pub attn_scale: f32,
    pub v_unit_norm: bool,
    pub ffn_use_gelu: bool,
    pub logit_scale: f32,
    pub final_logit_softcap: f32,
    pub n_ff: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_shexp: usize,
    pub n_expert_shared: usize,
    pub leading_dense_layers: usize,
    pub expert_gating_sigmoid: bool,
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
    pub shared_kv_layers: usize,
    pub kv_source_layer: Vec<usize>,
    // Qwen4 specific
    pub full_attn_interval: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    pub idx_head_count: usize,
    pub idx_key_length: usize,
    pub idx_top_k: usize,
    pub ple_ngram_size: usize,
    pub ple_n_heads: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos_token: u32,
    pub ple_layers: Vec<usize>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub ple_layer_multipliers: Vec<u64>,
    pub recurrent_layers: Vec<bool>,
    pub sliding_window: usize,
    pub sliding_window_layers: Vec<bool>,
    pub no_rope_layers: Vec<bool>,
    pub rope_is_norm: bool,
    pub compress_ratios: Vec<i32>,
    pub context_length: usize,
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufModelFile, vocab_size: usize) -> Self {
        let arch_str = gguf.arch();
        let arch = ModelArch::from_str(&arch_str);
        let p = &arch_str;
        let get_u = |suffix: &str| gguf.get_u32(&format!("{}.{}", p, suffix)).map(|x| x as usize);
        let get_f = |suffix: &str| gguf.get_f32(&format!("{}.{}", p, suffix));

        let get_u_or_arr_max = |suffix: &str| -> Option<usize> {
            let key = format!("{}.{}", p, suffix);
            gguf.get_u32(&key).map(|x| x as usize).or_else(|| {
                gguf.metadata
                    .get(&key)
                    .and_then(|v| v.as_u32_array())
                    .and_then(|a| a.into_iter().max())
                    .map(|x| x as usize)
            })
        };

        let n_embd = get_u("embedding_length").unwrap_or(2048);
        let block_count = get_u("block_count").unwrap_or(1);
        let n_nextn_layers = get_u("nextn_predict_layers")
            .unwrap_or(if (arch.is_qwen4() || arch.is_glm4_moe()) && block_count > 1 {
                if gguf.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", block_count - 1)) { 1 } else { 0 }
            } else {
                0
            });
        let n_layers = block_count.saturating_sub(n_nextn_layers).max(1);
        let n_heads = get_u("attention.head_count").unwrap_or(8).max(1);
        let n_kv_heads = get_u("attention.head_count_kv").unwrap_or(n_heads).max(1);
        let head_dim = get_u("attention.key_length").unwrap_or(n_embd / n_heads).max(1);
        let head_dim_swa = get_u("attention.key_length_swa").unwrap_or(head_dim).max(1);
        let rope_dim = get_u("rope.dimension_count").unwrap_or(head_dim).min(head_dim);
        let rope_freq_base = get_f("rope.freq_base").unwrap_or(if arch.is_qwen4() {
            10_000_000.0
        } else if arch.is_muse_glimmer() {
            500_000.0
        } else if arch.is_gemma4() {
            1_000_000.0
        } else {
            10_000.0
        });
        let rope_freq_base_swa = get_f("rope.freq_base_swa").unwrap_or(rope_freq_base);
        let rms_eps = get_f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let post_norm_eps = if arch.is_muse_glimmer() { 1e-8 } else { rms_eps };
        let embd_norm = arch.is_muse_glimmer();
        let embd_scale = if arch.is_gemma4() {
            (n_embd as f32).sqrt()
        } else {
            get_f("embedding_scale").unwrap_or(1.0)
        };
        let attn_scale = if arch.is_gemma4() {
            1.0
        } else {
            1.0 / (head_dim as f32).sqrt()
        };
        let v_unit_norm = arch.is_gemma4();
        let ffn_use_gelu = arch.is_gemma4();
        let logit_scale = get_f("logit_scale").unwrap_or(1.0);
        let final_logit_softcap = get_f("final_logit_softcapping").unwrap_or(0.0);
        let n_ff = get_u_or_arr_max("feed_forward_length").unwrap_or(n_embd * 4);
        let n_experts = get_u("expert_count").unwrap_or(0);
        let n_experts_used = get_u("expert_used_count").unwrap_or(if n_experts > 0 { 2.min(n_experts) } else { 0 });
        let n_ff_exp = get_u_or_arr_max("expert_feed_forward_length").unwrap_or(n_ff);
        let n_expert_shared = get_u("expert_shared_count").unwrap_or(0);
        let leading_dense_layers = get_u("leading_dense_block_count").unwrap_or(0);
        let n_ff_shexp = get_u_or_arr_max("expert_shared_feed_forward_length")
            .unwrap_or_else(|| if n_expert_shared > 0 { n_ff_exp * n_expert_shared } else { n_ff_exp });
        let expert_gating_sigmoid = match gguf.get_u32(&format!("{}.expert_gating_func", p)) {
            Some(2) => true,
            Some(1) => false,
            _ => match gguf.get_str(&format!("{}.expert_gating_func", p)) {
                Some(s) if s.eq_ignore_ascii_case("sigmoid") => true,
                Some(s) if s.eq_ignore_ascii_case("softmax") => false,
                _ => arch.is_glm4_moe(),
            },
        };
        let expert_weights_norm = gguf
            .metadata
            .get(&format!("{}.expert_weights_norm", p))
            .and_then(|v| v.as_bool().or_else(|| v.as_u32().map(|u| u != 0)))
            .unwrap_or(true);
        let expert_weights_scale = get_f("expert_weights_scale").unwrap_or(1.0);
        let shared_kv_layers = get_u("attention.shared_kv_layers").unwrap_or(0);
        let full_attn_interval = get_u("full_attention_interval").unwrap_or(4).max(1);
        let hc_count = get_u("hyper_connection.count")
            .or_else(|| get_u("hc_count"))
            .unwrap_or(if arch.is_qwen4() { 4 } else { 1 })
            .max(1);
        let hc_low_rank = get_u("hyper_connection.low_rank")
            .or_else(|| get_u("hc_low_rank"))
            .unwrap_or(n_embd / 8)
            .max(1);
        let ssm_conv_kernel = get_u("ssm.conv_kernel").unwrap_or(4).max(1);
        let ssm_state_size = get_u("ssm.state_size").unwrap_or(128).max(1);
        let ssm_group_count = get_u("ssm.group_count").unwrap_or(16).max(1);
        let ssm_time_step_rank = get_u("ssm.time_step_rank").unwrap_or(32).max(1);
        let ssm_inner_size = get_u("ssm.inner_size").unwrap_or(ssm_time_step_rank * ssm_state_size);
        let idx_head_count = get_u("attention.indexer.head_count").unwrap_or(4);
        let idx_key_length = get_u("attention.indexer.key_length").unwrap_or(128);
        let idx_top_k = get_u("attention.indexer.top_k").unwrap_or(2048);
        let ple_ngram_size = get_u("ple.ngram_size").unwrap_or(3);
        let ple_heads_per_ngram = get_u("ple.heads_per_ngram").unwrap_or(8);
        let ple_head_offsets = gguf
            .metadata
            .get(&format!("{}.ple.head_offsets", p))
            .and_then(|v| v.as_u64_array())
            .unwrap_or_default();
        let ple_head_vocab_sizes = gguf
            .metadata
            .get(&format!("{}.ple.head_vocab_sizes", p))
            .and_then(|v| v.as_u64_array())
            .unwrap_or_default();
        let ple_layer_multipliers = gguf
            .metadata
            .get(&format!("{}.ple.layer_multipliers", p))
            .and_then(|v| v.as_u64_array())
            .unwrap_or_else(|| vec![23703573157769, 20109073645365, 8052911324071]);
        let ple_n_heads = get_u("ple.head_count")
            .unwrap_or(if !ple_head_vocab_sizes.is_empty() {
                ple_head_vocab_sizes.len()
            } else {
                ple_heads_per_ngram * (ple_ngram_size.saturating_sub(1)).max(1)
            });
        let ple_head_dim = get_u("embedding_length_per_layer_input").unwrap_or(128);
        let ple_conv_kernel = get_u("ple.conv_kernel").unwrap_or(4);
        let ple_eos_token = gguf.get_u32(&format!("{}.ple.eos_token_id", p))
            .or_else(|| gguf.get_u32("tokenizer.ggml.eos_token_id"))
            .unwrap_or(0);
        let ple_layers = gguf
            .metadata
            .get(&format!("{}.ple.layers", p))
            .and_then(|v| v.as_u32_array())
            .map(|a| a.into_iter().map(|x| x as usize).collect())
            .unwrap_or_default();
        let recurrent_layers = gguf
            .metadata
            .get(&format!("{}.attention.recurrent_layers", p))
            .and_then(|v| v.as_bool_array())
            .unwrap_or_else(|| {
                (0..(n_layers + n_nextn_layers))
                    .map(|l| arch.is_qwen4() && l < n_layers && ((l + 1) % full_attn_interval) != 0)
                    .collect()
            });
        let sliding_window = get_u("attention.sliding_window")
            .or_else(|| get_u("sliding_window"))
            .or_else(|| get_u("attention.sliding_window_size"))
            .unwrap_or(if arch.is_muse_glimmer() { 2048 } else { 0 });
        let sliding_window_layers = gguf
            .metadata
            .get(&format!("{}.attention.sliding_window_layers", p))
            .or_else(|| gguf.metadata.get(&format!("{}.attention.sliding_window_pattern", p)))
            .and_then(|v| v.as_bool_array())
            .or_else(|| {
                gguf.metadata
                    .get(&format!("{}.attention.layer_types", p))
                    .or_else(|| gguf.metadata.get(&format!("{}.layer_types", p)))
                    .and_then(|v| v.as_str_array())
                    .map(|arr| {
                        arr.into_iter()
                            .map(|s| s.to_ascii_lowercase().contains("sliding"))
                            .collect()
                    })
            })
            .unwrap_or_else(|| {
                (0..(n_layers + n_nextn_layers))
                    .map(|l| {
                        sliding_window > 0
                            && (if arch.is_muse_glimmer() {
                                l < n_layers && ((l + 1) % full_attn_interval) != 0
                            } else {
                                false
                            })
                    })
                    .collect()
            });
        let no_rope_layers = gguf
            .metadata
            .get(&format!("{}.attention.no_rope_layers", p))
            .or_else(|| gguf.metadata.get(&format!("{}.rope.no_rope_layers", p)))
            .and_then(|v| v.as_bool_array())
            .unwrap_or_else(|| {
                // Meta Muse Glimmer uses selective RoPE on SWA layers and NoPE on global layers by default.
                (0..(n_layers + n_nextn_layers))
                    .map(|l| {
                        arch.is_muse_glimmer()
                            && sliding_window > 0
                            && !sliding_window_layers.get(l).copied().unwrap_or(false)
                    })
                    .collect()
            });
        let rope_is_norm = if arch == ModelArch::Glm4 {
            true
        } else if arch.is_glm4_moe() || arch.is_gemma4() {
            false
        } else {
            gguf.get_u32(&format!("{}.rope.scaling.original_context_length", p))
                .map(|_| arch.is_muse_glimmer())
                .unwrap_or(arch.is_muse_glimmer())
        };
        let n_kv_own = n_layers.saturating_sub(shared_kv_layers);
        let kv_source_layer: Vec<usize> = (0..(n_layers + n_nextn_layers))
            .map(|l| {
                if shared_kv_layers > 0 && l >= n_kv_own && l < n_layers && n_kv_own >= 1 {
                    let is_swa = sliding_window > 0 && sliding_window_layers.get(l).copied().unwrap_or(false);
                    (0..n_kv_own)
                        .rev()
                        .find(|&cand| {
                            let cand_swa = sliding_window > 0 && sliding_window_layers.get(cand).copied().unwrap_or(false);
                            cand_swa == is_swa
                        })
                        .unwrap_or_else(|| n_kv_own.saturating_sub(if is_swa { 2 } else { 1 }))
                } else {
                    l
                }
            })
            .collect();
        let compress_ratios = gguf
            .metadata
            .get(&format!("{}.attention.compress_ratios", p))
            .and_then(|v| v.as_i32_array())
            .unwrap_or_default();
        let context_length = get_u("context_length").unwrap_or(if arch.is_muse_glimmer() { 1_048_576 } else { 4096 });

        Self {
            arch_str,
            arch,
            vocab_size,
            n_embd,
            n_layers,
            n_nextn_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            head_dim_swa,
            rope_dim,
            rope_freq_base,
            rope_freq_base_swa,
            rms_eps,
            post_norm_eps,
            embd_norm,
            embd_scale,
            attn_scale,
            v_unit_norm,
            ffn_use_gelu,
            logit_scale,
            final_logit_softcap,
            n_ff,
            n_experts,
            n_experts_used,
            n_ff_exp,
            n_ff_shexp,
            n_expert_shared,
            leading_dense_layers,
            expert_gating_sigmoid,
            expert_weights_norm,
            expert_weights_scale,
            shared_kv_layers,
            kv_source_layer,
            full_attn_interval,
            hc_count,
            hc_low_rank,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
            idx_head_count,
            idx_key_length,
            idx_top_k,
            ple_ngram_size,
            ple_n_heads,
            ple_heads_per_ngram,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token,
            ple_layers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            ple_layer_multipliers,
            recurrent_layers,
            sliding_window,
            sliding_window_layers,
            no_rope_layers,
            rope_is_norm,
            compress_ratios,
            context_length,
        }
    }

    pub fn max_head_dim(&self) -> usize {
        self.head_dim.max(self.head_dim_swa)
    }

    pub fn layer_head_dim(&self, l: usize) -> usize {
        if self.layer_sliding_window(l) > 0 {
            self.head_dim_swa
        } else {
            self.head_dim
        }
    }

    pub fn layer_rope_dim(&self, l: usize) -> usize {
        if self.arch.is_gemma4() {
            self.layer_head_dim(l)
        } else {
            self.rope_dim.min(self.layer_head_dim(l))
        }
    }

    pub fn layer_attn_scale(&self, l: usize) -> f32 {
        if self.arch.is_gemma4() {
            1.0
        } else {
            1.0 / (self.layer_head_dim(l) as f32).sqrt()
        }
    }

    pub fn layer_kv_dim(&self, l: usize) -> usize {
        self.n_kv_heads * self.layer_head_dim(l)
    }

    pub fn layer_has_own_kv(&self, l: usize) -> bool {
        self.kv_source_layer.get(l).copied().unwrap_or(l) == l
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.max_head_dim()
    }

    pub fn ssm_state_len(&self) -> usize {
        if self.arch.is_qwen4() {
            self.ssm_time_step_rank * self.ssm_state_size * self.ssm_state_size
        } else {
            0
        }
    }

    pub fn conv_state_len(&self) -> usize {
        if self.arch.is_qwen4() {
            let conv_dim = self.ssm_group_count * self.ssm_state_size * 2 + self.ssm_inner_size;
            conv_dim * self.ssm_conv_kernel.saturating_sub(1)
        } else {
            0
        }
    }

    pub fn ple_conv_len(&self) -> usize {
        if self.arch.is_qwen4() {
            let hc_dim = self.n_embd * self.hc_count;
            let hist_len = self.ple_conv_kernel.saturating_sub(1) * self.ple_ngram_size.max(1);
            hc_dim * hist_len
        } else {
            0
        }
    }

    pub fn is_recurrent_layer(&self, l: usize) -> bool {
        if !self.arch.is_qwen4() {
            return false;
        }
        self.recurrent_layers
            .get(l)
            .copied()
            .unwrap_or(l < self.n_layers && ((l + 1) % self.full_attn_interval) != 0)
    }

    pub fn is_ple_layer(&self, l: usize) -> bool {
        self.ple_layers.contains(&l)
    }

    pub fn layer_sliding_window(&self, l: usize) -> usize {
        if self.sliding_window > 0 && self.sliding_window_layers.get(l).copied().unwrap_or(false) {
            self.sliding_window
        } else {
            0
        }
    }

    pub fn layer_uses_rope(&self, l: usize) -> bool {
        !self.no_rope_layers.get(l).copied().unwrap_or(false)
    }

    pub fn layer_rope_freq_base(&self, l: usize) -> f32 {
        if self.layer_sliding_window(l) > 0 {
            self.rope_freq_base_swa
        } else {
            self.rope_freq_base
        }
    }

    pub fn layer_qsa_kpool(&self, l: usize) -> usize {
        let r = self.compress_ratios.get(l).copied().unwrap_or(0);
        if r > 1 && self.idx_top_k > 0 && self.idx_key_length > 0 && self.idx_head_count > 0 {
            r as usize
        } else {
            0
        }
    }
}

const PLE_CACHE_SHARDS: usize = 64;
const PLE_CACHE_WAYS: usize = 4;

struct PleCacheShard {
    tags: Vec<u32>,
    ages: Vec<u16>,
    data: Vec<f32>,
    clock: u16,
}

/// 64-shard 4-way set-associative hot row cache for dequantized Engram PLE embeddings.
/// Keeps hot N-gram rows in compact non-mmap heap RAM (default `<= 24 MiB`) to avoid
/// random 5+ GiB mmap hard page-faults on every target + MTP draft token.
struct PleRowCache {
    h_dim: usize,
    sets_per_shard: usize,
    shards: Vec<std::sync::Mutex<PleCacheShard>>,
}

impl PleRowCache {
    fn new(h_dim: usize, cap_bytes: usize) -> Option<Self> {
        if h_dim == 0 || cap_bytes == 0 {
            return None;
        }
        let entry_bytes = h_dim.saturating_mul(4).saturating_add(8);
        let denom = PLE_CACHE_SHARDS
            .saturating_mul(PLE_CACHE_WAYS)
            .saturating_mul(entry_bytes);
        let sets_per_shard = cap_bytes / denom.max(1);
        if sets_per_shard == 0 {
            return None;
        }
        let slots = sets_per_shard.saturating_mul(PLE_CACHE_WAYS);
        let mut shards = Vec::with_capacity(PLE_CACHE_SHARDS);
        for _ in 0..PLE_CACHE_SHARDS {
            shards.push(std::sync::Mutex::new(PleCacheShard {
                tags: vec![u32::MAX; slots],
                ages: vec![0u16; slots],
                data: vec![0.0f32; slots.saturating_mul(h_dim)],
                clock: 0,
            }));
        }
        Some(Self {
            h_dim,
            sets_per_shard,
            shards,
        })
    }

    #[inline]
    fn locate(&self, row_idx: u32) -> (usize, usize) {
        let k = row_idx as u64;
        let shard_idx = (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize;
        let set_idx = (k.wrapping_mul(0xBF58_476D_1CE4_E5B9) as usize) % self.sets_per_shard;
        (shard_idx, set_idx * PLE_CACHE_WAYS)
    }

    fn get_into(&self, row_idx: u32, dst: &mut [f32]) -> bool {
        if row_idx == u32::MAX || dst.len() < self.h_dim {
            return false;
        }
        let (si, base) = self.locate(row_idx);
        let Ok(mut shard) = self.shards[si].lock() else {
            return false;
        };
        for w in 0..PLE_CACHE_WAYS {
            let slot = base + w;
            if shard.tags[slot] == row_idx {
                shard.clock = shard.clock.wrapping_add(1);
                shard.ages[slot] = shard.clock;
                let off = slot * self.h_dim;
                dst[..self.h_dim].copy_from_slice(&shard.data[off..off + self.h_dim]);
                return true;
            }
        }
        false
    }

    fn put(&self, row_idx: u32, src: &[f32]) {
        if row_idx == u32::MAX || src.len() < self.h_dim {
            return;
        }
        let (si, base) = self.locate(row_idx);
        let Ok(mut shard) = self.shards[si].lock() else {
            return;
        };
        let mut victim = base;
        let mut found_empty = false;
        let mut max_age = 0u16;
        let now = shard.clock.wrapping_add(1);
        shard.clock = now;
        for w in 0..PLE_CACHE_WAYS {
            let slot = base + w;
            if shard.tags[slot] == row_idx {
                victim = slot;
                found_empty = true;
                break;
            }
            if shard.tags[slot] == u32::MAX {
                victim = slot;
                found_empty = true;
                break;
            }
            let age = now.wrapping_sub(shard.ages[slot]);
            if w == 0 || age > max_age {
                max_age = age;
                victim = slot;
            }
        }
        let _ = found_empty;
        shard.tags[victim] = row_idx;
        shard.ages[victim] = now;
        let off = victim * self.h_dim;
        shard.data[off..off + self.h_dim].copy_from_slice(&src[..self.h_dim]);
    }
}

pub fn compute_effective_vram_reserve_bytes_for_os(
    total_vram: u64,
    requested_reserve_mb: u64,
    ext_wddm_bytes: u64,
    exact_override: bool,
    is_windows: bool,
) -> u64 {
    let req = requested_reserve_mb.saturating_mul(1024 * 1024);
    if exact_override || !is_windows || total_vram < 8 * 1024 * 1024 * 1024 {
        return req;
    }
    let wddm_floor_mb: u64 = if total_vram >= 12 * 1024 * 1024 * 1024 {
        1792
    } else {
        1024
    };
    let dynamic_need = ext_wddm_bytes.saturating_add(768 * 1024 * 1024);
    req.max(wddm_floor_mb * 1024 * 1024).max(dynamic_need)
}

pub fn compute_effective_vram_reserve_bytes(
    total_vram: u64,
    requested_reserve_mb: u64,
    ext_wddm_bytes: u64,
    exact_override: bool,
) -> u64 {
    compute_effective_vram_reserve_bytes_for_os(
        total_vram,
        requested_reserve_mb,
        ext_wddm_bytes,
        exact_override,
        cfg!(windows),
    )
}

const SUFFIX_CACHE_SLOTS: usize = 2048;

/// Lock-free 2,048-entry cross-turn trigram -> 2-token continuation cache for speculative drafting.
/// Enables immediate 2-token drafts on cold code/JSON/tool-call prompts with zero heap locks.
struct SuffixDraftCache {
    keys: Box<[std::sync::atomic::AtomicU64]>,
    vals: Box<[std::sync::atomic::AtomicU64]>,
}

impl SuffixDraftCache {
    fn new() -> Self {
        let mut keys = Vec::with_capacity(SUFFIX_CACHE_SLOTS);
        let mut vals = Vec::with_capacity(SUFFIX_CACHE_SLOTS);
        for _ in 0..SUFFIX_CACHE_SLOTS {
            keys.push(std::sync::atomic::AtomicU64::new(0));
            vals.push(std::sync::atomic::AtomicU64::new(0));
        }
        Self {
            keys: keys.into_boxed_slice(),
            vals: vals.into_boxed_slice(),
        }
    }

    #[inline]
    fn pack_key(t0: u32, t1: u32, t2: u32) -> (usize, u64) {
        let key = ((t0 as u64) & 0x1F_FFFF)
            | (((t1 as u64) & 0x1F_FFFF) << 21)
            | (((t2 as u64) & 0x1F_FFFF) << 42)
            | (1u64 << 63);
        let slot = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize & (SUFFIX_CACHE_SLOTS - 1);
        (slot, key)
    }

    fn record_tokens(&self, toks: &[u32]) {
        if toks.len() < 4 {
            return;
        }
        for i in 0..=toks.len() - 4 {
            let (slot, key) = Self::pack_key(toks[i], toks[i + 1], toks[i + 2]);
            let n0 = toks[i + 3];
            let n1 = toks.get(i + 4).copied().unwrap_or(u32::MAX);
            let val = (n0 as u64) | ((n1 as u64) << 32);
            self.keys[slot].store(key, std::sync::atomic::Ordering::Relaxed);
            self.vals[slot].store(val, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn lookup(&self, t0: u32, t1: u32, t2: u32, max_draft: usize) -> Vec<u32> {
        if max_draft == 0 {
            return Vec::new();
        }
        let (slot, key) = Self::pack_key(t0, t1, t2);
        let k_cur = self.keys[slot].load(std::sync::atomic::Ordering::Relaxed);
        if k_cur != key {
            return Vec::new();
        }
        let val = self.vals[slot].load(std::sync::atomic::Ordering::Relaxed);
        let n0 = (val & 0xFFFF_FFFF) as u32;
        let n1 = (val >> 32) as u32;
        let mut out = Vec::with_capacity(max_draft.min(2));
        if n0 != u32::MAX {
            out.push(n0);
            if max_draft >= 2 && n1 != u32::MAX {
                out.push(n1);
            }
        }
        out
    }
}

fn is_mtp_patch_gguf(path: &Path) -> bool {
    let Ok(g) = GgufModelFile::open(path) else {
        return false;
    };
    if g.get_str("ferrum.patch_kind") == Some("mtp_patch")
        || g.get_str("general.type") == Some("mtp_patch")
    {
        return true;
    }
    g.tensors.keys().any(|k| k.contains(".nextn."))
        && !g.tensors.contains_key("fc.weight")
        && !g.tensors.contains_key("token_embd.weight")
}

/// Minimum verified sidecar d1 proposals before a cold slot may unlock
/// multi-draft (depth-2 chain, suffix graft, width-2 runner-up) or the
/// relaxed low-margin tier. The accept EMA starts at 0.20 and two accepted
/// depth-1 drafts already push it to 0.42, past every unlock threshold, so
/// EMA alone lets an untrained sidecar flood depth-2 drafts on luck (the
/// proposals it was judged on were high-margin-selected, biasing the EMA
/// up). 16 samples keeps trained-sidecar unlock fast (~16 depth-1 steps)
/// while requiring sustained, not lucky, acceptance.
const AUTO_MTP_MULTI_DRAFT_MIN_SAMPLES: u32 = 16;

#[derive(Clone, Debug)]
struct DenseAutoMtpPending {
    drafts: Vec<u32>,
    d1_margin: f32,
    d1_runner_up: Option<u32>,
    expected_pos: usize,
    expected_cur_tok: u32,
}

pub struct DenseAutoMtpState {
    pub sidecar_path: std::path::PathBuf,
    #[allow(dead_code)]
    pub gguf: Arc<GgufModelFile>,
    pub cfg: crate::auto_mtp::AutoMtpConfig,
    pub cpu: crate::auto_mtp::DenseAutoMtpCpu,
    pub gpu: Option<crate::gpu_stream::DenseAutoMtpGpu>,
    pending: std::sync::Mutex<HashMap<usize, DenseAutoMtpPending>>,
    stashed_tap_pos: std::sync::Mutex<HashMap<usize, usize>>,
}

thread_local! {
    static CPU_TAP_CAPTURE: std::cell::RefCell<Option<([usize; 3], Vec<f32>)>> = const { std::cell::RefCell::new(None) };
}

/// Live auto-MTP sample capture sink installed by the serve daemon.
///
/// Decode steps that fall inside a capture burst read the committed 3-tap
/// hidden rows back and `try_send` paired `FrmtSample`s here; the daemon
/// thread is the single ring writer. The channel is bounded and sends
/// never block decode: a full channel drops the sample and counts it.
pub struct AutoMtpCaptureSink {
    tx: std::sync::mpsc::SyncSender<crate::tiered_store::FrmtSample>,
    /// Self-play in progress: capture every step, ignoring duty cycle.
    pub boost: std::sync::atomic::AtomicBool,
    pub captured: std::sync::atomic::AtomicU64,
    pub dropped: std::sync::atomic::AtomicU64,
    per_slot: std::sync::Mutex<HashMap<usize, CaptureSlotState>>,
}

#[derive(Default)]
struct CaptureSlotState {
    prev: Option<crate::auto_mtp_daemon::CapturePrev>,
    burst_left: usize,
    cooldown_left: usize,
}

/// Capture duty denominator: capture bursts of 16 steps separated by
/// `16 * (duty - 1)` cooldown steps. `FERRUM_AUTO_MTP_CAPTURE_DUTY=0`
/// disables live capture (self-play boost still captures); default 16.
fn auto_mtp_capture_duty() -> usize {
    std::env::var("FERRUM_AUTO_MTP_CAPTURE_DUTY")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(16)
}

pub struct Model {
    pub model_path: std::path::PathBuf,
    #[allow(dead_code)]
    pub gguf: Arc<GgufModelFile>,
    pub cfg: ModelConfig,
    pub tok: Tokenizer,
    pub vocab_lang: crate::lang_guard::VocabLangTable,
    pub engine: HybridEngine,
    pub opts: LoadOptions,
    pub model_alias: String,
    gpu_bufs: HashMap<String, GpuTensorBuf>,
    f32_cache: HashMap<String, Vec<f32>>,
    ple_cache: Option<PleRowCache>,
    suffix_cache: SuffixDraftCache,
    gpu_stream: Option<GpuStreamPlan>,
    dual_stream: Option<DualStreamPlan>,
    ppn_stream: Option<PpNStreamPlan>,
    dflash: Option<DFlash2Engine>,
    dense_auto_mtp: std::sync::RwLock<Option<Arc<DenseAutoMtpState>>>,
    pub suffix_drafter: crate::auto_mtp::SuffixCoopDrafter,
    /// Live capture sink (serve daemon). `None` until installed.
    pub auto_mtp_capture: std::sync::OnceLock<AutoMtpCaptureSink>,
    /// Standalone tap-capture device buffers (as `usize` addresses:
    /// rank0/single, rank1) registered when no GPU sidecar owns the tap
    /// registration, so capture works before any sidecar is promoted.
    auto_mtp_capture_bufs: std::sync::Mutex<Option<(usize, usize)>>,
    gate_bench_active: std::sync::atomic::AtomicBool,
    dual_step_mu: std::sync::Mutex<()>,
    ram_cache: std::sync::Mutex<Option<crate::ram_cache::RamKvCache>>,
    pub flywheel: std::sync::OnceLock<Arc<crate::flywheel::FlywheelCollector>>,
    pub gpu_bytes_uploaded: u64,
    pub cpu_bytes_resident: u64,
    pub n_gpu_tensors: usize,
    pub n_cpu_tensors: usize,
}

impl Drop for Model {
    fn drop(&mut self) {
        let dev0_opt = self.engine.gpu.as_ref().and_then(|g| g.as_stream_device());
        let dev1_opt = self.engine.gpu_peer.as_ref().and_then(|g| g.as_stream_device());
        if let Ok(mut wg) = self.dense_auto_mtp.write() {
            if let Some(mut st_arc) = wg.take() {
                if let Some(st) = Arc::get_mut(&mut st_arc) {
                    if let Some(mut gm) = st.gpu.take() {
                        let t_single = self.gpu_stream.as_ref().zip(dev0_opt);
                        let t_dual = match (&self.dual_stream, dev0_opt, dev1_opt) {
                            (Some(d), Some(d0), Some(d1)) => Some((d, d0, d1)),
                            _ => None,
                        };
                        gm.free_all(t_single, t_dual);
                    }
                }
            }
        }
        if let Some(mut df) = self.dflash.take() {
            let t_single = self.gpu_stream.as_ref().zip(dev0_opt);
            let t_dual = match (&self.dual_stream, dev0_opt, dev1_opt) {
                (Some(d), Some(d0), Some(d1)) => Some((d, d0, d1)),
                _ => None,
            };
            df.free_all(t_single, t_dual);
        }
        if let Ok(mut bufs) = self.auto_mtp_capture_bufs.lock() {
            if let Some((b0, b1)) = bufs.take() {
                if b0 != 0 {
                    if let Some(dev) = dev0_opt {
                        dev.set_device_active();
                        dev.raw_free_dev(b0 as *mut core::ffi::c_void);
                    }
                }
                if b1 != 0 {
                    if let Some(dev) = dev1_opt {
                        dev.set_device_active();
                        dev.raw_free_dev(b1 as *mut core::ffi::c_void);
                    }
                }
            }
        }
        if let (Some(mut ppn), Some(devs)) = (self.ppn_stream.take(), self.stream_gpu_list()) {
            ppn.free_all(&devs);
        }
        if let (Some(mut dual), Some(dev0), Some(dev1)) = (self.dual_stream.take(), dev0_opt, dev1_opt) {
            dual.free_all(dev0, dev1);
        }
        if let (Some(mut plan), Some(dev)) = (self.gpu_stream.take(), dev0_opt) {
            plan.free_all(dev);
        }
    }
}

pub fn layer_index_of(name: &str) -> usize {
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some(dot) = rest.find('.') {
            if let Ok(idx) = rest[..dot].parse::<usize>() {
                return idx;
            }
        }
    }
    0
}

/// Priority tier for VRAM placement (lower uploads first so critical every-token weights
/// NEVER fall off GPU onto CPU):
/// - Tier 0: output head (`output.weight`, `output_norm`, `output_hc_*`, `hc_out_*`)
/// - Tier 1: trunk dense weights (HC, attn, DeltaNet, router, shared expert, norms)
/// - Tier 2: MTP `nextn` dense weights (`blk.40` non-`_exps`)
/// - Tier 3: MTP `nextn` MoE experts (`blk.40.*_exps.weight` — executed 2..3x per decode step at B=1!)
/// - Tier 4: trunk MoE experts (`blk.{0..39}.*_exps.weight` — executed 1x per decode step)
/// - Tier 5: `token_embd.weight` (lookup on CPU / mapped zero-copy)
pub fn priority_tier_with_tied(name: &str, tied_output: bool) -> u8 {
    if name.starts_with("output") || name.starts_with("hc_out") {
        return 0;
    }
    if name == "token_embd.weight" {
        return if tied_output { 0 } else { 5 };
    }
    let is_exps = name.contains("_exps");
    let is_nextn = name.contains("nextn") || name.starts_with("blk.40.");
    if is_nextn {
        return if is_exps { 3 } else { 2 };
    }
    if is_exps {
        return 4;
    }
    1
}

pub fn priority_tier(name: &str) -> u8 {
    priority_tier_with_tied(name, false)
}

pub fn dyn_batch_mtp_enabled() -> bool {
    !matches!(
        std::env::var("FERRUM_DYN_BATCH_MTP").ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("0" | "off" | "false" | "no")
    )
}

pub struct DynSpecSlotReq<'a> {
    pub slot: &'a mut Slot,
    pub cur_tok: u32,
    pub n_draft: usize,
    pub want_mtp_kv: bool,
    pub sampler: &'a mut crate::sampler::Sampler,
    pub history: &'a [u32],
    pub params: &'a crate::sampler::SamplingParams,
}

impl Model {
    pub fn load<P: AsRef<Path>>(
        path: P,
        engine: HybridEngine,
        mut opts: LoadOptions,
        alias: Option<String>,
    ) -> Result<Self, String> {
        let model_path_buf = path.as_ref().to_path_buf();
        let mut gguf_raw = GgufModelFile::open(&path)?;
        let mut patch_to_apply: Option<std::path::PathBuf> = opts.mtp_patch_path.clone();
        if patch_to_apply.is_none() {
            if let Ok(env_p) = std::env::var("FERRUM_MTP_PATCH") {
                if !env_p.trim().is_empty() {
                    patch_to_apply = Some(std::path::PathBuf::from(env_p.trim()));
                }
            }
        }
        let mut auto_mtp_sidecar_to_mount: Option<std::path::PathBuf> = None;
        if let Some(ref pp) = patch_to_apply {
            if crate::auto_mtp::is_auto_mtp_v1_gguf(pp) {
                auto_mtp_sidecar_to_mount = Some(pp.clone());
                patch_to_apply = None;
            }
        }
        if patch_to_apply.is_none() && auto_mtp_sidecar_to_mount.is_none() {
            if let Some(ref dp) = opts.draft_model_path {
                if crate::auto_mtp::is_auto_mtp_v1_gguf(dp) {
                    auto_mtp_sidecar_to_mount = Some(dp.clone());
                    opts.draft_model_path = None;
                    if opts.spec_type == SpecType::None {
                        opts.spec_type = SpecType::DraftMtp;
                    }
                } else if is_mtp_patch_gguf(dp) {
                    patch_to_apply = Some(dp.clone());
                    opts.draft_model_path = None;
                    if opts.spec_type == SpecType::None {
                        opts.spec_type = SpecType::DraftMtp;
                    }
                }
            }
        }
        if auto_mtp_sidecar_to_mount.is_some() {
            // Defer SpecType::DraftMtp / spec_draft_n_max assignment until after DFlash2
            // draft discovery & build so a co-present DFlash2 GGUF takes precedence.
        }
        if let Some(ref pp) = patch_to_apply {
            let n = gguf_raw.overlay_patch(pp)?;
            eprintln!("ferrum: overlaid {} MTP patch tensor(s) from {}", n, pp.display());
            if opts.spec_type == SpecType::None {
                opts.spec_type = SpecType::DraftMtp;
            }
        }
        let tok = Tokenizer::from_gguf(&gguf_raw);
        let cfg = ModelConfig::from_gguf(&gguf_raw, tok.vocab_size());
        if opts.draft_model_path.is_none()
            && (opts.auto_discover_dflash || opts.spec_type == SpecType::DraftDFlash)
            && !(opts.spec_type_explicit && opts.spec_type != SpecType::DraftDFlash)
        {
            if let Some(df_path) = Self::discover_dflash_draft_gguf(&model_path_buf, Some(cfg.n_embd)) {
                eprintln!(
                    "ferrum-dflash2: auto-discovered draft model {}",
                    df_path.display()
                );
                opts.draft_model_path = Some(df_path);
            }
        }
        let vocab_lang = crate::lang_guard::VocabLangTable::build(&tok, cfg.vocab_size);
        if opts.output_lang == "off" {
            if let Ok(ol) = std::env::var("FERRUM_OUTPUT_LANG") {
                if !ol.trim().is_empty() {
                    opts.output_lang = ol.trim().to_string();
                }
            }
        }
        if !opts.output_lang_strict {
            if let Ok(os) = std::env::var("FERRUM_OUTPUT_LANG_STRICT") {
                if matches!(os.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes") {
                    opts.output_lang_strict = true;
                }
            }
        }
        let mut lora_specs = opts.lora_adapters.clone();
        if lora_specs.is_empty() {
            if let Ok(env_l) = std::env::var("FERRUM_LORA") {
                if !env_l.trim().is_empty() {
                    lora_specs = crate::lora::parse_lora_env(&env_l)?;
                }
            }
        }
        if !lora_specs.is_empty() {
            let ls = crate::lora::LoraSet::load(&lora_specs, &gguf_raw, &cfg)?;
            eprintln!(
                "ferrum: loaded {} LoRA adapter(s) ({} paired base target(s), fp={})",
                ls.adapters.len(),
                ls.cpu_pairs.len(),
                ls.fingerprint
            );
            gguf_raw.lora = Some(Arc::new(ls));
        }
        let gguf = Arc::new(gguf_raw);
        let model_alias = alias
            .or_else(|| gguf.get_str("general.name").map(|s| s.to_string()))
            .unwrap_or_else(|| {
                path.as_ref()
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("ferrum-model")
                    .to_string()
            });

        let mut gpu_bufs = HashMap::new();
        let mut f32_cache = HashMap::new();
        let mut gpu_bytes_uploaded = 0u64;
        let mut cpu_bytes_resident = 0u64;
        let mut n_gpu_tensors = 0usize;
        let mut n_cpu_tensors = 0usize;

        let exact_override = std::env::var("FERRUM_VRAM_RESERVE_EXACT").ok().as_deref() == Some("1");
        let dense_drafter_exact = opts.draft_model_path.is_some()
            && cfg.n_experts == 0
            && opts.vram_reserve_mb >= 1024;
        let ext_wddm_bytes = if cfg!(windows) {
            crate::os::windows_external_gpu_dedicated_bytes()
        } else {
            0
        };
        let eff_vram_reserve_mb = match engine.gpu.as_ref() {
            Some(g) => {
                let b = compute_effective_vram_reserve_bytes(
                    g.total_vram(),
                    opts.vram_reserve_mb,
                    ext_wddm_bytes,
                    exact_override || dense_drafter_exact,
                );
                (b + (1024 * 1024 - 1)) / (1024 * 1024)
            }
            None => opts.vram_reserve_mb,
        };
        let reserve = eff_vram_reserve_mb.saturating_mul(1024 * 1024);
        let ple_cache_mb = std::env::var("FERRUM_PLE_CACHE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(24);
        let ple_cache = gguf
            .tensors
            .get("per_layer_token_embd.weight")
            .and_then(|ti| PleRowCache::new(ti.cols(), ple_cache_mb.saturating_mul(1024 * 1024)));
        let mut gpu_stream: Option<GpuStreamPlan> = None;
        let mut dual_stream: Option<DualStreamPlan> = None;
        let mut ppn_stream: Option<PpNStreamPlan> = None;

        // Fast path: 100% GPU-resident single- or dual-stream CUDA / ROCm engine for `qwen4exp` & `muse-glimmer`.
        let stream_dev0 = engine.gpu.as_ref().and_then(|g| g.as_stream_device());
        let stream_dev1 = engine.gpu_peer.as_ref().and_then(|g| g.as_stream_device());
        let use_stream_fast = opts.n_gpu_layers > 0
            && stream_dev0.is_some()
            && cfg.arch.supports_gpu_stream()
            && std::env::var("FERRUM_ROCM_LEGACY").ok().as_deref() != Some("1")
            && std::env::var("FERRUM_CUDA_LEGACY").ok().as_deref() != Some("1")
            && std::env::var("FERRUM_STREAM_LEGACY").ok().as_deref() != Some("1");
        let has_ple_table = gguf.tensors.contains_key("per_layer_token_embd.weight");
        let cpu_ple_count = usize::from(has_ple_table);
        if use_stream_fast {
            let slot_ctx = if opts.unified_kv {
                opts.n_ctx
            } else {
                (opts.n_ctx / opts.n_slots.max(1)).max(64)
            };
            if !engine.gpu_extra.is_empty() && engine.multi_gpu_mode != MultiGpuMode::Off {
                if let (Some(d0), Some(d1)) = (stream_dev0, stream_dev1) {
                    let mut all_devs: Vec<&dyn StreamGpuDevice> = vec![d0, d1];
                    let mut ok_all = true;
                    for g in &engine.gpu_extra {
                        if let Some(sd) = g.as_stream_device() {
                            all_devs.push(sd);
                        } else {
                            ok_all = false;
                            break;
                        }
                    }
                    if ok_all {
                        let explicit_splits = if engine.explicit_tensor_split && engine.stage_splits.len() == all_devs.len() {
                            Some(engine.stage_splits.as_slice())
                        } else {
                            None
                        };
                        match PpNStreamPlan::try_build(
                            &all_devs, &gguf, &cfg, opts.n_slots.max(1), slot_ctx, opts.n_ctx,
                            opts.unified_kv, opts.ctk, opts.ctv, eff_vram_reserve_mb, opts.n_cpu_moe,
                            explicit_splits,
                        ) {
                            Ok(plan) => {
                                gpu_bytes_uploaded = plan.vram_used_bytes;
                                cpu_bytes_resident = plan.mapped_used_bytes;
                                n_gpu_tensors = gguf.tensors.len().saturating_sub(cpu_ple_count);
                                n_cpu_tensors = cpu_ple_count;
                                ppn_stream = Some(plan);
                            }
                            Err(e) => {
                                eprintln!("ferrum-multi-gpu: PP={} skipped ({}), falling back", all_devs.len(), e);
                            }
                        }
                    }
                }
            }
            if ppn_stream.is_none() {
            if let (Some(dev0), Some(dev1)) = (stream_dev0, stream_dev1) {
                if engine.multi_gpu_mode != MultiGpuMode::Off {
                    let explicit_splits = if engine.explicit_tensor_split && engine.stage_splits.len() == 2 {
                        Some(engine.stage_splits.as_slice())
                    } else {
                        None
                    };
                    match DualStreamPlan::try_build_with_split(
                        dev0,
                        dev1,
                        &gguf,
                        &cfg,
                        opts.n_slots.max(1),
                        slot_ctx,
                        opts.n_ctx,
                        opts.unified_kv,
                        opts.ctk,
                        opts.ctv,
                        eff_vram_reserve_mb,
                        opts.n_cpu_moe,
                        engine.multi_gpu_mode,
                        explicit_splits,
                    ) {
                        Ok(plan) => {
                            eprintln!(
                                "ferrum-multi-gpu: loaded {} {} mode={} vram={:.1} MiB mapped={:.1} MiB",
                                dev0.backend_tag().to_ascii_uppercase(),
                                cfg.arch_str,
                                plan.mode_tag(),
                                plan.vram_used_bytes() as f64 / (1024.0 * 1024.0),
                                plan.mapped_used_bytes() as f64 / (1024.0 * 1024.0),
                            );
                            gpu_bytes_uploaded = plan.vram_used_bytes();
                            cpu_bytes_resident = plan.mapped_used_bytes();
                            n_gpu_tensors = gguf.tensors.len().saturating_sub(cpu_ple_count);
                            n_cpu_tensors = cpu_ple_count;
                            dual_stream = Some(plan);
                        }
                        Err(e) => {
                            eprintln!(
                                "ferrum-multi-gpu: {} dual {} plan skipped ({}), falling back to single GPU",
                                dev0.backend_tag().to_ascii_uppercase(),
                                cfg.arch_str,
                                e
                            );
                        }
                    }
                }
            }
            if ppn_stream.is_none() && dual_stream.is_none() {
                if let Some(dev) = stream_dev0 {
                    match GpuStreamPlan::try_build(
                        dev,
                        &gguf,
                        &cfg,
                        opts.n_slots.max(1),
                        slot_ctx,
                        opts.n_ctx,
                        opts.unified_kv,
                        opts.ctk,
                        opts.ctv,
                        eff_vram_reserve_mb,
                        opts.n_cpu_moe,
                    ) {
                        Ok(plan) => {
                            gpu_bytes_uploaded = plan.vram_used_bytes;
                            cpu_bytes_resident = plan.mapped_used_bytes;
                            n_gpu_tensors = gguf.tensors.len().saturating_sub(cpu_ple_count);
                            n_cpu_tensors = cpu_ple_count;
                            gpu_stream = Some(plan);
                        }
                        Err(e) => {
                            eprintln!(
                                "ferrum: {} {} single-stream plan skipped ({}), falling back",
                                dev.backend_tag().to_ascii_uppercase(),
                                cfg.arch_str,
                                e
                            );
                        }
                    }
                }
            }
            }
        }

        // Always cache small 1D norms/biases/scalars (and 2D conv1d weights) as f32 even when
        // GPU stream plans are active so CPU-side helpers (collapse_hc_to_final_x, MTP extract)
        // never miss norm weights.
        for (name, ti) in &gguf.tensors {
            let is_cached_f32 = (ti.dims.len() == 1 && ti.n_elements() <= 65536)
                || (name.ends_with("conv1d.weight") && ti.n_elements() <= 131072);
            if is_cached_f32 {
                let mut v = vec![0.0f32; ti.n_elements()];
                dequantize_row(ti.qtype, gguf.tensor_bytes(ti), &mut v);
                f32_cache.insert(name.clone(), v);
            }
        }

        if opts.n_gpu_layers > 0 && gpu_stream.is_none() && dual_stream.is_none() && ppn_stream.is_none() {
            let vram_budget = engine.total_gpu_vram_free(reserve);

            let mut names: Vec<(u8, usize, String)> = gguf
                .tensors
                .keys()
                .map(|nm| (priority_tier(nm), layer_index_of(nm), nm.clone()))
                .collect();
            names.sort();

            for (_tier, _lidx, name) in names {
                let ti = &gguf.tensors[&name];
                // Small 1D norms/biases/scalars and 2D conv1d weights were cached above.
                let is_cached_f32 = (ti.dims.len() == 1 && ti.n_elements() <= 65536)
                    || (name.ends_with("conv1d.weight") && ti.n_elements() <= 131072);
                if is_cached_f32 {
                    if !f32_cache.contains_key(&name) {
                        let mut v = vec![0.0f32; ti.n_elements()];
                        dequantize_row(ti.qtype, gguf.tensor_bytes(ti), &mut v);
                        f32_cache.insert(name.clone(), v);
                    }
                    cpu_bytes_resident += ti.byte_len as u64;
                    n_cpu_tensors += 1;
                    continue;
                }
                let want_gpu = should_place_on_gpu(&name, ti, &opts, engine.gpu.is_some());
                if want_gpu && gpu_bytes_uploaded.saturating_add(ti.byte_len as u64) <= vram_budget {
                    if let Some(gpu) = &engine.gpu {
                        let raw = gguf.tensor_bytes(ti);
                        let res = if engine.gpu_peer.is_some() && ti.dims.len() >= 3 && ti.dims[2] >= 2 {
                            let exp_bytes = ti.rows().saturating_mul(ti.qtype.row_bytes(ti.cols()));
                            engine.upload_sharded_experts(raw, exp_bytes, ti.dims[2])
                        } else if engine.gpu_peer.is_some() && ti.dims.len() == 2 && ti.rows() >= 8 {
                            engine.upload_sharded_rows(ti.qtype, raw, ti.cols(), ti.rows())
                        } else {
                            gpu.upload(raw).map(GpuTensorBuf::Single)
                        };
                        match res {
                            Ok(buf) => {
                                gpu_bytes_uploaded += ti.byte_len as u64;
                                n_gpu_tensors += 1;
                                gpu_bufs.insert(name, buf);
                                continue;
                            }
                            Err(e) => {
                                eprintln!("ferrum: GPU upload skipped for {} ({}), keeping on CPU", name, e);
                            }
                        }
                    }
                }
                cpu_bytes_resident += ti.byte_len as u64;
                n_cpu_tensors += 1;
            }
        }

        let mut opts = opts;
        // Phase-9 (#40982): fixed B8 (`spec_draft_n_max = 7`) beat B16 (`15`) across all 3 live
        // Glimmer TP=2 probes (`74.06 vs 65.26 tok/s`, Python `97.42 vs 81.65`) while staying inside
        // 8-token fused FFN + TP=2 Piecewise CUDA Graph (`B <= 8`). Explicit `--spec-draft-n-max`
        // and per-request HTTP `spec_n_max` overrides continue to select `15` (or `0`) unchanged.
        let default_dflash_n_max = 7usize;
        if let Some(ref draft_path) = opts.draft_model_path {
            let draft_is_dflash = Self::is_dflash_draft_gguf_for(draft_path, Some(cfg.n_embd));
            if opts.spec_type == SpecType::None
                || (!opts.spec_type_explicit && draft_is_dflash)
            {
                opts.spec_type = SpecType::DraftDFlash;
            }
            if opts.spec_type == SpecType::DraftDFlash && !opts.spec_n_max_explicit && opts.spec_draft_n_max == 0 {
                opts.spec_draft_n_max = default_dflash_n_max;
            }
        }
        let mut dflash: Option<DFlash2Engine> = None;
        if let Some(ref draft_path) = opts.draft_model_path {
            if opts.spec_type == SpecType::DraftDFlash && (gpu_stream.is_some() || dual_stream.is_some()) {
                match GgufModelFile::open(draft_path) {
                    Ok(dgguf) => {
                        let darc = Arc::new(dgguf);
                        let mask_id = darc.get_u32("tokenizer.ggml.mask_token_id").unwrap_or(0);
                        let mut mask_emb = vec![0.0f32; cfg.n_embd];
                        if let Some(ti) = gguf.tensors.get("token_embd.weight") {
                            let cols = ti.cols();
                            let row_idx = (mask_id as usize).min(ti.rows().saturating_sub(1));
                            let rb = ti.qtype.row_bytes(cols);
                            let raw = gguf.tensor_bytes(ti);
                            let n = mask_emb.len().min(cols);
                            dequantize_row(ti.qtype, &raw[row_idx * rb..(row_idx + 1) * rb], &mut mask_emb[..n]);
                        }
                        let t_single = gpu_stream.as_ref().zip(stream_dev0);
                        let t_dual = match (&dual_stream, stream_dev0, stream_dev1) {
                            (Some(d), Some(d0), Some(d1)) => Some((d, d0, d1)),
                            _ => None,
                        };
                        let draft_reserve_mb = if gpu_stream.is_some() || dual_stream.is_some() {
                            eff_vram_reserve_mb.min(256)
                        } else {
                            eff_vram_reserve_mb
                        };
                        match DFlash2Engine::try_build(
                            darc,
                            &cfg,
                            mask_emb,
                            t_single,
                            t_dual,
                            opts.n_slots.max(1),
                            opts.ctk,
                            opts.ctv,
                            draft_reserve_mb,
                        ) {
                            Ok(df) => {
                                gpu_bytes_uploaded = gpu_bytes_uploaded.saturating_add(df.vram_used_bytes());
                                dflash = Some(df);
                            }
                            Err(e) => {
                                eprintln!("ferrum-dflash2: failed to load {} ({}), continuing without DFlash2", draft_path.display(), e);
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("ferrum-dflash2: failed to open {} ({}), continuing without DFlash2", draft_path.display(), e);
                    }
                }
            }
        }
        if let Some(ref df) = dflash {
            if !opts.spec_n_max_explicit && opts.spec_draft_n_max == 0 {
                opts.spec_draft_n_max = default_dflash_n_max;
            }
            if auto_mtp_sidecar_to_mount.is_some() || opts.auto_mtp {
                eprintln!(
                    "ferrum-dflash2: active (n_max={}, {:.1} MiB VRAM); superseding 1-layer auto-mtp sidecar",
                    opts.spec_draft_n_max,
                    df.vram_used_bytes() as f64 / (1024.0 * 1024.0)
                );
                auto_mtp_sidecar_to_mount = None;
            }
        } else if opts.auto_mtp || auto_mtp_sidecar_to_mount.is_some() {
            if opts.spec_type == SpecType::None
                || (!opts.spec_type_explicit && opts.spec_type == SpecType::DraftDFlash)
            {
                opts.spec_type = SpecType::DraftMtp;
            }
            if !opts.spec_n_max_explicit
                && (opts.spec_draft_n_max == 0 || opts.spec_draft_n_max == default_dflash_n_max)
            {
                opts.spec_draft_n_max = 5;
            }
        }

        // Release clean read-once GGUF mmap pages for weights already copied to GPU/pinned buffers,
        // then trim the Windows working set and re-warm small hot DFlash2 CPU selector tables.
        {
            let all_stream = gpu_stream.is_some() || dual_stream.is_some() || ppn_stream.is_some();
            let cold: Vec<&TensorInfo> = gguf
                .tensors
                .iter()
                .filter(|(name, _)| {
                    *name != "token_embd.weight"
                        && *name != "per_layer_token_embd.weight"
                        && !f32_cache.contains_key(*name)
                        && (all_stream || gpu_bufs.contains_key(*name))
                })
                .map(|(_, ti)| ti)
                .collect();
            gguf.release_cold_tensors(cold);
            crate::os::trim_process_working_set();
            if let Some(ref df) = dflash {
                df.warm_cpu_tables();
            }
        }

        let model = Self {
            model_path: model_path_buf,
            gguf,
            cfg,
            tok,
            vocab_lang,
            engine,
            opts,
            model_alias,
            gpu_bufs,
            f32_cache,
            ple_cache,
            suffix_cache: SuffixDraftCache::new(),
            gpu_stream,
            dual_stream,
            ppn_stream,
            dflash,
            dense_auto_mtp: std::sync::RwLock::new(None),
            suffix_drafter: crate::auto_mtp::SuffixCoopDrafter::new(),
            auto_mtp_capture: std::sync::OnceLock::new(),
            auto_mtp_capture_bufs: std::sync::Mutex::new(None),
            gate_bench_active: std::sync::atomic::AtomicBool::new(false),
            dual_step_mu: std::sync::Mutex::new(()),
            ram_cache: std::sync::Mutex::new(None),
            flywheel: std::sync::OnceLock::new(),
            gpu_bytes_uploaded,
            cpu_bytes_resident,
            n_gpu_tensors,
            n_cpu_tensors,
        };
        if let Some(ref sp) = auto_mtp_sidecar_to_mount {
            model.hot_swap_dense_auto_mtp(sp)?;
        }
        Ok(model)
    }

    pub fn new_kv_pool(&self) -> KvPool {
        let ctx = self.opts.n_ctx.min(self.cfg.context_length.max(self.opts.n_ctx));
        let total_layers = self.cfg.n_layers + self.cfg.n_nextn_layers;
        let gpu_owns_kv = self.has_gpu_stream();
        let mut specs = Vec::with_capacity(total_layers);
        for l in 0..total_layers {
            if self.cfg.arch.is_qwen4() {
                let is_recr = l < self.cfg.n_layers && self.cfg.is_recurrent_layer(l);
                let has_ple = l < self.cfg.n_layers
                    && (self.cfg.is_ple_layer(l) || self.tinfo(&format!("blk.{}.ple_key.weight", l)).is_some());
                specs.push(crate::kv_cache::LayerSpec {
                    has_kv: !is_recr && !gpu_owns_kv,
                    kv_dim: self.cfg.kv_dim(),
                    sliding_window: 0,
                    ssm_state_len: if is_recr { self.cfg.ssm_state_len() } else { 0 },
                    conv_state_len: if is_recr { self.cfg.conv_state_len() } else { 0 },
                    ple_conv_len: if has_ple { self.cfg.ple_conv_len() } else { 0 },
                });
            } else {
                specs.push(crate::kv_cache::LayerSpec {
                    has_kv: !gpu_owns_kv && self.cfg.layer_has_own_kv(l),
                    kv_dim: if l < self.cfg.n_layers { self.cfg.layer_kv_dim(l) } else { self.cfg.kv_dim() },
                    sliding_window: self.cfg.layer_sliding_window(l),
                    ssm_state_len: 0,
                    conv_state_len: 0,
                    ple_conv_len: 0,
                });
            }
        }
        KvPool::new_with_specs(
            self.opts.n_slots,
            ctx,
            self.opts.unified_kv,
            self.cfg.kv_dim(),
            self.opts.ctk,
            self.opts.ctv,
            &specs,
            self.cfg.arch.has_recurrent(),
        )
    }

    #[inline]
    fn tinfo(&self, name: &str) -> Option<&TensorInfo> {
        self.gguf.tensors.get(name)
    }

    #[inline]
    fn f32_vec(&self, name: &str) -> Option<&[f32]> {
        self.f32_cache.get(name).map(|v| v.as_slice())
    }

    fn embed_row(&self, token_id: u32, out: &mut [f32]) {
        let name = if self.tinfo("token_embd.weight").is_some() {
            "token_embd.weight"
        } else {
            return;
        };
        let ti = &self.gguf.tensors[name];
        let cols = ti.cols();
        let row_idx = (token_id as usize).min(ti.rows().saturating_sub(1));
        let rb = ti.qtype.row_bytes(cols);
        let raw = self.gguf.tensor_bytes(ti);
        let n = out.len().min(cols);
        dequantize_row(ti.qtype, &raw[row_idx * rb..(row_idx + 1) * rb], &mut out[..n]);
        if (self.cfg.embd_scale - 1.0).abs() > 1e-6 {
            let sc = self.cfg.embd_scale;
            for v in &mut out[..n] {
                *v *= sc;
            }
        }
    }

    fn linear(&self, name: &str, x: &[f32], out: &mut [f32]) -> bool {
        let Some(ti) = self.tinfo(name) else {
            return false;
        };
        let cols = ti.cols().min(x.len());
        let rows = ti.rows().min(out.len());
        let raw = self.gguf.tensor_bytes(ti);
        let gbuf = self.gpu_bufs.get(name);
        self.engine.linear_forward(ti.qtype, raw, gbuf, cols, rows, &x[..cols], &mut out[..rows], None);
        if let Some(ref lora) = self.gguf.lora {
            lora.apply_cpu(name, &x[..cols], &mut out[..rows]);
        }
        true
    }

    fn linear_add_bias(&self, w_name: &str, b_name: &str, x: &[f32], out: &mut [f32]) -> bool {
        if !self.linear(w_name, x, out) {
            return false;
        }
        if let Some(bias) = self.f32_vec(b_name) {
            for (o, &b) in out.iter_mut().zip(bias.iter()) {
                *o += b;
            }
        }
        true
    }

    #[inline]
    fn stream_gpu(&self) -> Option<&dyn StreamGpuDevice> {
        self.engine.gpu.as_ref().and_then(|g| g.as_stream_device())
    }

    #[inline]
    fn stream_gpu_pair(&self) -> Option<(&dyn StreamGpuDevice, &dyn StreamGpuDevice)> {
        Some((
            self.stream_gpu()?,
            self.engine.gpu_peer.as_ref()?.as_stream_device()?,
        ))
    }

    #[inline]
    fn stream_gpu_list(&self) -> Option<Vec<&dyn StreamGpuDevice>> {
        let d0 = self.stream_gpu()?;
        let d1 = self.engine.gpu_peer.as_ref()?.as_stream_device()?;
        let mut v = Vec::with_capacity(2 + self.engine.gpu_extra.len());
        v.push(d0);
        v.push(d1);
        for g in &self.engine.gpu_extra {
            v.push(g.as_stream_device()?);
        }
        Some(v)
    }

    pub fn multi_gpu_mode_tag(&self) -> &'static str {
        if self.ppn_stream.is_some() {
            "ppn"
        } else if let Some(dual) = &self.dual_stream {
            dual.mode_tag()
        } else if self.engine.gpu_peer.is_some() {
            "hybrid_sharded2"
        } else {
            "single"
        }
    }

    pub fn multi_gpu_gpu_count(&self) -> usize {
        if let Some(ppn) = &self.ppn_stream {
            ppn.stage_count()
        } else if self.engine.gpu_peer.is_some() {
            2
        } else if self.engine.gpu.is_some() {
            1
        } else {
            0
        }
    }

    pub fn multi_gpu_can_draft3(&self) -> bool {
        if let Some(ppn) = &self.ppn_stream {
            ppn.can_draft3()
        } else if let Some(dual) = &self.dual_stream {
            dual.can_draft3()
        } else if let Some(plan) = &self.gpu_stream {
            plan.can_draft3()
        } else {
            false
        }
    }

    pub fn expert_residency_stats(&self) -> Option<crate::gpu_stream::ExpertResidencyStats> {
        self.gpu_stream.as_ref().and_then(|p| p.expert_residency_stats())
    }

    pub fn rebalance_expert_residency(
        &self,
        max_swaps: usize,
        min_drift_pct: f64,
    ) -> Result<crate::gpu_stream::ExpertRebalanceReport, String> {
        if let Some((plan, dev)) = self.gpu_stream.as_ref().zip(self.stream_gpu()) {
            plan.rebalance_expert_residency(dev, &self.gguf, max_swaps, min_drift_pct)
        } else {
            Ok(crate::gpu_stream::ExpertRebalanceReport::default())
        }
    }

    pub fn flush_expert_hist(&self) {
        if let Some((plan, dev)) = self.gpu_stream.as_ref().zip(self.stream_gpu()) {
            plan.dump_expert_hist(dev);
        }
    }

    pub fn has_gpu_stream(&self) -> bool {
        self.gpu_stream.is_some() || self.dual_stream.is_some() || self.ppn_stream.is_some()
    }

    pub fn has_dual_stream(&self) -> bool {
        self.dual_stream.is_some()
    }

    pub fn has_gpu_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// Resolve effective per-request speculative decoding parameters (`n_max`, `p_min`,
    /// optional `top_k`, and whether `spec_adapt` budget throttling is active) for HTTP telemetry.
    pub fn effective_spec_telemetry(
        &self,
        params: &crate::sampler::SamplingParams,
    ) -> (usize, f32, Option<usize>, bool) {
        let eff_p_min = params
            .spec_p_min_override
            .unwrap_or(self.opts.spec_draft_p_min)
            .clamp(0.0, 1.0);
        let eff_top_k = params.spec_top_k_override.or(self.opts.spec_draft_top_k);
        let spec_adapt_active = (self.cfg.n_experts > 0
            || std::env::var("FERRUM_SPEC_ADAPT").ok().as_deref() == Some("1"))
            && crate::spec_adapt::spec_adapt_enabled();
        if params.spec_n_max_override == Some(0) {
            return (0, eff_p_min, eff_top_k, spec_adapt_active);
        }
        let raw_n_max = params
            .spec_n_max_override
            .unwrap_or(self.opts.spec_draft_n_max);
        let eff_n_max = if self.opts.spec_type == SpecType::DraftDFlash {
            self.dflash
                .as_ref()
                .map(|df| raw_n_max.min(df.block_size().saturating_sub(1)).min(MAX_LOGIT_B - 1))
                .unwrap_or(0)
        } else if self.opts.spec_type == SpecType::DraftMtp && self.cfg.n_nextn_layers > 0 {
            raw_n_max
        } else if (self.has_dense_auto_mtp() || self.opts.auto_mtp) && self.cfg.n_experts == 0 {
            raw_n_max
        } else if matches!(
            self.opts.spec_type,
            SpecType::Ngram | SpecType::DraftMtp | SpecType::DraftDFlash
        ) {
            raw_n_max
        } else {
            0
        };
        (eff_n_max, eff_p_min, eff_top_k, spec_adapt_active)
    }

    pub fn has_dense_auto_mtp(&self) -> bool {
        self.dense_auto_mtp.read().ok().and_then(|g| g.as_ref().map(|_| true)).unwrap_or(false)
    }

    #[allow(dead_code)]
    pub fn dense_auto_mtp_cfg(&self) -> Option<crate::auto_mtp::AutoMtpConfig> {
        self.dense_auto_mtp.read().ok()?.as_ref().map(|s| s.cfg.clone())
    }

    pub fn dense_auto_mtp_sidecar_path(&self) -> Option<std::path::PathBuf> {
        self.dense_auto_mtp.read().ok()?.as_ref().map(|s| s.sidecar_path.clone())
    }

    pub fn dense_auto_mtp_vram_bytes(&self) -> u64 {
        self.dense_auto_mtp
            .read()
            .ok()
            .and_then(|g| g.as_ref().and_then(|s| s.gpu.as_ref().map(|gm| gm.vram_bytes)))
            .unwrap_or(0)
    }

    /// Install the live capture sink and allocate standalone tap buffers.
    /// Returns false when capture cannot run (MoE model, no GPU stream, or
    /// already installed). Tap registration itself is (re)done by
    /// `register_auto_mtp_capture_taps` whenever sidecar ownership changes.
    /// Why live capture cannot install, for operator logs. Empty when
    /// capture is installed or installable.
    pub fn auto_mtp_capture_blocker(&self) -> &'static str {
        if self.auto_mtp_capture.get().is_some() {
            ""
        } else if self.cfg.n_experts > 0 {
            "MoE model"
        } else if self.dflash.is_some() {
            "DFlash owns tap registration"
        } else if self.dual_stream.is_none() && self.gpu_stream.is_none() {
            "no GPU stream plan for this architecture (legacy engine path)"
        } else {
            "tap buffer allocation failed"
        }
    }

    pub fn install_auto_mtp_capture(
        &self,
        tx: std::sync::mpsc::SyncSender<crate::tiered_store::FrmtSample>,
    ) -> bool {
        if self.cfg.n_experts > 0 || self.auto_mtp_capture.get().is_some() || self.dflash.is_some() {
            // DFlash owns the tap registration when present; overwriting
            // it would break dflash drafting.
            return false;
        }
        let d = self.cfg.n_embd;
        let dual = self.dual_stream.is_some() && self.stream_gpu_pair().is_some();
        let single = self.gpu_stream.is_some() && self.stream_gpu().is_some();
        if !dual && !single {
            return false;
        }
        // Tap rows are indexed by trunk batch row; prefill chunks write up
        // to MAX_BATCH rows, so the buffer must span the full batch.
        let (b0, b1) = if dual {
            let (dev0, dev1) = self.stream_gpu_pair().unwrap();
            dev0.set_device_active();
            let p0 = dev0.raw_alloc_dev(MAX_BATCH * 2 * d * 4).unwrap_or(std::ptr::null_mut());
            dev1.set_device_active();
            let p1 = dev1.raw_alloc_dev(MAX_BATCH * d * 4).unwrap_or(std::ptr::null_mut());
            if p0.is_null() || p1.is_null() {
                if !p0.is_null() {
                    dev0.set_device_active();
                    dev0.raw_free_dev(p0);
                }
                if !p1.is_null() {
                    dev1.set_device_active();
                    dev1.raw_free_dev(p1);
                }
                return false;
            }
            (p0 as usize, p1 as usize)
        } else {
            let dev = self.stream_gpu().unwrap();
            dev.set_device_active();
            let p0 = dev.raw_alloc_dev(MAX_BATCH * 3 * d * 4).unwrap_or(std::ptr::null_mut());
            if p0.is_null() {
                return false;
            }
            (p0 as usize, 0usize)
        };
        *self.auto_mtp_capture_bufs.lock().unwrap() = Some((b0, b1));
        let sink = AutoMtpCaptureSink {
            tx,
            boost: std::sync::atomic::AtomicBool::new(false),
            captured: std::sync::atomic::AtomicU64::new(0),
            dropped: std::sync::atomic::AtomicU64::new(0),
            per_slot: std::sync::Mutex::new(HashMap::new()),
        };
        if self.auto_mtp_capture.set(sink).is_err() {
            return false;
        }
        self.register_auto_mtp_capture_taps();
        true
    }

    pub fn is_dflash_draft_gguf_for(path: &Path, expected_n_embd: Option<usize>) -> bool {
        let Ok(g) = GgufModelFile::open(path) else {
            return false;
        };
        let is_df = g.get_str("general.architecture").unwrap_or("") == "dflash"
            || (g.tensors.contains_key("fc.weight")
                && g.metadata.contains_key("dflash.block_length"));
        if !is_df {
            return false;
        }
        if let Some(exp_d) = expected_n_embd {
            if let Some(df_d) = g.get_u32("dflash.embedding_length").map(|u| u as usize) {
                if df_d != exp_d {
                    return false;
                }
            }
        }
        true
    }

    pub fn discover_dflash_draft_gguf(
        model_path: &Path,
        expected_n_embd: Option<usize>,
    ) -> Option<std::path::PathBuf> {
        if let Ok(env_df) = std::env::var("FERRUM_DFLASH_MODEL") {
            let t = env_df.trim();
            if matches!(t.to_ascii_lowercase().as_str(), "0" | "off" | "false" | "none") {
                return None;
            }
            if !t.is_empty() {
                let p = std::path::PathBuf::from(t);
                if p.is_file() && Self::is_dflash_draft_gguf_for(&p, expected_n_embd) {
                    return Some(p);
                }
            }
        }
        let parent = model_path.parent()?;
        let stem = model_path.file_stem()?.to_str()?;
        let exact_candidates = [
            parent.join(format!("dflash-{}.gguf", stem)),
            parent.join(format!("{}-dflash.gguf", stem)),
            parent.join(format!("dflash2-{}.gguf", stem)),
        ];
        for cand in &exact_candidates {
            if cand.is_file() && Self::is_dflash_draft_gguf_for(cand, expected_n_embd) {
                return Some(cand.clone());
            }
        }
        let mut family = stem.to_ascii_lowercase();
        if family.starts_with("ferrum_df2") || family.starts_with("dflash") {
            return None;
        }
        loop {
            let mut stripped = false;
            for suf in &[
                "-q4_k_m", "-q4_k_s", "-q4_k", "-q5_k_m", "-q5_k", "-q6_k", "-q8_0",
                "-iq4_xs", "-iq4_nl", "-iq3_s", "-iq3_xxs", "-iq2_xxs", "-ud",
                "-int4", "-int8", "-bf16", "-f16", "-fp16",
            ] {
                if let Some(prefix) = family.strip_suffix(suf) {
                    if prefix.len() >= 6 {
                        family = prefix.to_string();
                        stripped = true;
                        break;
                    }
                }
            }
            if !stripped {
                break;
            }
        }
        if family.len() < 6 {
            return None;
        }
        let mut best: Option<(u64, std::path::PathBuf)> = None;
        if let Ok(rd) = std::fs::read_dir(parent) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()).map(|s| s.eq_ignore_ascii_case("gguf")) != Some(true) {
                    continue;
                }
                let Some(fname) = p.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                let fl = fname.to_ascii_lowercase();
                if !fl.contains("dflash") || !fl.contains(&family) {
                    continue;
                }
                if !Self::is_dflash_draft_gguf_for(&p, expected_n_embd) {
                    continue;
                }
                let len = ent.metadata().map(|m| m.len()).unwrap_or(0);
                if best.as_ref().map_or(true, |(b_len, _)| len > *b_len) {
                    best = Some((len, p));
                }
            }
        }
        best.map(|(_, p)| p)
    }

    pub fn set_gate_bench_active(&self, active: bool) {
        self.gate_bench_active
            .store(active, std::sync::atomic::Ordering::SeqCst);
    }

    pub fn is_gate_bench_active(&self) -> bool {
        self.gate_bench_active
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Point the trunk tap registration at the capture buffers, unless a
    /// GPU sidecar or DFlash2 engine currently owns it.
    pub fn register_auto_mtp_capture_taps(&self) {
        if self.dflash.is_some()
            || self.auto_mtp_capture.get().is_none()
            || self.dense_auto_mtp_vram_bytes() > 0
        {
            return;
        }
        let Some((b0, b1)) = *self.auto_mtp_capture_bufs.lock().unwrap() else {
            return;
        };
        let d = self.cfg.n_embd;
        let taps = crate::auto_mtp::AutoMtpConfig::default_taps(self.cfg.n_layers);
        if self.dual_stream.is_some() {
            self.set_auto_mtp_tap_capture(
                taps,
                b0 as *mut core::ffi::c_void,
                2 * d,
                b1 as *mut core::ffi::c_void,
                d,
            );
        } else if self.gpu_stream.is_some() {
            self.set_auto_mtp_tap_capture(
                taps,
                b0 as *mut core::ffi::c_void,
                3 * d,
                std::ptr::null_mut(),
                0,
            );
        }
    }

    pub fn set_auto_mtp_capture_boost(&self, on: bool) {
        if let Some(sink) = self.auto_mtp_capture.get() {
            sink.boost.store(on, std::sync::atomic::Ordering::Relaxed);
            if !on {
                // Chain must not bridge self-play into live traffic.
                sink.per_slot.lock().unwrap().clear();
            }
        }
    }

    pub fn reset_auto_mtp_capture_state(&self) {
        if let Some(sink) = self.auto_mtp_capture.get() {
            sink.per_slot.lock().unwrap().clear();
        }
    }

    pub fn auto_mtp_capture_counts(&self) -> (u64, u64) {
        match self.auto_mtp_capture.get() {
            Some(sink) => (
                sink.captured.load(std::sync::atomic::Ordering::Relaxed),
                sink.dropped.load(std::sync::atomic::Ordering::Relaxed),
            ),
            None => (0, 0),
        }
    }

    /// Decide whether this decode step captures, advancing the per-slot
    /// burst/cooldown state. Bursts (not strides) keep the prev-tap chain
    /// intact when `keep_b == 1` in the cold suffix-only state.
    fn auto_mtp_capture_decide(&self, slot_id: usize) -> bool {
        if self.is_gate_bench_active() || self.dflash.is_some() {
            return false;
        }
        let Some(sink) = self.auto_mtp_capture.get() else {
            return false;
        };
        if sink.boost.load(std::sync::atomic::Ordering::Relaxed) {
            return true;
        }
        let duty = auto_mtp_capture_duty();
        if duty == 0 {
            return false;
        }
        let mut map = sink.per_slot.lock().unwrap();
        let st = map.entry(slot_id).or_default();
        if st.burst_left > 0 {
            st.burst_left -= 1;
            if st.burst_left == 0 {
                st.cooldown_left = 16 * duty.saturating_sub(1);
                st.prev = None;
            }
            true
        } else if st.cooldown_left > 0 {
            st.cooldown_left -= 1;
            false
        } else {
            st.burst_left = 15;
            true
        }
    }

    /// Unmount the dense auto-MTP sidecar (rollback to suffix-only
    /// drafting) and hand tap registration back to live capture.
    pub fn clear_dense_auto_mtp(&self) {
        if self.dflash.is_some() {
            return;
        }
        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        let _dual_guard = dual_ctx.map(|_| self.dual_step_mu.lock().unwrap());
        let step_guard = if dual_ctx.is_none() {
            single_ctx.map(|(plan, _)| plan.lock_decode_step())
        } else {
            None
        };
        let old_opt = {
            let mut wg = self.dense_auto_mtp.write().unwrap();
            wg.take()
        };
        if let Some(mut old_arc) = old_opt {
            for _ in 0..100 {
                if Arc::strong_count(&old_arc) == 1 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if let Some(old_st) = Arc::get_mut(&mut old_arc) {
                if let Some(mut gm) = old_st.gpu.take() {
                    let t_single = single_ctx;
                    let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));
                    gm.free_all(t_single, t_dual);
                }
            }
        }
        drop(step_guard);
        drop(_dual_guard);
        self.register_auto_mtp_capture_taps();
    }

    pub fn clear_auto_mtp_slot(&self, slot_id: usize) {
        if let Ok(g) = self.dense_auto_mtp.read() {
            if let Some(ref st) = *g {
                st.cpu.reset_slot(slot_id);
                if let Ok(mut pg) = st.pending.lock() {
                    pg.remove(&slot_id);
                }
                if let Ok(mut sg) = st.stashed_tap_pos.lock() {
                    sg.remove(&slot_id);
                }
            }
        }
        self.suffix_drafter.clear_slot(slot_id);
        if let Some(sink) = self.auto_mtp_capture.get() {
            sink.per_slot.lock().unwrap().remove(&slot_id);
        }
    }

    /// Mount or atomically replace an `auto_mtp_v1` sidecar on this Dense model without
    /// modifying base weights (`0` bytes altered) and without interrupting serving slots.
    pub fn hot_swap_dense_auto_mtp(&self, sidecar_path: &Path) -> Result<(), String> {
        if self.dflash.is_some() {
            return Err("DFlash2 engine active; refusing to overwrite DFlash2 target taps with 1-layer auto-mtp sidecar".to_string());
        }
        let g_side = Arc::new(GgufModelFile::open(sidecar_path)?);
        let cfg = crate::auto_mtp::AutoMtpConfig::from_base_and_sidecar(&self.cfg, &g_side)?;
        let weights = crate::auto_mtp::AutoMtpWeights::from_gguf(&g_side, &cfg)?;
        let cpu = crate::auto_mtp::DenseAutoMtpCpu::new(cfg.clone(), weights, self.opts.n_slots.max(1));

        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        let _dual_guard = dual_ctx.map(|_| self.dual_step_mu.lock().unwrap());
        let step_guard = if dual_ctx.is_none() {
            single_ctx.map(|(plan, _)| plan.lock_decode_step())
        } else {
            None
        };

        let gpu = if dual_ctx.is_some() || single_ctx.is_some() {
            let t_single = single_ctx;
            let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));
            match crate::gpu_stream::DenseAutoMtpGpu::try_build(
                &g_side,
                &cfg,
                self.opts.n_slots.max(1),
                t_single,
                t_dual,
            ) {
                Ok(gm) => {
                    eprintln!(
                        "ferrum auto-mtp: mounted {} on GPU (ff={}, taps={:?}, swa={}, {:.1} MiB)",
                        sidecar_path.display(),
                        cfg.ffn_dim,
                        cfg.tap_layers,
                        cfg.sliding_window,
                        gm.vram_bytes as f64 / (1024.0 * 1024.0)
                    );
                    Some(gm)
                }
                Err(e) => {
                    eprintln!("ferrum auto-mtp: GPU mount skipped ({}); CPU reference active", e);
                    None
                }
            }
        } else {
            None
        };

        let new_state = Arc::new(DenseAutoMtpState {
            sidecar_path: sidecar_path.to_path_buf(),
            gguf: g_side,
            cfg,
            cpu,
            gpu,
            pending: std::sync::Mutex::new(HashMap::new()),
            stashed_tap_pos: std::sync::Mutex::new(HashMap::new()),
        });
        let old_opt = {
            let mut wg = self.dense_auto_mtp.write().unwrap();
            wg.replace(new_state)
        };
        if let Some(mut old_arc) = old_opt {
            for _ in 0..100 {
                if Arc::strong_count(&old_arc) == 1 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            if let Some(old_st) = Arc::get_mut(&mut old_arc) {
                if let Some(mut gm) = old_st.gpu.take() {
                    let t_single = single_ctx;
                    let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));
                    gm.free_all(t_single, t_dual);
                }
            }
            if let Ok(cur) = self.dense_auto_mtp.read() {
                if let Some(ref ns) = *cur {
                    if let Some(ref gm) = ns.gpu {
                        let t_single = single_ctx;
                        let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));
                        gm.reattach_taps(t_single, t_dual);
                    }
                }
            }
        }
        drop(step_guard);
        drop(_dual_guard);
        // Tap ownership may have changed (GPU sidecar <-> capture buffers);
        // drop capture chains so samples never pair across the swap.
        if let Some(sink) = self.auto_mtp_capture.get() {
            sink.per_slot.lock().unwrap().clear();
        }
        self.register_auto_mtp_capture_taps();
        Ok(())
    }

    #[allow(dead_code)]
    pub fn auto_mtp_cpu_forward_step(&self, slot_id: usize, pos: usize, taps: [&[f32]; 3], emb: &[f32]) -> Option<Vec<f32>> {
        let g = self.dense_auto_mtp.read().ok()?;
        let st = g.as_ref()?;
        Some(st.cpu.forward_step(slot_id, pos, taps, emb))
    }

    pub fn set_auto_mtp_tap_capture(
        &self,
        tap_layers: [usize; 3],
        dst0: *mut core::ffi::c_void,
        stride0: usize,
        dst1: *mut core::ffi::c_void,
        stride1: usize,
    ) {
        let d = self.cfg.n_embd;
        if let Some(dual) = &self.dual_stream {
            dual.set_auto_mtp_taps_rank0(dst0, stride0, vec![(tap_layers[0], 0, 0, d), (tap_layers[1], 0, d, d)]);
            dual.set_auto_mtp_taps_rank1(dst1, stride1, vec![(tap_layers[2], 0, 0, d)]);
        } else if let Some(plan) = &self.gpu_stream {
            plan.set_dflash_taps(
                dst0,
                stride0,
                vec![
                    (tap_layers[0], 0, 0, d),
                    (tap_layers[1], 0, d, d),
                    (tap_layers[2], 0, 2 * d, d),
                ],
            );
        }
    }

    pub fn clear_auto_mtp_tap_capture(&self) {
        if let Some(dual) = &self.dual_stream {
            dual.clear_auto_mtp_taps();
        } else if let Some(plan) = &self.gpu_stream {
            plan.clear_dflash_taps();
        }
        if let Ok(g) = self.dense_auto_mtp.read() {
            if let Some(ref st) = *g {
                if let Some(ref gm) = st.gpu {
                    let t_single = self.gpu_stream.as_ref().zip(self.stream_gpu());
                    let t_dual = self.dual_stream.as_ref().zip(self.stream_gpu_pair()).map(|(du, (d0, d1))| (du, d0, d1));
                    gm.reattach_taps(t_single, t_dual);
                }
            }
        }
        self.register_auto_mtp_capture_taps();
    }

    pub fn read_auto_mtp_taps_f32(&self, b_cnt: usize, out: &mut [f32]) -> bool {
        let d = self.cfg.n_embd;
        if out.len() < b_cnt * 3 * d {
            return false;
        }
        if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            let mut o0 = vec![0.0f32; b_cnt * 2 * d];
            let mut o1 = vec![0.0f32; b_cnt * d];
            if !dual.read_auto_mtp_taps_f32_tp2(dev0, dev1, &mut o0, &mut o1) {
                return false;
            }
            for b in 0..b_cnt {
                out[b * 3 * d..b * 3 * d + 2 * d].copy_from_slice(&o0[b * 2 * d..(b + 1) * 2 * d]);
                out[b * 3 * d + 2 * d..(b + 1) * 3 * d].copy_from_slice(&o1[b * d..(b + 1) * d]);
            }
            true
        } else if let (Some(plan), Some(dev)) = (&self.gpu_stream, self.stream_gpu()) {
            plan.read_dflash_taps_f32(dev, &mut out[..b_cnt * 3 * d])
        } else {
            false
        }
    }

    /// Forward `token` on `slot` (GPU stream single or TP=2) and return `(taps_3d, logits)`.
    pub fn extract_dense_step_taps_and_logits(
        &self,
        slot: &mut Slot,
        token: u32,
        tap_buf0: *mut core::ffi::c_void,
        tap_buf1: *mut core::ffi::c_void,
        tap_layers: [usize; 3],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let d = self.cfg.n_embd;
        let pos = slot.n_past;
        let mut emb = vec![0.0f32; d];
        self.embed_row(token, &mut emb);
        if self.dual_stream.is_some() {
            self.set_auto_mtp_tap_capture(tap_layers, tap_buf0, 2 * d, tap_buf1, d);
        } else {
            self.set_auto_mtp_tap_capture(tap_layers, tap_buf0, 3 * d, std::ptr::null_mut(), 0);
        }
        let res = if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            let _g = self.dual_step_mu.lock().unwrap();
            dual.forward_trunk_batch(dev0, dev1, slot.id, pos, 1, &emb, &[], -1, -1, false, LogitMode::Full, true, false, true)
        } else if let (Some(plan), Some(dev)) = (&self.gpu_stream, self.stream_gpu()) {
            let sg = plan.lock_decode_step();
            sg.forward_trunk_batch(dev, &self.cfg, slot.id, pos, 1, &emb, &[], -1, -1, false, LogitMode::Full, true, false, true)
        } else {
            Err("extract requires GPU stream".to_string())
        };
        let mut taps = vec![0.0f32; 3 * d];
        let ok_taps = self.read_auto_mtp_taps_f32(1, &mut taps);
        self.clear_auto_mtp_tap_capture();
        let out = res?;
        if !ok_taps {
            return Err("failed reading hidden taps".to_string());
        }
        slot.tokens.push(token);
        slot.n_past = pos + 1;
        Ok((taps, out.logits))
    }

    /// Pure-CPU tap + logits extractor (used by unit tests and CPU-only machines).
    pub fn extract_cpu_step_taps_and_logits(
        &self,
        slot: &mut Slot,
        token: u32,
        tap_layers: [usize; 3],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let d = self.cfg.n_embd;
        let pos = slot.n_past;
        CPU_TAP_CAPTURE.with(|c| {
            *c.borrow_mut() = Some((tap_layers, vec![0.0f32; 3 * d]));
        });
        let logits = self.forward_token(slot, token, pos);
        let taps = CPU_TAP_CAPTURE.with(|c| c.borrow_mut().take().map(|(_, v)| v).unwrap_or_default());
        slot.tokens.push(token);
        slot.n_past = pos + 1;
        Ok((taps, logits))
    }

    #[allow(dead_code)]
    pub fn lm_head_from_hidden(&self, h_norm: &[f32]) -> Vec<f32> {
        let mut logits = self.project_logits_raw(h_norm);
        if self.cfg.logit_scale != 1.0 && self.cfg.logit_scale > 0.0 {
            for v in &mut logits {
                *v *= self.cfg.logit_scale;
            }
        }
        if self.cfg.final_logit_softcap > 0.0 {
            let c = self.cfg.final_logit_softcap;
            for v in &mut logits {
                *v = (*v / c).tanh() * c;
            }
        }
        logits
    }

    pub fn headroom_floor_bytes(&self) -> u64 {
        if let Ok(v) = std::env::var("FERRUM_SLOT_MIN_FREE_VRAM_MB") {
            if let Ok(mb) = v.trim().parse::<u64>() {
                return mb.saturating_mul(1024 * 1024);
            }
        }
        if matches!(self.dual_stream, Some(crate::gpu_stream::DualStreamPlan::Tp2(_))) {
            96 * 1024 * 1024
        } else if self.has_gpu_stream() {
            48 * 1024 * 1024
        } else {
            0
        }
    }

    pub fn slot_headroom_info(&self, fallback_slots: usize) -> crate::gpu_stream::SlotHeadroomInfo {
        let floor = self.headroom_floor_bytes();
        let mut info = if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
            ppn.slot_headroom_info(&devs, floor)
        } else if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            dual.slot_headroom_info(dev0, dev1, floor)
        } else if let (Some(plan), Some(dev)) = (&self.gpu_stream, self.stream_gpu()) {
            plan.slot_headroom_info(dev, floor)
        } else {
            return crate::gpu_stream::SlotHeadroomInfo {
                current_slots: fallback_slots.max(1),
                per_slot_vram_bytes: 0,
                per_slot_max_dev_vram_bytes: 0,
                free_vram_bytes: 0,
                headroom_floor_bytes: 0,
                max_hot_slots_est: crate::gpu_stream::MAX_HOT_SLOTS,
            };
        };
        if let Some(ref df) = self.dflash {
            info.per_slot_vram_bytes = info.per_slot_vram_bytes.saturating_add(df.per_slot_vram_bytes());
            info.per_slot_max_dev_vram_bytes = info.per_slot_max_dev_vram_bytes.saturating_add(df.per_slot_max_dev_vram_bytes());
            if info.per_slot_max_dev_vram_bytes > 0 {
                let extra = (info.free_vram_bytes.saturating_sub(floor) / info.per_slot_max_dev_vram_bytes) as usize;
                info.max_hot_slots_est = info.current_slots.saturating_add(extra).clamp(1, crate::gpu_stream::MAX_HOT_SLOTS);
            }
        }
        info
    }

    pub fn gpu_resize_slots(&self, target: usize, force: bool) -> Result<usize, String> {
        let target = target.clamp(1, crate::gpu_stream::MAX_HOT_SLOTS);
        let floor = self.headroom_floor_bytes();
        let df_per_max = self.dflash.as_ref().map(|d| d.per_slot_max_dev_vram_bytes()).unwrap_or(0);
        if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
            let _g = self.dual_step_mu.lock().unwrap();
            let cur = ppn.slot_count();
            if target == cur {
                return Ok(cur);
            }
            let trunk_floor = if target > cur {
                floor.saturating_add((target - cur) as u64 * df_per_max)
            } else {
                0
            };
            ppn.resize_slots(&devs, target, trunk_floor, force)?;
            if let Some(ref df) = self.dflash {
                if let Err(e) = df.resize_slots(devs[0], devs.get(1).copied(), target) {
                    let _ = ppn.resize_slots(&devs, cur, 0, true);
                    return Err(e);
                }
            }
            Ok(target)
        } else if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            let _g = self.dual_step_mu.lock().unwrap();
            let cur = dual.slot_count();
            if target == cur {
                return Ok(cur);
            }
            let trunk_floor = if target > cur {
                floor.saturating_add((target - cur) as u64 * df_per_max)
            } else {
                0
            };
            dual.resize_slots(dev0, dev1, target, trunk_floor, force)?;
            if let Some(ref df) = self.dflash {
                if let Err(e) = df.resize_slots(dev0, Some(dev1), target) {
                    let _ = dual.resize_slots(dev0, dev1, cur, 0, true);
                    return Err(e);
                }
            }
            Ok(target)
        } else if let (Some(plan), Some(dev)) = (&self.gpu_stream, self.stream_gpu()) {
            let cur = plan.slot_count();
            if target == cur {
                return Ok(cur);
            }
            let trunk_floor = if target > cur {
                floor.saturating_add((target - cur) as u64 * df_per_max)
            } else {
                0
            };
            plan.resize_slots(dev, target, trunk_floor, force)?;
            if let Some(ref df) = self.dflash {
                if let Err(e) = df.resize_slots(dev, None, target) {
                    let _ = plan.resize_slots(dev, cur, 0, true);
                    return Err(e);
                }
            }
            Ok(target)
        } else {
            Ok(target)
        }
    }

    pub fn reset_dflash_slot(&self, slot_id: usize) {
        if let Some(df) = &self.dflash {
            if let Some(dev0) = self.stream_gpu() {
                let dev1 = self.engine.gpu_peer.as_ref().and_then(|g| g.as_stream_device());
                df.reset_slot_state(dev0, dev1, slot_id);
            }
        }
    }

    /// Temporarily detach DFlash-2 tap descriptors during an exclusive (`n_slots <= 1`)
    /// `spec_n_max == 0` Dense `b=1` benchmark request so `can_graph = !has_dflash_taps()`
    /// stays invariant in `gpu_stream.rs` while pure `b=1` decode incurs zero tap-copy overhead.
    #[cfg(test)]
    pub(crate) fn has_active_dflash_taps(&self) -> bool {
        self.gpu_stream.as_ref().map_or(false, |p| p.has_dflash_taps())
            || self.dual_stream.as_ref().map_or(false, |d| d.has_dflash_taps())
    }

    pub(crate) fn suspend_dflash_taps_exclusive(&self) -> Option<DFlashTapSuspendGuard<'_>> {
        let single = self.gpu_stream.as_ref().and_then(|p| p.take_dflash_taps());
        let dual = self.dual_stream.as_ref().and_then(|d| d.take_dflash_taps());
        if single.is_none() && dual.is_none() {
            return None;
        }
        Some(DFlashTapSuspendGuard {
            model: self,
            single,
            dual,
        })
    }

    /// Run a Single-GPU or Dual-GPU TP=2 teacher chunk forward pass (`toks.len() <= MAX_BATCH` for
    /// `want_topk == 0`, or `<= MAX_LOGIT_B` for `want_topk > 0`), projecting the captured DFlash-2
    /// target taps through `fc.weight` into `fc_out` (`[toks.len() * n_embd]`) and optionally returning
    /// exact GPU Top-K logits.
    pub fn extract_teacher_chunk_fc_and_topk(
        &self,
        slot: &mut Slot,
        toks: &[u32],
        want_topk: usize,
    ) -> Result<(Vec<f32>, Vec<Vec<(u32, f32)>>), String> {
        let Some(df) = &self.dflash else {
            return Err("dflash2 engine unavailable".to_string());
        };
        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        if dual_ctx.is_none() && single_ctx.is_none() {
            return Err("extract_teacher_chunk_fc_and_topk requires single-GPU or TP=2 stream plan".to_string());
        }
        if toks.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let b_cnt = toks.len();
        let d = self.cfg.n_embd;
        let mut emb_batch = vec![0.0f32; b_cnt * d];
        for (i, &tid) in toks.iter().enumerate() {
            self.embed_row(tid, &mut emb_batch[i * d..(i + 1) * d]);
        }
        let mode = if want_topk > 0 {
            LogitMode::TopK(want_topk.min(MAX_GPU_TOPK))
        } else {
            LogitMode::None
        };
        let _dual_guard = dual_ctx.map(|_| self.dual_step_mu.lock().unwrap());
        let step_guard = if dual_ctx.is_none() {
            single_ctx.map(|(plan, _)| plan.lock_decode_step())
        } else {
            None
        };
        let out = if let Some((dual, (dev0, dev1))) = dual_ctx {
            dual.forward_trunk_batch_tree(
                dev0,
                dev1,
                slot.id,
                slot.n_past,
                b_cnt,
                &emb_batch,
                &[],
                -1,
                -1,
                false,
                mode,
                false,
                false,
                true,
                0,
                0,
            )?
        } else if let (Some(sg), Some((_, dev))) = (step_guard.as_ref(), single_ctx) {
            sg.forward_trunk_batch_tree(
                dev,
                &self.cfg,
                slot.id,
                slot.n_past,
                b_cnt,
                &emb_batch,
                &[],
                -1,
                -1,
                false,
                mode,
                false,
                false,
                true,
                0,
                0,
            )?
        } else {
            return Err("gpu_stream unavailable".to_string());
        };
        let mut fc_out = vec![0.0f32; b_cnt * d];
        let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));
        df.project_taps_to_host(single_ctx, t_dual, b_cnt, &mut fc_out)?;
        drop(step_guard);
        drop(_dual_guard);
        slot.n_past += b_cnt;
        slot.tokens.extend_from_slice(toks);
        Ok((fc_out, out.topk))
    }

    pub fn gpu_stream_reset_prof(&self) {
        if let Some(p) = &self.gpu_stream { p.reset_profiler(); }
    }

    pub fn gpu_stream_print_prof(&self, tag: &str) {
        if let Some(p) = &self.gpu_stream { p.print_profiler(tag); }
    }

    /// Gather Engram PLE embedding row (`[ple_n_heads * ple_head_dim]`) for the last token in `hist`.
    pub fn gather_ple_row(&self, hist: &[u32], out: &mut [f32]) -> bool {
        let Some(emb_ti) = self.tinfo("per_layer_token_embd.weight") else { return false };
        if hist.is_empty() { return false; }
        let c = &self.cfg;
        let ngram = c.ple_ngram_size.max(2);
        let n_h = c.ple_n_heads.max(1);
        let per_gram = c.ple_heads_per_ngram.max(1);
        let h_dim = emb_ti.cols();
        let ple_rows = emb_ti.rows().max(1);
        let raw_emb = self.gguf.tensor_bytes(emb_ti);
        let rb = emb_ti.qtype.row_bytes(h_dim);

        let mut ctx = vec![c.ple_eos_token as u64; ngram];
        ctx[0] = hist[hist.len() - 1] as u64;
        let mut cut = false;
        for s in 1..ngram {
            if !cut && hist.len() > s {
                let t = hist[hist.len() - 1 - s];
                if t == c.ple_eos_token {
                    cut = true;
                } else {
                    ctx[s] = t as u64;
                }
            } else {
                cut = true;
            }
        }
        let bucket_fallback = (ple_rows / n_h).max(1);
        let mut heads_stack = [(0usize, 0usize); 32];
        let mut head_cnt = 0usize;
        let use_stack = n_h <= heads_stack.len();
        for n in 2..=ngram {
            let mut mixed = ctx[0].wrapping_mul(c.ple_layer_multipliers.first().copied().unwrap_or(23703573157769));
            for j in 1..n {
                let mj = c.ple_layer_multipliers.get(j).copied().unwrap_or(8052911324071);
                mixed ^= ctx[j].wrapping_mul(mj);
            }
            let base_h = (n - 2) * per_gram;
            for g in 0..per_gram {
                let hi = base_h + g;
                if hi >= n_h { break; }
                let vsz = c.ple_head_vocab_sizes.get(hi).copied().unwrap_or(bucket_fallback as u64).max(1);
                let off = c.ple_head_offsets.get(hi).copied().unwrap_or((hi * bucket_fallback) as u64);
                let row_idx = ((mixed % vsz).wrapping_add(off) as usize).min(ple_rows - 1);
                if use_stack && head_cnt < heads_stack.len() {
                    heads_stack[head_cnt] = (hi, row_idx);
                    head_cnt += 1;
                } else {
                    let dst = &mut out[hi * h_dim..(hi + 1) * h_dim];
                    let hit = self
                        .ple_cache
                        .as_ref()
                        .and_then(|pc| u32::try_from(row_idx).ok().map(|ri| pc.get_into(ri, dst)))
                        .unwrap_or(false);
                    if !hit {
                        dequantize_row(
                            emb_ti.qtype,
                            &raw_emb[row_idx * rb..(row_idx + 1) * rb],
                            dst,
                        );
                        if let (Some(pc), Ok(ri)) = (&self.ple_cache, u32::try_from(row_idx)) {
                            pc.put(ri, dst);
                        }
                    }
                }
            }
        }
        if use_stack {
            let mut misses = [(0usize, 0usize); 32];
            let mut miss_ranges = [(0usize, 0usize); 32];
            let mut miss_cnt = 0usize;
            for &(hi, row_idx) in &heads_stack[..head_cnt] {
                let dst = &mut out[hi * h_dim..(hi + 1) * h_dim];
                let hit = self
                    .ple_cache
                    .as_ref()
                    .and_then(|pc| u32::try_from(row_idx).ok().map(|ri| pc.get_into(ri, dst)))
                    .unwrap_or(false);
                if !hit {
                    misses[miss_cnt] = (hi, row_idx);
                    miss_ranges[miss_cnt] = (row_idx * rb, rb);
                    miss_cnt += 1;
                }
            }
            if miss_cnt >= 2 || (cfg!(windows) && miss_cnt > 0) {
                self.gguf.prefetch_tensor_ranges(emb_ti, &miss_ranges[..miss_cnt]);
            }
            for &(hi, row_idx) in &misses[..miss_cnt] {
                let dst = &mut out[hi * h_dim..(hi + 1) * h_dim];
                dequantize_row(
                    emb_ti.qtype,
                    &raw_emb[row_idx * rb..(row_idx + 1) * rb],
                    dst,
                );
                if let (Some(pc), Ok(ri)) = (&self.ple_cache, u32::try_from(row_idx)) {
                    pc.put(ri, dst);
                }
            }
        }
        true
    }

    pub fn sync_kv_pool_before_acquire(&self, pool: &mut KvPool) {
        if let Some(ppn) = &self.ppn_stream {
            for (sid, cap) in ppn.take_evicted_caps() {
                pool.apply_token_cap(sid, cap);
            }
        } else if let Some(dual) = &self.dual_stream {
            for (sid, cap) in dual.take_evicted_caps() {
                pool.apply_token_cap(sid, cap);
            }
        } else if let Some(plan) = &self.gpu_stream {
            for (sid, cap) in plan.take_evicted_caps() {
                pool.apply_token_cap(sid, cap);
            }
        }
    }


    fn ram_fingerprint(&self) -> u64 {
        let total_layers = self.cfg.n_layers + self.cfg.n_nextn_layers;
        let ring_caps: Vec<usize> = (0..total_layers)
            .map(|l| {
                let sw = self.cfg.layer_sliding_window(l);
                if sw > 0 && sw < self.opts.n_ctx {
                    sw.saturating_mul(2).min(self.opts.n_ctx)
                } else {
                    0
                }
            })
            .collect();
        let kv_mode = crate::kv_cache::kv_gpu_mode(self.opts.ctk, self.opts.ctv, self.cfg.head_dim);
        let kv_row_bytes = crate::kv_cache::kv_row_bytes(kv_mode, self.cfg.n_kv_heads, self.cfg.head_dim);
        crate::ram_cache::RamFingerprint {
            model_tag: format!(
                "{}:{}:{}:{}:{}",
                self.cfg.arch_str,
                self.model_alias,
                self.cfg.vocab_size,
                self.cfg.n_embd,
                self.gguf.lora.as_ref().map(|l| l.fingerprint.as_str()).unwrap_or("")
            ),
            n_layers: total_layers,
            n_kv_heads: self.cfg.n_kv_heads,
            head_dim: self.cfg.head_dim,
            ctk: self.opts.ctk as u8,
            ctv: self.opts.ctv as u8,
            kv_row_bytes,
            ring_caps,
        }
        .hash()
    }

    fn ram_cache_init(&self) -> std::sync::MutexGuard<'_, Option<crate::ram_cache::RamKvCache>> {
        let mut guard = self.ram_cache.lock().unwrap();
        if guard.is_none() && self.opts.kv_ram_cache_mb > 0 {
            let cap = crate::ram_cache::effective_cap_bytes(
                self.opts.kv_ram_cache_mb,
                crate::ram_cache::mem_available_bytes(),
            );
            if cap > 0 {
                eprintln!(
                    "ferrum ram-kv-cache: enabled cap={} MiB (requested {} MiB)",
                    cap / (1024 * 1024),
                    self.opts.kv_ram_cache_mb
                );
                let mut cache = crate::ram_cache::RamKvCache::new(cap, self.ram_fingerprint());
                if let Some(ssd_mb) = self.opts.kv_ssd_cache_mb.filter(|&m| m > 0) {
                    let base_dir = self
                        .opts
                        .auto_mtp_dir
                        .clone()
                        .unwrap_or_else(|| std::env::temp_dir().join("ferrum-kv-ssd"));
                    let kv_dir = base_dir.join("kv_ssd");
                    let plan = crate::tiered_store::TieredBudgetPlanner::detect(&base_dir, 0, None, Some(ssd_mb));
                    if plan.ssd_kv_bytes > 0 {
                        if let Ok(sw) = crate::tiered_store::TieredKvSwapper::shared(kv_dir, plan.ssd_kv_bytes) {
                            eprintln!(
                                "ferrum ssd-kv-cache: enabled cap={} MiB (8 GiB disk floor guarded)",
                                plan.ssd_kv_bytes / (1024 * 1024)
                            );
                            cache.set_ssd_swapper(Some(sw));
                        }
                    }
                }
                *guard = Some(cache);
            }
        }
        guard
    }

    /// Checkpoint a finished slot's KV prefix into RAM (no-op when disabled).
    /// Called on slot release, before the slot returns to the idle pool, so a
    /// later eviction of this slot cannot lose the prefix.
    pub fn ram_snapshot_slot(&self, slot: &Slot) {
        // Recurrent (DeltaNet/conv) state is not captured yet; restoring KV
        // alone would resume with stale recurrent state.
        // Muse-Glimmer is global+SWA attention only (has_recurrent() is
        // Qwen4Exp-only and non-Qwen4 layer specs carry zero-length
        // ssm/conv/ple state), so KV-only snapshots are exact for it. The
        // layer-state check below keeps that true even if a future arch is
        // misclassified: any live recurrent state disables RAM capture.
        // DFlash2 keeps a separate 5-layer GPU encoder KV (`enc_k`/`enc_v`) populated
        // during prefill `inject_kv`, which `snapshot_slot_kv`/`restore_slot_kv` do not
        // snapshot. Restoring target KV alone would leave stale encoder features from a
        // previous prompt in the slot and corrupt speculative acceptance.
        if self.opts.kv_ram_cache_mb == 0
            || self.is_gate_bench_active()
            || self.has_gpu_dflash()
            || self.cfg.arch.has_recurrent()
            || slot.layers.iter().any(|l| {
                !l.ssm_state.is_empty() || !l.conv_state.is_empty() || !l.ple_conv_state.is_empty()
            })
            || slot.n_past < crate::ram_cache::RAM_CACHE_MIN_PREFIX
        {
            return;
        }
        let n_tokens = slot.n_past.min(slot.tokens.len());
        if n_tokens < crate::ram_cache::RAM_CACHE_MIN_PREFIX {
            return;
        }
        let layers = if let (Some(dual), Some((dev0, dev1))) =
            (&self.dual_stream, self.stream_gpu_pair())
        {
            dual.snapshot_slot_kv(dev0, dev1, slot.id, n_tokens)
        } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            plan.snapshot_slot_kv(rocm, 0, slot.id, n_tokens)
        } else {
            return; // CPU path: KvVec rows are already host-resident in the slot.
        };
        let Some(layers) = layers else { return };
        if layers.is_empty() {
            return;
        }
        let entry = crate::ram_cache::RamEntry {
            fingerprint: self.ram_fingerprint(),
            tokens: slot.tokens[..n_tokens].to_vec(),
            layers,
            recurrent: Vec::new(),
            last_used_seq: 0,
        };
        let bytes = entry.byte_len();
        let mut guard = self.ram_cache_init();
        if let Some(cache) = guard.as_mut() {
            if cache.insert(entry) {
                eprintln!(
                    "ferrum ram-kv-cache: stored slot {} prefix {} tok ({} MiB, total {} MiB / {} entries)",
                    slot.id,
                    n_tokens,
                    bytes / (1024 * 1024),
                    cache.total_bytes() / (1024 * 1024),
                    cache.entry_count()
                );
            }
        }
    }

    /// If RAM holds a longer usable prefix for `prompt` than `reuse_n`,
    /// restore it into `slot_id` and return the new reuse length.
    /// RAM-resident usable prefix length for the prompt (0 when disabled).
    pub fn ram_peek_lcp(&self, prompt: &[u32]) -> usize {
        if self.opts.kv_ram_cache_mb == 0
            || self.is_gate_bench_active()
            || self.has_gpu_dflash()
            || self.cfg.arch.has_recurrent()
        {
            return 0;
        }
        let guard = self.ram_cache_init();
        guard.as_ref().map(|c| c.peek_lcp_with_ssd(prompt)).unwrap_or(0)
    }

    pub fn ram_try_restore(&self, slot_id: usize, prompt: &[u32], reuse_n: usize) -> Option<usize> {
        if self.opts.kv_ram_cache_mb == 0
            || self.is_gate_bench_active()
            || self.has_gpu_dflash()
            || self.cfg.arch.has_recurrent()
        {
            return None;
        }
        let (entry, lcp) = {
            let mut guard = self.ram_cache_init();
            guard.as_mut()?.lookup_or_promote(prompt)?
        };
        if lcp <= reuse_n || !entry.recurrent.is_empty() {
            // Recurrent state is never captured; an entry claiming to hold
            // some cannot be restored exactly, so refuse it.
            return None;
        }
        let ok = if let (Some(dual), Some((dev0, dev1))) =
            (&self.dual_stream, self.stream_gpu_pair())
        {
            dual.restore_slot_kv(dev0, dev1, slot_id, &entry, lcp)
        } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            plan.restore_slot_kv(rocm, 0, slot_id, &entry, lcp)
        } else {
            false
        };
        if ok {
            eprintln!(
                "ferrum ram-kv-cache: restored {} tok into slot {} (was reuse {})",
                lcp, slot_id, reuse_n
            );
            Some(lcp)
        } else {
            None
        }
    }

    pub fn notify_slot_acquired(&self, slot_id: usize, reuse_n: usize) {
        if reuse_n == 0 {
            self.clear_auto_mtp_slot(slot_id);
        }
        if let Some(ppn) = &self.ppn_stream {
            ppn.on_slot_acquired(slot_id, reuse_n);
        } else if let Some(dual) = &self.dual_stream {
            dual.on_slot_acquired(slot_id, reuse_n);
        } else if let Some(plan) = &self.gpu_stream {
            plan.on_slot_acquired(slot_id, reuse_n);
        }
    }

    /// Mirror a CPU-pool cross-slot prefix fork on the GPU: share donor paged
    /// KV pages (refcounted) into the target slot and copy the SWA ring
    /// segment, on both devices for dual-stream plans. Returns tokens
    /// actually shared; without a GPU stream the CPU KV copy already done by
    /// `KvPool` is authoritative, so report the full reuse.
    pub fn notify_slot_forked(&self, fork: crate::kv_cache::ForkInfo) -> usize {
        if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
            ppn.fork_slot_prefix(&devs, fork.target, fork.donor, fork.reuse)
        } else if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            dual.fork_slot_prefix(dev0, dev1, fork.target, fork.donor, fork.reuse)
        } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            plan.fork_slot_prefix(rocm, fork.target, fork.donor, fork.reuse)
        } else {
            fork.reuse
        }
    }

    /// Exact GPU-side slot fork at an arbitrary (possibly non-page-aligned) `exact_tokens`,
    /// sharing full pages refcounted, copying the tail KV page / SWA ring rows, and mirroring
    /// all recurrent DeltaNet/PLE/`h_trunk` state in VRAM for lockstep `Best-of-N` decoding.
    pub fn fork_slot_exact_gpu(&self, dst: usize, src: usize, exact_tokens: usize) -> bool {
        if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
            ppn.fork_slot_exact_gpu(&devs, dst, src, exact_tokens)
        } else if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            dual.fork_slot_exact_gpu(dev0, dev1, dst, src, exact_tokens)
        } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            plan.fork_slot_exact_gpu(rocm, dst, src, exact_tokens)
        } else {
            false
        }
    }

    /// Step `K` slots positioned at identical `pos` in a single batched GPU trunk pass so
    /// model weights are read once instead of `K` times.
    pub fn forward_multi_slot_lockstep(
        &self,
        slots: &mut [&mut Slot],
        cur_toks: &[u32],
        logit_mode: LogitMode,
    ) -> Result<crate::gpu_stream::TrunkBatchOut, String> {
        let refresh = vec![false; slots.len()];
        self.forward_multi_slot_batch(slots, cur_toks, &refresh, logit_mode)
    }

    /// Step `K` slots at heterogeneous `n_past` positions in a single batched GPU trunk pass
    /// so independent concurrent HTTP requests share one weight read per token.
    /// Optionally refreshes per-slot MTP KV state before the trunk pass overwrites `h_trunk_ptr`.
    pub fn forward_multi_slot_batch(
        &self,
        slots: &mut [&mut Slot],
        cur_toks: &[u32],
        refresh_mtp: &[bool],
        logit_mode: LogitMode,
    ) -> Result<crate::gpu_stream::TrunkBatchOut, String> {
        let k_cnt = slots.len();
        if k_cnt == 0 || k_cnt != cur_toks.len() || k_cnt != refresh_mtp.len() {
            return Err("invalid batched slot/token/refresh length".to_string());
        }
        let positions: Vec<usize> = slots.iter().map(|s| s.n_past).collect();
        if slots.iter().any(|s| s.n_past >= s.n_ctx) {
            return Err("batched slot position exceeds n_ctx".to_string());
        }
        let d = self.cfg.n_embd;
        let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
        let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
        let mut emb_batch = vec![0.0f32; k_cnt * d];
        let mut ple_batch = if has_ple { vec![0.0f32; k_cnt * ple_in_dim] } else { Vec::new() };
        let mut slot_ids = Vec::with_capacity(k_cnt);
        let mut base_hist = Vec::with_capacity(k_cnt);
        for (i, sl) in slots.iter_mut().enumerate() {
            let tok = cur_toks[i];
            self.embed_row(tok, &mut emb_batch[i * d..(i + 1) * d]);
            base_hist.push(sl.ple_token_hist.len());
            sl.ple_token_hist.push(tok);
            if has_ple {
                self.gather_ple_row(&sl.ple_token_hist, &mut ple_batch[i * ple_in_dim..(i + 1) * ple_in_dim]);
            }
            slot_ids.push(sl.id);
        }
        let ppn_ctx = self.ppn_stream.as_ref().zip(self.stream_gpu_list());
        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        let _dual_guard = if dual_ctx.is_some() || ppn_ctx.is_some() {
            Some(self.dual_step_mu.lock().unwrap())
        } else {
            None
        };
        let step_guard = if dual_ctx.is_none() && ppn_ctx.is_none() {
            single_ctx.map(|(p, _)| p.lock_decode_step())
        } else {
            None
        };
        // MTP KV Continuity Guard: refresh any pending draft KV rows before the trunk pass
        // overwrites per-slot `h_trunk_ptr`.
        for (i, sl) in slots.iter_mut().enumerate() {
            if refresh_mtp[i] && positions[i] > 0 && self.cfg.n_nextn_layers > 0 {
                let mut r_embs = Vec::new();
                let mut r_h_idx = Vec::new();
                let r_pos0 = sl.pending_mtp_refresh.first().map(|x| x.2).unwrap_or(0);
                for &(rtok, rh_idx, _rpos) in &sl.pending_mtp_refresh {
                    let mut re = vec![0.0f32; d];
                    self.embed_row(rtok, &mut re);
                    r_embs.extend_from_slice(&re);
                    r_h_idx.push(rh_idx);
                }
                sl.pending_mtp_refresh.clear();
                let cur_emb_slice = &emb_batch[i * d..(i + 1) * d];
                let _ = if let Some((ppn, devs)) = ppn_ctx.as_ref() {
                    ppn.mtp_refresh_and_draft(devs, sl.id, &r_embs, &r_h_idx, r_pos0, cur_emb_slice, positions[i] - 1, 1, || {})
                } else if let Some((dual, (dev0, dev1))) = dual_ctx.as_ref() {
                    dual.mtp_refresh_and_draft(*dev0, *dev1, sl.id, &r_embs, &r_h_idx, r_pos0, cur_emb_slice, positions[i] - 1, 1, || {})
                } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx.as_ref()) {
                    sg.mtp_refresh_and_draft(*rocm, &self.cfg, sl.id, &r_embs, &r_h_idx, r_pos0, cur_emb_slice, positions[i] - 1, 1, || {})
                } else {
                    Ok((Vec::new(), 0.0, 0.0))
                };
            } else {
                sl.pending_mtp_refresh.clear();
            }
        }
        let res = if let Some((ppn, devs)) = ppn_ctx {
            ppn.forward_multi_slot_batch(&devs, &slot_ids, &positions, &emb_batch, &ple_batch, logit_mode)
        } else if let Some((dual, (dev0, dev1))) = dual_ctx {
            dual.forward_multi_slot_batch(dev0, dev1, &slot_ids, &positions, &emb_batch, &ple_batch, logit_mode)
        } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
            sg.forward_multi_slot_batch(rocm, &self.cfg, &slot_ids, &positions, &emb_batch, &ple_batch, logit_mode)
        } else {
            Err("gpu_stream unavailable".to_string())
        };
        drop(step_guard);
        drop(_dual_guard);
        match res {
            Ok(out) => {
                for (i, sl) in slots.iter_mut().enumerate() {
                    sl.tokens.push(cur_toks[i]);
                    sl.n_past = positions[i] + 1;
                }
                Ok(out)
            }
            Err(e) => {
                for (i, sl) in slots.iter_mut().enumerate() {
                    sl.ple_token_hist.truncate(base_hist[i]);
                }
                Err(e)
            }
        }
    }

    pub fn notify_slot_released(&self, slot_id: usize) {
        if let Some(ppn) = &self.ppn_stream {
            ppn.on_slot_released(slot_id);
        } else if let Some(dual) = &self.dual_stream {
            dual.on_slot_released(slot_id);
        } else if let Some(plan) = &self.gpu_stream {
            plan.on_slot_released(slot_id);
        }
    }

    pub fn set_slot_vocab_mask(&self, slot_id: usize, bits: Option<&[u32]>) {
        if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
            ppn.set_slot_vocab_mask(&devs, slot_id, bits);
        } else if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            dual.set_slot_vocab_mask(dev0, dev1, slot_id, bits);
        } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            plan.set_slot_vocab_mask(rocm, slot_id, bits);
        }
    }

    #[inline]
    fn should_stop_spec_after(&self, params: &crate::sampler::SamplingParams, tok: u32) -> bool {
        params.stop_spec_after_tok == Some(tok)
            || params.stop_spec_after_tok_alt == Some(tok)
            || (params.stop_spec_on_partial_utf8 && self.vocab_lang.has_trailing_utf8(tok))
    }

    /// Evaluate a single token at `slot.n_past` with GPU vocab masking temporarily disabled,
    /// keeping `blk.40` MTP KV and `DFlash2` SWA KV contiguous across the 1-token CPU-masked
    /// UTF-8 continuation step, then restore `vocab_mask_active = restore_mask_active`.
    pub fn forward_single_unmasked_with_spec_refresh(
        &self,
        slot: &mut Slot,
        cur_tok: u32,
        want_mtp: bool,
        want_dflash: bool,
        restore_mask_active: bool,
    ) -> Vec<f32> {
        let ppn_devs = self.stream_gpu_list();
        let ppn_ctx = self.ppn_stream.as_ref().zip(ppn_devs.as_deref());
        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        let pos = slot.n_past;
        if ppn_ctx.is_none() && dual_ctx.is_none() && single_ctx.is_none() {
            self.set_slot_vocab_mask_active(slot.id, false);
            let lg = self.forward_token(slot, cur_tok, pos);
            slot.tokens.push(cur_tok);
            slot.n_past = pos + 1;
            self.set_slot_vocab_mask_active(slot.id, restore_mask_active);
            return lg;
        }
        let d = self.cfg.n_embd;
        let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
        let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
        let mut cur_emb = vec![0.0f32; d];
        self.embed_row(cur_tok, &mut cur_emb);
        slot.ple_token_hist.push(cur_tok);
        let mut cur_ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
        if has_ple {
            self.gather_ple_row(&slot.ple_token_hist, &mut cur_ple);
        }

        let _dual_guard = if dual_ctx.is_some() || ppn_ctx.is_some() {
            Some(self.dual_step_mu.lock().unwrap())
        } else {
            None
        };
        let step_guard = if dual_ctx.is_none() && ppn_ctx.is_none() {
            single_ctx.map(|(p, _)| p.lock_decode_step())
        } else {
            None
        };
        self.set_slot_vocab_mask_active(slot.id, false);

        if want_mtp && pos > 0 {
            let mut r_embs = Vec::new();
            let mut r_h_idx = Vec::new();
            let r_pos0 = slot.pending_mtp_refresh.first().map(|x| x.2).unwrap_or(0);
            for &(rtok, rh_idx, _rpos) in &slot.pending_mtp_refresh {
                let mut re = vec![0.0f32; d];
                self.embed_row(rtok, &mut re);
                r_embs.extend_from_slice(&re);
                r_h_idx.push(rh_idx);
            }
            slot.pending_mtp_refresh.clear();
            let _ = if let Some((ppn, devs)) = ppn_ctx {
                ppn.mtp_refresh_and_draft(devs, slot.id, &r_embs, &r_h_idx, r_pos0, &cur_emb, pos - 1, 1, || {})
            } else if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.mtp_refresh_and_draft(dev0, dev1, slot.id, &r_embs, &r_h_idx, r_pos0, &cur_emb, pos - 1, 1, || {})
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.mtp_refresh_and_draft(rocm, &self.cfg, slot.id, &r_embs, &r_h_idx, r_pos0, &cur_emb, pos - 1, 1, || {})
            } else {
                Ok((Vec::new(), 0.0, 0.0))
            };
        } else {
            slot.pending_mtp_refresh.clear();
        }

        let auto_mtp_snap = self.dense_auto_mtp.read().ok().and_then(|g| g.clone());
        if let Some(ref st) = auto_mtp_snap {
            if let Some(ref gm) = st.gpu {
                if pos > 0 {
                    let prev_stashed = st.stashed_tap_pos.lock().unwrap().remove(&slot.id);
                    if prev_stashed == Some(pos - 1) {
                        let t_single = single_ctx;
                        let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));
                        gm.restore_stashed_tap_row0(t_single, t_dual, slot.id);
                        let _ = gm.inject_only(t_single, t_dual, slot.id, pos - 1, &cur_emb);
                    }
                }
                if let Ok(mut pg) = st.pending.lock() {
                    pg.remove(&slot.id);
                }
            }
        }

        let trunk_res = if let Some((ppn, devs)) = ppn_ctx {
            ppn.forward_trunk_batch(
                devs, slot.id, pos, 1, &cur_emb, &cur_ple,
                -1, -1, false, LogitMode::Full, true, false, true,
            )
        } else if let Some((dual, (dev0, dev1))) = dual_ctx {
            dual.forward_trunk_batch(
                dev0, dev1, slot.id, pos, 1, &cur_emb, &cur_ple,
                -1, -1, false, LogitMode::Full, true, false, true,
            )
        } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
            sg.forward_trunk_batch(
                rocm, &self.cfg, slot.id, pos, 1, &cur_emb, &cur_ple,
                -1, -1, false, LogitMode::Full, true, false, true,
            )
        } else {
            Err("gpu_stream unavailable".to_string())
        };
        let logits = match trunk_res {
            Ok(out) => {
                if want_dflash {
                    if let Some(df) = &self.dflash {
                        let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));
                        let _ = df.inject_kv(single_ctx, t_dual, slot.id, pos, 1);
                    }
                }
                if let Some(ref st) = auto_mtp_snap {
                    if let Some(ref gm) = st.gpu {
                        let t_single = single_ctx;
                        let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));
                        gm.stash_tap_row(t_single, t_dual, slot.id, 0);
                        st.stashed_tap_pos.lock().unwrap().insert(slot.id, pos);
                    }
                }
                slot.tokens.push(cur_tok);
                slot.n_past = pos + 1;
                out.logits
            }
            Err(_) => {
                slot.ple_token_hist.pop();
                vec![0.0f32; self.cfg.vocab_size]
            }
        };
        self.set_slot_vocab_mask_active(slot.id, restore_mask_active);
        drop(step_guard);
        drop(_dual_guard);
        logits
    }

    pub fn set_slot_vocab_mask_active(&self, slot_id: usize, active: bool) {
        if let Some(ppn) = &self.ppn_stream {
            ppn.set_slot_vocab_mask_active(slot_id, active);
        } else if let Some(dual) = &self.dual_stream {
            dual.set_slot_vocab_mask_active(slot_id, active);
        } else if let Some(plan) = &self.gpu_stream {
            plan.set_slot_vocab_mask_active(slot_id, active);
        }
    }

    pub fn sync_gpu_slot_after_acquire(&self, slot: &Slot, reuse_n: usize) {
        if reuse_n == 0 {
            self.clear_auto_mtp_slot(slot.id);
        }
        if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
            if reuse_n == 0 {
                ppn.reset_slot_state(&devs, slot.id);
                ppn.on_slot_acquired(slot.id, 0);
            } else if slot.has_recurrent {
                ppn.restore_slot_recurrent_from_host(&devs, slot);
            }
        } else if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            if reuse_n == 0 {
                dual.reset_slot_state(dev0, dev1, slot.id);
                dual.on_slot_acquired(slot.id, 0);
                if let Some(df) = &self.dflash {
                    df.reset_slot_state(dev0, Some(dev1), slot.id);
                }
            } else if slot.has_recurrent {
                dual.restore_slot_recurrent_from_host(dev0, dev1, slot);
            }
        } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            if reuse_n == 0 {
                plan.reset_slot_state(rocm, slot.id);
                plan.on_slot_acquired(slot.id, 0);
                if let Some(df) = &self.dflash {
                    df.reset_slot_state(rocm, None, slot.id);
                }
            } else if slot.has_recurrent {
                plan.restore_slot_recurrent_from_host(rocm, slot);
            }
        }
        if reuse_n == 0 {
            self.clear_auto_mtp_slot(slot.id);
        } else if let Ok(g) = self.dense_auto_mtp.read() {
            if let Some(ref st) = *g {
                if let Ok(mut pg) = st.pending.lock() {
                    pg.remove(&slot.id);
                }
                if let Ok(mut sg) = st.stashed_tap_pos.lock() {
                    sg.remove(&slot.id);
                }
            }
        }
    }

    /// Post-acquire GPU sync for a forked slot: recurrent state was copied
    /// from the donor checkpoint on the CPU side and must be uploaded; the
    /// DFlash draft ring still holds the target slot's previous occupant for
    /// the shared prefix (prefill inject only covers the eval suffix), so
    /// mirror the donor's ring segment into it, or zero it when that segment
    /// was already overwritten in the donor ring. `reuse_n` is the effective
    /// reuse after any GPU page-share shrink, which may be below `fork.reuse`.
    pub fn sync_gpu_slot_after_fork(&self, slot: &Slot, fork: crate::kv_cache::ForkInfo, reuse_n: usize) {
        if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            if slot.has_recurrent {
                dual.restore_slot_recurrent_from_host(dev0, dev1, slot);
            }
            if let Some(df) = &self.dflash {
                df.fork_slot_ring(dev0, Some(dev1), fork.donor, slot.id, reuse_n, fork.donor_n_past);
            }
        } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            if slot.has_recurrent {
                plan.restore_slot_recurrent_from_host(rocm, slot);
            }
            if let Some(df) = &self.dflash {
                df.fork_slot_ring(rocm, None, fork.donor, slot.id, reuse_n, fork.donor_n_past);
            }
        }
    }

    pub fn save_slot_checkpoint_gpu(&self, slot: &mut Slot) {
        if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
            ppn.save_slot_recurrent_to_host(&devs, slot);
        } else if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            dual.save_slot_recurrent_to_host(dev0, dev1, slot);
        } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            plan.save_slot_recurrent_to_host(rocm, slot);
        }
        slot.save_checkpoint();
    }

    pub fn save_prefill_checkpoint_from_mapped(&self, slot: &mut Slot) {
        if let Some(ppn) = &self.ppn_stream {
            ppn.take_prefill_snap_to_slot(slot);
        } else if let Some(dual) = &self.dual_stream {
            dual.take_prefill_snap_to_slot(slot);
        } else if let Some(plan) = &self.gpu_stream {
            plan.take_prefill_snap_to_slot(slot);
        }
    }

    #[allow(dead_code)]
    pub fn eval_tokens_prefill(
        &self,
        slot: &mut Slot,
        tokens: &[u32],
        want_logits: bool,
        want_mtp: bool,
    ) -> (Option<u32>, Vec<f32>) {
        let (id, _topk, logits) = self.eval_tokens_prefill_with_params(slot, tokens, None, want_logits, want_mtp);
        (id, logits)
    }

    /// Fast GPU-resident batched prefill (populates `blk.40` MTP KV + QSA cache across prompt
    /// positions `reuse .. N - 1` when `want_mtp`, dequantizes embeddings + PLE rows in parallel
    /// across CPU worker threads, and returns on-GPU argmax or Top-K when eligible).
    pub fn eval_tokens_prefill_with_params(
        &self,
        slot: &mut Slot,
        tokens: &[u32],
        params: Option<&crate::sampler::SamplingParams>,
        want_logits: bool,
        want_mtp: bool,
    ) -> (Option<u32>, Vec<(u32, f32)>, Vec<f32>) {
        if tokens.is_empty() {
            return (None, Vec::new(), vec![0.0f32; self.cfg.vocab_size]);
        }
        let has_ppn = self.ppn_stream.is_some() && self.stream_gpu_list().is_some();
        let has_dual = self.dual_stream.is_some() && self.stream_gpu_pair().is_some();
        let has_single = self.gpu_stream.is_some() && self.stream_gpu().is_some();
        if has_ppn || has_dual || has_single {
            if let Some(ppn) = &self.ppn_stream {
                ppn.clear_prefill_snap(slot.id);
            } else if let Some(dual) = &self.dual_stream {
                dual.clear_prefill_snap(slot.id);
            } else if let Some(plan) = &self.gpu_stream {
                plan.clear_prefill_snap(slot.id);
            }
            let d = self.cfg.n_embd;
            let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
            let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
            let swa_lim = if let Some(ppn) = &self.ppn_stream {
                ppn.min_swa_chunk_limit()
            } else if let Some(dual) = &self.dual_stream {
                dual.min_swa_chunk_limit()
            } else if let Some(plan) = &self.gpu_stream {
                plan.min_swa_chunk_limit()
            } else {
                MAX_BATCH
            };
            let max_chunk = std::env::var("FERRUM_PREFILL_CHUNK")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&c| (1..=MAX_BATCH).contains(&c))
                .unwrap_or(MAX_BATCH)
                .min(swa_lim);
            let prof_on = std::env::var("FERRUM_PROFILE").map(|v| v == "1").unwrap_or(false);
            let t_prefill0 = std::time::Instant::now();
            let mut offset = 0usize;
            while offset < tokens.len() && slot.n_past < slot.n_ctx {
                if offset > 0 {
                    if let Some(ppn) = &self.ppn_stream {
                        ppn.yield_to_decode_waiters();
                    } else if let Some(dual) = &self.dual_stream {
                        dual.yield_to_decode_waiters();
                    } else if let Some(plan) = &self.gpu_stream {
                        plan.yield_to_decode_waiters();
                    }
                }
                let remain_ctx = slot.n_ctx - slot.n_past;
                let chunk = (tokens.len() - offset).min(max_chunk).min(remain_ctx);
                let is_last = offset + chunk == tokens.len() || slot.n_past + chunk >= slot.n_ctx;
                let next_is_single_tail = !is_last && (offset + chunk + 1 == tokens.len() || slot.n_past + chunk + 1 >= slot.n_ctx);
                let crosses_milestone = !is_last && slot.has_recurrent && crate::kv_cache::crosses_checkpoint_stride(slot.n_past, slot.n_past + chunk);
                let pos0 = slot.n_past;

                let t0 = std::time::Instant::now();
                let chunk_toks = &tokens[offset..offset + chunk];
                let hist_base = slot.ple_token_hist.len();
                let tok_base = slot.tokens.len();
                slot.ple_token_hist.extend_from_slice(chunk_toks);
                slot.tokens.extend_from_slice(chunk_toks);
                let mut emb_batch = vec![0.0f32; chunk * d];
                let mut ple_batch = if has_ple { vec![0.0f32; chunk * ple_in_dim] } else { Vec::new() };
                let n_workers = if chunk >= 32 {
                    self.engine.cpu.num_threads().min(8).min((chunk + 15) / 16)
                } else {
                    1
                };
                if n_workers > 1 {
                    let ple_hist: &[u32] = &slot.ple_token_hist;
                    let per_w = (chunk + n_workers - 1) / n_workers;
                    std::thread::scope(|s| {
                        let mut emb_rest = emb_batch.as_mut_slice();
                        let mut ple_rest = ple_batch.as_mut_slice();
                        let mut start_b = 0usize;
                        while start_b < chunk {
                            let cnt = (chunk - start_b).min(per_w);
                            let (e_part, e_rem) = emb_rest.split_at_mut(cnt * d);
                            emb_rest = e_rem;
                            let p_part = if has_ple {
                                let (pp, pr) = ple_rest.split_at_mut(cnt * ple_in_dim);
                                ple_rest = pr;
                                pp
                            } else {
                                &mut [][..]
                            };
                            let b0 = start_b;
                            s.spawn(move || {
                                for i in 0..cnt {
                                    let b = b0 + i;
                                    self.embed_row(chunk_toks[b], &mut e_part[i * d..(i + 1) * d]);
                                    if has_ple {
                                        self.gather_ple_row(
                                            &ple_hist[..hist_base + b + 1],
                                            &mut p_part[i * ple_in_dim..(i + 1) * ple_in_dim],
                                        );
                                    }
                                }
                            });
                            start_b += cnt;
                        }
                    });
                } else {
                    let ple_hist: &[u32] = &slot.ple_token_hist;
                    for b in 0..chunk {
                        self.embed_row(chunk_toks[b], &mut emb_batch[b * d..(b + 1) * d]);
                        if has_ple {
                            self.gather_ple_row(
                                &ple_hist[..hist_base + b + 1],
                                &mut ple_batch[b * ple_in_dim..(b + 1) * ple_in_dim],
                            );
                        }
                    }
                }
                let emb_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let has_next_tok = !is_last && offset + chunk < tokens.len();
                let do_mtp_chunk = want_mtp && self.cfg.n_nextn_layers > 0 && (if has_next_tok { chunk >= 1 } else { chunk >= 2 });
                let final_end_pos = slot.n_past + (tokens.len() - offset);
                let skip_clean_dense_dflash = params
                    .map(|p| p.spec_n_max_override == Some(0))
                    .unwrap_or(false);
                let do_dflash_chunk = !skip_clean_dense_dflash
                    && self
                        .dflash
                        .as_ref()
                        .map(|df| pos0 + chunk > final_end_pos.saturating_sub(df.swa_win()))
                        .unwrap_or(false);
                let auto_mtp_snap = self.dense_auto_mtp.read().ok().and_then(|g| g.clone());
                let do_auto_mtp_last_tap = is_last
                    && chunk >= 1
                    && auto_mtp_snap.as_ref().map(|s| s.gpu.is_some()).unwrap_or(false);
                let do_auto_mtp_chunk = auto_mtp_snap
                    .as_ref()
                    .filter(|st| st.gpu.is_some())
                    .map(|st| {
                        pos0 + chunk > final_end_pos.saturating_sub(st.cfg.sliding_window)
                            && (if has_next_tok { chunk >= 1 } else { chunk >= 2 })
                    })
                    .unwrap_or(false);
                let snap0_b = if slot.has_recurrent {
                    if is_last && chunk >= 2 {
                        (chunk - 2) as i32
                    } else if next_is_single_tail || crosses_milestone {
                        (chunk - 1) as i32
                    } else {
                        -1
                    }
                } else {
                    -1
                };
                let logit_mode = if !is_last {
                    LogitMode::None
                } else if !want_logits {
                    LogitMode::Argmax
                } else if let Some(sp) = params.filter(|p| p.can_use_gpu_topk(MAX_GPU_TOPK)) {
                    LogitMode::TopK(sp.top_k)
                } else {
                    LogitMode::Full
                };
                let t1 = std::time::Instant::now();
                let trunk_ms: f64;
                let mtp_kv_ms: f64;
                let trunk_out = if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
                    let _dg = if snap0_b >= 0 { Some(self.dual_step_mu.lock().unwrap()) } else { None };
                    let res = if chunk >= 128 && !do_dflash_chunk {
                        ppn.forward_prefill_pipelined(
                            &devs, slot.id, pos0, chunk,
                            &emb_batch, &ple_batch, snap0_b, snap0_b >= 0,
                            logit_mode, true, do_mtp_chunk, is_last || snap0_b >= 0,
                        )
                    } else {
                        ppn.forward_trunk_batch(
                            &devs, slot.id, pos0, chunk,
                            &emb_batch, &ple_batch, snap0_b, -1, snap0_b >= 0,
                            logit_mode, true, do_mtp_chunk, is_last || snap0_b >= 0,
                        )
                    };
                    let out = match res {
                        Ok(o) => o,
                        Err(e) => {
                            drop(_dg);
                            slot.ple_token_hist.truncate(hist_base);
                            slot.tokens.truncate(tok_base);
                            eprintln!("ferrum-ppn-stream prefill error: {}", e);
                            return (None, Vec::new(), vec![0.0f32; self.cfg.vocab_size]);
                        }
                    };
                    trunk_ms = t1.elapsed().as_secs_f64() * 1000.0;
                    let t2 = std::time::Instant::now();
                    if do_mtp_chunk {
                        if has_next_tok {
                            let mut mtp_embs = Vec::with_capacity(chunk * d);
                            mtp_embs.extend_from_slice(&emb_batch[d..chunk * d]);
                            let mut next_e = vec![0.0f32; d];
                            self.embed_row(tokens[offset + chunk], &mut next_e);
                            mtp_embs.extend_from_slice(&next_e);
                            let _ = ppn.mtp_prefill_kv(&devs, slot.id, &mtp_embs, pos0, chunk);
                        } else {
                            let _ = ppn.mtp_prefill_kv(&devs, slot.id, &emb_batch[d..chunk * d], pos0, chunk - 1);
                        }
                    }
                    drop(_dg);
                    if !is_last && snap0_b >= 0 {
                        ppn.take_prefill_snap_to_slot(slot);
                    }
                    mtp_kv_ms = t2.elapsed().as_secs_f64() * 1000.0;
                    out
                } else if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
                    let _dg = if snap0_b >= 0 || do_dflash_chunk || do_auto_mtp_chunk || do_auto_mtp_last_tap {
                        Some(self.dual_step_mu.lock().unwrap())
                    } else {
                        None
                    };
                    let res = if chunk >= 128 && !do_dflash_chunk && !do_auto_mtp_chunk && !do_auto_mtp_last_tap {
                        dual.forward_prefill_pipelined(
                            dev0, dev1, slot.id, pos0, chunk,
                            &emb_batch, &ple_batch, snap0_b, snap0_b >= 0,
                            logit_mode, true, do_mtp_chunk, is_last || snap0_b >= 0,
                        )
                    } else {
                        dual.forward_trunk_batch(
                            dev0, dev1, slot.id, pos0, chunk,
                            &emb_batch, &ple_batch, snap0_b, -1, snap0_b >= 0,
                            logit_mode, true, do_mtp_chunk, is_last || snap0_b >= 0,
                        )
                    };
                    let out = match res {
                        Ok(o) => o,
                        Err(e) => {
                            drop(_dg);
                            slot.ple_token_hist.truncate(hist_base);
                            slot.tokens.truncate(tok_base);
                            eprintln!("ferrum-dual-stream prefill error: {}", e);
                            return (None, Vec::new(), vec![0.0f32; self.cfg.vocab_size]);
                        }
                    };
                    trunk_ms = t1.elapsed().as_secs_f64() * 1000.0;
                    let t2 = std::time::Instant::now();
                    if do_mtp_chunk {
                        if has_next_tok {
                            let mut mtp_embs = Vec::with_capacity(chunk * d);
                            mtp_embs.extend_from_slice(&emb_batch[d..chunk * d]);
                            let mut next_e = vec![0.0f32; d];
                            self.embed_row(tokens[offset + chunk], &mut next_e);
                            mtp_embs.extend_from_slice(&next_e);
                            let _ = dual.mtp_prefill_kv(dev0, dev1, slot.id, &mtp_embs, pos0, chunk);
                        } else {
                            let mtp_embs = &emb_batch[d..chunk * d];
                            let _ = dual.mtp_prefill_kv(dev0, dev1, slot.id, mtp_embs, pos0, chunk - 1);
                        }
                    }
                    if do_dflash_chunk {
                        if let Some(df) = &self.dflash {
                            if let Err(e) = df.inject_kv(None, Some((dual, dev0, dev1)), slot.id, pos0, chunk) {
                                eprintln!("ferrum-dflash2 prefill inject error: {}", e);
                            }
                        }
                    }
                    if do_auto_mtp_chunk || do_auto_mtp_last_tap {
                        if let Some(ref st) = auto_mtp_snap {
                            if let Some(ref gm) = st.gpu {
                                if do_auto_mtp_chunk {
                                    let n_inj = if has_next_tok { chunk } else { chunk - 1 };
                                    let mut amtp_embs = Vec::with_capacity(n_inj * d);
                                    amtp_embs.extend_from_slice(&emb_batch[d..chunk * d]);
                                    if has_next_tok {
                                        let mut ne = vec![0.0f32; d];
                                        self.embed_row(tokens[offset + chunk], &mut ne);
                                        amtp_embs.extend_from_slice(&ne);
                                    }
                                    if let Err(e) = gm.inject_only(None, Some((dual, dev0, dev1)), slot.id, pos0, &amtp_embs) {
                                        eprintln!("ferrum auto-mtp prefill inject error: {}", e);
                                    }
                                }
                                if do_auto_mtp_last_tap {
                                    gm.stash_tap_row(None, Some((dual, dev0, dev1)), slot.id, chunk - 1);
                                    st.stashed_tap_pos.lock().unwrap().insert(slot.id, pos0 + chunk - 1);
                                }
                                if let Ok(mut pg) = st.pending.lock() {
                                    pg.remove(&slot.id);
                                }
                            }
                        }
                    }
                    drop(_dg);
                    if !is_last && snap0_b >= 0 {
                        dual.take_prefill_snap_to_slot(slot);
                    }
                    mtp_kv_ms = t2.elapsed().as_secs_f64() * 1000.0;
                    out
                } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
                    let prefill_guard = plan.lock_prefill_chunk();
                    let res = prefill_guard.forward_trunk_batch(
                        rocm, &self.cfg, slot.id, pos0, chunk,
                        &emb_batch, &ple_batch, snap0_b, -1, snap0_b >= 0,
                        logit_mode, true, do_mtp_chunk, is_last || snap0_b >= 0,
                    );
                    let out = match res {
                        Ok(o) => o,
                        Err(e) => {
                            drop(prefill_guard);
                            slot.ple_token_hist.truncate(hist_base);
                            slot.tokens.truncate(tok_base);
                            eprintln!("ferrum-gpu-stream prefill error: {}", e);
                            return (None, Vec::new(), vec![0.0f32; self.cfg.vocab_size]);
                        }
                    };
                    trunk_ms = t1.elapsed().as_secs_f64() * 1000.0;
                    let t2 = std::time::Instant::now();
                    if do_mtp_chunk {
                        if has_next_tok {
                            let mut mtp_embs = Vec::with_capacity(chunk * d);
                            mtp_embs.extend_from_slice(&emb_batch[d..chunk * d]);
                            let mut next_e = vec![0.0f32; d];
                            self.embed_row(tokens[offset + chunk], &mut next_e);
                            mtp_embs.extend_from_slice(&next_e);
                            let _ = prefill_guard.mtp_prefill_kv(rocm, &self.cfg, slot.id, &mtp_embs, pos0, chunk);
                        } else {
                            let mtp_embs = &emb_batch[d..chunk * d];
                            let _ = prefill_guard.mtp_prefill_kv(rocm, &self.cfg, slot.id, mtp_embs, pos0, chunk - 1);
                        }
                    }
                    if do_dflash_chunk {
                        if let Some(df) = &self.dflash {
                            if let Err(e) = df.inject_kv(Some((plan, rocm)), None, slot.id, pos0, chunk) {
                                eprintln!("ferrum-dflash2 prefill inject error: {}", e);
                            }
                        }
                    }
                    if do_auto_mtp_chunk || do_auto_mtp_last_tap {
                        if let Some(ref st) = auto_mtp_snap {
                            if let Some(ref gm) = st.gpu {
                                if do_auto_mtp_chunk {
                                    let n_inj = if has_next_tok { chunk } else { chunk - 1 };
                                    let mut amtp_embs = Vec::with_capacity(n_inj * d);
                                    amtp_embs.extend_from_slice(&emb_batch[d..chunk * d]);
                                    if has_next_tok {
                                        let mut ne = vec![0.0f32; d];
                                        self.embed_row(tokens[offset + chunk], &mut ne);
                                        amtp_embs.extend_from_slice(&ne);
                                    }
                                    if let Err(e) = gm.inject_only(Some((plan, rocm)), None, slot.id, pos0, &amtp_embs) {
                                        eprintln!("ferrum auto-mtp prefill inject error: {}", e);
                                    }
                                }
                                if do_auto_mtp_last_tap {
                                    gm.stash_tap_row(Some((plan, rocm)), None, slot.id, chunk - 1);
                                    st.stashed_tap_pos.lock().unwrap().insert(slot.id, pos0 + chunk - 1);
                                }
                                if let Ok(mut pg) = st.pending.lock() {
                                    pg.remove(&slot.id);
                                }
                            }
                        }
                    }
                    drop(prefill_guard);
                    if !is_last && snap0_b >= 0 {
                        plan.take_prefill_snap_to_slot(slot);
                    }
                    mtp_kv_ms = t2.elapsed().as_secs_f64() * 1000.0;
                    out
                } else {
                    slot.ple_token_hist.truncate(hist_base);
                    slot.tokens.truncate(tok_base);
                    return (None, Vec::new(), vec![0.0f32; self.cfg.vocab_size]);
                };
                if prof_on {
                    eprintln!("ferrum-prefill pos0={} chunk={} last={} emb={:.2}ms trunk={:.2}ms mtp_kv={:.2}ms", pos0, chunk, is_last, emb_ms, trunk_ms, mtp_kv_ms);
                }
                slot.n_past += chunk;
                offset += chunk;
                // RAM milestone snapshot: a release-time snapshot can only
                // restore near its full length (SWA ring rewind limit), so
                // checkpoint every 2048 tokens during prefill to cover
                // prompts that diverge mid-prefix. No-op when RAM cache is
                // disabled or the arch is recurrent (guarded inside).
                if !is_last && self.opts.kv_ram_cache_mb > 0 && !slot.has_recurrent {
                    let stride = std::env::var("FERRUM_RAM_SNAPSHOT_STRIDE")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                        .unwrap_or(2048);
                    if stride > 0 && pos0 / stride < slot.n_past / stride {
                        self.ram_snapshot_slot(slot);
                    }
                }
                if let Some(live) = &slot.live {
                    let proc_tok = (slot.n_prompt_tokens_cache + offset).min(slot.n_prompt_tokens.max(slot.n_past));
                    let elapsed_s = t_prefill0.elapsed().as_secs_f64();
                    live.n_prompt_tokens_processed.store(proc_tok as u64, std::sync::atomic::Ordering::Relaxed);
                    live.n_past.store(slot.n_past as u64, std::sync::atomic::Ordering::Relaxed);
                    if elapsed_s >= 1e-3 {
                        crate::kv_cache::SlotLive::set_f64(&live.pp_tps_bits, offset as f64 / elapsed_s);
                        crate::kv_cache::SlotLive::set_f64(&live.prompt_ms_bits, elapsed_s * 1000.0);
                    }
                }
                if is_last {
                    if self.opts.auto_mtp || self.has_dense_auto_mtp() {
                        self.suffix_drafter.ingest_sync(slot.id, &slot.tokens);
                    }
                    let first_id = trunk_out.argmax_ids.first().copied();
                    let first_topk = trunk_out.topk.into_iter().next().unwrap_or_default();
                    return (first_id, first_topk, trunk_out.logits);
                }
            }
            return (None, Vec::new(), vec![0.0f32; self.cfg.vocab_size]);
        }
        let logits = self.eval_tokens(slot, tokens);
        let argmax = if want_logits {
            None
        } else {
            logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i as u32)
        };
        (argmax, Vec::new(), logits)
    }

    /// Marginal verify-position cost for the adaptive draft budget:
    /// env override, else derived from the mapped-MoE byte fraction.
    fn spec_cost_alpha(&self) -> f32 {
        if let Some(a) = crate::spec_adapt::spec_cost_alpha_env() {
            return a;
        }
        let frac = if let Some(plan) = &self.gpu_stream {
            plan.moe_mapped_frac()
        } else if let Some(dual) = &self.dual_stream {
            dual.moe_mapped_frac()
        } else if let Some(ppn) = &self.ppn_stream {
            ppn.moe_mapped_frac()
        } else {
            0.0
        };
        crate::spec_adapt::alpha_for_mapped_frac(frac)
    }

    /// True draft-then-verify batched MTP decode cycle on `GpuStreamPlan`!
    /// Returns `(drafts_proposed, accepted_tokens)` where `accepted_tokens` has length `1..=1+n_draft`:
    /// - For greedy (`need_logits == false`): 20-byte on-GPU argmax fast path (zero logit D2H!).
    /// - Returns `Ok((draft_proposed, draft_accepted, emitted_ids))` where the caller should emit
    ///   all `emitted_ids` except keeping the last one as next cycle's `cur_tok` (or stop at EOS).
    #[allow(dead_code)]
    pub fn gpu_mtp_step(
        &self,
        slot: &mut Slot,
        cur_tok: u32,
        n_draft: usize,
    ) -> Result<(usize, usize, Vec<u32>), String> {
        let mut greedy = crate::sampler::SamplingParams::default();
        greedy.temperature = 0.0;
        let mut sampler = crate::sampler::Sampler::new(1);
        self.gpu_mtp_step_with_sampler(slot, cur_tok, n_draft, &mut sampler, &[], &greedy)
    }

    /// True draft-then-verify batched MTP decode cycle on `GpuStreamPlan` supporting BOTH:
    /// - greedy (`params.temperature <= 1e-5`): 12-byte on-GPU argmax fast path (zero logit D2H)
    /// - stochastic (`params.temperature > 1e-5`): exact lossless Leviathan et al. (2023)
    ///   speculative verification against the target `top_k`/`top_p`/`min_p`/`temp` distribution.
    pub fn gpu_mtp_step_with_sampler(
        &self,
        slot: &mut Slot,
        cur_tok: u32,
        n_draft: usize,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        params: &crate::sampler::SamplingParams,
    ) -> Result<(usize, usize, Vec<u32>), String> {
        let ppn_devs = self.stream_gpu_list();
        let ppn_ctx = self.ppn_stream.as_ref().zip(ppn_devs.as_deref());
        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        if ppn_ctx.is_none() && dual_ctx.is_none() && single_ctx.is_none() {
            return Err("gpu_stream unavailable".to_string());
        }
        let d = self.cfg.n_embd;
        let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
        let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
        let pos = slot.n_past;
        if pos == 0 || pos >= slot.n_ctx {
            return Err("invalid slot pos for mtp step".to_string());
        }
        let max_draft = if let Some((ppn, _)) = ppn_ctx {
            if ppn.can_draft3() { 3 } else { 2 }
        } else if let Some((dual, _)) = dual_ctx {
            if dual.can_draft3() { 3 } else { 2 }
        } else if single_ctx.map(|(p, _)| p.can_draft3()).unwrap_or(false) {
            3
        } else {
            2
        };
        let mut eff_draft = n_draft.min(max_draft).min(slot.n_ctx.saturating_sub(pos + 1));
        if crate::spec_adapt::spec_adapt_enabled() && eff_draft > 0 {
            eff_draft = slot
                .spec_adapt
                .choose(eff_draft, self.spec_cost_alpha());
        }

        // 1. Hold ONE atomic GPU step guard across draft -> trunk verify -> snap rollback so
        //    concurrent slots never interleave mid-step or starve decode behind prefill chunks!
        let _dual_guard = if dual_ctx.is_some() || ppn_ctx.is_some() {
            Some(self.dual_step_mu.lock().unwrap())
        } else {
            None
        };
        let step_guard = if dual_ctx.is_none() && ppn_ctx.is_none() {
            single_ctx.map(|(plan, _)| plan.lock_decode_step())
        } else {
            None
        };
        let mut cur_emb = vec![0.0f32; d];
        self.embed_row(cur_tok, &mut cur_emb);
        let (r_embs, r_h_idx, r_pos0) = if eff_draft > 0 {
            let mut r_embs = Vec::new();
            let mut r_h_idx = Vec::new();
            let r_pos0 = slot.pending_mtp_refresh.first().map(|x| x.2).unwrap_or(0);
            for &(rtok, rh_idx, _rpos) in &slot.pending_mtp_refresh {
                let mut re = vec![0.0f32; d];
                self.embed_row(rtok, &mut re);
                r_embs.extend_from_slice(&re);
                r_h_idx.push(rh_idx);
            }
            slot.pending_mtp_refresh.clear();
            (r_embs, r_h_idx, r_pos0)
        } else {
            (Vec::new(), Vec::new(), 0)
        };
        let base_hist_len = slot.ple_token_hist.len();
        slot.ple_token_hist.push(cur_tok);
        let mut cur_ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
        let ple_hist_for_overlap = &slot.ple_token_hist;
        let (mut drafts, mtp_d1_margin, mtp_d2_margin, d1_runner_up) = if eff_draft > 0 {
            let draft_res = if let Some((ppn, devs)) = ppn_ctx {
                ppn.mtp_refresh_and_draft_with_runner_up(
                    devs, slot.id,
                    &r_embs, &r_h_idx, r_pos0,
                    &cur_emb, pos - 1, eff_draft,
                    || {
                        if has_ple {
                            self.gather_ple_row(ple_hist_for_overlap, &mut cur_ple);
                        }
                    },
                )
            } else if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.mtp_refresh_and_draft_with_runner_up(
                    dev0, dev1, slot.id,
                    &r_embs, &r_h_idx, r_pos0,
                    &cur_emb, pos - 1, eff_draft,
                    || {
                        if has_ple {
                            self.gather_ple_row(ple_hist_for_overlap, &mut cur_ple);
                        }
                    },
                )
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.mtp_refresh_and_draft_with_runner_up(
                    rocm, &self.cfg, slot.id,
                    &r_embs, &r_h_idx, r_pos0,
                    &cur_emb, pos - 1, eff_draft,
                    || {
                        // Overlap `cur_tok` PLE lookup / prefetch on CPU while GPU executes `blk.40` MTP!
                        if has_ple {
                            self.gather_ple_row(ple_hist_for_overlap, &mut cur_ple);
                        }
                    },
                )
            } else {
                Ok((Vec::new(), 0.0, 0.0, None))
            };
            let (mut ds, d1_margin, d2_margin, d1_id2) = match draft_res {
                Ok(quad) => quad,
                Err(e) => {
                    drop(step_guard);
                    drop(_dual_guard);
                    slot.ple_token_hist.truncate(base_hist_len);
                    return Err(e);
                }
            };
            // Confidence-gated adaptive draft depth: when Draft 1 or Draft 2 has low logit margin
            // against competing vocab blocks, truncating before the 40-layer trunk avoids wasted
            // verification work with zero extra syncs.
            let (d2_min, d3_min) = if let Some((ppn, _)) = ppn_ctx {
                (ppn.mtp_d2_margin(), ppn.mtp_d3_margin())
            } else if let Some((dual, _)) = dual_ctx {
                (dual.mtp_d2_margin(), dual.mtp_d3_margin())
            } else if let Some((plan, _)) = single_ctx {
                (plan.mtp_d2_margin(), plan.mtp_d3_margin())
            } else {
                (0.0, 0.0)
            };
            if d2_min > 0.0 && !ds.is_empty() {
                let eff_d2_min = if slot.mtp_accept_ema < 0.42 { d2_min * 1.35 } else { d2_min };
                if ds.len() >= 2 && d1_margin < eff_d2_min {
                    ds.truncate(1);
                }
                if d1_margin < 0.12 && slot.mtp_accept_ema < 0.30 && params.temperature > 1e-5 {
                    ds.clear();
                }
            }
            if d3_min > 0.0 && ds.len() >= 3 {
                let eff_d3_min = if slot.mtp_accept_ema < 0.55 { d3_min * 1.25 } else { d3_min };
                if d2_margin < eff_d3_min {
                    ds.truncate(2);
                }
            }
            (ds, d1_margin, d2_margin, d1_id2)
        } else {
            if has_ple {
                self.gather_ple_row(ple_hist_for_overlap, &mut cur_ple);
            }
            (Vec::new(), 0.0, 0.0, None)
        };
        let _ = &mut drafts;

        // 2. Single batched trunk verification pass over [cur_tok, d1, (d2)] or Y-Tree B=4
        //    [0: cur_tok, 1: d1_a, 2: d2_aa, 3: d1_b]!
        let is_greedy = params.temperature <= 1e-5;
        let has_snap2 = if let Some((ppn, _)) = ppn_ctx {
            ppn.can_draft3()
        } else if let Some((dual, _)) = dual_ctx {
            dual.can_draft3()
        } else if let Some((plan, _)) = single_ctx {
            plan.can_draft3()
        } else {
            false
        };
        let ytree_max_margin = std::env::var("FERRUM_MTP_YTREE_MAX_MARGIN")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.05)
            .unwrap_or(2.40);
        let ytree_d1_b = if is_greedy
            && crate::gpu_stream::mtp_tree_enabled()
            && max_draft >= 3
            && has_snap2
            && self.cfg.arch.is_qwen4()
            && drafts.len() == 2
            && pos + 4 <= slot.n_ctx
            && (0.05..=ytree_max_margin).contains(&mtp_d1_margin)
        {
            d1_runner_up.filter(|&id| id != drafts[0] && (id as usize) < self.cfg.vocab_size)
        } else {
            None
        };
        let use_ytree = ytree_d1_b.is_some();
        let b_cnt = if use_ytree { 4 } else { 1 + drafts.len() };
        let mut emb_batch = vec![0.0f32; b_cnt * d];
        emb_batch[..d].copy_from_slice(&cur_emb);
        for (i, &dt) in drafts.iter().enumerate() {
            self.embed_row(dt, &mut emb_batch[(i + 1) * d..(i + 2) * d]);
        }
        let mut ple_batch = if has_ple { vec![0.0f32; b_cnt * ple_in_dim] } else { Vec::new() };
        if has_ple {
            ple_batch[..ple_in_dim].copy_from_slice(&cur_ple);
        }
        for (i, &dt) in drafts.iter().enumerate() {
            slot.ple_token_hist.push(dt);
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple_batch[(i + 1) * ple_in_dim..(i + 2) * ple_in_dim]);
            }
        }
        if let Some(d1_b) = ytree_d1_b {
            self.embed_row(d1_b, &mut emb_batch[3 * d..4 * d]);
            slot.ple_token_hist.truncate(base_hist_len + 1);
            slot.ple_token_hist.push(d1_b);
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple_batch[3 * ple_in_dim..4 * ple_in_dim]);
            }
        }
        let (snap0_b, snap1_b) = if b_cnt >= 3 {
            (0, 1)
        } else if b_cnt == 2 {
            (0, -1)
        } else {
            (-1, -1)
        };
        let tree_depths = if use_ytree { 0x1210u64 } else { 0u64 };
        let tree_anc = if use_ytree { 0x010fu64 } else { 0u64 };
        let logit_mode = if is_greedy {
            LogitMode::Argmax
        } else if params.can_use_gpu_topk(MAX_GPU_TOPK) {
            LogitMode::TopK(params.top_k)
        } else {
            LogitMode::Full
        };
        let trunk_res = if let Some((ppn, devs)) = ppn_ctx {
            ppn.forward_trunk_batch_tree(
                devs, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, snap0_b, snap1_b, false,
                logit_mode, false, b_cnt >= 2, true,
                tree_depths, tree_anc,
            )
        } else if let Some((dual, (dev0, dev1))) = dual_ctx {
            dual.forward_trunk_batch_tree(
                dev0, dev1, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, snap0_b, snap1_b, false,
                logit_mode, false, b_cnt >= 2, true,
                tree_depths, tree_anc,
            )
        } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
            sg.forward_trunk_batch_tree(
                rocm, &self.cfg, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, snap0_b, snap1_b, false,
                logit_mode, false, b_cnt >= 2, true,
                tree_depths, tree_anc,
            )
        } else {
            Err("gpu_stream unavailable".to_string())
        };
        let trunk_out = match trunk_res {
            Ok(o) => o,
            Err(e) => {
                drop(step_guard);
                drop(_dual_guard);
                slot.ple_token_hist.truncate(base_hist_len);
                return Err(e);
            }
        };

        // Helper closure for snap rollback + last_h update across dual vs single GPU.
        let rollback_to = |snap_idx: usize, batch_idx: usize| {
            if let Some((ppn, devs)) = ppn_ctx {
                ppn.restore_gpu_snap(devs, slot.id, snap_idx);
                ppn.set_last_h_from_batch(devs, slot.id, batch_idx);
            } else if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.restore_gpu_snap(dev0, dev1, slot.id, snap_idx);
                dual.set_last_h_from_batch(dev0, dev1, slot.id, batch_idx);
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.restore_gpu_snap(rocm, slot.id, snap_idx);
                sg.set_last_h_from_batch(rocm, slot.id, batch_idx);
            }
        };
        let compact_branch_b = || {
            if let Some((ppn, devs)) = ppn_ctx {
                ppn.set_last_h_from_batch(devs, slot.id, 3);
                ppn.compact_tree_kv_and_taps(devs, slot.id, pos, &[0, 3]);
            } else if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.set_last_h_from_batch(dev0, dev1, slot.id, 3);
                dual.compact_tree_kv_and_taps(dev0, dev1, slot.id, pos, &[0, 3]);
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.set_last_h_from_batch(rocm, slot.id, 3);
                sg.compact_tree_kv_and_taps(rocm, slot.id, pos, &[0, 3]);
            }
        };

        // 3. Verify drafts sequentially (or 4-case Y-Tree greedy verify with Branch-B rescue!)
        let draft_proposed = drafts.len();
        let mut accepted = 0usize;
        let mut out_toks = Vec::with_capacity(b_cnt);
        let mut keep_b = 1usize;
        let mut hit_stop_spec = false;
        if let Some(d1_b) = ytree_d1_b {
            let argmax_ids = &trunk_out.argmax_ids;
            let d1_a = drafts[0];
            let d2_aa = drafts[1];
            if argmax_ids[0] == d1_a {
                accepted = 1;
                out_toks.push(d1_a);
                if self.should_stop_spec_after(params, d1_a) {
                    rollback_to(0, 0);
                    hit_stop_spec = true;
                } else {
                    slot.pending_mtp_refresh.push((d1_a, 0, pos));
                    keep_b = 2;
                    if argmax_ids[1] == d2_aa {
                        accepted = 2;
                        out_toks.push(d2_aa);
                        if self.should_stop_spec_after(params, d2_aa) {
                            rollback_to(1, 1);
                            hit_stop_spec = true;
                        } else {
                            slot.pending_mtp_refresh.push((d2_aa, 1, pos + 1));
                            keep_b = 3;
                            // Live recurrent state was overwritten by b=3 (`[0, 3]`); restore snap_bufs[2] (`[0, 1, 2]`).
                            rollback_to(2, 2);
                            out_toks.push(argmax_ids[2]);
                        }
                    } else {
                        out_toks.push(argmax_ids[1]);
                        rollback_to(1, 1);
                    }
                }
            } else if argmax_ids[0] == d1_b {
                accepted = 1;
                out_toks.push(d1_b);
                if self.should_stop_spec_after(params, d1_b) {
                    rollback_to(0, 0);
                    hit_stop_spec = true;
                } else {
                    slot.pending_mtp_refresh.push((d1_b, 0, pos));
                    keep_b = 2;
                    compact_branch_b();
                    out_toks.push(argmax_ids[3]);
                }
            } else {
                out_toks.push(argmax_ids[0]);
                rollback_to(0, 0);
            }
            let _ = hit_stop_spec;
        } else if is_greedy {
            let argmax_ids = &trunk_out.argmax_ids;
            let mut di = 0usize;
            while di < drafts.len() {
                if argmax_ids[di] == drafts[di] {
                    accepted += 1;
                    out_toks.push(drafts[di]);
                    if self.should_stop_spec_after(params, drafts[di]) {
                        if b_cnt > di + 1 {
                            rollback_to(di, di);
                        }
                        hit_stop_spec = true;
                        break;
                    }
                    slot.pending_mtp_refresh.push((drafts[di], di, pos + di));
                    keep_b = di + 2;
                    di += 1;
                } else {
                    out_toks.push(argmax_ids[di]);
                    if b_cnt > di + 1 {
                        rollback_to(di, di);
                    }
                    break;
                }
            }
            if !hit_stop_spec && di == drafts.len() {
                out_toks.push(argmax_ids[di]);
            }
        } else if !trunk_out.topk.is_empty() {
            let tk_rows = &trunk_out.topk;
            let mut di = 0usize;
            while di < drafts.len() {
                let (ok, tok) = sampler.verify_or_sample_from_topk(&tk_rows[di], params, Some(drafts[di]));
                if ok {
                    accepted += 1;
                    out_toks.push(tok);
                    if self.should_stop_spec_after(params, tok) {
                        if b_cnt > di + 1 {
                            rollback_to(di, di);
                        }
                        hit_stop_spec = true;
                        break;
                    }
                    slot.pending_mtp_refresh.push((drafts[di], di, pos + di));
                    keep_b = di + 2;
                    di += 1;
                } else {
                    out_toks.push(tok);
                    if b_cnt > di + 1 {
                        rollback_to(di, di);
                    }
                    break;
                }
            }
            if !hit_stop_spec && di == drafts.len() {
                let (_, bonus) = sampler.verify_or_sample_from_topk(&tk_rows[di], params, None);
                out_toks.push(bonus);
            }
        } else {
            let logits_all = &trunk_out.logits;
            let vocab = self.cfg.vocab_size;
            let rp_active = (params.repeat_penalty - 1.0).abs() > 1e-5 && params.repeat_last_n > 0;
            let mut tmp_hist = if rp_active {
                let start = history.len().saturating_sub(params.repeat_last_n + 4);
                let mut v = history[start..].to_vec();
                if v.last().copied() != Some(cur_tok) {
                    v.push(cur_tok);
                }
                v
            } else {
                Vec::new()
            };
            let mut di = 0usize;
            while di < drafts.len() {
                let (ok, tok) = sampler.verify_or_sample_draft(
                    &logits_all[di * vocab..(di + 1) * vocab],
                    &tmp_hist,
                    params,
                    Some(drafts[di]),
                );
                if ok {
                    accepted += 1;
                    out_toks.push(tok);
                    if self.should_stop_spec_after(params, tok) {
                        if b_cnt > di + 1 {
                            rollback_to(di, di);
                        }
                        hit_stop_spec = true;
                        break;
                    }
                    if rp_active {
                        tmp_hist.push(tok);
                    }
                    slot.pending_mtp_refresh.push((drafts[di], di, pos + di));
                    keep_b = di + 2;
                    di += 1;
                } else {
                    out_toks.push(tok);
                    if b_cnt > di + 1 {
                        rollback_to(di, di);
                    }
                    break;
                }
            }
            if !hit_stop_spec && di == drafts.len() {
                let (_, bonus) = sampler.verify_or_sample_draft(
                    &logits_all[di * vocab..(di + 1) * vocab],
                    &tmp_hist,
                    params,
                    None,
                );
                out_toks.push(bonus);
            }
        }
        drop(step_guard);
        drop(_dual_guard);

        if draft_proposed > 0 {
            let step_acc = accepted as f32 / draft_proposed as f32;
            slot.mtp_accept_ema = 0.85 * slot.mtp_accept_ema + 0.15 * step_acc;
        }
        slot.spec_adapt.record(draft_proposed, accepted);
        if let Some(fw) = self.flywheel.get() {
            fw.record_spec_stats(draft_proposed, accepted, &out_toks);
            if draft_proposed > 0 && accepted < draft_proposed {
                let tail_start = slot.tokens.len().saturating_sub(32);
                fw.try_record_spec_mismatch(
                    slot.tokens[tail_start..].to_vec(),
                    cur_tok,
                    drafts.clone(),
                    out_toks.clone(),
                    accepted.min(255) as u8,
                    mtp_d1_margin,
                    mtp_d2_margin,
                );
            }
        }
        if let Some((plan, dev)) = single_ctx {
            plan.maybe_dump_expert_hist(dev);
        }

        slot.tokens.push(cur_tok);
        slot.tokens.extend_from_slice(&out_toks[..keep_b - 1]);
        slot.ple_token_hist.truncate(base_hist_len);
        slot.ple_token_hist.push(cur_tok);
        slot.ple_token_hist.extend_from_slice(&out_toks[..keep_b - 1]);
        slot.n_past = pos + keep_b;
        Ok((draft_proposed, accepted, out_toks))
    }

    /// Batched multi-slot speculative MTP decode + verification inside ONE atomic GPU step guard.
    /// Shares trunk & MTP weights across `K` heterogeneous-position requests while keeping per-slot
    /// DeltaNet/PLE snapshots strictly disjoint (zero extra VRAM bytes).
    pub fn gpu_mtp_multi_slot_step(
        &self,
        reqs: &mut [DynSpecSlotReq<'_>],
    ) -> Result<Vec<(usize, usize, Vec<u32>)>, String> {
        let k_cnt = reqs.len();
        if k_cnt == 0 {
            return Ok(Vec::new());
        }
        if k_cnt == 1 {
            let r = &mut reqs[0];
            if r.n_draft == 0 && !r.want_mtp_kv {
                let mut lm = if r.params.temperature <= 1e-5 && r.params.repeat_penalty <= 1.0001 {
                    LogitMode::Argmax
                } else if r.params.can_use_gpu_topk(MAX_GPU_TOPK) {
                    LogitMode::TopK(r.params.top_k.max(1).min(MAX_GPU_TOPK))
                } else {
                    LogitMode::Full
                };
                if r.params.temperature <= 1e-5 && r.params.repeat_penalty > 1.0001 {
                    lm = LogitMode::Full;
                }
                let out = self.forward_multi_slot_batch(&mut [&mut *r.slot], &[r.cur_tok], &[false], lm)?;
                let tok = if let Some(&id) = out.argmax_ids.first() {
                    id
                } else if let Some(tk) = out.topk.first() {
                    if r.params.temperature <= 1e-5 { tk[0].0 } else { r.sampler.sample_from_topk(tk, r.params) }
                } else {
                    let mut lg = out.logits;
                    r.sampler.sample(&mut lg, r.history, r.params)
                };
                return Ok(vec![(0, 0, vec![tok])]);
            }
            let one = self.gpu_mtp_step_with_sampler(
                r.slot, r.cur_tok, r.n_draft, r.sampler, r.history, r.params,
            )?;
            return Ok(vec![one]);
        }

        let ppn_devs = self.stream_gpu_list();
        let ppn_ctx = self.ppn_stream.as_ref().zip(ppn_devs.as_deref());
        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        if ppn_ctx.is_none() && dual_ctx.is_none() && single_ctx.is_none() {
            return Err("gpu_stream unavailable".to_string());
        }
        for r in reqs.iter() {
            if r.slot.n_past >= r.slot.n_ctx {
                return Err("invalid slot pos for multi-slot mtp step".to_string());
            }
        }
        let d = self.cfg.n_embd;
        let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
        let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
        let has_mtp = self.cfg.n_nextn_layers > 0 && self.cfg.arch.is_qwen4();
        let spec_on = dyn_batch_mtp_enabled();

        let _dual_guard = if dual_ctx.is_some() || ppn_ctx.is_some() {
            Some(self.dual_step_mu.lock().unwrap())
        } else {
            None
        };
        let step_guard = if dual_ctx.is_none() && ppn_ctx.is_none() {
            single_ctx.map(|(plan, _)| plan.lock_decode_step())
        } else {
            None
        };

        let n_snaps = if let Some((ppn, _)) = ppn_ctx {
            ppn.num_dev_snaps()
        } else if let Some((dual, _)) = dual_ctx {
            dual.num_dev_snaps()
        } else if let Some(sg) = step_guard.as_ref() {
            sg.num_dev_snaps()
        } else {
            0
        };

        // 1. Fair EMA-priority allocation of disjoint device snapshot slots (`0..n_snaps`).
        let mut alloc_draft = vec![0usize; k_cnt];
        let mut refresh_cur_kv_only = vec![false; k_cnt];
        let mut order: Vec<usize> = (0..k_cnt).collect();
        order.sort_by(|&a, &b| {
            reqs[b].slot.mtp_accept_ema
                .partial_cmp(&reqs[a].slot.mtp_accept_ema)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        let mut rem_snaps = n_snaps;
        let mut rem_rows = crate::gpu_stream::MAX_LOGIT_B.saturating_sub(k_cnt);
        if spec_on && has_mtp {
            for &idx in &order {
                let r = &reqs[idx];
                if r.n_draft >= 1 && r.want_mtp_kv && r.slot.n_past > 0 && r.slot.n_past + 2 <= r.slot.n_ctx && rem_snaps > 0 && rem_rows > 0 {
                    alloc_draft[idx] = 1;
                    rem_snaps -= 1;
                    rem_rows -= 1;
                }
            }
            for &idx in &order {
                let r = &reqs[idx];
                if alloc_draft[idx] == 1 && r.n_draft >= 2 && r.slot.n_past + 3 <= r.slot.n_ctx && rem_snaps > 0 && rem_rows > 0 {
                    alloc_draft[idx] = 2;
                    rem_snaps -= 1;
                    rem_rows -= 1;
                }
            }
        }
        let mut snap_indices = vec![-1i32; k_cnt];
        let mut next_snap = 0i32;
        for i in 0..k_cnt {
            if alloc_draft[i] > 0 {
                snap_indices[i] = next_snap;
                next_snap += alloc_draft[i] as i32;
            } else if has_mtp && reqs[i].want_mtp_kv && reqs[i].slot.n_past > 0 {
                refresh_cur_kv_only[i] = true;
            }
        }

        // 2. Stage embeddings, pending MTP refresh rows, and base PLE token rows.
        let mut positions = Vec::with_capacity(k_cnt);
        let mut slot_ids = Vec::with_capacity(k_cnt);
        let mut base_hist_lens = Vec::with_capacity(k_cnt);
        let mut cur_embs: Vec<Vec<f32>> = Vec::with_capacity(k_cnt);
        let mut cur_ples: Vec<Vec<f32>> = Vec::with_capacity(k_cnt);
        let mut r_embs_all: Vec<Vec<f32>> = Vec::with_capacity(k_cnt);
        let mut r_h_idx_all: Vec<Vec<usize>> = Vec::with_capacity(k_cnt);
        let mut r_pos0_all: Vec<usize> = Vec::with_capacity(k_cnt);
        for (i, r) in reqs.iter_mut().enumerate() {
            positions.push(r.slot.n_past);
            slot_ids.push(r.slot.id);
            let mut ce = vec![0.0f32; d];
            self.embed_row(r.cur_tok, &mut ce);
            cur_embs.push(ce);
            let mut re_v = Vec::new();
            let mut rh_v = Vec::new();
            let rp0 = r.slot.pending_mtp_refresh.first().map(|x| x.2).unwrap_or(0);
            if has_mtp && (alloc_draft[i] > 0 || refresh_cur_kv_only[i]) {
                for &(rtok, rh_idx, _rpos) in &r.slot.pending_mtp_refresh {
                    let mut re = vec![0.0f32; d];
                    self.embed_row(rtok, &mut re);
                    re_v.extend_from_slice(&re);
                    rh_v.push(rh_idx);
                }
            }
            r.slot.pending_mtp_refresh.clear();
            r_embs_all.push(re_v);
            r_h_idx_all.push(rh_v);
            r_pos0_all.push(rp0);

            base_hist_lens.push(r.slot.ple_token_hist.len());
            r.slot.ple_token_hist.push(r.cur_tok);
            let mut cp = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
            if has_ple {
                self.gather_ple_row(&r.slot.ple_token_hist, &mut cp);
            }
            cur_ples.push(cp);
        }

        // 3. ONE batched MTP refresh + Draft pass across all slots (with zero `blk.40` KV holes!).
        let need_mtp_call = (0..k_cnt).any(|i| alloc_draft[i] > 0 || refresh_cur_kv_only[i] || !r_h_idx_all[i].is_empty());
        let mut draft_outs = if need_mtp_call {
            let draft_reqs: Vec<crate::gpu_stream::MtpSlotDraftIn<'_>> = (0..k_cnt)
                .map(|i| crate::gpu_stream::MtpSlotDraftIn {
                    slot_id: slot_ids[i],
                    refresh_embs: &r_embs_all[i],
                    refresh_h_idx: &r_h_idx_all[i],
                    refresh_pos0: r_pos0_all[i],
                    cur_emb: &cur_embs[i],
                    cur_pos: positions[i].saturating_sub(1),
                    n_draft: alloc_draft[i],
                    want_draft: alloc_draft[i] > 0,
                    refresh_cur_kv_only: refresh_cur_kv_only[i],
                })
                .collect();
            let dres = if let Some((ppn, devs)) = ppn_ctx {
                ppn.mtp_refresh_and_draft_multi_slot(&devs, &draft_reqs)
            } else if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.mtp_refresh_and_draft_multi_slot(dev0, dev1, &draft_reqs)
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.mtp_refresh_and_draft_multi_slot(rocm, &self.cfg, &draft_reqs)
            } else {
                Ok(vec![(Vec::new(), 10.0, 10.0, None); k_cnt])
            };
            match dres {
                Ok(v) => v,
                Err(e) => {
                    drop(step_guard);
                    drop(_dual_guard);
                    for (i, r) in reqs.iter_mut().enumerate() {
                        r.slot.ple_token_hist.truncate(base_hist_lens[i]);
                    }
                    return Err(e);
                }
            }
        } else {
            vec![(Vec::new(), 10.0, 10.0, None); k_cnt]
        };

        // Confidence-gated draft pruning per slot (mirrors single-slot MTP gate).
        let (d2_min, _d3_min) = if let Some((ppn, _)) = ppn_ctx {
            (ppn.mtp_d2_margin(), ppn.mtp_d3_margin())
        } else if let Some((dual, _)) = dual_ctx {
            (dual.mtp_d2_margin(), dual.mtp_d3_margin())
        } else if let Some((plan, _)) = single_ctx {
            (plan.mtp_d2_margin(), plan.mtp_d3_margin())
        } else {
            (0.0, 0.0)
        };
        for i in 0..k_cnt {
            let (ref mut ds, m1, _, _) = draft_outs[i];
            if d2_min > 0.0 && !ds.is_empty() {
                let eff_d2_min = if reqs[i].slot.mtp_accept_ema < 0.42 { d2_min * 1.35 } else { d2_min };
                if ds.len() >= 2 && m1 < eff_d2_min {
                    ds.truncate(1);
                }
                if m1 < 0.12 && reqs[i].slot.mtp_accept_ema < 0.30 && reqs[i].params.temperature > 1e-5 {
                    ds.clear();
                }
            }
        }

        // 4. Build heterogeneous batched trunk verification inputs & merged logit mode.
        let mut b_counts = Vec::with_capacity(k_cnt);
        let mut emb_batch = Vec::new();
        let mut ple_batch = Vec::new();
        let mut need_full = false;
        let mut max_topk = 0usize;
        for (i, r) in reqs.iter_mut().enumerate() {
            let ds = &draft_outs[i].0;
            let bc = 1 + ds.len();
            b_counts.push(bc);
            emb_batch.extend_from_slice(&cur_embs[i]);
            if has_ple {
                ple_batch.extend_from_slice(&cur_ples[i]);
            }
            for &dt in ds {
                let mut de = vec![0.0f32; d];
                self.embed_row(dt, &mut de);
                emb_batch.extend_from_slice(&de);
                r.slot.ple_token_hist.push(dt);
                if has_ple {
                    let mut dp = vec![0.0f32; ple_in_dim];
                    self.gather_ple_row(&r.slot.ple_token_hist, &mut dp);
                    ple_batch.extend_from_slice(&dp);
                }
            }
            let p = r.params;
            let rp_active = (p.repeat_penalty - 1.0).abs() > 1e-5 && p.repeat_last_n > 0;
            if p.temperature > 1e-5 {
                if p.can_use_gpu_topk(MAX_GPU_TOPK) {
                    max_topk = max_topk.max(p.top_k.max(1).min(MAX_GPU_TOPK));
                } else {
                    need_full = true;
                }
            } else if rp_active {
                need_full = true;
            }
        }
        let logit_mode = if need_full {
            LogitMode::Full
        } else if max_topk > 0 {
            LogitMode::TopK(max_topk)
        } else {
            LogitMode::Argmax
        };

        let trunk_res = if let Some((ppn, devs)) = ppn_ctx {
            ppn.forward_multi_slot_spec_batch(&devs, &slot_ids, &positions, &b_counts, &snap_indices, &emb_batch, &ple_batch, logit_mode)
        } else if let Some((dual, (dev0, dev1))) = dual_ctx {
            dual.forward_multi_slot_spec_batch(dev0, dev1, &slot_ids, &positions, &b_counts, &snap_indices, &emb_batch, &ple_batch, logit_mode)
        } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
            sg.forward_multi_slot_spec_batch(rocm, &self.cfg, &slot_ids, &positions, &b_counts, &snap_indices, &emb_batch, &ple_batch, logit_mode)
        } else {
            Err("gpu_stream unavailable".to_string())
        };
        let trunk_out = match trunk_res {
            Ok(o) => o,
            Err(e) => {
                drop(step_guard);
                drop(_dual_guard);
                for (i, r) in reqs.iter_mut().enumerate() {
                    r.slot.ple_token_hist.truncate(base_hist_lens[i]);
                }
                return Err(e);
            }
        };

        // 5. Per-slot verification + disjoint snapshot rollback + stream sync before guard drop.
        let rollback_to = |sid: usize, snap_idx: usize, batch_idx: usize| {
            if let Some((ppn, devs)) = ppn_ctx {
                ppn.restore_gpu_snap(&devs, sid, snap_idx);
                ppn.set_last_h_from_batch(&devs, sid, batch_idx);
            } else if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.restore_gpu_snap(dev0, dev1, sid, snap_idx);
                dual.set_last_h_from_batch(dev0, dev1, sid, batch_idx);
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.restore_gpu_snap(rocm, sid, snap_idx);
                sg.set_last_h_from_batch(rocm, sid, batch_idx);
            }
        };
        let vocab = self.cfg.vocab_size;
        let mut any_rollback = false;
        let mut results = Vec::with_capacity(k_cnt);
        let mut meta_stats: Vec<(usize, usize, usize, Vec<u32>, Vec<u32>, f32, f32)> = Vec::with_capacity(k_cnt);
        let mut ro = 0usize;
        for (i, r) in reqs.iter_mut().enumerate() {
            let bc = b_counts[i];
            let pos = positions[i];
            let sid = slot_ids[i];
            let sb = snap_indices[i];
            let (ref drafts, m1, m2, _) = draft_outs[i];
            let draft_proposed = drafts.len();
            let is_greedy = r.params.temperature <= 1e-5;
            let rp_active = (r.params.repeat_penalty - 1.0).abs() > 1e-5 && r.params.repeat_last_n > 0;
            let mut accepted = 0usize;
            let mut out_toks = Vec::with_capacity(bc);
            let mut keep_b = 1usize;
            let mut hit_stop_spec = false;

            if !trunk_out.argmax_ids.is_empty() {
                let am = &trunk_out.argmax_ids[ro..ro + bc];
                let mut di = 0usize;
                while di < drafts.len() {
                    if am[di] == drafts[di] {
                        accepted += 1;
                        out_toks.push(drafts[di]);
                        if self.should_stop_spec_after(r.params, drafts[di]) {
                            if bc > di + 1 && sb >= 0 {
                                rollback_to(sid, sb as usize + di, di);
                                any_rollback = true;
                            }
                            hit_stop_spec = true;
                            break;
                        }
                        r.slot.pending_mtp_refresh.push((drafts[di], di, pos + di));
                        keep_b = di + 2;
                        di += 1;
                    } else {
                        out_toks.push(am[di]);
                        if bc > di + 1 && sb >= 0 {
                            rollback_to(sid, sb as usize + di, di);
                            any_rollback = true;
                        }
                        break;
                    }
                }
                if !hit_stop_spec && di == drafts.len() {
                    out_toks.push(am[di]);
                }
            } else if !trunk_out.topk.is_empty() {
                let tk_rows = &trunk_out.topk[ro..ro + bc];
                let mut di = 0usize;
                while di < drafts.len() {
                    let (ok, tok) = if is_greedy {
                        let best = tk_rows[di][0].0;
                        (best == drafts[di], best)
                    } else {
                        r.sampler.verify_or_sample_from_topk(&tk_rows[di], r.params, Some(drafts[di]))
                    };
                    if ok {
                        accepted += 1;
                        out_toks.push(tok);
                        if self.should_stop_spec_after(r.params, tok) {
                            if bc > di + 1 && sb >= 0 {
                                rollback_to(sid, sb as usize + di, di);
                                any_rollback = true;
                            }
                            hit_stop_spec = true;
                            break;
                        }
                        r.slot.pending_mtp_refresh.push((drafts[di], di, pos + di));
                        keep_b = di + 2;
                        di += 1;
                    } else {
                        out_toks.push(tok);
                        if bc > di + 1 && sb >= 0 {
                            rollback_to(sid, sb as usize + di, di);
                            any_rollback = true;
                        }
                        break;
                    }
                }
                if !hit_stop_spec && di == drafts.len() {
                    let bonus = if is_greedy {
                        tk_rows[di][0].0
                    } else {
                        r.sampler.verify_or_sample_from_topk(&tk_rows[di], r.params, None).1
                    };
                    out_toks.push(bonus);
                }
            } else {
                let logits_all = &trunk_out.logits[ro * vocab..(ro + bc) * vocab];
                let mut tmp_hist = if rp_active {
                    let start = r.history.len().saturating_sub(r.params.repeat_last_n + 4);
                    let mut v = r.history[start..].to_vec();
                    if v.last().copied() != Some(r.cur_tok) {
                        v.push(r.cur_tok);
                    }
                    v
                } else {
                    Vec::new()
                };
                let argmax_row = |row: &[f32]| -> u32 {
                    let mut bv = f32::NEG_INFINITY;
                    let mut bi = 0u32;
                    for (idx, &val) in row.iter().enumerate() {
                        if val > bv {
                            bv = val;
                            bi = idx as u32;
                        }
                    }
                    bi
                };
                let mut di = 0usize;
                while di < drafts.len() {
                    let row = &logits_all[di * vocab..(di + 1) * vocab];
                    let (ok, tok) = if is_greedy && !rp_active {
                        let best = argmax_row(row);
                        (best == drafts[di], best)
                    } else {
                        r.sampler.verify_or_sample_draft(row, &tmp_hist, r.params, Some(drafts[di]))
                    };
                    if ok {
                        accepted += 1;
                        out_toks.push(tok);
                        if self.should_stop_spec_after(r.params, tok) {
                            if bc > di + 1 && sb >= 0 {
                                rollback_to(sid, sb as usize + di, di);
                                any_rollback = true;
                            }
                            hit_stop_spec = true;
                            break;
                        }
                        if rp_active {
                            tmp_hist.push(tok);
                        }
                        r.slot.pending_mtp_refresh.push((drafts[di], di, pos + di));
                        keep_b = di + 2;
                        di += 1;
                    } else {
                        out_toks.push(tok);
                        if bc > di + 1 && sb >= 0 {
                            rollback_to(sid, sb as usize + di, di);
                            any_rollback = true;
                        }
                        break;
                    }
                }
                if !hit_stop_spec && di == drafts.len() {
                    let row = &logits_all[di * vocab..(di + 1) * vocab];
                    let bonus = if is_greedy && !rp_active {
                        argmax_row(row)
                    } else {
                        r.sampler.verify_or_sample_draft(row, &tmp_hist, r.params, None).1
                    };
                    out_toks.push(bonus);
                }
            }
            ro += bc;
            meta_stats.push((draft_proposed, accepted, keep_b, drafts.clone(), out_toks.clone(), m1, m2));
            results.push((draft_proposed, accepted, out_toks));
        }
        // Stream-sync before releasing guard so the next step cannot overwrite `snap_bufs` during async D2D copy.
        if any_rollback {
            if let Some((_, devs)) = ppn_ctx {
                for dev in devs {
                    let _ = dev.raw_stream_sync();
                }
            } else if let Some((_, (dev0, dev1))) = dual_ctx {
                let _ = dev0.raw_stream_sync();
                let _ = dev1.raw_stream_sync();
            } else if let Some((_, rocm)) = single_ctx {
                let _ = rocm.raw_stream_sync();
            }
        }
        drop(step_guard);
        drop(_dual_guard);

        for (i, r) in reqs.iter_mut().enumerate() {
            let (draft_proposed, accepted, keep_b, ref drafts, ref out_toks, m1, m2) = meta_stats[i];
            if draft_proposed > 0 {
                let step_acc = accepted as f32 / draft_proposed as f32;
                r.slot.mtp_accept_ema = 0.85 * r.slot.mtp_accept_ema + 0.15 * step_acc;
            }
            r.slot.spec_adapt.record(draft_proposed, accepted);
            if let Some(fw) = self.flywheel.get() {
                fw.record_spec_stats(draft_proposed, accepted, out_toks);
                if draft_proposed > 0 && accepted < draft_proposed {
                    let tail_start = r.slot.tokens.len().saturating_sub(32);
                    fw.try_record_spec_mismatch(
                        r.slot.tokens[tail_start..].to_vec(),
                        r.cur_tok,
                        drafts.clone(),
                        out_toks.clone(),
                        accepted.min(255) as u8,
                        m1,
                        m2,
                    );
                }
            }
            r.slot.tokens.push(r.cur_tok);
            r.slot.tokens.extend_from_slice(&out_toks[..keep_b - 1]);
            r.slot.ple_token_hist.truncate(base_hist_lens[i]);
            r.slot.ple_token_hist.push(r.cur_tok);
            r.slot.ple_token_hist.extend_from_slice(&out_toks[..keep_b - 1]);
            r.slot.n_past = positions[i] + keep_b;
        }
        if let Some((plan, dev)) = single_ctx {
            plan.maybe_dump_expert_hist(dev);
        }
        Ok(results)
    }

    /// Evaluate a single token at `slot.n_past` and return either greedy argmax or sampled token.
    pub fn eval_single_sampled(
        &self,
        slot: &mut Slot,
        token: u32,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        params: &crate::sampler::SamplingParams,
    ) -> Option<u32> {
        if params.temperature <= 1e-5 {
            let (id, _) = self.eval_single_argmax(slot, token);
            return id;
        }
        let pos = slot.n_past;
        if pos >= slot.n_ctx {
            return None;
        }
        if params.can_use_gpu_topk(MAX_GPU_TOPK) {
            if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
                let d = self.cfg.n_embd;
                let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
                let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
                let mut emb = vec![0.0f32; d];
                self.embed_row(token, &mut emb);
                slot.ple_token_hist.push(token);
                let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
                if has_ple {
                    self.gather_ple_row(&slot.ple_token_hist, &mut ple);
                }
                if let Ok(out) = ppn.forward_trunk_batch(
                    &devs, slot.id, pos, 1, &emb, &ple,
                    -1, -1, false, LogitMode::TopK(params.top_k), true, false, true,
                ) {
                    if let Some(tk) = out.topk.first() {
                        slot.tokens.push(token);
                        slot.n_past += 1;
                        return Some(sampler.sample_from_topk(tk, params));
                    }
                } else {
                    slot.ple_token_hist.pop();
                    return None;
                }
            } else if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
                let d = self.cfg.n_embd;
                let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
                let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
                let mut emb = vec![0.0f32; d];
                self.embed_row(token, &mut emb);
                slot.ple_token_hist.push(token);
                let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
                if has_ple {
                    self.gather_ple_row(&slot.ple_token_hist, &mut ple);
                }
                if let Ok(out) = dual.forward_trunk_batch(
                    dev0, dev1, slot.id, pos, 1, &emb, &ple,
                    -1, -1, false, LogitMode::TopK(params.top_k), true, false, true,
                ) {
                    if let Some(tk) = out.topk.first() {
                        slot.tokens.push(token);
                        slot.n_past += 1;
                        return Some(sampler.sample_from_topk(tk, params));
                    }
                } else {
                    slot.ple_token_hist.pop();
                    return None;
                }
            } else if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
                let d = self.cfg.n_embd;
                let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
                let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
                let mut emb = vec![0.0f32; d];
                self.embed_row(token, &mut emb);
                slot.ple_token_hist.push(token);
                let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
                if has_ple {
                    self.gather_ple_row(&slot.ple_token_hist, &mut ple);
                }
                if let Ok(out) = plan.forward_trunk_batch(
                    rocm, &self.cfg, slot.id, pos, 1, &emb, &ple,
                    -1, -1, false, LogitMode::TopK(params.top_k), true, false, true,
                ) {
                    if let Some(tk) = out.topk.first() {
                        slot.tokens.push(token);
                        slot.n_past += 1;
                        return Some(sampler.sample_from_topk(tk, params));
                    }
                } else {
                    slot.ple_token_hist.pop();
                    return None;
                }
            }
        }
        let mut logits = self.forward_token(slot, token, pos);
        slot.tokens.push(token);
        slot.n_past += 1;
        Some(sampler.sample(&mut logits, history, params))
    }

    /// Evaluate a single token at `pos` inside `slot`, returning logits `[vocab_size]`.
    pub fn forward_token(&self, slot: &mut Slot, token: u32, pos: usize) -> Vec<f32> {
        let c = &self.cfg;
        if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
            let d = c.n_embd;
            let ple_in_dim = c.ple_n_heads * c.ple_head_dim;
            let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
            let mut emb = vec![0.0f32; d];
            self.embed_row(token, &mut emb);
            slot.ple_token_hist.push(token);
            let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple);
            }
            return match ppn.forward_trunk_batch(
                &devs, slot.id, pos, 1, &emb, &ple,
                -1, -1, false, LogitMode::Full, true, false, true,
            ) {
                Ok(out) => out.logits,
                Err(_) => vec![0.0f32; c.vocab_size],
            };
        }
        if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            let d = c.n_embd;
            let ple_in_dim = c.ple_n_heads * c.ple_head_dim;
            let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
            let mut emb = vec![0.0f32; d];
            self.embed_row(token, &mut emb);
            slot.ple_token_hist.push(token);
            let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple);
            }
            return match dual.forward_trunk_batch(
                dev0, dev1, slot.id, pos, 1, &emb, &ple,
                -1, -1, false, LogitMode::Full, true, false, true,
            ) {
                Ok(out) => out.logits,
                Err(_) => vec![0.0f32; c.vocab_size],
            };
        }
        if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            let d = c.n_embd;
            let ple_in_dim = c.ple_n_heads * c.ple_head_dim;
            let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
            let mut emb = vec![0.0f32; d];
            self.embed_row(token, &mut emb);
            slot.ple_token_hist.push(token);
            let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple);
            }
            return match plan.forward_trunk_batch(
                rocm, c, slot.id, pos, 1, &emb, &ple,
                -1, -1, false, LogitMode::Full, true, false, true,
            ) {
                Ok(out) => out.logits,
                Err(_) => vec![0.0f32; c.vocab_size],
            };
        }
        let mut x = vec![0.0f32; c.n_embd];
        self.embed_row(token, &mut x);
        slot.ple_token_hist.push(token);
        if c.embd_norm {
            let mut xn = vec![0.0f32; c.n_embd];
            rms_norm_unit(&x, c.rms_eps, &mut xn);
            x = xn;
        }

        if c.arch.is_qwen4() {
            self.forward_qwen4(slot, &mut x, pos)
        } else {
            self.forward_standard(slot, &mut x, pos)
        }
    }

    /// Evaluate a single token at `pos` and return greedy `argmax` token id (fast path).
    pub fn eval_single_argmax(&self, slot: &mut Slot, token: u32) -> (Option<u32>, Vec<f32>) {
        if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
            let pos = slot.n_past;
            if pos >= slot.n_ctx { return (None, Vec::new()); }
            let d = self.cfg.n_embd;
            let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
            let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
            let mut emb = vec![0.0f32; d];
            self.embed_row(token, &mut emb);
            slot.ple_token_hist.push(token);
            let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple);
            }
            return match ppn.forward_trunk_batch(
                &devs, slot.id, pos, 1, &emb, &ple,
                -1, -1, false, LogitMode::Argmax, true, false, true,
            ) {
                Ok(out) => {
                    slot.tokens.push(token);
                    slot.n_past += 1;
                    (out.argmax_ids.first().copied(), Vec::new())
                }
                Err(_) => {
                    slot.ple_token_hist.pop();
                    (None, Vec::new())
                }
            };
        }
        if let (Some(dual), Some((dev0, dev1))) = (&self.dual_stream, self.stream_gpu_pair()) {
            let pos = slot.n_past;
            if pos >= slot.n_ctx {
                return (None, Vec::new());
            }
            let d = self.cfg.n_embd;
            let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
            let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
            let mut emb = vec![0.0f32; d];
            self.embed_row(token, &mut emb);
            slot.ple_token_hist.push(token);
            let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple);
            }
            return match dual.forward_trunk_batch(
                dev0, dev1, slot.id, pos, 1, &emb, &ple,
                -1, -1, false, LogitMode::Argmax, true, false, true,
            ) {
                Ok(out) => {
                    slot.tokens.push(token);
                    slot.n_past += 1;
                    (out.argmax_ids.first().copied(), Vec::new())
                }
                Err(_) => {
                    slot.ple_token_hist.pop();
                    (None, Vec::new())
                }
            };
        }
        if let (Some(plan), Some(rocm)) = (&self.gpu_stream, self.stream_gpu()) {
            let pos = slot.n_past;
            if pos >= slot.n_ctx {
                return (None, Vec::new());
            }
            let d = self.cfg.n_embd;
            let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
            let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
            let mut emb = vec![0.0f32; d];
            self.embed_row(token, &mut emb);
            slot.ple_token_hist.push(token);
            let mut ple = if has_ple { vec![0.0f32; ple_in_dim] } else { Vec::new() };
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple);
            }
            return match plan.forward_trunk_batch(
                rocm, &self.cfg, slot.id, pos, 1, &emb, &ple,
                -1, -1, false, LogitMode::Argmax, true, false, true,
            ) {
                Ok(out) => {
                    slot.tokens.push(token);
                    slot.n_past += 1;
                    (out.argmax_ids.first().copied(), Vec::new())
                }
                Err(_) => {
                    slot.ple_token_hist.pop();
                    (None, Vec::new())
                }
            };
        }
        let logits = self.eval_tokens(slot, &[token]);
        let argmax = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32);
        (argmax, logits)
    }

    /// Prefill `tokens[start..]` and return logits for the last token.
    pub fn eval_tokens(&self, slot: &mut Slot, tokens: &[u32]) -> Vec<f32> {
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        let t_prefill0 = std::time::Instant::now();
        for (idx, &tok) in tokens.iter().enumerate() {
            let pos = slot.n_past;
            if pos >= slot.n_ctx {
                break;
            }
            logits = self.forward_token(slot, tok, pos);
            slot.tokens.push(tok);
            slot.n_past += 1;
            if slot.n_decoded == 0 {
                if let Some(live) = &slot.live {
                    let done = idx + 1;
                    let proc_tok = (slot.n_prompt_tokens_cache + done).min(slot.n_prompt_tokens.max(slot.n_past));
                    let elapsed_s = t_prefill0.elapsed().as_secs_f64();
                    live.n_past.store(slot.n_past as u64, std::sync::atomic::Ordering::Relaxed);
                    live.n_prompt_tokens_processed.store(proc_tok as u64, std::sync::atomic::Ordering::Relaxed);
                    if elapsed_s >= 1e-3 {
                        crate::kv_cache::SlotLive::set_f64(&live.pp_tps_bits, done as f64 / elapsed_s);
                        crate::kv_cache::SlotLive::set_f64(&live.prompt_ms_bits, elapsed_s * 1000.0);
                    }
                }
            }
        }
        logits
    }

    fn forward_standard(&self, slot: &mut Slot, x: &mut [f32], pos: usize) -> Vec<f32> {
        let c = &self.cfg;
        let mut xn = vec![0.0f32; c.n_embd];
        let mut q = vec![0.0f32; c.n_heads * c.max_head_dim()];
        let mut k = vec![0.0f32; c.kv_dim()];
        let mut v = vec![0.0f32; c.kv_dim()];
        let mut attn_out = vec![0.0f32; c.n_heads * c.max_head_dim()];
        let mut proj = vec![0.0f32; c.n_embd];

        for l in 0..c.n_layers {
            let pre = format!("blk.{}", l);
            let hd = c.layer_head_dim(l);
            let q_dim = c.n_heads * hd;
            let kv_dim = c.layer_kv_dim(l);
            let rdim = c.layer_rope_dim(l);
            let attn_scale = c.layer_attn_scale(l);
            let has_own_kv = c.layer_has_own_kv(l);
            let rope_freqs = self
                .f32_vec(&format!("{}.rope_freqs.weight", pre))
                .or_else(|| self.f32_vec("rope_freqs.weight"));

            if let Some(nw) = self.f32_vec(&format!("{}.attn_norm.weight", pre)) {
                rms_norm(x, nw, c.rms_eps, &mut xn);
            } else {
                xn.copy_from_slice(x);
            }

            let got_qkv = if self.tinfo(&format!("{}.attn_qkv.weight", pre)).is_some() {
                let mut qkv = vec![0.0f32; q_dim + 2 * kv_dim];
                if self.linear(&format!("{}.attn_qkv.weight", pre), &xn, &mut qkv) {
                    q[..q_dim].copy_from_slice(&qkv[..q_dim]);
                    if has_own_kv {
                        k[..kv_dim].copy_from_slice(&qkv[q_dim..q_dim + kv_dim]);
                        v[..kv_dim].copy_from_slice(&qkv[q_dim + kv_dim..q_dim + 2 * kv_dim]);
                    }
                    true
                } else {
                    false
                }
            } else if self.linear_add_bias(&format!("{}.attn_q.weight", pre), &format!("{}.attn_q.bias", pre), &xn, &mut q[..q_dim]) {
                if has_own_kv {
                    let ok_k = self.linear_add_bias(&format!("{}.attn_k.weight", pre), &format!("{}.attn_k.bias", pre), &xn, &mut k[..kv_dim]);
                    if ok_k {
                        if self.tinfo(&format!("{}.attn_v.weight", pre)).is_some() {
                            self.linear_add_bias(&format!("{}.attn_v.weight", pre), &format!("{}.attn_v.bias", pre), &xn, &mut v[..kv_dim])
                        } else {
                            // Gemma 4 use_alternative_attention: when v_proj is absent, reuse Kcur as Vcur!
                            v[..kv_dim].copy_from_slice(&k[..kv_dim]);
                            true
                        }
                    } else {
                        false
                    }
                } else {
                    true
                }
            } else {
                false
            };

            if got_qkv {
                if let Some(qw) = self.f32_vec(&format!("{}.attn_q_norm.weight", pre)) {
                    for h in 0..c.n_heads {
                        let s = h * hd;
                        let mut tmp = vec![0.0f32; hd];
                        rms_norm(&q[s..s + hd], qw, c.rms_eps, &mut tmp);
                        q[s..s + hd].copy_from_slice(&tmp);
                    }
                }
                if c.layer_uses_rope(l) {
                    let fb = c.layer_rope_freq_base(l);
                    if c.rope_is_norm {
                        apply_rope_norm_freqs(&mut q[..q_dim], hd, rdim, pos, fb, rope_freqs);
                    } else {
                        apply_rope_neox_freqs(&mut q[..q_dim], hd, rdim, pos, fb, rope_freqs);
                    }
                }
                if has_own_kv {
                    if let Some(kw) = self.f32_vec(&format!("{}.attn_k_norm.weight", pre)) {
                        for h in 0..c.n_kv_heads {
                            let s = h * hd;
                            let mut tmp = vec![0.0f32; hd];
                            rms_norm(&k[s..s + hd], kw, c.rms_eps, &mut tmp);
                            k[s..s + hd].copy_from_slice(&tmp);
                        }
                    }
                    if c.v_unit_norm {
                        for h in 0..c.n_kv_heads {
                            let s = h * hd;
                            let mut tmp = vec![0.0f32; hd];
                            rms_norm_unit(&v[s..s + hd], c.rms_eps, &mut tmp);
                            v[s..s + hd].copy_from_slice(&tmp);
                        }
                    }
                    if c.layer_uses_rope(l) {
                        let fb = c.layer_rope_freq_base(l);
                        if c.rope_is_norm {
                            apply_rope_norm_freqs(&mut k[..kv_dim], hd, rdim, pos, fb, rope_freqs);
                        } else {
                            apply_rope_neox_freqs(&mut k[..kv_dim], hd, rdim, pos, fb, rope_freqs);
                        }
                    }
                    slot.layers[l].write_pos(pos, &k[..kv_dim], &v[..kv_dim]);
                }
                let src_l = c.kv_source_layer.get(l).copied().unwrap_or(l);
                let kv = &slot.layers[src_l];
                self.attend_gqa_scaled(&q[..q_dim], kv, pos, c.n_heads, c.n_kv_heads, hd, attn_scale, &mut attn_out[..q_dim]);

                if self.tinfo(&format!("{}.attn_gate.weight", pre)).is_some() {
                    let mut gate = vec![0.0f32; q_dim];
                    if self.linear(&format!("{}.attn_gate.weight", pre), &xn, &mut gate) {
                        for (a, &gv) in attn_out[..q_dim].iter_mut().zip(gate.iter()) {
                            *a *= sigmoid(gv);
                        }
                    }
                }

                proj.fill(0.0);
                if !self.linear(&format!("{}.attn_output.weight", pre), &attn_out[..q_dim], &mut proj) {
                    let _ = self.linear(&format!("{}.attn_out.weight", pre), &attn_out[..q_dim], &mut proj);
                }
                let has_explicit_ffn_norm = self.f32_vec(&format!("{}.ffn_norm.weight", pre)).is_some();
                let post_attn_w = self
                    .f32_vec(&format!("{}.attn_post_norm.weight", pre))
                    .or_else(|| {
                        if has_explicit_ffn_norm {
                            self.f32_vec(&format!("{}.post_attention_norm.weight", pre))
                        } else {
                            None
                        }
                    });
                if let Some(paw) = post_attn_w {
                    let mut p_norm = vec![0.0f32; c.n_embd];
                    rms_norm(&proj, paw, c.post_norm_eps, &mut p_norm);
                    for (xi, &pi) in x.iter_mut().zip(p_norm.iter()) {
                        *xi += pi;
                    }
                } else {
                    for (xi, &pi) in x.iter_mut().zip(proj.iter()) {
                        *xi += pi;
                    }
                }
            }

            proj.fill(0.0);
            let has_moe = c.n_experts > 0 && self.tinfo(&format!("{}.ffn_gate_inp.weight", pre)).is_some();
            if c.arch.is_gemma4() && has_moe {
                // Branch 1: shared dense MLP
                if let Some(fnw) = self.f32_vec(&format!("{}.ffn_norm.weight", pre)) {
                    rms_norm(x, fnw, c.rms_eps, &mut xn);
                } else {
                    xn.copy_from_slice(x);
                }
                let mut cur_mlp = vec![0.0f32; c.n_embd];
                self.run_dense_ffn(&pre, &xn, &mut cur_mlp);
                if let Some(pn1) = self
                    .f32_vec(&format!("{}.post_ffw_norm_1.weight", pre))
                    .or_else(|| self.f32_vec(&format!("{}.ffn_post_norm_1.weight", pre)))
                {
                    let mut tmp = vec![0.0f32; c.n_embd];
                    rms_norm(&cur_mlp, pn1, c.post_norm_eps, &mut tmp);
                    cur_mlp.copy_from_slice(&tmp);
                }
                // Branch 2: routed MoE (router reads unit-RMSNorm(x) * 1/sqrt(n_embd) * ffn_gate_inp.scale)
                let mut moe_in = vec![0.0f32; c.n_embd];
                if let Some(pn2) = self
                    .f32_vec(&format!("{}.pre_ffw_norm_2.weight", pre))
                    .or_else(|| self.f32_vec(&format!("{}.ffn_pre_norm_2.weight", pre)))
                {
                    rms_norm(x, pn2, c.rms_eps, &mut moe_in);
                } else {
                    moe_in.copy_from_slice(x);
                }
                let mut r_tmp = vec![0.0f32; c.n_embd];
                rms_norm_unit(x, c.rms_eps, &mut r_tmp);
                let inv_sqd = 1.0 / (c.n_embd as f32).sqrt();
                let rs_opt = self.f32_vec(&format!("{}.ffn_gate_inp.scale", pre));
                for (i, rv) in r_tmp.iter_mut().enumerate() {
                    *rv *= inv_sqd * rs_opt.and_then(|s| s.get(i).copied()).unwrap_or(1.0);
                }
                let mut router = vec![0.0f32; c.n_experts];
                self.linear(&format!("{}.ffn_gate_inp.weight", pre), &r_tmp, &mut router);
                let mut cur_moe = vec![0.0f32; c.n_embd];
                self.run_moe_ffn_with_logits(&pre, &moe_in, &router, &mut cur_moe, false);
                if let Some(pn2o) = self
                    .f32_vec(&format!("{}.post_ffw_norm_2.weight", pre))
                    .or_else(|| self.f32_vec(&format!("{}.ffn_post_norm_2.weight", pre)))
                {
                    let mut tmp = vec![0.0f32; c.n_embd];
                    rms_norm(&cur_moe, pn2o, c.post_norm_eps, &mut tmp);
                    cur_moe.copy_from_slice(&tmp);
                }
                for i in 0..c.n_embd {
                    proj[i] = cur_mlp[i] + cur_moe[i];
                }
            } else {
                if let Some(fnw) = self.f32_vec(&format!("{}.ffn_norm.weight", pre))
                    .or_else(|| self.f32_vec(&format!("{}.post_attention_norm.weight", pre)))
                {
                    rms_norm(x, fnw, c.rms_eps, &mut xn);
                } else {
                    xn.copy_from_slice(x);
                }
                if has_moe {
                    self.run_moe_ffn(&pre, &xn, &mut proj);
                } else {
                    self.run_dense_ffn(&pre, &xn, &mut proj);
                }
            }

            if let Some(fpw) = self
                .f32_vec(&format!("{}.ffn_post_norm.weight", pre))
                .or_else(|| self.f32_vec(&format!("{}.post_ffw_norm.weight", pre)))
            {
                let mut p_norm = vec![0.0f32; c.n_embd];
                rms_norm(&proj, fpw, c.post_norm_eps, &mut p_norm);
                for (xi, &pi) in x.iter_mut().zip(p_norm.iter()) {
                    *xi += pi;
                }
            } else {
                for (xi, &pi) in x.iter_mut().zip(proj.iter()) {
                    *xi += pi;
                }
            }
            if let Some(lsc) = self.f32_vec(&format!("{}.layer_output_scale.weight", pre)) {
                if let Some(&sv) = lsc.first() {
                    for xi in x.iter_mut() {
                        *xi *= sv;
                    }
                }
            }
            CPU_TAP_CAPTURE.with(|cap| {
                if let Some((taps, ref mut buf)) = *cap.borrow_mut() {
                    for ti in 0..3 {
                        if taps[ti] == l {
                            let s = ti * c.n_embd;
                            if s + c.n_embd <= buf.len() {
                                buf[s..s + c.n_embd].copy_from_slice(x);
                            }
                        }
                    }
                }
            });
        }

        let mut xn = vec![0.0f32; c.n_embd];
        if let Some(ow) = self.f32_vec("output_norm.weight") {
            rms_norm(x, ow, c.rms_eps, &mut xn);
        } else {
            xn.copy_from_slice(x);
        }
        slot.last_final_x = xn;
        self.project_logits_raw(&slot.last_final_x)
    }

    fn forward_qwen4(&self, slot: &mut Slot, emb: &mut [f32], pos: usize) -> Vec<f32> {
        let c = &self.cfg;
        let hc = c.hc_count;
        let mut res_hc = vec![0.0f32; c.n_embd * hc];
        for s in 0..hc {
            res_hc[s * c.n_embd..(s + 1) * c.n_embd].copy_from_slice(emb);
        }
        let mut block_in = vec![0.0f32; c.n_embd];
        let mut block_out = vec![0.0f32; c.n_embd];
        let mut inject = vec![0.0f32; hc];

        for l in 0..c.n_layers {
            let pre = format!("blk.{}", l);
            // 1. Engram PLE runs FIRST on wide residual `res_hc` (exact qwen4exp.cpp line 560)
            self.apply_ple_if_present(&pre, &mut slot.layers[l], &slot.ple_token_hist, &mut res_hc);

            // 2. Pre-attn HC mixer
            self.hc_mix(&pre, "attn", &res_hc, &mut block_in, &mut inject);

            block_out.fill(0.0);
            let is_recr = c.is_recurrent_layer(l);
            if !is_recr || self.tinfo(&format!("{}.attn_k.weight", pre)).is_some() {
                self.run_qwen4_full_attn(l, &pre, &mut slot.layers[l], &block_in, pos, &mut block_out);
            } else {
                self.run_qwen4_gated_deltanet(&pre, &mut slot.layers[l], &block_in, &mut block_out);
            }
            self.hc_combine(&mut res_hc, &block_out, &inject);

            // 3. Pre-FFN HC mixer + MoE
            self.hc_mix(&pre, "ffn", &res_hc, &mut block_in, &mut inject);
            block_out.fill(0.0);
            if c.n_experts > 0 && self.tinfo(&format!("{}.ffn_gate_inp.weight", pre)).is_some() {
                self.run_moe_ffn(&pre, &block_in, &mut block_out);
            } else {
                self.run_dense_ffn(&pre, &block_in, &mut block_out);
            }
            self.hc_combine(&mut res_hc, &block_out, &inject);
        }

        // Save wide residual for MTP (`nextn`, blk.40) draft head.
        if c.n_nextn_layers > 0 {
            slot.last_h_nextn = res_hc.clone();
        }

        // Collapse HC streams back to n_embd using final `output_hc_*` mixer (no separate output_norm!).
        let mut final_x = vec![0.0f32; c.n_embd];
        self.collapse_hc_to_final_x(&res_hc, &mut final_x);
        slot.last_final_x = final_x;
        self.project_logits_raw(&slot.last_final_x)
    }

    /// Collapse post-trunk residual (`res_hc`, length `n_embd * hc_count`) into the exact
    /// pre-`output.weight` vector `final_x` (length `n_embd`) matching `forward_qwen4`.
    pub fn collapse_hc_to_final_x(&self, res_hc: &[f32], final_x: &mut [f32]) {
        let c = &self.cfg;
        let hc = c.hc_count.max(1);
        final_x.fill(0.0);
        let mut dummy_inj = vec![0.0f32; hc];
        if self.f32_vec("output_hc_norm.weight").is_some() && self.tinfo("output_hc_down.weight").is_some() {
            self.hc_mix_named("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", res_hc, final_x, &mut dummy_inj);
        } else if self.f32_vec("hc_out_norm.weight").is_some() || self.tinfo("hc_out_norm.weight").is_some() {
            let mut raw = vec![0.0f32; c.n_embd];
            self.hc_mix_named("hc_out_norm.weight", "hc_out_down.weight", "hc_out_up.weight", res_hc, &mut raw, &mut dummy_inj);
            if let Some(ow) = self.f32_vec("output_norm.weight") {
                rms_norm(&raw, ow, c.rms_eps, final_x);
            } else {
                final_x.copy_from_slice(&raw);
            }
        } else {
            let mut raw = vec![0.0f32; c.n_embd];
            for s in 0..hc {
                if (s + 1) * c.n_embd <= res_hc.len() {
                    for d in 0..c.n_embd {
                        raw[d] += res_hc[s * c.n_embd + d] / hc as f32;
                    }
                }
            }
            if let Some(ow) = self.f32_vec("output_norm.weight") {
                rms_norm(&raw, ow, c.rms_eps, final_x);
            } else {
                final_x.copy_from_slice(&raw);
            }
        }
    }

    /// Read the exact pre-`output.weight` hidden vector (`len = n_embd`) produced by the most
    /// recent `eval_tokens_prefill(..., true, false)` or `forward_token` call on `slot`.
    pub fn read_last_final_x(&self, slot: &mut Slot) -> Result<Vec<f32>, String> {
        let d = self.cfg.n_embd;
        let hc = self.cfg.hc_count.max(1);
        if self.has_gpu_stream() {
            let mut final_x = vec![0.0f32; d];
            let got_fx = if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
                ppn.read_slot_final_x(&devs, slot.id, &mut final_x)
            } else if let (Some(dual), Some((d0, d1))) = (&self.dual_stream, self.stream_gpu_pair()) {
                dual.read_slot_final_x(d0, d1, slot.id, &mut final_x)
            } else if let (Some(plan), Some(dev)) = (&self.gpu_stream, self.stream_gpu()) {
                plan.read_slot_final_x(dev, slot.id, &mut final_x)
            } else {
                false
            };
            if got_fx {
                return Ok(final_x);
            }
            let hc_dim = d * hc;
            let mut h_buf = vec![0.0f32; hc_dim];
            let ok = if let (Some(ppn), Some(devs)) = (&self.ppn_stream, self.stream_gpu_list()) {
                ppn.read_slot_h_trunk(&devs, slot.id, &mut h_buf)
            } else if let (Some(dual), Some((d0, d1))) = (&self.dual_stream, self.stream_gpu_pair()) {
                dual.read_slot_h_trunk(d0, d1, slot.id, &mut h_buf)
            } else if let (Some(plan), Some(dev)) = (&self.gpu_stream, self.stream_gpu()) {
                plan.read_slot_h_trunk(dev, slot.id, &mut h_buf)
            } else {
                false
            };
            if !ok {
                return Err("GPU stream failed to read h_trunk residual".to_string());
            }
            final_x.fill(0.0);
            if hc > 1 || self.f32_vec("output_hc_norm.weight").is_some() || self.tinfo("hc_out_norm.weight").is_some() {
                self.collapse_hc_to_final_x(&h_buf, &mut final_x);
            } else if let Some(ow) = self.f32_vec("output_norm.weight") {
                rms_norm(&h_buf[..d], ow, self.cfg.rms_eps, &mut final_x);
            } else {
                final_x.copy_from_slice(&h_buf[..d]);
            }
            Ok(final_x)
        } else if slot.last_final_x.len() == d {
            Ok(slot.last_final_x.clone())
        } else if slot.last_h_nextn.len() == d * hc {
            let mut final_x = vec![0.0f32; d];
            self.collapse_hc_to_final_x(&slot.last_h_nextn, &mut final_x);
            Ok(final_x)
        } else {
            Err("no cached pre-logit hidden vector in slot".to_string())
        }
    }

    pub fn dequant_output_row(&self, tok_id: u32, out: &mut [f32]) -> bool {
        let ti = self.gguf.tensors.get("output.weight")
            .or_else(|| self.gguf.tensors.get("token_embd.weight"));
        let Some(ti) = ti else { return false };
        let cols = ti.cols();
        if (tok_id as usize) >= ti.rows() || out.len() < cols {
            return false;
        }
        let rb = ti.qtype.row_bytes(cols);
        let raw = self.gguf.tensor_bytes(ti);
        dequantize_row(ti.qtype, &raw[tok_id as usize * rb..(tok_id as usize + 1) * rb], &mut out[..cols]);
        true
    }

    /// Run trunk forward on `ctx_tokens` (GPU or CPU), pull `last_h_nextn` back if needed,
    /// then execute MTP block `blk.{n_layers}` through `hc_combine` right before `nextn.hc_head_*`.
    pub fn extract_mtp_post_block_res_hc(&self, slot: &mut Slot, ctx_tokens: &[u32], cur_tok: u32) -> Result<Vec<f32>, String> {
        let c = &self.cfg;
        if c.n_nextn_layers == 0 || ctx_tokens.is_empty() {
            return Err("MTP layers unavailable or empty context".to_string());
        }
        let mtp_l = c.n_layers;
        if mtp_l >= slot.layers.len() {
            return Err("slot missing MTP layer state".to_string());
        }
        let pre = format!("blk.{}", mtp_l);
        let eh_n = format!("{}.nextn.eh_proj.weight", pre);
        let en_n = format!("{}.nextn.enorm.weight", pre);
        let hn_n = format!("{}.nextn.hnorm.weight", pre);
        if self.tinfo(&eh_n).is_none() {
            return Err(format!("missing tensor {}", eh_n));
        }
        slot.reset();
        self.notify_slot_acquired(slot.id, 0);
        self.sync_gpu_slot_after_acquire(slot, 0);
        let _ = self.eval_tokens_prefill(slot, ctx_tokens, false, true);
        let hc = c.hc_count;
        let d = c.n_embd;
        let hc_dim = d * hc;
        if self.has_gpu_stream() {
            let ppn_ctx = self.ppn_stream.as_ref().zip(self.stream_gpu_list());
            let dual_ctx = if ppn_ctx.is_none() {
                self.dual_stream.as_ref().zip(self.stream_gpu_pair())
            } else {
                None
            };
            let single_ctx = if ppn_ctx.is_none() && dual_ctx.is_none() {
                self.gpu_stream.as_ref().zip(self.stream_gpu())
            } else {
                None
            };
            let pos = ctx_tokens.len();
            let mut r_embs = Vec::new();
            let mut r_h_idx = Vec::new();
            let r_pos0 = slot.pending_mtp_refresh.first().map(|x| x.2).unwrap_or(0);
            for &(rtok, rh_idx, _rpos) in &slot.pending_mtp_refresh {
                let mut re = vec![0.0f32; d];
                self.embed_row(rtok, &mut re);
                r_embs.extend_from_slice(&re);
                r_h_idx.push(rh_idx);
            }
            slot.pending_mtp_refresh.clear();
            let mut cur_emb = vec![0.0f32; d];
            self.embed_row(cur_tok, &mut cur_emb);

            let _dual_guard = if dual_ctx.is_some() || ppn_ctx.is_some() {
                Some(self.dual_step_mu.lock().unwrap())
            } else {
                None
            };
            let step_guard = if dual_ctx.is_none() && ppn_ctx.is_none() {
                single_ctx.map(|(p, _)| p.lock_decode_step())
            } else {
                None
            };
            let draft_res = if let Some((ppn, devs)) = ppn_ctx.as_ref() {
                ppn.mtp_refresh_and_draft(devs, slot.id, &r_embs, &r_h_idx, r_pos0, &cur_emb, pos - 1, 1, || {})
            } else if let Some((dual, (dev0, dev1))) = dual_ctx.as_ref() {
                dual.mtp_refresh_and_draft(*dev0, *dev1, slot.id, &r_embs, &r_h_idx, r_pos0, &cur_emb, pos - 1, 1, || {})
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx.as_ref()) {
                sg.mtp_refresh_and_draft(*rocm, &self.cfg, slot.id, &r_embs, &r_h_idx, r_pos0, &cur_emb, pos - 1, 1, || {})
            } else {
                Err("gpu_stream unavailable".to_string())
            };
            drop(step_guard);
            let (ds, _, _) = draft_res?;
            if ds.is_empty() {
                return Err("GPU MTP draft returned empty output (nextn weights missing)".to_string());
            }
            let mut res_hc = vec![0.0f32; hc_dim];
            let ok = if let Some((ppn, devs)) = ppn_ctx.as_ref() {
                ppn.read_mtp_res_hc(devs, &mut res_hc)
            } else if let Some((dual, (dev0, dev1))) = dual_ctx.as_ref() {
                dual.read_mtp_res_hc(*dev0, *dev1, &mut res_hc)
            } else if let Some((plan, rocm)) = single_ctx.as_ref() {
                plan.read_mtp_res_hc(*rocm, &mut res_hc)
            } else {
                false
            };
            drop(_dual_guard);
            if ok {
                return Ok(res_hc);
            }
            return Err("failed to read GPU mtp_res_hc".to_string());
        }
        if slot.last_h_nextn.len() != hc_dim {
            return Err("failed to read trunk residual last_h_nextn".to_string());
        }
        let pos = ctx_tokens.len();
        let mut e = vec![0.0f32; d];
        self.embed_row(cur_tok, &mut e);
        let mut e_norm = vec![0.0f32; d];
        if let Some(ew) = self.f32_vec(&en_n) {
            rms_norm(&e, ew, c.rms_eps, &mut e_norm);
        } else {
            e_norm.copy_from_slice(&e);
        }
        let mut h_norm = vec![0.0f32; hc_dim];
        if let Some(hw) = self.f32_vec(&hn_n) {
            if hw.len() == hc_dim {
                grouped_rms_norm(&slot.last_h_nextn, hw, d, hc, c.rms_eps, &mut h_norm);
            } else {
                h_norm.copy_from_slice(&slot.last_h_nextn);
            }
        } else {
            h_norm.copy_from_slice(&slot.last_h_nextn);
        }
        let mut eh_in = vec![0.0f32; d * 2];
        eh_in[..d].copy_from_slice(&e_norm);
        let mut res_hc = vec![0.0f32; hc_dim];
        for s in 0..hc {
            eh_in[d..].copy_from_slice(&h_norm[s * d..(s + 1) * d]);
            self.linear(&eh_n, &eh_in, &mut res_hc[s * d..(s + 1) * d]);
        }
        let mut block_in = vec![0.0f32; d];
        let mut block_out = vec![0.0f32; d];
        let mut inject = vec![0.0f32; hc];
        self.hc_mix(&pre, "attn", &res_hc, &mut block_in, &mut inject);
        self.run_qwen4_full_attn(mtp_l, &pre, &mut slot.layers[mtp_l], &block_in, pos, &mut block_out);
        self.hc_combine(&mut res_hc, &block_out, &inject);
        self.hc_mix(&pre, "ffn", &res_hc, &mut block_in, &mut inject);
        block_out.fill(0.0);
        if c.n_experts > 0 && self.tinfo(&format!("{}.ffn_gate_inp.weight", pre)).is_some() {
            self.run_moe_ffn(&pre, &block_in, &mut block_out);
        } else {
            self.run_dense_ffn(&pre, &block_in, &mut block_out);
        }
        self.hc_combine(&mut res_hc, &block_out, &inject);
        Ok(res_hc)
    }

    /// Draft 1 speculative token using Qwen4 `nextn` (MTP) block 40 (`eh_proj` per stream).
    pub fn draft_mtp_token(&self, slot: &mut Slot, last_tok: u32, pos: usize) -> Option<u32> {
        let c = &self.cfg;
        if c.n_nextn_layers == 0 || slot.last_h_nextn.len() != c.n_embd * c.hc_count {
            return None;
        }
        let mtp_l = c.n_layers;
        if mtp_l >= slot.layers.len() {
            return None;
        }
        let pre = format!("blk.{}", mtp_l);
        let eh_n = format!("{}.nextn.eh_proj.weight", pre);
        let en_n = format!("{}.nextn.enorm.weight", pre);
        let hn_n = format!("{}.nextn.hnorm.weight", pre);
        if self.tinfo(&eh_n).is_none() {
            return None;
        }
        let hc = c.hc_count;
        let d = c.n_embd;
        let mut e = vec![0.0f32; d];
        self.embed_row(last_tok, &mut e);
        let mut e_norm = vec![0.0f32; d];
        if let Some(ew) = self.f32_vec(&en_n) {
            rms_norm(&e, ew, c.rms_eps, &mut e_norm);
        } else {
            e_norm.copy_from_slice(&e);
        }
        let mut h_norm = vec![0.0f32; d * hc];
        if let Some(hw) = self.f32_vec(&hn_n) {
            if hw.len() == d * hc {
                grouped_rms_norm(&slot.last_h_nextn, hw, d, hc, c.rms_eps, &mut h_norm);
            } else {
                h_norm.copy_from_slice(&slot.last_h_nextn);
            }
        } else {
            h_norm.copy_from_slice(&slot.last_h_nextn);
        }
        // Per-stream concat [e_norm; h_norm[s]] -> eh_proj ([2*d -> d])
        let mut eh_in = vec![0.0f32; d * 2];
        eh_in[..d].copy_from_slice(&e_norm);
        let mut res_hc = vec![0.0f32; d * hc];
        for s in 0..hc {
            eh_in[d..].copy_from_slice(&h_norm[s * d..(s + 1) * d]);
            self.linear(&eh_n, &eh_in, &mut res_hc[s * d..(s + 1) * d]);
        }
        let mut block_in = vec![0.0f32; d];
        let mut block_out = vec![0.0f32; d];
        let mut inject = vec![0.0f32; hc];
        self.hc_mix(&pre, "attn", &res_hc, &mut block_in, &mut inject);
        self.run_qwen4_full_attn(mtp_l, &pre, &mut slot.layers[mtp_l], &block_in, pos, &mut block_out);
        self.hc_combine(&mut res_hc, &block_out, &inject);
        self.hc_mix(&pre, "ffn", &res_hc, &mut block_in, &mut inject);
        block_out.fill(0.0);
        if c.n_experts > 0 && self.tinfo(&format!("{}.ffn_gate_inp.weight", pre)).is_some() {
            self.run_moe_ffn(&pre, &block_in, &mut block_out);
        } else {
            self.run_dense_ffn(&pre, &block_in, &mut block_out);
        }
        self.hc_combine(&mut res_hc, &block_out, &inject);
        slot.last_h_nextn = res_hc.clone();
        let mut final_x = vec![0.0f32; d];
        let mut dummy = vec![0.0f32; hc];
        self.hc_mix_named(
            &format!("{}.nextn.hc_head_norm.weight", pre),
            &format!("{}.nextn.hc_head_down.weight", pre),
            &format!("{}.nextn.hc_head_up.weight", pre),
            &res_hc,
            &mut final_x,
            &mut dummy,
        );
        let logits = self.project_logits_raw(&final_x);
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i as u32)
    }

    fn hc_mix(&self, pre: &str, kind: &str, res_hc: &[f32], out: &mut [f32], inject: &mut [f32]) {
        let norm_n = format!("{}.hc_{}_norm.weight", pre, kind);
        let fallback_n = format!("{}.{}_norm.weight", pre, kind);
        let di_n = format!("{}.hc_{}_down_inject.weight", pre, kind);
        let up_n = format!("{}.hc_{}_up.weight", pre, kind);
        let n_name = if self.f32_vec(&norm_n).is_some() { norm_n } else { fallback_n };
        self.hc_mix_named(&n_name, &di_n, &up_n, res_hc, out, inject);
    }

    fn hc_mix_named(&self, norm_n: &str, di_n: &str, up_n: &str, res_hc: &[f32], out: &mut [f32], inject: &mut [f32]) {
        let c = &self.cfg;
        let hc = c.hc_count;
        let d = c.n_embd;
        let mut xn = vec![0.0f32; d * hc];
        if let Some(nw) = self.f32_vec(norm_n) {
            if nw.len() == d * hc {
                grouped_rms_norm(res_hc, nw, d, hc, c.rms_eps, &mut xn);
            } else if nw.len() == d {
                for s in 0..hc {
                    rms_norm(&res_hc[s * d..(s + 1) * d], nw, c.rms_eps, &mut xn[s * d..(s + 1) * d]);
                }
            } else {
                xn.copy_from_slice(res_hc);
            }
        } else {
            xn.copy_from_slice(res_hc);
        }

        if let (Some(di_ti), Some(_up_ti)) = (self.tinfo(di_n), self.tinfo(up_n)) {
            let total_rows = di_ti.rows();
            let mut lo_inj = vec![0.0f32; total_rows];
            self.linear(di_n, &xn, &mut lo_inj);
            for v in &mut lo_inj {
                *v /= hc as f32;
            }
            // Handle both `down_inject` (rows = lr + hc, e.g. 260) and `down`-only (rows = lr, e.g. 256 on output_hc/nextn).
            let has_inject = total_rows >= c.hc_low_rank + hc;
            let lr = if has_inject { total_rows - hc } else { total_rows };
            let mut lo_act = vec![0.0f32; lr];
            for i in 0..lr {
                lo_act[i] = silu(lo_inj[i]);
            }
            if has_inject {
                for i in 0..hc {
                    inject[i] = lo_inj.get(lr + i).copied().unwrap_or(0.0);
                }
            } else {
                inject.fill(0.0);
            }
            let mut gate = vec![0.0f32; d * hc];
            self.linear(up_n, &lo_act, &mut gate);
            out.fill(0.0);
            for s in 0..hc {
                for i in 0..d {
                    out[i] += xn[s * d + i] * sigmoid(gate[s * d + i]) / hc as f32;
                }
            }
        } else {
            // Clean default when hyper-connection projections aren't present in a mini fixture.
            inject.fill(0.0);
            out.fill(0.0);
            for s in 0..hc {
                for i in 0..d {
                    out[i] += xn[s * d + i] / hc as f32;
                }
            }
        }
    }

    fn hc_combine(&self, res_hc: &mut [f32], block_out: &[f32], inject: &[f32]) {
        let d = self.cfg.n_embd;
        for (s, &inj) in inject.iter().enumerate() {
            let g = 2.0 * sigmoid(inj);
            let dst = &mut res_hc[s * d..(s + 1) * d];
            for (o, &b) in dst.iter_mut().zip(block_out.iter()) {
                *o += b * g;
            }
        }
    }

    fn apply_ple_if_present(
        &self,
        pre: &str,
        layer_kv: &mut crate::kv_cache::LayerKvCache,
        hist: &[u32],
        res_hc: &mut [f32],
    ) {
        let key_n = format!("{}.ple_key.weight", pre);
        let val_n = format!("{}.ple_value.weight", pre);
        let Some(emb_ti) = self.tinfo("per_layer_token_embd.weight") else { return };
        if self.tinfo(&key_n).is_none() || self.tinfo(&val_n).is_none() || hist.is_empty() {
            return;
        }
        let c = &self.cfg;
        let ngram = c.ple_ngram_size.max(2);
        let n_h = c.ple_n_heads.max(1);
        let per_gram = c.ple_heads_per_ngram.max(1);
        let h_dim = emb_ti.cols();
        let ple_rows = emb_ti.rows().max(1);
        let raw_emb = self.gguf.tensor_bytes(emb_ti);
        let rb = emb_ti.qtype.row_bytes(h_dim);

        // Exact upstream qwen4exp.cpp lines 1691-1713 n-gram window & EOS reset
        let mut ctx = vec![c.ple_eos_token as u64; ngram];
        ctx[0] = hist[hist.len() - 1] as u64;
        let mut cut = false;
        for s in 1..ngram {
            if !cut && hist.len() > s {
                let t = hist[hist.len() - 1 - s];
                if t == c.ple_eos_token {
                    cut = true;
                } else {
                    ctx[s] = t as u64;
                }
            } else {
                cut = true;
            }
        }
        let mut ple_emb = vec![0.0f32; h_dim * n_h];
        let bucket_fallback = (ple_rows / n_h).max(1);
        for n in 2..=ngram {
            let mut mixed = ctx[0].wrapping_mul(c.ple_layer_multipliers.first().copied().unwrap_or(23703573157769));
            for j in 1..n {
                let mj = c.ple_layer_multipliers.get(j).copied().unwrap_or(8052911324071);
                mixed ^= ctx[j].wrapping_mul(mj);
            }
            let base_h = (n - 2) * per_gram;
            for g in 0..per_gram {
                let hi = base_h + g;
                if hi >= n_h {
                    break;
                }
                let vsz = c.ple_head_vocab_sizes.get(hi).copied().unwrap_or(bucket_fallback as u64).max(1);
                let off = c.ple_head_offsets.get(hi).copied().unwrap_or((hi * bucket_fallback) as u64);
                let row_idx = ((mixed % vsz).wrapping_add(off) as usize).min(ple_rows - 1);
                dequantize_row(
                    emb_ti.qtype,
                    &raw_emb[row_idx * rb..(row_idx + 1) * rb],
                    &mut ple_emb[hi * h_dim..(hi + 1) * h_dim],
                );
            }
        }

        let hc = c.hc_count;
        let d = c.n_embd;
        let hc_dim = d * hc;
        let mut key = vec![0.0f32; hc_dim];
        let mut val = vec![0.0f32; d];
        self.linear(&key_n, &ple_emb, &mut key);
        self.linear(&val_n, &ple_emb, &mut val);

        let mut key_n_buf = vec![0.0f32; hc_dim];
        if let Some(knw) = self.f32_vec(&format!("{}.ple_norm_key.weight", pre)) {
            if knw.len() == hc_dim {
                grouped_rms_norm(&key, knw, d, hc, c.rms_eps, &mut key_n_buf);
            } else {
                key_n_buf.copy_from_slice(&key);
            }
        } else {
            key_n_buf.copy_from_slice(&key);
        }
        let mut query_n_buf = vec![0.0f32; hc_dim];
        if let Some(qnw) = self.f32_vec(&format!("{}.ple_norm_query.weight", pre)) {
            if qnw.len() == hc_dim {
                grouped_rms_norm(res_hc, qnw, d, hc, c.rms_eps, &mut query_n_buf);
            } else {
                query_n_buf.copy_from_slice(res_hc);
            }
        } else {
            query_n_buf.copy_from_slice(res_hc);
        }

        // Per-stream dot scaled 1/sqrt(n_embd) -> signed-sqrt sigmoid gate -> broadcast value
        let scale = 1.0 / (d as f32).sqrt();
        let mut gated = vec![0.0f32; hc_dim];
        for s in 0..hc {
            let ks = &key_n_buf[s * d..(s + 1) * d];
            let qs = &query_n_buf[s * d..(s + 1) * d];
            let dot: f32 = ks.iter().zip(qs.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
            let sg = if dot >= 0.0 { dot.max(1e-6).sqrt() } else { -(-dot).max(1e-6).sqrt() };
            let gate = sigmoid(sg);
            let dst = &mut gated[s * d..(s + 1) * d];
            for (o, &vi) in dst.iter_mut().zip(val.iter()) {
                *o = vi * gate;
            }
        }

        let mut normed = vec![0.0f32; hc_dim];
        if let Some(cnw) = self.f32_vec(&format!("{}.ple_norm_conv.weight", pre)) {
            if cnw.len() == hc_dim {
                grouped_rms_norm(&gated, cnw, d, hc, c.rms_eps, &mut normed);
            } else {
                normed.copy_from_slice(&gated);
            }
        } else {
            normed.copy_from_slice(&gated);
        }

        // Exact dilated depthwise causal conv (`dil = ngram_size`, `hist_len = (K-1)*dil`)
        let ks = c.ple_conv_kernel;
        let dil = ngram;
        let hist_len = ks.saturating_sub(1) * dil;
        if let Some(cw) = self.f32_vec(&format!("{}.ple_conv1d.weight", pre)) {
            if ks > 1 && hist_len > 0 && layer_kv.ple_conv_state.len() == hc_dim * hist_len {
                for ch in 0..hc_dim {
                    let st = &mut layer_kv.ple_conv_state[ch * hist_len..(ch + 1) * hist_len];
                    let w_base = ch * ks;
                    let mut sum = normed[ch] * cw.get(w_base + ks - 1).copied().unwrap_or(1.0);
                    for k in 0..(ks - 1) {
                        sum += st[k * dil] * cw.get(w_base + k).copied().unwrap_or(0.0);
                    }
                    st.copy_within(1..hist_len, 0);
                    st[hist_len - 1] = normed[ch];
                    res_hc[ch] += gated[ch] + silu(sum);
                }
                return;
            }
        }
        for ch in 0..hc_dim {
            res_hc[ch] += gated[ch];
        }
    }

    fn run_qwen4_gated_deltanet(
        &self,
        pre: &str,
        layer_kv: &mut crate::kv_cache::LayerKvCache,
        x: &[f32],
        out: &mut [f32],
    ) {
        let c = &self.cfg;
        let nk = c.ssm_group_count;
        let nv = c.ssm_time_step_rank;
        let hd = c.ssm_state_size;
        let qk_dim = nk * hd;
        let v_dim = c.ssm_inner_size;
        let conv_dim = qk_dim * 2 + v_dim;

        let qkv_n = format!("{}.attn_qkv.weight", pre);
        let qkvz_n = format!("{}.attn_qkv_z.weight", pre);
        let qkvg_n = format!("{}.attn_qkv_gate.weight", pre);
        let mut qkv = vec![0.0f32; conv_dim];
        let mut z = vec![0.0f32; v_dim];
        if self.tinfo(&qkvg_n).is_some() {
            let mut mixed = vec![0.0f32; conv_dim + v_dim];
            self.linear(&qkvg_n, x, &mut mixed);
            qkv.copy_from_slice(&mixed[..conv_dim]);
            z.copy_from_slice(&mixed[conv_dim..]);
        } else if self.tinfo(&qkvz_n).is_some() {
            let mut mixed = vec![0.0f32; conv_dim + v_dim];
            self.linear(&qkvz_n, x, &mut mixed);
            qkv.copy_from_slice(&mixed[..conv_dim]);
            z.copy_from_slice(&mixed[conv_dim..]);
        } else if self.linear(&qkv_n, x, &mut qkv) {
            self.linear(&format!("{}.attn_gate.weight", pre), x, &mut z);
        } else {
            return;
        }

        // Depthwise causal conv1d + SiLU
        let ks = c.ssm_conv_kernel;
        let mut conv_out = vec![0.0f32; conv_dim];
        if let Some(cw) = self.f32_vec(&format!("{}.ssm_conv1d.weight", pre)) {
            if ks > 1 && layer_kv.conv_state.len() == conv_dim * (ks - 1) {
                for d in 0..conv_dim {
                    let mut sum = qkv[d] * cw.get(d * ks + ks - 1).copied().unwrap_or(1.0);
                    for j in 0..(ks - 1) {
                        sum += layer_kv.conv_state[d * (ks - 1) + j] * cw.get(d * ks + j).copied().unwrap_or(0.0);
                    }
                    for j in 0..(ks - 2) {
                        layer_kv.conv_state[d * (ks - 1) + j] = layer_kv.conv_state[d * (ks - 1) + j + 1];
                    }
                    if ks >= 2 {
                        layer_kv.conv_state[d * (ks - 1) + ks - 2] = qkv[d];
                    }
                    conv_out[d] = silu(sum);
                }
            } else {
                for d in 0..conv_dim {
                    conv_out[d] = silu(qkv[d]);
                }
            }
        } else {
            for d in 0..conv_dim {
                conv_out[d] = silu(qkv[d]);
            }
        }

        let mut q = conv_out[..qk_dim].to_vec();
        let mut k = conv_out[qk_dim..2 * qk_dim].to_vec();
        let v = &conv_out[2 * qk_dim..conv_dim];

        // L2-normalize q & k per head (exact delta-net-base.cpp)
        for h in 0..nk {
            let qs = &mut q[h * hd..(h + 1) * hd];
            let qn = (qs.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            for val in qs.iter_mut() { *val /= qn; }
            let ks_h = &mut k[h * hd..(h + 1) * hd];
            let kn = (ks_h.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            for val in ks_h.iter_mut() { *val /= kn; }
        }

        // beta & alpha gate (exact qwen4exp: gate = softplus(alpha + ssm_dt) * ssm_a)
        let mut beta = vec![0.5f32; nv];
        let mut g = vec![-0.1f32; nv];
        let ba_real = format!("{}.ssm_beta_alpha.weight", pre);
        let ba_alt = format!("{}.ssm_ba.weight", pre);
        let ba_used = if self.tinfo(&ba_real).is_some() { Some(ba_real) } else if self.tinfo(&ba_alt).is_some() { Some(ba_alt) } else { None };
        if let Some(ba_name) = ba_used {
            let mut ba = vec![0.0f32; nv * 2];
            self.linear(&ba_name, x, &mut ba);
            let ssm_a = self.f32_vec(&format!("{}.ssm_a", pre));
            let ssm_dt = self.f32_vec(&format!("{}.ssm_dt.bias", pre));
            for hv in 0..nv {
                beta[hv] = sigmoid(ba[hv]);
                let dt_b = ssm_dt.and_then(|s| s.get(hv).copied()).unwrap_or(0.0);
                let a = ssm_a.and_then(|s| s.get(hv).copied()).unwrap_or(-1.0);
                g[hv] = softplus(ba[nv + hv] + dt_b) * a;
            }
        } else {
            let mut beta_raw = vec![0.0f32; nv];
            let mut alpha_raw = vec![0.0f32; nv];
            let _ = self.linear(&format!("{}.attn_beta.weight", pre), x, &mut beta_raw);
            let _ = self.linear(&format!("{}.attn_alpha.weight", pre), x, &mut alpha_raw);
            let ssm_a = self.f32_vec(&format!("{}.ssm_a", pre));
            let ssm_dt = self.f32_vec(&format!("{}.ssm_dt.bias", pre));
            for hv in 0..nv {
                beta[hv] = sigmoid(beta_raw[hv]);
                let dt_b = ssm_dt.and_then(|s| s.get(hv).copied()).unwrap_or(0.0);
                let a = ssm_a.and_then(|s| s.get(hv).copied()).unwrap_or(-1.0);
                g[hv] = softplus(alpha_raw[hv] + dt_b) * a;
            }
        }

        let mut core_out = vec![0.0f32; v_dim];
        if layer_kv.ssm_state.len() == nv * hd * hd {
            gated_delta_net_step(&q, &k, v, &g, &beta, &mut layer_kv.ssm_state, hd, nk, nv, &mut core_out);
        }

        // sigmoid(z)-gated RMSNorm (exact qwen4exp build_norm_gated)
        let norm_w = self.f32_vec(&format!("{}.ssm_norm.weight", pre));
        let mut norm_out = vec![0.0f32; v_dim];
        for hv in 0..nv {
            let s = hv * hd;
            if let Some(nw) = norm_w {
                if nw.len() == hd {
                    rms_norm(&core_out[s..s + hd], nw, c.rms_eps, &mut norm_out[s..s + hd]);
                } else {
                    rms_norm_unit(&core_out[s..s + hd], c.rms_eps, &mut norm_out[s..s + hd]);
                }
            } else {
                rms_norm_unit(&core_out[s..s + hd], c.rms_eps, &mut norm_out[s..s + hd]);
            }
            for i in 0..hd {
                norm_out[s + i] *= sigmoid(z[s + i]);
            }
        }
        self.linear(&format!("{}.ssm_out.weight", pre), &norm_out, out);
    }

    fn run_qwen4_full_attn(
        &self,
        layer_idx: usize,
        pre: &str,
        layer_kv: &mut crate::kv_cache::LayerKvCache,
        x: &[f32],
        pos: usize,
        out: &mut [f32],
    ) {
        let c = &self.cfg;
        let q_dim = c.n_heads * c.head_dim;
        let kv_dim = c.kv_dim();
        let wq_n = format!("{}.attn_q.weight", pre);
        let Some(wq_ti) = self.tinfo(&wq_n) else { return };

        let mut q = vec![0.0f32; q_dim];
        let mut gate = vec![0.0f32; q_dim];
        if wq_ti.rows() == q_dim * 2 {
            // Interleaved [q | gate] per head (exact qwen4exp.cpp)
            let mut qg = vec![0.0f32; q_dim * 2];
            self.linear(&wq_n, x, &mut qg);
            for h in 0..c.n_heads {
                let s_qg = h * c.head_dim * 2;
                let s_q = h * c.head_dim;
                q[s_q..s_q + c.head_dim].copy_from_slice(&qg[s_qg..s_qg + c.head_dim]);
                gate[s_q..s_q + c.head_dim].copy_from_slice(&qg[s_qg + c.head_dim..s_qg + c.head_dim * 2]);
            }
        } else {
            self.linear(&wq_n, x, &mut q);
            if self.tinfo(&format!("{}.attn_gate.weight", pre)).is_some() {
                self.linear(&format!("{}.attn_gate.weight", pre), x, &mut gate);
            } else {
                gate.fill(10.0); // sigmoid ~1.0 when ungated
            }
        }
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        self.linear(&format!("{}.attn_k.weight", pre), x, &mut k);
        self.linear(&format!("{}.attn_v.weight", pre), x, &mut v);

        if let Some(qw) = self.f32_vec(&format!("{}.attn_q_norm.weight", pre)) {
            for h in 0..c.n_heads {
                let s = h * c.head_dim;
                let mut tmp = vec![0.0f32; c.head_dim];
                rms_norm(&q[s..s + c.head_dim], qw, c.rms_eps, &mut tmp);
                q[s..s + c.head_dim].copy_from_slice(&tmp);
            }
        }
        if let Some(kw) = self.f32_vec(&format!("{}.attn_k_norm.weight", pre)) {
            for h in 0..c.n_kv_heads {
                let s = h * c.head_dim;
                let mut tmp = vec![0.0f32; c.head_dim];
                rms_norm(&k[s..s + c.head_dim], kw, c.rms_eps, &mut tmp);
                k[s..s + c.head_dim].copy_from_slice(&tmp);
            }
        }

        // IMRoPE (partial NeoX rotary over `rope_dim`)
        apply_rope_neox(&mut q, c.head_dim, c.rope_dim, pos, c.rope_freq_base);
        apply_rope_neox(&mut k, c.head_dim, c.rope_dim, pos, c.rope_freq_base);

        layer_kv.k.write(pos, &k);
        layer_kv.v.write(pos, &v);

        // Exact QSA Lightning Indexer (`qwen4exp.cpp` + `ops.cpp` `ggml_compute_forward_qsa_select`):
        let kpool = c.layer_qsa_kpool(layer_idx);
        let wk_idx_n = format!("{}.indexer.k_proj.weight", pre);
        let wq_idx_n = format!("{}.indexer.q_proj.weight", pre);
        let mut qsa_selected: Option<Vec<usize>> = None;
        if kpool >= 2 && self.tinfo(&wk_idx_n).is_some() && self.tinfo(&wq_idx_n).is_some() {
            let idx_dim = c.idx_key_length;
            let idx_heads = c.idx_head_count;
            let rdim = c.rope_dim.min(idx_dim);
            let mut k_raw = vec![0.0f32; idx_dim];
            self.linear(&wk_idx_n, x, &mut k_raw);
            let need_raw = (pos + 1) * idx_dim;
            if layer_kv.idx_raw_buf.len() < need_raw {
                layer_kv.idx_raw_buf.resize(need_raw, 0.0);
            }
            for (dst, &val) in layer_kv.idx_raw_buf[pos * idx_dim..need_raw].iter_mut().zip(k_raw.iter()) {
                *dst = f16_to_f32(f32_to_f16(val));
            }
            layer_kv.idx_raw_count = pos + 1;

            if (pos + 1) % kpool == 0 {
                let blk = pos / kpool;
                let first_pos = blk * kpool;
                let mut avg = vec![0.0f32; idx_dim];
                let inv_kp = 1.0 / (kpool as f32);
                for m in 0..kpool {
                    let tp = first_pos + m;
                    let src = if tp == pos {
                        &k_raw[..]
                    } else {
                        &layer_kv.idx_raw_buf[tp * idx_dim..(tp + 1) * idx_dim]
                    };
                    for i in 0..idx_dim {
                        avg[i] += src[i] * inv_kp;
                    }
                }
                let mut pooled = vec![0.0f32; idx_dim];
                if let Some(knw) = self.f32_vec(&format!("{}.indexer.k_norm.weight", pre)) {
                    rms_norm(&avg, knw, c.rms_eps, &mut pooled);
                } else {
                    rms_norm_unit(&avg, c.rms_eps, &mut pooled);
                }
                apply_rope_neox(&mut pooled, idx_dim, rdim, first_pos, c.rope_freq_base);
                let need_pool = (blk + 1) * idx_dim;
                if layer_kv.idx_k_pool.len() < need_pool {
                    layer_kv.idx_k_pool.resize(need_pool, 0.0);
                }
                for (dst, &val) in layer_kv.idx_k_pool[blk * idx_dim..need_pool].iter_mut().zip(pooled.iter()) {
                    *dst = f16_to_f32(f32_to_f16(val));
                }
            }

            let n_vis = (pos + 1) / kpool;
            let n_top = c.idx_top_k / kpool;
            if n_vis > n_top && n_top > 0 {
                let mut q_idx = vec![0.0f32; idx_heads * idx_dim];
                self.linear(&wq_idx_n, x, &mut q_idx);
                let qnw = self.f32_vec(&format!("{}.indexer.q_norm.weight", pre));
                for ih in 0..idx_heads {
                    let s = ih * idx_dim;
                    let mut tmp = vec![0.0f32; idx_dim];
                    if let Some(w) = qnw {
                        rms_norm(&q_idx[s..s + idx_dim], w, c.rms_eps, &mut tmp);
                    } else {
                        rms_norm_unit(&q_idx[s..s + idx_dim], c.rms_eps, &mut tmp);
                    }
                    q_idx[s..s + idx_dim].copy_from_slice(&tmp);
                }
                apply_rope_neox(&mut q_idx, idx_dim, rdim, pos, c.rope_freq_base);
                let q_scale = 1.0 / (idx_dim as f32).sqrt();
                let mut blk_scores: Vec<(usize, f32)> = Vec::with_capacity(n_vis);
                for blk in 0..n_vis {
                    let kp = &layer_kv.idx_k_pool[blk * idx_dim..(blk + 1) * idx_dim];
                    let mut sum_relu = 0.0f32;
                    for ih in 0..idx_heads {
                        let qh = &q_idx[ih * idx_dim..(ih + 1) * idx_dim];
                        let dot: f32 = qh.iter().zip(kp.iter()).map(|(a, b)| a * b).sum::<f32>() * q_scale;
                        if dot > 0.0 {
                            sum_relu += dot;
                        }
                    }
                    blk_scores.push((blk, sum_relu));
                }
                blk_scores.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                blk_scores.truncate(n_top);
                let tail_start = n_vis * kpool;
                let mut sel = Vec::with_capacity(n_top * kpool + (pos + 1 - tail_start));
                for &(blk, _) in &blk_scores {
                    for m in 0..kpool {
                        sel.push(blk * kpool + m);
                    }
                }
                for tp in tail_start..=pos {
                    sel.push(tp);
                }
                qsa_selected = Some(sel);
            }
        }

        let mut attn = vec![0.0f32; q_dim];
        if let Some(sel) = qsa_selected.as_deref() {
            self.attend_gqa_selected(&q, layer_kv, sel, c.n_heads, c.n_kv_heads, c.head_dim, &mut attn);
        } else {
            self.attend_gqa(&q, layer_kv, pos, c.n_heads, c.n_kv_heads, c.head_dim, &mut attn);
        }
        for (a, &gv) in attn.iter_mut().zip(gate.iter()) {
            *a *= sigmoid(gv);
        }
        self.linear(&format!("{}.attn_output.weight", pre), &attn, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_gqa(
        &self,
        q: &[f32],
        kv: &crate::kv_cache::LayerKvCache,
        pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        let scale = 1.0 / (head_dim as f32).sqrt();
        self.attend_gqa_scaled(q, kv, pos, n_heads, n_kv_heads, head_dim, scale, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_gqa_scaled(
        &self,
        q: &[f32],
        kv: &crate::kv_cache::LayerKvCache,
        pos: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        out: &mut [f32],
    ) {
        let start = if kv.sliding_window > 0 {
            (pos + 1).saturating_sub(kv.sliding_window)
        } else {
            0
        };
        let positions: Vec<usize> = (start..=pos).map(|t| kv.phys_pos(t)).collect();
        self.attend_gqa_selected_scaled(q, kv, &positions, n_heads, n_kv_heads, head_dim, scale, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_gqa_selected(
        &self,
        q: &[f32],
        kv: &crate::kv_cache::LayerKvCache,
        positions: &[usize],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        out: &mut [f32],
    ) {
        let scale = 1.0 / (head_dim as f32).sqrt();
        self.attend_gqa_selected_scaled(q, kv, positions, n_heads, n_kv_heads, head_dim, scale, out);
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_gqa_selected_scaled(
        &self,
        q: &[f32],
        kv: &crate::kv_cache::LayerKvCache,
        positions: &[usize],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        scale: f32,
        out: &mut [f32],
    ) {
        let group = (n_heads / n_kv_heads).max(1);
        let n_pos = positions.len();
        let mut k_tmp = vec![0.0f32; head_dim];
        let mut v_tmp = vec![0.0f32; head_dim];
        let mut scores = vec![0.0f32; n_pos];

        for h in 0..n_heads {
            let kvh = h / group;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let kv_off = kvh * head_dim;
            for (si, &t) in positions.iter().enumerate() {
                kv.k.read_head_into(t, kv.kv_dim, kv_off, &mut k_tmp);
                let mut dot = 0.0f32;
                for i in 0..head_dim {
                    dot += qh[i] * k_tmp[i];
                }
                scores[si] = dot * scale;
            }
            softmax_inplace(&mut scores);
            let oh = &mut out[h * head_dim..(h + 1) * head_dim];
            oh.fill(0.0);
            for (&t, &w) in positions.iter().zip(scores.iter()) {
                kv.v.read_head_into(t, kv.kv_dim, kv_off, &mut v_tmp);
                for i in 0..head_dim {
                    oh[i] += w * v_tmp[i];
                }
            }
        }
    }

    fn run_dense_ffn(&self, pre: &str, x: &[f32], out: &mut [f32]) {
        let use_gelu = self.cfg.ffn_use_gelu;
        let act = |v: f32| if use_gelu { gelu(v) } else { silu(v) };
        let gate_n = format!("{}.ffn_gate.weight", pre);
        let up_n = format!("{}.ffn_up.weight", pre);
        let gu_n = format!("{}.ffn_gate_up.weight", pre);
        let down_n = format!("{}.ffn_down.weight", pre);
        if let Some(gt) = self.tinfo(&gate_n) {
            let n_ff = gt.rows();
            let mut g = vec![0.0f32; n_ff];
            let mut u = vec![0.0f32; n_ff];
            self.linear(&gate_n, x, &mut g);
            self.linear(&up_n, x, &mut u);
            for (gi, &ui) in g.iter_mut().zip(u.iter()) {
                *gi = act(*gi) * ui;
            }
            self.linear(&down_n, &g, out);
        } else if let Some(gut) = self.tinfo(&gu_n) {
            let n_ff = gut.rows() / 2;
            if n_ff > 0 {
                let mut gu = vec![0.0f32; n_ff * 2];
                self.linear(&gu_n, x, &mut gu);
                let mut h = vec![0.0f32; n_ff];
                for i in 0..n_ff {
                    h[i] = act(gu[i]) * gu[n_ff + i];
                }
                self.linear(&down_n, &h, out);
            }
        } else if let Some(ut) = self.tinfo(&up_n) {
            // GLM-4 dense packs [gate; up] into `ffn_up.weight` with no separate `ffn_gate.weight`.
            let n_ff = ut.rows() / 2;
            if n_ff > 0 && ut.rows() % 2 == 0 {
                let mut gu = vec![0.0f32; n_ff * 2];
                self.linear(&up_n, x, &mut gu);
                let mut h = vec![0.0f32; n_ff];
                for i in 0..n_ff {
                    h[i] = act(gu[i]) * gu[n_ff + i];
                }
                self.linear(&down_n, &h, out);
            }
        }
    }

    /// Concurrent GPU+CPU top-K MoE layer + optional shared expert.
    fn run_moe_ffn(&self, pre: &str, x: &[f32], out: &mut [f32]) {
        let c = &self.cfg;
        let mut router = vec![0.0f32; c.n_experts];
        if !self.linear(&format!("{}.ffn_gate_inp.weight", pre), x, &mut router) {
            return;
        }
        self.run_moe_ffn_with_logits(pre, x, &router, out, true);
    }

    fn run_moe_ffn_with_logits(
        &self,
        pre: &str,
        x: &[f32],
        router_logits: &[f32],
        out: &mut [f32],
        allow_shexp: bool,
    ) {
        let c = &self.cfg;
        let use_gelu = c.ffn_use_gelu;
        let act = |v: f32| if use_gelu { gelu(v) } else { silu(v) };
        let n_exp = c.n_experts;
        let top_k = c.n_experts_used.min(n_exp).max(1);
        let mut probs = router_logits.to_vec();
        if c.expert_gating_sigmoid {
            for p in &mut probs {
                *p = sigmoid(*p);
            }
        } else {
            softmax_inplace(&mut probs);
        }
        let exp_b = self
            .f32_vec(&format!("{}.exp_probs_b.bias", pre))
            .or_else(|| self.f32_vec(&format!("{}.ffn_exp_probs_b.bias", pre)))
            .or_else(|| self.f32_vec(&format!("{}.exp_probs_b.weight", pre)));
        let mut ranked: Vec<(usize, f32, f32)> = probs
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, p, p + exp_b.and_then(|b| b.get(i).copied()).unwrap_or(0.0)))
            .collect();
        ranked.sort_by(|a, b| {
            b.2.partial_cmp(&a.2)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(top_k);
        if c.expert_weights_norm {
            let wsum: f32 = ranked.iter().map(|&(_, w, _)| w).sum();
            if wsum > 0.0 {
                for (_, w, _) in &mut ranked {
                    *w /= wsum;
                }
            }
        }
        if (c.expert_weights_scale - 1.0).abs() > 1e-7 {
            let sc = c.expert_weights_scale;
            for (_, w, _) in &mut ranked {
                *w *= sc;
            }
        }
        let exp_ids: Vec<usize> = ranked.iter().map(|&(i, _, _)| i).collect();

        let gate_n = format!("{}.ffn_gate_exps.weight", pre);
        let up_n = format!("{}.ffn_up_exps.weight", pre);
        let gu_n = format!("{}.ffn_gate_up_exps.weight", pre);
        let down_n = format!("{}.ffn_down_exps.weight", pre);
        if let (Some(gti), Some(uti), Some(dti)) = (self.tinfo(&gate_n), self.tinfo(&up_n), self.tinfo(&down_n)) {
            let ff = gti.rows();
            let g_slots = if self.gpu_bufs.contains_key(&gate_n) {
                ((top_k as f32) * self.engine.gpu_ratio).round() as usize
            } else {
                0
            };
            let mut g_outs = vec![Vec::new(); top_k];
            let mut u_outs = vec![Vec::new(); top_k];
            self.engine.moe_batch_forward(
                gti.qtype, self.gguf.tensor_bytes(gti), self.gpu_bufs.get(&gate_n),
                gti.cols(), ff, &exp_ids, g_slots, x, &mut g_outs,
            );
            self.engine.moe_batch_forward(
                uti.qtype, self.gguf.tensor_bytes(uti), self.gpu_bufs.get(&up_n),
                uti.cols(), ff, &exp_ids, g_slots, x, &mut u_outs,
            );
            let mut d_tmp = vec![0.0f32; c.n_embd];
            let down_gbuf = self.gpu_bufs.get(&down_n);
            for s in 0..top_k {
                let mut h = vec![0.0f32; ff];
                for i in 0..ff {
                    h[i] = act(g_outs[s][i]) * u_outs[s][i];
                }
                let eid = exp_ids[s];
                let rw = ranked[s].1;
                let gpu_done = if s < g_slots {
                    match down_gbuf {
                        Some(GpuTensorBuf::Single(gb)) => {
                            if let Some(gpu) = &self.engine.gpu {
                                gpu.submit_gemv_async(dti.qtype, gb, dti.cols(), eid * c.n_embd, c.n_embd, &h).is_ok()
                                    && gpu.wait_gemv_async(&mut d_tmp).is_ok()
                            } else {
                                false
                            }
                        }
                        Some(GpuTensorBuf::ShardedExperts { buf0, buf1, mid_exp }) => {
                            if eid < *mid_exp {
                                if let Some(g0) = &self.engine.gpu {
                                    g0.submit_gemv_async(dti.qtype, buf0, dti.cols(), eid * c.n_embd, c.n_embd, &h).is_ok()
                                        && g0.wait_gemv_async(&mut d_tmp).is_ok()
                                } else {
                                    false
                                }
                            } else if let Some(g1) = &self.engine.gpu_peer {
                                g1.submit_gemv_async(dti.qtype, buf1, dti.cols(), (eid - *mid_exp) * c.n_embd, c.n_embd, &h).is_ok()
                                    && g1.wait_gemv_async(&mut d_tmp).is_ok()
                            } else {
                                false
                            }
                        }
                        _ => false,
                    }
                } else {
                    false
                };
                if !gpu_done {
                    self.engine.cpu.matvec(
                        dti.qtype, self.gguf.tensor_bytes(dti), dti.cols(),
                        eid * c.n_embd, &h, &mut d_tmp,
                    );
                }
                for (o, &d) in out.iter_mut().zip(d_tmp.iter()) {
                    *o += d * rw;
                }
            }
        } else if let (Some(guti), Some(dti)) = (self.tinfo(&gu_n), self.tinfo(&down_n)) {
            let ff = guti.rows() / 2;
            let raw_gu = self.gguf.tensor_bytes(guti);
            let raw_dn = self.gguf.tensor_bytes(dti);
            let mut gu_tmp = vec![0.0f32; ff * 2];
            let mut h = vec![0.0f32; ff];
            let mut d_tmp = vec![0.0f32; c.n_embd];
            for s in 0..top_k {
                let eid = exp_ids[s];
                let rw = ranked[s].1;
                self.engine.cpu.matvec(
                    guti.qtype, raw_gu, guti.cols(),
                    eid * ff * 2, x, &mut gu_tmp,
                );
                for i in 0..ff {
                    h[i] = act(gu_tmp[i]) * gu_tmp[ff + i];
                }
                self.engine.cpu.matvec(
                    dti.qtype, raw_dn, dti.cols(),
                    eid * c.n_embd, &h, &mut d_tmp,
                );
                for (o, &d) in out.iter_mut().zip(d_tmp.iter()) {
                    *o += d * rw;
                }
            }
        }

        if !allow_shexp {
            return;
        }
        // Optional shared expert (sigmoid gate on qwen4exp, un-gated additive on glm4moe)
        let sg_n = format!("{}.ffn_gate_shexp.weight", pre);
        let su_n = format!("{}.ffn_up_shexp.weight", pre);
        let sd_n = format!("{}.ffn_down_shexp.weight", pre);
        if let Some(st) = self.tinfo(&sg_n) {
            let ff_s = st.rows();
            let mut sg = vec![0.0f32; ff_s];
            let mut su = vec![0.0f32; ff_s];
            let mut sd = vec![0.0f32; c.n_embd];
            self.linear(&sg_n, x, &mut sg);
            self.linear(&su_n, x, &mut su);
            for (gi, &ui) in sg.iter_mut().zip(su.iter()) {
                *gi = act(*gi) * ui;
            }
            self.linear(&sd_n, &sg, &mut sd);
            let ginp_n = format!("{}.ffn_gate_inp_shexp.weight", pre);
            let scale = if let Some(gw) = self.f32_vec(&ginp_n) {
                let dot: f32 = gw.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
                sigmoid(dot)
            } else if let Some(ginp) = self.tinfo(&ginp_n) {
                let mut sc = [0.0f32; 1];
                self.engine.linear_forward(ginp.qtype, self.gguf.tensor_bytes(ginp), None, ginp.cols(), 1, x, &mut sc, Some(0.0));
                sigmoid(sc[0])
            } else {
                1.0
            };
            for (o, &d) in out.iter_mut().zip(sd.iter()) {
                *o += d * scale;
            }
        }
    }

    fn project_logits_raw(&self, xn: &[f32]) -> Vec<f32> {
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        if !self.linear("output.weight", xn, &mut logits) {
            self.linear("token_embd.weight", xn, &mut logits);
            if let Some(ref lora) = self.gguf.lora {
                lora.apply_cpu("output.weight", xn, &mut logits);
            }
        }
        let scale = self.cfg.logit_scale;
        let cap = self.cfg.final_logit_softcap;
        if (scale - 1.0).abs() > 1e-7 || cap > 0.0 {
            let inv_cap = if cap > 0.0 { 1.0 / cap } else { 0.0 };
            for v in &mut logits {
                let mut x = *v * scale;
                if cap > 0.0 {
                    x = cap * (x * inv_cap).tanh();
                }
                *v = x;
            }
        }
        logits
    }

    #[allow(dead_code)]
    fn project_logits(&self, x: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let mut xn = vec![0.0f32; c.n_embd];
        if let Some(ow) = self.f32_vec("output_norm.weight") {
            rms_norm(x, ow, c.rms_eps, &mut xn);
        } else {
            xn.copy_from_slice(x);
        }
        self.project_logits_raw(&xn)
    }

    /// True draft-then-verify batched DFlash2 block-diffusion decode cycle (`b_cnt = 1..=block_size`).
    /// Runs DFlash2 `draft_block`, verifies all drafts in ONE target forward pass (`q4_gemm_q4_k_b16`),
    /// injects committed target features back into DFlash2 SWA ring KV, and supports BOTH greedy and
    /// exact lossless Leviathan stochastic rejection sampling!
    pub fn gpu_dflash_step_with_sampler(
        &self,
        slot: &mut Slot,
        cur_tok: u32,
        n_draft: usize,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        params: &crate::sampler::SamplingParams,
    ) -> Result<(usize, usize, Vec<u32>), String> {
        let Some(df) = &self.dflash else {
            return Err("dflash2 engine unavailable".to_string());
        };
        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        if dual_ctx.is_none() && single_ctx.is_none() {
            return Err("gpu_stream unavailable".to_string());
        }
        let pos = slot.n_past;
        if pos >= slot.n_ctx {
            return Err("invalid slot pos for dflash step".to_string());
        }
        let d = self.cfg.n_embd;
        let is_qwen4 = self.cfg.arch.is_qwen4();
        let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
        let has_ple = is_qwen4 && self.tinfo("per_layer_token_embd.weight").is_some();
        let max_d = df.block_size().saturating_sub(1).min(MAX_LOGIT_B - 1);
        let eff_max_raw = n_draft.min(max_d).min(slot.n_ctx.saturating_sub(pos + 1));
        let allow_max15 = {
            static M15: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *M15.get_or_init(|| std::env::var("FERRUM_DFLASH_MAX15").ok().as_deref() == Some("1"))
        };
        let eff_p_min = params
            .spec_p_min_override
            .unwrap_or(self.opts.spec_draft_p_min)
            .clamp(0.0, 1.0);
        let eff_top_k = params.spec_top_k_override.or(self.opts.spec_draft_top_k);
        let mut eff_max = eff_max_raw;
        if self.cfg.n_experts > 0
            && eff_max > 7
            && ((eff_p_min >= 0.40 && !allow_max15) || slot.mtp_accept_ema < 0.72)
        {
            eff_max = 7;
        }
        if self.cfg.n_experts > 0
            && eff_max > 3
            && slot.tokens.len() >= 16
            && slot.mtp_accept_ema > 0.0
            && slot.mtp_accept_ema < 0.25
        {
            eff_max = 3;
        }
        // Adaptive draft budget: shrink (or disable) speculation when the
        // per-depth conditional acceptance cannot pay for the extra
        // verify positions (mapped-MoE union reads). See spec_adapt.rs.
        // Dense (non-MoE) targets verify the whole DFlash2 block at ~constant cost (WMMA tiles /
        // single weight pass), so the MoE mapped-read cost model would only throttle them; they
        // keep the configured budget unless FERRUM_SPEC_ADAPT=1 forces adaptation.
        let adapt_here = self.cfg.n_experts > 0
            || std::env::var("FERRUM_SPEC_ADAPT").ok().as_deref() == Some("1");
        if adapt_here && crate::spec_adapt::spec_adapt_enabled() && eff_max > 0 {
            eff_max = slot
                .spec_adapt
                .choose(eff_max, self.spec_cost_alpha());
        }

        let _dual_guard = dual_ctx.map(|_| self.dual_step_mu.lock().unwrap());
        let step_guard = if dual_ctx.is_none() {
            single_ctx.map(|(plan, _)| plan.lock_decode_step())
        } else {
            None
        };

        let prof = {
            static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *P.get_or_init(|| std::env::var("FERRUM_DFLASH_PROF").ok().as_deref() == Some("1"))
        };
        let t0 = if prof { Some(std::time::Instant::now()) } else { None };
        let mut cur_emb = vec![0.0f32; d];
        self.embed_row(cur_tok, &mut cur_emb);

        let rng_seed = params.seed.wrapping_add((pos as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut tree_nodes: Vec<crate::gpu_stream::DraftTreeNode> = if eff_max > 0 {
            let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));
            df.draft_block(
                single_ctx,
                t_dual,
                slot.id,
                cur_tok,
                &cur_emb,
                pos,
                eff_max,
                eff_p_min,
                eff_top_k,
                params.temperature,
                rng_seed,
            )?
        } else {
            Vec::new()
        };
        if let Some((_, rocm)) = single_ctx {
            crate::gpu_stream::debug_sync_checkpoint(rocm, &format!("step_after_draft pos={} eff_max={} nodes={}", pos, eff_max, tree_nodes.len()));
        }
        let t_after_draft = t0.map(|_| std::time::Instant::now());

        if !tree_nodes.is_empty()
            && self.cfg.n_experts == 0
            && params.temperature <= 1e-5
            && std::env::var("FERRUM_DFLASH_NGRAM_GRAFT").ok().as_deref() == Some("1") // Phase10 lab: graft hurt n7 (-1.63 tok/s), opt-in only
        {
            let tail_start = slot.tokens.len().saturating_sub(8191);
            let mut lookup = Vec::with_capacity(slot.tokens.len() - tail_start + 1);
            lookup.extend_from_slice(&slot.tokens[tail_start..]);
            lookup.push(cur_tok);
            if let Some((n_match, ng)) = self.propose_ngram_strong(&lookup, 5) {
                let cap = eff_max.min(if eff_max <= 7 { 7 } else { 15 });
                let max_g = if n_match >= 4 { 3 } else { 2 };
                graft_ngram_into_tree(&mut tree_nodes, &ng, max_g, cap);
            }
        }

        let mut used_ngram_fallback = false;
        if tree_nodes.is_empty() && self.opts.spec_ngram_fallback && eff_max > 0 {
            let tail_start = slot.tokens.len().saturating_sub(8191);
            let mut lookup = Vec::with_capacity(slot.tokens.len() - tail_start + 1);
            lookup.extend_from_slice(&slot.tokens[tail_start..]);
            lookup.push(cur_tok);
            let ng = self.propose_ngram_drafts(&lookup, eff_max.min(6));
            if !ng.is_empty() {
                tree_nodes = ng
                    .into_iter()
                    .enumerate()
                    .map(|(i, tok)| crate::gpu_stream::DraftTreeNode {
                        tok,
                        parent: i,
                        depth: i + 1,
                        is_primary_sample: false,
                        q_dist: Vec::new(),
                    })
                    .collect();
                used_ngram_fallback = true;
            }
        }

        let b_cnt = 1 + tree_nodes.len();
        let mut emb_batch = vec![0.0f32; b_cnt * d];
        emb_batch[..d].copy_from_slice(&cur_emb);
        for (i, nd) in tree_nodes.iter().enumerate() {
            self.embed_row(nd.tok, &mut emb_batch[(i + 1) * d..(i + 2) * d]);
        }
        let base_hist_len = slot.ple_token_hist.len();
        let mut ple_batch = if has_ple { vec![0.0f32; b_cnt * ple_in_dim] } else { Vec::new() };
        if is_qwen4 {
            slot.ple_token_hist.push(cur_tok);
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple_batch[..ple_in_dim]);
            }
            for (i, nd) in tree_nodes.iter().enumerate() {
                slot.ple_token_hist.push(nd.tok);
                if has_ple {
                    self.gather_ple_row(&slot.ple_token_hist, &mut ple_batch[(i + 1) * ple_in_dim..(i + 2) * ple_in_dim]);
                }
            }
        }

        let is_linear_tree = tree_nodes.iter().enumerate().all(|(i, n)| n.parent == i && n.depth == i + 1);
        let (tree_depths_packed, tree_anc_packed) = if is_linear_tree {
            (0u64, 0u64)
        } else {
            // 4-bit nibble packing supports up to 16 batch entries (`b = 0..15`, depth/parent in 0..15).
            // Node 0 gets sentinel parent nibble 0xf so `tree_anc_packed != 0` always distinguishes tree mode.
            let mut depths_p = 0u64;
            let mut anc_p = 0xfu64;
            for (i, nd) in tree_nodes.iter().enumerate() {
                let b = i + 1;
                if b >= 16 {
                    break;
                }
                depths_p |= ((nd.depth as u64) & 0xf) << (b * 4);
                anc_p |= ((nd.parent as u64) & 0xf) << (b * 4);
            }
            (depths_p, anc_p)
        };

        let is_greedy = params.temperature <= 1e-5;
        let logit_mode = if is_greedy {
            LogitMode::Argmax
        } else if params.can_use_gpu_topk(MAX_GPU_TOPK) {
            LogitMode::TopK(params.top_k)
        } else {
            LogitMode::Full
        };

        // `snap1_b == -2` captures recurrent DeltaNet/conv/PLE snapshots `0..b_cnt-2` into `snap_ring_buf` for qwen4exp DFlash2 rollback.
        let use_snap_ring = is_qwen4 && b_cnt >= 2;
        let snap1_flag = if use_snap_ring { -2i32 } else { -1i32 };
        let trunk_res = if let Some((dual, (dev0, dev1))) = dual_ctx {
            dual.forward_trunk_batch_tree(
                dev0, dev1, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, -1, snap1_flag, false,
                logit_mode, false, false, true,
                tree_depths_packed, tree_anc_packed,
            )
        } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
            sg.forward_trunk_batch_tree(
                rocm, &self.cfg, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, -1, snap1_flag, false,
                logit_mode, false, false, true,
                tree_depths_packed, tree_anc_packed,
            )
        } else {
            Err("gpu_stream unavailable".to_string())
        };
        let trunk_out = match trunk_res {
            Ok(o) => o,
            Err(e) => {
                if is_qwen4 {
                    slot.ple_token_hist.truncate(base_hist_len);
                }
                drop(step_guard);
                drop(_dual_guard);
                return Err(e);
            }
        };

        if let Some((_, rocm)) = single_ctx {
            crate::gpu_stream::debug_sync_checkpoint(rocm, &format!("step_after_verify pos={} b_cnt={}", pos, b_cnt));
        }
        let draft_proposed = tree_nodes.len();
        let draft_depth_max = tree_nodes.iter().map(|n| n.depth).max().unwrap_or(0);
        let mut accepted = 0usize;
        let mut accepted_b = Vec::with_capacity(draft_depth_max + 1);
        accepted_b.push(0usize);
        let mut out_toks = Vec::with_capacity(draft_depth_max + 1);
        let mut cur_b = 0usize;

        if is_greedy {
            let ids = &trunk_out.argmax_ids;
            loop {
                let target_tok = ids[cur_b];
                if let Some((idx, _)) = tree_nodes
                    .iter()
                    .enumerate()
                    .find(|(_, n)| n.parent == cur_b && n.tok == target_tok)
                {
                    let next_b = idx + 1;
                    out_toks.push(target_tok);
                    accepted += 1;
                    if self.should_stop_spec_after(params, target_tok) {
                        break;
                    }
                    accepted_b.push(next_b);
                    cur_b = next_b;
                } else {
                    out_toks.push(target_tok);
                    break;
                }
            }
        } else if !trunk_out.topk.is_empty() {
            let rows = &trunk_out.topk;
            let mut ch_buf: Vec<crate::sampler::TreeChildSpec<'_>> = Vec::with_capacity(4);
            loop {
                ch_buf.clear();
                for (idx, nd) in tree_nodes.iter().enumerate() {
                    if nd.parent == cur_b {
                        let q_dist = if !used_ngram_fallback && nd.is_primary_sample && !nd.q_dist.is_empty() {
                            Some(nd.q_dist.as_slice())
                        } else {
                            None
                        };
                        ch_buf.push(crate::sampler::TreeChildSpec {
                            batch_idx: idx + 1,
                            tok: nd.tok,
                            q_dist,
                        });
                    }
                }
                let (next_opt, tok) = sampler.verify_tree_children_from_topk(&rows[cur_b], params, &ch_buf);
                out_toks.push(tok);
                if let Some(next_b) = next_opt {
                    accepted += 1;
                    if self.should_stop_spec_after(params, tok) {
                        break;
                    }
                    accepted_b.push(next_b);
                    cur_b = next_b;
                } else {
                    break;
                }
            }
        } else {
            let logits_all = &trunk_out.logits;
            let vocab = self.cfg.vocab_size;
            let rp_active = (params.repeat_penalty - 1.0).abs() > 1e-5 && params.repeat_last_n > 0;
            let mut tmp_hist = if rp_active {
                let start = history.len().saturating_sub(params.repeat_last_n + b_cnt + 2);
                let mut v = history[start..].to_vec();
                if v.last().copied() != Some(cur_tok) {
                    v.push(cur_tok);
                }
                v
            } else {
                Vec::new()
            };
            let mut ch_buf: Vec<crate::sampler::TreeChildSpec<'_>> = Vec::with_capacity(4);
            loop {
                ch_buf.clear();
                for (idx, nd) in tree_nodes.iter().enumerate() {
                    if nd.parent == cur_b {
                        let q_dist = if !used_ngram_fallback && nd.is_primary_sample && !nd.q_dist.is_empty() {
                            Some(nd.q_dist.as_slice())
                        } else {
                            None
                        };
                        ch_buf.push(crate::sampler::TreeChildSpec {
                            batch_idx: idx + 1,
                            tok: nd.tok,
                            q_dist,
                        });
                    }
                }
                let row = &logits_all[cur_b * vocab..(cur_b + 1) * vocab];
                let (next_opt, tok) = sampler.verify_tree_children_draft(row, &tmp_hist, params, &ch_buf);
                out_toks.push(tok);
                if let Some(next_b) = next_opt {
                    accepted += 1;
                    if self.should_stop_spec_after(params, tok) {
                        break;
                    }
                    if rp_active {
                        tmp_hist.push(tok);
                    }
                    accepted_b.push(next_b);
                    cur_b = next_b;
                } else {
                    break;
                }
            }
        }

        let keep_b = accepted_b.len();
        if is_qwen4 {
            slot.ple_token_hist.truncate(base_hist_len + keep_b);
            if use_snap_ring && keep_b < b_cnt {
                if let Some((dual, (dev0, dev1))) = dual_ctx {
                    dual.restore_gpu_snap_ring(dev0, dev1, slot.id, keep_b - 1);
                } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                    sg.restore_gpu_snap_ring(rocm, slot.id, keep_b - 1);
                }
            }
        }
        if accepted_b.iter().enumerate().any(|(m, &bm)| bm != m) {
            if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.compact_tree_kv_and_taps(dev0, dev1, slot.id, pos, &accepted_b);
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.compact_tree_kv_and_taps(rocm, slot.id, pos, &accepted_b);
            }
        }

        let t_after_verify = t0.map(|_| std::time::Instant::now());
        // Inject the `keep_b` committed tokens (`cur_tok` + accepted drafts) into DFlash2 SWA KV!
        let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));
        if let Some((_, rocm)) = single_ctx {
            crate::gpu_stream::debug_sync_checkpoint(rocm, &format!("step_before_inject pos={} keep_b={} accepted={}", pos, keep_b, accepted));
        }
        if let Err(e) = df.inject_kv(single_ctx, t_dual, slot.id, pos, keep_b) {
            drop(step_guard);
            drop(_dual_guard);
            return Err(e);
        }
        if prof {
            if let Some((_, (d0, d1))) = dual_ctx {
                let _ = d0.raw_stream_sync();
                let _ = d1.raw_stream_sync();
            } else if let Some((_, r)) = single_ctx {
                let _ = r.raw_stream_sync();
            }
            if let (Some(ts), Some(td), Some(tv)) = (t0, t_after_draft, t_after_verify) {
                let te = std::time::Instant::now();
                let d_ms = td.duration_since(ts).as_secs_f64() * 1000.0;
                let v_ms = tv.duration_since(td).as_secs_f64() * 1000.0;
                let i_ms = te.duration_since(tv).as_secs_f64() * 1000.0;
                use std::sync::atomic::{AtomicU64, Ordering};
                static CALLS: AtomicU64 = AtomicU64::new(0);
                static S_D: AtomicU64 = AtomicU64::new(0);
                static S_V: AtomicU64 = AtomicU64::new(0);
                static S_I: AtomicU64 = AtomicU64::new(0);
                static S_B: AtomicU64 = AtomicU64::new(0);
                static S_K: AtomicU64 = AtomicU64::new(0);
                let c = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
                let sd = S_D.fetch_add((d_ms * 1000.0) as u64, Ordering::Relaxed) + (d_ms * 1000.0) as u64;
                let sv = S_V.fetch_add((v_ms * 1000.0) as u64, Ordering::Relaxed) + (v_ms * 1000.0) as u64;
                let si = S_I.fetch_add((i_ms * 1000.0) as u64, Ordering::Relaxed) + (i_ms * 1000.0) as u64;
                let sb = S_B.fetch_add(b_cnt as u64, Ordering::Relaxed) + b_cnt as u64;
                let sk = S_K.fetch_add(keep_b as u64, Ordering::Relaxed) + keep_b as u64;
                if c % 25 == 0 {
                    let cf = c as f64;
                    eprintln!(
                        "ferrum-dflash-prof: calls={} draft={:.2}ms verify={:.2}ms inject={:.2}ms tot={:.2}ms avg_b={:.2} avg_keep={:.2} est_tps={:.1}",
                        c, sd as f64 / (cf * 1000.0), sv as f64 / (cf * 1000.0), si as f64 / (cf * 1000.0),
                        (sd + sv + si) as f64 / (cf * 1000.0), sb as f64 / cf, sk as f64 / cf,
                        (sk as f64) / ((sd + sv + si) as f64 / 1e6),
                    );
                }
            }
        }
        drop(step_guard);
        drop(_dual_guard);

        if draft_depth_max > 0 {
            let step_acc = accepted as f32 / draft_depth_max as f32;
            slot.mtp_accept_ema = 0.85 * slot.mtp_accept_ema + 0.15 * step_acc;
        }
        slot.spec_adapt.record(draft_depth_max, accepted);
        if let Some(fw) = self.flywheel.get() {
            fw.record_spec_stats(draft_proposed, accepted, &out_toks);
            if draft_proposed > 0 && accepted < draft_proposed {
                let tail_start = slot.tokens.len().saturating_sub(32);
                let d_ids: Vec<u32> = tree_nodes.iter().take(draft_proposed).map(|n| n.tok).collect();
                fw.try_record_spec_mismatch(
                    slot.tokens[tail_start..].to_vec(),
                    cur_tok,
                    d_ids,
                    out_toks.clone(),
                    accepted.min(255) as u8,
                    0.0,
                    0.0,
                );
            }
        }
        if let Some((plan, dev)) = single_ctx {
            plan.maybe_dump_expert_hist(dev);
        }
        slot.tokens.push(cur_tok);
        for &bm in &accepted_b[1..] {
            slot.tokens.push(tree_nodes[bm - 1].tok);
        }
        if !is_qwen4 {
            slot.ple_token_hist.push(cur_tok);
            for &bm in &accepted_b[1..] {
                slot.ple_token_hist.push(tree_nodes[bm - 1].tok);
            }
        }
        slot.n_past = pos + keep_b;
        Ok((draft_proposed, accepted, out_toks))
    }

    /// Post-hoc Dense -> MTP (`auto_mtp_v1`) + Cooperative `SuffixCoopDrafter` `Y-Tree`
    /// speculative decode step (`Single-GPU` and `TP=2`). Lossless exact greedy & Leviathan
    /// stochastic verification with zero modifications to base Dense GGUF weights.
    pub fn gpu_auto_mtp_step_with_sampler(
        &self,
        slot: &mut Slot,
        cur_tok: u32,
        n_draft: usize,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        params: &crate::sampler::SamplingParams,
    ) -> Result<(usize, usize, Vec<u32>), String> {
        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        if dual_ctx.is_none() && single_ctx.is_none() {
            return Err("gpu_stream unavailable".to_string());
        }
        let pos = slot.n_past;
        if pos >= slot.n_ctx {
            return Err("invalid slot pos for auto_mtp step".to_string());
        }
        let amtp_snap = self.dense_auto_mtp.read().ok().and_then(|g| g.clone());
        let has_gpu_amtp = amtp_snap.as_ref().map(|s| s.gpu.is_some()).unwrap_or(false);
        let d = self.cfg.n_embd;
        let eff_max = (if n_draft == 0 { 2 } else { n_draft })
            .min(MAX_LOGIT_B - 1)
            .min(slot.n_ctx.saturating_sub(pos + 1));

        let _dual_guard = dual_ctx.map(|_| self.dual_step_mu.lock().unwrap());
        let step_guard = if dual_ctx.is_none() {
            single_ctx.map(|(plan, _)| plan.lock_decode_step())
        } else {
            None
        };
        let t_single = single_ctx;
        let t_dual = dual_ctx.map(|(du, (d0, d1))| (du, d0, d1));

        let mut cur_emb = vec![0.0f32; d];
        self.embed_row(cur_tok, &mut cur_emb);

        let mut tree_nodes: Vec<crate::gpu_stream::DraftTreeNode> = Vec::new();
        let mut sidecar_drafted = false;
        if has_gpu_amtp && eff_max > 0 {
            let st = amtp_snap.as_ref().unwrap();
            let gm = st.gpu.as_ref().unwrap();
            let pend = st.pending.lock().unwrap().remove(&slot.id);
            let (mut drafts, mut d1_margin, mut d1_runner_up) = match pend {
                Some(p) if p.expected_pos == pos && p.expected_cur_tok == cur_tok => {
                    (p.drafts, p.d1_margin, p.d1_runner_up)
                }
                _ => (Vec::new(), 10.0f32, None),
            };
            if drafts.is_empty() && pos > 0 {
                let stashed = st.stashed_tap_pos.lock().unwrap().remove(&slot.id);
                if stashed == Some(pos - 1) {
                    gm.restore_stashed_tap_row0(t_single, t_dual, slot.id);
                    if let Ok((ds, m, ru)) = gm.inject_and_draft(
                        t_single,
                        t_dual,
                        slot.id,
                        pos - 1,
                        &cur_emb,
                        eff_max.min(5),
                        |id, out| self.embed_row(id, out),
                    ) {
                        drafts = ds;
                        d1_margin = m;
                        d1_runner_up = ru;
                    }
                }
            }
            // Cold-start calibrated margin gating: a newly initialized/reset slot starts at
            // `mtp_accept_ema = 0.20`, so an under-trained 16-step sidecar must prove itself on
            // high-margin proposals (`>= 1.05`) before unlocking relaxed drafting, while a well-
            // trained sidecar (`ema >= 0.40`) quickly earns `0.15` low-margin + depth-2 drafting.
            // Relaxed tiers additionally require minimum verified-sample counts: the EMA crosses
            // 0.40 after just two accepted depth-1 drafts, which is luck, not evidence.
            let multi_draft_ok = slot.mtp_draft_samples >= AUTO_MTP_MULTI_DRAFT_MIN_SAMPLES;
            let min_d1_margin = if slot.mtp_accept_ema >= 0.40 && multi_draft_ok {
                0.15
            } else if slot.mtp_accept_ema >= 0.28
                && slot.mtp_draft_samples >= AUTO_MTP_MULTI_DRAFT_MIN_SAMPLES / 2
            {
                0.55
            } else if slot.mtp_accept_ema >= 0.16 {
                1.05
            } else {
                1.55
            };
            if !drafts.is_empty() && d1_margin < min_d1_margin {
                drafts.clear();
            }
            if !drafts.is_empty() {
                sidecar_drafted = true;
                let d1 = drafts[0];
                tree_nodes.push(crate::gpu_stream::DraftTreeNode {
                    tok: d1,
                    parent: 0,
                    depth: 1,
                    is_primary_sample: false,
                    q_dist: Vec::new(),
                });
                let mut d2_opt: Option<u32> = None;
                let chain_cap = if d1_margin < 1.35 || slot.mtp_accept_ema < 0.36 || !multi_draft_ok {
                    1
                } else if slot.mtp_accept_ema >= 0.62 {
                    eff_max.min(5)
                } else if slot.mtp_accept_ema >= 0.50 {
                    eff_max.min(4)
                } else if slot.mtp_accept_ema >= 0.42 {
                    eff_max.min(3)
                } else {
                    eff_max.min(2)
                };
                for (k, &dk) in drafts.iter().enumerate().take(chain_cap).skip(1) {
                    let dep = k + 1;
                    if pos + dep >= slot.n_ctx || 1 + tree_nodes.len() >= MAX_LOGIT_B {
                        break;
                    }
                    if dep == 2 {
                        d2_opt = Some(dk);
                    }
                    let par = tree_nodes.len();
                    tree_nodes.push(crate::gpu_stream::DraftTreeNode {
                        tok: dk,
                        parent: par,
                        depth: dep,
                        is_primary_sample: false,
                        q_dist: Vec::new(),
                    });
                }
                if multi_draft_ok && slot.mtp_accept_ema >= 0.36 && eff_max >= 2 && 1 + tree_nodes.len() < MAX_LOGIT_B {
                    let tail_start = slot.tokens.len().saturating_sub(15);
                    let mut tail = Vec::with_capacity(slot.tokens.len() - tail_start + 1);
                    tail.extend_from_slice(&slot.tokens[tail_start..]);
                    tail.push(cur_tok);
                    let mut grafted = false;
                    if let Some((ord, br)) = self.suffix_drafter.propose_branch(slot.id, &tail, 3) {
                        if ord >= 3 && !br.is_empty() {
                            if br[0] != d1 {
                                let mut par = 0usize;
                                let mut dep = 1usize;
                                for &bt in br.iter().take(3) {
                                    if 1 + tree_nodes.len() >= MAX_LOGIT_B || pos + dep >= slot.n_ctx {
                                        break;
                                    }
                                    let node_idx = tree_nodes.len() + 1;
                                    tree_nodes.push(crate::gpu_stream::DraftTreeNode {
                                        tok: bt,
                                        parent: par,
                                        depth: dep,
                                        is_primary_sample: false,
                                        q_dist: Vec::new(),
                                    });
                                    par = node_idx;
                                    dep += 1;
                                }
                                grafted = true;
                            } else if br.len() >= 2 && Some(br[1]) != d2_opt {
                                let mut par = 1usize;
                                let mut dep = 2usize;
                                for &bt in br[1..].iter().take(2) {
                                    if 1 + tree_nodes.len() >= MAX_LOGIT_B || pos + dep >= slot.n_ctx {
                                        break;
                                    }
                                    let node_idx = tree_nodes.len() + 1;
                                    tree_nodes.push(crate::gpu_stream::DraftTreeNode {
                                        tok: bt,
                                        parent: par,
                                        depth: dep,
                                        is_primary_sample: false,
                                        q_dist: Vec::new(),
                                    });
                                    par = node_idx;
                                    dep += 1;
                                }
                                grafted = true;
                            }
                        }
                    }
                    // Width-2 sibling (`d1_runner_up`) caps single-step accept_rate at <= 50%
                    // (`1 / 2`) while doubling verify batch tokens; only enable when the sidecar
                    // has demonstrated high empirical precision (`ema >= 0.52`) on a genuine tie.
                    if !grafted && slot.mtp_accept_ema >= 0.52 && (0.12..0.55).contains(&d1_margin) {
                        if let Some(ru) = d1_runner_up.filter(|&x| x != d1) {
                            if 1 + tree_nodes.len() < MAX_LOGIT_B {
                                tree_nodes.push(crate::gpu_stream::DraftTreeNode {
                                    tok: ru,
                                    parent: 0,
                                    depth: 1,
                                    is_primary_sample: false,
                                    q_dist: Vec::new(),
                                });
                            }
                        }
                    }
                }
            }
        } else if eff_max > 0 {
            // Cold-boot case (no sidecar yet): SuffixCoopDrafter linear draft up to 4 tokens.
            let tail_start = slot.tokens.len().saturating_sub(15);
            let mut tail = Vec::with_capacity(slot.tokens.len() - tail_start + 1);
            tail.extend_from_slice(&slot.tokens[tail_start..]);
            tail.push(cur_tok);
            let max_cb = eff_max.min(4);
            if let Some((ord, br)) = self.suffix_drafter.propose_branch(slot.id, &tail, max_cb) {
                if ord >= 3 {
                    for (i, &bt) in br.iter().enumerate() {
                        if pos + i + 1 >= slot.n_ctx {
                            break;
                        }
                        tree_nodes.push(crate::gpu_stream::DraftTreeNode {
                            tok: bt,
                            parent: i,
                            depth: i + 1,
                            is_primary_sample: false,
                            q_dist: Vec::new(),
                        });
                    }
                }
            }
        }
        // When sidecar d1 was filtered out due to low confidence, allow high-confidence exact repeats (ord >= 4).
        if tree_nodes.is_empty() && eff_max > 0 {
            let tail_start = slot.tokens.len().saturating_sub(15);
            let mut tail = Vec::with_capacity(slot.tokens.len() - tail_start + 1);
            tail.extend_from_slice(&slot.tokens[tail_start..]);
            tail.push(cur_tok);
            let max_cb = if slot.mtp_accept_ema >= 0.36
                && slot.mtp_draft_samples >= AUTO_MTP_MULTI_DRAFT_MIN_SAMPLES
            {
                eff_max.min(3)
            } else {
                1
            };
            if let Some((ord, br)) = self.suffix_drafter.propose_branch(slot.id, &tail, max_cb) {
                if ord >= 4 {
                    for (i, &bt) in br.iter().enumerate() {
                        if pos + i + 1 >= slot.n_ctx {
                            break;
                        }
                        tree_nodes.push(crate::gpu_stream::DraftTreeNode {
                            tok: bt,
                            parent: i,
                            depth: i + 1,
                            is_primary_sample: false,
                            q_dist: Vec::new(),
                        });
                    }
                }
            }
        }

        let b_cnt = 1 + tree_nodes.len();
        let mut emb_batch = vec![0.0f32; b_cnt * d];
        emb_batch[..d].copy_from_slice(&cur_emb);
        for (i, nd) in tree_nodes.iter().enumerate() {
            self.embed_row(nd.tok, &mut emb_batch[(i + 1) * d..(i + 2) * d]);
        }
        let is_linear_tree = tree_nodes.iter().enumerate().all(|(i, n)| n.parent == i && n.depth == i + 1);
        let (tree_depths_packed, tree_anc_packed) = if is_linear_tree {
            (0u64, 0u64)
        } else {
            let mut depths_p = 0u64;
            let mut anc_p = 0xfu64;
            for (i, nd) in tree_nodes.iter().enumerate() {
                let b = i + 1;
                if b >= 16 {
                    break;
                }
                depths_p |= ((nd.depth as u64) & 0xf) << (b * 4);
                anc_p |= ((nd.parent as u64) & 0xf) << (b * 4);
            }
            (depths_p, anc_p)
        };

        let is_greedy = params.temperature <= 1e-5;
        // Live capture needs a top-32 teacher row per committed position.
        // Forcing TopK(32) on capture steps is lossless: greedy argmax is
        // row[0], and the sampler truncates stochastic rows to
        // `params.top_k` itself. Full-logit steps simply do not capture.
        let capture_teacher_ok = is_greedy || params.can_use_gpu_topk(MAX_GPU_TOPK);
        let capture_this_step = capture_teacher_ok
            && self.opts.auto_mtp
            && self.cfg.n_experts == 0
            && self.auto_mtp_capture_decide(slot.id);
        let logit_mode = if capture_this_step {
            LogitMode::TopK(32usize.max(params.top_k).min(MAX_GPU_TOPK))
        } else if is_greedy {
            LogitMode::Argmax
        } else if params.can_use_gpu_topk(MAX_GPU_TOPK) {
            LogitMode::TopK(params.top_k)
        } else {
            LogitMode::Full
        };

        let trunk_res = if let Some((dual, (dev0, dev1))) = dual_ctx {
            dual.forward_trunk_batch_tree(
                dev0, dev1, slot.id, pos, b_cnt,
                &emb_batch, &[], -1, -1, false,
                logit_mode, false, false, true,
                tree_depths_packed, tree_anc_packed,
            )
        } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
            sg.forward_trunk_batch_tree(
                rocm, &self.cfg, slot.id, pos, b_cnt,
                &emb_batch, &[], -1, -1, false,
                logit_mode, false, false, true,
                tree_depths_packed, tree_anc_packed,
            )
        } else {
            Err("gpu_stream unavailable".to_string())
        };
        let trunk_out = trunk_res?;

        let draft_proposed = tree_nodes.len();
        let draft_depth_max = tree_nodes.iter().map(|n| n.depth).max().unwrap_or(0);
        let mut accepted = 0usize;
        let mut accepted_b = Vec::with_capacity(draft_depth_max + 1);
        accepted_b.push(0usize);
        let mut out_toks = Vec::with_capacity(draft_depth_max + 1);
        let mut cur_b = 0usize;

        if is_greedy {
            // Capture steps run TopK(32): argmax is the sorted row head.
            let topk_argmax: Vec<u32> = if trunk_out.argmax_ids.len() >= b_cnt {
                Vec::new()
            } else {
                trunk_out.topk.iter().map(|r| r.first().map(|x| x.0).unwrap_or(0)).collect()
            };
            let ids: &[u32] = if topk_argmax.is_empty() { &trunk_out.argmax_ids } else { &topk_argmax };
            loop {
                let target_tok = ids[cur_b];
                if let Some((idx, _)) = tree_nodes
                    .iter()
                    .enumerate()
                    .find(|(_, n)| n.parent == cur_b && n.tok == target_tok)
                {
                    let next_b = idx + 1;
                    out_toks.push(target_tok);
                    accepted += 1;
                    if self.should_stop_spec_after(params, target_tok) {
                        break;
                    }
                    accepted_b.push(next_b);
                    cur_b = next_b;
                } else {
                    out_toks.push(target_tok);
                    break;
                }
            }
        } else if !trunk_out.topk.is_empty() {
            let rows = &trunk_out.topk;
            let mut ch_buf: Vec<crate::sampler::TreeChildSpec<'_>> = Vec::with_capacity(4);
            loop {
                ch_buf.clear();
                for (idx, nd) in tree_nodes.iter().enumerate() {
                    if nd.parent == cur_b {
                        ch_buf.push(crate::sampler::TreeChildSpec {
                            batch_idx: idx + 1,
                            tok: nd.tok,
                            q_dist: None,
                        });
                    }
                }
                let (next_opt, tok) = sampler.verify_tree_children_from_topk(&rows[cur_b], params, &ch_buf);
                out_toks.push(tok);
                if let Some(next_b) = next_opt {
                    accepted += 1;
                    if self.should_stop_spec_after(params, tok) {
                        break;
                    }
                    accepted_b.push(next_b);
                    cur_b = next_b;
                } else {
                    break;
                }
            }
        } else {
            let logits_all = &trunk_out.logits;
            let vocab = self.cfg.vocab_size;
            let rp_active = (params.repeat_penalty - 1.0).abs() > 1e-5 && params.repeat_last_n > 0;
            let mut tmp_hist = if rp_active {
                let start = history.len().saturating_sub(params.repeat_last_n + b_cnt + 2);
                let mut v = history[start..].to_vec();
                if v.last().copied() != Some(cur_tok) {
                    v.push(cur_tok);
                }
                v
            } else {
                Vec::new()
            };
            let mut ch_buf: Vec<crate::sampler::TreeChildSpec<'_>> = Vec::with_capacity(4);
            loop {
                ch_buf.clear();
                for (idx, nd) in tree_nodes.iter().enumerate() {
                    if nd.parent == cur_b {
                        ch_buf.push(crate::sampler::TreeChildSpec {
                            batch_idx: idx + 1,
                            tok: nd.tok,
                            q_dist: None,
                        });
                    }
                }
                let row = &logits_all[cur_b * vocab..(cur_b + 1) * vocab];
                let (next_opt, tok) = sampler.verify_tree_children_draft(row, &tmp_hist, params, &ch_buf);
                out_toks.push(tok);
                if let Some(next_b) = next_opt {
                    accepted += 1;
                    if self.should_stop_spec_after(params, tok) {
                        break;
                    }
                    if rp_active {
                        tmp_hist.push(tok);
                    }
                    accepted_b.push(next_b);
                    cur_b = next_b;
                } else {
                    break;
                }
            }
        }

        let keep_b = accepted_b.len();
        if accepted_b.iter().enumerate().any(|(m, &bm)| bm != m) {
            if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.compact_tree_kv_and_taps(dev0, dev1, slot.id, pos, &accepted_b);
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.compact_tree_kv_and_taps(rocm, slot.id, pos, &accepted_b);
            }
        }

        // Live sample capture: committed tap rows are compacted to
        // 0..keep_b-1 above; read them back (still under the decode-step
        // guard) and pair with this step's top-32 teacher rows. Sends are
        // non-blocking; the daemon thread owns the replay ring.
        if capture_this_step && keep_b > 0 {
            if let Some(sink) = self.auto_mtp_capture.get() {
                let mut flat = vec![0.0f32; keep_b * 3 * d];
                if self.read_auto_mtp_taps_f32(keep_b, &mut flat)
                    && trunk_out.topk.len() >= b_cnt
                {
                    let tap_rows: Vec<Vec<f32>> = (0..keep_b)
                        .map(|m| flat[m * 3 * d..(m + 1) * 3 * d].to_vec())
                        .collect();
                    let teacher_rows: Vec<crate::auto_mtp_daemon::TeacherRow> = accepted_b
                        .iter()
                        .map(|&bm| crate::auto_mtp_daemon::teacher_from_topk(&trunk_out.topk[bm]))
                        .collect();
                    let (samples, new_prev) = {
                        let mut map = sink.per_slot.lock().unwrap();
                        let st = map.entry(slot.id).or_default();
                        let prev = st.prev.take();
                        let out = crate::auto_mtp_daemon::build_capture_samples(
                            slot.id_task as u32,
                            pos,
                            cur_tok,
                            &out_toks,
                            &tap_rows,
                            &teacher_rows,
                            prev.as_ref(),
                        );
                        // Keep the chain only while the burst/boost continues.
                        if sink.boost.load(std::sync::atomic::Ordering::Relaxed) || st.burst_left > 0 {
                            st.prev = out.1.clone();
                        }
                        out
                    };
                    let _ = new_prev;
                    for sample in samples {
                        match sink.tx.try_send(sample) {
                            Ok(()) => {
                                sink.captured.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                            Err(_) => {
                                sink.dropped.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                    }
                }
            }
        }

        if has_gpu_amtp && keep_b > 0 {
            let st = amtp_snap.as_ref().unwrap();
            let gm = st.gpu.as_ref().unwrap();
            let mut committed_embs = vec![0.0f32; keep_b * d];
            for (m, &tok) in out_toks.iter().take(keep_b).enumerate() {
                self.embed_row(tok, &mut committed_embs[m * d..(m + 1) * d]);
            }
            let next_pos = pos + keep_b;
            let amtp_depth = if slot.mtp_draft_samples < AUTO_MTP_MULTI_DRAFT_MIN_SAMPLES {
                1
            } else if slot.mtp_accept_ema >= 0.62 {
                eff_max.min(5)
            } else if slot.mtp_accept_ema >= 0.50 {
                eff_max.min(4)
            } else if slot.mtp_accept_ema >= 0.42 {
                eff_max.min(3)
            } else if slot.mtp_accept_ema >= 0.36 {
                eff_max.min(2)
            } else {
                1
            };
            if next_pos < slot.n_ctx {
                // Duty-cycle `project_top2` full-vocab `w_output` GEMV when empirical acceptance
                // is low: `inject_only` keeps SWA KV exact at ~1/3 the sidecar step cost.
                let skip_draft_proj = (slot.mtp_accept_ema < 0.14 && (slot.n_decoded % 4 != 0))
                    || (slot.mtp_accept_ema < 0.22 && slot.n_decoded >= 6 && (slot.n_decoded % 2 == 1));
                if skip_draft_proj {
                    let _ = gm.inject_only(t_single, t_dual, slot.id, pos, &committed_embs);
                } else if let Ok((next_ds, margin, ru)) = gm.inject_and_draft(
                    t_single,
                    t_dual,
                    slot.id,
                    pos,
                    &committed_embs,
                    amtp_depth,
                    |id, out| self.embed_row(id, out),
                ) {
                    if !next_ds.is_empty() {
                        st.pending.lock().unwrap().insert(
                            slot.id,
                            DenseAutoMtpPending {
                                drafts: next_ds,
                                d1_margin: margin,
                                d1_runner_up: ru,
                                expected_pos: next_pos,
                                expected_cur_tok: out_toks[keep_b - 1],
                            },
                        );
                    }
                }
            }
        }

        drop(step_guard);
        drop(_dual_guard);

        slot.tokens.push(cur_tok);
        for &bm in &accepted_b[1..] {
            slot.tokens.push(tree_nodes[bm - 1].tok);
        }
        slot.ple_token_hist.push(cur_tok);
        for &bm in &accepted_b[1..] {
            slot.ple_token_hist.push(tree_nodes[bm - 1].tok);
        }
        slot.n_past = pos + keep_b;
        if draft_proposed > 0 {
            let step_acc = (accepted as f32 / draft_proposed as f32).clamp(0.0, 1.0);
            slot.mtp_accept_ema = 0.85 * slot.mtp_accept_ema + 0.15 * step_acc;
        }
        if sidecar_drafted {
            slot.mtp_draft_samples = slot.mtp_draft_samples.saturating_add(1);
        }
        slot.spec_adapt.record(draft_depth_max, accepted);
        let tail_start = slot.tokens.len().saturating_sub(4095);
        let mut ctx_snap = Vec::with_capacity(slot.tokens.len() - tail_start + 1);
        ctx_snap.extend_from_slice(&slot.tokens[tail_start..]);
        if let Some(&last_emitted) = out_toks.last() {
            ctx_snap.push(last_emitted);
        }
        if self.is_gate_bench_active() {
            self.suffix_drafter.ingest_sync(slot.id, &ctx_snap);
        } else {
            self.suffix_drafter.schedule_async_prefetch(slot.id, ctx_snap);
        }
        Ok((draft_proposed, accepted, out_toks))
    }

    /// GPU-batched lossless Prompt-Lookup N-gram speculative decode cycle (`b_cnt = 1..=MAX_LOGIT_B`).
    /// Accelerates `muse-glimmer` (and any non-MTP stream model) with zero draft-model VRAM overhead
    /// and exact greedy / Leviathan Top-K / full-vocab verification!
    pub fn gpu_ngram_step_with_sampler(
        &self,
        slot: &mut Slot,
        cur_tok: u32,
        n_draft: usize,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        params: &crate::sampler::SamplingParams,
    ) -> Result<(usize, usize, Vec<u32>), String> {
        let ppn_ctx = self.ppn_stream.as_ref().zip(self.stream_gpu_list());
        let dual_ctx = self.dual_stream.as_ref().zip(self.stream_gpu_pair());
        let single_ctx = self.gpu_stream.as_ref().zip(self.stream_gpu());
        if ppn_ctx.is_none() && dual_ctx.is_none() && single_ctx.is_none() {
            return Err("stream engine unavailable".to_string());
        }
        let pos = slot.n_past;
        if pos >= slot.n_ctx {
            return Err("invalid slot pos for ngram step".to_string());
        }
        let max_d_cap = if slot.has_recurrent { 2 } else { MAX_LOGIT_B - 1 };
        let eff_max = n_draft.min(max_d_cap).min(slot.n_ctx.saturating_sub(pos + 1));
        let drafts = if eff_max > 0 {
            let tail_start = slot.tokens.len().saturating_sub(8191);
            self.propose_ngram_drafts_pair(&slot.tokens[tail_start..], cur_tok, eff_max)
        } else {
            Vec::new()
        };
        if drafts.is_empty() {
            let no = self.eval_single_sampled(slot, cur_tok, sampler, history, params);
            if let Some(nt) = no {
                let ts = slot.tokens.len().saturating_sub(4);
                let mut w = Vec::with_capacity(5);
                w.extend_from_slice(&slot.tokens[ts..]);
                w.push(nt);
                self.suffix_cache.record_tokens(&w);
            }
            return Ok((0, 0, no.into_iter().collect()));
        }

        let d = self.cfg.n_embd;
        let ple_in_dim = self.cfg.ple_n_heads * self.cfg.ple_head_dim;
        let has_ple = self.tinfo("per_layer_token_embd.weight").is_some();
        let b_cnt = 1 + drafts.len();
        let base_hist_len = slot.ple_token_hist.len();
        let mut emb_batch = vec![0.0f32; b_cnt * d];
        self.embed_row(cur_tok, &mut emb_batch[..d]);
        slot.ple_token_hist.push(cur_tok);
        let mut ple_batch = if has_ple { vec![0.0f32; b_cnt * ple_in_dim] } else { Vec::new() };
        if has_ple {
            self.gather_ple_row(&slot.ple_token_hist, &mut ple_batch[..ple_in_dim]);
        }
        for (i, &dt) in drafts.iter().enumerate() {
            self.embed_row(dt, &mut emb_batch[(i + 1) * d..(i + 2) * d]);
            slot.ple_token_hist.push(dt);
            if has_ple {
                self.gather_ple_row(&slot.ple_token_hist, &mut ple_batch[(i + 1) * ple_in_dim..(i + 2) * ple_in_dim]);
            }
        }
        let snap0_b = if slot.has_recurrent && b_cnt >= 2 { 0 } else { -1 };
        let snap1_b = if slot.has_recurrent && b_cnt >= 3 { 1 } else { -1 };
        let is_greedy = params.temperature <= 1e-5;
        let logit_mode = if is_greedy {
            LogitMode::Argmax
        } else if params.can_use_gpu_topk(MAX_GPU_TOPK) {
            LogitMode::TopK(params.top_k)
        } else {
            LogitMode::Full
        };

        let _dual_guard = if snap0_b >= 0 {
            if dual_ctx.is_some() || ppn_ctx.is_some() {
                Some(self.dual_step_mu.lock().unwrap())
            } else {
                None
            }
        } else {
            None
        };
        let step_guard = if ppn_ctx.is_none() && dual_ctx.is_none() && snap0_b >= 0 {
            single_ctx.map(|(plan, _)| plan.lock_decode_step())
        } else {
            None
        };
        let trunk_res = if let Some((ppn, ref devs)) = ppn_ctx {
            ppn.forward_trunk_batch(
                devs, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, snap0_b, snap1_b, false,
                logit_mode, false, false, true,
            )
        } else if let Some((dual, (dev0, dev1))) = dual_ctx {
            dual.forward_trunk_batch(
                dev0, dev1, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, snap0_b, snap1_b, false,
                logit_mode, false, false, true,
            )
        } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
            sg.forward_trunk_batch(
                rocm, &self.cfg, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, snap0_b, snap1_b, false,
                logit_mode, false, false, true,
            )
        } else if let Some((plan, rocm)) = single_ctx {
            plan.forward_trunk_batch(
                rocm, &self.cfg, slot.id, pos, b_cnt,
                &emb_batch, &ple_batch, snap0_b, snap1_b, false,
                logit_mode, false, false, true,
            )
        } else {
            Err("stream engine unavailable".to_string())
        };
        let trunk_out = match trunk_res {
            Ok(o) => o,
            Err(e) => {
                drop(step_guard);
                drop(_dual_guard);
                slot.ple_token_hist.truncate(base_hist_len);
                return Err(e);
            }
        };

        let draft_proposed = drafts.len();
        let mut accepted = 0usize;
        let mut keep_b = 1usize;
        let mut out_toks = Vec::with_capacity(b_cnt);
        if is_greedy {
            let ids = &trunk_out.argmax_ids;
            let mut all_ok = true;
            for (i, &dt) in drafts.iter().enumerate() {
                if ids[i] == dt {
                    accepted += 1;
                    out_toks.push(dt);
                    if self.should_stop_spec_after(params, dt) {
                        all_ok = false;
                        break;
                    }
                    keep_b += 1;
                } else {
                    out_toks.push(ids[i]);
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                out_toks.push(ids[drafts.len()]);
            }
        } else if !trunk_out.topk.is_empty() {
            let rows = &trunk_out.topk;
            let mut all_ok = true;
            for (i, &dt) in drafts.iter().enumerate() {
                let (ok, tok) = sampler.verify_or_sample_from_topk(&rows[i], params, Some(dt));
                out_toks.push(tok);
                if ok {
                    accepted += 1;
                    if self.should_stop_spec_after(params, tok) {
                        all_ok = false;
                        break;
                    }
                    keep_b += 1;
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                let (_, bonus) = sampler.verify_or_sample_from_topk(&rows[drafts.len()], params, None);
                out_toks.push(bonus);
            }
        } else {
            let logits_all = &trunk_out.logits;
            let vocab = self.cfg.vocab_size;
            let rp_active = (params.repeat_penalty - 1.0).abs() > 1e-5 && params.repeat_last_n > 0;
            let mut tmp_hist = if rp_active {
                let start = history.len().saturating_sub(params.repeat_last_n + b_cnt + 2);
                let mut v = history[start..].to_vec();
                if v.last().copied() != Some(cur_tok) {
                    v.push(cur_tok);
                }
                v
            } else {
                Vec::new()
            };
            let mut all_ok = true;
            for (i, &dt) in drafts.iter().enumerate() {
                let (ok, tok) = sampler.verify_or_sample_draft(
                    &logits_all[i * vocab..(i + 1) * vocab],
                    &tmp_hist,
                    params,
                    Some(dt),
                );
                out_toks.push(tok);
                if ok {
                    accepted += 1;
                    if self.should_stop_spec_after(params, tok) {
                        all_ok = false;
                        break;
                    }
                    if rp_active {
                        tmp_hist.push(tok);
                    }
                    keep_b += 1;
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                let (_, bonus) = sampler.verify_or_sample_draft(
                    &logits_all[drafts.len() * vocab..(drafts.len() + 1) * vocab],
                    &tmp_hist,
                    params,
                    None,
                );
                out_toks.push(bonus);
            }
        }

        if slot.has_recurrent && keep_b < b_cnt {
            let snap_idx = keep_b - 1;
            if let Some((ppn, ref devs)) = ppn_ctx {
                ppn.restore_gpu_snap(devs, slot.id, snap_idx);
            } else if let Some((dual, (dev0, dev1))) = dual_ctx {
                dual.restore_gpu_snap(dev0, dev1, slot.id, snap_idx);
            } else if let (Some(sg), Some((_, rocm))) = (step_guard.as_ref(), single_ctx) {
                sg.restore_gpu_snap(rocm, slot.id, snap_idx);
            }
        }
        drop(step_guard);
        drop(_dual_guard);

        slot.tokens.push(cur_tok);
        for &dt in drafts.iter().take(keep_b - 1) {
            slot.tokens.push(dt);
        }
        if let Some(&bonus) = out_toks.last() {
            let ts = slot.tokens.len().saturating_sub(keep_b + 3);
            let mut w = Vec::with_capacity(keep_b + 4);
            w.extend_from_slice(&slot.tokens[ts..]);
            w.push(bonus);
            self.suffix_cache.record_tokens(&w);
        }
        slot.ple_token_hist.truncate(base_hist_len + keep_b);
        slot.n_past = pos + keep_b;
        Ok((draft_proposed, accepted, out_toks))
    }

    /// Zero-allocation 256-bucket rolling 2-token hash jump-table prompt-lookup N-gram drafter
    /// (`n = 6 -> 5 -> 4 -> 3 -> 2`) with match-length adaptive draft caps and cross-turn
    /// `SuffixDraftCache` fallback for cold prompts. 100% lossless when verified against target logits.
    pub fn propose_ngram_drafts_pair(&self, prefix: &[u32], cur_tok: u32, max_draft: usize) -> Vec<u32> {
        let total = prefix.len() + 1;
        if max_draft == 0 || total < 3 {
            return Vec::new();
        }
        let win_len = total.min(8192);
        let off = total - win_len;
        let tok_at = |i: usize| -> u32 {
            let abs = off + i;
            if abs < prefix.len() { prefix[abs] } else { cur_tok }
        };
        if win_len >= 4 {
            const BUCKETS: usize = 256;
            const NONE: u16 = u16::MAX;
            let hash2 = |a: u32, b: u32| -> usize {
                (((a.wrapping_mul(0x9e37_79b1) ^ b.wrapping_mul(0x85eb_ca77)) >> 24) & 0xff) as usize
            };
            let mut head = [NONE; BUCKETS];
            let mut prev = [NONE; 8192];
            let search_end = win_len - 2;
            for i in 0..search_end {
                let h = hash2(tok_at(i), tok_at(i + 1));
                prev[i] = head[h];
                head[h] = i as u16;
            }
            let last1 = tok_at(win_len - 2);
            let last0 = tok_at(win_len - 1);
            let mut idx = head[hash2(last1, last0)];
            let mut best_n = 0usize;
            let mut best_start = 0usize;
            let mut probes = 0usize;
            while idx != NONE && probes < 64 {
                probes += 1;
                let i = idx as usize;
                idx = prev[i];
                if tok_at(i) != last1 || tok_at(i + 1) != last0 {
                    continue;
                }
                let mut mlen = 2usize;
                let max_ext = 6usize.min(i + 2).min(win_len);
                while mlen < max_ext && tok_at(i + 1 - mlen) == tok_at(win_len - 1 - mlen) {
                    mlen += 1;
                }
                let start = i + 2;
                let limit = win_len - mlen;
                if start < limit && mlen > best_n {
                    best_n = mlen;
                    best_start = start;
                    if best_n == 6 {
                        break;
                    }
                }
            }
            if best_n >= 2 {
                let cap = match best_n {
                    5.. => max_draft,
                    4 => max_draft.min(8),
                    3 => max_draft.min(5),
                    _ => max_draft.min(2),
                };
                let end = (best_start + cap).min(win_len - best_n);
                if end > best_start {
                    return (best_start..end).map(tok_at).collect();
                }
            }
        }
        // Cold-prompt fallback: cross-turn trigram -> 2-token continuation cache.
        self.suffix_cache.lookup(
            tok_at(win_len - 3),
            tok_at(win_len - 2),
            tok_at(win_len - 1),
            max_draft.min(2),
        )
    }

    pub fn propose_ngram_drafts(&self, history: &[u32], max_draft: usize) -> Vec<u32> {
        let Some((&last, prefix)) = history.split_last() else {
            return Vec::new();
        };
        self.propose_ngram_drafts_pair(prefix, last, max_draft)
    }

    pub fn propose_ngram_strong(&self, history: &[u32], max_draft: usize) -> Option<(usize, Vec<u32>)> {
        if max_draft == 0 || history.len() < 5 {
            return None;
        }
        let win_start = history.len().saturating_sub(8192);
        let win = &history[win_start..];
        for n in [6usize, 5, 4, 3] {
            if win.len() < n + 2 {
                continue;
            }
            let needle = &win[win.len() - n..];
            let mut i = win.len() - n;
            while i > 0 {
                i -= 1;
                if &win[i..i + n] == needle {
                    let start = i + n;
                    let end = (start + max_draft).min(win.len() - n);
                    if end > start {
                        return Some((n, win[start..end].to_vec()));
                    }
                }
            }
        }
        None
    }
}

pub fn graft_ngram_into_tree(
    tree_nodes: &mut Vec<crate::gpu_stream::DraftTreeNode>,
    ng: &[u32],
    max_graft: usize,
    cap: usize,
) -> usize {
    if ng.is_empty() || max_graft == 0 || cap == 0 {
        return 0;
    }
    let mut cur_p = 0usize;
    let mut k = 0usize;
    while k < ng.len() {
        if let Some((idx, _)) = tree_nodes
            .iter()
            .enumerate()
            .find(|(_, nd)| nd.parent == cur_p && nd.tok == ng[k])
        {
            cur_p = idx + 1;
            k += 1;
        } else {
            break;
        }
    }
    if k >= ng.len() || k >= 6 {
        return 0;
    }
    let want = ng.len().saturating_sub(k).min(max_graft).min(15usize.saturating_sub(k));
    if want == 0 {
        return 0;
    }
    let mut protected = vec![false; tree_nodes.len() + 1];
    let mut p = cur_p;
    while p > 0 && p <= tree_nodes.len() {
        protected[p] = true;
        p = tree_nodes[p - 1].parent;
    }
    let to_free = (tree_nodes.len() + want).saturating_sub(cap);
    let mut freed = 0usize;
    while freed < to_free && !tree_nodes.is_empty() {
        let mut evict_opt: Option<usize> = None;
        for idx in (0..tree_nodes.len()).rev() {
            let nid = idx + 1;
            let has_child = tree_nodes.iter().any(|nd| nd.parent == nid);
            if !protected[nid] && !tree_nodes[idx].is_primary_sample && !has_child {
                evict_opt = Some(idx);
                break;
            }
        }
        let Some(evict_idx) = evict_opt else {
            break;
        };
        let evict_id = evict_idx + 1;
        tree_nodes.remove(evict_idx);
        protected.remove(evict_id);
        for nd in tree_nodes.iter_mut() {
            if nd.parent > evict_id {
                nd.parent -= 1;
            }
        }
        if cur_p > evict_id {
            cur_p -= 1;
        }
        freed += 1;
    }
    let mut grafted = 0usize;
    while tree_nodes.len() < cap && grafted < want && (k + grafted + 1) <= 15 {
        tree_nodes.push(crate::gpu_stream::DraftTreeNode {
            tok: ng[k + grafted],
            parent: cur_p,
            depth: k + grafted + 1,
            is_primary_sample: false,
            q_dist: Vec::new(),
        });
        cur_p = tree_nodes.len();
        grafted += 1;
    }
    grafted
}

fn should_place_on_gpu(name: &str, ti: &TensorInfo, opts: &LoadOptions, has_gpu: bool) -> bool {
    if !has_gpu || opts.n_gpu_layers == 0 {
        return false;
    }
    // Check explicit `-ot` tensor overrides first (last match wins, matching llama.cpp).
    let mut override_val: Option<bool> = None;
    for rule in &opts.tensor_overrides {
        if rule.matches(name) {
            override_val = Some(rule.on_gpu);
        }
    }
    if let Some(ov) = override_val {
        return ov;
    }
    // Always keep huge n-gram PLE tables on CPU mmap by default.
    if name.contains("per_layer_token_embd") {
        return false;
    }
    if name.starts_with("blk.") {
        let rest = &name[4..];
        if let Some(dot) = rest.find('.') {
            if let Ok(layer_idx) = rest[..dot].parse::<usize>() {
                if layer_idx >= opts.n_gpu_layers {
                    return false;
                }
                if name.contains("_exps") && layer_idx < opts.n_cpu_moe {
                    return false;
                }
            }
        }
    }
    // Skip tiny 1D embeddings / output lookup tables if CPU is better
    if name == "token_embd.weight" && ti.byte_len > 512 * 1024 * 1024 {
        return false;
    }
    true
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::gguf::{GgufBuilder, GgufValue};
    use crate::hybrid::BackendChoice;

    pub fn build_mini_llama_gguf(vocab: usize, embd: usize, ff: usize) -> Vec<u8> {
        let mut rng = 0x55aa_1234u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.12
        };
        let ones = vec![1.0f32; embd];
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf()).collect();
        let mat_e: Vec<f32> = (0..embd * embd).map(|_| rf()).collect();
        let mat_ff: Vec<f32> = (0..embd * ff).map(|_| rf()).collect();
        let mat_fd: Vec<f32> = (0..ff * embd).map(|_| rf()).collect();
        let tokens: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                let s = match i {
                    0 => "a".to_string(),
                    1 => "b".to_string(),
                    2 => " ".to_string(),
                    3 => "<|im_start|>".to_string(),
                    4 => "<|im_end|>".to_string(),
                    5 => "<think>".to_string(),
                    6 => "</think>".to_string(),
                    7 => "ok".to_string(),
                    _ => format!("t{}", i),
                };
                GgufValue::Str(s)
            })
            .collect();

        GgufBuilder::new()
            .kv_str("general.architecture", "llama")
            .kv_str("general.name", "mini-llama-test")
            .kv_u32("llama.embedding_length", embd as u32)
            .kv_u32("llama.block_count", 1)
            .kv_u32("llama.attention.head_count", 4)
            .kv_u32("llama.attention.head_count_kv", 2)
            .kv_u32("llama.feed_forward_length", ff as u32)
            .kv_u32("llama.context_length", 128)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 4)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
            .tensor_f32("output_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.0.attn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.0.attn_q.weight", vec![embd, embd], &mat_e)
            .tensor_f32("blk.0.attn_k.weight", vec![embd, embd / 2], &mat_e[..embd * embd / 2])
            .tensor_f32("blk.0.attn_v.weight", vec![embd, embd / 2], &mat_e[..embd * embd / 2])
            .tensor_f32("blk.0.attn_output.weight", vec![embd, embd], &mat_e)
            .tensor_f32("blk.0.ffn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.0.ffn_gate.weight", vec![embd, ff], &mat_ff)
            .tensor_f32("blk.0.ffn_up.weight", vec![embd, ff], &mat_ff)
            .tensor_f32("blk.0.ffn_down.weight", vec![ff, embd], &mat_fd)
            .build()
    }

    pub fn build_mini_qwen4exp_gguf() -> Vec<u8> {
        let (vocab, embd, ff, n_exp, hc, lr) = (16usize, 64usize, 64usize, 4usize, 2usize, 16usize);
        let mut rng = 0x7711_2233u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.08
        };
        let ones = vec![1.0f32; embd];
        let ones_hc = vec![1.0f32; embd * hc];
        let ones_hd = vec![1.0f32; 16];
        let neg_a = vec![-0.5f32; 4];
        let conv_w: Vec<f32> = (0..4 * 128).map(|_| rf()).collect();
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf()).collect();
        let di_w: Vec<f32> = (0..embd * hc * (lr + hc)).map(|_| rf()).collect();
        let out_hc_d: Vec<f32> = (0..embd * hc * lr).map(|_| rf()).collect();
        let up_w: Vec<f32> = (0..lr * embd * hc).map(|_| rf()).collect();
        let qkv_gate_w: Vec<f32> = (0..embd * 192).map(|_| rf()).collect();
        let ba_w: Vec<f32> = (0..embd * 8).map(|_| rf()).collect();
        let out_w: Vec<f32> = (0..embd * embd).map(|_| rf()).collect();
        let router_w: Vec<f32> = (0..embd * n_exp).map(|_| rf()).collect();
        let exps_w: Vec<f32> = (0..embd * ff * n_exp).map(|_| rf()).collect();
        let sh_w: Vec<f32> = (0..embd * ff).map(|_| rf()).collect();
        let ple_emb: Vec<f32> = (0..16 * 32).map(|_| rf()).collect(); // [ple_dim=16, rows=32]
        let ple_k: Vec<f32> = (0..64 * embd * hc).map(|_| rf()).collect(); // 4 heads * 16 = 64 -> 128
        let ple_v: Vec<f32> = (0..64 * embd).map(|_| rf()).collect();
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{}", i))).collect();

        GgufBuilder::new()
            .kv_str("general.architecture", "qwen4exp")
            .kv_str("general.name", "mini-qwen4exp-real-names")
            .kv_u32("qwen4exp.embedding_length", embd as u32)
            .kv_u32("qwen4exp.embedding_length_per_layer_input", 16)
            .kv_u32("qwen4exp.block_count", 1)
            .kv_u32("qwen4exp.full_attention_interval", 4)
            .kv_arr("qwen4exp.attention.recurrent_layers", vec![GgufValue::Bool(true)])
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
            .kv_u32("qwen4exp.ple.ngram_size", 3)
            .kv_u32("qwen4exp.ple.heads_per_ngram", 2)
            .kv_arr("qwen4exp.ple.layers", vec![GgufValue::U32(0)])
            .kv_arr("qwen4exp.ple.head_offsets", vec![0, 8, 16, 24].into_iter().map(GgufValue::U64).collect())
            .kv_arr("qwen4exp.ple.head_vocab_sizes", vec![8, 8, 8, 8].into_iter().map(GgufValue::U64).collect())
            .kv_u32("qwen4exp.ple.conv_kernel", 4)
            .kv_u32("qwen4exp.ple.eos_token_id", 4)
            .kv_u32("qwen4exp.attention.head_count", 4)
            .kv_u32("qwen4exp.attention.head_count_kv", 2)
            .kv_u32("qwen4exp.attention.key_length", 16)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 4)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
            .tensor_f32("per_layer_token_embd.weight", vec![16, 32], &ple_emb)
            .tensor_f32("blk.0.ple_key.weight", vec![64, embd * hc], &ple_k)
            .tensor_f32("blk.0.ple_value.weight", vec![64, embd], &ple_v)
            .tensor_f32("blk.0.ple_norm_key.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.ple_norm_query.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.ple_norm_conv.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.ple_conv1d.weight", vec![4, embd * hc], &conv_w)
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
            .tensor_f32("output_hc_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("output_hc_down.weight", vec![embd * hc, lr], &out_hc_d)
            .tensor_f32("output_hc_up.weight", vec![lr, embd * hc], &up_w)
            .build()
    }

    #[test]
    fn mini_llama_and_qwen4exp_forward_finite_and_hybrid_consistent() {
        let p_llama = std::env::temp_dir().join("ferrum_mini_llama.gguf");
        std::fs::write(&p_llama, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let eng_cpu = HybridEngine::init(BackendChoice::Cpu, None, 2, None);
        let m_cpu = Model::load(&p_llama, eng_cpu, LoadOptions::default(), None).unwrap();
        let mut pool_cpu = m_cpu.new_kv_pool();
        let (sid, _, _) = pool_cpu.acquire_slot(&[0, 1, 2]).unwrap();
        let logits_cpu = m_cpu.eval_tokens(&mut pool_cpu.slots[sid], &[0, 1, 2]);
        assert_eq!(logits_cpu.len(), 16);
        assert!(logits_cpu.iter().all(|v| v.is_finite()));

        // Verify hybrid GPU+CPU forward matches CPU if GPU is available.
        let eng_auto = HybridEngine::init(BackendChoice::Auto, None, 2, Some(0.5));
        if eng_auto.gpu.is_some() {
            let m_hyb = Model::load(&p_llama, eng_auto, LoadOptions::default(), None).unwrap();
            let mut pool_h = m_hyb.new_kv_pool();
            let (sh, _, _) = pool_h.acquire_slot(&[0, 1, 2]).unwrap();
            let logits_h = m_hyb.eval_tokens(&mut pool_h.slots[sh], &[0, 1, 2]);
            let max_diff = logits_cpu.iter().zip(logits_h.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-3, "hybrid llama logits diff={}", max_diff);
        }
        let _ = std::fs::remove_file(&p_llama);

        // Verify Meta Muse Glimmer (`muse-glimmer`) hybrid 16:1 GQA + Ring-Buffer Sliding Window
        // (`W=4`, `ring_cap=8` inside `n_ctx=32`) + Selective NORM RoPE + Dual Post-Norms + Fused `ffn_gate_up`!
        let p_muse = std::env::temp_dir().join("ferrum_mini_muse_glimmer.gguf");
        {
            let (vocab, embd, ff) = (16usize, 64usize, 96usize);
            let kv_embd = 8usize; // 16:1 GQA ratio (`n_heads=16, n_kv_heads=1` or `n_heads=8, n_kv_heads=1`, head_dim=8)
            let ones = vec![1.0f32; embd];
            let ones_hd = vec![1.0f32; 8];
            let tok_emb: Vec<f32> = (0..vocab * embd).map(|i| ((i as f32) * 0.03).sin() * 0.1).collect();
            let wq: Vec<f32> = (0..embd * embd).map(|i| ((i as f32) * 0.02).cos() * 0.08).collect();
            let wkv: Vec<f32> = (0..embd * kv_embd).map(|i| ((i as f32) * 0.05).sin() * 0.08).collect();
            let wgu: Vec<f32> = (0..embd * ff * 2).map(|i| ((i as f32) * 0.017).cos() * 0.06).collect();
            let wdn: Vec<f32> = (0..ff * embd).map(|i| ((i as f32) * 0.013).sin() * 0.06).collect();
            let tokens: Vec<GgufValue> = (0..vocab)
                .map(|i| {
                    GgufValue::Str(match i {
                        0 => "<|begin_of_text|>".to_string(),
                        1 => "<|start|>".to_string(),
                        2 => "<|message|>".to_string(),
                        3 => "<|eom|>".to_string(),
                        4 => "<|eot|>".to_string(),
                        _ => format!("g{}", i),
                    })
                })
                .collect();
            let mut b = GgufBuilder::new()
                .kv_str("general.architecture", "muse-glimmer")
                .kv_str("general.name", "mini-muse-glimmer-1.5")
                .kv_u32("muse-glimmer.embedding_length", embd as u32)
                .kv_u32("muse-glimmer.block_count", 2)
                .kv_u32("muse-glimmer.full_attention_interval", 2) // layer 0 = SWA, layer 1 = Global NoPE
                .kv_u32("muse-glimmer.attention.sliding_window", 4)
                .kv_u32("muse-glimmer.attention.head_count", 8)
                .kv_u32("muse-glimmer.attention.head_count_kv", 1)
                .kv_u32("muse-glimmer.attention.key_length", 8)
                .kv_u32("muse-glimmer.feed_forward_length", ff as u32)
                .kv_u32("muse-glimmer.context_length", 64)
                .kv_str("tokenizer.ggml.model", "gpt2")
                .kv_arr("tokenizer.ggml.tokens", tokens)
                .kv_u32("tokenizer.ggml.eos_token_id", 4)
                .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
                .tensor_f32("output_norm.weight", vec![embd], &ones);
            for l in 0..2 {
                let p = format!("blk.{}", l);
                b = b
                    .tensor_f32(&format!("{}.attn_norm.weight", p), vec![embd], &ones)
                    .tensor_f32(&format!("{}.attn_q.weight", p), vec![embd, embd], &wq)
                    .tensor_f32(&format!("{}.attn_k.weight", p), vec![embd, kv_embd], &wkv)
                    .tensor_f32(&format!("{}.attn_v.weight", p), vec![embd, kv_embd], &wkv)
                    .tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![8], &ones_hd)
                    .tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![8], &ones_hd)
                    .tensor_f32(&format!("{}.attn_out.weight", p), vec![embd, embd], &wq)
                    .tensor_f32(&format!("{}.attn_post_norm.weight", p), vec![embd], &ones)
                    .tensor_f32(&format!("{}.ffn_norm.weight", p), vec![embd], &ones)
                    .tensor_f32(&format!("{}.ffn_gate_up.weight", p), vec![embd, ff * 2], &wgu)
                    .tensor_f32(&format!("{}.ffn_down.weight", p), vec![ff, embd], &wdn)
                    .tensor_f32(&format!("{}.ffn_post_norm.weight", p), vec![embd], &ones);
            }
            std::fs::write(&p_muse, b.build()).unwrap();
        }
        let mut muse_opts = LoadOptions::default();
        muse_opts.n_ctx = 32;
        let m_muse_cpu = Model::load(&p_muse, HybridEngine::init(BackendChoice::Cpu, None, 2, None), muse_opts.clone(), None).unwrap();
        let mut pool_mc = m_muse_cpu.new_kv_pool();
        let seq12: Vec<u32> = vec![5, 6, 7, 8, 9, 10, 11, 12, 5, 6, 7, 8];
        let (smc, _, _) = pool_mc.acquire_slot(&seq12).unwrap();
        let logits_m_cpu = m_muse_cpu.eval_tokens(&mut pool_mc.slots[smc], &seq12);
        assert_eq!(logits_m_cpu.len(), 16);
        assert!(logits_m_cpu.iter().all(|v| v.is_finite()));

        let m_muse = Model::load(&p_muse, HybridEngine::init(BackendChoice::Auto, None, 2, None), muse_opts, None).unwrap();
        assert!(m_muse.cfg.arch.is_muse_glimmer());
        // `<|eom|>` (id 3) must NEVER be a stop token; `<|eot|>` (id 4) MUST be a stop token!
        assert!(!m_muse.tok.is_stop(3));
        assert!(m_muse.tok.is_stop(4));
        let mut pool_m = m_muse.new_kv_pool();
        // Layer 0 is SWA (`W=4` -> `ring_cap=8 < n_ctx=32`), Layer 1 is Global (`ring_cap=0`, full 32)!
        assert_eq!(pool_m.slots[0].layers[0].sliding_window, 4);
        assert_eq!(pool_m.slots[0].layers[0].ring_cap, 8);
        assert_eq!(pool_m.slots[0].layers[1].sliding_window, 0);
        // Evaluate 12 tokens (wraps the 8-slot SWA ring buffer!) and verify GPU parity + rewind guard
        let (sm, _, _) = pool_m.acquire_slot(&seq12).unwrap();
        let logits_m = m_muse.eval_tokens(&mut pool_m.slots[sm], &seq12);
        assert_eq!(logits_m.len(), 16);
        assert!(logits_m.iter().all(|v| v.is_finite()));
        let muse_diff = logits_m_cpu
            .iter()
            .zip(logits_m.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(muse_diff < 3e-3, "muse-glimmer GPU vs CPU logits diff={}", muse_diff);
        pool_m.release_slot(sm);
        // Small rewind within slack (`12 -> 10`, rewind 2 <= `8 - 4 = 4`) reuses LCP=10!
        let mut seq_small_rew = seq12[..10].to_vec();
        seq_small_rew.push(13);
        let (_, reuse_ok, _) = pool_m.acquire_slot(&seq_small_rew).unwrap();
        assert_eq!(reuse_ok, 10);
        pool_m.slots[0].n_past = 12;
        pool_m.slots[0].tokens = seq12.clone();
        pool_m.release_slot(0);
        // Large rewind exceeding slack (`12 -> 5`, rewind 7 > `8 - 4 = 4`) safely resets to 0!
        let mut seq_big_rew = seq12[..5].to_vec();
        seq_big_rew.push(14);
        let (_, reuse_rst, _) = pool_m.acquire_slot(&seq_big_rew).unwrap();
        assert_eq!(reuse_rst, 0);
        let _ = std::fs::remove_file(&p_muse);

        // Verify qwen4exp (4-stream HC + Gated DeltaNet + MoE top-2)
        let p_q4 = std::env::temp_dir().join("ferrum_mini_qwen4.gguf");
        std::fs::write(&p_q4, build_mini_qwen4exp_gguf()).unwrap();
        let eng_q4 = HybridEngine::init(BackendChoice::Auto, None, 2, Some(0.5));
        let m_q4 = Model::load(&p_q4, eng_q4, LoadOptions::default(), None).unwrap();
        let mut pool_q4 = m_q4.new_kv_pool();
        let (sq, _, _) = pool_q4.acquire_slot(&[0, 1, 2]).unwrap();
        let logits_q4 = m_q4.eval_tokens(&mut pool_q4.slots[sq], &[0, 1, 2]);
        assert_eq!(logits_q4.len(), 16);
        assert!(logits_q4.iter().all(|v| v.is_finite()));
        let _ = std::fs::remove_file(&p_q4);
    }

    pub fn build_mini_qwen4exp_qsa_gguf(compress_ratio: i32) -> Vec<u8> {
        let (vocab, embd, ff, n_exp, hc, lr) = (16usize, 64usize, 64usize, 4usize, 2usize, 32usize);
        let mut rng = 0x2468_ace0u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.14
        };
        let ones = vec![1.0f32; embd];
        let ones_hc = vec![1.0f32; embd * hc];
        let ones_hd = vec![1.0f32; 16];
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf()).collect();
        let out_head: Vec<f32> = (0..vocab * embd).map(|_| rf()).collect();
        let di_w: Vec<f32> = (0..embd * hc * (lr + hc)).map(|_| rf()).collect();
        let out_hc_d: Vec<f32> = (0..embd * hc * lr).map(|_| rf()).collect();
        let up_w: Vec<f32> = (0..lr * embd * hc).map(|_| rf()).collect();
        let wq_gate: Vec<f32> = (0..embd * (embd * 2)).map(|_| rf()).collect(); // 4 heads * 16 * 2 = 128
        let wk: Vec<f32> = (0..embd * 32).map(|_| rf()).collect(); // 2 kv heads * 16 = 32
        let wv: Vec<f32> = (0..embd * 32).map(|_| rf()).collect();
        let wo: Vec<f32> = (0..embd * embd).map(|_| rf()).collect();
        let idx_k: Vec<f32> = (0..embd * 16).map(|_| rf()).collect();
        let idx_q: Vec<f32> = (0..embd * 32).map(|_| rf()).collect(); // 2 idx heads * 16 = 32
        let router_w: Vec<f32> = (0..embd * n_exp).map(|_| rf()).collect();
        let exps_w: Vec<f32> = (0..embd * ff * n_exp).map(|_| rf()).collect();
        let sh_w: Vec<f32> = (0..embd * ff).map(|_| rf()).collect();
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{}", i))).collect();

        GgufBuilder::new()
            .kv_str("general.architecture", "qwen4exp")
            .kv_str("general.name", "mini-qwen4exp-qsa")
            .kv_u32("qwen4exp.embedding_length", embd as u32)
            .kv_u32("qwen4exp.block_count", 1)
            .kv_u32("qwen4exp.full_attention_interval", 1)
            .kv_arr("qwen4exp.attention.recurrent_layers", vec![GgufValue::Bool(false)])
            .kv_arr("qwen4exp.attention.compress_ratios", vec![GgufValue::I32(compress_ratio)])
            .kv_u32("qwen4exp.attention.indexer.head_count", 2)
            .kv_u32("qwen4exp.attention.indexer.key_length", 16)
            .kv_u32("qwen4exp.attention.indexer.top_k", 8)
            .kv_u32("qwen4exp.hyper_connection.count", hc as u32)
            .kv_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
            .kv_u32("qwen4exp.expert_count", n_exp as u32)
            .kv_u32("qwen4exp.expert_used_count", 2)
            .kv_u32("qwen4exp.expert_feed_forward_length", ff as u32)
            .kv_u32("qwen4exp.attention.head_count", 4)
            .kv_u32("qwen4exp.attention.head_count_kv", 2)
            .kv_u32("qwen4exp.attention.key_length", 16)
            .kv_u32("qwen4exp.rope.dimension_count", 16)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 4)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
            .tensor_f32("output.weight", vec![embd, vocab], &out_head)
            .tensor_f32("blk.0.hc_attn_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.hc_attn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
            .tensor_f32("blk.0.hc_attn_up.weight", vec![lr, embd * hc], &up_w)
            .tensor_f32("blk.0.attn_q.weight", vec![embd, embd * 2], &wq_gate)
            .tensor_f32("blk.0.attn_k.weight", vec![embd, 32], &wk)
            .tensor_f32("blk.0.attn_v.weight", vec![embd, 32], &wv)
            .tensor_f32("blk.0.attn_q_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.0.attn_k_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.0.attn_output.weight", vec![embd, embd], &wo)
            .tensor_f32("blk.0.indexer.k_proj.weight", vec![embd, 16], &idx_k)
            .tensor_f32("blk.0.indexer.k_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.0.indexer.q_proj.weight", vec![embd, 32], &idx_q)
            .tensor_f32("blk.0.indexer.q_norm.weight", vec![16], &ones_hd)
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
            .tensor_f32("output_hc_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("output_hc_down.weight", vec![embd * hc, lr], &out_hc_d)
            .tensor_f32("output_hc_up.weight", vec![lr, embd * hc], &up_w)
            .build()
    }

    #[test]
    fn qwen4_qsa_indexer_fastpath_sparse_selection_and_gpu_parity() {
        let p_qsa = std::env::temp_dir().join("ferrum_mini_qwen4_qsa.gguf");
        let p_dense = std::env::temp_dir().join("ferrum_mini_qwen4_dense.gguf");
        std::fs::write(&p_qsa, build_mini_qwen4exp_qsa_gguf(4)).unwrap();
        std::fs::write(&p_dense, build_mini_qwen4exp_qsa_gguf(0)).unwrap();

        let seq: Vec<u32> = (0..21).map(|i| (i * 3 + 1) as u32 % 16).collect();
        // Below QSA threshold (pos <= 10 -> n_vis = 2 == n_top = 8/4 = 2), QSA == dense!
        let m_qsa_cpu = Model::load(&p_qsa, HybridEngine::init(BackendChoice::Cpu, None, 2, None), LoadOptions::default(), None).unwrap();
        let m_den_cpu = Model::load(&p_dense, HybridEngine::init(BackendChoice::Cpu, None, 2, None), LoadOptions::default(), None).unwrap();
        let mut pool_q = m_qsa_cpu.new_kv_pool();
        let mut pool_d = m_den_cpu.new_kv_pool();
        let (sq, _, _) = pool_q.acquire_slot(&seq).unwrap();
        let (sd, _, _) = pool_d.acquire_slot(&seq).unwrap();
        let l_q11 = m_qsa_cpu.eval_tokens(&mut pool_q.slots[sq], &seq[..11]);
        let l_d11 = m_den_cpu.eval_tokens(&mut pool_d.slots[sd], &seq[..11]);
        let diff_short = l_q11.iter().zip(l_d11.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_short < 1e-6, "below idx_top_k QSA must equal dense: diff={}", diff_short);

        // Above QSA threshold (pos = 20 -> n_vis = 5 > n_top = 2, plus 1 tail token at pos 20):
        let l_q21 = m_qsa_cpu.eval_tokens(&mut pool_q.slots[sq], &seq[11..21]);
        let l_d21 = m_den_cpu.eval_tokens(&mut pool_d.slots[sd], &seq[11..21]);
        assert!(l_q21.iter().all(|v| v.is_finite()));
        let diff_long = l_q21.iter().zip(l_d21.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_long > 1e-5, "above idx_top_k QSA sparse top-2 blocks must differ from dense: diff={}", diff_long);

        // If ROCm GPU is present on this machine, verify GpuStreamPlan paged KV + QSA + Top-K parity!
        let eng_rocm = HybridEngine::init(BackendChoice::Rocm, None, 2, None);
        if eng_rocm.gpu.is_some() {
            let mut opts = LoadOptions::default();
            opts.n_slots = 2;
            opts.unified_kv = true;
            opts.n_ctx = 512;
            let m_gpu = Model::load(&p_qsa, eng_rocm, opts, None).unwrap();
            assert!(m_gpu.has_gpu_stream());
            let mut pool_g = m_gpu.new_kv_pool();
            // Verify CPU KvVec was NOT allocated when gpu_stream owns KV!
            assert_eq!(pool_g.slots[0].layers[0].kv_dim, 0);
            let (sg, r0, _) = pool_g.acquire_slot(&seq).unwrap();
            m_gpu.notify_slot_acquired(sg, r0);
            let mut sp = crate::sampler::SamplingParams::default();
            sp.temperature = 0.6;
            sp.top_k = 8;
            let (_, tk_gpu, _) = m_gpu.eval_tokens_prefill_with_params(&mut pool_g.slots[sg], &seq[..20], Some(&sp), true, false);
            assert_eq!(tk_gpu.len(), 8);
            let l_g21 = m_gpu.forward_token(&mut pool_g.slots[sg], seq[20], 20);
            let gpu_diff = l_q21.iter().zip(l_g21.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(gpu_diff < 5e-3, "ROCm GPU QSA vs CPU QSA diff={}", gpu_diff);
        }

        let _ = std::fs::remove_file(&p_qsa);
        let _ = std::fs::remove_file(&p_dense);
    }

    #[test]
    fn priority_tier_orders_critical_weights_first() {
        let mut names = vec![
            "token_embd.weight",
            "blk.40.ffn_gate_exps.weight",
            "blk.0.ffn_gate_exps.weight",
            "blk.40.nextn.eh_proj.weight",
            "blk.9.attn_k.weight",
            "blk.0.attn_k.weight",
            "output_hc_down.weight",
            "output.weight",
        ];
        names.sort_by_key(|nm| (priority_tier(nm), layer_index_of(nm), *nm));
        assert_eq!(names[0], "output.weight");
        assert_eq!(names[1], "output_hc_down.weight");
        assert_eq!(names[2], "blk.0.attn_k.weight");
        assert_eq!(names[3], "blk.9.attn_k.weight");
        assert_eq!(names[4], "blk.40.nextn.eh_proj.weight");
        assert_eq!(names[5], "blk.40.ffn_gate_exps.weight");
        assert_eq!(names[6], "blk.0.ffn_gate_exps.weight");
        assert_eq!(names[7], "token_embd.weight");
    }

    #[test]
    fn wddm_vram_reserve_and_ple_row_cache_work_deterministically() {
        let gib = 1024u64 * 1024 * 1024;
        let mib = 1024u64 * 1024;
        // Windows 16 GiB GPU with 1,100 MiB external apps -> 1,100 + 768 = 1,868 MiB (> 1,792 floor)
        let r_dyn = compute_effective_vram_reserve_bytes_for_os(16 * gib, 128, 1100 * mib, false, true);
        assert_eq!(r_dyn, 1868 * mib);
        // Windows 16 GiB GPU with 200 MiB external apps -> hits 1,792 MiB floor
        let r_floor = compute_effective_vram_reserve_bytes_for_os(16 * gib, 128, 200 * mib, false, true);
        assert_eq!(r_floor, 1792 * mib);
        // Exact override or non-Windows honors requested reserve directly
        assert_eq!(compute_effective_vram_reserve_bytes_for_os(16 * gib, 128, 1100 * mib, true, true), 128 * mib);
        assert_eq!(compute_effective_vram_reserve_bytes_for_os(16 * gib, 128, 1100 * mib, false, false), 128 * mib);

        // PleRowCache miss -> put -> hit -> eviction test
        let pc = PleRowCache::new(8, 64 * 4 * 2 * (8 * 4 + 8)).unwrap();
        let mut out = [0.0f32; 8];
        assert!(!pc.get_into(42, &mut out));
        let src = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        pc.put(42, &src);
        assert!(pc.get_into(42, &mut out));
        assert_eq!(out, src);
        assert!(!pc.get_into(u32::MAX, &mut out));
    }

    #[test]
    fn graft_ngram_into_tree_reuses_prefix_and_keeps_parents_valid() {
        use crate::gpu_stream::DraftTreeNode;
        let mk = |tok, parent, depth| DraftTreeNode {
            tok,
            parent,
            depth,
            is_primary_sample: false,
            q_dist: Vec::new(),
        };
        let mut nodes = vec![
            mk(10, 0, 1), // id 1
            mk(20, 1, 2), // id 2
            mk(30, 2, 3), // id 3
            mk(91, 1, 2), // id 4 (leaf)
            mk(92, 0, 1), // id 5 (leaf)
            mk(93, 2, 3), // id 6 (leaf)
            mk(94, 0, 1), // id 7 (leaf)
        ];
        // Shares prefix [10, 20] (ids 1, 2), grafts [40, 50] under id 2 at depths 3..4, pops tail leaves 7, 6.
        let g = graft_ngram_into_tree(&mut nodes, &[10, 20, 40, 50], 3, 7);
        assert_eq!(g, 2);
        assert_eq!(nodes.len(), 7);
        assert_eq!((nodes[5].tok, nodes[5].parent, nodes[5].depth), (40, 2, 3));
        assert_eq!((nodes[6].tok, nodes[6].parent, nodes[6].depth), (50, 6, 4));
        // Already fully present -> 0 grafts.
        assert_eq!(graft_ngram_into_tree(&mut nodes, &[10, 20, 40, 50], 3, 7), 0);
        // Never pops protected ancestor even if it's at the tail.
        let mut tiny = vec![mk(10, 0, 1)];
        assert_eq!(graft_ngram_into_tree(&mut tiny, &[10, 20, 30], 2, 1), 0);
        assert_eq!(tiny.len(), 1);
    }

    #[test]
    fn v019_ngram_adaptive_hash_and_suffix_cache() {
        let p = std::env::temp_dir().join(format!("ferrum_v019_ngram_{}.gguf", std::process::id()));
        std::fs::write(&p, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let m = Model::load(&p, HybridEngine::init(BackendChoice::Cpu, None, 1, None), LoadOptions::default(), None).unwrap();
        let _ = std::fs::remove_file(&p);

        // Build history where n=5 match occurs earlier with continuation [101..110],
        // and a newer n=2 match occurs later with continuation [201, 202, 203, 204].
        // Longest-match priority must pick the n=5 continuation and draft up to max_draft!
        let mut hist = vec![
            10, 20, 30, 40, 50,
            101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
            99, 98, 97, 96, 95,
            40, 50, 201, 202, 203, 204,
            77, 76, 75, 74, 73, 72,
            10, 20, 30, 40, 50,
        ];
        let d5 = m.propose_ngram_drafts(&hist, 10);
        assert_eq!(d5, vec![101, 102, 103, 104, 105, 106, 107, 108, 109, 110]);

        // Only n=2 match -> adaptive cap restricts draft depth to 2 even when max_draft=10.
        hist = vec![1, 2, 40, 50, 201, 202, 203, 204, 9, 8, 7, 6, 40, 50];
        let d2 = m.propose_ngram_drafts(&hist, 10);
        assert_eq!(d2, vec![201, 202]);

        // Cross-turn SuffixDraftCache cold-prompt hit (no intra-prompt repetition).
        m.suffix_cache.record_tokens(&[31, 32, 33, 88, 89]);
        let d_cold = m.propose_ngram_drafts(&[31, 32, 33], 8);
        assert_eq!(d_cold, vec![88, 89]);
        // Zero-copy pair API agrees with slice API.
        assert_eq!(m.propose_ngram_drafts_pair(&[31, 32], 33, 8), vec![88, 89]);
    }

    fn v020_check_cpu_single_tp2_pp2(path: &Path, seq: &[u32]) {
        assert!(seq.len() >= 5);
        let m_cpu = Model::load(path, HybridEngine::init(BackendChoice::Cpu, None, 1, None), LoadOptions::default(), None).unwrap();
        let mut pool_cpu = m_cpu.new_kv_pool();
        let (sc, _, _) = pool_cpu.acquire_slot(seq).unwrap();
        let c_pre = m_cpu.eval_tokens(&mut pool_cpu.slots[sc], &seq[..4]);
        let c_dec = m_cpu.forward_token(&mut pool_cpu.slots[sc], seq[4], 4);
        assert!(c_pre.iter().all(|v| v.is_finite()) && c_dec.iter().all(|v| v.is_finite()));

        let eng_gpu = HybridEngine::init(BackendChoice::Auto, None, 1, None);
        if eng_gpu.gpu.is_none() {
            return;
        }
        let mut opts = LoadOptions::default();
        opts.n_slots = 1;
        opts.unified_kv = true;
        opts.n_ctx = 128;
        let m_gpu = Model::load(path, eng_gpu, opts, None).unwrap();
        assert!(m_gpu.has_gpu_stream(), "expected gpu_stream enabled for {:?}", m_gpu.cfg.arch);
        let mut pool_g = m_gpu.new_kv_pool();
        let (sg, r0, _) = pool_g.acquire_slot(seq).unwrap();
        m_gpu.notify_slot_acquired(sg, r0);
        let g_pre = m_gpu.eval_tokens(&mut pool_g.slots[sg], &seq[..4]);
        let g_dec = m_gpu.forward_token(&mut pool_g.slots[sg], seq[4], 4);
        let d_gp = c_pre.iter().zip(g_pre.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d_gd = c_dec.iter().zip(g_dec.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let cpu_gpu_tol = if m_gpu.cfg.arch.is_gemma4() { 4e-3 } else { 1e-3 };
        assert!(d_gp < cpu_gpu_tol, "single-GPU prefill diff={d_gp} tol={cpu_gpu_tol} arch={:?}", m_gpu.cfg.arch);
        assert!(d_gd < cpu_gpu_tol, "single-GPU decode diff={d_gd} tol={cpu_gpu_tol} arch={:?}", m_gpu.cfg.arch);

        // Dual-GPU TP=2 and PP=2 parity (uses peer GPU when present, else reuses dev0 on single-GPU dev host)
        let d = m_cpu.cfg.n_embd;
        let mut emb4 = vec![0.0f32; 4 * d];
        for (i, &t) in seq[..4].iter().enumerate() {
            m_cpu.embed_row(t, &mut emb4[i * d..(i + 1) * d]);
        }
        let mut emb1 = vec![0.0f32; d];
        m_cpu.embed_row(seq[4], &mut emb1);

        let eng_dual = HybridEngine::init(BackendChoice::Auto, None, 1, None);
        let dev0 = eng_dual.gpu.as_ref().unwrap().as_stream_device().unwrap();
        let dev1 = eng_dual.gpu_peer.as_ref().unwrap_or(eng_dual.gpu.as_ref().unwrap()).as_stream_device().unwrap();
        for (label, mode) in [("PP=2", MultiGpuMode::Pp), ("TP=2", MultiGpuMode::Tp)] {
            let mut dual = DualStreamPlan::try_build_with_split(
                dev0, dev1, &m_cpu.gguf, &m_cpu.cfg,
                1, 128, 128, true, KvQuant::F16, KvQuant::F16, 64, 0, mode, None,
            ).unwrap_or_else(|e| panic!("{label} build failed for {:?}: {e}", m_cpu.cfg.arch));
            if mode == MultiGpuMode::Tp {
                assert!(matches!(dual, DualStreamPlan::Tp2(_)), "expected Tp2 plan for {:?}", m_cpu.cfg.arch);
            } else {
                assert!(matches!(dual, DualStreamPlan::Pp2(_)), "expected Pp2 plan for {:?}", m_cpu.cfg.arch);
            }
            dual.on_slot_acquired(0, 0);
            let out_pre = dual.forward_trunk_batch(dev0, dev1, 0, 0, 4, &emb4, &[], -1, -1, false, LogitMode::Full, true, false, true).unwrap();
            let out_dec = dual.forward_trunk_batch(dev0, dev1, 0, 4, 1, &emb1, &[], -1, -1, false, LogitMode::Full, true, false, true).unwrap();
            let d_pre = c_pre.iter().zip(out_pre.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let d_dec = c_dec.iter().zip(out_dec.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let dg_pre = g_pre.iter().zip(out_pre.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let dg_dec = g_dec.iter().zip(out_dec.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            dual.free_all(dev0, dev1);
            if mode == MultiGpuMode::Pp {
                assert!(dg_pre < 1e-4, "{label} vs single-GPU prefill diff={dg_pre} arch={:?}", m_cpu.cfg.arch);
                assert!(dg_dec < 1e-4, "{label} vs single-GPU decode diff={dg_dec} arch={:?}", m_cpu.cfg.arch);
                assert!(d_pre < cpu_gpu_tol, "{label} vs CPU prefill diff={d_pre} tol={cpu_gpu_tol} arch={:?}", m_cpu.cfg.arch);
                assert!(d_dec < cpu_gpu_tol, "{label} vs CPU decode diff={d_dec} tol={cpu_gpu_tol} arch={:?}", m_cpu.cfg.arch);
            } else {
                // Single-GPU fallback runs `ar=bf16-sm`; Gemma 4 dual-branch MoE performs 12 AllReduces.
                let tp_gpu_tol = if m_cpu.cfg.arch.is_gemma4() { 1e-2 } else { 4e-3 };
                let tp_cpu_tol = if m_cpu.cfg.arch.is_gemma4() { 1.2e-2 } else { 3e-3 };
                assert!(dg_pre < tp_gpu_tol, "{label} vs single-GPU prefill diff={dg_pre} tol={tp_gpu_tol} arch={:?}", m_cpu.cfg.arch);
                assert!(dg_dec < tp_gpu_tol, "{label} vs single-GPU decode diff={dg_dec} tol={tp_gpu_tol} arch={:?}", m_cpu.cfg.arch);
                assert!(d_pre < tp_cpu_tol, "{label} vs CPU prefill diff={d_pre} tol={tp_cpu_tol} arch={:?}", m_cpu.cfg.arch);
                assert!(d_dec < tp_cpu_tol, "{label} vs CPU decode diff={d_dec} tol={tp_cpu_tol} arch={:?}", m_cpu.cfg.arch);
            }
        }
    }

    #[test]
    fn v020_gemma4_hybrid_moe_cpu_vs_gpu_and_dual_parity() {
        let (vocab, embd, ff, ff_exp, n_heads, n_kv, hd_g, hd_swa, n_exp, top_k) =
            (16usize, 64usize, 64usize, 32usize, 4usize, 2usize, 64usize, 32usize, 4usize, 2usize);
        let mut rng = 0x2040_9911u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.08
        };
        let rvec = |n: usize, rf: &mut dyn FnMut() -> f32| -> Vec<f32> { (0..n).map(|_| rf()).collect() };
        let ones = |n: usize| vec![1.0f32; n];
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{i}"))).collect();
        let mut gb = GgufBuilder::new()
            .kv_str("general.architecture", "gemma4")
            .kv_str("general.name", "mini-gemma4-v020")
            .kv_u32("gemma4.embedding_length", embd as u32)
            .kv_u32("gemma4.block_count", 4)
            .kv_u32("gemma4.attention.head_count", n_heads as u32)
            .kv_u32("gemma4.attention.head_count_kv", n_kv as u32)
            .kv_u32("gemma4.attention.key_length", hd_g as u32)
            .kv_u32("gemma4.attention.key_length_swa", hd_swa as u32)
            .kv_u32("gemma4.attention.sliding_window", 8)
            .kv_arr("gemma4.attention.sliding_window_pattern", vec![GgufValue::Bool(true), GgufValue::Bool(true), GgufValue::Bool(false), GgufValue::Bool(false)])
            .kv_u32("gemma4.attention.shared_kv_layers", 1)
            .kv_f32("gemma4.rope.freq_base", 1_000_000.0)
            .kv_f32("gemma4.rope.freq_base_swa", 10_000.0)
            .kv_f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)
            .kv_f32("gemma4.final_logit_softcapping", 30.0)
            .kv_u32("gemma4.feed_forward_length", ff as u32)
            .kv_u32("gemma4.expert_count", n_exp as u32)
            .kv_u32("gemma4.expert_used_count", top_k as u32)
            .kv_u32("gemma4.expert_feed_forward_length", ff_exp as u32)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 1)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &rvec(vocab * embd, &mut rf))
            .tensor_f32("output_norm.weight", vec![embd], &ones(embd))
            .tensor_f32("rope_freqs.weight", vec![hd_g / 2], &(0..hd_g / 2).map(|i| 1.0 + i as f32 * 0.05).collect::<Vec<_>>());
        for l in 0..4usize {
            let p = format!("blk.{l}");
            let hd = if l < 2 { hd_swa } else { hd_g };
            let q_d = n_heads * hd;
            let kv_d = n_kv * hd;
            gb = gb
                .tensor_f32(&format!("{p}.attn_norm.weight"), vec![embd], &ones(embd))
                .tensor_f32(&format!("{p}.attn_q_norm.weight"), vec![hd], &ones(hd))
                .tensor_f32(&format!("{p}.attn_output.weight"), vec![q_d, embd], &rvec(q_d * embd, &mut rf))
                .tensor_f32(&format!("{p}.post_attention_norm.weight"), vec![embd], &ones(embd))
                .tensor_f32(&format!("{p}.ffn_norm.weight"), vec![embd], &ones(embd))
                .tensor_f32(&format!("{p}.ffn_gate.weight"), vec![embd, ff], &rvec(embd * ff, &mut rf))
                .tensor_f32(&format!("{p}.ffn_up.weight"), vec![embd, ff], &rvec(embd * ff, &mut rf))
                .tensor_f32(&format!("{p}.ffn_down.weight"), vec![ff, embd], &rvec(ff * embd, &mut rf))
                .tensor_f32(&format!("{p}.post_ffw_norm_1.weight"), vec![embd], &(0..embd).map(|i| 0.8 + (i % 5) as f32 * 0.1).collect::<Vec<_>>())
                .tensor_f32(&format!("{p}.pre_ffw_norm_2.weight"), vec![embd], &ones(embd))
                .tensor_f32(&format!("{p}.ffn_gate_inp.weight"), vec![embd, n_exp], &rvec(embd * n_exp, &mut rf))
                .tensor_f32(&format!("{p}.ffn_gate_inp.scale"), vec![embd], &(0..embd).map(|i| 0.9 + (i % 4) as f32 * 0.05).collect::<Vec<_>>())
                .tensor_f32(&format!("{p}.ffn_gate_up_exps.weight"), vec![embd, 2 * ff_exp, n_exp], &rvec(embd * 2 * ff_exp * n_exp, &mut rf))
                .tensor_f32(&format!("{p}.ffn_down_exps.weight"), vec![ff_exp, embd, n_exp], &rvec(ff_exp * embd * n_exp, &mut rf))
                .tensor_f32(&format!("{p}.post_ffw_norm_2.weight"), vec![embd], &(0..embd).map(|i| 0.85 + (i % 3) as f32 * 0.1).collect::<Vec<_>>())
                .tensor_f32(&format!("{p}.post_ffw_norm.weight"), vec![embd], &ones(embd))
                .tensor_f32(&format!("{p}.layer_output_scale.weight"), vec![1], &[0.92]);
            if l == 0 {
                // Layer 0: V=K fallback (no attn_v.weight)
                gb = gb
                    .tensor_f32(&format!("{p}.attn_q.weight"), vec![embd, q_d], &rvec(embd * q_d, &mut rf))
                    .tensor_f32(&format!("{p}.attn_k.weight"), vec![embd, kv_d], &rvec(embd * kv_d, &mut rf))
                    .tensor_f32(&format!("{p}.attn_k_norm.weight"), vec![hd], &ones(hd));
            } else if l == 1 {
                // Layer 1: fused attn_qkv.weight
                gb = gb
                    .tensor_f32(&format!("{p}.attn_qkv.weight"), vec![embd, q_d + 2 * kv_d], &rvec(embd * (q_d + 2 * kv_d), &mut rf))
                    .tensor_f32(&format!("{p}.attn_k_norm.weight"), vec![hd], &ones(hd));
            } else if l == 2 {
                // Layer 2: full global KV source (own Q/K/V)
                gb = gb
                    .tensor_f32(&format!("{p}.attn_q.weight"), vec![embd, q_d], &rvec(embd * q_d, &mut rf))
                    .tensor_f32(&format!("{p}.attn_k.weight"), vec![embd, kv_d], &rvec(embd * kv_d, &mut rf))
                    .tensor_f32(&format!("{p}.attn_v.weight"), vec![embd, kv_d], &rvec(embd * kv_d, &mut rf))
                    .tensor_f32(&format!("{p}.attn_k_norm.weight"), vec![hd], &ones(hd));
            } else {
                // Layer 3: shared KV (reuses layer 2's K/V; only attn_q.weight present)
                gb = gb.tensor_f32(&format!("{p}.attn_q.weight"), vec![embd, q_d], &rvec(embd * q_d, &mut rf));
            }
        }
        let path = std::env::temp_dir().join(format!("ferrum_mini_gemma4_v020_{}.gguf", std::process::id()));
        std::fs::write(&path, gb.build()).unwrap();
        let res = std::panic::catch_unwind(|| v020_check_cpu_single_tp2_pp2(&path, &[2, 5, 1, 7, 3]));
        let _ = std::fs::remove_file(&path);
        res.unwrap();
    }

    #[test]
    fn v020_glm4_moe_and_dense_cpu_vs_gpu_and_dual_parity() {
        let (vocab, embd, ff, ff_exp, n_heads, n_kv, hd, n_exp, top_k) =
            (16usize, 64usize, 64usize, 32usize, 4usize, 2usize, 16usize, 4usize, 2usize);
        let q_d = n_heads * hd;
        let kv_d = n_kv * hd;
        let mut rng = 0x4747_1234u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.08
        };
        let rvec = |n: usize, rf: &mut dyn FnMut() -> f32| -> Vec<f32> { (0..n).map(|_| rf()).collect() };
        let ones = |n: usize| vec![1.0f32; n];

        // (a) GLM-4.7 MoE (`glm4moe`): leading_dense=1, post_attention_norm as pre-FFN, NeoX RoPE,
        // sigmoid router + exp_probs_b.bias, expert_weights_norm=true, scale=1.6, fused gate_up_exps, un-gated shexp
        let toks_m: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("m{i}"))).collect();
        let mut gm = GgufBuilder::new()
            .kv_str("general.architecture", "glm4moe")
            .kv_str("general.name", "mini-glm4moe-v020")
            .kv_u32("glm4moe.embedding_length", embd as u32)
            .kv_u32("glm4moe.block_count", 3)
            .kv_u32("glm4moe.attention.head_count", n_heads as u32)
            .kv_u32("glm4moe.attention.head_count_kv", n_kv as u32)
            .kv_u32("glm4moe.attention.key_length", hd as u32)
            .kv_u32("glm4moe.feed_forward_length", ff as u32)
            .kv_u32("glm4moe.leading_dense_block_count", 1)
            .kv_u32("glm4moe.expert_count", n_exp as u32)
            .kv_u32("glm4moe.expert_used_count", top_k as u32)
            .kv_u32("glm4moe.expert_feed_forward_length", ff_exp as u32)
            .kv_u32("glm4moe.expert_shared_count", 1)
            .kv_u32("glm4moe.expert_gating_func", 2)
            .kv_bool("glm4moe.expert_weights_norm", true)
            .kv_f32("glm4moe.expert_weights_scale", 1.6)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", toks_m)
            .kv_u32("tokenizer.ggml.eos_token_id", 1)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &rvec(vocab * embd, &mut rf))
            .tensor_f32("output_norm.weight", vec![embd], &ones(embd));
        for l in 0..3usize {
            let p = format!("blk.{l}");
            gm = gm
                .tensor_f32(&format!("{p}.attn_norm.weight"), vec![embd], &ones(embd))
                .tensor_f32(&format!("{p}.attn_q.weight"), vec![embd, q_d], &rvec(embd * q_d, &mut rf))
                .tensor_f32(&format!("{p}.attn_k.weight"), vec![embd, kv_d], &rvec(embd * kv_d, &mut rf))
                .tensor_f32(&format!("{p}.attn_v.weight"), vec![embd, kv_d], &rvec(embd * kv_d, &mut rf))
                .tensor_f32(&format!("{p}.attn_output.weight"), vec![q_d, embd], &rvec(q_d * embd, &mut rf))
                .tensor_f32(&format!("{p}.post_attention_norm.weight"), vec![embd], &ones(embd));
            if l == 0 {
                gm = gm
                    .tensor_f32(&format!("{p}.ffn_gate.weight"), vec![embd, ff], &rvec(embd * ff, &mut rf))
                    .tensor_f32(&format!("{p}.ffn_up.weight"), vec![embd, ff], &rvec(embd * ff, &mut rf))
                    .tensor_f32(&format!("{p}.ffn_down.weight"), vec![ff, embd], &rvec(ff * embd, &mut rf));
            } else {
                gm = gm
                    .tensor_f32(&format!("{p}.ffn_gate_inp.weight"), vec![embd, n_exp], &rvec(embd * n_exp, &mut rf))
                    .tensor_f32(&format!("{p}.exp_probs_b.bias"), vec![n_exp], &[0.3, -0.4, 0.2, -0.1])
                    .tensor_f32(&format!("{p}.ffn_gate_up_exps.weight"), vec![embd, 2 * ff_exp, n_exp], &rvec(embd * 2 * ff_exp * n_exp, &mut rf))
                    .tensor_f32(&format!("{p}.ffn_down_exps.weight"), vec![ff_exp, embd, n_exp], &rvec(ff_exp * embd * n_exp, &mut rf))
                    .tensor_f32(&format!("{p}.ffn_gate_shexp.weight"), vec![embd, ff_exp], &rvec(embd * ff_exp, &mut rf))
                    .tensor_f32(&format!("{p}.ffn_up_shexp.weight"), vec![embd, ff_exp], &rvec(embd * ff_exp, &mut rf))
                    .tensor_f32(&format!("{p}.ffn_down_shexp.weight"), vec![ff_exp, embd], &rvec(ff_exp * embd, &mut rf));
            }
        }
        let p_moe = std::env::temp_dir().join(format!("ferrum_mini_glm4moe_v020_{}.gguf", std::process::id()));
        std::fs::write(&p_moe, gm.build()).unwrap();
        let res_moe = std::panic::catch_unwind(|| v020_check_cpu_single_tp2_pp2(&p_moe, &[1, 4, 2, 6, 3]));
        let _ = std::fs::remove_file(&p_moe);
        res_moe.unwrap();

        // (b) GLM-4 dense (`glm4`): NORM RoPE, post_attention_norm + ffn_norm + post_ffw_norm, fused ffn_up.weight
        let toks_d: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("d{i}"))).collect();
        let mut gd = GgufBuilder::new()
            .kv_str("general.architecture", "glm4")
            .kv_str("general.name", "mini-glm4-dense-v020")
            .kv_u32("glm4.embedding_length", embd as u32)
            .kv_u32("glm4.block_count", 2)
            .kv_u32("glm4.attention.head_count", n_heads as u32)
            .kv_u32("glm4.attention.head_count_kv", n_kv as u32)
            .kv_u32("glm4.attention.key_length", hd as u32)
            .kv_u32("glm4.feed_forward_length", ff as u32)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", toks_d)
            .kv_u32("tokenizer.ggml.eos_token_id", 1)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &rvec(vocab * embd, &mut rf))
            .tensor_f32("output_norm.weight", vec![embd], &ones(embd));
        for l in 0..2usize {
            let p = format!("blk.{l}");
            gd = gd
                .tensor_f32(&format!("{p}.attn_norm.weight"), vec![embd], &ones(embd))
                .tensor_f32(&format!("{p}.attn_q.weight"), vec![embd, q_d], &rvec(embd * q_d, &mut rf))
                .tensor_f32(&format!("{p}.attn_k.weight"), vec![embd, kv_d], &rvec(embd * kv_d, &mut rf))
                .tensor_f32(&format!("{p}.attn_v.weight"), vec![embd, kv_d], &rvec(embd * kv_d, &mut rf))
                .tensor_f32(&format!("{p}.attn_output.weight"), vec![q_d, embd], &rvec(q_d * embd, &mut rf))
                .tensor_f32(&format!("{p}.post_attention_norm.weight"), vec![embd], &ones(embd))
                .tensor_f32(&format!("{p}.ffn_norm.weight"), vec![embd], &ones(embd))
                .tensor_f32(&format!("{p}.ffn_up.weight"), vec![embd, 2 * ff], &rvec(embd * 2 * ff, &mut rf))
                .tensor_f32(&format!("{p}.ffn_down.weight"), vec![ff, embd], &rvec(ff * embd, &mut rf))
                .tensor_f32(&format!("{p}.post_ffw_norm.weight"), vec![embd], &ones(embd));
        }
        let p_den = std::env::temp_dir().join(format!("ferrum_mini_glm4_dense_v020_{}.gguf", std::process::id()));
        std::fs::write(&p_den, gd.build()).unwrap();
        let res_den = std::panic::catch_unwind(|| v020_check_cpu_single_tp2_pp2(&p_den, &[3, 1, 7, 2, 5]));
        let _ = std::fs::remove_file(&p_den);
        res_den.unwrap();
    }

    fn v021_merge_delta(w: &mut [f32], cols: usize, rows: usize, a: &[f32], b: &[f32], rank: usize, scale: f32) {
        for r in 0..rows {
            for c in 0..cols {
                let mut acc = 0.0f32;
                for k in 0..rank {
                    acc += b[r * rank + k] * a[k * cols + c];
                }
                w[r * cols + c] += scale * acc;
            }
        }
    }

    fn v021_check_lora_parity(
        base_path: &Path,
        merged_path: &Path,
        specs: Vec<crate::lora::LoraSpec>,
        seq: &[u32],
    ) {
        assert!(seq.len() >= 5);
        // 1. Analytically merged CPU baseline
        let m_merged = Model::load(merged_path, HybridEngine::init(BackendChoice::Cpu, None, 1, None), LoadOptions::default(), None).unwrap();
        let mut pool_mg = m_merged.new_kv_pool();
        let (sm, _, _) = pool_mg.acquire_slot(seq).unwrap();
        let mg_pre = m_merged.eval_tokens(&mut pool_mg.slots[sm], &seq[..4]);
        let mg_dec = m_merged.forward_token(&mut pool_mg.slots[sm], seq[4], 4);

        // 2. Base + LoRA on CPU
        let mut cpu_opts = LoadOptions::default();
        cpu_opts.lora_adapters = specs.clone();
        let m_cpu = Model::load(base_path, HybridEngine::init(BackendChoice::Cpu, None, 1, None), cpu_opts, None).unwrap();
        let mut pool_c = m_cpu.new_kv_pool();
        let (sc, _, _) = pool_c.acquire_slot(seq).unwrap();
        let c_pre = m_cpu.eval_tokens(&mut pool_c.slots[sc], &seq[..4]);
        let c_dec = m_cpu.forward_token(&mut pool_c.slots[sc], seq[4], 4);

        let d_mc_p = mg_pre.iter().zip(c_pre.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d_mc_d = mg_dec.iter().zip(c_dec.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d_mc_p < 1e-4, "merged vs CPU+LoRA prefill diff={d_mc_p} arch={:?}", m_cpu.cfg.arch);
        assert!(d_mc_d < 1e-4, "merged vs CPU+LoRA decode diff={d_mc_d} arch={:?}", m_cpu.cfg.arch);

        // 3. Single-GPU, PP=2, TP=2
        let eng_gpu = HybridEngine::init(BackendChoice::Auto, None, 1, None);
        if eng_gpu.gpu.is_none() {
            return;
        }
        let mut gpu_opts = LoadOptions::default();
        gpu_opts.n_slots = 1;
        gpu_opts.unified_kv = true;
        gpu_opts.n_ctx = 128;
        gpu_opts.lora_adapters = specs;
        let m_gpu = Model::load(base_path, eng_gpu, gpu_opts, None).unwrap();
        assert!(m_gpu.has_gpu_stream(), "expected gpu_stream for {:?}", m_gpu.cfg.arch);
        let mut pool_g = m_gpu.new_kv_pool();
        let (sg, r0, _) = pool_g.acquire_slot(seq).unwrap();
        m_gpu.notify_slot_acquired(sg, r0);
        let g_pre = m_gpu.eval_tokens(&mut pool_g.slots[sg], &seq[..4]);
        let g_dec = m_gpu.forward_token(&mut pool_g.slots[sg], seq[4], 4);
        let d_gp = c_pre.iter().zip(g_pre.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d_gd = c_dec.iter().zip(g_dec.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let cpu_gpu_tol = 1e-3;
        assert!(d_gp < cpu_gpu_tol, "single-GPU+LoRA prefill diff={d_gp} tol={cpu_gpu_tol}");
        assert!(d_gd < cpu_gpu_tol, "single-GPU+LoRA decode diff={d_gd} tol={cpu_gpu_tol}");

        let d = m_cpu.cfg.n_embd;
        let mut emb4 = vec![0.0f32; 4 * d];
        for (i, &t) in seq[..4].iter().enumerate() {
            m_cpu.embed_row(t, &mut emb4[i * d..(i + 1) * d]);
        }
        let mut emb1 = vec![0.0f32; d];
        m_cpu.embed_row(seq[4], &mut emb1);

        let eng_dual = HybridEngine::init(BackendChoice::Auto, None, 1, None);
        let dev0 = eng_dual.gpu.as_ref().unwrap().as_stream_device().unwrap();
        let dev1 = eng_dual.gpu_peer.as_ref().unwrap_or(eng_dual.gpu.as_ref().unwrap()).as_stream_device().unwrap();
        for (label, mode) in [("PP=2", MultiGpuMode::Pp), ("TP=2", MultiGpuMode::Tp)] {
            let mut dual = DualStreamPlan::try_build_with_split(
                dev0, dev1, &m_cpu.gguf, &m_cpu.cfg,
                1, 128, 128, true, KvQuant::F16, KvQuant::F16, 64, 0, mode, None,
            ).unwrap_or_else(|e| panic!("{label}+LoRA build failed for {:?}: {e}", m_cpu.cfg.arch));
            dual.on_slot_acquired(0, 0);
            let out_pre = dual.forward_trunk_batch(dev0, dev1, 0, 0, 4, &emb4, &[], -1, -1, false, LogitMode::Full, true, false, true).unwrap();
            let out_dec = dual.forward_trunk_batch(dev0, dev1, 0, 4, 1, &emb1, &[], -1, -1, false, LogitMode::Full, true, false, true).unwrap();
            let dg_pre = g_pre.iter().zip(out_pre.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let dg_dec = g_dec.iter().zip(out_dec.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let d_pre = c_pre.iter().zip(out_pre.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let d_dec = c_dec.iter().zip(out_dec.logits.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            dual.free_all(dev0, dev1);
            if mode == MultiGpuMode::Pp {
                assert!(dg_pre < 1e-4, "{label}+LoRA vs single-GPU prefill diff={dg_pre}");
                assert!(dg_dec < 1e-4, "{label}+LoRA vs single-GPU decode diff={dg_dec}");
                assert!(d_pre < cpu_gpu_tol, "{label}+LoRA vs CPU prefill diff={d_pre}");
                assert!(d_dec < cpu_gpu_tol, "{label}+LoRA vs CPU decode diff={d_dec}");
            } else {
                let tp_tol = 4e-3;
                assert!(dg_pre < tp_tol, "{label}+LoRA vs single-GPU prefill diff={dg_pre} tol={tp_tol}");
                assert!(dg_dec < tp_tol, "{label}+LoRA vs single-GPU decode diff={dg_dec} tol={tp_tol}");
                assert!(d_pre < tp_tol, "{label}+LoRA vs CPU prefill diff={d_pre} tol={tp_tol}");
                assert!(d_dec < tp_tol, "{label}+LoRA vs CPU decode diff={d_dec} tol={tp_tol}");
            }
        }
    }

    #[test]
    fn v021_lora_multi_adapter_cpu_gpu_pp2_tp2_and_merged_parity() {
        let dir = std::env::temp_dir().join(format!("ferrum_v021_lora_std_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (vocab, embd, ff, n_heads, n_kv, hd) = (16usize, 64usize, 64usize, 4usize, 2usize, 16usize);
        let q_d = n_heads * hd;
        let kv_d = n_kv * hd;
        let mut rng = 0x2121_5566u32;
        let mut rf = |sc: f32| -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * sc
        };
        let ones = vec![1.0f32; embd];
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf(0.2)).collect();
        let w_out: Vec<f32> = (0..vocab * embd).map(|_| rf(0.15)).collect();
        let qkv0: Vec<f32> = (0..(q_d + 2 * kv_d) * embd).map(|_| rf(0.08)).collect();
        let wo0: Vec<f32> = (0..embd * q_d).map(|_| rf(0.08)).collect();
        let fg0: Vec<f32> = (0..ff * embd).map(|_| rf(0.08)).collect();
        let fu0: Vec<f32> = (0..ff * embd).map(|_| rf(0.08)).collect();
        let fd0: Vec<f32> = (0..embd * ff).map(|_| rf(0.08)).collect();
        let q1: Vec<f32> = (0..q_d * embd).map(|_| rf(0.08)).collect();
        let k1: Vec<f32> = (0..kv_d * embd).map(|_| rf(0.08)).collect();
        let v1: Vec<f32> = (0..kv_d * embd).map(|_| rf(0.08)).collect();
        let wo1: Vec<f32> = (0..embd * q_d).map(|_| rf(0.08)).collect();
        let fg1: Vec<f32> = (0..ff * embd).map(|_| rf(0.08)).collect();
        let fu1: Vec<f32> = (0..ff * embd).map(|_| rf(0.08)).collect();
        let fd1: Vec<f32> = (0..embd * ff).map(|_| rf(0.08)).collect();

        // Adapter 1 (alpha=4.0, rank=2 => eff_scale=2.0)
        let r1 = 2usize;
        let s1 = 4.0f32 / r1 as f32;
        let a1_q0: Vec<f32> = (0..r1 * embd).map(|_| rf(0.25)).collect();
        let b1_q0: Vec<f32> = (0..q_d * r1).map(|_| rf(0.25)).collect();
        let a1_o0: Vec<f32> = (0..r1 * q_d).map(|_| rf(0.25)).collect();
        let b1_o0: Vec<f32> = (0..embd * r1).map(|_| rf(0.25)).collect();
        let a1_g1: Vec<f32> = (0..r1 * embd).map(|_| rf(0.25)).collect();
        let b1_g1: Vec<f32> = (0..ff * r1).map(|_| rf(0.25)).collect();
        let a1_d1: Vec<f32> = (0..r1 * ff).map(|_| rf(0.25)).collect();
        let b1_d1: Vec<f32> = (0..embd * r1).map(|_| rf(0.25)).collect();
        let a1_out: Vec<f32> = (0..r1 * embd).map(|_| rf(0.25)).collect();
        let b1_out: Vec<f32> = (0..vocab * r1).map(|_| rf(0.25)).collect();

        // Adapter 2 (ferrum.lora.scale=1.0, rank=3, scale_override=0.5 => eff_scale=0.5)
        let r2 = 3usize;
        let s2 = 0.5f32;
        let a2_q0: Vec<f32> = (0..r2 * embd).map(|_| rf(0.25)).collect();
        let b2_q0: Vec<f32> = (0..q_d * r2).map(|_| rf(0.25)).collect();
        let a2_k0: Vec<f32> = (0..r2 * embd).map(|_| rf(0.25)).collect();
        let b2_k0: Vec<f32> = (0..kv_d * r2).map(|_| rf(0.25)).collect();
        let a2_u1: Vec<f32> = (0..r2 * embd).map(|_| rf(0.25)).collect();
        let b2_u1: Vec<f32> = (0..ff * r2).map(|_| rf(0.25)).collect();
        let a2_out: Vec<f32> = (0..r2 * embd).map(|_| rf(0.25)).collect();
        let b2_out: Vec<f32> = (0..vocab * r2).map(|_| rf(0.25)).collect();

        let mk_glm4 = |qkv0: &[f32], wo0: &[f32], fg1: &[f32], fu1: &[f32], fd1: &[f32], w_out: &[f32]| -> Vec<u8> {
            let toks: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{i}"))).collect();
            GgufBuilder::new()
                .kv_str("general.architecture", "glm4")
                .kv_str("general.name", "mini-glm4-lora-v021")
                .kv_u32("glm4.embedding_length", embd as u32)
                .kv_u32("glm4.block_count", 2)
                .kv_u32("glm4.attention.head_count", n_heads as u32)
                .kv_u32("glm4.attention.head_count_kv", n_kv as u32)
                .kv_u32("glm4.attention.key_length", hd as u32)
                .kv_u32("glm4.feed_forward_length", ff as u32)
                .kv_str("tokenizer.ggml.model", "gpt2")
                .kv_arr("tokenizer.ggml.tokens", toks)
                .kv_u32("tokenizer.ggml.eos_token_id", 1)
                .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
                .tensor_f32("output_norm.weight", vec![embd], &ones)
                .tensor_f32("output.weight", vec![embd, vocab], w_out)
                .tensor_f32("blk.0.attn_norm.weight", vec![embd], &ones)
                .tensor_f32("blk.0.attn_qkv.weight", vec![embd, q_d + 2 * kv_d], qkv0)
                .tensor_f32("blk.0.attn_output.weight", vec![q_d, embd], wo0)
                .tensor_f32("blk.0.ffn_norm.weight", vec![embd], &ones)
                .tensor_f32("blk.0.ffn_gate.weight", vec![embd, ff], &fg0)
                .tensor_f32("blk.0.ffn_up.weight", vec![embd, ff], &fu0)
                .tensor_f32("blk.0.ffn_down.weight", vec![ff, embd], &fd0)
                .tensor_f32("blk.1.attn_norm.weight", vec![embd], &ones)
                .tensor_f32("blk.1.attn_q.weight", vec![embd, q_d], &q1)
                .tensor_f32("blk.1.attn_k.weight", vec![embd, kv_d], &k1)
                .tensor_f32("blk.1.attn_v.weight", vec![embd, kv_d], &v1)
                .tensor_f32("blk.1.attn_output.weight", vec![q_d, embd], &wo1)
                .tensor_f32("blk.1.ffn_norm.weight", vec![embd], &ones)
                .tensor_f32("blk.1.ffn_gate.weight", vec![embd, ff], fg1)
                .tensor_f32("blk.1.ffn_up.weight", vec![embd, ff], fu1)
                .tensor_f32("blk.1.ffn_down.weight", vec![ff, embd], fd1)
                .build()
        };

        let mut qkv0_m = qkv0.clone();
        v021_merge_delta(&mut qkv0_m[0..q_d * embd], embd, q_d, &a1_q0, &b1_q0, r1, s1);
        v021_merge_delta(&mut qkv0_m[0..q_d * embd], embd, q_d, &a2_q0, &b2_q0, r2, s2);
        v021_merge_delta(&mut qkv0_m[q_d * embd..(q_d + kv_d) * embd], embd, kv_d, &a2_k0, &b2_k0, r2, s2);
        let mut wo0_m = wo0.clone();
        v021_merge_delta(&mut wo0_m, q_d, embd, &a1_o0, &b1_o0, r1, s1);
        let mut fg1_m = fg1.clone();
        v021_merge_delta(&mut fg1_m, embd, ff, &a1_g1, &b1_g1, r1, s1);
        let mut fu1_m = fu1.clone();
        v021_merge_delta(&mut fu1_m, embd, ff, &a2_u1, &b2_u1, r2, s2);
        let mut fd1_m = fd1.clone();
        v021_merge_delta(&mut fd1_m, ff, embd, &a1_d1, &b1_d1, r1, s1);
        let mut w_out_m = w_out.clone();
        v021_merge_delta(&mut w_out_m, embd, vocab, &a1_out, &b1_out, r1, s1);
        v021_merge_delta(&mut w_out_m, embd, vocab, &a2_out, &b2_out, r2, s2);

        let base_p = dir.join("base.gguf");
        let merged_p = dir.join("merged.gguf");
        let l1_p = dir.join("lora1.gguf");
        let l2_p = dir.join("lora2.gguf");
        std::fs::write(&base_p, mk_glm4(&qkv0, &wo0, &fg1, &fu1, &fd1, &w_out)).unwrap();
        std::fs::write(&merged_p, mk_glm4(&qkv0_m, &wo0_m, &fg1_m, &fu1_m, &fd1_m, &w_out_m)).unwrap();
        std::fs::write(
            &l1_p,
            GgufBuilder::new()
                .kv_str("general.type", "adapter")
                .kv_f32("adapter.lora.alpha", 4.0)
                .tensor_f32("blk.0.attn_q.lora_a", vec![embd, r1], &a1_q0)
                .tensor_f32("blk.0.attn_q.lora_b", vec![r1, q_d], &b1_q0)
                .tensor_f32("blk.0.attn_output.weight.lora_a", vec![q_d, r1], &a1_o0)
                .tensor_f32("blk.0.attn_output.weight.lora_b", vec![r1, embd], &b1_o0)
                .tensor_f32("blk.1.ffn_gate.lora_A.weight", vec![embd, r1], &a1_g1)
                .tensor_f32("blk.1.ffn_gate.lora_B.weight", vec![r1, ff], &b1_g1)
                .tensor_f32("blk.1.ffn_down.weight.lora_a.weight", vec![ff, r1], &a1_d1)
                .tensor_f32("blk.1.ffn_down.weight.lora_b.weight", vec![r1, embd], &b1_d1)
                .tensor_f32("output.weight.lora_a", vec![embd, r1], &a1_out)
                .tensor_f32("output.weight.lora_b", vec![r1, vocab], &b1_out)
                .build(),
        ).unwrap();
        std::fs::write(
            &l2_p,
            GgufBuilder::new()
                .kv_str("general.type", "adapter")
                .kv_f32("ferrum.lora.scale", 1.0)
                .tensor_f32("blk.0.attn_q.lora_a", vec![embd, r2], &a2_q0)
                .tensor_f32("blk.0.attn_q.lora_b", vec![r2, q_d], &b2_q0)
                .tensor_f32("blk.0.attn_k.lora_a", vec![embd, r2], &a2_k0)
                .tensor_f32("blk.0.attn_k.lora_b", vec![r2, kv_d], &b2_k0)
                .tensor_f32("blk.1.ffn_up.lora_a", vec![embd, r2], &a2_u1)
                .tensor_f32("blk.1.ffn_up.lora_b", vec![r2, ff], &b2_u1)
                .tensor_f32("output.weight.lora_a", vec![embd, r2], &a2_out)
                .tensor_f32("output.weight.lora_b", vec![r2, vocab], &b2_out)
                .build(),
        ).unwrap();

        let res = std::panic::catch_unwind(|| {
            v021_check_lora_parity(
                &base_p,
                &merged_p,
                vec![
                    crate::lora::LoraSpec { path: l1_p, scale_override: None },
                    crate::lora::LoraSpec { path: l2_p, scale_override: Some(0.5) },
                ],
                &[2, 5, 1, 7, 3],
            );
        });
        let _ = std::fs::remove_dir_all(&dir);
        res.unwrap();
    }

    #[test]
    fn v021_qwen4_lora_deltanet_attn_shexp_parity() {
        let dir = std::env::temp_dir().join(format!("ferrum_v021_lora_q4_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let (vocab, embd, hc, lr, n_heads, n_kv, head_dim, nk, nv, hd_s, n_exp, top_k, ff, ff_sh) =
            (16usize, 64usize, 2usize, 16usize, 4usize, 2usize, 16usize, 4usize, 8usize, 128usize, 4usize, 2usize, 32usize, 32usize);
        let qk_dim = nk * hd_s;
        let v_dim = nv * hd_s;
        let conv_dim = 2 * qk_dim + v_dim;
        let mixed_rows = conv_dim + v_dim;
        let q_d = n_heads * head_dim;
        let q1_rows = q_d * 2;
        let kv_d = n_kv * head_dim;
        let mut rng = 0x4040_7788u32;
        let mut rf = |sc: f32| -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * sc
        };
        let ones = |n: usize| vec![1.0f32; n];
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf(0.2)).collect();
        let w_out: Vec<f32> = (0..vocab * embd).map(|_| rf(0.12)).collect();
        let di_w: Vec<f32> = (0..embd * hc * (lr + hc)).map(|_| rf(0.08)).collect();
        let out_hc_d: Vec<f32> = (0..embd * hc * lr).map(|_| rf(0.08)).collect();
        let up_w: Vec<f32> = (0..lr * embd * hc).map(|_| rf(0.08)).collect();
        let dn_qkvg: Vec<f32> = (0..mixed_rows * embd).map(|_| rf(0.08)).collect();
        let dn_ba: Vec<f32> = (0..(nv * 2) * embd).map(|_| rf(0.08)).collect();
        let dn_conv: Vec<f32> = (0..conv_dim * 4).map(|_| rf(0.08)).collect();
        let dn_out: Vec<f32> = (0..embd * v_dim).map(|_| rf(0.08)).collect();
        let ssm_a = vec![-0.5f32; nv];
        let ssm_dt = vec![0.1f32; nv];
        let router: Vec<f32> = (0..n_exp * embd).map(|_| rf(0.08)).collect();
        let exps_gu: Vec<f32> = (0..n_exp * ff * embd).map(|_| rf(0.08)).collect();
        let exps_d: Vec<f32> = (0..n_exp * embd * ff).map(|_| rf(0.08)).collect();
        let sh_g: Vec<f32> = (0..ff_sh * embd).map(|_| rf(0.08)).collect();
        let sh_u: Vec<f32> = (0..ff_sh * embd).map(|_| rf(0.08)).collect();
        let sh_d: Vec<f32> = (0..embd * ff_sh).map(|_| rf(0.08)).collect();
        let sh_ginp: Vec<f32> = (0..embd).map(|_| rf(0.08)).collect();
        let q1: Vec<f32> = (0..q1_rows * embd).map(|_| rf(0.08)).collect();
        let k1: Vec<f32> = (0..kv_d * embd).map(|_| rf(0.08)).collect();
        let v1: Vec<f32> = (0..kv_d * embd).map(|_| rf(0.08)).collect();
        let wo1: Vec<f32> = (0..embd * q_d).map(|_| rf(0.08)).collect();

        let r = 2usize;
        let alpha = 2.0f32;
        let sc = alpha / r as f32;
        let a_qkvg: Vec<f32> = (0..r * embd).map(|_| rf(0.2)).collect();
        let b_qkvg: Vec<f32> = (0..mixed_rows * r).map(|_| rf(0.2)).collect();
        let a_ba: Vec<f32> = (0..r * embd).map(|_| rf(0.2)).collect();
        let b_ba: Vec<f32> = (0..(nv * 2) * r).map(|_| rf(0.2)).collect();
        let a_dno: Vec<f32> = (0..r * v_dim).map(|_| rf(0.2)).collect();
        let b_dno: Vec<f32> = (0..embd * r).map(|_| rf(0.2)).collect();
        let a_rt: Vec<f32> = (0..r * embd).map(|_| rf(0.05)).collect();
        let b_rt: Vec<f32> = (0..n_exp * r).map(|_| rf(0.05)).collect();
        let a_shg: Vec<f32> = (0..r * embd).map(|_| rf(0.2)).collect();
        let b_shg: Vec<f32> = (0..ff_sh * r).map(|_| rf(0.2)).collect();
        let a_shu: Vec<f32> = (0..r * embd).map(|_| rf(0.2)).collect();
        let b_shu: Vec<f32> = (0..ff_sh * r).map(|_| rf(0.2)).collect();
        let a_shd: Vec<f32> = (0..r * ff_sh).map(|_| rf(0.2)).collect();
        let b_shd: Vec<f32> = (0..embd * r).map(|_| rf(0.2)).collect();
        let a_q1: Vec<f32> = (0..r * embd).map(|_| rf(0.2)).collect();
        let b_q1: Vec<f32> = (0..q1_rows * r).map(|_| rf(0.2)).collect();
        let a_k1: Vec<f32> = (0..r * embd).map(|_| rf(0.2)).collect();
        let b_k1: Vec<f32> = (0..kv_d * r).map(|_| rf(0.2)).collect();
        let a_v1: Vec<f32> = (0..r * embd).map(|_| rf(0.2)).collect();
        let b_v1: Vec<f32> = (0..kv_d * r).map(|_| rf(0.2)).collect();
        let a_o1: Vec<f32> = (0..r * q_d).map(|_| rf(0.2)).collect();
        let b_o1: Vec<f32> = (0..embd * r).map(|_| rf(0.2)).collect();
        let a_out: Vec<f32> = (0..r * embd).map(|_| rf(0.2)).collect();
        let b_out: Vec<f32> = (0..vocab * r).map(|_| rf(0.2)).collect();

        #[allow(clippy::too_many_arguments)]
        let mk_q4 = |dn_qkvg: &[f32], dn_ba: &[f32], dn_out: &[f32], router0: &[f32], sh_g: &[f32], sh_u: &[f32], sh_d: &[f32], q1: &[f32], k1: &[f32], v1: &[f32], wo1: &[f32], w_out: &[f32]| -> Vec<u8> {
            let toks: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("q{i}"))).collect();
            GgufBuilder::new()
                .kv_str("general.architecture", "qwen4exp")
                .kv_str("general.name", "mini-qwen4-lora-v021")
                .kv_u32("qwen4exp.embedding_length", embd as u32)
                .kv_u32("qwen4exp.block_count", 2)
                .kv_u32("qwen4exp.full_attention_interval", 2)
                .kv_arr("qwen4exp.attention.recurrent_layers", vec![GgufValue::Bool(true), GgufValue::Bool(false)])
                .kv_u32("qwen4exp.hyper_connection.count", hc as u32)
                .kv_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
                .kv_u32("qwen4exp.attention.head_count", n_heads as u32)
                .kv_u32("qwen4exp.attention.head_count_kv", n_kv as u32)
                .kv_u32("qwen4exp.attention.key_length", head_dim as u32)
                .kv_u32("qwen4exp.rope.dimension_count", head_dim as u32)
                .kv_u32("qwen4exp.ssm.conv_kernel", 4)
                .kv_u32("qwen4exp.ssm.state_size", hd_s as u32)
                .kv_u32("qwen4exp.ssm.group_count", nk as u32)
                .kv_u32("qwen4exp.ssm.time_step_rank", nv as u32)
                .kv_u32("qwen4exp.ssm.inner_size", v_dim as u32)
                .kv_u32("qwen4exp.expert_count", n_exp as u32)
                .kv_u32("qwen4exp.expert_used_count", top_k as u32)
                .kv_u32("qwen4exp.expert_feed_forward_length", ff as u32)
                .kv_u32("qwen4exp.expert_shared_feed_forward_length", ff_sh as u32)
                .kv_str("tokenizer.ggml.model", "gpt2")
                .kv_arr("tokenizer.ggml.tokens", toks)
                .kv_u32("tokenizer.ggml.eos_token_id", 0)
                .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
                .tensor_f32("output_hc_norm.weight", vec![embd * hc], &ones(embd * hc))
                .tensor_f32("output_hc_down.weight", vec![embd * hc, lr], &out_hc_d)
                .tensor_f32("output_hc_up.weight", vec![lr, embd * hc], &up_w)
                .tensor_f32("output.weight", vec![embd, vocab], w_out)
                // Layer 0: Gated DeltaNet + MoE + shared expert
                .tensor_f32("blk.0.hc_attn_norm.weight", vec![embd * hc], &ones(embd * hc))
                .tensor_f32("blk.0.hc_attn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
                .tensor_f32("blk.0.hc_attn_up.weight", vec![lr, embd * hc], &up_w)
                .tensor_f32("blk.0.attn_qkv_gate.weight", vec![embd, mixed_rows], dn_qkvg)
                .tensor_f32("blk.0.ssm_beta_alpha.weight", vec![embd, nv * 2], dn_ba)
                .tensor_f32("blk.0.ssm_conv1d.weight", vec![4, conv_dim], &dn_conv)
                .tensor_f32("blk.0.ssm_a", vec![nv], &ssm_a)
                .tensor_f32("blk.0.ssm_dt.bias", vec![nv], &ssm_dt)
                .tensor_f32("blk.0.ssm_norm.weight", vec![hd_s], &ones(hd_s))
                .tensor_f32("blk.0.ssm_out.weight", vec![v_dim, embd], dn_out)
                .tensor_f32("blk.0.hc_ffn_norm.weight", vec![embd * hc], &ones(embd * hc))
                .tensor_f32("blk.0.hc_ffn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
                .tensor_f32("blk.0.hc_ffn_up.weight", vec![lr, embd * hc], &up_w)
                .tensor_f32("blk.0.ffn_gate_inp.weight", vec![embd, n_exp], router0)
                .tensor_f32("blk.0.ffn_gate_exps.weight", vec![embd, ff, n_exp], &exps_gu)
                .tensor_f32("blk.0.ffn_up_exps.weight", vec![embd, ff, n_exp], &exps_gu)
                .tensor_f32("blk.0.ffn_down_exps.weight", vec![ff, embd, n_exp], &exps_d)
                .tensor_f32("blk.0.ffn_gate_shexp.weight", vec![embd, ff_sh], sh_g)
                .tensor_f32("blk.0.ffn_up_shexp.weight", vec![embd, ff_sh], sh_u)
                .tensor_f32("blk.0.ffn_down_shexp.weight", vec![ff_sh, embd], sh_d)
                .tensor_f32("blk.0.ffn_gate_inp_shexp.weight", vec![embd], &sh_ginp)
                // Layer 1: Full Attn + MoE
                .tensor_f32("blk.1.hc_attn_norm.weight", vec![embd * hc], &ones(embd * hc))
                .tensor_f32("blk.1.hc_attn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
                .tensor_f32("blk.1.hc_attn_up.weight", vec![lr, embd * hc], &up_w)
                .tensor_f32("blk.1.attn_q.weight", vec![embd, q1_rows], q1)
                .tensor_f32("blk.1.attn_k.weight", vec![embd, kv_d], k1)
                .tensor_f32("blk.1.attn_v.weight", vec![embd, kv_d], v1)
                .tensor_f32("blk.1.attn_output.weight", vec![q_d, embd], wo1)
                .tensor_f32("blk.1.attn_q_norm.weight", vec![head_dim], &ones(head_dim))
                .tensor_f32("blk.1.attn_k_norm.weight", vec![head_dim], &ones(head_dim))
                .tensor_f32("blk.1.hc_ffn_norm.weight", vec![embd * hc], &ones(embd * hc))
                .tensor_f32("blk.1.hc_ffn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
                .tensor_f32("blk.1.hc_ffn_up.weight", vec![lr, embd * hc], &up_w)
                .tensor_f32("blk.1.ffn_gate_inp.weight", vec![embd, n_exp], &router)
                .tensor_f32("blk.1.ffn_gate_exps.weight", vec![embd, ff, n_exp], &exps_gu)
                .tensor_f32("blk.1.ffn_up_exps.weight", vec![embd, ff, n_exp], &exps_gu)
                .tensor_f32("blk.1.ffn_down_exps.weight", vec![ff, embd, n_exp], &exps_d)
                .build()
        };

        let mut dn_qkvg_m = dn_qkvg.clone(); v021_merge_delta(&mut dn_qkvg_m, embd, mixed_rows, &a_qkvg, &b_qkvg, r, sc);
        let mut dn_ba_m = dn_ba.clone(); v021_merge_delta(&mut dn_ba_m, embd, nv * 2, &a_ba, &b_ba, r, sc);
        let mut dn_out_m = dn_out.clone(); v021_merge_delta(&mut dn_out_m, v_dim, embd, &a_dno, &b_dno, r, sc);
        let mut rt_m = router.clone(); v021_merge_delta(&mut rt_m, embd, n_exp, &a_rt, &b_rt, r, sc);
        let mut shg_m = sh_g.clone(); v021_merge_delta(&mut shg_m, embd, ff_sh, &a_shg, &b_shg, r, sc);
        let mut shu_m = sh_u.clone(); v021_merge_delta(&mut shu_m, embd, ff_sh, &a_shu, &b_shu, r, sc);
        let mut shd_m = sh_d.clone(); v021_merge_delta(&mut shd_m, ff_sh, embd, &a_shd, &b_shd, r, sc);
        let mut q1_m = q1.clone(); v021_merge_delta(&mut q1_m, embd, q1_rows, &a_q1, &b_q1, r, sc);
        let mut k1_m = k1.clone(); v021_merge_delta(&mut k1_m, embd, kv_d, &a_k1, &b_k1, r, sc);
        let mut v1_m = v1.clone(); v021_merge_delta(&mut v1_m, embd, kv_d, &a_v1, &b_v1, r, sc);
        let mut wo1_m = wo1.clone(); v021_merge_delta(&mut wo1_m, q_d, embd, &a_o1, &b_o1, r, sc);
        let mut wo_m = w_out.clone(); v021_merge_delta(&mut wo_m, embd, vocab, &a_out, &b_out, r, sc);

        let base_p = dir.join("base_q4.gguf");
        let merged_p = dir.join("merged_q4.gguf");
        let lora_p = dir.join("lora_q4.gguf");
        std::fs::write(&base_p, mk_q4(&dn_qkvg, &dn_ba, &dn_out, &router, &sh_g, &sh_u, &sh_d, &q1, &k1, &v1, &wo1, &w_out)).unwrap();
        std::fs::write(&merged_p, mk_q4(&dn_qkvg_m, &dn_ba_m, &dn_out_m, &rt_m, &shg_m, &shu_m, &shd_m, &q1_m, &k1_m, &v1_m, &wo1_m, &wo_m)).unwrap();
        std::fs::write(
            &lora_p,
            GgufBuilder::new()
                .kv_str("general.type", "adapter")
                .kv_f32("adapter.lora.alpha", alpha)
                .tensor_f32("blk.0.attn_qkv_gate.lora_a", vec![embd, r], &a_qkvg)
                .tensor_f32("blk.0.attn_qkv_gate.lora_b", vec![r, mixed_rows], &b_qkvg)
                .tensor_f32("blk.0.ssm_beta_alpha.lora_a", vec![embd, r], &a_ba)
                .tensor_f32("blk.0.ssm_beta_alpha.lora_b", vec![r, nv * 2], &b_ba)
                .tensor_f32("blk.0.ssm_out.lora_a", vec![v_dim, r], &a_dno)
                .tensor_f32("blk.0.ssm_out.lora_b", vec![r, embd], &b_dno)
                .tensor_f32("blk.0.ffn_gate_inp.lora_a", vec![embd, r], &a_rt)
                .tensor_f32("blk.0.ffn_gate_inp.lora_b", vec![r, n_exp], &b_rt)
                .tensor_f32("blk.0.ffn_gate_shexp.lora_a", vec![embd, r], &a_shg)
                .tensor_f32("blk.0.ffn_gate_shexp.lora_b", vec![r, ff_sh], &b_shg)
                .tensor_f32("blk.0.ffn_up_shexp.lora_a", vec![embd, r], &a_shu)
                .tensor_f32("blk.0.ffn_up_shexp.lora_b", vec![r, ff_sh], &b_shu)
                .tensor_f32("blk.0.ffn_down_shexp.lora_a", vec![ff_sh, r], &a_shd)
                .tensor_f32("blk.0.ffn_down_shexp.lora_b", vec![r, embd], &b_shd)
                .tensor_f32("blk.1.attn_q.lora_a", vec![embd, r], &a_q1)
                .tensor_f32("blk.1.attn_q.lora_b", vec![r, q1_rows], &b_q1)
                .tensor_f32("blk.1.attn_k.lora_a", vec![embd, r], &a_k1)
                .tensor_f32("blk.1.attn_k.lora_b", vec![r, kv_d], &b_k1)
                .tensor_f32("blk.1.attn_v.lora_a", vec![embd, r], &a_v1)
                .tensor_f32("blk.1.attn_v.lora_b", vec![r, kv_d], &b_v1)
                .tensor_f32("blk.1.attn_output.lora_a", vec![q_d, r], &a_o1)
                .tensor_f32("blk.1.attn_output.lora_b", vec![r, embd], &b_o1)
                .tensor_f32("output.weight.lora_a", vec![embd, r], &a_out)
                .tensor_f32("output.weight.lora_b", vec![r, vocab], &b_out)
                .build(),
        ).unwrap();

        let res = std::panic::catch_unwind(|| {
            v021_check_lora_parity(
                &base_p,
                &merged_p,
                vec![crate::lora::LoraSpec { path: lora_p, scale_override: None }],
                &[1, 3, 2, 6, 4],
            );
        });
        let _ = std::fs::remove_dir_all(&dir);
        res.unwrap();
    }

    #[test]
    fn v022_output_lang_allows_chinese_in_think_and_masks_output_across_cpu_gpu_pp2_tp2() {
        let dir = std::env::temp_dir().join(format!("ferrum_v022_lang_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Vocab layout (16 tokens):
        // 0: <|im_end|>, 1: <think>, 2: </think>, 3: 中 (Hanzi - highest raw logit!),
        // 4: 한 (Hangul - second highest raw logit!), 5: a (Latin), 6..15: ASCII filler
        let vocab_strs = [
            "<|im_end|>", "<think>", "</think>", "中", "한", "a",
            "b", "c", "d", "e", "f", "g", "h", "i", "j", "k",
        ];
        let tok_types: Vec<u32> = vocab_strs
            .iter()
            .enumerate()
            .map(|(i, _)| if i <= 2 { 3 } else { 1 })
            .collect();
        let (vocab, embd, ff, n_heads, n_kv, hd) = (16usize, 64usize, 64usize, 4usize, 2usize, 16usize);
        let q_d = n_heads * hd;
        let kv_d = n_kv * hd;
        let ones = vec![1.0f32; embd];
        let zeros = vec![0.0f32; q_d * embd];
        // Make all token embeddings identical positive unit-ish vector along dim 0 so output.weight row 3 ("中")
        // strictly wins raw logit everywhere, and row 4 ("한") strictly wins when row 3 is masked!
        let mut tok_emb = vec![0.0f32; vocab * embd];
        for t in 0..vocab {
            tok_emb[t * embd] = 1.0;
        }
        let mut w_out = vec![0.0f32; vocab * embd];
        for t in 0..vocab {
            w_out[t * embd] = match t {
                3 => 8.0, // 中
                4 => 5.0, // 한
                5 => 2.0, // a
                _ => -1.0,
            };
        }
        let z_kv = vec![0.0f32; kv_d * embd];
        let z_ff = vec![0.0f32; ff * embd];
        let z_fd = vec![0.0f32; embd * ff];
        let toks: Vec<GgufValue> = vocab_strs.iter().map(|s| GgufValue::Str(s.to_string())).collect();
        let raw = GgufBuilder::new()
            .kv_str("general.architecture", "glm4")
            .kv_str("general.name", "mini-glm4-lang-v022")
            .kv_u32("glm4.embedding_length", embd as u32)
            .kv_u32("glm4.block_count", 2)
            .kv_u32("glm4.attention.head_count", n_heads as u32)
            .kv_u32("glm4.attention.head_count_kv", n_kv as u32)
            .kv_u32("glm4.attention.key_length", hd as u32)
            .kv_u32("glm4.feed_forward_length", ff as u32)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", toks)
            .kv_arr("tokenizer.ggml.token_type", tok_types.into_iter().map(GgufValue::U32).collect())
            .kv_u32("tokenizer.ggml.eos_token_id", 0)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
            .tensor_f32("output_norm.weight", vec![embd], &ones)
            .tensor_f32("output.weight", vec![embd, vocab], &w_out)
            .tensor_f32("blk.0.attn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.0.attn_q.weight", vec![embd, q_d], &zeros)
            .tensor_f32("blk.0.attn_k.weight", vec![embd, kv_d], &z_kv)
            .tensor_f32("blk.0.attn_v.weight", vec![embd, kv_d], &z_kv)
            .tensor_f32("blk.0.attn_output.weight", vec![q_d, embd], &zeros)
            .tensor_f32("blk.0.ffn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.0.ffn_gate.weight", vec![embd, ff], &z_ff)
            .tensor_f32("blk.0.ffn_up.weight", vec![embd, ff], &z_ff)
            .tensor_f32("blk.0.ffn_down.weight", vec![ff, embd], &z_fd)
            .tensor_f32("blk.1.attn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.1.attn_q.weight", vec![embd, q_d], &zeros)
            .tensor_f32("blk.1.attn_k.weight", vec![embd, kv_d], &z_kv)
            .tensor_f32("blk.1.attn_v.weight", vec![embd, kv_d], &z_kv)
            .tensor_f32("blk.1.attn_output.weight", vec![q_d, embd], &zeros)
            .tensor_f32("blk.1.ffn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.1.ffn_gate.weight", vec![embd, ff], &z_ff)
            .tensor_f32("blk.1.ffn_up.weight", vec![embd, ff], &z_ff)
            .tensor_f32("blk.1.ffn_down.weight", vec![ff, embd], &z_fd)
            .build();
        let model_p = dir.join("mini_lang.gguf");
        std::fs::write(&model_p, raw).unwrap();

        let res = std::panic::catch_unwind(|| {
            let pol = crate::lang_guard::OutputLangPolicy::parse("ko", true).unwrap();
            let c = pol.resolve_for_request("안녕", "", "안녕").unwrap();

            // 1. CPU: unmasked in <think> emits 中 (3); masked post-</think> emits 한 (4)
            let m_cpu = Model::load(&model_p, HybridEngine::init(BackendChoice::Cpu, None, 1, None), LoadOptions::default(), None).unwrap();
            let mask = m_cpu.vocab_lang.build_mask(c.allowed_scripts, &c.exempt_chars);
            assert!(!crate::lang_guard::VocabLangTable::is_token_allowed(&mask, 3));
            assert!(crate::lang_guard::VocabLangTable::is_token_allowed(&mask, 4));
            let mut pool_c = m_cpu.new_kv_pool();
            let (sc, _, _) = pool_c.acquire_slot(&[1]).unwrap();
            let lg_unmasked = m_cpu.eval_tokens(&mut pool_c.slots[sc], &[1]);
            let best_unmasked = lg_unmasked.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
            assert_eq!(best_unmasked, 3, "CPU inside <think> must emit Hanzi 3 unmasked");
            let mut lg_masked = lg_unmasked;
            crate::lang_guard::VocabLangTable::apply_bitmask_to_logits(&mask, &mut lg_masked);
            let best_masked = lg_masked.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
            assert_eq!(best_masked, 4, "CPU post-</think> must emit Hangul 4");

            // 2. Single-GPU, PP=2, TP=2: Argmax & TopK parity
            let eng_gpu = HybridEngine::init(BackendChoice::Auto, None, 1, None);
            if eng_gpu.gpu.is_none() {
                return;
            }
            let mut opts = LoadOptions::default();
            opts.n_slots = 1;
            opts.n_ctx = 64;
            opts.unified_kv = true;
            let m_gpu = Model::load(&model_p, eng_gpu, opts, None).unwrap();
            let mut pg = m_gpu.new_kv_pool();
            let (sg, r0, _) = pg.acquire_slot(&[1]).unwrap();
            m_gpu.notify_slot_acquired(sg, r0);
            m_gpu.set_slot_vocab_mask(sg, Some(&mask));
            m_gpu.set_slot_vocab_mask_active(sg, false);
            let (u_id, _) = m_gpu.eval_single_argmax(&mut pg.slots[sg], 1);
            assert_eq!(u_id, Some(3), "single-GPU inside <think> must emit 3");
            m_gpu.set_slot_vocab_mask_active(sg, true);
            let (m_id, _) = m_gpu.eval_single_argmax(&mut pg.slots[sg], 2);
            assert_eq!(m_id, Some(4), "single-GPU post-</think> Argmax must emit 4");
            let mut tk_sp = crate::sampler::SamplingParams::default();
            tk_sp.temperature = 0.8;
            tk_sp.top_k = 4;
            tk_sp.top_p = 1.0;
            let mut smp = crate::sampler::Sampler::new(7);
            let tk_id = m_gpu.eval_single_sampled(&mut pg.slots[sg], 4, &mut smp, &[], &tk_sp);
            assert_ne!(tk_id, Some(3), "single-GPU post-</think> TopK must never emit masked 3");
            m_gpu.set_slot_vocab_mask_active(sg, false);

            // Verify PP=2 and TP=2 with DualStreamPlan
            let mut emb1 = vec![0.0f32; embd];
            m_cpu.embed_row(1, &mut emb1);
            let eng_d = HybridEngine::init(BackendChoice::Auto, None, 1, None);
            let dev0 = eng_d.gpu.as_ref().unwrap().as_stream_device().unwrap();
            let dev1 = eng_d.gpu_peer.as_ref().unwrap_or(eng_d.gpu.as_ref().unwrap()).as_stream_device().unwrap();
            for (label, mode) in [("PP=2", MultiGpuMode::Pp), ("TP=2", MultiGpuMode::Tp)] {
                let mut dual = DualStreamPlan::try_build_with_split(
                    dev0, dev1, &m_cpu.gguf, &m_cpu.cfg,
                    1, 64, 64, true, KvQuant::F16, KvQuant::F16, 64, 0, mode, None,
                ).unwrap();
                dual.on_slot_acquired(0, 0);
                dual.set_slot_vocab_mask(dev0, dev1, 0, Some(&mask));
                dual.set_slot_vocab_mask_active(0, false);
                let out_u = dual.forward_trunk_batch(dev0, dev1, 0, 0, 1, &emb1, &[], -1, -1, false, LogitMode::Argmax, true, false, true).unwrap();
                assert_eq!(out_u.argmax_ids, vec![3], "{label} inside <think> must emit 3");
                dual.set_slot_vocab_mask_active(0, true);
                let out_m = dual.forward_trunk_batch(dev0, dev1, 0, 1, 1, &emb1, &[], -1, -1, false, LogitMode::Argmax, true, false, true).unwrap();
                assert_eq!(out_m.argmax_ids, vec![4], "{label} post-</think> Argmax must emit 4");
                let out_tk = dual.forward_trunk_batch(dev0, dev1, 0, 2, 1, &emb1, &[], -1, -1, false, LogitMode::TopK(3), true, false, true).unwrap();
                let ids: Vec<u32> = out_tk.topk[0].iter().map(|&(i, _)| i).collect();
                assert!(!ids.contains(&3), "{label} post-</think> TopK must exclude masked 3 (got {ids:?})");
                assert!(ids.contains(&4), "{label} post-</think> TopK must include 4 (got {ids:?})");
                dual.set_slot_vocab_mask_active(0, false);
                dual.free_all(dev0, dev1);
            }
        });
        let _ = std::fs::remove_dir_all(&dir);
        res.unwrap();
    }

    #[test]
    fn v0221_speculative_split_utf8_and_think_boundary_no_ufffd() {
        let dir = std::env::temp_dir().join(format!("ferrum_v0221_utf8_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Build minimal GPT-2 byte->char encoder for split UTF-8 byte prefixes.
        let mut b2c = ['\0'; 256];
        let mut extra = 0u32;
        for b in 0u32..=255 {
            let direct = (0x21..=0x7E).contains(&b)
                || (0xA1..=0xAC).contains(&b)
                || (0xAE..=0xFF).contains(&b);
            if direct {
                b2c[b as usize] = char::from_u32(b).unwrap();
            } else {
                b2c[b as usize] = char::from_u32(256 + extra).unwrap();
                extra += 1;
            }
        }
        let enc_bytes = |bs: &[u8]| -> String { bs.iter().map(|&b| b2c[b as usize]).collect() };

        // Vocab layout (16 tokens):
        // 0: <|im_end|>, 1: <think>, 2: </think>, 3: 中 (Hanzi), 4: 한 (Hangul),
        // 5: [0xED, 0x82] (킴 prefix), 6: <0xB4> (킴 cont),
        // 7: [0xE2, 0x9D] (❌ prefix), 8: <0x8C> (❌ cont),
        // 9..15: ASCII filler
        let tok_kim_pre = enc_bytes(&[0xED, 0x82]);
        let tok_x_pre = enc_bytes(&[0xE2, 0x9D]);
        let vocab_strs: [&str; 16] = [
            "<|im_end|>", "<think>", "</think>", "中", "한",
            &tok_kim_pre, "<0xB4>", &tok_x_pre, "<0x8C>",
            "a", "b", "c", "d", "e", "f", "g",
        ];
        let tok_types: Vec<u32> = (0..16)
            .map(|i| match i {
                0..=2 => 3,
                6 | 8 => 6,
                _ => 1,
            })
            .collect();
        let (vocab, embd, ff, n_heads, n_kv, hd) = (16usize, 64usize, 64usize, 4usize, 2usize, 16usize);
        let q_d = n_heads * hd;
        let kv_d = n_kv * hd;
        let ones = vec![1.0f32; embd];
        let zeros = vec![0.0f32; q_d * embd];
        // Dim 0 drives split-UTF8 test (input token 1); dim 1 drives </think> boundary test (input token 9).
        let mut tok_emb = vec![0.0f32; vocab * embd];
        for t in 0..vocab {
            if t == 9 {
                tok_emb[t * embd + 1] = 1.0;
            } else {
                tok_emb[t * embd] = 1.0;
            }
        }
        let mut w_out = vec![0.0f32; vocab * embd];
        for t in 0..vocab {
            w_out[t * embd] = match t {
                5 => 9.0, // [0xED, 0x82]
                6 => 8.0, // <0xB4>
                3 => 7.0, // 中
                4 => 5.0, // 한
                7 => 4.0, // [0xE2, 0x9D]
                8 => 3.0, // <0x8C>
                _ => -1.0,
            };
            w_out[t * embd + 1] = match t {
                2 => 12.0, // </think>
                3 => 10.0, // 中
                4 => 5.0,  // 한
                _ => -1.0,
            };
        }
        let z_kv = vec![0.0f32; kv_d * embd];
        let z_ff = vec![0.0f32; ff * embd];
        let z_fd = vec![0.0f32; embd * ff];
        let toks: Vec<GgufValue> = vocab_strs.iter().map(|s| GgufValue::Str(s.to_string())).collect();
        let merges = vec![GgufValue::Str("a b".to_string())];
        let raw = GgufBuilder::new()
            .kv_str("general.architecture", "glm4")
            .kv_str("general.name", "mini-glm4-v0221-utf8")
            .kv_u32("glm4.embedding_length", embd as u32)
            .kv_u32("glm4.block_count", 2)
            .kv_u32("glm4.attention.head_count", n_heads as u32)
            .kv_u32("glm4.attention.head_count_kv", n_kv as u32)
            .kv_u32("glm4.attention.key_length", hd as u32)
            .kv_u32("glm4.feed_forward_length", ff as u32)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", toks)
            .kv_arr("tokenizer.ggml.merges", merges)
            .kv_arr("tokenizer.ggml.token_type", tok_types.into_iter().map(GgufValue::U32).collect())
            .kv_u32("tokenizer.ggml.eos_token_id", 0)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
            .tensor_f32("output_norm.weight", vec![embd], &ones)
            .tensor_f32("output.weight", vec![embd, vocab], &w_out)
            .tensor_f32("blk.0.attn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.0.attn_q.weight", vec![embd, q_d], &zeros)
            .tensor_f32("blk.0.attn_k.weight", vec![embd, kv_d], &z_kv)
            .tensor_f32("blk.0.attn_v.weight", vec![embd, kv_d], &z_kv)
            .tensor_f32("blk.0.attn_output.weight", vec![q_d, embd], &zeros)
            .tensor_f32("blk.0.ffn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.0.ffn_gate.weight", vec![embd, ff], &z_ff)
            .tensor_f32("blk.0.ffn_up.weight", vec![embd, ff], &z_ff)
            .tensor_f32("blk.0.ffn_down.weight", vec![ff, embd], &z_fd)
            .tensor_f32("blk.1.attn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.1.attn_q.weight", vec![embd, q_d], &zeros)
            .tensor_f32("blk.1.attn_k.weight", vec![embd, kv_d], &z_kv)
            .tensor_f32("blk.1.attn_v.weight", vec![embd, kv_d], &z_kv)
            .tensor_f32("blk.1.attn_output.weight", vec![q_d, embd], &zeros)
            .tensor_f32("blk.1.ffn_norm.weight", vec![embd], &ones)
            .tensor_f32("blk.1.ffn_gate.weight", vec![embd, ff], &z_ff)
            .tensor_f32("blk.1.ffn_up.weight", vec![embd, ff], &z_ff)
            .tensor_f32("blk.1.ffn_down.weight", vec![ff, embd], &z_fd)
            .build();
        let model_p = dir.join("mini_utf8.gguf");
        std::fs::write(&model_p, raw).unwrap();

        let res = std::panic::catch_unwind(|| {
            // 1. Verify decoder helper drops valid truncated prefix but keeps invalid bytes as U+FFFD.
            let mut d_trunc = crate::tokenizer::Utf8StreamDecoder::default();
            assert_eq!(d_trunc.push_bytes(&[0xED, 0x82]), "");
            d_trunc.drop_incomplete_trailing_prefix();
            assert_eq!(d_trunc.flush(), "");
            let mut d_bad = crate::tokenizer::Utf8StreamDecoder::default();
            let _ = d_bad.push_bytes(&[0xFF]);
            d_bad.drop_incomplete_trailing_prefix();
            // push_bytes already turned lone 0xFF into U+FFFD (pending empty)
            assert_eq!(d_bad.pending_bytes().len(), 0);

            // 2. Verify CPU token decoding + trailing UTF-8 flags + mid-UTF8 masking for both 킴 and ❌.
            let m_cpu = Model::load(&model_p, HybridEngine::init(BackendChoice::Cpu, None, 1, None), LoadOptions::default(), None).unwrap();
            assert_eq!(m_cpu.tok.decode_token_bytes(5), vec![0xED, 0x82]);
            assert_eq!(m_cpu.tok.decode_token_bytes(6), vec![0xB4]);
            assert_eq!(m_cpu.tok.decode_token_bytes(7), vec![0xE2, 0x9D]);
            assert_eq!(m_cpu.tok.decode_token_bytes(8), vec![0x8C]);
            assert!(m_cpu.vocab_lang.has_trailing_utf8(5));
            assert!(m_cpu.vocab_lang.has_trailing_utf8(7));
            assert!(!m_cpu.vocab_lang.has_trailing_utf8(4));
            let pol = crate::lang_guard::OutputLangPolicy::parse("ko", true).unwrap();
            let c = pol.resolve_for_request("안녕", "", "안녕").unwrap();
            let mask = m_cpu.vocab_lang.build_mask(c.allowed_scripts, &c.exempt_chars);
            assert!(crate::lang_guard::VocabLangTable::is_token_allowed(&mask, 5));
            assert!(!crate::lang_guard::VocabLangTable::is_token_allowed(&mask, 6));
            assert!(crate::lang_guard::VocabLangTable::is_token_allowed(&mask, 7));
            assert!(!crate::lang_guard::VocabLangTable::is_token_allowed(&mask, 8));

            let mut lg_x = vec![0.0f32; vocab];
            lg_x[8] = 6.0;
            lg_x[5] = 10.0;
            m_cpu.vocab_lang.apply_mid_utf8_cpu_mask(&m_cpu.tok, &[0xE2, 0x9D], c.allowed_scripts, &c.exempt_chars, &mut lg_x);
            let best_x = lg_x.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
            assert_eq!(best_x, 8);
            let mut dec_x = crate::tokenizer::Utf8StreamDecoder::default();
            let sx = format!("{}{}", dec_x.push_token(&m_cpu.tok, 7), dec_x.push_token(&m_cpu.tok, best_x));
            assert_eq!(sx, "❌");

            // 3. Verify GPU N-gram speculative boundary stops cleanly with keep_b == out_toks.len().
            let eng_gpu = HybridEngine::init(BackendChoice::Auto, None, 1, None);
            if eng_gpu.gpu.is_none() {
                return;
            }
            let mut opts = LoadOptions::default();
            opts.n_slots = 1;
            opts.n_ctx = 64;
            opts.unified_kv = true;
            let m_gpu = Model::load(&model_p, eng_gpu, opts, None).unwrap();
            let mut pg = m_gpu.new_kv_pool();
            let (sg, r0, _) = pg.acquire_slot(&[1]).unwrap();
            m_gpu.notify_slot_acquired(sg, r0);
            m_gpu.set_slot_vocab_mask(sg, Some(&mask));
            m_gpu.set_slot_vocab_mask_active(sg, true);
            // Seed history so N-gram proposes [5, 6] after cur_tok = 1.
            pg.slots[sg].tokens = vec![10, 1, 5, 6, 11, 10];
            pg.slots[sg].n_past = 6;
            let mut sp = crate::sampler::SamplingParams::default();
            sp.temperature = 0.0;
            sp.stop_spec_on_partial_utf8 = true;
            let mut smp = crate::sampler::Sampler::new(1);
            let (_, _, out_toks) = m_gpu.gpu_ngram_step_with_sampler(&mut pg.slots[sg], 1, 2, &mut smp, &[], &sp).unwrap();
            assert_eq!(out_toks, vec![5], "must accept split-UTF8 prefix 5 and stop before cont 6");
            assert_eq!(pg.slots[sg].n_past, 7, "keep_b must equal out_toks.len() (1)");
            let mut dec_k = crate::tokenizer::Utf8StreamDecoder::default();
            assert_eq!(dec_k.push_token(&m_gpu.tok, 5), "");
            assert_eq!(dec_k.pending_bytes(), &[0xED, 0x82]);
            let mut lg_k = m_gpu.forward_single_unmasked_with_spec_refresh(&mut pg.slots[sg], 5, false, false, true);
            assert_eq!(pg.slots[sg].n_past, 8);
            m_gpu.vocab_lang.apply_mid_utf8_cpu_mask(&m_gpu.tok, dec_k.pending_bytes(), c.allowed_scripts, &c.exempt_chars, &mut lg_k);
            let next_k = smp.sample(&mut lg_k, &[], &sp);
            assert_eq!(next_k, 6, "mid-UTF8 CPU mask must pick Hangul cont <0xB4> (6)");
            assert_eq!(dec_k.push_token(&m_gpu.tok, next_k), "킴");
            assert_eq!(dec_k.flush(), "");

            // Also test </think> boundary stop keeps keep_b == out_toks.len().
            m_gpu.set_slot_vocab_mask_active(sg, false);
            pg.slots[sg].tokens.extend_from_slice(&[12, 9, 2, 3, 13, 12]);
            pg.slots[sg].n_past = pg.slots[sg].tokens.len();
            let pos_before = pg.slots[sg].n_past;
            sp.stop_spec_on_partial_utf8 = false;
            sp.stop_spec_after_tok = Some(2);
            let (_, _, out_th) = m_gpu.gpu_ngram_step_with_sampler(&mut pg.slots[sg], 9, 2, &mut smp, &[], &sp).unwrap();
            assert_eq!(out_th, vec![2], "must stop immediately after </think> (2) before Hanzi (3)");
            assert_eq!(pg.slots[sg].n_past, pos_before + 1, "keep_b must equal out_toks.len() on think_end stop");
            m_gpu.set_slot_vocab_mask_active(sg, false);
        });
        let _ = std::fs::remove_dir_all(&dir);
        res.unwrap();
    }

    fn v030_build_dense_gguf(arch: &str, seed: u32, with_ko_vocab: bool) -> (Vec<u8>, usize) {
        let (vocab, embd, ff, n_heads, n_kv, hd, n_layers) = (32usize, 64usize, 128usize, 4usize, 2usize, 16usize, 4usize);
        let q_d = n_heads * hd;
        let kv_d = n_kv * hd;
        let mut rng = seed;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.08
        };
        let rvec = |n: usize, rf: &mut dyn FnMut() -> f32| -> Vec<f32> { (0..n).map(|_| rf()).collect() };
        let ones = |n: usize| vec![1.0f32; n];
        let toks: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                if with_ko_vocab {
                    match i {
                        0 => GgufValue::Str("<bos>".into()),
                        1 => GgufValue::Str("</s>".into()),
                        2 => GgufValue::Str("hello".into()),
                        3 => GgufValue::Str("안녕".into()),
                        4 => GgufValue::Str("추론".into()),
                        5 => GgufValue::Str("세계".into()),
                        6 => GgufValue::Str("테스트".into()),
                        _ => GgufValue::Str(format!("t{i}")),
                    }
                } else {
                    GgufValue::Str(format!("w{i}"))
                }
            })
            .collect();
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", arch)
            .kv_str("general.name", &format!("mini-{arch}-v030"))
            .kv_u32(&format!("{arch}.embedding_length"), embd as u32)
            .kv_u32(&format!("{arch}.block_count"), n_layers as u32)
            .kv_u32(&format!("{arch}.attention.head_count"), n_heads as u32)
            .kv_u32(&format!("{arch}.attention.head_count_kv"), n_kv as u32)
            .kv_u32(&format!("{arch}.attention.key_length"), hd as u32)
            .kv_u32(&format!("{arch}.feed_forward_length"), ff as u32)
            .kv_f32(&format!("{arch}.rope.freq_base"), 10000.0)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", toks)
            .kv_u32("tokenizer.ggml.eos_token_id", 1)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &rvec(vocab * embd, &mut rf))
            .tensor_f32("output_norm.weight", vec![embd], &ones(embd));
        if arch == "muse-glimmer" {
            b = b
                .kv_u32("muse-glimmer.attention.sliding_window", 64)
                .kv_u32("muse-glimmer.full_attention_interval", 4);
        }
        for l in 0..n_layers {
            let p = format!("blk.{l}");
            b = b
                .tensor_f32(&format!("{p}.attn_norm.weight"), vec![embd], &ones(embd))
                .tensor_f32(&format!("{p}.attn_q.weight"), vec![embd, q_d], &rvec(embd * q_d, &mut rf))
                .tensor_f32(&format!("{p}.attn_k.weight"), vec![embd, kv_d], &rvec(embd * kv_d, &mut rf))
                .tensor_f32(&format!("{p}.attn_v.weight"), vec![embd, kv_d], &rvec(embd * kv_d, &mut rf))
                .tensor_f32(&format!("{p}.attn_output.weight"), vec![q_d, embd], &rvec(q_d * embd, &mut rf))
                .tensor_f32(&format!("{p}.ffn_norm.weight"), vec![embd], &ones(embd))
                .tensor_f32(&format!("{p}.ffn_gate.weight"), vec![embd, ff], &rvec(embd * ff, &mut rf))
                .tensor_f32(&format!("{p}.ffn_up.weight"), vec![embd, ff], &rvec(embd * ff, &mut rf))
                .tensor_f32(&format!("{p}.ffn_down.weight"), vec![ff, embd], &rvec(ff * embd, &mut rf));
            if arch == "muse-glimmer" {
                b = b.tensor_f32(&format!("{p}.attn_gate.weight"), vec![embd, q_d], &rvec(embd * q_d, &mut rf));
            }
            if arch == "gemma4" {
                b = b
                    .tensor_f32(&format!("{p}.attn_q_norm.weight"), vec![hd], &ones(hd))
                    .tensor_f32(&format!("{p}.attn_k_norm.weight"), vec![hd], &ones(hd))
                    .tensor_f32(&format!("{p}.post_attention_norm.weight"), vec![embd], &ones(embd))
                    .tensor_f32(&format!("{p}.post_ffw_norm.weight"), vec![embd], &ones(embd));
            }
        }
        (b.build(), vocab)
    }

    #[test]
    fn v030_auto_mtp_scaffold_and_arch_generalization_greedy_parity() {
        let dir = std::env::temp_dir().join(format!("ferrum_v030_arch_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let res = std::panic::catch_unwind(|| {
            for (idx, arch) in ["muse-glimmer", "gemma4", "glm4"].iter().enumerate() {
                let (bytes, _) = v030_build_dense_gguf(arch, 0x3030_0001 + idx as u32 * 997, true);
                let base_p = dir.join(format!("{arch}_base.gguf"));
                let side_p = dir.join(format!("{arch}_auto_mtp.gguf"));
                std::fs::write(&base_p, &bytes).unwrap();
                let sum = crate::auto_mtp::scaffold_sidecar(&base_p, &side_p, 0.5).unwrap();
                assert!(crate::auto_mtp::is_auto_mtp_v1_gguf(&side_p));
                assert_eq!(std::fs::read(&base_p).unwrap(), bytes, "base GGUF must remain 100% unmodified");
                assert!(sum.slim_ffn_dim <= sum.base_ffn_dim && sum.slim_ffn_dim > 0);

                // CPU reference check
                let m_cpu = Model::load(&base_p, HybridEngine::init(BackendChoice::Cpu, None, 1, None), LoadOptions::default(), None).unwrap();
                m_cpu.hot_swap_dense_auto_mtp(&side_p).unwrap();
                assert!(m_cpu.has_dense_auto_mtp());
                let d = m_cpu.cfg.n_embd;
                let t = vec![0.1f32; d];
                let h = m_cpu.auto_mtp_cpu_forward_step(0, 0, [&t, &t, &t], &t).unwrap();
                assert_eq!(h.len(), d);
                assert!(h.iter().all(|v| v.is_finite()));

                // Single-GPU parity + Y-Tree cooperative Branch-B + ko UTF-8 check
                let eng = HybridEngine::init(BackendChoice::Auto, None, 1, None);
                if eng.gpu.is_none() {
                    continue;
                }
                let mut opts = LoadOptions::default();
                opts.n_ctx = 128;
                opts.n_slots = 1;
                opts.output_lang = "ko".into();
                let m_gpu = Model::load(&base_p, eng, opts, None).unwrap();
                assert!(m_gpu.has_gpu_stream());
                let prompt = vec![0u32, 3, 4, 5, 6];
                let mut pool = m_gpu.new_kv_pool();
                let mut greedy = crate::sampler::SamplingParams::default();
                greedy.temperature = 0.0;
                greedy.stop_spec_on_partial_utf8 = true;

                // Raw baseline
                let (s0, _, _) = pool.acquire_slot(&[]).unwrap();
                pool.slots[s0].reset();
                m_gpu.sync_gpu_slot_after_acquire(&pool.slots[s0], 0);
                let (f_raw, _) = m_gpu.eval_tokens_prefill(&mut pool.slots[s0], &prompt, false, false);
                let mut raw_ids = vec![f_raw.unwrap_or(0)];
                let mut cur = raw_ids[0];
                for _ in 1..16 {
                    let (nx, _) = m_gpu.eval_single_argmax(&mut pool.slots[s0], cur);
                    cur = nx.unwrap_or(0);
                    raw_ids.push(cur);
                }
                pool.release_slot(s0);

                // Sidecar + SuffixCoopDrafter Y-Tree
                m_gpu.hot_swap_dense_auto_mtp(&side_p).unwrap();
                let (s1, _, _) = pool.acquire_slot(&[]).unwrap();
                pool.slots[s1].reset();
                m_gpu.sync_gpu_slot_after_acquire(&pool.slots[s1], 0);
                // Seed SuffixCoopDrafter with repeated pattern to exercise Branch-B
                let mut seed_hist = prompt.clone();
                seed_hist.extend_from_slice(&raw_ids[..raw_ids.len().min(6)]);
                m_gpu.suffix_drafter.ingest_sync(s1, &seed_hist);
                let (f_mtp, _) = m_gpu.eval_tokens_prefill(&mut pool.slots[s1], &prompt, false, false);
                let mut mtp_ids = vec![f_mtp.unwrap_or(0)];
                cur = mtp_ids[0];
                let mut smp = crate::sampler::Sampler::new(7);
                while mtp_ids.len() < 16 {
                    let (_, _, toks) = m_gpu.gpu_auto_mtp_step_with_sampler(&mut pool.slots[s1], cur, 2, &mut smp, &prompt, &greedy).unwrap();
                    assert!(!toks.is_empty());
                    for &tk in &toks {
                        if mtp_ids.len() >= 16 {
                            break;
                        }
                        mtp_ids.push(tk);
                        cur = tk;
                    }
                }
                assert_eq!(mtp_ids, raw_ids, "Single-GPU greedy parity failed for {arch}");
                assert!(!m_gpu.tok.decode(&mtp_ids).contains('\u{FFFD}'), "UTF-8 replacement char found for {arch}");
                pool.release_slot(s1);

                // Simulated TP=2 check for muse-glimmer
                if *arch == "muse-glimmer" {
                    let eng_tp = HybridEngine::init(BackendChoice::Auto, None, 1, None);
                    let dev0 = eng_tp.gpu.as_ref().unwrap().as_stream_device().unwrap();
                    let dev1 = eng_tp.gpu_peer.as_ref().unwrap_or(eng_tp.gpu.as_ref().unwrap()).as_stream_device().unwrap();
                    let mut dual = DualStreamPlan::try_build_with_split(
                        dev0, dev1, &m_cpu.gguf, &m_cpu.cfg,
                        1, 128, 128, true, KvQuant::F16, KvQuant::F16, 64, 0, MultiGpuMode::Tp, None,
                    ).unwrap();
                    let g_side = GgufModelFile::open(&side_p).unwrap();
                    let acfg = crate::auto_mtp::AutoMtpConfig::from_base_and_sidecar(&m_cpu.cfg, &g_side).unwrap();
                    let mut amtp_tp = crate::gpu_stream::DenseAutoMtpGpu::try_build(
                        &g_side, &acfg, 1, None, Some((&dual, dev0, dev1)),
                    ).unwrap();
                    dual.on_slot_acquired(0, 0);
                    let mut emb_p = vec![0.0f32; prompt.len() * d];
                    for (i, &tk) in prompt.iter().enumerate() {
                        m_cpu.embed_row(tk, &mut emb_p[i * d..(i + 1) * d]);
                    }
                    let out0 = dual.forward_trunk_batch(dev0, dev1, 0, 0, prompt.len(), &emb_p, &[], -1, -1, false, LogitMode::Argmax, true, false, true).unwrap();
                    let mut e_inj = vec![0.0f32; d];
                    m_cpu.embed_row(out0.argmax_ids[0], &mut e_inj);
                    let (ds, _, _) = amtp_tp.inject_and_draft(
                        None, Some((&dual, dev0, dev1)), 0, 0, &e_inj, 2, |id, out| m_cpu.embed_row(id, out),
                    ).unwrap();
                    assert!(!ds.is_empty(), "TP=2 DenseAutoMtpGpu must emit at least 1 draft");
                    amtp_tp.free_all(None, Some((&dual, dev0, dev1)));
                    dual.free_all(dev0, dev1);
                }
            }
        });
        let _ = std::fs::remove_dir_all(&dir);
        res.unwrap();
    }

    #[test]
    fn v030_hybrid_cpu_gpu_trainer_2step_rollout_and_live_hotswap() {
        let dir = std::env::temp_dir().join(format!("ferrum_v030_train_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let res = std::panic::catch_unwind(|| {
            let (bytes, _) = v030_build_dense_gguf("muse-glimmer", 0x3030_7777, false);
            let base_p = dir.join("base.gguf");
            let init_p = dir.join("gen_000_init.gguf");
            let gen1_p = dir.join("gen_001.gguf");
            let ring_p = dir.join("replay.frmt");
            std::fs::write(&base_p, &bytes).unwrap();
            crate::auto_mtp::scaffold_sidecar(&base_p, &init_p, 0.5).unwrap();

            let eng = HybridEngine::init(BackendChoice::Auto, None, 1, None);
            let has_gpu = eng.gpu.is_some();
            let mut opts = LoadOptions::default();
            opts.n_ctx = 128;
            opts.n_slots = 1;
            let model = Model::load(&base_p, eng, opts, None).unwrap();

            let mut ring = crate::tiered_store::FrmtMmapRing::open_or_create(
                Some(&ring_p),
                model.cfg.n_embd,
                0,
                4 * 1024 * 1024,
                8 * 1024 * 1024,
            ).unwrap();
            let prompts = vec![
                "w2 w3 w4 w5".to_string(),
                "w6 w7 w8 w9".to_string(),
                "w10 w11 w12 w13".to_string(),
            ];
            let extracted = crate::auto_mtp_train::extract_to_ring(&model, &mut ring, &prompts, 8, 64).unwrap();
            assert!(extracted >= 8, "expected >=8 extracted FRMT samples, got {extracted}");
            let samples = ring.load_all(64);
            assert!(samples.len() >= 8);

            if has_gpu {
                let rel = crate::auto_mtp_train::check_gpu_vs_cpu_grad_parity(&model, &init_p, &samples[0]).unwrap();
                assert!(rel < 2e-2, "GPU FP16 vs CPU FP32 grad parity rel_err={rel} >= 2e-2");
                let rel_s = crate::auto_mtp_train::check_gpu_streaming_grad_parity(&model, &init_p, &samples[0]).unwrap();
                assert!(rel_s < 2e-2, "GPU streaming multi-chunk vs CPU grad parity rel_err={rel_s} >= 2e-2");
                let rel_a = crate::auto_mtp_train::check_gpu_adamw_parity(&model).unwrap();
                assert!(rel_a < 1e-5, "GPU-resident AdamW vs CPU parity rel_err={rel_a} >= 1e-5");
                let rel_q8 = crate::auto_mtp_train::check_gpu_q8_lora_parity(&model, &init_p, &samples).unwrap();
                assert!(rel_q8 < 2e-2, "Phase-2 Frozen-Q8_0 + Diag+LoRA GPU vs CPU parity rel_err={rel_q8} >= 2e-2");
            }

            let mut trainer = crate::auto_mtp_train::HybridCpuGpuTrainer::from_model(&model, &init_p, false, 2).unwrap();
            let dev = if trainer.use_gpu { model.engine.gpu.as_ref().and_then(|g| g.as_stream_device()) } else { None };
            let tr_len = samples.len().saturating_sub((samples.len() / 5).max(1).min(64)).max(1);
            let (init_kl_tr, _) = trainer.eval_samples(dev, &samples[..tr_len]);
            let m = trainer.train_loop(dev, &samples, 30, 6, 8e-4, 6, &|| false);
            let (after_kl_tr, after_tau_tr) = trainer.eval_samples(dev, &samples[..tr_len]);
            if has_gpu && trainer.use_gpu {
                trainer.release_gpu(dev);
                assert!(!trainer.use_gpu);
                trainer.reacquire_gpu(model.engine.gpu.as_ref().and_then(|g| g.as_stream_device()));
                assert!(trainer.use_gpu, "reacquire_gpu must restore GPU trainer");
                let (reacq_kl_tr, _) = trainer.eval_samples(dev, &samples[..tr_len]);
                assert!((reacq_kl_tr - after_kl_tr).abs() < 1e-4, "release/reacquire drift: {after_kl_tr} vs {reacq_kl_tr}");
            }
            eprintln!(
                "v030_train_diag: n_samples={} init_kl_tr={:.6} after_kl_tr={:.6} tau_tr={:.4} init_kl_val={:.6} final_kl={:.6} val_kl={:.6} tau_val={:.4} used_gpu={}",
                samples.len(), init_kl_tr, after_kl_tr, after_tau_tr, m.initial_kl, m.final_kl, m.val_kl, m.tau_sim, m.used_gpu
            );
            trainer.release_gpu(dev);
            assert!(trainer.params_all_finite(None));
            assert!(m.steps_done == 30);
            assert!(after_kl_tr < init_kl_tr, "expected train KL drop: init_tr={init_kl_tr} after_tr={after_kl_tr}");
            assert!(m.val_kl < 0.05 && m.tau_sim >= 0.8, "val regression: val_kl={} tau_sim={}", m.val_kl, m.tau_sim);
            trainer.save_sidecar(None, &gen1_p, &[("ferrum.auto_mtp.val_kl", m.val_kl)]).unwrap();

            // Live hot-swap gen_001.gguf and confirm 100% greedy parity
            if model.has_gpu_stream() {
                let mut pool = model.new_kv_pool();
                let mut greedy = crate::sampler::SamplingParams::default();
                greedy.temperature = 0.0;
                let prompt = vec![0u32, 2, 3, 4];

                let (s0, _, _) = pool.acquire_slot(&[]).unwrap();
                pool.slots[s0].reset();
                model.sync_gpu_slot_after_acquire(&pool.slots[s0], 0);
                let (f0, _) = model.eval_tokens_prefill(&mut pool.slots[s0], &prompt, false, false);
                let mut raw = vec![f0.unwrap_or(0)];
                let mut cur = raw[0];
                for _ in 1..12 {
                    let (nx, _) = model.eval_single_argmax(&mut pool.slots[s0], cur);
                    cur = nx.unwrap_or(0);
                    raw.push(cur);
                }
                pool.release_slot(s0);

                model.hot_swap_dense_auto_mtp(&gen1_p).unwrap();
                let (s1, _, _) = pool.acquire_slot(&[]).unwrap();
                pool.slots[s1].reset();
                model.sync_gpu_slot_after_acquire(&pool.slots[s1], 0);
                let (f1, _) = model.eval_tokens_prefill(&mut pool.slots[s1], &prompt, false, false);
                let mut mtp = vec![f1.unwrap_or(0)];
                cur = mtp[0];
                let mut smp = crate::sampler::Sampler::new(1);
                while mtp.len() < 12 {
                    let (_, _, toks) = model.gpu_auto_mtp_step_with_sampler(&mut pool.slots[s1], cur, 2, &mut smp, &prompt, &greedy).unwrap();
                    for &tk in &toks {
                        if mtp.len() >= 12 { break; }
                        mtp.push(tk);
                        cur = tk;
                    }
                }
                assert_eq!(mtp, raw, "live hot-swap gen_001 greedy parity mismatch");
            }
        });
        let _ = std::fs::remove_dir_all(&dir);
        res.unwrap();
    }

    #[test]
    fn phase4_cold_start_margin_gate_and_capture_reset_regression() {
        let dir = std::env::temp_dir().join(format!("ferrum_p4_cold_gate_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let res = std::panic::catch_unwind(|| {
            let (bytes, _) = v030_build_dense_gguf("muse-glimmer", 0x4040_1234, false);
            let base_p = dir.join("base.gguf");
            let init_p = dir.join("gen_000_untrained.gguf");
            std::fs::write(&base_p, &bytes).unwrap();
            crate::auto_mtp::scaffold_sidecar(&base_p, &init_p, 0.5).unwrap();

            let eng = HybridEngine::init(BackendChoice::Auto, None, 1, None);
            let mut opts = LoadOptions::default();
            opts.n_ctx = 128;
            opts.n_slots = 1;
            let model = Model::load(&base_p, eng, opts, None).unwrap();

            let mut pool = model.new_kv_pool();
            assert!(
                (pool.slots[0].mtp_accept_ema - 0.20).abs() < 1e-6,
                "cold slot mtp_accept_ema must start conservative at 0.20, got {}",
                pool.slots[0].mtp_accept_ema
            );
            pool.slots[0].mtp_accept_ema = 0.85;
            pool.slots[0].reset();
            assert!(
                (pool.slots[0].mtp_accept_ema - 0.20).abs() < 1e-6,
                "slot.reset() must restore conservative mtp_accept_ema = 0.20"
            );

            if model.has_gpu_stream() {
                let (tx, _rx) = std::sync::mpsc::sync_channel(64);
                let _ = model.install_auto_mtp_capture(tx);
                let pat_a: Vec<bool> = (0..24).map(|_| model.auto_mtp_capture_decide(0)).collect();
                model.reset_auto_mtp_capture_state();
                let pat_b: Vec<bool> = (0..24).map(|_| model.auto_mtp_capture_decide(0)).collect();
                assert_eq!(
                    pat_a, pat_b,
                    "reset_auto_mtp_capture_state must produce identical TopK(32)/Argmax burst schedule across promotion gate arms"
                );

                let mut greedy = crate::sampler::SamplingParams::default();
                greedy.temperature = 0.0;
                let prompt = vec![0u32, 2, 3, 4, 5];

                model.reset_auto_mtp_capture_state();
                let (s0, _, _) = pool.acquire_slot(&[]).unwrap();
                pool.slots[s0].reset();
                model.sync_gpu_slot_after_acquire(&pool.slots[s0], 0);
                let (f0, _) = model.eval_tokens_prefill(&mut pool.slots[s0], &prompt, false, false);
                let mut raw = vec![f0.unwrap_or(0)];
                let mut cur = raw[0];
                let mut smp0 = crate::sampler::Sampler::new(1);
                while raw.len() < 24 {
                    let (_, _, toks) = model
                        .gpu_auto_mtp_step_with_sampler(&mut pool.slots[s0], cur, 2, &mut smp0, &prompt, &greedy)
                        .unwrap();
                    for &tk in &toks {
                        if raw.len() >= 24 {
                            break;
                        }
                        raw.push(tk);
                        cur = tk;
                    }
                }
                pool.release_slot(s0);

                // Mount completely untrained sidecar and run with live capture interleaving TopK(32) & Argmax!
                model.hot_swap_dense_auto_mtp(&init_p).unwrap();
                model.reset_auto_mtp_capture_state();
                let (s1, _, _) = pool.acquire_slot(&[]).unwrap();
                pool.slots[s1].reset();
                model.sync_gpu_slot_after_acquire(&pool.slots[s1], 0);
                let (f1, _) = model.eval_tokens_prefill(&mut pool.slots[s1], &prompt, false, false);
                let mut cand = vec![f1.unwrap_or(0)];
                cur = cand[0];
                let mut smp1 = crate::sampler::Sampler::new(1);
                let mut total_prop = 0usize;
                while cand.len() < 24 {
                    let (prop, _acc, toks) = model
                        .gpu_auto_mtp_step_with_sampler(&mut pool.slots[s1], cur, 2, &mut smp1, &prompt, &greedy)
                        .unwrap();
                    assert!(
                        prop <= 1,
                        "cold untrained sidecar must not flood depth-2 or width-2 runner-up drafts (got prop={prop})"
                    );
                    total_prop += prop;
                    for &tk in &toks {
                        if cand.len() >= 24 {
                            break;
                        }
                        cand.push(tk);
                        cur = tk;
                    }
                }
                assert_eq!(cand, raw, "cold sidecar with live TopK(32)/Argmax capture must preserve 100% greedy parity");
                assert!(
                    total_prop < 23,
                    "cold untrained sidecar must throttle low-confidence/duty-cycled proposals (total_prop={total_prop} across 23 decode tokens)"
                );
            }
        });
        let _ = std::fs::remove_dir_all(&dir);
        res.unwrap();
    }

    #[test]
    fn phase10_graft_ngram_evicts_interior_unprotected_leaves_when_tail_is_protected() {
        // 7-node full B8 tree (`cap = 7`) where the last node (id=7) IS on the matched N-gram
        // prefix (`10 -> 20` at id=2 -> id=7), while earlier sibling leaves (id=3, id=5, id=6)
        // are unprotected dead branches. Previously `graft_ngram_into_tree` checked only `last_idx`
        // and hit `break` (`grafted == 0`). Now it evicts interior unprotected leaves and remaps
        // parent indices cleanly.
        let mk = |tok: u32, parent: usize, depth: usize| crate::gpu_stream::DraftTreeNode {
            tok,
            parent,
            depth,
            is_primary_sample: false,
            q_dist: Vec::new(),
        };
        let mut tree = vec![
            mk(99, 0, 1), // id 1 -> has child id 4
            mk(10, 0, 1), // id 2 (N-gram prefix tok 0) -> has child id 7
            mk(88, 0, 1), // id 3 (unprotected leaf)
            mk(98, 1, 2), // id 4 -> has child id 5
            mk(97, 4, 3), // id 5 (unprotected leaf)
            mk(87, 0, 1), // id 6 (unprotected leaf)
            mk(20, 2, 2), // id 7 (N-gram prefix tok 1 — TAIL IS PROTECTED!)
        ];
        let grafted = super::graft_ngram_into_tree(&mut tree, &[10, 20, 30, 40], 2, 7);
        assert_eq!(grafted, 2, "must evict 2 interior unprotected leaves and graft [30, 40]");
        assert_eq!(tree.len(), 7, "must stay within B8 cap=7");
        for (i, nd) in tree.iter().enumerate() {
            assert!(nd.parent < i + 1, "topological parent invariant violated at idx={i}: parent={}", nd.parent);
            let exp_d = if nd.parent == 0 { 1 } else { tree[nd.parent - 1].depth + 1 };
            assert_eq!(nd.depth, exp_d, "depth invariant violated at idx={i}");
        }
        // Verify full grafted chain `0 -> 10 -> 20 -> 30 -> 40` exists in the 7-node tree:
        let id10 = tree.iter().position(|n| n.parent == 0 && n.tok == 10).unwrap() + 1;
        let id20 = tree.iter().position(|n| n.parent == id10 && n.tok == 20).unwrap() + 1;
        let id30 = tree.iter().position(|n| n.parent == id20 && n.tok == 30).unwrap() + 1;
        let id40 = tree.iter().position(|n| n.parent == id30 && n.tok == 40);
        assert!(id40.is_some(), "full 4-token N-gram continuation must be present");
    }
}
