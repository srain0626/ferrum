//! Hardware-aware auto recommendation / selection (`--auto`).
//!
//! Detects GPUs (backend, arch, VRAM), FP8/INT8 capability and system RAM,
//! then searches model-quant candidates × ctx × slots × KV type × draft
//! under a per-GPU VRAM budget (resident weights + KV + draft + reserve).
//! Quant choice reuses `quant_opt::allocate_mixed_precision` (error =
//! 1/quality, budget = weight budget after reserving minimum KV).
//! Explicit CLI flags always override the auto plan (handled in main).

use std::path::PathBuf;

use crate::hybrid::HybridEngine;
use crate::quant_opt::{allocate_mixed_precision, EncodingCandidate};

#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub name: String,
    pub arch: String,
    pub backend: String,
    pub vram_bytes: u64,
    #[allow(dead_code)]
    pub free_bytes: u64,
}

impl GpuInfo {
    pub fn fp8(&self) -> bool {
        // RDNA4 (gfx120x) WMMA FP8; NVIDIA Ada/Hopper+ (sm_89+) FP8 tensor.
        // Turing (sm_75, RTX 2080 Ti) has no FP8 tensor cores.
        let a = self.arch.to_ascii_lowercase();
        if a.starts_with("gfx12") {
            return true;
        }
        if let Some(sm) = a.strip_prefix("sm_").and_then(|s| s.parse::<u32>().ok()) {
            return sm >= 89;
        }
        false
    }
    pub fn int8(&self) -> bool {
        let a = self.arch.to_ascii_lowercase();
        if a.starts_with("gfx") {
            return true;
        }
        if let Some(sm) = a.strip_prefix("sm_").and_then(|s| s.parse::<u32>().ok()) {
            return sm >= 61; // Pascal dp4a+
        }
        false
    }
}

#[derive(Clone, Debug)]
pub struct HardwareProfile {
    pub gpus: Vec<GpuInfo>,
    pub ram_total_bytes: u64,
    pub ram_avail_bytes: u64,
    pub is_windows: bool,
}

impl HardwareProfile {
    pub fn detect(engine: &HybridEngine) -> Self {
        let mut gpus = Vec::new();
        for g in [&engine.gpu, &engine.gpu_peer].into_iter().flatten() {
            let dn = g.device_name();
            let arch = dn
                .rsplit('(')
                .next()
                .and_then(|s| s.strip_suffix(')'))
                .unwrap_or("")
                .to_string();
            gpus.push(GpuInfo {
                name: dn,
                arch,
                backend: g.kind_name().to_string(),
                vram_bytes: g.total_vram(),
                free_bytes: g.free_vram(),
            });
        }
        let (ram_total_bytes, ram_avail_bytes) = detect_ram();
        Self {
            gpus,
            ram_total_bytes,
            ram_avail_bytes,
            is_windows: cfg!(windows),
        }
    }
    pub fn min_vram(&self) -> u64 {
        self.gpus.iter().map(|g| g.vram_bytes).min().unwrap_or(0)
    }
}

fn detect_ram() -> (u64, u64) {
    // Shared zero-crate detection: /proc/meminfo on unix,
    // GlobalMemoryStatusEx on Windows (previously 0/0 there, which
    // zeroed the RAM-cache recommendation and the dry-run report).
    crate::os::system_ram_bytes()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvChoice {
    F16,
    Q8_0,
    /// 5-bit + Hadamard rotation (quant_opt codec, gpu_stream wired).
    Q5Rot,
    Q4Rot,
}

impl KvChoice {
    pub fn bytes_per_elem(&self) -> f64 {
        match self {
            Self::F16 => 2.0,
            Self::Q8_0 => 1.0625, // 34B / 32 elems
            Self::Q5Rot => 0.6875, // 22B / 32 elems
            Self::Q4Rot => 0.5625, // 18B / 32 elems
        }
    }
    pub fn label(&self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q5Rot => "q5+rot",
            Self::Q4Rot => "q4+rot",
        }
    }
    /// Type actually applied to LoadOptions (gpu_stream attention is
    /// wired for rotated q5/q4; see kv_cache::kv_gpu_mode).
    pub fn applied_label(&self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q5Rot => "q5_rot",
            Self::Q4Rot => "q4_rot",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillPath {
    Fp8Wmma,
    Iu8Wmma,
    Int8W4A8,
    Default,
    /// Explicit dp4a opt-out (`FERRUM_PREFILL_PATH=dp4a|off`).
    Off,
}

impl PrefillPath {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Fp8Wmma => "fp8-wmma",
            Self::Iu8Wmma => "iu8-wmma",
            Self::Int8W4A8 => "int8-w4a8",
            Self::Default => "default",
            Self::Off => "dp4a",
        }
    }
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp8-wmma" | "fp8" => Self::Fp8Wmma,
            "iu8-wmma" | "iu8" => Self::Iu8Wmma,
            "int8-w4a8" | "int8" | "w4a8" => Self::Int8W4A8,
            "dp4a" | "off" | "none" => Self::Off,
            _ => Self::Default,
        }
    }
    /// Path the GEMM dispatch can actually run on this device.
    ///
    /// gfx120x (RDNA4) has both iu8 and FP8 WMMA kernels; iu8 is the
    /// exact-integer path (weights/activations are already signed-byte
    /// q + per-32 scale, so it matches dp4a bit-for-bit up to float
    /// summation order) while FP8 re-quantizes q to e4m3 (~3.7% output
    /// relRMS measured), so the automatic default resolves to iu8 and
    /// FP8 only runs when explicitly requested. Devices without WMMA
    /// (sm_75, gfx11, ...) fall back to the INT8 dp4a W4A8 tiled GEMM.
    pub fn effective(&self, fp8_kernel: bool, iu8_kernel: bool, int8_kernel: bool) -> Self {
        match self {
            Self::Off => Self::Off,
            Self::Fp8Wmma if fp8_kernel => Self::Fp8Wmma,
            Self::Fp8Wmma | Self::Iu8Wmma | Self::Int8W4A8 | Self::Default if iu8_kernel => {
                Self::Iu8Wmma
            }
            Self::Fp8Wmma | Self::Iu8Wmma | Self::Int8W4A8 if int8_kernel => Self::Int8W4A8,
            _ => Self::Default,
        }
    }
    /// Whether the b32 prefill tile is forced on (explicit INT8/FP8/IU8
    /// request) vs. following the FERRUM_PREFILL_B32 opt-out.
    pub fn forces_b32(&self) -> bool {
        !matches!(self, Self::Default | Self::Off)
    }
}

#[derive(Clone, Debug)]
pub struct ModelCandidate {
    pub path: PathBuf,
    pub label: String,
    pub bytes: u64,
    /// Rough quality proxy: effective bits/weight from the quant tag.
    pub quality: f64,
    /// KV elements per token (K+V, all layers); 0 = unknown.
    pub kv_elems_per_token: u64,
    /// MoE: mapped experts are read sparsely; dense mapped weights are
    /// read every token, so the offload penalty differs sharply.
    pub is_moe: bool,
    /// Sliding-window attention: (swa_layers, window); ring cap = 2*window.
    pub swa_layers: u64,
    pub swa_window: u64,
    pub n_layers: u64,
}

pub fn quant_quality(label: &str) -> f64 {
    let u = label.to_ascii_uppercase();
    for (tag, q) in [
        ("Q8_0", 8.5), ("Q6_K", 6.6), ("Q5_K", 5.6), ("Q5_0", 5.5),
        ("UD-IQ4", 4.7), ("IQ4_XS", 4.6), ("Q4_K", 4.6), ("IQ4_NL", 4.4),
        ("Q4_0", 4.3), ("IQ3_M", 3.7), ("IQ3_S", 3.5), ("IQ3_XXS", 3.2),
        ("IQ2", 2.5), ("IQ1", 1.8), ("F16", 16.0), ("BF16", 16.0),
    ] {
        if u.contains(tag) {
            return q;
        }
    }
    4.5
}

pub fn candidate_from_path(path: PathBuf) -> Option<ModelCandidate> {
    let mut bytes = std::fs::metadata(&path).ok()?.len();
    let label = path.file_name()?.to_string_lossy().to_string();
    let mut kv_elems = 0u64;
    let mut is_moe = false;
    let (mut swa_layers, mut swa_window, mut n_layers) = (0u64, 0u64, 0u64);
    if let Ok(f) = crate::gguf::GgufModelFile::open(&path) {
        bytes = f.total_bytes; // multi-shard aware
        let arch = f.arch();
        let get = |k: &str| f.get_u32(&format!("{arch}.{k}")).map(|v| v as u64);
        if let (Some(layers), Some(kv_heads)) = (get("block_count"), get("attention.head_count_kv")) {
            let head_dim = get("attention.key_length")
                .or_else(|| match (get("embedding_length"), get("attention.head_count")) {
                    (Some(e), Some(h)) if h > 0 => Some(e / h),
                    _ => None,
                })
                .unwrap_or(128);
            kv_elems = layers * kv_heads * head_dim * 2; // K + V
        }
        is_moe = get("expert_count").map_or(false, |n| n > 1);
        n_layers = get("block_count").unwrap_or(0);
        swa_window = get("attention.sliding_window")
            .or_else(|| get("sliding_window"))
            .or_else(|| get("attention.sliding_window_size"))
            .unwrap_or(0);
        if swa_window > 0 {
            if let Some(pat) = f.metadata.get(&format!("{arch}.attention.sliding_window_pattern")) {
                if let Some(arr) = pat.as_bool_array() {
                    swa_layers = arr.iter().filter(|&&b| b).count() as u64;
                }
            }
        }
    }
    Some(ModelCandidate {
        quality: quant_quality(&label),
        path,
        label,
        bytes,
        kv_elems_per_token: kv_elems,
        is_moe,
        swa_layers,
        swa_window,
        n_layers,
    })
}

impl ModelCandidate {
    /// KV bytes for a unified pool of `ctx` tokens, sharded over `ngpu`.
    pub fn kv_bytes(&self, ctx: usize, kv: KvChoice, ngpu: u64) -> u64 {
        if self.n_layers == 0 || self.swa_layers == 0 {
            return (self.kv_elems_per_token as f64 * kv.bytes_per_elem()
                * ctx as f64 / ngpu as f64) as u64;
        }
        let per_layer = self.kv_elems_per_token as f64 / self.n_layers as f64;
        let global = (self.n_layers - self.swa_layers) as f64 * ctx as f64;
        let ring = (ctx as u64).min(self.swa_window * 2) as f64;
        let swa = self.swa_layers as f64 * ring;
        (per_layer * (global + swa) * kv.bytes_per_elem() / ngpu as f64) as u64
    }
}

#[derive(Clone, Debug)]
pub struct AutoPlan {
    pub candidate: usize,
    pub ctx: usize,
    pub slots: usize,
    pub kv: KvChoice,
    pub use_draft: bool,
    pub spec_n_max: usize,
    pub vram_reserve_mb: u64,
    pub prefill: PrefillPath,
    pub kv_ram_cache_mb: usize,
    /// Per-GPU resident bytes estimate (weights resident + KV + draft + reserve).
    pub est_per_gpu_bytes: u64,
    pub mapped_bytes: u64,
    pub reasons: Vec<String>,
}

const GIB: u64 = 1024 * 1024 * 1024;

pub fn recommend(
    hw: &HardwareProfile,
    cands: &[ModelCandidate],
    draft_bytes: u64,
) -> Option<AutoPlan> {
    if cands.is_empty() || hw.gpus.is_empty() {
        return None;
    }
    let ngpu = hw.gpus.len() as u64;
    let vram = hw.min_vram();
    // WDDM needs display headroom; Linux headless can run tighter.
    let reserve_mb: u64 = if hw.is_windows && vram >= 12 * GIB {
        1024
    } else if vram >= 8 * GIB {
        512
    } else {
        384
    };
    let reserve = reserve_mb * 1024 * 1024;
    let budget = vram.saturating_sub(reserve); // per GPU

    // Quant ladder via quant_opt allocator: one "tensor", candidates sorted
    // by bytes, error = 1/quality, budget reserves min KV (32k q8) + draft.
    let mut order: Vec<usize> = (0..cands.len()).collect();
    order.sort_by_key(|&i| cands[i].bytes);
    let min_kv = cands[order[0]].kv_bytes(32768, KvChoice::Q8_0, ngpu) as f64;
    let weight_budget = (budget as f64 - min_kv - draft_bytes as f64 / ngpu as f64).max(0.0) as usize;
    let ladder: Vec<Vec<EncodingCandidate>> = vec![order
        .iter()
        .map(|&i| EncodingCandidate {
            bytes: (cands[i].bytes / ngpu) as usize,
            error: 1.0 / cands[i].quality.max(0.1),
        })
        .collect()];
    let alloc_pick = order[allocate_mixed_precision(&ladder, weight_budget)[0]];

    // Combo search. Score: quant quality dominates, then ctx, slots, draft;
    // PCIe-mapped (non-resident) weight bytes are penalized (MoE offload).
    let mut best: Option<(f64, AutoPlan)> = None;
    for (ci, c) in cands.iter().enumerate() {
        for &ctx in &[262144usize, 131072, 65536, 32768, 16384, 8192] {
            for &slots in &[2usize, 1] {
                for &kv in &[KvChoice::Q8_0, KvChoice::F16, KvChoice::Q5Rot, KvChoice::Q4Rot] {
                    for use_draft in [true, false] {
                        if use_draft && draft_bytes == 0 {
                            continue;
                        }
                        // Unified KV pool: ctx is the shared pool size.
                        let kv_bytes = c.kv_bytes(ctx, kv, ngpu);
                        let draft_pg = if use_draft { draft_bytes / ngpu } else { 0 };
                        let room = budget.saturating_sub(kv_bytes + draft_pg);
                        if room < GIB {
                            continue; // KV+draft alone bust the budget
                        }
                        let weights_pg = c.bytes / ngpu;
                        let resident = weights_pg.min(room);
                        let mapped = weights_pg - resident;
                        if mapped > weights_pg / 2 {
                            continue; // mostly offloaded: not a sane auto pick
                        }
                        let mapped_frac = mapped as f64 / weights_pg.max(1) as f64;
                        let mut score = 14.0 * (1.0 + c.quality).ln()
                            + (ctx as f64).log2() * 1.5
                            + slots as f64 * 2.0
                            + if use_draft { 4.0 } else { 0.0 }
                            - mapped_frac * if c.is_moe { 14.0 } else { 25.0 }
                            - match kv {
                                KvChoice::F16 => 0.0,
                                KvChoice::Q8_0 => 0.5,
                                KvChoice::Q5Rot => 1.5,
                                KvChoice::Q4Rot => 2.5,
                            };
                        if ci == alloc_pick {
                            score += 0.25; // allocator tie-break
                        }
                        if ctx < 32768 {
                            score -= 6.0; // agent workloads need context
                        }
                        let plan = AutoPlan {
                            candidate: ci,
                            ctx,
                            slots,
                            kv,
                            use_draft,
                            spec_n_max: if use_draft {
                                if c.is_moe { 7 } else { 15 }
                            } else {
                                0
                            },
                            vram_reserve_mb: reserve_mb,
                            prefill: PrefillPath::Default,
                            kv_ram_cache_mb: 0,
                            est_per_gpu_bytes: resident + kv_bytes + draft_pg + reserve,
                            mapped_bytes: mapped * ngpu,
                            reasons: Vec::new(),
                        };
                        if best.as_ref().map_or(true, |(s, _)| score > *s) {
                            best = Some((score, plan));
                        }
                    }
                }
            }
        }
    }
    let (_, mut plan) = best?;
    let c = &cands[plan.candidate];
    let g0 = &hw.gpus[0];
    plan.prefill = if g0.arch.to_ascii_lowercase().starts_with("gfx120") {
        // RDNA4 WMMA: iu8 is exact-integer and same throughput as FP8.
        PrefillPath::Iu8Wmma
    } else if g0.fp8() {
        PrefillPath::Fp8Wmma
    } else if g0.int8() {
        PrefillPath::Int8W4A8
    } else {
        PrefillPath::Default
    };
    // RAM KV cache: hard cap 16 GiB, keep 12 GiB MemAvailable watermark
    // (ram_cache::effective_cap_bytes enforces the same at insert time).
    plan.kv_ram_cache_mb = if hw.ram_avail_bytes > 12 * GIB {
        ((hw.ram_avail_bytes - 12 * GIB) / (1024 * 1024)).min(16384) as usize
    } else {
        0
    };
    plan.reasons = vec![
        format!(
            "{}x {} ({}, {:.1} GiB VRAM/GPU), RAM {:.0}/{:.0} GiB avail/total",
            hw.gpus.len(), g0.name, g0.backend,
            vram as f64 / GIB as f64,
            hw.ram_avail_bytes as f64 / GIB as f64,
            hw.ram_total_bytes as f64 / GIB as f64
        ),
        format!(
            "quant {} ({:.1} GiB, quality~{:.1}bpw) via allocator+combo search; mapped {:.1} GiB",
            c.label, c.bytes as f64 / GIB as f64, c.quality,
            plan.mapped_bytes as f64 / GIB as f64
        ),
        format!(
            "ctx {} slots {} kv {} (applied {}), draft {} n-max {}",
            plan.ctx, plan.slots, plan.kv.label(), plan.kv.applied_label(),
            if plan.use_draft { "on" } else { "off" }, plan.spec_n_max
        ),
        format!(
            "reserve {} MiB, prefill {} (fp8={} int8={}), RAM cache {} MiB, est {:.1}/{:.1} GiB per GPU",
            plan.vram_reserve_mb, plan.prefill.label(), g0.fp8(), g0.int8(),
            plan.kv_ram_cache_mb,
            plan.est_per_gpu_bytes as f64 / GIB as f64, vram as f64 / GIB as f64
        ),
    ];
    Some(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(label: &str, gib: f64, kv_elems: u64) -> ModelCandidate {
        ModelCandidate {
            path: PathBuf::from(label),
            label: label.to_string(),
            bytes: (gib * GIB as f64) as u64,
            quality: quant_quality(label),
            kv_elems_per_token: kv_elems,
            is_moe: label.contains("qwen4"),
            swa_layers: 0,
            swa_window: 0,
            n_layers: 0,
        }
    }

    #[test]
    fn pc_9070xt_profile() {
        let hw = HardwareProfile {
            gpus: vec![GpuInfo {
                name: "Radeon RX 9070 XT (gfx1201)".into(),
                arch: "gfx1201".into(),
                backend: "rocm".into(),
                vram_bytes: 16 * GIB,
                free_bytes: 15 * GIB,
            }],
            ram_total_bytes: 32 * GIB,
            ram_avail_bytes: 2 * GIB, // PC RAM nearly full in practice
            is_windows: true,
        };
        // Qwen4-35B-A3B ladder; KV elems ~41 layers*2 heads*128*2.
        let cands = vec![
            cand("qwen4-IQ3_S.gguf", 13.2, 20992),
            cand("qwen4-UD-IQ4_XS.gguf", 18.5, 20992),
            cand("qwen4-Q6_K.gguf", 27.0, 20992),
        ];
        let p = recommend(&hw, &cands, 220 * 1024 * 1024).unwrap();
        assert!(p.est_per_gpu_bytes <= 16 * GIB, "over budget: {}", p.est_per_gpu_bytes);
        assert_eq!(p.prefill, PrefillPath::Iu8Wmma);
        assert_eq!(p.kv_ram_cache_mb, 0, "no RAM headroom on PC");
        assert!(p.ctx >= 32768);
        assert_eq!(p.vram_reserve_mb, 1024);
        // Q6_K is mostly mapped on 16 GiB; must not be picked.
        assert_ne!(cands[p.candidate].label, "qwen4-Q6_K.gguf");
    }

    #[test]
    fn lab_dual_2080ti_profile() {
        let g = |n: &str| GpuInfo {
            name: n.into(),
            arch: "sm_75".into(),
            backend: "cuda".into(),
            vram_bytes: 11 * GIB,
            free_bytes: 10 * GIB,
        };
        let hw = HardwareProfile {
            gpus: vec![g("RTX 2080 Ti (sm_75)"), g("RTX 2080 Ti (sm_75)")],
            ram_total_bytes: 45 * GIB,
            ram_avail_bytes: 38 * GIB,
            is_windows: false,
        };
        // Glimmer 30B ladder; KV elems 52*2*128*2.
        let cands = vec![
            cand("glimmer-IQ3_S.gguf", 13.4, 26624),
            cand("glimmer-Q4_K.gguf", 15.7, 26624),
            cand("glimmer-Q8_0.gguf", 29.6, 26624),
        ];
        let p = recommend(&hw, &cands, 1900 * 1024 * 1024).unwrap();
        assert!(p.est_per_gpu_bytes <= 11 * GIB, "over budget: {}", p.est_per_gpu_bytes);
        assert_eq!(p.prefill, PrefillPath::Int8W4A8, "2080 Ti: no FP8, use INT8");
        assert_eq!(p.kv_ram_cache_mb, 16384, "lab RAM headroom -> 16 GiB cap");
        assert!(p.use_draft, "draft fits across TP2");
        assert_eq!(p.spec_n_max, 15);
        assert_ne!(cands[p.candidate].label, "glimmer-Q8_0.gguf");
    }

    #[test]
    fn small_vram_8gb_profile() {
        let hw = HardwareProfile {
            gpus: vec![GpuInfo {
                name: "RTX 4060 (sm_89)".into(),
                arch: "sm_89".into(),
                backend: "cuda".into(),
                vram_bytes: 8 * GIB,
                free_bytes: 7 * GIB,
            }],
            ram_total_bytes: 16 * GIB,
            ram_avail_bytes: 8 * GIB,
            is_windows: false,
        };
        let cands = vec![
            cand("model-IQ3_S.gguf", 5.0, 16384),
            cand("model-Q4_K.gguf", 6.5, 16384),
            cand("model-Q8_0.gguf", 12.0, 16384),
        ];
        let p = recommend(&hw, &cands, 0).unwrap();
        assert!(p.est_per_gpu_bytes <= 8 * GIB);
        assert!(!p.use_draft);
        assert_eq!(p.prefill, PrefillPath::Fp8Wmma, "Ada has FP8");
        assert_eq!(p.kv_ram_cache_mb, 0);
        assert_ne!(cands[p.candidate].label, "model-Q8_0.gguf");
    }

    #[test]
    fn detect_ram_reports_host_ram() {
        let (tot, avail) = detect_ram();
        assert!(tot > 0, "--auto RAM total must be detected (was 0/0 on Windows)");
        assert!(avail <= tot, "avail {avail} > total {tot}");
    }

    #[test]
    fn kv_choice_applied_labels_are_real() {
        assert_eq!(KvChoice::Q5Rot.applied_label(), "q5_rot");
        assert_eq!(KvChoice::Q4Rot.applied_label(), "q4_rot");
        assert_eq!(KvChoice::Q8_0.applied_label(), "q8_0");
        assert!((KvChoice::Q5Rot.bytes_per_elem() - 22.0 / 32.0).abs() < 1e-9);
        assert!((KvChoice::Q4Rot.bytes_per_elem() - 18.0 / 32.0).abs() < 1e-9);
    }

    #[test]
    fn prefill_path_selection() {
        assert_eq!(PrefillPath::parse("fp8-wmma"), PrefillPath::Fp8Wmma);
        assert_eq!(PrefillPath::parse("iu8-wmma"), PrefillPath::Iu8Wmma);
        assert_eq!(PrefillPath::parse("int8-w4a8"), PrefillPath::Int8W4A8);
        assert_eq!(PrefillPath::parse("dp4a"), PrefillPath::Off);
        assert_eq!(PrefillPath::parse(""), PrefillPath::Default);
        assert_eq!(PrefillPath::parse("bogus"), PrefillPath::Default);
        // gfx120x: both WMMA kernels exist; default auto-selects exact iu8,
        // FP8 only when explicitly requested.
        assert_eq!(PrefillPath::Fp8Wmma.effective(true, true, true), PrefillPath::Fp8Wmma);
        assert_eq!(PrefillPath::Iu8Wmma.effective(true, true, true), PrefillPath::Iu8Wmma);
        assert_eq!(PrefillPath::Default.effective(true, true, true), PrefillPath::Iu8Wmma);
        assert_eq!(PrefillPath::Int8W4A8.effective(true, true, true), PrefillPath::Iu8Wmma);
        // No WMMA kernel (sm_75/gfx11): FP8/IU8 requests fall back to INT8
        // dp4a W4A8; the default stays the plain dp4a dispatch.
        assert_eq!(PrefillPath::Fp8Wmma.effective(false, false, true), PrefillPath::Int8W4A8);
        assert_eq!(PrefillPath::Iu8Wmma.effective(false, false, true), PrefillPath::Int8W4A8);
        assert_eq!(PrefillPath::Fp8Wmma.effective(false, false, false), PrefillPath::Default);
        assert_eq!(PrefillPath::Int8W4A8.effective(false, false, true), PrefillPath::Int8W4A8);
        assert_eq!(PrefillPath::Default.effective(false, false, true), PrefillPath::Default);
        // Explicit dp4a opt-out wins everywhere.
        assert_eq!(PrefillPath::Off.effective(true, true, true), PrefillPath::Off);
        assert!(PrefillPath::Int8W4A8.forces_b32());
        assert!(!PrefillPath::Default.forces_b32());
        assert!(!PrefillPath::Off.forces_b32());
    }
}
