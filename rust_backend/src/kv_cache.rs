//! Multi-slot (`-np N`) & unified (`-kvu`) KV cache with quantized `f16`/`q8_0`/`f32`
//! storage (`-ctk`/`-ctv`), recurrent state slots (Gated DeltaNet, conv1d, PLE history,
//! QSA pooled keys), and LCP prefix-similarity slot reuse.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use crate::quant::{f16_to_f32, f32_to_f16};
use crate::quant_opt::{kv_rot_decode, kv_rot_encode, rot_block_bytes};

/// Explicit multi-slot scheduling role affinity.
/// `Main` anchors cold trajectories on `slot 0`; `Aux` isolates critic, probe,
/// subagent, and compaction requests onto secondary slots (`1..N`) whenever available.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotRole {
    Auto,
    Main,
    Aux,
}

impl SlotRole {
    pub fn parse(s: Option<&str>) -> Self {
        match s.unwrap_or("").trim().to_ascii_lowercase().as_str() {
            "main" | "primary" => Self::Main,
            "aux" | "critic" | "subagent" | "probe" | "compact" => Self::Aux,
            _ => Self::Auto,
        }
    }
}

/// Lock-free per-slot telemetry snapshot read by `GET /slots` while generation holds the `Slot`.
#[derive(Default)]
pub struct SlotLive {
    pub busy: AtomicBool,
    pub draining: AtomicBool,
    pub id_task: AtomicU64,
    pub n_ctx: AtomicU64,
    pub n_prompt_tokens: AtomicU64,
    pub n_prompt_tokens_cache: AtomicU64,
    pub n_prompt_tokens_processed: AtomicU64,
    pub n_past: AtomicU64,
    pub n_decoded: AtomicU64,
    pub n_remain: AtomicU64,
    pub pp_tps_bits: AtomicU64,
    pub tg_tps_bits: AtomicU64,
    pub prompt_ms_bits: AtomicU64,
    pub eval_ms_bits: AtomicU64,
    pub draft_accepted: AtomicU64,
    pub draft_proposed: AtomicU64,
}

impl SlotLive {
    pub fn new(n_ctx: usize) -> Self {
        let s = Self::default();
        s.n_ctx.store(n_ctx as u64, Ordering::Relaxed);
        s
    }

    #[inline]
    pub fn set_f64(slot: &AtomicU64, val: f64) {
        let clean = if val.is_finite() { val } else { 0.0 };
        slot.store(clean.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn get_f64(slot: &AtomicU64) -> f64 {
        let v = f64::from_bits(slot.load(Ordering::Relaxed));
        if v.is_finite() { v } else { 0.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum KvQuant {
    F32 = 0,
    F16 = 1,
    Q8_0 = 2,
    /// 5-bit symmetric group-32 + Hadamard rotation (quant_opt codec).
    Q5Rot = 3,
    /// 4-bit symmetric group-32 + Hadamard rotation (quant_opt codec).
    Q4Rot = 4,
}

impl KvQuant {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" => Self::F32,
            "q8_0" | "q8" => Self::Q8_0,
            "q5_rot" | "q5+rot" | "q5rot" | "q5" => Self::Q5Rot,
            "q4_rot" | "q4+rot" | "q4rot" | "q4" => Self::Q4Rot,
            _ => Self::F16,
        }
    }
    pub fn label(&self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q5Rot => "q5_rot",
            Self::Q4Rot => "q4_rot",
        }
    }
    /// Bits for the rotated codec; 0 for non-rotated types.
    pub fn rot_bits(&self) -> u32 {
        match self {
            Self::Q5Rot => 5,
            Self::Q4Rot => 4,
            _ => 0,
        }
    }
}

/// GPU KV storage mode shared by K and V pools (gpu_stream kernels):
/// 0 = f16, 1 = q8_0, 2 = q5+rot, 3 = q4+rot. Mixed ctk/ctv
/// pairs and head dims the codec cannot tile fall back to f16, matching
/// the previous q8_0-only behavior. Rotated modes need a power-of-two
/// head dim (Hadamard) that is a multiple of the 32-wide quant group.
pub fn kv_gpu_mode(ctk: KvQuant, ctv: KvQuant, head_dim: usize) -> i32 {
    if ctk != ctv || head_dim < 32 || head_dim % 32 != 0 || head_dim > 256 {
        return 0;
    }
    match ctk {
        KvQuant::Q8_0 => 1,
        KvQuant::Q5Rot if head_dim.is_power_of_two() => 2,
        KvQuant::Q4Rot if head_dim.is_power_of_two() => 3,
        _ => 0,
    }
}

/// Bytes per token row (all KV heads) for a GPU KV mode. Rotated blocks
/// are f16 scale + packed codes per 32 elems: q5 = 22 B, q4 = 18 B.
pub fn kv_row_bytes(mode: i32, n_kv_heads: usize, head_dim: usize) -> usize {
    let blocks = n_kv_heads * (head_dim / 32);
    match mode {
        1 => blocks * 34,
        2 => blocks * 22,
        3 => blocks * 18,
        _ => n_kv_heads * head_dim * 2,
    }
}

pub enum KvVec {
    F32(Vec<f32>),
    F16(Vec<u16>),
    Q8 { scales: Vec<f32>, qs: Vec<i8>, stride: usize },
    /// Hadamard-rotated q5/q4 (quant_opt codec), encoded per `chunk`
    /// elements (power of two, multiple of 32); row padded to chunk.
    Rot { data: Vec<u8>, bits: u32, stride: usize, chunk: usize, row_bytes: usize },
}

fn rot_chunk(stride: usize) -> usize {
    for c in [256usize, 128, 64] {
        if stride % c == 0 {
            return c;
        }
    }
    32
}

impl KvVec {
    pub fn new(kind: KvQuant, max_pos: usize, stride: usize) -> Self {
        match kind {
            KvQuant::F32 => Self::F32(vec![0.0; max_pos * stride]),
            KvQuant::F16 => Self::F16(vec![0; max_pos * stride]),
            KvQuant::Q8_0 => {
                let nb = (stride + 31) / 32;
                Self::Q8 {
                    scales: vec![0.0; max_pos * nb],
                    qs: vec![0; max_pos * nb * 32],
                    stride,
                }
            }
            KvQuant::Q5Rot | KvQuant::Q4Rot => {
                let bits = kind.rot_bits();
                let chunk = rot_chunk(stride);
                let padded = stride.div_ceil(chunk) * chunk;
                let row_bytes = padded / 32 * rot_block_bytes(bits);
                Self::Rot { data: vec![0; max_pos * row_bytes], bits, stride, chunk, row_bytes }
            }
        }
    }

    pub fn write(&mut self, pos: usize, src: &[f32]) {
        let stride = src.len();
        if stride == 0 {
            return;
        }
        match self {
            Self::F32(v) => {
                if (pos + 1) * stride <= v.len() {
                    v[pos * stride..(pos + 1) * stride].copy_from_slice(src);
                }
            }
            Self::F16(v) => {
                if (pos + 1) * stride <= v.len() {
                    let dst = &mut v[pos * stride..(pos + 1) * stride];
                    for (o, &x) in dst.iter_mut().zip(src.iter()) {
                        *o = f32_to_f16(x);
                    }
                }
            }
            Self::Q8 { scales, qs, stride: st } => {
                if *st == 0 {
                    return;
                }
                let nb = (*st + 31) / 32;
                let sb = pos * nb;
                let qb = pos * nb * 32;
                if sb + nb > scales.len() || qb + nb * 32 > qs.len() {
                    return;
                }
                for bi in 0..nb {
                    let s0 = bi * 32;
                    let s1 = (s0 + 32).min(stride);
                    let mut amax = 0.0f32;
                    for &x in &src[s0..s1] {
                        amax = amax.max(x.abs());
                    }
                    let d = amax / 127.0;
                    let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
                    scales[sb + bi] = d;
                    for j in 0..(s1 - s0) {
                        qs[qb + bi * 32 + j] = (src[s0 + j] * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
            Self::Rot { data, bits, stride: st, chunk, row_bytes } => {
                if *st == 0 || (pos + 1) * *row_bytes > data.len() {
                    return;
                }
                let (bits, chunk, row_bytes, st) = (*bits, *chunk, *row_bytes, *st);
                let mut buf = vec![0.0f32; chunk];
                let chunk_bytes = chunk / 32 * rot_block_bytes(bits);
                for (ci, coff) in (0..st).step_by(chunk).enumerate() {
                    buf.fill(0.0);
                    let n = chunk.min(st - coff).min(stride.saturating_sub(coff));
                    if n > 0 {
                        buf[..n].copy_from_slice(&src[coff..coff + n]);
                    }
                    let dst = &mut data[pos * row_bytes + ci * chunk_bytes..pos * row_bytes + (ci + 1) * chunk_bytes];
                    kv_rot_encode(&buf, bits, dst);
                }
            }
        }
    }

    /// Copy one physical position row from another slot's cache (cross-slot prefix fork,
    /// CPU-owned KV path). Both caches must share quant kind and row stride.
    pub fn copy_pos_from(&mut self, dst_pos: usize, src: &KvVec, src_pos: usize, stride: usize) {
        if stride == 0 {
            return;
        }
        match (self, src) {
            (Self::F32(d), Self::F32(sv)) => {
                let (ds, ss) = (dst_pos * stride, src_pos * stride);
                if ds + stride <= d.len() && ss + stride <= sv.len() {
                    d[ds..ds + stride].copy_from_slice(&sv[ss..ss + stride]);
                }
            }
            (Self::F16(d), Self::F16(sv)) => {
                let (ds, ss) = (dst_pos * stride, src_pos * stride);
                if ds + stride <= d.len() && ss + stride <= sv.len() {
                    d[ds..ds + stride].copy_from_slice(&sv[ss..ss + stride]);
                }
            }
            (
                Self::Q8 { scales: dsc, qs: dqs, stride: dst_st },
                Self::Q8 { scales: ssc, qs: sqs, stride: src_st },
            ) => {
                if *dst_st != *src_st || *dst_st == 0 {
                    return;
                }
                let nb = (*dst_st + 31) / 32;
                let (ds, ss) = (dst_pos * nb, src_pos * nb);
                let (dq, sq) = (dst_pos * nb * 32, src_pos * nb * 32);
                if ds + nb <= dsc.len() && ss + nb <= ssc.len() && dq + nb * 32 <= dqs.len() && sq + nb * 32 <= sqs.len() {
                    dsc[ds..ds + nb].copy_from_slice(&ssc[ss..ss + nb]);
                    dqs[dq..dq + nb * 32].copy_from_slice(&sqs[sq..sq + nb * 32]);
                }
            }
            (
                Self::Rot { data: d, bits: db, row_bytes: drb, .. },
                Self::Rot { data: s, bits: sb, row_bytes: srb, .. },
            ) => {
                if db != sb || drb != srb || *drb == 0 {
                    return;
                }
                let rb = *drb;
                let (ds, ss) = (dst_pos * rb, src_pos * rb);
                if ds + rb <= d.len() && ss + rb <= s.len() {
                    d[ds..ds + rb].copy_from_slice(&s[ss..ss + rb]);
                }
            }
            _ => {}
        }
    }

    #[inline]
    pub fn read_head_into(&self, pos: usize, stride: usize, off: usize, out: &mut [f32]) {
        let len = out.len();
        if stride == 0 || len == 0 {
            out.fill(0.0);
            return;
        }
        match self {
            Self::F32(v) => {
                let base = pos * stride + off;
                if base + len <= v.len() {
                    out.copy_from_slice(&v[base..base + len]);
                } else {
                    out.fill(0.0);
                }
            }
            Self::F16(v) => {
                let base = pos * stride + off;
                if base + len <= v.len() {
                    for (o, &h) in out.iter_mut().zip(v[base..base + len].iter()) {
                        *o = f16_to_f32(h);
                    }
                } else {
                    out.fill(0.0);
                }
            }
            Self::Q8 { scales, qs, stride: st } => {
                if *st == 0 {
                    out.fill(0.0);
                    return;
                }
                let nb = (*st + 31) / 32;
                let sb = pos * nb;
                let qb = pos * nb * 32;
                if sb + nb > scales.len() || qb + nb * 32 > qs.len() {
                    out.fill(0.0);
                    return;
                }
                for (i, o) in out.iter_mut().enumerate() {
                    let elem = off + i;
                    let bi = elem / 32;
                    let j = elem % 32;
                    *o = scales[sb + bi] * qs[qb + bi * 32 + j] as f32;
                }
            }
            Self::Rot { data, bits, chunk, row_bytes, .. } => {
                if *row_bytes == 0 || (pos + 1) * *row_bytes > data.len() {
                    out.fill(0.0);
                    return;
                }
                let (bits, chunk, row_bytes) = (*bits, *chunk, *row_bytes);
                let chunk_bytes = chunk / 32 * rot_block_bytes(bits);
                let mut buf = vec![0.0f32; chunk];
                let mut done = 0usize;
                while done < len {
                    let elem = off + done;
                    let ci = elem / chunk;
                    let within = elem % chunk;
                    let src = &data[pos * row_bytes + ci * chunk_bytes..pos * row_bytes + (ci + 1) * chunk_bytes];
                    kv_rot_decode(src, bits, &mut buf);
                    let n = (chunk - within).min(len - done);
                    out[done..done + n].copy_from_slice(&buf[within..within + n]);
                    done += n;
                }
            }
        }
    }
}

pub struct LayerKvCache {
    pub k: KvVec,
    pub v: KvVec,
    pub kv_dim: usize,
    // Sliding-window attention (`0` = global full-context; `>0` = local window `W` stored in a
    // `ring_cap = (2 * W).min(n_ctx)` circular buffer so multi-turn rewinds up to `W` tokens stay intact!).
    pub sliding_window: usize,
    pub ring_cap: usize,
    // Qwen4 Gated DeltaNet recurrent state (None for standard full-attention layers)
    pub ssm_state: Vec<f32>,
    pub conv_state: Vec<f32>,
    // Qwen4 PLE causal dilated conv state
    pub ple_conv_state: Vec<f32>,
    // Qwen4 QSA lightning indexer pooled keys [pool_pos * idx_dim]
    pub idx_k_pool: Vec<f32>,
    pub idx_raw_buf: Vec<f32>,
    pub idx_raw_count: usize,
}

impl LayerKvCache {
    #[inline]
    pub fn phys_pos(&self, pos: usize) -> usize {
        if self.ring_cap > 0 {
            pos % self.ring_cap
        } else {
            pos
        }
    }

    #[inline]
    pub fn write_pos(&mut self, pos: usize, k: &[f32], v: &[f32]) {
        let p = self.phys_pos(pos);
        self.k.write(p, k);
        self.v.write(p, v);
    }

    /// Copy logical positions `[0, reuse)` from a donor slot layer, translating through
    /// each side's SWA ring mapping. No-op when GPU owns KV (`kv_dim == 0`).
    pub fn copy_prefix_from(&mut self, src: &LayerKvCache, reuse: usize) {
        if self.kv_dim == 0 || src.kv_dim != self.kv_dim {
            return;
        }
        for pos in 0..reuse {
            let (dp, sp) = (self.phys_pos(pos), src.phys_pos(pos));
            self.k.copy_pos_from(dp, &src.k, sp, self.kv_dim);
            self.v.copy_pos_from(dp, &src.v, sp, self.kv_dim);
        }
    }

    pub fn clear_recurrent(&mut self) {
        self.ssm_state.fill(0.0);
        self.conv_state.fill(0.0);
        self.ple_conv_state.fill(0.0);
        self.idx_k_pool.clear();
        self.idx_raw_buf.clear();
        self.idx_raw_count = 0;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LayerSpec {
    pub has_kv: bool,
    pub kv_dim: usize,
    pub sliding_window: usize,
    pub ssm_state_len: usize,
    pub conv_state_len: usize,
    pub ple_conv_len: usize,
}

#[derive(Clone)]
pub struct RecurrentLayerSnap {
    pub ssm_state: Vec<f32>,
    pub conv_state: Vec<f32>,
    pub ple_conv_state: Vec<f32>,
}

#[derive(Clone)]
pub struct SlotCheckpoint {
    pub pos: usize,
    pub tokens: Vec<u32>,
    pub ple_token_hist: Vec<u32>,
    pub last_h_nextn: Vec<f32>,
    pub layers: Vec<RecurrentLayerSnap>,
}

pub struct Slot {
    pub id: usize,
    pub busy: bool,
    pub draining: bool,
    pub last_used_seq: u64,
    pub mtp_accept_ema: f32,
    /// Verified auto-MTP sidecar d1 proposals since slot reset. The accept
    /// EMA alone unlocks multi-draft after ~2 lucky accepts (0.20 -> 0.42),
    /// so depth/width/graft gates also require a minimum sample count.
    pub mtp_draft_samples: u32,
    /// Per-depth conditional acceptance tracker for adaptive draft budget.
    pub spec_adapt: crate::spec_adapt::SpecAdapt,
    pub n_ctx: usize,
    pub tokens: Vec<u32>,
    pub n_past: usize,
    pub n_decoded: usize,
    pub id_task: u64,
    pub n_prompt_tokens: usize,
    pub n_prompt_tokens_cache: usize,
    pub has_recurrent: bool,
    pub layers: Vec<LayerKvCache>,
    pub ple_token_hist: Vec<u32>,
    pub last_h_nextn: Vec<f32>,
    pub last_final_x: Vec<f32>,
    pub checkpoints: Vec<SlotCheckpoint>,
    /// First `shared_prefix_tokens` of this slot's paged KV pages are shared
    /// with another slot (cross-slot fork, page-aligned). Rewinding reuse
    /// into the middle of a shared page would let this slot's writes corrupt
    /// the other slot's KV, so own-slot reuse below this boundary is rounded
    /// down to a page boundary.
    pub shared_prefix_tokens: usize,
    /// Prefix token count through which DFlash2's 5-layer GPU ring KV has been
    /// injected (`None` = uninitialized or always fully synchronized with `n_past`).
    /// Clamps `reuse_n` when a `spec_n_max: 0` request with `cache_prompt: true`
    /// skipped DFlash2 KV injection so subsequent speculative requests re-inject cleanly.
    pub dflash_kv_synced_pos: Option<usize>,
    pub pending_mtp_refresh: Vec<(u32, usize, usize)>, // (tok, verify_batch_idx, pos)
    pub live: Option<Arc<SlotLive>>,
}

impl Slot {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: usize,
        n_ctx: usize,
        n_layers: usize,
        kv_dim: usize,
        ctk: KvQuant,
        ctv: KvQuant,
        ssm_state_len: usize,
        conv_state_len: usize,
        ple_conv_len: usize,
        has_recurrent: bool,
    ) -> Self {
        let specs = vec![
            LayerSpec {
                has_kv: true,
                kv_dim: 0,
                sliding_window: 0,
                ssm_state_len,
                conv_state_len,
                ple_conv_len,
            };
            n_layers
        ];
        Self::new_with_specs(id, n_ctx, kv_dim, ctk, ctv, &specs, has_recurrent)
    }

    pub fn new_with_specs(
        id: usize,
        n_ctx: usize,
        kv_dim: usize,
        ctk: KvQuant,
        ctv: KvQuant,
        specs: &[LayerSpec],
        has_recurrent: bool,
    ) -> Self {
        let mut layers = Vec::with_capacity(specs.len());
        for sp in specs {
            let (sw, rcap) = if sp.sliding_window > 0 && sp.sliding_window < n_ctx {
                let cap = sp.sliding_window.saturating_mul(2).min(n_ctx);
                (sp.sliding_window, cap)
            } else {
                (sp.sliding_window, 0)
            };
            let eff_dim = if sp.kv_dim > 0 { sp.kv_dim } else { kv_dim };
            let (l_ctx, l_dim) = if sp.has_kv {
                (if rcap > 0 { rcap } else { n_ctx }, eff_dim)
            } else {
                (0, 0)
            };
            layers.push(LayerKvCache {
                k: KvVec::new(ctk, l_ctx, l_dim),
                v: KvVec::new(ctv, l_ctx, l_dim),
                kv_dim: l_dim,
                sliding_window: sw,
                ring_cap: rcap,
                ssm_state: vec![0.0; sp.ssm_state_len],
                conv_state: vec![0.0; sp.conv_state_len],
                ple_conv_state: vec![0.0; sp.ple_conv_len],
                idx_k_pool: Vec::new(),
                idx_raw_buf: Vec::new(),
                idx_raw_count: 0,
            });
        }
        Self {
            id,
            busy: false,
            draining: false,
            last_used_seq: 0,
            mtp_accept_ema: 0.20,
            mtp_draft_samples: 0,
            spec_adapt: crate::spec_adapt::SpecAdapt::default(),
            n_ctx,
            tokens: Vec::new(),
            n_past: 0,
            n_decoded: 0,
            id_task: 0,
            n_prompt_tokens: 0,
            n_prompt_tokens_cache: 0,
            has_recurrent,
            layers,
            ple_token_hist: Vec::new(),
            last_h_nextn: Vec::new(),
            last_final_x: Vec::new(),
            checkpoints: Vec::new(),
            shared_prefix_tokens: 0,
            dflash_kv_synced_pos: None,
            pending_mtp_refresh: Vec::new(),
            live: None,
        }
    }

    pub fn save_checkpoint(&mut self) {
        if !self.has_recurrent || self.n_past == 0 {
            return;
        }
        let layers = self
            .layers
            .iter()
            .map(|l| RecurrentLayerSnap {
                ssm_state: l.ssm_state.clone(),
                conv_state: l.conv_state.clone(),
                ple_conv_state: l.ple_conv_state.clone(),
            })
            .collect();
        self.save_checkpoint_at(self.n_past, self.last_h_nextn.clone(), layers);
    }

    pub fn save_checkpoint_at(&mut self, pos: usize, last_h_nextn: Vec<f32>, layers: Vec<RecurrentLayerSnap>) {
        if !self.has_recurrent || pos == 0 || pos > self.tokens.len() || pos > self.ple_token_hist.len() {
            return;
        }
        if let Some(pos_idx) = self.checkpoints.iter().position(|c| c.pos == pos) {
            self.checkpoints.remove(pos_idx);
        }
        self.checkpoints.push(SlotCheckpoint {
            pos,
            tokens: self.tokens[..pos].to_vec(),
            ple_token_hist: self.ple_token_hist[..pos].to_vec(),
            last_h_nextn,
            layers,
        });
        // Keep up to 16 stratified checkpoints: always preserve checkpoints[0] (system+tools+task
        // anchor) AND the 4 most recent turn boundaries, evicting whichever interior checkpoint leaves
        // the smallest positional gap (`pos[i+1] - pos[i-1]`) so observation masking mid-trajectory
        // never hits a 10K-token checkpoint desert.
        while self.checkpoints.len() > 16 {
            let len = self.checkpoints.len();
            let tail_protect = 4usize;
            let end_cand = len.saturating_sub(tail_protect).max(2);
            let mut best_rm = 1usize;
            let mut best_span = usize::MAX;
            for i in 1..end_cand {
                let prev_p = self.checkpoints[i - 1].pos;
                let next_p = self.checkpoints[(i + 1).min(len - 1)].pos;
                let span = next_p.saturating_sub(prev_p);
                if span < best_span {
                    best_span = span;
                    best_rm = i;
                }
            }
            self.checkpoints.remove(best_rm);
        }
    }

    pub fn restore_checkpoint(&mut self, idx: usize) {
        let Some(ck) = self.checkpoints.get(idx).cloned() else {
            return;
        };
        let pos = ck.pos;
        self.n_past = pos;
        self.tokens = ck.tokens;
        self.ple_token_hist = ck.ple_token_hist;
        self.last_h_nextn = ck.last_h_nextn;
        self.n_decoded = 0;
        self.pending_mtp_refresh.clear();
        for (l, snap) in self.layers.iter_mut().zip(ck.layers.into_iter()) {
            l.ssm_state = snap.ssm_state;
            l.conv_state = snap.conv_state;
            l.ple_conv_state = snap.ple_conv_state;
        }
        self.checkpoints.retain(|c| c.pos <= pos);
    }

    pub fn checkpoint_positions(&self) -> Vec<usize> {
        let mut pos: Vec<usize> = self.checkpoints.iter().map(|c| c.pos).collect();
        pos.sort_unstable();
        pos
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.n_past = 0;
        self.n_decoded = 0;
        self.id_task = 0;
        self.n_prompt_tokens = 0;
        self.n_prompt_tokens_cache = 0;
        self.mtp_accept_ema = 0.20;
        self.mtp_draft_samples = 0;
        self.dflash_kv_synced_pos = None;
        self.spec_adapt.decay_to_prior();
        self.ple_token_hist.clear();
        self.last_h_nextn.clear();
        self.last_final_x.clear();
        self.checkpoints.clear();
        self.shared_prefix_tokens = 0;
        self.pending_mtp_refresh.clear();
        for l in &mut self.layers {
            l.clear_recurrent();
        }
    }
}

/// Recurrent checkpoint stride during prefill. Gemini v0.12 review: the old
/// 2048-token milestone left divergent prompts with no usable checkpoint
/// between turn boundaries (50% prefix reuse collapsed to the 4 BOS tokens).
/// 512 keeps worst-case re-prefill after divergence under one stride while
/// the 16-entry stratified cap in `save_checkpoint_at` bounds RAM.
pub const CHECKPOINT_STRIDE_TOKENS: usize = 512;

pub fn crosses_checkpoint_stride(prev_pos: usize, next_pos: usize) -> bool {
    prev_pos / CHECKPOINT_STRIDE_TOKENS < next_pos / CHECKPOINT_STRIDE_TOKENS
}

/// FNV-1a hash of the first `n` prompt tokens; sticky-routing affinity key.
#[allow(dead_code)]
pub fn prefix_hash(tokens: &[u32], n: usize) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens.iter().take(n) {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Non-mutating reuse estimate used for sticky routing: best reuse an idle
/// slot (own LCP or cross-slot fork) can offer now vs. the best prefix a
/// busy slot holds. Busy slots are swapped out of the pool during
/// generation; the server leaves a lightweight placeholder carrying the
/// busy slot's tokens + checkpoint positions so this stays accurate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReusePeek {
    pub idle_reuse: usize,
    pub busy_lcp: usize,
    pub busy_slot: Option<usize>,
}

/// How long waiting for a busy high-LCP slot is worth it, in ms. Waiting
/// pays only if the extra reused tokens save more prefill time than the
/// wait; budget half the saved recompute time, capped at 30 s, and require
/// at least one checkpoint stride of gain so trivial overlaps never wait.
pub fn sticky_wait_budget_ms(busy_lcp: usize, idle_reuse: usize, prefill_tok_per_sec: f64) -> u64 {
    let gain = busy_lcp.saturating_sub(idle_reuse);
    if gain < CHECKPOINT_STRIDE_TOKENS || prefill_tok_per_sec <= 0.0 {
        return 0;
    }
    let saved_ms = gain as f64 / prefill_tok_per_sec * 1000.0;
    (saved_ms * 0.5).min(30_000.0) as u64
}

/// Cross-slot prefix fork performed by the most recent `acquire_slot_with_role`:
/// `target` inherited the first `reuse` tokens of KV state from idle `donor`
/// (donor cache left intact). The GPU layer must mirror this by sharing the
/// donor's paged KV pages (refcounted) and copying its SWA ring segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForkInfo {
    pub donor: usize,
    pub target: usize,
    pub reuse: usize,
    /// Donor `n_past` at fork time. The DFlash draft ring segment
    /// `[reuse-W, reuse)` is only still resident in the donor ring when
    /// `donor_n_past - reuse <= ring_cap - W`; past that it was overwritten
    /// by wrap-around and the target ring must be zeroed instead of copied.
    pub donor_n_past: usize,
}

/// GPU paged-KV page size in tokens; fork reuse is page-aligned so a shared
/// page is never written by two slots (no partial-page copy-on-write needed).
pub const FORK_PAGE_TOKENS: usize = 256;
/// Minimum page-aligned prefix worth forking instead of re-prefilling.
pub const FORK_MIN_TOKENS: usize = 512;

#[allow(dead_code)]
pub struct KvPool {
    pub slots: Vec<Slot>,
    pub unified: bool,
    pub total_ctx: usize,
    pub per_slot_n_ctx: usize,
    pub kv_dim: usize,
    pub ctk: KvQuant,
    pub ctv: KvQuant,
    pub layer_specs: Vec<LayerSpec>,
    pub has_recurrent: bool,
    pub target_slots: usize,
    pub clock: u64,
    pub last_fork: Option<ForkInfo>,
}

impl KvPool {
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn new(
        n_slots: usize,
        total_ctx: usize,
        unified: bool,
        n_layers: usize,
        kv_dim: usize,
        ctk: KvQuant,
        ctv: KvQuant,
        ssm_state_len: usize,
        conv_state_len: usize,
        ple_conv_len: usize,
        has_recurrent: bool,
    ) -> Self {
        let specs = vec![
            LayerSpec {
                has_kv: true,
                kv_dim: 0,
                sliding_window: 0,
                ssm_state_len,
                conv_state_len,
                ple_conv_len,
            };
            n_layers
        ];
        Self::new_with_specs(n_slots, total_ctx, unified, kv_dim, ctk, ctv, &specs, has_recurrent)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_specs(
        n_slots: usize,
        total_ctx: usize,
        unified: bool,
        kv_dim: usize,
        ctk: KvQuant,
        ctv: KvQuant,
        specs: &[LayerSpec],
        has_recurrent: bool,
    ) -> Self {
        let ns = n_slots.max(1);
        let slot_ctx = if unified { total_ctx } else { (total_ctx / ns).max(64) };
        let mut slots = Vec::with_capacity(ns);
        for i in 0..ns {
            slots.push(Slot::new_with_specs(i, slot_ctx, kv_dim, ctk, ctv, specs, has_recurrent));
        }
        Self {
            slots,
            unified,
            total_ctx,
            per_slot_n_ctx: slot_ctx,
            kv_dim,
            ctk,
            ctv,
            layer_specs: specs.to_vec(),
            has_recurrent,
            target_slots: ns,
            clock: 0,
            last_fork: None,
        }
    }

    pub fn alloc_extra_slot(&self, id: usize) -> Slot {
        Slot::new_with_specs(
            id,
            self.per_slot_n_ctx,
            self.kv_dim,
            self.ctk,
            self.ctv,
            &self.layer_specs,
            self.has_recurrent,
        )
    }

    pub fn active_slot_count(&self) -> usize {
        self.slots.len()
    }

    pub fn busy_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.busy).count()
    }

    pub fn draining_slot_count(&self) -> usize {
        self.slots.iter().filter(|s| s.draining).count()
    }

    /// Grow the CPU slot pool up to `target`, clearing any stale `draining` flags
    /// on slots `< target`. Returns the new physical slot count.
    pub fn grow_to(&mut self, target: usize) -> usize {
        let target = target.max(1);
        self.target_slots = target;
        for s in &mut self.slots {
            if s.id < target {
                s.draining = false;
                if let Some(ref lv) = s.live {
                    lv.draining.store(false, Ordering::Relaxed);
                }
            }
        }
        while self.slots.len() < target {
            let sid = self.slots.len();
            self.slots.push(self.alloc_extra_slot(sid));
        }
        self.slots.len()
    }

    /// Mark slots `>= target` as `draining` and immediately pop all contiguous idle
    /// tail slots down to `max(target, highest_busy + 1)`. Returns the remaining
    /// physical slot count (`new_phys_len`).
    pub fn begin_shrink_to(&mut self, target: usize) -> usize {
        let target = target.max(1);
        self.target_slots = target;
        for s in &mut self.slots {
            let d = s.id >= target;
            s.draining = d;
            if let Some(ref lv) = s.live {
                lv.draining.store(d, Ordering::Relaxed);
            }
        }
        while self.slots.len() > target {
            if self.slots.last().map(|s| !s.busy).unwrap_or(false) {
                self.slots.pop();
            } else {
                break;
            }
        }
        self.slots.len()
    }

    /// Explicit scheduling affinity for multi-slot pools.
    /// Auxiliary calls (`critic`, `probe`, `subagent`, `compact`) stay on slots `1..N`
    /// whenever `-np >= 2` so `slot 0`'s hot main agent trajectory cache is never disturbed.
    pub fn take_last_fork(&mut self) -> Option<ForkInfo> {
        self.last_fork.take()
    }

    /// Estimate idle vs busy prefix reuse without acquiring (sticky routing).
    pub fn peek_reuse(&self, prompt: &[u32], role: SlotRole) -> ReusePeek {
        let live_slots = self.slots.iter().filter(|s| !s.draining).count();
        let multi = live_slots >= 2;
        let has_idle_aux = multi && self.slots.iter().any(|s| s.id >= 1 && !s.busy && !s.draining);
        let mut peek = ReusePeek::default();
        for s in &self.slots {
            if s.draining {
                continue;
            }
            if role == SlotRole::Aux && has_idle_aux && s.id == 0 && !s.busy {
                continue;
            }
            let max_cmp = s.tokens.len().min(prompt.len());
            let mut lcp = 0usize;
            while lcp < max_cmp && s.tokens[lcp] == prompt[lcp] {
                lcp += 1;
            }
            let mut usable = lcp.min(prompt.len().saturating_sub(1));
            for l in &s.layers {
                if l.ring_cap > 0 && s.n_past > l.ring_cap {
                    let max_rewind = l.ring_cap.saturating_sub(l.sliding_window);
                    if s.n_past.saturating_sub(usable) > max_rewind {
                        usable = 0;
                        break;
                    }
                }
            }
            if s.has_recurrent && usable != s.n_past {
                usable = s
                    .checkpoints
                    .iter()
                    .map(|c| c.pos)
                    .filter(|&pos| pos > 0 && pos <= usable)
                    .max()
                    .unwrap_or(0);
            }
            if s.busy {
                if usable > peek.busy_lcp {
                    peek.busy_lcp = usable;
                    peek.busy_slot = Some(s.id);
                }
            } else {
                // Own-slot reuse, or page-aligned fork donation to a peer.
                let fork_r = usable - usable % FORK_PAGE_TOKENS;
                let cand = if multi && fork_r >= FORK_MIN_TOKENS {
                    usable.max(fork_r)
                } else {
                    usable
                };
                peek.idle_reuse = peek.idle_reuse.max(cand);
            }
        }
        peek
    }

    pub fn acquire_slot(&mut self, prompt: &[u32]) -> Option<(usize, usize, f32)> {
        self.acquire_slot_with_role(prompt, SlotRole::Auto)
    }

    /// Select the best idle slot respecting `SlotRole` affinity and cache-preserving
    /// longest-common-prefix (LCP) similarity.
    /// Returns `(slot_id, reuse_len, lcp_similarity)`.
    pub fn acquire_slot_with_role(&mut self, prompt: &[u32], role: SlotRole) -> Option<(usize, usize, f32)> {
        let live_slots = self.slots.iter().filter(|s| !s.draining).count();
        let multi = live_slots >= 2;
        let has_idle_aux = multi && self.slots.iter().any(|s| s.id >= 1 && !s.busy && !s.draining);
        // (slot_id, effective, sig_effective, slot_n_past, last_used_seq, sim, ckpt_idx)
        let mut best: Option<(usize, usize, usize, usize, u64, f32, Option<usize>)> = None;
        for s in &self.slots {
            if s.busy || s.draining {
                continue;
            }
            if role == SlotRole::Aux && has_idle_aux && s.id == 0 {
                continue;
            }
            let max_cmp = s.tokens.len().min(prompt.len());
            let mut lcp = 0usize;
            while lcp < max_cmp && s.tokens[lcp] == prompt[lcp] {
                lcp += 1;
            }
            // Leave at least 1 token to evaluate so logits are fresh.
            let mut usable_lcp = lcp.min(prompt.len().saturating_sub(1));
            // Guard circular ring-buffer SWA layers: if `s.n_past > ring_cap`, entries older than
            // `s.n_past - ring_cap` were overwritten, so rewinds exceeding `ring_cap - sliding_window`
            // must re-prefill cleanly rather than reading wrapped ring slots.
            for l in &s.layers {
                if l.ring_cap > 0 && s.n_past > l.ring_cap {
                    let max_rewind = l.ring_cap.saturating_sub(l.sliding_window);
                    if s.n_past.saturating_sub(usable_lcp) > max_rewind {
                        usable_lcp = 0;
                        break;
                    }
                }
            }
            // Shared-page guard: never resume mid-page inside a fork-shared
            // prefix; writes from there would corrupt the other slot's page.
            if s.shared_prefix_tokens > 0 && usable_lcp < s.shared_prefix_tokens {
                usable_lcp -= usable_lcp % FORK_PAGE_TOKENS;
            }
            // Recurrent layers (DeltaNet/conv1d/PLE) resume cleanly either at exact n_past
            // OR from a saved prefix checkpoint whose token sequence matches `prompt[..pos]`.
            let (effective, ckpt_idx) = if s.has_recurrent && usable_lcp != s.n_past {
                let mut best_ck: Option<(usize, usize)> = None;
                for (ci, ck) in s.checkpoints.iter().enumerate() {
                    if ck.pos <= usable_lcp
                        && ck.pos > 0
                        && ck.tokens.len() == ck.pos
                        && ck.tokens.as_slice() == &prompt[..ck.pos]
                    {
                        if best_ck.map(|(_, bp)| ck.pos > bp).unwrap_or(true) {
                            best_ck = Some((ci, ck.pos));
                        }
                    }
                }
                match best_ck {
                    Some((ci, pos)) => (pos, Some(ci)),
                    None => (0, None),
                }
            } else {
                (usable_lcp, None)
            };
            // Trivial <32-token BOS/system-tag overlap on a slot already caching >=128 tokens
            // must not trample that hot cache when a smaller/empty idle slot is available!
            let sig_eff = if effective < 32 && s.n_past >= 128 {
                0
            } else {
                effective
            };
            let sim = if prompt.is_empty() {
                0.0
            } else {
                effective as f32 / prompt.len() as f32
            };
            let take = match best {
                None => true,
                Some((_, b_eff, b_sig, b_past, b_seq, _, _)) => {
                    if sig_eff != b_sig {
                        sig_eff > b_sig
                    } else if role == SlotRole::Main && sig_eff == 0 && multi && s.id == 0 {
                        true
                    } else if s.n_past != b_past {
                        // Equal (or zero!) significant prefix reuse: prefer the empty / smallest
                        // slot so `critic_review` / subagents NEVER wipe a 15K-token agent slot!
                        if role == SlotRole::Main && sig_eff == 0 && multi {
                            false
                        } else {
                            s.n_past < b_past
                        }
                    } else if effective != b_eff {
                        effective > b_eff
                    } else {
                        s.last_used_seq < b_seq
                    }
                }
            };
            if take {
                best = Some((s.id, effective, sig_eff, s.n_past, s.last_used_seq, sim, ckpt_idx));
            }
        }
        let (sid, mut reuse, sig_eff, s_past, _, mut sim, mut ckpt_idx) = best?;
        // Cross-slot prefix fork: an idle donor slot may hold a long shared prefix
        // (system+tools) that a different idle target can inherit page-aligned,
        // preserving the donor's longer trajectory instead of truncating it via
        // own-slot reuse. Donor must be idle: a busy slot's CPU `tokens` are
        // swapped out by the server and its tail pages are being written.
        self.last_fork = None;
        if multi {
            // (donor, target, reuse, target_n_past)
            let mut fork: Option<(usize, usize, usize, usize)> = None;
            for d in &self.slots {
                if d.busy || d.draining || d.n_past < FORK_MIN_TOKENS {
                    continue;
                }
                let max_cmp = d.tokens.len().min(prompt.len());
                let mut lcp = 0usize;
                while lcp < max_cmp && d.tokens[lcp] == prompt[lcp] {
                    lcp += 1;
                }
                // Exact continuation of the donor trajectory: own-slot reuse is
                // perfect and truncates nothing, forking would only lose the
                // page-alignment remainder. Fork only on divergence.
                if lcp >= d.n_past {
                    continue;
                }
                let mut r = lcp.min(prompt.len().saturating_sub(1)).min(d.n_past);
                r -= r % FORK_PAGE_TOKENS;
                if r < FORK_MIN_TOKENS {
                    continue;
                }
                // SWA ring segment [r-W, r) must still be resident in the donor ring;
                // positions overwritten by wrap-around cannot be reconstructed from
                // the global paged KV (that needs a checkpoint snapshot, not a fork).
                if d.layers.iter().any(|l| {
                    l.ring_cap > 0
                        && d.n_past - r > l.ring_cap.saturating_sub(l.sliding_window)
                }) {
                    continue;
                }
                // Recurrent state only forks at an exact page-aligned checkpoint.
                if d.has_recurrent
                    && !d.checkpoints.iter().any(|c| {
                        c.pos == r && c.tokens.len() == r && c.tokens.as_slice() == &prompt[..r]
                    })
                {
                    continue;
                }
                for t in &self.slots {
                    if t.busy || t.draining || t.id == d.id {
                        continue;
                    }
                    if role == SlotRole::Aux && has_idle_aux && t.id == 0 {
                        continue;
                    }
                    let take = match fork {
                        None => true,
                        Some((_, _, b_r, b_past)) => {
                            r > b_r || (r == b_r && t.n_past < b_past)
                        }
                    };
                    if take {
                        fork = Some((d.id, t.id, r, t.n_past));
                    }
                }
            }
            // Fork when it beats (or nearly matches, within one page) the best
            // own-slot reuse: equal reuse via fork additionally preserves the donor.
            if let Some((donor_id, target_id, r, _)) = fork.filter(|&(_, _, r, _)| {
                r + FORK_PAGE_TOKENS >= reuse
            }) {
                self.clock = self.clock.wrapping_add(1);
                let now_seq = self.clock;
                let donor_shared = &mut self.slots[donor_id].shared_prefix_tokens;
                *donor_shared = (*donor_shared).max(r);
                let (donor, target) = if donor_id < target_id {
                    let (a, b) = self.slots.split_at_mut(target_id);
                    (&a[donor_id], &mut b[0])
                } else {
                    let (a, b) = self.slots.split_at_mut(donor_id);
                    (&b[0], &mut a[target_id])
                };
                let ckpt = donor
                    .checkpoints
                    .iter()
                    .find(|c| c.pos == r)
                    .cloned();
                target.tokens = donor.tokens[..r].to_vec();
                target.ple_token_hist =
                    donor.ple_token_hist[..r.min(donor.ple_token_hist.len())].to_vec();
                target.checkpoints = donor
                    .checkpoints
                    .iter()
                    .filter(|c| c.pos <= r)
                    .cloned()
                    .collect();
                target.last_h_nextn = if r == donor.n_past {
                    donor.last_h_nextn.clone()
                } else if let Some(ck) = &ckpt {
                    ck.last_h_nextn.clone()
                } else {
                    Vec::new()
                };
                for (tl, dl) in target.layers.iter_mut().zip(donor.layers.iter()) {
                    tl.copy_prefix_from(dl, r);
                    tl.clear_recurrent();
                }
                if donor.has_recurrent {
                    if let Some(ck) = &ckpt {
                        for (tl, snap) in target.layers.iter_mut().zip(ck.layers.iter()) {
                            tl.ssm_state = snap.ssm_state.clone();
                            tl.conv_state = snap.conv_state.clone();
                            tl.ple_conv_state = snap.ple_conv_state.clone();
                        }
                    }
                }
                target.busy = true;
                target.last_used_seq = now_seq;
                target.shared_prefix_tokens = r;
                target.n_past = r;
                target.n_decoded = 0;
                target.pending_mtp_refresh.clear();
                self.last_fork = Some(ForkInfo { donor: donor_id, target: target_id, reuse: r, donor_n_past: donor.n_past });
                let sim = if prompt.is_empty() {
                    0.0
                } else {
                    r as f32 / prompt.len() as f32
                };
                return Some((target_id, r, sim));
            }
        }
        // If we chose a slot where `sig_eff == 0` on a hot slot only because NO smaller slot
        // existed, still keep any valid exact non-recurrent prefix (`reuse`), otherwise reset cleanly.
        let _ = (sig_eff, s_past);
        self.clock = self.clock.wrapping_add(1);
        let now_seq = self.clock;
        let slot = &mut self.slots[sid];
        slot.busy = true;
        slot.last_used_seq = now_seq;
        if slot.has_recurrent && reuse > 0 && ckpt_idx.is_none() && reuse != slot.n_past {
            reuse = 0;
            sim = 0.0;
            ckpt_idx = None;
        }
        if let Some(ci) = ckpt_idx {
            slot.restore_checkpoint(ci);
        } else if reuse == 0 {
            slot.reset();
        } else {
            slot.n_past = reuse;
            slot.tokens.truncate(reuse);
            slot.ple_token_hist.truncate(reuse);
            slot.n_decoded = 0;
            slot.pending_mtp_refresh.clear();
            slot.checkpoints.retain(|c| c.pos <= reuse);
        }
        Some((sid, reuse, sim))
    }

    /// Synchronize an idle slot's retained prefix after the unified GPU paged KV pool
    /// evicts tail pages down to `max_tokens` capacity.
    pub fn apply_token_cap(&mut self, slot_id: usize, max_tokens: usize) {
        let Some(slot) = self.slots.get_mut(slot_id) else {
            return;
        };
        if slot.busy {
            return;
        }
        slot.checkpoints.retain(|c| c.pos <= max_tokens);
        slot.shared_prefix_tokens = slot.shared_prefix_tokens.min(max_tokens);
        if slot.n_past <= max_tokens {
            return;
        }
        if max_tokens == 0 {
            slot.reset();
            return;
        }
        if slot.has_recurrent {
            if let Some((best_ci, _)) = slot
                .checkpoints
                .iter()
                .enumerate()
                .max_by_key(|(_, ck)| ck.pos)
            {
                slot.restore_checkpoint(best_ci);
            } else {
                slot.reset();
            }
        } else {
            slot.n_past = max_tokens;
            slot.tokens.truncate(max_tokens);
            slot.ple_token_hist.truncate(max_tokens);
            slot.n_decoded = 0;
            slot.pending_mtp_refresh.clear();
        }
    }

    #[allow(dead_code)]
    pub fn release_slot(&mut self, slot_id: usize) {
        self.clock = self.clock.wrapping_add(1);
        let now_seq = self.clock;
        if let Some(s) = self.slots.get_mut(slot_id) {
            s.busy = false;
            s.last_used_seq = now_seq;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_stride_and_sticky_budget() {
        assert_eq!(CHECKPOINT_STRIDE_TOKENS, 512);
        assert!(!crosses_checkpoint_stride(0, 256));
        assert!(crosses_checkpoint_stride(256, 512));
        assert!(crosses_checkpoint_stride(511, 512));
        assert!(!crosses_checkpoint_stride(512, 768));
        assert!(crosses_checkpoint_stride(768, 1024));
        // Gain below one stride never waits.
        assert_eq!(sticky_wait_budget_ms(600, 200, 207.0), 0);
        // 3315-token gain at 207 tok/s saves ~16 s; budget half, capped 30 s.
        let b = sticky_wait_budget_ms(3319, 4, 207.0);
        assert!((7_000..=8_100).contains(&b), "budget={b}");
        assert_eq!(sticky_wait_budget_ms(200_000, 0, 207.0), 30_000);
        assert_eq!(prefix_hash(&[1, 2, 3], 2), prefix_hash(&[1, 2, 9], 2));
        assert_ne!(prefix_hash(&[1, 2, 3], 3), prefix_hash(&[1, 2, 9], 3));
    }

    #[test]
    fn peek_reuse_reports_busy_prefix() {
        let mut pool = KvPool::new(2, 8192, true, 1, 16, KvQuant::F16, KvQuant::F16, 0, 0, 0, false);
        pool.slots[0].tokens = (0..4000).collect();
        pool.slots[0].n_past = 4000;
        pool.slots[0].busy = true;
        let mut prompt: Vec<u32> = (0..3319).collect();
        prompt.extend(9000..9700);
        let peek = pool.peek_reuse(&prompt, SlotRole::Auto);
        assert_eq!(peek.busy_lcp, 3319);
        assert_eq!(peek.busy_slot, Some(0));
        assert_eq!(peek.idle_reuse, 0);
        assert!(sticky_wait_budget_ms(peek.busy_lcp, peek.idle_reuse, 207.0) > 0);
    }

    #[test]
    fn unified_token_cap_eviction_and_checkpoint_prune() {
        let mut pool = KvPool::new(2, 1024, true, 1, 16, KvQuant::F16, KvQuant::F16, 4, 4, 4, true);
        let (sid, _, _) = pool.acquire_slot(&[1, 2, 3, 4]).unwrap();
        pool.slots[sid].tokens = (0..600).collect();
        pool.slots[sid].ple_token_hist = (0..600).collect();
        pool.slots[sid].n_past = 256;
        pool.slots[sid].layers[0].ssm_state.fill(2.25);
        pool.slots[sid].save_checkpoint();
        pool.slots[sid].n_past = 600;
        pool.slots[sid].layers[0].ssm_state.fill(7.5);
        pool.slots[sid].save_checkpoint();
        pool.release_slot(sid);

        // Evict tail pages of idle slot 0 down to 512 tokens: 600-pos checkpoint drops,
        // 256-pos checkpoint survives and becomes the exact recurrent state.
        pool.apply_token_cap(sid, 512);
        assert_eq!(pool.slots[sid].n_past, 256);
        assert_eq!(pool.slots[sid].tokens.len(), 256);
        assert_eq!(pool.slots[sid].checkpoints.len(), 1);
        assert_eq!(pool.slots[sid].layers[0].ssm_state[0], 2.25);

        // Evict below remaining checkpoint -> clean reset to 0.
        pool.apply_token_cap(sid, 128);
        assert_eq!(pool.slots[sid].n_past, 0);
        assert!(pool.slots[sid].checkpoints.is_empty());
    }

    #[test]
    fn kv_quant_roundtrip_and_lcp_reuse() {
        let mut kv = KvVec::new(KvQuant::Q8_0, 8, 64);
        let src: Vec<f32> = (0..64).map(|i| (i as f32 * 0.1).sin()).collect();
        kv.write(3, &src);
        let mut dst = vec![0.0f32; 32];
        kv.read_head_into(3, 64, 32, &mut dst);
        let max_err = src[32..].iter().zip(dst.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 0.02, "q8 kv err={}", max_err);

        let mut pool = KvPool::new(2, 512, true, 1, 64, KvQuant::F16, KvQuant::F16, 0, 0, 0, false);
        let (sid, reuse, sim) = pool.acquire_slot(&[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(reuse, 0);
        assert_eq!(sim, 0.0);
        pool.slots[sid].tokens = vec![1, 2, 3, 4, 5];
        pool.slots[sid].n_past = 5;
        pool.release_slot(sid);

        let (sid2, reuse2, sim2) = pool.acquire_slot(&[1, 2, 3, 4, 9]).unwrap();
        assert_eq!(sid2, sid);
        assert_eq!(reuse2, 4);
        assert!((sim2 - 0.8).abs() < 1e-4);
    }

    #[test]
    fn recurrent_checkpoint_prefix_reuse() {
        let mut pool = KvPool::new(1, 128, true, 1, 16, KvQuant::F16, KvQuant::F16, 4, 4, 4, true);
        let (sid, reuse0, _) = pool.acquire_slot(&[10, 20, 30, 40]).unwrap();
        assert_eq!(reuse0, 0);
        // Simulate prefill of [10, 20, 30, 40], saving prompt-end checkpoint with state = 1.5
        pool.slots[sid].tokens = vec![10, 20, 30, 40];
        pool.slots[sid].ple_token_hist = vec![10, 20, 30, 40];
        pool.slots[sid].n_past = 4;
        pool.slots[sid].layers[0].ssm_state.fill(1.5);
        pool.slots[sid].save_checkpoint();
        // Simulate assistant generation diverging later with state = 9.0
        pool.slots[sid].tokens.extend_from_slice(&[50, 60]);
        pool.slots[sid].ple_token_hist.extend_from_slice(&[50, 60]);
        pool.slots[sid].n_past = 6;
        pool.slots[sid].layers[0].ssm_state.fill(9.0);
        pool.release_slot(sid);

        // Next turn keeps prompt [10,20,30,40] but strips `<think>` tokens -> [10,20,30,40,99]
        let (sid2, reuse2, sim2) = pool.acquire_slot(&[10, 20, 30, 40, 99]).unwrap();
        assert_eq!(sid2, sid);
        assert_eq!(reuse2, 4);
        assert!((sim2 - 0.8).abs() < 1e-4);
        assert_eq!(pool.slots[sid2].n_past, 4);
        assert_eq!(pool.slots[sid2].layers[0].ssm_state[0], 1.5);
    }

    #[test]
    fn zero_or_trivial_lcp_preserves_hot_agent_slot_on_multi_slot_pool() {
        let mut pool = KvPool::new(2, 4096, true, 1, 16, KvQuant::F16, KvQuant::F16, 0, 0, 0, false);
        // Slot 0 caches a long 1,000-token agent trajectory starting with BOS/system header [1, 2, 3, 4].
        let mut agent_toks: Vec<u32> = vec![1, 2, 3, 4];
        agent_toks.extend(100..1096);
        let (s0, _, _) = pool.acquire_slot(&agent_toks).unwrap();
        assert_eq!(s0, 0);
        pool.slots[0].tokens = agent_toks.clone();
        pool.slots[0].n_past = agent_toks.len();
        pool.release_slot(0);

        // Critic / subagent request shares only 4 BOS/header tokens [1, 2, 3, 4] then diverges for 200 tokens.
        // It MUST take empty Slot 1 instead of wiping Slot 0's 1,000-token hot cache!
        let mut critic_toks: Vec<u32> = vec![1, 2, 3, 4];
        critic_toks.extend(5000..5200);
        let (sc, rc, _) = pool.acquire_slot(&critic_toks).unwrap();
        assert_eq!(sc, 1);
        assert_eq!(rc, 0);
        assert_eq!(pool.slots[0].n_past, agent_toks.len());
        pool.slots[1].tokens = critic_toks;
        pool.slots[1].n_past = 204;
        pool.release_slot(1);

        // Next agent turn resumes on Slot 0 with 999-token instant KV cache hit!
        let mut agent_next = agent_toks.clone();
        agent_next.extend_from_slice(&[9001, 9002]);
        let (sa, ra, _) = pool.acquire_slot(&agent_next).unwrap();
        assert_eq!(sa, 0);
        assert_eq!(ra, agent_toks.len());
    }

    #[test]
    fn slot_role_aux_protects_main_slot0_cache() {
        let mut pool = KvPool::new(2, 4096, true, 1, 16, KvQuant::F16, KvQuant::F16, 0, 0, 0, false);
        // Even when both slots are empty, Aux MUST choose Slot 1 so Slot 0 stays reserved for Main.
        let (cold_aux, _, _) = pool.acquire_slot_with_role(&[9, 8, 7], SlotRole::Aux).unwrap();
        assert_eq!(cold_aux, 1);
        pool.release_slot(1);

        // Main anchors on Slot 0 with 500 cached tokens.
        let main_toks: Vec<u32> = (1..501).collect();
        let (sm, _, _) = pool.acquire_slot_with_role(&main_toks, SlotRole::Main).unwrap();
        assert_eq!(sm, 0);
        pool.slots[0].tokens = main_toks.clone();
        pool.slots[0].n_past = main_toks.len();
        pool.release_slot(0);

        // Even if Aux shares a 400-token prefix with Slot 0, Aux MUST take Slot 1 while Slot 1 is idle!
        let (sa, _, _) = pool.acquire_slot_with_role(&main_toks[..400], SlotRole::Aux).unwrap();
        assert_eq!(sa, 1);
        assert_eq!(pool.slots[0].n_past, 500);
        pool.release_slot(1);

        // If Slot 1 is busy, Aux cleanly falls back to Slot 0 instead of failing.
        pool.slots[1].busy = true;
        let (fb, _, _) = pool.acquire_slot_with_role(&[42, 43], SlotRole::Aux).unwrap();
        assert_eq!(fb, 0);
        pool.release_slot(0);
        pool.release_slot(1);
    }

    #[test]
    fn cross_slot_fork_preserves_donor_and_copies_cpu_kv() {
        let mut pool = KvPool::new(2, 8192, true, 1, 16, KvQuant::F16, KvQuant::F16, 0, 0, 0, false);
        // Donor slot 0: 3000-token shared prefix + 1000-token divergent trajectory.
        let prefix: Vec<u32> = (0..3000).collect();
        let mut donor_toks = prefix.clone();
        donor_toks.extend(100_000..101_000);
        let (s0, _, _) = pool.acquire_slot(&donor_toks).unwrap();
        assert_eq!(s0, 0);
        pool.slots[0].tokens = donor_toks.clone();
        pool.slots[0].n_past = donor_toks.len();
        pool.slots[0].layers[0].write_pos(2999, &[3.25; 16], &[1.5; 16]);
        pool.release_slot(0);

        // New prompt shares the 3000-token prefix, then diverges. Fork into slot 1
        // page-aligned (2816) instead of truncating donor slot 0 to the LCP.
        let mut prompt = prefix.clone();
        prompt.extend(200_000..200_500);
        let (sid, reuse, _sim) = pool.acquire_slot(&prompt).unwrap();
        assert_eq!(sid, 1);
        assert_eq!(reuse, 2816);
        assert_eq!(pool.take_last_fork(), Some(ForkInfo { donor: 0, target: 1, reuse: 2816, donor_n_past: 4000 }));
        assert_eq!(pool.slots[0].n_past, donor_toks.len(), "donor trajectory preserved");
        assert_eq!(pool.slots[0].tokens, donor_toks);
        assert_eq!(pool.slots[1].n_past, 2816);
        assert_eq!(pool.slots[1].tokens, prefix[..2816]);
        // CPU KV row at position 2999 is beyond reuse; position 2815 was zero in donor.
        let mut out = vec![0.0f32; 16];
        pool.slots[1].layers[0].k.read_head_into(2815, 16, 0, &mut out);
        assert!(out.iter().all(|&x| x == 0.0));
    }

    #[test]
    fn cross_slot_fork_rejected_when_swa_ring_segment_overwritten() {
        // SWA window 1024 -> ring_cap 2048. Donor n_past 6653, shared prefix 3319:
        // ring segment [2304, 3072) was overwritten by wrap-around, fork must not happen.
        let specs = vec![LayerSpec {
            has_kv: true,
            kv_dim: 0,
            sliding_window: 1024,
            ssm_state_len: 0,
            conv_state_len: 0,
            ple_conv_len: 0,
        }];
        let mut pool = KvPool::new_with_specs(2, 8192, true, 16, KvQuant::F16, KvQuant::F16, &specs, false);
        let mut donor_toks: Vec<u32> = (0..3319).collect();
        donor_toks.extend(100_000..103_334);
        assert_eq!(donor_toks.len(), 6653);
        pool.slots[0].tokens = donor_toks;
        pool.slots[0].n_past = 6653;
        let mut prompt: Vec<u32> = (0..3319).collect();
        prompt.extend(200_000..200_500);
        let (_sid, reuse, _) = pool.acquire_slot(&prompt).unwrap();
        assert!(pool.take_last_fork().is_none());
        assert_eq!(reuse, 0, "SWA guard zeroes own-slot reuse and fork is invalid");
    }

    #[test]
    fn cross_slot_fork_aux_shares_main_prefix_without_taking_slot0() {
        let mut pool = KvPool::new(2, 8192, true, 1, 16, KvQuant::F16, KvQuant::F16, 0, 0, 0, false);
        let main_toks: Vec<u32> = (0..2000).collect();
        pool.slots[0].tokens = main_toks.clone();
        pool.slots[0].n_past = 2000;
        let mut aux_prompt = main_toks[..1500].to_vec();
        aux_prompt.extend(50_000..50_300);
        let (sid, reuse, _) = pool.acquire_slot_with_role(&aux_prompt, SlotRole::Aux).unwrap();
        assert_eq!(sid, 1);
        assert_eq!(reuse, 1280);
        assert_eq!(pool.slots[0].n_past, 2000);
    }

    #[test]
    fn shared_prefix_rewind_rounds_down_to_page_boundary() {
        let mut pool = KvPool::new(2, 8192, true, 1, 16, KvQuant::F16, KvQuant::F16, 0, 0, 0, false);
        let prefix: Vec<u32> = (0..3000).collect();
        let mut donor_toks = prefix.clone();
        donor_toks.extend(100_000..101_000);
        pool.slots[0].tokens = donor_toks;
        pool.slots[0].n_past = 4000;
        let mut prompt = prefix.clone();
        prompt.extend(200_000..200_500);
        let (sid, reuse, _) = pool.acquire_slot(&prompt).unwrap();
        assert_eq!((sid, reuse), (1, 2816));
        pool.slots[1].tokens = prompt[..3200].to_vec();
        pool.slots[1].n_past = 3200;
        pool.release_slot(1);
        // Donor busy so no re-fork; prompt diverges at 2700, inside the shared
        // prefix. Own-slot reuse must round down to 2560, not resume at 2700
        // and write into the page shared with slot 0.
        pool.slots[0].busy = true;
        let mut prompt2 = prefix[..2700].to_vec();
        prompt2.extend(300_000..300_400);
        let (sid2, reuse2, _) = pool.acquire_slot(&prompt2).unwrap();
        assert_eq!(sid2, 1);
        assert_eq!(reuse2, 2560);
    }

    #[test]
    fn kv_rot_cpu_vec_roundtrip_and_copy() {
        for kind in [KvQuant::Q5Rot, KvQuant::Q4Rot] {
            let mut kv = KvVec::new(kind, 4, 256);
            let src: Vec<f32> = (0..256).map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0).collect();
            kv.write(2, &src);
            let mut out = vec![0.0f32; 128];
            kv.read_head_into(2, 256, 128, &mut out);
            let err: f64 = out.iter().zip(&src[128..]).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / 128.0;
            assert!(err < 0.01, "{kind:?} mse={err}");
            let mut kv2 = KvVec::new(kind, 4, 256);
            kv2.copy_pos_from(1, &kv, 2, 256);
            let mut out2 = vec![0.0f32; 128];
            kv2.read_head_into(1, 256, 128, &mut out2);
            assert_eq!(out, out2);
        }
        assert_eq!(KvQuant::parse("q5_rot"), KvQuant::Q5Rot);
        assert_eq!(KvQuant::parse("q4+rot"), KvQuant::Q4Rot);
        assert_eq!(kv_gpu_mode(KvQuant::Q5Rot, KvQuant::Q5Rot, 128), 2);
        assert_eq!(kv_gpu_mode(KvQuant::Q4Rot, KvQuant::Q4Rot, 256), 3);
        assert_eq!(kv_gpu_mode(KvQuant::Q5Rot, KvQuant::Q8_0, 128), 0);
        assert_eq!(kv_gpu_mode(KvQuant::Q5Rot, KvQuant::Q5Rot, 96), 0);
        assert_eq!(kv_row_bytes(2, 2, 128), 2 * 4 * 22);
        assert_eq!(kv_row_bytes(3, 2, 128), 2 * 4 * 18);
    }

    #[test]
    fn hot_swap_grow_shrink_and_graceful_drain() {
        let mut pool = KvPool::new(1, 8192, true, 1, 16, KvQuant::F16, KvQuant::F16, 0, 0, 0, false);
        assert_eq!(pool.active_slot_count(), 1);
        assert_eq!(pool.target_slots, 1);

        // Anchor hot prefix on slot 0.
        pool.slots[0].tokens = (0..1024).collect();
        pool.slots[0].n_past = 1024;

        // Grow 1 -> 4 without disturbing slot 0.
        assert_eq!(pool.grow_to(4), 4);
        assert_eq!(pool.slots[0].n_past, 1024);
        assert_eq!(pool.slots[3].id, 3);
        assert!(!pool.slots[3].draining);

        // Hold slot 2 busy, leave slot 3 idle, then shrink 4 -> 1.
        pool.slots[2].busy = true;
        let phys = pool.begin_shrink_to(1);
        assert_eq!(phys, 3, "idle slot 3 must pop immediately while busy slot 2 stays");
        assert_eq!(pool.target_slots, 1);
        assert!(!pool.slots[0].draining);
        assert!(pool.slots[1].draining);
        assert!(pool.slots[2].draining);
        assert_eq!(pool.draining_slot_count(), 2);

        // Draining slot 1 must not be acquirable and must not be counted in peek.
        let p_aux = vec![999u32; 16];
        let (sid, _, _) = pool.acquire_slot_with_role(&p_aux, SlotRole::Auto).unwrap();
        assert_eq!(sid, 0, "only non-draining slot 0 may be acquired");
        pool.release_slot(0);

        // Grow back up to 2 while slot 2 is still draining: slot 1 un-drains cleanly, slot 2 stays draining.
        assert_eq!(pool.grow_to(2), 3);
        assert!(!pool.slots[1].draining);
        assert!(pool.slots[2].draining);

        // Shrink again to 1, then release slot 2 -> pops down to 1.
        assert_eq!(pool.begin_shrink_to(1), 3);
        pool.release_slot(2);
        assert_eq!(pool.begin_shrink_to(1), 1);
        assert_eq!(pool.draining_slot_count(), 0);
        assert_eq!(pool.active_slot_count(), 1);
    }
}
