//! Quantization-quality optimization primitives grounded in recent literature.
//!
//! Implemented here (runtime-only, no retraining / no requantization of weights):
//!
//! * **Hadamard rotation** (QuaRot, Ashkboos et al. 2024; SpinQuant, Liu et al.
//!   2024; QuIP#, Tseng et al. 2024): an orthonormal randomized Hadamard
//!   transform spreads activation/KV outliers across channels so a low-bit
//!   quantizer sees a near-Gaussian, outlier-free distribution. The transform
//!   is its own inverse, so it can be folded into adjacent projections or
//!   applied on the fly to K/V rows before cache quantization and undone on
//!   read (for V) / absorbed into Q (for K).
//! * **KIVI-style KV quantization** (Liu et al. 2024): keys are quantized
//!   *per-channel* (channel outliers are persistent across tokens), values
//!   *per-token*. Asymmetric group quantization at 2/4 bits with packed codes.
//! * **SmoothQuant scales** (Xiao et al. 2023): per-channel migration of

#![allow(dead_code)]
//!   quantization difficulty from activations to weights.
//! * **Importance-weighted error + mixed-precision allocation** (imatrix idea
//!   from llama.cpp; sensitivity-driven allocation cf. HAWQ, OWQ, SpQR):
//!   given per-tensor candidate encodings with byte costs and imatrix-weighted
//!   errors, greedily upgrade the tensors whose error reduction per extra byte
//!   is largest until the byte budget is exhausted. This is the decision core
//!   for "protect sensitive layers, squeeze the rest" UD-style mixes.

// ---------------------------------------------------------------------------
// Randomized Hadamard transform
// ---------------------------------------------------------------------------

/// In-place normalized Walsh-Hadamard transform. `x.len()` must be a power of
/// two. The normalized transform is orthonormal and self-inverse.
pub fn fwht_inplace(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        for i in (0..n).step_by(h * 2) {
            for j in i..i + h {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
        h *= 2;
    }
    let s = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= s;
    }
}

/// Deterministic ±1 sign pattern (splitmix64) so rotation needs no stored
/// matrix: the same seed reproduces the same diagonal sign flips everywhere.
pub fn sign_flip(seed: u64, i: usize) -> f32 {
    let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    if z & 1 == 0 { 1.0 } else { -1.0 }
}

/// Randomized Hadamard rotation `y = H · diag(s) · x` (QuaRot/SpinQuant core).
/// Orthonormal: preserves dot products and L2 norm, spreads outliers.
pub fn hadamard_rotate(x: &mut [f32], seed: u64) {
    for (i, v) in x.iter_mut().enumerate() {
        *v *= sign_flip(seed, i);
    }
    fwht_inplace(x);
}

/// Inverse of [`hadamard_rotate`]: `x = diag(s) · H · y` (H is self-inverse).
pub fn hadamard_unrotate(y: &mut [f32], seed: u64) {
    fwht_inplace(y);
    for (i, v) in y.iter_mut().enumerate() {
        *v *= sign_flip(seed, i);
    }
}

/// Outlier severity: max|x| / RMS(x). Near 1 = flat; large = outlier-heavy,
/// i.e. rotation / per-channel treatment will pay off.
pub fn outlier_ratio(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    let mut amax = 0.0f32;
    let mut ss = 0.0f64;
    for &v in x {
        amax = amax.max(v.abs());
        ss += (v as f64) * (v as f64);
    }
    let rms = (ss / x.len() as f64).sqrt() as f32;
    if rms == 0.0 { 0.0 } else { amax / rms }
}

// ---------------------------------------------------------------------------
// SmoothQuant
// ---------------------------------------------------------------------------

/// SmoothQuant per-channel scales `s_j = max|X_j|^α / max|W_j|^(1-α)`.
/// Activations are divided by `s`, weight columns multiplied by `s`; the
/// product is unchanged but both sides become easier to quantize.
/// `alpha` in [0,1]; 0.5 is the paper's default starting point.
pub fn smoothquant_scales(act_absmax: &[f32], weight_absmax: &[f32], alpha: f32) -> Vec<f32> {
    act_absmax
        .iter()
        .zip(weight_absmax.iter())
        .map(|(&a, &w)| {
            let a = a.max(1e-8);
            let w = w.max(1e-8);
            (a.powf(alpha) / w.powf(1.0 - alpha)).clamp(1e-4, 1e4)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// KIVI-style asymmetric group quantization for KV cache
// ---------------------------------------------------------------------------

/// Which axis the quantization groups run along.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantAxis {
    /// One scale/zero per (channel, token-group): KIVI key cache.
    PerChannel,
    /// One scale/zero per (token, channel-group): KIVI value cache.
    PerToken,
}

/// Packed asymmetric group-quantized matrix (row-major tokens × channels).
#[derive(Clone, Debug)]
pub struct GroupQuantized {
    pub rows: usize,
    pub cols: usize,
    pub bits: u32,
    pub group: usize,
    pub axis: QuantAxis,
    /// scale/zero per group, layout matches `group_index`.
    pub scales: Vec<f32>,
    pub zeros: Vec<f32>,
    /// Packed codes, `bits` per element, LSB-first.
    pub packed: Vec<u8>,
}

impl GroupQuantized {
    pub fn byte_len(&self) -> usize {
        self.packed.len() + (self.scales.len() + self.zeros.len()) * 4
    }

    fn group_count(&self) -> usize {
        match self.axis {
            QuantAxis::PerChannel => self.cols * self.rows.div_ceil(self.group),
            QuantAxis::PerToken => self.rows * self.cols.div_ceil(self.group),
        }
    }

    fn group_index(&self, r: usize, c: usize) -> usize {
        match self.axis {
            QuantAxis::PerChannel => c * self.rows.div_ceil(self.group) + r / self.group,
            QuantAxis::PerToken => r * self.cols.div_ceil(self.group) + c / self.group,
        }
    }
}

fn pack_codes(codes: &[u32], bits: u32) -> Vec<u8> {
    let mut out = vec![0u8; (codes.len() * bits as usize).div_ceil(8)];
    for (i, &code) in codes.iter().enumerate() {
        let bit = i * bits as usize;
        let byte = bit / 8;
        let shift = bit % 8;
        let v = (code as u32) << shift;
        out[byte] |= (v & 0xff) as u8;
        if shift + bits as usize > 8 && byte + 1 < out.len() {
            out[byte + 1] |= (v >> 8) as u8;
        }
    }
    out
}

fn unpack_code(packed: &[u8], i: usize, bits: u32) -> u32 {
    let bit = i * bits as usize;
    let byte = bit / 8;
    let shift = bit % 8;
    let mut v = packed[byte] as u32 >> shift;
    if shift + bits as usize > 8 && byte + 1 < packed.len() {
        v |= (packed[byte + 1] as u32) << (8 - shift);
    }
    v & ((1u32 << bits) - 1)
}

/// Asymmetric group quantization of a tokens×channels matrix.
/// KIVI recipe: keys → `PerChannel`, values → `PerToken`, bits 2 or 4,
/// group 32–128. Optional Hadamard rotation should be applied by the caller
/// per row before encoding (and undone after decoding values).
pub fn group_quantize(
    data: &[f32],
    rows: usize,
    cols: usize,
    bits: u32,
    group: usize,
    axis: QuantAxis,
) -> GroupQuantized {
    assert_eq!(data.len(), rows * cols);
    assert!((2..=8).contains(&bits) && group > 0);
    let levels = ((1u32 << bits) - 1) as f32;
    let mut q = GroupQuantized {
        rows,
        cols,
        bits,
        group,
        axis,
        scales: Vec::new(),
        zeros: Vec::new(),
        packed: Vec::new(),
    };
    let ngroups = q.group_count();
    let mut mins = vec![f32::INFINITY; ngroups];
    let mut maxs = vec![f32::NEG_INFINITY; ngroups];
    for r in 0..rows {
        for c in 0..cols {
            let g = q.group_index(r, c);
            let v = data[r * cols + c];
            mins[g] = mins[g].min(v);
            maxs[g] = maxs[g].max(v);
        }
    }
    q.scales = (0..ngroups)
        .map(|g| {
            let span = maxs[g] - mins[g];
            if span > 0.0 && span.is_finite() { span / levels } else { 1.0 }
        })
        .collect();
    q.zeros = mins;
    let mut codes = vec![0u32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let g = q.group_index(r, c);
            let code = ((data[r * cols + c] - q.zeros[g]) / q.scales[g])
                .round()
                .clamp(0.0, levels);
            codes[r * cols + c] = code as u32;
        }
    }
    q.packed = pack_codes(&codes, bits);
    q
}

pub fn group_dequantize(q: &GroupQuantized, out: &mut [f32]) {
    assert_eq!(out.len(), q.rows * q.cols);
    for r in 0..q.rows {
        for c in 0..q.cols {
            let i = r * q.cols + c;
            let g = q.group_index(r, c);
            out[i] = q.zeros[g] + unpack_code(&q.packed, i, q.bits) as f32 * q.scales[g];
        }
    }
}

/// Mean squared error between two equal-length slices.
pub fn mse(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return 0.0;
    }
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| ((x - y) as f64).powi(2))
        .sum::<f64>()
        / a.len() as f64
}

// ---------------------------------------------------------------------------
// Importance-weighted error and mixed-precision allocation
// ---------------------------------------------------------------------------

/// imatrix-weighted squared error of one weight row: `Σ_j d_j (w_j − ŵ_j)²`
/// where `d` is the diagonal of E[x xᵀ] over calibration activations. This is
/// the quantity GPTQ/imatrix quantization actually minimizes, and the right
/// sensitivity signal for deciding which tensors deserve more bits.
pub fn imatrix_weighted_error(w: &[f32], wq: &[f32], diag: &[f32]) -> f64 {
    assert_eq!(w.len(), wq.len());
    assert_eq!(w.len(), diag.len());
    w.iter()
        .zip(wq.iter())
        .zip(diag.iter())
        .map(|((&x, &y), &d)| (d as f64) * ((x - y) as f64).powi(2))
        .sum()
}

/// One candidate encoding of a tensor (e.g. IQ3_S / IQ4_XS / Q6_K / Q8_0).
#[derive(Clone, Copy, Debug)]
pub struct EncodingCandidate {
    pub bytes: usize,
    /// imatrix-weighted error of this encoding (lower is better).
    pub error: f64,
}

/// Choose one candidate per tensor minimizing total error under a byte budget.
///
/// Starts from the cheapest candidate everywhere, then repeatedly applies the
/// upgrade with the best error-reduction-per-extra-byte ratio that still fits
/// the budget (greedy knapsack; near-optimal for the monotone, diminishing-
/// returns candidate ladders quantization types form). Candidates per tensor
/// must be sorted by ascending bytes. Returns chosen candidate index per
/// tensor. If even the cheapest assignment exceeds the budget, it is returned
/// as-is (caller must shrink the model or raise the budget).
pub fn allocate_mixed_precision(
    tensors: &[Vec<EncodingCandidate>],
    budget_bytes: usize,
) -> Vec<usize> {
    let mut choice: Vec<usize> = vec![0; tensors.len()];
    let mut used: usize = tensors.iter().map(|c| c.first().map_or(0, |x| x.bytes)).sum();
    loop {
        let mut best: Option<(usize, f64)> = None; // (tensor, ratio)
        for (t, cands) in tensors.iter().enumerate() {
            let cur = choice[t];
            if cur + 1 >= cands.len() {
                continue;
            }
            let extra = cands[cur + 1].bytes.saturating_sub(cands[cur].bytes);
            if used + extra > budget_bytes {
                continue;
            }
            let gain = cands[cur].error - cands[cur + 1].error;
            if gain <= 0.0 {
                continue;
            }
            let ratio = if extra == 0 { f64::INFINITY } else { gain / extra as f64 };
            if best.map_or(true, |(_, br)| ratio > br) {
                best = Some((t, ratio));
            }
        }
        match best {
            None => break,
            Some((t, _)) => {
                used += tensors[t][choice[t] + 1].bytes - tensors[t][choice[t]].bytes;
                choice[t] += 1;
            }
        }
    }
    choice
}


// ---------------------------------------------------------------------------
// Rotated KV codec (GPU/CPU shared layout)
// ---------------------------------------------------------------------------
//
// One head vector (power-of-two length, multiple of 32) is Hadamard-rotated
// with the fixed seed below, then symmetric-quantized per 32-element group:
// f16 scale + packed signed codes offset by the level count (q5: 22 B per
// 32 elems, q4: 18 B). The gpu_stream kernels implement the identical
// layout/sign pattern; Q is rotated with the same transform so Q·K is
// preserved, and attention output is unrotated before the gate.

/// Fixed rotation seed shared by CPU codec and GPU kernels.
pub const KV_ROT_SEED: u64 = 0x4645_5252_554D_4B56; // "FERRUMKV"

// ---------------------------------------------------------------------------
// Phase-10 Axis P1: Sensitivity-guided offline GGUF mixed FFN repacker
// (`ferrum quant-pack -m <in.gguf> -o <out.gguf> [--budget-ratio 0.82]`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct QuantPackReport {
    pub total_tensors: usize,
    pub candidate_ffn_tensors: usize,
    pub repacked_q3k_tensors: usize,
    pub kept_high_tensors: usize,
    pub bytes_before: u64,
    pub bytes_after: u64,
    pub ffn_bytes_before: usize,
    pub ffn_bytes_after: usize,
}

fn parse_blk_ffn_layer(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (idx_str, suffix) = rest.split_once('.')?;
    if !matches!(
        suffix,
        "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight"
    ) {
        return None;
    }
    idx_str.parse::<usize>().ok()
}

/// Repack an existing GGUF into a sensitivity-guided mixed `Q3_K` + `Q4_K` GGUF:
/// - Attention (`attn_*`), embeddings (`token_embd`), LM head (`output.weight`), norms, and
///   boundary layers (`0..protect_edge` and `n_layers - protect_edge .. n_layers`) are preserved
///   verbatim without re-quantization.
/// - Eligible middle `blk.<i>.ffn_{gate,up,down}.weight` tensors (`cols % 256 == 0`, 2D, currently
///   `F32` / `F16` / `BF16` / `Q8_0` / `Q6_K` / `Q5_K` / `Q4_K`) are scored on deterministic row
///   samples with `Q3_K` (`110 B/256`) vs `Q4_K` (`144 B/256`, or original `Q4_K` bytes when input
///   is already `Q4_K`) and allocated via `allocate_mixed_precision` to meet `ffn_budget_ratio`.
/// - Streams header and 32-byte-aligned tensor payloads directly via `BufWriter<File>`.
pub fn repack_gguf_mixed_ffn(
    in_path: &std::path::Path,
    out_path: &std::path::Path,
    ffn_budget_ratio: f64,
    protect_edge_layers: usize,
) -> Result<QuantPackReport, String> {
    use std::io::Write;
    use crate::gguf::{write_gguf_str, write_gguf_val, GgufModelFile};
    use crate::quant::{dequantize_row, quantize_f32_to_q3_k, quantize_f32_to_q4_k, GgmlType};

    if !(0.50..=1.0).contains(&ffn_budget_ratio) {
        return Err(format!(
            "budget-ratio must be in [0.50, 1.00], got {:.3}",
            ffn_budget_ratio
        ));
    }
    let src = GgufModelFile::open(in_path)?;
    let max_blk = src
        .tensors
        .keys()
        .filter_map(|k| k.strip_prefix("blk.")?.split_once('.')?.0.parse::<usize>().ok())
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);

    let mut names: Vec<String> = src.tensors.keys().cloned().collect();
    names.sort();

    struct CandMeta {
        tensor_order_idx: usize,
        q3_bytes: usize,
        hi_qt: GgmlType,
        hi_bytes: usize,
        keep_orig_hi: bool,
        cands: Vec<EncodingCandidate>,
    }

    let mut cand_metas: Vec<CandMeta> = Vec::new();
    let mut ffn_bytes_before = 0usize;

    for (ti_idx, name) in names.iter().enumerate() {
        let info = &src.tensors[name];
        let Some(layer_idx) = parse_blk_ffn_layer(name) else {
            continue;
        };
        let edge_protected = max_blk > 2 * protect_edge_layers
            && (layer_idx < protect_edge_layers || layer_idx + protect_edge_layers >= max_blk);
        let cols = info.cols();
        let rows = info.rows();
        let eligible_qt = matches!(
            info.qtype,
            GgmlType::Q4K
                | GgmlType::Q5K
                | GgmlType::Q6K
                | GgmlType::Q8_0
                | GgmlType::F32
                | GgmlType::F16
                | GgmlType::BF16
        );
        if edge_protected || info.dims.len() != 2 || cols == 0 || cols % 256 != 0 || !eligible_qt {
            continue;
        }
        ffn_bytes_before += info.byte_len;

        let n_sb_total = (rows * cols) / 256;
        let q3_bytes = n_sb_total * 110;
        let (hi_qt, hi_bytes, keep_orig_hi) = if info.qtype == GgmlType::Q4K {
            (GgmlType::Q4K, info.byte_len, true)
        } else {
            (GgmlType::Q4K, n_sb_total * 144, false)
        };

        // Sample up to 32 evenly spaced rows to measure actual quantization error fast (`O(1)` RAM).
        let sample_rows = rows.min(32).max(1);
        let stride = (rows / sample_rows).max(1);
        let raw = src.tensor_bytes(info);
        let row_b = info.qtype.row_bytes(cols);
        let mut row_f32 = vec![0.0f32; cols];
        let mut q3_buf = Vec::with_capacity((cols / 256) * 110);
        let mut q4_buf = Vec::with_capacity((cols / 256) * 144);
        let mut deq_buf = vec![0.0f32; cols];
        let mut err_q3_sum = 0.0f64;
        let mut err_hi_sum = 0.0f64;
        let mut sampled = 0usize;
        // `ffn_down` projects directly into the residual stream -> weight sensitivity 1.35x.
        let down_weight = if name.ends_with("ffn_down.weight") {
            1.35
        } else {
            1.0
        };
        let mut r = 0usize;
        while r < rows && sampled < sample_rows {
            let r_slice = &raw[r * row_b..(r + 1) * row_b];
            dequantize_row(info.qtype, r_slice, &mut row_f32);
            quantize_f32_to_q3_k(&row_f32, &mut q3_buf);
            dequantize_row(GgmlType::Q3K, &q3_buf, &mut deq_buf);
            err_q3_sum += mse(&row_f32, &deq_buf) * (cols as f64) * down_weight;
            if !keep_orig_hi {
                quantize_f32_to_q4_k(&row_f32, &mut q4_buf);
                dequantize_row(GgmlType::Q4K, &q4_buf, &mut deq_buf);
                err_hi_sum += mse(&row_f32, &deq_buf) * (cols as f64) * down_weight;
            }
            sampled += 1;
            r += stride;
        }
        let scale_rows = (rows as f64) / (sampled.max(1) as f64);
        let cands = vec![
            EncodingCandidate {
                bytes: q3_bytes,
                error: err_q3_sum * scale_rows,
            },
            EncodingCandidate {
                bytes: hi_bytes,
                error: err_hi_sum * scale_rows,
            },
        ];
        cand_metas.push(CandMeta {
            tensor_order_idx: ti_idx,
            q3_bytes,
            hi_qt,
            hi_bytes,
            keep_orig_hi,
            cands,
        });
    }

    let ladder: Vec<Vec<EncodingCandidate>> = cand_metas.iter().map(|m| m.cands.clone()).collect();
    let target_ffn_budget = ((ffn_bytes_before as f64) * ffn_budget_ratio).round() as usize;
    let choices = allocate_mixed_precision(&ladder, target_ffn_budget);

    let mut choice_by_tensor: Vec<Option<(GgmlType, usize, bool)>> = vec![None; names.len()];
    let mut repacked_q3k_tensors = 0usize;
    let mut kept_high_tensors = 0usize;
    let mut ffn_bytes_after = 0usize;
    for (m, &ch) in cand_metas.iter().zip(choices.iter()) {
        if ch == 0 {
            repacked_q3k_tensors += 1;
            ffn_bytes_after += m.q3_bytes;
            choice_by_tensor[m.tensor_order_idx] = Some((GgmlType::Q3K, m.q3_bytes, false));
        } else {
            kept_high_tensors += 1;
            ffn_bytes_after += m.hi_bytes;
            choice_by_tensor[m.tensor_order_idx] = Some((m.hi_qt, m.hi_bytes, m.keep_orig_hi));
        }
    }

    // Build deterministic GGUF v3 header with 32-byte-aligned tensor offsets.
    let mut kv_keys: Vec<&String> = src.metadata.keys().collect();
    kv_keys.sort();
    let mut hdr = Vec::with_capacity(65536);
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(names.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&(kv_keys.len() as u64).to_le_bytes());
    for k in kv_keys {
        write_gguf_str(&mut hdr, k);
        write_gguf_val(&mut hdr, &src.metadata[k]);
    }
    let mut data_off = 0usize;
    let mut expected_lens = Vec::with_capacity(names.len());
    for (idx, name) in names.iter().enumerate() {
        let info = &src.tensors[name];
        let (qt, blen) = match choice_by_tensor[idx] {
            Some((q, b, _)) => (q, b),
            None => (info.qtype, info.byte_len),
        };
        data_off = (data_off + 31) & !31;
        write_gguf_str(&mut hdr, name);
        hdr.extend_from_slice(&(info.dims.len() as u32).to_le_bytes());
        for &d in &info.dims {
            hdr.extend_from_slice(&(d as u64).to_le_bytes());
        }
        hdr.extend_from_slice(&qt.spirv_id().to_le_bytes());
        hdr.extend_from_slice(&(data_off as u64).to_le_bytes());
        data_off += blen;
        expected_lens.push(blen);
    }
    let hdr_pad = ((hdr.len() + 31) & !31) - hdr.len();
    hdr.resize(hdr.len() + hdr_pad, 0);

    let file = std::fs::File::create(out_path)
        .map_err(|e| format!("create {}: {}", out_path.display(), e))?;
    let mut w = std::io::BufWriter::with_capacity(4 * 1024 * 1024, file);
    w.write_all(&hdr).map_err(|e| e.to_string())?;
    let mut cur_off = 0usize;
    let zeros = [0u8; 32];
    let mut row_f32 = Vec::new();
    let mut enc_row = Vec::new();

    for (idx, name) in names.iter().enumerate() {
        let aligned = (cur_off + 31) & !31;
        if aligned > cur_off {
            w.write_all(&zeros[..aligned - cur_off])
                .map_err(|e| e.to_string())?;
            cur_off = aligned;
        }
        let info = &src.tensors[name];
        let raw = src.tensor_bytes(info);
        match choice_by_tensor[idx] {
            None | Some((_, _, true)) => {
                w.write_all(raw).map_err(|e| e.to_string())?;
                cur_off += raw.len();
            }
            Some((target_qt, exp_len, false)) => {
                let cols = info.cols();
                let rows = info.rows();
                let src_row_b = info.qtype.row_bytes(cols);
                row_f32.resize(cols, 0.0);
                let mut written = 0usize;
                for r in 0..rows {
                    dequantize_row(
                        info.qtype,
                        &raw[r * src_row_b..(r + 1) * src_row_b],
                        &mut row_f32,
                    );
                    match target_qt {
                        GgmlType::Q3K => quantize_f32_to_q3_k(&row_f32, &mut enc_row),
                        GgmlType::Q4K => quantize_f32_to_q4_k(&row_f32, &mut enc_row),
                        _ => unreachable!(),
                    }
                    w.write_all(&enc_row).map_err(|e| e.to_string())?;
                    written += enc_row.len();
                }
                debug_assert_eq!(written, exp_len);
                debug_assert_eq!(written, expected_lens[idx]);
                cur_off += written;
            }
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    let bytes_after = (hdr.len() + cur_off) as u64;
    Ok(QuantPackReport {
        total_tensors: names.len(),
        candidate_ffn_tensors: cand_metas.len(),
        repacked_q3k_tensors,
        kept_high_tensors,
        bytes_before: src.total_bytes,
        bytes_after,
        ffn_bytes_before,
        ffn_bytes_after,
    })
}

pub fn run_cli_quant_pack(args: &[String]) -> i32 {
    let mut in_path: Option<std::path::PathBuf> = None;
    let mut out_path: Option<std::path::PathBuf> = None;
    let mut budget_ratio = 0.82f64;
    let mut protect_edge = 2usize;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" | "--in" if i + 1 < args.len() => {
                in_path = Some(std::path::PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "-o" | "--out" if i + 1 < args.len() => {
                out_path = Some(std::path::PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--budget-ratio" if i + 1 < args.len() => {
                match args[i + 1].parse::<f64>() {
                    Ok(v) => budget_ratio = v,
                    Err(_) => {
                        eprintln!("quant-pack: invalid --budget-ratio {}", args[i + 1]);
                        return 2;
                    }
                }
                i += 2;
            }
            "--protect-edge" if i + 1 < args.len() => {
                match args[i + 1].parse::<usize>() {
                    Ok(v) => protect_edge = v,
                    Err(_) => {
                        eprintln!("quant-pack: invalid --protect-edge {}", args[i + 1]);
                        return 2;
                    }
                }
                i += 2;
            }
            "-h" | "--help" => {
                println!(
                    "Usage: ferrum quant-pack -m <in.gguf> -o <out.gguf> [--budget-ratio 0.82] [--protect-edge 2]"
                );
                return 0;
            }
            other => {
                eprintln!("quant-pack: unknown argument '{}'", other);
                return 2;
            }
        }
    }
    let (Some(inp), Some(outp)) = (in_path, out_path) else {
        eprintln!(
            "Usage: ferrum quant-pack -m <in.gguf> -o <out.gguf> [--budget-ratio 0.82] [--protect-edge 2]"
        );
        return 2;
    };
    match repack_gguf_mixed_ffn(&inp, &outp, budget_ratio, protect_edge) {
        Ok(rep) => {
            println!(
                "quant-pack ok: tensors={} eligible_ffn={} q3_k={} q4_k={} ffn_bytes={}->{} ({:.1}%) total_bytes={}->{}",
                rep.total_tensors,
                rep.candidate_ffn_tensors,
                rep.repacked_q3k_tensors,
                rep.kept_high_tensors,
                rep.ffn_bytes_before,
                rep.ffn_bytes_after,
                if rep.ffn_bytes_before > 0 {
                    100.0 * (rep.ffn_bytes_after as f64) / (rep.ffn_bytes_before as f64)
                } else {
                    100.0
                },
                rep.bytes_before,
                rep.bytes_after
            );
            0
        }
        Err(e) => {
            eprintln!("quant-pack error: {}", e);
            1
        }
    }
}

/// Bytes per 32-element block for a rotated KV type (5 or 4 bits).
pub fn rot_block_bytes(bits: u32) -> usize {
    2 + (32 * bits as usize) / 8
}

fn rot_levels(bits: u32) -> f32 {
    // Symmetric levels: q5 -> [-15, 15], q4 -> [-7, 7].
    ((1u32 << (bits - 1)) - 1) as f32
}

/// Encode one head vector into `out` (len = hd/32 * rot_block_bytes(bits)).
/// `x` is not modified. hd must be a power of two and a multiple of 32.
pub fn kv_rot_encode(x: &[f32], bits: u32, out: &mut [u8]) {
    let hd = x.len();
    debug_assert!(hd.is_power_of_two() && hd % 32 == 0 && (bits == 4 || bits == 5));
    let bb = rot_block_bytes(bits);
    debug_assert_eq!(out.len(), hd / 32 * bb);
    let mut buf = x.to_vec();
    hadamard_rotate(&mut buf, KV_ROT_SEED);
    let levels = rot_levels(bits);
    for (bi, chunk) in buf.chunks_exact(32).enumerate() {
        let amax = chunk.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        let scale = amax / levels;
        let inv = if amax > 0.0 { levels / amax } else { 0.0 };
        let blk = &mut out[bi * bb..(bi + 1) * bb];
        blk[..2].copy_from_slice(&crate::quant::f32_to_f16(scale).to_le_bytes());
        for b in blk[2..].iter_mut() {
            *b = 0;
        }
        for (j, &v) in chunk.iter().enumerate() {
            let q = (v * inv).round().clamp(-levels, levels) as i32;
            let code = (q + levels as i32) as u32;
            let bit = j * bits as usize;
            let byte = 2 + bit / 8;
            let shift = bit % 8;
            let w = code << shift;
            blk[byte] |= (w & 0xff) as u8;
            if shift + bits as usize > 8 {
                blk[byte + 1] |= (w >> 8) as u8;
            }
        }
    }
}

/// Decode one head vector written by [`kv_rot_encode`] back to f32
/// (dequantize + unrotate).
pub fn kv_rot_decode(data: &[u8], bits: u32, out: &mut [f32]) {
    let hd = out.len();
    debug_assert!(hd.is_power_of_two() && hd % 32 == 0 && (bits == 4 || bits == 5));
    let bb = rot_block_bytes(bits);
    debug_assert_eq!(data.len(), hd / 32 * bb);
    let levels = rot_levels(bits);
    for bi in 0..hd / 32 {
        let blk = &data[bi * bb..(bi + 1) * bb];
        let scale = crate::quant::f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for j in 0..32 {
            let bit = j * bits as usize;
            let byte = 2 + bit / 8;
            let shift = bit % 8;
            let mut w = blk[byte] as u32 >> shift;
            if shift + bits as usize > 8 {
                w |= (blk[byte + 1] as u32) << (8 - shift);
            }
            let code = w & ((1u32 << bits) - 1);
            out[bi * 32 + j] = (code as i32 - levels as i32) as f32 * scale;
        }
    }
    hadamard_unrotate(out, KV_ROT_SEED);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_random(n: usize, seed: u64) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let mut z = seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z ^= z >> 31;
                ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn hadamard_roundtrip_and_norm() {
        let x = pseudo_random(128, 42);
        let mut y = x.clone();
        hadamard_rotate(&mut y, 7);
        let nx: f64 = x.iter().map(|v| (*v as f64).powi(2)).sum();
        let ny: f64 = y.iter().map(|v| (*v as f64).powi(2)).sum();
        assert!((nx - ny).abs() < 1e-3, "norm not preserved: {nx} vs {ny}");
        hadamard_unrotate(&mut y, 7);
        for (a, b) in x.iter().zip(y.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn hadamard_spreads_outlier() {
        // One huge channel (typical KV/activation outlier) among small values.
        let mut x = pseudo_random(128, 1);
        x[3] = 40.0;
        let before = outlier_ratio(&x);
        let mut y = x.clone();
        hadamard_rotate(&mut y, 9);
        let after = outlier_ratio(&y);
        assert!(before > 10.0, "before={before}");
        assert!(after < 4.0, "after={after}");
    }

    #[test]
    fn kivi_per_channel_keys_beat_per_token() {
        // Keys with persistent per-channel scales: a few channels are 30x the
        // rest for every token (the KIVI observation).
        let (rows, cols) = (256usize, 128usize);
        let base = pseudo_random(rows * cols, 5);
        let mut keys = base.clone();
        for r in 0..rows {
            for c in 0..cols {
                if c % 17 == 0 {
                    keys[r * cols + c] *= 30.0;
                }
            }
        }
        let mut out = vec![0.0f32; rows * cols];
        let q_chan = group_quantize(&keys, rows, cols, 4, 64, QuantAxis::PerChannel);
        group_dequantize(&q_chan, &mut out);
        let err_chan = mse(&keys, &out);
        let q_tok = group_quantize(&keys, rows, cols, 4, 64, QuantAxis::PerToken);
        group_dequantize(&q_tok, &mut out);
        let err_tok = mse(&keys, &out);
        assert!(
            err_chan < err_tok * 0.2,
            "per-channel {err_chan} should be << per-token {err_tok}"
        );
        // 4-bit packed size sanity: ~0.5 byte/elem + scales.
        assert!(q_chan.byte_len() < rows * cols * 3 / 4);
    }

    #[test]
    fn kivi_2bit_values_roundtrip_bounded() {
        let (rows, cols) = (128usize, 128usize);
        let vals = pseudo_random(rows * cols, 11);
        let q = group_quantize(&vals, rows, cols, 2, 32, QuantAxis::PerToken);
        let mut out = vec![0.0f32; rows * cols];
        group_dequantize(&q, &mut out);
        // Uniform[-1,1] at 2 bits/group-32: MSE well under 0.05.
        assert!(mse(&vals, &out) < 0.05, "mse={}", mse(&vals, &out));
        assert!(q.byte_len() <= rows * cols / 2);
    }

    #[test]
    fn rotation_improves_low_bit_quantization() {
        // Outlier-heavy rows: rotate -> 4-bit quantize -> unrotate should beat
        // plain 4-bit quantization of the same rows.
        let (rows, cols) = (64usize, 128usize);
        let mut data = pseudo_random(rows * cols, 3);
        for r in 0..rows {
            data[r * cols + 5] *= 25.0;
            data[r * cols + 70] *= 18.0;
        }
        let mut out = vec![0.0f32; rows * cols];
        let q = group_quantize(&data, rows, cols, 4, 128, QuantAxis::PerToken);
        group_dequantize(&q, &mut out);
        let plain = mse(&data, &out);

        let mut rot = data.clone();
        for r in 0..rows {
            hadamard_rotate(&mut rot[r * cols..(r + 1) * cols], 1234);
        }
        let qr = group_quantize(&rot, rows, cols, 4, 128, QuantAxis::PerToken);
        let mut outr = vec![0.0f32; rows * cols];
        group_dequantize(&qr, &mut outr);
        for r in 0..rows {
            hadamard_unrotate(&mut outr[r * cols..(r + 1) * cols], 1234);
        }
        let rotated = mse(&data, &outr);
        assert!(rotated < plain, "rotated {rotated} !< plain {plain}");
    }

    #[test]
    fn smoothquant_formula() {
        let s = smoothquant_scales(&[100.0, 1.0], &[1.0, 100.0], 0.5);
        assert!((s[0] - 10.0).abs() < 1e-4);
        assert!((s[1] - 0.1).abs() < 1e-4);
    }

    #[test]
    fn imatrix_error_weights_important_channels() {
        let w = vec![1.0, 1.0];
        let wq = vec![0.9, 0.9];
        let diag = vec![100.0, 1.0];
        let e = imatrix_weighted_error(&w, &wq, &diag);
        assert!((e - 1.01).abs() < 1e-6, "e={e}");
    }

    #[test]
    fn allocator_protects_sensitive_tensor_within_budget() {
        // Tensor 0 is 100x more sensitive than tensor 1; budget allows one
        // upgrade. The allocator must spend it on tensor 0.
        let tensors = vec![
            vec![
                EncodingCandidate { bytes: 100, error: 100.0 },
                EncodingCandidate { bytes: 200, error: 1.0 },
            ],
            vec![
                EncodingCandidate { bytes: 100, error: 1.0 },
                EncodingCandidate { bytes: 200, error: 0.5 },
            ],
        ];
        let choice = allocate_mixed_precision(&tensors, 300);
        assert_eq!(choice, vec![1, 0]);
        // Generous budget upgrades everything.
        let choice = allocate_mixed_precision(&tensors, 10_000);
        assert_eq!(choice, vec![1, 1]);
        // Tight budget upgrades nothing.
        let choice = allocate_mixed_precision(&tensors, 200);
        assert_eq!(choice, vec![0, 0]);
    }

    #[test]
    fn kv_rot_codec_roundtrip_q5_q4() {
        for bits in [5u32, 4] {
            for hd in [32usize, 128, 256] {
                let mut x = pseudo_random(hd, 99 + bits as u64);
                x[3] *= 20.0; // outlier channel rotation should tame
                let mut enc = vec![0u8; hd / 32 * rot_block_bytes(bits)];
                kv_rot_encode(&x, bits, &mut enc);
                let mut dec = vec![0.0f32; hd];
                kv_rot_decode(&enc, bits, &mut dec);
                let rel = mse(&x, &dec) / mse(&x, &vec![0.0; hd]);
                assert!(rel < 0.02, "bits={bits} hd={hd} rel_mse={rel}");
            }
        }
        assert_eq!(rot_block_bytes(5), 22);
        assert_eq!(rot_block_bytes(4), 18);
    }

    #[test]
    fn kv_rot_error_vs_q8_0() {
        // Reference q8_0 codec: symmetric group-32, 34 B/block, no rotation.
        fn q8_roundtrip(x: &[f32]) -> Vec<f32> {
            let mut out = x.to_vec();
            for chunk in out.chunks_exact_mut(32) {
                let amax = chunk.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                let d = amax / 127.0;
                let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                for v in chunk.iter_mut() {
                    *v = (*v * inv).round().clamp(-127.0, 127.0) * d;
                }
            }
            out
        }
        let (rows, hd) = (256usize, 128usize);
        let mut data = pseudo_random(rows * hd, 7);
        for r in 0..rows {
            data[r * hd + 5] *= 25.0;
            data[r * hd + 70] *= 18.0;
        }
        let err_q8 = mse(&data, &q8_roundtrip(&data));
        for (bits, bound) in [(5u32, 24.0f64), (4, 160.0)] {
            let mut dec_all = vec![0.0f32; rows * hd];
            for r in 0..rows {
                let mut enc = vec![0u8; hd / 32 * rot_block_bytes(bits)];
                kv_rot_encode(&data[r * hd..(r + 1) * hd], bits, &mut enc);
                kv_rot_decode(&enc, bits, &mut dec_all[r * hd..(r + 1) * hd]);
            }
            let err = mse(&data, &dec_all);
            // Rotated q5/q4 use 22/18 B per block vs q8_0 34 B; error must
            // stay within the bit-width ratio bound vs q8_0 on outlier data
            // (rotation keeps it far below unrotated low-bit error).
            assert!(err < err_q8 * bound, "bits={bits} err={err} q8={err_q8}");
            assert!(err > err_q8, "bits={bits} should not beat q8_0");
        }
    }

    #[test]
    fn phase10_q3k_q4k_encoders_and_mixed_ffn_gguf_repack_roundtrip() {
        use crate::gguf::{GgufBuilder, GgufModelFile};
        use crate::quant::{dequantize_row, quantize_f32_to_q3_k, quantize_f32_to_q4_k, GgmlType};

        let cols = 256usize;
        let rows = 8usize;
        let src: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.17).sin() * 0.75) + ((i as f32 * 0.03).cos() * 0.25))
            .collect();
        let mut q4 = Vec::new();
        let mut q3 = Vec::new();
        quantize_f32_to_q4_k(&src, &mut q4);
        quantize_f32_to_q3_k(&src, &mut q3);
        assert_eq!(q4.len(), rows * 144);
        assert_eq!(q3.len(), rows * 110);

        let mut dec4 = vec![0.0f32; rows * cols];
        let mut dec3 = vec![0.0f32; rows * cols];
        dequantize_row(GgmlType::Q4K, &q4, &mut dec4);
        dequantize_row(GgmlType::Q3K, &q3, &mut dec3);
        let mse4 = mse(&src, &dec4);
        let mse3 = mse(&src, &dec3);
        assert!(mse4 < 1.5e-3, "Q4_K roundtrip MSE too high: {mse4}");
        assert!(mse3 < 8.0e-3, "Q3_K roundtrip MSE too high: {mse3}");
        assert!(mse4 < mse3, "Q4_K ({mse4}) should be more accurate than Q3_K ({mse3})");

        // Build a synthetic 6-layer GGUF (`protect_edge = 1` -> layers 0 and 5 stay Q4_K,
        // middle layers 1..=4 allocate mixed Q3_K / Q4_K under budget_ratio = 0.84).
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", "llama")
            .kv_u32("llama.block_count", 6);
        b = b.tensor_raw("token_embd.weight", vec![cols, rows], GgmlType::Q4K, q4.clone());
        for l in 0..6 {
            let scale = if l == 2 { 3.5f32 } else { 0.4f32 };
            let ffn_f32: Vec<f32> = src.iter().map(|&v| v * scale).collect();
            let mut ffn_q4 = Vec::new();
            quantize_f32_to_q4_k(&ffn_f32, &mut ffn_q4);
            b = b.tensor_raw(
                &format!("blk.{l}.attn_q.weight"),
                vec![cols, rows],
                GgmlType::Q4K,
                q4.clone(),
            );
            b = b.tensor_raw(
                &format!("blk.{l}.ffn_gate.weight"),
                vec![cols, rows],
                GgmlType::Q4K,
                ffn_q4.clone(),
            );
            b = b.tensor_raw(
                &format!("blk.{l}.ffn_up.weight"),
                vec![cols, rows],
                GgmlType::Q4K,
                ffn_q4.clone(),
            );
            b = b.tensor_raw(
                &format!("blk.{l}.ffn_down.weight"),
                vec![cols, rows],
                GgmlType::Q4K,
                ffn_q4,
            );
        }
        let dir = std::env::temp_dir().join(format!("ferrum_qpack_p10_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let inp = dir.join("in.gguf");
        let outp = dir.join("out.gguf");
        std::fs::write(&inp, b.build()).unwrap();

        let rep = repack_gguf_mixed_ffn(&inp, &outp, 0.84, 1).unwrap();
        assert_eq!(rep.candidate_ffn_tensors, 12);
        assert!(rep.repacked_q3k_tensors >= 6, "expected >=6 Q3_K FFN tensors, got {}", rep.repacked_q3k_tensors);
        assert!(rep.kept_high_tensors >= 1, "high-sensitivity layer 2 FFN should keep Q4_K");
        assert!(rep.ffn_bytes_after < rep.ffn_bytes_before);

        let reopened = GgufModelFile::open(&outp).unwrap();
        // Edge layers 0 and 5 + all attn_q must remain untouched Q4_K:
        assert_eq!(reopened.tensors["blk.0.ffn_gate.weight"].qtype, GgmlType::Q4K);
        assert_eq!(reopened.tensors["blk.5.ffn_down.weight"].qtype, GgmlType::Q4K);
        assert_eq!(reopened.tensors["blk.2.attn_q.weight"].qtype, GgmlType::Q4K);
        // Sensitive layer 2 ffn_down (3.5x amplitude * 1.35x down_weight) stays Q4_K while low-amp layer 1 becomes Q3_K:
        assert_eq!(reopened.tensors["blk.2.ffn_down.weight"].qtype, GgmlType::Q4K);
        assert_eq!(reopened.tensors["blk.1.ffn_gate.weight"].qtype, GgmlType::Q3K);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
