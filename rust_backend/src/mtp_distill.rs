//! Zero-crate on-policy MTP head self-distillation (`ferrum mtp-distill`).
//!
//! Consumes Flywheel Layer-1 `FRMF` v1 speculative mismatch records (`mtp_hardneg-*.bin`),
//! extracts post-MTP-block `res_hc` features from the base model, and optimizes
//! `blk.<mtp_l>.nextn.{hc_head_norm, hc_head_down, hc_head_up}` with exact analytical
//! gradients, AdamW, and an L2 proximal anchor toward base weights on a pairwise margin loss
//! (`verified[accepted]` vs `drafts[accepted]`).
//!
//! Evaluates on a deterministic `80/20` train / held-out validation split and enforces a
//! promotion gate (`val_loss_after < val_loss_before && val_win_after >= val_win_before`)
//! before emitting a hot-overlay GGUF v3 patch (`--mtp-patch <patch.gguf>`).

use std::path::PathBuf;

use crate::backend_cpu::{rms_norm, sigmoid, silu};
use crate::chat::json;
use crate::flywheel;
use crate::gguf::GgufBuilder;
use crate::hybrid::{parse_tensor_split, parse_tensor_split_weights, BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode};
use crate::model::{LoadOptions, Model};
use crate::quant::dequantize_row;

#[derive(Clone, Debug)]
pub struct DistillConfig {
    pub model_path: PathBuf,
    pub flywheel_dir: PathBuf,
    pub out_path: PathBuf,
    pub steps: usize,
    pub lr: f32,
    pub l2_anchor: f32,
    pub margin: f32,
    pub max_records: usize,
    pub cpu_only: bool,
    pub force_write: bool,
    pub n_threads: usize,
    pub devices: Option<String>,
    pub multi_gpu: MultiGpuMode,
    pub tensor_split: Option<String>,
    pub vram_reserve_mb: u64,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            flywheel_dir: PathBuf::new(),
            out_path: PathBuf::from("mtp_patch.gguf"),
            steps: 60,
            lr: 5e-3,
            l2_anchor: 1e-2,
            margin: 0.5,
            max_records: 512,
            cpu_only: false,
            force_write: false,
            n_threads: 4,
            devices: None,
            multi_gpu: MultiGpuMode::Off,
            tensor_split: None,
            vram_reserve_mb: 256,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DistillReport {
    pub records_loaded: usize,
    pub samples_used: usize,
    pub train_count: usize,
    pub val_count: usize,
    pub train_loss_before: f64,
    pub train_loss_after: f64,
    pub val_loss_before: f64,
    pub val_loss_after: f64,
    pub val_win_before: f64,
    pub val_win_after: f64,
    pub promoted: bool,
    pub wrote_patch: bool,
    pub out_path: String,
    pub tensors_written: usize,
}

impl DistillReport {
    pub fn to_json(&self) -> String {
        let mut m = std::collections::BTreeMap::new();
        m.insert("records_loaded".to_string(), json::Val::Num(self.records_loaded as f64));
        m.insert("samples_used".to_string(), json::Val::Num(self.samples_used as f64));
        m.insert("train_count".to_string(), json::Val::Num(self.train_count as f64));
        m.insert("val_count".to_string(), json::Val::Num(self.val_count as f64));
        m.insert("train_loss_before".to_string(), json::Val::Num(self.train_loss_before));
        m.insert("train_loss_after".to_string(), json::Val::Num(self.train_loss_after));
        m.insert("val_loss_before".to_string(), json::Val::Num(self.val_loss_before));
        m.insert("val_loss_after".to_string(), json::Val::Num(self.val_loss_after));
        m.insert("val_win_before".to_string(), json::Val::Num(self.val_win_before));
        m.insert("val_win_after".to_string(), json::Val::Num(self.val_win_after));
        m.insert("promoted".to_string(), json::Val::Bool(self.promoted));
        m.insert("wrote_patch".to_string(), json::Val::Bool(self.wrote_patch));
        m.insert("out_path".to_string(), json::Val::Str(self.out_path.clone()));
        m.insert("tensors_written".to_string(), json::Val::Num(self.tensors_written as f64));
        json::Val::Obj(m).to_json()
    }
}

struct DistillSample {
    x_unit: Vec<f32>, // precomputed grouped unit RMSNorm of res_hc
    w_diff: Vec<f32>, // scaled (w_pos - w_neg) * logit_scale
}

fn compute_x_unit(res_hc: &[f32], d: usize, hc: usize, eps: f32) -> Vec<f32> {
    let mut x_unit = vec![0.0f32; d * hc];
    let ones_d = vec![1.0f32; d];
    for st in 0..hc {
        let src = &res_hc[st * d..(st + 1) * d];
        rms_norm(src, &ones_d, eps, &mut x_unit[st * d..(st + 1) * d]);
    }
    x_unit
}

struct HeadWeights {
    d: usize,
    hc: usize,
    eps: f32,
    norm_name: String,
    norm: Vec<f32>,
    norm0: Vec<f32>,
    norm_dims: Vec<usize>,
    down_name: Option<String>,
    down: Vec<f32>,
    down0: Vec<f32>,
    down_dims: Vec<usize>,
    up_name: Option<String>,
    up: Vec<f32>,
    up0: Vec<f32>,
    up_dims: Vec<usize>,
    lr_rows: usize,
    total_down_rows: usize,
}

struct AdamBuf {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamBuf {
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

fn load_tensor_f32(model: &Model, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
    let ti = model.gguf.tensors.get(name)?;
    let mut out = vec![0.0f32; ti.n_elements()];
    let raw = model.gguf.tensor_bytes(ti);
    let cols = ti.cols();
    let rows = ti.n_elements() / cols.max(1);
    let rb = ti.qtype.row_bytes(cols);
    for r in 0..rows {
        dequantize_row(ti.qtype, &raw[r * rb..(r + 1) * rb], &mut out[r * cols..(r + 1) * cols]);
    }
    Some((ti.dims.clone(), out))
}

#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

struct ForwardScratch {
    xn: Vec<f32>,
    pre_act: Vec<f32>,
    lo_act: Vec<f32>,
    gate: Vec<f32>,
    final_x: Vec<f32>,
    d_fx: Vec<f32>,
    d_xn: Vec<f32>,
    d_gate_pre: Vec<f32>,
    d_lo: Vec<f32>,
}

impl ForwardScratch {
    fn new(hw: &HeadWeights) -> Self {
        let n = hw.d * hw.hc;
        let has_hc_proj = hw.down_name.is_some() && hw.up_name.is_some() && hw.lr_rows > 0;
        let lr = if has_hc_proj { hw.lr_rows } else { 0 };
        Self {
            xn: vec![0.0f32; n],
            pre_act: vec![0.0f32; lr],
            lo_act: vec![0.0f32; lr],
            gate: vec![0.0f32; if has_hc_proj { n } else { 0 }],
            final_x: vec![0.0f32; hw.d],
            d_fx: vec![0.0f32; hw.d],
            d_xn: vec![0.0f32; n],
            d_gate_pre: vec![0.0f32; if has_hc_proj { n } else { 0 }],
            d_lo: vec![0.0f32; lr],
        }
    }
}

fn forward_sample_diff_scratch(hw: &HeadWeights, s: &DistillSample, sc: &mut ForwardScratch) -> f32 {
    let d = hw.d;
    let hc = hw.hc;
    let n = d * hc;
    let inv_hc = 1.0f32 / (hc as f32);

    if hw.norm.len() == n {
        for i in 0..n {
            sc.xn[i] = s.x_unit[i] * hw.norm[i];
        }
    } else if hw.norm.len() == d {
        for st in 0..hc {
            let off = st * d;
            for i in 0..d {
                sc.xn[off + i] = s.x_unit[off + i] * hw.norm[i];
            }
        }
    } else {
        sc.xn.copy_from_slice(&s.x_unit);
    }

    sc.final_x.fill(0.0);
    if hw.down_name.is_some() && hw.up_name.is_some() && hw.lr_rows > 0 {
        let lr = hw.lr_rows;
        for k in 0..lr {
            let row = &hw.down[k * n..(k + 1) * n];
            let mut acc = 0.0f32;
            for j in 0..n {
                acc += row[j] * sc.xn[j];
            }
            let pv = acc * inv_hc;
            sc.pre_act[k] = pv;
            sc.lo_act[k] = silu(pv);
        }
        for j in 0..n {
            let row = &hw.up[j * lr..(j + 1) * lr];
            let mut acc = 0.0f32;
            for k in 0..lr {
                acc += row[k] * sc.lo_act[k];
            }
            sc.gate[j] = sigmoid(acc);
        }
        for st in 0..hc {
            let off = st * d;
            for i in 0..d {
                let idx = off + i;
                sc.final_x[i] += sc.xn[idx] * sc.gate[idx] * inv_hc;
            }
        }
    } else {
        for st in 0..hc {
            let off = st * d;
            for i in 0..d {
                sc.final_x[i] += sc.xn[off + i] * inv_hc;
            }
        }
    }
    let mut diff = 0.0f32;
    for i in 0..d {
        diff += sc.final_x[i] * s.w_diff[i];
    }
    diff
}

#[cfg(test)]
fn forward_sample_diff(hw: &HeadWeights, s: &DistillSample) -> f32 {
    let mut sc = ForwardScratch::new(hw);
    forward_sample_diff_scratch(hw, s, &mut sc)
}

fn eval_chunk(hw: &HeadWeights, samples: &[DistillSample], margin: f32) -> (f64, usize) {
    let mut sc = ForwardScratch::new(hw);
    let mut loss_sum = 0.0f64;
    let mut wins = 0usize;
    for s in samples {
        let diff = forward_sample_diff_scratch(hw, s, &mut sc);
        let delta = (margin - diff) as f64;
        loss_sum += softplus_f64(delta);
        if diff > 0.0 {
            wins += 1;
        }
    }
    (loss_sum, wins)
}

fn eval_split(hw: &HeadWeights, samples: &[DistillSample], margin: f32, n_threads: usize) -> (f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let (loss_sum, wins) = if n_threads > 1 && samples.len() >= 32 {
        let nt = n_threads.min(samples.len());
        let chunk_sz = (samples.len() + nt - 1) / nt;
        let parts: Vec<(f64, usize)> = std::thread::scope(|scope| {
            let hs: Vec<_> = samples
                .chunks(chunk_sz)
                .map(|ch| scope.spawn(move || eval_chunk(hw, ch, margin)))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut ls = 0.0f64;
        let mut ws = 0usize;
        for (l, w) in parts {
            ls += l;
            ws += w;
        }
        (ls, ws)
    } else {
        eval_chunk(hw, samples, margin)
    };
    let denom = samples.len() as f64;
    (loss_sum / denom, wins as f64 / denom)
}

fn sample_grad_chunk(
    hw: &HeadWeights,
    chunk: &[DistillSample],
    margin: f32,
    inv_bs: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let d = hw.d;
    let hc = hw.hc;
    let n = d * hc;
    let inv_hc = 1.0f32 / (hc as f32);
    let has_hc_proj = hw.down_name.is_some() && hw.up_name.is_some() && hw.lr_rows > 0;
    let lr = hw.lr_rows;
    let mut g_norm = vec![0.0f32; hw.norm.len()];
    let mut g_down = vec![0.0f32; hw.down.len()];
    let mut g_up = vec![0.0f32; hw.up.len()];
    let mut sc = ForwardScratch::new(hw);

    for s in chunk {
        let diff = forward_sample_diff_scratch(hw, s, &mut sc);
        let delta = margin - diff;
        let coeff = -sigmoid(delta) * inv_bs;
        for i in 0..d {
            sc.d_fx[i] = coeff * s.w_diff[i];
        }
        sc.d_xn.fill(0.0);
        if has_hc_proj {
            for st in 0..hc {
                let off = st * d;
                for i in 0..d {
                    let idx = off + i;
                    let df = sc.d_fx[i] * inv_hc;
                    let g = sc.gate[idx];
                    sc.d_xn[idx] += df * g;
                    let dg = df * sc.xn[idx];
                    sc.d_gate_pre[idx] = dg * g * (1.0 - g);
                }
            }
            sc.d_lo.fill(0.0);
            for j in 0..n {
                let dgp = sc.d_gate_pre[j];
                let u_row = &hw.up[j * lr..(j + 1) * lr];
                let gu_row = &mut g_up[j * lr..(j + 1) * lr];
                for k in 0..lr {
                    gu_row[k] += dgp * sc.lo_act[k];
                    sc.d_lo[k] += dgp * u_row[k];
                }
            }
            for k in 0..lr {
                let pv = sc.pre_act[k];
                let sg = sigmoid(pv);
                let d_silu = sg * (1.0 + pv * (1.0 - sg));
                let d_pre = sc.d_lo[k] * d_silu * inv_hc;
                let w_row = &hw.down[k * n..(k + 1) * n];
                let gd_row = &mut g_down[k * n..(k + 1) * n];
                for j in 0..n {
                    gd_row[j] += d_pre * sc.xn[j];
                    sc.d_xn[j] += d_pre * w_row[j];
                }
            }
        } else {
            for st in 0..hc {
                let off = st * d;
                for i in 0..d {
                    sc.d_xn[off + i] = sc.d_fx[i] * inv_hc;
                }
            }
        }
        if hw.norm.len() == n {
            for i in 0..n {
                g_norm[i] += sc.d_xn[i] * s.x_unit[i];
            }
        } else if hw.norm.len() == d {
            for st in 0..hc {
                let off = st * d;
                for i in 0..d {
                    g_norm[i] += sc.d_xn[off + i] * s.x_unit[off + i];
                }
            }
        }
    }
    (g_norm, g_down, g_up)
}

fn l2_anchor_grad(w: &[f32], w0: &[f32], g: &mut [f32], l2: f32) {
    if l2 <= 0.0 || w.is_empty() {
        return;
    }
    let scale = l2 / (w.len() as f32);
    for i in 0..w.len() {
        g[i] += scale * (w[i] - w0[i]);
    }
}

pub fn run_distill(cfg: &DistillConfig) -> Result<DistillReport, String> {
    if !cfg.model_path.is_file() {
        return Err(format!("model not found: {}", cfg.model_path.display()));
    }
    let stratified = flywheel::read_hardneg_records_stratified(&cfg.flywheel_dir, cfg.max_records, 8)?;
    let records = if stratified.len() >= 4 {
        stratified
    } else {
        flywheel::read_hardneg_records(&cfg.flywheel_dir, cfg.max_records)?
    };
    let records_loaded = records.len();
    let usable: Vec<&flywheel::HardnegRecord> = records
        .iter()
        .filter(|r| {
            let acc = r.accepted as usize;
            !r.ctx_tail.is_empty()
                && acc < r.drafts.len()
                && acc < r.verified.len()
                && r.drafts[acc] != r.verified[acc]
        })
        .collect();
    if usable.is_empty() {
        return Err(format!(
            "no usable mismatch records in {} (loaded {})",
            cfg.flywheel_dir.display(),
            records_loaded
        ));
    }

    let mut engine = if cfg.cpu_only {
        HybridEngine::init(BackendChoice::Cpu, None, cfg.n_threads.max(1), None)
    } else {
        let dev_spec = cfg
            .devices
            .as_deref()
            .and_then(DeviceSpec::parse)
            .unwrap_or(DeviceSpec::Auto);
        let ts_opt = cfg.tensor_split.as_deref().and_then(parse_tensor_split);
        let ts_weights = cfg.tensor_split.as_deref().and_then(parse_tensor_split_weights);
        let mut eng = HybridEngine::init_multi(
            BackendChoice::Auto,
            dev_spec,
            cfg.multi_gpu,
            ts_opt,
            cfg.n_threads.max(1),
            None,
        );
        if let Some(ws) = ts_weights {
            eng.stage_splits = ws;
            eng.explicit_tensor_split = true;
        }
        eng
    };
    let mut opts = LoadOptions::default();
    let max_ctx_len = usable.iter().map(|r| r.ctx_tail.len() + r.accepted as usize + 8).max().unwrap_or(64);
    opts.n_ctx = max_ctx_len.max(64).next_power_of_two();
    opts.n_slots = 1;
    opts.vram_reserve_mb = cfg.vram_reserve_mb;
    let _ = &mut engine;
    let model = Model::load(&cfg.model_path, engine, opts, None)?;
    if model.cfg.n_nextn_layers == 0 {
        return Err("base model has no MTP nextn layers (n_nextn_layers == 0)".to_string());
    }
    let d = model.cfg.n_embd;
    let hc = model.cfg.hc_count;
    let n = d * hc;
    let mtp_l = model.cfg.n_layers;
    let pre = format!("blk.{}.nextn", mtp_l);

    let norm_name = format!("{}.hc_head_norm.weight", pre);
    let Some((norm_dims, norm0)) = load_tensor_f32(&model, &norm_name) else {
        return Err(format!("missing tensor {}", norm_name));
    };
    let down_cand = format!("{}.hc_head_down.weight", pre);
    let up_cand = format!("{}.hc_head_up.weight", pre);
    let (down_name, down_dims, down0, up_name, up_dims, up0, lr_rows, total_down_rows) =
        match (load_tensor_f32(&model, &down_cand), load_tensor_f32(&model, &up_cand)) {
            (Some((dd, dv)), Some((ud, uv))) if dd.len() == 2 && ud.len() == 2 && dd[0] == n && ud[1] == n => {
                let tot_r = dd[1];
                let lr = ud[0].min(tot_r);
                (Some(down_cand), dd, dv, Some(up_cand), ud, uv, lr, tot_r)
            }
            _ => (None, Vec::new(), Vec::new(), None, Vec::new(), Vec::new(), 0, 0),
        };
    let mut hw = HeadWeights {
        d,
        hc,
        eps: model.cfg.rms_eps,
        norm_name,
        norm: norm0.clone(),
        norm0,
        norm_dims,
        down_name,
        down: down0.clone(),
        down0,
        down_dims,
        up_name,
        up: up0.clone(),
        up0,
        up_dims,
        lr_rows,
        total_down_rows,
    };

    let mut pool = model.new_kv_pool();
    let mut samples: Vec<DistillSample> = Vec::with_capacity(usable.len());
    let mut w_pos = vec![0.0f32; d];
    let mut w_neg = vec![0.0f32; d];
    let lscale = model.cfg.logit_scale;

    for r in usable {
        let acc = r.accepted as usize;
        let pos_tok = r.verified[acc];
        let neg_tok = r.drafts[acc];
        if pos_tok as usize >= model.cfg.vocab_size || neg_tok as usize >= model.cfg.vocab_size {
            continue;
        }
        // Build exact context right before the mismatched draft position.
        let mut ctx = r.ctx_tail.clone();
        let step_tok = if acc == 0 {
            r.cur_tok
        } else {
            ctx.push(r.cur_tok);
            for &t in &r.drafts[..acc - 1] {
                ctx.push(t);
            }
            r.drafts[acc - 1]
        };
        if step_tok as usize >= model.cfg.vocab_size || ctx.iter().any(|&t| t as usize >= model.cfg.vocab_size) {
            continue;
        }
        let Ok(res_hc) = model.extract_mtp_post_block_res_hc(&mut pool.slots[0], &ctx, step_tok) else {
            continue;
        };
        if !model.dequant_output_row(pos_tok, &mut w_pos) || !model.dequant_output_row(neg_tok, &mut w_neg) {
            continue;
        }
        let x_unit = compute_x_unit(&res_hc, d, hc, hw.eps);
        let w_diff: Vec<f32> = w_pos.iter().zip(w_neg.iter()).map(|(&p, &g)| (p - g) * lscale).collect();
        samples.push(DistillSample { x_unit, w_diff });
    }

    if samples.is_empty() {
        return Err("no valid feature samples extracted from hard-negative records".to_string());
    }
    // Deterministic 80/20 split (if >= 2 samples, hold out at least 1 for validation).
    let val_count = if samples.len() >= 2 {
        (samples.len() / 5).max(1)
    } else {
        0
    };
    let train_count = samples.len() - val_count;
    let (train_set, val_set) = samples.split_at(train_count);
    let eval_val = if val_set.is_empty() { train_set } else { val_set };
    let nt = cfg.n_threads.max(1);

    let (train_loss_before, _) = eval_split(&hw, train_set, cfg.margin, nt);
    let (val_loss_before, val_win_before) = eval_split(&hw, eval_val, cfg.margin, nt);

    let mut adam_norm = AdamBuf::new(hw.norm.len());
    let mut adam_down = AdamBuf::new(hw.down.len());
    let mut adam_up = AdamBuf::new(hw.up.len());
    let inv_bs = 1.0f32 / (train_set.len().max(1) as f32);
    let total_steps = cfg.steps.max(1);
    let mut best_val_loss = val_loss_before;
    let mut best_val_win = val_win_before;
    let mut best_norm = hw.norm.clone();
    let mut best_down = hw.down.clone();
    let mut best_up = hw.up.clone();
    let has_hc_proj = hw.down_name.is_some() && hw.up_name.is_some() && hw.lr_rows > 0;

    for step in 1..=total_steps {
        let progress = (step - 1) as f32 / total_steps as f32;
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        let step_lr = cfg.lr * (0.1 + 0.9 * cosine);
        let (mut g_norm, mut g_down, mut g_up) = if nt > 1 && train_set.len() >= 16 {
            let eff_nt = nt.min(train_set.len());
            let chunk_sz = (train_set.len() + eff_nt - 1) / eff_nt;
            let hw_ref = &hw;
            let margin = cfg.margin;
            let parts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = std::thread::scope(|scope| {
                let hs: Vec<_> = train_set
                    .chunks(chunk_sz)
                    .map(|ch| scope.spawn(move || sample_grad_chunk(hw_ref, ch, margin, inv_bs)))
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut gn = vec![0.0f32; hw.norm.len()];
            let mut gd = vec![0.0f32; hw.down.len()];
            let mut gu = vec![0.0f32; hw.up.len()];
            for (pn, pd, pu) in parts {
                for (a, b) in gn.iter_mut().zip(pn.iter()) { *a += *b; }
                for (a, b) in gd.iter_mut().zip(pd.iter()) { *a += *b; }
                for (a, b) in gu.iter_mut().zip(pu.iter()) { *a += *b; }
            }
            (gn, gd, gu)
        } else {
            sample_grad_chunk(&hw, train_set, cfg.margin, inv_bs)
        };
        l2_anchor_grad(&hw.norm, &hw.norm0, &mut g_norm, cfg.l2_anchor);
        adam_norm.step(&mut hw.norm, &g_norm, step_lr, step);
        if has_hc_proj {
            // Only anchor/update rows 0..lr_rows (preserve optional inject rows if total_down_rows > lr_rows).
            let active_down = hw.lr_rows * n;
            l2_anchor_grad(&hw.down[..active_down], &hw.down0[..active_down], &mut g_down[..active_down], cfg.l2_anchor);
            if hw.total_down_rows > hw.lr_rows {
                for v in &mut g_down[active_down..] {
                    *v = 0.0;
                }
            }
            adam_down.step(&mut hw.down, &g_down, step_lr, step);
            l2_anchor_grad(&hw.up, &hw.up0, &mut g_up, cfg.l2_anchor);
            adam_up.step(&mut hw.up, &g_up, step_lr, step);
        }
        // Snapshot best held-out validation checkpoint so extra steps never degrade generalization.
        let (vl, vw) = eval_split(&hw, eval_val, cfg.margin, nt);
        if (vl < best_val_loss - 1e-7 && vw >= val_win_before)
            || ((vl - best_val_loss).abs() <= 1e-7 && vw > best_val_win)
        {
            best_val_loss = vl;
            best_val_win = vw;
            best_norm = hw.norm.clone();
            best_down = hw.down.clone();
            best_up = hw.up.clone();
        }
    }
    hw.norm = best_norm;
    hw.down = best_down;
    hw.up = best_up;

    let (train_loss_after, _) = eval_split(&hw, train_set, cfg.margin, nt);
    let (val_loss_after, val_win_after) = eval_split(&hw, eval_val, cfg.margin, nt);
    let promoted = val_loss_after < val_loss_before && val_win_after >= val_win_before;

    let mut wrote_patch = false;
    let mut tensors_written = 0usize;
    if promoted || cfg.force_write {
        let mut b = GgufBuilder::new()
            .kv_str("general.architecture", &model.cfg.arch_str)
            .kv_str("general.type", "mtp_patch")
            .kv_str("ferrum.patch_kind", "mtp_patch")
            .kv_bool("ferrum.mtp_patch.promoted", promoted)
            .kv_u64("ferrum.mtp_patch.records_used", samples.len() as u64)
            .kv_f32("ferrum.mtp_patch.val_loss_before", val_loss_before as f32)
            .kv_f32("ferrum.mtp_patch.val_loss_after", val_loss_after as f32)
            .kv_f32("ferrum.mtp_patch.val_win_before", val_win_before as f32)
            .kv_f32("ferrum.mtp_patch.val_win_after", val_win_after as f32)
            .tensor_f32(&hw.norm_name, hw.norm_dims.clone(), &hw.norm);
        tensors_written += 1;
        if let Some(ref dn) = hw.down_name {
            b = b.tensor_f32(dn, hw.down_dims.clone(), &hw.down);
            tensors_written += 1;
        }
        if let Some(ref un) = hw.up_name {
            b = b.tensor_f32(un, hw.up_dims.clone(), &hw.up);
            tensors_written += 1;
        }
        if let Some(parent) = cfg.out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&cfg.out_path, b.build())
            .map_err(|e| format!("write {}: {}", cfg.out_path.display(), e))?;
        wrote_patch = true;
    }

    Ok(DistillReport {
        records_loaded,
        samples_used: samples.len(),
        train_count,
        val_count,
        train_loss_before,
        train_loss_after,
        val_loss_before,
        val_loss_after,
        val_win_before,
        val_win_after,
        promoted,
        wrote_patch,
        out_path: cfg.out_path.to_string_lossy().into_owned(),
        tensors_written,
    })
}

pub fn run_cli(args: &[String]) -> i32 {
    let mut cfg = DistillConfig::default();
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
            "--flywheel-dir" | "--dir" => cfg.flywheel_dir = PathBuf::from(next(&mut i)),
            "-o" | "--out" => cfg.out_path = PathBuf::from(next(&mut i)),
            "--steps" => cfg.steps = next(&mut i).parse().unwrap_or(cfg.steps).max(1),
            "--lr" => cfg.lr = next(&mut i).parse().unwrap_or(cfg.lr),
            "--l2-anchor" => cfg.l2_anchor = next(&mut i).parse().unwrap_or(cfg.l2_anchor),
            "--margin" => cfg.margin = next(&mut i).parse().unwrap_or(cfg.margin),
            "--max-records" => cfg.max_records = next(&mut i).parse().unwrap_or(cfg.max_records),
            "-t" | "--threads" => cfg.n_threads = next(&mut i).parse().unwrap_or(cfg.n_threads).max(1),
            "--devices" => cfg.devices = Some(next(&mut i)),
            "--multi-gpu" => cfg.multi_gpu = MultiGpuMode::parse(&next(&mut i)),
            "--tensor-split" => cfg.tensor_split = Some(next(&mut i)),
            "--vram-reserve-mb" => cfg.vram_reserve_mb = next(&mut i).parse().unwrap_or(cfg.vram_reserve_mb),
            "--cpu" | "--cpu-only" => cfg.cpu_only = true,
            "--force" | "--force-write" => cfg.force_write = true,
            "-h" | "--help" => {
                println!(
                    "Usage: ferrum mtp-distill -m <base.gguf> --flywheel-dir <dir> -o <patch.gguf> \
                     [--steps N] [--lr F] [--max-records M] [--l2-anchor F] [--margin F] \
                     [--devices CSV] [--multi-gpu auto|tp|pp|off] [--tensor-split A,B] [--vram-reserve-mb N] [--cpu|--cpu-only] [--force]"
                );
                return 0;
            }
            _ => {}
        }
        i += 1;
    }
    if cfg.model_path.as_os_str().is_empty() || cfg.flywheel_dir.as_os_str().is_empty() {
        eprintln!("Usage: ferrum mtp-distill -m <base.gguf> --flywheel-dir <dir> -o <patch.gguf>");
        return 2;
    }
    match run_distill(&cfg) {
        Ok(rep) => {
            println!("{}", rep.to_json());
            0
        }
        Err(e) => {
            eprintln!("ferrum mtp-distill error: {}", e);
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufValue;

    fn build_mini_qwen4_with_mtp_gguf(embd: usize, vocab: usize, hc: usize, lr: usize) -> Vec<u8> {
        let ff = 32usize;
        let n_exp = 4usize;
        let mut rng = 0x55aa_1234u32;
        let mut rf = |scale: f32| -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * scale
        };
        let ones = vec![1.0f32; embd];
        let ones_hc = vec![1.0f32; embd * hc];
        let ones_hd = vec![1.0f32; 16];
        let tok_emb: Vec<f32> = (0..vocab * embd).map(|_| rf(0.25)).collect();
        let di_w: Vec<f32> = (0..embd * hc * (lr + hc)).map(|_| rf(0.1)).collect();
        let out_hc_d: Vec<f32> = (0..embd * hc * lr).map(|_| rf(0.1)).collect();
        let up_w: Vec<f32> = (0..lr * embd * hc).map(|_| rf(0.1)).collect();
        let q_w: Vec<f32> = (0..embd * embd).map(|_| rf(0.08)).collect();
        let kv_w: Vec<f32> = (0..embd * 32).map(|_| rf(0.08)).collect();
        let eh_w: Vec<f32> = (0..(embd * 2) * embd).map(|_| rf(0.08)).collect();
        let router_w: Vec<f32> = (0..embd * n_exp).map(|_| rf(0.08)).collect();
        let exps_w: Vec<f32> = (0..embd * ff * n_exp).map(|_| rf(0.08)).collect();
        let tokens: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("t{}", i))).collect();

        GgufBuilder::new()
            .kv_str("general.architecture", "qwen4exp")
            .kv_str("general.name", "mini-qwen4-mtp-distill")
            .kv_u32("qwen4exp.embedding_length", embd as u32)
            .kv_u32("qwen4exp.block_count", 2)
            .kv_u32("qwen4exp.nextn_predict_layers", 1)
            .kv_u32("qwen4exp.full_attention_interval", 1)
            .kv_arr("qwen4exp.attention.recurrent_layers", vec![GgufValue::Bool(false)])
            .kv_u32("qwen4exp.hyper_connection.count", hc as u32)
            .kv_u32("qwen4exp.hyper_connection.low_rank", lr as u32)
            .kv_u32("qwen4exp.attention.head_count", 4)
            .kv_u32("qwen4exp.attention.head_count_kv", 2)
            .kv_u32("qwen4exp.attention.key_length", 16)
            .kv_u32("qwen4exp.expert_count", n_exp as u32)
            .kv_u32("qwen4exp.expert_used_count", 2)
            .kv_u32("qwen4exp.expert_feed_forward_length", ff as u32)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .kv_u32("tokenizer.ggml.eos_token_id", 0)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &tok_emb)
            // Layer 0 (full attention + MoE)
            .tensor_f32("blk.0.hc_attn_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.hc_attn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
            .tensor_f32("blk.0.hc_attn_up.weight", vec![lr, embd * hc], &up_w)
            .tensor_f32("blk.0.attn_q.weight", vec![embd, embd], &q_w)
            .tensor_f32("blk.0.attn_k.weight", vec![embd, 32], &kv_w)
            .tensor_f32("blk.0.attn_v.weight", vec![embd, 32], &kv_w)
            .tensor_f32("blk.0.attn_output.weight", vec![embd, embd], &q_w)
            .tensor_f32("blk.0.attn_q_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.0.attn_k_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.0.hc_ffn_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.0.hc_ffn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
            .tensor_f32("blk.0.hc_ffn_up.weight", vec![lr, embd * hc], &up_w)
            .tensor_f32("blk.0.ffn_gate_inp.weight", vec![embd, n_exp], &router_w)
            .tensor_f32("blk.0.ffn_gate_exps.weight", vec![embd, ff, n_exp], &exps_w)
            .tensor_f32("blk.0.ffn_up_exps.weight", vec![embd, ff, n_exp], &exps_w)
            .tensor_f32("blk.0.ffn_down_exps.weight", vec![ff, embd, n_exp], &exps_w)
            // MTP layer blk.1
            .tensor_f32("blk.1.nextn.enorm.weight", vec![embd], &ones)
            .tensor_f32("blk.1.nextn.hnorm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.1.nextn.eh_proj.weight", vec![embd * 2, embd], &eh_w)
            .tensor_f32("blk.1.hc_attn_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.1.hc_attn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
            .tensor_f32("blk.1.hc_attn_up.weight", vec![lr, embd * hc], &up_w)
            .tensor_f32("blk.1.attn_q.weight", vec![embd, embd], &q_w)
            .tensor_f32("blk.1.attn_k.weight", vec![embd, 32], &kv_w)
            .tensor_f32("blk.1.attn_v.weight", vec![embd, 32], &kv_w)
            .tensor_f32("blk.1.attn_output.weight", vec![embd, embd], &q_w)
            .tensor_f32("blk.1.attn_q_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.1.attn_k_norm.weight", vec![16], &ones_hd)
            .tensor_f32("blk.1.hc_ffn_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.1.hc_ffn_down_inject.weight", vec![embd * hc, lr + hc], &di_w)
            .tensor_f32("blk.1.hc_ffn_up.weight", vec![lr, embd * hc], &up_w)
            .tensor_f32("blk.1.ffn_gate_inp.weight", vec![embd, n_exp], &router_w)
            .tensor_f32("blk.1.ffn_gate_exps.weight", vec![embd, ff, n_exp], &exps_w)
            .tensor_f32("blk.1.ffn_up_exps.weight", vec![embd, ff, n_exp], &exps_w)
            .tensor_f32("blk.1.ffn_down_exps.weight", vec![ff, embd, n_exp], &exps_w)
            .tensor_f32("blk.1.nextn.hc_head_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("blk.1.nextn.hc_head_down.weight", vec![embd * hc, lr], &out_hc_d)
            .tensor_f32("blk.1.nextn.hc_head_up.weight", vec![lr, embd * hc], &up_w)
            .tensor_f32("output_hc_norm.weight", vec![embd * hc], &ones_hc)
            .tensor_f32("output_hc_down.weight", vec![embd * hc, lr], &out_hc_d)
            .tensor_f32("output_hc_up.weight", vec![lr, embd * hc], &up_w)
            .build()
    }

    #[test]
    fn v019_mtp_distill_and_overlay_patch_end_to_end() {
        let dir = std::env::temp_dir().join(format!("ferrum_v019_distill_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let base_path = dir.join("mini_base.gguf");
        let fw_dir = dir.join("fw");
        let patch_path = dir.join("mtp_patch.gguf");
        std::fs::write(&base_path, build_mini_qwen4_with_mtp_gguf(64, 16, 2, 16)).unwrap();

        // Measure what base MTP head currently drafts on a fixed context.
        let mut opts = LoadOptions::default();
        opts.n_ctx = 128;
        opts.n_slots = 1;
        let base_m = Model::load(&base_path, HybridEngine::init(BackendChoice::Cpu, None, 2, None), opts.clone(), None).unwrap();
        let mut pool = base_m.new_kv_pool();
        let ctx = vec![1u32, 2, 3, 4];
        let cur_tok = 5u32;
        let _ = base_m.eval_tokens_prefill(&mut pool.slots[0], &ctx, false, true);
        let neg_tok = base_m.draft_mtp_token(&mut pool.slots[0], cur_tok, ctx.len()).expect("base draft");
        // Choose the closest competing token (#2 logit) as pos_tok so pairwise margin
        // distillation cleanly flips the top-1 argmax draft from neg_tok to pos_tok.
        let res_hc_base = base_m.extract_mtp_post_block_res_hc(&mut pool.slots[0], &ctx, cur_tok).unwrap();
        let (n_dims, n_w) = load_tensor_f32(&base_m, "blk.1.nextn.hc_head_norm.weight").unwrap();
        let (d_dims, d_w) = load_tensor_f32(&base_m, "blk.1.nextn.hc_head_down.weight").unwrap();
        let (u_dims, u_w) = load_tensor_f32(&base_m, "blk.1.nextn.hc_head_up.weight").unwrap();
        let hw_probe = HeadWeights {
            d: 64, hc: 2, eps: base_m.cfg.rms_eps,
            norm_name: "blk.1.nextn.hc_head_norm.weight".into(), norm: n_w.clone(), norm0: n_w, norm_dims: n_dims,
            down_name: Some("blk.1.nextn.hc_head_down.weight".into()), down: d_w.clone(), down0: d_w, down_dims: d_dims.clone(),
            up_name: Some("blk.1.nextn.hc_head_up.weight".into()), up: u_w.clone(), up0: u_w, up_dims: u_dims.clone(),
            lr_rows: u_dims[0], total_down_rows: d_dims[1],
        };
        let mut neg_row = vec![0.0f32; 64];
        assert!(base_m.dequant_output_row(neg_tok, &mut neg_row));
        let mut best_cand = (neg_tok + 1) % 16;
        let mut best_diff = f32::NEG_INFINITY;
        let x_unit_base = compute_x_unit(&res_hc_base, 64, 2, base_m.cfg.rms_eps);
        for cand in 0..16u32 {
            if cand == neg_tok { continue; }
            let mut c_row = vec![0.0f32; 64];
            assert!(base_m.dequant_output_row(cand, &mut c_row));
            let w_diff: Vec<f32> = c_row.iter().zip(neg_row.iter()).map(|(&p, &g)| (p - g) * base_m.cfg.logit_scale).collect();
            let diff = forward_sample_diff(&hw_probe, &DistillSample { x_unit: x_unit_base.clone(), w_diff });
            if diff > best_diff {
                best_diff = diff;
                best_cand = cand;
            }
        }
        let pos_tok = best_cand;
        assert_ne!(pos_tok, neg_tok);

        // Emit 8 synthetic FRMF hard-negative records teaching pos_tok over neg_tok.
        let fw = flywheel::FlywheelCollector::start(flywheel::FlywheelConfig {
            dir: fw_dir.clone(),
            max_mb: 8,
            vocab_size: 16,
        }).unwrap();
        for _ in 0..8 {
            fw.try_record_spec_mismatch(ctx.clone(), cur_tok, vec![neg_tok], vec![pos_tok], 0, 0.1, 0.0);
        }
        fw.flush();
        drop(fw);

        let rep = run_distill(&DistillConfig {
            model_path: base_path.clone(),
            flywheel_dir: fw_dir,
            out_path: patch_path.clone(),
            steps: 80,
            lr: 2e-2,
            l2_anchor: 1e-3,
            margin: 1.0,
            max_records: 64,
            cpu_only: true,
            force_write: false,
            n_threads: 2,
            ..Default::default()
        }).unwrap();
        assert!(rep.samples_used == 8, "samples={}", rep.samples_used);
        assert!(rep.val_loss_after < rep.val_loss_before, "val loss did not drop: {:?}", rep);
        assert!(rep.promoted && rep.wrote_patch, "expected promotion: {:?}", rep);
        assert_eq!(rep.tensors_written, 3);

        // Hot-overlay patch via opts.mtp_patch_path and verify draft flips to pos_tok!
        let mut p_opts = opts.clone();
        p_opts.mtp_patch_path = Some(patch_path.clone());
        let patched_m = Model::load(&base_path, HybridEngine::init(BackendChoice::Cpu, None, 2, None), p_opts, None).unwrap();
        let mut ppool = patched_m.new_kv_pool();
        let _ = patched_m.eval_tokens_prefill(&mut ppool.slots[0], &ctx, false, true);
        let new_draft = patched_m.draft_mtp_token(&mut ppool.slots[0], cur_tok, ctx.len()).expect("patched draft");
        assert_eq!(new_draft, pos_tok, "expected distilled draft {} (was {}), got {}", pos_tok, neg_tok, new_draft);

        // Also verify auto-detection via -md (draft_model_path)!
        let mut md_opts = opts;
        md_opts.draft_model_path = Some(patch_path);
        let md_m = Model::load(&base_path, HybridEngine::init(BackendChoice::Cpu, None, 2, None), md_opts, None).unwrap();
        let mut mpool = md_m.new_kv_pool();
        let _ = md_m.eval_tokens_prefill(&mut mpool.slots[0], &ctx, false, true);
        let md_draft = md_m.draft_mtp_token(&mut mpool.slots[0], cur_tok, ctx.len()).expect("md draft");
        assert_eq!(md_draft, pos_tok);
        assert_eq!(md_m.opts.spec_type, crate::model::SpecType::DraftMtp);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
