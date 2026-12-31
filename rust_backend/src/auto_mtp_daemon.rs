//! Pure decision logic for the live auto-MTP daemon (`serve --auto-mtp`).
//!
//! Kept free of GPU/server types so the promotion gate, persisted state,
//! capture sample pairing and self-play scheduling can be unit-tested on
//! CPU-only machines. The wiring lives in `server.rs` (daemon loop) and
//! `model.rs` (tap capture); this module only decides.

use std::path::{Path, PathBuf};

use crate::tiered_store::{FrmtSample, FRMT_TOP_K};

/// Flag bit on `FrmtSample.flags`: teacher distribution came from a GPU
/// TopK row without an exact full-vocab `tail_lse` (`-1e9`). The trainer
/// reconstructs a bounded Zipfian tail log-mass from the Top-32 boundary
/// slope so all 64 negative tail samples remain active (see `subspace_kl_and_grad`).
pub const FRMT_FLAG_NO_TAIL: u16 = 1;

// ---------------------------------------------------------------------------
// Persisted daemon state (incumbent / train seed / candidate separation)
// ---------------------------------------------------------------------------

/// State persisted in `<auto_mtp_dir>/auto_mtp_state.txt` (key=value lines,
/// written via tmp+rename). This is the *only* source the loader trusts for
/// auto-mounting a sidecar at startup: a candidate that has not passed the
/// promotion gate is never recorded as `incumbent_path`, so a restart can
/// never resurrect an untrained or rejected sidecar.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AutoMtpPersisted {
    pub generation: u64,
    /// Gate-passed sidecar currently allowed to serve live traffic.
    pub incumbent_path: Option<PathBuf>,
    /// Latest KL/tau-accepted weights the trainer continues from. May be
    /// ahead of the incumbent (speed-rejected candidates still advance it).
    pub train_seed_path: Option<PathBuf>,
    pub best_val_kl: f32,
    pub best_tau_sim: f32,
    pub promotions: u64,
    pub rejections: u64,
}

impl AutoMtpPersisted {
    pub fn state_path(work_dir: &Path) -> PathBuf {
        work_dir.join("auto_mtp_state.txt")
    }

    pub fn load(work_dir: &Path) -> Option<Self> {
        let text = std::fs::read_to_string(Self::state_path(work_dir)).ok()?;
        let mut st = AutoMtpPersisted {
            best_val_kl: f32::INFINITY,
            ..Default::default()
        };
        for line in text.lines() {
            let Some((k, v)) = line.split_once('=') else { continue };
            let v = v.trim();
            match k.trim() {
                "generation" => st.generation = v.parse().unwrap_or(0),
                "incumbent_path" if !v.is_empty() => st.incumbent_path = Some(PathBuf::from(v)),
                "train_seed_path" if !v.is_empty() => st.train_seed_path = Some(PathBuf::from(v)),
                "best_val_kl" => st.best_val_kl = v.parse().unwrap_or(f32::INFINITY),
                "best_tau_sim" => st.best_tau_sim = v.parse().unwrap_or(0.0),
                "promotions" => st.promotions = v.parse().unwrap_or(0),
                "rejections" => st.rejections = v.parse().unwrap_or(0),
                _ => {}
            }
        }
        // A recorded incumbent whose file vanished must not be mounted.
        if let Some(p) = &st.incumbent_path {
            if !p.is_file() {
                st.incumbent_path = None;
            }
        }
        if let Some(p) = &st.train_seed_path {
            if !p.is_file() {
                st.train_seed_path = None;
            }
        }
        Some(st)
    }

    pub fn save(&self, work_dir: &Path) -> Result<(), String> {
        let _ = std::fs::create_dir_all(work_dir);
        let body = format!(
            "generation={}\nincumbent_path={}\ntrain_seed_path={}\nbest_val_kl={}\nbest_tau_sim={}\npromotions={}\nrejections={}\n",
            self.generation,
            self.incumbent_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
            self.train_seed_path.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
            self.best_val_kl,
            self.best_tau_sim,
            self.promotions,
            self.rejections,
        );
        let dst = Self::state_path(work_dir);
        let tmp = work_dir.join("auto_mtp_state.txt.tmp");
        std::fs::write(&tmp, body).map_err(|e| format!("write {}: {}", tmp.display(), e))?;
        std::fs::rename(&tmp, &dst).map_err(|e| format!("rename {}: {}", dst.display(), e))
    }
}

/// Candidate files use a `cand_` prefix so legacy `gen_*.gguf` directory
/// scans (and pruning) can never pick up an ungated candidate. Only a
/// gate-passed promotion is renamed to `gen_{:03}.gguf`.
pub fn candidate_path(work_dir: &Path, generation: u64) -> PathBuf {
    work_dir.join(format!("cand_{:03}.gguf", generation))
}

pub fn promoted_path(work_dir: &Path, generation: u64) -> PathBuf {
    work_dir.join(format!("gen_{:03}.gguf", generation))
}

/// Numeric generation of a `gen_NNN.gguf` / `cand_NNN.gguf` file name.
/// Numeric (not lexicographic) so `gen_1000` sorts after `gen_999`.
pub fn sidecar_generation(file_name: &str) -> Option<u64> {
    let stem = file_name.strip_suffix(".gguf")?;
    let num = stem.strip_prefix("gen_").or_else(|| stem.strip_prefix("cand_"))?;
    num.parse::<u64>().ok()
}

// ---------------------------------------------------------------------------
// Promotion gate (speed A/B + parity), shared by daemon and tests
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum GateOutcome {
    Promote,
    /// Speed-only failure: live incumbent stays, train seed may advance.
    RejectSpeed(String),
    /// Parity/UTF-8 failure: live incumbent stays, seed must NOT advance.
    RejectParity(String),
    /// Too close / too little data: retry once on a later idle window.
    Inconclusive(String),
    /// Traffic arrived mid-bench: candidate stays pending.
    Aborted,
}

#[derive(Clone, Debug)]
pub struct GateReport {
    pub incumbent_tps: f64,
    pub candidate_tps: f64,
    pub per_prompt_speedup: Vec<f64>,
    pub accept_rate: f64,
    pub tok_per_step: f64,
    pub draft_proposed: usize,
    pub parity_ok: bool,
    pub utf8_ok: bool,
    /// Total generated tokens per arm (sample-size floor).
    pub incumbent_tokens: usize,
    pub candidate_tokens: usize,
}

impl GateReport {
    pub fn speedup(&self) -> f64 {
        if self.incumbent_tps > 0.0 {
            self.candidate_tps / self.incumbent_tps
        } else {
            0.0
        }
    }
}

/// Minimum speedup over the *incumbent* arm (suffix-only when no sidecar
/// has been promoted yet) required to mount a candidate on live traffic.
/// 1.03 leaves headroom over bench noise; [1.00, 1.03) is inconclusive.
pub const GATE_MIN_SPEEDUP: f64 = 1.03;
pub const GATE_GRAY_SPEEDUP: f64 = 1.00;
/// No single prompt may regress more than this, even if the mean wins.
pub const GATE_MIN_PER_PROMPT: f64 = 0.92;
pub const GATE_MIN_TOK_PER_STEP: f64 = 1.05;
pub const GATE_MIN_TOKENS_PER_ARM: usize = 128;

pub fn judge_gate(r: &GateReport) -> GateOutcome {
    if !r.parity_ok {
        return GateOutcome::RejectParity("greedy parity mismatch vs incumbent arm".to_string());
    }
    if !r.utf8_ok {
        return GateOutcome::RejectParity("decoded output contains U+FFFD".to_string());
    }
    if r.incumbent_tokens < GATE_MIN_TOKENS_PER_ARM || r.candidate_tokens < GATE_MIN_TOKENS_PER_ARM {
        return GateOutcome::Inconclusive(format!(
            "sample too small: incumbent {} tok, candidate {} tok (need {})",
            r.incumbent_tokens, r.candidate_tokens, GATE_MIN_TOKENS_PER_ARM
        ));
    }
    if r.draft_proposed == 0 || r.tok_per_step <= GATE_MIN_TOK_PER_STEP {
        return GateOutcome::RejectSpeed(format!(
            "sidecar draft inactive: proposed={} tok/step={:.3}",
            r.draft_proposed, r.tok_per_step
        ));
    }
    if let Some(&worst) = r.per_prompt_speedup.iter().min_by(|a, b| a.partial_cmp(b).unwrap()) {
        if worst < GATE_MIN_PER_PROMPT {
            return GateOutcome::RejectSpeed(format!(
                "per-prompt regression: worst speedup {:.3} < {:.2}",
                worst, GATE_MIN_PER_PROMPT
            ));
        }
    }
    let s = r.speedup();
    if s >= GATE_MIN_SPEEDUP {
        GateOutcome::Promote
    } else if s >= GATE_GRAY_SPEEDUP {
        GateOutcome::Inconclusive(format!("speedup {:.3} in gray zone", s))
    } else {
        GateOutcome::RejectSpeed(format!("speedup {:.3} < 1.0 vs incumbent", s))
    }
}

// ---------------------------------------------------------------------------
// Live capture sample pairing (mirrors offline `extract_to_ring`)
// ---------------------------------------------------------------------------

/// Teacher row for one committed position: top-32 ids/logits.
pub type TeacherRow = ([u32; FRMT_TOP_K], [f32; FRMT_TOP_K]);

pub fn teacher_from_topk(row: &[(u32, f32)]) -> TeacherRow {
    let mut ids = [0u32; FRMT_TOP_K];
    let mut logits = [-1.0e9f32; FRMT_TOP_K];
    for (i, &(id, lg)) in row.iter().take(FRMT_TOP_K).enumerate() {
        ids[i] = id;
        logits[i] = lg;
    }
    if row.len() < FRMT_TOP_K {
        // Pad with the argmax id at -inf-ish logit; trainer renormalizes
        // over the subspace, duplicate ids are merged by its neg pool.
        let pad_id = row.first().map(|r| r.0).unwrap_or(0);
        for i in row.len()..FRMT_TOP_K {
            ids[i] = pad_id;
        }
    }
    (ids, logits)
}

/// Previous committed position retained between decode steps so the
/// `taps(p) + logits(p+1)` pairing can be completed on the next step.
#[derive(Clone, Debug)]
pub struct CapturePrev {
    pub taps: Vec<f32>,
    pub pos: usize,
    pub expected_cur: u32,
}

/// Build training samples from one committed decode step.
///
/// Mirrors `extract_to_ring`: `sample(p) = { taps(p), cur=t_{p+1},
/// target=t_{p+2}, teacher=logits(p+1) }`. Here the step commits
/// positions `pos..pos+keep_b` (`tap_rows[m]` / `teacher_rows[m]` are the
/// committed rows in order, `out_toks[m]` is the token predicted at
/// `pos+m`), and `prev` optionally carries `taps(pos-1)` from the
/// previous captured step. Returns `(samples, new_prev)` where
/// `new_prev` is the last committed row for the next step.
pub fn build_capture_samples(
    seq_id: u32,
    pos: usize,
    cur_tok: u32,
    out_toks: &[u32],
    tap_rows: &[Vec<f32>],
    teacher_rows: &[TeacherRow],
    prev: Option<&CapturePrev>,
) -> (Vec<FrmtSample>, Option<CapturePrev>) {
    let keep_b = tap_rows.len().min(teacher_rows.len()).min(out_toks.len());
    let mut samples = Vec::new();
    if keep_b == 0 {
        return (samples, None);
    }
    let mk = |sample_pos: usize, taps: &[f32], cur: u32, target: u32, next: u32, teacher: &TeacherRow| {
        let priority = (teacher.1[0] - teacher.1[1]).abs().clamp(0.05, 10.0);
        FrmtSample {
            seq_id,
            pos: sample_pos as u32,
            cur_tok: cur,
            target_tok: target,
            next_tok: next,
            tail_lse: -1.0e9,
            priority,
            flags: FRMT_FLAG_NO_TAIL,
            taps_f32: taps.to_vec(),
            top32_ids: teacher.0,
            top32_logits: teacher.1,
        }
    };
    // prev taps(pos-1) + this step's row-0 teacher logits(pos).
    if let Some(p) = prev {
        if p.pos + 1 == pos && p.expected_cur == cur_tok {
            let next = if out_toks.len() >= 2 { out_toks[1] } else { out_toks[0] };
            samples.push(mk(p.pos, &p.taps, cur_tok, out_toks[0], next, &teacher_rows[0]));
        }
    }
    // Step-internal pairs: taps(pos+m-1) + teacher logits(pos+m).
    for m in 1..keep_b {
        let next = if m + 1 < out_toks.len() { out_toks[m + 1] } else { out_toks[m] };
        samples.push(mk(
            pos + m - 1,
            &tap_rows[m - 1],
            out_toks[m - 1],
            out_toks[m],
            next,
            &teacher_rows[m],
        ));
    }
    let new_prev = Some(CapturePrev {
        taps: tap_rows[keep_b - 1].clone(),
        pos: pos + keep_b - 1,
        expected_cur: out_toks[keep_b - 1],
    });
    (samples, new_prev)
}

// ---------------------------------------------------------------------------
// Self-play scheduling
// ---------------------------------------------------------------------------

/// Target ring occupancy before self-play stops filling and only live
/// capture + training cycles run. 4096 samples ≈ 25 seed prompts at
/// 48 tokens once live traffic exists; a full 300-seed rotation produces
/// far more and the circular ring overwrites the oldest.
pub const SELFPLAY_TARGET_SAMPLES: u64 = 4096;
/// Minimum continuous idle time before a self-play chunk may start, so a
/// brief gap between user requests is not stolen.
pub const SELFPLAY_MIN_IDLE_MS: u64 = 3000;
pub const SELFPLAY_CHUNK_TOKENS: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DaemonAction {
    /// Traffic present: drain capture channel only.
    DrainOnly,
    /// Idle but ring below training threshold / target: run one seed chunk.
    SelfPlay,
    /// Idle with enough samples: train (+ gate) one cycle.
    Train,
}

pub fn decide_daemon_action(busy: bool, idle_ms: u64, valid_samples: u64, train_threshold: u64) -> DaemonAction {
    if busy {
        return DaemonAction::DrainOnly;
    }
    if valid_samples < train_threshold {
        // Below the training threshold self-play is the only way forward;
        // still require a short idle window so we never fight a request
        // that is between prefill and decode.
        if idle_ms >= SELFPLAY_MIN_IDLE_MS {
            return DaemonAction::SelfPlay;
        }
        return DaemonAction::DrainOnly;
    }
    if valid_samples < SELFPLAY_TARGET_SAMPLES && idle_ms >= SELFPLAY_MIN_IDLE_MS {
        // Alternate: caller trains first, then self-plays between cycles
        // by passing a raised threshold; keep the pure decision simple:
        // training takes priority once the threshold is met.
        return DaemonAction::Train;
    }
    DaemonAction::Train
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(speedup: f64) -> GateReport {
        GateReport {
            incumbent_tps: 100.0,
            candidate_tps: 100.0 * speedup,
            per_prompt_speedup: vec![speedup; 4],
            accept_rate: 0.5,
            tok_per_step: 1.5,
            draft_proposed: 100,
            parity_ok: true,
            utf8_ok: true,
            incumbent_tokens: 192,
            candidate_tokens: 192,
        }
    }

    #[test]
    fn gate_promotes_only_above_margin() {
        assert_eq!(judge_gate(&report(1.10)), GateOutcome::Promote);
        assert_eq!(judge_gate(&report(1.03)), GateOutcome::Promote);
        assert!(matches!(judge_gate(&report(1.029)), GateOutcome::Inconclusive(_)));
        assert!(matches!(judge_gate(&report(1.00)), GateOutcome::Inconclusive(_)));
        // The measured Glimmer case: 41.01/44.64 = 0.919 must be rejected.
        assert!(matches!(judge_gate(&report(0.919)), GateOutcome::RejectSpeed(_)));
        assert!(matches!(judge_gate(&report(0.999)), GateOutcome::RejectSpeed(_)));
    }

    #[test]
    fn gate_parity_failure_beats_speed() {
        let mut r = report(2.0);
        r.parity_ok = false;
        assert!(matches!(judge_gate(&r), GateOutcome::RejectParity(_)));
        let mut r = report(2.0);
        r.utf8_ok = false;
        assert!(matches!(judge_gate(&r), GateOutcome::RejectParity(_)));
    }

    #[test]
    fn gate_rejects_inactive_draft_and_prompt_regression() {
        let mut r = report(1.5);
        r.draft_proposed = 0;
        assert!(matches!(judge_gate(&r), GateOutcome::RejectSpeed(_)));
        let mut r = report(1.5);
        r.tok_per_step = 1.05;
        assert!(matches!(judge_gate(&r), GateOutcome::RejectSpeed(_)));
        let mut r = report(1.5);
        r.per_prompt_speedup = vec![1.5, 1.5, 0.919, 1.5];
        assert!(matches!(judge_gate(&r), GateOutcome::RejectSpeed(_)));
        let mut r = report(1.5);
        r.candidate_tokens = 64;
        assert!(matches!(judge_gate(&r), GateOutcome::Inconclusive(_)));
    }

    #[test]
    fn persisted_state_roundtrip_and_missing_incumbent() {
        let dir = std::env::temp_dir().join(format!("ferrum-amtp-state-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let inc = dir.join("gen_003.gguf");
        std::fs::write(&inc, b"x").unwrap();
        let st = AutoMtpPersisted {
            generation: 3,
            incumbent_path: Some(inc.clone()),
            train_seed_path: Some(dir.join("cand_004.gguf")),
            best_val_kl: 1.25,
            best_tau_sim: 0.5,
            promotions: 1,
            rejections: 2,
        };
        st.save(&dir).unwrap();
        let loaded = AutoMtpPersisted::load(&dir).unwrap();
        assert_eq!(loaded.generation, 3);
        assert_eq!(loaded.incumbent_path, Some(inc.clone()));
        // Seed file does not exist -> dropped, incumbent kept.
        assert_eq!(loaded.train_seed_path, None);
        assert_eq!(loaded.promotions, 1);
        std::fs::remove_file(&inc).unwrap();
        let loaded = AutoMtpPersisted::load(&dir).unwrap();
        assert_eq!(loaded.incumbent_path, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sidecar_generation_is_numeric() {
        assert_eq!(sidecar_generation("gen_000_init.gguf"), None);
        assert_eq!(sidecar_generation("gen_999.gguf"), Some(999));
        assert_eq!(sidecar_generation("gen_1000.gguf"), Some(1000));
        assert_eq!(sidecar_generation("cand_007.gguf"), Some(7));
        assert!(sidecar_generation("gen_1000.gguf") > sidecar_generation("gen_999.gguf"));
    }

    fn teacher(top: u32) -> TeacherRow {
        let mut ids = [0u32; FRMT_TOP_K];
        let mut lg = [0.0f32; FRMT_TOP_K];
        for i in 0..FRMT_TOP_K {
            ids[i] = top + i as u32;
            lg[i] = 10.0 - i as f32;
        }
        (ids, lg)
    }

    #[test]
    fn capture_pairing_matches_extract_rule() {
        // Step commits pos=10,11,12; out_toks are predictions at each pos.
        let tap_rows = vec![vec![1.0; 6], vec![2.0; 6], vec![3.0; 6]];
        let teachers = vec![teacher(100), teacher(200), teacher(300)];
        let prev = CapturePrev { taps: vec![0.5; 6], pos: 9, expected_cur: 42 };
        let (samples, new_prev) =
            build_capture_samples(7, 10, 42, &[50, 51, 52], &tap_rows, &teachers, Some(&prev));
        assert_eq!(samples.len(), 3);
        // sample(9): prev taps, cur=t10=42, target=t11=50, teacher=logits(10)
        assert_eq!((samples[0].pos, samples[0].cur_tok, samples[0].target_tok), (9, 42, 50));
        assert_eq!(samples[0].top32_ids[0], 100);
        assert_eq!(samples[0].flags & FRMT_FLAG_NO_TAIL, FRMT_FLAG_NO_TAIL);
        // sample(10): taps row0, cur=50, target=51, teacher=logits(11)
        assert_eq!((samples[1].pos, samples[1].cur_tok, samples[1].target_tok), (10, 50, 51));
        assert_eq!(samples[1].top32_ids[0], 200);
        // sample(11): taps row1, cur=51, target=52, teacher=logits(12)
        assert_eq!((samples[2].pos, samples[2].cur_tok, samples[2].target_tok), (11, 51, 52));
        let np = new_prev.unwrap();
        assert_eq!((np.pos, np.expected_cur), (12, 52));
    }

    #[test]
    fn capture_pairing_rejects_broken_chain() {
        let tap_rows = vec![vec![1.0; 6]];
        let teachers = vec![teacher(100)];
        // prev pos/cur mismatch (slot reused, forced step, fork): no sample.
        let prev = CapturePrev { taps: vec![0.5; 6], pos: 3, expected_cur: 99 };
        let (samples, _) = build_capture_samples(7, 10, 42, &[50], &tap_rows, &teachers, Some(&prev));
        assert!(samples.is_empty());
        // keep_b=1 without prev: nothing to pair yet, prev is produced.
        let (samples, np) = build_capture_samples(7, 10, 42, &[50], &tap_rows, &teachers, None);
        assert!(samples.is_empty());
        assert_eq!(np.unwrap().pos, 10);
    }

    #[test]
    fn selfplay_yields_to_traffic_and_idle_window() {
        assert_eq!(decide_daemon_action(true, 60_000, 0, 64), DaemonAction::DrainOnly);
        assert_eq!(decide_daemon_action(false, 100, 0, 64), DaemonAction::DrainOnly);
        assert_eq!(decide_daemon_action(false, 3_000, 0, 64), DaemonAction::SelfPlay);
        assert_eq!(decide_daemon_action(false, 3_000, 63, 64), DaemonAction::SelfPlay);
        assert_eq!(decide_daemon_action(false, 3_000, 64, 64), DaemonAction::Train);
        assert_eq!(decide_daemon_action(false, 3_000, 100_000, 64), DaemonAction::Train);
    }
}
