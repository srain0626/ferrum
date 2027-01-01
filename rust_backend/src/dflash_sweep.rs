//! Phase-8 S1 zero-restart HTTP A/B sweep & causal decision harness (`ferrum dflash-sweep`).
//!
//! Runs against a live `ferrum serve` endpoint without stopping, restarting, or mutating weights:
//!   0. Untimed warmup request (`cache_prompt: false`).
//!   1. Dense `b=1` canary (`spec_n_max: 0`, `cache_prompt: false`) -> locks per-probe 256-token
//!      greedy SHA-256 digests, `U+FFFD == 0`, `cache_n == 0`, and `dense_mean_tps >= min_dense_tps`.
//!   2. S0/Phase-5 incumbent reproduction (`spec_n_max: 15`, `spec_p_min: 0.50`) -> verifies exact
//!      greedy parity vs Dense `b=1`, `mean_tps >= min_s0_mean_tps`, and per-probe acceptance
//!      non-collapse (`acc >= expected_acc - 0.03` under `--lab-glimmer-tp2`).
//!   3. Arm-A `p_min` sweep at fixed `spec_n_max = 15` across `{0.50, 0.35, 0.20, 0.10, 0.05, 0.00}`
//!      judged via `auto_mtp_daemon::judge_gate` (`1.03 / 0.92 / 1.05 / 128`) + Pareto tie-breaking
//!      toward higher `accept_rate` within `0.15 tok/s`.
//!   4. Arm-B tile-ceiling pre-bound (`spec_n_max = 7` vs `15` across `{0.50, 0.15, 0.00}`) ->
//!      emits `SKIP_S3_PROCEED_TO_S2` when fixed `B8` (`n_max=7`) fails `>= +3.0%` on
//!      Prose+Explainer (`B1+B2`), else `KEEP_S3_CANDIDATE_AFTER_S2`.
//!   5. Release hold enforcement: `release_hold` stays `true` (`80.0 tok/s` gate + human sign-off).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::agent_tools::{atomic_write_str, http_request, iso_timestamp_now};
use crate::auto_mtp_daemon::{
    judge_gate, GateOutcome, GateReport, GATE_MIN_PER_PROMPT, GATE_MIN_SPEEDUP,
    GATE_MIN_TOKENS_PER_ARM, GATE_MIN_TOK_PER_STEP,
};
use crate::chat::json;
use crate::llm_shell::sha256_hex;

// Verbatim Lab Glimmer 30B TP=2 (`2x RTX 2080 Ti`, `sm_75`, `ctx=2048`, `1` slot, `temp=0.0`, `256` tok)
// baselines from `README.md` (`df3ea7e1` / Phase-5 `18a66ac`) and Phase-8 packet (`#40835`).
pub const LAB_PHASE5_DENSE_TPS: f64 = 46.8;
pub const LAB_PHASE5_PROSE_TPS: f64 = 60.95;
pub const LAB_PHASE5_PROSE_ACC: f64 = 0.313;
pub const LAB_PHASE5_EXPLAINER_TPS: f64 = 51.96;
pub const LAB_PHASE5_EXPLAINER_ACC: f64 = 0.245;
pub const LAB_PHASE5_PYTHON_TPS: f64 = 81.65;
pub const LAB_PHASE5_PYTHON_ACC: f64 = 0.460;
pub const LAB_PHASE5_MEAN_TPS: f64 = 64.85;

pub const LAB_MIN_DENSE_CANARY_TPS: f64 = 46.5;
pub const LAB_MIN_S0_REPRO_MEAN_TPS: f64 = 64.3;
pub const LAB_MIN_PROMOTE_MEAN_TPS: f64 = 66.80; // 64.85 * 1.03 = 66.7955 -> 66.80
pub const LAB_TARGET_80_TPS: f64 = 80.0;
pub const LAB_ACC_DROP_ABORT_TOL: f64 = 0.03;
pub const PARETO_TPS_TIE_EPS: f64 = 0.15;

pub const LAB_PHASE8_N7_PROSE_TPS: f64 = 69.11;
pub const LAB_PHASE8_N7_EXPLAINER_TPS: f64 = 55.66;
pub const LAB_PHASE8_N7_PYTHON_TPS: f64 = 97.42;
pub const LAB_PHASE8_N7_MEAN_TPS: f64 = 74.06;
pub const LAB_PHASE9_MIN_PROMOTE_MEAN_TPS: f64 = 76.28; // 74.06 * 1.03 = 76.2818 -> 76.28

pub const DEFAULT_ARM_A_P_MIN_GRID: [f32; 6] = [0.50, 0.35, 0.20, 0.10, 0.05, 0.00];
pub const DEFAULT_PHASE9_P_MIN_GRID: [f32; 6] = [0.75, 0.60, 0.50, 0.35, 0.20, 0.00];
pub const DEFAULT_ARM_B_P_MIN_GRID: [f32; 3] = [0.50, 0.15, 0.00];

#[derive(Clone, Debug)]
pub struct SweepProbe {
    pub id: String,
    pub category: String,
    pub prompt: String,
    pub expected_phase5_tps: Option<f64>,
    pub expected_phase5_acc: Option<f64>,
}

pub fn default_phase8_probes() -> Vec<SweepProbe> {
    vec![
        SweepProbe {
            id: "prose".to_string(),
            category: "B1_prose".to_string(),
            prompt: "Write a clear, concrete three-paragraph architectural essay on why deterministic state machines, explicit memory hierarchies, and bounded backpressure queues make distributed storage engines easier to verify under fault injection.".to_string(),
            expected_phase5_tps: Some(LAB_PHASE5_PROSE_TPS),
            expected_phase5_acc: Some(LAB_PHASE5_PROSE_ACC),
        },
        SweepProbe {
            id: "explainer".to_string(),
            category: "B2_explainer".to_string(),
            prompt: "Explain lossless speculative decoding with a block draft model on dual-GPU tensor parallelism: derive the expected tokens-per-step formula from per-position acceptance rate, explain why greedy argmax verification preserves exact output parity, and analyze when verifying 16 tokens loses to verifying 8 tokens on Turing SMs.".to_string(),
            expected_phase5_tps: Some(LAB_PHASE5_EXPLAINER_TPS),
            expected_phase5_acc: Some(LAB_PHASE5_EXPLAINER_ACC),
        },
        SweepProbe {
            id: "python".to_string(),
            category: "B3_python".to_string(),
            prompt: "Implement a dependency-free Python 3 `LRUCache` with O(1) `get`, `put`, `delete`, and TTL expiration using an explicit doubly linked sentinel list and dictionary, followed by deterministic `unittest` test cases covering eviction order and capacity=1 edge cases.".to_string(),
            expected_phase5_tps: Some(LAB_PHASE5_PYTHON_TPS),
            expected_phase5_acc: Some(LAB_PHASE5_PYTHON_ACC),
        },
    ]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParityMode {
    /// Phase-8 S1 strict cross-kernel SHA-256 rollout equality (`spec_n_max > 0` == `spec_n_max == 0`).
    StrictDenseRollout,
    /// Phase-8 S2 blk-2 two-tier parity:
    ///   (Tier 1 — Hard Gate): exact self-consistent verify trunk invariant across `p_min` arms at fixed `n_max`,
    ///                         plus `U+FFFD == 0` and `cache_n == 0`.
    ///   (Tier 2 — Informational Telemetry): `parity_vs_dense` records whether free-running `b=16` (`dp4a_u8s8` + `BF16 Flag-AR`)
    ///                         diverged from `b=1` (`dot_q4_k_one`) on a near-tied greedy logit without triggering a false `REJECT_PARITY`.
    S2VerifySelfConsistent,
}

#[derive(Clone, Debug)]
pub struct SweepConfig {
    pub base_url: String,
    pub bearer_token: Option<String>,
    pub max_tokens: usize,
    pub warmup_tokens: usize,
    pub timeout_s: u64,
    pub arm_a_n_max: usize,
    pub arm_a_p_mins: Vec<f32>,
    pub arm_b_n_max: usize,
    pub arm_b_p_mins: Vec<f32>,
    pub spec_top_k: Option<usize>,
    pub min_dense_tps: f64,
    pub min_s0_mean_tps: f64,
    pub min_promote_mean_tps: f64,
    pub s1_incumbent_mean_tps: Option<f64>,
    pub parity_mode: ParityMode,
    pub target_80_tps: f64,
    pub strict_phase5_acc_floor: bool,
    pub min_tokens_per_arm: usize,
    pub probes: Vec<SweepProbe>,
}

impl SweepConfig {
    pub fn lab_glimmer_tp2(base_url: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            bearer_token: None,
            max_tokens: 256,
            warmup_tokens: 16,
            timeout_s: 180,
            arm_a_n_max: 15,
            arm_a_p_mins: DEFAULT_ARM_A_P_MIN_GRID.to_vec(),
            arm_b_n_max: 7,
            arm_b_p_mins: DEFAULT_ARM_B_P_MIN_GRID.to_vec(),
            spec_top_k: None,
            min_dense_tps: LAB_MIN_DENSE_CANARY_TPS,
            min_s0_mean_tps: LAB_MIN_S0_REPRO_MEAN_TPS,
            min_promote_mean_tps: LAB_MIN_PROMOTE_MEAN_TPS,
            s1_incumbent_mean_tps: None,
            parity_mode: ParityMode::StrictDenseRollout,
            target_80_tps: LAB_TARGET_80_TPS,
            strict_phase5_acc_floor: true,
            min_tokens_per_arm: GATE_MIN_TOKENS_PER_ARM,
            probes: default_phase8_probes(),
        }
    }

    pub fn lab_glimmer_tp2_phase9(base_url: &str) -> Self {
        let mut cfg = Self::lab_glimmer_tp2(base_url);
        cfg.arm_a_n_max = 7;
        cfg.arm_a_p_mins = DEFAULT_PHASE9_P_MIN_GRID.to_vec();
        cfg.arm_b_n_max = 15;
        cfg.arm_b_p_mins = vec![0.50, 0.00];
        cfg.min_dense_tps = 45.0;
        cfg.min_s0_mean_tps = 73.0;
        cfg.min_promote_mean_tps = LAB_PHASE9_MIN_PROMOTE_MEAN_TPS;
        cfg.s1_incumbent_mean_tps = Some(LAB_PHASE8_N7_MEAN_TPS);
        cfg.parity_mode = ParityMode::S2VerifySelfConsistent;
        cfg.strict_phase5_acc_floor = false;
        for p in &mut cfg.probes {
            p.expected_phase5_tps = match p.id.as_str() {
                "prose" => Some(LAB_PHASE8_N7_PROSE_TPS),
                "explainer" => Some(LAB_PHASE8_N7_EXPLAINER_TPS),
                "python" => Some(LAB_PHASE8_N7_PYTHON_TPS),
                _ => p.expected_phase5_tps,
            };
        }
        cfg
    }

    pub fn generic_http(base_url: &str) -> Self {
        let mut cfg = Self::lab_glimmer_tp2(base_url);
        cfg.min_dense_tps = 0.0;
        cfg.min_s0_mean_tps = 0.0;
        cfg.min_promote_mean_tps = 0.0;
        cfg.strict_phase5_acc_floor = false;
        cfg
    }

    pub fn effective_promote_floor_tps(&self) -> f64 {
        let base = self
            .s1_incumbent_mean_tps
            .map(|s1| (s1.max(LAB_PHASE5_MEAN_TPS)) * GATE_MIN_SPEEDUP)
            .unwrap_or(self.min_promote_mean_tps);
        base.max(self.min_promote_mean_tps)
    }
}

#[derive(Clone, Debug)]
pub struct ProbeRunSample {
    pub probe_id: String,
    pub category: String,
    pub expected_phase5_tps: Option<f64>,
    pub prompt_n: usize,
    pub cache_n: usize,
    pub eval_n: usize,
    pub decode_steps: usize,
    pub tg_tps: f64,
    pub pp_tps: f64,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub accept_rate: f64,
    pub tok_per_step: f64,
    pub draft_per_step: f64,
    pub eff_spec_n_max: usize,
    pub eff_spec_p_min: f64,
    pub eff_spec_top_k: Option<usize>,
    pub spec_adapt_active: bool,
    pub ufffd_count: usize,
    pub text_sha256: String,
    pub parity_vs_dense: bool,
    pub parity_vs_verify_ref: bool,
}

#[derive(Clone, Debug)]
pub struct ArmSummary {
    pub label: String,
    pub spec_n_max: usize,
    pub spec_p_min: f32,
    pub spec_top_k: Option<usize>,
    pub mean_tg_tps: f64,
    pub prose_explainer_mean_tps: f64,
    pub python_tps: f64,
    pub total_eval_tokens: usize,
    pub total_draft_proposed: usize,
    pub total_draft_accepted: usize,
    pub total_decode_steps: usize,
    pub mean_accept_rate: f64,
    pub mean_tok_per_step: f64,
    pub all_cache_zero: bool,
    pub all_utf8_clean: bool,
    pub all_parity_ok: bool,
    pub all_dense_rollout_exact: bool,
    pub spec_adapt_any_active: bool,
    pub gate_vs_incumbent: Option<GateOutcome>,
    pub speedup_vs_incumbent: Option<f64>,
    pub worst_prompt_ratio_vs_incumbent: Option<f64>,
    pub samples: Vec<ProbeRunSample>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PMinDecision {
    KeepDefault050 {
        incumbent_mean_tps: f64,
        reason: String,
    },
    AdoptPMin {
        best_p_min: f32,
        mean_tps: f64,
        speedup_vs_050: f64,
        worst_prompt_ratio: f64,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum S3RouteDecision {
    SkipS3ProceedToS2 {
        b8_best_p_min: f32,
        b8_b1b2_ratio: f64,
        b8_mean_ratio: f64,
        reason: String,
    },
    KeepS3CandidateAfterS2 {
        b8_best_p_min: f32,
        b8_b1b2_ratio: f64,
        b8_python_ratio: f64,
        reason: String,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum CanaryStatus {
    Pass,
    AbortRollbackToBaseline(String),
}

#[derive(Clone, Debug)]
pub struct S1SweepReport {
    pub timestamp: String,
    pub base_url: String,
    pub canary_status: CanaryStatus,
    pub dense_arm: ArmSummary,
    pub incumbent_arm: Option<ArmSummary>,
    pub arm_a_runs: Vec<ArmSummary>,
    pub arm_b_runs: Vec<ArmSummary>,
    pub p_min_decision: Option<PMinDecision>,
    pub s3_route: Option<S3RouteDecision>,
    pub best_valid_arm_label: String,
    pub best_valid_mean_tps: f64,
    pub effective_promote_floor_tps: f64,
    pub parity_mode: ParityMode,
    pub target_80_tps: f64,
    pub meets_80_target: bool,
    pub release_hold: bool,
    pub elapsed_s: f64,
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

fn round4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

fn arm_label(n_max: usize, p_min: f32) -> String {
    if n_max == 0 {
        "dense_b1_n0".to_string()
    } else {
        format!("n{}_p{:03}", n_max, (p_min * 100.0).round() as usize)
    }
}

fn gate_outcome_tag(g: &GateOutcome) -> String {
    match g {
        GateOutcome::Promote => "PROMOTE".to_string(),
        GateOutcome::RejectSpeed(msg) => format!("REJECT_SPEED: {}", msg),
        GateOutcome::RejectParity(msg) => format!("REJECT_PARITY: {}", msg),
        GateOutcome::Inconclusive(msg) => format!("INCONCLUSIVE: {}", msg),
        GateOutcome::Aborted => "ABORTED".to_string(),
    }
}

impl S1SweepReport {
    pub fn to_json(&self) -> String {
        let mut root = BTreeMap::new();
        root.insert("schema".into(), json::Val::Str("ferrum.phase8.s1_sweep.v1".into()));
        root.insert("timestamp".into(), json::Val::Str(self.timestamp.clone()));
        root.insert("base_url".into(), json::Val::Str(self.base_url.clone()));
        match &self.canary_status {
            CanaryStatus::Pass => {
                root.insert("canary_status".into(), json::Val::Str("PASS".into()));
            }
            CanaryStatus::AbortRollbackToBaseline(reason) => {
                root.insert(
                    "canary_status".into(),
                    json::Val::Str("ABORT_ROLLBACK_TO_DF3EA7E1".into()),
                );
                root.insert("abort_reason".into(), json::Val::Str(reason.clone()));
            }
        }
        let mut gates = BTreeMap::new();
        gates.insert("lab_phase5_dense_tps".into(), json::Val::Num(LAB_PHASE5_DENSE_TPS));
        gates.insert("lab_phase5_mean_tps".into(), json::Val::Num(LAB_PHASE5_MEAN_TPS));
        gates.insert("gate_min_speedup".into(), json::Val::Num(GATE_MIN_SPEEDUP));
        gates.insert("gate_min_per_prompt".into(), json::Val::Num(GATE_MIN_PER_PROMPT));
        gates.insert("gate_min_tok_per_step".into(), json::Val::Num(GATE_MIN_TOK_PER_STEP));
        gates.insert(
            "gate_min_tokens_per_arm".into(),
            json::Val::Num(GATE_MIN_TOKENS_PER_ARM as f64),
        );
        gates.insert(
            "effective_promote_floor_tps".into(),
            json::Val::Num(round2(self.effective_promote_floor_tps)),
        );
        gates.insert(
            "parity_mode".into(),
            json::Val::Str(match self.parity_mode {
                ParityMode::StrictDenseRollout => "strict_dense_rollout".into(),
                ParityMode::S2VerifySelfConsistent => "s2_verify_self_consistent".into(),
            }),
        );
        root.insert("gate_constants".into(), json::Val::Obj(gates));

        root.insert("dense_canary".into(), arm_to_json(&self.dense_arm));
        if let Some(ref inc) = self.incumbent_arm {
            root.insert("s0_incumbent_n15_p050".into(), arm_to_json(inc));
        }
        root.insert(
            "arm_a_p_min_sweep".into(),
            json::Val::Arr(self.arm_a_runs.iter().map(arm_to_json).collect()),
        );
        root.insert(
            "arm_b_b8_ceiling_sweep".into(),
            json::Val::Arr(self.arm_b_runs.iter().map(arm_to_json).collect()),
        );

        if let Some(ref pd) = self.p_min_decision {
            let mut m = BTreeMap::new();
            match pd {
                PMinDecision::KeepDefault050 {
                    incumbent_mean_tps,
                    reason,
                } => {
                    m.insert("verdict".into(), json::Val::Str("KEEP_P_MIN_050".into()));
                    m.insert("recommended_p_min".into(), json::Val::Num(0.50));
                    m.insert("incumbent_mean_tps".into(), json::Val::Num(round2(*incumbent_mean_tps)));
                    m.insert("reason".into(), json::Val::Str(reason.clone()));
                }
                PMinDecision::AdoptPMin {
                    best_p_min,
                    mean_tps,
                    speedup_vs_050,
                    worst_prompt_ratio,
                } => {
                    m.insert("verdict".into(), json::Val::Str("ADOPT_P_MIN".into()));
                    m.insert("recommended_p_min".into(), json::Val::Num(round4(*best_p_min as f64)));
                    m.insert("mean_tps".into(), json::Val::Num(round2(*mean_tps)));
                    m.insert("speedup_vs_050".into(), json::Val::Num(round4(*speedup_vs_050)));
                    m.insert(
                        "worst_prompt_ratio".into(),
                        json::Val::Num(round4(*worst_prompt_ratio)),
                    );
                }
            }
            root.insert("p_min_decision".into(), json::Val::Obj(m));
        }

        if let Some(ref s3) = self.s3_route {
            let mut m = BTreeMap::new();
            match s3 {
                S3RouteDecision::SkipS3ProceedToS2 {
                    b8_best_p_min,
                    b8_b1b2_ratio,
                    b8_mean_ratio,
                    reason,
                } => {
                    m.insert("verdict".into(), json::Val::Str("SKIP_S3_PROCEED_TO_S2".into()));
                    m.insert("b8_best_p_min".into(), json::Val::Num(round4(*b8_best_p_min as f64)));
                    m.insert("b8_b1b2_ratio".into(), json::Val::Num(round4(*b8_b1b2_ratio)));
                    m.insert("b8_mean_ratio".into(), json::Val::Num(round4(*b8_mean_ratio)));
                    m.insert("reason".into(), json::Val::Str(reason.clone()));
                }
                S3RouteDecision::KeepS3CandidateAfterS2 {
                    b8_best_p_min,
                    b8_b1b2_ratio,
                    b8_python_ratio,
                    reason,
                } => {
                    m.insert(
                        "verdict".into(),
                        json::Val::Str("KEEP_S3_CANDIDATE_AFTER_S2".into()),
                    );
                    m.insert("b8_best_p_min".into(), json::Val::Num(round4(*b8_best_p_min as f64)));
                    m.insert("b8_b1b2_ratio".into(), json::Val::Num(round4(*b8_b1b2_ratio)));
                    m.insert("b8_python_ratio".into(), json::Val::Num(round4(*b8_python_ratio)));
                    m.insert("reason".into(), json::Val::Str(reason.clone()));
                }
            }
            root.insert("s3_route_decision".into(), json::Val::Obj(m));
        }

        root.insert(
            "best_valid_arm".into(),
            json::Val::Str(self.best_valid_arm_label.clone()),
        );
        root.insert(
            "best_valid_mean_tps".into(),
            json::Val::Num(round2(self.best_valid_mean_tps)),
        );
        root.insert("target_80_tps".into(), json::Val::Num(round2(self.target_80_tps)));
        root.insert("meets_80_target".into(), json::Val::Bool(self.meets_80_target));
        root.insert("release_hold".into(), json::Val::Bool(self.release_hold));
        root.insert("elapsed_s".into(), json::Val::Num(round2(self.elapsed_s)));
        json::Val::Obj(root).to_json()
    }
}

fn arm_to_json(a: &ArmSummary) -> json::Val {
    let mut m = BTreeMap::new();
    m.insert("label".into(), json::Val::Str(a.label.clone()));
    m.insert("spec_n_max".into(), json::Val::Num(a.spec_n_max as f64));
    m.insert("spec_p_min".into(), json::Val::Num(round4(a.spec_p_min as f64)));
    if let Some(tk) = a.spec_top_k {
        m.insert("spec_top_k".into(), json::Val::Num(tk as f64));
    }
    m.insert("mean_tg_tps".into(), json::Val::Num(round2(a.mean_tg_tps)));
    m.insert(
        "prose_explainer_mean_tps".into(),
        json::Val::Num(round2(a.prose_explainer_mean_tps)),
    );
    m.insert("python_tps".into(), json::Val::Num(round2(a.python_tps)));
    m.insert("total_eval_tokens".into(), json::Val::Num(a.total_eval_tokens as f64));
    m.insert(
        "total_draft_proposed".into(),
        json::Val::Num(a.total_draft_proposed as f64),
    );
    m.insert(
        "total_draft_accepted".into(),
        json::Val::Num(a.total_draft_accepted as f64),
    );
    m.insert("total_decode_steps".into(), json::Val::Num(a.total_decode_steps as f64));
    m.insert("mean_accept_rate".into(), json::Val::Num(round4(a.mean_accept_rate)));
    m.insert(
        "mean_tok_per_step".into(),
        json::Val::Num(round4(a.mean_tok_per_step)),
    );
    m.insert("all_cache_zero".into(), json::Val::Bool(a.all_cache_zero));
    m.insert("all_utf8_clean".into(), json::Val::Bool(a.all_utf8_clean));
    m.insert("all_parity_ok".into(), json::Val::Bool(a.all_parity_ok));
    m.insert(
        "all_dense_rollout_exact".into(),
        json::Val::Bool(a.all_dense_rollout_exact),
    );
    m.insert(
        "spec_adapt_any_active".into(),
        json::Val::Bool(a.spec_adapt_any_active),
    );
    if let Some(ref g) = a.gate_vs_incumbent {
        m.insert("gate_vs_incumbent".into(), json::Val::Str(gate_outcome_tag(g)));
    }
    if let Some(sp) = a.speedup_vs_incumbent {
        m.insert("speedup_vs_incumbent".into(), json::Val::Num(round4(sp)));
    }
    if let Some(wr) = a.worst_prompt_ratio_vs_incumbent {
        m.insert(
            "worst_prompt_ratio_vs_incumbent".into(),
            json::Val::Num(round4(wr)),
        );
    }
    let samples = a
        .samples
        .iter()
        .map(|s| {
            let mut sm = BTreeMap::new();
            sm.insert("probe_id".into(), json::Val::Str(s.probe_id.clone()));
            sm.insert("category".into(), json::Val::Str(s.category.clone()));
            if let Some(ref_tps) = s.expected_phase5_tps {
                sm.insert("phase5_ref_tps".into(), json::Val::Num(round2(ref_tps)));
            }
            sm.insert("prompt_n".into(), json::Val::Num(s.prompt_n as f64));
            sm.insert("cache_n".into(), json::Val::Num(s.cache_n as f64));
            sm.insert("eval_n".into(), json::Val::Num(s.eval_n as f64));
            sm.insert("decode_steps".into(), json::Val::Num(s.decode_steps as f64));
            sm.insert("tg_tps".into(), json::Val::Num(round2(s.tg_tps)));
            sm.insert("pp_tps".into(), json::Val::Num(round2(s.pp_tps)));
            sm.insert("draft_proposed".into(), json::Val::Num(s.draft_proposed as f64));
            sm.insert("draft_accepted".into(), json::Val::Num(s.draft_accepted as f64));
            sm.insert("accept_rate".into(), json::Val::Num(round4(s.accept_rate)));
            sm.insert("tok_per_step".into(), json::Val::Num(round4(s.tok_per_step)));
            sm.insert("draft_per_step".into(), json::Val::Num(round4(s.draft_per_step)));
            sm.insert("eff_spec_n_max".into(), json::Val::Num(s.eff_spec_n_max as f64));
            sm.insert("eff_spec_p_min".into(), json::Val::Num(round4(s.eff_spec_p_min)));
            if let Some(tk) = s.eff_spec_top_k {
                sm.insert("eff_spec_top_k".into(), json::Val::Num(tk as f64));
            }
            sm.insert(
                "spec_adapt_active".into(),
                json::Val::Bool(s.spec_adapt_active),
            );
            sm.insert("ufffd_count".into(), json::Val::Num(s.ufffd_count as f64));
            sm.insert("text_sha256".into(), json::Val::Str(s.text_sha256.clone()));
            sm.insert("parity_vs_dense".into(), json::Val::Bool(s.parity_vs_dense));
            sm.insert(
                "parity_vs_verify_ref".into(),
                json::Val::Bool(s.parity_vs_verify_ref),
            );
            json::Val::Obj(sm)
        })
        .collect();
    m.insert("samples".into(), json::Val::Arr(samples));
    json::Val::Obj(m)
}

fn post_clean_completion(
    cfg: &SweepConfig,
    prompt: &str,
    max_tokens: usize,
    spec_n_max: usize,
    spec_p_min: f32,
) -> Result<json::Val, String> {
    let mut msg = BTreeMap::new();
    msg.insert("role".into(), json::Val::Str("user".into()));
    msg.insert("content".into(), json::Val::Str(prompt.to_string()));

    let mut req = BTreeMap::new();
    req.insert("messages".into(), json::Val::Arr(vec![json::Val::Obj(msg)]));
    req.insert("temperature".into(), json::Val::Num(0.0));
    req.insert("max_tokens".into(), json::Val::Num(max_tokens as f64));
    req.insert("cache_prompt".into(), json::Val::Bool(false));
    req.insert("spec_n_max".into(), json::Val::Num(spec_n_max as f64));
    req.insert(
        "spec_p_min".into(),
        json::Val::Num((spec_p_min as f64).clamp(0.0, 1.0)),
    );
    if let Some(tk) = cfg.spec_top_k {
        req.insert("spec_top_k".into(), json::Val::Num(tk as f64));
    }

    let payload = json::Val::Obj(req).to_json();
    let mut headers = vec![("Content-Type".to_string(), "application/json".to_string())];
    if let Some(ref tok) = cfg.bearer_token {
        if !tok.trim().is_empty() {
            headers.push((
                "Authorization".to_string(),
                format!("Bearer {}", tok.trim()),
            ));
        }
    }
    let url = format!("{}/v1/chat/completions", cfg.base_url.trim_end_matches('/'));
    let resp = http_request(
        "POST",
        &url,
        &headers,
        Some(payload.as_bytes()),
        cfg.timeout_s,
    )?;
    let text = String::from_utf8_lossy(&resp.body);
    if resp.status != 200 {
        return Err(format!("HTTP {} from {}: {}", resp.status, url, text));
    }
    json::parse(&text).map_err(|e| format!("invalid JSON from {}: {}", url, e))
}

fn extract_visible_choice_text(v: &json::Val) -> String {
    let Some(c0) = v
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
    else {
        return String::new();
    };
    if let Some(msg) = c0.get("message") {
        let mut out = String::new();
        if let Some(rc) = msg.get("reasoning_content").and_then(|x| x.as_str()) {
            out.push_str(rc);
        }
        if let Some(ct) = msg.get("content").and_then(|x| x.as_str()) {
            out.push_str(ct);
        }
        return out;
    }
    c0.get("text")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string()
}

fn run_single_arm(
    cfg: &SweepConfig,
    spec_n_max: usize,
    spec_p_min: f32,
    dense_hashes: Option<&[String]>,
    verify_ref_hashes: Option<&[String]>,
) -> Result<ArmSummary, String> {
    let mut samples = Vec::with_capacity(cfg.probes.len());
    for (idx, probe) in cfg.probes.iter().enumerate() {
        let v = post_clean_completion(cfg, &probe.prompt, cfg.max_tokens, spec_n_max, spec_p_min)?;
        let text = extract_visible_choice_text(&v);
        let ufffd_count = text.chars().filter(|&c| c == '\u{FFFD}').count();
        let text_sha256 = sha256_hex(text.as_bytes());
        let timings = v.get("timings");
        let telem = v.get("ferrum_telemetry");

        let cache_n = timings
            .and_then(|t| t.get("cache_n"))
            .and_then(|x| x.as_usize())
            .or_else(|| telem.and_then(|t| t.get("reuse_n")).and_then(|x| x.as_usize()))
            .unwrap_or(0);
        let prompt_n = timings
            .and_then(|t| t.get("prompt_n"))
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let eval_n = timings
            .and_then(|t| t.get("predicted_n"))
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let tg_tps = timings
            .and_then(|t| t.get("predicted_per_second"))
            .and_then(|x| x.as_f64())
            .unwrap_or(0.0);
        let pp_tps = timings
            .and_then(|t| t.get("prompt_per_second"))
            .and_then(|x| x.as_f64())
            .unwrap_or(0.0);
        let draft_proposed = timings
            .and_then(|t| t.get("draft_n"))
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let draft_accepted = timings
            .and_then(|t| t.get("draft_n_accepted"))
            .and_then(|x| x.as_usize())
            .unwrap_or(0);
        let fallback_steps = eval_n
            .saturating_sub(1)
            .saturating_sub(draft_accepted)
            .max(usize::from(eval_n >= 2));
        let decode_steps = timings
            .and_then(|t| t.get("decode_steps"))
            .and_then(|x| x.as_usize())
            .or_else(|| {
                telem
                    .and_then(|t| t.get("decode_steps"))
                    .and_then(|x| x.as_usize())
            })
            .unwrap_or(fallback_steps);
        let accept_rate = timings
            .and_then(|t| t.get("draft_accept_rate"))
            .and_then(|x| x.as_f64())
            .unwrap_or_else(|| {
                if draft_proposed > 0 {
                    draft_accepted as f64 / draft_proposed as f64
                } else {
                    0.0
                }
            });
        let tok_per_step = timings
            .and_then(|t| t.get("tok_per_step"))
            .and_then(|x| x.as_f64())
            .unwrap_or_else(|| {
                if decode_steps > 0 && eval_n >= 2 {
                    (eval_n - 1) as f64 / decode_steps as f64
                } else if eval_n >= 1 {
                    1.0
                } else {
                    0.0
                }
            });
        let draft_per_step = timings
            .and_then(|t| t.get("draft_per_step"))
            .and_then(|x| x.as_f64())
            .unwrap_or_else(|| {
                if decode_steps > 0 {
                    draft_proposed as f64 / decode_steps as f64
                } else {
                    0.0
                }
            });
        let eff_spec_n_max = timings
            .and_then(|t| t.get("spec_n_max"))
            .and_then(|x| x.as_usize())
            .or_else(|| {
                telem
                    .and_then(|t| t.get("eff_spec_n_max"))
                    .and_then(|x| x.as_usize())
            })
            .unwrap_or(spec_n_max);
        let eff_spec_p_min = timings
            .and_then(|t| t.get("spec_p_min"))
            .and_then(|x| x.as_f64())
            .or_else(|| {
                telem
                    .and_then(|t| t.get("eff_spec_p_min"))
                    .and_then(|x| x.as_f64())
            })
            .unwrap_or(spec_p_min as f64);
        let eff_spec_top_k = timings
            .and_then(|t| t.get("spec_top_k"))
            .and_then(|x| x.as_usize())
            .or_else(|| {
                telem
                    .and_then(|t| t.get("eff_spec_top_k"))
                    .and_then(|x| x.as_usize())
            })
            .or(cfg.spec_top_k);
        let spec_adapt_active = telem
            .and_then(|t| t.get("spec_adapt_active"))
            .and_then(|x| x.as_bool())
            .unwrap_or(false);
        let parity_vs_dense = dense_hashes
            .and_then(|hs| hs.get(idx))
            .map(|h| h == &text_sha256)
            .unwrap_or(true);
        let parity_vs_verify_ref = verify_ref_hashes
            .and_then(|hs| hs.get(idx))
            .map(|h| h == &text_sha256)
            .unwrap_or(true);

        samples.push(ProbeRunSample {
            probe_id: probe.id.clone(),
            category: probe.category.clone(),
            expected_phase5_tps: probe.expected_phase5_tps,
            prompt_n,
            cache_n,
            eval_n,
            decode_steps,
            tg_tps,
            pp_tps,
            draft_proposed,
            draft_accepted,
            accept_rate,
            tok_per_step,
            draft_per_step,
            eff_spec_n_max,
            eff_spec_p_min,
            eff_spec_top_k,
            spec_adapt_active,
            ufffd_count,
            text_sha256,
            parity_vs_dense,
            parity_vs_verify_ref,
        });
    }

    let n = samples.len().max(1) as f64;
    let mean_tg_tps = samples.iter().map(|s| s.tg_tps).sum::<f64>() / n;
    let b1b2: Vec<f64> = samples
        .iter()
        .filter(|s| s.probe_id == "prose" || s.probe_id == "explainer" || s.category.starts_with("B1") || s.category.starts_with("B2"))
        .map(|s| s.tg_tps)
        .collect();
    let prose_explainer_mean_tps = if b1b2.is_empty() {
        mean_tg_tps
    } else {
        b1b2.iter().sum::<f64>() / (b1b2.len() as f64)
    };
    let py: Vec<f64> = samples
        .iter()
        .filter(|s| s.probe_id == "python" || s.category.starts_with("B3"))
        .map(|s| s.tg_tps)
        .collect();
    let python_tps = if py.is_empty() {
        mean_tg_tps
    } else {
        py.iter().sum::<f64>() / (py.len() as f64)
    };

    let total_eval_tokens: usize = samples.iter().map(|s| s.eval_n).sum();
    let total_draft_proposed: usize = samples.iter().map(|s| s.draft_proposed).sum();
    let total_draft_accepted: usize = samples.iter().map(|s| s.draft_accepted).sum();
    let total_decode_steps: usize = samples.iter().map(|s| s.decode_steps).sum();
    let mean_accept_rate = if total_draft_proposed > 0 {
        total_draft_accepted as f64 / total_draft_proposed as f64
    } else {
        0.0
    };
    let mean_tok_per_step = samples.iter().map(|s| s.tok_per_step).sum::<f64>() / n;
    let all_cache_zero = samples.iter().all(|s| s.cache_n == 0);
    let all_utf8_clean = samples.iter().all(|s| s.ufffd_count == 0);
    let all_dense_rollout_exact = samples.iter().all(|s| s.parity_vs_dense);
    let all_parity_ok = match cfg.parity_mode {
        ParityMode::StrictDenseRollout => all_dense_rollout_exact,
        ParityMode::S2VerifySelfConsistent => samples.iter().all(|s| s.parity_vs_verify_ref),
    };
    let spec_adapt_any_active = samples.iter().any(|s| s.spec_adapt_active);

    Ok(ArmSummary {
        label: arm_label(spec_n_max, spec_p_min),
        spec_n_max,
        spec_p_min,
        spec_top_k: cfg.spec_top_k,
        mean_tg_tps,
        prose_explainer_mean_tps,
        python_tps,
        total_eval_tokens,
        total_draft_proposed,
        total_draft_accepted,
        total_decode_steps,
        mean_accept_rate,
        mean_tok_per_step,
        all_cache_zero,
        all_utf8_clean,
        all_parity_ok,
        all_dense_rollout_exact,
        spec_adapt_any_active,
        gate_vs_incumbent: None,
        speedup_vs_incumbent: None,
        worst_prompt_ratio_vs_incumbent: None,
        samples,
    })
}

pub fn attach_gate_vs_incumbent(
    cand: &mut ArmSummary,
    inc: &ArmSummary,
    min_tokens_per_arm: usize,
) {
    let per_prompt: Vec<f64> = cand
        .samples
        .iter()
        .zip(inc.samples.iter())
        .map(|(c, b)| if b.tg_tps > 0.0 { c.tg_tps / b.tg_tps } else { 0.0 })
        .collect();
    let worst = per_prompt
        .iter()
        .copied()
        .min_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or(0.0);
    let scale_floor = |toks: usize| -> usize {
        if min_tokens_per_arm < GATE_MIN_TOKENS_PER_ARM && toks >= min_tokens_per_arm {
            GATE_MIN_TOKENS_PER_ARM
        } else {
            toks
        }
    };
    let report = GateReport {
        incumbent_tps: inc.mean_tg_tps,
        candidate_tps: cand.mean_tg_tps,
        per_prompt_speedup: per_prompt,
        accept_rate: cand.mean_accept_rate,
        tok_per_step: cand.mean_tok_per_step,
        draft_proposed: cand.total_draft_proposed,
        parity_ok: cand.all_parity_ok && cand.all_cache_zero,
        utf8_ok: cand.all_utf8_clean,
        incumbent_tokens: scale_floor(inc.total_eval_tokens),
        candidate_tokens: scale_floor(cand.total_eval_tokens),
    };
    cand.speedup_vs_incumbent = Some(report.speedup());
    cand.worst_prompt_ratio_vs_incumbent = Some(worst);
    cand.gate_vs_incumbent = Some(judge_gate(&report));
}

pub fn select_p_min_decision(
    incumbent: &ArmSummary,
    arm_a_runs: &[ArmSummary],
    min_promote_mean_tps: f64,
) -> PMinDecision {
    let mut best: Option<&ArmSummary> = None;
    for cand in arm_a_runs {
        if (cand.spec_p_min - incumbent.spec_p_min).abs() < 1e-6 {
            continue;
        }
        if cand.gate_vs_incumbent != Some(GateOutcome::Promote) {
            continue;
        }
        if cand.mean_tg_tps < min_promote_mean_tps {
            continue;
        }
        best = match best {
            None => Some(cand),
            Some(cur) => {
                if cand.mean_tg_tps > cur.mean_tg_tps + PARETO_TPS_TIE_EPS {
                    Some(cand)
                } else if (cand.mean_tg_tps - cur.mean_tg_tps).abs() <= PARETO_TPS_TIE_EPS
                    && cand.mean_accept_rate > cur.mean_accept_rate
                {
                    // Pareto tie-break: avoid selecting a lower-acceptance arm on bench noise.
                    Some(cand)
                } else {
                    Some(cur)
                }
            }
        };
    }
    if let Some(win) = best {
        PMinDecision::AdoptPMin {
            best_p_min: win.spec_p_min,
            mean_tps: win.mean_tg_tps,
            speedup_vs_050: win.speedup_vs_incumbent.unwrap_or(1.0),
            worst_prompt_ratio: win.worst_prompt_ratio_vs_incumbent.unwrap_or(1.0),
        }
    } else {
        PMinDecision::KeepDefault050 {
            incumbent_mean_tps: incumbent.mean_tg_tps,
            reason: format!(
                "no p_min != 0.50 cleared judge_gate (>= {:.2}x speedup, >= {:.2} per-prompt, >= {:.2} tok/s floor)",
                GATE_MIN_SPEEDUP, GATE_MIN_PER_PROMPT, min_promote_mean_tps
            ),
        }
    }
}

pub fn select_s3_route(reference_b16: &ArmSummary, arm_b_runs: &[ArmSummary]) -> S3RouteDecision {
    let valid_b8 = arm_b_runs
        .iter()
        .filter(|a| a.all_parity_ok && a.all_utf8_clean && a.all_cache_zero)
        .max_by(|a, b| {
            a.prose_explainer_mean_tps
                .partial_cmp(&b.prose_explainer_mean_tps)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    let Some(best_b8) = valid_b8 else {
        return S3RouteDecision::SkipS3ProceedToS2 {
            b8_best_p_min: 0.50,
            b8_b1b2_ratio: 0.0,
            b8_mean_ratio: 0.0,
            reason: "no valid parity-clean n_max=7 (B8) arm completed".to_string(),
        };
    };
    let b1b2_ratio = if reference_b16.prose_explainer_mean_tps > 0.0 {
        best_b8.prose_explainer_mean_tps / reference_b16.prose_explainer_mean_tps
    } else {
        0.0
    };
    let mean_ratio = if reference_b16.mean_tg_tps > 0.0 {
        best_b8.mean_tg_tps / reference_b16.mean_tg_tps
    } else {
        0.0
    };
    let py_ratio = if reference_b16.python_tps > 0.0 {
        best_b8.python_tps / reference_b16.python_tps
    } else {
        0.0
    };
    if b1b2_ratio >= GATE_MIN_SPEEDUP {
        S3RouteDecision::KeepS3CandidateAfterS2 {
            b8_best_p_min: best_b8.spec_p_min,
            b8_b1b2_ratio: b1b2_ratio,
            b8_python_ratio: py_ratio,
            reason: format!(
                "fixed n_max=7 (B8) lifted B1+B2 Prose/Explainer by {:.3}x (>= {:.2}x); re-test S3 adaptive tile after S2 shrinks B16 verify cost",
                b1b2_ratio, GATE_MIN_SPEEDUP
            ),
        }
    } else {
        S3RouteDecision::SkipS3ProceedToS2 {
            b8_best_p_min: best_b8.spec_p_min,
            b8_b1b2_ratio: b1b2_ratio,
            b8_mean_ratio: mean_ratio,
            reason: format!(
                "fixed n_max=7 (B8) B1+B2 ratio {:.3}x < {:.2}x ceiling vs n_max=15; skip S3 adaptive tile and proceed directly to S2",
                b1b2_ratio, GATE_MIN_SPEEDUP
            ),
        }
    }
}

pub fn run_s1_http_sweep(cfg: &SweepConfig) -> Result<S1SweepReport, String> {
    if cfg.probes.is_empty() {
        return Err("S1 sweep requires at least 1 probe".to_string());
    }
    let t0 = Instant::now();
    if cfg.warmup_tokens > 0 {
        let _ = post_clean_completion(
            cfg,
            &cfg.probes[0].prompt,
            cfg.warmup_tokens,
            cfg.arm_a_n_max,
            0.50,
        )?;
    }

    let eff_promote_floor = cfg.effective_promote_floor_tps();
    let abort_report = |status: CanaryStatus,
                        dense: ArmSummary,
                        inc: Option<ArmSummary>|
     -> S1SweepReport {
        S1SweepReport {
            timestamp: iso_timestamp_now(),
            base_url: cfg.base_url.clone(),
            canary_status: status,
            best_valid_arm_label: dense.label.clone(),
            best_valid_mean_tps: dense.mean_tg_tps,
            effective_promote_floor_tps: eff_promote_floor,
            parity_mode: cfg.parity_mode,
            dense_arm: dense,
            incumbent_arm: inc,
            arm_a_runs: Vec::new(),
            arm_b_runs: Vec::new(),
            p_min_decision: None,
            s3_route: None,
            target_80_tps: cfg.target_80_tps,
            meets_80_target: false,
            release_hold: true,
            elapsed_s: t0.elapsed().as_secs_f64(),
        }
    };

    // Step 1: Dense `b=1` canary (`spec_n_max = 0`, `cache_prompt = false`).
    let dense_arm = run_single_arm(cfg, 0, 0.50, None, None)?;
    let dense_hashes: Vec<String> = dense_arm
        .samples
        .iter()
        .map(|s| s.text_sha256.clone())
        .collect();
    if !dense_arm.all_cache_zero {
        return Ok(abort_report(
            CanaryStatus::AbortRollbackToBaseline(
                "Dense canary violated clean-slot isolation (cache_n != 0)".to_string(),
            ),
            dense_arm,
            None,
        ));
    }
    if !dense_arm.all_utf8_clean {
        return Ok(abort_report(
            CanaryStatus::AbortRollbackToBaseline(
                "Dense canary output contained U+FFFD replacement characters".to_string(),
            ),
            dense_arm,
            None,
        ));
    }
    if dense_arm.total_draft_proposed != 0 {
        return Ok(abort_report(
            CanaryStatus::AbortRollbackToBaseline(format!(
                "Dense spec_n_max=0 canary proposed {} draft tokens (expected 0)",
                dense_arm.total_draft_proposed
            )),
            dense_arm,
            None,
        ));
    }
    if dense_arm.mean_tg_tps < cfg.min_dense_tps {
        return Ok(abort_report(
            CanaryStatus::AbortRollbackToBaseline(format!(
                "Dense spec_n_max=0 mean {:.2} tok/s < {:.2} tok/s canary floor (<25s rollback to df3ea7e1)",
                dense_arm.mean_tg_tps, cfg.min_dense_tps
            )),
            dense_arm,
            None,
        ));
    }

    // Step 2: S0/S2 verify incumbent reproduction (`spec_n_max = 15`, `spec_p_min = 0.50`).
    let incumbent_arm = run_single_arm(cfg, cfg.arm_a_n_max, 0.50, Some(&dense_hashes), None)?;
    if !incumbent_arm.all_parity_ok || !incumbent_arm.all_utf8_clean || !incumbent_arm.all_cache_zero {
        return Ok(abort_report(
            CanaryStatus::AbortRollbackToBaseline(format!(
                "S0 incumbent ({}) failed parity/UTF-8/clean-slot gate (parity={}, utf8={}, cache_zero={})",
                incumbent_arm.label,
                incumbent_arm.all_parity_ok,
                incumbent_arm.all_utf8_clean,
                incumbent_arm.all_cache_zero
            )),
            dense_arm,
            Some(incumbent_arm),
        ));
    }
    if incumbent_arm.spec_adapt_any_active {
        return Ok(abort_report(
            CanaryStatus::AbortRollbackToBaseline(
                "spec_adapt was active during S1 sweep (confounds fixed n_max/p_min isolation)"
                    .to_string(),
            ),
            dense_arm,
            Some(incumbent_arm),
        ));
    }
    if incumbent_arm.mean_tg_tps < cfg.min_s0_mean_tps {
        return Ok(abort_report(
            CanaryStatus::AbortRollbackToBaseline(format!(
                "S0 incumbent mean {:.2} tok/s < {:.2} tok/s Phase-5 reproduction floor (<25s rollback)",
                incumbent_arm.mean_tg_tps, cfg.min_s0_mean_tps
            )),
            dense_arm,
            Some(incumbent_arm),
        ));
    }
    if cfg.strict_phase5_acc_floor {
        for (sample, probe) in incumbent_arm.samples.iter().zip(cfg.probes.iter()) {
            if let Some(exp_acc) = probe.expected_phase5_acc {
                if sample.accept_rate + LAB_ACC_DROP_ABORT_TOL < exp_acc {
                    return Ok(abort_report(
                        CanaryStatus::AbortRollbackToBaseline(format!(
                            "S0 incumbent probe '{}' accept_rate {:.3} dropped >= {:.3} below Phase-5 {:.3}",
                            probe.id, sample.accept_rate, LAB_ACC_DROP_ABORT_TOL, exp_acc
                        )),
                        dense_arm,
                        Some(incumbent_arm),
                    ));
                }
            }
        }
    }

    let b16_verify_hashes: Vec<String> = incumbent_arm
        .samples
        .iter()
        .map(|s| s.text_sha256.clone())
        .collect();

    // Step 3: Arm-A `p_min` grid at `spec_n_max = 15`.
    let mut arm_a_runs = Vec::with_capacity(cfg.arm_a_p_mins.len());
    let mut included_050 = false;
    for &pm in &cfg.arm_a_p_mins {
        if (pm - 0.50).abs() < 1e-6 && !included_050 {
            let mut inc_copy = incumbent_arm.clone();
            inc_copy.speedup_vs_incumbent = Some(1.0);
            inc_copy.worst_prompt_ratio_vs_incumbent = Some(1.0);
            arm_a_runs.push(inc_copy);
            included_050 = true;
            continue;
        }
        let mut arm = run_single_arm(
            cfg,
            cfg.arm_a_n_max,
            pm,
            Some(&dense_hashes),
            Some(&b16_verify_hashes),
        )?;
        attach_gate_vs_incumbent(&mut arm, &incumbent_arm, cfg.min_tokens_per_arm);
        arm_a_runs.push(arm);
    }
    if !included_050 {
        let mut inc_copy = incumbent_arm.clone();
        inc_copy.speedup_vs_incumbent = Some(1.0);
        inc_copy.worst_prompt_ratio_vs_incumbent = Some(1.0);
        arm_a_runs.insert(0, inc_copy);
    }

    let p_min_decision =
        select_p_min_decision(&incumbent_arm, &arm_a_runs, eff_promote_floor);
    let chosen_p_min = match &p_min_decision {
        PMinDecision::KeepDefault050 { .. } => 0.50f32,
        PMinDecision::AdoptPMin { best_p_min, .. } => *best_p_min,
    };
    let ref_b16 = arm_a_runs
        .iter()
        .find(|a| (a.spec_p_min - chosen_p_min).abs() < 1e-6)
        .unwrap_or(&incumbent_arm)
        .clone();

    // Step 4: Arm-B `spec_n_max = 7` (`B8` tile ceiling pre-bound).
    let mut b8_grid = cfg.arm_b_p_mins.clone();
    if !b8_grid.iter().any(|&p| (p - chosen_p_min).abs() < 1e-6) {
        b8_grid.push(chosen_p_min);
    }
    let mut arm_b_runs = Vec::with_capacity(b8_grid.len());
    let mut b8_ref_hashes: Option<Vec<String>> = None;
    for &pm in &b8_grid {
        let mut arm = run_single_arm(
            cfg,
            cfg.arm_b_n_max,
            pm,
            Some(&dense_hashes),
            b8_ref_hashes.as_deref(),
        )?;
        if b8_ref_hashes.is_none() {
            b8_ref_hashes = Some(arm.samples.iter().map(|s| s.text_sha256.clone()).collect());
        }
        attach_gate_vs_incumbent(&mut arm, &ref_b16, cfg.min_tokens_per_arm);
        arm_b_runs.push(arm);
    }
    let s3_route = select_s3_route(&ref_b16, &arm_b_runs);

    let mut best_valid_label = incumbent_arm.label.clone();
    let mut best_valid_tps = incumbent_arm.mean_tg_tps;
    for arm in arm_a_runs.iter().chain(arm_b_runs.iter()) {
        if arm.all_parity_ok
            && arm.all_utf8_clean
            && arm.all_cache_zero
            && !arm.spec_adapt_any_active
            && arm.mean_tg_tps > best_valid_tps
        {
            best_valid_tps = arm.mean_tg_tps;
            best_valid_label = arm.label.clone();
        }
    }
    let meets_80_target = best_valid_tps >= cfg.target_80_tps;

    Ok(S1SweepReport {
        timestamp: iso_timestamp_now(),
        base_url: cfg.base_url.clone(),
        canary_status: CanaryStatus::Pass,
        dense_arm,
        incumbent_arm: Some(incumbent_arm),
        arm_a_runs,
        arm_b_runs,
        p_min_decision: Some(p_min_decision),
        s3_route: Some(s3_route),
        best_valid_arm_label: best_valid_label,
        best_valid_mean_tps: best_valid_tps,
        effective_promote_floor_tps: eff_promote_floor,
        parity_mode: cfg.parity_mode,
        target_80_tps: cfg.target_80_tps,
        meets_80_target,
        // Phase-8 policy: never auto-lift release hold; <80 tok/s is hard-blocked and >=80 tok/s awaits human sign-off.
        release_hold: true,
        elapsed_s: t0.elapsed().as_secs_f64(),
    })
}

fn parse_f32_csv(raw: &str) -> Result<Vec<f32>, String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let v: f32 = t
            .parse()
            .map_err(|_| format!("invalid float '{}' in grid '{}'", t, raw))?;
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(format!("p_min '{}' out of [0.0, 1.0]", t));
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err("p_min grid must not be empty".to_string());
    }
    Ok(out)
}

fn load_probes_json(path: &Path) -> Result<Vec<SweepProbe>, String> {
    let txt = fs::read_to_string(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let val = json::parse(&txt).map_err(|e| format!("parse {}: {}", path.display(), e))?;
    let arr = val
        .as_arr()
        .ok_or_else(|| format!("{}: expected top-level JSON array", path.display()))?;
    let mut out = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let id = item
            .get("id")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("probe_{}", idx));
        let category = item
            .get("category")
            .and_then(|x| x.as_str())
            .unwrap_or("custom")
            .to_string();
        let prompt = item
            .get("prompt")
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("{}[{}]: missing 'prompt' string", path.display(), idx))?
            .to_string();
        out.push(SweepProbe {
            id,
            category,
            prompt,
            expected_phase5_tps: item.get("expected_tps").and_then(|x| x.as_f64()),
            expected_phase5_acc: item.get("expected_acc").and_then(|x| x.as_f64()),
        });
    }
    if out.is_empty() {
        return Err(format!("{}: probe array is empty", path.display()));
    }
    Ok(out)
}

fn print_dflash_sweep_help() {
    println!(
        "ferrum dflash-sweep — Phase-8 S1 zero-restart HTTP A/B sweep & causal gate judge\n\
         \n\
         Usage:\n\
           ferrum dflash-sweep --url <http://127.0.0.1:8080> [--lab-glimmer-tp2] [--out s1_report.json]\n\
         \n\
         Options:\n\
           --url URL                 Live ferrum HTTP base URL (default: http://127.0.0.1:8080)\n\
           --lab-glimmer-tp2         Enforce Lab Glimmer 30B TP=2 Phase-5 floors (Dense>=46.5, S0>=64.3, Promote>=66.80)\n\
           --bearer TOKEN            Optional Authorization Bearer token\n\
           --bearer-file PATH        Read Authorization Bearer token from file\n\
           --max-tokens N            Generated tokens per probe (default: 256)\n\
           --warmup-tokens N         Untimed clean-slot warmup tokens (default: 16; 0 disables)\n\
           --p-min-grid CSV          Arm-A n_max=15 p_min grid (default: 0.50,0.35,0.20,0.10,0.05,0.00)\n\
           --b8-p-min-grid CSV       Arm-B n_max=7 p_min grid (default: 0.50,0.15,0.00)\n\
           --spec-top-k K            Optional fixed selector_top_k override (1..=64)\n\
           --min-dense-tps F         Override Dense spec_n_max=0 canary floor\n\
           --min-s0-mean-tps F       Override S0 n_max=15,p_min=0.50 baseline floor\n\
           --min-promote-tps F       Override Arm-A promotion mean tok/s floor\n\
           --s1-incumbent-tps F      Dynamic S2/Phase-9 promotion anchor: enforce >= 1.03 * max(64.85, F)\n\
           --s2-parity               Two-tier parity (hard self-consistent verify + UTF-8; Dense SHA-256 informational)\n\
           --phase9-n7               Phase-9 Lab Glimmer TP=2 n7 anchor (Arm-A n_max=7 @ 74.06->76.28/80.0, two-tier parity)\n\
           --arm-a-n-max N           Override primary Arm-A spec_n_max (e.g. 7 or 15)\n\
           --arm-b-n-max N           Override comparison Arm-B spec_n_max (e.g. 15 or 7)\n\
           --target-tps F            Release-hold target tok/s (default: 80.0)\n\
           --prompts-json PATH       Optional JSON array of {{\"id\",\"category\",\"prompt\"}}\n\
           --out PATH                Write full JSON report atomically to PATH\n"
    );
}

pub fn run_cli(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_dflash_sweep_help();
        return 0;
    }
    let phase9_mode = args.iter().any(|a| a == "--phase9-n7");
    let lab_mode = args.iter().any(|a| a == "--lab-glimmer-tp2");
    let mut cfg = if phase9_mode {
        SweepConfig::lab_glimmer_tp2_phase9("http://127.0.0.1:8080")
    } else if lab_mode {
        SweepConfig::lab_glimmer_tp2("http://127.0.0.1:8080")
    } else {
        SweepConfig::generic_http("http://127.0.0.1:8080")
    };
    let mut out_path: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--lab-glimmer-tp2" | "--phase9-n7" => {
                i += 1;
            }
            "--arm-a-n-max" if i + 1 < args.len() => {
                cfg.arm_a_n_max = args[i + 1].parse().unwrap_or(cfg.arm_a_n_max);
                i += 2;
            }
            "--arm-b-n-max" if i + 1 < args.len() => {
                cfg.arm_b_n_max = args[i + 1].parse().unwrap_or(cfg.arm_b_n_max);
                i += 2;
            }
            "--url" if i + 1 < args.len() => {
                cfg.base_url = args[i + 1].trim_end_matches('/').to_string();
                i += 2;
            }
            "--bearer" if i + 1 < args.len() => {
                cfg.bearer_token = Some(args[i + 1].clone());
                i += 2;
            }
            "--bearer-file" if i + 1 < args.len() => {
                match fs::read_to_string(&args[i + 1]) {
                    Ok(s) => cfg.bearer_token = Some(s.trim().to_string()),
                    Err(e) => {
                        eprintln!("dflash-sweep: failed to read --bearer-file {}: {}", args[i + 1], e);
                        return 2;
                    }
                }
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                cfg.max_tokens = args[i + 1].parse().unwrap_or(256);
                i += 2;
            }
            "--warmup-tokens" if i + 1 < args.len() => {
                cfg.warmup_tokens = args[i + 1].parse().unwrap_or(16);
                i += 2;
            }
            "--p-min-grid" if i + 1 < args.len() => {
                match parse_f32_csv(&args[i + 1]) {
                    Ok(g) => cfg.arm_a_p_mins = g,
                    Err(e) => {
                        eprintln!("dflash-sweep: {}", e);
                        return 2;
                    }
                }
                i += 2;
            }
            "--b8-p-min-grid" if i + 1 < args.len() => {
                match parse_f32_csv(&args[i + 1]) {
                    Ok(g) => cfg.arm_b_p_mins = g,
                    Err(e) => {
                        eprintln!("dflash-sweep: {}", e);
                        return 2;
                    }
                }
                i += 2;
            }
            "--spec-top-k" if i + 1 < args.len() => {
                let k: usize = args[i + 1].parse().unwrap_or(0);
                if k >= 1 {
                    cfg.spec_top_k = Some(k);
                }
                i += 2;
            }
            "--min-dense-tps" if i + 1 < args.len() => {
                cfg.min_dense_tps = args[i + 1].parse().unwrap_or(cfg.min_dense_tps);
                i += 2;
            }
            "--min-s0-mean-tps" if i + 1 < args.len() => {
                cfg.min_s0_mean_tps = args[i + 1].parse().unwrap_or(cfg.min_s0_mean_tps);
                i += 2;
            }
            "--min-promote-tps" if i + 1 < args.len() => {
                cfg.min_promote_mean_tps = args[i + 1].parse().unwrap_or(cfg.min_promote_mean_tps);
                i += 2;
            }
            "--s1-incumbent-tps" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<f64>() {
                    cfg.s1_incumbent_mean_tps = Some(v);
                }
                i += 2;
            }
            "--s2-parity" => {
                cfg.parity_mode = ParityMode::S2VerifySelfConsistent;
                i += 1;
            }
            "--target-tps" if i + 1 < args.len() => {
                cfg.target_80_tps = args[i + 1].parse().unwrap_or(LAB_TARGET_80_TPS);
                i += 2;
            }
            "--prompts-json" if i + 1 < args.len() => {
                match load_probes_json(Path::new(&args[i + 1])) {
                    Ok(p) => cfg.probes = p,
                    Err(e) => {
                        eprintln!("dflash-sweep: {}", e);
                        return 2;
                    }
                }
                i += 2;
            }
            "--out" | "-o" if i + 1 < args.len() => {
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            other => {
                eprintln!("dflash-sweep: unknown or incomplete option '{}'", other);
                return 2;
            }
        }
    }

    match run_s1_http_sweep(&cfg) {
        Ok(rep) => {
            let js = rep.to_json();
            if let Some(ref p) = out_path {
                if let Err(e) = atomic_write_str(p, &js) {
                    eprintln!("dflash-sweep: failed writing {}: {}", p.display(), e);
                    return 1;
                }
            }
            println!("{}", js);
            match rep.canary_status {
                CanaryStatus::Pass => 0,
                CanaryStatus::AbortRollbackToBaseline(_) => 3,
            }
        }
        Err(e) => {
            eprintln!("dflash-sweep error: {}", e);
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    struct MockRule {
        tps_prose: f64,
        tps_explainer: f64,
        tps_python: f64,
        acc_prose: f64,
        acc_explainer: f64,
        acc_python: f64,
        corrupt_text: Option<&'static str>,
        forced_cache_n: usize,
    }

    fn spawn_mock_s1_server(
        expected_reqs: usize,
        rules: BTreeMap<(usize, usize), MockRule>,
    ) -> (
        String,
        Arc<Mutex<Vec<json::Val>>>,
        std::thread::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_bg = Arc::clone(&seen);

        let handle = std::thread::spawn(move || {
            let mut handled = 0usize;
            while handled < expected_reqs {
                let Ok((mut sock, _)) = listener.accept() else {
                    break;
                };
                let _ = sock.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                loop {
                    if handled >= expected_reqs {
                        break;
                    }
                    let Ok( cloned ) = sock.try_clone() else {
                        break;
                    };
                    let mut rdr = BufReader::new(cloned);
                    let mut req_line = String::new();
                    if rdr.read_line(&mut req_line).unwrap_or(0) == 0 || req_line.trim().is_empty() {
                        break;
                    }
                    let mut content_len = 0usize;
                    let mut close_conn = false;
                    loop {
                        let mut hdr = String::new();
                        if rdr.read_line(&mut hdr).unwrap_or(0) == 0 || hdr == "\r\n" || hdr == "\n" {
                            break;
                        }
                        if let Some((k, v)) = hdr.split_once(':') {
                            if k.trim().eq_ignore_ascii_case("content-length") {
                                content_len = v.trim().parse().unwrap_or(0);
                            } else if k.trim().eq_ignore_ascii_case("connection")
                                && v.to_ascii_lowercase().contains("close")
                            {
                                close_conn = true;
                            }
                        }
                    }
                    let mut body = vec![0u8; content_len];
                    if content_len > 0 && rdr.read_exact(&mut body).is_err() {
                        break;
                    }
                    let v = json::parse(&String::from_utf8_lossy(&body)).unwrap();
                    seen_bg.lock().unwrap().push(v.clone());

                    let n_max = v.get("spec_n_max").and_then(|x| x.as_usize()).unwrap_or(15);
                    let p_min_key = (v.get("spec_p_min").and_then(|x| x.as_f64()).unwrap_or(0.5)
                        * 100.0)
                        .round() as usize;
                    let max_toks = v.get("max_tokens").and_then(|x| x.as_usize()).unwrap_or(256);
                    let prompt = v
                        .get("messages")
                        .and_then(|m| m.as_arr())
                        .and_then(|a| a.first())
                        .and_then(|m| m.get("content"))
                        .and_then(|c| c.as_str())
                        .unwrap_or("");

                    let rule = rules
                        .get(&(n_max, p_min_key))
                        .or_else(|| rules.get(&(n_max, 50)))
                        .expect("missing mock rule");
                    let (tps, acc, tag) = if prompt.contains("architectural essay") {
                        (rule.tps_prose, rule.acc_prose, "PROSE_CANONICAL_256")
                    } else if prompt.contains("lossless speculative decoding") {
                        (rule.tps_explainer, rule.acc_explainer, "EXPLAINER_CANONICAL_256")
                    } else {
                        (rule.tps_python, rule.acc_python, "PYTHON_CANONICAL_256")
                    };
                    let out_text = rule
                        .corrupt_text
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| format!("deterministic_greedy_output::{}", tag));

                    let (steps, proposed, accepted) = if n_max == 0 {
                        (max_toks.saturating_sub(1), 0usize, 0usize)
                    } else {
                        let mean_accept = (n_max as f64) * acc;
                        let st = (((max_toks.saturating_sub(1)) as f64) / (1.0 + mean_accept))
                            .ceil()
                            .max(1.0) as usize;
                        let prop = st * n_max;
                        let acc_n = ((prop as f64) * acc).round() as usize;
                        (st, prop, acc_n.min(max_toks.saturating_sub(1)))
                    };

                    let resp_json = format!(
                        "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"length\"}}],\"timings\":{{\"cache_n\":{},\"prompt_n\":48,\"prompt_ms\":25.0,\"prompt_per_second\":1920.0,\"predicted_n\":{},\"predicted_ms\":1000.0,\"predicted_per_second\":{:.4},\"draft_n\":{},\"draft_n_accepted\":{},\"decode_steps\":{},\"spec_n_max\":{},\"spec_p_min\":{:.4}}},\"ferrum_telemetry\":{{\"slot_id\":0,\"reuse_n\":{},\"decode_steps\":{},\"eff_spec_n_max\":{},\"eff_spec_p_min\":{:.4},\"spec_adapt_active\":false}}}}",
                        out_text,
                        rule.forced_cache_n,
                        max_toks,
                        tps,
                        proposed,
                        accepted,
                        steps,
                        n_max,
                        (p_min_key as f64) / 100.0,
                        rule.forced_cache_n,
                        steps,
                        n_max,
                        (p_min_key as f64) / 100.0,
                    );
                    let wire = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_json.len(),
                        resp_json
                    );
                    let _ = sock.write_all(wire.as_bytes());
                    let _ = sock.flush();
                    handled += 1;
                    if close_conn || true {
                        break;
                    }
                }
            }
        });
        (format!("http://127.0.0.1:{}", addr.port()), seen, handle)
    }

    fn base_phase5_rules() -> BTreeMap<(usize, usize), MockRule> {
        let mut m = BTreeMap::new();
        m.insert(
            (0, 50),
            MockRule {
                tps_prose: 46.82,
                tps_explainer: 46.78,
                tps_python: 46.86,
                acc_prose: 0.0,
                acc_explainer: 0.0,
                acc_python: 0.0,
                corrupt_text: None,
                forced_cache_n: 0,
            },
        );
        m.insert(
            (15, 50),
            MockRule {
                tps_prose: LAB_PHASE5_PROSE_TPS,
                tps_explainer: LAB_PHASE5_EXPLAINER_TPS,
                tps_python: LAB_PHASE5_PYTHON_TPS,
                acc_prose: LAB_PHASE5_PROSE_ACC,
                acc_explainer: LAB_PHASE5_EXPLAINER_ACC,
                acc_python: LAB_PHASE5_PYTHON_ACC,
                corrupt_text: None,
                forced_cache_n: 0,
            },
        );
        for &(pm, scale, acc_drop) in &[
            (35usize, 0.995, 0.015),
            (20usize, 0.965, 0.035),
            (10usize, 0.930, 0.055),
            (5usize, 0.905, 0.070),
            (0usize, 0.880, 0.085),
        ] {
            m.insert(
                (15, pm),
                MockRule {
                    tps_prose: LAB_PHASE5_PROSE_TPS * scale,
                    tps_explainer: LAB_PHASE5_EXPLAINER_TPS * scale,
                    tps_python: LAB_PHASE5_PYTHON_TPS * scale,
                    acc_prose: LAB_PHASE5_PROSE_ACC - acc_drop,
                    acc_explainer: LAB_PHASE5_EXPLAINER_ACC - acc_drop,
                    acc_python: LAB_PHASE5_PYTHON_ACC - acc_drop,
                    corrupt_text: None,
                    forced_cache_n: 0,
                },
            );
        }
        for &pm in &[50usize, 15, 0] {
            m.insert(
                (7, pm),
                MockRule {
                    tps_prose: 61.50,     // +0.9% (< +3%)
                    tps_explainer: 52.80, // +1.6% (< +3%)
                    tps_python: 74.10,
                    acc_prose: 0.360,
                    acc_explainer: 0.290,
                    acc_python: 0.510,
                    corrupt_text: None,
                    forced_cache_n: 0,
                },
            );
        }
        m
    }

    #[test]
    fn phase8_s1_default_lab_constants_and_non_duplication_invariants() {
        let lo = crate::model::LoadOptions::default();
        assert!(
            (lo.spec_draft_p_min - 0.5).abs() < 1e-6,
            "Phase-8 S0/S1 default spec_draft_p_min must stay 0.5"
        );
        let sp = crate::sampler::SamplingParams::default();
        assert!(
            sp.cache_prompt,
            "SamplingParams::default().cache_prompt must stay true for normal traffic"
        );
        assert_eq!(sp.spec_n_max_override, None);
        assert_eq!(sp.spec_top_k_override, None);
        assert_eq!(sp.spec_p_min_override, None);

        assert!((GATE_MIN_SPEEDUP - 1.03).abs() < 1e-9);
        assert!((GATE_MIN_PER_PROMPT - 0.92).abs() < 1e-9);
        assert!((GATE_MIN_TOK_PER_STEP - 1.05).abs() < 1e-9);
        assert_eq!(GATE_MIN_TOKENS_PER_ARM, 128);
        assert!((LAB_MIN_PROMOTE_MEAN_TPS - 66.80).abs() < 1e-9);
        assert_eq!(DEFAULT_ARM_A_P_MIN_GRID, [0.50, 0.35, 0.20, 0.10, 0.05, 0.00]);
        assert_eq!(DEFAULT_ARM_B_P_MIN_GRID, [0.50, 0.15, 0.00]);
    }

    #[test]
    fn phase8_s1_keep_p_min_050_when_lower_p_min_regresses_and_skip_s3_when_b8_lags() {
        // 1 warmup + 3 dense + 3 inc + 5*3 armA + 3*3 armB = 31 HTTP requests.
        let rules = base_phase5_rules();
        let (url, seen, handle) = spawn_mock_s1_server(31, rules);
        let cfg = SweepConfig::lab_glimmer_tp2(&url);
        let rep = run_s1_http_sweep(&cfg).unwrap();
        handle.join().unwrap();

        assert_eq!(rep.canary_status, CanaryStatus::Pass);
        assert!(
            matches!(rep.p_min_decision, Some(PMinDecision::KeepDefault050 { .. })),
            "expected KeepDefault050, got {:?}",
            rep.p_min_decision
        );
        assert!(
            matches!(rep.s3_route, Some(S3RouteDecision::SkipS3ProceedToS2 { .. })),
            "expected SkipS3ProceedToS2 when B8 < +3% on B1+B2, got {:?}",
            rep.s3_route
        );
        assert!(!rep.meets_80_target);
        assert!(rep.release_hold, "release_hold must stay active");

        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), 31);
        for rq in reqs.iter() {
            assert_eq!(
                rq.get("cache_prompt").and_then(|x| x.as_bool()),
                Some(false),
                "every S1 HTTP sweep request must enforce cache_prompt=false"
            );
            assert_eq!(rq.get("temperature").and_then(|x| x.as_f64()), Some(0.0));
        }
        let js = rep.to_json();
        assert!(js.contains("\"verdict\":\"KEEP_P_MIN_050\""));
        assert!(js.contains("\"verdict\":\"SKIP_S3_PROCEED_TO_S2\""));
        assert!(js.contains("\"release_hold\":true"));
    }

    #[test]
    fn phase8_s1_adopt_p_min_pareto_and_keep_s3_when_b8_lifts_b1b2() {
        let mut rules = base_phase5_rules();
        // Make p_min=0.35 and p_min=0.20 both beat 66.80 tok/s within 0.08 tok/s tie window,
        // with p_min=0.35 holding higher acceptance -> Pareto tie-breaker MUST pick 0.35!
        rules.insert(
            (15, 35),
            MockRule {
                tps_prose: 64.20,
                tps_explainer: 55.10,
                tps_python: 83.90, // mean = 67.73 >= 66.80
                acc_prose: 0.335,
                acc_explainer: 0.268,
                acc_python: 0.472,
                corrupt_text: None,
                forced_cache_n: 0,
            },
        );
        rules.insert(
            (15, 20),
            MockRule {
                tps_prose: 64.25,
                tps_explainer: 55.15,
                tps_python: 83.95, // mean = 67.78 (within 0.05 <= 0.15 tie eps, but lower acc!)
                acc_prose: 0.260,
                acc_explainer: 0.205,
                acc_python: 0.390,
                corrupt_text: None,
                forced_cache_n: 0,
            },
        );
        // Also make n_max=7 at p_min=0.35 lift B1+B2 by +7.5% (>= 1.03x) while even crossing 80 mean
        // on Python -> verifies KeepS3CandidateAfterS2 AND release_hold stays true even if >= 80!
        for &pm in &[50usize, 35, 15, 0] {
            rules.insert(
                (7, pm),
                MockRule {
                    tps_prose: 78.50,
                    tps_explainer: 74.20,
                    tps_python: 89.40, // mean = 80.70 >= 80.0!
                    acc_prose: 0.420,
                    acc_explainer: 0.370,
                    acc_python: 0.540,
                    corrupt_text: None,
                    forced_cache_n: 0,
                },
            );
        }
        // chosen_p_min=0.35 adds 1 extra B8 arm (4*3 = 12 -> total 34 requests).
        let (url, _seen, handle) = spawn_mock_s1_server(34, rules);
        let cfg = SweepConfig::lab_glimmer_tp2(&url);
        let rep = run_s1_http_sweep(&cfg).unwrap();
        handle.join().unwrap();

        match rep.p_min_decision {
            Some(PMinDecision::AdoptPMin { best_p_min, .. }) => {
                assert!(
                    (best_p_min - 0.35).abs() < 1e-5,
                    "Pareto tie-breaker must select higher-acc p_min=0.35 over noisy p_min=0.20, got {}",
                    best_p_min
                );
            }
            other => panic!("expected AdoptPMin(0.35), got {:?}", other),
        }
        assert!(matches!(
            rep.s3_route,
            Some(S3RouteDecision::KeepS3CandidateAfterS2 { .. })
        ));
        assert!(rep.meets_80_target);
        assert!(
            rep.release_hold,
            "release_hold must remain true awaiting human sign-off even above 80 tok/s"
        );
    }

    #[test]
    fn phase8_s1_aborts_immediately_on_dense_canary_regression() {
        let mut rules = base_phase5_rules();
        // Simulate Phase-6 sxq[640] occupancy regression: Dense drops to 34.29 tok/s (< 46.5).
        rules.insert(
            (0, 50),
            MockRule {
                tps_prose: 34.29,
                tps_explainer: 34.25,
                tps_python: 34.33,
                acc_prose: 0.0,
                acc_explainer: 0.0,
                acc_python: 0.0,
                corrupt_text: None,
                forced_cache_n: 0,
            },
        );
        // Only 1 warmup + 3 dense = 4 requests should run before immediate abort!
        let (url, seen, handle) = spawn_mock_s1_server(4, rules);
        let cfg = SweepConfig::lab_glimmer_tp2(&url);
        let rep = run_s1_http_sweep(&cfg).unwrap();
        handle.join().unwrap();

        assert!(matches!(
            rep.canary_status,
            CanaryStatus::AbortRollbackToBaseline(_)
        ));
        assert_eq!(seen.lock().unwrap().len(), 4);
        assert!(rep.to_json().contains("ABORT_ROLLBACK_TO_DF3EA7E1"));
    }

    #[test]
    fn phase8_s1_rejects_1tok_greedy_sha256_mismatch_despite_high_tps() {
        let mut rules = base_phase5_rules();
        // Candidate p_min=0.35 claims 92 tok/s, but alters 1 greedy token vs Dense spec_n_max=0!
        rules.insert(
            (15, 35),
            MockRule {
                tps_prose: 92.0,
                tps_explainer: 90.0,
                tps_python: 95.0,
                acc_prose: 0.55,
                acc_explainer: 0.52,
                acc_python: 0.62,
                corrupt_text: Some("MISMATCHED_1_TOKEN_GREEDY_STREAM"),
                forced_cache_n: 0,
            },
        );
        let (url, _seen, handle) = spawn_mock_s1_server(31, rules);
        let cfg = SweepConfig::lab_glimmer_tp2(&url);
        let rep = run_s1_http_sweep(&cfg).unwrap();
        handle.join().unwrap();

        let arm_035 = rep
            .arm_a_runs
            .iter()
            .find(|a| (a.spec_p_min - 0.35).abs() < 1e-5)
            .unwrap();
        assert!(!arm_035.all_parity_ok);
        assert!(matches!(
            arm_035.gate_vs_incumbent,
            Some(GateOutcome::RejectParity(_))
        ));
        assert!(matches!(
            rep.p_min_decision,
            Some(PMinDecision::KeepDefault050 { .. })
        ));
    }

    #[test]
    fn phase8_s1_gpu_dflash2_ram_cache_guard_and_multi_prompt_sweep_parity() {
        use crate::gguf::{GgufBuilder, GgufValue};
        use crate::hybrid::{BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode};
        use crate::model::{LoadOptions, Model};
        use crate::server::{complete_chat_value, ServerState};

        let probe = HybridEngine::init(BackendChoice::Auto, None, 2, None);
        if probe.gpu.as_ref().and_then(|g| g.as_stream_device()).is_none() {
            return;
        }
        drop(probe);

        let (vocab, embd, n_heads, n_kv, head_dim, ff) =
            (128usize, 256usize, 8usize, 4usize, 64usize, 512usize);
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let mut rng = 0x5180_4091u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.05
        };
        let mut rv = |n: usize| -> Vec<f32> { (0..n).map(|_| rf()).collect() };
        let ones = vec![1.0f32; embd];
        let ones_hd = vec![1.0f32; head_dim];
        let tokens: Vec<GgufValue> = (0..vocab)
            .map(|i| GgufValue::Str(format!(" w{}", i)))
            .collect();

        let mut tb = GgufBuilder::new()
            .kv_str("general.architecture", "muse-glimmer")
            .kv_str("general.name", "mini-muse-phase8-s1")
            .kv_u32("muse-glimmer.embedding_length", embd as u32)
            .kv_u32("muse-glimmer.block_count", 4)
            .kv_u32("muse-glimmer.feed_forward_length", ff as u32)
            .kv_u32("muse-glimmer.attention.head_count", n_heads as u32)
            .kv_u32("muse-glimmer.attention.head_count_kv", n_kv as u32)
            .kv_u32("muse-glimmer.attention.key_length", head_dim as u32)
            .kv_u32("muse-glimmer.rope.dimension_count", head_dim as u32)
            .kv_f32("muse-glimmer.rope.freq_base", 500000.0)
            .kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_f32("muse-glimmer.logit_scale", 0.25)
            .kv_f32("muse-glimmer.final_logit_softcapping", 20.0)
            .kv_u32("muse-glimmer.attention.sliding_window", 32)
            .kv_arr(
                "muse-glimmer.attention.sliding_window_pattern",
                vec![true, true, true, false]
                    .into_iter()
                    .map(GgufValue::Bool)
                    .collect(),
            )
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens.clone())
            .kv_u32("tokenizer.ggml.eos_token_id", 2)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &rv(vocab * embd))
            .tensor_f32("output.weight", vec![embd, vocab], &rv(vocab * embd))
            .tensor_f32("output_norm.weight", vec![embd], &ones);
        for l in 0..4usize {
            let p = format!("blk.{}", l);
            tb = tb
                .tensor_f32(&format!("{}.attn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.attn_q.weight", p), vec![embd, q_dim], &rv(embd * q_dim))
                .tensor_f32(&format!("{}.attn_gate.weight", p), vec![embd, q_dim], &rv(embd * q_dim))
                .tensor_f32(&format!("{}.attn_k.weight", p), vec![embd, kv_dim], &rv(embd * kv_dim))
                .tensor_f32(&format!("{}.attn_v.weight", p), vec![embd, kv_dim], &rv(embd * kv_dim))
                .tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![head_dim], &ones_hd)
                .tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![head_dim], &ones_hd)
                .tensor_f32(&format!("{}.attn_output.weight", p), vec![q_dim, embd], &rv(q_dim * embd))
                .tensor_f32(&format!("{}.attn_post_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.ffn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.ffn_gate.weight", p), vec![embd, ff], &rv(embd * ff))
                .tensor_f32(&format!("{}.ffn_up.weight", p), vec![embd, ff], &rv(embd * ff))
                .tensor_f32(&format!("{}.ffn_down.weight", p), vec![ff, embd], &rv(ff * embd))
                .tensor_f32(&format!("{}.ffn_post_norm.weight", p), vec![embd], &ones);
        }

        let (df_layers, df_heads, df_kv, df_hd, df_ff) = (2usize, 4usize, 2usize, 64usize, 512usize);
        let df_q = df_heads * df_hd;
        let df_kvd = df_kv * df_hd;
        let in_dim = 2 * embd;
        let conv_rows = 2 * 2 * (embd / 16);
        let mut conv_base = vec![0.0f32; embd * 2 * 2];
        for side in 0..2 {
            for c in 0..embd {
                conv_base[(side * 2) * embd + c] = 1.0;
                conv_base[(side * 2 + 1) * embd + c] = 0.05;
            }
        }
        let mut db = GgufBuilder::new()
            .kv_str("general.architecture", "dflash")
            .kv_str("general.name", "mini-dflash2-s1")
            .kv_u32("dflash.block_count", df_layers as u32)
            .kv_u32("dflash.embedding_length", embd as u32)
            .kv_u32("dflash.feed_forward_length", df_ff as u32)
            .kv_u32("dflash.attention.head_count", df_heads as u32)
            .kv_u32("dflash.attention.head_count_kv", df_kv as u32)
            .kv_u32("dflash.attention.key_length", df_hd as u32)
            .kv_f32("dflash.rope.freq_base", 500000.0)
            .kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_u32("dflash.block_size", 16)
            .kv_u32("dflash.conv_kernel_size", 2)
            .kv_u32("dflash.conv_group_size", 16)
            .kv_u32("dflash.selector_rank", 16)
            .kv_u32("dflash.selector_top_k", 4)
            .kv_u32("dflash.attention.sliding_window", 64)
            .kv_u32("dflash.attention.causal", 0)
            .kv_arr("dflash.target_layers", vec![GgufValue::I32(1), GgufValue::I32(3)])
            .kv_u32("tokenizer.ggml.mask_token_id", 3)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .tensor_f32("fc.weight", vec![in_dim, embd], &rv(in_dim * embd))
            .tensor_f32("enc.output_norm.weight", vec![embd], &ones)
            .tensor_f32("output_norm.weight", vec![embd], &ones)
            .tensor_f32("selector_hidden.weight", vec![embd, 16], &rv(embd * 16))
            .tensor_f32("selector_predecessor.weight", vec![16, vocab], &rv(16 * vocab))
            .tensor_f32("selector_successor.weight", vec![16, vocab], &rv(16 * vocab));
        for l in 0..df_layers {
            let p = format!("blk.{}", l);
            db = db
                .tensor_f32(&format!("{}.attn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.attn_conv_proj.weight", p), vec![embd, conv_rows], &rv(embd * conv_rows))
                .tensor_f32(&format!("{}.attn_conv_base", p), vec![embd, 2, 2], &conv_base)
                .tensor_f32(&format!("{}.attn_q.weight", p), vec![embd, df_q], &rv(embd * df_q))
                .tensor_f32(&format!("{}.attn_k.weight", p), vec![embd, df_kvd], &rv(embd * df_kvd))
                .tensor_f32(&format!("{}.attn_v.weight", p), vec![embd, df_kvd], &rv(embd * df_kvd))
                .tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![df_hd], &ones_hd)
                .tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![df_hd], &ones_hd)
                .tensor_f32(&format!("{}.attn_output.weight", p), vec![df_q, embd], &rv(df_q * embd))
                .tensor_f32(&format!("{}.ffn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.ffn_conv_proj.weight", p), vec![embd, conv_rows], &rv(embd * conv_rows))
                .tensor_f32(&format!("{}.ffn_conv_base", p), vec![embd, 2, 2], &conv_base)
                .tensor_f32(&format!("{}.ffn_gate.weight", p), vec![embd, df_ff], &rv(embd * df_ff))
                .tensor_f32(&format!("{}.ffn_up.weight", p), vec![embd, df_ff], &rv(embd * df_ff))
                .tensor_f32(&format!("{}.ffn_down.weight", p), vec![df_ff, embd], &rv(df_ff * embd));
        }

        let dir = std::env::temp_dir().join(format!("ferrum_phase8_s1_gpu_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let t_path = dir.join("target.gguf");
        let df_path = dir.join("dflash.gguf");
        std::fs::write(&t_path, tb.build()).unwrap();
        std::fs::write(&df_path, db.build()).unwrap();

        let eng_tp = HybridEngine::init_multi(
            BackendChoice::Auto,
            DeviceSpec::Pair(0, 0),
            MultiGpuMode::Tp,
            None,
            2,
            None,
        );
        let mut opts = LoadOptions::default();
        opts.n_slots = 1;
        opts.n_ctx = 128;
        opts.unified_kv = true;
        opts.kv_ram_cache_mb = 64; // Enabled! Must be safely bypassed when has_gpu_dflash() is true.
        opts.draft_model_path = Some(df_path);
        let model = Arc::new(Model::load(&t_path, eng_tp, opts, Some("mini-s1-tp2".into())).unwrap());
        assert!(model.has_gpu_dflash());

        let st = Arc::new(ServerState::new_with_options(Arc::clone(&model), None, true, None));
        let p_a = " w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17 w18 w19 w20 w21";
        let p_b = " w30 w31 w32 w33 w34 w35 w36 w37 w38 w39 w40 w41 w42 w43 w44 w45 w46 w47";

        let call = |prompt: &str, n_max: usize, p_min: f64| -> (String, usize) {
            let body = format!(
                "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}],\"temperature\":0.0,\"max_tokens\":10,\"cache_prompt\":false,\"spec_n_max\":{},\"spec_p_min\":{:.2}}}",
                prompt, n_max, p_min
            );
            let r = complete_chat_value(&st, &json::parse(&body).unwrap(), true).unwrap();
            let txt = extract_visible_choice_text(&r);
            let cn = r
                .get("timings")
                .and_then(|t| t.get("cache_n"))
                .and_then(|x| x.as_usize())
                .unwrap_or(999);
            (txt, cn)
        };

        let (dense_a, ca0) = call(p_a, 0, 0.50);
        let (dense_b, cb0) = call(p_b, 0, 0.50);
        assert_eq!(ca0, 0);
        assert_eq!(cb0, 0);
        assert_eq!(
            model.ram_peek_lcp(&[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]),
            0,
            "RAM KV cache must stay inactive when has_gpu_dflash() is true"
        );

        // Interleave PromptA -> PromptB -> PromptA across n_max in {15, 7, 0} & p_min in {0.50, 0.00}!
        for &(nm, pm) in &[(15usize, 0.50), (15, 0.00), (7, 0.50), (7, 0.00), (0, 0.50)] {
            let (ta, ca) = call(p_a, nm, pm);
            let (tb_out, cb) = call(p_b, nm, pm);
            let (ta_again, ca2) = call(p_a, nm, pm);
            assert_eq!(ca, 0);
            assert_eq!(cb, 0);
            assert_eq!(ca2, 0);
            assert_eq!(ta, dense_a, "PromptA greedy parity mismatch at n_max={} p_min={}", nm, pm);
            assert_eq!(tb_out, dense_b, "PromptB greedy parity mismatch at n_max={} p_min={}", nm, pm);
            assert_eq!(ta_again, dense_a, "PromptA post-PromptB order-invariance mismatch at n_max={} p_min={}", nm, pm);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn phase8_s2_two_tier_parity_accepts_consistent_b16_tiebreak_and_rejects_broken_verify() {
        // Simulate S2 `b=16` (`BF16 Flag-AR` + `dp4a_u8s8`) producing a near-tied 1-ULP rollout string
        // (`S2_B16_LOSSLESS_VERIFY_STREAM`) across all `n_max=15` `p_min` arms that differs from Dense `b=1`,
        // while `p_min=0.20` intentionally corrupts verify self-consistency (`BROKEN_VERIFY_RULE_STREAM`).
        let mut rules = base_phase5_rules();
        for &(pm, scale) in &[(50usize, 1.07), (35, 1.13), (10, 1.09), (5, 1.05), (0, 1.01)] {
            rules.insert(
                (15, pm),
                MockRule {
                    tps_prose: LAB_PHASE5_PROSE_TPS * scale,
                    tps_explainer: LAB_PHASE5_EXPLAINER_TPS * scale,
                    tps_python: LAB_PHASE5_PYTHON_TPS * scale,
                    acc_prose: LAB_PHASE5_PROSE_ACC,
                    acc_explainer: LAB_PHASE5_EXPLAINER_ACC,
                    acc_python: LAB_PHASE5_PYTHON_ACC,
                    corrupt_text: Some("S2_B16_LOSSLESS_VERIFY_STREAM"),
                    forced_cache_n: 0,
                },
            );
        }
        rules.insert(
            (15, 20),
            MockRule {
                tps_prose: 95.0,
                tps_explainer: 92.0,
                tps_python: 99.0,
                acc_prose: 0.50,
                acc_explainer: 0.45,
                acc_python: 0.60,
                corrupt_text: Some("BROKEN_VERIFY_RULE_STREAM"),
                forced_cache_n: 0,
            },
        );

        let (url, _seen, handle) = spawn_mock_s1_server(34, rules);
        let mut cfg = SweepConfig::lab_glimmer_tp2(&url);
        cfg.parity_mode = ParityMode::S2VerifySelfConsistent;
        cfg.s1_incumbent_mean_tps = Some(68.00); // Dynamic S2 floor = 68.00 * 1.03 = 70.04 tok/s
        assert!((cfg.effective_promote_floor_tps() - 68.00 * 1.03).abs() < 1e-6);

        let rep = run_s1_http_sweep(&cfg).unwrap();
        handle.join().unwrap();

        assert_eq!(rep.canary_status, CanaryStatus::Pass);
        let inc = rep.incumbent_arm.as_ref().unwrap();
        assert!(inc.all_parity_ok, "Tier-1 self-consistent verify must pass");
        assert!(
            !inc.all_dense_rollout_exact,
            "Tier-2 Dense rollout divergence must still be faithfully recorded in telemetry"
        );

        let broken_020 = rep
            .arm_a_runs
            .iter()
            .find(|a| (a.spec_p_min - 0.20).abs() < 1e-5)
            .unwrap();
        assert!(!broken_020.all_parity_ok, "Broken verify rule at p_min=0.20 MUST fail Tier-1 parity");
        assert!(matches!(
            broken_020.gate_vs_incumbent,
            Some(GateOutcome::RejectParity(_))
        ));

        match rep.p_min_decision {
            Some(PMinDecision::AdoptPMin { best_p_min, mean_tps, .. }) => {
                assert!((best_p_min - 0.35).abs() < 1e-5);
                assert!(mean_tps >= 70.04);
            }
            other => panic!("expected AdoptPMin(0.35) under S2 two-tier parity, got {:?}", other),
        }
        assert!(rep.release_hold);
    }

    #[test]
    fn phase9_n7_sweep_config_and_cache_prompt_dflash_kv_sync_isolation() {
        use crate::gguf::{GgufBuilder, GgufValue};
        use crate::hybrid::{BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode};
        use crate::model::{LoadOptions, Model};
        use crate::server::{complete_chat_value, ServerState};

        let cfg9 = SweepConfig::lab_glimmer_tp2_phase9("http://127.0.0.1:8080");
        assert_eq!(cfg9.arm_a_n_max, 7);
        assert_eq!(cfg9.arm_b_n_max, 15);
        assert_eq!(cfg9.parity_mode, ParityMode::S2VerifySelfConsistent);
        assert!((cfg9.effective_promote_floor_tps() - LAB_PHASE8_N7_MEAN_TPS * 1.03).abs() < 1e-6);
        assert_eq!(cfg9.probes[0].expected_phase5_tps, Some(LAB_PHASE8_N7_PROSE_TPS));
        assert_eq!(cfg9.probes[1].expected_phase5_tps, Some(LAB_PHASE8_N7_EXPLAINER_TPS));
        assert_eq!(cfg9.probes[2].expected_phase5_tps, Some(LAB_PHASE8_N7_PYTHON_TPS));

        let probe = HybridEngine::init(BackendChoice::Auto, None, 2, None);
        if probe.gpu.as_ref().and_then(|g| g.as_stream_device()).is_none() {
            return;
        }
        drop(probe);

        let (vocab, embd, n_heads, n_kv, head_dim, ff) =
            (128usize, 256usize, 8usize, 4usize, 64usize, 512usize);
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let mut rng = 0x5909_4098u32;
        let mut rf = || -> f32 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (((rng >> 16) as f32) / 32768.0 - 1.0) * 0.05
        };
        let mut rv = |n: usize| -> Vec<f32> { (0..n).map(|_| rf()).collect() };
        let ones = vec![1.0f32; embd];
        let ones_hd = vec![1.0f32; head_dim];
        let tokens: Vec<GgufValue> = (0..vocab)
            .map(|i| GgufValue::Str(format!(" w{}", i)))
            .collect();

        let mut tb = GgufBuilder::new()
            .kv_str("general.architecture", "muse-glimmer")
            .kv_str("general.name", "mini-muse-phase9-cache")
            .kv_u32("muse-glimmer.embedding_length", embd as u32)
            .kv_u32("muse-glimmer.block_count", 4)
            .kv_u32("muse-glimmer.feed_forward_length", ff as u32)
            .kv_u32("muse-glimmer.attention.head_count", n_heads as u32)
            .kv_u32("muse-glimmer.attention.head_count_kv", n_kv as u32)
            .kv_u32("muse-glimmer.attention.key_length", head_dim as u32)
            .kv_u32("muse-glimmer.rope.dimension_count", head_dim as u32)
            .kv_f32("muse-glimmer.rope.freq_base", 500000.0)
            .kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens.clone())
            .kv_u32("tokenizer.ggml.eos_token_id", 2)
            .tensor_f32("token_embd.weight", vec![embd, vocab], &rv(vocab * embd))
            .tensor_f32("output.weight", vec![embd, vocab], &rv(vocab * embd))
            .tensor_f32("output_norm.weight", vec![embd], &ones);
        for l in 0..4usize {
            let p = format!("blk.{}", l);
            tb = tb
                .tensor_f32(&format!("{}.attn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.attn_q.weight", p), vec![embd, q_dim], &rv(embd * q_dim))
                .tensor_f32(&format!("{}.attn_gate.weight", p), vec![embd, q_dim], &rv(embd * q_dim))
                .tensor_f32(&format!("{}.attn_k.weight", p), vec![embd, kv_dim], &rv(embd * kv_dim))
                .tensor_f32(&format!("{}.attn_v.weight", p), vec![embd, kv_dim], &rv(embd * kv_dim))
                .tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![head_dim], &ones_hd)
                .tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![head_dim], &ones_hd)
                .tensor_f32(&format!("{}.attn_output.weight", p), vec![q_dim, embd], &rv(q_dim * embd))
                .tensor_f32(&format!("{}.attn_post_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.ffn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.ffn_gate.weight", p), vec![embd, ff], &rv(embd * ff))
                .tensor_f32(&format!("{}.ffn_up.weight", p), vec![embd, ff], &rv(embd * ff))
                .tensor_f32(&format!("{}.ffn_down.weight", p), vec![ff, embd], &rv(ff * embd))
                .tensor_f32(&format!("{}.ffn_post_norm.weight", p), vec![embd], &ones);
        }

        let (df_layers, df_heads, df_kv, df_hd, df_ff) = (2usize, 4usize, 2usize, 64usize, 512usize);
        let df_q = df_heads * df_hd;
        let df_kvd = df_kv * df_hd;
        let in_dim = 2 * embd;
        let conv_rows = 2 * 2 * (embd / 16);
        let mut conv_base = vec![0.0f32; embd * 2 * 2];
        for side in 0..2 {
            for c in 0..embd {
                conv_base[(side * 2) * embd + c] = 1.0;
                conv_base[(side * 2 + 1) * embd + c] = 0.05;
            }
        }
        let mut db = GgufBuilder::new()
            .kv_str("general.architecture", "dflash")
            .kv_str("general.name", "mini-dflash2-p9")
            .kv_u32("dflash.block_count", df_layers as u32)
            .kv_u32("dflash.embedding_length", embd as u32)
            .kv_u32("dflash.feed_forward_length", df_ff as u32)
            .kv_u32("dflash.attention.head_count", df_heads as u32)
            .kv_u32("dflash.attention.head_count_kv", df_kv as u32)
            .kv_u32("dflash.attention.key_length", df_hd as u32)
            .kv_f32("dflash.rope.freq_base", 500000.0)
            .kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_u32("dflash.block_size", 16)
            .kv_u32("dflash.conv_kernel_size", 2)
            .kv_u32("dflash.conv_group_size", 16)
            .kv_u32("dflash.selector_rank", 16)
            .kv_u32("dflash.selector_top_k", 4)
            .kv_u32("dflash.attention.sliding_window", 64)
            .kv_u32("dflash.attention.causal", 0)
            .kv_arr("dflash.target_layers", vec![GgufValue::I32(1), GgufValue::I32(3)])
            .kv_u32("tokenizer.ggml.mask_token_id", 3)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr("tokenizer.ggml.tokens", tokens)
            .tensor_f32("fc.weight", vec![in_dim, embd], &rv(in_dim * embd))
            .tensor_f32("enc.output_norm.weight", vec![embd], &ones)
            .tensor_f32("output_norm.weight", vec![embd], &ones)
            .tensor_f32("selector_hidden.weight", vec![embd, 16], &rv(embd * 16))
            .tensor_f32("selector_predecessor.weight", vec![16, vocab], &rv(16 * vocab))
            .tensor_f32("selector_successor.weight", vec![16, vocab], &rv(16 * vocab));
        for l in 0..df_layers {
            let p = format!("blk.{}", l);
            db = db
                .tensor_f32(&format!("{}.attn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.attn_conv_proj.weight", p), vec![embd, conv_rows], &rv(embd * conv_rows))
                .tensor_f32(&format!("{}.attn_conv_base", p), vec![embd, 2, 2], &conv_base)
                .tensor_f32(&format!("{}.attn_q.weight", p), vec![embd, df_q], &rv(embd * df_q))
                .tensor_f32(&format!("{}.attn_k.weight", p), vec![embd, df_kvd], &rv(embd * df_kvd))
                .tensor_f32(&format!("{}.attn_v.weight", p), vec![embd, df_kvd], &rv(embd * df_kvd))
                .tensor_f32(&format!("{}.attn_q_norm.weight", p), vec![df_hd], &ones_hd)
                .tensor_f32(&format!("{}.attn_k_norm.weight", p), vec![df_hd], &ones_hd)
                .tensor_f32(&format!("{}.attn_output.weight", p), vec![df_q, embd], &rv(df_q * embd))
                .tensor_f32(&format!("{}.ffn_norm.weight", p), vec![embd], &ones)
                .tensor_f32(&format!("{}.ffn_conv_proj.weight", p), vec![embd, conv_rows], &rv(embd * conv_rows))
                .tensor_f32(&format!("{}.ffn_conv_base", p), vec![embd, 2, 2], &conv_base)
                .tensor_f32(&format!("{}.ffn_gate.weight", p), vec![embd, df_ff], &rv(embd * df_ff))
                .tensor_f32(&format!("{}.ffn_up.weight", p), vec![embd, df_ff], &rv(embd * df_ff))
                .tensor_f32(&format!("{}.ffn_down.weight", p), vec![df_ff, embd], &rv(df_ff * embd));
        }

        let dir = std::env::temp_dir().join(format!("ferrum_phase9_cache_sync_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let t_path = dir.join("target.gguf");
        let df_path = dir.join("dflash.gguf");
        std::fs::write(&t_path, tb.build()).unwrap();
        std::fs::write(&df_path, db.build()).unwrap();

        let eng_tp = HybridEngine::init_multi(
            BackendChoice::Auto,
            DeviceSpec::Pair(0, 0),
            MultiGpuMode::Tp,
            None,
            2,
            None,
        );
        let mut opts = LoadOptions::default();
        opts.n_slots = 1;
        opts.n_ctx = 128;
        opts.unified_kv = true;
        opts.draft_model_path = Some(df_path);
        let model = Arc::new(Model::load(&t_path, eng_tp, opts, Some("mini-p9-tp2".into())).unwrap());
        assert_eq!(model.opts.spec_draft_n_max, 7, "Phase-9 default spec_draft_n_max must be 7");
        let st = Arc::new(ServerState::new_with_options(Arc::clone(&model), None, true, None));

        let prompt = " w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15";
        let prompt_ext = " w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17";
        // 1) Clean default request (omitting spec_n_max -> uses default n7):
        let b_clean = format!(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}],\"temperature\":0.0,\"max_tokens\":8,\"cache_prompt\":false}}",
            prompt_ext
        );
        let r_clean = complete_chat_value(&st, &json::parse(&b_clean).unwrap(), true).unwrap();
        let eff_def = r_clean
            .get("timings")
            .and_then(|t| t.get("spec_n_max"))
            .and_then(|x| x.as_usize());
        assert_eq!(eff_def, Some(7), "default HTTP request without spec_n_max must use n_max=7");
        let txt_clean = extract_visible_choice_text(&r_clean);

        // 2) Run `spec_n_max: 0` WITH `cache_prompt: true` (normal client traffic!), then follow up
        //    with `prompt_ext` under `cache_prompt: true` + default `n_max=7`: `dflash_kv_synced_pos`
        //    MUST clamp `reuse_n` to `0` so DFlash2 ring KV is re-injected cleanly and output matches!
        let b_dense_cached = format!(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}],\"temperature\":0.0,\"max_tokens\":6,\"cache_prompt\":true,\"spec_n_max\":0}}",
            prompt
        );
        let _ = complete_chat_value(&st, &json::parse(&b_dense_cached).unwrap(), true).unwrap();
        let b_follow = format!(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"{}\"}}],\"temperature\":0.0,\"max_tokens\":8,\"cache_prompt\":true}}",
            prompt_ext
        );
        let r_follow = complete_chat_value(&st, &json::parse(&b_follow).unwrap(), true).unwrap();
        let cn_follow = r_follow
            .get("timings")
            .and_then(|t| t.get("cache_n"))
            .and_then(|x| x.as_usize())
            .unwrap_or(999);
        assert_eq!(
            cn_follow, 0,
            "spec_n_max=0 with cache_prompt=true must clamp subsequent DFlash2 reuse_n to 0 (got {})",
            cn_follow
        );
        assert_eq!(extract_visible_choice_text(&r_follow), txt_clean);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
