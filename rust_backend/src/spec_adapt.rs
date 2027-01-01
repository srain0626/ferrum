//! Adaptive speculative-decoding draft budget.
//!
//! Why: a verify step over `1 + n` positions is NOT free. On the PC
//! Qwen4-35B-A3B (RX 9070 XT, 17/41 MoE layers PCIe-mapped) the dominant
//! step cost is reading the *union* of routed experts across the batch
//! from mapped host memory, so step time grows roughly linearly in `n`
//! (union of top-8 experts: ~8 / 13 / 17 / 21 for b = 1..4 with the
//! routing correlation of consecutive tokens), while the expected number
//! of committed tokens `1 + a1 + a1*a2 + ...` saturates when the
//! conditional acceptance `ai` is low. Measured on PC (2026-12-28):
//! prose acceptance 0.410 at n-max 3 makes speculation ~neutral-to-slower
//! than plain decode, code acceptance 0.702 makes it clearly faster.
//! A fixed n-max therefore leaves tok/s on the table in both regimes.
//!
//! This module tracks per-depth conditional acceptance EMAs and, before
//! each step, picks the draft depth `n <= n_max` maximizing
//! `E[committed tokens] / cost(n)` under a linear step-cost model
//! `cost(n) = 1 + alpha * n` (relative to a plain b=1 step). `alpha`
//! defaults to 0.45 (fixed launch/dense/lm-head share + sub-linear expert
//! union growth) and is tunable via `FERRUM_SPEC_COST_ALPHA`;
//! `FERRUM_SPEC_ADAPT=0` disables adaptation entirely (fixed n-max).
//!
//! Exploration: depths deeper than the current choice produce no samples,
//! so their EMAs would go stale and the budget could never grow back when
//! the workload shifts (prose -> code). Every `PROBE_EVERY` steps the
//! chooser therefore probes `n_max` once. The probe cost is one
//! occasionally-oversized verify step; the EMA update from it is exact.

/// Deepest draft depth tracked. DFlash tree depth can reach 15; MTP <= 2.
pub const MAX_SPEC_DEPTH: usize = 15;

/// Prior conditional acceptance per depth before any sample. Mildly
/// optimistic so a fresh slot starts at (or near) the configured n-max
/// and only backs off on evidence.
pub const PRIOR_ACCEPT: f32 = 0.78;

/// EMA weight of each new step observation.
pub const EMA_ALPHA: f32 = 0.12;

/// Steps between full-depth probes (stale-depth refresh).
pub const PROBE_EVERY: u64 = 48;

/// Default marginal step cost of one extra draft position, relative to a
/// plain (n=0) decode step. See module docs.
#[allow(dead_code)]
pub const DEFAULT_COST_ALPHA: f32 = 0.45;

#[derive(Clone, Debug)]
pub struct SpecAdapt {
    /// Conditional acceptance EMA per depth (index 0 = first draft token).
    pub accept_ema: [f32; MAX_SPEC_DEPTH],
    /// Observations per depth (capped; used for prior blending).
    pub samples: [u32; MAX_SPEC_DEPTH],
    pub steps: u64,
    /// Empirical committed-tokens/step EMA for DFlash2 B8 tile (`4..=7` proposed nodes).
    pub dflash_b8_keep_ema: f32,
    /// Empirical committed-tokens/step EMA for DFlash2 B16 tile (`8..=15` proposed nodes).
    pub dflash_b16_keep_ema: f32,
    pub dflash_b8_steps: u32,
    pub dflash_b16_steps: u32,
}

impl Default for SpecAdapt {
    fn default() -> Self {
        Self {
            accept_ema: [PRIOR_ACCEPT; MAX_SPEC_DEPTH],
            samples: [0; MAX_SPEC_DEPTH],
            steps: 0,
            dflash_b8_keep_ema: 3.60,
            dflash_b16_keep_ema: 4.50,
            dflash_b8_steps: 0,
            dflash_b16_steps: 0,
        }
    }
}

impl SpecAdapt {
    /// Record one finished step: `proposed_depth` draft positions were
    /// verified (tree depth for DFlash, draft count for MTP) and the
    /// first `accepted` of them were accepted in sequence.
    ///
    /// Depth `d` (0-based) was *reached* iff `accepted >= d`, and
    /// accepted iff `accepted > d`. Only reached depths get an update,
    /// which is exactly the conditional-acceptance estimator.
    pub fn record(&mut self, proposed_depth: usize, accepted: usize) {
        self.steps += 1;
        let depth = proposed_depth.min(MAX_SPEC_DEPTH);
        for d in 0..depth {
            if accepted < d {
                break; // depth d never reached this step
            }
            let hit = if accepted > d { 1.0 } else { 0.0 };
            // Blend the prior out over the first few samples so a fresh
            // slot reacts within ~10 steps instead of EMA_ALPHA pace.
            let w = if self.samples[d] < 8 {
                1.0 / (self.samples[d] as f32 + 2.0)
            } else {
                EMA_ALPHA
            };
            self.accept_ema[d] += w * (hit - self.accept_ema[d]);
            self.samples[d] = self.samples[d].saturating_add(1).min(1_000_000);
        }
    }

    /// Expected committed tokens (anchor/bonus + accepted drafts) for a
    /// draft depth of `n`: `1 + a1 + a1*a2 + ... + prod(a1..an)`.
    #[allow(dead_code)]
    pub fn expected_tokens(&self, n: usize) -> f32 {
        let mut total = 1.0f32;
        let mut prod = 1.0f32;
        for d in 0..n.min(MAX_SPEC_DEPTH) {
            prod *= self.accept_ema[d].clamp(0.0, 1.0);
            total += prod;
        }
        total
    }

    /// Relative step cost model. `cost(0) = 1` (plain decode).
    pub fn step_cost(n: usize, alpha: f32) -> f32 {
        1.0 + alpha.max(0.0) * n as f32
    }

    /// Optimistic acceptance for depth `d`: EMA plus an exploration
    /// bonus that decays with samples, so undersampled depths get tried
    /// and the budget can grow back after a workload shift.
    fn optimistic_accept(&self, d: usize) -> f32 {
        let bonus = 0.35 / ((self.samples[d] as f32) + 1.0).sqrt();
        (self.accept_ema[d] + bonus).clamp(0.0, 0.97)
    }

    fn expected_tokens_optimistic(&self, n: usize) -> f32 {
        let mut total = 1.0f32;
        let mut prod = 1.0f32;
        for d in 0..n.min(MAX_SPEC_DEPTH) {
            prod *= self.optimistic_accept(d);
            total += prod;
        }
        total
    }

    /// Pick the draft depth in `0..=n_max` maximizing expected tok/s.
    /// Ties (within 0.5%) prefer the *smaller* depth: it has lower
    /// latency variance and leaves more headroom if the cost model is
    /// optimistic. Periodic probes return `n_max` (see module docs).
    pub fn choose(&self, n_max: usize, alpha: f32) -> usize {
        let n_max = n_max.min(MAX_SPEC_DEPTH);
        if n_max == 0 {
            return 0;
        }
        if self.steps > 0 && self.steps % PROBE_EVERY == 0 {
            return n_max;
        }
        let mut best_n = 0usize;
        let mut best_rate = self.expected_tokens_optimistic(0) / Self::step_cost(0, alpha);
        for n in 1..=n_max {
            let rate = self.expected_tokens_optimistic(n) / Self::step_cost(n, alpha);
            if rate > best_rate * 1.005 {
                best_rate = rate;
                best_n = n;
            }
        }
        best_n
    }

    /// Decay toward the prior between requests (slot reuse): keep the
    /// workload signal, halve its confidence.
    pub fn decay_to_prior(&mut self) {
        for d in 0..MAX_SPEC_DEPTH {
            self.accept_ema[d] = 0.5 * self.accept_ema[d] + 0.5 * PRIOR_ACCEPT;
            self.samples[d] /= 2;
        }
        self.dflash_b8_keep_ema = 0.5 * self.dflash_b8_keep_ema + 0.5 * 3.60;
        self.dflash_b16_keep_ema = 0.5 * self.dflash_b16_keep_ema + 0.5 * 4.50;
        self.dflash_b8_steps /= 2;
        self.dflash_b16_steps /= 2;
    }

    /// Record a DFlash2 tree verification step (`proposed_nodes` total tree nodes,
    /// `proposed_depth` max tree depth, `accepted` committed draft tokens).
    pub fn record_dflash(&mut self, proposed_nodes: usize, proposed_depth: usize, accepted: usize) {
        self.record(proposed_depth, accepted);
        let keep = 1.0 + accepted as f32;
        if (4..=7).contains(&proposed_nodes) {
            let w = if self.dflash_b8_steps < 6 {
                1.0 / (self.dflash_b8_steps as f32 + 2.0)
            } else {
                0.15
            };
            self.dflash_b8_keep_ema += w * (keep - self.dflash_b8_keep_ema);
            self.dflash_b8_steps = self.dflash_b8_steps.saturating_add(1).min(1_000_000);
        } else if proposed_nodes >= 8 {
            let w = if self.dflash_b16_steps < 6 {
                1.0 / (self.dflash_b16_steps as f32 + 2.0)
            } else {
                0.15
            };
            self.dflash_b16_keep_ema += w * (keep - self.dflash_b16_keep_ema);
            self.dflash_b16_steps = self.dflash_b16_steps.saturating_add(1).min(1_000_000);
        }
    }

    /// Hardware-tile-aligned adaptive budget for Dense DFlash2 (`n in {0, 3, 7, 15}` ->
    /// `b_cnt in {1, 4, 8, 16}`). Prevents off-policy prose/explainer side branches
    /// (`8..=15`) from paying the +31% B16 verify cliff + losing B8 CUDA Graph replay
    /// unless B16 empirically commits >=1.34x more tokens/step than B8.
    pub fn choose_dflash_dense_tile(&self, n_max: usize) -> usize {
        let cap = n_max.min(MAX_SPEC_DEPTH);
        if cap == 0 {
            return 0;
        }
        if cap <= 3 {
            return cap;
        }
        if self.samples[0] >= 8 && self.accept_ema[0] < 0.22 && self.accept_ema[1] < 0.16 {
            return if self.steps > 0 && self.steps % 24 == 0 { 7.min(cap) } else { 3 };
        }
        if cap <= 7 {
            return cap;
        }
        // Periodic B16 probe + initial 2-step calibration so B16 can win back on high-yield workloads.
        if self.dflash_b16_steps < 2 || (self.steps > 0 && self.steps % 24 == 0) {
            return cap;
        }
        if self.dflash_b8_steps < 2 {
            return 7;
        }
        // Relative Dense TP=2 step cost: B8 (draft+verify+inject) ~= 2.22, B16 ~= 2.96 (ratio 1.333x).
        const COST_B8: f32 = 2.22;
        const COST_B16: f32 = 2.96;
        let rate_b8 = self.dflash_b8_keep_ema / COST_B8;
        let rate_b16 = self.dflash_b16_keep_ema / COST_B16;
        if rate_b16 > rate_b8 * 1.015 {
            cap
        } else {
            7
        }
    }
}

/// Whether Dense DFlash2 tile adaptation (`B4/B8/B16`) is enabled (`FERRUM_DFLASH_TILE_ADAPT=0` disables).
pub fn dflash_tile_adapt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FERRUM_DFLASH_TILE_ADAPT").ok().as_deref() != Some("0"))
}

/// Whether adaptation is enabled (`FERRUM_SPEC_ADAPT=0` disables).
pub fn spec_adapt_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("FERRUM_SPEC_ADAPT").ok().as_deref() != Some("0"))
}

/// Marginal draft cost coefficient from the fraction of MoE expert bytes
/// that live in PCIe-mapped host memory. All-VRAM (lab dual-GPU) verify
/// positions are cheap (grouped expert union reads hit VRAM bandwidth),
/// while PC Qwen4 (17/40 layers mapped, frac ~= 0.42) pays ~0.45 of a
/// plain step per extra position in mapped union reads.
pub fn alpha_for_mapped_frac(mapped_frac: f32) -> f32 {
    (0.06 + 0.90 * mapped_frac.clamp(0.0, 1.0)).min(0.55)
}

/// Explicit `FERRUM_SPEC_COST_ALPHA` override, if set.
pub fn spec_cost_alpha_env() -> Option<f32> {
    static A: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *A.get_or_init(|| {
        std::env::var("FERRUM_SPEC_COST_ALPHA")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adapt_with(accept: &[f32]) -> SpecAdapt {
        let mut s = SpecAdapt::default();
        for (d, &a) in accept.iter().enumerate() {
            s.accept_ema[d] = a;
            s.samples[d] = 100;
        }
        s.steps = 10; // avoid probe step
        s
    }

    #[test]
    fn expected_tokens_geometric() {
        let s = adapt_with(&[0.5, 0.5, 0.5]);
        assert!((s.expected_tokens(0) - 1.0).abs() < 1e-6);
        assert!((s.expected_tokens(1) - 1.5).abs() < 1e-6);
        assert!((s.expected_tokens(3) - 1.875).abs() < 1e-6);
    }

    #[test]
    fn prose_acceptance_shrinks_budget() {
        // PC prose: accepted/proposed = 0.410 at n=3 implies conditional
        // a ~= 0.65 if depth-uniform. Optimal n must drop below 3.
        let s = adapt_with(&[0.65, 0.65, 0.65]);
        let n = s.choose(3, DEFAULT_COST_ALPHA);
        assert!(n <= 2, "prose should shrink below n-max 3, got {n}");
        // And its expected rate beats both n=3 and plain decode.
        let rate = |k: usize| s.expected_tokens(k) / SpecAdapt::step_cost(k, DEFAULT_COST_ALPHA);
        assert!(rate(n) >= rate(3));
        assert!(rate(n) > rate(0));
    }

    #[test]
    fn code_acceptance_keeps_full_budget() {
        // PC code: accepted/proposed = 0.702 at n=3 => conditional ~0.83.
        let s = adapt_with(&[0.83, 0.83, 0.83]);
        assert_eq!(s.choose(3, DEFAULT_COST_ALPHA), 3);
    }

    #[test]
    fn terrible_acceptance_disables_speculation() {
        let s = adapt_with(&[0.15, 0.15, 0.15]);
        assert_eq!(s.choose(3, DEFAULT_COST_ALPHA), 0);
    }

    #[test]
    fn perfect_acceptance_uses_max() {
        let s = adapt_with(&[0.99; 15]);
        // All-VRAM verify (lab): deep speculation pays off fully.
        assert_eq!(s.choose(15, alpha_for_mapped_frac(0.0)), 15);
        // Mapped-MoE verify (PC): even perfect acceptance saturates,
        // because each extra position costs ~45% of a plain step.
        assert!(s.choose(15, DEFAULT_COST_ALPHA) <= 8);
        assert_eq!(s.choose(2, DEFAULT_COST_ALPHA), 2);
    }

    #[test]
    fn record_updates_only_reached_depths() {
        let mut s = SpecAdapt::default();
        // Proposed 3, accepted 1: depth0 hit, depth1 miss, depth2 unreached.
        s.record(3, 1);
        assert!(s.accept_ema[0] > PRIOR_ACCEPT);
        assert!(s.accept_ema[1] < PRIOR_ACCEPT);
        assert_eq!(s.accept_ema[2], PRIOR_ACCEPT);
        assert_eq!(s.samples[2], 0);
    }

    #[test]
    fn record_converges_to_conditional_rate() {
        let mut s = SpecAdapt::default();
        // a1 = 0.5 (accept first half the time), a2 = 1.0 when reached.
        for i in 0..400 {
            if i % 2 == 0 {
                s.record(2, 2);
            } else {
                s.record(2, 0);
            }
        }
        assert!((s.accept_ema[0] - 0.5).abs() < 0.05, "a1={}", s.accept_ema[0]);
        assert!(s.accept_ema[1] > 0.95, "a2={}", s.accept_ema[1]);
    }

    #[test]
    fn probe_step_returns_n_max() {
        let mut s = adapt_with(&[0.1, 0.1, 0.1]);
        s.steps = PROBE_EVERY;
        assert_eq!(s.choose(3, DEFAULT_COST_ALPHA), 3);
        s.steps = PROBE_EVERY + 1;
        assert_eq!(s.choose(3, DEFAULT_COST_ALPHA), 0);
    }

    #[test]
    fn fresh_slot_starts_near_n_max() {
        let s = SpecAdapt::default();
        // Prior + exploration bonus starts at the configured n-max and
        // only backs off on evidence.
        assert_eq!(s.choose(3, DEFAULT_COST_ALPHA), 3);
        assert_eq!(s.choose(2, DEFAULT_COST_ALPHA), 2);
    }

    #[test]
    fn alpha_scales_with_mapped_frac() {
        assert!(alpha_for_mapped_frac(0.0) < 0.1);
        let pc = alpha_for_mapped_frac(17.0 / 40.0);
        assert!((pc - DEFAULT_COST_ALPHA).abs() < 0.02, "pc alpha {pc}");
        assert!(alpha_for_mapped_frac(1.0) <= 0.55);
    }

    #[test]
    fn zero_cost_alpha_always_max() {
        let s = adapt_with(&[0.3, 0.3, 0.3]);
        assert_eq!(s.choose(3, 0.0), 3);
    }

    #[test]
    fn dflash_dense_tile_demotes_low_yield_b16_to_b8_and_keeps_high_yield_b16() {
        let mut prose = SpecAdapt::default();
        // Simulate Phase-5 prose/explainer where B8 commits ~3.45 tok/step and B16 only ~3.95 tok/step (+14.5% < +33.3% cost).
        for _ in 0..6 {
            prose.record_dflash(15, 7, 3);
            prose.record_dflash(7, 7, 3);
        }
        prose.steps = 13;
        assert_eq!(prose.choose_dflash_dense_tile(15), 7, "low marginal B16 side-branch gain must clamp to B8 (7)");

        let mut high_branch = SpecAdapt::default();
        for _ in 0..8 {
            high_branch.record_dflash(7, 7, 2);  // keep = 3.0
            high_branch.record_dflash(15, 7, 5); // keep = 6.0 (2.0x > 1.35x)
        }
        high_branch.steps = 17;
        assert_eq!(high_branch.choose_dflash_dense_tile(15), 15, "genuine high-yield B16 branching must keep 15");
    }
}
