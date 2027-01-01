//! Multi-threaded OpenAI-compatible HTTP/1.1 + SSE inference server for Ferrum.
//! Endpoints: `/health`, `/v1/models`, `/props`, `/slots`, `/metrics`,
//! `/tokenize`, `/detokenize`, `/v1/completions`, `/v1/chat/completions`.
//!
//! Advertises `supports_per_request_thinking_budget: true` and
//! `kv_prefix_mutates_on_effort_change: false` in `/props` because `ferrum` enforces
//! `reasoning_budget` at sampler level without mutating the system prompt!

use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::chat::{
    collect_tool_names, extract_reasoning_and_tools, extract_reasoning_and_tools_with_known,
    format_chat_prompt, json,
};
use crate::kv_cache::{KvPool, SlotLive, SlotRole};
use crate::lang_guard::{OutputLangPolicy, ResolvedLangConstraint, VocabLangTable};
use crate::model::{Model, SpecType};
use crate::sampler::{Sampler, SamplingParams, ThinkingGuard};

#[derive(Clone, Debug)]
pub struct ElasticSlotPolicy {
    pub auto_enabled: bool,
    pub min_slots: usize,
    pub max_slots: usize, // 0 = dynamic VRAM headroom cap (up to MAX_HOT_SLOTS)
    pub idle_shrink_secs: u64,
    pub baseline_slots: usize,
    pub active_leases: usize,
    pub last_activity_unix: u64,
    pub total_scale_ups: u64,
    pub total_scale_downs: u64,
}

impl ElasticSlotPolicy {
    pub fn new(initial_slots: usize) -> Self {
        let env_auto = std::env::var("FERRUM_AUTO_SLOTS")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true);
        let env_max = std::env::var("FERRUM_MAX_SLOTS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let env_idle = std::env::var("FERRUM_SLOT_IDLE_SHRINK_SECS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(45);
        let base = initial_slots.clamp(1, crate::gpu_stream::MAX_HOT_SLOTS);
        Self {
            auto_enabled: env_auto,
            min_slots: base,
            max_slots: env_max.min(crate::gpu_stream::MAX_HOT_SLOTS),
            idle_shrink_secs: env_idle.max(1),
            baseline_slots: base,
            active_leases: 0,
            last_activity_unix: unix_now(),
            total_scale_ups: 0,
            total_scale_downs: 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SlotResizeReq {
    pub n_slots: Option<usize>,
    pub delta: Option<isize>,
    pub ensure_at_least: Option<usize>,
    pub is_lease: bool,
    pub release_lease: bool,
    pub auto: Option<bool>,
    pub min_slots: Option<usize>,
    pub max_slots: Option<usize>,
    pub idle_shrink_secs: Option<u64>,
    pub wait: bool,
    pub timeout_ms: u64,
    pub force: bool,
}

#[derive(Clone, Debug)]
pub struct SlotStatusReport {
    pub active_slots: usize,
    pub target_slots: usize,
    pub busy_slots: usize,
    pub draining_slots: usize,
    pub baseline_slots: usize,
    pub active_leases: usize,
    pub min_slots: usize,
    pub max_slots_cap: usize,
    pub max_hot_slots_est: usize,
    pub per_slot_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub headroom_floor_bytes: u64,
    pub auto_enabled: bool,
    pub idle_shrink_secs: u64,
    pub total_scale_ups: u64,
    pub total_scale_downs: u64,
    pub queued_waiters: usize,
    pub total_queue_waits: u64,
    pub total_queue_timeouts: u64,
    pub total_demand_bursts: u64,
    pub total_dyn_batched_steps: u64,
    pub total_dyn_batched_tokens: u64,
    pub slots: Vec<json::Val>,
}

impl SlotStatusReport {
    pub fn to_json(&self) -> json::Val {
        let mut m = BTreeMap::new();
        m.insert("active_slots".to_string(), json::Val::Num(self.active_slots as f64));
        m.insert("target_slots".to_string(), json::Val::Num(self.target_slots as f64));
        m.insert("busy_slots".to_string(), json::Val::Num(self.busy_slots as f64));
        m.insert("draining_slots".to_string(), json::Val::Num(self.draining_slots as f64));
        m.insert("baseline_slots".to_string(), json::Val::Num(self.baseline_slots as f64));
        m.insert("active_leases".to_string(), json::Val::Num(self.active_leases as f64));
        m.insert("min_slots".to_string(), json::Val::Num(self.min_slots as f64));
        m.insert("max_slots_cap".to_string(), json::Val::Num(self.max_slots_cap as f64));
        m.insert("max_hot_slots_est".to_string(), json::Val::Num(self.max_hot_slots_est as f64));
        m.insert("per_slot_vram_bytes".to_string(), json::Val::Num(self.per_slot_vram_bytes as f64));
        m.insert("per_slot_vram_mb".to_string(), json::Val::Num(((self.per_slot_vram_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0));
        m.insert("free_vram_bytes".to_string(), json::Val::Num(self.free_vram_bytes as f64));
        m.insert("free_vram_mb".to_string(), json::Val::Num(((self.free_vram_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0));
        m.insert("headroom_floor_bytes".to_string(), json::Val::Num(self.headroom_floor_bytes as f64));
        m.insert("auto_enabled".to_string(), json::Val::Bool(self.auto_enabled));
        m.insert("idle_shrink_secs".to_string(), json::Val::Num(self.idle_shrink_secs as f64));
        m.insert("total_scale_ups".to_string(), json::Val::Num(self.total_scale_ups as f64));
        m.insert("total_scale_downs".to_string(), json::Val::Num(self.total_scale_downs as f64));
        m.insert("queued_waiters".to_string(), json::Val::Num(self.queued_waiters as f64));
        m.insert("total_queue_waits".to_string(), json::Val::Num(self.total_queue_waits as f64));
        m.insert("total_queue_timeouts".to_string(), json::Val::Num(self.total_queue_timeouts as f64));
        m.insert("total_demand_bursts".to_string(), json::Val::Num(self.total_demand_bursts as f64));
        m.insert("total_dyn_batched_steps".to_string(), json::Val::Num(self.total_dyn_batched_steps as f64));
        m.insert("total_dyn_batched_tokens".to_string(), json::Val::Num(self.total_dyn_batched_tokens as f64));
        m.insert("slots".to_string(), json::Val::Arr(self.slots.clone()));
        json::Val::Obj(m)
    }
}

struct PendingBatchTicket {
    ticket_id: u64,
    slot: crate::kv_cache::Slot,
    cur_tok: u32,
    want_mtp: bool,
    sampler: crate::sampler::Sampler,
    hist_tail: Vec<u32>,
    params: crate::sampler::SamplingParams,
}

#[derive(Default)]
struct DynamicBatchState {
    next_ticket_id: u64,
    leader_running: bool,
    pending: VecDeque<PendingBatchTicket>,
    completed: std::collections::HashMap<
        u64,
        (crate::kv_cache::Slot, crate::sampler::Sampler, Result<(usize, usize, Vec<u32>), String>),
    >,
}

struct ActiveGpuDecoderGuard<'a>(&'a ServerState);
impl<'a> ActiveGpuDecoderGuard<'a> {
    fn new(st: &'a ServerState) -> Self {
        st.active_gpu_decoders.fetch_add(1, Ordering::Relaxed);
        Self(st)
    }
}
impl Drop for ActiveGpuDecoderGuard<'_> {
    fn drop(&mut self) {
        self.0.active_gpu_decoders.fetch_sub(1, Ordering::Relaxed);
        self.0.dyn_batch_cv.notify_all();
    }
}

struct QueueWaiterGuard<'a>(&'a ServerState);
impl Drop for QueueWaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.queued_waiters.fetch_sub(1, Ordering::Relaxed);
    }
}

struct LeaderRunningGuard<'a>(&'a ServerState);
impl Drop for LeaderRunningGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut g) = self.0.dyn_batch_mu.lock() {
            g.leader_running = false;
        }
        self.0.dyn_batch_cv.notify_all();
    }
}

#[derive(Clone, Debug, Default)]
pub struct AutoMtpDaemonStatus {
    pub enabled: bool,
    pub phase: String,
    pub generation: u64,
    pub sidecar_path: String,
    pub ring_valid_slots: u64,
    pub ring_capacity_slots: u64,
    pub train_steps: u64,
    pub last_val_kl: f32,
    pub last_tau_sim: f32,
    pub promotions: u64,
    pub preemptions: u64,
    pub captured_samples: u64,
    pub dropped_samples: u64,
    pub selfplay_seed_idx: u64,
    pub incumbent_path: String,
    pub train_seed_path: String,
    pub candidate_path: String,
    pub gate_outcome: String,
    pub gate_speedup: f64,
    pub gate_incumbent_tps: f64,
    pub gate_candidate_tps: f64,
    pub gate_accept_rate: f64,
    pub rejections: u64,
    pub last_train_ms_per_step: f64,
    pub trainer_gpu: bool,
    pub budget: Option<json::Val>,
}

pub struct ServerState {
    pub model: Arc<Model>,
    pub kv_pool: Mutex<KvPool>,
    pub slot_live: RwLock<Vec<Arc<SlotLive>>>,
    pub slot_resize_mu: Mutex<()>,
    pub slot_release_wait_mu: Mutex<()>,
    pub slot_release_cv: std::sync::Condvar,
    pub elastic_policy: Mutex<ElasticSlotPolicy>,
    pub queue_timeout_ms: AtomicU64,
    pub max_queue_waiters: AtomicUsize,
    pub queued_waiters: AtomicUsize,
    pub total_queue_waits: AtomicU64,
    pub total_queue_timeouts: AtomicU64,
    pub total_demand_bursts: AtomicU64,
    dyn_batch_mu: Mutex<DynamicBatchState>,
    dyn_batch_cv: std::sync::Condvar,
    pub active_gpu_decoders: AtomicUsize,
    pub total_dyn_batched_steps: AtomicU64,
    pub total_dyn_batched_tokens: AtomicU64,
    pub api_key: Option<String>,
    pub no_agent: bool,
    pub agent_cfg_dir: Option<std::path::PathBuf>,
    pub prefix_tok_cache: Mutex<VecDeque<(u64, String, Vec<u32>)>>,
    pub active_agent_status: Mutex<Option<json::Val>>,
    pub flywheel: Option<Arc<crate::flywheel::FlywheelCollector>>,
    pub auto_mtp_status: RwLock<AutoMtpDaemonStatus>,
    pub output_lang_policy: RwLock<OutputLangPolicy>,
    pub next_task_id: AtomicU64,
    pub total_prompt_tokens: AtomicU64,
    pub total_gen_tokens: AtomicU64,
    pub total_requests: AtomicU64,
    pub prefix_cache_hits: AtomicU64,
    pub last_rebalance_unix: AtomicU64,
}

impl ServerState {
    #[allow(dead_code)]
    pub fn new(model: Arc<Model>, api_key: Option<String>) -> Self {
        Self::new_with_options(model, api_key, false, None)
    }

    pub fn new_with_options(
        model: Arc<Model>,
        api_key: Option<String>,
        no_agent: bool,
        agent_cfg_dir: Option<std::path::PathBuf>,
    ) -> Self {
        let mut pool = model.new_kv_pool();
        let mut slot_live = Vec::with_capacity(pool.slots.len());
        for s in &mut pool.slots {
            let live = Arc::new(SlotLive::new(s.n_ctx));
            s.live = Some(Arc::clone(&live));
            slot_live.push(live);
        }
        let init_lang = OutputLangPolicy::parse(&model.opts.output_lang, model.opts.output_lang_strict)
            .unwrap_or_else(|e| {
                eprintln!("ferrum: invalid output_lang ({}), defaulting to off", e);
                OutputLangPolicy::default()
            });
        let init_slots = pool.slots.len().max(1);
        let model_enabled_flag = (model.opts.auto_mtp || model.has_dense_auto_mtp()) && model.cfg.n_experts == 0;
        Self {
            model,
            kv_pool: Mutex::new(pool),
            slot_live: RwLock::new(slot_live),
            slot_resize_mu: Mutex::new(()),
            slot_release_wait_mu: Mutex::new(()),
            slot_release_cv: std::sync::Condvar::new(),
            elastic_policy: Mutex::new(ElasticSlotPolicy::new(init_slots)),
            queue_timeout_ms: AtomicU64::new(30_000),
            max_queue_waiters: AtomicUsize::new(16),
            queued_waiters: AtomicUsize::new(0),
            total_queue_waits: AtomicU64::new(0),
            total_queue_timeouts: AtomicU64::new(0),
            total_demand_bursts: AtomicU64::new(0),
            dyn_batch_mu: Mutex::new(DynamicBatchState::default()),
            dyn_batch_cv: std::sync::Condvar::new(),
            active_gpu_decoders: AtomicUsize::new(0),
            total_dyn_batched_steps: AtomicU64::new(0),
            total_dyn_batched_tokens: AtomicU64::new(0),
            api_key,
            no_agent,
            agent_cfg_dir,
            prefix_tok_cache: Mutex::new(VecDeque::with_capacity(8)),
            active_agent_status: Mutex::new(None),
            flywheel: None,
            auto_mtp_status: RwLock::new(AutoMtpDaemonStatus {
                enabled: model_enabled_flag,
                phase: if model_enabled_flag { "idle".to_string() } else { "disabled".to_string() },
                ..AutoMtpDaemonStatus::default()
            }),
            output_lang_policy: RwLock::new(init_lang),
            next_task_id: AtomicU64::new(1),
            total_prompt_tokens: AtomicU64::new(0),
            total_gen_tokens: AtomicU64::new(0),
            total_requests: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
            last_rebalance_unix: AtomicU64::new(0),
        }
    }

    pub fn active_slot_count(&self) -> usize {
        self.slot_live.read().unwrap().len()
    }

    pub fn slot_live_snapshot(&self) -> Vec<Arc<SlotLive>> {
        self.slot_live.read().unwrap().clone()
    }

    pub fn slot_live_at(&self, sid: usize) -> Arc<SlotLive> {
        self.slot_live
            .read()
            .unwrap()
            .get(sid)
            .cloned()
            .unwrap_or_else(|| Arc::new(SlotLive::new(self.model.opts.n_ctx)))
    }

    pub fn configure_elastic_slots(&self, auto_enabled: Option<bool>, max_slots: Option<usize>) {
        let mut pol = self.elastic_policy.lock().unwrap();
        if let Some(a) = auto_enabled {
            pol.auto_enabled = a;
        }
        if let Some(ms) = max_slots {
            pol.max_slots = ms.min(crate::gpu_stream::MAX_HOT_SLOTS);
        }
    }

    pub fn configure_request_queue(&self, timeout_ms: Option<u64>, max_waiters: Option<usize>) {
        if let Some(ms) = timeout_ms {
            self.queue_timeout_ms.store(ms, Ordering::Relaxed);
        }
        if let Some(mw) = max_waiters {
            self.max_queue_waiters.store(mw, Ordering::Relaxed);
        }
    }

    pub fn should_use_dyn_batch(&self, slot: &crate::kv_cache::Slot, want_mtp: bool, want_dflash: bool) -> bool {
        if !self.model.cfg.arch.is_qwen4() || want_dflash {
            return false;
        }
        match std::env::var("FERRUM_DYN_BATCH").ok().as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("0" | "off" | "false" | "no") => false,
            Some("force2") => self.active_gpu_decoders.load(Ordering::Relaxed) >= 2,
            _ => {
                let ad = self.active_gpu_decoders.load(Ordering::Relaxed);
                if crate::model::dyn_batch_mtp_enabled() {
                    ad >= 2
                } else {
                    ad >= 3 || (ad >= 2 && (!want_mtp || slot.mtp_accept_ema < 0.55))
                }
            }
        }
    }

    pub fn step_dynamic_batch(
        &self,
        slot: &mut crate::kv_cache::Slot,
        cur_tok: u32,
        want_mtp: bool,
        sampler: &mut crate::sampler::Sampler,
        history: &[u32],
        params: &crate::sampler::SamplingParams,
    ) -> Result<(usize, usize, Vec<u32>), String> {
        let dummy = crate::kv_cache::Slot::new(
            slot.id, slot.n_ctx, 0, 1,
            crate::kv_cache::KvQuant::F32, crate::kv_cache::KvQuant::F32,
            0, 0, 0, false,
        );
        let owned_slot = std::mem::replace(slot, dummy);
        let owned_sampler = std::mem::replace(sampler, crate::sampler::Sampler::new(0));
        let rp_active = (params.repeat_penalty - 1.0).abs() > 1e-5 && params.repeat_last_n > 0;
        let hist_tail = if rp_active {
            let start = history.len().saturating_sub(params.repeat_last_n + 4);
            history[start..].to_vec()
        } else {
            Vec::new()
        };
        let (ret_slot, ret_sampler, res) =
            self.step_dynamic_batch_owned(owned_slot, cur_tok, want_mtp, owned_sampler, hist_tail, params.clone());
        *slot = ret_slot;
        *sampler = ret_sampler;
        res
    }

    fn step_dynamic_batch_owned(
        &self,
        slot: crate::kv_cache::Slot,
        cur_tok: u32,
        want_mtp: bool,
        sampler: crate::sampler::Sampler,
        hist_tail: Vec<u32>,
        params: crate::sampler::SamplingParams,
    ) -> (crate::kv_cache::Slot, crate::sampler::Sampler, Result<(usize, usize, Vec<u32>), String>) {
        let my_id = {
            let mut g = self.dyn_batch_mu.lock().unwrap();
            let id = g.next_ticket_id;
            g.next_ticket_id = g.next_ticket_id.wrapping_add(1);
            g.pending.push_back(PendingBatchTicket {
                ticket_id: id,
                slot,
                cur_tok,
                want_mtp,
                sampler,
                hist_tail,
                params,
            });
            self.dyn_batch_cv.notify_all();
            id
        };
        let deadline = Instant::now() + std::time::Duration::from_micros(1500);
        let batch = loop {
            let mut g = self.dyn_batch_mu.lock().unwrap();
            if let Some(done) = g.completed.remove(&my_id) {
                return done;
            }
            if !g.leader_running {
                let want = self.active_gpu_decoders.load(Ordering::Relaxed).clamp(1, 4);
                let now = Instant::now();
                if g.pending.len() >= want || now >= deadline {
                    g.leader_running = true;
                    let mut picked = Vec::with_capacity(g.pending.len().min(4));
                    while picked.len() < 4 {
                        if let Some(t) = g.pending.pop_front() {
                            picked.push(t);
                        } else {
                            break;
                        }
                    }
                    break picked;
                }
                let rem = deadline.saturating_duration_since(now);
                let (_g2, _) = self.dyn_batch_cv.wait_timeout(g, rem).unwrap();
            } else {
                let (_g2, _) = self.dyn_batch_cv.wait_timeout(g, std::time::Duration::from_millis(2)).unwrap();
            }
        };

        let _lg = LeaderRunningGuard(self);
        let mut ids_vec: Vec<u64> = Vec::with_capacity(batch.len());
        let mut slots_vec: Vec<crate::kv_cache::Slot> = Vec::with_capacity(batch.len());
        let mut toks_vec: Vec<u32> = Vec::with_capacity(batch.len());
        let mut want_vec: Vec<bool> = Vec::with_capacity(batch.len());
        let mut samplers_vec: Vec<crate::sampler::Sampler> = Vec::with_capacity(batch.len());
        let mut hists_vec: Vec<Vec<u32>> = Vec::with_capacity(batch.len());
        let mut params_vec: Vec<crate::sampler::SamplingParams> = Vec::with_capacity(batch.len());
        for t in batch {
            ids_vec.push(t.ticket_id);
            slots_vec.push(t.slot);
            toks_vec.push(t.cur_tok);
            want_vec.push(t.want_mtp);
            samplers_vec.push(t.sampler);
            hists_vec.push(t.hist_tail);
            params_vec.push(t.params);
        }
        let n_draft_max = self.model.opts.spec_draft_n_max;
        let mut reqs: Vec<crate::model::DynSpecSlotReq<'_>> = slots_vec
            .iter_mut()
            .zip(samplers_vec.iter_mut())
            .enumerate()
            .map(|(i, (sl, smp))| crate::model::DynSpecSlotReq {
                slot: sl,
                cur_tok: toks_vec[i],
                n_draft: if want_vec[i] { n_draft_max } else { 0 },
                want_mtp_kv: want_vec[i],
                sampler: smp,
                history: &hists_vec[i],
                params: &params_vec[i],
            })
            .collect();
        let b_res = self.model.gpu_mtp_multi_slot_step(&mut reqs);
        drop(reqs);
        let b_len = ids_vec.len();
        if let Ok(ref outs) = b_res {
            if b_len >= 2 {
                let tok_sum: u64 = outs.iter().map(|(_, _, ts)| ts.len() as u64).sum();
                self.total_dyn_batched_steps.fetch_add(1, Ordering::Relaxed);
                self.total_dyn_batched_tokens.fetch_add(tok_sum, Ordering::Relaxed);
            }
        }
        let mut my_out: Option<(
            crate::kv_cache::Slot,
            crate::sampler::Sampler,
            Result<(usize, usize, Vec<u32>), String>,
        )> = None;
        let mut g = self.dyn_batch_mu.lock().unwrap();
        match b_res {
            Ok(outs) => {
                for (((i, sl), smp), res_row) in slots_vec
                    .into_iter()
                    .enumerate()
                    .zip(samplers_vec.into_iter())
                    .zip(outs.into_iter())
                {
                    let tid = ids_vec[i];
                    if tid == my_id {
                        my_out = Some((sl, smp, Ok(res_row)));
                    } else {
                        g.completed.insert(tid, (sl, smp, Ok(res_row)));
                    }
                }
            }
            Err(e) => {
                for ((i, sl), smp) in slots_vec
                    .into_iter()
                    .enumerate()
                    .zip(samplers_vec.into_iter())
                {
                    let tid = ids_vec[i];
                    if tid == my_id {
                        my_out = Some((sl, smp, Err(e.clone())));
                    } else {
                        g.completed.insert(tid, (sl, smp, Err(e.clone())));
                    }
                }
            }
        }
        g.leader_running = false;
        self.dyn_batch_cv.notify_all();
        if let Some(res) = my_out {
            res
        } else {
            loop {
                if let Some(done) = g.completed.remove(&my_id) {
                    return done;
                }
                g = self.dyn_batch_cv.wait(g).unwrap();
            }
        }
    }

    fn effective_max_slots(&self, pol: &ElasticSlotPolicy, est_max: usize) -> usize {
        let cap = if pol.max_slots > 0 {
            pol.max_slots.min(crate::gpu_stream::MAX_HOT_SLOTS)
        } else {
            crate::gpu_stream::MAX_HOT_SLOTS
        };
        est_max.clamp(1, cap.max(1)).max(1)
    }

    pub fn slot_items_json(&self) -> Vec<json::Val> {
        let ck_by_slot: Vec<Vec<usize>> = self
            .kv_pool
            .try_lock()
            .ok()
            .map(|p| p.slots.iter().map(|s| s.checkpoint_positions()).collect())
            .unwrap_or_default();
        let lives = self.slot_live_snapshot();
        lives
            .iter()
            .enumerate()
            .map(|(id, live)| {
                let n_ctx = live.n_ctx.load(Ordering::Relaxed);
                let n_past = live.n_past.load(Ordering::Relaxed);
                let n_decoded = live.n_decoded.load(Ordering::Relaxed);
                let n_remain = live.n_remain.load(Ordering::Relaxed);
                let n_prompt = live.n_prompt_tokens.load(Ordering::Relaxed);
                let n_cache = live.n_prompt_tokens_cache.load(Ordering::Relaxed);
                let n_proc = live.n_prompt_tokens_processed.load(Ordering::Relaxed).min(n_prompt.max(n_past));
                let pp_tps = SlotLive::get_f64(&live.pp_tps_bits);
                let tg_tps = SlotLive::get_f64(&live.tg_tps_bits);
                let prompt_ms = SlotLive::get_f64(&live.prompt_ms_bits);
                let eval_ms = SlotLive::get_f64(&live.eval_ms_bits);
                let draft_acc = live.draft_accepted.load(Ordering::Relaxed);
                let draft_prop = live.draft_proposed.load(Ordering::Relaxed);

                let mut m = BTreeMap::new();
                let mut nt = BTreeMap::new();
                nt.insert("n_decoded".to_string(), json::Val::Num(n_decoded as f64));
                nt.insert("n_remain".to_string(), json::Val::Num(n_remain as f64));
                let mut tim = BTreeMap::new();
                tim.insert("cache_n".to_string(), json::Val::Num(n_cache as f64));
                tim.insert("prompt_n".to_string(), json::Val::Num(n_prompt.saturating_sub(n_cache) as f64));
                tim.insert("prompt_ms".to_string(), json::Val::Num(prompt_ms));
                tim.insert("prompt_per_second".to_string(), json::Val::Num(pp_tps));
                tim.insert("predicted_n".to_string(), json::Val::Num(n_decoded as f64));
                tim.insert("predicted_ms".to_string(), json::Val::Num(eval_ms));
                tim.insert("predicted_per_second".to_string(), json::Val::Num(tg_tps));
                tim.insert("draft_n".to_string(), json::Val::Num(draft_prop as f64));
                tim.insert("draft_n_accepted".to_string(), json::Val::Num(draft_acc as f64));
                let cks = ck_by_slot
                    .get(id)
                    .map(|v| v.iter().map(|&p| json::Val::Num(p as f64)).collect())
                    .unwrap_or_default();

                m.insert("id".to_string(), json::Val::Num(id as f64));
                m.insert("id_task".to_string(), json::Val::Num(live.id_task.load(Ordering::Relaxed) as f64));
                m.insert("is_processing".to_string(), json::Val::Bool(live.busy.load(Ordering::Relaxed)));
                m.insert("draining".to_string(), json::Val::Bool(live.draining.load(Ordering::Relaxed)));
                m.insert("n_ctx".to_string(), json::Val::Num(n_ctx as f64));
                m.insert("n_past".to_string(), json::Val::Num(n_past as f64));
                m.insert("n_decoded".to_string(), json::Val::Num(n_decoded as f64));
                m.insert("prompt_tokens".to_string(), json::Val::Num(n_prompt as f64));
                m.insert("n_prompt_tokens".to_string(), json::Val::Num(n_prompt as f64));
                m.insert("n_prompt_tokens_processed".to_string(), json::Val::Num(n_proc as f64));
                m.insert("n_prompt_tokens_cache".to_string(), json::Val::Num(n_cache as f64));
                m.insert("checkpoint_positions".to_string(), json::Val::Arr(cks));
                m.insert("next_token".to_string(), json::Val::Arr(vec![json::Val::Obj(nt)]));
                m.insert("timings".to_string(), json::Val::Obj(tim));
                json::Val::Obj(m)
            })
            .collect()
    }

    pub fn slot_status_report(&self) -> SlotStatusReport {
        let (active_slots, target_slots, busy_slots, draining_slots) = {
            let p = self.kv_pool.lock().unwrap();
            (p.active_slot_count(), p.target_slots, p.busy_slot_count(), p.draining_slot_count())
        };
        let hr = self.model.slot_headroom_info(active_slots);
        let pol = self.elastic_policy.lock().unwrap().clone();
        SlotStatusReport {
            active_slots,
            target_slots,
            busy_slots,
            draining_slots,
            baseline_slots: pol.baseline_slots,
            active_leases: pol.active_leases,
            min_slots: pol.min_slots,
            max_slots_cap: pol.max_slots,
            max_hot_slots_est: hr.max_hot_slots_est,
            per_slot_vram_bytes: hr.per_slot_vram_bytes,
            free_vram_bytes: hr.free_vram_bytes,
            headroom_floor_bytes: hr.headroom_floor_bytes,
            auto_enabled: pol.auto_enabled,
            idle_shrink_secs: pol.idle_shrink_secs,
            total_scale_ups: pol.total_scale_ups,
            total_scale_downs: pol.total_scale_downs,
            queued_waiters: self.queued_waiters.load(Ordering::Relaxed),
            total_queue_waits: self.total_queue_waits.load(Ordering::Relaxed),
            total_queue_timeouts: self.total_queue_timeouts.load(Ordering::Relaxed),
            total_demand_bursts: self.total_demand_bursts.load(Ordering::Relaxed),
            total_dyn_batched_steps: self.total_dyn_batched_steps.load(Ordering::Relaxed),
            total_dyn_batched_tokens: self.total_dyn_batched_tokens.load(Ordering::Relaxed),
            slots: self.slot_items_json(),
        }
    }

    /// Reclaim any newly-idle tail draining slots after an in-flight generation finishes.
    /// Strict lock order: `slot_resize_mu` -> `kv_pool` -> drop `kv_pool` -> `model.gpu_resize_slots`.
    pub fn try_finalize_draining_slots(&self) {
        let _rg = match self.slot_resize_mu.try_lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        let (old_len, new_len) = {
            let mut pool = self.kv_pool.lock().unwrap();
            let old_len = pool.slots.len();
            if old_len <= pool.target_slots {
                return;
            }
            let target = pool.target_slots;
            let new_len = pool.begin_shrink_to(target);
            if new_len == old_len {
                return;
            }
            {
                let mut lv = self.slot_live.write().unwrap();
                lv.truncate(new_len);
                for (i, l) in lv.iter().enumerate() {
                    if let Some(s) = pool.slots.get(i) {
                        l.draining.store(s.draining, Ordering::Relaxed);
                    }
                }
            }
            (old_len, new_len)
        };
        // `kv_pool` is dropped before acquiring GPU stream locks.
        if let Err(e) = self.model.gpu_resize_slots(new_len, true) {
            eprintln!("ferrum-slots: finalize GPU shrink {}->{} warning: {}", old_len, new_len, e);
        } else {
            let mut pol = self.elastic_policy.lock().unwrap();
            pol.total_scale_downs = pol.total_scale_downs.saturating_add(1);
            eprintln!("ferrum-slots: drained {} -> {} slots (live GPU VRAM freed)", old_len, new_len);
        }
    }

    pub fn maybe_reap_idle_burst_slots(&self) {
        let want_shrink_to = {
            let pol = self.elastic_policy.lock().unwrap();
            if !pol.auto_enabled || pol.active_leases > 0 {
                return;
            }
            let now = unix_now();
            if now.saturating_sub(pol.last_activity_unix) < pol.idle_shrink_secs {
                return;
            }
            pol.baseline_slots.max(pol.min_slots).max(1)
        };
        let cur_target = self.kv_pool.lock().unwrap().target_slots;
        if cur_target > want_shrink_to {
            let _ = self.resize_slots(SlotResizeReq {
                n_slots: Some(want_shrink_to),
                is_lease: true, // preserve baseline_slots
                ..Default::default()
            });
        }
    }

    pub fn ensure_burst_slots_for_demand(&self, desired_total: usize) -> Result<usize, String> {
        let eff_target = {
            let pol = self.elastic_policy.lock().unwrap();
            if !pol.auto_enabled {
                return Ok(self.active_slot_count());
            }
            let hr = self.model.slot_headroom_info(self.active_slot_count());
            let cap = self.effective_max_slots(&pol, hr.max_hot_slots_est);
            desired_total.min(cap).max(1)
        };
        let cur = self.active_slot_count();
        if eff_target <= cur {
            return Ok(cur);
        }
        let rep = self.resize_slots(SlotResizeReq {
            ensure_at_least: Some(eff_target),
            is_lease: false,
            ..Default::default()
        })?;
        Ok(rep.active_slots)
    }

    pub fn resize_slots(&self, req: SlotResizeReq) -> Result<SlotStatusReport, String> {
        let _rg = self.slot_resize_mu.lock().unwrap();
        let (cur_len, cur_target) = {
            let p = self.kv_pool.lock().unwrap();
            (p.slots.len(), p.target_slots)
        };
        let hr = self.model.slot_headroom_info(cur_len);

        // Apply policy updates first.
        let mut target_opt: Option<usize> = None;
        let mut update_baseline = false;
        {
            let mut pol = self.elastic_policy.lock().unwrap();
            if let Some(a) = req.auto {
                pol.auto_enabled = a;
            }
            if let Some(mn) = req.min_slots {
                pol.min_slots = mn.clamp(1, crate::gpu_stream::MAX_HOT_SLOTS);
            }
            if let Some(mx) = req.max_slots {
                pol.max_slots = mx.min(crate::gpu_stream::MAX_HOT_SLOTS);
            }
            if let Some(is) = req.idle_shrink_secs {
                pol.idle_shrink_secs = is.max(1);
            }
            if req.release_lease {
                pol.active_leases = pol.active_leases.saturating_sub(1);
                pol.last_activity_unix = unix_now();
                if pol.active_leases == 0 && pol.auto_enabled {
                    let floor = pol.baseline_slots.max(pol.min_slots).max(1);
                    if cur_target > floor {
                        target_opt = Some(floor);
                    }
                }
            } else if let Some(n) = req.n_slots {
                if n == 0 || n > crate::gpu_stream::MAX_HOT_SLOTS {
                    return Err(format!("n_slots must be in 1..={}", crate::gpu_stream::MAX_HOT_SLOTS));
                }
                target_opt = Some(n);
                update_baseline = !req.is_lease;
            } else if let Some(d) = req.delta {
                let next = if d >= 0 {
                    cur_target.saturating_add(d as usize)
                } else {
                    cur_target.saturating_sub(d.unsigned_abs())
                };
                if next == 0 || next > crate::gpu_stream::MAX_HOT_SLOTS {
                    return Err(format!("resulting n_slots {} out of range 1..={}", next, crate::gpu_stream::MAX_HOT_SLOTS));
                }
                target_opt = Some(next);
                update_baseline = !req.is_lease;
            } else if let Some(want) = req.ensure_at_least {
                let cap = if req.force {
                    crate::gpu_stream::MAX_HOT_SLOTS
                } else {
                    self.effective_max_slots(&pol, hr.max_hot_slots_est)
                };
                if req.is_lease {
                    pol.active_leases = pol.active_leases.saturating_add(1);
                }
                pol.last_activity_unix = unix_now();
                let clamped = want.min(cap).max(1);
                if clamped > cur_len || clamped > cur_target {
                    target_opt = Some(clamped);
                }
            }
        }

        let Some(target) = target_opt else {
            return Ok(self.slot_status_report());
        };

        if target > cur_len {
            // Grow path: allocate GPU first (rollback on multi-GPU OOM), then append CPU + SlotLive.
            self.model.gpu_resize_slots(target, req.force)?;
            {
                let mut pool = self.kv_pool.lock().unwrap();
                let mut lv = self.slot_live.write().unwrap();
                pool.grow_to(target);
                for s in &mut pool.slots {
                    if s.live.is_none() {
                        let live = Arc::new(SlotLive::new(s.n_ctx));
                        s.live = Some(Arc::clone(&live));
                        if s.id == lv.len() {
                            lv.push(live);
                        }
                    } else if let Some(ref existing) = s.live {
                        existing.draining.store(s.draining, Ordering::Relaxed);
                        if s.id >= lv.len() {
                            lv.push(Arc::clone(existing));
                        }
                    }
                }
                while lv.len() < pool.slots.len() {
                    let sid = lv.len();
                    let live = Arc::new(SlotLive::new(pool.slots[sid].n_ctx));
                    pool.slots[sid].live = Some(Arc::clone(&live));
                    lv.push(live);
                }
            }
            let mut pol = self.elastic_policy.lock().unwrap();
            pol.total_scale_ups = pol.total_scale_ups.saturating_add(1);
            pol.last_activity_unix = unix_now();
            if update_baseline {
                pol.baseline_slots = target;
            }
            eprintln!("ferrum-slots: hot-grew {} -> {} slots (zero-downtime)", cur_len, target);
            self.slot_release_cv.notify_all();
        } else if target < cur_len || target != cur_target {
            // Shrink or un-drain path: update target/draining flags under `kv_pool`,
            // pop contiguous idle tail slots, drop `kv_pool`, then free GPU slots.
            let new_phys = {
                let mut pool = self.kv_pool.lock().unwrap();
                let np = if target < pool.slots.len() {
                    pool.begin_shrink_to(target)
                } else {
                    pool.target_slots = target;
                    for s in &mut pool.slots {
                        let d = s.id >= target;
                        s.draining = d;
                        if let Some(ref lv) = s.live {
                            lv.draining.store(d, Ordering::Relaxed);
                        }
                    }
                    pool.slots.len()
                };
                {
                    let mut lv = self.slot_live.write().unwrap();
                    lv.truncate(np);
                    for (i, l) in lv.iter().enumerate() {
                        if let Some(s) = pool.slots.get(i) {
                            l.draining.store(s.draining, Ordering::Relaxed);
                        }
                    }
                }
                np
            };
            if new_phys < cur_len {
                self.model.gpu_resize_slots(new_phys, true)?;
                let mut pol = self.elastic_policy.lock().unwrap();
                pol.total_scale_downs = pol.total_scale_downs.saturating_add(1);
                pol.last_activity_unix = unix_now();
                if update_baseline {
                    pol.baseline_slots = target;
                }
                eprintln!(
                    "ferrum-slots: hot-shrunk {} -> {} physical slots (target={}, draining={})",
                    cur_len,
                    new_phys,
                    target,
                    new_phys.saturating_sub(target)
                );
            } else {
                let mut pol = self.elastic_policy.lock().unwrap();
                pol.last_activity_unix = unix_now();
                if update_baseline {
                    pol.baseline_slots = target;
                }
                if new_phys > target {
                    eprintln!(
                        "ferrum-slots: shrink scheduled {} -> target={} (draining busy tail slots)",
                        cur_len, target
                    );
                }
            }
        }

        // Optional blocking wait until busy draining tail slots finish and reclaim.
        if req.wait && self.active_slot_count() > target {
            let deadline = Instant::now() + std::time::Duration::from_millis(req.timeout_ms.max(100).min(120_000));
            loop {
                let now_phys = {
                    let mut pool = self.kv_pool.lock().unwrap();
                    let np = pool.begin_shrink_to(target);
                    {
                        let mut lv = self.slot_live.write().unwrap();
                        lv.truncate(np);
                        for (i, l) in lv.iter().enumerate() {
                            if let Some(s) = pool.slots.get(i) {
                                l.draining.store(s.draining, Ordering::Relaxed);
                            }
                        }
                    }
                    np
                };
                let cur_gpu = self.model.slot_headroom_info(now_phys).current_slots;
                if now_phys < cur_gpu || (now_phys <= target && self.kv_pool.lock().unwrap().draining_slot_count() == 0) {
                    let _ = self.model.gpu_resize_slots(now_phys, true);
                }
                if now_phys <= target {
                    break;
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let wg = self.slot_release_wait_mu.lock().unwrap();
                let _ = self.slot_release_cv.wait_timeout(wg, rem.min(std::time::Duration::from_millis(100)));
            }
        }

        Ok(self.slot_status_report())
    }

    pub fn with_flywheel(mut self, fw: Arc<crate::flywheel::FlywheelCollector>) -> Self {
        let _ = self.model.flywheel.set(Arc::clone(&fw));
        self.flywheel = Some(fw);
        self
    }

    /// Cache BPE tokenization for the static leading system+tools prompt block.
    /// Splits strictly before a special chat-turn token (`<|im_start|>`, `<|start_header_id|>`,
    /// or `<|start|>`) so token IDs remain 100% bit-for-bit identical to full `tok.encode`.
    pub fn encode_prompt_cached(&self, prompt: &str) -> Vec<u32> {
        let split_end = if prompt.starts_with("<|im_start|>system") {
            prompt
                .find("\n<|im_end|>\n")
                .map(|p| p + "\n<|im_end|>\n".len())
                .filter(|&e| e < prompt.len() && prompt[e..].starts_with("<|im_start|>"))
        } else if prompt.starts_with("<|begin_of_text|><|start_header_id|>system") {
            prompt
                .find("<|eot_id|>")
                .map(|p| p + "<|eot_id|>".len())
                .filter(|&e| e < prompt.len() && prompt[e..].starts_with("<|start_header_id|>"))
        } else if prompt.starts_with("<|bos|><|start|>system") {
            prompt
                .find("<|eot|>")
                .map(|p| p + "<|eot|>".len())
                .filter(|&e| e < prompt.len() && prompt[e..].starts_with("<|start|>"))
        } else {
            None
        };

        let Some(end) = split_end.filter(|&e| e >= 256) else {
            return self.model.tok.encode(prompt, self.model.tok.add_bos);
        };
        let prefix = &prompt[..end];
        let tail = &prompt[end..];
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in prefix.as_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        let cached = {
            let guard = self.prefix_tok_cache.lock().unwrap();
            guard
                .iter()
                .find(|(ch, cs, _)| *ch == h && cs == prefix)
                .map(|(_, _, ids)| ids.clone())
        };
        let mut ids = if let Some(hit) = cached {
            self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
            hit
        } else {
            let enc = self.model.tok.encode(prefix, self.model.tok.add_bos);
            let mut guard = self.prefix_tok_cache.lock().unwrap();
            if guard.len() >= 8 {
                guard.pop_front();
            }
            guard.push_back((h, prefix.to_string(), enc.clone()));
            enc
        };
        let tail_ids = self.model.tok.encode(tail, false);
        ids.extend_from_slice(&tail_ids);
        ids
    }
}

pub fn serve(state: Arc<ServerState>, host: &str, port: u16) -> Result<(), String> {
    // Accept comma-separated hosts (llama.cpp --host compatibility), e.g. "100.x.x.x,127.0.0.1".
    let hosts: Vec<&str> = host.split(',').map(|h| h.trim()).filter(|h| !h.is_empty()).collect();
    let mut listeners = Vec::new();
    for h in &hosts {
        let addr = format!("{}:{}", h, port);
        let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {} failed: {}", addr, e))?;
        eprintln!(
            "ferrum server listening on http://{} (model={}, backend={})",
            listener.local_addr().map(|a| a.to_string()).unwrap_or(addr),
            state.model.model_alias,
            state.model.engine.summary()
        );
        listeners.push(listener);
    }
    let mut handles = Vec::new();
    for listener in listeners {
        let st = Arc::clone(&state);
        handles.push(std::thread::spawn(move || {
            for stream in listener.incoming() {
                match stream {
                    Ok(sock) => {
                        let st = Arc::clone(&st);
                        std::thread::spawn(move || {
                            let _ = handle_conn(sock, st);
                        });
                    }
                    Err(e) => eprintln!("ferrum: accept error: {}", e),
                }
            }
        }));
    }
    // Lightweight idle burst-slot reaper (returns auto-bursted aux slots back to baseline).
    let st_reap = Arc::clone(&state);
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_secs(5));
        st_reap.maybe_reap_idle_burst_slots();
    });
    if state.model.opts.auto_mtp && state.model.cfg.n_experts == 0 {
        if state.model.has_gpu_dflash() {
            auto_mtp_set_status(&state, |st| {
                st.enabled = false;
                st.phase = "dflash2_active".to_string();
            });
        } else {
            spawn_auto_mtp_daemon(Arc::clone(&state));
        }
    }
    for h in handles { let _ = h.join(); }
    Ok(())
}

fn auto_mtp_busy(state: &ServerState) -> bool {
    state.active_gpu_decoders.load(Ordering::Relaxed) > 0
        || state.queued_waiters.load(Ordering::Relaxed) > 0
}

fn auto_mtp_set_status(state: &ServerState, f: impl FnOnce(&mut AutoMtpDaemonStatus)) {
    if let Ok(mut st) = state.auto_mtp_status.write() {
        f(&mut st);
    }
}

/// Live promotion gate: A/B the candidate against the incumbent arm
/// (suffix-only drafting when nothing has been promoted yet) on the same
/// 4-prompt greedy suite as the offline bench, then judge with
/// `judge_gate` (speedup margin + per-prompt floor + parity + UTF-8).
///
/// On Promote the candidate stays mounted. On any other outcome the
/// incumbent is restored (or unmounted back to suffix-only) before
/// returning, so live traffic never keeps an ungated sidecar. Traffic
/// arriving between prompts aborts the gate; a request that arrives
/// mid-prompt may share the candidate for that one prompt (<1s at
/// 48 tokens) and is detected before the next prompt.
fn run_live_promotion_gate(
    state: &Arc<ServerState>,
    candidate: &std::path::Path,
    incumbent: Option<&std::path::Path>,
) -> (crate::auto_mtp_daemon::GateOutcome, Option<crate::auto_mtp_daemon::GateReport>) {
    use crate::auto_mtp_daemon::{judge_gate, GateOutcome, GateReport};
    const SUITE: [(&str, &str); 4] = [
        ("prose_en", "Explain in two crisp paragraphs why speculative decoding accelerates autoregressive LLM inference without altering the greedy output distribution."),
        ("code_rust", "Write a compact Rust function implementing binary search on a sorted slice of i32 returning Result<usize, usize> with unit tests."),
        ("prose_ko", "트랜스포머 추론에서 KV 캐시가 메모리 대역폭을 절약하는 원리를 간결하게 설명해줘."),
        ("json_tool", "Return a JSON object with keys service, status, latency_ms, and checks describing a healthy inference backend."),
    ];
    let mut params = SamplingParams::default();
    params.temperature = 0.0;
    params.max_tokens = 48;
    params.repeat_penalty = 1.0;

    // One arm: returns (texts, tokens, eval_s, draft_proposed,
    // draft_accepted, per-prompt tps) or None when external traffic
    // arrived mid-arm. Per-prompt tps is measured per prompt (not the
    // arm ratio replicated) so the gate's per-prompt regression floor
    // can actually fire.
    let run_arm = |state: &Arc<ServerState>| -> Option<(Vec<String>, usize, f64, usize, usize, Vec<f64>)> {
        let req0 = state.total_requests.load(Ordering::Relaxed);
        let mut texts = Vec::new();
        let mut per_prompt_tps = Vec::new();
        let (mut toks, mut secs, mut dp, mut da) = (0usize, 0.0f64, 0usize, 0usize);
        for (i, &(_, prompt)) in SUITE.iter().enumerate() {
            if i > 0 {
                let expected = req0 + i as u64;
                if state.total_requests.load(Ordering::Relaxed) > expected
                    || state.queued_waiters.load(Ordering::Relaxed) > 0
                {
                    return None;
                }
            }
            match generate_for_prompt(state, prompt, false, &params, SlotRole::Aux, None, None) {
                Ok(r) => {
                    toks += r.eval_n;
                    secs += r.eval_ms / 1000.0;
                    dp += r.draft_proposed;
                    da += r.draft_accepted;
                    per_prompt_tps.push(r.eval_n as f64 / (r.eval_ms / 1000.0).max(1e-6));
                    texts.push(r.text);
                }
                Err(_) => return None,
            }
        }
        Some((texts, toks, secs, dp, da, per_prompt_tps))
    };

    let rollback = |state: &Arc<ServerState>| match incumbent {
        Some(p) => {
            let _ = state.model.hot_swap_dense_auto_mtp(p);
        }
        None => state.model.clear_dense_auto_mtp(),
    };

    struct GateBenchGuard<'a>(&'a crate::model::Model);
    impl<'a> Drop for GateBenchGuard<'a> {
        fn drop(&mut self) {
            self.0.set_gate_bench_active(false);
        }
    }
    state.model.set_gate_bench_active(true);
    let _gate_guard = GateBenchGuard(&state.model);

    auto_mtp_set_status(state, |st| {
        st.phase = "gate_bench".to_string();
        st.candidate_path = candidate.display().to_string();
    });
    // Ensure the incumbent arm really runs the incumbent: after a
    // restart or a previous aborted gate the mounted state may not
    // match the persisted incumbent, which would mismeasure the
    // baseline (and rollback would then mount a different config than
    // the one that was benched).
    let mounted = state.model.dense_auto_mtp_sidecar_path();
    let incumbent_mounted = match (incumbent, mounted.as_deref()) {
        (None, None) => true,
        (Some(p), Some(m)) => p == m,
        _ => false,
    };
    if !incumbent_mounted {
        rollback(state);
    }
    let reset_gate_caches = |state: &Arc<ServerState>| {
        let mut reset_ids = Vec::new();
        if let Ok(mut pool) = state.kv_pool.lock() {
            for sl in &mut pool.slots {
                if !sl.busy {
                    sl.reset();
                    reset_ids.push(sl.id);
                }
            }
        }
        for sid in reset_ids {
            state.model.clear_auto_mtp_slot(sid);
        }
        state.model.reset_auto_mtp_capture_state();
    };

    // Warmup prompt (discarded): clock ramp / suffix cold-start would
    // otherwise bias the incumbent arm slow and inflate speedup.
    let _ = generate_for_prompt(state, SUITE[0].1, false, &params, SlotRole::Aux, None, None);
    reset_gate_caches(state);
    let Some((inc_texts, inc_toks, inc_secs, _, _, inc_per_prompt)) = run_arm(state) else {
        return (GateOutcome::Aborted, None);
    };
    if let Err(e) = state.model.hot_swap_dense_auto_mtp(candidate) {
        rollback(state);
        return (GateOutcome::RejectSpeed(format!("candidate mount failed: {}", e)), None);
    }
    if state.model.has_gpu_stream() && state.model.dense_auto_mtp_vram_bytes() == 0 {
        // Silent CPU-reference downgrade: draft would not run on GPU.
        rollback(state);
        return (GateOutcome::RejectSpeed("candidate GPU mount failed (CPU reference)".to_string()), None);
    }
    reset_gate_caches(state);
    let Some((cand_texts, cand_toks, cand_secs, dp, da, cand_per_prompt)) = run_arm(state) else {
        rollback(state);
        return (GateOutcome::Aborted, None);
    };
    let parity_ok = inc_texts == cand_texts;
    let utf8_ok = cand_texts.iter().all(|t| !t.contains('\u{FFFD}'));
    let inc_tps = inc_toks as f64 / inc_secs.max(1e-6);
    let cand_tps = cand_toks as f64 / cand_secs.max(1e-6);
    let per_prompt_speedup: Vec<f64> = cand_per_prompt
        .iter()
        .zip(inc_per_prompt.iter())
        .map(|(c, i)| c / i.max(1e-6))
        .collect();
    let report = GateReport {
        incumbent_tps: inc_tps,
        candidate_tps: cand_tps,
        per_prompt_speedup,
        accept_rate: if dp > 0 { da as f64 / dp as f64 } else { 0.0 },
        tok_per_step: cand_toks as f64 / (cand_toks.saturating_sub(da).max(1)) as f64,
        draft_proposed: dp,
        parity_ok,
        utf8_ok,
        incumbent_tokens: inc_toks,
        candidate_tokens: cand_toks,
    };
    let outcome = judge_gate(&report);
    if outcome != GateOutcome::Promote {
        rollback(state);
    }
    (outcome, Some(report))
}

fn spawn_auto_mtp_daemon(state: Arc<ServerState>) {
    let _ = std::thread::Builder::new()
        .name("ferrum-auto-mtp-daemon".to_string())
        .spawn(move || {
            use crate::auto_mtp_daemon::{
                candidate_path, decide_daemon_action, sidecar_generation,
                AutoMtpPersisted, DaemonAction,
            };
            let work_dir = state
                .model
                .opts
                .auto_mtp_dir
                .clone()
                .unwrap_or_else(|| std::env::temp_dir().join("ferrum-auto-mtp"));
            let _ = std::fs::create_dir_all(&work_dir);
            let budget = crate::tiered_store::TieredBudgetPlanner::detect(
                &work_dir,
                256 * 1024 * 1024,
                state.model.opts.auto_mtp_ring_mb,
                state.model.opts.kv_ssd_cache_mb,
            );
            auto_mtp_set_status(&state, |st| {
                st.enabled = true;
                st.phase = "init".to_string();
                st.budget = Some(budget.to_json_val());
            });

            // Live capture: decode steps try_send paired samples; this
            // thread is the single replay-ring writer.
            let (cap_tx, cap_rx) = std::sync::mpsc::sync_channel::<crate::tiered_store::FrmtSample>(256);
            let capture_installed = state.model.install_auto_mtp_capture(cap_tx);
            if !capture_installed {
                eprintln!(
                    "ferrum auto-mtp: live capture unavailable ({}); self-play extract fallback",
                    state.model.auto_mtp_capture_blocker()
                );
            }

            // Scaffold the untrained init sidecar as a *train seed only*.
            // It is never mounted: initial serving is suffix-only drafting
            // until a candidate passes the promotion gate.
            let init_path = work_dir.join("gen_000_init.gguf");
            if !init_path.is_file() {
                if let Err(e) = crate::auto_mtp::scaffold_sidecar(&state.model.model_path, &init_path, 0.375) {
                    eprintln!("ferrum auto-mtp: scaffold seed failed: {}", e);
                    auto_mtp_set_status(&state, |st| st.phase = "seed_unavailable".to_string());
                }
            }

            let mut persisted = AutoMtpPersisted::load(&work_dir).unwrap_or(AutoMtpPersisted {
                best_val_kl: f32::INFINITY,
                ..Default::default()
            });
            // Legacy migration: an untrained init mounted by an old daemon
            // (state file present, no recorded incumbent) comes down now.
            if let Some(mounted) = state.model.dense_auto_mtp_sidecar_path() {
                let is_init = mounted.file_name().and_then(|s| s.to_str()) == Some("gen_000_init.gguf");
                if is_init && persisted.incumbent_path.is_none() {
                    state.model.clear_dense_auto_mtp();
                    eprintln!("ferrum auto-mtp: unmounted legacy untrained gen_000_init; suffix-only until gate promotion");
                } else if persisted.incumbent_path.is_none() {
                    // Explicit --mtp-patch (or previously promoted) sidecar:
                    // adopt as incumbent so gate A/B has a baseline.
                    persisted.incumbent_path = Some(mounted);
                }
            }
            if persisted.train_seed_path.is_none() && init_path.is_file() {
                persisted.train_seed_path = Some(init_path.clone());
            }
            // Generation counter never reuses numbers across restarts.
            if let Ok(rd) = std::fs::read_dir(&work_dir) {
                for e in rd.flatten() {
                    if let Some(g) = e.file_name().to_str().and_then(sidecar_generation) {
                        persisted.generation = persisted.generation.max(g);
                    }
                }
            }
            let _ = persisted.save(&work_dir);

            let ring_path = work_dir.join("replay.frmt");
            let mut ring = loop {
                match crate::tiered_store::FrmtMmapRing::open_or_create(
                    Some(&ring_path),
                    state.model.cfg.n_embd,
                    0,
                    budget.ssd_ring_bytes,
                    budget.hot_shard_ram_bytes.min(256 * 1024 * 1024),
                ) {
                    Ok(r) => break r,
                    Err(e) => {
                        eprintln!("ferrum auto-mtp: ring open failed: {}", e);
                        auto_mtp_set_status(&state, |st| st.phase = "ring_error".to_string());
                        std::thread::sleep(std::time::Duration::from_secs(5));
                    }
                }
            };

            let seeds = crate::auto_mtp_train::builtin_auto_mtp_seeds();
            let mut seed_idx = 0usize;
            let mut trainer: Option<crate::auto_mtp_train::HybridCpuGpuTrainer> = None;
            let mut pending: Option<(std::path::PathBuf, u64, u32, f32, f32)> = None; // (cand, gen, retries, val_kl, tau)
            let mut idle_since: Option<Instant> = None;
            let mut cycle = 0u64;
            // Per idle cycle: 128 steps x batch 16 = 2048 sample-tokens (<10s/cycle on GPU).
            // The trainer persists across cycles, so cumulative volume
            // reaches the 100k-300k token scale over ~50-150 idle
            // cycles without ever blocking traffic for one huge run.
            // All knobs are env-tunable for faster distillation.
            let train_steps: usize = std::env::var("FERRUM_AUTO_MTP_TRAIN_STEPS")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(128);
            let train_samples: usize = std::env::var("FERRUM_AUTO_MTP_TRAIN_SAMPLES")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(4096)
                .clamp(64, 32768);
            let train_lr: f32 = std::env::var("FERRUM_AUTO_MTP_LR")
                .ok()
                .and_then(|v| v.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1e-2)
                .unwrap_or(4e-4);
            auto_mtp_set_status(&state, |st| {
                st.phase = "idle".to_string();
                st.generation = persisted.generation;
                st.promotions = persisted.promotions;
                st.rejections = persisted.rejections;
                st.incumbent_path = persisted
                    .incumbent_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
                st.sidecar_path = st.incumbent_path.clone();
                st.train_seed_path = persisted
                    .train_seed_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default();
            });

            loop {
                // Always drain capture, traffic or not, so the bounded
                // channel never saturates during busy periods.
                let mut drained = 0usize;
                while let Ok(sample) = cap_rx.try_recv() {
                    if ring.push(sample).is_ok() {
                        drained += 1;
                    }
                }
                if drained > 0 {
                    let _ = ring.flush_header();
                }
                let (captured, dropped) = state.model.auto_mtp_capture_counts();
                let valid = ring.valid_slots();
                auto_mtp_set_status(&state, |st| {
                    st.ring_valid_slots = valid;
                    st.ring_capacity_slots = ring.capacity_slots();
                    st.captured_samples = captured;
                    st.dropped_samples = dropped;
                    st.selfplay_seed_idx = seed_idx as u64;
                });

                let busy = auto_mtp_busy(&state);
                if busy {
                    idle_since = None;
                    auto_mtp_set_status(&state, |st| st.phase = "paused_traffic".to_string());
                    std::thread::sleep(std::time::Duration::from_millis(200));
                    continue;
                }
                let idle_ms = idle_since
                    .get_or_insert_with(Instant::now)
                    .elapsed()
                    .as_millis() as u64;
                let mut action = decide_daemon_action(false, idle_ms, valid, 64);
                // Alternate train / self-play until the 300-seed rotation
                // is done or the ring reaches the target occupancy, so
                // training volume is not capped at the 64-sample threshold.
                if action == DaemonAction::Train
                    && valid < crate::auto_mtp_daemon::SELFPLAY_TARGET_SAMPLES
                    && seed_idx < seeds.len()
                    && cycle % 2 == 1
                {
                    action = DaemonAction::SelfPlay;
                }

                match action {
                    DaemonAction::DrainOnly => {
                        auto_mtp_set_status(&state, |st| {
                            st.phase = if valid < 64 { "waiting_samples" } else { "idle" }.to_string()
                        });
                        std::thread::sleep(std::time::Duration::from_millis(500));
                    }
                    DaemonAction::SelfPlay => {
                        auto_mtp_set_status(&state, |st| st.phase = "self_play".to_string());
                        let seed = seeds[seed_idx % seeds.len()].clone();
                        seed_idx += 1;
                        if capture_installed {
                            // Existing generate path: slot acquire, prefill,
                            // suffix/auto-mtp decode and capture all reuse
                            // the live wiring. Boost captures every step.
                            state.model.set_auto_mtp_capture_boost(true);
                            let mut params = SamplingParams::default();
                            params.temperature = 0.0;
                            params.max_tokens = crate::auto_mtp_daemon::SELFPLAY_CHUNK_TOKENS;
                            params.repeat_penalty = 1.0;
                            let res = generate_for_prompt(
                                &state,
                                &seed,
                                false,
                                &params,
                                SlotRole::Aux,
                                None,
                                None,
                            );
                            state.model.set_auto_mtp_capture_boost(false);
                            if let Err(e) = res {
                                eprintln!("ferrum auto-mtp: self-play chunk failed: {}", e);
                                std::thread::sleep(std::time::Duration::from_secs(2));
                            }
                        } else if !state.model.has_gpu_stream() {
                            // CPU-only fallback: offline extract core into
                            // the daemon-owned ring (no GPU tap hijack).
                            let _ = crate::auto_mtp_train::extract_to_ring(
                                &state.model,
                                &mut ring,
                                std::slice::from_ref(&seed),
                                crate::auto_mtp_daemon::SELFPLAY_CHUNK_TOKENS,
                                256,
                            );
                            let _ = ring.flush_header();
                        } else {
                            // GPU stream but capture install failed: do not
                            // hijack tap registration under live decode.
                            auto_mtp_set_status(&state, |st| {
                                st.phase = "capture_unavailable".to_string()
                            });
                            std::thread::sleep(std::time::Duration::from_secs(5));
                        }
                        idle_since = None;
                    }
                    DaemonAction::Train => {
                        cycle += 1;
                        // Pending candidate re-gate takes priority over
                        // further training.
                        if let Some((cand, gen, retries, val_kl, tau_sim)) = pending.take() {
                            let incumbent = persisted.incumbent_path.clone();
                            let (outcome, report) =
                                run_live_promotion_gate(&state, &cand, incumbent.as_deref());
                            finish_gate(
                                &state,
                                &work_dir,
                                &mut persisted,
                                &mut trainer,
                                &mut pending,
                                cand,
                                gen,
                                retries,
                                val_kl,
                                tau_sim,
                                outcome,
                                report,
                            );
                            idle_since = None;
                            continue;
                        }
                        let Some(seed_path) = persisted.train_seed_path.clone() else {
                            auto_mtp_set_status(&state, |st| st.phase = "seed_unavailable".to_string());
                            std::thread::sleep(std::time::Duration::from_secs(5));
                            continue;
                        };
                        let samples = ring.load_recent(train_samples);
                        if samples.len() < 64 {
                            std::thread::sleep(std::time::Duration::from_millis(500));
                            continue;
                        }
                        if trainer.is_none() {
                            let n_thr = budget.threads_for(0);
                            // GPU trainer when available (falls back to CPU
                            // internally); persistent across cycles so
                            // optimizer state and kernel compile amortize.
                            match crate::auto_mtp_train::HybridCpuGpuTrainer::from_model(
                                &state.model,
                                &seed_path,
                                false,
                                n_thr,
                            ) {
                                Ok(t) => trainer = Some(t),
                                Err(e) => {
                                    eprintln!("ferrum auto-mtp: trainer init failed: {}", e);
                                    std::thread::sleep(std::time::Duration::from_secs(5));
                                    continue;
                                }
                            }
                        }
                        let tr = trainer.as_mut().unwrap();
                        if !tr.use_gpu {
                            let maybe_dev = state
                                .model
                                .engine
                                .gpu
                                .as_ref()
                                .and_then(|g| g.as_stream_device());
                            tr.reacquire_gpu(maybe_dev);
                        }
                        auto_mtp_set_status(&state, |st| {
                            st.phase = "training".to_string();
                            st.trainer_gpu = tr.use_gpu;
                        });
                        let dev = if tr.use_gpu {
                            state
                                .model
                                .engine
                                .gpu
                                .as_ref()
                                .and_then(|g| g.as_stream_device())
                        } else {
                            None
                        };
                        let should_yield = || auto_mtp_busy(&state);
                        let warmup_steps = (train_steps / 12).clamp(2, 8);
                        let metrics = tr.train_loop(dev, &samples, train_steps, 16, train_lr, warmup_steps, &should_yield);
                        eprintln!(
                            "ferrum auto-mtp: train cycle steps={} gpu={} gpu_adamw={} q8_lora={} trainable={} micro_batch={} ms/step={:.1} eval_s={:.2} val_kl={:.4} tau={:.4} preempted={}",
                            metrics.steps_done,
                            metrics.used_gpu,
                            metrics.gpu_adamw,
                            metrics.q8_lora,
                            metrics.trainable_params,
                            metrics.micro_batch,
                            metrics.ms_per_step(),
                            metrics.eval_s,
                            metrics.val_kl,
                            metrics.tau_sim,
                            metrics.preempted
                        );
                        auto_mtp_set_status(&state, |st| {
                            st.train_steps += metrics.steps_done as u64;
                            st.last_val_kl = metrics.val_kl;
                            st.last_tau_sim = metrics.tau_sim;
                            st.last_train_ms_per_step = metrics.ms_per_step();
                            st.trainer_gpu = metrics.used_gpu;
                            if metrics.preempted {
                                st.preemptions += 1;
                                st.phase = "preempted".to_string();
                            }
                        });
                        let kl_ok = !persisted.best_val_kl.is_finite()
                            || metrics.val_kl <= persisted.best_val_kl - 0.02;
                        let tau_ok = metrics.tau_sim >= persisted.best_tau_sim;
                        let disk_ok = crate::os::disk_free_bytes(&work_dir)
                            .map(|b| b > crate::tiered_store::DISK_FREE_WATERMARK_BYTES)
                            .unwrap_or(false);
                        if metrics.steps_done < 8 || !kl_ok || !tau_ok || !tr.params_all_finite(dev) || !disk_ok {
                            // Keep training from the in-memory weights; the
                            // next idle cycle continues where this left off.
                            std::thread::sleep(std::time::Duration::from_secs(1));
                            continue;
                        }
                        persisted.generation += 1;
                        let gen = persisted.generation;
                        let cand = candidate_path(&work_dir, gen);
                        if let Err(e) = tr.save_sidecar(
                            dev,
                            &cand,
                            &[
                                ("ferrum.auto_mtp.val_kl", metrics.val_kl),
                                ("ferrum.auto_mtp.tau_sim", metrics.tau_sim),
                            ],
                        ) {
                            eprintln!("ferrum auto-mtp: candidate save failed: {}", e);
                            continue;
                        }
                        // best_val_kl/tau advance only in finish_gate,
                        // once the outcome is known (parity rejection must
                        // not raise the bar for the retry from old seed).
                        // Release trainer GPU residency/scratch before mounting
                        // the candidate sidecar for the live A/B gate: on tight
                        // VRAM (e.g. Glimmer 30B TP=2 on 11 GiB GPUs), holding
                        // `free_vram - 256 MiB` while `DenseAutoMtpGpu` allocates
                        // ~235 MiB on Rank 0 causes OOM / silent CPU downgrade.
                        // `release_gpu` pulls resident master weights + m/v to
                        // host so optimizer momentum is preserved across re-init.
                        tr.release_gpu(dev);
                        let _ = persisted.save(&work_dir);
                        let incumbent = persisted.incumbent_path.clone();
                        let (outcome, report) =
                            run_live_promotion_gate(&state, &cand, incumbent.as_deref());
                        finish_gate(
                            &state,
                            &work_dir,
                            &mut persisted,
                            &mut trainer,
                            &mut pending,
                            cand,
                            gen,
                            0,
                            metrics.val_kl,
                            metrics.tau_sim,
                            outcome,
                            report,
                        );
                        idle_since = None;
                    }
                }
            }
        });
}

/// Apply a gate outcome: promote / advance seed / quarantine / requeue,
/// persist state, prune old sidecars, and update status. Rollback of the
/// live mount already happened inside `run_live_promotion_gate` for every
/// non-Promote outcome.
#[allow(clippy::too_many_arguments)]
fn finish_gate(
    state: &Arc<ServerState>,
    work_dir: &std::path::Path,
    persisted: &mut crate::auto_mtp_daemon::AutoMtpPersisted,
    trainer: &mut Option<crate::auto_mtp_train::HybridCpuGpuTrainer>,
    pending: &mut Option<(std::path::PathBuf, u64, u32, f32, f32)>,
    cand: std::path::PathBuf,
    gen: u64,
    retries: u32,
    val_kl: f32,
    tau_sim: f32,
    outcome: crate::auto_mtp_daemon::GateOutcome,
    report: Option<crate::auto_mtp_daemon::GateReport>,
) {
    use crate::auto_mtp_daemon::{promoted_path, sidecar_generation, GateOutcome};
    let (outcome_str, phase) = match &outcome {
        GateOutcome::Promote => {
            let gen_path = promoted_path(work_dir, gen);
            // Copy + remount under the promoted name so the mounted path,
            // persisted incumbent and restart auto-mount all agree.
            let mounted_ok = std::fs::copy(&cand, &gen_path).is_ok()
                && state.model.hot_swap_dense_auto_mtp(&gen_path).is_ok();
            if mounted_ok {
                let _ = std::fs::remove_file(&cand);
                persisted.incumbent_path = Some(gen_path.clone());
            } else {
                // Candidate weights are already mounted from `cand`.
                persisted.incumbent_path = Some(cand.clone());
            }
            persisted.train_seed_path = persisted.incumbent_path.clone();
            persisted.promotions += 1;
            ("promoted", "promoted")
        }
        GateOutcome::RejectSpeed(reason) => {
            eprintln!("ferrum auto-mtp: gate rejected gen {} (speed): {}", gen, reason);
            // KL improved but speed did not: seed advances so the next
            // candidate starts from these weights; live incumbent stays.
            persisted.train_seed_path = Some(cand.clone());
            persisted.rejections += 1;
            ("rejected_speed", "gate_rejected")
        }
        GateOutcome::RejectParity(reason) => {
            eprintln!("ferrum auto-mtp: gate rejected gen {} (parity): {}", gen, reason);
            // Seed must not advance; drop the in-memory trainer so the
            // next cycle restarts from the last accepted seed file.
            // Release device buffers first: resident optimizer state is
            // ~16 bytes/param and would leak on every parity rejection.
            if let Some(tr) = trainer.as_mut() {
                let dev = if tr.use_gpu {
                    state.model.engine.gpu.as_ref().and_then(|g| g.as_stream_device())
                } else {
                    None
                };
                tr.release_gpu(dev);
            }
            *trainer = None;
            persisted.rejections += 1;
            ("rejected_parity", "gate_rejected")
        }
        GateOutcome::Inconclusive(reason) => {
            eprintln!("ferrum auto-mtp: gate inconclusive gen {}: {}", gen, reason);
            if retries >= 1 {
                persisted.train_seed_path = Some(cand.clone());
                persisted.rejections += 1;
                ("rejected_speed", "gate_rejected")
            } else {
                *pending = Some((cand.clone(), gen, retries + 1, val_kl, tau_sim));
                ("inconclusive", "gate_inconclusive")
            }
        }
        GateOutcome::Aborted => {
            if retries >= 5 {
                persisted.train_seed_path = Some(cand.clone());
                persisted.rejections += 1;
                ("rejected_speed", "gate_rejected")
            } else {
                *pending = Some((cand.clone(), gen, retries + 1, val_kl, tau_sim));
                ("aborted", "gate_aborted")
            }
        }
    };
    if !matches!(outcome, GateOutcome::RejectParity(_)) && pending.is_none() {
        persisted.best_val_kl = val_kl;
        persisted.best_tau_sim = tau_sim;
    }
    let _ = persisted.save(work_dir);
    // Prune: keep incumbent, train seed, init seed and the newest 3
    // promoted generations; drop stale candidates except the pending one.
    if let Ok(rd) = std::fs::read_dir(work_dir) {
        let keep: Vec<std::path::PathBuf> = [
            persisted.incumbent_path.clone(),
            persisted.train_seed_path.clone(),
            Some(work_dir.join("gen_000_init.gguf")),
            pending.as_ref().map(|p| p.0.clone()),
        ]
        .into_iter()
        .flatten()
        .collect();
        let mut gens: Vec<(u64, std::path::PathBuf)> = Vec::new();
        for e in rd.flatten() {
            let p = e.path();
            let nm = e.file_name();
            let Some(nm) = nm.to_str() else { continue };
            if keep.iter().any(|k| k == &p) {
                continue;
            }
            if nm.starts_with("cand_") && nm.ends_with(".gguf") {
                let _ = std::fs::remove_file(&p);
            } else if nm.starts_with("gen_") && nm.ends_with(".gguf") {
                if let Some(g) = sidecar_generation(nm) {
                    gens.push((g, p));
                }
            }
        }
        gens.sort_by_key(|(g, _)| *g);
        while gens.len() > 3 {
            let (_, old) = gens.remove(0);
            let _ = std::fs::remove_file(old);
        }
    }
    auto_mtp_set_status(state, |st| {
        st.phase = phase.to_string();
        st.generation = persisted.generation;
        st.promotions = persisted.promotions;
        st.rejections = persisted.rejections;
        st.gate_outcome = outcome_str.to_string();
        if let Some(r) = &report {
            st.gate_speedup = r.speedup();
            st.gate_incumbent_tps = r.incumbent_tps;
            st.gate_candidate_tps = r.candidate_tps;
            st.gate_accept_rate = r.accept_rate;
        }
        st.incumbent_path = persisted
            .incumbent_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        st.sidecar_path = st.incumbent_path.clone();
        st.train_seed_path = persisted
            .train_seed_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        st.candidate_path = pending
            .as_ref()
            .map(|p| p.0.display().to_string())
            .unwrap_or_default();
    });
}

#[allow(dead_code)]
pub struct TestServer {
    pub port: u16,
    _handle: std::thread::JoinHandle<()>,
}

#[allow(dead_code)]
pub fn spawn_ephemeral_server(state: Arc<ServerState>) -> Result<TestServer, String> {
    let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let handle = std::thread::spawn(move || {
        for stream in listener.incoming() {
            if let Ok(sock) = stream {
                let st = Arc::clone(&state);
                std::thread::spawn(move || {
                    let _ = handle_conn(sock, st);
                });
            }
        }
    });
    Ok(TestServer { port, _handle: handle })
}

fn unix_now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn write_http(sock: &mut TcpStream, status: u16, reason: &str, content_type: &str, body: &[u8]) {
    write_http_conn(sock, status, reason, content_type, body, false);
}

fn write_http_conn(
    sock: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
    keep_alive: bool,
) {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let hdr = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: {}\r\n\r\n",
        status, reason, content_type, body.len(), conn
    );
    let mut pkt = Vec::with_capacity(hdr.len() + body.len());
    pkt.extend_from_slice(hdr.as_bytes());
    pkt.extend_from_slice(body);
    let _ = sock.write_all(&pkt);
    let _ = sock.flush();
}

fn write_json_conn(sock: &mut TcpStream, status: u16, reason: &str, val: &json::Val, keep_alive: bool) {
    let s = val.to_json();
    write_http_conn(sock, status, reason, "application/json", s.as_bytes(), keep_alive);
}

const STUDIO_UI_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ferrum Studio v0.24</title>
<style>
:root{color-scheme:dark;--bg:#0d1117;--card:#161b22;--bd:#30363d;--tx:#e6edf3;--mut:#8b949e;--acc:#58a6ff;--ok:#3fb950;--warn:#d29922}
body{margin:0;padding:18px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;background:var(--bg);color:var(--tx);font-size:13px}
h1{font-size:16px;margin:0}h2{font-size:13px;margin:0 0 8px;color:var(--acc)}
.tabs{display:flex;gap:6px;margin:12px 0}.tab{background:#161b22;border:1px solid var(--bd);color:var(--tx);padding:6px 12px;border-radius:6px;cursor:pointer}
.tab.active{background:#1f6feb;border-color:#388bfd;font-weight:700}.pane{display:none}.pane.active{display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--bd);border-radius:8px;padding:12px}
.bar{height:8px;background:#21262d;border-radius:4px;overflow:hidden;margin:4px 0}.bar>i{display:block;height:100%;background:var(--acc)}
input,textarea,button,select{background:#0d1117;color:var(--tx);border:1px solid var(--bd);border-radius:6px;padding:6px 8px;font:inherit}
button{background:#238636;border-color:#2ea043;cursor:pointer;font-weight:600}button.sec{background:#21262d;border-color:var(--bd)}button:disabled{opacity:.5}
pre{white-space:pre-wrap;word-break:break-word;margin:6px 0 0;color:#c9d1d9;max-height:300px;overflow:auto}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:8px}.mut{color:var(--mut)}
</style>
</head>
<body>
<div class="row">
  <h1>Ferrum Unified Studio</h1>
  <span class="mut" id="hdr-meta">connecting...</span>
  <span style="flex:1"></span>
  <input id="apikey" type="password" placeholder="Optional API Key (Bearer)" style="width:220px">
</div>
<div class="tabs">
  <button class="tab active" onclick="showTab(0)">[1] Engine, Residency &amp; Cluster</button>
  <button class="tab" onclick="showTab(1)">[2] Interactive Code Agent</button>
  <button class="tab" onclick="showTab(2)">[3] Continuum 4-Tier Memory</button>
</div>
<div class="pane active" id="pane-0">
  <div class="grid">
    <div class="card"><h2>Backend &amp; Slots</h2><div id="slots" class="mut">loading...</div><div class="row" style="margin-top:8px"><button class="sec" onclick="resizeSlotsDelta(-1)">-1 Slot</button><button onclick="resizeSlotsDelta(1)">+1 Slot</button><button class="sec" onclick="toggleAutoSlots()">Auto</button><span id="slot-out" class="mut"></span></div></div>
    <div class="card"><h2>Expert Residency &amp; Rebalance</h2><div id="residency" class="mut">loading...</div><div class="row" style="margin-top:8px"><button onclick="rebalanceNow()">Rebalance Now</button><span id="reb-out" class="mut"></span></div></div>
    <div class="card"><h2>Cluster Peers</h2><div id="cluster" class="mut">loading...</div></div>
    <div class="card"><h2>Flywheel &amp; Agent Status</h2><div id="agent" class="mut">loading...</div><pre id="flywheel"></pre></div>
  </div>
</div>
<div class="pane" id="pane-1">
  <div class="card">
    <h2>Code Agent &amp; Multimodal Chat</h2>
    <div class="row">
      <select id="mode"><option value="chat">Stream Chat (/v1/chat/completions)</option><option value="agent">Autonomous Agent (/v1/agent/run)</option></select>
      <select id="think"><option value="auto">think: auto</option><option value="low">low</option><option value="med">med</option><option value="high">high</option></select>
      <select id="lang"><option value="">lang: default</option><option value="ko">ko</option><option value="en">en</option><option value="ja">ja</option><option value="zh">zh</option></select>
      <input type="file" id="imgfile" accept="image/*" style="max-width:210px">
      <button id="runbtn" onclick="runTask()">Send</button>
    </div>
    <textarea id="task" rows="4" style="width:100%;box-sizing:border-box" placeholder="Ask a coding question or attach an image (PNG/BMP/PPM/JPEG/SVG)..."></textarea>
    <pre id="out"></pre>
  </div>
</div>
<div class="pane" id="pane-2">
  <div class="card">
    <h2>Continuum 4-Tier Short-Context Long-Horizon Memory</h2>
    <div id="ctm-bars" class="mut">loading...</div>
    <pre id="ctm-json"></pre>
  </div>
</div>
<script>
const keyEl=document.getElementById('apikey');
keyEl.value=sessionStorage.getItem('ferrum_key')||'';
keyEl.oninput=()=>sessionStorage.setItem('ferrum_key',keyEl.value.trim());
function hdrs(){const h={'Content-Type':'application/json'};if(keyEl.value.trim())h['Authorization']='Bearer '+keyEl.value.trim();return h;}
function showTab(i){document.querySelectorAll('.tab').forEach((b,k)=>b.classList.toggle('active',k===i));document.querySelectorAll('.pane').forEach((p,k)=>p.classList.toggle('active',k===i));}
async function poll(){
  try{
    const [pr,sl,ag,cl,ct,fw]=await Promise.all([
      fetch('/props',{headers:hdrs()}),fetch('/slots',{headers:hdrs()}),fetch('/v1/agent/status',{headers:hdrs()}),
      fetch('/v1/cluster/status',{headers:hdrs()}),fetch('/v1/continuum/status',{headers:hdrs()}),fetch('/v1/flywheel/status',{headers:hdrs()})
    ]);
    if(pr.ok){
      const p=await pr.json();document.getElementById('hdr-meta').textContent=`${p.model_alias} | ${p.ferrum_backend} | v${p.ferrum_version||''}`;
      const er=p.expert_residency;
      document.getElementById('residency').innerHTML=er?`<div><b>${er.resident_slots}/${er.total_slots}</b> resident | live <b>${er.live_covered_pct}%</b> | opt ${er.optimal_covered_pct}% | drift ${er.drift_pct}% | reb ${er.rebalance_count||0} (${er.rebalance_swaps||0} swaps)</div><div class="bar"><i style="width:${Math.min(100,er.live_covered_pct||0)}%"></i></div>`:'<span class="mut">full VRAM or disabled</span>';
    }
    if(sl.ok){
      const arr=await sl.json();
      document.getElementById('slots').innerHTML=arr.map(s=>{const pct=Math.min(100,Math.round(100*(s.n_past||0)/Math.max(1,s.n_ctx||1)));const t=s.timings||{};const stLbl=s.draining?'<span style="color:#f85149">DRAINING</span>':(s.is_processing?'<span style="color:#d29922">BUSY</span>':'<span style="color:#3fb950">IDLE</span>');return `<div style="margin-bottom:8px"><b>slot ${s.id}</b> ${stLbl} | ${s.n_past}/${s.n_ctx} (${pct}%) | pp ${(t.prompt_per_second||0).toFixed(1)} | tg ${(t.predicted_per_second||0).toFixed(1)}<div class="bar"><i style="width:${pct}%"></i></div></div>`;}).join('');
    }
    if(ag.ok){const a=await ag.json();document.getElementById('agent').innerHTML=`<div><b>state:</b> ${a.state||'idle'} (${a.phase||''}) | step ${a.step||0}/${a.max_steps||0} | think ${a.think_level||'-'}</div>`;}
    if(fw.ok){const f=await fw.json();document.getElementById('flywheel').textContent=JSON.stringify(f.flywheel||{},null,2);}
    if(cl.ok){const c=await cl.json();document.getElementById('cluster').innerHTML=(c.peers||[]).map(p=>`<div><b>${p.name}</b> ${p.healthy?'<span style="color:#3fb950">UP</span>':'<span style="color:#f85149">DOWN</span>'} | ctx ${p.n_ctx} | slots ${p.free_slots}/${p.total_slots} | tg ${p.last_tg_tps}</div>`).join('')||'<span class="mut">single node</span>';}
    if(ct.ok){
      const c=await ct.json();const l0p=Math.min(100,Math.round(100*(c.l0_tokens||0)/Math.max(1,c.l0_max_tokens||800)));
      document.getElementById('ctm-bars').innerHTML=`<div><b>L0 Invariants:</b> ${c.l0_tokens||0}/${c.l0_max_tokens||0} tok (${c.invariants||0}/${c.max_invariants||0}) | <b>Packet:</b> ${c.packet_tokens||0}/${c.packet_budget||0} tok</div><div class="bar"><i style="width:${l0p}%"></i></div><div><b>L1 Tasks:</b> ${c.tasks_done||0}/${c.tasks_total||0} | <b>L2 Vault:</b> ${c.vault_items||0} | <b>L3:</b> ADR ${c.adrs||0} / Fact ${c.facts||0} / DeadEnd ${c.dead_ends||0}</div>`;
      document.getElementById('ctm-json').textContent=JSON.stringify(c,null,2);
    }
  }catch(e){document.getElementById('hdr-meta').textContent='offline';}
}
async function rebalanceNow(){
  const o=document.getElementById('reb-out');o.textContent='swapping...';
  try{const r=await fetch('/v1/experts/rebalance',{method:'POST',headers:hdrs(),body:JSON.stringify({max_swaps:32,min_drift_pct:0.5})});const j=await r.json();o.textContent=`swaps=${j.swaps_performed||0} ${j.covered_before_pct||0}%→${j.covered_after_pct||0}% (${j.elapsed_ms||0}ms)`;poll();}catch(e){o.textContent='err';}
}
async function resizeSlotsDelta(d){
  const o=document.getElementById('slot-out');o.textContent='resizing...';
  try{const r=await fetch('/v1/slots/resize',{method:'POST',headers:hdrs(),body:JSON.stringify({delta:d})});const j=await r.json();o.textContent=r.ok?`slots=${j.active_slots} (target ${j.target_slots}, draining ${j.draining_slots})`:(j.error?.message||'err');poll();}catch(e){o.textContent='err';}
}
async function toggleAutoSlots(){
  const o=document.getElementById('slot-out');
  try{const s=await fetch('/v1/slots/status',{headers:hdrs()}).then(x=>x.json());const nxt=!s.auto_enabled;const r=await fetch('/v1/slots/resize',{method:'POST',headers:hdrs(),body:JSON.stringify({auto:nxt})});const j=await r.json();o.textContent=r.ok?`auto=${j.auto_enabled}`:'err';poll();}catch(e){o.textContent='err';}
}
async function readImgDataUrl(){
  const f=document.getElementById('imgfile').files[0];if(!f)return null;
  return new Promise((res,rej)=>{const rd=new FileReader();rd.onload=()=>res(rd.result);rd.onerror=rej;rd.readAsDataURL(f);});
}
async function runTask(){
  const btn=document.getElementById('runbtn'),out=document.getElementById('out');btn.disabled=true;out.textContent='';
  try{
    const mode=document.getElementById('mode').value,txt=document.getElementById('task').value,lang=document.getElementById('lang').value,img=await readImgDataUrl();
    if(mode==='agent'){
      const r=await fetch('/v1/agent/run',{method:'POST',headers:hdrs(),body:JSON.stringify({task:txt,think:document.getElementById('think').value,quality:'strict'})});
      const j=await r.json();out.textContent=r.ok?(j.answer||JSON.stringify(j,null,2)):('ERROR '+r.status+': '+JSON.stringify(j));
    }else{
      const content=img?[{type:'text',text:txt||'Inspect image.'},{type:'image_url',image_url:{url:img}}]:txt;
      const body={messages:[{role:'user',content}],stream:true};if(lang)body.output_lang=lang;
      const r=await fetch('/v1/chat/completions',{method:'POST',headers:hdrs(),body:JSON.stringify(body)});
      const reader=r.body.getReader(),dec=new TextDecoder();let buf='';
      while(true){const {done,value}=await reader.read();if(done)break;buf+=dec.decode(value,{stream:true});const lines=buf.split('\n');buf=lines.pop()||'';for(const l of lines){if(!l.startsWith('data:'))continue;const d=l.slice(5).trim();if(d==='[DONE]')break;try{const j=JSON.parse(d);const c=j.choices?.[0]?.delta?.content||'';out.textContent+=c;}catch(_){}}}
    }
  }catch(e){out.textContent='ERROR: '+e;}finally{btn.disabled=false;poll();}
}
poll();setInterval(poll,2000);
</script>
</body></html>"#;

fn alias_list(raw: &str) -> Vec<String> {
    let list: Vec<String> = raw
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if list.is_empty() {
        vec![raw.trim().to_string()]
    } else {
        list
    }
}

fn primary_alias(raw: &str) -> String {
    alias_list(raw).into_iter().next().unwrap_or_default()
}

fn handle_conn(sock: TcpStream, state: Arc<ServerState>) -> Result<(), String> {
    let _ = sock.set_nodelay(true);
    let _ = sock.set_read_timeout(Some(std::time::Duration::from_secs(60)));
    let mut reader = BufReader::new(sock.try_clone().map_err(|e| e.to_string())?);
    let mut writer = sock;

    loop {
        let mut req_line = String::new();
        match reader.read_line(&mut req_line) {
            Ok(0) => return Ok(()),
            Ok(_) => {}
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut | std::io::ErrorKind::ConnectionReset) => return Ok(()),
            Err(e) => return Err(e.to_string()),
        }
        let parts: Vec<&str> = req_line.trim().split_whitespace().collect();
        if parts.len() < 2 {
            write_http(&mut writer, 400, "Bad Request", "text/plain", b"bad request line");
            return Ok(());
        }
        let method = parts[0];
        let raw_path = parts[1];
        let path = raw_path.split('?').next().unwrap_or(raw_path);
        let is_http10 = parts.get(2).map(|v| *v == "HTTP/1.0").unwrap_or(false);

        let mut content_len = 0usize;
        let mut auth_hdr = String::new();
        let mut req_conn_close = is_http10;
        let mut req_conn_ka = false;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                if kl == "content-length" {
                    content_len = v.trim().parse::<usize>().unwrap_or(0);
                } else if kl == "authorization" {
                    auth_hdr = v.trim().to_string();
                } else if kl == "connection" {
                    let vl = v.trim().to_ascii_lowercase();
                    if vl.contains("close") {
                        req_conn_close = true;
                    } else if vl.contains("keep-alive") {
                        req_conn_ka = true;
                    }
                }
            }
        }
        let keep_alive = !req_conn_close || (req_conn_ka && !is_http10);

        if method == "OPTIONS" {
            let hdr = format!(
                "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: {}\r\n\r\n",
                if keep_alive { "keep-alive" } else { "close" }
            );
            let _ = writer.write_all(hdr.as_bytes());
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        if path == "/health" {
            write_http_conn(&mut writer, 200, "OK", "application/json", br#"{"status":"ok"}"#, keep_alive);
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        let mut body_bytes = vec![0u8; content_len.min(16 * 1024 * 1024)];
        if !body_bytes.is_empty() {
            reader.read_exact(&mut body_bytes).map_err(|e| e.to_string())?;
        }
        let body_str = String::from_utf8_lossy(&body_bytes);

        // Allow `/ui` HTML shell to load without Bearer header (JS sends Bearer key for API calls).
        if (method, path) == ("GET", "/ui") || (method, path) == ("GET", "/") {
            if state.no_agent {
                write_http_conn(
                    &mut writer,
                    404,
                    "Not Found",
                    "application/json",
                    br#"{"error":{"message":"agent harness disabled on backend-only server (--no-agent)"}}"#,
                    keep_alive,
                );
            } else {
                write_http_conn(&mut writer, 200, "OK", "text/html; charset=utf-8", STUDIO_UI_HTML.as_bytes(), keep_alive);
            }
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        if let Some(expected_key) = &state.api_key {
            let got = auth_hdr.strip_prefix("Bearer ").unwrap_or(&auth_hdr);
            // api-key-file may hold one key per line (llama.cpp compatibility).
            if !expected_key.lines().map(|k| k.trim()).any(|k| !k.is_empty() && k == got) {
                write_http_conn(&mut writer, 401, "Unauthorized", "application/json", br#"{"error":{"message":"invalid api key"}}"#, false);
                return Ok(());
            }
        }

        let is_agent_route = path.starts_with("/v1/agent/") || path == "/a2a" || path == "/.well-known/agent.json";
        if is_agent_route && state.no_agent {
            write_http_conn(
                &mut writer,
                404,
                "Not Found",
                "application/json",
                br#"{"error":{"message":"agent harness disabled on backend-only server (--no-agent)"}}"#,
                keep_alive,
            );
            if !keep_alive {
                return Ok(());
            }
            continue;
        }

        let mut close_after = !keep_alive;
        match (method, path) {
            ("GET", "/v1/models") => {
                let data: Vec<json::Val> = alias_list(&state.model.model_alias)
                    .into_iter()
                    .map(|id| {
                        let mut m = BTreeMap::new();
                        m.insert("id".to_string(), json::Val::Str(id));
                        m.insert("object".to_string(), json::Val::Str("model".to_string()));
                        m.insert("owned_by".to_string(), json::Val::Str("ferrum".to_string()));
                        json::Val::Obj(m)
                    })
                    .collect();
                let mut root = BTreeMap::new();
                root.insert("object".to_string(), json::Val::Str("list".to_string()));
                root.insert("data".to_string(), json::Val::Arr(data));
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(root), keep_alive);
            }
            ("GET", "/props") => {
                let is_muse = state.model.cfg.arch.is_muse_glimmer();
                let is_gemma4 = state.model.cfg.arch.is_gemma4();
                let is_glm4 = state.model.cfg.arch.is_glm4();
                let kv_mutates_effort = is_muse || state.model.cfg.arch.is_qwen4() || is_gemma4 || is_glm4;
                let effort_levels = if is_muse {
                    vec![
                        json::Val::Str("low".to_string()),
                        json::Val::Str("medium".to_string()),
                        json::Val::Str("high".to_string()),
                        json::Val::Str("xhigh".to_string()),
                    ]
                } else {
                    vec![
                        json::Val::Str("low".to_string()),
                        json::Val::Str("high".to_string()),
                        json::Val::Str("xhigh".to_string()),
                    ]
                };
                let effort_rejected = if is_muse {
                    vec![
                        json::Val::Str("minimal".to_string()),
                        json::Val::Str("max".to_string()),
                    ]
                } else {
                    vec![
                        json::Val::Str("minimal".to_string()),
                        json::Val::Str("medium".to_string()),
                        json::Val::Str("max".to_string()),
                    ]
                };
                let mut caps = BTreeMap::new();
                caps.insert("supports_tools".to_string(), json::Val::Bool(true));
                caps.insert("supports_tool_calls".to_string(), json::Val::Bool(true));
                caps.insert("supports_parallel_tool_calls".to_string(), json::Val::Bool(true));
                caps.insert("supports_preserve_reasoning".to_string(), json::Val::Bool(true));
                caps.insert("supports_reasoning_effort".to_string(), json::Val::Bool(true));
                caps.insert("reasoning_effort_levels".to_string(), json::Val::Arr(effort_levels.clone()));
                caps.insert("reasoning_effort_rejected".to_string(), json::Val::Arr(effort_rejected));
                caps.insert("supports_per_request_thinking_budget".to_string(), json::Val::Bool(true));
                caps.insert("kv_prefix_mutates_on_effort_change".to_string(), json::Val::Bool(kv_mutates_effort));

                let mut dgs = BTreeMap::new();
                dgs.insert("n_ctx".to_string(), json::Val::Num(state.model.opts.n_ctx as f64));
                let srep = state.slot_status_report();
                let mut root = BTreeMap::new();
                root.insert("default_generation_settings".to_string(), json::Val::Obj(dgs));
                root.insert("total_slots".to_string(), json::Val::Num(srep.active_slots as f64));
                root.insert("target_slots".to_string(), json::Val::Num(srep.target_slots as f64));
                root.insert("draining_slots".to_string(), json::Val::Num(srep.draining_slots as f64));
                root.insert("queued_waiters".to_string(), json::Val::Num(srep.queued_waiters as f64));
                root.insert("max_hot_slots_est".to_string(), json::Val::Num(srep.max_hot_slots_est as f64));
                root.insert("per_slot_vram_mb".to_string(), json::Val::Num(((srep.per_slot_vram_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0));
                root.insert("free_vram_mb".to_string(), json::Val::Num(((srep.free_vram_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0));
                root.insert("auto_slots".to_string(), json::Val::Bool(srep.auto_enabled));
                root.insert("supports_hot_slots".to_string(), json::Val::Bool(true));
                root.insert("model_path".to_string(), json::Val::Str(state.model.gguf.path.to_string_lossy().into_owned()));
                root.insert("model_alias".to_string(), json::Val::Str(primary_alias(&state.model.model_alias)));
                root.insert("ferrum_version".to_string(), json::Val::Str(crate::FERRUM_VERSION.to_string()));
                root.insert("agent_enabled".to_string(), json::Val::Bool(!state.no_agent));
                root.insert("inprocess_agent".to_string(), json::Val::Bool(!state.no_agent));
                root.insert("ferrum_backend".to_string(), json::Val::Str(state.model.engine.summary()));
                root.insert("ferrum_multi_gpu".to_string(), json::Val::Str(state.model.multi_gpu_mode_tag().to_string()));
                let gpu_cnt = state.model.multi_gpu_gpu_count();
                root.insert("ferrum_gpu_count".to_string(), json::Val::Num(gpu_cnt as f64));
                root.insert("ferrum_gpu_mb".to_string(), json::Val::Num((state.model.gpu_bytes_uploaded / (1024 * 1024)) as f64));
                root.insert("ferrum_cpu_mb".to_string(), json::Val::Num((state.model.cpu_bytes_resident / (1024 * 1024)) as f64));
                let mut mgd = BTreeMap::new();
                mgd.insert("mode".to_string(), json::Val::Str(state.model.multi_gpu_mode_tag().to_string()));
                mgd.insert("gpu_count".to_string(), json::Val::Num(gpu_cnt as f64));
                mgd.insert("can_draft3".to_string(), json::Val::Bool(state.model.multi_gpu_can_draft3()));
                mgd.insert("gpu_mb".to_string(), json::Val::Num((state.model.gpu_bytes_uploaded / (1024 * 1024)) as f64));
                mgd.insert("cpu_mb".to_string(), json::Val::Num((state.model.cpu_bytes_resident / (1024 * 1024)) as f64));
                root.insert("multi_gpu_detail".to_string(), json::Val::Obj(mgd));
                if let Some(er) = state.model.expert_residency_stats() {
                    root.insert("expert_residency".to_string(), expert_residency_to_json(&er));
                }
                if let Some(ref fw) = state.flywheel {
                    root.insert("flywheel".to_string(), fw.status_json());
                }
                if let Some(ref lora) = state.model.gguf.lora {
                    root.insert("lora_adapters".to_string(), lora.to_json_val());
                } else {
                    root.insert("lora_adapters".to_string(), json::Val::Arr(Vec::new()));
                }
                {
                    let pol = state.output_lang_policy.read().unwrap();
                    root.insert("output_lang".to_string(), json::Val::Str(pol.label().to_string()));
                }
                root.insert("ferrum_prefix_cache_hits".to_string(), json::Val::Num(state.prefix_cache_hits.load(Ordering::Relaxed) as f64));
                root.insert("supports_reasoning_effort".to_string(), json::Val::Bool(true));
                root.insert("reasoning_effort_levels".to_string(), json::Val::Arr(effort_levels));
                root.insert("supports_per_request_thinking_budget".to_string(), json::Val::Bool(true));
                root.insert("kv_prefix_mutates_on_effort_change".to_string(), json::Val::Bool(kv_mutates_effort));
                root.insert("chat_template_caps".to_string(), json::Val::Obj(caps));
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(root), keep_alive);
            }
            ("GET", "/slots") => {
                let items = state.slot_items_json();
                write_json_conn(&mut writer, 200, "OK", &json::Val::Arr(items), keep_alive);
            }
            ("GET", "/slots/status") | ("GET", "/v1/slots/status") => {
                let rep = state.slot_status_report();
                write_json_conn(&mut writer, 200, "OK", &rep.to_json(), keep_alive);
            }
            ("POST", "/slots/resize") | ("POST", "/v1/slots/resize") => {
                let v = if body_str.trim().is_empty() {
                    json::Val::Obj(BTreeMap::new())
                } else {
                    match json::parse(&body_str) {
                        Ok(val) => val,
                        Err(_) => {
                            write_http_conn(&mut writer, 400, "Bad Request", "application/json", br#"{"error":{"message":"invalid json"}}"#, keep_alive);
                            if close_after { return Ok(()); }
                            continue;
                        }
                    }
                };
                let req = SlotResizeReq {
                    n_slots: v.get("n_slots").and_then(|x| x.as_f64()).filter(|n| *n >= 0.0).map(|n| n.round() as usize),
                    delta: v.get("delta").and_then(|x| x.as_f64()).map(|n| n.round() as isize),
                    ensure_at_least: v.get("ensure_at_least").and_then(|x| x.as_f64()).filter(|n| *n >= 1.0).map(|n| n.round() as usize),
                    is_lease: v.get("lease").and_then(|x| x.as_bool()).unwrap_or(false),
                    release_lease: v.get("release_lease").and_then(|x| x.as_bool()).unwrap_or(false),
                    auto: v.get("auto").and_then(|x| x.as_bool()),
                    min_slots: v.get("min_slots").and_then(|x| x.as_f64()).filter(|n| *n >= 1.0).map(|n| n.round() as usize),
                    max_slots: v.get("max_slots").and_then(|x| x.as_f64()).filter(|n| *n >= 0.0).map(|n| n.round() as usize),
                    idle_shrink_secs: v.get("idle_shrink_secs").and_then(|x| x.as_f64()).filter(|n| *n >= 1.0).map(|n| n.round() as u64),
                    wait: v.get("wait").and_then(|x| x.as_bool()).unwrap_or(false),
                    timeout_ms: v.get("timeout_ms").and_then(|x| x.as_f64()).filter(|n| *n >= 0.0).map(|n| n.round() as u64).unwrap_or(15_000),
                    force: v.get("force").and_then(|x| x.as_bool()).unwrap_or(false),
                };
                match state.resize_slots(req) {
                    Ok(rep) => write_json_conn(&mut writer, 200, "OK", &rep.to_json(), keep_alive),
                    Err(e) => {
                        let status = if e.contains("insufficient VRAM") || e.contains("alloc failed") { 507 } else { 400 };
                        let reason = if status == 507 { "Insufficient Storage" } else { "Bad Request" };
                        let mut err = BTreeMap::new();
                        err.insert("message".to_string(), json::Val::Str(e));
                        let mut wrap = BTreeMap::new();
                        wrap.insert("error".to_string(), json::Val::Obj(err));
                        write_json_conn(&mut writer, status, reason, &json::Val::Obj(wrap), keep_alive);
                    }
                }
            }
            ("GET", "/metrics") => {
                let srep = state.slot_status_report();
                let busy = srep.busy_slots;
                let body = format!(
                    "# TYPE ferrum:prompt_tokens_total counter\n\
                     ferrum:prompt_tokens_total {}\n\
                     # TYPE ferrum:tokens_predicted_total counter\n\
                     ferrum:tokens_predicted_total {}\n\
                     # TYPE ferrum:requests_processing gauge\n\
                     ferrum:requests_processing {}\n\
                     # TYPE ferrum_prompt_tokens_total counter\n\
                     ferrum_prompt_tokens_total {}\n\
                     # TYPE ferrum_tokens_predicted_total counter\n\
                     ferrum_tokens_predicted_total {}\n\
                     # TYPE ferrum_requests_processing gauge\n\
                     ferrum_requests_processing {}\n\
                     # TYPE ferrum_requests_total counter\n\
                     ferrum_requests_total {}\n\
                     # TYPE ferrum_prefix_cache_hits_total counter\n\
                     ferrum_prefix_cache_hits_total {}\n\
                     # TYPE ferrum_slots_total gauge\n\
                     ferrum_slots_total {}\n\
                     # TYPE ferrum_slots_target gauge\n\
                     ferrum_slots_target {}\n\
                     # TYPE ferrum_slots_draining gauge\n\
                     ferrum_slots_draining {}\n\
                     # TYPE ferrum_slots_max_estimated gauge\n\
                     ferrum_slots_max_estimated {}\n\
                     # TYPE ferrum_slot_scale_ups_total counter\n\
                     ferrum_slot_scale_ups_total {}\n\
                     # TYPE ferrum_slot_scale_downs_total counter\n\
                     ferrum_slot_scale_downs_total {}\n\
                     # TYPE ferrum_slot_queue_waiters gauge\n\
                     ferrum_slot_queue_waiters {}\n\
                     # TYPE ferrum_slot_queue_waits_total counter\n\
                     ferrum_slot_queue_waits_total {}\n\
                     # TYPE ferrum_slot_queue_timeouts_total counter\n\
                     ferrum_slot_queue_timeouts_total {}\n\
                     # TYPE ferrum_slot_demand_bursts_total counter\n\
                     ferrum_slot_demand_bursts_total {}\n\
                     # TYPE ferrum_dyn_batch_steps_total counter\n\
                     ferrum_dyn_batch_steps_total {}\n\
                     # TYPE ferrum_dyn_batch_tokens_total counter\n\
                     ferrum_dyn_batch_tokens_total {}\n",
                    state.total_prompt_tokens.load(Ordering::Relaxed),
                    state.total_gen_tokens.load(Ordering::Relaxed),
                    busy,
                    state.total_prompt_tokens.load(Ordering::Relaxed),
                    state.total_gen_tokens.load(Ordering::Relaxed),
                    busy,
                    state.total_requests.load(Ordering::Relaxed),
                    state.prefix_cache_hits.load(Ordering::Relaxed),
                    srep.active_slots,
                    srep.target_slots,
                    srep.draining_slots,
                    srep.max_hot_slots_est,
                    srep.total_scale_ups,
                    srep.total_scale_downs,
                    srep.queued_waiters,
                    srep.total_queue_waits,
                    srep.total_queue_timeouts,
                    srep.total_demand_bursts,
                    srep.total_dyn_batched_steps,
                    srep.total_dyn_batched_tokens,
                );
                write_http_conn(&mut writer, 200, "OK", "text/plain; version=0.0.4", body.as_bytes(), keep_alive);
            }
            ("GET", "/v1/agent/status") => {
                let val = state
                    .active_agent_status
                    .lock()
                    .unwrap()
                    .clone()
                    .or_else(|| {
                        let base = state.agent_cfg_dir.clone().unwrap_or_else(|| std::path::PathBuf::from("."));
                        let p_new = base.join(".ferrum-harness").join("status.json");
                        let p_old = base.join(".qwen-harness").join("status.json");
                        let txt = std::fs::read_to_string(&p_new)
                            .or_else(|_| std::fs::read_to_string(&p_old))
                            .ok()?;
                        json::parse(&txt).ok()
                    })
                    .unwrap_or_else(|| {
                        json::parse(r#"{"state":"idle","phase":"idle","engine":"ferrum-agent-rs"}"#).unwrap()
                    });
                write_json_conn(&mut writer, 200, "OK", &val, keep_alive);
            }
            ("POST", "/v1/agent/run") => {
                let Ok(v) = json::parse(&body_str) else {
                    write_http_conn(&mut writer, 400, "Bad Request", "application/json", br#"{"error":{"message":"invalid json"}}"#, keep_alive);
                    if close_after { return Ok(()); }
                    continue;
                };
                let task = v.get("task").and_then(|x| x.as_str()).unwrap_or("").trim().to_string();
                if task.is_empty() {
                    write_http_conn(&mut writer, 400, "Bad Request", "application/json", br#"{"error":{"message":"missing task"}}"#, keep_alive);
                    if close_after { return Ok(()); }
                    continue;
                }
                let ws = v.get("workspace").and_then(|x| x.as_str());
                let cfg_dir_hint = state.agent_cfg_dir.as_ref().map(|p| {
                    let nf = p.join("ferrum-harness.json");
                    if nf.is_file() { nf } else { p.join("qwen-harness.json") }
                });
                let (mut cfg, cfg_dir) = crate::agent::load_agent_config(
                    cfg_dir_hint.as_deref().and_then(|p| p.to_str()),
                    ws,
                );
                let is_loopback = writer
                    .peer_addr()
                    .map(|a| a.ip().is_loopback())
                    .unwrap_or(false);
                if let Some(custom_cfg) = v.get("cfg") {
                    if state.api_key.is_some() || is_loopback {
                        crate::agent::deep_merge_json(&mut cfg, custom_cfg.clone());
                    } else {
                        write_http_conn(
                            &mut writer,
                            403,
                            "Forbidden",
                            "application/json",
                            br#"{"error":{"message":"cfg override requires loopback or API key"}}"#,
                            keep_alive,
                        );
                        if close_after { return Ok(()); }
                        continue;
                    }
                }
                if let Some(qm) = v.get("quality").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    if let json::Val::Obj(ref mut cm) = cfg {
                        let mut q = cm.get("quality").cloned().unwrap_or(json::Val::Obj(BTreeMap::new()));
                        if let json::Val::Obj(ref mut qm_obj) = q {
                            qm_obj.insert("mode".to_string(), json::Val::Str(qm.to_string()));
                        }
                        cm.insert("quality".to_string(), q);
                    }
                }
                let task_id_opt = v.get("task_id").and_then(|x| match x {
                    json::Val::Str(s) if !s.is_empty() => Some(s.clone()),
                    json::Val::Num(n) if *n != 0.0 => Some(format!("{}", *n as i64)),
                    _ => None,
                });
                let mut sess = crate::agent::AgentSession::new(cfg, cfg_dir);
                sess.inprocess_server = Some(Arc::clone(&state));
                let req = crate::agent::RunRequest {
                    task,
                    context: v.get("context").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                    header: v.get("header").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                    task_id: task_id_opt,
                    title: v.get("title").and_then(|x| x.as_str()).unwrap_or("").to_string(),
                    think_override: v.get("think").and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()),
                    tier_override: v.get("tier").and_then(|x| x.as_str()).filter(|s| !s.is_empty()).map(|s| s.to_string()),
                    adversarial_override: v.get("adversarial").and_then(|x| x.as_bool()),
                };
                match crate::agent::run_agent(&mut sess, &req) {
                    Ok((ans, sum)) => {
                        let mut out = BTreeMap::new();
                        out.insert("answer".to_string(), json::Val::Str(ans));
                        out.insert("summary".to_string(), sum);
                        write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(out), keep_alive);
                    }
                    Err(e) => {
                        let mut em = BTreeMap::new();
                        em.insert("message".to_string(), json::Val::Str(e));
                        let mut root = BTreeMap::new();
                        root.insert("error".to_string(), json::Val::Obj(em));
                        write_json_conn(&mut writer, 500, "Internal Server Error", &json::Val::Obj(root), keep_alive);
                    }
                }
            }
            ("POST", "/tokenize") => {
                let Ok(v) = json::parse(&body_str) else {
                    write_http_conn(&mut writer, 400, "Bad Request", "application/json", br#"{"error":"invalid json"}"#, keep_alive);
                    if close_after { return Ok(()); }
                    continue;
                };
                let content = v.get("content").and_then(|x| x.as_str()).unwrap_or("");
                let add_special = v.get("add_special").and_then(|x| x.as_bool()).unwrap_or(false);
                let ids = state.model.tok.encode(content, add_special);
                let mut m = BTreeMap::new();
                m.insert("tokens".to_string(), json::Val::Arr(ids.into_iter().map(|i| json::Val::Num(i as f64)).collect()));
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(m), keep_alive);
            }
            ("POST", "/detokenize") => {
                let Ok(v) = json::parse(&body_str) else {
                    write_http_conn(&mut writer, 400, "Bad Request", "application/json", br#"{"error":"invalid json"}"#, keep_alive);
                    if close_after { return Ok(()); }
                    continue;
                };
                let ids: Vec<u32> = v
                    .get("tokens")
                    .and_then(|x| x.as_arr())
                    .map(|arr| arr.iter().filter_map(|t| t.as_usize().map(|u| u as u32)).collect())
                    .unwrap_or_default();
                let mut m = BTreeMap::new();
                m.insert("content".to_string(), json::Val::Str(state.model.tok.decode(&ids)));
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(m), keep_alive);
            }
            ("GET", "/v1/flywheel/status") => {
                let mut m = BTreeMap::new();
                if let Some(ref fw) = state.flywheel {
                    m.insert("flywheel".to_string(), fw.status_json());
                } else {
                    let mut off = BTreeMap::new();
                    off.insert("enabled".to_string(), json::Val::Bool(false));
                    m.insert("flywheel".to_string(), json::Val::Obj(off));
                }
                if let Some(er) = state.model.expert_residency_stats() {
                    m.insert("expert_residency".to_string(), expert_residency_to_json(&er));
                }
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(m), keep_alive);
            }
            ("POST", "/v1/flywheel/flush") => {
                if let Some(ref fw) = state.flywheel {
                    fw.flush();
                }
                state.model.flush_expert_hist();
                let mut m = BTreeMap::new();
                if let Some(ref fw) = state.flywheel {
                    m.insert("flywheel".to_string(), fw.status_json());
                } else {
                    let mut off = BTreeMap::new();
                    off.insert("enabled".to_string(), json::Val::Bool(false));
                    m.insert("flywheel".to_string(), json::Val::Obj(off));
                }
                if let Some(er) = state.model.expert_residency_stats() {
                    m.insert("expert_residency".to_string(), expert_residency_to_json(&er));
                }
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(m), keep_alive);
            }
            ("POST", "/v1/experts/rebalance") => {
                let req_v = json::parse(&body_str).ok();
                let max_swaps = req_v
                    .as_ref()
                    .and_then(|v| v.get("max_swaps"))
                    .and_then(|x| x.as_usize())
                    .unwrap_or(32)
                    .clamp(1, 256);
                let min_drift = req_v
                    .as_ref()
                    .and_then(|v| v.get("min_drift_pct"))
                    .and_then(|x| x.as_f64())
                    .unwrap_or(0.0);
                // Hold kv_pool lock so zero decode kernels access exp_map during swap.
                let _pool_guard = state.kv_pool.lock().unwrap();
                match state.model.rebalance_expert_residency(max_swaps, min_drift) {
                    Ok(rep) => {
                        state.last_rebalance_unix.store(unix_now(), Ordering::Relaxed);
                        let mut m = BTreeMap::new();
                        m.insert("swaps_performed".to_string(), json::Val::Num(rep.swaps_performed as f64));
                        m.insert("layers_touched".to_string(), json::Val::Num(rep.layers_touched as f64));
                        m.insert("covered_before_pct".to_string(), json::Val::Num((rep.covered_before_pct * 100.0).round() / 100.0));
                        m.insert("covered_after_pct".to_string(), json::Val::Num((rep.covered_after_pct * 100.0).round() / 100.0));
                        m.insert("drift_after_pct".to_string(), json::Val::Num((rep.drift_after_pct * 100.0).round() / 100.0));
                        m.insert("bytes_copied".to_string(), json::Val::Num(rep.bytes_copied as f64));
                        m.insert("elapsed_ms".to_string(), json::Val::Num((rep.elapsed_ms * 100.0).round() / 100.0));
                        write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(m), keep_alive);
                    }
                    Err(e) => {
                        let mut m = BTreeMap::new();
                        m.insert("error".to_string(), json::Val::Str(e));
                        write_json_conn(&mut writer, 500, "Internal Server Error", &json::Val::Obj(m), keep_alive);
                    }
                }
            }
            ("GET", "/v1/cluster/status") => {
                let (cfg, cfg_dir) = if let Some(ref d) = state.agent_cfg_dir {
                    crate::agent::load_agent_config(Some(&d.join("ferrum-harness.json").to_string_lossy()), None)
                } else {
                    (crate::agent::default_agent_config(), std::path::PathBuf::from("."))
                };
                let p_base = cfg
                    .get("backend")
                    .and_then(|b| b.get("api_base"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("http://127.0.0.1:8080/v1");
                let p_key = state.api_key.as_deref().unwrap_or("");
                let _ = cfg_dir;
                let st = crate::cluster::cluster_status_json(&cfg, p_base, p_key);
                write_json_conn(&mut writer, 200, "OK", &st, keep_alive);
            }
            ("GET", "/v1/continuum/status") => {
                let ws = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
                let store = crate::continuum::ContinuumStore::new(&ws);
                let sum = store.summary();
                let mut m = BTreeMap::new();
                m.insert("initialized".to_string(), json::Val::Bool(sum.initialized));
                m.insert("profile".to_string(), json::Val::Str(sum.profile));
                m.insert("l0_tokens".to_string(), json::Val::Num(sum.l0_tokens as f64));
                m.insert("l0_max_tokens".to_string(), json::Val::Num(sum.l0_max_tokens as f64));
                m.insert("invariants".to_string(), json::Val::Num(sum.invariants as f64));
                m.insert("max_invariants".to_string(), json::Val::Num(sum.max_invariants as f64));
                m.insert("packet_tokens".to_string(), json::Val::Num(sum.packet_tokens as f64));
                m.insert("packet_budget".to_string(), json::Val::Num(sum.packet_budget as f64));
                m.insert("adrs".to_string(), json::Val::Num(sum.adrs as f64));
                m.insert("facts".to_string(), json::Val::Num(sum.facts as f64));
                m.insert("dead_ends".to_string(), json::Val::Num(sum.dead_ends as f64));
                m.insert("vault_items".to_string(), json::Val::Num(sum.vault_items as f64));
                m.insert("episodes".to_string(), json::Val::Num(sum.episodes as f64));
                m.insert("tasks_done".to_string(), json::Val::Num(sum.tasks_done as f64));
                m.insert("tasks_total".to_string(), json::Val::Num(sum.tasks_total as f64));
                m.insert("active_task".to_string(), json::Val::Str(sum.active_task));
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(m), keep_alive);
            }
            ("GET", "/v1/auto-mtp/status") => {
                let st = state.auto_mtp_status.read().unwrap();
                let mut m = BTreeMap::new();
                m.insert("enabled".to_string(), json::Val::Bool(st.enabled));
                m.insert("phase".to_string(), json::Val::Str(st.phase.clone()));
                m.insert("generation".to_string(), json::Val::Num(st.generation as f64));
                m.insert("sidecar_path".to_string(), json::Val::Str(st.sidecar_path.clone()));
                m.insert(
                    "sidecar_vram_mb".to_string(),
                    json::Val::Num(((state.model.dense_auto_mtp_vram_bytes() as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0),
                );
                m.insert("ring_valid_slots".to_string(), json::Val::Num(st.ring_valid_slots as f64));
                m.insert("ring_capacity_slots".to_string(), json::Val::Num(st.ring_capacity_slots as f64));
                m.insert("train_steps".to_string(), json::Val::Num(st.train_steps as f64));
                m.insert("last_val_kl".to_string(), json::Val::Num(st.last_val_kl as f64));
                m.insert("last_tau_sim".to_string(), json::Val::Num(st.last_tau_sim as f64));
                m.insert("promotions".to_string(), json::Val::Num(st.promotions as f64));
                m.insert("preemptions".to_string(), json::Val::Num(st.preemptions as f64));
                m.insert("captured_samples".to_string(), json::Val::Num(st.captured_samples as f64));
                m.insert("dropped_samples".to_string(), json::Val::Num(st.dropped_samples as f64));
                m.insert("selfplay_seed_idx".to_string(), json::Val::Num(st.selfplay_seed_idx as f64));
                m.insert("incumbent_path".to_string(), json::Val::Str(st.incumbent_path.clone()));
                m.insert("train_seed_path".to_string(), json::Val::Str(st.train_seed_path.clone()));
                m.insert("candidate_path".to_string(), json::Val::Str(st.candidate_path.clone()));
                m.insert("gate_outcome".to_string(), json::Val::Str(st.gate_outcome.clone()));
                m.insert("gate_speedup".to_string(), json::Val::Num(st.gate_speedup));
                m.insert("gate_incumbent_tps".to_string(), json::Val::Num(st.gate_incumbent_tps));
                m.insert("gate_candidate_tps".to_string(), json::Val::Num(st.gate_candidate_tps));
                m.insert("gate_accept_rate".to_string(), json::Val::Num(st.gate_accept_rate));
                m.insert("rejections".to_string(), json::Val::Num(st.rejections as f64));
                m.insert("last_train_ms_per_step".to_string(), json::Val::Num(st.last_train_ms_per_step));
                m.insert("trainer_gpu".to_string(), json::Val::Bool(st.trainer_gpu));
                if let Some(ref b) = st.budget {
                    m.insert("budget".to_string(), b.clone());
                }
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(m), keep_alive);
            }
            ("GET", "/v1/output-lang") => {
                let pol = state.output_lang_policy.read().unwrap();
                let mut m = BTreeMap::new();
                m.insert("output_lang".to_string(), json::Val::Str(pol.label().to_string()));
                m.insert("strict".to_string(), json::Val::Bool(pol.strict));
                m.insert("active".to_string(), json::Val::Bool(pol.is_active()));
                write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(m), keep_alive);
            }
            ("POST", "/v1/output-lang") => {
                let Ok(v) = json::parse(&body_str) else {
                    write_http_conn(&mut writer, 400, "Bad Request", "application/json", br#"{"error":{"message":"invalid json"}}"#, keep_alive);
                    if close_after { return Ok(()); }
                    continue;
                };
                let spec = v
                    .get("output_lang")
                    .or_else(|| v.get("lang"))
                    .and_then(|x| x.as_str())
                    .unwrap_or("off");
                let strict = v.get("strict").and_then(|x| x.as_bool()).unwrap_or(false);
                match OutputLangPolicy::parse(spec, strict) {
                    Ok(pol) => {
                        let mut m = BTreeMap::new();
                        m.insert("output_lang".to_string(), json::Val::Str(pol.label().to_string()));
                        m.insert("strict".to_string(), json::Val::Bool(pol.strict));
                        m.insert("active".to_string(), json::Val::Bool(pol.is_active()));
                        *state.output_lang_policy.write().unwrap() = pol;
                        write_json_conn(&mut writer, 200, "OK", &json::Val::Obj(m), keep_alive);
                    }
                    Err(e) => {
                        let mut em = BTreeMap::new();
                        em.insert("message".to_string(), json::Val::Str(e));
                        let mut root = BTreeMap::new();
                        root.insert("error".to_string(), json::Val::Obj(em));
                        write_json_conn(&mut writer, 400, "Bad Request", &json::Val::Obj(root), keep_alive);
                    }
                }
            }
            ("POST", "/v1/completions") => {
                let streamed = handle_completion(&mut writer, &state, &body_str, false, keep_alive);
                if streamed {
                    close_after = true;
                }
            }
            ("POST", "/v1/chat/completions") => {
                let streamed = handle_completion(&mut writer, &state, &body_str, true, keep_alive);
                if streamed {
                    close_after = true;
                }
            }
            _ => {
                write_http_conn(&mut writer, 404, "Not Found", "application/json", br#"{"error":{"message":"not found"}}"#, keep_alive);
            }
        }
        if close_after {
            return Ok(());
        }
    }
}

fn parse_sampling(v: &json::Val, is_muse_glimmer: bool) -> SamplingParams {
    let mut sp = SamplingParams::default();
    if is_muse_glimmer {
        // Meta Muse Glimmer official calibrated defaults (`temp=1.0`, `top_p=0.95`, `top_k=64`).
        sp.temperature = 1.0;
        sp.top_k = 64;
        sp.top_p = 0.95;
    }
    if let Some(t) = v.get("temperature").and_then(|x| x.as_f64()) { sp.temperature = t as f32; }
    if let Some(k) = v.get("top_k").and_then(|x| x.as_usize()) { sp.top_k = k; }
    if let Some(p) = v.get("top_p").and_then(|x| x.as_f64()) { sp.top_p = p as f32; }
    if let Some(mp) = v.get("min_p").and_then(|x| x.as_f64()) { sp.min_p = mp as f32; }
    if let Some(rp) = v.get("repeat_penalty").and_then(|x| x.as_f64()) { sp.repeat_penalty = rp as f32; }
    if let Some(s) = v.get("seed").and_then(|x| x.as_i64()) { sp.seed = s as u64; }
    if let Some(mt) = v.get("max_tokens").or_else(|| v.get("max_completion_tokens")).or_else(|| v.get("n_predict")).and_then(|x| x.as_usize()) {
        sp.max_tokens = mt;
    }
    if let Some(rb) = v.get("reasoning_budget").and_then(|x| x.as_i64()) {
        sp.reasoning_budget = Some(rb);
    }
    if let Some(sn) = v.get("spec_n_max").and_then(|x| x.as_usize()) {
        sp.spec_n_max_override = Some(sn);
    }
    if let Some(sk) = v.get("spec_top_k").and_then(|x| x.as_usize()) {
        if sk >= 1 {
            sp.spec_top_k_override = Some(sk);
        }
    }
    if let Some(spm) = v.get("spec_p_min").and_then(|x| x.as_f64()) {
        if spm.is_finite() && spm >= 0.0 {
            sp.spec_p_min_override = Some(spm.min(1.0) as f32);
        }
    }
    if let Some(cp) = v.get("cache_prompt").and_then(|x| x.as_bool()) {
        sp.cache_prompt = cp;
    }
    if let Some(stops) = v.get("stop") {
        if let Some(s) = stops.as_str() {
            sp.stop.push(s.to_string());
        } else if let Some(arr) = stops.as_arr() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    sp.stop.push(s.to_string());
                }
            }
        }
    }
    sp
}

struct GenResult {
    text: String,
    prompt_n: usize,
    eval_n: usize,
    reuse_n: usize,
    prompt_ms: f64,
    eval_ms: f64,
    finish_reason: &'static str,
    draft_accepted: usize,
    draft_proposed: usize,
    decode_steps: usize,
    eff_spec_n_max: usize,
    eff_spec_p_min: f32,
    eff_spec_top_k: Option<usize>,
    spec_adapt_active: bool,
    use_gpu_stream: bool,
    slot_id: usize,
    slot_n_ctx: usize,
    n_past_end: usize,
    mtp_accept_ema: f32,
    checkpoint_positions: Vec<usize>,
    output_lang_label: Option<String>,
}

fn msg_visible_text(msg: &json::Val) -> String {
    match msg.get("content") {
        Some(json::Val::Str(s)) => s.clone(),
        Some(json::Val::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                    out.push('\n');
                } else if p.get("type").and_then(|x| x.as_str()) == Some("image_url") {
                    if let Some(u) = p
                        .get("image_url")
                        .and_then(|iu| iu.get("url").or(Some(iu)))
                        .and_then(|x| x.as_str())
                    {
                        if u.starts_with("data:image/") {
                            if let Ok(card) = crate::vision::analyze_data_uri(u, "attachment") {
                                out.push_str(&card);
                                out.push('\n');
                            }
                        }
                    }
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn expand_multimodal_messages(msgs: &[json::Val]) -> std::borrow::Cow<'_, [json::Val]> {
    let has_img = msgs.iter().any(|m| {
        m.get("content")
            .and_then(|c| c.as_arr())
            .map(|parts| parts.iter().any(|p| p.get("type").and_then(|t| t.as_str()) == Some("image_url")))
            .unwrap_or(false)
    });
    if !has_img {
        return std::borrow::Cow::Borrowed(msgs);
    }
    let out: Vec<json::Val> = msgs
        .iter()
        .map(|m| {
            let mut obj = match m.clone() {
                json::Val::Obj(map) => map,
                other => return other,
            };
            if let Some(json::Val::Arr(parts)) = obj.get("content").cloned() {
                let mut chunks = Vec::new();
                for p in parts {
                    if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                        chunks.push(t.to_string());
                    } else if p.get("type").and_then(|x| x.as_str()) == Some("image_url") {
                        if let Some(u) = p
                            .get("image_url")
                            .and_then(|iu| iu.get("url").or(Some(iu)))
                            .and_then(|x| x.as_str())
                        {
                            if u.starts_with("data:image/") {
                                match crate::vision::analyze_data_uri(u, "image") {
                                    Ok(card) => chunks.push(card),
                                    Err(e) => chunks.push(format!("[Visual Attachment ERROR: {}]", e)),
                                }
                            }
                        }
                    }
                }
                obj.insert("content".to_string(), json::Val::Str(chunks.join("\n\n")));
            }
            json::Val::Obj(obj)
        })
        .collect();
    std::borrow::Cow::Owned(out)
}

fn maybe_auto_rebalance_experts(state: &ServerState) {
    if std::env::var("FERRUM_EXPERT_AUTO_REBALANCE").ok().as_deref() == Some("0") {
        return;
    }
    let now = unix_now();
    let last = state.last_rebalance_unix.load(Ordering::Relaxed);
    if now.saturating_sub(last) < 60 {
        return;
    }
    let Some(er) = state.model.expert_residency_stats() else {
        return;
    };
    if er.drift_pct < 2.0 {
        return;
    }
    if let Ok(_guard) = state.kv_pool.try_lock() {
        if state.slot_live_snapshot().iter().any(|sl| sl.busy.load(Ordering::Relaxed)) {
            return;
        }
        state.last_rebalance_unix.store(now, Ordering::Relaxed);
        let _ = state.model.rebalance_expert_residency(24, 2.0);
    }
}

fn resolve_request_output_lang(
    state: &ServerState,
    v: &json::Val,
    is_chat: bool,
    fallback_prompt: &str,
) -> Option<ResolvedLangConstraint> {
    let req_spec = v
        .get("output_lang")
        .or_else(|| v.get("chat_template_kwargs").and_then(|k| k.get("output_lang")))
        .and_then(|x| x.as_str());
    let req_strict = v
        .get("output_lang_strict")
        .or_else(|| v.get("chat_template_kwargs").and_then(|k| k.get("output_lang_strict")))
        .and_then(|x| x.as_bool());
    let pol = if let Some(spec) = req_spec {
        let base_strict = req_strict.unwrap_or_else(|| state.output_lang_policy.read().unwrap().strict);
        OutputLangPolicy::parse(spec, base_strict).unwrap_or_default()
    } else {
        let mut p = state.output_lang_policy.read().unwrap().clone();
        if let Some(st) = req_strict {
            p.strict = st;
        }
        p
    };
    if !pol.is_active() {
        return None;
    }
    if is_chat {
        let msgs = v.get("messages").and_then(|x| x.as_arr()).unwrap_or(&[]);
        let mut user_text = String::new();
        let mut system_text = String::new();
        let mut visible_ctx = String::new();
        for m in msgs {
            let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("");
            let txt = msg_visible_text(m);
            if txt.is_empty() {
                continue;
            }
            if role == "system" {
                system_text.push_str(&txt);
                system_text.push('\n');
            } else if role == "user" {
                user_text = txt.clone();
            }
            visible_ctx.push_str(&txt);
            visible_ctx.push('\n');
        }
        pol.resolve_for_request(&user_text, &system_text, &visible_ctx)
    } else {
        pol.resolve_for_request(fallback_prompt, "", fallback_prompt)
    }
}

fn expert_residency_to_json(er: &crate::gpu_stream::ExpertResidencyStats) -> json::Val {
    let mut m = BTreeMap::new();
    m.insert("resident_slots".to_string(), json::Val::Num(er.resident_slots as f64));
    m.insert("total_slots".to_string(), json::Val::Num(er.total_slots as f64));
    m.insert("boot_covered_pct".to_string(), json::Val::Num((er.boot_covered_pct * 100.0).round() / 100.0));
    m.insert("live_covered_pct".to_string(), json::Val::Num((er.live_covered_pct * 100.0).round() / 100.0));
    m.insert("optimal_covered_pct".to_string(), json::Val::Num((er.optimal_covered_pct * 100.0).round() / 100.0));
    m.insert("drift_pct".to_string(), json::Val::Num((er.drift_pct * 100.0).round() / 100.0));
    m.insert("dump_count".to_string(), json::Val::Num(er.dump_count as f64));
    m.insert("rebalance_count".to_string(), json::Val::Num(er.rebalance_count as f64));
    m.insert("rebalance_swaps".to_string(), json::Val::Num(er.rebalance_swaps as f64));
    json::Val::Obj(m)
}

fn conv_prefix_hash_for_msgs(msgs: &[json::Val], fallback: &str) -> String {
    if msgs.len() >= 2 {
        let prefix = json::Val::Arr(msgs[..msgs.len() - 1].to_vec()).to_json();
        crate::flywheel::fnv1a_hex(&prefix)
    } else {
        crate::flywheel::fnv1a_hex(fallback)
    }
}

fn build_ferrum_telemetry_json(g: &GenResult) -> json::Val {
    let mut t = BTreeMap::new();
    t.insert("slot_id".to_string(), json::Val::Num(g.slot_id as f64));
    t.insert("slot_n_ctx".to_string(), json::Val::Num(g.slot_n_ctx as f64));
    t.insert("n_past".to_string(), json::Val::Num(g.n_past_end as f64));
    t.insert(
        "free_kv_tokens".to_string(),
        json::Val::Num(g.slot_n_ctx.saturating_sub(g.n_past_end) as f64),
    );
    t.insert("reuse_n".to_string(), json::Val::Num(g.reuse_n as f64));
    t.insert("decode_steps".to_string(), json::Val::Num(g.decode_steps as f64));
    t.insert("eff_spec_n_max".to_string(), json::Val::Num(g.eff_spec_n_max as f64));
    t.insert("eff_spec_p_min".to_string(), json::Val::Num(g.eff_spec_p_min as f64));
    if let Some(tk) = g.eff_spec_top_k {
        t.insert("eff_spec_top_k".to_string(), json::Val::Num(tk as f64));
    }
    t.insert("spec_adapt_active".to_string(), json::Val::Bool(g.spec_adapt_active));
    t.insert("mtp_accept_ema".to_string(), json::Val::Num(g.mtp_accept_ema as f64));
    t.insert(
        "checkpoint_positions".to_string(),
        json::Val::Arr(g.checkpoint_positions.iter().map(|&p| json::Val::Num(p as f64)).collect()),
    );
    if let Some(ref ol) = g.output_lang_label {
        t.insert("output_lang".to_string(), json::Val::Str(ol.clone()));
    }
    json::Val::Obj(t)
}

fn calc_pp_tps(prompt_n: usize, reuse_n: usize, prompt_ms: f64) -> f64 {
    let p_eval = prompt_n.saturating_sub(reuse_n);
    if p_eval > 0 && prompt_ms >= 0.05 {
        (p_eval as f64) / (prompt_ms / 1000.0)
    } else {
        0.0
    }
}

fn calc_ev_tps(eval_n: usize, eval_ms: f64, use_gpu_stream: bool) -> f64 {
    if use_gpu_stream {
        if eval_n >= 2 && eval_ms >= 0.5 {
            ((eval_n - 1) as f64) / (eval_ms / 1000.0)
        } else {
            0.0
        }
    } else if eval_n >= 1 {
        (eval_n as f64) / (eval_ms.max(0.05) / 1000.0)
    } else {
        0.0
    }
}

fn build_timings_json(g: &GenResult) -> json::Val {
    let mut timings = BTreeMap::new();
    timings.insert("cache_n".to_string(), json::Val::Num(g.reuse_n as f64));
    timings.insert("prompt_n".to_string(), json::Val::Num(g.prompt_n.saturating_sub(g.reuse_n) as f64));
    timings.insert("prompt_ms".to_string(), json::Val::Num(g.prompt_ms));
    timings.insert("prompt_per_second".to_string(), json::Val::Num(calc_pp_tps(g.prompt_n, g.reuse_n, g.prompt_ms)));
    timings.insert("predicted_n".to_string(), json::Val::Num(g.eval_n as f64));
    timings.insert("predicted_ms".to_string(), json::Val::Num(g.eval_ms));
    timings.insert("predicted_per_second".to_string(), json::Val::Num(calc_ev_tps(g.eval_n, g.eval_ms, g.use_gpu_stream)));
    timings.insert("draft_n".to_string(), json::Val::Num(g.draft_proposed as f64));
    timings.insert("draft_n_accepted".to_string(), json::Val::Num(g.draft_accepted as f64));
    let draft_acc_rate = if g.draft_proposed > 0 {
        (g.draft_accepted as f64) / (g.draft_proposed as f64)
    } else {
        0.0
    };
    let tok_per_step = if g.decode_steps > 0 && g.eval_n >= 2 {
        ((g.eval_n - 1) as f64) / (g.decode_steps as f64)
    } else if g.eval_n >= 1 {
        1.0
    } else {
        0.0
    };
    let draft_per_step = if g.decode_steps > 0 {
        (g.draft_proposed as f64) / (g.decode_steps as f64)
    } else {
        0.0
    };
    timings.insert("draft_accept_rate".to_string(), json::Val::Num(draft_acc_rate));
    timings.insert("decode_steps".to_string(), json::Val::Num(g.decode_steps as f64));
    timings.insert("tok_per_step".to_string(), json::Val::Num(tok_per_step));
    timings.insert("draft_per_step".to_string(), json::Val::Num(draft_per_step));
    timings.insert("spec_n_max".to_string(), json::Val::Num(g.eff_spec_n_max as f64));
    timings.insert("spec_p_min".to_string(), json::Val::Num(g.eff_spec_p_min as f64));
    if let Some(tk) = g.eff_spec_top_k {
        timings.insert("spec_top_k".to_string(), json::Val::Num(tk as f64));
    }
    json::Val::Obj(timings)
}

fn best_of_batch_enabled() -> bool {
    !matches!(
        std::env::var("FERRUM_BESTOF_BATCH").ok().as_deref().map(|s| s.trim()),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

fn should_consensus_early_stop(
    target_n: usize,
    prev: &[(Option<&str>, &str, f64)],
    cur_sig: Option<&str>,
    cur_fr: &str,
    cur_score: f64,
) -> bool {
    if target_n < 3 || prev.len() + 1 >= target_n || cur_fr == "length" || cur_score <= 0.0 {
        return false;
    }
    let Some(sig) = cur_sig else {
        return false;
    };
    prev.iter()
        .any(|&(psig, pfr, pscore)| pfr != "length" && pscore > 0.0 && psig == Some(sig))
}

#[allow(clippy::too_many_arguments)]
fn generate_best_of_n_batched(
    state: &ServerState,
    prompt: &str,
    started_in_think: bool,
    params_list: &[SamplingParams],
    slot_role: SlotRole,
    lang_constraint: Option<&ResolvedLangConstraint>,
) -> Result<Option<Vec<GenResult>>, String> {
    let req_k = params_list.len().min(4);
    if req_k < 2 || !state.model.has_gpu_stream() || !state.model.cfg.arch.is_qwen4() || !best_of_batch_enabled() {
        return Ok(None);
    }
    let prompt_ids = state.encode_prompt_cached(prompt);
    let prompt_n = prompt_ids.len().max(1);
    let prompt_ids = if prompt_ids.is_empty() { vec![0] } else { prompt_ids };

    let task_id0 = state.next_task_id.fetch_add(1, Ordering::Relaxed);
    {
        let busy_n = state.kv_pool.lock().unwrap().busy_slot_count();
        let _ = state.ensure_burst_slots_for_demand(busy_n + req_k);
    }
    let (slot_ids, reuse_n, fork0, mut slots_taken) = {
        let mut pool = state.kv_pool.lock().unwrap();
        state.model.sync_kv_pool_before_acquire(&mut pool);
        let free_n = pool.slots.iter().filter(|s| !s.busy && !s.draining).count();
        if free_n < 2 {
            return Ok(None);
        }
        let acq = match pool.acquire_slot_with_role(&prompt_ids, slot_role) {
            Some(a) => a,
            None => return Ok(None),
        };
        let fork0 = pool.take_last_fork();
        let s0 = acq.0;
        let mut reuse_n = acq.1;
        let ram_lcp = state.model.ram_peek_lcp(&prompt_ids);
        if ram_lcp > reuse_n {
            state.model.notify_slot_acquired(s0, 0);
            if let Some(lcp) = state.model.ram_try_restore(s0, &prompt_ids, reuse_n) {
                let sl = &mut pool.slots[s0];
                sl.tokens = prompt_ids[..lcp].to_vec();
                sl.ple_token_hist = prompt_ids[..lcp].to_vec();
                sl.n_past = lcp;
                sl.n_decoded = 0;
                sl.pending_mtp_refresh.clear();
                sl.checkpoints.retain(|c| c.pos <= lcp);
                state.model.notify_slot_acquired(s0, lcp);
                reuse_n = lcp;
            } else if let Some(f) = fork0 {
                let shared = state.model.notify_slot_forked(f);
                if shared < reuse_n {
                    reuse_n = if pool.slots[s0].has_recurrent { 0 } else { shared };
                    if reuse_n == 0 { state.model.notify_slot_acquired(s0, 0); }
                }
            } else {
                state.model.notify_slot_acquired(s0, reuse_n);
            }
        } else if let Some(f) = fork0 {
            let shared = state.model.notify_slot_forked(f);
            if shared < reuse_n {
                reuse_n = if pool.slots[s0].has_recurrent { 0 } else { shared };
                if reuse_n == 0 { state.model.notify_slot_acquired(s0, 0); }
            }
        } else {
            state.model.notify_slot_acquired(s0, acq.1);
        }

        let mut picked = vec![s0];
        for cand_id in 0..pool.slots.len() {
            if picked.len() >= req_k {
                break;
            }
            if cand_id != s0 && !pool.slots[cand_id].busy && !pool.slots[cand_id].draining {
                pool.clock = pool.clock.wrapping_add(1);
                pool.slots[cand_id].busy = true;
                pool.slots[cand_id].last_used_seq = pool.clock;
                picked.push(cand_id);
            }
        }
        if picked.len() < 2 {
            pool.clock = pool.clock.wrapping_add(1);
            pool.slots[s0].busy = false;
            pool.slots[s0].last_used_seq = pool.clock;
            state.model.notify_slot_released(s0);
            return Ok(None);
        }

        let mut taken = Vec::with_capacity(picked.len());
        for (idx, &sid) in picked.iter().enumerate() {
            let slot_n_ctx = pool.slots[sid].n_ctx;
            let mut placeholder = crate::kv_cache::Slot::new(
                sid, slot_n_ctx, 0, 1, state.model.opts.ctk, state.model.opts.ctv, 0, 0, 0, false,
            );
            placeholder.busy = true;
            placeholder.draining = pool.slots[sid].draining;
            placeholder.live = pool.slots[sid].live.clone();
            let tid = if idx == 0 { task_id0 } else { state.next_task_id.fetch_add(1, Ordering::Relaxed) };
            let mut t = std::mem::replace(&mut pool.slots[sid], placeholder);
            if idx == 0 && t.n_past > reuse_n {
                t.n_past = reuse_n;
                t.tokens.truncate(reuse_n);
                t.ple_token_hist.truncate(reuse_n);
                t.checkpoints.retain(|c| c.pos <= reuse_n);
                if reuse_n == 0 { t.reset(); }
            } else if idx > 0 {
                t.reset();
            }
            t.id_task = tid;
            t.n_prompt_tokens = prompt_n;
            t.n_prompt_tokens_cache = if idx == 0 { reuse_n } else { prompt_n };
            t.n_decoded = 0;
            pool.slots[sid].id_task = tid;
            pool.slots[sid].n_prompt_tokens = prompt_n;
            pool.slots[sid].n_prompt_tokens_cache = t.n_prompt_tokens_cache;
            let live = state.slot_live_at(sid);
            live.n_ctx.store(slot_n_ctx as u64, Ordering::Relaxed);
            live.id_task.store(tid, Ordering::Relaxed);
            live.n_prompt_tokens.store(prompt_n as u64, Ordering::Relaxed);
            live.n_prompt_tokens_cache.store(t.n_prompt_tokens_cache as u64, Ordering::Relaxed);
            live.n_prompt_tokens_processed.store(reuse_n as u64, Ordering::Relaxed);
            live.n_past.store(reuse_n as u64, Ordering::Relaxed);
            live.n_decoded.store(0, Ordering::Relaxed);
            live.n_remain.store(params_list[idx].max_tokens as u64, Ordering::Relaxed);
            live.draining.store(pool.slots[sid].draining, Ordering::Relaxed);
            live.busy.store(true, Ordering::Relaxed);
            taken.push(t);
        }
        (picked, reuse_n, fork0, taken)
    };
    state.total_requests.fetch_add(1, Ordering::Relaxed);
    let k_cnt = slot_ids.len();
    let lang_mask = lang_constraint.map(|c| state.model.vocab_lang.build_mask(c.allowed_scripts, &c.exempt_chars));
    let output_lang_label = lang_constraint.map(|c| c.label.clone());

    let res: Result<Vec<GenResult>, String> = (|| {
        let t_prompt0 = Instant::now();
        if let Some(f) = fork0.filter(|_| reuse_n > 0) {
            state.model.sync_gpu_slot_after_fork(&slots_taken[0], f, reuse_n);
        } else {
            state.model.sync_gpu_slot_after_acquire(&slots_taken[0], reuse_n);
        }
        if let Some(ref bm) = lang_mask {
            for &sid in &slot_ids {
                state.model.set_slot_vocab_mask(sid, Some(bm));
                state.model.set_slot_vocab_mask_active(sid, !started_in_think);
            }
        } else {
            for &sid in &slot_ids {
                state.model.set_slot_vocab_mask_active(sid, false);
            }
        }
        let max_req_topk = params_list[..k_cnt].iter().map(|p| p.top_k).max().unwrap_or(40).max(1);
        let all_topk_ok = params_list[..k_cnt].iter().all(|p| p.temperature <= 1e-5 || p.can_use_gpu_topk(crate::gpu_stream::MAX_GPU_TOPK));
        let mut p_prefill = params_list[0].clone();
        p_prefill.temperature = p_prefill.temperature.max(0.5);
        p_prefill.top_k = max_req_topk.min(crate::gpu_stream::MAX_GPU_TOPK);
        let want_full_prefill = !all_topk_ok;
        let eval_slice = &prompt_ids[reuse_n..];
        let (_fid, first_topk, first_logits) = state.model.eval_tokens_prefill_with_params(
            &mut slots_taken[0],
            eval_slice,
            Some(&p_prefill),
            true,
            false,
        );
        let exact_tokens = slots_taken[0].n_past;
        let s0_id = slot_ids[0];
        let s0_tokens = slots_taken[0].tokens.clone();
        let s0_ple = slots_taken[0].ple_token_hist.clone();
        for i in 1..k_cnt {
            if !state.model.fork_slot_exact_gpu(slot_ids[i], s0_id, exact_tokens) {
                return Err("fork_slot_exact_gpu failed".to_string());
            }
            let sl = &mut slots_taken[i];
            sl.tokens = s0_tokens.clone();
            sl.ple_token_hist = s0_ple.clone();
            sl.n_past = exact_tokens;
            sl.shared_prefix_tokens = (exact_tokens / crate::gpu_stream::KV_PAGE_SIZE) * crate::gpu_stream::KV_PAGE_SIZE;
            sl.pending_mtp_refresh.clear();
        }
        let prompt_ms = t_prompt0.elapsed().as_secs_f64() * 1000.0;
        let pp_tps_done = calc_pp_tps(prompt_n, reuse_n, prompt_ms);
        for &sid in &slot_ids {
            let live = state.slot_live_at(sid);
            live.n_prompt_tokens_processed.store(prompt_n as u64, Ordering::Relaxed);
            live.n_past.store(exact_tokens as u64, Ordering::Relaxed);
            SlotLive::set_f64(&live.prompt_ms_bits, prompt_ms);
            SlotLive::set_f64(&live.pp_tps_bits, pp_tps_done);
        }

        let is_muse = state.model.cfg.arch.is_muse_glimmer() || state.model.tok.eom_id.is_some();
        let is_gemma4 = state.model.cfg.arch.is_gemma4();
        let (think_end_tok, mut close_seq) = if is_muse {
            (state.model.tok.eom_id, state.model.tok.encode("<|eom|><|start|>assistant ", false))
        } else if is_gemma4 {
            (state.model.tok.token_to_id.get("<channel|>").copied().or(state.model.tok.think_end_id), state.model.tok.encode("\n<channel|>", false))
        } else {
            (state.model.tok.think_end_id, state.model.tok.encode("\n</think>\n", false))
        };
        if close_seq.is_empty() {
            if let Some(tid) = think_end_tok { close_seq.push(tid); }
        }

        struct CandState {
            sampler: Sampler,
            guard: ThinkingGuard,
            utf8_dec: crate::tokenizer::Utf8StreamDecoder,
            history: Vec<u32>,
            gen_ids: Vec<u32>,
            raw_text: String,
            cur_tok: u32,
            finish_reason: &'static str,
            eval_ms: f64,
            done: bool,
        }

        let t_eval0 = Instant::now();
        let mut cands: Vec<CandState> = Vec::with_capacity(k_cnt);
        let mut active: Vec<usize> = Vec::with_capacity(k_cnt);
        for i in 0..k_cnt {
            let p = &params_list[i];
            let mut sampler = Sampler::new(p.seed);
            let mut guard = ThinkingGuard::new(
                started_in_think, p.reasoning_budget, state.model.tok.think_start_id, think_end_tok, close_seq.clone(),
            );
            let cur_tok = if let Some(forced) = guard.next_forced() {
                forced
            } else if !first_topk.is_empty() && !want_full_prefill {
                if p.temperature <= 1e-5 {
                    first_topk[0].0
                } else {
                    sampler.sample_from_topk(&first_topk, p)
                }
            } else if !first_logits.is_empty() {
                let mut lg = first_logits.clone();
                if !guard.in_think {
                    if let Some(ref bm) = lang_mask {
                        VocabLangTable::apply_bitmask_to_logits(bm, &mut lg);
                    }
                }
                sampler.sample(&mut lg, &prompt_ids, p)
            } else {
                0
            };
            let mut utf8_dec = crate::tokenizer::Utf8StreamDecoder::default();
            let mut history = prompt_ids.clone();
            let mut gen_ids = Vec::with_capacity(p.max_tokens.min(1024));
            let mut raw_text = String::new();
            let mut finish_reason = "length";
            let mut done = p.max_tokens == 0;
            if !done {
                guard.observe(cur_tok);
                if state.model.tok.is_stop(cur_tok) {
                    finish_reason = "stop";
                    done = true;
                } else {
                    let piece = utf8_dec.push_token(&state.model.tok, cur_tok);
                    if is_muse && !piece.is_empty() { guard.observe_piece_muse(&piece); }
                    if lang_mask.is_some() {
                        state.model.set_slot_vocab_mask_active(slot_ids[i], !guard.in_think);
                    }
                    if !piece.is_empty() { raw_text.push_str(&piece); }
                    gen_ids.push(cur_tok);
                    history.push(cur_tok);
                    slots_taken[i].n_decoded += 1;
                    if p.stop.iter().any(|s| !s.is_empty() && raw_text.ends_with(s)) {
                        for s in &p.stop {
                            if !s.is_empty() && raw_text.ends_with(s) {
                                let nl = raw_text.len() - s.len();
                                raw_text.truncate(nl);
                                break;
                            }
                        }
                        finish_reason = "stop";
                        done = true;
                    } else if gen_ids.len() >= p.max_tokens {
                        done = true;
                    }
                }
            }
            if !done && slots_taken[i].n_past < slots_taken[i].n_ctx {
                active.push(i);
            }
            cands.push(CandState {
                sampler, guard, utf8_dec, history, gen_ids, raw_text, cur_tok, finish_reason, eval_ms: 0.0, done,
            });
        }

        while !active.is_empty() {
            let need_full = active.iter().any(|&i| {
                let p = &params_list[i];
                let mid_u8 = lang_constraint.is_some() && !cands[i].guard.in_think && cands[i].utf8_dec.has_pending();
                mid_u8 || (p.temperature > 1e-5 && !p.can_use_gpu_topk(crate::gpu_stream::MAX_GPU_TOPK))
            });
            let mut temporarily_unmasked = Vec::new();
            let lm = if need_full {
                for &i in &active {
                    if lang_mask.is_some() && !cands[i].guard.in_think && cands[i].utf8_dec.has_pending() {
                        state.model.set_slot_vocab_mask_active(slot_ids[i], false);
                        temporarily_unmasked.push(i);
                    }
                }
                crate::gpu_stream::LogitMode::Full
            } else if active.iter().all(|&i| params_list[i].temperature <= 1e-5) {
                crate::gpu_stream::LogitMode::Argmax
            } else {
                let mk = active.iter().map(|&i| params_list[i].top_k).max().unwrap_or(40).min(crate::gpu_stream::MAX_GPU_TOPK);
                crate::gpu_stream::LogitMode::TopK(mk.max(1))
            };
            let cur_toks: Vec<u32> = active.iter().map(|&i| cands[i].cur_tok).collect();
            // Gather `&mut Slot` slice for `active` indices safely via index sorting.
            let mut active_refs: Vec<(usize, &mut crate::kv_cache::Slot)> = Vec::with_capacity(active.len());
            for (j, sl) in slots_taken.iter_mut().enumerate() {
                if active.contains(&j) {
                    active_refs.push((j, sl));
                }
            }
            active_refs.sort_by_key(|(j, _)| active.iter().position(|&a| a == *j).unwrap_or(0));
            let mut slot_muts: Vec<&mut crate::kv_cache::Slot> = active_refs.into_iter().map(|(_, s)| s).collect();
            let step_out = state.model.forward_multi_slot_lockstep(&mut slot_muts, &cur_toks, lm)?;
            for i in temporarily_unmasked {
                state.model.set_slot_vocab_mask_active(slot_ids[i], !cands[i].guard.in_think);
            }
            let vocab = state.model.cfg.vocab_size;
            let mut next_active = Vec::with_capacity(active.len());
            for (ai, &i) in active.iter().enumerate() {
                let p = &params_list[i];
                let c = &mut cands[i];
                let next_tok = if let Some(forced) = c.guard.next_forced() {
                    forced
                } else if !step_out.argmax_ids.is_empty() {
                    step_out.argmax_ids[ai]
                } else if !step_out.topk.is_empty() {
                    if p.temperature <= 1e-5 {
                        step_out.topk[ai][0].0
                    } else {
                        c.sampler.sample_from_topk(&step_out.topk[ai], p)
                    }
                } else {
                    let mut lg = step_out.logits[ai * vocab..(ai + 1) * vocab].to_vec();
                    if let (Some(lc), false) = (lang_constraint, c.guard.in_think) {
                        if c.utf8_dec.has_pending() {
                            state.model.vocab_lang.apply_mid_utf8_cpu_mask(
                                &state.model.tok, c.utf8_dec.pending_bytes(), lc.allowed_scripts, &lc.exempt_chars, &mut lg,
                            );
                        }
                    }
                    c.sampler.sample(&mut lg, &c.history, p)
                };
                c.cur_tok = next_tok;
                c.guard.observe(next_tok);
                if state.model.tok.is_stop(next_tok) {
                    c.finish_reason = "stop";
                    c.done = true;
                    c.eval_ms = t_eval0.elapsed().as_secs_f64() * 1000.0;
                } else {
                    let piece = c.utf8_dec.push_token(&state.model.tok, next_tok);
                    if is_muse && !piece.is_empty() { c.guard.observe_piece_muse(&piece); }
                    if lang_mask.is_some() {
                        state.model.set_slot_vocab_mask_active(slot_ids[i], !c.guard.in_think);
                    }
                    if !piece.is_empty() { c.raw_text.push_str(&piece); }
                    c.gen_ids.push(next_tok);
                    c.history.push(next_tok);
                    slots_taken[i].n_decoded += 1;
                    if p.stop.iter().any(|s| !s.is_empty() && c.raw_text.ends_with(s)) {
                        for s in &p.stop {
                            if !s.is_empty() && c.raw_text.ends_with(s) {
                                let nl = c.raw_text.len() - s.len();
                                c.raw_text.truncate(nl);
                                break;
                            }
                        }
                        c.finish_reason = "stop";
                        c.done = true;
                        c.eval_ms = t_eval0.elapsed().as_secs_f64() * 1000.0;
                    } else if c.gen_ids.len() >= p.max_tokens || slots_taken[i].n_past >= slots_taken[i].n_ctx {
                        c.done = true;
                        c.eval_ms = t_eval0.elapsed().as_secs_f64() * 1000.0;
                    }
                }
                if !c.done {
                    next_active.push(i);
                }
                let live = state.slot_live_at(slot_ids[i]);
                live.n_decoded.store(slots_taken[i].n_decoded as u64, Ordering::Relaxed);
                live.n_past.store(slots_taken[i].n_past as u64, Ordering::Relaxed);
                live.n_remain.store(p.max_tokens.saturating_sub(c.gen_ids.len()) as u64, Ordering::Relaxed);
            }
            active = next_active;
        }
        let wall_eval_ms = t_eval0.elapsed().as_secs_f64() * 1000.0;
        let mut out = Vec::with_capacity(k_cnt);
        for (i, mut c) in cands.into_iter().enumerate() {
            if c.finish_reason == "length" {
                c.utf8_dec.drop_incomplete_trailing_prefix();
            }
            let rem = c.utf8_dec.flush();
            if !rem.is_empty() { c.raw_text.push_str(&rem); }
            let ev_ms = if c.eval_ms > 0.0 { c.eval_ms } else { wall_eval_ms };
            let b_steps = c.gen_ids.len().saturating_sub(1);
            out.push(GenResult {
                text: c.raw_text,
                prompt_n,
                eval_n: c.gen_ids.len(),
                reuse_n: if i == 0 { reuse_n } else { prompt_n },
                prompt_ms: if i == 0 { prompt_ms } else { 0.0 },
                eval_ms: ev_ms,
                finish_reason: c.finish_reason,
                draft_accepted: 0,
                draft_proposed: 0,
                decode_steps: b_steps,
                eff_spec_n_max: 0,
                eff_spec_p_min: state.model.opts.spec_draft_p_min,
                eff_spec_top_k: params_list
                    .get(i)
                    .and_then(|p| p.spec_top_k_override)
                    .or(state.model.opts.spec_draft_top_k),
                spec_adapt_active: false,
                use_gpu_stream: true,
                slot_id: slot_ids[i],
                slot_n_ctx: slots_taken[i].n_ctx,
                n_past_end: slots_taken[i].n_past,
                mtp_accept_ema: slots_taken[i].mtp_accept_ema,
                checkpoint_positions: slots_taken[i].checkpoint_positions(),
                output_lang_label: output_lang_label.clone(),
            });
        }
        state.model.save_prefill_checkpoint_from_mapped(&mut slots_taken[0]);
        state.model.save_slot_checkpoint_gpu(&mut slots_taken[0]);
        state.model.ram_snapshot_slot(&slots_taken[0]);
        Ok(out)
    })();

    let need_drain_finalize = {
        let mut pool = state.kv_pool.lock().unwrap();
        let lives = state.slot_live_snapshot();
        for (i, mut sl) in slots_taken.into_iter().enumerate() {
            let sid = slot_ids[i];
            pool.clock = pool.clock.wrapping_add(1);
            let was_draining = pool.slots.get(sid).map(|p| p.draining).unwrap_or(false) || sid >= pool.target_slots;
            sl.busy = false;
            sl.draining = was_draining;
            sl.last_used_seq = pool.clock;
            if sid < pool.slots.len() {
                pool.slots[sid] = sl;
            }
            state.model.set_slot_vocab_mask_active(sid, false);
            state.model.notify_slot_released(sid);
            if let Some(lv) = lives.get(sid) {
                lv.draining.store(was_draining, Ordering::Relaxed);
                lv.busy.store(false, Ordering::Relaxed);
            }
        }
        pool.slots.len() > pool.target_slots
    };
    state.slot_release_cv.notify_all();
    if need_drain_finalize {
        state.try_finalize_draining_slots();
    }
    res.map(Some)
}

fn generate_for_prompt(
    state: &ServerState,
    prompt: &str,
    started_in_think: bool,
    params: &SamplingParams,
    slot_role: SlotRole,
    lang_constraint: Option<&ResolvedLangConstraint>,
    mut on_delta: Option<&mut dyn FnMut(&str)>,
) -> Result<GenResult, String> {
    let task_id = state.next_task_id.fetch_add(1, Ordering::Relaxed);
    state.total_requests.fetch_add(1, Ordering::Relaxed);

    let prompt_ids = state.encode_prompt_cached(prompt);
    let prompt_n = prompt_ids.len().max(1);
    let prompt_ids = if prompt_ids.is_empty() { vec![0] } else { prompt_ids };

    let sticky_wait_start = Instant::now();
    let queue_wait_start = Instant::now();
    let mut aux_shield_tried = false;
    let mut _queue_guard: Option<QueueWaiterGuard<'_>> = None;
    let (slot_id, reuse_n, sim, fork) = loop {
        let mut pool = state.kv_pool.lock().unwrap();
        state.model.sync_kv_pool_before_acquire(&mut pool);
        // Track 1 (`v0.28.0`): protect idle `slot 0`'s hot prefix when an `Aux` request
        // arrives and no auxiliary slot (`id >= 1`) is free yet.
        if !aux_shield_tried && slot_role == SlotRole::Aux {
            let slot0_warm = pool.slots.first().map(|s| !s.busy && !s.tokens.is_empty()).unwrap_or(false);
            let has_idle_aux = pool.slots.iter().any(|s| s.id >= 1 && !s.busy && !s.draining);
            if slot0_warm && !has_idle_aux {
                aux_shield_tried = true;
                let cur_len = pool.slots.len();
                drop(pool);
                if let Ok(nl) = state.ensure_burst_slots_for_demand(cur_len + 1) {
                    if nl > cur_len {
                        state.total_demand_bursts.fetch_add(1, Ordering::Relaxed);
                    }
                }
                continue;
            }
        }
        // Prefix-hash sticky routing (Gemini v0.12 review): if a busy slot
        // holds a much longer shared prefix than any idle slot / RAM entry,
        // waiting for it can beat re-prefilling on a cold slot. Budget is
        // half the saved recompute time (see sticky_wait_budget_ms).
        if params.cache_prompt {
            let peek = pool.peek_reuse(&prompt_ids, slot_role);
            let idle_best = peek.idle_reuse.max(state.model.ram_peek_lcp(&prompt_ids));
            let tps = std::env::var("FERRUM_PREFILL_TPS_EST")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|&t| t > 0.0)
                .unwrap_or(207.0);
            let budget = crate::kv_cache::sticky_wait_budget_ms(peek.busy_lcp, idle_best, tps);
            if budget > 0 && sticky_wait_start.elapsed().as_millis() < budget as u128 {
                drop(pool);
                std::thread::sleep(std::time::Duration::from_millis(50));
                continue;
            }
        }
        let acq = match pool.acquire_slot_with_role(&prompt_ids, slot_role) {
            Some(a) => a,
            None => {
                // Track 1 (`v0.28.0`): try on-demand auto-burst first, then bounded condvar wait queue.
                let cur_len = pool.slots.len();
                drop(pool);
                if let Ok(nl) = state.ensure_burst_slots_for_demand(cur_len + 1) {
                    if nl > cur_len {
                        state.total_demand_bursts.fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                }
                let q_to = state.queue_timeout_ms.load(Ordering::Relaxed);
                if q_to == 0 {
                    return Err("all inference slots busy".to_string());
                }
                if _queue_guard.is_none() {
                    let max_w = state.max_queue_waiters.load(Ordering::Relaxed);
                    let mut cur_w = state.queued_waiters.load(Ordering::Relaxed);
                    loop {
                        if cur_w >= max_w {
                            return Err("all inference slots busy (queue full)".to_string());
                        }
                        match state.queued_waiters.compare_exchange_weak(
                            cur_w, cur_w + 1, Ordering::AcqRel, Ordering::Relaxed,
                        ) {
                            Ok(_) => {
                                state.total_queue_waits.fetch_add(1, Ordering::Relaxed);
                                _queue_guard = Some(QueueWaiterGuard(state));
                                break;
                            }
                            Err(actual) => cur_w = actual,
                        }
                    }
                }
                let elapsed = queue_wait_start.elapsed();
                let limit = std::time::Duration::from_millis(q_to);
                if elapsed >= limit {
                    state.total_queue_timeouts.fetch_add(1, Ordering::Relaxed);
                    return Err("all inference slots busy (queue timeout)".to_string());
                }
                let rem = limit.saturating_sub(elapsed).min(std::time::Duration::from_millis(50));
                let wg = state.slot_release_wait_mu.lock().unwrap();
                let _ = state.slot_release_cv.wait_timeout(wg, rem);
                continue;
            }
        };
        let mut fork = pool.take_last_fork();
        let mut reuse_n = acq.1;
        let mut sim = acq.2;
        if !params.cache_prompt {
            // Explicit clean-slot isolation (`cache_prompt: false`): discard any
            // slot LCP / cross-slot fork / RAM prefix so A/B sweep arms start from
            // `reuse_n == 0` with freshly reset target + draft/recurrent state.
            fork = None;
            reuse_n = 0;
            sim = 0.0;
            state.model.notify_slot_acquired(acq.0, 0);
        } else if fork.is_some() && state.model.has_gpu_dflash() {
            // Cross-slot fork copies target KV pages + SWA ring, not DFlash2's per-slot
            // 5-layer GPU encoder KV (`enc_k`/`enc_v`). Fall back to cold prefill so
            // DFlash2 encoder features stay exact for the full prompt.
            fork = None;
            reuse_n = 0;
            sim = 0.0;
            state.model.notify_slot_acquired(acq.0, 0);
        } else if state.model.has_gpu_dflash()
            && params.spec_n_max_override != Some(0)
            && pool.slots[acq.0]
                .dflash_kv_synced_pos
                .map_or(false, |sp| sp < reuse_n)
        {
            // A prior `spec_n_max: 0` request with `cache_prompt: true` advanced target KV
            // beyond DFlash2's 5-layer GPU ring KV (`dflash_kv_synced_pos`). Clamp `reuse_n`
            // (or reset to 0 if recurrent) so prefill re-injects exact DFlash2 features!
            let synced = pool.slots[acq.0].dflash_kv_synced_pos.unwrap_or(0);
            reuse_n = if pool.slots[acq.0].has_recurrent { 0 } else { synced };
            sim = reuse_n as f32 / prompt_ids.len().max(1) as f32;
            state.model.notify_slot_acquired(acq.0, reuse_n);
        } else {
            // Cross-slot fork and RAM restore both mutate the target slot's GPU
            // pages, and a RAM H2D into fork-shared pages would corrupt the
            // donor. Pick whichever prefix is longer, never apply both.
            let ram_lcp = state.model.ram_peek_lcp(&prompt_ids);
            if ram_lcp > reuse_n {
                // RAM wins: drop the slot's own pages before paging KV back in.
                state.model.notify_slot_acquired(acq.0, 0);
                if let Some(lcp) = state.model.ram_try_restore(acq.0, &prompt_ids, reuse_n) {
                    let slot = &mut pool.slots[acq.0];
                    slot.tokens = prompt_ids[..lcp].to_vec();
                    slot.ple_token_hist = prompt_ids[..lcp].to_vec();
                    slot.n_past = lcp;
                    slot.n_decoded = 0;
                    slot.pending_mtp_refresh.clear();
                    slot.checkpoints.retain(|c| c.pos <= lcp);
                    state.model.notify_slot_acquired(acq.0, lcp);
                    reuse_n = lcp;
                    sim = lcp as f32 / prompt_ids.len().max(1) as f32;
                } else if let Some(f) = fork {
                    // Restore failed after all: fall back to the fork share.
                    let shared = state.model.notify_slot_forked(f);
                    if shared < reuse_n {
                        reuse_n = if pool.slots[acq.0].has_recurrent { 0 } else { shared };
                        if reuse_n == 0 {
                            state.model.notify_slot_acquired(acq.0, 0);
                        }
                    }
                } else {
                    state.model.notify_slot_acquired(acq.0, reuse_n);
                }
            } else if let Some(f) = fork {
                // GPU mirror of the CPU fork: share donor pages + copy SWA ring.
                // If the donor held fewer GPU pages than claimed, shrink reuse to
                // what was actually shared (recurrent state is only valid at the
                // exact fork point, so a short share falls back to cold prefill).
                let shared = state.model.notify_slot_forked(f);
                if shared < reuse_n {
                    reuse_n = if pool.slots[acq.0].has_recurrent { 0 } else { shared };
                    if reuse_n == 0 {
                        state.model.notify_slot_acquired(acq.0, 0);
                    }
                }
            } else {
                state.model.notify_slot_acquired(acq.0, acq.1);
            }
        }
        break (acq.0, reuse_n, sim, fork);
    };
    let f_keep = (reuse_n as f64) / (prompt_n.max(1) as f64);
    eprintln!("selected slot by LCP similarity, f_sim_best = {:.3}, f_keep = {:.3}", sim, f_keep);
    eprintln!("slot launch_slot_with_task: id {} | task {} | processing task", slot_id, task_id);

    // Move slot ownership temporarily out of mutex via index swap while keeping `n_ctx` and
    // lock-free `SlotLive` accurate for concurrent `/slots` polls.
    let live = state.slot_live_at(slot_id);
    let t_prompt0 = Instant::now();
    let mut slot = {
        let mut pool = state.kv_pool.lock().unwrap();
        let slot_n_ctx = pool.slots[slot_id].n_ctx;
        let mut placeholder = crate::kv_cache::Slot::new(slot_id, slot_n_ctx, 0, 1, state.model.opts.ctk, state.model.opts.ctv, 0, 0, 0, false);
        placeholder.draining = pool.slots[slot_id].draining;
        placeholder.live = pool.slots[slot_id].live.clone();
        // Retain the busy slot's prefix (tokens + checkpoint positions only,
        // no recurrent payloads) so sticky routing can price waiting for it.
        placeholder.tokens = pool.slots[slot_id].tokens.clone();
        placeholder.n_past = pool.slots[slot_id].n_past;
        placeholder.has_recurrent = pool.slots[slot_id].has_recurrent;
        placeholder.checkpoints = pool.slots[slot_id]
            .checkpoints
            .iter()
            .map(|c| crate::kv_cache::SlotCheckpoint {
                pos: c.pos,
                tokens: Vec::new(),
                ple_token_hist: Vec::new(),
                last_h_nextn: Vec::new(),
                layers: Vec::new(),
            })
            .collect();
        let mut taken = std::mem::replace(&mut pool.slots[slot_id], placeholder);
        if taken.n_past > reuse_n {
            taken.n_past = reuse_n;
            taken.tokens.truncate(reuse_n);
            taken.ple_token_hist.truncate(reuse_n);
            taken.checkpoints.retain(|c| c.pos <= reuse_n);
            if reuse_n == 0 {
                taken.reset();
            }
        }
        taken.id_task = task_id;
        taken.n_prompt_tokens = prompt_n;
        taken.n_prompt_tokens_cache = reuse_n;
        taken.n_decoded = 0;
        pool.slots[slot_id].busy = true;
        pool.slots[slot_id].id_task = task_id;
        pool.slots[slot_id].n_prompt_tokens = prompt_n;
        pool.slots[slot_id].n_prompt_tokens_cache = reuse_n;
        live.n_ctx.store(slot_n_ctx as u64, Ordering::Relaxed);
        live.id_task.store(task_id, Ordering::Relaxed);
        live.n_prompt_tokens.store(prompt_n as u64, Ordering::Relaxed);
        live.n_prompt_tokens_cache.store(reuse_n as u64, Ordering::Relaxed);
        live.n_prompt_tokens_processed.store(reuse_n as u64, Ordering::Relaxed);
        live.n_past.store(reuse_n as u64, Ordering::Relaxed);
        live.n_decoded.store(0, Ordering::Relaxed);
        live.n_remain.store(params.max_tokens as u64, Ordering::Relaxed);
        SlotLive::set_f64(&live.pp_tps_bits, 0.0);
        SlotLive::set_f64(&live.tg_tps_bits, 0.0);
        SlotLive::set_f64(&live.prompt_ms_bits, 0.0);
        SlotLive::set_f64(&live.eval_ms_bits, 0.0);
        live.draft_accepted.store(0, Ordering::Relaxed);
        live.draft_proposed.store(0, Ordering::Relaxed);
        live.draining.store(pool.slots[slot_id].draining, Ordering::Relaxed);
        live.busy.store(true, Ordering::Relaxed);
        taken
    };
    let use_gpu_stream = state.model.has_gpu_stream();
    let lang_mask = lang_constraint.map(|c| state.model.vocab_lang.build_mask(c.allowed_scripts, &c.exempt_chars));
    let output_lang_label = lang_constraint.map(|c| c.label.clone());
    let mut res = (|| {
        if let Some(f) = fork.filter(|_| reuse_n > 0) {
            state.model.sync_gpu_slot_after_fork(&slot, f, reuse_n);
        } else {
            state.model.sync_gpu_slot_after_acquire(&slot, reuse_n);
        }
        if let Some(ref bm) = lang_mask {
            state.model.set_slot_vocab_mask(slot.id, Some(bm));
            state.model.set_slot_vocab_mask_active(slot.id, !started_in_think);
        } else {
            state.model.set_slot_vocab_mask_active(slot.id, false);
        }
        state.model.gpu_stream_reset_prof();
        let eval_slice = &prompt_ids[reuse_n..];
        let eff_req_n_max = params
            .spec_n_max_override
            .unwrap_or(state.model.opts.spec_draft_n_max);
        let force_dense_b1 = params.spec_n_max_override == Some(0);
        let want_dflash = !force_dense_b1
            && state.model.opts.spec_type == SpecType::DraftDFlash
            && state.model.has_gpu_dflash()
            && eff_req_n_max > 0;
        let want_mtp = !force_dense_b1
            && !want_dflash
            && state.model.opts.spec_type == SpecType::DraftMtp
            && state.model.cfg.n_nextn_layers > 0
            && eff_req_n_max > 0;
        let want_auto_mtp = !force_dense_b1
            && !want_dflash
            && !want_mtp
            && (state.model.has_dense_auto_mtp() || state.model.opts.auto_mtp)
            && state.model.cfg.n_experts == 0;
        let want_ngram = !force_dense_b1
            && !want_dflash
            && !want_mtp
            && !want_auto_mtp
            && eff_req_n_max > 0
            && matches!(state.model.opts.spec_type, SpecType::Ngram | SpecType::DraftMtp | SpecType::DraftDFlash);
        let is_greedy = params.temperature <= 1e-5;

        let _prefill_tap_suspend = if force_dense_b1 && state.model.has_gpu_dflash() && state.model.opts.n_slots <= 1 {
            state.model.suspend_dflash_taps_exclusive()
        } else {
            None
        };
        let (first_id_opt, first_topk, mut logits) = state.model.eval_tokens_prefill_with_params(
            &mut slot,
            eval_slice,
            Some(params),
            !is_greedy || !use_gpu_stream,
            use_gpu_stream && want_mtp,
        );
        drop(_prefill_tap_suspend);
        if state.model.has_gpu_dflash() {
            slot.dflash_kv_synced_pos = if force_dense_b1 {
                Some(reuse_n.min(slot.dflash_kv_synced_pos.unwrap_or(reuse_n)))
            } else {
                None
            };
        }
        let prompt_ms = t_prompt0.elapsed().as_secs_f64() * 1000.0;
        if use_gpu_stream {
            state.model.gpu_stream_print_prof(&format!("prefill task={} prompt={}", task_id, prompt_n));
        }
        let pp_tps_done = calc_pp_tps(prompt_n, reuse_n, prompt_ms);
        live.n_prompt_tokens_processed.store(prompt_n as u64, Ordering::Relaxed);
        live.n_past.store(slot.n_past as u64, Ordering::Relaxed);
        SlotLive::set_f64(&live.prompt_ms_bits, prompt_ms);
        SlotLive::set_f64(&live.pp_tps_bits, pp_tps_done);

        let t_eval0 = Instant::now();
        let mut last_tg_log = t_eval0;
        let mut smooth_live_tg = 0.0f64;
        let mut tg_win: VecDeque<(Instant, usize)> = VecDeque::with_capacity(64);
        tg_win.push_back((t_eval0, 0));
        let mut record_live_gen = |n_dec: usize, n_past: usize, dp: usize, da: usize, is_rocm: bool| {
            let now = Instant::now();
            let eval_s = now.duration_since(t_eval0).as_secs_f64();
            let eval_ms = eval_s * 1000.0;
            let dec_since = if is_rocm { n_dec.saturating_sub(1) } else { n_dec };
            tg_win.push_back((now, dec_since));
            while tg_win.len() > 2 && now.duration_since(tg_win[0].0).as_secs_f64() > 2.0 {
                tg_win.pop_front();
            }
            // Guard against 1-step post-prefill micro-window spikes (e.g. 3 MTP tokens in 14 ms = 214 t/s).
            let ready = eval_s >= 0.12 || dec_since >= 8;
            let tg_overall = if ready && eval_s >= 0.02 && dec_since > 0 { dec_since as f64 / eval_s } else { 0.0 };
            let (t0_w, c0_w) = tg_win[0];
            let dt_w = now.duration_since(t0_w).as_secs_f64();
            let tg_win_rate = if ready && dt_w >= 0.18 && dec_since > c0_w {
                (dec_since - c0_w) as f64 / dt_w
            } else {
                tg_overall
            };
            if tg_win_rate > 0.0 {
                smooth_live_tg = if smooth_live_tg <= 0.0 {
                    tg_win_rate
                } else {
                    0.65 * tg_win_rate + 0.35 * smooth_live_tg
                };
            }
            live.n_decoded.store(n_dec as u64, Ordering::Relaxed);
            live.n_past.store(n_past as u64, Ordering::Relaxed);
            live.n_remain.store(params.max_tokens.saturating_sub(n_dec) as u64, Ordering::Relaxed);
            live.draft_proposed.store(dp as u64, Ordering::Relaxed);
            live.draft_accepted.store(da as u64, Ordering::Relaxed);
            SlotLive::set_f64(&live.eval_ms_bits, eval_ms);
            SlotLive::set_f64(&live.tg_tps_bits, if smooth_live_tg > 0.0 { smooth_live_tg } else { tg_overall });
            if now.duration_since(last_tg_log).as_secs_f64() >= 1.0 && tg_overall > 0.0 {
                last_tg_log = now;
                eprintln!(
                    "slot update_slots: id {} | task {} | n_gen = {}, tg = {:.2} t/s, tg_3s = {:.2} t/s",
                    slot_id, task_id, n_dec, tg_overall, if smooth_live_tg > 0.0 { smooth_live_tg } else { tg_overall }
                );
            }
        };

        let mut sampler = Sampler::new(params.seed);
        let is_muse = state.model.cfg.arch.is_muse_glimmer() || state.model.tok.eom_id.is_some();
        let is_gemma4 = state.model.cfg.arch.is_gemma4();
        let (think_end_tok, mut close_seq) = if is_muse {
            (
                state.model.tok.eom_id,
                state.model.tok.encode("<|eom|><|start|>assistant ", false),
            )
        } else if is_gemma4 {
            (
                state.model.tok.token_to_id.get("<channel|>").copied().or(state.model.tok.think_end_id),
                state.model.tok.encode("\n<channel|>", false),
            )
        } else {
            (
                state.model.tok.think_end_id,
                state.model.tok.encode("\n</think>\n", false),
            )
        };
        if close_seq.is_empty() {
            if let Some(tid) = think_end_tok {
                close_seq.push(tid);
            }
        }
        let mut guard = ThinkingGuard::new(
            started_in_think,
            params.reasoning_budget,
            state.model.tok.think_start_id,
            think_end_tok,
            close_seq,
        );
        let mut history = prompt_ids.clone();
        let mut gen_ids = Vec::with_capacity(params.max_tokens.min(1024));
        let mut raw_text = String::new();
        let (eff_spec_n_max, eff_spec_p_min, eff_spec_top_k, spec_adapt_active) =
            state.model.effective_spec_telemetry(params);
        let mut finish_reason = "length";
        let mut draft_proposed = 0usize;
        let mut draft_accepted = 0usize;
        let mut decode_steps = 0usize;

        let max_gen = params.max_tokens;
        if use_gpu_stream {
            let mut cur_tok = if let Some(forced) = guard.next_forced() {
                forced
            } else if is_greedy {
                first_id_opt.unwrap_or(0)
            } else if !first_topk.is_empty() {
                sampler.sample_from_topk(&first_topk, params)
            } else {
                if !guard.in_think {
                    if let Some(ref bm) = lang_mask {
                        VocabLangTable::apply_bitmask_to_logits(bm, &mut logits);
                    }
                }
                sampler.sample(&mut logits, &history, params)
            };
            let mut utf8_dec = crate::tokenizer::Utf8StreamDecoder::default();
            let emit_tok = |tid: u32, utf8_dec: &mut crate::tokenizer::Utf8StreamDecoder, raw_text: &mut String, gen_ids: &mut Vec<u32>, history: &mut Vec<u32>, slot: &mut crate::kv_cache::Slot, guard: &mut ThinkingGuard, on_delta: &mut Option<&mut dyn FnMut(&str)>, finish_reason: &mut &str| -> bool {
                guard.observe(tid);
                if state.model.tok.is_stop(tid) {
                    *finish_reason = "stop";
                    return true;
                }
                let piece = utf8_dec.push_token(&state.model.tok, tid);
                if is_muse && !piece.is_empty() {
                    guard.observe_piece_muse(&piece);
                }
                if lang_mask.is_some() {
                    state.model.set_slot_vocab_mask_active(slot.id, !guard.in_think);
                }
                if !piece.is_empty() {
                    raw_text.push_str(&piece);
                    if let Some(cb) = on_delta.as_deref_mut() {
                        cb(&piece);
                    }
                }
                gen_ids.push(tid);
                history.push(tid);
                slot.n_decoded += 1;
                if params.stop.iter().any(|s| !s.is_empty() && raw_text.ends_with(s)) {
                    for s in &params.stop {
                        if !s.is_empty() && raw_text.ends_with(s) {
                            let new_len = raw_text.len() - s.len();
                            raw_text.truncate(new_len);
                            break;
                        }
                    }
                    *finish_reason = "stop";
                    return true;
                }
                gen_ids.len() >= max_gen
            };
            if max_gen > 0 {
                let _dec_guard = ActiveGpuDecoderGuard::new(state);
                let stop0 = emit_tok(cur_tok, &mut utf8_dec, &mut raw_text, &mut gen_ids, &mut history, &mut slot, &mut guard, &mut on_delta, &mut finish_reason);
                record_live_gen(slot.n_decoded, slot.n_past, draft_proposed, draft_accepted, true);
                if !stop0 {
                    let _tap_suspend = if force_dense_b1 && state.model.has_gpu_dflash() && state.model.opts.n_slots <= 1 {
                        state.model.suspend_dflash_taps_exclusive()
                    } else {
                        None
                    };
                    let mut step_params = params.clone();
                    while gen_ids.len() < max_gen && slot.n_past < slot.n_ctx {
                        step_params.stop_spec_after_tok = if lang_mask.is_some() {
                            if guard.in_think {
                                guard.think_end_id
                            } else {
                                guard.think_start_id
                            }
                        } else {
                            None
                        };
                        step_params.stop_spec_after_tok_alt = if lang_mask.is_some() && is_muse {
                            state.model.tok.token_to_id.get("<|message|>").copied()
                        } else {
                            None
                        };
                        step_params.stop_spec_on_partial_utf8 = lang_mask.is_some() && !guard.in_think;
                        if let Some(forced) = guard.next_forced() {
                            decode_steps += 1;
                            let _ = state.model.eval_single_sampled(&mut slot, cur_tok, &mut sampler, &history, &step_params);
                            cur_tok = forced;
                            let stp = emit_tok(cur_tok, &mut utf8_dec, &mut raw_text, &mut gen_ids, &mut history, &mut slot, &mut guard, &mut on_delta, &mut finish_reason);
                            record_live_gen(slot.n_decoded, slot.n_past, draft_proposed, draft_accepted, true);
                            if stp {
                                break;
                            }
                            continue;
                        }
                        let step = if let (Some(c), true) = (lang_constraint, !guard.in_think && utf8_dec.has_pending()) {
                            // Mid-character multi-byte UTF-8 continuation (e.g. split Hangul/Emoji):
                            // disable the clean-boundary GPU mask for this 1-token step while keeping
                            // MTP/DFlash KV contiguous, then mask continuation bytes accurately on CPU.
                            let mut lg = state.model.forward_single_unmasked_with_spec_refresh(
                                &mut slot,
                                cur_tok,
                                want_mtp,
                                want_dflash,
                                !guard.in_think,
                            );
                            state.model.vocab_lang.apply_mid_utf8_cpu_mask(
                                &state.model.tok,
                                utf8_dec.pending_bytes(),
                                c.allowed_scripts,
                                &c.exempt_chars,
                                &mut lg,
                            );
                            Ok((0, 0, vec![sampler.sample(&mut lg, &history, &step_params)]))
                        } else if state.should_use_dyn_batch(&slot, want_mtp, want_dflash) {
                            state.step_dynamic_batch(&mut slot, cur_tok, want_mtp, &mut sampler, &history, &step_params)
                        } else if want_dflash {
                            let req_n_max = step_params
                                .spec_n_max_override
                                .unwrap_or(state.model.opts.spec_draft_n_max);
                            state.model.gpu_dflash_step_with_sampler(
                                &mut slot,
                                cur_tok,
                                req_n_max,
                                &mut sampler,
                                &history,
                                &step_params,
                            )
                        } else if want_mtp {
                            let req_n_max = step_params
                                .spec_n_max_override
                                .unwrap_or(state.model.opts.spec_draft_n_max);
                            state.model.gpu_mtp_step_with_sampler(
                                &mut slot,
                                cur_tok,
                                req_n_max,
                                &mut sampler,
                                &history,
                                &step_params,
                            )
                        } else if want_auto_mtp {
                            let req_n_max = step_params
                                .spec_n_max_override
                                .unwrap_or(state.model.opts.spec_draft_n_max);
                            state.model.gpu_auto_mtp_step_with_sampler(
                                &mut slot,
                                cur_tok,
                                req_n_max,
                                &mut sampler,
                                &history,
                                &step_params,
                            )
                        } else if want_ngram {
                            let req_n_max = step_params
                                .spec_n_max_override
                                .unwrap_or(state.model.opts.spec_draft_n_max);
                            state.model.gpu_ngram_step_with_sampler(
                                &mut slot,
                                cur_tok,
                                req_n_max,
                                &mut sampler,
                                &history,
                                &step_params,
                            )
                        } else {
                            let no = state.model.eval_single_sampled(&mut slot, cur_tok, &mut sampler, &history, &step_params);
                            Ok((0, 0, no.into_iter().collect()))
                        };
                        match step {
                            Ok((dp, da, out_toks)) => {
                                decode_steps += 1;
                                draft_proposed += dp;
                                draft_accepted += da;
                                let mut stop = false;
                                for &tid in &out_toks {
                                    cur_tok = tid;
                                    if emit_tok(tid, &mut utf8_dec, &mut raw_text, &mut gen_ids, &mut history, &mut slot, &mut guard, &mut on_delta, &mut finish_reason) {
                                        stop = true;
                                        break;
                                    }
                                }
                                record_live_gen(slot.n_decoded, slot.n_past, draft_proposed, draft_accepted, true);
                                if stop || out_toks.is_empty() {
                                    break;
                                }
                            }
                            Err(e) => {
                                eprintln!("ferrum-gpu-stream step error: {}", e);
                                break;
                            }
                        }
                    }
                }
            }
            if finish_reason == "length" {
                utf8_dec.drop_incomplete_trailing_prefix();
            }
            let rem = utf8_dec.flush();
            if !rem.is_empty() {
                raw_text.push_str(&rem);
                if let Some(cb) = on_delta.as_deref_mut() {
                    cb(&rem);
                }
            }
            state.model.gpu_stream_print_prof(&format!("task={} gen={}", task_id, gen_ids.len()));
            let eval_ms = t_eval0.elapsed().as_secs_f64() * 1000.0;
            // Save both prompt-end (N-1) and post-gen recurrent checkpoints outside timing windows.
            state.model.save_prefill_checkpoint_from_mapped(&mut slot);
            if !(force_dense_b1 && state.model.has_gpu_dflash()) {
                state.model.save_slot_checkpoint_gpu(&mut slot);
            }
            return Ok(GenResult {
                text: raw_text,
                prompt_n,
                eval_n: gen_ids.len(),
                reuse_n,
                prompt_ms,
                eval_ms,
                finish_reason,
                draft_accepted,
                draft_proposed,
                decode_steps,
                eff_spec_n_max,
                eff_spec_p_min,
                eff_spec_top_k,
                spec_adapt_active,
                use_gpu_stream: true,
                slot_id,
                slot_n_ctx: slot.n_ctx,
                n_past_end: slot.n_past,
                mtp_accept_ema: slot.mtp_accept_ema,
                checkpoint_positions: slot.checkpoint_positions(),
                output_lang_label: output_lang_label.clone(),
            });
        }

        let mut utf8_dec_cpu = crate::tokenizer::Utf8StreamDecoder::default();
        while gen_ids.len() < max_gen && slot.n_past < slot.n_ctx {
            let next_id = if let Some(forced) = guard.next_forced() {
                forced
            } else {
                if !guard.in_think {
                    if let (Some(c), Some(ref bm)) = (lang_constraint, &lang_mask) {
                        if utf8_dec_cpu.has_pending() {
                            state.model.vocab_lang.apply_mid_utf8_cpu_mask(
                                &state.model.tok,
                                utf8_dec_cpu.pending_bytes(),
                                c.allowed_scripts,
                                &c.exempt_chars,
                                &mut logits,
                            );
                        } else {
                            VocabLangTable::apply_bitmask_to_logits(bm, &mut logits);
                        }
                    }
                }
                sampler.sample(&mut logits, &history, params)
            };
            guard.observe(next_id);

            if state.model.tok.is_stop(next_id) {
                finish_reason = "stop";
                break;
            }
            let piece = utf8_dec_cpu.push_token(&state.model.tok, next_id);
            if is_muse && !piece.is_empty() {
                guard.observe_piece_muse(&piece);
            }
            if !piece.is_empty() {
                raw_text.push_str(&piece);
                if let Some(cb) = on_delta.as_deref_mut() {
                    cb(&piece);
                }
            }
            gen_ids.push(next_id);
            history.push(next_id);
            slot.n_decoded += 1;
            record_live_gen(slot.n_decoded, slot.n_past, draft_proposed, draft_accepted, false);

            if params.stop.iter().any(|s| !s.is_empty() && raw_text.ends_with(s)) {
                for s in &params.stop {
                    if !s.is_empty() && raw_text.ends_with(s) {
                        let new_len = raw_text.len() - s.len();
                        raw_text.truncate(new_len);
                        break;
                    }
                }
                finish_reason = "stop";
                break;
            }
            if gen_ids.len() >= max_gen || slot.n_past >= slot.n_ctx {
                break;
            }

            // Optional lossless speculative lookahead verification (true MTP nextn draft when present, else N-gram)
            decode_steps += 1;
            logits = state.model.eval_tokens(&mut slot, &[next_id]);
            let use_ngram = state.model.opts.spec_type == SpecType::Ngram
                || (state.model.opts.spec_type == SpecType::DraftMtp && state.model.cfg.n_nextn_layers == 0);
            if (want_mtp || use_ngram) && state.model.opts.spec_draft_n_max > 0 {
                let drafts = if want_mtp {
                    let pos = slot.n_past.saturating_sub(1);
                    state
                        .model
                        .draft_mtp_token(&mut slot, next_id, pos)
                        .into_iter()
                        .collect::<Vec<_>>()
                } else {
                    state.model.propose_ngram_drafts(&history, state.model.opts.spec_draft_n_max)
                };
                for &d_tok in &drafts {
                    if gen_ids.len() >= max_gen || slot.n_past >= slot.n_ctx {
                        break;
                    }
                    draft_proposed += 1;
                    if !guard.in_think {
                        if let (Some(c), Some(ref bm)) = (lang_constraint, &lang_mask) {
                            if utf8_dec_cpu.has_pending() {
                                state.model.vocab_lang.apply_mid_utf8_cpu_mask(
                                    &state.model.tok,
                                    utf8_dec_cpu.pending_bytes(),
                                    c.allowed_scripts,
                                    &c.exempt_chars,
                                    &mut logits,
                                );
                            } else {
                                VocabLangTable::apply_bitmask_to_logits(bm, &mut logits);
                            }
                        }
                    }
                    let argmax = logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|(i, _)| i as u32)
                        .unwrap_or(0);
                    if argmax == d_tok && params.temperature <= 1e-5 {
                        draft_accepted += 1;
                        let was_in_think = guard.in_think;
                        guard.observe(d_tok);
                        if state.model.tok.is_stop(d_tok) {
                            finish_reason = "stop";
                            return Ok(GenResult {
                                text: raw_text,
                                prompt_n,
                                eval_n: gen_ids.len(),
                                reuse_n,
                                prompt_ms,
                                eval_ms: t_eval0.elapsed().as_secs_f64() * 1000.0,
                                finish_reason,
                                draft_accepted,
                                draft_proposed,
                                decode_steps,
                                eff_spec_n_max,
                                eff_spec_p_min,
                                eff_spec_top_k,
                                spec_adapt_active,
                                use_gpu_stream: false,
                                slot_id,
                                slot_n_ctx: slot.n_ctx,
                                n_past_end: slot.n_past,
                                mtp_accept_ema: slot.mtp_accept_ema,
                                checkpoint_positions: slot.checkpoint_positions(),
                                output_lang_label: output_lang_label.clone(),
                            });
                        }
                        let dp = utf8_dec_cpu.push_token(&state.model.tok, d_tok);
                        if is_muse && !dp.is_empty() {
                            guard.observe_piece_muse(&dp);
                        }
                        if !dp.is_empty() {
                            raw_text.push_str(&dp);
                            if let Some(cb) = on_delta.as_deref_mut() {
                                cb(&dp);
                            }
                        }
                        gen_ids.push(d_tok);
                        history.push(d_tok);
                        slot.n_decoded += 1;
                        record_live_gen(slot.n_decoded, slot.n_past, draft_proposed, draft_accepted, false);
                        logits = state.model.eval_tokens(&mut slot, &[d_tok]);
                        if was_in_think && !guard.in_think && lang_mask.is_some() {
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        if finish_reason == "length" {
            utf8_dec_cpu.drop_incomplete_trailing_prefix();
        }
        let rem_cpu = utf8_dec_cpu.flush();
        if !rem_cpu.is_empty() {
            raw_text.push_str(&rem_cpu);
            if let Some(cb) = on_delta.as_deref_mut() {
                cb(&rem_cpu);
            }
        }
        let eval_ms = t_eval0.elapsed().as_secs_f64() * 1000.0;
        state.model.save_prefill_checkpoint_from_mapped(&mut slot);
        state.model.save_slot_checkpoint_gpu(&mut slot);
        Ok(GenResult {
            text: raw_text,
            prompt_n,
            eval_n: gen_ids.len(),
            reuse_n,
            prompt_ms,
            eval_ms,
            finish_reason,
            draft_accepted,
            draft_proposed,
            decode_steps,
            eff_spec_n_max,
            eff_spec_p_min,
            eff_spec_top_k,
            spec_adapt_active,
            use_gpu_stream: false,
            slot_id,
            slot_n_ctx: slot.n_ctx,
            n_past_end: slot.n_past,
            mtp_accept_ema: slot.mtp_accept_ema,
            checkpoint_positions: slot.checkpoint_positions(),
            output_lang_label,
        })
    })();

    // Print timing lines BEFORE `slot release` so log tailers see final stats first, and finalize `SlotLive`.
    let n_past_final = slot.n_past;
    let ck_final = slot.checkpoint_positions();
    let n_ctx_final = slot.n_ctx;
    if let Ok(ref mut g) = res {
        g.n_past_end = n_past_final;
        g.slot_n_ctx = n_ctx_final;
        g.checkpoint_positions = ck_final;
        state.total_prompt_tokens.fetch_add(g.prompt_n.saturating_sub(g.reuse_n) as u64, Ordering::Relaxed);
        state.total_gen_tokens.fetch_add(g.eval_n as u64, Ordering::Relaxed);
        let p_eval = g.prompt_n.saturating_sub(g.reuse_n);
        let pps = calc_pp_tps(g.prompt_n, g.reuse_n, g.prompt_ms);
        let eps = calc_ev_tps(g.eval_n, g.eval_ms, g.use_gpu_stream);
        live.n_prompt_tokens_processed.store(g.prompt_n as u64, Ordering::Relaxed);
        live.n_past.store(n_past_final as u64, Ordering::Relaxed);
        live.n_decoded.store(g.eval_n as u64, Ordering::Relaxed);
        live.n_remain.store(0, Ordering::Relaxed);
        live.draft_proposed.store(g.draft_proposed as u64, Ordering::Relaxed);
        live.draft_accepted.store(g.draft_accepted as u64, Ordering::Relaxed);
        SlotLive::set_f64(&live.prompt_ms_bits, g.prompt_ms);
        SlotLive::set_f64(&live.pp_tps_bits, pps);
        SlotLive::set_f64(&live.eval_ms_bits, g.eval_ms);
        SlotLive::set_f64(&live.tg_tps_bits, eps);
        eprintln!(
            "slot print_timing: id {} | task {} | prompt eval time = {:.2} ms / {} tokens ({:.2} tokens per second)",
            slot_id, task_id, g.prompt_ms, p_eval, pps
        );
        eprintln!(
            "slot print_timing: id {} | task {} | eval time = {:.2} ms / {} tokens ({:.2} tokens per second)",
            slot_id, task_id, g.eval_ms, g.eval_n, eps
        );
        eprintln!(
            "slot print_timing: id {} | task {} | total time = {:.2} ms / {} tokens",
            slot_id, task_id, g.prompt_ms + g.eval_ms, p_eval + g.eval_n
        );
        if g.draft_proposed > 0 {
            let acc = g.draft_accepted as f64 / g.draft_proposed as f64;
            let steps = (g.eval_n.saturating_sub(g.draft_accepted)).max(1);
            let mean_len = 1.0 + (g.draft_accepted as f64 / steps as f64);
            eprintln!(
                "slot print_timing: id {} | task {} | draft acceptance = {:.3} ({:4} accepted / {:4} generated), mean len = {:.2}",
                slot_id, task_id, acc, g.draft_accepted, g.draft_proposed, mean_len
            );
        }
    }

    // Checkpoint the finished prefix to RAM before releasing the slot, so a
    // later eviction does not force a full re-prefill (no-op when disabled).
    if !params.cache_prompt {
        slot.reset();
        state.model.notify_slot_acquired(slot_id, 0);
    } else {
        if params.spec_n_max_override == Some(0) && state.model.has_gpu_dflash() {
            let keep_df = slot.dflash_kv_synced_pos.unwrap_or(0).min(prompt_n);
            if slot.n_past > prompt_n {
                slot.n_past = prompt_n;
                slot.tokens.truncate(prompt_n);
                slot.ple_token_hist.truncate(prompt_n);
                slot.checkpoints.retain(|c| c.pos <= prompt_n);
            }
            slot.dflash_kv_synced_pos = Some(keep_df);
        }
        state.model.ram_snapshot_slot(&slot);
    }

    // Restore slot, mark idle (preserving any concurrent shrink `draining` flag!), notify waiters, and reclaim tail draining slots.
    let need_drain_finalize = {
        let mut pool = state.kv_pool.lock().unwrap();
        pool.clock = pool.clock.wrapping_add(1);
        let was_draining = pool.slots.get(slot_id).map(|p| p.draining).unwrap_or(false) || slot_id >= pool.target_slots;
        slot.busy = false;
        slot.draining = was_draining;
        slot.last_used_seq = pool.clock;
        if slot_id < pool.slots.len() {
            pool.slots[slot_id] = slot;
        }
        state.model.set_slot_vocab_mask_active(slot_id, false);
        state.model.notify_slot_released(slot_id);
        live.draining.store(was_draining, Ordering::Relaxed);
        live.busy.store(false, Ordering::Relaxed);
        eprintln!("slot release: id {} | task {} | stop processing: n_tokens = {}, truncated = 0", slot_id, task_id, n_past_final);
        pool.slots.len() > pool.target_slots
    };
    state.slot_release_cv.notify_all();
    if need_drain_finalize {
        state.try_finalize_draining_slots();
    }
    res
}

fn partial_tag_suffix_len(s: &str, tag: &str) -> usize {
    let max_len = s.len().min(tag.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        let start = s.len() - len;
        if s.is_char_boundary(start) && tag.starts_with(&s[start..]) {
            return len;
        }
    }
    0
}

fn write_sse_delta(
    sock: &mut TcpStream,
    req_id: &str,
    model_name: &str,
    is_chat: bool,
    reasoning: Option<&str>,
    content: Option<&str>,
    tool_calls: Option<Vec<json::Val>>,
) {
    let mut choice = BTreeMap::new();
    choice.insert("index".to_string(), json::Val::Num(0.0));
    if is_chat {
        let mut delta = BTreeMap::new();
        if let Some(r) = reasoning {
            if !r.is_empty() {
                delta.insert("reasoning_content".to_string(), json::Val::Str(r.to_string()));
            }
        }
        if let Some(c) = content {
            if !c.is_empty() {
                delta.insert("content".to_string(), json::Val::Str(c.to_string()));
            }
        }
        if let Some(tcs) = tool_calls {
            delta.insert("tool_calls".to_string(), json::Val::Arr(tcs));
        }
        if delta.is_empty() {
            return;
        }
        choice.insert("delta".to_string(), json::Val::Obj(delta));
    } else {
        let txt = content.unwrap_or("");
        if txt.is_empty() {
            return;
        }
        choice.insert("text".to_string(), json::Val::Str(txt.to_string()));
    }
    choice.insert("finish_reason".to_string(), json::Val::Null);
    let mut chunk = BTreeMap::new();
    chunk.insert("id".to_string(), json::Val::Str(req_id.to_string()));
    chunk.insert("object".to_string(), json::Val::Str(if is_chat { "chat.completion.chunk" } else { "text_completion" }.to_string()));
    chunk.insert("created".to_string(), json::Val::Num(unix_now() as f64));
    chunk.insert("model".to_string(), json::Val::Str(model_name.to_string()));
    chunk.insert("choices".to_string(), json::Val::Arr(vec![json::Val::Obj(choice)]));
    let line = format!("data: {}\n\n", json::Val::Obj(chunk).to_json());
    let _ = sock.write_all(line.as_bytes());
    let _ = sock.flush();
}

struct ChatSseSplitter {
    in_think: bool,
    in_tool_call: bool,
    strip_post_think_nl: bool,
    buf: String,
    tool_raw: String,
}

impl ChatSseSplitter {
    fn new(started_in_think: bool) -> Self {
        Self {
            in_think: started_in_think,
            in_tool_call: false,
            strip_post_think_nl: false,
            buf: String::new(),
            tool_raw: String::new(),
        }
    }

    fn push(&mut self, piece: &str, mut emit: impl FnMut(Option<&str>, Option<&str>)) {
        if self.in_tool_call {
            self.tool_raw.push_str(piece);
            return;
        }
        self.buf.push_str(piece);
        loop {
            if self.in_think {
                let end_th = self.buf.find("</think>").map(|p| (p, "</think>".len()));
                let end_eom = self.buf.find("<|eom|>").map(|p| (p, "<|eom|>".len()));
                let chosen = match (end_th, end_eom) {
                    (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                if let Some((pos, tlen)) = chosen {
                    if pos > 0 {
                        emit(Some(&self.buf[..pos]), None);
                    }
                    let rem = self.buf[pos + tlen..].to_string();
                    self.buf = rem;
                    self.in_think = false;
                    self.strip_post_think_nl = true;
                    continue;
                }
                let keep = partial_tag_suffix_len(&self.buf, "</think>")
                    .max(partial_tag_suffix_len(&self.buf, "<|eom|>"));
                let emit_len = self.buf.len() - keep;
                if emit_len > 0 {
                    emit(Some(&self.buf[..emit_len]), None);
                    self.buf.drain(..emit_len);
                }
                break;
            }
            // Strip Muse Glimmer channel header `<|start|>assistant to=...<|message|>` between turns
            if let Some(st) = self.buf.find("<|start|>") {
                if st == 0 {
                    if let Some(mp) = self.buf.find("<|message|>") {
                        let hdr = self.buf[..mp].to_string();
                        self.buf.drain(..mp + "<|message|>".len());
                        if hdr.contains("to=self") {
                            self.in_think = true;
                        } else if !hdr.contains("to=user") && hdr.contains("to=") {
                            self.in_tool_call = true;
                            let rest = std::mem::take(&mut self.buf);
                            self.tool_raw.push_str(&rest);
                            break;
                        }
                        continue;
                    } else {
                        break; // wait for `<|message|>` to arrive
                    }
                }
            }
            if self.buf.starts_with("<|eom|>") {
                self.buf.drain(.."<|eom|>".len());
                continue;
            }
            if self.buf.starts_with("<|eot|>") {
                self.buf.drain(.."<|eot|>".len());
                continue;
            }
            if self.strip_post_think_nl {
                if self.buf.is_empty() {
                    break;
                }
                if self.buf.starts_with("\r\n") {
                    self.buf.drain(..2);
                    self.strip_post_think_nl = false;
                } else if self.buf.starts_with('\n') {
                    self.buf.drain(..1);
                    self.strip_post_think_nl = false;
                } else if self.buf == "\r" {
                    break;
                } else {
                    self.strip_post_think_nl = false;
                }
            }
            let th_pos = self.buf.find("<think>");
            let tc_pos = self
                .buf
                .find("<tool_call>")
                .into_iter()
                .chain(self.buf.find("<atem:function_calls>"))
                .chain(self.buf.find("<atem:invoke"))
                .min();
            match (th_pos, tc_pos) {
                (Some(tp), Some(cp)) if tp < cp => {
                    if tp > 0 {
                        emit(None, Some(&self.buf[..tp]));
                    }
                    self.buf.drain(..tp + "<think>".len());
                    self.in_think = true;
                    continue;
                }
                (Some(tp), None) => {
                    if tp > 0 {
                        emit(None, Some(&self.buf[..tp]));
                    }
                    self.buf.drain(..tp + "<think>".len());
                    self.in_think = true;
                    continue;
                }
                (_, Some(cp)) => {
                    if cp > 0 {
                        emit(None, Some(&self.buf[..cp]));
                    }
                    let rest = self.buf[cp..].to_string();
                    self.buf.clear();
                    self.tool_raw.push_str(&rest);
                    self.in_tool_call = true;
                    break;
                }
                (None, None) => {
                    let keep = partial_tag_suffix_len(&self.buf, "<think>")
                        .max(partial_tag_suffix_len(&self.buf, "<tool_call>"))
                        .max(partial_tag_suffix_len(&self.buf, "<atem:function_calls>"))
                        .max(partial_tag_suffix_len(&self.buf, "<atem:invoke"))
                        .max(partial_tag_suffix_len(&self.buf, "<|start|>"))
                        .max(partial_tag_suffix_len(&self.buf, "<|eom|>"))
                        .max(partial_tag_suffix_len(&self.buf, "<|eot|>"));
                    let emit_len = self.buf.len() - keep;
                    if emit_len > 0 {
                        emit(None, Some(&self.buf[..emit_len]));
                        self.buf.drain(..emit_len);
                    }
                    break;
                }
            }
        }
    }

    fn finish(&mut self, mut emit: impl FnMut(Option<&str>, Option<&str>)) -> Vec<crate::chat::ToolCall> {
        if !self.buf.is_empty() {
            if self.in_think {
                emit(Some(&self.buf), None);
            } else if self.in_tool_call {
                self.tool_raw.push_str(&self.buf);
            } else {
                emit(None, Some(&self.buf));
            }
            self.buf.clear();
        }
        if self.tool_raw.is_empty() {
            Vec::new()
        } else {
            let (_, _, tcs) = extract_reasoning_and_tools(&self.tool_raw, false);
            tcs
        }
    }
}

pub fn classify_prompt_complexity(msgs: &[json::Val], has_tools: bool) -> (usize, &'static str) {
    let mut text = String::new();
    for m in msgs.iter().rev().take(3) {
        let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("");
        if matches!(role, "user" | "tool") {
            let vis = msg_visible_text(m);
            if !vis.is_empty() {
                text.push_str(&vis);
                text.push('\n');
            }
        }
    }
    let low = text.to_ascii_lowercase();
    let hard_markers = [
        "[ans:", "prove", "step by step", "점화식", "경우의 수", "복잡도",
        "[auto-diagnostics]", "[quality gate]", "compile error", "panicked at",
        "borrow checker", "off-by-one", "deadlock", "fix this", "버그", "오류 수정",
        "implement", "알고리즘", "구현해", "underflow", "mod ", "cycle detection",
        "supersedes", "rollback",
        "```", "fn ", "def ", "binary search", "closure", "mutable default",
        "intervals", "utf-8", "utf8",
    ];
    let hit = hard_markers.iter().any(|k| low.contains(k));
    if hit {
        (3, "deliberate_hard")
    } else if has_tools && text.len() > 600 && (low.contains("error:") || low.contains("failed")) {
        (3, "deliberate_recovery")
    } else {
        (1, "fast_simple")
    }
}

fn canonical_answer_signature(content: &str, tool_calls: &[crate::chat::ToolCall], user_text: &str) -> Option<String> {
    if !tool_calls.is_empty() {
        let tc = &tool_calls[0];
        let primary = json::parse(&tc.arguments)
            .ok()
            .and_then(|v| {
                v.get("path")
                    .or_else(|| v.get("command"))
                    .or_else(|| v.get("cmd"))
                    .or_else(|| v.get("pattern"))
                    .or_else(|| v.get("text"))
                    .and_then(|x| x.as_str())
                    .map(|s| s.trim().to_ascii_lowercase())
            })
            .unwrap_or_default();
        return Some(format!("tool:{}:{}", tc.name, primary));
    }
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(pos) = trimmed.rfind("[ANS:") {
        let rest = &trimmed[pos + 5..];
        if let Some(end) = rest.find(']') {
            let inner = rest[..end].trim().to_ascii_lowercase();
            if !inner.is_empty() {
                return Some(format!("ans:{}", inner));
            }
        }
    }
    if let Some(a) = trimmed.find('{') {
        if let Some(b) = trimmed.rfind('}') {
            if b >= a {
                if let Ok(json::Val::Obj(map)) = json::parse(&trimmed[a..=b]) {
                    let mut parts = Vec::new();
                    for (k, v) in map {
                        parts.push(format!("{}={}", k, v.to_json()));
                    }
                    return Some(format!("json:{}", parts.join(",")));
                }
            }
        }
    }
    let ulow = user_text.to_ascii_lowercase();
    if ulow.contains("[ans:") || ulow.contains("how many") || ulow.contains("compute") || ulow.contains("smallest") {
        let mut last_num = None;
        let mut cur = String::new();
        for ch in trimmed.chars() {
            if ch.is_ascii_digit() || (ch == '-' && cur.is_empty()) {
                cur.push(ch);
            } else {
                if !cur.is_empty() && cur != "-" {
                    last_num = Some(std::mem::take(&mut cur));
                } else {
                    cur.clear();
                }
            }
        }
        if !cur.is_empty() && cur != "-" {
            last_num = Some(cur);
        }
        return last_num.map(|n| format!("num:{}", n));
    }
    None
}

fn check_fenced_blocks_syntax(content: &str) -> (bool, usize) {
    let mut defects = 0usize;
    let mut rest = content;
    while let Some(a) = rest.find("```") {
        let after = &rest[a + 3..];
        let nl = after.find('\n');
        let lang = nl.map(|p| after[..p].trim().to_ascii_lowercase()).unwrap_or_default();
        let body_start = nl.map(|p| p + 1).unwrap_or(0);
        let after_lang = &after[body_start..];
        let Some(b) = after_lang.find("```") else {
            defects += 1;
            break;
        };
        let block = after_lang[..b].trim();
        if lang == "json" {
            if json::parse(block).is_err() {
                defects += 1;
            }
        } else if matches!(lang.as_str(), "rust" | "rs" | "python" | "py" | "js" | "javascript" | "ts" | "typescript") {
            if !crate::bench_intel::has_balanced_delimiters(block) {
                defects += 1;
            }
        }
        rest = &after_lang[b + 3..];
    }
    (defects == 0, defects)
}

fn score_candidate(
    content: &str,
    tool_calls: &[crate::chat::ToolCall],
    finish_reason: &str,
    lang_c: Option<&ResolvedLangConstraint>,
    user_text: &str,
) -> f64 {
    let mut score = 0.0f64;
    let ufffd = content.chars().filter(|&c| c == '\u{FFFD}').count();
    score += if ufffd == 0 { 30.0 } else { -200.0 };
    if finish_reason != "length" && (!content.trim().is_empty() || !tool_calls.is_empty()) {
        score += 25.0;
    } else {
        score -= 60.0;
    }
    let mut lang_ok = true;
    if let Some(lc) = lang_c {
        for ch in content.chars() {
            let s = crate::lang_guard::char_script(ch);
            if s != crate::lang_guard::SCRIPT_COMMON && (s & lc.allowed_scripts) == 0 && !lc.exempt_chars.contains(&ch) {
                lang_ok = false;
                break;
            }
        }
    }
    score += if lang_ok { 15.0 } else { -80.0 };

    let mut syntax_defects = 0usize;
    let (_, code_def) = check_fenced_blocks_syntax(content);
    syntax_defects += code_def;
    for tc in tool_calls {
        if json::parse(&tc.arguments).is_err() {
            syntax_defects += 1;
        }
    }
    let ulow = user_text.to_ascii_lowercase();
    if tool_calls.is_empty() && ulow.contains("json") && ulow.contains("only") {
        let s = content.trim();
        let ok = json::parse(s).is_ok()
            || s.find('{')
                .and_then(|a| s.rfind('}').map(|b| b >= a && json::parse(&s[a..=b]).is_ok()))
                .unwrap_or(false);
        if !ok {
            syntax_defects += 1;
        }
    }
    if syntax_defects == 0 {
        score += 20.0;
    } else {
        score -= 45.0 * (syntax_defects as f64);
    }
    score
}

fn is_clean_readonly_tool_call(content: &str, tool_calls: &[crate::chat::ToolCall]) -> bool {
    if tool_calls.is_empty() || content.contains('\u{FFFD}') {
        return false;
    }
    tool_calls.iter().all(|tc| {
        matches!(tc.name.as_str(), "read_file" | "list_dir" | "grep" | "find_files")
            && json::parse(&tc.arguments).is_ok()
    })
}

fn parse_best_of_mode(v: &json::Val, msgs: &[json::Val], has_tools: bool) -> (usize, String, bool) {
    let raw = v.get("best_of");
    let adaptive_flag = v.get("adaptive_compute").and_then(|x| x.as_bool()).unwrap_or(false);
    match raw {
        Some(json::Val::Str(s)) if s.eq_ignore_ascii_case("auto") => {
            let (n, reason) = classify_prompt_complexity(msgs, has_tools);
            (n, format!("auto:{}", reason), true)
        }
        Some(json::Val::Num(n)) => {
            let k = (*n as isize).clamp(1, 4) as usize;
            (k, format!("fixed:{}", k), false)
        }
        _ if adaptive_flag => {
            let (n, reason) = classify_prompt_complexity(msgs, has_tools);
            (n, format!("auto:{}", reason), true)
        }
        _ => (1, "off".to_string(), false),
    }
}

/// Execute a non-streaming OpenAI chat/completion request directly in-process
/// with zero HTTP/TCP serialization overhead.
pub fn complete_chat_value(
    state: &ServerState,
    v: &json::Val,
    is_chat: bool,
) -> Result<json::Val, (u16, String)> {
    let params = parse_sampling(v, state.model.cfg.arch.is_muse_glimmer());
    let slot_role = SlotRole::parse(v.get("slot_role").and_then(|x| x.as_str()));

    let enable_thinking = v
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|x| x.as_bool());
    let effort = v
        .get("reasoning_effort")
        .or_else(|| v.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")))
        .and_then(|x| x.as_str());

    let tool_choice_none = v
        .get("tool_choice")
        .and_then(|x| x.as_str())
        .map(|s| s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);
    let raw_tools = if tool_choice_none {
        None
    } else {
        v.get("tools").and_then(|x| x.as_arr())
    };
    let known_tools = collect_tool_names(raw_tools);
    let msgs_slice = v.get("messages").and_then(|x| x.as_arr()).unwrap_or(&[]);
    let (target_n, mut best_of_mode, is_auto_mode) = if is_chat {
        parse_best_of_mode(v, msgs_slice, raw_tools.map(|t| !t.is_empty()).unwrap_or(false))
    } else {
        (1, "off".to_string(), false)
    };

    let (prompt, started_in_think) = if is_chat {
        let exp_msgs = expand_multimodal_messages(msgs_slice);
        let has_im = state.model.tok.token_to_id.contains_key("<|im_start|>");
        let has_l3 = state.model.tok.token_to_id.contains_key("<|start_header_id|>");
        format_chat_prompt(
            &state.model.cfg.arch_str,
            has_im,
            has_l3,
            &exp_msgs,
            raw_tools,
            enable_thinking,
            effort,
            state.model.opts.preserve_thinking,
        )
    } else {
        (v.get("prompt").and_then(|x| x.as_str()).unwrap_or("").to_string(), false)
    };

    let user_text = if is_chat {
        msgs_slice
            .iter()
            .rev()
            .find(|m| m.get("role").and_then(|x| x.as_str()) == Some("user"))
            .map(msg_visible_text)
            .unwrap_or_default()
    } else {
        prompt.clone()
    };

    let model_name = primary_alias(&state.model.model_alias);
    let req_id = format!("ferrum-{}", unix_now());
    let lang_c = resolve_request_output_lang(state, v, is_chat, &prompt);

    struct Cand {
        gen: GenResult,
        reasoning: String,
        content: String,
        tcs: Vec<crate::chat::ToolCall>,
        fr: &'static str,
        base_score: f64,
        sig: Option<String>,
    }

    let mut cands: Vec<Cand> = Vec::with_capacity(target_n);
    let mut total_search_tokens = 0usize;
    let has_tools_nonempty = raw_tools.map(|t| !t.is_empty()).unwrap_or(false);
    let mut params_all: Vec<SamplingParams> = Vec::with_capacity(target_n);
    for idx in 0..target_n {
        let mut p_i = params.clone();
        if idx > 0 {
            p_i.temperature = (params.temperature.max(0.35) + 0.12 * (idx - 1) as f32).min(1.0);
            p_i.top_k = params.top_k.max(20);
            p_i.top_p = 0.95;
            p_i.seed = params.seed.wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(idx as u64));
            if target_n > 1 && p_i.reasoning_budget.is_none() && started_in_think && p_i.max_tokens >= 256 {
                let pct = if idx == 1 { 58 } else { 45 };
                p_i.reasoning_budget = Some(((p_i.max_tokens * pct) / 100).max(96) as i64);
            }
        }
        params_all.push(p_i);
    }

    let mut batched_done = false;
    let mut stop_search = false;
    if target_n >= 2 && target_n <= 4 && (!is_auto_mode || !has_tools_nonempty) {
        if let Ok(Some(batch_gens)) = generate_best_of_n_batched(
            state, &prompt, started_in_think, &params_all, slot_role, lang_c.as_ref(),
        ) {
            batched_done = true;
            for gen in batch_gens {
                total_search_tokens += gen.eval_n;
                let (reasoning, content, tcs, fr) = if is_chat {
                    let (r, c, tc) = extract_reasoning_and_tools_with_known(&gen.text, started_in_think, &known_tools);
                    let fr_s = if !tc.is_empty() { "tool_calls" } else { gen.finish_reason };
                    (r, c, tc, fr_s)
                } else {
                    (String::new(), gen.text.clone(), Vec::new(), gen.finish_reason)
                };
                let base_score = score_candidate(&content, &tcs, fr, lang_c.as_ref(), &user_text);
                let sig = canonical_answer_signature(&content, &tcs, &user_text);
                cands.push(Cand { gen, reasoning, content, tcs, fr, base_score, sig });
            }
            if target_n >= 3 && cands.len() == 2 {
                let prev = [(cands[0].sig.as_deref(), cands[0].fr, cands[0].base_score)];
                if should_consensus_early_stop(target_n, &prev, cands[1].sig.as_deref(), cands[1].fr, cands[1].base_score) {
                    stop_search = true;
                }
            }
        }
    }

    let start_idx = if batched_done { cands.len() } else { 0 };
    if !stop_search {
        for idx in start_idx..target_n {
            let p_i = &params_all[idx];
            let gen = generate_for_prompt(state, &prompt, started_in_think, p_i, slot_role, lang_c.as_ref(), None)
                .map_err(|e| (503u16, e))?;
            total_search_tokens += gen.eval_n;
            let (reasoning, content, tcs, fr) = if is_chat {
                let (r, c, tc) = extract_reasoning_and_tools_with_known(&gen.text, started_in_think, &known_tools);
                let fr_s = if !tc.is_empty() { "tool_calls" } else { gen.finish_reason };
                (r, c, tc, fr_s)
            } else {
                (String::new(), gen.text.clone(), Vec::new(), gen.finish_reason)
            };
            let base_score = if target_n > 1 {
                score_candidate(&content, &tcs, fr, lang_c.as_ref(), &user_text)
            } else {
                0.0
            };
            let sig = if target_n > 1 {
                canonical_answer_signature(&content, &tcs, &user_text)
            } else {
                None
            };
            let prev_meta: Vec<(Option<&str>, &str, f64)> = cands
                .iter()
                .map(|c| (c.sig.as_deref(), c.fr, c.base_score))
                .collect();
            let consensus_exit = should_consensus_early_stop(target_n, &prev_meta, sig.as_deref(), fr, base_score);
            let early_exit = (is_auto_mode && idx == 0 && target_n > 1 && is_clean_readonly_tool_call(&content, &tcs))
                || consensus_exit;
            cands.push(Cand { gen, reasoning, content, tcs, fr, base_score, sig });
            if early_exit {
                break;
            }
        }
    }

    if is_auto_mode
        && target_n == 1
        && started_in_think
        && params.reasoning_budget.is_none()
        && params.max_tokens >= 192
        && cands.len() == 1
        && cands[0].fr == "length"
        && cands[0].content.trim().is_empty()
        && cands[0].tcs.is_empty()
    {
        let mut p_rescue = params.clone();
        p_rescue.reasoning_budget = Some((params.max_tokens / 2).max(64) as i64);
        p_rescue.temperature = params.temperature.max(0.2);
        p_rescue.top_k = params.top_k.max(20);
        p_rescue.top_p = 0.95;
        p_rescue.seed = params.seed.wrapping_add(0x9e37_79b9_7f4a_7c15u64);
        if let Ok(gen_r) = generate_for_prompt(state, &prompt, started_in_think, &p_rescue, slot_role, lang_c.as_ref(), None) {
            total_search_tokens += gen_r.eval_n;
            let (reasoning, content, tcs, fr) = if is_chat {
                let (r, c, tc) = extract_reasoning_and_tools_with_known(&gen_r.text, started_in_think, &known_tools);
                let fr_s = if !tc.is_empty() { "tool_calls" } else { gen_r.finish_reason };
                (r, c, tc, fr_s)
            } else {
                (String::new(), gen_r.text.clone(), Vec::new(), gen_r.finish_reason)
            };
            cands[0].base_score = score_candidate(&cands[0].content, &cands[0].tcs, cands[0].fr, lang_c.as_ref(), &user_text);
            let r_score = score_candidate(&content, &tcs, fr, lang_c.as_ref(), &user_text);
            let sig = canonical_answer_signature(&content, &tcs, &user_text);
            cands.push(Cand { gen: gen_r, reasoning, content, tcs, fr, base_score: r_score, sig });
            best_of_mode = "auto:trunc_rescue".to_string();
        }
    }

    let evaluated = cands.len();
    let mut sig_counts: BTreeMap<String, usize> = BTreeMap::new();
    for c in &cands {
        if let Some(ref s) = c.sig {
            *sig_counts.entry(s.clone()).or_insert(0) += 1;
        }
    }
    let mut winner_idx = 0usize;
    let mut winner_score = f64::NEG_INFINITY;
    let mut consensus_count = 1usize;
    for (idx, c) in cands.iter().enumerate() {
        let cluster = c.sig.as_ref().and_then(|s| sig_counts.get(s).copied()).unwrap_or(1);
        let total = c.base_score + 22.0 * (cluster.saturating_sub(1) as f64);
        if total > winner_score {
            winner_score = total;
            winner_idx = idx;
            consensus_count = cluster;
        }
    }
    let win = cands.swap_remove(winner_idx);
    let gen = win.gen;
    let reasoning_out = win.reasoning;
    let content_out = win.content;
    let tcs = win.tcs;
    let final_fr = win.fr;

    let mut usage = BTreeMap::new();
    usage.insert("prompt_tokens".to_string(), json::Val::Num(gen.prompt_n as f64));
    usage.insert("completion_tokens".to_string(), json::Val::Num(gen.eval_n as f64));
    usage.insert("total_tokens".to_string(), json::Val::Num((gen.prompt_n + gen.eval_n) as f64));
    if evaluated > 1 {
        usage.insert("total_completion_tokens_search".to_string(), json::Val::Num(total_search_tokens as f64));
    }

    let timings_val = build_timings_json(&gen);
    let mut telemetry_map = match build_ferrum_telemetry_json(&gen) {
        json::Val::Obj(m) => m,
        _ => BTreeMap::new(),
    };
    telemetry_map.insert("best_of_mode".to_string(), json::Val::Str(best_of_mode));
    telemetry_map.insert("candidates_evaluated".to_string(), json::Val::Num(evaluated as f64));
    telemetry_map.insert("winner_index".to_string(), json::Val::Num(winner_idx as f64));
    telemetry_map.insert("winner_score".to_string(), json::Val::Num(winner_score));
    telemetry_map.insert("consensus_count".to_string(), json::Val::Num(consensus_count as f64));
    let telemetry_val = json::Val::Obj(telemetry_map);

    let mut choice = BTreeMap::new();
    choice.insert("index".to_string(), json::Val::Num(0.0));
    let tool_calls_json_out = if is_chat {
        let mut msg = BTreeMap::new();
        msg.insert("role".to_string(), json::Val::Str("assistant".to_string()));
        msg.insert("content".to_string(), json::Val::Str(content_out.clone()));
        if !reasoning_out.is_empty() {
            msg.insert("reasoning_content".to_string(), json::Val::Str(reasoning_out.clone()));
        }
        let tc_vals: Vec<json::Val> = tcs.iter().map(|t| t.to_openai_json()).collect();
        let tc_json = if tc_vals.is_empty() {
            "[]".to_string()
        } else {
            json::Val::Arr(tc_vals.clone()).to_json()
        };
        if !tcs.is_empty() {
            msg.insert("tool_calls".to_string(), json::Val::Arr(tc_vals));
        }
        choice.insert("message".to_string(), json::Val::Obj(msg));
        choice.insert("finish_reason".to_string(), json::Val::Str(final_fr.to_string()));
        tc_json
    } else {
        choice.insert("text".to_string(), json::Val::Str(gen.text.clone()));
        choice.insert("finish_reason".to_string(), json::Val::Str(gen.finish_reason.to_string()));
        "[]".to_string()
    };
    if let Some(ref fw) = state.flywheel {
        let messages_json = if is_chat {
            json::Val::Arr(msgs_slice.to_vec()).to_json()
        } else {
            let mut um = BTreeMap::new();
            um.insert("role".to_string(), json::Val::Str("user".to_string()));
            um.insert("content".to_string(), json::Val::Str(prompt.clone()));
            json::Val::Arr(vec![json::Val::Obj(um)]).to_json()
        };
        fw.try_record_turn(crate::flywheel::FlywheelTurnRecord {
            req_id: req_id.clone(),
            model: model_name.clone(),
            arch: state.model.cfg.arch_str.clone(),
            multi_gpu: state.model.multi_gpu_mode_tag().to_string(),
            conv_prefix_hash: conv_prefix_hash_for_msgs(msgs_slice, &prompt),
            prompt_hash: crate::flywheel::fnv1a_hex(&prompt),
            messages_json,
            has_tools: raw_tools.map(|t| !t.is_empty()).unwrap_or(false),
            prompt_tokens: gen.prompt_n,
            completion_tokens: gen.eval_n,
            cache_tokens: gen.reuse_n,
            reasoning_content: reasoning_out,
            content: content_out,
            tool_calls_json: tool_calls_json_out,
            finish_reason: final_fr.to_string(),
            pp_tps: calc_pp_tps(gen.prompt_n, gen.reuse_n, gen.prompt_ms),
            tg_tps: calc_ev_tps(gen.eval_n, gen.eval_ms, gen.use_gpu_stream),
            draft_proposed: gen.draft_proposed,
            draft_accepted: gen.draft_accepted,
            started_in_think,
            rescued_tool_call: false,
        });
    }

    let mut root = BTreeMap::new();
    root.insert("id".to_string(), json::Val::Str(req_id));
    root.insert("object".to_string(), json::Val::Str(if is_chat { "chat.completion" } else { "text_completion" }.to_string()));
    root.insert("created".to_string(), json::Val::Num(unix_now() as f64));
    root.insert("model".to_string(), json::Val::Str(model_name));
    root.insert("choices".to_string(), json::Val::Arr(vec![json::Val::Obj(choice)]));
    root.insert("usage".to_string(), json::Val::Obj(usage));
    root.insert("timings".to_string(), timings_val);
    root.insert("ferrum_telemetry".to_string(), telemetry_val);
    maybe_auto_rebalance_experts(state);
    Ok(json::Val::Obj(root))
}

/// Returns `true` if an SSE stream was sent and the connection must close.
fn handle_completion(writer: &mut TcpStream, state: &ServerState, body: &str, is_chat: bool, keep_alive: bool) -> bool {
    let Ok(v) = json::parse(body) else {
        write_http_conn(writer, 400, "Bad Request", "application/json", br#"{"error":{"message":"invalid json"}}"#, keep_alive);
        return false;
    };
    let stream = v.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    if !stream {
        match complete_chat_value(state, &v, is_chat) {
            Ok(resp) => write_json_conn(writer, 200, "OK", &resp, keep_alive),
            Err((code, msg)) => {
                let mut em = BTreeMap::new();
                em.insert("message".to_string(), json::Val::Str(msg));
                let mut root = BTreeMap::new();
                root.insert("error".to_string(), json::Val::Obj(em));
                write_json_conn(writer, code, "Error", &json::Val::Obj(root), keep_alive);
            }
        }
        return false;
    }

    let include_usage = v
        .get("stream_options")
        .and_then(|s| s.get("include_usage"))
        .and_then(|x| x.as_bool())
        .unwrap_or(false);
    let params = parse_sampling(&v, state.model.cfg.arch.is_muse_glimmer());
    let slot_role = SlotRole::parse(v.get("slot_role").and_then(|x| x.as_str()));

    let enable_thinking = v
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(|x| x.as_bool());
    let effort = v
        .get("reasoning_effort")
        .or_else(|| v.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort")))
        .and_then(|x| x.as_str());

    let tool_choice_none = v
        .get("tool_choice")
        .and_then(|x| x.as_str())
        .map(|s| s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);
    let raw_tools = if tool_choice_none {
        None
    } else {
        v.get("tools").and_then(|x| x.as_arr())
    };
    let (prompt, started_in_think) = if is_chat {
        let raw_msgs = v.get("messages").and_then(|x| x.as_arr()).unwrap_or(&[]);
        let exp_msgs = expand_multimodal_messages(raw_msgs);
        let has_im = state.model.tok.token_to_id.contains_key("<|im_start|>");
        let has_l3 = state.model.tok.token_to_id.contains_key("<|start_header_id|>");
        format_chat_prompt(
            &state.model.cfg.arch_str,
            has_im,
            has_l3,
            &exp_msgs,
            raw_tools,
            enable_thinking,
            effort,
            state.model.opts.preserve_thinking,
        )
    } else {
        (v.get("prompt").and_then(|x| x.as_str()).unwrap_or("").to_string(), false)
    };

    let model_name = primary_alias(&state.model.model_alias);
    let req_id = format!("ferrum-{}", unix_now());
    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
    let _ = writer.write_all(hdr.as_bytes());
    let _ = writer.flush();
    let mut sock_clone = writer.try_clone().ok();
    let mut splitter = ChatSseSplitter::new(started_in_think);
    let mut cb = |piece: &str| {
        if let Some(ref mut s) = sock_clone {
            if is_chat {
                splitter.push(piece, |r, c| {
                    write_sse_delta(s, &req_id, &model_name, true, r, c, None);
                });
            } else {
                write_sse_delta(s, &req_id, &model_name, false, None, Some(piece), None);
            }
        }
    };
    let lang_c = resolve_request_output_lang(state, &v, is_chat, &prompt);
    let gen = generate_for_prompt(state, &prompt, started_in_think, &params, slot_role, lang_c.as_ref(), Some(&mut cb));
    let mut fr = gen.as_ref().map(|g| g.finish_reason).unwrap_or("stop");
    let mut sse_tc_json = "[]".to_string();
    if is_chat {
        if let Some(ref mut s) = sock_clone {
            let tcs = splitter.finish(|r, c| {
                write_sse_delta(s, &req_id, &model_name, true, r, c, None);
            });
            if !tcs.is_empty() {
                let tc_vals: Vec<json::Val> = tcs
                    .iter()
                    .enumerate()
                    .map(|(idx, tc)| {
                        let mut fn_map = BTreeMap::new();
                        fn_map.insert("name".to_string(), json::Val::Str(tc.name.clone()));
                        fn_map.insert("arguments".to_string(), json::Val::Str(tc.arguments.clone()));
                        let mut obj = BTreeMap::new();
                        obj.insert("index".to_string(), json::Val::Num(idx as f64));
                        obj.insert("id".to_string(), json::Val::Str(tc.id.clone()));
                        obj.insert("type".to_string(), json::Val::Str("function".to_string()));
                        obj.insert("function".to_string(), json::Val::Obj(fn_map));
                        json::Val::Obj(obj)
                    })
                    .collect();
                sse_tc_json = json::Val::Arr(tc_vals.clone()).to_json();
                write_sse_delta(s, &req_id, &model_name, true, None, None, Some(tc_vals));
                fr = "tool_calls";
            }
        }
    }
    if let (Some(ref fw), Ok(ref g)) = (&state.flywheel, &gen) {
        let msgs_slice = v.get("messages").and_then(|x| x.as_arr()).unwrap_or(&[]);
        let (reasoning_s, content_s, _) = if is_chat {
            extract_reasoning_and_tools_with_known(&g.text, started_in_think, &collect_tool_names(raw_tools))
        } else {
            (String::new(), g.text.clone(), Vec::new())
        };
        let messages_json = if is_chat {
            json::Val::Arr(msgs_slice.to_vec()).to_json()
        } else {
            let mut um = BTreeMap::new();
            um.insert("role".to_string(), json::Val::Str("user".to_string()));
            um.insert("content".to_string(), json::Val::Str(prompt.clone()));
            json::Val::Arr(vec![json::Val::Obj(um)]).to_json()
        };
        fw.try_record_turn(crate::flywheel::FlywheelTurnRecord {
            req_id: req_id.clone(),
            model: model_name.clone(),
            arch: state.model.cfg.arch_str.clone(),
            multi_gpu: state.model.multi_gpu_mode_tag().to_string(),
            conv_prefix_hash: conv_prefix_hash_for_msgs(msgs_slice, &prompt),
            prompt_hash: crate::flywheel::fnv1a_hex(&prompt),
            messages_json,
            has_tools: raw_tools.map(|t| !t.is_empty()).unwrap_or(false),
            prompt_tokens: g.prompt_n,
            completion_tokens: g.eval_n,
            cache_tokens: g.reuse_n,
            reasoning_content: reasoning_s,
            content: content_s,
            tool_calls_json: sse_tc_json,
            finish_reason: fr.to_string(),
            pp_tps: calc_pp_tps(g.prompt_n, g.reuse_n, g.prompt_ms),
            tg_tps: calc_ev_tps(g.eval_n, g.eval_ms, g.use_gpu_stream),
            draft_proposed: g.draft_proposed,
            draft_accepted: g.draft_accepted,
            started_in_think,
            rescued_tool_call: false,
        });
    }
    let mut choice = BTreeMap::new();
    choice.insert("index".to_string(), json::Val::Num(0.0));
    if is_chat {
        choice.insert("delta".to_string(), json::Val::Obj(BTreeMap::new()));
    } else {
        choice.insert("text".to_string(), json::Val::Str(String::new()));
    }
    choice.insert("finish_reason".to_string(), json::Val::Str(fr.to_string()));
    let mut done = BTreeMap::new();
    done.insert("id".to_string(), json::Val::Str(req_id));
    done.insert("object".to_string(), json::Val::Str(if is_chat { "chat.completion.chunk" } else { "text_completion" }.to_string()));
    done.insert("created".to_string(), json::Val::Num(unix_now() as f64));
    done.insert("model".to_string(), json::Val::Str(model_name));
    done.insert("choices".to_string(), json::Val::Arr(vec![json::Val::Obj(choice)]));
    if include_usage {
        if let Ok(ref g) = gen {
            let mut usage = BTreeMap::new();
            usage.insert("prompt_tokens".to_string(), json::Val::Num(g.prompt_n as f64));
            usage.insert("completion_tokens".to_string(), json::Val::Num(g.eval_n as f64));
            usage.insert("total_tokens".to_string(), json::Val::Num((g.prompt_n + g.eval_n) as f64));
            done.insert("usage".to_string(), json::Val::Obj(usage));
            done.insert("timings".to_string(), build_timings_json(g));
            done.insert("ferrum_telemetry".to_string(), build_ferrum_telemetry_json(g));
        }
    }
    let _ = writer.write_all(format!("data: {}\n\ndata: [DONE]\n\n", json::Val::Obj(done).to_json()).as_bytes());
    let _ = writer.flush();
    maybe_auto_rebalance_experts(state);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid::{BackendChoice, HybridEngine};
    use crate::model::{tests::build_mini_llama_gguf, LoadOptions};

    #[test]
    fn http_props_slots_and_chat_completions_json_and_sse() {
        let p = std::env::temp_dir().join("ferrum_srv_test.gguf");
        std::fs::write(&p, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let eng = HybridEngine::init(BackendChoice::Cpu, None, 2, None);
        let mut opts = LoadOptions::default();
        opts.n_slots = 2;
        opts.n_ctx = 128;
        let model = Arc::new(Model::load(&p, eng, opts, Some("ferrum-mini,ferrum-alias".to_string())).unwrap());
        let srv = spawn_ephemeral_server(Arc::new(ServerState::new(model, None))).unwrap();

        let http_req = |raw: &str| -> String {
            let mut s = TcpStream::connect(format!("127.0.0.1:{}", srv.port)).unwrap();
            s.write_all(raw.as_bytes()).unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        };

        let models = http_req("GET /v1/models HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(models.contains("\"id\":\"ferrum-mini\"") && models.contains("\"id\":\"ferrum-alias\""));

        let props = http_req("GET /props HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(props.contains("200 OK"));
        assert!(props.contains("\"model_alias\":\"ferrum-mini\""));
        assert!(props.contains("\"supports_per_request_thinking_budget\":true"));
        assert!(props.contains("\"kv_prefix_mutates_on_effort_change\":false"));

        let slots = http_req("GET /slots HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(slots.contains("\"id\":0") && slots.contains("\"id\":1") && slots.contains("\"n_prompt_tokens_processed\""));

        let body = r#"{"messages":[{"role":"user","content":"ab"}],"max_tokens":4,"temperature":0,"reasoning_budget":2}"#;
        let resp = http_req(&format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(), body
        ));
        assert!(resp.contains("200 OK") && resp.contains("chat.completion") && resp.contains("\"timings\":"));
        assert!(resp.contains("\"prompt_per_second\":") && resp.contains("\"predicted_per_second\":"));

        let slots_after = http_req("GET /slots HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(slots_after.contains("\"n_ctx\":128") && slots_after.contains("\"n_decoded\":4"));
        assert!(slots_after.contains("\"timings\":") && slots_after.contains("\"prompt_per_second\":") && slots_after.contains("\"predicted_per_second\":"));

        let sbody = r#"{"messages":[{"role":"user","content":"ab"}],"max_tokens":3,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}"#;
        let sresp = http_req(&format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            sbody.len(), sbody
        ));
        assert!(sresp.contains("text/event-stream") && sresp.contains("\"usage\":") && sresp.contains("data: [DONE]"));

        // Verify incremental SSE splitting of reasoning_content vs content vs tool_calls across chunk boundaries
        let mut sp = ChatSseSplitter::new(true);
        let mut got_r = String::new();
        let mut got_c = String::new();
        for tok in ["plan", "ning</th", "ink>\n", "Hello", " <tool_", "call><function=ls></function></tool_call>"] {
            sp.push(tok, |r, c| {
                if let Some(rs) = r { got_r.push_str(rs); }
                if let Some(cs) = c { got_c.push_str(cs); }
            });
        }
        let tcs = sp.finish(|r, c| {
            if let Some(rs) = r { got_r.push_str(rs); }
            if let Some(cs) = c { got_c.push_str(cs); }
        });
        assert_eq!(got_r, "planning");
        assert_eq!(got_c, "Hello ");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].name, "ls");
        assert!(resp.contains("\"ferrum_telemetry\":") && resp.contains("\"slot_id\":"));

        // Verify Keep-Alive reuses a single TCP connection across 3 consecutive requests!
        {
            let mut ka = TcpStream::connect(format!("127.0.0.1:{}", srv.port)).unwrap();
            ka.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
            for i in 0..3 {
                let conn_hdr = if i == 2 { "close" } else { "keep-alive" };
                let req = format!("GET /health HTTP/1.1\r\nHost: x\r\nConnection: {}\r\n\r\n", conn_hdr);
                ka.write_all(req.as_bytes()).unwrap();
                let mut acc = Vec::new();
                let mut buf = [0u8; 512];
                loop {
                    let n = ka.read(&mut buf).unwrap();
                    if n == 0 { break; }
                    acc.extend_from_slice(&buf[..n]);
                    if let Some(he) = acc.windows(4).position(|w| w == b"\r\n\r\n") {
                        if acc.len() >= he + 4 + 15 {
                            break;
                        }
                    }
                }
                let txt = String::from_utf8_lossy(&acc);
                assert!(txt.contains("200 OK") && txt.contains("{\"status\":\"ok\"}"), "ka req {}: {}", i, txt);
            }
        }

        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn prefix_token_cache_exact_match_and_no_agent_auth() {
        let p = std::env::temp_dir().join("ferrum_srv_cache_test.gguf");
        std::fs::write(&p, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let eng = HybridEngine::init(BackendChoice::Cpu, None, 2, None);
        let mut opts = LoadOptions::default();
        opts.n_slots = 2;
        opts.n_ctx = 128;
        let model = Arc::new(Model::load(&p, eng, opts, Some("ferrum-sec".to_string())).unwrap());
        let st = Arc::new(ServerState::new_with_options(
            model,
            Some("fk-0123456789abcdef0123456789abcdef01234567".to_string()),
            true,
            None,
        ));

        let sys_pad = "tool_schema_padding ".repeat(20);
        let p1 = format!("<|im_start|>system\n{}\n<|im_end|>\n<|im_start|>user\nhello\n<|im_end|>\n", sys_pad);
        let p2 = format!("<|im_start|>system\n{}\n<|im_end|>\n<|im_start|>user\nworld!\n<|im_end|>\n", sys_pad);
        let e1 = st.encode_prompt_cached(&p1);
        let r1 = st.model.tok.encode(&p1, st.model.tok.add_bos);
        assert_eq!(e1, r1);
        assert_eq!(st.prefix_cache_hits.load(Ordering::Relaxed), 0);
        let e2 = st.encode_prompt_cached(&p2);
        let r2 = st.model.tok.encode(&p2, st.model.tok.add_bos);
        assert_eq!(e2, r2);
        assert_eq!(st.prefix_cache_hits.load(Ordering::Relaxed), 1);

        let srv = spawn_ephemeral_server(Arc::clone(&st)).unwrap();
        let http_req = |raw: &str| -> String {
            let mut s = TcpStream::connect(format!("127.0.0.1:{}", srv.port)).unwrap();
            s.write_all(raw.as_bytes()).unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        };
        let unauth = http_req("GET /v1/models HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(unauth.contains("401 Unauthorized"));
        let auth_ok = http_req("GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer fk-0123456789abcdef0123456789abcdef01234567\r\nConnection: close\r\n\r\n");
        assert!(auth_ok.contains("200 OK"));
        let agent_off = http_req("GET /v1/agent/status HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer fk-0123456789abcdef0123456789abcdef01234567\r\nConnection: close\r\n\r\n");
        assert!(agent_off.contains("404 Not Found"));
        let ui_off = http_req("GET /ui HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(ui_off.contains("404 Not Found"));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn v024_cluster_continuum_rebalance_and_multimodal_ui() {
        let p = std::env::temp_dir().join(format!("ferrum_srv_v024_{}.gguf", std::process::id()));
        std::fs::write(&p, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let eng = HybridEngine::init(BackendChoice::Cpu, None, 2, None);
        let mut opts = LoadOptions::default();
        opts.n_slots = 1;
        opts.n_ctx = 128;
        let model = Arc::new(Model::load(&p, eng, opts, Some("ferrum-v024".to_string())).unwrap());
        let st = Arc::new(ServerState::new_with_options(model, None, false, None));
        let srv = spawn_ephemeral_server(Arc::clone(&st)).unwrap();
        let http_req = |raw: &str| -> String {
            let mut s = TcpStream::connect(format!("127.0.0.1:{}", srv.port)).unwrap();
            s.write_all(raw.as_bytes()).unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        };
        let ui = http_req("GET /ui HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(ui.contains("200 OK") && ui.contains("Engine, Residency &amp; Cluster") && ui.contains("Continuum 4-Tier Memory"));
        let ctm = http_req("GET /v1/continuum/status HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(ctm.contains("200 OK") && ctm.contains("\"l0_tokens\""));
        let cl = http_req("GET /v1/cluster/status HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n");
        assert!(cl.contains("200 OK") && cl.contains("\"peers\""));
        let reb = http_req("POST /v1/experts/rebalance HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}");
        assert!(reb.contains("200 OK") && reb.contains("\"swaps_performed\""));
        maybe_auto_rebalance_experts(&st);

        let mut bmp = vec![0u8; 54 + 8];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&2i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&1i32.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        bmp[54..60].copy_from_slice(&[255, 255, 255, 0, 0, 0]);
        let uri = format!("data:image/bmp;base64,{}", crate::vision::base64_encode(&bmp));
        let msg = json::parse(&format!(
            r#"{{"role":"user","content":[{{"type":"text","text":"look"}},{{"type":"image_url","image_url":{{"url":"{}"}}}}]}}"#,
            uri
        )).unwrap();
        let msgs_in = [msg];
        let exp = expand_multimodal_messages(&msgs_in);
        let txt = exp[0].get("content").and_then(|v| v.as_str()).unwrap();
        assert!(txt.contains("BMP 2x1") && txt.contains("look"), "{}", txt);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn v025_adaptive_best_of_n_complexity_and_consensus() {
        let simple = vec![json::parse(r#"{"role":"user","content":"안녕하세요, 오늘 날씨 어때요?"}"#).unwrap()];
        assert_eq!(classify_prompt_complexity(&simple, false), (1, "fast_simple"));

        let hard = vec![json::parse(r#"{"role":"user","content":"Fix this compile error in Rust step by step. End with [ANS:32]."}"#).unwrap()];
        assert_eq!(classify_prompt_complexity(&hard, false), (3, "deliberate_hard"));

        let s_good = score_candidate("```rust\nfn f() { let x = 1; }\n```\n[ANS:32]", &[], "stop", None, "End with [ANS:32].");
        let s_bad = score_candidate("```rust\nfn f() { let x = 1;\n```", &[], "length", None, "End with [ANS:32].");
        assert!(s_good > s_bad + 80.0, "good={} bad={}", s_good, s_bad);
        assert_eq!(canonical_answer_signature("Result [ANS: 32]", &[], "compute").as_deref(), Some("ans:32"));

        let p = std::env::temp_dir().join(format!("ferrum_srv_v025_{}.gguf", std::process::id()));
        std::fs::write(&p, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let eng = HybridEngine::init(BackendChoice::Cpu, None, 2, None);
        let mut opts = LoadOptions::default();
        opts.n_slots = 1;
        opts.n_ctx = 128;
        let model = Arc::new(Model::load(&p, eng, opts, Some("ferrum-v025".to_string())).unwrap());
        let st = Arc::new(ServerState::new_with_options(model, None, true, None));
        let req_simple = json::parse(r#"{"messages":[{"role":"user","content":"hi"}],"best_of":"auto","max_tokens":4,"temperature":0.0}"#).unwrap();
        let r_s = complete_chat_value(&st, &req_simple, true).unwrap();
        assert_eq!(r_s.get("ferrum_telemetry").and_then(|t| t.get("candidates_evaluated")).and_then(|x| x.as_usize()), Some(1));
        assert_eq!(r_s.get("ferrum_telemetry").and_then(|t| t.get("best_of_mode")).and_then(|x| x.as_str()), Some("auto:fast_simple"));

        let req_hard = json::parse(r#"{"messages":[{"role":"user","content":"Compute step by step [ANS:1]"}],"best_of":3,"max_tokens":4,"temperature":0.0}"#).unwrap();
        let r_h = complete_chat_value(&st, &req_hard, true).unwrap();
        assert_eq!(r_h.get("ferrum_telemetry").and_then(|t| t.get("candidates_evaluated")).and_then(|x| x.as_usize()), Some(3));
        assert!(r_h.get("usage").and_then(|u| u.get("total_completion_tokens_search")).and_then(|x| x.as_usize()).unwrap_or(0) >= 3);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn v026_bestof_consensus_early_stop_unit() {
        let clean0 = [(Some("ans:42"), "stop", 15.0)];
        assert!(should_consensus_early_stop(3, &clean0, Some("ans:42"), "stop", 12.0));
        assert!(!should_consensus_early_stop(3, &clean0, Some("ans:99"), "stop", 12.0));
        assert!(!should_consensus_early_stop(3, &clean0, Some("ans:42"), "length", 12.0));
        assert!(!should_consensus_early_stop(3, &clean0, Some("ans:42"), "stop", 0.0));
        assert!(!should_consensus_early_stop(3, &clean0, None, "stop", 12.0));
        assert!(!should_consensus_early_stop(2, &clean0, Some("ans:42"), "stop", 12.0));
        let trunc0 = [(Some("ans:42"), "length", 15.0)];
        assert!(!should_consensus_early_stop(3, &trunc0, Some("ans:42"), "stop", 12.0));
    }

    #[test]
    fn v027_http_slots_resize_and_graceful_drain_while_busy() {
        let p = std::env::temp_dir().join(format!("ferrum_srv_v027_{}.gguf", std::process::id()));
        std::fs::write(&p, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let eng = HybridEngine::init(BackendChoice::Cpu, None, 2, None);
        let mut opts = LoadOptions::default();
        opts.n_slots = 1;
        opts.n_ctx = 128;
        let model = Arc::new(Model::load(&p, eng, opts, Some("ferrum-v027".to_string())).unwrap());
        let st = Arc::new(ServerState::new_with_options(model, None, true, None));
        let srv = spawn_ephemeral_server(Arc::clone(&st)).unwrap();
        let base = format!("http://127.0.0.1:{}", srv.port);

        let r_grow = crate::agent_tools::http_request(
            "POST",
            &format!("{}/v1/slots/resize", base),
            &[("Content-Type".to_string(), "application/json".to_string())],
            Some(br#"{"n_slots":4}"#),
            5,
        ).unwrap();
        assert_eq!(r_grow.status, 200);
        let vg = json::parse(&String::from_utf8_lossy(&r_grow.body)).unwrap();
        assert_eq!(vg.get("active_slots").and_then(|x| x.as_usize()), Some(4));
        assert_eq!(vg.get("target_slots").and_then(|x| x.as_usize()), Some(4));

        // Verify `/props` dynamically reports 4.
        let r_pr = crate::agent_tools::http_request("GET", &format!("{}/props", base), &[], None, 5).unwrap();
        assert_eq!(r_pr.status, 200);
        let vp = json::parse(&String::from_utf8_lossy(&r_pr.body)).unwrap();
        assert_eq!(vp.get("total_slots").and_then(|x| x.as_usize()), Some(4));
        assert_eq!(vp.get("supports_hot_slots").and_then(|x| x.as_bool()), Some(true));

        // Simulate real placeholder swaps while busy:
        // - slot 1: placeholder with `live = None` (verifies `slot_live` belt-and-suspenders sync)
        // - slot 2: placeholder forwarding `live` (verifies `placeholder.live` preservation)
        // - slot 3: idle tail (must be immediately popped)
        let (taken1, taken2) = {
            let mut pool = st.kv_pool.lock().unwrap();
            let mut ph1 = crate::kv_cache::Slot::new(1, 128, 0, 1, crate::kv_cache::KvQuant::F32, crate::kv_cache::KvQuant::F32, 0, 0, 0, false);
            ph1.busy = true;
            ph1.live = None;
            let t1 = std::mem::replace(&mut pool.slots[1], ph1);
            let mut ph2 = crate::kv_cache::Slot::new(2, 128, 0, 1, crate::kv_cache::KvQuant::F32, crate::kv_cache::KvQuant::F32, 0, 0, 0, false);
            ph2.busy = true;
            ph2.draining = pool.slots[2].draining;
            ph2.live = pool.slots[2].live.clone();
            let t2 = std::mem::replace(&mut pool.slots[2], ph2);
            (t1, t2)
        };
        let r_sh = crate::agent_tools::http_request(
            "POST",
            &format!("{}/v1/slots/resize", base),
            &[("Content-Type".to_string(), "application/json".to_string())],
            Some(br#"{"n_slots":1}"#),
            5,
        ).unwrap();
        assert_eq!(r_sh.status, 200);
        let vs = json::parse(&String::from_utf8_lossy(&r_sh.body)).unwrap();
        assert_eq!(vs.get("active_slots").and_then(|x| x.as_usize()), Some(3));
        assert_eq!(vs.get("target_slots").and_then(|x| x.as_usize()), Some(1));
        assert_eq!(vs.get("draining_slots").and_then(|x| x.as_usize()), Some(2));
        let slots_arr = vs.get("slots").and_then(|x| x.as_arr()).unwrap();
        assert_eq!(slots_arr[0].get("draining").and_then(|x| x.as_bool()), Some(false));
        assert_eq!(slots_arr[1].get("draining").and_then(|x| x.as_bool()), Some(true));
        assert_eq!(slots_arr[2].get("draining").and_then(|x| x.as_bool()), Some(true));

        // Restore taken slots preserving `was_draining`, then finalize drain -> immediately drops to 1.
        {
            let mut pool = st.kv_pool.lock().unwrap();
            for (sid, mut orig) in [(1usize, taken1), (2usize, taken2)] {
                let was_d = pool.slots.get(sid).map(|p| p.draining).unwrap_or(false) || sid >= pool.target_slots;
                orig.busy = false;
                orig.draining = was_d;
                pool.slots[sid] = orig;
            }
        }
        st.try_finalize_draining_slots();
        let rep = st.slot_status_report();
        assert_eq!(rep.active_slots, 1);
        assert_eq!(rep.draining_slots, 0);
        assert_eq!(rep.slots[0].get("draining").and_then(|x| x.as_bool()), Some(false));

        // Verify RAII SlotLeaseGuard grows 1 -> 2 and shrinks 2 -> 1 on Drop.
        {
            let _lease = crate::agent::SlotLeaseGuard::acquire(Some(Arc::clone(&st)), "inprocess://ferrum", "", 2).unwrap();
            assert_eq!(st.active_slot_count(), 2);
        }
        assert_eq!(st.active_slot_count(), 1);

        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn v028_http_ondemand_autoburst_aux_shield_and_backpressure_queue() {
        let p = std::env::temp_dir().join(format!("ferrum_srv_v028_{}.gguf", std::process::id()));
        std::fs::write(&p, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let eng = HybridEngine::init(BackendChoice::Cpu, None, 2, None);
        let mut opts = LoadOptions::default();
        opts.n_slots = 1;
        opts.n_ctx = 128;
        let model = Arc::new(Model::load(&p, eng, opts, Some("ferrum-v028".to_string())).unwrap());
        let st = Arc::new(ServerState::new_with_options(model, None, true, None));
        st.configure_elastic_slots(Some(true), Some(2));
        st.configure_request_queue(Some(200), Some(4));

        // 1) Warm slot 0, send Aux request -> Aux cache shield auto-bursts 1 -> 2 and preserves slot 0.
        let r0 = complete_chat_value(
            &st,
            &json::parse(r#"{"messages":[{"role":"user","content":"warm prefix"}],"max_tokens":2,"temperature":0.0}"#).unwrap(),
            true,
        ).unwrap();
        assert!(r0.get("choices").is_some());
        let r_aux = complete_chat_value(
            &st,
            &json::parse(r#"{"messages":[{"role":"user","content":"aux check"}],"slot_role":"aux","max_tokens":2,"temperature":0.0}"#).unwrap(),
            true,
        ).unwrap();
        assert_eq!(r_aux.get("ferrum_telemetry").and_then(|t| t.get("slot_id")).and_then(|x| x.as_usize()), Some(1));
        assert_eq!(st.active_slot_count(), 2);
        assert!(st.total_demand_bursts.load(Ordering::Relaxed) >= 1);

        // 2) Shrink back to 1, disable auto, occupy slot 0, release after 60ms -> queued waiter succeeds!
        let _ = st.resize_slots(SlotResizeReq { n_slots: Some(1), auto: Some(false), ..Default::default() }).unwrap();
        {
            st.kv_pool.lock().unwrap().slots[0].busy = true;
        }
        let st_rel = Arc::clone(&st);
        let h = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(60));
            st_rel.kv_pool.lock().unwrap().release_slot(0);
            st_rel.slot_release_cv.notify_all();
        });
        let r_q = complete_chat_value(
            &st,
            &json::parse(r#"{"messages":[{"role":"user","content":"queued"}],"max_tokens":2,"temperature":0.0}"#).unwrap(),
            true,
        ).unwrap();
        h.join().unwrap();
        assert!(r_q.get("choices").is_some());
        assert_eq!(st.queued_waiters.load(Ordering::Relaxed), 0);
        assert!(st.total_queue_waits.load(Ordering::Relaxed) >= 1);

        // 3) Timeout when slot stays busy past queue_timeout_ms -> HTTP 503-class error & waiter released.
        st.configure_request_queue(Some(80), Some(4));
        {
            st.kv_pool.lock().unwrap().slots[0].busy = true;
        }
        let err = complete_chat_value(
            &st,
            &json::parse(r#"{"messages":[{"role":"user","content":"timeout"}],"max_tokens":2,"temperature":0.0}"#).unwrap(),
            true,
        ).unwrap_err();
        st.kv_pool.lock().unwrap().release_slot(0);
        assert!(err.1.contains("queue timeout"), "unexpected err: {:?}", err);
        assert_eq!(st.queued_waiters.load(Ordering::Relaxed), 0);
        assert!(st.total_queue_timeouts.load(Ordering::Relaxed) >= 1);

        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn phase8_s0_parse_sampling_spec_overrides() {
        let v_def = json::parse(r#"{"temperature":0.0,"max_tokens":64}"#).unwrap();
        let sp_def = parse_sampling(&v_def, true);
        assert_eq!(sp_def.spec_n_max_override, None);
        assert_eq!(sp_def.spec_top_k_override, None);
        assert_eq!(sp_def.spec_p_min_override, None);

        let v_dense = json::parse(r#"{"temperature":0.0,"spec_n_max":0,"spec_top_k":0,"spec_p_min":-0.25}"#).unwrap();
        let sp_dense = parse_sampling(&v_dense, true);
        assert_eq!(sp_dense.spec_n_max_override, Some(0));
        assert_eq!(sp_dense.spec_top_k_override, None, "spec_top_k=0 must be ignored");
        assert_eq!(sp_dense.spec_p_min_override, None, "negative spec_p_min must be ignored");

        let v_sweep = json::parse(r#"{"temperature":0.0,"spec_n_max":7,"spec_top_k":16,"spec_p_min":0.35}"#).unwrap();
        let sp_sweep = parse_sampling(&v_sweep, true);
        assert_eq!(sp_sweep.spec_n_max_override, Some(7));
        assert_eq!(sp_sweep.spec_top_k_override, Some(16));
        assert!((sp_sweep.spec_p_min_override.unwrap() - 0.35).abs() < 1e-6);

        let v_zero_p = json::parse(r#"{"spec_n_max":15,"spec_top_k":1,"spec_p_min":0.0}"#).unwrap();
        let sp_zero_p = parse_sampling(&v_zero_p, false);
        assert_eq!(sp_zero_p.spec_n_max_override, Some(15));
        assert_eq!(sp_zero_p.spec_top_k_override, Some(1));
        assert_eq!(sp_zero_p.spec_p_min_override, Some(0.0));

        let v_clamp = json::parse(r#"{"spec_p_min":1.75}"#).unwrap();
        let sp_clamp = parse_sampling(&v_clamp, false);
        assert_eq!(sp_clamp.spec_p_min_override, Some(1.0));
        assert!(sp_clamp.cache_prompt);

        let v_nocache = json::parse(r#"{"cache_prompt":false,"spec_n_max":0}"#).unwrap();
        let sp_nocache = parse_sampling(&v_nocache, true);
        assert!(!sp_nocache.cache_prompt);
        assert_eq!(sp_nocache.spec_n_max_override, Some(0));
    }

    #[test]
    fn phase8_s1_cache_prompt_clean_slot_and_live_http_sweep() {
        let p = std::env::temp_dir().join(format!("ferrum_srv_s1_{}.gguf", std::process::id()));
        std::fs::write(&p, build_mini_llama_gguf(16, 64, 64)).unwrap();
        let eng = HybridEngine::init(BackendChoice::Cpu, None, 2, None);
        let mut opts = LoadOptions::default();
        opts.n_slots = 1;
        opts.n_ctx = 128;
        let model = Arc::new(Model::load(&p, eng, opts, Some("ferrum-s1".to_string())).unwrap());
        let st = Arc::new(ServerState::new_with_options(model, None, true, None));

        // 1) Warm slot 0 with default cache_prompt=true, verify second identical call reuses prefix.
        let r_warm1 = complete_chat_value(
            &st,
            &json::parse(r#"{"messages":[{"role":"user","content":"repeat clean slot probe"}],"max_tokens":4,"temperature":0.0}"#).unwrap(),
            true,
        ).unwrap();
        assert!(r_warm1.get("choices").is_some());
        let r_warm2 = complete_chat_value(
            &st,
            &json::parse(r#"{"messages":[{"role":"user","content":"repeat clean slot probe"}],"max_tokens":4,"temperature":0.0}"#).unwrap(),
            true,
        ).unwrap();
        assert!(
            r_warm2.get("timings").and_then(|t| t.get("cache_n")).and_then(|x| x.as_usize()).unwrap_or(0) > 0,
            "default cache_prompt=true must reuse warm slot prefix"
        );

        // 2) Send identical prompt with cache_prompt=false & spec_n_max=0 -> forces cache_n=0, wipes slot on release, exposes step telemetry.
        let r_clean = complete_chat_value(
            &st,
            &json::parse(r#"{"messages":[{"role":"user","content":"repeat clean slot probe"}],"max_tokens":4,"temperature":0.0,"cache_prompt":false,"spec_n_max":0}"#).unwrap(),
            true,
        ).unwrap();
        let timings = r_clean.get("timings").unwrap();
        let telem = r_clean.get("ferrum_telemetry").unwrap();
        assert_eq!(timings.get("cache_n").and_then(|x| x.as_usize()), Some(0));
        assert_eq!(telem.get("reuse_n").and_then(|x| x.as_usize()), Some(0));
        assert_eq!(timings.get("spec_n_max").and_then(|x| x.as_usize()), Some(0));
        assert_eq!(telem.get("spec_adapt_active").and_then(|x| x.as_bool()), Some(false));
        assert!(timings.get("decode_steps").and_then(|x| x.as_usize()).unwrap_or(0) >= 1);
        assert_eq!(
            st.kv_pool.lock().unwrap().slots[0].n_past,
            0,
            "cache_prompt=false must leave slot 0 clean on release"
        );

        // 3) Live loopback HTTP server end-to-end run of dflash_sweep::run_s1_http_sweep!
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let st_srv = Arc::clone(&st);
        let srv_thread = std::thread::spawn(move || {
            // 1 warmup + (1 dense + 1 inc + 1 armA(0.0) + 1 armB(0.5) + 1 armB(0.0)) * 2 probes = 11 requests
            for _ in 0..16 {
                let Ok((sock, _)) = listener.accept() else { break };
                let st_conn = Arc::clone(&st_srv);
                let _ = handle_conn(sock, st_conn);
            }
        });
        let mut cfg = crate::dflash_sweep::SweepConfig::generic_http(&format!("http://127.0.0.1:{}", port));
        cfg.max_tokens = 4;
        cfg.warmup_tokens = 2;
        cfg.min_tokens_per_arm = 4;
        cfg.arm_a_p_mins = vec![0.50, 0.00];
        cfg.arm_b_p_mins = vec![0.50, 0.00];
        cfg.probes = cfg.probes.into_iter().take(2).collect();
        let rep = crate::dflash_sweep::run_s1_http_sweep(&cfg).unwrap();
        drop(srv_thread);
        assert_eq!(rep.canary_status, crate::dflash_sweep::CanaryStatus::Pass);
        assert!(rep.dense_arm.all_cache_zero);
        assert!(rep.arm_a_runs.iter().all(|a| a.all_parity_ok && a.all_cache_zero));
        assert!(rep.arm_b_runs.iter().all(|a| a.all_parity_ok && a.all_cache_zero));
        assert!(rep.release_hold);

        let _ = std::fs::remove_file(&p);
    }
}
