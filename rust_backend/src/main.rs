//! `ferrum` — zero-external-crate pure-Rust hybrid CUDA + ROCm + Vulkan + CPU LLM engine,
//! OpenAI-compatible HTTP/SSE server & unified pure-Rust agent harness.

mod agent;
mod auto_mtp;
mod auto_mtp_daemon;
mod auto_mtp_train;
mod auto_tune;
mod agent_tools;
mod backend_cpu;
mod backend_cuda;
mod backend_rocm;
mod backend_vulkan;
mod bench_intel;
mod chat;
mod cluster;
mod coding_agent;
mod continuum;
mod dflash_extract;
mod dflash_sweep;
mod fast_index;
mod flywheel;
mod gguf;
mod hybrid;
mod ide_bridge;
mod installer;
mod kv_cache;
mod lang_guard;
mod llm_shell;
mod lora;
mod lora_gate;
mod lora_train;
mod lsp_client;
mod model;
mod mtp_distill;
mod os;
mod ota;
mod quant;
mod quant_opt;
mod quant_tables;
mod ram_cache;
mod gpu_stream;
mod sampler;
mod spec_adapt;
mod server;
mod spirv;
mod ssh_mux;
mod tiered_store;
mod tokenizer;
mod tui;
mod vision;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::backend_cpu::benchmark_cpu_gemv_gbps;
use crate::chat::json;
use crate::hybrid::{
    parse_tensor_split, parse_tensor_split_weights, print_all_devices, BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode,
};
use crate::kv_cache::KvQuant;
use crate::model::{LoadOptions, Model, PlacementRule, SpecType};
use crate::quant::GgmlType;
use crate::sampler::{Sampler, SamplingParams};
use crate::server::{serve, ServerState};

pub const FERRUM_VERSION: &str = "0.31.0";

fn print_help() {
    println!(
        "ferrum v{} — zero-dependency Rust CUDA / ROCm / Vulkan / Hybrid CPU+GPU LLM backend + agent harness\n\
         \n\
         Usage:\n\
           ferrum --version\n\
           ferrum --list-devices\n\
           ferrum install [--mode full|backend] [--port PORT] [--gen-api-key]\n\
           ferrum uninstall [--install-dir DIR] [--purge-data]\n\
           ferrum serve -m <model.gguf> [--server-config ferrum-server.json] [options]\n\
           ferrum agent -m <model.gguf> \"<task>\" [options]     (zero-HTTP in-process fusion)\n\
           ferrum agent \"<task>\" [-c ferrum-harness.json] [--evolve|--report|--export-dataset DIR]\n\
           ferrum code [DIR] [-c ferrum-harness.json] [--continue] [--mode build|plan|explore|review]
           ferrum continuum|ctm init|status|compile|record|scope|recall|checkpoint|mcp-serve|run
           ferrum tui [-c ferrum-harness.json] [--once]\n\
           ferrum sh [-c \"<command>\"] [--cwd <dir>] [--timeout <sec>]\n\
           ferrum ota check|apply|daemon|status|distill-mtp [-c ota.json] [--gpu]   (OTA & 2-gate MTP distill)\n\
           ferrum auto-mtp init|extract|train|bench -m <dense.gguf> [options]        (Dense->MTP sidecar grafting)\n\
           ferrum flywheel status|export|flush|mix [--dir DIR] [--out OUT]  (token-recycling flywheel)\n\
           ferrum mtp-distill -m <base.gguf> --flywheel-dir <dir> -o <patch.gguf> [--steps N]\n\
           ferrum lora-train -m <base.gguf> --train <sft.jsonl> [--val val.jsonl] -o <lora.gguf>\n\
           ferrum lora-gate -m <base.gguf> --lora <cand.gguf> [--val sft_val.jsonl] [--promote-ota ota.json]\n\
           ferrum bench-intel (--url <http://...> | -m <model.gguf>) [--best-of 1|2|3|4|auto]\n\
           ferrum dflash-sweep --url <http://127.0.0.1:PORT> [--lab-glimmer-tp2] [--out sweep.json]\n\
           ferrum quant-pack -m <in.gguf> -o <out.gguf> [--budget-ratio 0.82] [--protect-edge 2]\n\
           ferrum bench [--backend auto|cuda|rocm|vulkan|cpu] [--hybrid-auto] [--rows R] [--cols C] [--qtype Q]\n\
           ferrum run   -m <model.gguf> -p <prompt> [-n MAX_TOKENS] [options]\n\
         \n\
         Options:\n\
           -m, --model PATH          GGUF model path (multi-shard auto-discovered)\n\
           --server-config PATH      Load server defaults from ferrum-server.json\n\
           --host HOST               Bind address (default: 127.0.0.1)\n\
           --port PORT               Listen port (default: 8080)\n\
           --alias NAME              Model alias advertised on /v1/models and /props\n\
           --api-key KEY             Optional Bearer API key\n\
           --api-key-file PATH       Read Bearer API key from file (never exposed on argv)\n\
           --no-agent                Disable /v1/agent/*, /a2a, and /ui (backend-only mode)\n\
           --backend MODE            auto | cuda | rocm | vulkan | cpu (default: auto)\n\
           --device N|A,B            GPU device index (or pair A,B)\n\
           --devices A,B             Homogeneous dual-GPU device pair (e.g. 0,1)\n\
           --multi-gpu MODE          auto | tp | pp | off (default: auto)\n\
           --tensor-split A,B        VRAM/compute split ratio across 2 GPUs (default: 0.5,0.5)\n\
           --hybrid-auto             Live bandwidth benchmark to pick concurrent GPU/CPU split\n\
           --cpu-gpu-split F         Explicit GPU row/expert fraction in [0.0..1.0]\n\
           -ngl, --n-gpu-layers N    Number of layers eligible for GPU (default: 999)\n\
           --n-cpu-moe N             Keep MoE experts for first N layers on CPU (default: 0)\n\
           --vram-reserve-mb N       VRAM headroom to leave free in MiB (default: 512)\n\
           -ot, --override-tensor S  Placement rule PATTERN=CPU|GPU (repeatable)\n\
           -np, --parallel N         Number of concurrent KV slots (default: 1)\n\
           -kvu, --kv-unified        Share unified KV pool across slots\n\
           -c, --ctx-size N          Context size (or path to ferrum-server.json)\n\
           -ctk, --cache-type-k T    KV key cache type: f16 | q8_0 | q5_rot | q4_rot | f32 (default: f16)\n\
           -ctv, --cache-type-v T    KV value cache type: f16 | q8_0 | q5_rot | q4_rot | f32 (default: f16)\n\
           --kv-ram-cache-mb N       RAM checkpoint cache for evicted KV prefixes in MiB (default: 0 = off)\n\
           --kv-ssd-cache-mb N       NVMe SSD overflow KV cache in MiB (8 GiB free-disk floor guarded)\n\
           --auto-mtp                Enable post-hoc Dense->MTP sidecar daemon & Y-Tree cooperative drafting\n\
           --auto-mtp-dir DIR        Directory for FRMT replay ring and gen_NNN.gguf sidecars\n\
           --auto-mtp-ring-mb N      Size cap for FRMT v1 circular NVMe mmap replay ring in MiB\n\
           -t, --threads N           CPU worker threads (default: logical cores)\n\
           --no-reasoning-preserve   Strip assistant reasoning before last user turn\n\
           --output-lang SPEC        Restrict visible output scripts (off|auto|ko|en|ja|zh|...;\n\
                                     <think> reasoning stays unrestricted; code/math/emoji allowed)\n\
           --output-lang-strict      Disable dynamic prompt-context character exemptions\n\
           -md, --model-draft PATH   DFlash2 draft GGUF or distilled MTP patch GGUF\n\
           --mtp-patch PATH          Overlay distilled MTP nextn.* GGUF patch on base model\n\
           --lora PATH               Attach native GGUF LoRA adapter (repeatable, stacked)\n\
           --lora-scaled PATH SCALE  Attach scaled GGUF LoRA adapter (PATH SCALE or PATH:SCALE)\n\
           -ngld, --n-gpu-layers-draft N  Draft GPU layers (accepted for compatibility)\n\
           --spec-type T             none | ngram | draft-mtp | draft-dflash[,ngram-mod] (default: none)\n\
           --spec-draft-n-max N      Max speculative draft tokens (default: 0; 15 with -md)\n\
           --spec-draft-p-min F      DFlash2 confidence stop threshold (default: 0.5)\n\
           --auto                    Hardware-aware auto-select: quant candidate, ctx, slots, KV type,\n\
                                     draft n-max, VRAM reserve, prefill path, RAM cache (explicit flags win)\n\
           --auto-candidate PATH     Extra model GGUF candidate for --auto (repeatable)\n\
           --auto-dry-run            Print the --auto recommendation with reasons and exit\n\
           --flywheel-dir DIR        Async 3-layer token-recycling flywheel directory (0 latency)\n\
           --flywheel-max-mb N       Size cap for flywheel shards in MiB (default: 512)",
        FERRUM_VERSION
    );
}

fn parse_qtype(s: &str) -> GgmlType {
    match s.trim().to_ascii_uppercase().as_str() {
        "F32" => GgmlType::F32,
        "F16" => GgmlType::F16,
        "BF16" => GgmlType::BF16,
        "Q4_0" => GgmlType::Q4_0,
        "Q4_1" => GgmlType::Q4_1,
        "Q8_0" => GgmlType::Q8_0,
        "Q4_K" | "Q4K" => GgmlType::Q4K,
        "Q5_K" | "Q5K" => GgmlType::Q5K,
        "Q6_K" | "Q6K" => GgmlType::Q6K,
        "IQ4_NL" | "IQ4NL" => GgmlType::IQ4NL,
        "IQ4_XS" | "IQ4XS" => GgmlType::IQ4XS,
        "Q5_0" => GgmlType::Q5_0,
        "Q5_1" => GgmlType::Q5_1,
        "Q2_K" | "Q2K" => GgmlType::Q2K,
        "Q3_K" | "Q3K" => GgmlType::Q3K,
        "Q8_K" | "Q8K" => GgmlType::Q8K,
        "IQ1_S" | "IQ1S" => GgmlType::IQ1S,
        "IQ1_M" | "IQ1M" => GgmlType::IQ1M,
        "IQ2_XXS" | "IQ2XXS" => GgmlType::IQ2XXS,
        "IQ2_XS" | "IQ2XS" => GgmlType::IQ2XS,
        "IQ2_S" | "IQ2S" => GgmlType::IQ2S,
        "IQ3_XXS" | "IQ3XXS" => GgmlType::IQ3XXS,
        "IQ3_S" | "IQ3S" => GgmlType::IQ3S,
        _ => GgmlType::Q4K,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if matches!(args.first().map(|s| s.as_str()), Some("agent" | "harness")) {
        std::process::exit(agent::run_cli(&args[1..]));
    }
    if matches!(args.first().map(|s| s.as_str()), Some("sh" | "lsh" | "shell")) {
        std::process::exit(llm_shell::run_cli_sh(&args[1..]));
    }
    if matches!(args.first().map(|s| s.as_str()), Some("tui" | "dash" | "ui")) {
        std::process::exit(tui::run_cli_tui(&args[1..]));
    }
    if matches!(args.first().map(|s| s.as_str()), Some("code" | "chat")) {
        std::process::exit(coding_agent::run_cli_code(&args[1..]));
    }
    if matches!(args.first().map(|s| s.as_str()), Some("continuum" | "ctm")) {
        std::process::exit(continuum::run_cli(&args[1..]));
    }
    if args.first().map(|s| s.as_str()) == Some("ota") {
        std::process::exit(ota::run_cli(&args[1..]));
    }
    if args.first().map(|s| s.as_str()) == Some("auto-mtp") {
        std::process::exit(auto_mtp_train::run_cli(&args[1..]));
    }
    if args.first().map(|s| s.as_str()) == Some("flywheel") {
        std::process::exit(flywheel::run_cli(&args[1..]));
    }
    if args.first().map(|s| s.as_str()) == Some("mtp-distill") {
        std::process::exit(mtp_distill::run_cli(&args[1..]));
    }
    if args.first().map(|s| s.as_str()) == Some("lora-train") {
        std::process::exit(lora_train::run_cli(&args[1..]));
    }
    if args.first().map(|s| s.as_str()) == Some("lora-gate") {
        std::process::exit(lora_gate::run_cli(&args[1..]));
    }
    if args.first().map(|s| s.as_str()) == Some("bench-intel") {
        std::process::exit(bench_intel::run_cli(&args[1..]));
    }
    if args.first().map(|s| s.as_str()) == Some("dflash-extract") {
        std::process::exit(dflash_extract::run_cli(&args[1..]));
    }
    if matches!(args.first().map(|s| s.as_str()), Some("dflash-sweep" | "spec-sweep")) {
        std::process::exit(dflash_sweep::run_cli(&args[1..]));
    }
    if args.first().map(|s| s.as_str()) == Some("quant-pack") {
        std::process::exit(quant_opt::run_cli_quant_pack(&args[1..]));
    }
    if args.first().map(|s| s.as_str()) == Some("install") {
        std::process::exit(installer::run_cli_install(&args[1..]));
    }
    if args.first().map(|s| s.as_str()) == Some("uninstall") {
        std::process::exit(installer::run_cli_uninstall(&args[1..]));
    }
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        print_help();
        return;
    }
    if args.iter().any(|a| a == "--version" || a == "-v") {
        println!(
            "ferrum {} (zero-crate pure Rust CUDA/ROCm/Vulkan/CPU backend + agent harness v{})",
            FERRUM_VERSION,
            agent::HARNESS_RS_VERSION
        );
        return;
    }
    if args.iter().any(|a| a == "--list-devices") {
        print_all_devices();
        return;
    }

    let (cmd, start_idx) = match args[0].as_str() {
        "serve" | "bench" | "run" => (args[0].as_str(), 1usize),
        _ => ("serve", 0usize),
    };

    let mut model_path = String::new();
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut alias: Option<String> = None;
    let mut api_key: Option<String> = None;
    let mut api_key_file: Option<PathBuf> = None;
    let mut server_cfg_path: Option<PathBuf> = None;
    let mut no_agent = false;
    let mut backend_choice = BackendChoice::Auto;
    let mut device_spec = std::env::var("FERRUM_DEVICES")
        .ok()
        .and_then(|s| DeviceSpec::parse(&s))
        .unwrap_or(DeviceSpec::Auto);
    let mut multi_gpu_mode = std::env::var("FERRUM_MULTI_GPU")
        .ok()
        .map(|s| MultiGpuMode::parse(&s))
        .unwrap_or(MultiGpuMode::Auto);
    let mut tensor_split: Option<f32> = None;
    let mut tensor_split_weights: Option<Vec<f32>> = None;
    let mut hybrid_auto = false;
    let mut gpu_ratio: Option<f32> = None;
    let mut n_threads = os::cpu_threads();
    let mut opts = LoadOptions::default();
    let mut prompt = String::new();
    let mut max_tokens = 128usize;
    let mut bench_rows = 2048usize;
    let mut bench_cols = 2048usize;
    let mut bench_iters = 20usize;
    let mut bench_qtype = GgmlType::Q4K;
    let mut auto = false;
    let mut auto_dry_run = false;
    let mut auto_candidates: Vec<PathBuf> = Vec::new();
    let mut auto_slots: Option<bool> = None;
    let mut max_slots_cfg: Option<usize> = None;
    let mut queue_timeout_ms: Option<u64> = std::env::var("FERRUM_QUEUE_TIMEOUT_MS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok());
    let mut max_queue_waiters: Option<usize> = std::env::var("FERRUM_MAX_QUEUE_WAITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok());
    let mut flywheel_dir: Option<PathBuf> = std::env::var("FERRUM_FLYWHEEL_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(|s| PathBuf::from(s.trim()));
    let mut flywheel_max_mb: u64 = std::env::var("FERRUM_FLYWHEEL_MAX_MB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(512);

    // Pass 1: discover `--server-config` (or `-c file.json`) so explicit CLI flags override defaults.
    let mut pre = start_idx;
    while pre + 1 < args.len() {
        let f = args[pre].as_str();
        let val = args[pre + 1].as_str();
        if f == "--server-config" || (f == "-c" && val.to_ascii_lowercase().ends_with(".json")) {
            server_cfg_path = Some(PathBuf::from(val));
            break;
        }
        pre += 1;
    }
    let mut agent_cfg_dir: Option<PathBuf> = None;
    if let Some(ref cp) = server_cfg_path {
        if let Ok(txt) = std::fs::read_to_string(cp) {
            if let Ok(v) = json::parse(&txt) {
                let cdir = std::fs::canonicalize(cp)
                    .ok()
                    .and_then(|p| p.parent().map(|d| d.to_path_buf()))
                    .unwrap_or_else(|| PathBuf::from("."));
                agent_cfg_dir = Some(cdir.clone());
                if let Some(m) = v.get("model").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    model_path = m.to_string();
                }
                if let Some(h) = v.get("host").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    host = h.to_string();
                }
                if let Some(p) = v.get("port").and_then(|x| x.as_usize()) {
                    port = p as u16;
                }
                if let Some(al) = v.get("alias").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    alias = Some(al.to_string());
                }
                if let Some(kf) = v.get("api_key_file").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    let kp = Path::new(kf);
                    api_key_file = Some(if kp.is_absolute() { kp.to_path_buf() } else { cdir.join(kp) });
                }
                if let Some(be) = v.get("backend").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    backend_choice = BackendChoice::parse(be);
                }
                if let Some(dv) = v.get("devices").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    if let Some(spec) = DeviceSpec::parse(dv) {
                        device_spec = spec;
                    }
                }
                if let Some(mg) = v.get("multi_gpu").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    multi_gpu_mode = MultiGpuMode::parse(mg);
                }
                if let Some(ts) = v.get("tensor_split").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    tensor_split = parse_tensor_split(ts);
                    tensor_split_weights = parse_tensor_split_weights(ts);
                }
                if let Some(ngl) = v.get("n_gpu_layers").and_then(|x| x.as_usize()) {
                    opts.n_gpu_layers = ngl;
                }
                if let Some(ncm) = v.get("n_cpu_moe").and_then(|x| x.as_usize()) {
                    opts.n_cpu_moe = ncm;
                }
                if let Some(cx) = v.get("ctx_size").and_then(|x| x.as_usize()) {
                    opts.n_ctx = cx.max(64);
                }
                if let Some(np) = v.get("parallel").and_then(|x| x.as_usize()) {
                    opts.n_slots = np.max(1);
                }
                if let Some(a_s) = v.get("auto_slots").and_then(|x| x.as_bool()) {
                    auto_slots = Some(a_s);
                }
                if let Some(ms) = v.get("max_slots").and_then(|x| x.as_usize()) {
                    max_slots_cfg = Some(ms.min(gpu_stream::MAX_HOT_SLOTS));
                }
                if let Some(qt) = v.get("queue_timeout_ms").and_then(|x| x.as_f64()).filter(|n| *n >= 0.0).map(|n| n.round() as u64) {
                    queue_timeout_ms = Some(qt);
                }
                if let Some(mq) = v.get("max_queue_waiters").and_then(|x| x.as_usize()) {
                    max_queue_waiters = Some(mq);
                }
                if let Some(kvu) = v.get("kv_unified").and_then(|x| x.as_bool()) {
                    opts.unified_kv = kvu;
                }
                if let Some(ctk) = v.get("cache_type_k").and_then(|x| x.as_str()) {
                    opts.ctk = KvQuant::parse(ctk);
                }
                if let Some(ctv) = v.get("cache_type_v").and_then(|x| x.as_str()) {
                    opts.ctv = KvQuant::parse(ctv);
                }
                if let Some(mb) = v.get("kv_ram_cache_mb").and_then(|x| x.as_usize()) {
                    opts.kv_ram_cache_mb = mb;
                }
                if let Some(mb) = v.get("kv_ssd_cache_mb").and_then(|x| x.as_usize()) {
                    opts.kv_ssd_cache_mb = Some(mb);
                }
                if let Some(am) = v.get("auto_mtp").and_then(|x| x.as_bool()) {
                    opts.auto_mtp = am;
                }
                if let Some(ad) = v.get("auto_mtp_dir").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    let ap = Path::new(ad);
                    opts.auto_mtp_dir = Some(if ap.is_absolute() { ap.to_path_buf() } else { cdir.join(ap) });
                }
                if let Some(rm) = v.get("auto_mtp_ring_mb").and_then(|x| x.as_usize()) {
                    opts.auto_mtp_ring_mb = Some(rm);
                }
                if let Some(st) = v.get("spec_type").and_then(|x| x.as_str()) {
                    opts.spec_type = SpecType::parse(st);
                    opts.spec_ngram_fallback = st.to_ascii_lowercase().contains("ngram");
                }
                if let Some(sdm) = v.get("spec_draft_n_max").and_then(|x| x.as_usize()) {
                    opts.spec_draft_n_max = sdm;
                }
                if let Some(dm) = v.get("model_draft").or_else(|| v.get("draft_model")).and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    opts.draft_model_path = Some(PathBuf::from(dm));
                }
                if let Some(pm) = v.get("spec_draft_p_min").and_then(|x| x.as_f64()) {
                    opts.spec_draft_p_min = pm as f32;
                    opts.spec_p_min_explicit = true;
                }
                if let Some(tk) = v.get("spec_draft_top_k").and_then(|x| x.as_usize()) {
                    if tk >= 1 {
                        opts.spec_draft_top_k = Some(tk);
                    }
                }
                if let Some(na) = v.get("no_agent").and_then(|x| x.as_bool()) {
                    no_agent = na;
                }
                if let Some(ol) = v.get("output_lang").and_then(|x| x.as_str()).filter(|s| !s.trim().is_empty()) {
                    opts.output_lang = ol.trim().to_string();
                }
                if let Some(os) = v.get("output_lang_strict").and_then(|x| x.as_bool()) {
                    opts.output_lang_strict = os;
                }
                if let Some(fd) = v.get("flywheel_dir").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    let fp = Path::new(fd);
                    flywheel_dir = Some(if fp.is_absolute() { fp.to_path_buf() } else { cdir.join(fp) });
                }
                if let Some(fm) = v.get("flywheel_max_mb").and_then(|x| x.as_usize()) {
                    flywheel_max_mb = fm as u64;
                }
                if let Some(larr) = v.get("lora").and_then(|x| x.as_arr()) {
                    for it in larr {
                        if let Some(ls) = it.as_str().filter(|s| !s.trim().is_empty()) {
                            opts.lora_adapters.push(lora::LoraSpec {
                                path: PathBuf::from(ls.trim()),
                                scale_override: None,
                            });
                        }
                    }
                } else if let Some(ls) = v.get("lora").and_then(|x| x.as_str()).filter(|s| !s.trim().is_empty()) {
                    opts.lora_adapters.push(lora::LoraSpec {
                        path: PathBuf::from(ls.trim()),
                        scale_override: None,
                    });
                }
            }
        }
    }

    let mut i = start_idx;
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
            "-m" | "--model" => model_path = next(&mut i),
            "--server-config" => { let _ = next(&mut i); }
            "--host" => host = next(&mut i),
            "--port" => port = next(&mut i).parse().unwrap_or(8080),
            "--alias" => alias = Some(next(&mut i)),
            "--api-key" => {
                let k = next(&mut i);
                if !k.is_empty() { api_key = Some(k); }
            }
            "--api-key-file" => {
                let p = next(&mut i);
                if !p.is_empty() { api_key_file = Some(PathBuf::from(p)); }
            }
            "--no-agent" => no_agent = true,
            "--backend" => backend_choice = BackendChoice::parse(&next(&mut i)),
            "--device" | "--devices" => {
                if let Some(spec) = DeviceSpec::parse(&next(&mut i)) {
                    device_spec = spec;
                }
            }
            "--multi-gpu" => multi_gpu_mode = MultiGpuMode::parse(&next(&mut i)),
            "--tensor-split" => {
                let raw_ts = next(&mut i);
                tensor_split = parse_tensor_split(&raw_ts);
                tensor_split_weights = parse_tensor_split_weights(&raw_ts);
            }
            "--hybrid-auto" => hybrid_auto = true,
            "--cpu-gpu-split" => gpu_ratio = next(&mut i).parse().ok(),
            "-ngl" | "--n-gpu-layers" => opts.n_gpu_layers = next(&mut i).parse().unwrap_or(999),
            "--n-cpu-moe" => opts.n_cpu_moe = next(&mut i).parse().unwrap_or(0),
            "--vram-reserve-mb" => opts.vram_reserve_mb = next(&mut i).parse().unwrap_or(512),
            "-ot" | "--override-tensor" => {
                if let Some(r) = PlacementRule::parse(&next(&mut i)) {
                    opts.tensor_overrides.push(r);
                }
            }
            "-np" | "--parallel" => opts.n_slots = next(&mut i).parse().unwrap_or(1).max(1),
            "--auto-slots" => {
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    let v = next(&mut i).to_ascii_lowercase();
                    auto_slots = Some(!matches!(v.as_str(), "0" | "false" | "off" | "no"));
                } else {
                    auto_slots = Some(true);
                }
            }
            "--max-slots" => {
                if let Ok(ms) = next(&mut i).parse::<usize>() {
                    max_slots_cfg = Some(ms.min(gpu_stream::MAX_HOT_SLOTS));
                }
            }
            "--queue-timeout-ms" => {
                if let Ok(qt) = next(&mut i).parse::<u64>() {
                    queue_timeout_ms = Some(qt);
                }
            }
            "--max-queue-waiters" => {
                if let Ok(mq) = next(&mut i).parse::<usize>() {
                    max_queue_waiters = Some(mq);
                }
            }
            "-kvu" | "--kv-unified" => opts.unified_kv = true,
            "-c" | "--ctx-size" => {
                let val = next(&mut i);
                if let Ok(n) = val.parse::<usize>() {
                    opts.n_ctx = n.max(64);
                }
            }
            "-ctk" | "--cache-type-k" => opts.ctk = KvQuant::parse(&next(&mut i)),
            "-ctv" | "--cache-type-v" => opts.ctv = KvQuant::parse(&next(&mut i)),
            "--kv-ram-cache-mb" => opts.kv_ram_cache_mb = next(&mut i).parse().unwrap_or(0),
            "--kv-ssd-cache-mb" => opts.kv_ssd_cache_mb = next(&mut i).parse().ok(),
            "--auto-mtp" => opts.auto_mtp = true,
            "--auto-mtp-dir" => {
                let p = next(&mut i);
                if !p.is_empty() { opts.auto_mtp_dir = Some(PathBuf::from(p)); }
            }
            "--auto-mtp-ring-mb" => opts.auto_mtp_ring_mb = next(&mut i).parse().ok(),
            "-t" | "--threads" => n_threads = next(&mut i).parse().unwrap_or(n_threads).max(1),
            "--no-reasoning-preserve" => opts.preserve_thinking = false,
            "--output-lang" => {
                let spec = next(&mut i);
                if let Err(e) = lang_guard::OutputLangPolicy::parse(&spec, false) {
                    eprintln!("ferrum: {}", e);
                    std::process::exit(2);
                }
                opts.output_lang = spec;
            }
            "--output-lang-strict" => opts.output_lang_strict = true,
            "--no-mmproj" | "--jinja" => {}
            "-fa" | "--flash-attn" => {
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    i += 1;
                }
            }
            "--fit" | "--load-mode" | "--lazy-mode" | "-b" | "--batch-size"
            | "-ub" | "--ubatch-size" | "-tb" | "--threads-batch"
            | "--temp" | "--top-p" | "--top-k" | "--min-p" => {
                let _ = next(&mut i);
            }
            "--spec-type" => {
                let st = next(&mut i);
                let st_trim = st.trim().to_ascii_lowercase();
                opts.spec_type = SpecType::parse(&st);
                opts.spec_type_explicit = !matches!(st_trim.as_str(), "" | "auto");
                opts.spec_ngram_fallback = st_trim.contains("ngram");
            }
            "-md" | "--model-draft" => {
                let p = next(&mut i);
                if !p.is_empty() {
                    opts.draft_model_path = Some(PathBuf::from(p));
                }
            }
            "--mtp-patch" => {
                let p = next(&mut i);
                if !p.is_empty() {
                    opts.mtp_patch_path = Some(PathBuf::from(p));
                }
            }
            "--lora" => {
                let p = next(&mut i);
                if !p.is_empty() {
                    opts.lora_adapters.push(lora::LoraSpec {
                        path: PathBuf::from(p),
                        scale_override: None,
                    });
                }
            }
            "--lora-scaled" => {
                let v = next(&mut i);
                let nxt = args.get(i + 1).map(|s| s.as_str());
                match lora::parse_lora_scaled_args(&v, nxt) {
                    Ok((spec, consumed)) => {
                        if consumed {
                            i += 1;
                        }
                        opts.lora_adapters.push(spec);
                    }
                    Err(e) => {
                        eprintln!("ferrum: {}", e);
                        std::process::exit(2);
                    }
                }
            }
            "--spec-draft-p-min" | "--draft-p-min" => {
                opts.spec_draft_p_min = next(&mut i).parse().unwrap_or(0.5);
                opts.spec_p_min_explicit = true;
            }
            "--spec-draft-top-k" | "--draft-top-k" => {
                if let Ok(k) = next(&mut i).parse::<usize>() {
                    if k >= 1 {
                        opts.spec_draft_top_k = Some(k);
                    }
                }
            }
            "-ngld" | "--n-gpu-layers-draft" => {
                let _ = next(&mut i);
            }
            "--spec-draft-n-max" => {
                opts.spec_draft_n_max = next(&mut i).parse().unwrap_or(0);
                opts.spec_n_max_explicit = true;
            }
            "--auto" => auto = true,
            "--auto-dry-run" => { auto = true; auto_dry_run = true; }
            "--auto-candidate" => {
                let p = next(&mut i);
                if !p.is_empty() { auto_candidates.push(PathBuf::from(p)); }
            }
            "--flywheel-dir" => {
                let p = next(&mut i);
                if !p.is_empty() { flywheel_dir = Some(PathBuf::from(p)); }
            }
            "--flywheel-max-mb" => {
                flywheel_max_mb = next(&mut i).parse().unwrap_or(flywheel_max_mb).max(8);
            }
            "-p" | "--prompt" => prompt = next(&mut i),
            "-n" | "--n-predict" => max_tokens = next(&mut i).parse().unwrap_or(128),
            "--rows" => bench_rows = next(&mut i).parse().unwrap_or(2048),
            "--cols" => bench_cols = next(&mut i).parse().unwrap_or(2048),
            "--iters" => bench_iters = next(&mut i).parse().unwrap_or(20).max(1),
            "--qtype" => bench_qtype = parse_qtype(&next(&mut i)),
            _ => {}
        }
        i += 1;
    }

    if matches!(cmd, "serve" | "run")
        && (!opts.spec_type_explicit || opts.spec_type == SpecType::DraftDFlash)
    {
        opts.auto_discover_dflash = true;
    }

    if opts.auto_mtp {
        // Defer `SpecType::DraftMtp` / `spec_draft_n_max` fallback to `Model::load` so an explicit
        // `-md dflash-*.gguf` or auto-discovered sibling DFlash2 draft model takes precedence over
        // the 1-layer online MTP sidecar instead of being silently skipped.
        if opts.mtp_patch_path.is_none() {
            // Only the gate-passed incumbent recorded by the daemon is
            // auto-mounted at startup. Scanning for the newest gen_*.gguf
            // (the old behavior) resurrected untrained/rejected sidecars
            // after every restart, bypassing the promotion gate.
            if let Some(ref ad) = opts.auto_mtp_dir {
                if let Some(persisted) = auto_mtp_daemon::AutoMtpPersisted::load(ad) {
                    opts.mtp_patch_path = persisted.incumbent_path;
                }
            }
        }
    }

    let mut engine = HybridEngine::init_multi(
        backend_choice,
        device_spec,
        multi_gpu_mode,
        tensor_split,
        n_threads,
        gpu_ratio,
    );
    if let Some(ws) = tensor_split_weights {
        engine.stage_splits = ws;
        engine.explicit_tensor_split = true;
    }


    if auto && cmd != "bench" {
        // Hardware-aware recommendation; explicit CLI flags override the plan.
        let explicit = |names: &[&str]| args.iter().any(|a| names.contains(&a.as_str()));
        let mut cand_paths: Vec<PathBuf> = Vec::new();
        if !model_path.is_empty() {
            cand_paths.push(PathBuf::from(&model_path));
        }
        cand_paths.extend(auto_candidates.iter().cloned());
        let cands: Vec<auto_tune::ModelCandidate> = cand_paths
            .into_iter()
            .filter_map(auto_tune::candidate_from_path)
            .collect();
        let discovered_dflash = if opts.draft_model_path.is_none() && opts.auto_discover_dflash {
            cands
                .iter()
                .find_map(|c| Model::discover_dflash_draft_gguf(&c.path, None))
        } else {
            None
        };
        let draft_bytes = opts
            .draft_model_path
            .as_ref()
            .or(discovered_dflash.as_ref())
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);
        let hw = auto_tune::HardwareProfile::detect(&engine);
        match auto_tune::recommend(&hw, &cands, draft_bytes) {
            Some(plan) => {
                eprintln!("ferrum --auto recommendation:");
                for r in &plan.reasons {
                    eprintln!("  {r}");
                }
                if auto_dry_run {
                    println!(
                        "auto: model={} ctx={} slots={} kv={} draft={} n_max={} reserve_mb={} prefill={} ram_cache_mb={}",
                        cands[plan.candidate].path.display(), plan.ctx, plan.slots,
                        plan.kv.label(), plan.use_draft, plan.spec_n_max,
                        plan.vram_reserve_mb, plan.prefill.label(), plan.kv_ram_cache_mb
                    );
                    return;
                }
                if !explicit(&["-m", "--model"]) || !auto_candidates.is_empty() {
                    model_path = cands[plan.candidate].path.to_string_lossy().to_string();
                }
                if !explicit(&["-c", "--ctx-size"]) {
                    opts.n_ctx = plan.ctx;
                }
                if !explicit(&["-np", "--parallel"]) {
                    opts.n_slots = plan.slots;
                    opts.unified_kv = true;
                }
                if !explicit(&["-ctk", "--cache-type-k"]) {
                    opts.ctk = KvQuant::parse(plan.kv.applied_label());
                }
                if !explicit(&["-ctv", "--cache-type-v"]) {
                    opts.ctv = KvQuant::parse(plan.kv.applied_label());
                }
                if !explicit(&["--vram-reserve-mb"]) {
                    opts.vram_reserve_mb = plan.vram_reserve_mb;
                }
                if !explicit(&["--kv-ram-cache-mb"]) {
                    opts.kv_ram_cache_mb = plan.kv_ram_cache_mb;
                }
                if plan.use_draft {
                    if opts.draft_model_path.is_none() {
                        opts.draft_model_path = Model::discover_dflash_draft_gguf(
                            &PathBuf::from(&model_path),
                            None,
                        )
                        .or(discovered_dflash);
                    }
                    if !explicit(&["--spec-draft-n-max"]) {
                        opts.spec_draft_n_max = plan.spec_n_max;
                    }
                }
                std::env::set_var("FERRUM_PREFILL_PATH", plan.prefill.label());
            }
            None => {
                eprintln!("ferrum --auto: no GPU or no readable model candidate; keeping explicit/default options");
                if auto_dry_run {
                    return;
                }
            }
        }
    }

    match cmd {
        "bench" => {
            if hybrid_auto {
                engine.calibrate(bench_qtype);
            }
            let rb = bench_qtype.row_bytes(bench_cols);
            let bytes = bench_rows * rb;
            let cpu_gbps = benchmark_cpu_gemv_gbps(&engine.cpu, bench_qtype, bench_rows, bench_cols, bench_iters.min(8));
            println!("ferrum bench: qtype={} shape={}x{} ({:.2} MiB)", bench_qtype.name(), bench_rows, bench_cols, bytes as f64 / (1024.0 * 1024.0));
            println!("  backend: {}", engine.summary());
            println!("  CPU ({}t): {:.2} GB/s", engine.cpu.num_threads(), cpu_gbps);
            if let Some(gpu) = &engine.gpu {
                match gpu.benchmark_gbps(bench_qtype, bench_rows, bench_cols, bench_iters) {
                    Ok(gpu_gbps) => {
                        println!("  GPU0 ({}): {:.2} GB/s", gpu.kind_name(), gpu_gbps);
                        if let Some(gpu1) = &engine.gpu_peer {
                            if let Ok(gb1) = gpu1.benchmark_gbps(bench_qtype, bench_rows, bench_cols, bench_iters) {
                                println!("  GPU1 ({}): {:.2} GB/s", gpu1.kind_name(), gb1);
                            }
                            let weights = vec![0x33u8; bytes];
                            let x = vec![0.1f32; bench_cols];
                            let mut out = vec![0.0f32; bench_rows];
                            if let Ok(sh) = engine.upload_sharded_rows(bench_qtype, &weights, bench_cols, bench_rows) {
                                engine.linear_forward(bench_qtype, &weights, Some(&sh), bench_cols, bench_rows, &x, &mut out, None);
                                let t0 = Instant::now();
                                for _ in 0..bench_iters {
                                    engine.linear_forward(bench_qtype, &weights, Some(&sh), bench_cols, bench_rows, &x, &mut out, None);
                                }
                                let dt = t0.elapsed().as_secs_f64().max(1e-9);
                                let dual_gbps = (bytes as f64 * bench_iters as f64) / dt / 1e9;
                                engine.free_tensor_buf(sh);
                                println!(
                                    "  DUAL-GPU (2x row-split {:.2}/{:.2}): {:.2} GB/s",
                                    engine.peer_split,
                                    1.0 - engine.peer_split,
                                    dual_gbps
                                );
                            }
                        }
                        // Also measure true concurrent GPU+CPU row-split bandwidth
                        let weights = vec![0x33u8; bytes];
                        let x = vec![0.1f32; bench_cols];
                        let mut out = vec![0.0f32; bench_rows];
                        if let Ok(gbuf) = gpu.upload(&weights) {
                            let tb = crate::hybrid::GpuTensorBuf::Single(gbuf);
                            let ratio = gpu_ratio.unwrap_or(engine.gpu_ratio).clamp(0.5, 0.96);
                            // Warmup
                            engine.linear_forward(bench_qtype, &weights, Some(&tb), bench_cols, bench_rows, &x, &mut out, Some(ratio));
                            let t0 = Instant::now();
                            for _ in 0..bench_iters {
                                engine.linear_forward(bench_qtype, &weights, Some(&tb), bench_cols, bench_rows, &x, &mut out, Some(ratio));
                            }
                            let dt = t0.elapsed().as_secs_f64().max(1e-9);
                            let hyb_gbps = (bytes as f64 * bench_iters as f64) / dt / 1e9;
                            engine.free_tensor_buf(tb);
                            println!("  HYBRID (gpu_ratio={:.2}): {:.2} GB/s", ratio, hyb_gbps);
                        }
                    }
                    Err(e) => eprintln!("  GPU bench failed: {}", e),
                }
            }
            if !model_path.is_empty() {
                match Model::load(&model_path, engine, opts, alias) {
                    Ok(m) => {
                        let mut pool = m.new_kv_pool();
                        let (sid, _, _) = pool.acquire_slot(&[0, 1]).unwrap();
                        let t0 = Instant::now();
                        let _ = m.eval_tokens(&mut pool.slots[sid], &[0, 1, 2, 3]);
                        let pp_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        println!("  model={} arch={} gpu={} MiB cpu={} MiB pp(4 tok)={:.2} ms", m.model_alias, m.cfg.arch_str, m.gpu_bytes_uploaded / (1024 * 1024), m.cpu_bytes_resident / (1024 * 1024), pp_ms);
                    }
                    Err(e) => {
                        eprintln!("ferrum: model load error: {}", e);
                        std::process::exit(1);
                    }
                }
            }
        }
        "run" => {
            if model_path.is_empty() {
                eprintln!("ferrum run: -m <model.gguf> is required");
                std::process::exit(2);
            }
            if hybrid_auto {
                engine.calibrate(GgmlType::Q4K);
            }
            let model = match Model::load(&model_path, engine, opts, alias) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("ferrum: load error: {}", e);
                    std::process::exit(1);
                }
            };
            let mut pool = model.new_kv_pool();
            let ids = model.tok.encode(&prompt, model.tok.add_bos);
            let ids = if ids.is_empty() { vec![0] } else { ids };
            let (sid, reuse_n, _) = pool.acquire_slot(&ids).unwrap();
            model.sync_gpu_slot_after_acquire(&pool.slots[sid], reuse_n);
            let lang_policy = lang_guard::OutputLangPolicy::parse(&model.opts.output_lang, model.opts.output_lang_strict)
                .unwrap_or_default();
            let lang_c = lang_policy.resolve_for_request(&prompt, "", &prompt);
            let lang_mask = lang_c.as_ref().map(|c| model.vocab_lang.build_mask(c.allowed_scripts, &c.exempt_chars));
            let started_in_think_cli = prompt.contains("<think>") && !prompt.contains("</think>");
            if let Some(ref bm) = lang_mask {
                model.set_slot_vocab_mask(sid, Some(bm));
                model.set_slot_vocab_mask_active(sid, !started_in_think_cli);
            }
            let want_dflash = model.opts.spec_type == SpecType::DraftDFlash
                && model.has_gpu_dflash()
                && model.opts.spec_draft_n_max > 0;
            let want_mtp = !want_dflash
                && model.opts.spec_type == SpecType::DraftMtp
                && model.cfg.n_nextn_layers > 0
                && model.opts.spec_draft_n_max > 0;
            let want_auto_mtp = !want_dflash
                && !want_mtp
                && (model.has_dense_auto_mtp() || model.opts.auto_mtp)
                && model.cfg.n_experts == 0;
            if model.has_gpu_stream() {
                model.gpu_stream_reset_prof();
                let t0 = Instant::now();
                let (first_opt, _) = model.eval_tokens_prefill(&mut pool.slots[sid], &ids[reuse_n..], false, want_mtp);
                let pp_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut gen = 0usize;
                let mut dp_tot = 0usize;
                let mut da_tot = 0usize;
                let mut utf8_dec = crate::tokenizer::Utf8StreamDecoder::default();
                let mut guard_cli = crate::sampler::ThinkingGuard::new(
                    started_in_think_cli,
                    None,
                    model.tok.think_start_id,
                    model.tok.think_end_id,
                    Vec::new(),
                );
                let mut greedy_sp = SamplingParams::default();
                greedy_sp.temperature = 0.0;
                let mut cli_sampler = Sampler::new(42);
                let t1 = Instant::now();
                if let Some(mut cur_tok) = first_opt {
                    if !model.tok.is_stop(cur_tok) && gen < max_tokens {
                        guard_cli.observe(cur_tok);
                        if lang_mask.is_some() {
                            model.set_slot_vocab_mask_active(sid, !guard_cli.in_think);
                        }
                        print!("{}", utf8_dec.push_token(&model.tok, cur_tok));
                        gen += 1;
                        while gen < max_tokens && pool.slots[sid].n_past < pool.slots[sid].n_ctx {
                            greedy_sp.stop_spec_after_tok = if lang_mask.is_some() {
                                if guard_cli.in_think {
                                    guard_cli.think_end_id
                                } else {
                                    guard_cli.think_start_id
                                }
                            } else {
                                None
                            };
                            greedy_sp.stop_spec_after_tok_alt = if lang_mask.is_some() && (model.cfg.arch.is_muse_glimmer() || model.tok.eom_id.is_some()) {
                                model.tok.token_to_id.get("<|message|>").copied()
                            } else {
                                None
                            };
                            greedy_sp.stop_spec_on_partial_utf8 = lang_mask.is_some() && !guard_cli.in_think;
                            let step = if let (Some(ref c), true) = (&lang_c, !guard_cli.in_think && utf8_dec.has_pending()) {
                                let mut lg = model.forward_single_unmasked_with_spec_refresh(
                                    &mut pool.slots[sid],
                                    cur_tok,
                                    want_mtp,
                                    want_dflash,
                                    !guard_cli.in_think,
                                );
                                model.vocab_lang.apply_mid_utf8_cpu_mask(
                                    &model.tok,
                                    utf8_dec.pending_bytes(),
                                    c.allowed_scripts,
                                    &c.exempt_chars,
                                    &mut lg,
                                );
                                Ok((0, 0, vec![cli_sampler.sample(&mut lg, &ids, &greedy_sp)]))
                            } else if want_dflash {
                                model.gpu_dflash_step_with_sampler(
                                    &mut pool.slots[sid],
                                    cur_tok,
                                    model.opts.spec_draft_n_max,
                                    &mut cli_sampler,
                                    &ids,
                                    &greedy_sp,
                                )
                            } else if want_mtp {
                                model.gpu_mtp_step_with_sampler(
                                    &mut pool.slots[sid],
                                    cur_tok,
                                    model.opts.spec_draft_n_max,
                                    &mut cli_sampler,
                                    &ids,
                                    &greedy_sp,
                                )
                            } else if want_auto_mtp {
                                model.gpu_auto_mtp_step_with_sampler(
                                    &mut pool.slots[sid],
                                    cur_tok,
                                    model.opts.spec_draft_n_max,
                                    &mut cli_sampler,
                                    &ids,
                                    &greedy_sp,
                                )
                            } else if model.opts.spec_type == SpecType::Ngram && model.opts.spec_draft_n_max > 0 {
                                model.gpu_ngram_step_with_sampler(
                                    &mut pool.slots[sid],
                                    cur_tok,
                                    model.opts.spec_draft_n_max,
                                    &mut cli_sampler,
                                    &ids,
                                    &greedy_sp,
                                )
                            } else {
                                let (no, _) = model.eval_single_argmax(&mut pool.slots[sid], cur_tok);
                                Ok((0, 0, no.into_iter().collect()))
                            };
                            match step {
                                Ok((dp, da, toks)) => {
                                    dp_tot += dp;
                                    da_tot += da;
                                    let mut stop = false;
                                    for &tid in &toks {
                                        guard_cli.observe(tid);
                                        if lang_mask.is_some() {
                                            model.set_slot_vocab_mask_active(sid, !guard_cli.in_think);
                                        }
                                        if model.tok.is_stop(tid) || gen >= max_tokens {
                                            stop = true;
                                            break;
                                        }
                                        print!("{}", utf8_dec.push_token(&model.tok, tid));
                                        gen += 1;
                                        cur_tok = tid;
                                    }
                                    if stop || toks.is_empty() { break; }
                                }
                                Err(e) => {
                                    eprintln!("\nferrum run error: {}", e);
                                    break;
                                }
                            }
                        }
                    }
                }
                model.set_slot_vocab_mask_active(sid, false);
                if gen >= max_tokens {
                    utf8_dec.drop_incomplete_trailing_prefix();
                }
                print!("{}", utf8_dec.flush());
                let tg_ms = t1.elapsed().as_secs_f64() * 1000.0;
                println!();
                eprintln!(
                    "ferrum-run: pp={} tok {:.1} ms ({:.2} t/s) | tg={} tok {:.1} ms ({:.2} t/s) | mtp={}/{}",
                    ids.len(), pp_ms, ids.len() as f64 / (pp_ms / 1000.0).max(1e-6),
                    gen, tg_ms, gen as f64 / (tg_ms / 1000.0).max(1e-6),
                    da_tot, dp_tot
                );
                model.gpu_stream_print_prof("cli-run");
            } else {
                let mut logits = model.eval_tokens(&mut pool.slots[sid], &ids);
                let mut sampler = Sampler::new(42);
                let mut sp = SamplingParams::default();
                sp.max_tokens = max_tokens;
                let mut history = ids;
                let mut utf8_dec = crate::tokenizer::Utf8StreamDecoder::default();
                let mut guard_cli = crate::sampler::ThinkingGuard::new(
                    started_in_think_cli,
                    None,
                    model.tok.think_start_id,
                    model.tok.think_end_id,
                    Vec::new(),
                );
                let mut gen_cpu = 0usize;
                for _ in 0..max_tokens {
                    if !guard_cli.in_think {
                        if let (Some(ref c), Some(ref bm)) = (&lang_c, &lang_mask) {
                            if utf8_dec.has_pending() {
                                model.vocab_lang.apply_mid_utf8_cpu_mask(
                                    &model.tok,
                                    utf8_dec.pending_bytes(),
                                    c.allowed_scripts,
                                    &c.exempt_chars,
                                    &mut logits,
                                );
                            } else {
                                lang_guard::VocabLangTable::apply_bitmask_to_logits(bm, &mut logits);
                            }
                        }
                    }
                    let next = sampler.sample(&mut logits, &history, &sp);
                    guard_cli.observe(next);
                    if model.tok.is_stop(next) {
                        break;
                    }
                    print!("{}", utf8_dec.push_token(&model.tok, next));
                    history.push(next);
                    gen_cpu += 1;
                    logits = model.eval_tokens(&mut pool.slots[sid], &[next]);
                }
                model.set_slot_vocab_mask_active(sid, false);
                if gen_cpu >= max_tokens {
                    utf8_dec.drop_incomplete_trailing_prefix();
                }
                print!("{}", utf8_dec.flush());
                println!();
            }
        }
        _ => {
            if model_path.is_empty() {
                eprintln!("ferrum serve: -m <model.gguf> is required");
                std::process::exit(2);
            }
            if hybrid_auto {
                engine.calibrate(GgmlType::Q4K);
            }
            let model = match Model::load(&model_path, engine, opts, alias) {
                Ok(m) => Arc::new(m),
                Err(e) => {
                    eprintln!("ferrum: load error: {}", e);
                    std::process::exit(1);
                }
            };
            eprintln!(
                "ferrum loaded {} (arch={}, gpu={} tensors / {:.1} MiB, cpu={} tensors / {:.1} MiB)",
                model.model_alias,
                model.cfg.arch_str,
                model.n_gpu_tensors,
                model.gpu_bytes_uploaded as f64 / (1024.0 * 1024.0),
                model.n_cpu_tensors,
                model.cpu_bytes_resident as f64 / (1024.0 * 1024.0)
            );
            if api_key.is_none() {
                if let Some(ref kf) = api_key_file {
                    match std::fs::read_to_string(kf) {
                        Ok(txt) => {
                            let k = txt.trim().to_string();
                            if !k.is_empty() {
                                api_key = Some(k);
                            }
                        }
                        Err(e) => {
                            eprintln!("ferrum: failed reading --api-key-file {}: {}", kf.display(), e);
                            std::process::exit(1);
                        }
                    }
                } else if let Ok(ek) = std::env::var("FERRUM_API_KEY") {
                    if !ek.trim().is_empty() {
                        api_key = Some(ek.trim().to_string());
                    }
                }
            }
            let mut srv_state = ServerState::new_with_options(
                Arc::clone(&model),
                api_key,
                no_agent,
                agent_cfg_dir,
            );
            srv_state.configure_elastic_slots(auto_slots, max_slots_cfg);
            srv_state.configure_request_queue(queue_timeout_ms, max_queue_waiters);
            if let Some(ref fdir) = flywheel_dir {
                std::env::set_var("FERRUM_FLYWHEEL_DIR", fdir);
                let fw_cfg = flywheel::FlywheelConfig {
                    dir: fdir.clone(),
                    max_mb: flywheel_max_mb,
                    vocab_size: model.cfg.vocab_size,
                };
                match flywheel::FlywheelCollector::start(fw_cfg) {
                    Ok(fw) => {
                        eprintln!(
                            "ferrum flywheel enabled (dir={}, max_mb={})",
                            fdir.display(),
                            flywheel_max_mb
                        );
                        srv_state = srv_state.with_flywheel(fw);
                    }
                    Err(e) => eprintln!("ferrum flywheel disabled ({})", e),
                }
            }
            let state = Arc::new(srv_state);
            if let Err(e) = serve(state, &host, port) {
                eprintln!("ferrum: {}", e);
                std::process::exit(1);
            }
        }
    }
}
