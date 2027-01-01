//! Native zero-crate DFlash-2 on-policy trajectory extractor & head exporter:
//! `ferrum dflash-extract -m <target.gguf> -md <draft.gguf> [--export-head <head.bin>] [--prompts <in.jsonl> --out <shard.dfbin>]`

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::chat::{format_chat_prompt, json};
use crate::gguf::GgufModelFile;
use crate::hybrid::{BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode};
use crate::kv_cache::KvQuant;
use crate::model::{LoadOptions, Model, SpecType};
use crate::quant::f32_to_f16;
use crate::sampler::{Sampler, SamplingParams};

const HEAD_MAGIC: &[u8; 4] = b"FRMH";
const SHARD_MAGIC: &[u8; 4] = b"FRMD";
const TOP_K_EXTRACT: usize = 32;
const PROMPT_FC_CHUNK: usize = 64;
const RESP_TOPK_CHUNK: usize = 16;

fn write_u16_le(w: &mut impl Write, v: u16) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u32_le(w: &mut impl Write, v: u32) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u64_le(w: &mut impl Write, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

pub fn export_head_bundle(model_path: &Path, out_path: &Path) -> Result<(), String> {
    let gguf = GgufModelFile::open(model_path)?;
    let emb_ti = gguf
        .tensors
        .get("token_embd.weight")
        .ok_or("missing token_embd.weight in target GGUF")?;
    let out_ti = gguf
        .tensors
        .get("output.weight")
        .or_else(|| gguf.tensors.get("token_embd.weight"))
        .ok_or("missing output.weight in target GGUF")?;
    let n_embd = emb_ti.cols() as u32;
    let vocab = emb_ti.rows() as u32;
    let emb_bytes = gguf.tensor_bytes(emb_ti);
    let out_bytes = gguf.tensor_bytes(out_ti);
    if let Some(par) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(par).map_err(|e| format!("create_dir_all failed: {}", e))?;
    }
    let f = File::create(out_path).map_err(|e| format!("create {}: {}", out_path.display(), e))?;
    let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
    let io_err = |e: std::io::Error| format!("write {}: {}", out_path.display(), e);
    w.write_all(HEAD_MAGIC).map_err(io_err)?;
    write_u32_le(&mut w, 1).map_err(io_err)?;
    write_u32_le(&mut w, n_embd).map_err(io_err)?;
    write_u32_le(&mut w, vocab).map_err(io_err)?;
    write_u32_le(&mut w, emb_ti.qtype as u32).map_err(io_err)?;
    write_u64_le(&mut w, emb_bytes.len() as u64).map_err(io_err)?;
    write_u32_le(&mut w, out_ti.qtype as u32).map_err(io_err)?;
    write_u64_le(&mut w, out_bytes.len() as u64).map_err(io_err)?;
    w.write_all(emb_bytes).map_err(io_err)?;
    w.write_all(out_bytes).map_err(io_err)?;
    w.flush().map_err(io_err)?;
    eprintln!(
        "ferrum-dflash-extract: exported head bundle {} (n_embd={}, vocab={}, emb_qt={} {}B, out_qt={} {}B)",
        out_path.display(),
        n_embd,
        vocab,
        emb_ti.qtype as u32,
        emb_bytes.len(),
        out_ti.qtype as u32,
        out_bytes.len(),
    );
    Ok(())
}

pub fn write_shard_header(w: &mut impl Write, n_embd: usize, top_k: usize, vocab: usize) -> std::io::Result<()> {
    w.write_all(SHARD_MAGIC)?;
    write_u32_le(w, 1)?;
    write_u32_le(w, n_embd as u32)?;
    write_u32_le(w, top_k as u32)?;
    write_u32_le(w, vocab as u32)?;
    Ok(())
}

pub fn write_shard_record(
    w: &mut impl Write,
    tokens: &[u32],
    resp_start: usize,
    fc_out_f32: &[f32],
    top_k_rows: &[Vec<(u32, f32)>],
    n_embd: usize,
    top_k: usize,
) -> std::io::Result<()> {
    let seq_len = tokens.len().saturating_sub(1);
    let n_resp = seq_len.saturating_sub(resp_start);
    debug_assert_eq!(fc_out_f32.len(), seq_len * n_embd);
    debug_assert_eq!(top_k_rows.len(), n_resp);
    write_u32_le(w, seq_len as u32)?;
    write_u32_le(w, resp_start as u32)?;
    for &t in tokens {
        write_u32_le(w, t)?;
    }
    let mut buf16 = Vec::with_capacity(n_embd * 2);
    for row in fc_out_f32.chunks_exact(n_embd) {
        buf16.clear();
        for &v in row {
            buf16.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        w.write_all(&buf16)?;
    }
    for row in top_k_rows {
        for k in 0..top_k {
            let id = row.get(k).map(|x| x.0).unwrap_or(0);
            write_u32_le(w, id)?;
        }
    }
    for row in top_k_rows {
        for k in 0..top_k {
            let val = row.get(k).map(|x| x.1).unwrap_or(-1e4);
            write_u16_le(w, f32_to_f16(val))?;
        }
    }
    Ok(())
}

fn parse_prompt_messages(v: &json::Val) -> Vec<json::Val> {
    if let Some(arr) = v.get("messages").and_then(|x| x.as_arr()) {
        return arr.to_vec();
    }
    let mut msgs = Vec::new();
    if let Some(sys) = v.get("system").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
        let mut m = BTreeMap::new();
        m.insert("role".to_string(), json::Val::Str("system".to_string()));
        m.insert("content".to_string(), json::Val::Str(sys.to_string()));
        msgs.push(json::Val::Obj(m));
    }
    let p = v.get("prompt").and_then(|x| x.as_str()).unwrap_or("");
    let mut um = BTreeMap::new();
    um.insert("role".to_string(), json::Val::Str("user".to_string()));
    um.insert("content".to_string(), json::Val::Str(p.to_string()));
    msgs.push(json::Val::Obj(um));
    msgs
}

pub(crate) fn parse_extract_gpu_flags(args: &[String]) -> (BackendChoice, DeviceSpec, MultiGpuMode) {
    let mut backend_choice = BackendChoice::Auto;
    let mut device_spec = DeviceSpec::Auto;
    let mut multi_gpu_mode = MultiGpuMode::Auto;
    let mut i = 0usize;
    while i < args.len() {
        let next = |idx: &mut usize| -> Option<String> {
            *idx += 1;
            args.get(*idx).cloned()
        };
        match args[i].as_str() {
            "--backend" => {
                if let Some(s) = next(&mut i) {
                    backend_choice = BackendChoice::parse(&s);
                }
            }
            "--device" | "--devices" => {
                if let Some(s) = next(&mut i) {
                    if let Some(spec) = DeviceSpec::parse(&s) {
                        device_spec = spec;
                    }
                }
            }
            "--multi-gpu" => {
                if let Some(s) = next(&mut i) {
                    multi_gpu_mode = MultiGpuMode::parse(&s);
                }
            }
            "--tp" => {
                multi_gpu_mode = MultiGpuMode::Tp;
            }
            "-m"
            | "--model"
            | "-md"
            | "--model-draft"
            | "--prompts"
            | "--out"
            | "--export-head"
            | "--max-seq-len"
            | "-c"
            | "--ctx-size"
            | "--vram-reserve-mb"
            | "--spec-draft-n-max"
            | "--spec-draft-p-min"
            | "--top-k"
            | "--seed"
            | "-ctk"
            | "--cache-type-k"
            | "-ctv"
            | "--cache-type-v" => {
                let _ = next(&mut i);
            }
            _ => {}
        }
        i += 1;
    }
    (backend_choice, device_spec, multi_gpu_mode)
}

pub fn run_cli(args: &[String]) -> i32 {
    let mut model_path: Option<PathBuf> = None;
    let mut draft_path: Option<PathBuf> = None;
    let mut prompts_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut export_head_path: Option<PathBuf> = None;
    let mut max_seq_len = 1024usize;
    let mut n_ctx = 4096usize;
    let mut vram_reserve_mb = 1280u64;
    let mut n_max_draft = 7usize;
    let mut p_min_draft = 0.0f32;
    let mut top_k = TOP_K_EXTRACT;
    let (backend_choice, device_spec, multi_gpu_mode) = parse_extract_gpu_flags(args);
    let mut ctk = KvQuant::Q4Rot;
    let mut ctv = KvQuant::Q4Rot;
    let mut seed_base = 20261229u64;

    let mut i = 0usize;
    while i < args.len() {
        let next = |idx: &mut usize| -> Option<String> {
            *idx += 1;
            args.get(*idx).cloned()
        };
        match args[i].as_str() {
            "-m" | "--model" => model_path = next(&mut i).map(PathBuf::from),
            "-md" | "--model-draft" => draft_path = next(&mut i).map(PathBuf::from),
            "--prompts" => prompts_path = next(&mut i).map(PathBuf::from),
            "--out" => out_path = next(&mut i).map(PathBuf::from),
            "--export-head" => export_head_path = next(&mut i).map(PathBuf::from),
            "--max-seq-len" => {
                if let Some(s) = next(&mut i) { max_seq_len = s.parse().unwrap_or(max_seq_len); }
            }
            "-c" | "--ctx-size" => {
                if let Some(s) = next(&mut i) { n_ctx = s.parse().unwrap_or(n_ctx); }
            }
            "--vram-reserve-mb" => {
                if let Some(s) = next(&mut i) { vram_reserve_mb = s.parse().unwrap_or(vram_reserve_mb); }
            }
            "--spec-draft-n-max" => {
                if let Some(s) = next(&mut i) { n_max_draft = s.parse().unwrap_or(n_max_draft); }
            }
            "--spec-draft-p-min" => {
                if let Some(s) = next(&mut i) { p_min_draft = s.parse().unwrap_or(p_min_draft); }
            }
            "--top-k" => {
                if let Some(s) = next(&mut i) { top_k = s.parse::<usize>().unwrap_or(top_k).clamp(1, 64); }
            }
            "--seed" => {
                if let Some(s) = next(&mut i) { seed_base = s.parse().unwrap_or(seed_base); }
            }
            "--backend" | "--device" | "--devices" | "--multi-gpu" => {
                let _ = next(&mut i);
            }
            "--tp" => {}
            "-ctk" | "--cache-type-k" => {
                if let Some(s) = next(&mut i) { ctk = KvQuant::parse(&s); }
            }
            "-ctv" | "--cache-type-v" => {
                if let Some(s) = next(&mut i) { ctv = KvQuant::parse(&s); }
            }
            _ => {}
        }
        i += 1;
    }

    let Some(mpath) = model_path else {
        eprintln!("usage: ferrum dflash-extract -m <target.gguf> [-md <draft.gguf>] [--tp|--multi-gpu <auto|tp|off>] [--devices <0,1>] [--export-head <head.bin>] [--prompts <in.jsonl> --out <shard.dfbin>]");
        return 2;
    };

    if let Some(ref hp) = export_head_path {
        if let Err(e) = export_head_bundle(&mpath, hp) {
            eprintln!("ferrum-dflash-extract: export-head error: {}", e);
            return 1;
        }
        if prompts_path.is_none() {
            return 0;
        }
    }

    let (Some(dpath), Some(ppath), Some(opath)) = (draft_path, prompts_path, out_path) else {
        eprintln!("ferrum-dflash-extract: -md, --prompts, and --out are required for extraction");
        return 2;
    };

    let engine = HybridEngine::init_multi(backend_choice, device_spec, multi_gpu_mode, None, crate::os::cpu_threads(), None);
    let mut opts = LoadOptions::default();
    opts.n_slots = 1;
    opts.n_ctx = n_ctx.max(max_seq_len + 64);
    opts.unified_kv = true;
    opts.ctk = ctk;
    opts.ctv = ctv;
    opts.vram_reserve_mb = vram_reserve_mb;
    opts.draft_model_path = Some(dpath);
    opts.spec_type = SpecType::DraftDFlash;
    opts.spec_draft_n_max = n_max_draft;
    opts.spec_n_max_explicit = true;
    opts.spec_draft_p_min = p_min_draft;
    opts.spec_p_min_explicit = true;
    let model = match Model::load(&mpath, engine, opts, None) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("ferrum-dflash-extract: load error: {}", e);
            return 1;
        }
    };
    if !model.has_gpu_dflash() {
        eprintln!("ferrum-dflash-extract: DFlash2 drafter failed to attach");
        return 1;
    }

    let pf = match File::open(&ppath) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("ferrum-dflash-extract: open {}: {}", ppath.display(), e);
            return 1;
        }
    };
    if let Some(par) = opath.parent().filter(|p| !p.as_os_str().is_empty()) {
        let _ = std::fs::create_dir_all(par);
    }
    let of = match File::create(&opath) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("ferrum-dflash-extract: create {}: {}", opath.display(), e);
            return 1;
        }
    };
    let mut w = BufWriter::with_capacity(8 * 1024 * 1024, of);
    let d = model.cfg.n_embd;
    if let Err(e) = write_shard_header(&mut w, d, top_k, model.cfg.vocab_size) {
        eprintln!("ferrum-dflash-extract: write header failed: {}", e);
        return 1;
    }

    let mut pool = model.new_kv_pool();
    let has_im = model.tok.token_to_id.contains_key("<|im_start|>");
    let has_l3 = model.tok.token_to_id.contains_key("<|start_header_id|>");
    let eos_id = model.tok.eos_id;
    let eom_id = model.tok.eom_id;
    let t_all = Instant::now();
    let mut n_ok = 0usize;
    let mut n_skip = 0usize;
    let mut tot_gen_toks = 0usize;
    let mut tot_seq_toks = 0usize;
    let mut tot_gen_s = 0.0f64;

    for (line_idx, line_res) in BufReader::new(pf).lines().enumerate() {
        let Ok(line) = line_res else { continue };
        let tr = line.trim();
        if tr.is_empty() {
            continue;
        }
        let v = match json::parse(tr) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("ferrum-dflash-extract: line {} JSON err: {}", line_idx + 1, e);
                n_skip += 1;
                continue;
            }
        };
        let id_str = v.get("id").and_then(|x| x.as_str()).unwrap_or("seq");
        let max_new = v.get("max_tokens").and_then(|x| x.as_usize()).unwrap_or(272).max(16);
        let temp = v.get("temp").and_then(|x| x.as_f64()).unwrap_or(0.0) as f32;
        let thinking = v.get("thinking").and_then(|x| x.as_bool()).unwrap_or(true);
        let tools_owned: Option<Vec<json::Val>> = v
            .get("tools_json")
            .and_then(|x| x.as_str())
            .and_then(|s| json::parse(s).ok())
            .and_then(|x| x.as_arr().map(|a| a.to_vec()))
            .or_else(|| v.get("tools").and_then(|x| x.as_arr().map(|a| a.to_vec())));
        let msgs = parse_prompt_messages(&v);
        let (rendered, _started_in_think) = format_chat_prompt(
            &model.cfg.arch_str,
            has_im,
            has_l3,
            &msgs,
            tools_owned.as_deref(),
            Some(thinking),
            if thinking { Some("medium") } else { Some("off") },
            true,
        );
        let mut prompt_ids = model.tok.encode(&rendered, model.tok.add_bos);
        let max_prompt = max_seq_len.saturating_sub(max_new).max(32);
        if prompt_ids.len() > max_prompt {
            let keep_head = max_prompt / 3;
            let keep_tail = max_prompt - keep_head;
            let tail_start = prompt_ids.len() - keep_tail;
            let mut trimmed = Vec::with_capacity(max_prompt);
            trimmed.extend_from_slice(&prompt_ids[..keep_head]);
            trimmed.extend_from_slice(&prompt_ids[tail_start..]);
            prompt_ids = trimmed;
        }
        if prompt_ids.len() < 2 {
            n_skip += 1;
            continue;
        }

        // Phase A: Fast on-policy speculative generation
        let t_gen = Instant::now();
        let params = SamplingParams {
            temperature: temp,
            top_p: if temp > 0.0 { 0.95 } else { 1.0 },
            top_k: if temp > 0.0 { 64 } else { 0 },
            seed: seed_base.wrapping_add((line_idx as u64).wrapping_mul(1000003)),
            max_tokens: max_new,
            ..SamplingParams::default()
        };
        let mut sampler = Sampler::new(params.seed);
        let slot = &mut pool.slots[0];
        slot.busy = true;
        slot.n_past = 0;
        slot.tokens.clear();
        slot.ple_token_hist.clear();
        slot.mtp_accept_ema = 0.0;
        model.notify_slot_acquired(0, 0);
        model.reset_dflash_slot(0);

        let (first_tok_opt, _, _) = model.eval_tokens_prefill_with_params(slot, &prompt_ids, Some(&params), false, false);
        let Some(mut cur_tok) = first_tok_opt else {
            eprintln!("ferrum-dflash-extract: prefill failed on {}", id_str);
            n_skip += 1;
            continue;
        };
        let mut gen_ids = Vec::with_capacity(max_new);
        let mut history = prompt_ids.clone();
        let mut eom_seen = 0usize;
        let is_stop = |t: u32, eom_cnt: &mut usize, has_tools: bool| -> bool {
            if t == eos_id || t == 200001 {
                return true;
            }
            if Some(t) == eom_id || t == 200008 {
                *eom_cnt += 1;
                if !thinking || *eom_cnt >= 2 || (has_tools && *eom_cnt >= 2) {
                    return true;
                }
            }
            false
        };
        let has_tools = tools_owned.as_ref().map(|a| !a.is_empty()).unwrap_or(false);
        gen_ids.push(cur_tok);
        history.push(cur_tok);
        let mut stopped = is_stop(cur_tok, &mut eom_seen, has_tools);
        while !stopped && gen_ids.len() < max_new && slot.n_past + 1 < slot.n_ctx {
            match model.gpu_dflash_step_with_sampler(slot, cur_tok, n_max_draft, &mut sampler, &history, &params) {
                Ok((_, _, emitted)) => {
                    if emitted.is_empty() {
                        break;
                    }
                    for tid in emitted {
                        gen_ids.push(tid);
                        history.push(tid);
                        cur_tok = tid;
                        if is_stop(tid, &mut eom_seen, has_tools) || gen_ids.len() >= max_new {
                            stopped = true;
                            break;
                        }
                    }
                }
                Err(e) => {
                    eprintln!("ferrum-dflash-extract: decode err on {}: {}", id_str, e);
                    break;
                }
            }
        }
        let dt_gen = t_gen.elapsed().as_secs_f64();
        if gen_ids.len() < 16 {
            n_skip += 1;
            continue;
        }

        // Phase B: Exact teacher fc_out[0..S_eff] + Top-K logits[resp_start..S_eff]
        let mut full_tokens = Vec::with_capacity(prompt_ids.len() + gen_ids.len());
        full_tokens.extend_from_slice(&prompt_ids);
        full_tokens.extend_from_slice(&gen_ids);
        let s_eff = full_tokens.len() - 1;
        let resp_start = prompt_ids.len() - 1;

        slot.n_past = 0;
        slot.tokens.clear();
        slot.ple_token_hist.clear();
        model.notify_slot_acquired(0, 0);

        let mut fc_all = Vec::with_capacity(s_eff * d);
        let mut topk_all: Vec<Vec<(u32, f32)>> = Vec::with_capacity(s_eff - resp_start);
        let mut ok_extract = true;

        let mut off = 0usize;
        while off < resp_start {
            let chunk = (resp_start - off).min(PROMPT_FC_CHUNK);
            match model.extract_teacher_chunk_fc_and_topk(slot, &full_tokens[off..off + chunk], 0) {
                Ok((fc, _)) => fc_all.extend_from_slice(&fc),
                Err(e) => {
                    eprintln!("ferrum-dflash-extract: prompt tap err on {}: {}", id_str, e);
                    ok_extract = false;
                    break;
                }
            }
            off += chunk;
        }
        if ok_extract {
            let mut off_r = resp_start;
            while off_r < s_eff {
                let chunk = (s_eff - off_r).min(RESP_TOPK_CHUNK);
                match model.extract_teacher_chunk_fc_and_topk(slot, &full_tokens[off_r..off_r + chunk], top_k) {
                    Ok((fc, tk)) => {
                        fc_all.extend_from_slice(&fc);
                        topk_all.extend(tk);
                    }
                    Err(e) => {
                        eprintln!("ferrum-dflash-extract: resp tap/topk err on {}: {}", id_str, e);
                        ok_extract = false;
                        break;
                    }
                }
                off_r += chunk;
            }
        }
        if !ok_extract || fc_all.len() != s_eff * d || topk_all.len() != s_eff - resp_start {
            n_skip += 1;
            continue;
        }

        if let Err(e) = write_shard_record(&mut w, &full_tokens, resp_start, &fc_all, &topk_all, d, top_k) {
            eprintln!("ferrum-dflash-extract: write record err: {}", e);
            return 1;
        }
        n_ok += 1;
        tot_gen_toks += gen_ids.len();
        tot_seq_toks += s_eff;
        tot_gen_s += dt_gen;
        if n_ok % 10 == 0 || n_ok == 1 {
            eprintln!(
                "ferrum-dflash-extract: [{}/skip={}] id={} p={} g={} tps={:.1} elapsed={:.1}s",
                n_ok,
                n_skip,
                id_str,
                prompt_ids.len(),
                gen_ids.len(),
                gen_ids.len() as f64 / dt_gen.max(1e-3),
                t_all.elapsed().as_secs_f64(),
            );
        }
    }
    if let Err(e) = w.flush() {
        eprintln!("ferrum-dflash-extract: flush err: {}", e);
        return 1;
    }
    eprintln!(
        "ferrum-dflash-extract: DONE ok={} skip={} gen_toks={} seq_toks={} avg_gen_tps={:.1} total_s={:.1} out={}",
        n_ok,
        n_skip,
        tot_gen_toks,
        tot_seq_toks,
        tot_gen_toks as f64 / tot_gen_s.max(1e-3),
        t_all.elapsed().as_secs_f64(),
        opath.display(),
    );
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f16_to_f32;

    #[test]
    fn shard_header_and_record_roundtrip() {
        let mut buf = Vec::new();
        let d = 4usize;
        let k = 2usize;
        let vocab = 100usize;
        write_shard_header(&mut buf, d, k, vocab).unwrap();
        let tokens = vec![10u32, 11, 12, 13, 14];
        let resp_start = 2usize;
        let fc: Vec<f32> = (0..(4 * d)).map(|i| (i as f32) * 0.25 - 1.5).collect();
        let tk = vec![vec![(13u32, 4.5f32), (12u32, 1.0f32)], vec![(14u32, 6.0f32), (10u32, -0.5f32)]];
        write_shard_record(&mut buf, &tokens, resp_start, &fc, &tk, d, k).unwrap();

        assert_eq!(&buf[0..4], b"FRMD");
        let r_u32 = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        let r_u16 = |o: usize| u16::from_le_bytes(buf[o..o + 2].try_into().unwrap());
        assert_eq!(r_u32(4), 1);
        assert_eq!(r_u32(8), d as u32);
        assert_eq!(r_u32(12), k as u32);
        assert_eq!(r_u32(16), vocab as u32);
        assert_eq!(r_u32(20), 4); // seq_len
        assert_eq!(r_u32(24), 2); // resp_start
        for (idx, &exp) in tokens.iter().enumerate() {
            assert_eq!(r_u32(28 + idx * 4), exp);
        }
        let fc_off = 28 + tokens.len() * 4;
        for (idx, &exp) in fc.iter().enumerate() {
            let got = f16_to_f32(r_u16(fc_off + idx * 2));
            assert!((got - exp).abs() < 1e-2, "fc[{}]: {} != {}", idx, got, exp);
        }
        let id_off = fc_off + fc.len() * 2;
        assert_eq!(r_u32(id_off), 13);
        assert_eq!(r_u32(id_off + 4), 12);
        assert_eq!(r_u32(id_off + 8), 14);
        assert_eq!(r_u32(id_off + 12), 10);
        let lg_off = id_off + 16;
        assert!((f16_to_f32(r_u16(lg_off)) - 4.5).abs() < 1e-2);
        assert!((f16_to_f32(r_u16(lg_off + 6)) - (-0.5)).abs() < 1e-2);
    }

    #[test]
    fn phase8_s0_dflash_extract_tp_and_multi_gpu_flag_parsing() {
        let mk = |xs: &[&str]| -> Vec<String> { xs.iter().map(|s| s.to_string()).collect() };

        let (_, dev_def, mg_def) = parse_extract_gpu_flags(&mk(&["-m", "a.gguf", "-md", "d.gguf"]));
        assert!(matches!(dev_def, DeviceSpec::Auto));
        assert!(matches!(mg_def, MultiGpuMode::Auto));

        let (_, dev_tp, mg_tp) = parse_extract_gpu_flags(&mk(&["-m", "a.gguf", "--tp", "--devices", "0,1"]));
        assert!(matches!(dev_tp, DeviceSpec::Pair(0, 1)));
        assert!(matches!(mg_tp, MultiGpuMode::Tp));

        let (_, _, mg_off) = parse_extract_gpu_flags(&mk(&["--multi-gpu", "off", "-m", "a.gguf"]));
        assert!(matches!(mg_off, MultiGpuMode::Off));

        // Ensure `--out --tp` treats `--tp` as the path argument to `--out` rather than flipping `--tp`.
        let (_, _, mg_arg_val) = parse_extract_gpu_flags(&mk(&["--multi-gpu", "off", "--out", "--tp"]));
        assert!(matches!(mg_arg_val, MultiGpuMode::Off));
    }
}
