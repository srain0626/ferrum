//! 4-Tier Resource Planner, NVMe `mmap` Circular Replay Ring (`FRMT` v1), and
//! 3-Tier KV Cache (`VRAM <-> RAM <-> NVMe SSD`) Swapper (zero external crates).
//!
//! Enforces strict OS headroom guards so background learning and persistent replay
//! never trigger OS swapping or exhaust disk space:
//! - Host RAM floor: `min(ram_total / 4, 8 GiB)` reserved free for OS & GGUF mmap.
//! - NVMe SSD floor: `8 GiB` (`DISK_FREE_WATERMARK_BYTES`) strictly preserved free.
//! - CPU core guard: `busy_slots > 0` caps background threads to `25-33%` cores.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::chat::json;
use crate::os::{disk_free_bytes, pread_exact, pwrite_all, system_ram_bytes, MmapFile};
use crate::quant::{dequantize_row, f32_to_f16, f16_to_f32, quantize_f32_to_q8_0, BlockQ8_0, GgmlType};
use crate::ram_cache::{RamEntry, RAM_CACHE_MIN_PREFIX};

pub const FRMT_MAGIC: &[u8; 4] = b"FRMT";
pub const FRMT_VERSION: u32 = 1;
pub const FRMT_HEADER_BYTES: usize = 64;
pub const FRMT_TOP_K: usize = 32;
pub const FRMT_N_TAPS: usize = 3;

/// Hard minimum free disk space left untouched on the target filesystem (`8 GiB`).
pub const DISK_FREE_WATERMARK_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Maximum host RAM safety floor reserved for OS + GGUF mmap page cache (`8 GiB`).
pub const RAM_SAFETY_FLOOR_MAX_BYTES: u64 = 8 * 1024 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct TieredBudgetPlanner {
    pub ram_total_bytes: u64,
    pub ram_avail_bytes: u64,
    pub disk_avail_bytes: Option<u64>,
    pub cpu_cores: usize,
    pub optimizer_ram_bytes: usize,
    pub hot_shard_ram_bytes: usize,
    pub kv_ram_bytes: usize,
    pub ssd_ring_bytes: u64,
    pub ssd_kv_bytes: u64,
}

impl TieredBudgetPlanner {
    pub fn detect(
        work_dir: &Path,
        est_optimizer_bytes: usize,
        req_ring_mb: Option<usize>,
        req_kv_ssd_mb: Option<usize>,
    ) -> Self {
        let (ram_total, ram_avail) = system_ram_bytes();
        let disk_avail = disk_free_bytes(work_dir);
        let cpu_cores = crate::os::cpu_threads();
        Self::from_metrics(
            ram_total,
            ram_avail,
            disk_avail,
            cpu_cores,
            est_optimizer_bytes,
            req_ring_mb,
            req_kv_ssd_mb,
        )
    }

    pub fn from_metrics(
        ram_total_bytes: u64,
        ram_avail_bytes: u64,
        disk_avail_bytes: Option<u64>,
        cpu_cores: usize,
        est_optimizer_bytes: usize,
        req_ring_mb: Option<usize>,
        req_kv_ssd_mb: Option<usize>,
    ) -> Self {
        let ram_floor = (ram_total_bytes / 4).min(RAM_SAFETY_FLOOR_MAX_BYTES);
        let safe_ram = ram_avail_bytes.saturating_sub(ram_floor) as usize;
        let optimizer_ram_bytes = est_optimizer_bytes.min(safe_ram);
        let rem_ram = safe_ram.saturating_sub(optimizer_ram_bytes);
        let hot_shard_ram_bytes = (rem_ram / 2).min(4 * 1024 * 1024 * 1024);
        let kv_ram_bytes = (rem_ram.saturating_sub(hot_shard_ram_bytes)).min(12 * 1024 * 1024 * 1024);

        let safe_disk = disk_avail_bytes
            .unwrap_or(0)
            .saturating_sub(DISK_FREE_WATERMARK_BYTES);
        let ssd_ring_bytes = if let Some(mb) = req_ring_mb {
            ((mb as u64).saturating_mul(1024 * 1024)).min(safe_disk.saturating_mul(3) / 4)
        } else if safe_disk < 64 * 1024 * 1024 {
            0
        } else if safe_disk <= 8 * 1024 * 1024 * 1024 {
            safe_disk.min(2 * 1024 * 1024 * 1024)
        } else {
            (safe_disk / 2).min(8 * 1024 * 1024 * 1024)
        };
        let rem_disk = safe_disk.saturating_sub(ssd_ring_bytes);
        let ssd_kv_bytes = if let Some(mb) = req_kv_ssd_mb {
            ((mb as u64).saturating_mul(1024 * 1024)).min(rem_disk)
        } else {
            rem_disk.min(2 * 1024 * 1024 * 1024)
        };

        Self {
            ram_total_bytes,
            ram_avail_bytes,
            disk_avail_bytes,
            cpu_cores: cpu_cores.max(1),
            optimizer_ram_bytes,
            hot_shard_ram_bytes,
            kv_ram_bytes,
            ssd_ring_bytes,
            ssd_kv_bytes,
        }
    }

    /// Background thread cap respecting active user inference.
    pub fn threads_for(&self, busy_slots: usize) -> usize {
        if busy_slots > 0 {
            (self.cpu_cores / 3).max(1)
        } else {
            self.cpu_cores.max(1)
        }
    }

    pub fn to_json_val(&self) -> json::Val {
        let mut m = std::collections::BTreeMap::new();
        m.insert("ram_total_mb".into(), json::Val::Num((self.ram_total_bytes / (1024 * 1024)) as f64));
        m.insert("ram_avail_mb".into(), json::Val::Num((self.ram_avail_bytes / (1024 * 1024)) as f64));
        m.insert(
            "disk_avail_mb".into(),
            self.disk_avail_bytes
                .map(|b| json::Val::Num((b / (1024 * 1024)) as f64))
                .unwrap_or(json::Val::Null),
        );
        m.insert("cpu_cores".into(), json::Val::Num(self.cpu_cores as f64));
        m.insert("optimizer_ram_mb".into(), json::Val::Num((self.optimizer_ram_bytes / (1024 * 1024)) as f64));
        m.insert("hot_shard_ram_mb".into(), json::Val::Num((self.hot_shard_ram_bytes / (1024 * 1024)) as f64));
        m.insert("kv_ram_mb".into(), json::Val::Num((self.kv_ram_bytes / (1024 * 1024)) as f64));
        m.insert("ssd_ring_mb".into(), json::Val::Num((self.ssd_ring_bytes / (1024 * 1024)) as f64));
        m.insert("ssd_kv_mb".into(), json::Val::Num((self.ssd_kv_bytes / (1024 * 1024)) as f64));
        json::Val::Obj(m)
    }
}

// ---------------------------------------------------------------------------
// FRMT v1 circular NVMe mmap replay ring + priority RAM hot cache
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct FrmtSample {
    pub seq_id: u32,
    pub pos: u32,
    pub cur_tok: u32,
    pub target_tok: u32,
    pub next_tok: u32,
    pub tail_lse: f32,
    pub priority: f32,
    pub flags: u16,
    /// Flattened `[FRMT_N_TAPS * n_embd]` hidden taps (`[L/2, 3L/4, L-1]`).
    pub taps_f32: Vec<f32>,
    pub top32_ids: [u32; FRMT_TOP_K],
    pub top32_logits: [f32; FRMT_TOP_K],
}

impl FrmtSample {
    #[allow(dead_code)]
    pub fn approx_ram_bytes(&self) -> usize {
        64 + self.taps_f32.len() * 4 + FRMT_TOP_K * 8
    }
}

pub fn frmt_tap_bytes(n_embd: usize, use_q8: bool) -> usize {
    if use_q8 {
        FRMT_N_TAPS * (n_embd / 32) * 34
    } else {
        FRMT_N_TAPS * n_embd * 2
    }
}

pub fn frmt_slot_bytes(n_embd: usize, use_q8: bool) -> usize {
    let raw = 32 + frmt_tap_bytes(n_embd, use_q8) + FRMT_TOP_K * 4 + FRMT_TOP_K * 2;
    (raw + 63) & !63
}

fn encode_q8_0_row(src: &[f32], dst: &mut [u8], qtmp: &mut Vec<BlockQ8_0>) {
    quantize_f32_to_q8_0(src, qtmp);
    let mut off = 0usize;
    for blk in qtmp.iter() {
        let dh = f32_to_f16(blk.d).to_le_bytes();
        dst[off] = dh[0];
        dst[off + 1] = dh[1];
        for (j, &q) in blk.qs.iter().enumerate() {
            dst[off + 2 + j] = q as u8;
        }
        off += 34;
    }
}

fn encode_slot(s: &FrmtSample, n_embd: usize, use_q8: bool, slot_bytes: usize, out: &mut Vec<u8>) {
    out.clear();
    out.resize(slot_bytes, 0u8);
    out[0..4].copy_from_slice(&s.seq_id.to_le_bytes());
    out[4..8].copy_from_slice(&s.pos.to_le_bytes());
    out[8..12].copy_from_slice(&s.cur_tok.to_le_bytes());
    out[12..16].copy_from_slice(&s.target_tok.to_le_bytes());
    out[16..20].copy_from_slice(&s.next_tok.to_le_bytes());
    out[20..24].copy_from_slice(&s.tail_lse.to_le_bytes());
    out[24..26].copy_from_slice(&f32_to_f16(s.priority).to_le_bytes());
    out[26..28].copy_from_slice(&s.flags.to_le_bytes());
    let tap_b = frmt_tap_bytes(n_embd, use_q8);
    if use_q8 {
        let row_b = (n_embd / 32) * 34;
        let mut qtmp = Vec::new();
        for t in 0..FRMT_N_TAPS {
            let src = &s.taps_f32[t * n_embd..(t + 1) * n_embd];
            encode_q8_0_row(src, &mut out[32 + t * row_b..32 + (t + 1) * row_b], &mut qtmp);
        }
    } else {
        let mut off = 32usize;
        for &v in &s.taps_f32[..FRMT_N_TAPS * n_embd] {
            out[off..off + 2].copy_from_slice(&f32_to_f16(v).to_le_bytes());
            off += 2;
        }
    }
    let id_off = 32 + tap_b;
    for k in 0..FRMT_TOP_K {
        let p = id_off + k * 4;
        out[p..p + 4].copy_from_slice(&s.top32_ids[k].to_le_bytes());
    }
    let lg_off = id_off + FRMT_TOP_K * 4;
    for k in 0..FRMT_TOP_K {
        let p = lg_off + k * 2;
        out[p..p + 2].copy_from_slice(&f32_to_f16(s.top32_logits[k]).to_le_bytes());
    }
}

fn decode_slot(buf: &[u8], n_embd: usize, use_q8: bool) -> FrmtSample {
    let u32_at = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
    let u16_at = |o: usize| u16::from_le_bytes([buf[o], buf[o + 1]]);
    let seq_id = u32_at(0);
    let pos = u32_at(4);
    let cur_tok = u32_at(8);
    let target_tok = u32_at(12);
    let next_tok = u32_at(16);
    let tail_lse = f32::from_bits(u32_at(20));
    let priority = f16_to_f32(u16_at(24));
    let flags = u16_at(26);
    let tap_b = frmt_tap_bytes(n_embd, use_q8);
    let mut taps_f32 = vec![0.0f32; FRMT_N_TAPS * n_embd];
    if use_q8 {
        let row_b = (n_embd / 32) * 34;
        for t in 0..FRMT_N_TAPS {
            let src = &buf[32 + t * row_b..32 + (t + 1) * row_b];
            dequantize_row(GgmlType::Q8_0, src, &mut taps_f32[t * n_embd..(t + 1) * n_embd]);
        }
    } else {
        let mut off = 32usize;
        for v in taps_f32.iter_mut() {
            *v = f16_to_f32(u16_at(off));
            off += 2;
        }
    }
    let id_off = 32 + tap_b;
    let mut top32_ids = [0u32; FRMT_TOP_K];
    for k in 0..FRMT_TOP_K {
        top32_ids[k] = u32_at(id_off + k * 4);
    }
    let lg_off = id_off + FRMT_TOP_K * 4;
    let mut top32_logits = [0.0f32; FRMT_TOP_K];
    for k in 0..FRMT_TOP_K {
        top32_logits[k] = f16_to_f32(u16_at(lg_off + k * 2));
    }
    FrmtSample {
        seq_id,
        pos,
        cur_tok,
        target_tok,
        next_tok,
        tail_lse,
        priority,
        flags,
        taps_f32,
        top32_ids,
        top32_logits,
    }
}

fn encode_header(
    n_embd: usize,
    use_q8: bool,
    slot_bytes: usize,
    capacity_slots: u64,
    write_cursor: u64,
    valid_slots: u64,
    model_fp: u64,
) -> [u8; FRMT_HEADER_BYTES] {
    let mut h = [0u8; FRMT_HEADER_BYTES];
    h[0..4].copy_from_slice(FRMT_MAGIC);
    h[4..8].copy_from_slice(&FRMT_VERSION.to_le_bytes());
    h[8..12].copy_from_slice(&(n_embd as u32).to_le_bytes());
    h[12..16].copy_from_slice(&(FRMT_N_TAPS as u32).to_le_bytes());
    h[16..20].copy_from_slice(&(FRMT_TOP_K as u32).to_le_bytes());
    h[20..24].copy_from_slice(&(slot_bytes as u32).to_le_bytes());
    h[24..32].copy_from_slice(&capacity_slots.to_le_bytes());
    h[32..40].copy_from_slice(&write_cursor.to_le_bytes());
    h[40..48].copy_from_slice(&valid_slots.to_le_bytes());
    h[48..56].copy_from_slice(&model_fp.to_le_bytes());
    h[56..60].copy_from_slice(&(if use_q8 { 1u32 } else { 0u32 }).to_le_bytes());
    h
}

pub struct FrmtMmapRing {
    #[allow(dead_code)]
    path: Option<PathBuf>,
    file: Option<File>,
    mmap: Option<MmapFile>,
    n_embd: usize,
    use_q8: bool,
    slot_bytes: usize,
    capacity_slots: u64,
    write_cursor: u64,
    valid_slots: u64,
    model_fp: u64,
    dirty_writes: u64,
    /// Bounded priority RAM hot cache (also serves as full ring when SSD disabled).
    hot_samples: Vec<FrmtSample>,
    max_hot_samples: usize,
    scratch: Vec<u8>,
}

impl FrmtMmapRing {
    pub fn open_or_create(
        path: Option<&Path>,
        n_embd: usize,
        model_fp: u64,
        ssd_budget_bytes: u64,
        hot_ram_bytes: usize,
    ) -> Result<Self, String> {
        let use_q8 = n_embd >= 32 && n_embd % 32 == 0;
        let slot_bytes = frmt_slot_bytes(n_embd, use_q8);
        let sample_ram_est = (64 + FRMT_N_TAPS * n_embd * 4 + FRMT_TOP_K * 8).max(256);
        let max_hot_samples = (hot_ram_bytes / sample_ram_est).max(16).min(131_072);

        let Some(p) = path else {
            return Ok(Self {
                path: None,
                file: None,
                mmap: None,
                n_embd,
                use_q8,
                slot_bytes,
                capacity_slots: max_hot_samples as u64,
                write_cursor: 0,
                valid_slots: 0,
                model_fp,
                dirty_writes: 0,
                hot_samples: Vec::new(),
                max_hot_samples,
                scratch: Vec::with_capacity(slot_bytes),
            });
        };

        if let Some(par) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(par);
        }

        if p.is_file() {
            let meta_len = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            if meta_len >= FRMT_HEADER_BYTES as u64 {
                let f = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(p)
                    .map_err(|e| format!("open FRMT {}: {}", p.display(), e))?;
                let mut hdr = [0u8; FRMT_HEADER_BYTES];
                if pread_exact(&f, &mut hdr, 0).is_ok() && &hdr[0..4] == FRMT_MAGIC {
                    let ver = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
                    let ne = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]) as usize;
                    let sb = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]) as usize;
                    let cap = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
                    let cur = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
                    let val = u64::from_le_bytes(hdr[40..48].try_into().unwrap());
                    let fp = u64::from_le_bytes(hdr[48..56].try_into().unwrap());
                    let q8 = u32::from_le_bytes([hdr[56], hdr[57], hdr[58], hdr[59]]) != 0;
                    if ver == FRMT_VERSION
                        && ne == n_embd
                        && sb == slot_bytes
                        && q8 == use_q8
                        && cap > 0
                        && (model_fp == 0 || fp == model_fp)
                        && meta_len >= FRMT_HEADER_BYTES as u64 + cap * sb as u64
                    {
                        let mm = MmapFile::open(p)?;
                        return Ok(Self {
                            path: Some(p.to_path_buf()),
                            file: Some(f),
                            mmap: Some(mm),
                            n_embd,
                            use_q8,
                            slot_bytes,
                            capacity_slots: cap,
                            write_cursor: cur,
                            valid_slots: val.min(cap),
                            model_fp: fp,
                            dirty_writes: 0,
                            hot_samples: Vec::new(),
                            max_hot_samples,
                            scratch: Vec::with_capacity(slot_bytes),
                        });
                    }
                }
            }
        }

        if ssd_budget_bytes < (FRMT_HEADER_BYTES + slot_bytes * 16) as u64 {
            // RAM-only ring fallback when disk quota forbids preallocating a ring file.
            return Ok(Self {
                path: None,
                file: None,
                mmap: None,
                n_embd,
                use_q8,
                slot_bytes,
                capacity_slots: max_hot_samples as u64,
                write_cursor: 0,
                valid_slots: 0,
                model_fp,
                dirty_writes: 0,
                hot_samples: Vec::new(),
                max_hot_samples,
                scratch: Vec::with_capacity(slot_bytes),
            });
        }

        let capacity_slots = (ssd_budget_bytes.saturating_sub(FRMT_HEADER_BYTES as u64) / slot_bytes as u64).max(16);
        let total_len = FRMT_HEADER_BYTES as u64 + capacity_slots * slot_bytes as u64;
        let f = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(p)
            .map_err(|e| format!("create FRMT {}: {}", p.display(), e))?;
        f.set_len(total_len)
            .map_err(|e| format!("preallocate FRMT {} ({}B): {}", p.display(), total_len, e))?;
        let hdr = encode_header(n_embd, use_q8, slot_bytes, capacity_slots, 0, 0, model_fp);
        pwrite_all(&f, &hdr, 0).map_err(|e| format!("write FRMT hdr: {}", e))?;
        let _ = f.sync_data();
        let mm = MmapFile::open(p)?;
        Ok(Self {
            path: Some(p.to_path_buf()),
            file: Some(f),
            mmap: Some(mm),
            n_embd,
            use_q8,
            slot_bytes,
            capacity_slots,
            write_cursor: 0,
            valid_slots: 0,
            model_fp,
            dirty_writes: 0,
            hot_samples: Vec::new(),
            max_hot_samples,
            scratch: Vec::with_capacity(slot_bytes),
        })
    }

    #[allow(dead_code)]
    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    pub fn valid_slots(&self) -> u64 {
        self.valid_slots
    }

    pub fn capacity_slots(&self) -> u64 {
        self.capacity_slots
    }

    #[allow(dead_code)]
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn push(&mut self, sample: FrmtSample) -> Result<u64, String> {
        if sample.taps_f32.len() != FRMT_N_TAPS * self.n_embd {
            return Err(format!(
                "FRMT tap len mismatch: got {}, expected {}",
                sample.taps_f32.len(),
                FRMT_N_TAPS * self.n_embd
            ));
        }
        let slot_idx = self.write_cursor % self.capacity_slots;
        if let Some(ref f) = self.file {
            encode_slot(&sample, self.n_embd, self.use_q8, self.slot_bytes, &mut self.scratch);
            let off = FRMT_HEADER_BYTES as u64 + slot_idx * self.slot_bytes as u64;
            pwrite_all(f, &self.scratch, off).map_err(|e| format!("FRMT pwrite: {}", e))?;
            self.write_cursor = self.write_cursor.wrapping_add(1);
            self.valid_slots = (self.valid_slots + 1).min(self.capacity_slots);
            self.dirty_writes += 1;
            if self.dirty_writes >= 64 {
                self.flush_header()?;
            }
            // Keep high-priority / recent samples in hot RAM cache without unbounded growth.
            if self.hot_samples.len() < self.max_hot_samples {
                self.hot_samples.push(sample);
            } else if let Some((min_i, min_p)) = self
                .hot_samples
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.priority.partial_cmp(&b.priority).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, s)| (i, s.priority))
            {
                if sample.priority >= min_p {
                    self.hot_samples[min_i] = sample;
                }
            }
        } else {
            let idx = slot_idx as usize;
            if idx < self.hot_samples.len() {
                self.hot_samples[idx] = sample;
            } else {
                self.hot_samples.push(sample);
            }
            self.write_cursor = self.write_cursor.wrapping_add(1);
            self.valid_slots = (self.valid_slots + 1).min(self.capacity_slots);
        }
        Ok(slot_idx)
    }

    pub fn flush_header(&mut self) -> Result<(), String> {
        if let Some(ref f) = self.file {
            let hdr = encode_header(
                self.n_embd,
                self.use_q8,
                self.slot_bytes,
                self.capacity_slots,
                self.write_cursor,
                self.valid_slots,
                self.model_fp,
            );
            pwrite_all(f, &hdr, 0).map_err(|e| format!("FRMT flush hdr: {}", e))?;
            self.dirty_writes = 0;
        }
        Ok(())
    }

    /// Issue OS async page-in hints (`PrefetchVirtualMemory` / `madvise(MADV_WILLNEED)`)
    /// for the next minibatch's ring slots while the current minibatch trains.
    #[allow(dead_code)]
    pub fn prefetch_batch(&self, slot_indices: &[u64]) {
        let Some(ref mm) = self.mmap else { return };
        if slot_indices.is_empty() {
            return;
        }
        let mut ranges = Vec::with_capacity(slot_indices.len());
        for &idx in slot_indices {
            if idx < self.valid_slots.min(self.capacity_slots) {
                let off = FRMT_HEADER_BYTES + (idx as usize) * self.slot_bytes;
                ranges.push((off, self.slot_bytes));
            }
        }
        mm.prefetch_ranges(&ranges);
    }

    pub fn read_slot(&self, slot_idx: u64) -> Option<FrmtSample> {
        if slot_idx >= self.valid_slots.min(self.capacity_slots) {
            return None;
        }
        if let Some(ref mm) = self.mmap {
            let off = FRMT_HEADER_BYTES + (slot_idx as usize) * self.slot_bytes;
            let s = mm.as_slice();
            if off + self.slot_bytes <= s.len() {
                return Some(decode_slot(&s[off..off + self.slot_bytes], self.n_embd, self.use_q8));
            }
        }
        self.hot_samples.get(slot_idx as usize).cloned()
    }

    #[allow(dead_code)]
    pub fn read_batch(&self, slot_indices: &[u64]) -> Vec<FrmtSample> {
        let mut out = Vec::with_capacity(slot_indices.len());
        for &idx in slot_indices {
            if let Some(s) = self.read_slot(idx) {
                out.push(s);
            }
        }
        out
    }

    /// Load the most recent `max_n` samples in write order. Unlike
    /// `load_all` (physical slot order from 0), this follows the write
    /// cursor, so after the ring wraps the live-captured samples are the
    /// ones returned instead of the oldest survivors.
    pub fn load_recent(&self, max_n: usize) -> Vec<FrmtSample> {
        let avail = self.valid_slots.min(self.capacity_slots) as usize;
        let take = avail.min(max_n);
        if take == 0 || self.capacity_slots == 0 {
            return Vec::new();
        }
        if self.mmap.is_some() {
            let start = self.write_cursor.saturating_sub(take as u64);
            let mut out = Vec::with_capacity(take);
            for i in 0..take as u64 {
                let phys = (start + i) % self.capacity_slots;
                if let Some(s) = self.read_slot(phys) {
                    out.push(s);
                }
            }
            out
        } else {
            let skip = self.hot_samples.len().saturating_sub(take);
            self.hot_samples.iter().skip(skip).cloned().collect()
        }
    }

    /// Load up to `max_n` samples from the ring (prefers full SSD mmap if present,
    /// otherwise returns the RAM hot cache).
    pub fn load_all(&self, max_n: usize) -> Vec<FrmtSample> {
        let avail = self.valid_slots.min(self.capacity_slots) as usize;
        let take = avail.min(max_n);
        if self.mmap.is_some() {
            let mut out = Vec::with_capacity(take);
            for i in 0..take {
                if let Some(s) = self.read_slot(i as u64) {
                    out.push(s);
                }
            }
            out
        } else {
            self.hot_samples.iter().take(take).cloned().collect()
        }
    }
}

impl Drop for FrmtMmapRing {
    fn drop(&mut self) {
        if self.dirty_writes > 0 {
            let _ = self.flush_header();
        }
    }
}

// ---------------------------------------------------------------------------
// 3-Tier KV Cache Swapper (`VRAM <-> RAM <-> NVMe SSD`)
// ---------------------------------------------------------------------------

struct SsdKvMeta {
    file_name: String,
    fingerprint: u64,
    tokens: Vec<u32>,
    ring_cap_max: usize,
    has_recurrent: bool,
    byte_len: u64,
    last_used_seq: u64,
}

impl SsdKvMeta {
    fn usable_lcp(&self, prompt: &[u32]) -> usize {
        let max_cmp = self.tokens.len().min(prompt.len());
        let mut lcp = 0usize;
        while lcp < max_cmp && self.tokens[lcp] == prompt[lcp] {
            lcp += 1;
        }
        lcp = lcp.min(prompt.len().saturating_sub(1));
        if self.has_recurrent && lcp < self.tokens.len() {
            return 0;
        }
        if self.ring_cap_max > 0 && self.tokens.len() - lcp > self.ring_cap_max / 2 {
            return 0;
        }
        if lcp < RAM_CACHE_MIN_PREFIX {
            return 0;
        }
        lcp
    }
}

pub struct TieredKvSwapper {
    dir: PathBuf,
    max_bytes: u64,
    used_bytes: u64,
    next_id: u64,
    clock: u64,
    index: Vec<SsdKvMeta>,
    by_token_hash: HashMap<u64, usize>,
    enforce_disk_floor: bool,
}

fn fnv_u32_slice(toks: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in toks {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    }
    h
}

impl TieredKvSwapper {
    pub fn new(dir: PathBuf, max_bytes: u64) -> Result<Self, String> {
        if max_bytes > 0 {
            fs::create_dir_all(&dir).map_err(|e| format!("create kv ssd dir {}: {}", dir.display(), e))?;
        }
        Ok(Self {
            dir,
            max_bytes,
            used_bytes: 0,
            next_id: 1,
            clock: 0,
            index: Vec::new(),
            by_token_hash: HashMap::new(),
            enforce_disk_floor: true,
        })
    }

    pub fn shared(dir: PathBuf, max_bytes: u64) -> Result<Arc<Mutex<Self>>, String> {
        Ok(Arc::new(Mutex::new(Self::new(dir, max_bytes)?)))
    }

    #[allow(dead_code)]
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    #[allow(dead_code)]
    pub fn entry_count(&self) -> usize {
        self.index.len()
    }

    pub fn spill_entry(&mut self, entry: &RamEntry) -> bool {
        if self.max_bytes == 0 {
            return false;
        }
        let payload = entry.serialize();
        let need = payload.len() as u64;
        if need > self.max_bytes {
            return false;
        }
        if self.enforce_disk_floor {
            if let Some(free) = disk_free_bytes(&self.dir) {
                if free < DISK_FREE_WATERMARK_BYTES.saturating_add(need) {
                    return false;
                }
            }
        }
        let th = fnv_u32_slice(&entry.tokens);
        if let Some(&old_idx) = self.by_token_hash.get(&th) {
            if old_idx < self.index.len() && self.index[old_idx].tokens == entry.tokens {
                self.remove_at(old_idx);
            }
        }
        while self.used_bytes + need > self.max_bytes && !self.index.is_empty() {
            let victim = self
                .index
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used_seq)
                .map(|(i, _)| i)
                .unwrap();
            self.remove_at(victim);
        }
        if self.used_bytes + need > self.max_bytes {
            return false;
        }
        let fname = format!("kv_{:08x}.fkvc", self.next_id);
        self.next_id += 1;
        let tmp_path = self.dir.join(format!("{}.tmp", fname));
        let dst_path = self.dir.join(&fname);
        if fs::write(&tmp_path, &payload).is_err() {
            let _ = fs::remove_file(&tmp_path);
            return false;
        }
        if fs::rename(&tmp_path, &dst_path).is_err() {
            let _ = fs::remove_file(&tmp_path);
            return false;
        }
        self.clock += 1;
        let ring_cap_max = entry.layers.iter().map(|l| l.ring_cap as usize).max().unwrap_or(0);
        let idx = self.index.len();
        self.index.push(SsdKvMeta {
            file_name: fname,
            fingerprint: entry.fingerprint,
            tokens: entry.tokens.clone(),
            ring_cap_max,
            has_recurrent: !entry.recurrent.is_empty(),
            byte_len: need,
            last_used_seq: self.clock,
        });
        self.by_token_hash.insert(th, idx);
        self.used_bytes += need;
        true
    }

    pub fn peek_lcp(&self, fingerprint: u64, prompt: &[u32]) -> usize {
        self.index
            .iter()
            .filter(|e| e.fingerprint == fingerprint)
            .map(|e| e.usable_lcp(prompt))
            .max()
            .unwrap_or(0)
    }

    /// Zero-disk-read-on-miss LCP lookup; opens hit `.fkvc` via `MmapFile` + prefetch.
    pub fn try_promote_lcp(&mut self, fingerprint: u64, prompt: &[u32]) -> Option<(RamEntry, usize)> {
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.index.iter().enumerate() {
            if e.fingerprint != fingerprint {
                continue;
            }
            let lcp = e.usable_lcp(prompt);
            if lcp > 0 && best.map(|(_, bl)| lcp > bl).unwrap_or(true) {
                best = Some((i, lcp));
            }
        }
        let (idx, lcp) = best?;
        let path = self.dir.join(&self.index[idx].file_name);
        let mm = MmapFile::open(&path).ok()?;
        mm.prefetch_range(0, mm.len());
        let entry = RamEntry::deserialize(mm.as_slice()).ok()?;
        self.clock += 1;
        self.index[idx].last_used_seq = self.clock;
        Some((entry, lcp))
    }

    fn remove_at(&mut self, idx: usize) {
        let removed = self.index.swap_remove(idx);
        let th_rem = fnv_u32_slice(&removed.tokens);
        self.by_token_hash.remove(&th_rem);
        self.used_bytes = self.used_bytes.saturating_sub(removed.byte_len);
        let _ = fs::remove_file(self.dir.join(&removed.file_name));
        if idx < self.index.len() {
            let th_sw = fnv_u32_slice(&self.index[idx].tokens);
            self.by_token_hash.insert(th_sw, idx);
        }
    }
}

impl Drop for TieredKvSwapper {
    fn drop(&mut self) {
        // Leave directory clean if used for ephemeral entries? Keep persisted `.fkvc`
        // only when caller explicitly persists; unit tests clean up their temp dirs.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ram_cache::{RamKvCache, RamLayerBlob};

    #[test]
    fn v030_tiered_budget_frmt_ring_and_kv_ssd_swapper() {
        // 1. Tight PC-like disk (14 GiB free) leaves >= 8 GiB untouched!
        let tight = TieredBudgetPlanner::from_metrics(
            32 << 30,
            14 << 30,
            Some(14 << 30),
            12,
            2 << 30,
            None,
            None,
        );
        assert!(tight.ssd_ring_bytes <= 2 << 30);
        assert!(tight.ssd_ring_bytes + tight.ssd_kv_bytes <= 6 << 30);
        assert_eq!(tight.threads_for(1), 4);
        assert_eq!(tight.threads_for(0), 12);

        // Disk below 8 GiB watermark disables SSD writes completely!
        let full = TieredBudgetPlanner::from_metrics(
            32 << 30,
            14 << 30,
            Some(7 << 30),
            12,
            2 << 30,
            Some(2048),
            Some(2048),
        );
        assert_eq!(full.ssd_ring_bytes, 0);
        assert_eq!(full.ssd_kv_bytes, 0);

        // 2. FRMT mmap ring wrap-around + Q8_0 roundtrip + prefetch_batch
        let dir = std::env::temp_dir().join(format!("ferrum_v030_tier_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let ring_path = dir.join("ring.frmt");
        let n_embd = 64usize;
        let sb = frmt_slot_bytes(n_embd, true) as u64;
        let mut ring = FrmtMmapRing::open_or_create(
            Some(&ring_path),
            n_embd,
            0x1234,
            FRMT_HEADER_BYTES as u64 + sb * 20,
            256 * 1024,
        )
        .unwrap();
        assert_eq!(ring.capacity_slots(), 20);
        for i in 0..25u32 {
            let mut taps = vec![0.0f32; FRMT_N_TAPS * n_embd];
            for (j, v) in taps.iter_mut().enumerate() {
                *v = ((i as f32) * 0.1 + (j as f32) * 0.01).sin();
            }
            let mut ids = [0u32; FRMT_TOP_K];
            let mut lgs = [-10.0f32; FRMT_TOP_K];
            ids[0] = i + 1;
            lgs[0] = 3.5;
            ring.push(FrmtSample {
                seq_id: 1,
                pos: i,
                cur_tok: i,
                target_tok: i + 1,
                next_tok: i + 2,
                tail_lse: -2.25,
                priority: 1.0 + i as f32,
                flags: 0,
                taps_f32: taps,
                top32_ids: ids,
                top32_logits: lgs,
            })
            .unwrap();
        }
        ring.flush_header().unwrap();
        assert_eq!(ring.valid_slots(), 20);
        // load_recent follows the write cursor across the wrap: the last
        // five writes are i=20..24 in write order, not physical slots 0..4
        // (which would be 20,21,22,23,24 only by coincidence here) nor the
        // oldest survivors i=5..9 that load_all(5) would return.
        let recent = ring.load_recent(5);
        assert_eq!(recent.iter().map(|s| s.cur_tok).collect::<Vec<_>>(), vec![20, 21, 22, 23, 24]);
        let recent_all = ring.load_recent(100);
        assert_eq!(recent_all.len(), 20);
        assert_eq!(recent_all.first().unwrap().cur_tok, 5);
        assert_eq!(recent_all.last().unwrap().cur_tok, 24);
        ring.prefetch_batch(&[0, 4, 19]);
        // Slot 0 was overwritten by i=20!
        let s0 = ring.read_slot(0).unwrap();
        assert_eq!(s0.cur_tok, 20);
        assert_eq!(s0.target_tok, 21);
        assert_eq!(s0.top32_ids[0], 21);
        assert!((s0.top32_logits[0] - 3.5).abs() < 0.02);
        let expect_0 = (20.0f32 * 0.1).sin();
        assert!((s0.taps_f32[0] - expect_0).abs() < 0.03, "got {} want {}", s0.taps_f32[0], expect_0);
        drop(ring);

        // Reopen existing FRMT ring and verify header persistence
        let ring2 = FrmtMmapRing::open_or_create(Some(&ring_path), n_embd, 0x1234, 0, 128 * 1024).unwrap();
        assert_eq!(ring2.valid_slots(), 20);
        assert_eq!(ring2.read_slot(4).unwrap().cur_tok, 24);
        drop(ring2);

        // 3. 3-Tier KV cache: RAM eviction spills to SSD `.fkvc`, LCP lookup promotes back!
        let kv_dir = dir.join("kv_ssd");
        let swapper = TieredKvSwapper::shared(kv_dir, 1024 * 1024).unwrap();
        swapper.lock().unwrap().enforce_disk_floor = false;
        let mut ram = RamKvCache::new(15_000, 77);
        ram.set_ssd_swapper(Some(swapper.clone()));
        let mk = |base: u32| RamEntry {
            fingerprint: 77,
            tokens: (base..base + 600).collect(),
            layers: vec![RamLayerBlob {
                rank: 0,
                layer: 0,
                ring_cap: 0,
                k: vec![5u8; 4000],
                v: vec![6u8; 4000],
            }],
            recurrent: Vec::new(),
            last_used_seq: 0,
        };
        assert!(ram.insert_with_mem(mk(0), None));
        assert!(ram.insert_with_mem(mk(1000), None));
        // Evicted mk(0) must have spilled to SSD!
        assert_eq!(ram.entry_count(), 1);
        assert_eq!(swapper.lock().unwrap().entry_count(), 1);
        // Miss in RAM -> promote from SSD!
        let prompt0: Vec<u32> = (0..650).collect();
        assert!(ram.peek_lcp_with_ssd(&prompt0) == 600);
        let (promoted, lcp) = ram.lookup_or_promote(&prompt0).expect("SSD promote");
        assert_eq!(lcp, 600);
        assert_eq!(promoted.tokens[0], 0);
        assert_eq!(promoted.layers[0].k[0], 5);

        let _ = fs::remove_dir_all(&dir);
    }
}
