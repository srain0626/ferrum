//! RAM checkpoint offload for evicted KV prefixes (`--kv-ram-cache-mb`, default off).
//!
//! When a slot is released, its KV pages (GPU paged pool / SWA ring segments, or the
//! CPU `KvVec` rows on the non-GPU path) are copied to host RAM keyed by the exact
//! token prefix. A later request whose prompt shares a long prefix with a stored
//! entry restores the pages H2D instead of re-running prefill over that prefix.
//!
//! Sizing (lab Muse-Glimmer, q8_0 KV, TP2): 52 layers = 13 global + 39 SWA
//! (ring_cap 4096), 2 KV heads x head_dim 128. One K (or V) row is
//! `2 heads * (128/32) * 34 B = 272 B`, so K+V = 544 B/layer/token globally and
//! 13 * 544 = 7,072 B/token for global layers. SWA layers only retain the last
//! `ring_cap` positions: 39 * 544 = 21,216 B/token capped at 4096 tokens
//! (~87 MB). A 6,638-token prefix is therefore ~134 MB across both ranks
//! (~67 MB/rank); a 32,768-token prefix is ~319 MB.
//!
//! Restore-vs-recompute: measured lab prefill is ~207 tok/s, so recomputing a
//! 6,638-token prefix costs ~32 s. Restoring 134 MB over PCIe 3.0 x16
//! (~12 GB/s effective per direction, both ranks in parallel) is ~6-15 ms of
//! copy plus page-alloc/page-table sync — roughly three orders of magnitude
//! faster. Even at a pessimistic 1 GB/s pageable-copy rate it is ~0.13 s.
//! The snapshot D2H copy on slot release costs the same ~10-30 ms once, off the
//! request critical path of the *next* request.

/// Minimum shared prefix worth restoring (below this, prefill is cheaper than
/// page allocation + copy setup).
pub const RAM_CACHE_MIN_PREFIX: usize = 256;

#[allow(dead_code)]
const MAGIC: &[u8; 8] = b"FERRAMKC";
#[allow(dead_code)]
const VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RamFingerprint {
    pub model_tag: String,
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ctk: u8,
    pub ctv: u8,
    pub kv_row_bytes: usize,
    pub ring_caps: Vec<usize>,
}

impl RamFingerprint {
    pub fn hash(&self) -> u64 {
        let mut h = Fnv::new();
        h.write(self.model_tag.as_bytes());
        for v in [
            self.n_layers,
            self.n_kv_heads,
            self.head_dim,
            self.kv_row_bytes,
        ] {
            h.write(&(v as u64).to_le_bytes());
        }
        h.write(&[self.ctk, self.ctv]);
        for rc in &self.ring_caps {
            h.write(&(*rc as u64).to_le_bytes());
        }
        h.finish()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RamLayerBlob {
    /// TP/PP rank that owns this blob (0 for single-GPU / CPU path).
    pub rank: u8,
    pub layer: u32,
    /// 0 = global paged layer (blob rows are logical positions 0..n_tokens,
    /// page-padded); >0 = SWA ring segment of `ring_cap` rows for the slot.
    pub ring_cap: u32,
    pub k: Vec<u8>,
    pub v: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RamEntry {
    pub fingerprint: u64,
    pub tokens: Vec<u32>,
    pub layers: Vec<RamLayerBlob>,
    /// Flattened recurrent state (ssm|conv|ple f32 bytes per layer), empty for
    /// pure-attention models. Valid only at `tokens.len()`; a recurrent entry
    /// can therefore only be restored when the prompt extends the full prefix.
    pub recurrent: Vec<u8>,
    pub last_used_seq: u64,
}

impl RamEntry {
    pub fn byte_len(&self) -> usize {
        self.tokens.len() * 4
            + self.recurrent.len()
            + self
                .layers
                .iter()
                .map(|l| l.k.len() + l.v.len() + 16)
                .sum::<usize>()
    }

    /// Usable reuse length against `prompt`, or 0 if not worth restoring.
    pub fn usable_lcp(&self, prompt: &[u32]) -> usize {
        let max_cmp = self.tokens.len().min(prompt.len());
        let mut lcp = 0usize;
        while lcp < max_cmp && self.tokens[lcp] == prompt[lcp] {
            lcp += 1;
        }
        // Leave at least 1 token to evaluate so logits are fresh.
        lcp = lcp.min(prompt.len().saturating_sub(1));
        if !self.recurrent.is_empty() && lcp < self.tokens.len() {
            // Recurrent state cannot be rewound to a mid-prefix position.
            return 0;
        }
        // SWA ring snapshot only retains the last ring_cap positions;
        // rewinding deeper than ring_cap/2 would read overwritten rows
        // (restore_slot_kv rejects it), so do not claim such a prefix.
        // Milestone snapshots (every 2048 tok during prefill) cover the
        // deep-divergence case with a shallower entry instead.
        let ring_cap = self.layers.iter().map(|l| l.ring_cap as usize).max().unwrap_or(0);
        if ring_cap > 0 && self.tokens.len() - lcp > ring_cap / 2 {
            return 0;
        }
        if lcp < RAM_CACHE_MIN_PREFIX {
            return 0;
        }
        lcp
    }

    #[allow(dead_code)]
    pub fn serialize(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len() + 64);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&self.fingerprint.to_le_bytes());
        out.extend_from_slice(&(self.tokens.len() as u64).to_le_bytes());
        for t in &self.tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out.extend_from_slice(&(self.layers.len() as u64).to_le_bytes());
        for l in &self.layers {
            out.push(l.rank);
            out.extend_from_slice(&l.layer.to_le_bytes());
            out.extend_from_slice(&l.ring_cap.to_le_bytes());
            out.extend_from_slice(&(l.k.len() as u64).to_le_bytes());
            out.extend_from_slice(&l.k);
            out.extend_from_slice(&(l.v.len() as u64).to_le_bytes());
            out.extend_from_slice(&l.v);
        }
        out.extend_from_slice(&(self.recurrent.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.recurrent);
        let mut h = Fnv::new();
        h.write(&out);
        out.extend_from_slice(&h.finish().to_le_bytes());
        out
    }

    #[allow(dead_code)]
    pub fn deserialize(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < MAGIC.len() + 8 {
            return Err("ram entry too short".into());
        }
        let (body, tail) = buf.split_at(buf.len() - 8);
        let want = u64::from_le_bytes(tail.try_into().unwrap());
        let mut h = Fnv::new();
        h.write(body);
        if h.finish() != want {
            return Err("ram entry checksum mismatch".into());
        }
        let mut r = Reader { buf: body, pos: 0 };
        if r.take(MAGIC.len())? != MAGIC.as_slice() {
            return Err("ram entry bad magic".into());
        }
        if r.u32()? != VERSION {
            return Err("ram entry bad version".into());
        }
        let fingerprint = r.u64()?;
        let n_tok = r.u64()? as usize;
        if n_tok > (1 << 24) {
            return Err("ram entry token count implausible".into());
        }
        let mut tokens = Vec::with_capacity(n_tok);
        for _ in 0..n_tok {
            tokens.push(r.u32()?);
        }
        let n_layers = r.u64()? as usize;
        if n_layers > 4096 {
            return Err("ram entry layer count implausible".into());
        }
        let mut layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let rank = r.take(1)?[0];
            let layer = r.u32()?;
            let ring_cap = r.u32()?;
            let k_len = r.u64()? as usize;
            let k = r.take(k_len)?.to_vec();
            let v_len = r.u64()? as usize;
            let v = r.take(v_len)?.to_vec();
            layers.push(RamLayerBlob { rank, layer, ring_cap, k, v });
        }
        let rec_len = r.u64()? as usize;
        let recurrent = r.take(rec_len)?.to_vec();
        if r.pos != body.len() {
            return Err("ram entry trailing bytes".into());
        }
        Ok(Self {
            fingerprint,
            tokens,
            layers,
            recurrent,
            last_used_seq: 0,
        })
    }
}

#[allow(dead_code)]
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

#[allow(dead_code)]
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("ram entry overflow")?;
        if end > self.buf.len() {
            return Err("ram entry truncated".into());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

struct Fnv(u64);
impl Fnv {
    fn new() -> Self {
        Self(0xcbf29ce484222325)
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x100000001b3);
        }
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

/// Hard cap regardless of `--kv-ram-cache-mb`: MemAvailable on the lab host
/// is shared with the ~16.3 GB GGUF mmap page cache, so an oversized RAM
/// KV cache would thrash the model file cache instead of helping.
pub const RAM_CACHE_HARD_CAP_BYTES: usize = 16 * 1024 * 1024 * 1024;
/// MemAvailable floor kept free after every insert (mmap cache headroom).
pub const RAM_CACHE_WATERMARK_BYTES: u64 = 12 * 1024 * 1024 * 1024;

/// Effective cap: min(requested, 16 GiB hard cap, MemAvailable - 12 GiB
/// watermark). `mem_available` is injectable for tests; production reads
/// /proc/meminfo. Unknown MemAvailable still respects the hard cap.
pub fn effective_cap_bytes(cap_mb: usize, mem_available: Option<u64>) -> usize {
    if cap_mb == 0 {
        return 0;
    }
    let cap = cap_mb
        .saturating_mul(1024 * 1024)
        .min(RAM_CACHE_HARD_CAP_BYTES);
    match mem_available {
        Some(avail) => cap.min(avail.saturating_sub(RAM_CACHE_WATERMARK_BYTES) as usize),
        None => cap,
    }
}

pub fn mem_available_bytes() -> Option<u64> {
    // /proc/meminfo on unix, GlobalMemoryStatusEx ullAvailPhys on
    // Windows (previously None there, so the watermark cap never
    // applied and only the 16 GiB hard cap bounded the cache).
    let (tot, avail) = crate::os::system_ram_bytes();
    if tot > 0 {
        Some(avail)
    } else {
        None
    }
}

/// Estimated restore time vs prefill recompute for `tokens`/`bytes`.
/// Returns (restore_secs, recompute_secs) at the given copy bandwidth and
/// measured prefill rate.
#[allow(dead_code)]
pub fn restore_vs_recompute(
    tokens: usize,
    bytes: usize,
    copy_bytes_per_sec: f64,
    prefill_tok_per_sec: f64,
) -> (f64, f64) {
    (
        bytes as f64 / copy_bytes_per_sec.max(1.0),
        tokens as f64 / prefill_tok_per_sec.max(1.0),
    )
}

pub struct RamKvCache {
    cap_bytes: usize,
    fingerprint: u64,
    entries: Vec<RamEntry>,
    total_bytes: usize,
    clock: u64,
    ssd_swapper: Option<std::sync::Arc<std::sync::Mutex<crate::tiered_store::TieredKvSwapper>>>,
}

impl RamKvCache {
    pub fn new(cap_bytes: usize, fingerprint: u64) -> Self {
        Self {
            cap_bytes,
            fingerprint,
            entries: Vec::new(),
            total_bytes: 0,
            clock: 0,
            ssd_swapper: None,
        }
    }

    pub fn set_ssd_swapper(
        &mut self,
        swapper: Option<std::sync::Arc<std::sync::Mutex<crate::tiered_store::TieredKvSwapper>>>,
    ) {
        self.ssd_swapper = swapper;
    }

    pub fn enabled(&self) -> bool {
        self.cap_bytes > 0
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Insert a checkpoint. Returns false (storing nothing) when disabled,
    /// fingerprint-mismatched, oversized, or when current MemAvailable has
    /// shrunk below twice the entry size (OOM guard, re-checked per insert).
    pub fn insert(&mut self, entry: RamEntry) -> bool {
        self.insert_with_mem(entry, mem_available_bytes())
    }

    pub fn insert_with_mem(&mut self, mut entry: RamEntry, mem_available: Option<u64>) -> bool {
        if !self.enabled() || entry.fingerprint != self.fingerprint {
            return false;
        }
        let bytes = entry.byte_len();
        if bytes > self.cap_bytes {
            return false;
        }
        if let Some(avail) = mem_available {
            // Keep the 12 GiB watermark free after this insert so the GGUF
            // mmap page cache is not thrashed (Gemini v0.12 review).
            if avail < RAM_CACHE_WATERMARK_BYTES + bytes as u64 {
                return false;
            }
        }
        // Replace any existing entry with the identical token prefix.
        if let Some(pos) = self.entries.iter().position(|e| e.tokens == entry.tokens) {
            self.total_bytes -= self.entries[pos].byte_len();
            self.entries.remove(pos);
        }
        while self.total_bytes + bytes > self.cap_bytes {
            let Some(victim) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used_seq)
                .map(|(i, _)| i)
            else {
                break;
            };
            self.total_bytes -= self.entries[victim].byte_len();
            let evicted = self.entries.remove(victim);
            if let Some(ref sw) = self.ssd_swapper {
                if let Ok(mut g) = sw.lock() {
                    let _ = g.spill_entry(&evicted);
                }
            }
        }
        if self.total_bytes + bytes > self.cap_bytes {
            return false;
        }
        self.clock += 1;
        entry.last_used_seq = self.clock;
        self.total_bytes += bytes;
        self.entries.push(entry);
        true
    }

    /// Best usable prefix for `prompt`; touches LRU on hit.
    /// Longest usable LCP in RAM for the prompt without cloning the entry or
    /// touching LRU order. Used to choose between a cross-slot fork and a
    /// RAM restore before either mutates GPU pages.
    pub fn peek_lcp(&self, prompt: &[u32]) -> usize {
        if !self.enabled() {
            return 0;
        }
        self.entries
            .iter()
            .filter(|e| e.fingerprint == self.fingerprint)
            .map(|e| e.usable_lcp(prompt))
            .max()
            .unwrap_or(0)
    }

    #[allow(dead_code)]
    pub fn peek_lcp_with_ssd(&self, prompt: &[u32]) -> usize {
        let ram_lcp = self.peek_lcp(prompt);
        let ssd_lcp = self
            .ssd_swapper
            .as_ref()
            .and_then(|sw| sw.lock().ok())
            .map(|g| g.peek_lcp(self.fingerprint, prompt))
            .unwrap_or(0);
        ram_lcp.max(ssd_lcp)
    }

    #[allow(dead_code)]
    pub fn lookup_or_promote(&mut self, prompt: &[u32]) -> Option<(RamEntry, usize)> {
        let ram_best = self.lookup(prompt);
        let ram_lcp = ram_best.as_ref().map(|(_, l)| *l).unwrap_or(0);
        let ssd_best = self
            .ssd_swapper
            .as_ref()
            .and_then(|sw| sw.lock().ok())
            .and_then(|mut g| {
                if g.peek_lcp(self.fingerprint, prompt) > ram_lcp {
                    g.try_promote_lcp(self.fingerprint, prompt)
                } else {
                    None
                }
            });
        if let Some((entry, lcp)) = ssd_best {
            let _ = self.insert(entry.clone());
            return Some((entry, lcp));
        }
        ram_best
    }

    pub fn lookup(&mut self, prompt: &[u32]) -> Option<(RamEntry, usize)> {
        if !self.enabled() {
            return None;
        }
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if e.fingerprint != self.fingerprint {
                continue;
            }
            let lcp = e.usable_lcp(prompt);
            if lcp > 0 && best.map(|(_, bl)| lcp > bl).unwrap_or(true) {
                best = Some((i, lcp));
            }
        }
        let (idx, lcp) = best?;
        self.clock += 1;
        self.entries[idx].last_used_seq = self.clock;
        Some((self.entries[idx].clone(), lcp))
    }

    /// Drop everything (model/config change).
    #[allow(dead_code)]
    pub fn invalidate_all(&mut self, new_fingerprint: u64) {
        self.entries.clear();
        self.total_bytes = 0;
        self.fingerprint = new_fingerprint;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(fp: u64, tokens: Vec<u32>, blob_bytes: usize) -> RamEntry {
        RamEntry {
            fingerprint: fp,
            tokens,
            layers: vec![RamLayerBlob {
                rank: 0,
                layer: 0,
                ring_cap: 0,
                k: vec![7u8; blob_bytes],
                v: vec![9u8; blob_bytes],
            }],
            recurrent: Vec::new(),
            last_used_seq: 0,
        }
    }

    #[test]
    fn serialize_roundtrip_and_checksum() {
        let mut e = entry(42, (0..600).collect(), 1024);
        e.layers.push(RamLayerBlob {
            rank: 1,
            layer: 3,
            ring_cap: 4096,
            k: vec![1, 2, 3],
            v: vec![4, 5],
        });
        e.recurrent = vec![0xAA; 64];
        let buf = e.serialize();
        let back = RamEntry::deserialize(&buf).unwrap();
        assert_eq!(back.fingerprint, 42);
        assert_eq!(back.tokens, e.tokens);
        assert_eq!(back.layers, e.layers);
        assert_eq!(back.recurrent, e.recurrent);

        let mut bad = buf.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 0xFF;
        assert!(RamEntry::deserialize(&bad).is_err());
        assert!(RamEntry::deserialize(&buf[..buf.len() - 20]).is_err());
    }

    #[test]
    fn lru_eviction_by_bytes() {
        // Each entry ~600*4 + 2*4000 + overhead ~= 10.4 KB; cap holds two.
        let mut cache = RamKvCache::new(22_000, 1);
        assert!(cache.insert_with_mem(entry(1, (0..600).collect(), 4000), None));
        assert!(cache.insert_with_mem(entry(1, (1000..1600).collect(), 4000), None));
        // Touch first entry so second becomes LRU victim.
        let prompt: Vec<u32> = (0..700).collect();
        assert!(cache.lookup(&prompt).is_some());
        assert!(cache.insert_with_mem(entry(1, (2000..2600).collect(), 4000), None));
        assert_eq!(cache.entry_count(), 2);
        assert!(cache.total_bytes() <= 22_000);
        // Second entry evicted, first retained.
        let p2: Vec<u32> = (1000..1700).collect();
        assert!(cache.lookup(&p2).is_none());
        assert!(cache.lookup(&prompt).is_some());
    }

    #[test]
    fn fingerprint_mismatch_and_invalidation() {
        let mut cache = RamKvCache::new(1_000_000, 1);
        assert!(!cache.insert_with_mem(entry(2, (0..600).collect(), 100), None));
        assert!(cache.insert_with_mem(entry(1, (0..600).collect(), 100), None));
        let prompt: Vec<u32> = (0..700).collect();
        assert!(cache.lookup(&prompt).is_some());
        cache.invalidate_all(2);
        assert_eq!(cache.entry_count(), 0);
        assert!(cache.lookup(&prompt).is_none());
        assert!(cache.insert_with_mem(entry(2, (0..600).collect(), 100), None));
    }

    #[test]
    fn oom_guard_and_cap() {
        assert_eq!(effective_cap_bytes(0, Some(1 << 30)), 0);
        // Avail below the 12 GiB watermark -> cache stays off.
        assert_eq!(effective_cap_bytes(8192, Some(4 << 30)), 0);
        assert_eq!(effective_cap_bytes(512, Some(64 << 30)), 512 << 20);
        // Hard cap 16 GiB even when more is requested and available.
        assert_eq!(effective_cap_bytes(65536, Some(64 << 30)), 16 << 30);
        // Watermark: 20 GiB avail -> at most 8 GiB cache.
        assert_eq!(effective_cap_bytes(65536, Some(20 << 30)), 8 << 30);
        assert_eq!(effective_cap_bytes(65536, None), 16 << 30);
        let mut cache = RamKvCache::new(1_000_000, 1);
        // Insert must leave the 12 GiB watermark free.
        assert!(!cache.insert_with_mem(entry(1, (0..600).collect(), 4000), Some(12 << 30)));
        assert!(cache.insert_with_mem(entry(1, (0..600).collect(), 4000), Some(13 << 30)));
        // Oversized single entry rejected even with RAM free.
        assert!(!cache.insert_with_mem(entry(1, (0..600).collect(), 600_000), None));
    }

    #[test]
    fn usable_lcp_rules() {
        let e = entry(1, (0..600).collect(), 10);
        let prompt: Vec<u32> = (0..700).collect();
        assert_eq!(e.usable_lcp(&prompt), 600);
        // Diverging early -> below min prefix.
        let mut p2: Vec<u32> = (0..100).collect();
        p2.extend(5000..5600);
        assert_eq!(e.usable_lcp(&p2), 0);
        // Recurrent entry cannot rewind mid-prefix.
        let mut er = entry(1, (0..600).collect(), 10);
        er.recurrent = vec![0; 32];
        let mut p3: Vec<u32> = (0..400).collect();
        p3.extend(9000..9300);
        assert_eq!(er.usable_lcp(&p3), 0);
        assert_eq!(er.usable_lcp(&prompt), 600);
        // Deep partial rewind beyond SWA ring_cap/2 is not claimable;
        // a milestone entry at the divergence depth covers it instead.
        let mut es = entry(1, (0..6000).collect(), 10);
        es.layers[0].ring_cap = 4096;
        let mut p4: Vec<u32> = (0..3000).collect();
        p4.extend(20000..23000);
        assert_eq!(es.usable_lcp(&p4), 0);
        let mut p5: Vec<u32> = (0..5000).collect();
        p5.extend(20000..21000);
        assert_eq!(es.usable_lcp(&p5), 5000);
    }

    #[test]
    fn restore_beats_recompute_estimate() {
        // 6,638-token glimmer prefix ~134 MB; PCIe ~12 GB/s vs 207 tok/s.
        let (restore, recompute) =
            restore_vs_recompute(6638, 134_000_000, 12.0e9, 207.0);
        assert!(restore < 0.02, "restore={restore}");
        assert!(recompute > 30.0, "recompute={recompute}");
    }
}
