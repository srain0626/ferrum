//! GGUF/GGML quantization block layouts, activation quantizers, dequantization,
//! and AVX2+FMA / scalar fused dot-product kernels matching ggml-common.h & ggml-quants.c.

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2K = 10,
    Q3K = 11,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
    Q8K = 15,
    IQ2XXS = 16,
    IQ2XS = 17,
    IQ3XXS = 18,
    IQ1S = 19,
    IQ4NL = 20,
    IQ3S = 21,
    IQ2S = 22,
    IQ4XS = 23,
    IQ1M = 29,
    BF16 = 30,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q4_0),
            3 => Some(Self::Q4_1),
            6 => Some(Self::Q5_0),
            7 => Some(Self::Q5_1),
            8 => Some(Self::Q8_0),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            15 => Some(Self::Q8K),
            16 => Some(Self::IQ2XXS),
            17 => Some(Self::IQ2XS),
            18 => Some(Self::IQ3XXS),
            19 => Some(Self::IQ1S),
            20 => Some(Self::IQ4NL),
            21 => Some(Self::IQ3S),
            22 => Some(Self::IQ2S),
            23 => Some(Self::IQ4XS),
            29 => Some(Self::IQ1M),
            30 => Some(Self::BF16),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::IQ2XXS => "IQ2_XXS",
            Self::IQ2XS => "IQ2_XS",
            Self::IQ3XXS => "IQ3_XXS",
            Self::IQ1S => "IQ1_S",
            Self::IQ4NL => "IQ4_NL",
            Self::IQ3S => "IQ3_S",
            Self::IQ2S => "IQ2_S",
            Self::IQ4XS => "IQ4_XS",
            Self::IQ1M => "IQ1_M",
            Self::BF16 => "BF16",
        }
    }

    pub fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::IQ4NL => 32,
            Self::Q2K | Self::Q3K | Self::Q4K | Self::Q5K | Self::Q6K | Self::Q8K
            | Self::IQ1S | Self::IQ1M | Self::IQ2XXS | Self::IQ2XS | Self::IQ2S
            | Self::IQ3XXS | Self::IQ3S | Self::IQ4XS => 256,
        }
    }

    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Q8K => 292,
            Self::IQ2XXS => 66,
            Self::IQ2XS => 74,
            Self::IQ3XXS => 98,
            Self::IQ1S => 50,
            Self::IQ4NL => 18,
            Self::IQ3S => 110,
            Self::IQ2S => 82,
            Self::IQ4XS => 136,
            Self::IQ1M => 56,
        }
    }

    pub fn row_bytes(self, cols: usize) -> usize {
        let bl = self.block_elements();
        let nb = (cols + bl - 1) / bl;
        nb * self.block_bytes()
    }

    pub fn spirv_id(self) -> u32 {
        self as u32
    }

    /// Every GGUF weight type ferrum can load. Mixed presets such as
    /// IQ2_M / IQ3_M / Q3_K_M are not ggml types: their tensors are a mix
    /// of the types below, so they are covered by this list.
    #[allow(dead_code)]
    pub const ALL: &'static [GgmlType] = &[
        Self::F32, Self::F16, Self::BF16,
        Self::Q4_0, Self::Q4_1, Self::Q5_0, Self::Q5_1, Self::Q8_0,
        Self::Q2K, Self::Q3K, Self::Q4K, Self::Q5K, Self::Q6K, Self::Q8K,
        Self::IQ1S, Self::IQ1M, Self::IQ2XXS, Self::IQ2XS, Self::IQ2S,
        Self::IQ3XXS, Self::IQ3S, Self::IQ4NL, Self::IQ4XS,
    ];

    /// Types decoded through the common `unpack32` signed-byte path
    /// (CPU + generic GPU GEMM/GEMV/MoE kernels).
    pub fn is_generic(self) -> bool {
        matches!(
            self,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::IQ4NL
                | Self::Q2K | Self::Q3K | Self::Q8K
                | Self::IQ1S | Self::IQ1M | Self::IQ2XXS | Self::IQ2XS | Self::IQ2S
                | Self::IQ3XXS | Self::IQ3S
        )
    }
}

pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let s = ((bits >> 15) as u32) << 31;
    let e = ((bits >> 10) & 0x1f) as u32;
    let m = (bits & 0x03ff) as u32;
    if e == 0 {
        if m == 0 {
            return f32::from_bits(s);
        }
        let mut mm = m;
        let mut ee = 0i32;
        while (mm & 0x0400) == 0 {
            mm <<= 1;
            ee -= 1;
        }
        let exp = (127 - 15 + 1 + ee) as u32;
        return f32::from_bits(s | (exp << 23) | ((mm & 0x03ff) << 13));
    }
    if e == 31 {
        return f32::from_bits(s | 0x7f80_0000 | (m << 13));
    }
    f32::from_bits(s | ((e + 112) << 23) | (m << 13))
}

#[inline(always)]
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32;
    let m = b & 0x007f_ffff;
    if e == 255 {
        return s | if m != 0 { 0x7e00 } else { 0x7c00 };
    }
    let exp = e - 127 + 15;
    if exp >= 31 {
        return s | 0x7c00;
    }
    if exp <= 0 {
        if exp < -10 {
            return s;
        }
        let mant = (m | 0x0080_0000) >> (1 - exp);
        return s | (((mant + 0x1000) >> 13) as u16);
    }
    let rounded = (((exp as u16) << 10) + (((m + 0x1000) >> 13) as u16)).min(0x7c00);
    s | rounded
}

#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline(always)]
fn rd_f16(b: &[u8], off: usize) -> f32 {
    f16_to_f32(rd_u16(b, off))
}

#[inline(always)]
fn rd_f32(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline(always)]
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

// ---------------------------------------------------------------------------
// Activation quantizers (quantize once per token for all rows!)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct BlockQ8_0 {
    pub d: f32,
    pub qs: [i8; 32],
}

pub fn quantize_f32_to_q8_0(x: &[f32], out: &mut Vec<BlockQ8_0>) {
    out.clear();
    let nb = (x.len() + 31) / 32;
    out.reserve(nb);
    for i in 0..nb {
        let start = i * 32;
        let end = (start + 32).min(x.len());
        let mut amax = 0.0f32;
        for &v in &x[start..end] {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut qs = [0i8; 32];
        for (j, &v) in x[start..end].iter().enumerate() {
            qs[j] = (v * id).round().clamp(-127.0, 127.0) as i8;
        }
        out.push(BlockQ8_0 { d, qs });
    }
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

#[allow(dead_code)]
pub fn quantize_f32_to_q8_k(x: &[f32], out: &mut Vec<BlockQ8K>) {
    out.clear();
    let nb = (x.len() + 255) / 256;
    out.reserve(nb);
    for i in 0..nb {
        let start = i * 256;
        let end = (start + 256).min(x.len());
        let mut amax = 0.0f32;
        for &v in &x[start..end] {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let iscale = if amax != 0.0 { -127.0 / amax } else { 0.0 };
        let d = if iscale != 0.0 { 1.0 / iscale } else { 0.0 };
        let mut qs = [0i8; 256];
        let mut bsums = [0i16; 16];
        for (j, &v) in x[start..end].iter().enumerate() {
            let q = (v * iscale).round().clamp(-127.0, 127.0) as i8;
            qs[j] = q;
            bsums[j / 16] += q as i16;
        }
        out.push(BlockQ8K { d, qs, bsums });
    }
}

// ---------------------------------------------------------------------------
// Exact dequantization
// ---------------------------------------------------------------------------


// ---------------------------------------------------------------------------
// Common 32-element block decoder.
//
// Every generic format reduces to, per 8-element group g in 0..4:
//     value = dl[g] * q[i] + dm[g]        (q: signed byte)
// `blk` is the 256-element superblock for 256-block types (ib32 selects the
// 32-element slice) or the single 32-element block for legacy/IQ4_NL types
// (ib32 ignored). Layouts/formulas follow ggml-common.h + ggml-quants.c.
// ---------------------------------------------------------------------------

pub struct Unpack32 {
    pub dl: [f32; 4],
    pub dm: [f32; 4],
    pub q: [i8; 32],
}

#[inline]
fn put_signed_grid8(grid: u64, signs: u8, out: &mut [i8]) {
    for j in 0..8 {
        let mag = (grid >> (8 * j)) as u8 as i32;
        out[j] = if signs & (1u8 << j) != 0 { -mag } else { mag } as i8;
    }
}

#[inline]
fn put_signed_grid4x2(g1: u32, g2: u32, signs: u8, out: &mut [i8]) {
    for j in 0..4 {
        let m1 = (g1 >> (8 * j)) as u8 as i32;
        let m2 = (g2 >> (8 * j)) as u8 as i32;
        out[j] = if signs & (1u8 << j) != 0 { -m1 } else { m1 } as i8;
        out[j + 4] = if signs & (1u8 << (j + 4)) != 0 { -m2 } else { m2 } as i8;
    }
}

pub fn unpack32(qtype: GgmlType, blk: &[u8], ib32: usize) -> Unpack32 {
    use crate::quant_tables::*;
    let mut u = Unpack32 { dl: [0.0; 4], dm: [0.0; 4], q: [0; 32] };
    match qtype {
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::IQ4NL => {
            let d = rd_f16(blk, 0);
            let (qs_off, m) = match qtype {
                GgmlType::Q4_1 => (4, rd_f16(blk, 2)),
                _ => (2, 0.0),
            };
            u.dl = [d; 4];
            u.dm = [m; 4];
            for j in 0..16 {
                let b = blk[qs_off + j];
                let (lo, hi) = match qtype {
                    GgmlType::IQ4NL => (
                        KVALUES_IQ4NL[(b & 0x0f) as usize],
                        KVALUES_IQ4NL[(b >> 4) as usize],
                    ),
                    GgmlType::Q4_0 => ((b & 0x0f) as i8 - 8, (b >> 4) as i8 - 8),
                    _ => ((b & 0x0f) as i8, (b >> 4) as i8),
                };
                u.q[j] = lo;
                u.q[j + 16] = hi;
            }
        }
        GgmlType::Q5_0 | GgmlType::Q5_1 => {
            let d = rd_f16(blk, 0);
            let (qh_off, qs_off, m) = if qtype == GgmlType::Q5_1 {
                (4, 8, rd_f16(blk, 2))
            } else {
                (2, 6, -16.0 * d)
            };
            let qh = u32::from_le_bytes([blk[qh_off], blk[qh_off + 1], blk[qh_off + 2], blk[qh_off + 3]]);
            u.dl = [d; 4];
            u.dm = [m; 4];
            for j in 0..16 {
                let xh0 = (((qh >> j) << 4) & 0x10) as u8;
                let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
                u.q[j] = ((blk[qs_off + j] & 0x0f) | xh0) as i8;
                u.q[j + 16] = ((blk[qs_off + j] >> 4) | xh1) as i8;
            }
        }
        GgmlType::Q2K => {
            // scales[16] qs[64] d@80 dmin@82; 16-elem subblocks, is = ib32*2 + half
            let d = rd_f16(blk, 80);
            let dmin = rd_f16(blk, 82);
            for half in 0..2 {
                let is = ib32 * 2 + half;
                let sc = blk[is];
                let dl = d * (sc & 0x0f) as f32;
                let dm = -dmin * (sc >> 4) as f32;
                u.dl[half * 2] = dl;
                u.dl[half * 2 + 1] = dl;
                u.dm[half * 2] = dm;
                u.dm[half * 2 + 1] = dm;
                // element e = is*16 + l: n128 = e/128, j = (e%128)/32, shift=2j,
                // q index = n128*32 + (half of j-group)*16 + l
                let n128 = is / 8;
                let j = (is % 8) / 2;
                let shift = 2 * j;
                let qbase = 16 + n128 * 32 + (is % 2) * 16;
                for l in 0..16 {
                    u.q[half * 16 + l] = ((blk[qbase + l] >> shift) & 3) as i8;
                }
            }
        }
        GgmlType::Q3K => {
            // hmask[32] qs[64] scales[12] d@108; 16-elem subblocks
            let d = rd_f16(blk, 108);
            let mut aux = [0u32; 4];
            for i in 0..3 {
                aux[i] = u32::from_le_bytes([blk[96 + 4 * i], blk[97 + 4 * i], blk[98 + 4 * i], blk[99 + 4 * i]]);
            }
            let tmp = aux[2];
            let kmask1 = 0x0303_0303u32;
            let kmask2 = 0x0f0f_0f0fu32;
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2) | ((tmp & kmask1) << 4);
            aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
            let scales: [u8; 16] = [
                aux[0] as u8, (aux[0] >> 8) as u8, (aux[0] >> 16) as u8, (aux[0] >> 24) as u8,
                aux[1] as u8, (aux[1] >> 8) as u8, (aux[1] >> 16) as u8, (aux[1] >> 24) as u8,
                aux[2] as u8, (aux[2] >> 8) as u8, (aux[2] >> 16) as u8, (aux[2] >> 24) as u8,
                aux[3] as u8, (aux[3] >> 8) as u8, (aux[3] >> 16) as u8, (aux[3] >> 24) as u8,
            ];
            for half in 0..2 {
                let is = ib32 * 2 + half;
                let dl = d * (scales[is] as i32 - 32) as f32;
                u.dl[half * 2] = dl;
                u.dl[half * 2 + 1] = dl;
                let n128 = is / 8;
                let j = (is % 8) / 2;
                let shift = 2 * j;
                let m = 1u8 << (is / 2);
                let qbase = 32 + n128 * 32 + (is % 2) * 16;
                // hmask does not advance per 128-chunk; the mask bit does.
                let hbase = (is % 2) * 16;
                for l in 0..16 {
                    let lo = ((blk[qbase + l] >> shift) & 3) as i32;
                    let hi = if blk[hbase + l] & m != 0 { 0 } else { 4 };
                    u.q[half * 16 + l] = (lo - hi) as i8;
                }
            }
        }
        GgmlType::Q8K => {
            let d = rd_f32(blk, 0);
            u.dl = [d; 4];
            for j in 0..32 {
                u.q[j] = blk[4 + ib32 * 32 + j] as i8;
            }
        }
        GgmlType::IQ2XXS => {
            let d = rd_f16(blk, 0);
            let qs = &blk[2 + ib32 * 8..2 + ib32 * 8 + 8];
            let aux0 = u32::from_le_bytes([qs[0], qs[1], qs[2], qs[3]]);
            let aux1 = u32::from_le_bytes([qs[4], qs[5], qs[6], qs[7]]);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            u.dl = [db; 4];
            for l in 0..4 {
                let grid = IQ2XXS_GRID[((aux0 >> (8 * l)) & 0xff) as usize];
                let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                put_signed_grid8(grid, signs, &mut u.q[l * 8..l * 8 + 8]);
            }
        }
        GgmlType::IQ2XS => {
            let d = rd_f16(blk, 0);
            let db = [
                d * (0.5 + (blk[66 + ib32] & 0x0f) as f32) * 0.25,
                d * (0.5 + (blk[66 + ib32] >> 4) as f32) * 0.25,
            ];
            for l in 0..4 {
                u.dl[l] = db[l / 2];
                let q = rd_u16(blk, 2 + (ib32 * 4 + l) * 2);
                let grid = IQ2XS_GRID[(q & 511) as usize];
                let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                put_signed_grid8(grid, signs, &mut u.q[l * 8..l * 8 + 8]);
            }
        }
        GgmlType::IQ2S => {
            let d = rd_f16(blk, 0);
            let db = [
                d * (0.5 + (blk[74 + ib32] & 0x0f) as f32) * 0.25,
                d * (0.5 + (blk[74 + ib32] >> 4) as f32) * 0.25,
            ];
            let qh = blk[66 + ib32] as usize;
            for l in 0..4 {
                u.dl[l] = db[l / 2];
                let idx = blk[2 + ib32 * 4 + l] as usize | ((qh << (8 - 2 * l)) & 0x300);
                let signs = blk[34 + ib32 * 4 + l];
                put_signed_grid8(IQ2S_GRID[idx], signs, &mut u.q[l * 8..l * 8 + 8]);
            }
        }
        GgmlType::IQ3XXS => {
            let d = rd_f16(blk, 0);
            let o = 66 + ib32 * 4;
            let aux = u32::from_le_bytes([blk[o], blk[o + 1], blk[o + 2], blk[o + 3]]);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            u.dl = [db; 4];
            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[blk[2 + ib32 * 8 + 2 * l] as usize];
                let g2 = IQ3XXS_GRID[blk[2 + ib32 * 8 + 2 * l + 1] as usize];
                put_signed_grid4x2(g1, g2, signs, &mut u.q[l * 8..l * 8 + 8]);
            }
        }
        GgmlType::IQ3S => {
            let d = rd_f16(blk, 0);
            let sc = blk[106 + ib32 / 2];
            let nib = if ib32 % 2 == 0 { sc & 0x0f } else { sc >> 4 };
            let db = d * (1 + 2 * nib as i32) as f32;
            u.dl = [db; 4];
            let qh = blk[66 + ib32] as usize;
            for l in 0..4 {
                let i1 = blk[2 + ib32 * 8 + 2 * l] as usize | ((qh << (8 - 2 * l)) & 256);
                let i2 = blk[2 + ib32 * 8 + 2 * l + 1] as usize | ((qh << (7 - 2 * l)) & 256);
                let signs = blk[74 + ib32 * 4 + l];
                put_signed_grid4x2(IQ3S_GRID[i1], IQ3S_GRID[i2], signs, &mut u.q[l * 8..l * 8 + 8]);
            }
        }
        GgmlType::IQ1S => {
            let d = rd_f16(blk, 0);
            let qh = rd_u16(blk, 34 + ib32 * 2);
            let dl = d * (2 * ((qh >> 12) & 7) as i32 + 1) as f32;
            let delta = if qh & 0x8000 != 0 { -0.125 } else { 0.125 };
            u.dl = [dl; 4];
            u.dm = [dl * delta; 4];
            for l in 0..4 {
                let idx = blk[2 + ib32 * 4 + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
                let grid = IQ1S_GRID[idx];
                for j in 0..8 {
                    u.q[l * 8 + j] = (grid >> (8 * j)) as u8 as i8;
                }
            }
        }
        GgmlType::IQ1M => {
            let sc = [
                rd_u16(blk, 48), rd_u16(blk, 50), rd_u16(blk, 52), rd_u16(blk, 54),
            ];
            let scale_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            let d = f16_to_f32(scale_bits);
            let dl1 = d * (2 * ((sc[ib32 / 2] >> (6 * (ib32 % 2))) & 7) as i32 + 1) as f32;
            let dl2 = d * (2 * ((sc[ib32 / 2] >> (6 * (ib32 % 2) + 3)) & 7) as i32 + 1) as f32;
            let qs = &blk[ib32 * 4..ib32 * 4 + 4];
            let qh = &blk[32 + ib32 * 2..32 + ib32 * 2 + 2];
            let idx = [
                qs[0] as usize | (((qh[0] as usize) << 8) & 0x700),
                qs[1] as usize | (((qh[0] as usize) << 4) & 0x700),
                qs[2] as usize | (((qh[1] as usize) << 8) & 0x700),
                qs[3] as usize | (((qh[1] as usize) << 4) & 0x700),
            ];
            let delta = [
                if qh[0] & 0x08 != 0 { -0.125 } else { 0.125 },
                if qh[0] & 0x80 != 0 { -0.125 } else { 0.125 },
                if qh[1] & 0x08 != 0 { -0.125 } else { 0.125 },
                if qh[1] & 0x80 != 0 { -0.125 } else { 0.125 },
            ];
            for l in 0..4 {
                let dl = if l < 2 { dl1 } else { dl2 };
                u.dl[l] = dl;
                u.dm[l] = dl * delta[l];
                let grid = IQ1S_GRID[idx[l]];
                for j in 0..8 {
                    u.q[l * 8 + j] = (grid >> (8 * j)) as u8 as i8;
                }
            }
        }
        _ => unreachable!("unpack32: non-generic type {:?}", qtype),
    }
    u
}

/// Dequantize one generic-type row chunk (cols multiple of block elements).
fn dequantize_generic(qtype: GgmlType, src: &[u8], out: &mut [f32]) {
    let be = qtype.block_elements();
    let bb = qtype.block_bytes();
    let nb = out.len() / be;
    for i in 0..nb {
        let blk = &src[i * bb..(i + 1) * bb];
        let n32 = be / 32;
        for ib32 in 0..n32 {
            let u = unpack32(qtype, blk, ib32);
            let base = i * be + ib32 * 32;
            for g in 0..4 {
                for j in 0..8 {
                    out[base + g * 8 + j] = u.dl[g] * u.q[g * 8 + j] as f32 + u.dm[g];
                }
            }
        }
    }
}

pub fn dequantize_row(qtype: GgmlType, src: &[u8], out: &mut [f32]) {
    let n = out.len();
    match qtype {
        GgmlType::F32 => {
            for (i, y) in out.iter_mut().enumerate() {
                *y = rd_f32(src, i * 4);
            }
        }
        GgmlType::F16 => {
            for (i, y) in out.iter_mut().enumerate() {
                *y = rd_f16(src, i * 2);
            }
        }
        GgmlType::BF16 => {
            for (i, y) in out.iter_mut().enumerate() {
                *y = bf16_to_f32(rd_u16(src, i * 2));
            }
        }
        GgmlType::Q4_0 => {
            let nb = n / 32;
            for i in 0..nb {
                let blk = &src[i * 18..i * 18 + 18];
                let d = rd_f16(blk, 0);
                let base = i * 32;
                for j in 0..16 {
                    let q = blk[2 + j];
                    out[base + j] = ((q & 0x0f) as i32 - 8) as f32 * d;
                    out[base + j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            let nb = n / 32;
            for i in 0..nb {
                let blk = &src[i * 20..i * 20 + 20];
                let d = rd_f16(blk, 0);
                let m = rd_f16(blk, 2);
                let base = i * 32;
                for j in 0..16 {
                    let q = blk[4 + j];
                    out[base + j] = (q & 0x0f) as f32 * d + m;
                    out[base + j + 16] = (q >> 4) as f32 * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            let nb = n / 32;
            for i in 0..nb {
                let blk = &src[i * 34..i * 34 + 34];
                let d = rd_f16(blk, 0);
                let base = i * 32;
                for j in 0..32 {
                    out[base + j] = (blk[2 + j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::Q4K => {
            let nb = n / 256;
            for i in 0..nb {
                let blk = &src[i * 144..i * 144 + 144];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut y = i * 256;
                let mut is = 0usize;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let mm1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let mm2 = dmin * m2 as f32;
                    let q = &qs[j * 32..j * 32 + 32];
                    for l in 0..32 {
                        out[y + l] = d1 * (q[l] & 0x0f) as f32 - mm1;
                        out[y + 32 + l] = d2 * (q[l] >> 4) as f32 - mm2;
                    }
                    y += 64;
                    is += 2;
                }
            }
        }
        GgmlType::Q5K => {
            let nb = n / 256;
            for i in 0..nb {
                let blk = &src[i * 176..i * 176 + 176];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut y = i * 256;
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d1 = d * sc1 as f32;
                    let mm1 = dmin * m1 as f32;
                    let d2 = d * sc2 as f32;
                    let mm2 = dmin * m2 as f32;
                    let ql = &qs[j * 32..j * 32 + 32];
                    for l in 0..32 {
                        let q1 = (ql[l] & 0x0f) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let q2 = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[y + l] = d1 * q1 as f32 - mm1;
                        out[y + 32 + l] = d2 * q2 as f32 - mm2;
                    }
                    y += 64;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6K => {
            let nb = n / 256;
            for i in 0..nb {
                let blk = &src[i * 210..i * 210 + 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = rd_f16(blk, 208);
                let mut y = i * 256;
                for half in 0..2 {
                    let ql_h = &ql[half * 64..half * 64 + 64];
                    let qh_h = &qh[half * 32..half * 32 + 32];
                    let sc_h = &sc[half * 8..half * 8 + 8];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
                        let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
                        let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
                        let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;
                        out[y + l] = d * (sc_h[is] as i8) as f32 * q1 as f32;
                        out[y + l + 32] = d * (sc_h[is + 2] as i8) as f32 * q2 as f32;
                        out[y + l + 64] = d * (sc_h[is + 4] as i8) as f32 * q3 as f32;
                        out[y + l + 96] = d * (sc_h[is + 6] as i8) as f32 * q4 as f32;
                    }
                    y += 128;
                }
            }
        }
        GgmlType::IQ4NL => {
            let nb = n / 32;
            for i in 0..nb {
                let blk = &src[i * 18..i * 18 + 18];
                let d = rd_f16(blk, 0);
                let base = i * 32;
                for j in 0..16 {
                    let q = blk[2 + j];
                    out[base + j] = d * KVALUES_IQ4NL[(q & 0x0f) as usize] as f32;
                    out[base + j + 16] = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::IQ4XS => {
            let nb = n / 256;
            for i in 0..nb {
                let blk = &src[i * 136..i * 136 + 136];
                let d = rd_f16(blk, 0);
                let scales_h = rd_u16(blk, 2);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                        | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let q = &qs[ib * 16..ib * 16 + 16];
                    let base = i * 256 + ib * 32;
                    for j in 0..16 {
                        out[base + j] = dl * KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as f32;
                        out[base + j + 16] = dl * KVALUES_IQ4NL[(q[j] >> 4) as usize] as f32;
                    }
                }
            }
        }
        qt if qt.is_generic() => dequantize_generic(qt, src, out),
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Fused quantized dot products (AVX2+FMA runtime dispatch + scalar fallback)
// ---------------------------------------------------------------------------

#[inline]
pub fn vec_dot_row(
    qtype: GgmlType,
    row: &[u8],
    x_f32: &[f32],
    x_q8_0: &[BlockQ8_0],
    cols: usize,
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { vec_dot_row_avx2(qtype, row, x_f32, x_q8_0, cols) };
        }
    }
    vec_dot_row_scalar(qtype, row, x_f32, x_q8_0, cols)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_ps_avx2(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let sums = _mm_add_ps(s, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(row: &[u8], x: &[f32], cols: usize) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = _mm256_setzero_ps();
    let p = row.as_ptr() as *const f32;
    let xp = x.as_ptr();
    let mut i = 0usize;
    while i + 8 <= cols {
        let a = _mm256_loadu_ps(p.add(i));
        let b = _mm256_loadu_ps(xp.add(i));
        acc = _mm256_fmadd_ps(a, b, acc);
        i += 8;
    }
    let mut sum = hsum_ps_avx2(acc);
    while i < cols {
        sum += *p.add(i) * *xp.add(i);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_i32_avx2(s32: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(s32, 1);
    let lo = _mm256_castsi256_si128(s32);
    let sum128 = _mm_add_epi32(lo, hi);
    let shuf = _mm_shuffle_epi32(sum128, 0b10_11_00_01);
    let s2 = _mm_add_epi32(sum128, shuf);
    let shuf2 = _mm_shuffle_epi32(s2, 0b01_00_11_10);
    _mm_cvtsi128_si32(_mm_add_epi32(s2, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_vec_avx2(va: std::arch::x86_64::__m256i, vb: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let ax = _mm256_sign_epi8(va, va);
    let sy = _mm256_sign_epi8(vb, va);
    let prod = _mm256_maddubs_epi16(ax, sy);
    let s32 = _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
    hsum_i32_avx2(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_i8_32(a: *const i8, b: *const i8) -> i32 {
    use std::arch::x86_64::*;
    let va = _mm256_loadu_si256(a as *const __m256i);
    let vb = _mm256_loadu_si256(b as *const __m256i);
    dot_i8_vec_avx2(va, vb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_u8_i8_32(vu: std::arch::x86_64::__m256i, vb: std::arch::x86_64::__m256i) -> (i32, i32) {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let ones8 = _mm256_set1_epi8(1);
    let prod = _mm256_maddubs_epi16(vu, vb);
    let psum = hsum_i32_avx2(_mm256_madd_epi16(prod, ones16));
    let xsum16 = _mm256_maddubs_epi16(ones8, vb);
    let xsum = hsum_i32_avx2(_mm256_madd_epi16(xsum16, ones16));
    (psum, xsum)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_i8_i8_halves(va: std::arch::x86_64::__m256i, vb: std::arch::x86_64::__m256i) -> (i32, i32) {
    use std::arch::x86_64::*;
    let ax = _mm256_sign_epi8(va, va);
    let sy = _mm256_sign_epi8(vb, va);
    let prod = _mm256_maddubs_epi16(ax, sy);
    let s32 = _mm256_madd_epi16(prod, _mm256_set1_epi16(1));
    let lo = _mm256_castsi256_si128(s32);
    let hi = _mm256_extracti128_si256(s32, 1);
    let hsum128 = |v: __m128i| -> i32 {
        let s1 = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b10_11_00_01));
        _mm_cvtsi128_si32(_mm_add_epi32(s1, _mm_shuffle_epi32(s1, 0b01_00_11_10)))
    };
    (hsum128(lo), hsum128(hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn vec_dot_row_avx2(
    qtype: GgmlType,
    row: &[u8],
    x_f32: &[f32],
    x_q8_0: &[BlockQ8_0],
    cols: usize,
) -> f32 {
    use std::arch::x86_64::*;
    match qtype {
        GgmlType::F32 => dot_f32_avx2(row, x_f32, cols),
        GgmlType::Q8_0 => {
            let nb = cols / 32;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = row.as_ptr().add(i * 34);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let isum = dot_i8_i8_32(blk.add(2) as *const i8, x_q8_0[i].qs.as_ptr());
                sum += d * x_q8_0[i].d * isum as f32;
            }
            sum
        }
        GgmlType::Q4_0 => {
            let nb = cols / 32;
            let mask = _mm_set1_epi8(0x0f);
            let off8 = _mm256_set1_epi8(8);
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = row.as_ptr().add(i * 18);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let qs16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let lo = _mm_and_si128(qs16, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(qs16, 4), mask);
                let q32 = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), off8);
                let vb = _mm256_loadu_si256(x_q8_0[i].qs.as_ptr() as *const __m256i);
                sum += d * x_q8_0[i].d * dot_i8_vec_avx2(q32, vb) as f32;
            }
            sum
        }
        GgmlType::IQ4NL => {
            let nb = cols / 32;
            let mask = _mm_set1_epi8(0x0f);
            let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
            let lut256 = _mm256_broadcastsi128_si256(lut128);
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = row.as_ptr().add(i * 18);
                let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)]));
                let qs16 = _mm_loadu_si128(blk.add(2) as *const __m128i);
                let lo = _mm_and_si128(qs16, mask);
                let hi = _mm_and_si128(_mm_srli_epi16(qs16, 4), mask);
                let w32 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi, lo));
                let vb = _mm256_loadu_si256(x_q8_0[i].qs.as_ptr() as *const __m256i);
                sum += d * x_q8_0[i].d * dot_i8_vec_avx2(w32, vb) as f32;
            }
            sum
        }
        GgmlType::IQ4XS => {
            let nb = cols / 256;
            let mask = _mm_set1_epi8(0x0f);
            let lut128 = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
            let lut256 = _mm256_broadcastsi128_si256(lut128);
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 136..i * 136 + 136];
                let d = rd_f16(blk, 0);
                let scales_h = rd_u16(blk, 2);
                let scales_l = &blk[4..8];
                let qs = blk.as_ptr().add(8);
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                        | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let qs16 = _mm_loadu_si128(qs.add(ib * 16) as *const __m128i);
                    let lo = _mm_and_si128(qs16, mask);
                    let hi = _mm_and_si128(_mm_srli_epi16(qs16, 4), mask);
                    let w32 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi, lo));
                    let xb = &x_q8_0[i * 8 + ib];
                    let vb = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
                    sum += dl * xb.d * dot_i8_vec_avx2(w32, vb) as f32;
                }
            }
            sum
        }
        GgmlType::Q4K => {
            let nb = cols / 256;
            let mask32 = _mm256_set1_epi8(0x0f);
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 144..i * 144 + 144];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qs = blk.as_ptr().add(16);
                let mut is = 0usize;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let q32 = _mm256_loadu_si256(qs.add(j * 32) as *const __m256i);
                    let lo = _mm256_and_si256(q32, mask32);
                    let hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask32);
                    let xb1 = &x_q8_0[i * 8 + j * 2];
                    let xb2 = &x_q8_0[i * 8 + j * 2 + 1];
                    let (p1, s1) = dot_u8_i8_32(lo, _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i));
                    let (p2, s2) = dot_u8_i8_32(hi, _mm256_loadu_si256(xb2.qs.as_ptr() as *const __m256i));
                    sum += xb1.d * (d * sc1 as f32 * p1 as f32 - dmin * m1 as f32 * s1 as f32);
                    sum += xb2.d * (d * sc2 as f32 * p2 as f32 - dmin * m2 as f32 * s2 as f32);
                    is += 2;
                }
            }
            sum
        }
        GgmlType::Q5K => {
            let nb = cols / 256;
            let mask32 = _mm256_set1_epi8(0x0f);
            let zero = _mm256_setzero_si256();
            let bit16 = _mm256_set1_epi8(16);
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 176..i * 176 + 176];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qh32 = _mm256_loadu_si256(blk.as_ptr().add(16) as *const __m256i);
                let qs = blk.as_ptr().add(48);
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let q32 = _mm256_loadu_si256(qs.add(j * 32) as *const __m256i);
                    let h1_nz = _mm256_cmpeq_epi8(_mm256_and_si256(qh32, _mm256_set1_epi8(u1 as i8)), zero);
                    let h2_nz = _mm256_cmpeq_epi8(_mm256_and_si256(qh32, _mm256_set1_epi8(u2 as i8)), zero);
                    let lo = _mm256_or_si256(_mm256_and_si256(q32, mask32), _mm256_andnot_si256(h1_nz, bit16));
                    let hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q32, 4), mask32), _mm256_andnot_si256(h2_nz, bit16));
                    let xb1 = &x_q8_0[i * 8 + j * 2];
                    let xb2 = &x_q8_0[i * 8 + j * 2 + 1];
                    let (p1, s1) = dot_u8_i8_32(lo, _mm256_loadu_si256(xb1.qs.as_ptr() as *const __m256i));
                    let (p2, s2) = dot_u8_i8_32(hi, _mm256_loadu_si256(xb2.qs.as_ptr() as *const __m256i));
                    sum += xb1.d * (d * sc1 as f32 * p1 as f32 - dmin * m1 as f32 * s1 as f32);
                    sum += xb2.d * (d * sc2 as f32 * p2 as f32 - dmin * m2 as f32 * s2 as f32);
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            sum
        }
        GgmlType::Q6K => {
            let nb = cols / 256;
            let mask4 = _mm256_set1_epi8(0x0f);
            let mask2 = _mm256_set1_epi8(0x03);
            let off32 = _mm256_set1_epi8(32);
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 210..i * 210 + 210];
                let ql = blk.as_ptr();
                let qh = blk.as_ptr().add(128);
                let sc = &blk[192..208];
                let d = rd_f16(blk, 208);
                for half in 0..2 {
                    let ql0 = _mm256_loadu_si256(ql.add(half * 64) as *const __m256i);
                    let ql1 = _mm256_loadu_si256(ql.add(half * 64 + 32) as *const __m256i);
                    let qhv = _mm256_loadu_si256(qh.add(half * 32) as *const __m256i);
                    let q1 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, mask4), _mm256_slli_epi16(_mm256_and_si256(qhv, mask2), 4)), off32);
                    let q2 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, mask4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask2), 4)), off32);
                    let q3 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask2), 4)), off32);
                    let q4 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask2), 4)), off32);
                    let sc_h = &sc[half * 8..half * 8 + 8];
                    let b0 = &x_q8_0[i * 8 + half * 4];
                    let b1 = &x_q8_0[i * 8 + half * 4 + 1];
                    let b2 = &x_q8_0[i * 8 + half * 4 + 2];
                    let b3 = &x_q8_0[i * 8 + half * 4 + 3];
                    let (a0, c0) = dot_i8_i8_halves(q1, _mm256_loadu_si256(b0.qs.as_ptr() as *const __m256i));
                    let (a1, c1) = dot_i8_i8_halves(q2, _mm256_loadu_si256(b1.qs.as_ptr() as *const __m256i));
                    let (a2, c2) = dot_i8_i8_halves(q3, _mm256_loadu_si256(b2.qs.as_ptr() as *const __m256i));
                    let (a3, c3) = dot_i8_i8_halves(q4, _mm256_loadu_si256(b3.qs.as_ptr() as *const __m256i));
                    let p0 = (sc_h[0] as i8) as f32 * a0 as f32 + (sc_h[1] as i8) as f32 * c0 as f32;
                    let p1 = (sc_h[2] as i8) as f32 * a1 as f32 + (sc_h[3] as i8) as f32 * c1 as f32;
                    let p2 = (sc_h[4] as i8) as f32 * a2 as f32 + (sc_h[5] as i8) as f32 * c2 as f32;
                    let p3 = (sc_h[6] as i8) as f32 * a3 as f32 + (sc_h[7] as i8) as f32 * c3 as f32;
                    sum += d * (p0 * b0.d + p1 * b1.d + p2 * b2.d + p3 * b3.d);
                }
            }
            sum
        }
        qt if qt.is_generic() => {
            let be = qt.block_elements();
            let bb = qt.block_bytes();
            let nb = cols / be;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * bb..(i + 1) * bb];
                for ib32 in 0..be / 32 {
                    let u = unpack32(qt, blk, ib32);
                    let xb = &x_q8_0[i * (be / 32) + ib32];
                    let w32 = _mm256_loadu_si256(u.q.as_ptr() as *const __m256i);
                    let vb = _mm256_loadu_si256(xb.qs.as_ptr() as *const __m256i);
                    // Per-8-group integer dots via two 16-wide halves split again scalarly for dm.
                    let isum = dot_i8_vec_avx2(w32, vb);
                    let mut acc = 0.0f32;
                    if u.dl == [u.dl[0]; 4] {
                        acc = u.dl[0] * isum as f32;
                    } else {
                        for g in 0..4 {
                            let mut gs = 0i32;
                            for j in 0..8 { gs += u.q[g * 8 + j] as i32 * xb.qs[g * 8 + j] as i32; }
                            acc += u.dl[g] * gs as f32;
                        }
                    }
                    for g in 0..4 {
                        if u.dm[g] != 0.0 {
                            let xs: i32 = xb.qs[g * 8..g * 8 + 8].iter().map(|&v| v as i32).sum();
                            acc += u.dm[g] * xs as f32;
                        }
                    }
                    sum += xb.d * acc;
                }
            }
            sum
        }
        _ => vec_dot_row_scalar(qtype, row, x_f32, x_q8_0, cols),
    }
}

pub fn vec_dot_row_scalar(
    qtype: GgmlType,
    row: &[u8],
    x_f32: &[f32],
    x_q8_0: &[BlockQ8_0],
    cols: usize,
) -> f32 {
    match qtype {
        GgmlType::F32 => {
            let mut sum = 0.0f32;
            for i in 0..cols {
                sum += rd_f32(row, i * 4) * x_f32[i];
            }
            sum
        }
        GgmlType::F16 => {
            let mut sum = 0.0f32;
            for i in 0..cols {
                sum += rd_f16(row, i * 2) * x_f32[i];
            }
            sum
        }
        GgmlType::BF16 => {
            let mut sum = 0.0f32;
            for i in 0..cols {
                sum += bf16_to_f32(rd_u16(row, i * 2)) * x_f32[i];
            }
            sum
        }
        GgmlType::Q4_0 => {
            let nb = cols / 32;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 18..i * 18 + 18];
                let d = rd_f16(blk, 0);
                let xb = &x_q8_0[i];
                let mut isum = 0i32;
                for j in 0..16 {
                    let q = blk[2 + j];
                    isum += ((q & 0x0f) as i32 - 8) * xb.qs[j] as i32;
                    isum += ((q >> 4) as i32 - 8) * xb.qs[j + 16] as i32;
                }
                sum += d * xb.d * isum as f32;
            }
            sum
        }
        GgmlType::Q4_1 => {
            let nb = cols / 32;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 20..i * 20 + 20];
                let d = rd_f16(blk, 0);
                let m = rd_f16(blk, 2);
                let xb = &x_q8_0[i];
                let mut isum = 0i32;
                let mut qsum = 0i32;
                for j in 0..16 {
                    let q = blk[4 + j];
                    let x0 = xb.qs[j] as i32;
                    let x1 = xb.qs[j + 16] as i32;
                    isum += (q & 0x0f) as i32 * x0 + (q >> 4) as i32 * x1;
                    qsum += x0 + x1;
                }
                sum += (d * isum as f32 + m * qsum as f32) * xb.d;
            }
            sum
        }
        GgmlType::Q8_0 => {
            let nb = cols / 32;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 34..i * 34 + 34];
                let d = rd_f16(blk, 0);
                let xb = &x_q8_0[i];
                let mut isum = 0i32;
                for j in 0..32 {
                    isum += (blk[2 + j] as i8) as i32 * xb.qs[j] as i32;
                }
                sum += d * xb.d * isum as f32;
            }
            sum
        }
        GgmlType::Q4K => {
            let nb = cols / 256;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 144..i * 144 + 144];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut is = 0usize;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let q = &qs[j * 32..j * 32 + 32];
                    let xb1 = &x_q8_0[i * 8 + j * 2];
                    let xb2 = &x_q8_0[i * 8 + j * 2 + 1];
                    let mut p1 = 0i32;
                    let mut s1 = 0i32;
                    let mut p2 = 0i32;
                    let mut s2 = 0i32;
                    for l in 0..32 {
                        let x1 = xb1.qs[l] as i32;
                        let x2 = xb2.qs[l] as i32;
                        p1 += (q[l] & 0x0f) as i32 * x1;
                        s1 += x1;
                        p2 += (q[l] >> 4) as i32 * x2;
                        s2 += x2;
                    }
                    sum += xb1.d * (d * sc1 as f32 * p1 as f32 - dmin * m1 as f32 * s1 as f32);
                    sum += xb2.d * (d * sc2 as f32 * p2 as f32 - dmin * m2 as f32 * s2 as f32);
                    is += 2;
                }
            }
            sum
        }
        GgmlType::Q5K => {
            let nb = cols / 256;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 176..i * 176 + 176];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for j in 0..4 {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let ql = &qs[j * 32..j * 32 + 32];
                    let xb1 = &x_q8_0[i * 8 + j * 2];
                    let xb2 = &x_q8_0[i * 8 + j * 2 + 1];
                    let mut p1 = 0i32;
                    let mut s1 = 0i32;
                    let mut p2 = 0i32;
                    let mut s2 = 0i32;
                    for l in 0..32 {
                        let q1 = (ql[l] & 0x0f) as i32 + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        let q2 = (ql[l] >> 4) as i32 + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        let x1 = xb1.qs[l] as i32;
                        let x2 = xb2.qs[l] as i32;
                        p1 += q1 * x1;
                        s1 += x1;
                        p2 += q2 * x2;
                        s2 += x2;
                    }
                    sum += xb1.d * (d * sc1 as f32 * p1 as f32 - dmin * m1 as f32 * s1 as f32);
                    sum += xb2.d * (d * sc2 as f32 * p2 as f32 - dmin * m2 as f32 * s2 as f32);
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            sum
        }
        GgmlType::Q6K => {
            let nb = cols / 256;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 210..i * 210 + 210];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = rd_f16(blk, 208);
                for half in 0..2 {
                    let ql_h = &ql[half * 64..half * 64 + 64];
                    let qh_h = &qh[half * 32..half * 32 + 32];
                    let sc_h = &sc[half * 8..half * 8 + 8];
                    let b0 = &x_q8_0[i * 8 + half * 4];
                    let b1 = &x_q8_0[i * 8 + half * 4 + 1];
                    let b2 = &x_q8_0[i * 8 + half * 4 + 2];
                    let b3 = &x_q8_0[i * 8 + half * 4 + 3];
                    let mut p0 = 0.0f32;
                    let mut p1 = 0.0f32;
                    let mut p2 = 0.0f32;
                    let mut p3 = 0.0f32;
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = (((ql_h[l] & 0x0f) | ((qh_h[l] & 0x03) << 4)) as i32) - 32;
                        let q2 = (((ql_h[l + 32] & 0x0f) | (((qh_h[l] >> 2) & 0x03) << 4)) as i32) - 32;
                        let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i32) - 32;
                        let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i32) - 32;
                        p0 += (sc_h[is] as i8) as f32 * (q1 * b0.qs[l] as i32) as f32;
                        p1 += (sc_h[is + 2] as i8) as f32 * (q2 * b1.qs[l] as i32) as f32;
                        p2 += (sc_h[is + 4] as i8) as f32 * (q3 * b2.qs[l] as i32) as f32;
                        p3 += (sc_h[is + 6] as i8) as f32 * (q4 * b3.qs[l] as i32) as f32;
                    }
                    sum += d * (p0 * b0.d + p1 * b1.d + p2 * b2.d + p3 * b3.d);
                }
            }
            sum
        }
        GgmlType::IQ4NL => {
            let nb = cols / 32;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 18..i * 18 + 18];
                let d = rd_f16(blk, 0);
                let xb = &x_q8_0[i];
                let mut isum = 0i32;
                for j in 0..16 {
                    let q = blk[2 + j];
                    isum += KVALUES_IQ4NL[(q & 0x0f) as usize] as i32 * xb.qs[j] as i32;
                    isum += KVALUES_IQ4NL[(q >> 4) as usize] as i32 * xb.qs[j + 16] as i32;
                }
                sum += d * xb.d * isum as f32;
            }
            sum
        }
        GgmlType::IQ4XS => {
            let nb = cols / 256;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * 136..i * 136 + 136];
                let d = rd_f16(blk, 0);
                let scales_h = rd_u16(blk, 2);
                let scales_l = &blk[4..8];
                let qs = &blk[8..136];
                for ib in 0..8 {
                    let ls = (((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0f) as i32)
                        | ((((scales_h >> (2 * ib)) & 0x03) as i32) << 4);
                    let dl = d * (ls - 32) as f32;
                    let q = &qs[ib * 16..ib * 16 + 16];
                    let xb = &x_q8_0[i * 8 + ib];
                    let mut isum = 0i32;
                    for j in 0..16 {
                        isum += KVALUES_IQ4NL[(q[j] & 0x0f) as usize] as i32 * xb.qs[j] as i32;
                        isum += KVALUES_IQ4NL[(q[j] >> 4) as usize] as i32 * xb.qs[j + 16] as i32;
                    }
                    sum += dl * xb.d * isum as f32;
                }
            }
            sum
        }
        qt if qt.is_generic() => {
            let be = qt.block_elements();
            let bb = qt.block_bytes();
            let nb = cols / be;
            let mut sum = 0.0f32;
            for i in 0..nb {
                let blk = &row[i * bb..(i + 1) * bb];
                for ib32 in 0..be / 32 {
                    let u = unpack32(qt, blk, ib32);
                    let xb = &x_q8_0[i * (be / 32) + ib32];
                    let mut acc = 0.0f32;
                    for g in 0..4 {
                        let mut gs = 0i32;
                        let mut xs = 0i32;
                        for j in 0..8 {
                            gs += u.q[g * 8 + j] as i32 * xb.qs[g * 8 + j] as i32;
                            xs += xb.qs[g * 8 + j] as i32;
                        }
                        acc += u.dl[g] * gs as f32 + u.dm[g] * xs as f32;
                    }
                    sum += xb.d * acc;
                }
            }
            sum
        }
        _ => unreachable!(),
    }
}

/// Encode a dense `f32` slice (`src.len() % 256 == 0`) into GGML `Q4_K` (`144 B` / `256` elems).
/// Matches `dequantize_row(GgmlType::Q4K, ...)` and GPU `q4_gemm_q4_k_*` superblock layout.
pub fn quantize_f32_to_q4_k(src: &[f32], out: &mut Vec<u8>) {
    assert_eq!(src.len() % 256, 0, "Q4_K requires cols % 256 == 0");
    out.clear();
    out.reserve((src.len() / 256) * 144);
    for sb in src.chunks_exact(256) {
        let mut steps = [0.0f32; 8];
        let mut mins = [0.0f32; 8];
        let mut max_step = 0.0f32;
        let mut max_min = 0.0f32;
        for is in 0..8 {
            let seg = &sb[is * 32..(is + 1) * 32];
            let mut mn = 0.0f32;
            let mut mx = 0.0f32;
            for &v in seg {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            let step = (mx - mn) / 15.0;
            let mpos = -mn;
            steps[is] = step;
            mins[is] = mpos;
            if step > max_step {
                max_step = step;
            }
            if mpos > max_min {
                max_min = mpos;
            }
        }
        let d_bits = if max_step > 0.0 { f32_to_f16(max_step / 63.0) } else { 0 };
        let dmin_bits = if max_min > 0.0 { f32_to_f16(max_min / 63.0) } else { 0 };
        let d = f16_to_f32(d_bits);
        let dmin = f16_to_f32(dmin_bits);
        let mut sc = [0u8; 8];
        let mut mn = [0u8; 8];
        for is in 0..8 {
            sc[is] = if d > 0.0 {
                (steps[is] / d).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
            mn[is] = if dmin > 0.0 {
                (mins[is] / dmin).round().clamp(0.0, 63.0) as u8
            } else {
                0
            };
        }
        let mut scales = [0u8; 12];
        for j in 0..4 {
            scales[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
            scales[j + 4] = (mn[j] & 63) | ((mn[j + 4] >> 4) << 6);
            scales[j + 8] = (sc[j + 4] & 0x0f) | ((mn[j + 4] & 0x0f) << 4);
        }
        let mut qs = [0u8; 128];
        for j in 0..4 {
            let is1 = 2 * j;
            let is2 = is1 + 1;
            let d1 = d * sc[is1] as f32;
            let mm1 = dmin * mn[is1] as f32;
            let d2 = d * sc[is2] as f32;
            let mm2 = dmin * mn[is2] as f32;
            for l in 0..32 {
                let q1 = if d1 > 0.0 {
                    ((sb[j * 64 + l] + mm1) / d1).round().clamp(0.0, 15.0) as u8
                } else {
                    0
                };
                let q2 = if d2 > 0.0 {
                    ((sb[j * 64 + 32 + l] + mm2) / d2).round().clamp(0.0, 15.0) as u8
                } else {
                    0
                };
                qs[j * 32 + l] = q1 | (q2 << 4);
            }
        }
        out.extend_from_slice(&d_bits.to_le_bytes());
        out.extend_from_slice(&dmin_bits.to_le_bytes());
        out.extend_from_slice(&scales);
        out.extend_from_slice(&qs);
    }
}

/// Encode a dense `f32` slice (`src.len() % 256 == 0`) into GGML `Q3_K` (`110 B` / `256` elems).
/// Matches `unpack32(GgmlType::Q3K, ...)` and GPU `q4_gemm_q3_k_*` / `q4_ffn_gu_q8_q3_k_b8_soa` layout.
pub fn quantize_f32_to_q3_k(src: &[f32], out: &mut Vec<u8>) {
    assert_eq!(src.len() % 256, 0, "Q3_K requires cols % 256 == 0");
    out.clear();
    out.reserve((src.len() / 256) * 110);
    for sb in src.chunks_exact(256) {
        let mut raw_scales = [0.0f32; 16];
        let mut max_abs_scale = 0.0f32;
        for is in 0..16 {
            let seg = &sb[is * 16..(is + 1) * 16];
            let mut max_v = 0.0f32;
            let mut min_v = 0.0f32;
            let mut sum_x2 = 0.0f32;
            for &v in seg {
                if v > max_v {
                    max_v = v;
                }
                if v < min_v {
                    min_v = v;
                }
                sum_x2 += v * v;
            }
            if sum_x2 == 0.0 {
                raw_scales[is] = 0.0;
                continue;
            }
            // Signed codes lie in `-4..=3`; picking negative sub-scale flips the `-4` pole onto `+max_v`.
            let mut sc = if -min_v >= max_v {
                -min_v / 4.0
            } else {
                -max_v / 4.0
            };
            if sc != 0.0 {
                let mut sum_qx = 0.0f32;
                let mut sum_q2 = 0.0f32;
                let inv = 1.0 / sc;
                for &v in seg {
                    let q = (v * inv).round().clamp(-4.0, 3.0);
                    sum_qx += q * v;
                    sum_q2 += q * q;
                }
                if sum_q2 > 0.0 {
                    sc = sum_qx / sum_q2;
                }
            }
            raw_scales[is] = sc;
            let a = sc.abs();
            if a > max_abs_scale {
                max_abs_scale = a;
            }
        }
        let d_bits = if max_abs_scale > 0.0 {
            f32_to_f16(max_abs_scale / 31.0)
        } else {
            0
        };
        let d = f16_to_f32(d_bits);
        let mut su = [32u8; 16];
        let mut hmask = [0u8; 32];
        let mut qs = [0u8; 64];
        for is in 0..16 {
            let s_int = if d > 0.0 {
                (raw_scales[is] / d).round().clamp(-32.0, 31.0) as i32
            } else {
                0
            };
            su[is] = (s_int + 32) as u8;
            let dl = d * s_int as f32;
            let n128 = is / 8;
            let j = (is % 8) / 2;
            let shift = 2 * j;
            let m = 1u8 << (is / 2);
            let qbase = n128 * 32 + (is % 2) * 16;
            let hbase = (is % 2) * 16;
            let seg = &sb[is * 16..(is + 1) * 16];
            for l in 0..16 {
                let q_signed = if dl.abs() > 0.0 {
                    (seg[l] / dl).round().clamp(-4.0, 3.0) as i32
                } else {
                    0
                };
                let u_code = (q_signed + 4) as u8; // 0..=7
                qs[qbase + l] |= (u_code & 0x03) << shift;
                if (u_code & 0x04) != 0 {
                    hmask[hbase + l] |= m;
                }
            }
        }
        let mut scales = [0u8; 12];
        for i in 0..4 {
            scales[i] = (su[i] & 0x0f) | ((su[8 + i] & 0x0f) << 4);
            scales[4 + i] = (su[4 + i] & 0x0f) | ((su[12 + i] & 0x0f) << 4);
            scales[8 + i] = ((su[i] >> 4) & 0x03)
                | (((su[4 + i] >> 4) & 0x03) << 2)
                | (((su[8 + i] >> 4) & 0x03) << 4)
                | (((su[12 + i] >> 4) & 0x03) << 6);
        }
        out.extend_from_slice(&hmask);
        out.extend_from_slice(&qs);
        out.extend_from_slice(&scales);
        out.extend_from_slice(&d_bits.to_le_bytes());
    }
}

#[cfg(test)]
pub fn pack_q8_0(src: &[f32]) -> Vec<u8> {
    assert!(src.len() % 32 == 0);
    let mut out = Vec::with_capacity((src.len() / 32) * 34);
    for chunk in src.chunks_exact(32) {
        let mut amax = 0.0f32;
        for &v in chunk {
            amax = amax.max(v.abs());
        }
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in chunk {
            out.push(((v * id).round().clamp(-127.0, 127.0) as i8) as u8);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_vec_dot_accuracy() {
        for cols in [256usize, 2048usize] {
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.13).sin()) * 0.8).collect();
        let w: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.29).cos()) * 0.5).collect();
        let mut xq = Vec::new();
        quantize_f32_to_q8_0(&x, &mut xq);

        // F32 exact
        let mut w_f32 = Vec::new();
        for &v in &w {
            w_f32.extend_from_slice(&v.to_le_bytes());
        }
        let ref_dot: f32 = w.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        assert!((vec_dot_row(GgmlType::F32, &w_f32, &x, &xq, cols) - ref_dot).abs() < 1e-3);

        // Q8_0
        let w_q8 = pack_q8_0(&w);
        let mut deq = vec![0.0f32; cols];
        dequantize_row(GgmlType::Q8_0, &w_q8, &mut deq);
        let deq_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        assert!((vec_dot_row(GgmlType::Q8_0, &w_q8, &x, &xq, cols) - deq_dot).abs() < 0.2);

        // Q4_0, Q4_1, Q4K, Q5K, Q6K, IQ4NL, IQ4XS, F16, BF16 synthetic block dequant vs vec_dot consistency
        let mut rng = 0x1234_5678u32;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng >> 24) as u8
        };
        for qt in [
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::IQ4NL,
            GgmlType::IQ4XS,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q8K,
            GgmlType::IQ1S,
            GgmlType::IQ1M,
            GgmlType::IQ2XXS,
            GgmlType::IQ2XS,
            GgmlType::IQ2S,
            GgmlType::IQ3XXS,
            GgmlType::IQ3S,
            GgmlType::F16,
            GgmlType::BF16,
        ] {
            let mut raw = vec![0u8; qt.row_bytes(cols)];
            let nb = cols / qt.block_elements();
            for bi in 0..nb {
                let bb = qt.block_bytes();
                let b = &mut raw[bi * bb..(bi + 1) * bb];
                for byte in b.iter_mut() {
                    *byte = next_u8();
                }
                let d_bits = f32_to_f16(0.02);
                match qt {
                    GgmlType::Q6K => {
                        b[208] = d_bits as u8;
                        b[209] = (d_bits >> 8) as u8;
                    }
                    GgmlType::F16 => {
                        let v = f32_to_f16((bi as f32 - (cols / 2) as f32) * 0.001);
                        b[0] = v as u8;
                        b[1] = (v >> 8) as u8;
                    }
                    GgmlType::BF16 => {
                        let v = (((bi as f32 - (cols / 2) as f32) * 0.001).to_bits() >> 16) as u16;
                        b[0] = v as u8;
                        b[1] = (v >> 8) as u8;
                    }
                    GgmlType::Q2K => {
                        b[80] = d_bits as u8; b[81] = (d_bits >> 8) as u8;
                        let m_bits = f32_to_f16(0.01);
                        b[82] = m_bits as u8; b[83] = (m_bits >> 8) as u8;
                    }
                    GgmlType::Q3K => {
                        let s_bits = f32_to_f16(0.001);
                        b[108] = s_bits as u8; b[109] = (s_bits >> 8) as u8;
                    }
                    GgmlType::Q8K => {
                        b[0..4].copy_from_slice(&0.001f32.to_le_bytes());
                    }
                    GgmlType::IQ3S => {
                        let s_bits = f32_to_f16(0.001);
                        b[0] = s_bits as u8; b[1] = (s_bits >> 8) as u8;
                    }
                    GgmlType::IQ1M => {
                        // Pack d=0.02 into the scale nibbles (ggml iq1_m layout).
                        let big_d = d_bits;
                        let mut sc = [0u16; 4];
                        for i in 0..4 { sc[i] = (b[48 + 2 * i] as u16) | ((b[49 + 2 * i] as u16) << 8); }
                        sc[0] = (sc[0] & 0x0fff) | ((big_d & 0x000f) << 12);
                        sc[1] = (sc[1] & 0xf0ff) | ((big_d & 0x00f0) << 8);
                        sc[2] = (sc[2] & 0xff0f) | ((big_d & 0x0f00) << 4);
                        sc[3] = (sc[3] & 0x0fff) | (big_d & 0xf000);
                        for i in 0..4 {
                            b[48 + 2 * i] = sc[i] as u8;
                            b[49 + 2 * i] = (sc[i] >> 8) as u8;
                        }
                    }
                    _ => {
                        b[0] = d_bits as u8;
                        b[1] = (d_bits >> 8) as u8;
                        if matches!(qt, GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4K | GgmlType::Q5K) {
                            let m_bits = f32_to_f16(0.01);
                            b[2] = m_bits as u8;
                            b[3] = (m_bits >> 8) as u8;
                        }
                    }
                }
            }
            let mut deq_row = vec![0.0f32; cols];
            dequantize_row(qt, &raw, &mut deq_row);
            let exact: f32 = deq_row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let qdot = vec_dot_row(qt, &raw, &x, &xq, cols);
            let tol = (exact.abs() * 0.06).max(0.5);
            assert!(
                (qdot - exact).abs() <= tol,
                "cols={} {:?}: qdot={} exact={} diff={}",
                cols, qt, qdot, exact, (qdot - exact).abs()
            );
            // Also verify AVX2 matches scalar reference tightly!
            let sdot = vec_dot_row_scalar(qt, &raw, &x, &xq, cols);
            assert!(
                (qdot - sdot).abs() <= 1e-2 * sdot.abs().max(1.0),
                "cols={} {:?}: avx2={} scalar={}",
                cols, qt, qdot, sdot
            );
        }
        }
    }

    /// Golden values produced by ggml's own dequantize_row_* (llama.cpp
    /// ggml-quants.c) on block bytes b[i] = (i*37+11)&0xff with scale fields
    /// overwritten as in `golden_block`. Indices [0,1,7,8,15,16,31,32,63,64,
    /// 127,128,255] (256-block) or [0,1,15,16,31] (32-block), then sum and
    /// index-weighted sum.
    #[test]
    fn ggml_golden_dequant() {
        fn golden_block(qt: GgmlType) -> Vec<u8> {
            let bb = qt.block_bytes();
            let mut b: Vec<u8> = (0..bb).map(|i| ((i * 37 + 11) & 0xff) as u8).collect();
            let setd = |b: &mut [u8], off: usize, v: f32| {
                let h = f32_to_f16(v);
                b[off] = h as u8;
                b[off + 1] = (h >> 8) as u8;
            };
            match qt {
                GgmlType::Q5_0 => setd(&mut b, 0, 0.02),
                GgmlType::Q5_1 => { setd(&mut b, 0, 0.02); setd(&mut b, 2, 0.01); }
                GgmlType::Q2K => { setd(&mut b, 80, 0.02); setd(&mut b, 82, 0.01); }
                GgmlType::Q3K => setd(&mut b, 108, 0.001),
                GgmlType::IQ3S => setd(&mut b, 0, 0.001),
                GgmlType::Q8K => b[0..4].copy_from_slice(&0.001f32.to_le_bytes()),
                GgmlType::IQ1M => {
                    let big_d = f32_to_f16(0.02);
                    let mut sc = [0u16; 4];
                    for i in 0..4 { sc[i] = (b[48 + 2 * i] as u16) | ((b[49 + 2 * i] as u16) << 8); }
                    sc[0] = (sc[0] & 0x0fff) | ((big_d & 0x000f) << 12);
                    sc[1] = (sc[1] & 0xf0ff) | ((big_d & 0x00f0) << 8);
                    sc[2] = (sc[2] & 0xff0f) | ((big_d & 0x0f00) << 4);
                    sc[3] = (sc[3] & 0x0fff) | (big_d & 0xf000);
                    for i in 0..4 {
                        b[48 + 2 * i] = sc[i] as u8;
                        b[49 + 2 * i] = (sc[i] >> 8) as u8;
                    }
                }
                _ => setd(&mut b, 0, 0.02),
            }
            b
        }
        let cases: &[(GgmlType, &[f64])] = &[
            (GgmlType::Q5_0, &[0.180038452,-0.0400085449,-0.24005127,0.280059814,0.0200042725,0.300064087,2.24047852]),
            (GgmlType::Q5_1, &[0.390083313,0.490104675,0.61013031,0.390083313,0.110023499,10.422226,163.334885]),
            (GgmlType::Q2K, &[0.660140991,0.0,0.440093994,0.660140991,0.440093994,-0.0300064087,-0.0300064087,0.150032043,0.130027771,0.210044861,0.840179443,0.150032043,0.0900192261,41.188797,4863.63876]),
            (GgmlType::Q3K, &[0.081032753,-0.108043671,-0.0540218353,0.081032753,-0.0540218353,-0.0960388184,0.0640258789,-0.0220088959,0.0100040436,0.0340137482,0.0720291138,0.00200080872,0.042016983,0.958387375,177.21663]),
            (GgmlType::IQ2XXS, &[-1.18275261,1.18275261,0.220046997,-0.220046997,0.220046997,0.687646866,0.687646866,-1.06272697,-1.8278904,-0.420089722,0.540115356,-1.93791389,-1.61284447,15.2782631,736.017202]),
            (GgmlType::IQ2XS, &[-0.220046997,0.687646866,-0.220046997,0.220046997,-0.220046997,-0.380081177,-0.380081177,-0.420089722,-0.460098267,-0.620132446,-0.0200042725,-0.380081177,-0.380081177,29.8163681,2464.4889]),
            (GgmlType::IQ2S, &[-2.90312004,1.68786049,-0.540115356,2.90312004,0.540115356,-0.460098267,1.43780708,-0.100021362,-1.81288719,-0.300064087,0.100021362,-0.187540054,1.56283379,-16.0159206,-1241.8777]),
            (GgmlType::IQ3XXS, &[-0.260055542,0.180038452,-0.100021362,-0.100021362,-0.180038452,0.140029907,-0.0600128174,-1.14024353,-1.90040588,-0.100021362,-5.50117493,-1.10023499,-0.300064087,-13.6829224,60.4730606]),
            (GgmlType::IQ3S, &[-0.081032753,0.243098259,-0.081032753,0.135054588,-0.135054588,-0.189076424,0.189076424,-0.0330133438,-0.0990400314,-0.0350141525,-0.0850343704,-0.105042458,0.225090981,1.45658875,202.872009]),
            (GgmlType::IQ1S, &[-0.0525112152,0.00750160217,0.00750160217,-0.0525112152,0.0675144196,-0.0525112152,0.0675144196,0.0325069427,-0.227548599,-0.0125026703,-0.0375080109,-0.157533646,-0.087518692,0.400085449,-236.630548]),
            (GgmlType::IQ1M, &[-0.102485657,0.717399597,-0.102485657,-0.922370911,-0.922370911,0.219612122,-0.219612122,-0.717399597,-0.102485657,-1.44944,-0.131767273,0.219612122,-0.219612122,-0.117126465,-803.019089]),
            (GgmlType::Q8K, &[-0.0970000029,-0.0600000024,-0.0940000042,-0.0570000038,-0.0540000014,-0.0170000009,0.0260000005,0.063000001,-0.0700000003,-0.0329999998,-0.00600000005,0.0310000014,0.122000009,-0.128000006,45.4400061]),
        ];
        for (qt, expect) in cases {
            let be = qt.block_elements();
            let raw = golden_block(*qt);
            let mut out = vec![0.0f32; be];
            dequantize_row(*qt, &raw, &mut out);
            let idx: &[usize] = if be == 256 {
                &[0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255]
            } else {
                &[0, 1, 15, 16, 31]
            };
            for (k, &i) in idx.iter().enumerate() {
                let e = expect[k];
                assert!((out[i] as f64 - e).abs() <= 1e-6 + e.abs() * 1e-6,
                    "{:?}[{}] got {} want {}", qt, i, out[i], e);
            }
            let sum: f64 = out.iter().map(|&v| v as f64).sum();
            let wsum: f64 = out.iter().enumerate().map(|(i, &v)| v as f64 * (i + 1) as f64).sum();
            let (es, ew) = (expect[expect.len() - 2], expect[expect.len() - 1]);
            assert!((sum - es).abs() <= 1e-4 + es.abs() * 1e-6, "{:?} sum {} want {}", qt, sum, es);
            assert!((wsum - ew).abs() <= 1e-3 + ew.abs() * 1e-6, "{:?} wsum {} want {}", qt, wsum, ew);
        }
    }

    #[test]
    fn f32_to_f16_odd_exponent_rounding_carry() {
        assert!((f16_to_f32(f32_to_f16(0.0078105927_f32)) - 0.0078125_f32).abs() < 1e-7);
        assert!((f16_to_f32(f32_to_f16(-0.0078105927_f32)) + 0.0078125_f32).abs() < 1e-7);
        assert_eq!(f32_to_f16(65520.0_f32), 0x7c00);
        let sub = f16_to_f32(f32_to_f16(6.103e-5_f32));
        assert!((sub - 6.1035156e-5_f32).abs() < 1e-7, "subnormal carry got {}", sub);
    }
}
