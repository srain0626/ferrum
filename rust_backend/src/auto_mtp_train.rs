//! Hybrid CPU/GPU Trainer, Diverse Seed Extractor, and Offline CLI for
//! Post-hoc Dense -> MTP Sidecar Grafting (`ferrum auto-mtp`, zero external crates).
//!
//! Architecture:
//! - Host RAM holds FP32 master weights, frozen `W_init` L2 anchor, AdamW
//!   `m, v`, and `dW` for the CPU path and the small norm parameters.
//! - When GPU training is enabled and VRAM allows, the large linear
//!   parameters additionally keep FP32 master weights, `W_init`, `m`, `v`,
//!   and `dW` resident on the GPU (`FERRUM_AUTO_MTP_GPU_ADAMW=0` opts out;
//!   per-parameter within a free-VRAM budget; params that do not fit keep
//!   the CPU optimizer for their grads only). The AdamW update
//!   then runs as a GPU kernel that also rewrites the FP16 mirror, so a
//!   step no longer pays grad D2H + CPU AdamW + FP16 H2D + sync for the
//!   linear weights. Host copies are pulled back on export / release.
//! - When the sidecar mirrors do not fit next to the base model (e.g.
//!   Glimmer 30B TP=2, ~0.7GiB free per GPU), allocation degrades
//!   per-parameter instead of dropping to the CPU trainer: FP16 mirrors
//!   that fit the free-VRAM budget stay resident, the rest stream their
//!   weights through a bounded scratch buffer in row chunks for the
//!   fwd/bwd GEMMs, and grads accumulate on host. Only a missing stream
//!   buffer (or kernel compile failure) falls back to CPU training.
//! - Forward/backward run stage-wise over a micro-batch of samples
//!   (`FERRUM_AUTO_MTP_MICRO_BATCH`, default 16): each projection GEMM and
//!   activation is one launch with `m = micro_batch` rows instead of one
//!   launch + stream sync per sample. Attention, norms, and the subspace
//!   KL stay per-sample on CPU, preserving train/infer alignment.
//! - On-demand headerless CUDA/HIP C++ FP16 kernels (`AUTO_MTP_TRAIN_SRC`) run
//!   all 8 projection forward/backward GEMMs + RMSNorm + SwiGLU/GeGLU.
//! - 2-step autoregressive rollout ($k=1,2$, $\gamma=0.7$) with causal 2-position
//!   attention and Partition-Remainder Subspace KL (`Top-32` + exact `tail_lse`)
//!   plus `SmoothL1` feature alignment keeps train <-> infer 1:1 aligned.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use crate::auto_mtp::{
    encode_q8_0_matrix, scaffold_sidecar, AutoMtpConfig, AutoMtpWeights,
};
use crate::backend_cpu::{apply_rope_neox, apply_rope_norm, gelu, silu, CpuPool};
use crate::chat::json;
use crate::gguf::GgufModelFile;
use crate::gpu_stream::StreamGpuDevice;
use crate::hybrid::{BackendChoice, DeviceSpec, HybridEngine, MultiGpuMode};
use crate::kv_cache::KvQuant;
use crate::model::{LoadOptions, Model, SpecType};
use crate::os::cpu_threads;
use crate::quant::{dequantize_row, f16_to_f32, f32_to_f16, GgmlType};
use crate::sampler::{Sampler, SamplingParams};
use crate::tiered_store::{
    FrmtMmapRing, FrmtSample, TieredBudgetPlanner, FRMT_TOP_K,
};

// ---------------------------------------------------------------------------
// Headerless CUDA/HIP C++ FP16 forward/backward kernels (NO #include)
// ---------------------------------------------------------------------------

const AUTO_MTP_TRAIN_SRC: &str = r#"
#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define AMTP_ALIGN(n) __align__(n)
#define AMTP_SHFL_DOWN(v, off) __shfl_down_sync(0xffffffffu, (v), (off))
#else
#define AMTP_ALIGN(n) __attribute__((aligned(n)))
#define AMTP_SHFL_DOWN(v, off) __shfl_down((v), (off), 32)
#endif
struct AMTP_ALIGN(8) amtp_u32x2 { unsigned int x; unsigned int y; };

static __device__ __forceinline__ float amtp_fp16_to_fp32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp  = (unsigned int)((h >> 10) & 0x1Fu);
    unsigned int mant = (unsigned int)(h & 0x03FFu);
    unsigned int bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 127u - 15u + 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return __uint_as_float(bits);
}

static __device__ __forceinline__ unsigned short amtp_fp32_to_fp16(float f) {
    unsigned int x = __float_as_uint(f);
    unsigned int sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    unsigned int mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (unsigned short)sign;
        mant |= 0x00800000u;
        unsigned int shift = (unsigned int)(14 - exp);
        unsigned int hm = mant >> shift;
        return (unsigned short)(sign | hm);
    } else if (exp >= 31) {
        if (exp == 143 && mant != 0u) return (unsigned short)(sign | 0x7E00u);
        return (unsigned short)(sign | 0x7C00u);
    }
    unsigned int round = (mant + 0x00001000u);
    if (round & 0x00800000u) {
        exp += 1;
        round = 0u;
        if (exp >= 31) return (unsigned short)(sign | 0x7C00u);
    }
    return (unsigned short)(sign | ((unsigned int)exp << 10) | (round >> 13));
}

// C[M, N] = (accum ? C : 0) + scale * (A[M, K] * B[N, K]^T)
// Uses cooperative [16][65] shared-memory staging of A + compile-time unrolled acc[0..15]
// to keep accumulators 100% in VGPR registers (zero local-memory stack spills on NVRTC/HIPRTC).
extern "C" __global__ void amtp_f16_gemm_nt_k(
    const unsigned short* __restrict__ A,
    const unsigned short* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K, float scale, int accum
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col = blockIdx.x * 4 + warp;
    int m0 = blockIdx.y * 16;
    if (m0 >= M) return;
    int mn = M - m0;
    if (mn > 16) mn = 16;
    __shared__ float s_a[16][65];
    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    const unsigned short* brow = B + (long long)col * K;
    for (int k0 = 0; k0 < K; k0 += 64) {
        #pragma unroll
        for (int idx = threadIdx.x; idx < 1024; idx += 128) {
            int r = idx >> 6;
            int c = idx & 63;
            int ki = k0 + c;
            s_a[r][c] = (r < mn && ki < K) ? amtp_fp16_to_fp32(A[(long long)(m0 + r) * K + ki]) : 0.0f;
        }
        __syncthreads();
        if (col < N) {
            int ka = k0 + lane;
            int kb = ka + 32;
            float w0 = (ka < K) ? amtp_fp16_to_fp32(brow[ka]) : 0.0f;
            float w1 = (kb < K) ? amtp_fp16_to_fp32(brow[kb]) : 0.0f;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                acc[r] += s_a[r][lane] * w0 + s_a[r][lane + 32] * w1;
            }
        }
        __syncthreads();
    }
    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float v = acc[r];
            v += AMTP_SHFL_DOWN(v, 16);
            v += AMTP_SHFL_DOWN(v, 8);
            v += AMTP_SHFL_DOWN(v, 4);
            v += AMTP_SHFL_DOWN(v, 2);
            v += AMTP_SHFL_DOWN(v, 1);
            if (lane == 0 && r < mn) {
                long long idx = (long long)(m0 + r) * N + col;
                float out_v = v * scale;
                C[idx] = accum ? (C[idx] + out_v) : out_v;
            }
        }
    }
}

extern "C" __global__ void amtp_f16_gemm_nn_k(
    const float* __restrict__ dY,
    const unsigned short* __restrict__ W,
    float* __restrict__ dX,
    int M, int N, int K, float scale, int accum
) {
    int k = blockIdx.x * 256 + threadIdx.x;
    int m0 = blockIdx.y * 16;
    if (m0 >= M) return;
    int mn = M - m0;
    if (mn > 16) mn = 16;
    __shared__ float s_dy[16][65];
    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    int n_tiles = (N + 63) >> 6;
    for (int t = (int)blockIdx.z; t < n_tiles; t += (int)gridDim.z) {
        int n0 = t << 6;
        #pragma unroll
        for (int idx = threadIdx.x; idx < 1024; idx += 256) {
            int r = idx >> 6;
            int c = idx & 63;
            int ni = n0 + c;
            s_dy[r][c] = (r < mn && ni < N) ? dY[(long long)(m0 + r) * N + ni] : 0.0f;
        }
        __syncthreads();
        if (k < K) {
            int tile = N - n0;
            if (tile > 64) tile = 64;
            for (int j = 0; j < tile; ++j) {
                float w = amtp_fp16_to_fp32(W[(long long)(n0 + j) * K + k]);
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    acc[r] += s_dy[r][j] * w;
                }
            }
        }
        __syncthreads();
    }
    if (k < K) {
        if (gridDim.z > 1) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r < mn) {
                    atomicAdd(&dX[(long long)(m0 + r) * K + k], acc[r] * scale);
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r < mn) {
                    long long idx = (long long)(m0 + r) * K + k;
                    float out_v = acc[r] * scale;
                    dX[idx] = accum ? (dX[idx] + out_v) : out_v;
                }
            }
        }
    }
}

extern "C" __global__ void amtp_f16_gemm_tn_k(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    float* __restrict__ dW,
    int M, int N, int K, float scale, int accum
) {
    int tid = threadIdx.x;
    int tile_k = (K <= 32) ? 32 : ((K <= 64) ? 64 : 256);
    int rows_per_cta = 256 / tile_k;
    int k = blockIdx.x * tile_k + (tid & (tile_k - 1));
    int n = blockIdx.y * rows_per_cta + (tid / tile_k);
    if (n >= N || k >= K) return;
    float sum = 0.0f;
    for (int m = 0; m < M; ++m) {
        sum += dY[(long long)m * N + n] * X[(long long)m * K + k];
    }
    long long idx = (long long)n * K + k;
    float out_v = sum * scale;
    dW[idx] = accum ? (dW[idx] + out_v) : out_v;
}

extern "C" __global__ void amtp_f32_to_f16_vec_k(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    int total
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < total) dst[i] = amtp_fp32_to_fp16(src[i]);
}

extern "C" __global__ void amtp_q8_gemm_nt_k(
    const unsigned short* __restrict__ A,
    const unsigned char* __restrict__ B_q8,
    float* __restrict__ C,
    int M, int N, int K, int accum
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int col = blockIdx.x * 4 + warp;
    int m0 = blockIdx.y * 16;
    if (m0 >= M) return;
    int mn = M - m0;
    if (mn > 16) mn = 16;
    __shared__ float s_a[16][65];
    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    int nb = K >> 5;
    const unsigned char* brow = B_q8 + (long long)col * nb * 34;
    for (int b0 = 0; b0 < nb; b0 += 2) {
        int k0 = b0 << 5;
        #pragma unroll
        for (int idx = threadIdx.x; idx < 1024; idx += 128) {
            int r = idx >> 6;
            int c = idx & 63;
            int ki = k0 + c;
            s_a[r][c] = (r < mn && ki < K) ? amtp_fp16_to_fp32(A[(long long)(m0 + r) * K + ki]) : 0.0f;
        }
        __syncthreads();
        if (col < N) {
            const unsigned char* blk0 = brow + (long long)b0 * 34;
            float d0 = amtp_fp16_to_fp32(((const unsigned short*)blk0)[0]);
            float w0 = d0 * (float)((const signed char*)(blk0 + 2))[lane];
            float w1 = 0.0f;
            if (b0 + 1 < nb) {
                const unsigned char* blk1 = blk0 + 34;
                float d1 = amtp_fp16_to_fp32(((const unsigned short*)blk1)[0]);
                w1 = d1 * (float)((const signed char*)(blk1 + 2))[lane];
            }
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                acc[r] += s_a[r][lane] * w0 + s_a[r][lane + 32] * w1;
            }
        }
        __syncthreads();
    }
    if (col < N) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float v = acc[r];
            v += AMTP_SHFL_DOWN(v, 16);
            v += AMTP_SHFL_DOWN(v, 8);
            v += AMTP_SHFL_DOWN(v, 4);
            v += AMTP_SHFL_DOWN(v, 2);
            v += AMTP_SHFL_DOWN(v, 1);
            if (lane == 0 && r < mn) {
                long long idx = (long long)(m0 + r) * N + col;
                C[idx] = accum ? (C[idx] + v) : v;
            }
        }
    }
}

// Batched M-tile (16 rows/CTA) + Split-N (`gridDim.z`) SM-saturating Q8_0 backward dX GEMM:
// eliminates dynamic `acc[r]` local-memory register spills and boosts CTA count from 26 -> 312
// across 68 SMs (2080 Ti) / 64 CUs (RX 9070 XT).
extern "C" __global__ void amtp_q8_gemm_nn_k(
    const float* __restrict__ dY,
    const unsigned char* __restrict__ W_q8,
    float* __restrict__ dX,
    int M, int N, int K, int accum
) {
    int k = blockIdx.x * 256 + threadIdx.x;
    int m0 = blockIdx.y * 16;
    if (m0 >= M) return;
    int mn = M - m0;
    if (mn > 16) mn = 16;
    int nb = K >> 5;
    int b = k >> 5;
    int lane = k & 31;
    __shared__ float s_dy[16][65];
    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    int n_tiles = (N + 63) >> 6;
    for (int t = (int)blockIdx.z; t < n_tiles; t += (int)gridDim.z) {
        int n0 = t << 6;
        #pragma unroll
        for (int idx = threadIdx.x; idx < 1024; idx += 256) {
            int r = idx >> 6;
            int c = idx & 63;
            int ni = n0 + c;
            s_dy[r][c] = (r < mn && ni < N) ? dY[(long long)(m0 + r) * N + ni] : 0.0f;
        }
        __syncthreads();
        if (k < K) {
            int tile = N - n0;
            if (tile > 64) tile = 64;
            for (int j = 0; j < tile; ++j) {
                const unsigned char* blk = W_q8 + ((long long)(n0 + j) * nb + b) * 34;
                float d = amtp_fp16_to_fp32(((const unsigned short*)blk)[0]);
                float w = d * (float)((const signed char*)(blk + 2))[lane];
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    acc[r] += s_dy[r][j] * w;
                }
            }
        }
        __syncthreads();
    }
    if (k < K) {
        if (gridDim.z > 1) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r < mn) {
                    atomicAdd(&dX[(long long)(m0 + r) * K + k], acc[r]);
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (r < mn) {
                    long long idx = (long long)(m0 + r) * K + k;
                    dX[idx] = accum ? (dX[idx] + acc[r]) : acc[r];
                }
            }
        }
    }
}

extern "C" __global__ void amtp_diag4_fwd_k(
    const float* __restrict__ X,
    const unsigned short* __restrict__ AlphaF16,
    float* __restrict__ Y,
    int M, int D, int accum
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = M * D;
    if (idx >= total) return;
    int m = idx / D;
    int j = idx - m * D;
    const float* xrow = X + (long long)m * (4 * D);
    float acc = 0.0f;
    for (int t = 0; t < 4; ++t) {
        acc += amtp_fp16_to_fp32(AlphaF16[t * D + j]) * xrow[t * D + j];
    }
    Y[idx] = accum ? (Y[idx] + acc) : acc;
}

extern "C" __global__ void amtp_diag4_bwd_k(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const unsigned short* __restrict__ AlphaF16,
    float* __restrict__ dAlpha,
    float* __restrict__ dX,
    int M, int D, int compute_dw, int accum_dx
) {
    int j = blockIdx.x * 256 + threadIdx.x;
    if (j >= D) return;
    for (int t = 0; t < 4; ++t) {
        float a = amtp_fp16_to_fp32(AlphaF16[t * D + j]);
        float da = 0.0f;
        for (int m = 0; m < M; ++m) {
            float dy = dY[(long long)m * D + j];
            long long x_idx = (long long)m * (4 * D) + t * D + j;
            float xv = X[x_idx];
            dX[x_idx] = accum_dx ? (dX[x_idx] + dy * a) : (dy * a);
            da += dy * xv;
        }
        if (compute_dw) {
            dAlpha[t * D + j] += da;
        }
    }
}

extern "C" __global__ void amtp_rmsnorm_fwd_k(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y,
    float* __restrict__ InvRms,
    int D, int M, float eps
) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* xr = X + (long long)m * D;
    float* yr = Y + (long long)m * D;
    __shared__ float ssum[256];
    float local = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        local += v * v;
    }
    ssum[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) ssum[threadIdx.x] += ssum[threadIdx.x + stride];
        __syncthreads();
    }
    float inv = rsqrtf(ssum[0] / (float)D + eps);
    if (threadIdx.x == 0) InvRms[m] = inv;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = xr[i] * inv * W[i];
    }
}

extern "C" __global__ void amtp_rmsnorm_bwd_k(
    const float* __restrict__ dY,
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ InvRms,
    float* __restrict__ dX,
    float* __restrict__ dW,
    int D, int M
) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* dyr = dY + (long long)m * D;
    const float* xr = X + (long long)m * D;
    float* dxr = dX + (long long)m * D;
    float inv = InvRms[m];
    __shared__ float sdot[256];
    float local = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        local += dyr[i] * W[i] * xr[i] * inv;
    }
    sdot[threadIdx.x] = local;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) sdot[threadIdx.x] += sdot[threadIdx.x + stride];
        __syncthreads();
    }
    float mean_dot = sdot[0] / (float)D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float xhat = xr[i] * inv;
        dxr[i] = inv * (dyr[i] * W[i] - xhat * mean_dot);
        atomicAdd(&dW[i], dyr[i] * xhat);
    }
}

extern "C" __global__ void amtp_swiglu_geglu_fwd_bwd_k(
    const float* __restrict__ G,
    const float* __restrict__ U,
    const float* __restrict__ dH,
    float* __restrict__ H_or_dG,
    float* __restrict__ dU,
    int total, int is_gelu, int is_bwd
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = G[i];
    float u = U[i];
    float act, dact;
    if (is_gelu) {
        const float k = 0.7978845608f;
        float c = k * (g + 0.044715f * g * g * g);
        float t = tanhf(c);
        act = 0.5f * g * (1.0f + t);
        float dc = k * (1.0f + 3.0f * 0.044715f * g * g);
        dact = 0.5f * (1.0f + t) + 0.5f * g * (1.0f - t * t) * dc;
    } else {
        float sig = 1.0f / (1.0f + expf(-g));
        act = g * sig;
        dact = sig * (1.0f + g * (1.0f - sig));
    }
    if (!is_bwd) {
        H_or_dG[i] = act * u;
    } else {
        float dh = dH[i];
        H_or_dG[i] = dh * u * dact;
        dU[i] = dh * act;
    }
}

// GPU-resident AdamW for one linear parameter. Mirrors the CPU
// ParamOptBuf::apply_adamw element math exactly: non-finite grad -> 0,
// L2 anchor toward W_init, grad clamp [-5, 5], bias-corrected update via
// coeff/eps_sqrt_bc2, non-finite update skipped, FP16 mirror rewritten,
// grad zeroed for the next accumulation.
extern "C" __global__ void amtp_adamw_k(
    float* __restrict__ W,
    const unsigned short* __restrict__ Winit,
    float* __restrict__ M,
    float* __restrict__ V,
    float* __restrict__ G,
    unsigned short* __restrict__ Wf16,
    long long total,
    float beta1, float beta2, float coeff, float eps_sqrt_bc2, float l2_anchor
) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float gi = G[i];
    unsigned int gbits = __float_as_uint(gi);
    if ((gbits & 0x7F800000u) == 0x7F800000u) gi = 0.0f;
    float wi = W[i];
    if (l2_anchor > 0.0f) gi += l2_anchor * (wi - amtp_fp16_to_fp32(Winit[i]));
    gi = fminf(fmaxf(gi, -5.0f), 5.0f);
    float mi = beta1 * M[i] + (1.0f - beta1) * gi;
    float vi = beta2 * V[i] + (1.0f - beta2) * gi * gi;
    M[i] = mi;
    V[i] = vi;
    float upd = coeff * mi / (sqrtf(vi) + eps_sqrt_bc2);
    unsigned int ubits = __float_as_uint(upd);
    if ((ubits & 0x7F800000u) != 0x7F800000u) wi -= upd;
    W[i] = wi;
    Wf16[i] = amtp_fp32_to_fp16(wi);
    G[i] = 0.0f;
}
"#;

// ---------------------------------------------------------------------------
// 300 Diverse Built-in Calibration & Training Seeds (6 categories x 50)
// ---------------------------------------------------------------------------

pub fn builtin_auto_mtp_seeds() -> Vec<String> {
    let mut out = Vec::with_capacity(300);
    let code_topics = [
        "lock-free ring buffer with atomic head/tail indices",
        "recursive descent JSON parser handling escaped Unicode",
        "async TCP echo server with bounded backpressure",
        "LRU cache with O(1) lookup and eviction",
        "Dijkstra shortest path over a weighted adjacency list",
        "SIMD-friendly matrix transpose in 8x8 tiles",
        "radix sort for 32-bit unsigned keys",
        "B-tree node split and leaf merge invariants",
        "streaming SHA-256 hash accumulator",
        "thread-pool work-stealing deque",
        "UTF-8 incremental byte decoder rejecting overlong sequences",
        "sliding-window rate limiter using token buckets",
        "consistent hashing ring with virtual nodes",
        "Bloom filter with configurable false positive rate",
        "interval tree overlap queries",
        "topological sort with cycle detection",
        "arena allocator with alignment guarantees",
        "zero-copy HTTP/1.1 header parser",
        "binary heap decrease-key operation",
        "finite state machine regex matcher",
        "parallel prefix sum (Blelloch scan)",
        "exponential backoff with jitter retry loop",
        "CSV parser handling quoted commas and CRLF",
        "rolling hash Rabin-Karp substring search",
        "merkle tree proof generation and verification",
        "copy-on-write persistent vector",
        "bit-packed roaring bitmap intersection",
        "coroutine cooperative task scheduler",
        "generational slab index table",
        "LZ77 sliding window compressor",
        "memory-mapped circular log reader",
        "weighted round-robin load balancer",
        "CRDT grow-only counter merge function",
        "vector clock causal ordering comparator",
        "read-write lock with writer preference",
        "trie prefix autocomplete returning top-k",
        "A* grid pathfinder with octile heuristic",
        "monotonic queue sliding window maximum",
        "base64 URL-safe encoder and decoder",
        "fixed-point Q16.16 arithmetic helper",
        "reservoir sampling over an unbounded stream",
        "Levenshtein edit distance with two rows",
        "union-find disjoint set with path compression",
        "KMP prefix table construction",
        "sparse CSR matrix-vector multiplication",
        "ring attention causal mask index calculation",
        "quantized Q8_0 dot product kernel",
        "deterministic PRNG xorshift64*",
        "YAML subset indented key-value loader",
        "TypeScript discriminated union exhaustive handler",
    ];
    let mut code_seeds = Vec::with_capacity(50);
    for (i, t) in code_topics.iter().enumerate() {
        let lang = match i % 3 {
            0 => "Rust",
            1 => "Python",
            _ => "TypeScript",
        };
        code_seeds.push(format!(
            "Write concise, production-quality {} code implementing a {}. Include edge-case handling and a brief complexity note.",
            lang, t
        ));
    }
    let ko_topics = [
        "KV 캐시 양자화에서 Hadamard 회전이 이상치를 완화하는 원리",
        "Speculative decoding이 greedy 출력의 무손실을 보장하는 이유",
        "Tensor Parallelism과 Pipeline Parallelism의 통신 병목 차이",
        "MoE 모델에서 전문가 단위 VRAM 상주가 계층 단위 배치보다 유리한 까닭",
        "FlashAttention이 HBM 대역폭을 절약하는 온라인 softmax 기법",
        "RMSNorm과 LayerNorm의 연산량 및 수치 안정성 비교",
        "RoPE 위치 인코딩이 상대 거리를 내적에 반영하는 수학적 구조",
        "Sliding Window Attention이 긴 컨텍스트에서 KV 메모리를 O(1)로 묶는 방법",
        "GQA(Grouped Query Attention)가 메모리 대역폭을 줄이면서 품질을 유지하는 법",
        "MTP(Multi-Token Prediction) 헤드가 추론 가속과 학습 신호에 미치는 영향",
        "DFlash와 EAGLE 계열 초안 생성기의 특징 융합 전략 비교",
        "AdamW 옵티마이저에서 weight decay가 L2 정규화와 다른 점",
        "호스트 RAM과 GPU VRAM 사이 pinned memory 전송이 빠른 이유",
        "비동기 프리페치가 NVMe SSD mmap 학습의 I/O 지연을 숨기는 방식",
        "무중단 OTA 업데이트에서 실제 생성 프로브가 필수인 이유",
        "Linux statvfs와 Windows GetDiskFreeSpaceExW로 디스크 여유를 지키는 설계",
        "다중 슬롯 서버에서 동적 배치 스케줄링이 꼬리 지연을 줄이는 과정",
        "UTF-8 멀티바이트 경계에서 출력 언어 마스킹이 깨지지 않게 하는 방법",
        "구조적 FFN 뉴런 프루닝에서 L2 중요도 점수를 사용하는 근거",
        "Knowledge Distillation에서 Subspace Top-K KL 손실의 장점",
        "자기회귀 2-step rollout 학습이 노출 편향을 완화하는 원리",
        "FP16 혼합 정밀도 학습에서 FP32 마스터 가중치가 필요한 이유",
        "TCP keep-alive와 SSE 스트리밍 버퍼링 사이의 지연 최적화",
        "Rust 소유권 모델이 동시성 추론 서버의 데이터 레이스를 막는 방식",
        "페이지 테이블 기반 KV 캐시 포크와 prefix 공유의 메모리 절감 효과",
        "캐시 친화적인 메모리 정렬이 CPU AVX2 GEMV 처리량에 미치는 영향",
        "양자화 블록 크기(32 vs 256)와 정확도-속도 트레이드오프",
        "토큰 엔트로피 기반 적응형 draft 깊이 선택의 한계와 해법",
        "CPU/GPU 이종 협업 학습에서 유휴 시점 선점(preemption)의 중요성",
        "결정적 테스트 게이트를 활용한 자동 모델 승격(promotion) 파이프라인",
        "분산 추론에서 AllReduce 동기화 오버헤드를 숨기는 중첩 실행",
        "SwiGLU와 GeGLU 활성화 함수의 기울기 흐름 특성 비교",
        "긴 문맥 프리필에서 b32 타일 GEMM이 dp4a 대비 높은 처리량을 내는 이유",
        "에이전트 하네스에서 도구 호출 JSON 스키마 검증의 역할",
        "로그 파일 순환 링 버퍼가 고정 디스크 예산을 지키는 방식",
        "GPU 워프 다이버전스가 트리 기반 스펙 검증 커널에 주는 영향",
        "서픽스 오토마톤 기반 n-gram 초안이 코드 반복 구간에서 강력한 이유",
        "임베딩과 LM head 가중치를 공유(weight tying)할 때의 메모리 이점",
        "온도 0 greedy와 stochastic rejection sampling의 수용 확률식",
        "추론 백엔드에서 제로-외부-크레이트 정책이 배포 신뢰성에 미치는 이점",
        "로컬 LLM 서버의 전력 제한과 열 스로틀링이 토큰 속도에 주는 영향",
        "컨텍스트 압축과 영속 세션 아키텍처의 상태 일관성 보장",
        "다중 언어 출력 필터가 추론(think) 구간을 허용해야 하는 이유",
        "체크포인트 롤백을 통한 추론 품질 회귀 방지 전략",
        "Q4_K와 IQ4_XS 양자화 포맷의 룩업 테이블 특성 비교",
        "HTTP/1.1 스트리밍 청크 파싱과 타임아웃 복구 설계",
        "배치 크기 증가가 compute-bound와 memory-bound 구간을 나누는 기준",
        "실시간 모니터링 메트릭에서 이동 평균과 백분위수 지연의 차이",
        "GGUF v3 바이너리 포맷의 텐서 정렬과 mmap 친화성",
        "서브에이전트 위임 시 컨텍스트 격리가 정확도를 높이는 메커니즘",
    ];
    let mut ko_seeds = Vec::with_capacity(50);
    for t in &ko_topics {
        ko_seeds.push(format!("다음 주제를 핵심 원리와 수식 또는 예시를 포함해 간결하게 설명하라: {}", t));
    }
    let mut math_seeds = Vec::with_capacity(50);
    for i in 1..=50 {
        let a = i * 7 + 13;
        let b = i * 5 + 3;
        let c = (i % 11) + 2;
        math_seeds.push(match i % 5 {
            0 => format!("Solve step by step: If {} workers assemble {} modules in {} hours, how many hours do {} workers take at the same rate?", c, a * c, b, c + 3),
            1 => format!("Compute the modular inverse of {} modulo {} if it exists, or explain why not. Verify your answer.", b, a * 2 + 1),
            2 => format!("Find the closed-form sum of the first {} terms of the arithmetic sequence starting at {} with step {}.", i + 10, b, c),
            3 => format!("A GPU serves {} tokens/s per slot and scales with factor 0.85 per extra slot up to 4 slots. Compare total throughput for 1 vs 4 slots.", 40 + i),
            _ => format!("Let P(A) = 0.{:02}, P(B|A) = 0.7, P(B|not A) = 0.2. Compute P(A|B) using Bayes' theorem and round to 4 decimals.", 15 + (i % 70)),
        });
    }
    let mut json_seeds = Vec::with_capacity(50);
    for i in 1..=50 {
        json_seeds.push(match i % 5 {
            0 => format!("{{\"tool\":\"read_file\",\"task\":\"Explain how to validate path argument #{} safely and emit a corrected JSON tool call.\"}}", i),
            1 => format!("Emit ONLY valid JSON with keys `id`, `status`, `latency_ms`, `checks` for service probe #{}.", i),
            2 => format!("Convert this requirement into a strict OpenAI function-calling schema for action `sync_node_{}` with timeout and dry_run parameters.", i),
            3 => format!("Draft a compact JSON diff patch updating retry_limit to {} and backoff_ms to {} in a client config.", (i % 6) + 2, i * 50),
            _ => format!("Produce a JSON summary of a CI pipeline run #{} with passed=true, warnings=0, duration_s and 3 stage objects.", i),
        });
    }
    let bugs = [
        "use-after-free when swapping Arc-wrapped GPU buffers",
        "off-by-one wraparound in a sliding window ring buffer",
        "deadlock from acquiring rwlock write while holding mutex",
        "integer overflow computing mmap byte offset on 64-bit files",
        "stale cached entry returned after prefix mismatch",
        "UTF-8 panic when slicing a Korean string by byte index",
        "uninitialized tail lane in SIMD horizontal reduction",
        "NaN propagation in softmax when all logits are -inf",
        "missing fsync before atomic rename on crash recovery",
        "double-free of CUDA device pointer on error path",
    ];
    let mut review_seeds = Vec::with_capacity(50);
    for i in 0..50 {
        let b = bugs[i % bugs.len()];
        review_seeds.push(format!(
            "Review a minimal diff for case #{}: diagnose the root cause of a {}, propose the smallest safe fix, and state the regression test assertion.",
            i + 1,
            b
        ));
    }
    let ops = [
        "find top 10 largest files under /var/log without crossing filesystems",
        "SQL query computing 7-day rolling active users with window functions",
        "PowerShell command inspecting process memory and listening TCP ports",
        "awk one-liner aggregating mean and p95 latency per HTTP status code",
        "SQL query detecting duplicate emails while keeping the earliest created_at",
        "bash/POSIX pipeline verifying SHA256SUMS safely with strict exit code",
        "SQL CTE ranking top 3 products per category by revenue",
        "PowerShell snippet listing files older than 14 days with dry-run output",
        "git log command summarizing commits and diffstats since last tag",
        "SQL query performing safe upsert updating only changed columns",
    ];
    let mut ops_seeds = Vec::with_capacity(50);
    for i in 0..50 {
        ops_seeds.push(format!(
            "Provide the exact command or query for task #{}: {}. Explain key flags briefly.",
            i + 1,
            ops[i % ops.len()]
        ));
    }
    // Round-robin interleave across all 6 domains so any `--max-prompts N` stays balanced.
    for i in 0..50 {
        out.push(code_seeds[i].clone());
        out.push(ko_seeds[i].clone());
        out.push(math_seeds[i].clone());
        out.push(json_seeds[i].clone());
        out.push(review_seeds[i].clone());
        out.push(ops_seeds[i].clone());
    }
    out
}

// ---------------------------------------------------------------------------
// Top-32 + exact tail_lse helper
// ---------------------------------------------------------------------------

pub fn compute_top32_and_tail_lse(logits: &[f32]) -> ([u32; FRMT_TOP_K], [f32; FRMT_TOP_K], f32) {
    let mut ids = [0u32; FRMT_TOP_K];
    let mut vals = [f32::NEG_INFINITY; FRMT_TOP_K];
    if logits.is_empty() {
        return (ids, [0.0; FRMT_TOP_K], f32::NEG_INFINITY);
    }
    // Insertion-maintained descending top-32: O(vocab * 32) worst case but
    // with a single compare for the common below-threshold element, and no
    // repeated sort. Tail membership is a binary search over sorted ids
    // instead of the previous O(32 * vocab) linear scan.
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(FRMT_TOP_K);
    for (i, &z) in logits.iter().enumerate() {
        if !z.is_finite() {
            continue;
        }
        if top.len() == FRMT_TOP_K && z <= top[FRMT_TOP_K - 1].1 {
            continue;
        }
        let pos = top.iter().position(|&(_, v)| z > v).unwrap_or(top.len());
        top.insert(pos, (i as u32, z));
        top.truncate(FRMT_TOP_K);
    }
    for (k, &(id, v)) in top.iter().enumerate() {
        ids[k] = id;
        vals[k] = v;
    }
    let mut top_ids: Vec<u32> = top.iter().map(|t| t.0).collect();
    top_ids.sort_unstable();
    let in_top = |i: usize| top_ids.binary_search(&(i as u32)).is_ok();
    let mut tail_max = f64::NEG_INFINITY;
    for (i, &z) in logits.iter().enumerate() {
        if z.is_finite() && !in_top(i) && (z as f64) > tail_max {
            tail_max = z as f64;
        }
    }
    let tail_lse = if tail_max.is_finite() {
        let mut s = 0.0f64;
        for (i, &z) in logits.iter().enumerate() {
            if z.is_finite() && !in_top(i) {
                s += ((z as f64) - tail_max).exp();
            }
        }
        (tail_max + s.max(1e-30).ln()) as f32
    } else {
        -1.0e9f32
    };
    for v in &mut vals {
        if !v.is_finite() {
            *v = -1.0e9;
        }
    }
    (ids, vals, tail_lse)
}

// ---------------------------------------------------------------------------
// Extraction to FRMT v1 circular NVMe mmap ring
// ---------------------------------------------------------------------------

pub fn extract_to_ring(
    model: &Model,
    ring: &mut FrmtMmapRing,
    prompts: &[String],
    max_tokens_per_prompt: usize,
    max_samples: usize,
) -> Result<usize, String> {
    if model.cfg.n_experts > 0 {
        return Err("auto-mtp extract expects a Dense model".to_string());
    }
    let d = model.cfg.n_embd;
    let tap_layers = AutoMtpConfig::default_taps(model.cfg.n_layers);
    let use_gpu = model.has_gpu_stream();
    let dev0 = if use_gpu { model.engine.gpu.as_ref().and_then(|g| g.as_stream_device()) } else { None };
    let dev1 = if use_gpu { model.engine.gpu_peer.as_ref().and_then(|g| g.as_stream_device()) } else { None };
    let (buf0, buf1) = if let Some(d0) = dev0 {
        d0.set_device_active();
        let sz0 = (if dev1.is_some() { 2 * d } else { 3 * d }) * 4;
        let p0 = d0.raw_alloc_dev(sz0)?;
        let p1 = if let Some(d1) = dev1 {
            d1.set_device_active();
            d1.raw_alloc_dev(d * 4)?
        } else {
            std::ptr::null_mut()
        };
        (p0, p1)
    } else {
        (std::ptr::null_mut(), std::ptr::null_mut())
    };

    let mut pool = model.new_kv_pool();
    let mut written = 0usize;
    let res = (|| -> Result<usize, String> {
        for (seq_idx, ptxt) in prompts.iter().enumerate() {
            if written >= max_samples {
                break;
            }
            let pids = model.tok.encode(ptxt, model.tok.add_bos);
            if pids.len() < 2 {
                continue;
            }
            let (sid, _, _) = pool.acquire_slot(&[]).unwrap();
            let slot = &mut pool.slots[sid];
            slot.reset();
            model.sync_gpu_slot_after_acquire(slot, 0);

            let mut toks: Vec<u32> = Vec::with_capacity(pids.len() + max_tokens_per_prompt);
            let mut taps_hist: Vec<Vec<f32>> = Vec::with_capacity(pids.len() + max_tokens_per_prompt);
            let mut logits_meta: Vec<([u32; FRMT_TOP_K], [f32; FRMT_TOP_K], f32)> =
                Vec::with_capacity(pids.len() + max_tokens_per_prompt);

            let mut last_pred = 0u32;
            for &tk in &pids {
                if slot.n_past + 1 >= slot.n_ctx {
                    break;
                }
                let (taps, logits) = if use_gpu {
                    model.extract_dense_step_taps_and_logits(slot, tk, buf0, buf1, tap_layers)?
                } else {
                    model.extract_cpu_step_taps_and_logits(slot, tk, tap_layers)?
                };
                let meta = compute_top32_and_tail_lse(&logits);
                last_pred = meta.0[0];
                toks.push(tk);
                taps_hist.push(taps);
                logits_meta.push(meta);
            }
            for _ in 0..max_tokens_per_prompt {
                if slot.n_past + 1 >= slot.n_ctx || model.tok.is_stop(last_pred) {
                    break;
                }
                let tk = last_pred;
                let (taps, logits) = if use_gpu {
                    model.extract_dense_step_taps_and_logits(slot, tk, buf0, buf1, tap_layers)?
                } else {
                    model.extract_cpu_step_taps_and_logits(slot, tk, tap_layers)?
                };
                let meta = compute_top32_and_tail_lse(&logits);
                last_pred = meta.0[0];
                toks.push(tk);
                taps_hist.push(taps);
                logits_meta.push(meta);
            }
            // Pair `(taps(p), cur_tok = t_{p+1}) -> target_tok = t_{p+2}` with teacher `logits(p+1)`.
            if toks.len() >= 3 {
                for p in 0..(toks.len() - 2) {
                    if written >= max_samples {
                        break;
                    }
                    let cur_tok = toks[p + 1];
                    let target_tok = toks[p + 2];
                    let next_tok = if p + 3 < toks.len() { toks[p + 3] } else { target_tok };
                    let (top32_ids, top32_logits, tail_lse) = logits_meta[p + 1];
                    let priority = (top32_logits[0] - top32_logits[1]).abs().clamp(0.05, 10.0);
                    ring.push(FrmtSample {
                        seq_id: seq_idx as u32,
                        pos: p as u32,
                        cur_tok,
                        target_tok,
                        next_tok,
                        tail_lse,
                        priority,
                        flags: 0,
                        taps_f32: taps_hist[p].clone(),
                        top32_ids,
                        top32_logits,
                    })?;
                    written += 1;
                }
            }
            pool.release_slot(sid);
        }
        ring.flush_header()?;
        Ok(written)
    })();

    if let Some(d0) = dev0 {
        if !buf0.is_null() {
            d0.set_device_active();
            d0.raw_free_dev(buf0);
        }
    }
    if let Some(d1) = dev1 {
        if !buf1.is_null() {
            d1.set_device_active();
            d1.raw_free_dev(buf1);
        }
    }
    res
}

// ---------------------------------------------------------------------------
// Host RAM Parameter Buffer (pinned mapped fallback Vec<f32>)
// ---------------------------------------------------------------------------

struct ParamOptBuf {
    #[allow(dead_code)]
    name: String,
    is_eh_or_norm: bool,
    lr_mult: f32,
    cols: usize,
    rows: usize,
    w: Vec<f32>,
    w_init: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
    w_f16: Vec<u16>,
    /// GPU FP16 weight mirror used by the projection GEMMs.
    d_w_f16: *mut c_void,
    /// GPU FP32 grad accumulator written by the backward GEMMs.
    d_dw_f32: *mut c_void,
    /// GPU-resident optimizer state (linear params only, when allocated):
    /// FP32 master weights, frozen anchor, AdamW `m`/`v`. All four are
    /// either allocated together or all null (CPU optimizer fallback).
    d_w_f32: *mut c_void,
    d_w_init_f16: *mut c_void,
    d_m_f32: *mut c_void,
    d_v_f32: *mut c_void,
}

unsafe impl Send for ParamOptBuf {}

impl ParamOptBuf {
    fn new(name: &str, is_eh_or_norm: bool, cols: usize, rows: usize, init: Vec<f32>) -> Self {
        let lr_mult = if is_eh_or_norm { 1.0 } else { 0.1 };
        Self::new_with_lr(name, is_eh_or_norm, lr_mult, cols, rows, init)
    }

    fn new_with_lr(name: &str, is_eh_or_norm: bool, lr_mult: f32, cols: usize, rows: usize, init: Vec<f32>) -> Self {
        let n = init.len();
        let w_f16: Vec<u16> = init.iter().map(|&x| f32_to_f16(x)).collect();
        let w_snapped: Vec<f32> = w_f16.iter().map(|&h| f16_to_f32(h)).collect();
        Self {
            name: name.to_string(),
            is_eh_or_norm,
            lr_mult,
            cols,
            rows,
            w_init: w_snapped.clone(),
            w: w_snapped,
            m: vec![0.0f32; n],
            v: vec![0.0f32; n],
            g: vec![0.0f32; n],
            w_f16,
            d_w_f16: std::ptr::null_mut(),
            d_dw_f32: std::ptr::null_mut(),
            d_w_f32: std::ptr::null_mut(),
            d_w_init_f16: std::ptr::null_mut(),
            d_m_f32: std::ptr::null_mut(),
            d_v_f32: std::ptr::null_mut(),
        }
    }

    fn placeholder(name: &str, is_eh_or_norm: bool) -> Self {
        Self::new(name, is_eh_or_norm, 0, 0, Vec::new())
    }

    fn gpu_resident(&self) -> bool {
        !self.d_w_f32.is_null()
            && !self.d_w_init_f16.is_null()
            && !self.d_m_f32.is_null()
            && !self.d_v_f32.is_null()
            && !self.d_dw_f32.is_null()
            && !self.d_w_f16.is_null()
    }

    /// Allocate + upload the resident optimizer buffers. On any failure
    /// every resident buffer is freed again and `Err` is returned so the
    /// caller can keep the CPU optimizer path for the whole trainer.
    /// Resident bytes for this parameter: master/m/v/grad FP32 (16B) +
    /// anchor FP16 (2B) + FP16 mirror (2B, counted in `alloc_gpu`).
    fn resident_bytes(&self) -> usize {
        self.w.len() * 18
    }

    fn alloc_gpu_resident(&mut self, dev: &dyn StreamGpuDevice) -> Result<(), String> {
        let n = self.w.len();
        let bytes = (n * 4).max(16);
        dev.set_device_active();
        let alloc = |dev: &dyn StreamGpuDevice| dev.raw_alloc_dev(bytes);
        let alloc_anchor = |dev: &dyn StreamGpuDevice| dev.raw_alloc_dev((n * 2).max(16));
        let attempt = (|| -> Result<(*mut c_void, *mut c_void, *mut c_void, *mut c_void), String> {
            let dw = alloc(dev)?;
            let dwi = match alloc_anchor(dev) {
                Ok(p) => p,
                Err(e) => {
                    dev.raw_free_dev(dw);
                    return Err(e);
                }
            };
            let dm = match alloc(dev) {
                Ok(p) => p,
                Err(e) => {
                    dev.raw_free_dev(dw);
                    dev.raw_free_dev(dwi);
                    return Err(e);
                }
            };
            let dv = match alloc(dev) {
                Ok(p) => p,
                Err(e) => {
                    dev.raw_free_dev(dw);
                    dev.raw_free_dev(dwi);
                    dev.raw_free_dev(dm);
                    return Err(e);
                }
            };
            Ok((dw, dwi, dm, dv))
        })();
        let (dw, dwi, dm, dv) = attempt?;
        self.d_w_f32 = dw;
        self.d_w_init_f16 = dwi;
        self.d_m_f32 = dm;
        self.d_v_f32 = dv;
        // Anchor is stored FP16 on device: sidecar weights originate
        // from FP16/BF16 GGUF tensors, so this is near-exact and saves
        // 2 bytes/param of the resident footprint.
        let anchor_f16: Vec<u16> = self.w_init.iter().map(|&x| f32_to_f16(x)).collect();
        unsafe {
            let _ = dev.raw_h2d_async(dw, self.w.as_ptr() as *const _, n * 4);
            let _ = dev.raw_h2d_async(dwi, anchor_f16.as_ptr() as *const _, n * 2);
            let _ = dev.raw_h2d_async(dm, self.m.as_ptr() as *const _, n * 4);
            let _ = dev.raw_h2d_async(dv, self.v.as_ptr() as *const _, n * 4);
        }
        dev.raw_stream_sync()
    }

    fn free_gpu_resident(&mut self, dev: &dyn StreamGpuDevice) {
        dev.set_device_active();
        for slot in [
            &mut self.d_w_f32,
            &mut self.d_w_init_f16,
            &mut self.d_m_f32,
            &mut self.d_v_f32,
        ] {
            if !slot.is_null() {
                dev.raw_free_dev(*slot);
                *slot = std::ptr::null_mut();
            }
        }
    }

    /// Pull resident weights (and optionally `m`/`v`) back to host so
    /// export, finite checks, CPU fallback, and release see current state.
    fn pull_gpu_resident(&mut self, dev: &dyn StreamGpuDevice, include_opt: bool) {
        if !self.gpu_resident() {
            return;
        }
        let n = self.w.len();
        dev.set_device_active();
        unsafe {
            let _ = dev.raw_d2h_async(self.w.as_mut_ptr() as *mut _, self.d_w_f32, n * 4);
            if include_opt {
                let _ = dev.raw_d2h_async(self.m.as_mut_ptr() as *mut _, self.d_m_f32, n * 4);
                let _ = dev.raw_d2h_async(self.v.as_mut_ptr() as *mut _, self.d_v_f32, n * 4);
            }
        }
        let _ = dev.raw_stream_sync();
        for (dst, &src) in self.w_f16.iter_mut().zip(self.w.iter()) {
            *dst = f32_to_f16(src);
        }
    }

    fn alloc_gpu_mirror(&mut self, dev: &dyn StreamGpuDevice) -> Result<(), String> {
        let n = self.w.len();
        dev.set_device_active();
        self.d_w_f16 = dev.raw_alloc_dev((n * 2).max(16))?;
        if let Err(e) = self.push_f16_to_gpu(dev) {
            dev.raw_free_dev(self.d_w_f16);
            self.d_w_f16 = std::ptr::null_mut();
            return Err(e);
        }
        Ok(())
    }

    fn alloc_gpu_grad(&mut self, dev: &dyn StreamGpuDevice) -> Result<(), String> {
        let n = self.w.len();
        dev.set_device_active();
        self.d_dw_f32 = dev.raw_alloc_dev((n * 4).max(16))?;
        Ok(())
    }

    fn alloc_gpu(&mut self, dev: &dyn StreamGpuDevice) -> Result<(), String> {
        self.alloc_gpu_mirror(dev)?;
        if let Err(e) = self.alloc_gpu_grad(dev) {
            self.free_gpu(dev);
            return Err(e);
        }
        Ok(())
    }

    fn gpu_mirror_bytes(&self) -> usize {
        self.w.len() * 2
    }

    fn push_f16_to_gpu(&mut self, dev: &dyn StreamGpuDevice) -> Result<(), String> {
        if self.d_w_f16.is_null() {
            return Ok(());
        }
        for (dst, &src) in self.w_f16.iter_mut().zip(self.w.iter()) {
            *dst = f32_to_f16(src);
        }
        dev.set_device_active();
        unsafe {
            let _ = dev.raw_h2d_async(self.d_w_f16, self.w_f16.as_ptr() as *const _, self.w_f16.len() * 2);
        }
        dev.raw_stream_sync()
    }

    fn push_f16_async_only(&self, dev: &dyn StreamGpuDevice) {
        if self.d_w_f16.is_null() {
            return;
        }
        unsafe {
            let _ = dev.raw_h2d_async(self.d_w_f16, self.w_f16.as_ptr() as *const _, self.w_f16.len() * 2);
        }
    }

    fn free_gpu(&mut self, dev: &dyn StreamGpuDevice) {
        self.free_gpu_resident(dev);
        dev.set_device_active();
        if !self.d_w_f16.is_null() {
            dev.raw_free_dev(self.d_w_f16);
            self.d_w_f16 = std::ptr::null_mut();
        }
        if !self.d_dw_f32.is_null() {
            dev.raw_free_dev(self.d_dw_f32);
            self.d_dw_f32 = std::ptr::null_mut();
        }
    }

    fn apply_adamw(&mut self, lr: f32, beta1: f32, beta2: f32, eps: f32, l2_anchor: f32, step: usize, freeze: bool, maintain_f16: bool) {
        if freeze || self.w.is_empty() {
            self.g.fill(0.0);
            return;
        }
        let (coeff, eps_sqrt_bc2) = adamw_coeffs(lr, beta1, beta2, eps, step);
        // Element-chunk parallel: the old per-parameter parallelism left
        // eh_proj (~41% of all elements) on one thread as critical path.
        // Elementwise update => chunking is bit-identical.
        let n = self.w.len();
        let n_thr = trainer_threads(n * 16);
        let chunk = if n_thr > 1 { n.div_ceil(n_thr) } else { n.max(1) };
        let w_init = &self.w_init;
        std::thread::scope(|sc| {
            let mut w_it = self.w.chunks_mut(chunk);
            let mut m_it = self.m.chunks_mut(chunk);
            let mut v_it = self.v.chunks_mut(chunk);
            let mut g_it = self.g.chunks_mut(chunk);
            let mut f_it = self.w_f16.chunks_mut(chunk);
            let mut i_it = w_init.chunks(chunk);
            loop {
                let (Some(wc), Some(mc), Some(vc), Some(gc), Some(fc), Some(ic)) =
                    (w_it.next(), m_it.next(), v_it.next(), g_it.next(), f_it.next(), i_it.next())
                else {
                    break;
                };
                sc.spawn(move || {
                    for i in 0..wc.len() {
                        let (w_new, m_new, v_new) = adamw_element(
                            wc[i], ic[i], mc[i], vc[i], gc[i],
                            beta1, beta2, coeff, eps_sqrt_bc2, l2_anchor,
                        );
                        wc[i] = w_new;
                        mc[i] = m_new;
                        vc[i] = v_new;
                        if maintain_f16 {
                            fc[i] = f32_to_f16(wc[i]);
                        }
                        gc[i] = 0.0;
                    }
                });
            }
        });
    }
}

/// Single-element AdamW update. The GPU kernel `amtp_adamw_k` implements
/// this exact formula; keep the two in lockstep (parity-tested on GPU).
#[allow(clippy::too_many_arguments)]
fn adamw_element(
    w: f32,
    w_init: f32,
    m: f32,
    v: f32,
    g: f32,
    beta1: f32,
    beta2: f32,
    coeff: f32,
    eps_sqrt_bc2: f32,
    l2_anchor: f32,
) -> (f32, f32, f32) {
    let mut gi = g;
    if !gi.is_finite() {
        gi = 0.0;
    }
    if l2_anchor > 0.0 {
        gi += l2_anchor * (w - w_init);
    }
    gi = gi.clamp(-5.0, 5.0);
    let mi = beta1 * m + (1.0 - beta1) * gi;
    let vi = beta2 * v + (1.0 - beta2) * gi * gi;
    let upd = coeff * mi / (vi.sqrt() + eps_sqrt_bc2);
    let w_new = if upd.is_finite() { w - upd } else { w };
    (w_new, mi, vi)
}

/// Bias-correction folding shared by the CPU and GPU AdamW paths so both
/// compute the identical update: `upd = lr*(mi/bc1)/(sqrt(vi/bc2)+eps)`
/// `= coeff*mi/(sqrt(vi)+eps_sqrt_bc2)`.
fn adamw_coeffs(lr: f32, beta1: f32, beta2: f32, eps: f32, step: usize) -> (f32, f32) {
    let bc1 = (1.0 - beta1.powi(step as i32)).max(1e-8);
    let bc2 = (1.0 - beta2.powi(step as i32)).max(1e-8);
    (lr * bc2.sqrt() / bc1, eps * bc2.sqrt())
}

/// Micro-batch row cap for stage-wise batched fwd/bwd. Bounds activation
/// scratch and per-launch work; `FERRUM_AUTO_MTP_MICRO_BATCH` overrides.
fn micro_batch_rows() -> usize {
    std::env::var("FERRUM_AUTO_MTP_MICRO_BATCH")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .map(|v| v.clamp(1, 64))
        .unwrap_or(16)
}

fn gpu_adamw_enabled() -> bool {
    !matches!(
        std::env::var("FERRUM_AUTO_MTP_GPU_ADAMW").ok().as_deref(),
        Some("0") | Some("false") | Some("off")
    )
}

/// Split `n` rows into micro-batch chunks. Empty input yields no chunks
/// (callers must not launch kernels for an empty batch).
fn chunk_ranges(n: usize, chunk: usize) -> Vec<(usize, usize)> {
    let chunk = chunk.max(1);
    let mut out = Vec::new();
    let mut start = 0;
    while start < n {
        let end = (start + chunk).min(n);
        out.push((start, end));
        start = end;
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8LoraConfig {
    pub enabled: bool,
    pub eh_rank: usize,
    pub lora_rank: usize,
}

impl Q8LoraConfig {
    pub fn from_env_defaults() -> Self {
        let eh_rank = std::env::var("FERRUM_AUTO_MTP_EH_RANK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|r| r.clamp(4, 256))
            .unwrap_or(64);
        let lora_rank = std::env::var("FERRUM_AUTO_MTP_LORA_RANK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|r| r.clamp(4, 256))
            .unwrap_or(32);
        Self { enabled: true, eh_rank, lora_rank }
    }
}

pub fn q8_lora_eligible(cfg: &AutoMtpConfig) -> bool {
    cfg.n_embd >= 32
        && cfg.n_embd % 32 == 0
        && cfg.q_dim() >= 32
        && cfg.q_dim() % 32 == 0
        && cfg.ffn_dim >= 32
        && cfg.ffn_dim % 32 == 0
}

pub fn q8_lora_footprint(
    cfg: &AutoMtpConfig,
    has_attn_gate: bool,
    has_eh_q8_base: bool,
    has_q_norm: bool,
    has_k_norm: bool,
    has_post_attn_norm: bool,
    has_post_ffn_norm: bool,
    eh_rank: usize,
    lora_rank: usize,
) -> (usize, usize, usize) {
    let d = cfg.n_embd;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let ff = cfg.ffn_dim;
    let r_eh = eh_rank.clamp(1, d.max(1));
    let r_lo = lora_rank.clamp(1, d.min(ff).min(q_dim).max(1));
    let q8_bytes_of = |rows: usize, cols: usize| -> usize { rows * (cols / 32) * 34 };
    let mut frozen_q8 = q8_bytes_of(q_dim, d)
        + q8_bytes_of(d, q_dim)
        + q8_bytes_of(ff, d)
        + q8_bytes_of(ff, d)
        + q8_bytes_of(d, ff);
    if has_attn_gate { frozen_q8 += q8_bytes_of(q_dim, d); }
    if has_eh_q8_base { frozen_q8 += q8_bytes_of(d, 4 * d); }

    let eh_trainable = 4 * d + r_eh * (4 * d) + d * r_eh;
    let mut lora_trainable = (r_lo * d + q_dim * r_lo)
        + (r_lo * q_dim + d * r_lo)
        + 2 * (r_lo * d + ff * r_lo)
        + (r_lo * ff + d * r_lo);
    if has_attn_gate { lora_trainable += r_lo * d + q_dim * r_lo; }
    let kv_trainable = 2 * (kv_dim * d);
    let gpu_linear_trainable = eh_trainable + lora_trainable + kv_trainable;

    let mut norm_trainable = 7 * d;
    if has_q_norm { norm_trainable += cfg.head_dim; }
    if has_k_norm { norm_trainable += cfg.head_dim; }
    if has_post_attn_norm { norm_trainable += d; }
    if has_post_ffn_norm { norm_trainable += d; }
    (frozen_q8, gpu_linear_trainable + norm_trainable, gpu_linear_trainable * 20)
}

pub fn fit_q8_lora_ranks_to_budget(
    cfg: &AutoMtpConfig,
    has_attn_gate: bool,
    has_eh_q8_base: bool,
    req_eh_rank: usize,
    req_lora_rank: usize,
    budget_bytes: usize,
) -> (usize, usize) {
    let mut r_eh = req_eh_rank.clamp(4, cfg.n_embd.max(4));
    let mut r_lo = req_lora_rank.clamp(4, cfg.n_embd.min(cfg.ffn_dim).min(cfg.q_dim()).max(4));
    loop {
        let (q8_b, _, adam_b) = q8_lora_footprint(
            cfg, has_attn_gate, has_eh_q8_base, false, false, false, false, r_eh, r_lo,
        );
        if q8_b + adam_b <= budget_bytes || (r_eh <= 8 && r_lo <= 4) {
            return (r_eh, r_lo);
        }
        if r_eh > 8 {
            let step = if r_eh > 64 { 16 } else { 8 };
            r_eh = r_eh.saturating_sub(step).max(8);
        }
        if r_lo > 4 {
            let step = if r_lo > 32 { 8 } else { 4 };
            r_lo = r_lo.saturating_sub(step).max(4);
        }
    }
}

struct Q8LoraAdapter {
    slot_idx: usize,
    cols: usize,
    rows: usize,
    q8_bytes: Vec<u8>,
    d_w_q8: *mut c_void,
    diag_idx: Option<usize>,
    lora_a_idx: usize,
    lora_b_idx: usize,
    rank: usize,
    lora_scale: f32,
}

unsafe impl Send for Q8LoraAdapter {}

impl Q8LoraAdapter {
    fn alloc_gpu(&mut self, dev: &dyn StreamGpuDevice) -> Result<(), String> {
        self.free_gpu(dev);
        if self.q8_bytes.is_empty() { return Ok(()); }
        dev.set_device_active();
        let ptr = dev.raw_alloc_dev(self.q8_bytes.len().max(16))?;
        unsafe {
            let rc = dev.raw_h2d_async(ptr, self.q8_bytes.as_ptr() as *const _, self.q8_bytes.len());
            if rc != 0 {
                dev.raw_free_dev(ptr);
                return Err(format!("Q8_0 H2D failed (rc={})", rc));
            }
        }
        if let Err(e) = dev.raw_stream_sync() {
            dev.raw_free_dev(ptr);
            return Err(e);
        }
        self.d_w_q8 = ptr;
        Ok(())
    }

    fn free_gpu(&mut self, dev: &dyn StreamGpuDevice) {
        if !self.d_w_q8.is_null() {
            dev.set_device_active();
            dev.raw_free_dev(self.d_w_q8);
            self.d_w_q8 = std::ptr::null_mut();
        }
    }
}

struct GpuTrainKernels {
    module: *mut c_void,
    gemm_nt: *mut c_void,
    gemm_nn: *mut c_void,
    gemm_tn: *mut c_void,
    f32_to_f16: *mut c_void,
    q8_gemm_nt: *mut c_void,
    q8_gemm_nn: *mut c_void,
    diag4_fwd: *mut c_void,
    diag4_bwd: *mut c_void,
    adamw: *mut c_void,
    #[allow(dead_code)]
    rms_fwd: *mut c_void,
    #[allow(dead_code)]
    rms_bwd: *mut c_void,
    act_fb: *mut c_void,
    buf_elems: usize,
    d_buf_a: *mut c_void,
    d_buf_b: *mut c_void,
    d_buf_c: *mut c_void,
    d_buf_d: *mut c_void,
    d_buf_d_f16_cap: usize,
    d_buf_e: *mut c_void,
    /// Bounded FP16 weight-streaming scratch for parameters whose mirror
    /// does not fit resident next to the base model. Null when even the
    /// smallest stream buffer could not be allocated.
    d_w_stream: *mut c_void,
    w_stream_elems: usize,
}

/// Row-chunk size for streaming a `rows x cols` weight through a scratch
/// of `stream_elems` FP16 elements (also bounded by the FP32 grad scratch
/// of `grad_elems` when a grad chunk must fit). Pure for unit tests.
fn stream_chunk_rows(cols: usize, stream_elems: usize, grad_elems: usize) -> usize {
    let cols = cols.max(1);
    let by_stream = stream_elems / cols;
    let by_grad = if grad_elems == 0 { usize::MAX } else { grad_elems / cols };
    by_stream.min(by_grad).max(1)
}

/// Greedy per-parameter residency plan within `budget` bytes: largest
/// parameters first (every resident byte saves the same streaming
/// traffic, and large params are the ones that cannot stream cheaply).
/// Returns a bool per input size. Pure for unit tests.
fn residency_plan(sizes: &[usize], budget: usize) -> Vec<bool> {
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(sizes[i]));
    let mut plan = vec![false; sizes.len()];
    let mut used = 0usize;
    for i in order {
        if used + sizes[i] <= budget {
            used += sizes[i];
            plan[i] = true;
        }
    }
    plan
}

impl GpuTrainKernels {
    fn compile(dev: &dyn StreamGpuDevice, max_dim: usize, micro_batch: usize, need_stream_buf: bool) -> Result<Self, String> {
        dev.set_device_active();
        let module = dev.compile_module_from_src(AUTO_MTP_TRAIN_SRC, "ferrum_auto_mtp_train")?;
        let get = |nm: &str| dev.module_get_fn(module, nm);
        let buf_elems = (max_dim * 4 * micro_batch.max(16)).max(65_536);
        let sz = buf_elems * 4;
        let sz_d = sz.max(max_dim * (micro_batch.max(16) * 32 + 128) * 2);
        let d_buf_d_f16_cap = sz_d / 2;
        let d_buf_a = dev.raw_alloc_dev(sz)?;
        let d_buf_b = dev.raw_alloc_dev(sz)?;
        let d_buf_c = dev.raw_alloc_dev(sz)?;
        let d_buf_d = dev.raw_alloc_dev(sz_d)?;
        let d_buf_e = dev.raw_alloc_dev(sz)?;
        let mut d_w_stream = std::ptr::null_mut();
        let mut w_stream_elems = 0usize;
        if need_stream_buf {
            let stream_mb = std::env::var("FERRUM_AUTO_MTP_STREAM_MB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(64);
            let mut try_mb = stream_mb;
            while try_mb >= 4 {
                if let Ok(ptr) = dev.raw_alloc_dev(try_mb * 1024 * 1024) {
                    d_w_stream = ptr;
                    w_stream_elems = try_mb * 1024 * 1024 / 2;
                    break;
                }
                try_mb /= 2;
            }
        }
        Ok(Self {
            module,
            gemm_nt: get("amtp_f16_gemm_nt_k")?,
            gemm_nn: get("amtp_f16_gemm_nn_k")?,
            gemm_tn: get("amtp_f16_gemm_tn_k")?,
            f32_to_f16: get("amtp_f32_to_f16_vec_k")?,
            q8_gemm_nt: get("amtp_q8_gemm_nt_k")?,
            q8_gemm_nn: get("amtp_q8_gemm_nn_k")?,
            diag4_fwd: get("amtp_diag4_fwd_k")?,
            diag4_bwd: get("amtp_diag4_bwd_k")?,
            adamw: get("amtp_adamw_k")?,
            rms_fwd: get("amtp_rmsnorm_fwd_k")?,
            rms_bwd: get("amtp_rmsnorm_bwd_k")?,
            act_fb: get("amtp_swiglu_geglu_fwd_bwd_k")?,
            buf_elems,
            d_buf_a,
            d_buf_b,
            d_buf_c,
            d_buf_d,
            d_buf_d_f16_cap,
            d_buf_e,
            d_w_stream,
            w_stream_elems,
        })
    }

    unsafe fn launch_f32_to_f16(&self, dev: &dyn StreamGpuDevice, src: *mut c_void, dst: *mut c_void, total: usize) {
        if total == 0 { return; }
        let mut sp = src;
        let mut dp = dst;
        let mut ti = total as i32;
        let mut ps: [*mut c_void; 3] = [&mut sp as *mut _ as *mut _, &mut dp as *mut _ as *mut _, &mut ti as *mut _ as *mut _];
        let _ = dev.raw_launch(self.f32_to_f16, ((total as u32) + 255) / 256, 1, 1, 256, 1, 1, 0, &mut ps);
    }

    unsafe fn launch_gemm_tn(
        &self,
        dev: &dyn StreamGpuDevice,
        mut dyp: *mut c_void,
        mut xp: *mut c_void,
        mut dwp: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        mut scale: f32,
        mut accum: i32,
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        let tile_k: u32 = if k <= 32 { 32 } else if k <= 64 { 64 } else { 256 };
        let rows_per_cta: u32 = 256 / tile_k;
        let gx = ((k as u32) + tile_k - 1) / tile_k;
        let gy = ((n as u32) + rows_per_cta - 1) / rows_per_cta;
        let (mut mi, mut ni, mut ki) = (m as i32, n as i32, k as i32);
        let mut ps: [*mut c_void; 8] = [
            &mut dyp as *mut _ as *mut _,
            &mut xp as *mut _ as *mut _,
            &mut dwp as *mut _ as *mut _,
            &mut mi as *mut _ as *mut _,
            &mut ni as *mut _ as *mut _,
            &mut ki as *mut _ as *mut _,
            &mut scale as *mut _ as *mut _,
            &mut accum as *mut _ as *mut _,
        ];
        let _ = dev.raw_launch(self.gemm_tn, gx, gy, 1, 256, 1, 1, 0, &mut ps);
    }

    unsafe fn linear_fwd_adapted(&self, dev: &dyn StreamGpuDevice, x: &[f32], ad: &Q8LoraAdapter, params: &[ParamOptBuf], m: usize) -> Result<Vec<f32>, String> {
        let (k, n, r) = (ad.cols, ad.rows, ad.rank);
        if m * k > self.buf_elems || m * n > self.buf_elems || m * r > self.buf_elems {
            return Err("scratch overflow".to_string());
        }
        if !ad.q8_bytes.is_empty() && ad.d_w_q8.is_null() { return Err("missing GPU Q8_0 base".to_string()); }
        let (pa, pb) = (&params[ad.lora_a_idx], &params[ad.lora_b_idx]);
        if pa.d_w_f16.is_null() || pb.d_w_f16.is_null() { return Err("missing GPU LoRA mirror".to_string()); }
        if let Some(di) = ad.diag_idx {
            if params[di].d_w_f16.is_null() { return Err("missing GPU diag4 mirror".to_string()); }
        }
        dev.set_device_active();
        let _ = dev.raw_h2d_async(self.d_buf_a, x.as_ptr() as *const _, m * k * 4);
        self.launch_f32_to_f16(dev, self.d_buf_a, self.d_buf_c, m * k);
        let mut y_init = false;
        if !ad.d_w_q8.is_null() {
            let (mut ap, mut bp, mut cp) = (self.d_buf_c, ad.d_w_q8, self.d_buf_b);
            let (mut mi, mut ni, mut ki, mut acc) = (m as i32, n as i32, k as i32, 0i32);
            let mut ps: [*mut c_void; 7] = [
                &mut ap as *mut _ as *mut _, &mut bp as *mut _ as *mut _, &mut cp as *mut _ as *mut _,
                &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                &mut acc as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(self.q8_gemm_nt, ((n as u32) + 3) / 4, ((m as u32) + 15) / 16, 1, 128, 1, 1, 0, &mut ps);
            y_init = true;
        }
        if let Some(di) = ad.diag_idx {
            let (mut xp, mut dp, mut yp) = (self.d_buf_a, params[di].d_w_f16, self.d_buf_b);
            let (mut mi, mut dim_i, mut acc) = (m as i32, n as i32, i32::from(y_init));
            let mut ps: [*mut c_void; 6] = [
                &mut xp as *mut _ as *mut _, &mut dp as *mut _ as *mut _, &mut yp as *mut _ as *mut _,
                &mut mi as *mut _ as *mut _, &mut dim_i as *mut _ as *mut _, &mut acc as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(self.diag4_fwd, ((m * n) as u32 + 255) / 256, 1, 1, 256, 1, 1, 0, &mut ps);
            y_init = true;
        }
        {
            let (mut ap, mut bp, mut cp) = (self.d_buf_c, pa.d_w_f16, self.d_buf_d);
            let (mut mi, mut ri, mut ki, mut sc1, mut acc0) = (m as i32, r as i32, k as i32, 1.0f32, 0i32);
            let mut ps_a: [*mut c_void; 8] = [
                &mut ap as *mut _ as *mut _, &mut bp as *mut _ as *mut _, &mut cp as *mut _ as *mut _,
                &mut mi as *mut _ as *mut _, &mut ri as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                &mut sc1 as *mut _ as *mut _, &mut acc0 as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(self.gemm_nt, ((r as u32) + 3) / 4, ((m as u32) + 15) / 16, 1, 128, 1, 1, 0, &mut ps_a);
            self.launch_f32_to_f16(dev, self.d_buf_d, self.d_buf_e, m * r);

            let (mut zp, mut bbp, mut yp) = (self.d_buf_e, pb.d_w_f16, self.d_buf_b);
            let (mut ni, mut scb, mut acc_y) = (n as i32, ad.lora_scale, i32::from(y_init));
            let mut ps_b: [*mut c_void; 8] = [
                &mut zp as *mut _ as *mut _, &mut bbp as *mut _ as *mut _, &mut yp as *mut _ as *mut _,
                &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ri as *mut _ as *mut _,
                &mut scb as *mut _ as *mut _, &mut acc_y as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(self.gemm_nt, ((n as u32) + 3) / 4, ((m as u32) + 15) / 16, 1, 128, 1, 1, 0, &mut ps_b);
        }
        let mut out = vec![0.0f32; m * n];
        let _ = dev.raw_d2h_async(out.as_mut_ptr() as *mut _, self.d_buf_b, m * n * 4);
        dev.raw_stream_sync()?;
        Ok(out)
    }

    unsafe fn linear_bwd_adapted(&self, dev: &dyn StreamGpuDevice, x: &[f32], dy: &[f32], ad: &Q8LoraAdapter, params: &[ParamOptBuf], m: usize, compute_dw: bool) -> Result<Vec<f32>, String> {
        let (k, n, r) = (ad.cols, ad.rows, ad.rank);
        if m * k > self.buf_elems || m * n > self.buf_elems || m * r > self.buf_elems {
            return Err("scratch overflow".to_string());
        }
        if !ad.q8_bytes.is_empty() && ad.d_w_q8.is_null() { return Err("missing GPU Q8_0 base".to_string()); }
        let (pa, pb) = (&params[ad.lora_a_idx], &params[ad.lora_b_idx]);
        if pa.d_w_f16.is_null() || pb.d_w_f16.is_null() { return Err("missing GPU LoRA mirror".to_string()); }
        if compute_dw && (pa.d_dw_f32.is_null() || pb.d_dw_f32.is_null()) { return Err("missing GPU LoRA grad".to_string()); }
        if let Some(di) = ad.diag_idx {
            if params[di].d_w_f16.is_null() || (compute_dw && params[di].d_dw_f32.is_null()) {
                return Err("missing GPU diag4 mirror/grad".to_string());
            }
        }
        dev.set_device_active();
        let _ = dev.raw_h2d_async(self.d_buf_a, x.as_ptr() as *const _, m * k * 4);
        let _ = dev.raw_h2d_async(self.d_buf_b, dy.as_ptr() as *const _, m * n * 4);
        let mut dx_init = false;
        if !ad.d_w_q8.is_null() {
            let n_tiles = ((n as u32) + 63) / 64;
            let split_n = if n >= 512 { n_tiles.min(12).max(1) } else { 1 };
            if split_n > 1 {
                let _ = dev.raw_memset_async(self.d_buf_c, 0, m * k * 4);
            }
            let (mut dyp, mut wp, mut dxp) = (self.d_buf_b, ad.d_w_q8, self.d_buf_c);
            let (mut mi, mut ni, mut ki, mut acc) = (m as i32, n as i32, k as i32, 0i32);
            let mut ps: [*mut c_void; 7] = [
                &mut dyp as *mut _ as *mut _, &mut wp as *mut _ as *mut _, &mut dxp as *mut _ as *mut _,
                &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                &mut acc as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(self.q8_gemm_nn, ((k as u32) + 255) / 256, ((m as u32) + 15) / 16, split_n, 256, 1, 1, 0, &mut ps);
            dx_init = true;
        }
        if let Some(di) = ad.diag_idx {
            let (mut dyp, mut xp, mut ap, mut dap, mut dxp) = (self.d_buf_b, self.d_buf_a, params[di].d_w_f16, params[di].d_dw_f32, self.d_buf_c);
            let (mut mi, mut dim_i, mut cdw, mut adx) = (m as i32, n as i32, i32::from(compute_dw), i32::from(dx_init));
            let mut ps: [*mut c_void; 9] = [
                &mut dyp as *mut _ as *mut _, &mut xp as *mut _ as *mut _, &mut ap as *mut _ as *mut _,
                &mut dap as *mut _ as *mut _, &mut dxp as *mut _ as *mut _, &mut mi as *mut _ as *mut _,
                &mut dim_i as *mut _ as *mut _, &mut cdw as *mut _ as *mut _, &mut adx as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(self.diag4_bwd, ((n as u32) + 255) / 256, 1, 1, 256, 1, 1, 0, &mut ps);
            dx_init = true;
        }
        if compute_dw {
            self.launch_f32_to_f16(dev, self.d_buf_a, self.d_buf_e, m * k);
            let (mut xfp, mut awp, mut zp) = (self.d_buf_e, pa.d_w_f16, self.d_buf_d);
            let (mut mi, mut ri, mut ki, mut sc1, mut acc0) = (m as i32, r as i32, k as i32, 1.0f32, 0i32);
            let mut ps_z: [*mut c_void; 8] = [
                &mut xfp as *mut _ as *mut _, &mut awp as *mut _ as *mut _, &mut zp as *mut _ as *mut _,
                &mut mi as *mut _ as *mut _, &mut ri as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                &mut sc1 as *mut _ as *mut _, &mut acc0 as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(self.gemm_nt, ((r as u32) + 3) / 4, ((m as u32) + 15) / 16, 1, 128, 1, 1, 0, &mut ps_z);

            self.launch_gemm_tn(dev, self.d_buf_b, self.d_buf_d, pb.d_dw_f32, m, n, r, ad.lora_scale, 1);
        }
        {
            let (mut dyp, mut bwp, mut dzp) = (self.d_buf_b, pb.d_w_f16, self.d_buf_e);
            let (mut mi, mut ni, mut ri, mut scb, mut acc0) = (m as i32, n as i32, r as i32, ad.lora_scale, 0i32);
            let n_tiles_dz = ((n as u32) + 63) / 64;
            let split_dz = if n >= 512 && r <= 256 { n_tiles_dz.min(16).max(1) } else { 1 };
            if split_dz > 1 {
                let _ = dev.raw_memset_async(self.d_buf_e, 0, m * r * 4);
            }
            let mut ps_dz: [*mut c_void; 8] = [
                &mut dyp as *mut _ as *mut _, &mut bwp as *mut _ as *mut _, &mut dzp as *mut _ as *mut _,
                &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ri as *mut _ as *mut _,
                &mut scb as *mut _ as *mut _, &mut acc0 as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(self.gemm_nn, ((r as u32) + 255) / 256, ((m as u32) + 15) / 16, split_dz, 256, 1, 1, 0, &mut ps_dz);
        }
        if compute_dw {
            self.launch_gemm_tn(dev, self.d_buf_e, self.d_buf_a, pa.d_dw_f32, m, r, k, 1.0, 1);
        }
        {
            let (mut dzp, mut awp, mut dxp) = (self.d_buf_e, pa.d_w_f16, self.d_buf_c);
            let (mut mi, mut ri, mut ki, mut sc1, mut adx) = (m as i32, r as i32, k as i32, 1.0f32, i32::from(dx_init));
            let mut ps_dx: [*mut c_void; 8] = [
                &mut dzp as *mut _ as *mut _, &mut awp as *mut _ as *mut _, &mut dxp as *mut _ as *mut _,
                &mut mi as *mut _ as *mut _, &mut ri as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                &mut sc1 as *mut _ as *mut _, &mut adx as *mut _ as *mut _,
            ];
            let _ = dev.raw_launch(self.gemm_nn, ((k as u32) + 255) / 256, ((m as u32) + 15) / 16, 1, 256, 1, 1, 0, &mut ps_dx);
        }
        let mut dx = vec![0.0f32; m * k];
        let _ = dev.raw_d2h_async(dx.as_mut_ptr() as *mut _, self.d_buf_c, m * k * 4);
        dev.raw_stream_sync()?;
        Ok(dx)
    }

    unsafe fn linear_fwd(&self, dev: &dyn StreamGpuDevice, x: &[f32], p: &ParamOptBuf, m: usize) -> Result<Vec<f32>, String> {
        let k = p.cols;
        let n = p.rows;
        if m * k > self.buf_elems || m * n > self.buf_elems {
            return Err("scratch overflow".to_string());
        }
        dev.set_device_active();
        let _ = dev.raw_h2d_async(self.d_buf_a, x.as_ptr() as *const _, m * k * 4);
        self.launch_f32_to_f16(dev, self.d_buf_a, self.d_buf_c, m * k);
        let d_x = self.d_buf_c;
        let d_y = self.d_buf_b;
        if p.d_w_f16.is_null() {
            // Streaming: upload the FP16 weight in row chunks through the
            // bounded scratch, one GEMM per chunk. Output columns are
            // strided on host, so each sample row segment is copied back
            // separately (stream-ordered, single sync at the end).
            if self.d_w_stream.is_null() || self.w_stream_elems < k {
                return Err("no resident mirror and no stream buffer".to_string());
            }
            let chunk = stream_chunk_rows(k, self.w_stream_elems, 0);
            let mut out = vec![0.0f32; m * n];
            let mut a = 0usize;
            while a < n {
                let b = (a + chunk).min(n);
                let cn = b - a;
                let _ = dev.raw_h2d_async(
                    self.d_w_stream,
                    p.w_f16[a * k..b * k].as_ptr() as *const _,
                    cn * k * 2,
                );
                let mut ap = d_x;
                let mut bp = self.d_w_stream;
                let mut cp = d_y;
                let mut mi = m as i32;
                let mut ni = cn as i32;
                let mut ki = k as i32;
                let (mut sc1, mut acc0) = (1.0f32, 0i32);
                let mut ps: [*mut c_void; 8] = [
                    &mut ap as *mut _ as *mut _, &mut bp as *mut _ as *mut _, &mut cp as *mut _ as *mut _,
                    &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                    &mut sc1 as *mut _ as *mut _, &mut acc0 as *mut _ as *mut _,
                ];
                let _ = dev.raw_launch(self.gemm_nt, ((cn as u32) + 3) / 4, ((m as u32) + 15) / 16, 1, 128, 1, 1, 0, &mut ps);
                for i in 0..m {
                    let _ = dev.raw_d2h_async(
                        out[i * n + a..].as_mut_ptr() as *mut _,
                        (d_y as *mut u8).add(i * cn * 4) as *mut c_void,
                        cn * 4,
                    );
                }
                a = b;
            }
            dev.raw_stream_sync()?;
            return Ok(out);
        }
        let mut ap = d_x;
        let mut bp = p.d_w_f16;
        let mut cp = d_y;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let (mut sc1, mut acc0) = (1.0f32, 0i32);
        let mut ps: [*mut c_void; 8] = [
            &mut ap as *mut _ as *mut _, &mut bp as *mut _ as *mut _, &mut cp as *mut _ as *mut _,
            &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
            &mut sc1 as *mut _ as *mut _, &mut acc0 as *mut _ as *mut _,
        ];
        let _ = dev.raw_launch(self.gemm_nt, ((n as u32) + 3) / 4, ((m as u32) + 15) / 16, 1, 128, 1, 1, 0, &mut ps);
        let mut out = vec![0.0f32; m * n];
        let _ = dev.raw_d2h_async(out.as_mut_ptr() as *mut _, d_y, m * n * 4);
        dev.raw_stream_sync()?;
        Ok(out)
    }

    unsafe fn linear_bwd(
        &self,
        dev: &dyn StreamGpuDevice,
        x: &[f32],
        dy: &[f32],
        p: &mut ParamOptBuf,
        m: usize,
        compute_dw: bool,
    ) -> Result<Vec<f32>, String> {
        let k = p.cols;
        let n = p.rows;
        if m * k > self.buf_elems || m * n > self.buf_elems {
            return Err("scratch overflow".to_string());
        }
        let d_x = self.d_buf_a;
        let d_dy = self.d_buf_b;
        let d_dx = self.d_buf_c;
        let _ = dev.raw_h2d_async(d_x, x.as_ptr() as *const _, m * k * 4);
        if p.d_w_f16.is_null() || (compute_dw && p.d_dw_f32.is_null()) {
            if p.d_w_f16.is_null() && (self.d_w_stream.is_null() || self.w_stream_elems < k) {
                return Err("no resident mirror and no stream buffer".to_string());
            }
            // Chunk over output rows:
            // - dX accumulates in-place on GPU (`d_dx`: ci==0 overwrites, ci>0 adds),
            //   eliminating `n_chunks * m * k * 4` bytes of redundant D2H + host reduce.
            // - dW overwrites `d_buf_d` (`accum = 0`) per chunk (fixing unzeroed scratch
            //   cross-chunk contamination) and streams into one scratch buffer for parallel
            //   host accumulation into `p.g`.
            let chunk = stream_chunk_rows(k, self.w_stream_elems.max(k), self.buf_elems);
            let n_chunks = n.div_ceil(chunk);
            let mut dy_gathered = vec![0.0f32; m * n];
            for ci in 0..n_chunks {
                let a = ci * chunk;
                let b = (a + chunk).min(n);
                for i in 0..m {
                    dy_gathered[ci * m * chunk + i * (b - a)..ci * m * chunk + (i + 1) * (b - a)]
                        .copy_from_slice(&dy[i * n + a..i * n + b]);
                }
            }
            let mut host_dw: Option<Vec<f32>> =
                if compute_dw { Some(vec![0.0f32; n * k]) } else { None };
            for ci in 0..n_chunks {
                let a = ci * chunk;
                let b = (a + chunk).min(n);
                let cn = b - a;
                let _ = dev.raw_h2d_async(
                    d_dy,
                    dy_gathered[ci * m * chunk..].as_ptr() as *const _,
                    m * cn * 4,
                );
                let w_ptr = if p.d_w_f16.is_null() {
                    let _ = dev.raw_h2d_async(
                        self.d_w_stream,
                        p.w_f16[a * k..b * k].as_ptr() as *const _,
                        cn * k * 2,
                    );
                    self.d_w_stream
                } else {
                    (p.d_w_f16 as *mut u8).add(a * k * 2) as *mut c_void
                };
                let mut dyp = d_dy;
                let mut wp = w_ptr;
                let mut dxp = d_dx;
                let mut mi = m as i32;
                let mut ni = cn as i32;
                let mut ki = k as i32;
                let mut sc1 = 1.0f32;
                let mut acc_dx = i32::from(ci > 0);
                let mut ps1: [*mut c_void; 8] = [
                    &mut dyp as *mut _ as *mut _, &mut wp as *mut _ as *mut _, &mut dxp as *mut _ as *mut _,
                    &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                    &mut sc1 as *mut _ as *mut _, &mut acc_dx as *mut _ as *mut _,
                ];
                let _ = dev.raw_launch(self.gemm_nn, ((k as u32) + 255) / 256, ((m as u32) + 15) / 16, 1, 256, 1, 1, 0, &mut ps1);
                if let Some(dw) = host_dw.as_mut() {
                    let d_dw = self.d_buf_d;
                    self.launch_gemm_tn(dev, d_dy, d_x, d_dw, m, cn, k, 1.0, 0);
                    let _ = dev.raw_d2h_async(
                        dw[a * k..].as_mut_ptr() as *mut _,
                        d_dw,
                        cn * k * 4,
                    );
                }
            }
            let mut dx = vec![0.0f32; m * k];
            let _ = dev.raw_d2h_async(dx.as_mut_ptr() as *mut _, d_dx, m * k * 4);
            dev.raw_stream_sync()?;
            if let Some(ref dw) = host_dw {
                accum_grad_parallel(&mut p.g, dw);
            }
            return Ok(dx);
        }
        let _ = dev.raw_h2d_async(d_dy, dy.as_ptr() as *const _, m * n * 4);

        let mut dyp = d_dy;
        let mut wp = p.d_w_f16;
        let mut dxp = d_dx;
        let mut mi = m as i32;
        let mut ni = n as i32;
        let mut ki = k as i32;
        let mut sc1 = 1.0f32;
        let mut acc_dx = 0i32;
        let mut ps1: [*mut c_void; 8] = [
            &mut dyp as *mut _ as *mut _, &mut wp as *mut _ as *mut _, &mut dxp as *mut _ as *mut _,
            &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
            &mut sc1 as *mut _ as *mut _, &mut acc_dx as *mut _ as *mut _,
        ];
        let _ = dev.raw_launch(self.gemm_nn, ((k as u32) + 255) / 256, ((m as u32) + 15) / 16, 1, 256, 1, 1, 0, &mut ps1);

        if compute_dw {
            self.launch_gemm_tn(dev, d_dy, d_x, p.d_dw_f32, m, n, k, 1.0, 1);
        }

        let mut dx = vec![0.0f32; m * k];
        let _ = dev.raw_d2h_async(dx.as_mut_ptr() as *mut _, d_dx, m * k * 4);
        dev.raw_stream_sync()?;
        Ok(dx)
    }

    unsafe fn act_fwd_bwd(
        &self,
        dev: &dyn StreamGpuDevice,
        g: &[f32],
        u: &[f32],
        dh: &[f32],
        is_gelu: bool,
        is_bwd: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let total = g.len();
        if total > self.buf_elems {
            return Err("scratch overflow".to_string());
        }
        let d_g = self.d_buf_a;
        let d_u = self.d_buf_b;
        let d_dh = self.d_buf_c;
        let d_o1 = self.d_buf_d;
        let d_o2 = self.d_buf_e;
        let _ = dev.raw_h2d_async(d_g, g.as_ptr() as *const _, total * 4);
        let _ = dev.raw_h2d_async(d_u, u.as_ptr() as *const _, total * 4);
        if is_bwd {
            let _ = dev.raw_h2d_async(d_dh, dh.as_ptr() as *const _, total * 4);
        }
        let mut gp = d_g;
        let mut up = d_u;
        let mut dhp = d_dh;
        let mut o1p = d_o1;
        let mut o2p = d_o2;
        let mut ti = total as i32;
        let mut ig = i32::from(is_gelu);
        let mut ib = i32::from(is_bwd);
        let mut ps: [*mut c_void; 8] = [
            &mut gp as *mut _ as *mut _, &mut up as *mut _ as *mut _, &mut dhp as *mut _ as *mut _,
            &mut o1p as *mut _ as *mut _, &mut o2p as *mut _ as *mut _,
            &mut ti as *mut _ as *mut _, &mut ig as *mut _ as *mut _, &mut ib as *mut _ as *mut _,
        ];
        let _ = dev.raw_launch(self.act_fb, ((total as u32) + 255) / 256, 1, 1, 256, 1, 1, 0, &mut ps);
        let mut o1 = vec![0.0f32; total];
        let mut o2 = if is_bwd { vec![0.0f32; total] } else { Vec::new() };
        let _ = dev.raw_d2h_async(o1.as_mut_ptr() as *mut _, d_o1, total * 4);
        if is_bwd {
            let _ = dev.raw_d2h_async(o2.as_mut_ptr() as *mut _, d_o2, total * 4);
        }
        dev.raw_stream_sync()?;
        Ok((o1, o2))
    }

    /// Upload `x [m, k]` once to `d_buf_a` (FP32) and convert once to `d_buf_c` (FP16),
    /// then run multiple projections sharing `x` in a single stream batch before one sync!
    unsafe fn linear_fwd_shared_x(
        &self,
        dev: &dyn StreamGpuDevice,
        x: &[f32],
        k: usize,
        m: usize,
        projs: &[(Option<&Q8LoraAdapter>, &ParamOptBuf)],
    ) -> Result<Vec<Vec<f32>>, String> {
        if m == 0 || projs.is_empty() {
            return Ok(vec![Vec::new(); projs.len()]);
        }
        if m * k > self.buf_elems {
            return Err("scratch overflow".to_string());
        }
        for &(ad_opt, p) in projs {
            if let Some(ad) = ad_opt {
                if ad.cols != k || m * ad.rows > self.buf_elems || m * ad.rank > self.buf_elems {
                    return Err("scratch overflow".to_string());
                }
                if !ad.q8_bytes.is_empty() && ad.d_w_q8.is_null() {
                    return Err("missing GPU Q8_0 base".to_string());
                }
                if ad.diag_idx.is_some() {
                    return Err("diag4 not supported in shared_x".to_string());
                }
            } else {
                if p.cols != k || m * p.rows > self.buf_elems || p.d_w_f16.is_null() {
                    return Err("non-resident shared_x".to_string());
                }
            }
        }
        dev.set_device_active();
        let _ = dev.raw_h2d_async(self.d_buf_a, x.as_ptr() as *const _, m * k * 4);
        self.launch_f32_to_f16(dev, self.d_buf_a, self.d_buf_c, m * k);
        let mut outs: Vec<Vec<f32>> = Vec::with_capacity(projs.len());
        for &(ad_opt, p) in projs {
            let n = if let Some(ad) = ad_opt { ad.rows } else { p.rows };
            outs.push(vec![0.0f32; m * n]);
        }
        Ok(outs)
    }

    unsafe fn linear_fwd_shared_x_params(
        &self,
        dev: &dyn StreamGpuDevice,
        x: &[f32],
        k: usize,
        m: usize,
        slots: &[usize],
        adapters: &[Q8LoraAdapter],
        params: &[ParamOptBuf],
    ) -> Result<Vec<Vec<f32>>, String> {
        if m == 0 || slots.is_empty() {
            return Ok(vec![Vec::new(); slots.len()]);
        }
        if m * k > self.buf_elems {
            return Err("scratch overflow".to_string());
        }
        for &si in slots {
            if let Some(ad) = adapters.iter().find(|a| a.slot_idx == si) {
                if ad.cols != k || m * ad.rows > self.buf_elems || m * ad.rank > self.buf_elems || ad.diag_idx.is_some() {
                    return Err("scratch overflow".to_string());
                }
                if !ad.q8_bytes.is_empty() && ad.d_w_q8.is_null() {
                    return Err("missing GPU Q8_0 base".to_string());
                }
                let (pa, pb) = (&params[ad.lora_a_idx], &params[ad.lora_b_idx]);
                if pa.d_w_f16.is_null() || pb.d_w_f16.is_null() {
                    return Err("missing GPU LoRA mirror".to_string());
                }
            } else {
                let p = &params[si];
                if p.cols != k || m * p.rows > self.buf_elems || p.d_w_f16.is_null() {
                    return Err("non-resident shared_x".to_string());
                }
            }
        }
        dev.set_device_active();
        let _ = dev.raw_h2d_async(self.d_buf_a, x.as_ptr() as *const _, m * k * 4);
        self.launch_f32_to_f16(dev, self.d_buf_a, self.d_buf_c, m * k);
        let mut outs: Vec<Vec<f32>> = Vec::with_capacity(slots.len());
        for &si in slots {
            if let Some(ad) = adapters.iter().find(|a| a.slot_idx == si) {
                let (n, r) = (ad.rows, ad.rank);
                let (pa, pb) = (&params[ad.lora_a_idx], &params[ad.lora_b_idx]);
                let mut y_init = false;
                if !ad.d_w_q8.is_null() {
                    let (mut ap, mut bp, mut cp) = (self.d_buf_c, ad.d_w_q8, self.d_buf_b);
                    let (mut mi, mut ni, mut ki, mut acc) = (m as i32, n as i32, k as i32, 0i32);
                    let mut ps: [*mut c_void; 7] = [
                        &mut ap as *mut _ as *mut _, &mut bp as *mut _ as *mut _, &mut cp as *mut _ as *mut _,
                        &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                        &mut acc as *mut _ as *mut _,
                    ];
                    let _ = dev.raw_launch(self.q8_gemm_nt, ((n as u32) + 3) / 4, ((m as u32) + 15) / 16, 1, 128, 1, 1, 0, &mut ps);
                    y_init = true;
                }
                let (mut ap, mut bp, mut cp) = (self.d_buf_c, pa.d_w_f16, self.d_buf_d);
                let (mut mi, mut ri, mut ki, mut sc1, mut acc0) = (m as i32, r as i32, k as i32, 1.0f32, 0i32);
                let mut ps_a: [*mut c_void; 8] = [
                    &mut ap as *mut _ as *mut _, &mut bp as *mut _ as *mut _, &mut cp as *mut _ as *mut _,
                    &mut mi as *mut _ as *mut _, &mut ri as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                    &mut sc1 as *mut _ as *mut _, &mut acc0 as *mut _ as *mut _,
                ];
                let _ = dev.raw_launch(self.gemm_nt, ((r as u32) + 3) / 4, ((m as u32) + 15) / 16, 1, 128, 1, 1, 0, &mut ps_a);
                self.launch_f32_to_f16(dev, self.d_buf_d, self.d_buf_e, m * r);

                let (mut zp, mut bbp, mut yp) = (self.d_buf_e, pb.d_w_f16, self.d_buf_b);
                let (mut ni, mut scb, mut acc_y) = (n as i32, ad.lora_scale, i32::from(y_init));
                let mut ps_b: [*mut c_void; 8] = [
                    &mut zp as *mut _ as *mut _, &mut bbp as *mut _ as *mut _, &mut yp as *mut _ as *mut _,
                    &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ri as *mut _ as *mut _,
                    &mut scb as *mut _ as *mut _, &mut acc_y as *mut _ as *mut _,
                ];
                let _ = dev.raw_launch(self.gemm_nt, ((n as u32) + 3) / 4, ((m as u32) + 15) / 16, 1, 128, 1, 1, 0, &mut ps_b);
                let mut out = vec![0.0f32; m * n];
                let _ = dev.raw_d2h_async(out.as_mut_ptr() as *mut _, self.d_buf_b, m * n * 4);
                outs.push(out);
            } else {
                let p = &params[si];
                let n = p.rows;
                let (mut ap, mut bp, mut cp) = (self.d_buf_c, p.d_w_f16, self.d_buf_b);
                let (mut mi, mut ni, mut ki, mut sc1, mut acc0) = (m as i32, n as i32, k as i32, 1.0f32, 0i32);
                let mut ps: [*mut c_void; 8] = [
                    &mut ap as *mut _ as *mut _, &mut bp as *mut _ as *mut _, &mut cp as *mut _ as *mut _,
                    &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                    &mut sc1 as *mut _ as *mut _, &mut acc0 as *mut _ as *mut _,
                ];
                let _ = dev.raw_launch(self.gemm_nt, ((n as u32) + 3) / 4, ((m as u32) + 15) / 16, 1, 128, 1, 1, 0, &mut ps);
                let mut out = vec![0.0f32; m * n];
                let _ = dev.raw_d2h_async(out.as_mut_ptr() as *mut _, self.d_buf_b, m * n * 4);
                outs.push(out);
            }
        }
        dev.raw_stream_sync()?;
        let _ = Self::linear_fwd_shared_x;
        Ok(outs)
    }

    /// Upload `x [m, k]` once and accumulate `dx = sum_j dy_j * W_j` in-place on GPU (`d_buf_c`),
    /// returning the summed `dx` in a single D2H + stream sync!
    unsafe fn linear_bwd_shared_x_sum_params(
        &self,
        dev: &dyn StreamGpuDevice,
        x: &[f32],
        k: usize,
        m: usize,
        slots_and_dys: &[(usize, &[f32])],
        adapters: &[Q8LoraAdapter],
        params: &[ParamOptBuf],
        compute_dw: bool,
    ) -> Result<Vec<f32>, String> {
        if m == 0 || slots_and_dys.is_empty() {
            return Ok(vec![0.0f32; m * k]);
        }
        if m * k > self.buf_elems {
            return Err("scratch overflow".to_string());
        }
        for &(si, dy) in slots_and_dys {
            if let Some(ad) = adapters.iter().find(|a| a.slot_idx == si) {
                if ad.cols != k || dy.len() != m * ad.rows || m * ad.rows > self.buf_elems || m * ad.rank > self.buf_elems || ad.diag_idx.is_some() {
                    return Err("scratch overflow".to_string());
                }
                if !ad.q8_bytes.is_empty() && ad.d_w_q8.is_null() {
                    return Err("missing GPU Q8_0 base".to_string());
                }
                let (pa, pb) = (&params[ad.lora_a_idx], &params[ad.lora_b_idx]);
                if pa.d_w_f16.is_null() || pb.d_w_f16.is_null() {
                    return Err("missing GPU LoRA mirror".to_string());
                }
                if compute_dw && (pa.d_dw_f32.is_null() || pb.d_dw_f32.is_null()) {
                    return Err("missing GPU LoRA grad".to_string());
                }
            } else {
                let p = &params[si];
                if p.cols != k || dy.len() != m * p.rows || m * p.rows > self.buf_elems || p.d_w_f16.is_null() {
                    return Err("non-resident shared_x bwd".to_string());
                }
                if compute_dw && p.d_dw_f32.is_null() {
                    return Err("missing GPU grad".to_string());
                }
            }
        }
        dev.set_device_active();
        let _ = dev.raw_h2d_async(self.d_buf_a, x.as_ptr() as *const _, m * k * 4);
        let mut dx_init = false;
        for &(si, dy) in slots_and_dys {
            if let Some(ad) = adapters.iter().find(|a| a.slot_idx == si) {
                let (n, r) = (ad.rows, ad.rank);
                let (pa, pb) = (&params[ad.lora_a_idx], &params[ad.lora_b_idx]);
                let _ = dev.raw_h2d_async(self.d_buf_b, dy.as_ptr() as *const _, m * n * 4);
                if !ad.d_w_q8.is_null() {
                    let n_tiles = ((n as u32) + 63) / 64;
                    let split_n = if n >= 512 { n_tiles.min(12).max(1) } else { 1 };
                    if split_n > 1 && !dx_init {
                        let _ = dev.raw_memset_async(self.d_buf_c, 0, m * k * 4);
                    }
                    let (mut dyp, mut wp, mut dxp) = (self.d_buf_b, ad.d_w_q8, self.d_buf_c);
                    let (mut mi, mut ni, mut ki, mut acc) = (m as i32, n as i32, k as i32, i32::from(dx_init || split_n > 1));
                    let mut ps: [*mut c_void; 7] = [
                        &mut dyp as *mut _ as *mut _, &mut wp as *mut _ as *mut _, &mut dxp as *mut _ as *mut _,
                        &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                        &mut acc as *mut _ as *mut _,
                    ];
                    let _ = dev.raw_launch(self.q8_gemm_nn, ((k as u32) + 255) / 256, ((m as u32) + 15) / 16, split_n, 256, 1, 1, 0, &mut ps);
                    dx_init = true;
                }
                if compute_dw {
                    self.launch_f32_to_f16(dev, self.d_buf_a, self.d_buf_e, m * k);
                    let (mut xfp, mut awp, mut zp) = (self.d_buf_e, pa.d_w_f16, self.d_buf_d);
                    let (mut mi, mut ri, mut ki, mut sc1, mut acc0) = (m as i32, r as i32, k as i32, 1.0f32, 0i32);
                    let mut ps_z: [*mut c_void; 8] = [
                        &mut xfp as *mut _ as *mut _, &mut awp as *mut _ as *mut _, &mut zp as *mut _ as *mut _,
                        &mut mi as *mut _ as *mut _, &mut ri as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                        &mut sc1 as *mut _ as *mut _, &mut acc0 as *mut _ as *mut _,
                    ];
                    let _ = dev.raw_launch(self.gemm_nt, ((r as u32) + 3) / 4, ((m as u32) + 15) / 16, 1, 128, 1, 1, 0, &mut ps_z);

                    self.launch_gemm_tn(dev, self.d_buf_b, self.d_buf_d, pb.d_dw_f32, m, n, r, ad.lora_scale, 1);
                }
                {
                    let (mut dyp, mut bwp, mut dzp) = (self.d_buf_b, pb.d_w_f16, self.d_buf_e);
                    let (mut mi, mut ni, mut ri, mut scb, mut acc0) = (m as i32, n as i32, r as i32, ad.lora_scale, 0i32);
                    let n_tiles_dz = ((n as u32) + 63) / 64;
                    let split_dz = if n >= 512 && r <= 256 { n_tiles_dz.min(16).max(1) } else { 1 };
                    if split_dz > 1 {
                        let _ = dev.raw_memset_async(self.d_buf_e, 0, m * r * 4);
                    }
                    let mut ps_dz: [*mut c_void; 8] = [
                        &mut dyp as *mut _ as *mut _, &mut bwp as *mut _ as *mut _, &mut dzp as *mut _ as *mut _,
                        &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ri as *mut _ as *mut _,
                        &mut scb as *mut _ as *mut _, &mut acc0 as *mut _ as *mut _,
                    ];
                    let _ = dev.raw_launch(self.gemm_nn, ((r as u32) + 255) / 256, ((m as u32) + 15) / 16, split_dz, 256, 1, 1, 0, &mut ps_dz);
                }
                if compute_dw {
                    self.launch_gemm_tn(dev, self.d_buf_e, self.d_buf_a, pa.d_dw_f32, m, r, k, 1.0, 1);
                }
                {
                    let (mut dzp, mut awp, mut dxp) = (self.d_buf_e, pa.d_w_f16, self.d_buf_c);
                    let (mut mi, mut ri, mut ki, mut sc1, mut adx) = (m as i32, r as i32, k as i32, 1.0f32, i32::from(dx_init));
                    let mut ps_dx: [*mut c_void; 8] = [
                        &mut dzp as *mut _ as *mut _, &mut awp as *mut _ as *mut _, &mut dxp as *mut _ as *mut _,
                        &mut mi as *mut _ as *mut _, &mut ri as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                        &mut sc1 as *mut _ as *mut _, &mut adx as *mut _ as *mut _,
                    ];
                    let _ = dev.raw_launch(self.gemm_nn, ((k as u32) + 255) / 256, ((m as u32) + 15) / 16, 1, 256, 1, 1, 0, &mut ps_dx);
                    dx_init = true;
                }
            } else {
                let p = &params[si];
                let n = p.rows;
                let _ = dev.raw_h2d_async(self.d_buf_b, dy.as_ptr() as *const _, m * n * 4);
                let (mut dyp, mut wp, mut dxp) = (self.d_buf_b, p.d_w_f16, self.d_buf_c);
                let (mut mi, mut ni, mut ki, mut sc1, mut acc_dx) = (m as i32, n as i32, k as i32, 1.0f32, i32::from(dx_init));
                let mut ps1: [*mut c_void; 8] = [
                    &mut dyp as *mut _ as *mut _, &mut wp as *mut _ as *mut _, &mut dxp as *mut _ as *mut _,
                    &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
                    &mut sc1 as *mut _ as *mut _, &mut acc_dx as *mut _ as *mut _,
                ];
                let _ = dev.raw_launch(self.gemm_nn, ((k as u32) + 255) / 256, ((m as u32) + 15) / 16, 1, 256, 1, 1, 0, &mut ps1);
                dx_init = true;
                if compute_dw {
                    self.launch_gemm_tn(dev, self.d_buf_b, self.d_buf_a, p.d_dw_f32, m, n, k, 1.0, 1);
                }
            }
        }
        let mut dx = vec![0.0f32; m * k];
        if dx_init {
            let _ = dev.raw_d2h_async(dx.as_mut_ptr() as *mut _, self.d_buf_c, m * k * 4);
            dev.raw_stream_sync()?;
        }
        Ok(dx)
    }

    /// GPU FP16 Subspace logits: `S [m, u] = H_f16 [m, d] * W_u_f16 [u, d]^T`.
    /// Leaves `W_u_f16` resident in `d_buf_d` so `subspace_grad_bwd` can backprop without re-uploading `W_u`!
    unsafe fn subspace_logits_fwd(
        &self,
        dev: &dyn StreamGpuDevice,
        h_norm_f32: &[f32],
        w_u_f16: &[u16],
        m: usize,
        u: usize,
        d: usize,
    ) -> Result<Vec<f32>, String> {
        if m == 0 || u == 0 {
            return Ok(Vec::new());
        }
        if m * d > self.buf_elems || m * u > self.buf_elems || u * d > self.d_buf_d_f16_cap {
            return Err("scratch overflow".to_string());
        }
        dev.set_device_active();
        let _ = dev.raw_h2d_async(self.d_buf_a, h_norm_f32.as_ptr() as *const _, m * d * 4);
        self.launch_f32_to_f16(dev, self.d_buf_a, self.d_buf_c, m * d);
        let _ = dev.raw_h2d_async(self.d_buf_d, w_u_f16.as_ptr() as *const _, u * d * 2);
        let (mut ap, mut bp, mut cp) = (self.d_buf_c, self.d_buf_d, self.d_buf_b);
        let (mut mi, mut ni, mut ki, mut sc1, mut acc0) = (m as i32, u as i32, d as i32, 1.0f32, 0i32);
        let mut ps: [*mut c_void; 8] = [
            &mut ap as *mut _ as *mut _, &mut bp as *mut _ as *mut _, &mut cp as *mut _ as *mut _,
            &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
            &mut sc1 as *mut _ as *mut _, &mut acc0 as *mut _ as *mut _,
        ];
        let _ = dev.raw_launch(self.gemm_nt, ((u as u32) + 3) / 4, ((m as u32) + 15) / 16, 1, 128, 1, 1, 0, &mut ps);
        let mut out = vec![0.0f32; m * u];
        let _ = dev.raw_d2h_async(out.as_mut_ptr() as *mut _, self.d_buf_b, m * u * 4);
        dev.raw_stream_sync()?;
        Ok(out)
    }

    /// GPU FP16 Subspace gradient backprop: `dH_norm [m, d] = dZ [m, u] * W_u_f16 [u, d]`
    /// reusing `W_u_f16` already uploaded to `d_buf_d` by `subspace_logits_fwd`!
    unsafe fn subspace_grad_bwd(
        &self,
        dev: &dyn StreamGpuDevice,
        dz_f32: &[f32],
        m: usize,
        u: usize,
        d: usize,
    ) -> Result<Vec<f32>, String> {
        if m == 0 || u == 0 {
            return Ok(vec![0.0f32; m * d]);
        }
        if m * d > self.buf_elems || m * u > self.buf_elems || u * d > self.d_buf_d_f16_cap {
            return Err("scratch overflow".to_string());
        }
        dev.set_device_active();
        let _ = dev.raw_h2d_async(self.d_buf_b, dz_f32.as_ptr() as *const _, m * u * 4);
        let (mut dyp, mut wp, mut dxp) = (self.d_buf_b, self.d_buf_d, self.d_buf_c);
        let (mut mi, mut ni, mut ki, mut sc1, mut acc0) = (m as i32, u as i32, d as i32, 1.0f32, 0i32);
        let mut ps: [*mut c_void; 8] = [
            &mut dyp as *mut _ as *mut _, &mut wp as *mut _ as *mut _, &mut dxp as *mut _ as *mut _,
            &mut mi as *mut _ as *mut _, &mut ni as *mut _ as *mut _, &mut ki as *mut _ as *mut _,
            &mut sc1 as *mut _ as *mut _, &mut acc0 as *mut _ as *mut _,
        ];
        let _ = dev.raw_launch(self.gemm_nn, ((d as u32) + 255) / 256, ((m as u32) + 15) / 16, 1, 256, 1, 1, 0, &mut ps);
        let mut dh = vec![0.0f32; m * d];
        let _ = dev.raw_d2h_async(dh.as_mut_ptr() as *mut _, self.d_buf_c, m * d * 4);
        dev.raw_stream_sync()?;
        Ok(dh)
    }

    /// Launch resident AdamW for one parameter. Async on the trainer
    /// stream; the caller syncs once after all parameters are queued.
    unsafe fn launch_adamw(
        &self,
        dev: &dyn StreamGpuDevice,
        p: &ParamOptBuf,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        l2_anchor: f32,
        step: usize,
    ) {
        if !p.gpu_resident() || p.w.is_empty() {
            return;
        }
        let (coeff, eps_sqrt_bc2) = adamw_coeffs(lr, beta1, beta2, eps, step);
        let mut wp = p.d_w_f32;
        let mut wip = p.d_w_init_f16;
        let mut mp = p.d_m_f32;
        let mut vp = p.d_v_f32;
        let mut gp = p.d_dw_f32;
        let mut fp = p.d_w_f16;
        let mut total = p.w.len() as i64;
        let mut b1 = beta1;
        let mut b2 = beta2;
        let mut cf = coeff;
        let mut ep = eps_sqrt_bc2;
        let mut la = l2_anchor;
        let mut ps: [*mut c_void; 12] = [
            &mut wp as *mut _ as *mut _, &mut wip as *mut _ as *mut _,
            &mut mp as *mut _ as *mut _, &mut vp as *mut _ as *mut _,
            &mut gp as *mut _ as *mut _, &mut fp as *mut _ as *mut _,
            &mut total as *mut _ as *mut _, &mut b1 as *mut _ as *mut _,
            &mut b2 as *mut _ as *mut _, &mut cf as *mut _ as *mut _,
            &mut ep as *mut _ as *mut _, &mut la as *mut _ as *mut _,
        ];
        let blocks = ((p.w.len() as u64) + 255) / 256;
        let _ = dev.raw_launch(self.adamw, blocks as u32, 1, 1, 256, 1, 1, 0, &mut ps);
    }

    fn unload(&self, dev: &dyn StreamGpuDevice) {
        dev.set_device_active();
        for p in [self.d_buf_a, self.d_buf_b, self.d_buf_c, self.d_buf_d, self.d_buf_e, self.d_w_stream] {
            if !p.is_null() {
                dev.raw_free_dev(p);
            }
        }
        if !self.module.is_null() {
            dev.module_unload(self.module);
        }
    }
}

// ---------------------------------------------------------------------------
// Exact FP32 RMSNorm forward/backward + Linear forward/backward helpers
// ---------------------------------------------------------------------------

#[inline]
fn rms_fwd_row(x: &[f32], w: &[f32], eps: f32) -> (Vec<f32>, f32) {
    let d = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / d.max(1) as f32 + eps).sqrt();
    let mut y = vec![0.0f32; d];
    for i in 0..d {
        y[i] = x[i] * inv * w[i];
    }
    (y, inv)
}

#[inline]
fn rms_bwd_row(dy: &[f32], x: &[f32], w: &[f32], inv: f32, dw: &mut [f32]) -> Vec<f32> {
    let d = x.len();
    let mut dot = 0.0f32;
    for i in 0..d {
        dot += dy[i] * w[i] * x[i] * inv;
    }
    let mean_dot = dot / d.max(1) as f32;
    let mut dx = vec![0.0f32; d];
    for i in 0..d {
        let xhat = x[i] * inv;
        dx[i] = inv * (dy[i] * w[i] - xhat * mean_dot);
        dw[i] += dy[i] * xhat;
    }
    dx
}

fn trainer_threads(work: usize) -> usize {
    if work < 1 << 21 {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(8)
}

fn accum_grad_parallel(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    let n_thr = trainer_threads(n * 8);
    if n_thr <= 1 || n == 0 {
        for (d, &s) in dst[..n].iter_mut().zip(src[..n].iter()) {
            *d += s;
        }
        return;
    }
    let chunk = n.div_ceil(n_thr);
    std::thread::scope(|sc| {
        for (dc, sc_in) in dst[..n].chunks_mut(chunk).zip(src[..n].chunks(chunk)) {
            sc.spawn(move || {
                for (d, &s) in dc.iter_mut().zip(sc_in.iter()) {
                    *d += s;
                }
            });
        }
    });
}

/// CPU linear forward `y[m,n] = x[m,k] * w[n,k]^T`, row-chunk parallel.
/// The trainer previously ran this single-threaded scalar even though the
/// daemon path is CPU-forced, which dominated step time at d>=2048.
fn mat_fwd_cpu(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    let n_thr = trainer_threads(m * n * k);
    if n_thr <= 1 || m == 0 || n == 0 {
        for r in 0..m {
            let xr = &x[r * k..(r + 1) * k];
            for c in 0..n {
                let wr = &w[c * k..(c + 1) * k];
                let mut acc = 0.0f32;
                for j in 0..k {
                    acc += xr[j] * wr[j];
                }
                y[r * n + c] = acc;
            }
        }
        return y;
    }
    if m == 1 {
        // Split output columns; y is one contiguous row.
        let chunk = n.div_ceil(n_thr);
        std::thread::scope(|sc| {
            for (ci, ychunk) in y.chunks_mut(chunk).enumerate() {
                let c0 = ci * chunk;
                sc.spawn(move || {
                    for (off, yc) in ychunk.iter_mut().enumerate() {
                        let wr = &w[(c0 + off) * k..(c0 + off + 1) * k];
                        let mut acc = 0.0f32;
                        for j in 0..k {
                            acc += x[j] * wr[j];
                        }
                        *yc = acc;
                    }
                });
            }
        });
    } else {
        // Split batch rows; each y chunk is whole rows.
        let rows_per = m.div_ceil(n_thr);
        std::thread::scope(|sc| {
            for (ci, ychunk) in y.chunks_mut(rows_per * n).enumerate() {
                let r0 = ci * rows_per;
                sc.spawn(move || {
                    for (off, yrow) in ychunk.chunks_mut(n).enumerate() {
                        let xr = &x[(r0 + off) * k..(r0 + off + 1) * k];
                        for c in 0..n {
                            let wr = &w[c * k..(c + 1) * k];
                            let mut acc = 0.0f32;
                            for j in 0..k {
                                acc += xr[j] * wr[j];
                            }
                            yrow[c] = acc;
                        }
                    }
                });
            }
        });
    }
    y
}

/// CPU linear backward: `dx[m,k] = dy[m,n] * w[n,k]`, `dw[n,k] += dy^T x`.
/// Parallel over output rows `n`: each thread owns a contiguous `dw`
/// chunk and accumulates a private `dx` partial, summed in thread order
/// afterwards (deterministic for a fixed thread count).
fn mat_bwd_cpu(x: &[f32], dy: &[f32], w: &[f32], dw: &mut [f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut dx = vec![0.0f32; m * k];
    let n_thr = trainer_threads(m * n * k);
    if n_thr <= 1 || m == 0 || n == 0 {
        for r in 0..m {
            let dyr = &dy[r * n..(r + 1) * n];
            let xr = &x[r * k..(r + 1) * k];
            let dxr = &mut dx[r * k..(r + 1) * k];
            for c in 0..n {
                let g = dyr[c];
                let wr = &w[c * k..(c + 1) * k];
                let dwr = &mut dw[c * k..(c + 1) * k];
                for j in 0..k {
                    dxr[j] += g * wr[j];
                    dwr[j] += g * xr[j];
                }
            }
        }
        return dx;
    }
    let rows_per = n.div_ceil(n_thr);
    let partials: Vec<Vec<f32>> = std::thread::scope(|sc| {
        let mut handles = Vec::new();
        for (ci, dwchunk) in dw.chunks_mut(rows_per * k).enumerate() {
            let c0 = ci * rows_per;
            handles.push(sc.spawn(move || {
                let mut dx_part = vec![0.0f32; m * k];
                for (off, dwr) in dwchunk.chunks_mut(k).enumerate() {
                    let c = c0 + off;
                    let wr = &w[c * k..(c + 1) * k];
                    for r in 0..m {
                        let g = dy[r * n + c];
                        let xr = &x[r * k..(r + 1) * k];
                        let dxr = &mut dx_part[r * k..(r + 1) * k];
                        for j in 0..k {
                            dxr[j] += g * wr[j];
                            dwr[j] += g * xr[j];
                        }
                    }
                }
                dx_part
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
    });
    for part in &partials {
        for (a, &b) in dx.iter_mut().zip(part.iter()) {
            *a += b;
        }
    }
    dx
}

fn q8_mat_fwd_cpu(x: &[f32], q8_bytes: &[u8], m: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; m * rows];
    if m == 0 || rows == 0 || cols == 0 || q8_bytes.is_empty() {
        return y;
    }
    let nb = cols / 32;
    let row_b = nb * 34;
    let n_thr = trainer_threads(m * rows * cols);
    let dot_row = |xr: &[f32], wr: &[u8]| -> f32 {
        let mut acc = 0.0f32;
        for b in 0..nb {
            let blk = &wr[b * 34..b * 34 + 34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let xb = &xr[b * 32..b * 32 + 32];
            let mut bsum = 0.0f32;
            for j in 0..32 {
                bsum += xb[j] * ((blk[2 + j] as i8) as f32);
            }
            acc += bsum * d;
        }
        acc
    };
    if n_thr <= 1 || rows < n_thr * 2 {
        for mi in 0..m {
            let xr = &x[mi * cols..(mi + 1) * cols];
            for r in 0..rows {
                y[mi * rows + r] = dot_row(xr, &q8_bytes[r * row_b..(r + 1) * row_b]);
            }
        }
        return y;
    }
    if m == 1 {
        let chunk = rows.div_ceil(n_thr);
        std::thread::scope(|sc| {
            for (ci, yc) in y.chunks_mut(chunk).enumerate() {
                let r0 = ci * chunk;
                sc.spawn(move || {
                    for (off, dst) in yc.iter_mut().enumerate() {
                        let r = r0 + off;
                        *dst = dot_row(x, &q8_bytes[r * row_b..(r + 1) * row_b]);
                    }
                });
            }
        });
    } else {
        let chunk_r = rows.div_ceil(n_thr);
        let y_ptr = y.as_mut_ptr() as usize;
        std::thread::scope(|sc| {
            for ti in 0..n_thr {
                let r0 = ti * chunk_r;
                let r1 = (r0 + chunk_r).min(rows);
                if r0 >= r1 { continue; }
                sc.spawn(move || {
                    for mi in 0..m {
                        let xr = &x[mi * cols..(mi + 1) * cols];
                        for r in r0..r1 {
                            let val = dot_row(xr, &q8_bytes[r * row_b..(r + 1) * row_b]);
                            unsafe { *(y_ptr as *mut f32).add(mi * rows + r) = val; }
                        }
                    }
                });
            }
        });
    }
    y
}

fn q8_mat_bwd_dx_cpu(dy: &[f32], q8_bytes: &[u8], m: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut dx = vec![0.0f32; m * cols];
    if m == 0 || rows == 0 || cols == 0 || q8_bytes.is_empty() {
        return dx;
    }
    let nb = cols / 32;
    let row_b = nb * 34;
    let n_thr = trainer_threads(m * rows * cols).min(nb.max(1));
    if n_thr <= 1 {
        for mi in 0..m {
            let dyr = &dy[mi * rows..(mi + 1) * rows];
            let dxr = &mut dx[mi * cols..(mi + 1) * cols];
            for r in 0..rows {
                let dy_v = dyr[r];
                if dy_v == 0.0 { continue; }
                let wr = &q8_bytes[r * row_b..(r + 1) * row_b];
                for b in 0..nb {
                    let blk = &wr[b * 34..b * 34 + 34];
                    let sc = dy_v * f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                    let dst = &mut dxr[b * 32..b * 32 + 32];
                    for j in 0..32 {
                        dst[j] += sc * ((blk[2 + j] as i8) as f32);
                    }
                }
            }
        }
        return dx;
    }
    let chunk_b = nb.div_ceil(n_thr);
    let dx_ptr = dx.as_mut_ptr() as usize;
    std::thread::scope(|sc| {
        for ti in 0..n_thr {
            let b0 = ti * chunk_b;
            let b1 = (b0 + chunk_b).min(nb);
            if b0 >= b1 { continue; }
            sc.spawn(move || {
                for mi in 0..m {
                    let dyr = &dy[mi * rows..(mi + 1) * rows];
                    for r in 0..rows {
                        let dy_v = dyr[r];
                        if dy_v == 0.0 { continue; }
                        let wr = &q8_bytes[r * row_b..(r + 1) * row_b];
                        for b in b0..b1 {
                            let blk = &wr[b * 34..b * 34 + 34];
                            let s_val = dy_v * f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                            unsafe {
                                let dst = (dx_ptr as *mut f32).add(mi * cols + b * 32);
                                for j in 0..32 {
                                    *dst.add(j) += s_val * ((blk[2 + j] as i8) as f32);
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    dx
}

fn kaiming_lora_a(rank: usize, cols: usize, seed: u64) -> Vec<f32> {
    let bound = 1.0 / (cols.max(1) as f32).sqrt();
    let mut st = seed ^ 0x9e37_79b9_7f4a_7c15u64;
    if st == 0 { st = 0x2545_f491_4f6c_dd1d; }
    let mut out = Vec::with_capacity(rank * cols);
    for _ in 0..(rank * cols) {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        let u = ((st >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((2.0 * u - 1.0) * bound);
    }
    out
}

fn orthonormalize_rows_mgs(mat: &mut [f32], r: usize, dim: usize) {
    for i in 0..r {
        for j in 0..i {
            let mut dot = 0.0f64;
            for k in 0..dim {
                dot += (mat[i * dim + k] as f64) * (mat[j * dim + k] as f64);
            }
            let d32 = dot as f32;
            for k in 0..dim {
                mat[i * dim + k] -= d32 * mat[j * dim + k];
            }
        }
        let mut n2 = 0.0f64;
        for k in 0..dim {
            let v = mat[i * dim + k] as f64;
            n2 += v * v;
        }
        let norm = n2.sqrt();
        if norm > 1e-12 {
            let inv = (1.0 / norm) as f32;
            for k in 0..dim { mat[i * dim + k] *= inv; }
        } else {
            for k in 0..dim { mat[i * dim + k] = if k == (i % dim.max(1)) { 1.0 } else { 0.0 }; }
        }
    }
}

fn factorize_low_rank_warmstart(residual: &[f32], rows: usize, cols: usize, rank: usize, lora_scale: f32) -> (Vec<f32>, Vec<f32>) {
    let r = rank.min(rows).min(cols);
    if r == 0 || rows == 0 || cols == 0 {
        return (vec![0.0; rank * cols], vec![0.0; rows * rank]);
    }
    let mut q = kaiming_lora_a(r, rows, 0x5eed_cafe_1234_5678);
    orthonormalize_rows_mgs(&mut q, r, rows);
    let mut u = vec![0.0f32; r * cols];
    let mut s_mat = vec![0.0f32; rows * r];
    for it in 0..2 {
        u.fill(0.0);
        for qi in 0..r {
            let qr = &q[qi * rows..(qi + 1) * rows];
            let ur = &mut u[qi * cols..(qi + 1) * cols];
            for row in 0..rows {
                let qv = qr[row];
                if qv == 0.0 { continue; }
                let rr = &residual[row * cols..(row + 1) * cols];
                for c in 0..cols { ur[c] += qv * rr[c]; }
            }
        }
        orthonormalize_rows_mgs(&mut u, r, cols);
        s_mat = mat_fwd_cpu(residual, &u, rows, r, cols);
        if it == 0 {
            for qi in 0..r {
                for row in 0..rows { q[qi * rows + row] = s_mat[row * r + qi]; }
            }
            orthonormalize_rows_mgs(&mut q, r, rows);
        }
    }
    let sc = lora_scale.abs().max(1e-6);
    let mut a_out = vec![0.0f32; rank * cols];
    let mut b_out = vec![0.0f32; rows * rank];
    for i in 0..r {
        let mut n2 = 0.0f64;
        for row in 0..rows {
            let v = s_mat[row * r + i] as f64;
            n2 += v * v;
        }
        let sigma = n2.sqrt() as f32;
        if sigma > 1e-8 {
            let a_mul = (sigma / sc).sqrt();
            let b_mul = 1.0 / (sigma * sc).sqrt();
            for c in 0..cols { a_out[i * cols + c] = u[i * cols + c] * a_mul; }
            for row in 0..rows { b_out[row * rank + i] = s_mat[row * r + i] * b_mul; }
        } else {
            let fb = kaiming_lora_a(1, cols, 0x7777_0000 + i as u64);
            a_out[i * cols..(i + 1) * cols].copy_from_slice(&fb);
        }
    }
    for i in r..rank {
        let fb = kaiming_lora_a(1, cols, 0x8888_0000 + i as u64);
        a_out[i * cols..(i + 1) * cols].copy_from_slice(&fb);
    }
    (a_out, b_out)
}

pub fn estimate_no_tail_lse(top32_logits: &[f32; FRMT_TOP_K], n_tail: usize) -> Option<f32> {
    if n_tail == 0 { return None; }
    let mut z_top = f32::NEG_INFINITY;
    let mut z_bot = f32::INFINITY;
    let mut valid = 0usize;
    for &z in top32_logits {
        if z.is_finite() && z > -1.0e8 {
            if z > z_top { z_top = z; }
            if z < z_bot { z_bot = z; }
            valid += 1;
        }
    }
    if valid == 0 { return None; }
    let span = ((z_top - z_bot).max(0.0)) as f64;
    let k_ref = (valid.max(2) as f64).ln();
    let beta = (1.0 + span / k_ref).clamp(1.25, 6.0);
    let k0 = FRMT_TOP_K as f64;
    let r_start = k0 + 0.5;
    let r_end = k0 + 0.5 + (n_tail as f64);
    let c_tail = (k0 / (beta - 1.0)) * ((k0 / r_start).powf(beta - 1.0) - (k0 / r_end).powf(beta - 1.0));
    let c_clamped = c_tail.clamp(1.0e-4, n_tail as f64);
    Some(((z_bot as f64) + c_clamped.ln()) as f32)
}

#[derive(Clone, Debug)]
pub struct TrainMetrics {
    pub steps_done: usize,
    pub initial_kl: f32,
    pub final_kl: f32,
    pub val_kl: f32,
    pub tau_sim: f32,
    pub elapsed_s: f64,
    pub train_s: f64,
    pub eval_s: f64,
    pub preempted: bool,
    pub used_gpu: bool,
    pub gpu_adamw: bool,
    pub q8_lora: bool,
    pub trainable_params: usize,
    pub frozen_q8_bytes: usize,
    pub micro_batch: usize,
}

impl TrainMetrics {
    pub fn ms_per_step(&self) -> f64 {
        if self.steps_done > 0 {
            self.train_s * 1000.0 / self.steps_done as f64
        } else {
            0.0
        }
    }
}

struct BlockCache {
    taps: [Vec<f32>; 3],
    emb: Vec<f32>,
    inv_t: [f32; 3],
    inv_e: f32,
    eh_in: Vec<f32>,
    x0: Vec<f32>,
    xn: Vec<f32>,
    inv_an: f32,
    q_raw: Vec<f32>,
    k_raw: Vec<f32>,
    v_raw: Vec<f32>,
    #[allow(dead_code)]
    q_normed: Vec<f32>,
    #[allow(dead_code)]
    k_normed: Vec<f32>,
    v_normed: Vec<f32>,
    q_inv: Vec<f32>,
    k_inv: Vec<f32>,
    v_inv: Vec<f32>,
    q_roped: Vec<f32>,
    k_roped: Vec<f32>,
    attn_pre_gate: Vec<f32>,
    attn_gate_raw: Vec<f32>,
    attn_out: Vec<f32>,
    attn_weights: Vec<Vec<f32>>, // per head: length = t_len
    ao_proj: Vec<f32>,
    ao_inv: f32,
    x1: Vec<f32>,
    fn_in: Vec<f32>,
    inv_fn: f32,
    g_out: Vec<f32>,
    u_out: Vec<f32>,
    h_ff: Vec<f32>,
    f_proj: Vec<f32>,
    f_inv: f32,
    x2: Vec<f32>,
    h_norm: Vec<f32>,
    inv_hn: f32,
}

/// One sample's block input for stage-wise batched fwd/bwd.
struct BlockInput {
    taps: [Vec<f32>; 3],
    emb: Vec<f32>,
    pos: usize,
    k_hist: Vec<Vec<f32>>,
    v_hist: Vec<Vec<f32>>,
}

impl BlockCache {
    fn empty() -> Self {
        Self {
            taps: [Vec::new(), Vec::new(), Vec::new()],
            emb: Vec::new(),
            inv_t: [1.0; 3],
            inv_e: 1.0,
            eh_in: Vec::new(),
            x0: Vec::new(),
            xn: Vec::new(),
            inv_an: 1.0,
            q_raw: Vec::new(),
            k_raw: Vec::new(),
            v_raw: Vec::new(),
            q_normed: Vec::new(),
            k_normed: Vec::new(),
            v_normed: Vec::new(),
            q_inv: Vec::new(),
            k_inv: Vec::new(),
            v_inv: Vec::new(),
            q_roped: Vec::new(),
            k_roped: Vec::new(),
            attn_pre_gate: Vec::new(),
            attn_gate_raw: Vec::new(),
            attn_out: Vec::new(),
            attn_weights: Vec::new(),
            ao_proj: Vec::new(),
            ao_inv: 1.0,
            x1: Vec::new(),
            fn_in: Vec::new(),
            inv_fn: 1.0,
            g_out: Vec::new(),
            u_out: Vec::new(),
            h_ff: Vec::new(),
            f_proj: Vec::new(),
            f_inv: 1.0,
            x2: Vec::new(),
            h_norm: Vec::new(),
            inv_hn: 1.0,
        }
    }
}

pub struct HybridCpuGpuTrainer {
    pub cfg: AutoMtpConfig,
    pub arch_str: String,
    #[allow(dead_code)]
    pub cpu_pool: Arc<CpuPool>,
    params: Vec<ParamOptBuf>,
    // Index map into `params`:
    // 0:tap_norms 1:enorm 2:eh_proj 3:attn_norm 4:wq 5:wk 6:wv 7:wo
    // 8:ffn_norm 9:w_gate 10:w_up 11:w_down 12:head_norm
    // optional: q_norm, k_norm, post_attn_norm, post_ffn_norm
    idx_ag: Option<usize>,
    idx_qn: Option<usize>,
    idx_kn: Option<usize>,
    idx_pan: Option<usize>,
    idx_pfn: Option<usize>,
    q8_adapters: Vec<Q8LoraAdapter>,
    pub q8_lora_active: bool,
    base_gguf: Arc<GgufModelFile>,
    vocab_size: usize,
    out_tensor_name: String,
    neg_pool: Vec<u32>,
    step_count: usize,
    gpu_k: Option<GpuTrainKernels>,
    force_cpu: bool,
    pub use_gpu: bool,
    pub gpu_adamw: bool,
    resident_dirty: bool,
    micro_batch: usize,
    emb_cache: std::collections::HashMap<u32, Vec<f32>>,
    out_f16_cache: std::collections::HashMap<u32, Vec<u16>>,
    out_f32_cache: std::collections::HashMap<u32, Vec<f32>>,
}

impl HybridCpuGpuTrainer {
    fn find_adapter_idx(&self, slot_idx: usize) -> Option<usize> {
        self.q8_adapters.iter().position(|a| a.slot_idx == slot_idx)
    }

    fn linear_shape(&self, p_idx: usize) -> (usize, usize) {
        if let Some(ai) = self.find_adapter_idx(p_idx) {
            (self.q8_adapters[ai].cols, self.q8_adapters[ai].rows)
        } else {
            (self.params[p_idx].cols, self.params[p_idx].rows)
        }
    }

    pub fn trainable_param_count(&self) -> usize {
        self.params.iter().map(|p| p.w.len()).sum()
    }

    pub fn frozen_q8_bytes(&self) -> usize {
        self.q8_adapters.iter().map(|a| a.q8_bytes.len()).sum()
    }

    fn gpu_linear_param_indices(&self) -> Vec<usize> {
        if !self.q8_adapters.is_empty() {
            let mut idxs = vec![5usize, 6];
            for ad in &self.q8_adapters {
                if let Some(di) = ad.diag_idx { idxs.push(di); }
                idxs.push(ad.lora_a_idx);
                idxs.push(ad.lora_b_idx);
            }
            return idxs;
        }
        let mut idxs = vec![2usize, 4, 5, 6, 7, 9, 10, 11];
        if let Some(ig) = self.idx_ag { idxs.push(ig); }
        idxs
    }

    pub fn set_neg_pool_from_samples(&mut self, samples: &[FrmtSample]) {
        use std::collections::HashMap;
        let max_neg = std::env::var("FERRUM_AUTO_MTP_NEG_POOL")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v >= 64)
            .unwrap_or(1024);
        let tail_start = samples.len().saturating_sub(4096);
        let mut freq: HashMap<u32, u32> = HashMap::with_capacity(2048);
        for s in &samples[tail_start..] {
            if (s.target_tok as usize) < self.vocab_size {
                *freq.entry(s.target_tok).or_insert(0) += 3;
            }
            for &id in s.top32_ids.iter().take(4) {
                if (id as usize) < self.vocab_size {
                    *freq.entry(id).or_insert(0) += 1;
                }
            }
        }
        let mut ranked: Vec<(u32, u32)> = freq.into_iter().collect();
        ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(max_neg);
        let mut pool: Vec<u32> = ranked.into_iter().map(|(id, _)| id).collect();
        pool.sort_unstable();
        self.neg_pool = pool;
    }

    pub fn from_model(
        model: &Model,
        init_sidecar_path: &Path,
        force_cpu: bool,
        n_threads: usize,
    ) -> Result<Self, String> {
        Self::from_model_with_q8_lora(model, init_sidecar_path, force_cpu, n_threads, None)
    }

    pub fn from_model_with_q8_lora(
        model: &Model,
        init_sidecar_path: &Path,
        force_cpu: bool,
        n_threads: usize,
        q8_lora_override: Option<Q8LoraConfig>,
    ) -> Result<Self, String> {
        let g_side = GgufModelFile::open(init_sidecar_path)?;
        let cfg = AutoMtpConfig::from_base_and_sidecar(&model.cfg, &g_side)?;
        let w = AutoMtpWeights::from_gguf(&g_side, &cfg)?;
        let d = cfg.n_embd;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let ff = cfg.ffn_dim;
        let mb = micro_batch_rows();
        let max_dim = d.max(ff).max(q_dim).max(16);
        let buf_elems_est = (max_dim * 4 * mb.max(16)).max(65_536);
        let base_scratch_est = 5 * buf_elems_est * 4;

        let dev_opt = if !force_cpu {
            model.engine.gpu.as_ref().and_then(|g| g.as_stream_device())
        } else {
            None
        };

        let eligible = q8_lora_eligible(&cfg);
        let full_linear_elems = 4 * d * d + q_dim * d + 2 * kv_dim * d + d * q_dim + 3 * ff * d
            + w.w_attn_gate.as_ref().map(|v| v.len()).unwrap_or(0);
        let full_resident_need = full_linear_elems * 20;
        let reserve_q8 = 144usize * 1024 * 1024;
        let reserve_full = 256usize * 1024 * 1024;
        let avail_budget_q8 = dev_opt
            .map(|dv| {
                std::env::var("FERRUM_AUTO_MTP_RESIDENT_MB")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .map(|mb| (mb * 1024 * 1024).saturating_sub(base_scratch_est))
                    .unwrap_or_else(|| (dv.free_vram() as usize).saturating_sub(reserve_q8 + base_scratch_est))
            })
            .unwrap_or(usize::MAX);
        let avail_budget_full = dev_opt
            .map(|dv| {
                std::env::var("FERRUM_AUTO_MTP_RESIDENT_MB")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .map(|mb| (mb * 1024 * 1024).saturating_sub(base_scratch_est + 64 * 1024 * 1024))
                    .unwrap_or_else(|| (dv.free_vram() as usize).saturating_sub(reserve_full))
            })
            .unwrap_or(usize::MAX);

        let env_mode = std::env::var("FERRUM_AUTO_MTP_Q8_LORA").ok();
        let mut qcfg = q8_lora_override.unwrap_or_else(|| {
            let mut c = Q8LoraConfig::from_env_defaults();
            c.enabled = match env_mode.as_deref() {
                Some("1") | Some("true") | Some("TRUE") | Some("on") | Some("force") => true,
                Some("0") | Some("false") | Some("FALSE") | Some("off") => false,
                _ => dev_opt.is_some() && full_resident_need > avail_budget_full,
            };
            c
        });
        if !eligible { qcfg.enabled = false; }

        let raw_q8_or_encode = |suffix: &str, f32_data: &[f32], cols: usize, rows: usize| -> Vec<u8> {
            let nm = format!("blk.{}.{}", cfg.base_layers, suffix);
            if let Some(ti) = g_side.tensors.get(&nm) {
                if ti.qtype == GgmlType::Q8_0 && ti.n_elements() == rows * cols {
                    let raw = g_side.tensor_bytes(ti);
                    if raw.len() == rows * (cols / 32) * 34 {
                        return raw.to_vec();
                    }
                }
            }
            encode_q8_0_matrix(f32_data, cols, rows)
        };

        let mut params: Vec<ParamOptBuf>;
        let idx_ag: Option<usize>;
        let idx_qn: Option<usize>;
        let idx_kn: Option<usize>;
        let idx_pan: Option<usize>;
        let idx_pfn: Option<usize>;
        let mut q8_adapters: Vec<Q8LoraAdapter> = Vec::new();

        if qcfg.enabled {
            let mut eh_diag = vec![0.0f32; 4 * d];
            let mut eh_res = w.eh_proj;
            for t in 0..4 {
                for r in 0..d {
                    let idx = r * (4 * d) + t * d + r;
                    eh_diag[t * d + r] = eh_res[idx];
                    eh_res[idx] = 0.0;
                }
            }
            let has_offdiag = eh_res.iter().fold(0.0f32, |mx, &v| mx.max(v.abs())) > 1.0e-6;
            let has_ag = w.w_attn_gate.is_some();
            let (q8_with_eh, _, adam_with_eh) = q8_lora_footprint(
                &cfg, has_ag, true, w.q_norm.is_some(), w.k_norm.is_some(),
                w.post_attn_norm.is_some(), w.post_ffn_norm.is_some(), qcfg.eh_rank, qcfg.lora_rank,
            );
            let keep_eh_q8 = has_offdiag && (q8_with_eh + adam_with_eh <= avail_budget_q8);
            let (eh_rank, lora_rank) = if dev_opt.is_some() {
                fit_q8_lora_ranks_to_budget(&cfg, has_ag, keep_eh_q8, qcfg.eh_rank, qcfg.lora_rank, avail_budget_q8)
            } else {
                (qcfg.eh_rank.min(d), qcfg.lora_rank.min(d.min(ff).min(q_dim)))
            };

            params = vec![
                ParamOptBuf::new("tap_norms", true, 3 * d, 1, w.tap_norms),
                ParamOptBuf::new("enorm", true, d, 1, w.enorm),
                ParamOptBuf::placeholder("eh_proj", true),
                ParamOptBuf::new("attn_norm", false, d, 1, w.attn_norm),
                ParamOptBuf::placeholder("wq", false),
                ParamOptBuf::new("wk", false, d, kv_dim, w.wk),
                ParamOptBuf::new("wv", false, d, kv_dim, w.wv),
                ParamOptBuf::placeholder("wo", false),
                ParamOptBuf::new("ffn_norm", false, d, 1, w.ffn_norm),
                ParamOptBuf::placeholder("w_gate", false),
                ParamOptBuf::placeholder("w_up", false),
                ParamOptBuf::placeholder("w_down", false),
                ParamOptBuf::new("head_norm", true, d, 1, w.head_norm),
            ];
            let ag_vec = w.w_attn_gate;
            idx_ag = ag_vec.as_ref().map(|_| {
                let i = params.len();
                params.push(ParamOptBuf::placeholder("w_attn_gate", false));
                i
            });
            idx_qn = w.q_norm.map(|v| { let i = params.len(); params.push(ParamOptBuf::new("q_norm", false, cfg.head_dim, 1, v)); i });
            idx_kn = w.k_norm.map(|v| { let i = params.len(); params.push(ParamOptBuf::new("k_norm", false, cfg.head_dim, 1, v)); i });
            idx_pan = w.post_attn_norm.map(|v| { let i = params.len(); params.push(ParamOptBuf::new("post_attn_norm", false, d, 1, v)); i });
            idx_pfn = w.post_ffn_norm.map(|v| { let i = params.len(); params.push(ParamOptBuf::new("post_ffn_norm", false, d, 1, v)); i });

            let lora_scale = 1.0f32;
            let diag_idx = params.len();
            params.push(ParamOptBuf::new_with_lr("eh_diag", true, 1.5, 4 * d, 1, eh_diag));
            let (eh_q8, eh_a_init, eh_b_init) = if keep_eh_q8 {
                (encode_q8_0_matrix(&eh_res, 4 * d, d), kaiming_lora_a(eh_rank, 4 * d, 0x1002), vec![0.0f32; d * eh_rank])
            } else if has_offdiag {
                let (a_ws, b_ws) = factorize_low_rank_warmstart(&eh_res, d, 4 * d, eh_rank, lora_scale);
                (Vec::new(), a_ws, b_ws)
            } else {
                (Vec::new(), kaiming_lora_a(eh_rank, 4 * d, 0x1002), vec![0.0f32; d * eh_rank])
            };
            let eh_a_idx = params.len();
            params.push(ParamOptBuf::new_with_lr("eh_lora_a", true, 1.25, 4 * d, eh_rank, eh_a_init));
            let eh_b_idx = params.len();
            params.push(ParamOptBuf::new_with_lr("eh_lora_b", true, 1.75, eh_rank, d, eh_b_init));
            q8_adapters.push(Q8LoraAdapter {
                slot_idx: 2, cols: 4 * d, rows: d, q8_bytes: eh_q8, d_w_q8: std::ptr::null_mut(),
                diag_idx: Some(diag_idx), lora_a_idx: eh_a_idx, lora_b_idx: eh_b_idx, rank: eh_rank, lora_scale,
            });

            let mut add_donor_lora = |slot: usize, tag: &str, suffix: &str, cols: usize, rows: usize, f32_w: &[f32], seed: u64| {
                let q8 = raw_q8_or_encode(suffix, f32_w, cols, rows);
                let ia = params.len();
                params.push(ParamOptBuf::new_with_lr(&format!("{}_lora_a", tag), false, 1.25, cols, lora_rank, kaiming_lora_a(lora_rank, cols, seed)));
                let ib = params.len();
                params.push(ParamOptBuf::new_with_lr(&format!("{}_lora_b", tag), false, 1.75, lora_rank, rows, vec![0.0f32; rows * lora_rank]));
                q8_adapters.push(Q8LoraAdapter {
                    slot_idx: slot, cols, rows, q8_bytes: q8, d_w_q8: std::ptr::null_mut(),
                    diag_idx: None, lora_a_idx: ia, lora_b_idx: ib, rank: lora_rank, lora_scale,
                });
            };
            add_donor_lora(4, "wq", "attn_q.weight", d, q_dim, &w.wq, 0x1004);
            add_donor_lora(7, "wo", "attn_output.weight", q_dim, d, &w.wo, 0x1007);
            add_donor_lora(9, "w_gate", "ffn_gate.weight", d, ff, &w.w_gate, 0x1009);
            add_donor_lora(10, "w_up", "ffn_up.weight", d, ff, &w.w_up, 0x1010);
            add_donor_lora(11, "w_down", "ffn_down.weight", ff, d, &w.w_down, 0x1011);
            if let (Some(ig), Some(ref ag_w)) = (idx_ag, &ag_vec) {
                add_donor_lora(ig, "w_attn_gate", "attn_gate.weight", d, q_dim, ag_w, 0x1013);
            }
        } else {
            params = vec![
                ParamOptBuf::new("tap_norms", true, 3 * d, 1, w.tap_norms),
                ParamOptBuf::new("enorm", true, d, 1, w.enorm),
                ParamOptBuf::new("eh_proj", true, 4 * d, d, w.eh_proj),
                ParamOptBuf::new("attn_norm", false, d, 1, w.attn_norm),
                ParamOptBuf::new("wq", false, d, q_dim, w.wq),
                ParamOptBuf::new("wk", false, d, kv_dim, w.wk),
                ParamOptBuf::new("wv", false, d, kv_dim, w.wv),
                ParamOptBuf::new("wo", false, q_dim, d, w.wo),
                ParamOptBuf::new("ffn_norm", false, d, 1, w.ffn_norm),
                ParamOptBuf::new("w_gate", false, d, ff, w.w_gate),
                ParamOptBuf::new("w_up", false, d, ff, w.w_up),
                ParamOptBuf::new("w_down", false, ff, d, w.w_down),
                ParamOptBuf::new("head_norm", true, d, 1, w.head_norm),
            ];
            idx_ag = w.w_attn_gate.map(|v| { let i = params.len(); params.push(ParamOptBuf::new("w_attn_gate", false, d, q_dim, v)); i });
            idx_qn = w.q_norm.map(|v| { let i = params.len(); params.push(ParamOptBuf::new("q_norm", false, cfg.head_dim, 1, v)); i });
            idx_kn = w.k_norm.map(|v| { let i = params.len(); params.push(ParamOptBuf::new("k_norm", false, cfg.head_dim, 1, v)); i });
            idx_pan = w.post_attn_norm.map(|v| { let i = params.len(); params.push(ParamOptBuf::new("post_attn_norm", false, d, 1, v)); i });
            idx_pfn = w.post_ffn_norm.map(|v| { let i = params.len(); params.push(ParamOptBuf::new("post_ffn_norm", false, d, 1, v)); i });
        }

        let out_tensor_name = if model.gguf.tensors.contains_key("output.weight") {
            "output.weight".to_string()
        } else {
            "token_embd.weight".to_string()
        };
        let q8_lora_active = !q8_adapters.is_empty();
        let mut trainer = Self {
            cfg, arch_str: model.cfg.arch_str.clone(), cpu_pool: Arc::new(CpuPool::new(n_threads.max(1))),
            params, idx_ag, idx_qn, idx_kn, idx_pan, idx_pfn, q8_adapters, q8_lora_active,
            base_gguf: Arc::clone(&model.gguf), vocab_size: model.cfg.vocab_size, out_tensor_name,
            neg_pool: Vec::new(), step_count: 0, gpu_k: None, force_cpu, use_gpu: false, gpu_adamw: false,
            resident_dirty: false, micro_batch: mb,
            emb_cache: std::collections::HashMap::new(),
            out_f16_cache: std::collections::HashMap::new(),
            out_f32_cache: std::collections::HashMap::new(),
        };
        if !force_cpu { trainer.init_or_reacquire_gpu(dev_opt, true); }
        Ok(trainer)
    }

    pub fn sync_resident_to_host(&mut self, dev: Option<&dyn StreamGpuDevice>, include_opt: bool) {
        if !self.gpu_adamw { return; }
        if dev.is_none() && self.resident_dirty {
            eprintln!("auto-mtp trainer: WARNING resident weights are newer than host but no device handle to pull them");
        }
        if let Some(d) = dev {
            for pi in self.gpu_linear_param_indices() { self.params[pi].pull_gpu_resident(d, include_opt); }
            self.resident_dirty = false;
        }
    }

    pub fn release_gpu(&mut self, dev: Option<&dyn StreamGpuDevice>) {
        if let Some(d) = dev {
            self.sync_resident_to_host(Some(d), true);
            for p in &mut self.params { p.free_gpu(d); }
            for ad in &mut self.q8_adapters { ad.free_gpu(d); }
            if let Some(k) = self.gpu_k.take() { k.unload(d); }
        }
        self.use_gpu = false;
        self.gpu_adamw = false;
        self.resident_dirty = false;
        self.trim_dequant_caches();
    }

    #[allow(dead_code)]
    fn clear_dequant_caches(&mut self) {
        self.emb_cache.clear();
        self.emb_cache.shrink_to_fit();
        self.out_f16_cache.clear();
        self.out_f16_cache.shrink_to_fit();
        self.out_f32_cache.clear();
        self.out_f32_cache.shrink_to_fit();
    }

    /// Keep bounded hot dequantized row caches (`emb_cache <= 2048`, `out_f16_cache <= 4096`,
    /// `<= 109 MiB` total at Glimmer `d=6656`) alive across multi-cycle `train_loop` invocations
    /// so Cycle 2..N hits >95% of `token_embd` / `output.weight` rows without re-dequantizing Q6_K.
    fn trim_dequant_caches(&mut self) {
        if self.emb_cache.len() > 2048 {
            let drop_keys: Vec<u32> = self.emb_cache.keys().copied().take(self.emb_cache.len() - 1536).collect();
            for k in drop_keys {
                self.emb_cache.remove(&k);
            }
        }
        if self.out_f16_cache.len() > 4096 {
            let drop_keys: Vec<u32> = self.out_f16_cache.keys().copied().take(self.out_f16_cache.len() - 3072).collect();
            for k in drop_keys {
                self.out_f16_cache.remove(&k);
            }
        }
        if self.out_f32_cache.len() > 4096 {
            let drop_keys: Vec<u32> = self.out_f32_cache.keys().copied().take(self.out_f32_cache.len() - 3072).collect();
            for k in drop_keys {
                self.out_f32_cache.remove(&k);
            }
        }
    }

    fn cached_embed_vec(&mut self, tok_id: u32) -> Vec<f32> {
        let d = self.cfg.n_embd;
        if let Some(v) = self.emb_cache.get(&tok_id) {
            return v.clone();
        }
        let mut v = vec![0.0f32; d];
        self.embed_row(tok_id, &mut v);
        if self.emb_cache.len() < 2048 {
            self.emb_cache.insert(tok_id, v.clone());
        }
        v
    }

    pub fn reacquire_gpu(&mut self, dev: Option<&dyn StreamGpuDevice>) {
        self.init_or_reacquire_gpu(dev, false);
    }

    fn init_or_reacquire_gpu(&mut self, dev: Option<&dyn StreamGpuDevice>, verbose: bool) {
        if self.use_gpu || self.force_cpu { return; }
        let Some(dev) = dev else { return; };
        let max_dim = self.cfg.n_embd.max(self.cfg.ffn_dim).max(self.cfg.q_dim()).max(16);
        let k = match GpuTrainKernels::compile(dev, max_dim, self.micro_batch, !self.q8_lora_active) {
            Ok(k) => k,
            Err(e) => {
                if verbose { eprintln!("auto-mtp trainer: GPU kernel compile failed ({}); falling back to CPU", e); }
                return;
            }
        };
        let gpu_idxs = self.gpu_linear_param_indices();
        if self.q8_lora_active {
            let mut ok = true;
            for ad in &mut self.q8_adapters {
                if ad.alloc_gpu(dev).is_err() { ok = false; break; }
            }
            if ok {
                for &pi in &gpu_idxs {
                    if self.params[pi].alloc_gpu(dev).is_err() { ok = false; break; }
                }
            }
            if !ok {
                for p in &mut self.params { p.free_gpu(dev); }
                for ad in &mut self.q8_adapters { ad.free_gpu(dev); }
                k.unload(dev);
                if verbose { eprintln!("auto-mtp trainer: Q8_0+LoRA GPU allocation failed; falling back to CPU"); }
                return;
            }
            let mut resident_n = 0usize;
            if gpu_adamw_enabled() {
                let mut all_res = true;
                for &pi in &gpu_idxs {
                    if self.params[pi].alloc_gpu_resident(dev).is_ok() { resident_n += 1; }
                    else { all_res = false; break; }
                }
                if !all_res {
                    for &pi in &gpu_idxs { self.params[pi].free_gpu_resident(dev); }
                    resident_n = 0;
                }
            }
            if verbose {
                eprintln!(
                    "auto-mtp trainer: Phase-2 Frozen-Q8_0 ({:.1} MiB) + Diag+LoRA ({:.2}M trainable, GPU-resident AdamW {}/{})",
                    self.frozen_q8_bytes() as f64 / 1_048_576.0,
                    self.trainable_param_count() as f64 / 1_000_000.0,
                    resident_n,
                    gpu_idxs.len()
                );
            }
            self.gpu_k = Some(k);
            self.use_gpu = true;
            self.gpu_adamw = resident_n == gpu_idxs.len() && resident_n > 0;
            return;
        }

        let reserve = 256usize * 1024 * 1024;
        let scratch_bytes = 5 * k.buf_elems * 4 + k.w_stream_elems * 2;
        let mut budget = std::env::var("FERRUM_AUTO_MTP_RESIDENT_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mb| (mb * 1024 * 1024).saturating_sub(scratch_bytes))
            .unwrap_or_else(|| (dev.free_vram() as usize).saturating_sub(reserve));
        let mirror_sizes: Vec<usize> = gpu_idxs.iter().map(|&pi| self.params[pi].gpu_mirror_bytes()).collect();
        let mirror_plan = residency_plan(&mirror_sizes, budget);
        let mut mirror_n = 0usize;
        for (j, &pi) in gpu_idxs.iter().enumerate() {
            if mirror_plan[j] && self.params[pi].alloc_gpu_mirror(dev).is_ok() {
                budget = budget.saturating_sub(mirror_sizes[j]);
                mirror_n += 1;
            }
        }
        let mut resident_n = 0usize;
        if gpu_adamw_enabled() {
            let mut by_size: Vec<usize> = gpu_idxs.iter().copied().filter(|&pi| !self.params[pi].d_w_f16.is_null()).collect();
            by_size.sort_by_key(|&pi| std::cmp::Reverse(self.params[pi].w.len()));
            for &pi in &by_size {
                let need = self.params[pi].resident_bytes();
                if need > budget { continue; }
                if self.params[pi].alloc_gpu_grad(dev).is_ok() && self.params[pi].alloc_gpu_resident(dev).is_ok() {
                    budget -= need;
                    resident_n += 1;
                } else {
                    self.params[pi].free_gpu_resident(dev);
                    if !self.params[pi].d_dw_f32.is_null() {
                        dev.set_device_active();
                        dev.raw_free_dev(self.params[pi].d_dw_f32);
                        self.params[pi].d_dw_f32 = std::ptr::null_mut();
                    }
                }
            }
            if verbose && resident_n > 0 {
                eprintln!("auto-mtp trainer: GPU-resident AdamW {}/{} linear params", resident_n, gpu_idxs.len());
            }
        }
        let streaming_n = gpu_idxs.len() - mirror_n;
        if mirror_n > 0 || !k.d_w_stream.is_null() {
            if verbose {
                eprintln!(
                    "auto-mtp trainer: GPU fwd/bwd active, {}/{} mirrors resident, {} streaming ({} MiB stream scratch)",
                    mirror_n, gpu_idxs.len(), streaming_n, k.w_stream_elems * 2 / 1048576
                );
            }
            self.gpu_k = Some(k);
            self.use_gpu = true;
            self.gpu_adamw = resident_n > 0;
        } else {
            if verbose { eprintln!("auto-mtp trainer: no mirror fits and no stream buffer; falling back to CPU"); }
            for p in &mut self.params { p.free_gpu(dev); }
            k.unload(dev);
        }
    }

    fn export_slot_matrix(&self, slot_idx: usize) -> Vec<f32> {
        let Some(ai) = self.find_adapter_idx(slot_idx) else {
            return self.params[slot_idx].w.clone();
        };
        let ad = &self.q8_adapters[ai];
        let (rows, cols) = (ad.rows, ad.cols);
        let mut out = vec![0.0f32; rows * cols];
        if !ad.q8_bytes.is_empty() {
            let rb = (cols / 32) * 34;
            for r in 0..rows {
                dequantize_row(GgmlType::Q8_0, &ad.q8_bytes[r * rb..(r + 1) * rb], &mut out[r * cols..(r + 1) * cols]);
            }
        }
        if let Some(di) = ad.diag_idx {
            let d = rows;
            let alpha = &self.params[di].w;
            for t in 0..4 {
                for r in 0..d { out[r * (4 * d) + t * d + r] += alpha[t * d + r]; }
            }
        }
        let (pa, pb) = (&self.params[ad.lora_a_idx], &self.params[ad.lora_b_idx]);
        if pb.w.iter().any(|&v| v != 0.0) {
            let mut a_t = vec![0.0f32; cols * ad.rank];
            for r in 0..ad.rank {
                let a_row = &pa.w[r * cols..(r + 1) * cols];
                for c in 0..cols { a_t[c * ad.rank + r] = a_row[c]; }
            }
            let delta = mat_fwd_cpu(&pb.w, &a_t, rows, cols, ad.rank);
            for (dst, &dv) in out.iter_mut().zip(delta.iter()) { *dst += ad.lora_scale * dv; }
        }
        out
    }

    pub fn export_weights(&mut self, dev: Option<&dyn StreamGpuDevice>) -> AutoMtpWeights {
        if self.resident_dirty { self.sync_resident_to_host(dev, false); }
        AutoMtpWeights {
            tap_norms: self.params[0].w.clone(),
            enorm: self.params[1].w.clone(),
            eh_proj: self.export_slot_matrix(2),
            attn_norm: self.params[3].w.clone(),
            wq: self.export_slot_matrix(4),
            w_attn_gate: self.idx_ag.map(|i| self.export_slot_matrix(i)),
            wk: self.export_slot_matrix(5),
            wv: self.export_slot_matrix(6),
            wo: self.export_slot_matrix(7),
            q_norm: self.idx_qn.map(|i| self.params[i].w.clone()),
            k_norm: self.idx_kn.map(|i| self.params[i].w.clone()),
            post_attn_norm: self.idx_pan.map(|i| self.params[i].w.clone()),
            ffn_norm: self.params[8].w.clone(),
            w_gate: self.export_slot_matrix(9),
            w_up: self.export_slot_matrix(10),
            w_down: self.export_slot_matrix(11),
            post_ffn_norm: self.idx_pfn.map(|i| self.params[i].w.clone()),
            head_norm: self.params[12].w.clone(),
        }
    }

    pub fn save_sidecar(&mut self, dev: Option<&dyn StreamGpuDevice>, out_path: &Path, extra_meta: &[(&str, f32)]) -> Result<u64, String> {
        let bytes = self.export_weights(dev).to_gguf_bytes(&self.cfg, &self.arch_str, true, extra_meta);
        if let Some(par) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = std::fs::create_dir_all(par);
        }
        let tmp = out_path.with_extension("gguf.tmp");
        std::fs::write(&tmp, &bytes).map_err(|e| format!("write {}: {}", tmp.display(), e))?;
        std::fs::rename(&tmp, out_path).map_err(|e| format!("rename {}: {}", out_path.display(), e))?;
        Ok(bytes.len() as u64)
    }

    fn embed_row(&self, tok_id: u32, out: &mut [f32]) {
        let Some(ti) = self.base_gguf.tensors.get("token_embd.weight") else {
            out.fill(0.0);
            return;
        };
        let cols = ti.cols();
        let row_idx = (tok_id as usize).min(ti.rows().saturating_sub(1));
        let rb = ti.qtype.row_bytes(cols);
        let raw = self.base_gguf.tensor_bytes(ti);
        let n = cols.min(out.len());
        dequantize_row(ti.qtype, &raw[row_idx * rb..(row_idx + 1) * rb], &mut out[..n]);
        if (self.cfg.embd_scale - 1.0).abs() > 1e-6 {
            let sc = self.cfg.embd_scale;
            for v in &mut out[..n] {
                *v *= sc;
            }
        }
    }

    fn out_row(&self, tok_id: u32, out: &mut [f32]) {
        let Some(ti) = self.base_gguf.tensors.get(&self.out_tensor_name) else {
            out.fill(0.0);
            return;
        };
        let cols = ti.cols();
        let row_idx = (tok_id as usize).min(ti.rows().saturating_sub(1));
        let rb = ti.qtype.row_bytes(cols);
        let raw = self.base_gguf.tensor_bytes(ti);
        let n = cols.min(out.len());
        dequantize_row(ti.qtype, &raw[row_idx * rb..(row_idx + 1) * rb], &mut out[..n]);
    }

    fn linear_fwd_adapted_cpu(&self, ai: usize, x: &[f32], m: usize) -> Vec<f32> {
        let ad = &self.q8_adapters[ai];
        let (rows, cols) = (ad.rows, ad.cols);
        let mut y = if !ad.q8_bytes.is_empty() {
            q8_mat_fwd_cpu(x, &ad.q8_bytes, m, rows, cols)
        } else {
            vec![0.0f32; m * rows]
        };
        if let Some(di) = ad.diag_idx {
            let d = rows;
            let alpha = &self.params[di].w;
            for mi in 0..m {
                let xr = &x[mi * (4 * d)..(mi + 1) * (4 * d)];
                let yr = &mut y[mi * d..(mi + 1) * d];
                for t in 0..4 {
                    for j in 0..d { yr[j] += alpha[t * d + j] * xr[t * d + j]; }
                }
            }
        }
        let (pa, pb) = (&self.params[ad.lora_a_idx], &self.params[ad.lora_b_idx]);
        let z = mat_fwd_cpu(x, &pa.w, m, ad.rank, cols);
        let yl = mat_fwd_cpu(&z, &pb.w, m, rows, ad.rank);
        for (dst, &v) in y.iter_mut().zip(yl.iter()) { *dst += ad.lora_scale * v; }
        y
    }

    fn linear_bwd_adapted_cpu(&mut self, ai: usize, x: &[f32], dy: &[f32], m: usize, compute_dw: bool) -> Vec<f32> {
        let (cols, rows, rank, sc) = (
            self.q8_adapters[ai].cols,
            self.q8_adapters[ai].rows,
            self.q8_adapters[ai].rank,
            self.q8_adapters[ai].lora_scale,
        );
        let (diag_idx, ia, ib) = (
            self.q8_adapters[ai].diag_idx,
            self.q8_adapters[ai].lora_a_idx,
            self.q8_adapters[ai].lora_b_idx,
        );
        let mut dx = if !self.q8_adapters[ai].q8_bytes.is_empty() {
            q8_mat_bwd_dx_cpu(dy, &self.q8_adapters[ai].q8_bytes, m, rows, cols)
        } else {
            vec![0.0f32; m * cols]
        };
        if let Some(di) = diag_idx {
            let d = rows;
            let p_diag = &mut self.params[di];
            for mi in 0..m {
                let dyr = &dy[mi * d..(mi + 1) * d];
                let xr = &x[mi * (4 * d)..(mi + 1) * (4 * d)];
                let dxr = &mut dx[mi * (4 * d)..(mi + 1) * (4 * d)];
                for t in 0..4 {
                    for j in 0..d {
                        dxr[t * d + j] += dyr[j] * p_diag.w[t * d + j];
                        if compute_dw { p_diag.g[t * d + j] += dyr[j] * xr[t * d + j]; }
                    }
                }
            }
        }
        let z = mat_fwd_cpu(x, &self.params[ia].w, m, rank, cols);
        let dy_scaled: Vec<f32>;
        let dy_ref: &[f32] = if (sc - 1.0).abs() < 1e-7 {
            dy
        } else {
            dy_scaled = dy.iter().map(|&v| v * sc).collect();
            &dy_scaled
        };
        let dz = if compute_dw {
            let pb = &mut self.params[ib];
            mat_bwd_cpu(&z, dy_ref, &pb.w, &mut pb.g, m, rows, rank)
        } else {
            let mut dummy = vec![0.0f32; rows * rank];
            mat_bwd_cpu(&z, dy_ref, &self.params[ib].w, &mut dummy, m, rows, rank)
        };
        let dx_lora = if compute_dw {
            let pa = &mut self.params[ia];
            mat_bwd_cpu(x, &dz, &pa.w, &mut pa.g, m, rank, cols)
        } else {
            let mut dummy = vec![0.0f32; rank * cols];
            mat_bwd_cpu(x, &dz, &self.params[ia].w, &mut dummy, m, rank, cols)
        };
        for (dst, &v) in dx.iter_mut().zip(dx_lora.iter()) { *dst += v; }
        dx
    }

    fn linear_fwd(&mut self, dev: Option<&dyn StreamGpuDevice>, p_idx: usize, x: &[f32], m: usize) -> Vec<f32> {
        if m == 0 { return Vec::new(); }
        if let Some(ai) = self.find_adapter_idx(p_idx) {
            if self.use_gpu {
                if let (Some(d), Some(k)) = (dev, self.gpu_k.as_ref()) {
                    if let Ok(y) = unsafe { k.linear_fwd_adapted(d, x, &self.q8_adapters[ai], &self.params, m) } {
                        return y;
                    }
                }
            }
            if self.resident_dirty { self.sync_resident_to_host(dev, false); }
            return self.linear_fwd_adapted_cpu(ai, x, m);
        }
        if self.use_gpu {
            if let (Some(d), Some(k)) = (dev, self.gpu_k.as_ref()) {
                if let Ok(y) = unsafe { k.linear_fwd(d, x, &self.params[p_idx], m) } { return y; }
            }
        }
        if self.resident_dirty { self.sync_resident_to_host(dev, false); }
        let p = &self.params[p_idx];
        mat_fwd_cpu(x, &p.w, m, p.rows, p.cols)
    }

    /// Drop the resident optimizer back to the CPU path without losing
    /// accumulated grads, weights, or `m`/`v`. Used when a GPU backward
    /// unexpectedly cannot run (scratch overflow) mid-step.
    fn disable_resident(&mut self, dev: &dyn StreamGpuDevice) {
        if !self.gpu_adamw {
            return;
        }
        eprintln!("auto-mtp trainer: disabling GPU-resident AdamW, CPU optimizer fallback");
        self.sync_gpu_grads_to_host(dev, false);
        self.sync_resident_to_host(Some(dev), true);
        for p in &mut self.params {
            p.free_gpu_resident(dev);
        }
        self.gpu_adamw = false;
        self.resident_dirty = false;
    }

    /// Batched linear forward over per-sample rows, chunked to the
    /// micro-batch cap so scratch sizing always holds. One GEMM launch
    /// (+ one sync) per chunk instead of per sample.
    fn linear_fwd_rows(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        p_idx: usize,
        rows: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let (cols, out_rows) = self.linear_shape(p_idx);
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(rows.len());
        for (a, b) in chunk_ranges(rows.len(), self.micro_batch) {
            let mut flat = Vec::with_capacity((b - a) * cols);
            for r in &rows[a..b] {
                flat.extend_from_slice(&r[..cols.min(r.len())]);
                if r.len() < cols {
                    flat.resize(flat.len() + (cols - r.len()), 0.0);
                }
            }
            let y = self.linear_fwd(dev, p_idx, &flat, b - a);
            for i in 0..(b - a) {
                out.push(y[i * out_rows..(i + 1) * out_rows].to_vec());
            }
        }
        out
    }

    /// Shared-input multi-projection forward over per-sample rows (`wq/wk/wv/wg` or `w_gate/w_up`),
    /// uploading & converting `x` to FP16 on GPU once per micro-batch chunk!
    fn linear_fwd_shared_rows(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        slots: &[usize],
        rows: &[Vec<f32>],
    ) -> Vec<Vec<Vec<f32>>> {
        if slots.is_empty() {
            return Vec::new();
        }
        let (cols, _) = self.linear_shape(slots[0]);
        let mut outs: Vec<Vec<Vec<f32>>> = slots.iter().map(|_| Vec::with_capacity(rows.len())).collect();
        for (a, b) in chunk_ranges(rows.len(), self.micro_batch) {
            let m = b - a;
            let mut flat = Vec::with_capacity(m * cols);
            for r in &rows[a..b] {
                flat.extend_from_slice(&r[..cols.min(r.len())]);
                if r.len() < cols {
                    flat.resize(flat.len() + (cols - r.len()), 0.0);
                }
            }
            let gpu_res = if self.use_gpu {
                if let (Some(d), Some(k)) = (dev, self.gpu_k.as_ref()) {
                    unsafe { k.linear_fwd_shared_x_params(d, &flat, cols, m, slots, &self.q8_adapters, &self.params) }.ok()
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(ys) = gpu_res {
                for (si_pos, &p_idx) in slots.iter().enumerate() {
                    let (_, out_rows) = self.linear_shape(p_idx);
                    let y = &ys[si_pos];
                    for i in 0..m {
                        outs[si_pos].push(y[i * out_rows..(i + 1) * out_rows].to_vec());
                    }
                }
            } else {
                for (si_pos, &p_idx) in slots.iter().enumerate() {
                    let (_, out_rows) = self.linear_shape(p_idx);
                    let y = self.linear_fwd(dev, p_idx, &flat, m);
                    for i in 0..m {
                        outs[si_pos].push(y[i * out_rows..(i + 1) * out_rows].to_vec());
                    }
                }
            }
        }
        outs
    }

    /// Shared-input multi-projection backward over per-sample rows (`dx = sum_j dy_j * W_j`),
    /// uploading `x` once and summing `dx` in-place on GPU before a single D2H!
    fn linear_bwd_shared_rows_sum(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        slots: &[usize],
        xs: &[Vec<f32>],
        dys_per_slot: &[&[Vec<f32>]],
        compute_dw: bool,
    ) -> Vec<Vec<f32>> {
        if slots.is_empty() || xs.is_empty() {
            return Vec::new();
        }
        let (cols, _) = self.linear_shape(slots[0]);
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(xs.len());
        for (a, b) in chunk_ranges(xs.len(), self.micro_batch) {
            let m = b - a;
            let mut xf = Vec::with_capacity(m * cols);
            for r in &xs[a..b] {
                xf.extend_from_slice(&r[..cols.min(r.len())]);
                if r.len() < cols {
                    xf.resize(xf.len() + (cols - r.len()), 0.0);
                }
            }
            let mut dy_flats: Vec<Vec<f32>> = Vec::with_capacity(slots.len());
            for (si_pos, &p_idx) in slots.iter().enumerate() {
                let (_, out_rows) = self.linear_shape(p_idx);
                let dys = dys_per_slot[si_pos];
                let mut dyf = Vec::with_capacity(m * out_rows);
                for i in a..b {
                    dyf.extend_from_slice(&dys[i][..out_rows.min(dys[i].len())]);
                    if dys[i].len() < out_rows {
                        dyf.resize(dyf.len() + (out_rows - dys[i].len()), 0.0);
                    }
                }
                dy_flats.push(dyf);
            }
            let gpu_res = if self.use_gpu {
                if let (Some(d), Some(k)) = (dev, self.gpu_k.as_ref()) {
                    let pairs: Vec<(usize, &[f32])> = slots
                        .iter()
                        .copied()
                        .zip(dy_flats.iter().map(|v| v.as_slice()))
                        .collect();
                    unsafe { k.linear_bwd_shared_x_sum_params(d, &xf, cols, m, &pairs, &self.q8_adapters, &self.params, compute_dw) }.ok()
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(dx_sum) = gpu_res {
                for i in 0..m {
                    out.push(dx_sum[i * cols..(i + 1) * cols].to_vec());
                }
            } else {
                let mut dx_sum = vec![0.0f32; m * cols];
                for (si_pos, &p_idx) in slots.iter().enumerate() {
                    let dx = self.linear_bwd(dev, p_idx, &xf, &dy_flats[si_pos], m, compute_dw);
                    for (dst, &v) in dx_sum.iter_mut().zip(dx.iter()) {
                        *dst += v;
                    }
                }
                for i in 0..m {
                    out.push(dx_sum[i * cols..(i + 1) * cols].to_vec());
                }
            }
        }
        out
    }

    fn linear_bwd_rows(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        p_idx: usize,
        xs: &[Vec<f32>],
        dys: &[Vec<f32>],
        compute_dw: bool,
    ) -> Vec<Vec<f32>> {
        let (cols, out_rows) = self.linear_shape(p_idx);
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(xs.len());
        for (a, b) in chunk_ranges(xs.len(), self.micro_batch) {
            let mut xf = Vec::with_capacity((b - a) * cols);
            let mut dyf = Vec::with_capacity((b - a) * out_rows);
            for i in a..b {
                xf.extend_from_slice(&xs[i][..cols.min(xs[i].len())]);
                if xs[i].len() < cols {
                    xf.resize(xf.len() + (cols - xs[i].len()), 0.0);
                }
                dyf.extend_from_slice(&dys[i][..out_rows.min(dys[i].len())]);
                if dys[i].len() < out_rows {
                    dyf.resize(dyf.len() + (out_rows - dys[i].len()), 0.0);
                }
            }
            let dx = self.linear_bwd(dev, p_idx, &xf, &dyf, b - a, compute_dw);
            for i in 0..(b - a) {
                out.push(dx[i * cols..(i + 1) * cols].to_vec());
            }
        }
        out
    }

    fn act_fwd_rows(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        g_rows: &[Vec<f32>],
        u_rows: &[Vec<f32>],
    ) -> Vec<Vec<f32>> {
        let ff = self.cfg.ffn_dim;
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(g_rows.len());
        for (a, b) in chunk_ranges(g_rows.len(), self.micro_batch) {
            let mut gf = Vec::with_capacity((b - a) * ff);
            let mut uf = Vec::with_capacity((b - a) * ff);
            for i in a..b {
                gf.extend_from_slice(&g_rows[i]);
                uf.extend_from_slice(&u_rows[i]);
            }
            let h = if self.use_gpu {
                match (dev, self.gpu_k.as_ref()) {
                    (Some(dv), Some(k)) => unsafe {
                        k.act_fwd_bwd(dv, &gf, &uf, &[], self.cfg.ffn_use_gelu, false)
                    }
                    .map(|(h, _)| h)
                    .unwrap_or_else(|_| self.act_fwd_cpu(&gf, &uf)),
                    _ => self.act_fwd_cpu(&gf, &uf),
                }
            } else {
                self.act_fwd_cpu(&gf, &uf)
            };
            for i in 0..(b - a) {
                out.push(h[i * ff..(i + 1) * ff].to_vec());
            }
        }
        out
    }

    fn act_bwd_rows(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        g_rows: &[Vec<f32>],
        u_rows: &[Vec<f32>],
        dh_rows: &[Vec<f32>],
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let ff = self.cfg.ffn_dim;
        let mut dg_out: Vec<Vec<f32>> = Vec::with_capacity(g_rows.len());
        let mut du_out: Vec<Vec<f32>> = Vec::with_capacity(g_rows.len());
        for (a, b) in chunk_ranges(g_rows.len(), self.micro_batch) {
            let mut gf = Vec::with_capacity((b - a) * ff);
            let mut uf = Vec::with_capacity((b - a) * ff);
            let mut dhf = Vec::with_capacity((b - a) * ff);
            for i in a..b {
                gf.extend_from_slice(&g_rows[i]);
                uf.extend_from_slice(&u_rows[i]);
                dhf.extend_from_slice(&dh_rows[i]);
            }
            let (dg, du) = if self.use_gpu {
                match (dev, self.gpu_k.as_ref()) {
                    (Some(dv), Some(k)) => unsafe {
                        k.act_fwd_bwd(dv, &gf, &uf, &dhf, self.cfg.ffn_use_gelu, true)
                    }
                    .unwrap_or_else(|_| self.act_bwd_cpu(&gf, &uf, &dhf)),
                    _ => self.act_bwd_cpu(&gf, &uf, &dhf),
                }
            } else {
                self.act_bwd_cpu(&gf, &uf, &dhf)
            };
            for i in 0..(b - a) {
                dg_out.push(dg[i * ff..(i + 1) * ff].to_vec());
                du_out.push(du[i * ff..(i + 1) * ff].to_vec());
            }
        }
        (dg_out, du_out)
    }

    fn act_fwd_cpu(&self, g: &[f32], u: &[f32]) -> Vec<f32> {
        (0..g.len())
            .map(|i| (if self.cfg.ffn_use_gelu { gelu(g[i]) } else { silu(g[i]) }) * u[i])
            .collect()
    }

    fn zero_gpu_grads(&self, dev: &dyn StreamGpuDevice, in_warmup: bool) {
        if !self.use_gpu {
            return;
        }
        dev.set_device_active();
        for pi in self.gpu_linear_param_indices() {
            let p = &self.params[pi];
            if (!in_warmup || p.is_eh_or_norm) && !p.d_dw_f32.is_null() {
                unsafe {
                    let _ = dev.raw_memset_async(p.d_dw_f32, 0, p.w.len() * 4);
                }
            }
        }
        // No sync: memsets are stream-ordered before the backward GEMMs
        // that accumulate into these buffers on the same stream.
    }

    fn sync_gpu_grads_to_host(&mut self, dev: &dyn StreamGpuDevice, in_warmup: bool) {
        if !self.use_gpu {
            return;
        }
        dev.set_device_active();
        let idxs = self.gpu_linear_param_indices();
        for pi in idxs {
            let p = &mut self.params[pi];
            if (!in_warmup || p.is_eh_or_norm) && !p.d_dw_f32.is_null() {
                unsafe {
                    let _ = dev.raw_d2h_async(p.g.as_mut_ptr() as *mut _, p.d_dw_f32, p.w.len() * 4);
                }
            }
        }
        let _ = dev.raw_stream_sync();
    }

    fn linear_bwd(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        p_idx: usize,
        x: &[f32],
        dy: &[f32],
        m: usize,
        compute_dw: bool,
    ) -> Vec<f32> {
        if m == 0 {
            return Vec::new();
        }
        if let Some(ai) = self.find_adapter_idx(p_idx) {
            if self.use_gpu {
                if let (Some(d), Some(k)) = (dev, self.gpu_k.as_ref()) {
                    if let Ok(dx) = unsafe { k.linear_bwd_adapted(d, x, dy, &self.q8_adapters[ai], &self.params, m, compute_dw) } {
                        return dx;
                    }
                }
                if let Some(d) = dev {
                    if self.gpu_adamw {
                        self.disable_resident(d);
                    } else {
                        self.sync_gpu_grads_to_host(d, false);
                        if self.resident_dirty { self.sync_resident_to_host(Some(d), false); }
                    }
                }
                self.use_gpu = false;
                self.gpu_adamw = false;
            }
            return self.linear_bwd_adapted_cpu(ai, x, dy, m, compute_dw);
        }
        if self.use_gpu {
            if let (Some(d), Some(k)) = (dev, self.gpu_k.as_ref()) {
                if let Ok(dx) =
                    unsafe { k.linear_bwd(d, x, dy, &mut self.params[p_idx], m, compute_dw) }
                {
                    return dx;
                }
            }
            // GPU backward could not run: migrate grads/weights/optimizer
            // state to host first so the CPU backward accumulates into
            // the right grad buffer, then stay on CPU for the rest of
            // this trainer's life. Mixing host dw for one parameter with
            // device dw for the others would silently drop grads at the
            // end-of-step sync. (Unreachable when micro-batch chunking
            // holds; this is the safety net.)
            if let Some(d) = dev {
                if self.gpu_adamw {
                    self.disable_resident(d);
                } else {
                    self.sync_gpu_grads_to_host(d, false);
                    if self.resident_dirty {
                        self.sync_resident_to_host(Some(d), false);
                    }
                }
            }
            self.use_gpu = false;
            self.gpu_adamw = false;
        }
        let p = &mut self.params[p_idx];
        mat_bwd_cpu(x, dy, &p.w, &mut p.g, m, p.rows, p.cols)
    }

    /// Batched causal SWA prefix KV computation for up to `sliding_window - 1` contiguous
    /// preceding samples of the same `seq_id`. Keeps train attention 1:1 aligned with inference.
    /// Deduplicated, `micro_batch`-chunked causal SWA prefix KV computation across an entire batch.
    /// Fixes two severe bottlenecks in `compute_prefix_kv`:
    ///   1) When `m > micro_batch` (e.g. `SWA=512` on 48-token live/self-play chains), unchunked
    ///      `linear_fwd(m)` overflowed `GpuTrainKernels::buf_elems` (`m >= 19`) and silently fell
    ///      back to CPU `q8_mat_fwd_cpu` + `mat_fwd_cpu` 16 times per step!
    ///   2) Overlapping contiguous prefix positions in the replay ring are now computed ONCE on GPU
    ///      in `micro_batch`-bounded chunks and shared across all batch items.
    fn compute_batch_prefix_kv(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        samples: &[FrmtSample],
        indices: &[usize],
    ) -> Vec<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let train_cap = std::env::var("FERRUM_AUTO_MTP_TRAIN_SWA")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(12);
        let max_ctx = self.cfg.sliding_window.saturating_sub(1).min(train_cap);
        if max_ctx == 0 || indices.is_empty() {
            return vec![(Vec::new(), Vec::new()); indices.len()];
        }
        let mut per_sample_pidxs: Vec<Vec<usize>> = Vec::with_capacity(indices.len());
        let mut unique_pidxs: Vec<usize> = Vec::new();
        for &idx in indices {
            if idx == 0 {
                per_sample_pidxs.push(Vec::new());
                continue;
            }
            let cur = &samples[idx];
            let mut p_idxs = Vec::with_capacity(max_ctx.min(idx));
            for delta in 1..=max_ctx {
                if idx < delta {
                    break;
                }
                let sp = &samples[idx - delta];
                if sp.seq_id == cur.seq_id && sp.pos + (delta as u32) == cur.pos {
                    p_idxs.push(idx - delta);
                } else {
                    break;
                }
            }
            p_idxs.reverse();
            unique_pidxs.extend_from_slice(&p_idxs);
            per_sample_pidxs.push(p_idxs);
        }
        if unique_pidxs.is_empty() {
            return vec![(Vec::new(), Vec::new()); indices.len()];
        }
        unique_pidxs.sort_unstable();
        unique_pidxs.dedup();

        let u_len = unique_pidxs.len();
        let d = self.cfg.n_embd;
        let hd = self.cfg.head_dim;
        let mut pref_embs: Vec<Vec<f32>> = Vec::with_capacity(u_len);
        for &pi in &unique_pidxs {
            pref_embs.push(self.cached_embed_vec(samples[pi].cur_tok));
        }
        let mut eh_rows: Vec<Vec<f32>> = vec![Vec::new(); u_len];
        let p0_w = &self.params[0].w;
        let p1_w = &self.params[1].w;
        let eps = self.cfg.rms_eps;
        let n_thr = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(8).min(u_len.max(1));
        if n_thr <= 1 || u_len < 4 {
            for (row, &pi) in unique_pidxs.iter().enumerate() {
                let sp = &samples[pi];
                let mut eh_row = vec![0.0f32; 4 * d];
                for t in 0..3 {
                    let (yn, _) = rms_fwd_row(&sp.taps_f32[t * d..(t + 1) * d], &p0_w[t * d..(t + 1) * d], eps);
                    eh_row[t * d..(t + 1) * d].copy_from_slice(&yn);
                }
                let (en, _) = rms_fwd_row(&pref_embs[row], p1_w, eps);
                eh_row[3 * d..4 * d].copy_from_slice(&en);
                eh_rows[row] = eh_row;
            }
        } else {
            let chunk_u = u_len.div_ceil(n_thr);
            std::thread::scope(|sc| {
                for (ci, eh_chunk) in eh_rows.chunks_mut(chunk_u).enumerate() {
                    let r0 = ci * chunk_u;
                    let pidxs = &unique_pidxs[r0..r0 + eh_chunk.len()];
                    let embs = &pref_embs[r0..r0 + eh_chunk.len()];
                    sc.spawn(move || {
                        for (off, dst) in eh_chunk.iter_mut().enumerate() {
                            let sp = &samples[pidxs[off]];
                            let mut eh_row = vec![0.0f32; 4 * d];
                            for t in 0..3 {
                                let (yn, _) = rms_fwd_row(&sp.taps_f32[t * d..(t + 1) * d], &p0_w[t * d..(t + 1) * d], eps);
                                eh_row[t * d..(t + 1) * d].copy_from_slice(&yn);
                            }
                            let (en, _) = rms_fwd_row(&embs[off], p1_w, eps);
                            eh_row[3 * d..4 * d].copy_from_slice(&en);
                            *dst = eh_row;
                        }
                    });
                }
            });
        }
        let x0_rows = self.linear_fwd_rows(dev, 2, &eh_rows);
        let mut xn_rows: Vec<Vec<f32>> = vec![Vec::new(); u_len];
        let p3_w = &self.params[3].w;
        if n_thr <= 1 || u_len < 4 {
            for (row, x0) in x0_rows.iter().enumerate() {
                let (xn, _) = rms_fwd_row(x0, p3_w, eps);
                xn_rows[row] = xn;
            }
        } else {
            let chunk_u = u_len.div_ceil(n_thr);
            std::thread::scope(|sc| {
                for (ci, xn_chunk) in xn_rows.chunks_mut(chunk_u).enumerate() {
                    let r0 = ci * chunk_u;
                    let x0_slice = &x0_rows[r0..r0 + xn_chunk.len()];
                    sc.spawn(move || {
                        for (off, dst) in xn_chunk.iter_mut().enumerate() {
                            let (xn, _) = rms_fwd_row(&x0_slice[off], p3_w, eps);
                            *dst = xn;
                        }
                    });
                }
            });
        }
        let mut kv_outs = self.linear_fwd_shared_rows(dev, &[5, 6], &xn_rows);
        let v_rows = kv_outs.pop().unwrap();
        let k_rows = kv_outs.pop().unwrap();

        let mut k_ready: Vec<Vec<f32>> = Vec::with_capacity(u_len);
        let mut v_ready: Vec<Vec<f32>> = Vec::with_capacity(u_len);
        let ones = vec![1.0f32; hd];
        for (row, &pi) in unique_pidxs.iter().enumerate() {
            let pos = samples[pi].pos as usize;
            let mut k_vec = k_rows[row].clone();
            let mut v_vec = v_rows[row].clone();
            if let Some(ik) = self.idx_kn {
                let kw = &self.params[ik].w;
                for h in 0..self.cfg.n_kv_heads {
                    let s = h * hd;
                    let (yn, _) = rms_fwd_row(&k_vec[s..s + hd], kw, self.cfg.rms_eps);
                    k_vec[s..s + hd].copy_from_slice(&yn);
                }
            }
            if self.cfg.v_unit_norm {
                for h in 0..self.cfg.n_kv_heads {
                    let s = h * hd;
                    let (yn, _) = rms_fwd_row(&v_vec[s..s + hd], &ones, self.cfg.rms_eps);
                    v_vec[s..s + hd].copy_from_slice(&yn);
                }
            }
            if self.cfg.uses_rope && self.cfg.rope_dim > 0 {
                for h in 0..self.cfg.n_kv_heads {
                    let s = h * hd;
                    if self.cfg.rope_is_norm {
                        apply_rope_norm(&mut k_vec[s..s + hd], hd, self.cfg.rope_dim, pos, self.cfg.rope_freq_base);
                    } else {
                        apply_rope_neox(&mut k_vec[s..s + hd], hd, self.cfg.rope_dim, pos, self.cfg.rope_freq_base);
                    }
                }
            }
            k_ready.push(k_vec);
            v_ready.push(v_vec);
        }

        let mut out = Vec::with_capacity(indices.len());
        for p_idxs in per_sample_pidxs {
            let mut kh = Vec::with_capacity(p_idxs.len());
            let mut vh = Vec::with_capacity(p_idxs.len());
            for pi in p_idxs {
                if let Ok(pos_u) = unique_pidxs.binary_search(&pi) {
                    kh.push(k_ready[pos_u].clone());
                    vh.push(v_ready[pos_u].clone());
                }
            }
            out.push((kh, vh));
        }
        out
    }

    #[allow(dead_code)]
    fn compute_prefix_kv(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        samples: &[FrmtSample],
        idx: usize,
    ) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let max_ctx = self.cfg.sliding_window.saturating_sub(1);
        if max_ctx == 0 || idx == 0 {
            return (Vec::new(), Vec::new());
        }
        let cur = &samples[idx];
        let mut p_idxs = Vec::with_capacity(max_ctx.min(idx));
        for delta in 1..=max_ctx {
            if idx < delta {
                break;
            }
            let sp = &samples[idx - delta];
            if sp.seq_id == cur.seq_id && sp.pos + (delta as u32) == cur.pos {
                p_idxs.push(idx - delta);
            } else {
                break;
            }
        }
        if p_idxs.is_empty() {
            return (Vec::new(), Vec::new());
        }
        p_idxs.reverse();
        let m = p_idxs.len();
        let d = self.cfg.n_embd;
        let kv_dim = self.cfg.kv_dim();
        let hd = self.cfg.head_dim;
        let mut eh_batch = vec![0.0f32; m * 4 * d];
        let mut emb = vec![0.0f32; d];
        for (row, &pi) in p_idxs.iter().enumerate() {
            let sp = &samples[pi];
            let base = row * 4 * d;
            for t in 0..3 {
                let (yn, _) = rms_fwd_row(
                    &sp.taps_f32[t * d..(t + 1) * d],
                    &self.params[0].w[t * d..(t + 1) * d],
                    self.cfg.rms_eps,
                );
                eh_batch[base + t * d..base + (t + 1) * d].copy_from_slice(&yn);
            }
            self.embed_row(sp.cur_tok, &mut emb);
            let (en, _) = rms_fwd_row(&emb, &self.params[1].w, self.cfg.rms_eps);
            eh_batch[base + 3 * d..base + 4 * d].copy_from_slice(&en);
        }
        let x0_batch = self.linear_fwd(dev, 2, &eh_batch, m);
        let mut xn_batch = vec![0.0f32; m * d];
        for row in 0..m {
            let (xn, _) = rms_fwd_row(&x0_batch[row * d..(row + 1) * d], &self.params[3].w, self.cfg.rms_eps);
            xn_batch[row * d..(row + 1) * d].copy_from_slice(&xn);
        }
        let k_batch = self.linear_fwd(dev, 5, &xn_batch, m);
        let v_batch = self.linear_fwd(dev, 6, &xn_batch, m);
        let mut k_hist = Vec::with_capacity(m);
        let mut v_hist = Vec::with_capacity(m);
        let ones = vec![1.0f32; hd];
        for (row, &pi) in p_idxs.iter().enumerate() {
            let pos = samples[pi].pos as usize;
            let mut k_vec = k_batch[row * kv_dim..(row + 1) * kv_dim].to_vec();
            let mut v_vec = v_batch[row * kv_dim..(row + 1) * kv_dim].to_vec();
            if let Some(ik) = self.idx_kn {
                let kw = &self.params[ik].w;
                for h in 0..self.cfg.n_kv_heads {
                    let s = h * hd;
                    let (yn, _) = rms_fwd_row(&k_vec[s..s + hd], kw, self.cfg.rms_eps);
                    k_vec[s..s + hd].copy_from_slice(&yn);
                }
            }
            if self.cfg.v_unit_norm {
                for h in 0..self.cfg.n_kv_heads {
                    let s = h * hd;
                    let (yn, _) = rms_fwd_row(&v_vec[s..s + hd], &ones, self.cfg.rms_eps);
                    v_vec[s..s + hd].copy_from_slice(&yn);
                }
            }
            if self.cfg.uses_rope && self.cfg.rope_dim > 0 {
                for h in 0..self.cfg.n_kv_heads {
                    let s = h * hd;
                    if self.cfg.rope_is_norm {
                        apply_rope_norm(&mut k_vec[s..s + hd], hd, self.cfg.rope_dim, pos, self.cfg.rope_freq_base);
                    } else {
                        apply_rope_neox(&mut k_vec[s..s + hd], hd, self.cfg.rope_dim, pos, self.cfg.rope_freq_base);
                    }
                }
            }
            k_hist.push(k_vec);
            v_hist.push(v_vec);
        }
        (k_hist, v_hist)
    }

    /// Stage-wise batched forward: every projection/activation runs once
    /// per micro-batch chunk with `m = chunk_rows`; norms, RoPE, and
    /// attention stay per-sample so results match `forward_block`.
    fn forward_blocks(&mut self, dev: Option<&dyn StreamGpuDevice>, inputs: &[BlockInput]) -> Vec<BlockCache> {
        let d = self.cfg.n_embd;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let hd = self.cfg.head_dim;
        let n = inputs.len();
        let mut caches: Vec<BlockCache> = inputs
            .iter()
            .map(|inp| BlockCache {
                taps: inp.taps.clone(),
                emb: inp.emb.clone(),
                ..BlockCache::empty()
            })
            .collect();
        if n == 0 {
            return caches;
        }
        let n_thr = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(8).min(n.max(1));
        let eps = self.cfg.rms_eps;
        let post_eps = self.cfg.post_norm_eps;
        // eh_in: tap norms + embedding norm (parallel over samples).
        let mut eh_rows: Vec<Vec<f32>> = vec![Vec::new(); n];
        {
            let p0_w = &self.params[0].w;
            let p1_w = &self.params[1].w;
            if n_thr <= 1 || n < 2 {
                for ((c, inp), eh_dst) in caches.iter_mut().zip(inputs.iter()).zip(eh_rows.iter_mut()) {
                    let mut eh_in = vec![0.0f32; 4 * d];
                    for t in 0..3 {
                        let (yn, inv) = rms_fwd_row(&inp.taps[t], &p0_w[t * d..(t + 1) * d], eps);
                        eh_in[t * d..(t + 1) * d].copy_from_slice(&yn);
                        c.inv_t[t] = inv;
                    }
                    let (en, inv_e) = rms_fwd_row(&inp.emb, p1_w, eps);
                    eh_in[3 * d..4 * d].copy_from_slice(&en);
                    c.inv_e = inv_e;
                    c.eh_in = eh_in.clone();
                    *eh_dst = eh_in;
                }
            } else {
                let chunk_n = n.div_ceil(n_thr);
                std::thread::scope(|sc| {
                    let mut c_rest = caches.as_mut_slice();
                    let mut eh_rest = eh_rows.as_mut_slice();
                    let mut i0 = 0usize;
                    while i0 < n {
                        let cnt = (n - i0).min(chunk_n);
                        let (c_ch, c_rem) = c_rest.split_at_mut(cnt);
                        let (eh_ch, eh_rem) = eh_rest.split_at_mut(cnt);
                        c_rest = c_rem;
                        eh_rest = eh_rem;
                        let inp_ch = &inputs[i0..i0 + cnt];
                        sc.spawn(move || {
                            for ((c, inp), eh_dst) in c_ch.iter_mut().zip(inp_ch.iter()).zip(eh_ch.iter_mut()) {
                                let mut eh_in = vec![0.0f32; 4 * d];
                                for t in 0..3 {
                                    let (yn, inv) = rms_fwd_row(&inp.taps[t], &p0_w[t * d..(t + 1) * d], eps);
                                    eh_in[t * d..(t + 1) * d].copy_from_slice(&yn);
                                    c.inv_t[t] = inv;
                                }
                                let (en, inv_e) = rms_fwd_row(&inp.emb, p1_w, eps);
                                eh_in[3 * d..4 * d].copy_from_slice(&en);
                                c.inv_e = inv_e;
                                c.eh_in = eh_in.clone();
                                *eh_dst = eh_in;
                            }
                        });
                        i0 += cnt;
                    }
                });
            }
        }
        let x0_rows = self.linear_fwd_rows(dev, 2, &eh_rows);
        let mut xn_rows: Vec<Vec<f32>> = vec![Vec::new(); n];
        {
            let p3_w = &self.params[3].w;
            for ((c, x0), xn_dst) in caches.iter_mut().zip(x0_rows.into_iter()).zip(xn_rows.iter_mut()) {
                let (xn, inv_an) = rms_fwd_row(&x0, p3_w, eps);
                c.x0 = x0;
                c.inv_an = inv_an;
                c.xn = xn.clone();
                *xn_dst = xn;
            }
        }
        let mut qkv_slots = vec![4usize, 5, 6];
        if let Some(ig) = self.idx_ag {
            qkv_slots.push(ig);
        }
        let mut qkv_outs = self.linear_fwd_shared_rows(dev, &qkv_slots, &xn_rows);
        let gate_rows_opt = if self.idx_ag.is_some() { Some(qkv_outs.pop().unwrap()) } else { None };
        let v_rows = qkv_outs.pop().unwrap();
        let k_rows = qkv_outs.pop().unwrap();
        let q_rows = qkv_outs.pop().unwrap();
        // Per-sample head norms, RoPE, causal attention over prefix + self (parallel over samples!).
        {
            let qn_w: Option<&[f32]> = self.idx_qn.map(|iq| self.params[iq].w.as_slice());
            let kn_w: Option<&[f32]> = self.idx_kn.map(|ik| self.params[ik].w.as_slice());
            let cfg_ref = &self.cfg;
            let run_sample_attn = |c: &mut BlockCache, inp: &BlockInput, qr: &[f32], kr: &[f32], vr: &[f32], gr_opt: Option<&[f32]>| {
                c.q_raw = qr.to_vec();
                c.k_raw = kr.to_vec();
                c.v_raw = vr.to_vec();
                let mut q_normed = c.q_raw.clone();
                c.q_inv = vec![1.0f32; cfg_ref.n_heads];
                if let Some(qw) = qn_w {
                    for h in 0..cfg_ref.n_heads {
                        let s = h * hd;
                        let (yn, inv) = rms_fwd_row(&c.q_raw[s..s + hd], qw, eps);
                        q_normed[s..s + hd].copy_from_slice(&yn);
                        c.q_inv[h] = inv;
                    }
                }
                let mut k_normed = c.k_raw.clone();
                c.k_inv = vec![1.0f32; cfg_ref.n_kv_heads];
                if let Some(kw) = kn_w {
                    for h in 0..cfg_ref.n_kv_heads {
                        let s = h * hd;
                        let (yn, inv) = rms_fwd_row(&c.k_raw[s..s + hd], kw, eps);
                        k_normed[s..s + hd].copy_from_slice(&yn);
                        c.k_inv[h] = inv;
                    }
                }
                let mut v_normed = c.v_raw.clone();
                c.v_inv = vec![1.0f32; cfg_ref.n_kv_heads];
                if cfg_ref.v_unit_norm {
                    let ones = vec![1.0f32; hd];
                    for h in 0..cfg_ref.n_kv_heads {
                        let s = h * hd;
                        let (yn, inv) = rms_fwd_row(&c.v_raw[s..s + hd], &ones, eps);
                        v_normed[s..s + hd].copy_from_slice(&yn);
                        c.v_inv[h] = inv;
                    }
                }
                c.q_normed = q_normed;
                c.k_normed = k_normed;
                c.v_normed = v_normed;
                c.q_roped = c.q_normed.clone();
                c.k_roped = c.k_normed.clone();
                if cfg_ref.uses_rope && cfg_ref.rope_dim > 0 {
                    for h in 0..cfg_ref.n_heads {
                        if cfg_ref.rope_is_norm {
                            apply_rope_norm(&mut c.q_roped[h * hd..(h + 1) * hd], hd, cfg_ref.rope_dim, inp.pos, cfg_ref.rope_freq_base);
                        } else {
                            apply_rope_neox(&mut c.q_roped[h * hd..(h + 1) * hd], hd, cfg_ref.rope_dim, inp.pos, cfg_ref.rope_freq_base);
                        }
                    }
                    for h in 0..cfg_ref.n_kv_heads {
                        if cfg_ref.rope_is_norm {
                            apply_rope_norm(&mut c.k_roped[h * hd..(h + 1) * hd], hd, cfg_ref.rope_dim, inp.pos, cfg_ref.rope_freq_base);
                        } else {
                            apply_rope_neox(&mut c.k_roped[h * hd..(h + 1) * hd], hd, cfg_ref.rope_dim, inp.pos, cfg_ref.rope_freq_base);
                        }
                    }
                }
                let t_len = inp.k_hist.len() + 1;
                let n_rep = (cfg_ref.n_heads / cfg_ref.n_kv_heads.max(1)).max(1);
                let mut attn_out = vec![0.0f32; q_dim];
                let mut attn_weights = Vec::with_capacity(cfg_ref.n_heads);
                for h in 0..cfg_ref.n_heads {
                    let kvh = (h / n_rep).min(cfg_ref.n_kv_heads.saturating_sub(1));
                    let qh = &c.q_roped[h * hd..(h + 1) * hd];
                    let mut sc = vec![0.0f32; t_len];
                    for ti in 0..t_len {
                        let ks: &[f32] = if ti < inp.k_hist.len() { &inp.k_hist[ti] } else { &c.k_roped };
                        let kh = &ks[kvh * hd..(kvh + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qh[j] * kh[j];
                        }
                        sc[ti] = dot * cfg_ref.attn_scale;
                    }
                    let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sm = 0.0f32;
                    for v in &mut sc {
                        *v = (*v - mx).exp();
                        sm += *v;
                    }
                    let inv_sm = 1.0 / sm.max(1e-20);
                    for v in &mut sc {
                        *v *= inv_sm;
                    }
                    let oh = &mut attn_out[h * hd..(h + 1) * hd];
                    for ti in 0..t_len {
                        let vs: &[f32] = if ti < inp.v_hist.len() { &inp.v_hist[ti] } else { &c.v_normed };
                        let vh = &vs[kvh * hd..(kvh + 1) * hd];
                        let wt = sc[ti];
                        for j in 0..hd {
                            oh[j] += wt * vh[j];
                        }
                    }
                    attn_weights.push(sc);
                }
                c.attn_pre_gate = attn_out.clone();
                if let Some(gr) = gr_opt {
                    for (ao, &gv) in attn_out.iter_mut().zip(gr.iter()) {
                        *ao *= 1.0 / (1.0 + (-gv).exp());
                    }
                    c.attn_gate_raw = gr.to_vec();
                }
                c.attn_out = attn_out;
                c.attn_weights = attn_weights;
            };
            if n_thr <= 1 || n < 2 {
                for (i, c) in caches.iter_mut().enumerate() {
                    let gr = gate_rows_opt.as_ref().map(|g| g[i].as_slice());
                    run_sample_attn(c, &inputs[i], &q_rows[i], &k_rows[i], &v_rows[i], gr);
                }
            } else {
                let chunk_n = n.div_ceil(n_thr);
                std::thread::scope(|sc| {
                    let mut c_rest = caches.as_mut_slice();
                    let mut i0 = 0usize;
                    while i0 < n {
                        let cnt = (n - i0).min(chunk_n);
                        let (c_ch, c_rem) = c_rest.split_at_mut(cnt);
                        c_rest = c_rem;
                        let gr_ref = gate_rows_opt.as_ref();
                        let qr_ref = &q_rows;
                        let kr_ref = &k_rows;
                        let vr_ref = &v_rows;
                        let inp_ref = inputs;
                        let base_i = i0;
                        sc.spawn(move || {
                            for (off, c) in c_ch.iter_mut().enumerate() {
                                let i = base_i + off;
                                let gr = gr_ref.map(|g| g[i].as_slice());
                                run_sample_attn(c, &inp_ref[i], &qr_ref[i], &kr_ref[i], &vr_ref[i], gr);
                            }
                        });
                        i0 += cnt;
                    }
                });
            }
            let _ = kv_dim;
        }
        let attn_rows: Vec<Vec<f32>> = caches.iter().map(|c| c.attn_out.clone()).collect();
        let ao_rows = self.linear_fwd_rows(dev, 7, &attn_rows);
        let mut fn_rows: Vec<Vec<f32>> = Vec::with_capacity(n);
        for (c, ao_raw) in caches.iter_mut().zip(ao_rows.into_iter()) {
            let (ao_proj, ao_inv) = if let Some(ip) = self.idx_pan {
                rms_fwd_row(&ao_raw, &self.params[ip].w, post_eps)
            } else {
                (ao_raw, 1.0)
            };
            c.ao_inv = ao_inv;
            c.x1 = c.x0.iter().zip(ao_proj.iter()).map(|(a, b)| a + b).collect();
            c.ao_proj = ao_proj;
            let (fn_in, inv_fn) = rms_fwd_row(&c.x1, &self.params[8].w, eps);
            c.inv_fn = inv_fn;
            c.fn_in = fn_in.clone();
            fn_rows.push(fn_in);
        }
        let mut gu_outs = self.linear_fwd_shared_rows(dev, &[9, 10], &fn_rows);
        let u_rows = gu_outs.pop().unwrap();
        let g_rows = gu_outs.pop().unwrap();
        let h_rows = self.act_fwd_rows(dev, &g_rows, &u_rows);
        for (i, c) in caches.iter_mut().enumerate() {
            c.g_out = g_rows[i].clone();
            c.u_out = u_rows[i].clone();
            c.h_ff = h_rows[i].clone();
        }
        let f_rows = self.linear_fwd_rows(dev, 11, &h_rows);
        for (c, f_raw) in caches.iter_mut().zip(f_rows.into_iter()) {
            let (f_proj, f_inv) = if let Some(ip) = self.idx_pfn {
                rms_fwd_row(&f_raw, &self.params[ip].w, self.cfg.post_norm_eps)
            } else {
                (f_raw, 1.0)
            };
            c.f_inv = f_inv;
            c.x2 = c.x1.iter().zip(f_proj.iter()).map(|(a, b)| a + b).collect();
            c.f_proj = f_proj;
            let (h_norm, inv_hn) = rms_fwd_row(&c.x2, &self.params[12].w, self.cfg.rms_eps);
            c.h_norm = h_norm;
            c.inv_hn = inv_hn;
        }
        caches
    }

    /// Stage-wise batched backward, mirroring `backward_block` per sample
    /// for norms/attention and batching every projection/activation.
    /// Returns per-sample `(dtap2, dk_prev, dv_prev)`.
    #[allow(clippy::too_many_arguments)]
    fn backward_blocks(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        caches: &[BlockCache],
        dh_norms: &[Vec<f32>],
        dx2_extras: &[Vec<f32>],
        dk_extras: &[Option<Vec<f32>>],
        dv_extras: &[Option<Vec<f32>>],
        inputs: &[BlockInput],
        in_warmup: bool,
    ) -> Vec<(Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>)> {
        let d = self.cfg.n_embd;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let hd = self.cfg.head_dim;
        let n = caches.len();
        if n == 0 {
            return Vec::new();
        }
        let mut dx2_rows: Vec<Vec<f32>> = Vec::with_capacity(n);
        for i in 0..n {
            let c = &caches[i];
            let mut dx2 = {
                let p12 = &mut self.params[12];
                rms_bwd_row(&dh_norms[i], &c.x2, &p12.w, c.inv_hn, &mut p12.g)
            };
            for j in 0..d {
                dx2[j] += dx2_extras[i][j];
            }
            dx2_rows.push(dx2);
        }
        let mut df_rows: Vec<Vec<f32>> = Vec::with_capacity(n);
        for i in 0..n {
            let c = &caches[i];
            let df_raw = if let Some(ip) = self.idx_pfn {
                let pw = self.params[ip].w.clone();
                rms_bwd_row(&dx2_rows[i], &c.f_proj, &pw, c.f_inv, &mut self.params[ip].g)
            } else {
                dx2_rows[i].clone()
            };
            df_rows.push(df_raw);
        }
        let h_rows: Vec<Vec<f32>> = caches.iter().map(|c| c.h_ff.clone()).collect();
        let dh_rows = self.linear_bwd_rows(dev, 11, &h_rows, &df_rows, !in_warmup);
        let g_rows: Vec<Vec<f32>> = caches.iter().map(|c| c.g_out.clone()).collect();
        let u_rows: Vec<Vec<f32>> = caches.iter().map(|c| c.u_out.clone()).collect();
        let (dg_rows, du_rows) = self.act_bwd_rows(dev, &g_rows, &u_rows, &dh_rows);
        let fn_rows: Vec<Vec<f32>> = caches.iter().map(|c| c.fn_in.clone()).collect();
        let dfn_rows = self.linear_bwd_shared_rows_sum(dev, &[9, 10], &fn_rows, &[&dg_rows, &du_rows], !in_warmup);
        let mut dx1_rows: Vec<Vec<f32>> = Vec::with_capacity(n);
        for i in 0..n {
            let c = &caches[i];
            let mut dx1 = {
                let p8 = &mut self.params[8];
                rms_bwd_row(&dfn_rows[i], &c.x1, &p8.w, c.inv_fn, &mut p8.g)
            };
            for j in 0..d {
                dx1[j] += dx2_rows[i][j];
            }
            dx1_rows.push(dx1);
        }
        let mut dao_rows: Vec<Vec<f32>> = Vec::with_capacity(n);
        for i in 0..n {
            let c = &caches[i];
            let dao_raw = if let Some(ip) = self.idx_pan {
                let pw = self.params[ip].w.clone();
                rms_bwd_row(&dx1_rows[i], &c.ao_proj, &pw, c.ao_inv, &mut self.params[ip].g)
            } else {
                dx1_rows[i].clone()
            };
            dao_rows.push(dao_raw);
        }
        let attn_rows: Vec<Vec<f32>> = caches.iter().map(|c| c.attn_out.clone()).collect();
        let mut dattn_rows = self.linear_bwd_rows(dev, 7, &attn_rows, &dao_rows, !in_warmup);
        let dg_ag_rows: Option<Vec<Vec<f32>>> = if self.idx_ag.is_some() {
            let mut dg_rows: Vec<Vec<f32>> = Vec::with_capacity(n);
            for i in 0..n {
                let c = &caches[i];
                let mut dg_raw = vec![0.0f32; c.attn_gate_raw.len()];
                for j in 0..dg_raw.len() {
                    let sig = 1.0 / (1.0 + (-c.attn_gate_raw[j]).exp());
                    dg_raw[j] = dattn_rows[i][j] * c.attn_pre_gate[j] * sig * (1.0 - sig);
                    dattn_rows[i][j] *= sig;
                }
                dg_rows.push(dg_raw);
            }
            Some(dg_rows)
        } else {
            None
        };
        // Per-sample attention backward -> dq/dk/dv (roped/normed space) parallelized over samples!
        let mut dq_rows: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut dk_rows: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut dv_rows: Vec<Vec<f32>> = vec![Vec::new(); n];
        let mut results: Vec<(Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>)> = vec![(Vec::new(), None, None); n];
        {
            let cfg_ref = &self.cfg;
            let n_thr = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(1).min(8).min(n.max(1));
            let compute_sample_attn_bwd = |i: usize| -> (Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>) {
                let c = &caches[i];
                let inp = &inputs[i];
                let t_len = inp.k_hist.len() + 1;
                let n_rep = (cfg_ref.n_heads / cfg_ref.n_kv_heads.max(1)).max(1);
                let mut dq_roped = vec![0.0f32; q_dim];
                let mut dk_roped = vec![0.0f32; kv_dim];
                let mut dv_normed = vec![0.0f32; kv_dim];
                let mut dk_prev = if !inp.k_hist.is_empty() { Some(vec![0.0f32; kv_dim]) } else { None };
                let mut dv_prev = if !inp.v_hist.is_empty() { Some(vec![0.0f32; kv_dim]) } else { None };
                for h in 0..cfg_ref.n_heads {
                    let kvh = (h / n_rep).min(cfg_ref.n_kv_heads.saturating_sub(1));
                    let do_h = &dattn_rows[i][h * hd..(h + 1) * hd];
                    let w_h = &c.attn_weights[h];
                    let mut dw_h = vec![0.0f32; t_len];
                    for ti in 0..t_len {
                        let vs: &[f32] = if ti < inp.v_hist.len() { &inp.v_hist[ti] } else { &c.v_normed };
                        let vh = &vs[kvh * hd..(kvh + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += do_h[j] * vh[j];
                            if ti < inp.v_hist.len() {
                                if let Some(ref mut dp) = dv_prev {
                                    dp[kvh * hd + j] += w_h[ti] * do_h[j];
                                }
                            } else {
                                dv_normed[kvh * hd + j] += w_h[ti] * do_h[j];
                            }
                        }
                        dw_h[ti] = dot;
                    }
                    let sum_wd: f32 = w_h.iter().zip(dw_h.iter()).map(|(a, b)| a * b).sum();
                    let qh = &c.q_roped[h * hd..(h + 1) * hd];
                    for ti in 0..t_len {
                        let dsc = w_h[ti] * (dw_h[ti] - sum_wd) * cfg_ref.attn_scale;
                        let ks: &[f32] = if ti < inp.k_hist.len() { &inp.k_hist[ti] } else { &c.k_roped };
                        let kh = &ks[kvh * hd..(kvh + 1) * hd];
                        for j in 0..hd {
                            dq_roped[h * hd + j] += dsc * kh[j];
                            if ti < inp.k_hist.len() {
                                if let Some(ref mut dp) = dk_prev {
                                    dp[kvh * hd + j] += dsc * qh[j];
                                }
                            } else {
                                dk_roped[kvh * hd + j] += dsc * qh[j];
                            }
                        }
                    }
                }
                if let Some(dke) = &dk_extras[i] {
                    for (dst, &sv) in dk_roped.iter_mut().zip(dke.iter()) {
                        *dst += sv;
                    }
                }
                if let Some(dve) = &dv_extras[i] {
                    for (dst, &sv) in dv_normed.iter_mut().zip(dve.iter()) {
                        *dst += sv;
                    }
                }
                if cfg_ref.uses_rope && cfg_ref.rope_dim > 0 {
                    for h in 0..cfg_ref.n_heads {
                        apply_rope_transpose(&mut dq_roped[h * hd..(h + 1) * hd], inp.pos, cfg_ref.rope_dim, cfg_ref.rope_freq_base, cfg_ref.rope_is_norm);
                    }
                    for h in 0..cfg_ref.n_kv_heads {
                        apply_rope_transpose(&mut dk_roped[h * hd..(h + 1) * hd], inp.pos, cfg_ref.rope_dim, cfg_ref.rope_freq_base, cfg_ref.rope_is_norm);
                    }
                }
                if cfg_ref.v_unit_norm {
                    let ones = vec![1.0f32; hd];
                    let mut dummy = vec![0.0f32; hd];
                    for h in 0..cfg_ref.n_kv_heads {
                        let s = h * hd;
                        let dx = rms_bwd_row(&dv_normed[s..s + hd], &c.v_raw[s..s + hd], &ones, c.v_inv[h], &mut dummy);
                        dv_normed[s..s + hd].copy_from_slice(&dx);
                    }
                }
                (dq_roped, dk_roped, dv_normed, dk_prev, dv_prev)
            };
            let bwd_tuples: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>)> = if n_thr <= 1 || n < 2 {
                (0..n).map(&compute_sample_attn_bwd).collect()
            } else {
                let mut out_t: Vec<Option<(Vec<f32>, Vec<f32>, Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>)>> = (0..n).map(|_| None).collect();
                let chunk_n = n.div_ceil(n_thr);
                std::thread::scope(|sc| {
                    for (ci, slot_ch) in out_t.chunks_mut(chunk_n).enumerate() {
                        let base_i = ci * chunk_n;
                        let fn_ref = &compute_sample_attn_bwd;
                        sc.spawn(move || {
                            for (off, dst) in slot_ch.iter_mut().enumerate() {
                                *dst = Some(fn_ref(base_i + off));
                            }
                        });
                    }
                });
                out_t.into_iter().map(|o| o.unwrap()).collect()
            };
            for (i, (mut dq_raw, mut dk_raw, dv_raw, dk_prev, dv_prev)) in bwd_tuples.into_iter().enumerate() {
                let c = &caches[i];
                if let Some(iq) = self.idx_qn {
                    let qw = self.params[iq].w.clone();
                    for h in 0..self.cfg.n_heads {
                        let s = h * hd;
                        let dx = rms_bwd_row(&dq_raw[s..s + hd], &c.q_raw[s..s + hd], &qw, c.q_inv[h], &mut self.params[iq].g);
                        dq_raw[s..s + hd].copy_from_slice(&dx);
                    }
                }
                if let Some(ik) = self.idx_kn {
                    let kw = self.params[ik].w.clone();
                    for h in 0..self.cfg.n_kv_heads {
                        let s = h * hd;
                        let dx = rms_bwd_row(&dk_raw[s..s + hd], &c.k_raw[s..s + hd], &kw, c.k_inv[h], &mut self.params[ik].g);
                        dk_raw[s..s + hd].copy_from_slice(&dx);
                    }
                }
                dq_rows[i] = dq_raw;
                dk_rows[i] = dk_raw;
                dv_rows[i] = dv_raw;
                results[i] = (Vec::new(), dk_prev, dv_prev);
            }
        }
        let xn_rows: Vec<Vec<f32>> = caches.iter().map(|c| c.xn.clone()).collect();
        let dxn_rows = if let (Some(ig), Some(ref dg_ag)) = (self.idx_ag, &dg_ag_rows) {
            self.linear_bwd_shared_rows_sum(dev, &[4, 5, 6, ig], &xn_rows, &[&dq_rows, &dk_rows, &dv_rows, dg_ag], !in_warmup)
        } else {
            self.linear_bwd_shared_rows_sum(dev, &[4, 5, 6], &xn_rows, &[&dq_rows, &dk_rows, &dv_rows], !in_warmup)
        };
        let mut dx0_rows: Vec<Vec<f32>> = Vec::with_capacity(n);
        for i in 0..n {
            let c = &caches[i];
            let mut dx0 = {
                let p3 = &mut self.params[3];
                rms_bwd_row(&dxn_rows[i], &c.x0, &p3.w, c.inv_an, &mut p3.g)
            };
            for j in 0..d {
                dx0[j] += dx1_rows[i][j];
            }
            dx0_rows.push(dx0);
        }
        let eh_rows: Vec<Vec<f32>> = caches.iter().map(|c| c.eh_in.clone()).collect();
        let deh_rows = self.linear_bwd_rows(dev, 2, &eh_rows, &dx0_rows, true);
        for i in 0..n {
            let c = &caches[i];
            let mut dtap2 = vec![0.0f32; d];
            for t in 0..3 {
                let p0 = &mut self.params[0];
                let dx = rms_bwd_row(
                    &deh_rows[i][t * d..(t + 1) * d],
                    &c.taps[t],
                    &p0.w[t * d..(t + 1) * d],
                    c.inv_t[t],
                    &mut p0.g[t * d..(t + 1) * d],
                );
                if t == 2 {
                    dtap2 = dx;
                }
            }
            {
                let p1 = &mut self.params[1];
                let _ = rms_bwd_row(&deh_rows[i][3 * d..4 * d], &c.emb, &p1.w, c.inv_e, &mut p1.g);
            }
            results[i].0 = dtap2;
        }
        results
    }

    /// Forward one token step (attending causally over `past_k`, `past_v` + self).
    fn forward_block(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        taps: [&[f32]; 3],
        emb: &[f32],
        pos: usize,
        past_k: &[[f32; 1]],
        k_hist: &[&[f32]],
        v_hist: &[&[f32]],
    ) -> BlockCache {
        let _ = past_k;
        let d = self.cfg.n_embd;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let ff = self.cfg.ffn_dim;
        let hd = self.cfg.head_dim;

        let mut eh_in = vec![0.0f32; 4 * d];
        let mut inv_t = [1.0f32; 3];
        for t in 0..3 {
            let (yn, inv) = rms_fwd_row(taps[t], &self.params[0].w[t * d..(t + 1) * d], self.cfg.rms_eps);
            eh_in[t * d..(t + 1) * d].copy_from_slice(&yn);
            inv_t[t] = inv;
        }
        let (en, inv_e) = rms_fwd_row(emb, &self.params[1].w, self.cfg.rms_eps);
        eh_in[3 * d..4 * d].copy_from_slice(&en);

        let x0 = self.linear_fwd(dev, 2, &eh_in, 1);
        let (xn, inv_an) = rms_fwd_row(&x0, &self.params[3].w, self.cfg.rms_eps);
        let q_raw = self.linear_fwd(dev, 4, &xn, 1);
        let k_raw = self.linear_fwd(dev, 5, &xn, 1);
        let v_raw = self.linear_fwd(dev, 6, &xn, 1);

        let mut q_normed = q_raw.clone();
        let mut q_inv = vec![1.0f32; self.cfg.n_heads];
        if let Some(iq) = self.idx_qn {
            let qw = &self.params[iq].w;
            for h in 0..self.cfg.n_heads {
                let s = h * hd;
                let (yn, inv) = rms_fwd_row(&q_raw[s..s + hd], qw, self.cfg.rms_eps);
                q_normed[s..s + hd].copy_from_slice(&yn);
                q_inv[h] = inv;
            }
        }
        let mut k_normed = k_raw.clone();
        let mut k_inv = vec![1.0f32; self.cfg.n_kv_heads];
        if let Some(ik) = self.idx_kn {
            let kw = &self.params[ik].w;
            for h in 0..self.cfg.n_kv_heads {
                let s = h * hd;
                let (yn, inv) = rms_fwd_row(&k_raw[s..s + hd], kw, self.cfg.rms_eps);
                k_normed[s..s + hd].copy_from_slice(&yn);
                k_inv[h] = inv;
            }
        }
        let mut v_normed = v_raw.clone();
        let mut v_inv = vec![1.0f32; self.cfg.n_kv_heads];
        if self.cfg.v_unit_norm {
            let ones = vec![1.0f32; hd];
            for h in 0..self.cfg.n_kv_heads {
                let s = h * hd;
                let (yn, inv) = rms_fwd_row(&v_raw[s..s + hd], &ones, self.cfg.rms_eps);
                v_normed[s..s + hd].copy_from_slice(&yn);
                v_inv[h] = inv;
            }
        }
        let mut q_roped = q_normed.clone();
        let mut k_roped = k_normed.clone();
        if self.cfg.uses_rope && self.cfg.rope_dim > 0 {
            for h in 0..self.cfg.n_heads {
                if self.cfg.rope_is_norm {
                    apply_rope_norm(&mut q_roped[h * hd..(h + 1) * hd], hd, self.cfg.rope_dim, pos, self.cfg.rope_freq_base);
                } else {
                    apply_rope_neox(&mut q_roped[h * hd..(h + 1) * hd], hd, self.cfg.rope_dim, pos, self.cfg.rope_freq_base);
                }
            }
            for h in 0..self.cfg.n_kv_heads {
                if self.cfg.rope_is_norm {
                    apply_rope_norm(&mut k_roped[h * hd..(h + 1) * hd], hd, self.cfg.rope_dim, pos, self.cfg.rope_freq_base);
                } else {
                    apply_rope_neox(&mut k_roped[h * hd..(h + 1) * hd], hd, self.cfg.rope_dim, pos, self.cfg.rope_freq_base);
                }
            }
        }

        let t_len = k_hist.len() + 1;
        let n_rep = (self.cfg.n_heads / self.cfg.n_kv_heads.max(1)).max(1);
        let mut attn_out = vec![0.0f32; q_dim];
        let mut attn_weights = Vec::with_capacity(self.cfg.n_heads);
        for h in 0..self.cfg.n_heads {
            let kvh = (h / n_rep).min(self.cfg.n_kv_heads.saturating_sub(1));
            let qh = &q_roped[h * hd..(h + 1) * hd];
            let mut sc = vec![0.0f32; t_len];
            for ti in 0..t_len {
                let ks = if ti < k_hist.len() { k_hist[ti] } else { &k_roped };
                let kh = &ks[kvh * hd..(kvh + 1) * hd];
                let mut dot = 0.0f32;
                for j in 0..hd {
                    dot += qh[j] * kh[j];
                }
                sc[ti] = dot * self.cfg.attn_scale;
            }
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sm = 0.0f32;
            for v in &mut sc {
                *v = (*v - mx).exp();
                sm += *v;
            }
            let inv_sm = 1.0 / sm.max(1e-20);
            for v in &mut sc {
                *v *= inv_sm;
            }
            let oh = &mut attn_out[h * hd..(h + 1) * hd];
            for ti in 0..t_len {
                let vs = if ti < v_hist.len() { v_hist[ti] } else { &v_normed };
                let vh = &vs[kvh * hd..(kvh + 1) * hd];
                let wt = sc[ti];
                for j in 0..hd {
                    oh[j] += wt * vh[j];
                }
            }
            attn_weights.push(sc);
        }

        let attn_pre_gate = attn_out.clone();
        let attn_gate_raw = if let Some(ig) = self.idx_ag {
            let g_raw = self.linear_fwd(dev, ig, &xn, 1);
            for (ao, &gv) in attn_out.iter_mut().zip(g_raw.iter()) {
                *ao *= 1.0 / (1.0 + (-gv).exp());
            }
            g_raw
        } else {
            Vec::new()
        };

        let ao_raw = self.linear_fwd(dev, 7, &attn_out, 1);
        let (ao_proj, ao_inv) = if let Some(ip) = self.idx_pan {
            rms_fwd_row(&ao_raw, &self.params[ip].w, self.cfg.post_norm_eps)
        } else {
            (ao_raw.clone(), 1.0)
        };
        let mut x1 = vec![0.0f32; d];
        for i in 0..d {
            x1[i] = x0[i] + ao_proj[i];
        }
        let (fn_in, inv_fn) = rms_fwd_row(&x1, &self.params[8].w, self.cfg.rms_eps);
        let g_out = self.linear_fwd(dev, 9, &fn_in, 1);
        let u_out = self.linear_fwd(dev, 10, &fn_in, 1);
        let h_ff = if self.use_gpu {
            if let (Some(dv), Some(k)) = (dev, self.gpu_k.as_ref()) {
                unsafe { k.act_fwd_bwd(dv, &g_out, &u_out, &[], self.cfg.ffn_use_gelu, false) }
                    .map(|(h, _)| h)
                    .unwrap_or_else(|_| {
                        (0..ff).map(|i| (if self.cfg.ffn_use_gelu { gelu(g_out[i]) } else { silu(g_out[i]) }) * u_out[i]).collect()
                    })
            } else {
                (0..ff).map(|i| (if self.cfg.ffn_use_gelu { gelu(g_out[i]) } else { silu(g_out[i]) }) * u_out[i]).collect()
            }
        } else {
            (0..ff).map(|i| (if self.cfg.ffn_use_gelu { gelu(g_out[i]) } else { silu(g_out[i]) }) * u_out[i]).collect()
        };
        let f_raw = self.linear_fwd(dev, 11, &h_ff, 1);
        let (f_proj, f_inv) = if let Some(ip) = self.idx_pfn {
            rms_fwd_row(&f_raw, &self.params[ip].w, self.cfg.post_norm_eps)
        } else {
            (f_raw.clone(), 1.0)
        };
        let mut x2 = vec![0.0f32; d];
        for i in 0..d {
            x2[i] = x1[i] + f_proj[i];
        }
        let (h_norm, inv_hn) = rms_fwd_row(&x2, &self.params[12].w, self.cfg.rms_eps);

        let _ = (kv_dim, ao_raw, f_raw);
        BlockCache {
            taps: [taps[0].to_vec(), taps[1].to_vec(), taps[2].to_vec()],
            emb: emb.to_vec(),
            inv_t,
            inv_e,
            eh_in,
            x0,
            xn,
            inv_an,
            q_raw,
            k_raw,
            v_raw,
            q_normed,
            k_normed,
            v_normed,
            q_inv,
            k_inv,
            v_inv,
            q_roped,
            k_roped,
            attn_pre_gate,
            attn_gate_raw,
            attn_out,
            attn_weights,
            ao_proj,
            ao_inv,
            x1,
            fn_in,
            inv_fn,
            g_out,
            u_out,
            h_ff,
            f_proj,
            f_inv,
            x2,
            h_norm,
            inv_hn,
        }
    }

    /// Backprop `(dh_norm, dx2_extra)` through one block cache.
    /// Returns `(dtap2, dk_prev_opt, dv_prev_opt)`.
    fn backward_block(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        c: &BlockCache,
        dh_norm: &[f32],
        dx2_extra: &[f32],
        dk_extra: Option<&[f32]>,
        dv_extra: Option<&[f32]>,
        pos: usize,
        k_hist: &[&[f32]],
        v_hist: &[&[f32]],
        in_warmup: bool,
    ) -> (Vec<f32>, Option<Vec<f32>>, Option<Vec<f32>>) {
        let d = self.cfg.n_embd;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let ff = self.cfg.ffn_dim;
        let hd = self.cfg.head_dim;

        let mut dx2 = {
            let p12 = &mut self.params[12];
            rms_bwd_row(dh_norm, &c.x2, &p12.w, c.inv_hn, &mut p12.g)
        };
        for i in 0..d {
            dx2[i] += dx2_extra[i];
        }
        let df_raw = if let Some(ip) = self.idx_pfn {
            let pw = self.params[ip].w.clone();
            rms_bwd_row(&dx2, &c.f_proj, &pw, c.f_inv, &mut self.params[ip].g)
        } else {
            dx2.clone()
        };
        let dh_ff = self.linear_bwd(dev, 11, &c.h_ff, &df_raw, 1, !in_warmup);
        let (dg_out, du_out) = if self.use_gpu {
            if let (Some(dv), Some(k)) = (dev, self.gpu_k.as_ref()) {
                unsafe { k.act_fwd_bwd(dv, &c.g_out, &c.u_out, &dh_ff, self.cfg.ffn_use_gelu, true) }
                    .unwrap_or_else(|_| self.act_bwd_cpu(&c.g_out, &c.u_out, &dh_ff))
            } else {
                self.act_bwd_cpu(&c.g_out, &c.u_out, &dh_ff)
            }
        } else {
            self.act_bwd_cpu(&c.g_out, &c.u_out, &dh_ff)
        };
        let dx_g = self.linear_bwd(dev, 9, &c.fn_in, &dg_out, 1, !in_warmup);
        let dx_u = self.linear_bwd(dev, 10, &c.fn_in, &du_out, 1, !in_warmup);
        let mut dfn_in = vec![0.0f32; d];
        for i in 0..d {
            dfn_in[i] = dx_g[i] + dx_u[i];
        }
        let mut dx1 = {
            let p8 = &mut self.params[8];
            rms_bwd_row(&dfn_in, &c.x1, &p8.w, c.inv_fn, &mut p8.g)
        };
        for i in 0..d {
            dx1[i] += dx2[i];
        }
        let dao_raw = if let Some(ip) = self.idx_pan {
            let pw = self.params[ip].w.clone();
            rms_bwd_row(&dx1, &c.ao_proj, &pw, c.ao_inv, &mut self.params[ip].g)
        } else {
            dx1.clone()
        };
        let mut dattn_out = self.linear_bwd(dev, 7, &c.attn_out, &dao_raw, 1, !in_warmup);
        let dx_ag = if let Some(ig) = self.idx_ag {
            let mut dg_raw = vec![0.0f32; c.attn_gate_raw.len()];
            for i in 0..dg_raw.len() {
                let sig = 1.0 / (1.0 + (-c.attn_gate_raw[i]).exp());
                dg_raw[i] = dattn_out[i] * c.attn_pre_gate[i] * sig * (1.0 - sig);
                dattn_out[i] *= sig;
            }
            Some(self.linear_bwd(dev, ig, &c.xn, &dg_raw, 1, !in_warmup))
        } else {
            None
        };

        let t_len = k_hist.len() + 1;
        let n_rep = (self.cfg.n_heads / self.cfg.n_kv_heads.max(1)).max(1);
        let mut dq_roped = vec![0.0f32; q_dim];
        let mut dk_roped = vec![0.0f32; kv_dim];
        let mut dv_normed = vec![0.0f32; kv_dim];
        let mut dk_prev = if !k_hist.is_empty() { Some(vec![0.0f32; kv_dim]) } else { None };
        let mut dv_prev = if !v_hist.is_empty() { Some(vec![0.0f32; kv_dim]) } else { None };

        for h in 0..self.cfg.n_heads {
            let kvh = (h / n_rep).min(self.cfg.n_kv_heads.saturating_sub(1));
            let do_h = &dattn_out[h * hd..(h + 1) * hd];
            let w_h = &c.attn_weights[h];
            let mut dw_h = vec![0.0f32; t_len];
            for ti in 0..t_len {
                let vs = if ti < v_hist.len() { v_hist[ti] } else { &c.v_normed };
                let vh = &vs[kvh * hd..(kvh + 1) * hd];
                let mut dot = 0.0f32;
                for j in 0..hd {
                    dot += do_h[j] * vh[j];
                    if ti < v_hist.len() {
                        if let Some(ref mut dp) = dv_prev {
                            dp[kvh * hd + j] += w_h[ti] * do_h[j];
                        }
                    } else {
                        dv_normed[kvh * hd + j] += w_h[ti] * do_h[j];
                    }
                }
                dw_h[ti] = dot;
            }
            let sum_wd: f32 = w_h.iter().zip(dw_h.iter()).map(|(a, b)| a * b).sum();
            let qh = &c.q_roped[h * hd..(h + 1) * hd];
            for ti in 0..t_len {
                let dsc = w_h[ti] * (dw_h[ti] - sum_wd) * self.cfg.attn_scale;
                let ks = if ti < k_hist.len() { k_hist[ti] } else { &c.k_roped };
                let kh = &ks[kvh * hd..(kvh + 1) * hd];
                for j in 0..hd {
                    dq_roped[h * hd + j] += dsc * kh[j];
                    if ti < k_hist.len() {
                        if let Some(ref mut dp) = dk_prev {
                            dp[kvh * hd + j] += dsc * qh[j];
                        }
                    } else {
                        dk_roped[kvh * hd + j] += dsc * qh[j];
                    }
                }
            }
        }
        // Add KV gradients propagated from rollout step 2 into step 1 before inverse-RoPE / norms.
        if let Some(dke) = dk_extra {
            for (dst, &sv) in dk_roped.iter_mut().zip(dke.iter()) {
                *dst += sv;
            }
        }
        if let Some(dve) = dv_extra {
            for (dst, &sv) in dv_normed.iter_mut().zip(dve.iter()) {
                *dst += sv;
            }
        }
        // Inverse RoPE is transpose rotation (-angle)
        if self.cfg.uses_rope && self.cfg.rope_dim > 0 {
            for h in 0..self.cfg.n_heads {
                apply_rope_transpose(&mut dq_roped[h * hd..(h + 1) * hd], pos, self.cfg.rope_dim, self.cfg.rope_freq_base, self.cfg.rope_is_norm);
            }
            for h in 0..self.cfg.n_kv_heads {
                apply_rope_transpose(&mut dk_roped[h * hd..(h + 1) * hd], pos, self.cfg.rope_dim, self.cfg.rope_freq_base, self.cfg.rope_is_norm);
            }
        }
        let mut dq_raw = dq_roped;
        if let Some(iq) = self.idx_qn {
            let qw = self.params[iq].w.clone();
            for h in 0..self.cfg.n_heads {
                let s = h * hd;
                let dx = rms_bwd_row(&dq_raw[s..s + hd], &c.q_raw[s..s + hd], &qw, c.q_inv[h], &mut self.params[iq].g);
                dq_raw[s..s + hd].copy_from_slice(&dx);
            }
        }
        let mut dk_raw = dk_roped;
        if let Some(ik) = self.idx_kn {
            let kw = self.params[ik].w.clone();
            for h in 0..self.cfg.n_kv_heads {
                let s = h * hd;
                let dx = rms_bwd_row(&dk_raw[s..s + hd], &c.k_raw[s..s + hd], &kw, c.k_inv[h], &mut self.params[ik].g);
                dk_raw[s..s + hd].copy_from_slice(&dx);
            }
        }
        let mut dv_raw = dv_normed;
        if self.cfg.v_unit_norm {
            let ones = vec![1.0f32; hd];
            let mut dummy = vec![0.0f32; hd];
            for h in 0..self.cfg.n_kv_heads {
                let s = h * hd;
                let dx = rms_bwd_row(&dv_raw[s..s + hd], &c.v_raw[s..s + hd], &ones, c.v_inv[h], &mut dummy);
                dv_raw[s..s + hd].copy_from_slice(&dx);
            }
        }
        let dx_q = self.linear_bwd(dev, 4, &c.xn, &dq_raw, 1, !in_warmup);
        let dx_k = self.linear_bwd(dev, 5, &c.xn, &dk_raw, 1, !in_warmup);
        let dx_v = self.linear_bwd(dev, 6, &c.xn, &dv_raw, 1, !in_warmup);
        let mut dxn = vec![0.0f32; d];
        for i in 0..d {
            dxn[i] = dx_q[i] + dx_k[i] + dx_v[i] + dx_ag.as_ref().map(|v| v[i]).unwrap_or(0.0);
        }
        let mut dx0 = {
            let p3 = &mut self.params[3];
            rms_bwd_row(&dxn, &c.x0, &p3.w, c.inv_an, &mut p3.g)
        };
        for i in 0..d {
            dx0[i] += dx1[i];
        }
        let deh_in = self.linear_bwd(dev, 2, &c.eh_in, &dx0, 1, true);
        let mut dtap2 = vec![0.0f32; d];
        for t in 0..3 {
            let p0 = &mut self.params[0];
            let dx = rms_bwd_row(
                &deh_in[t * d..(t + 1) * d],
                &c.taps[t],
                &p0.w[t * d..(t + 1) * d],
                c.inv_t[t],
                &mut p0.g[t * d..(t + 1) * d],
            );
            if t == 2 {
                dtap2 = dx;
            }
        }
        {
            let p1 = &mut self.params[1];
            let _ = rms_bwd_row(&deh_in[3 * d..4 * d], &c.emb, &p1.w, c.inv_e, &mut p1.g);
        }
        let _ = ff;
        (dtap2, dk_prev, dv_prev)
    }

    fn act_bwd_cpu(&self, g: &[f32], u: &[f32], dh: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut dg = vec![0.0f32; g.len()];
        let mut du = vec![0.0f32; g.len()];
        for i in 0..g.len() {
            let gv = g[i];
            let (act, dact) = if self.cfg.ffn_use_gelu {
                let k = 0.7978845608f32;
                let cv = k * (gv + 0.044715 * gv * gv * gv);
                let tv = cv.tanh();
                let dc = k * (1.0 + 3.0 * 0.044715 * gv * gv);
                (0.5 * gv * (1.0 + tv), 0.5 * (1.0 + tv) + 0.5 * gv * (1.0 - tv * tv) * dc)
            } else {
                let sig = 1.0 / (1.0 + (-gv).exp());
                (gv * sig, sig * (1.0 + gv * (1.0 - sig)))
            };
            dg[i] = dh[i] * u[i] * dact;
            du[i] = dh[i] * act;
        }
        (dg, du)
    }

    /// 64-Negative Importance-Sampled Contrastive Partition-Remainder KL
    /// (`Top-32` teacher + up to `64` distinct tail negatives with exact `ln(n_tail / M)` correction).
    /// Returns `(kl_loss, dh_norm, top1_match)`.
    fn subspace_kl_and_grad(&self, h_norm: &[f32], sample: &FrmtSample, weight: f32) -> (f32, Vec<f32>, bool) {
        let d = self.cfg.n_embd;
        let lscale = if self.cfg.logit_scale > 0.0 { self.cfg.logit_scale } else { 1.0 };
        let cap = self.cfg.final_logit_softcap;
        let n_tail = self.vocab_size.saturating_sub(FRMT_TOP_K);
        let exact_tail = (sample.flags & crate::auto_mtp_daemon::FRMT_FLAG_NO_TAIL) == 0
            && sample.tail_lse.is_finite()
            && sample.tail_lse > -1.0e8;
        let eff_tail_lse = if n_tail == 0 {
            None
        } else if exact_tail {
            Some(sample.tail_lse)
        } else {
            estimate_no_tail_lse(&sample.top32_logits, n_tail)
        };
        let has_tail = eff_tail_lse.is_some();

        let mut rows = vec![0.0f32; FRMT_TOP_K * d];
        let mut s_logits = [0.0f32; FRMT_TOP_K];
        let mut s_scales = [lscale; FRMT_TOP_K];
        for k in 0..FRMT_TOP_K {
            let r = &mut rows[k * d..(k + 1) * d];
            self.out_row(sample.top32_ids[k], r);
            let mut dot = 0.0f32;
            for j in 0..d {
                dot += r[j] * h_norm[j];
            }
            let z = dot * lscale;
            if cap > 0.0 {
                let t = (z / cap).tanh();
                s_logits[k] = t * cap;
                s_scales[k] = lscale * (1.0 - t * t);
            } else {
                s_logits[k] = z;
            }
        }

        let mut neg_ids: Vec<u32> = Vec::new();
        if has_tail {
            let m_neg = n_tail.min(64);
            neg_ids.reserve(m_neg);
            let in_top = |id: u32| sample.top32_ids.iter().any(|&t| t == id);
            if n_tail <= 64 {
                for vid in 0..self.vocab_size {
                    let id = vid as u32;
                    if !in_top(id) {
                        neg_ids.push(id);
                    }
                }
            } else {
                let mut rng = ((sample.seq_id as u64) << 32) ^ (sample.pos as u64) ^ 0x9e37_79b9_7f4a_7c15u64;
                let next_u64 = |st: &mut u64| -> u64 {
                    *st ^= *st << 13;
                    *st ^= *st >> 7;
                    *st ^= *st << 17;
                    *st
                };
                if !self.neg_pool.is_empty() {
                    let pool_target = m_neg.min(32);
                    for _ in 0..(pool_target * 4) {
                        if neg_ids.len() >= pool_target {
                            break;
                        }
                        let cand = self.neg_pool[(next_u64(&mut rng) as usize) % self.neg_pool.len()];
                        if !in_top(cand) && !neg_ids.contains(&cand) {
                            neg_ids.push(cand);
                        }
                    }
                }
                for _ in 0..(m_neg * 8) {
                    if neg_ids.len() >= m_neg {
                        break;
                    }
                    let cand = (next_u64(&mut rng) as usize % self.vocab_size) as u32;
                    if !in_top(cand) && !neg_ids.contains(&cand) {
                        neg_ids.push(cand);
                    }
                }
            }
        }
        let m_neg = neg_ids.len();
        let use_neg = m_neg > 0;
        let ln_w = if use_neg { ((n_tail as f64) / (m_neg as f64)).ln() } else { 0.0 };
        let mut neg_rows = vec![0.0f32; m_neg * d];
        let mut s_neg = vec![0.0f32; m_neg];
        let mut sc_neg = vec![lscale; m_neg];
        let mut max_neg_s = f32::NEG_INFINITY;
        for m in 0..m_neg {
            let r = &mut neg_rows[m * d..(m + 1) * d];
            self.out_row(neg_ids[m], r);
            let mut dot = 0.0f32;
            for j in 0..d {
                dot += r[j] * h_norm[j];
            }
            let z = dot * lscale;
            if cap > 0.0 {
                let t = (z / cap).tanh();
                s_neg[m] = t * cap;
                sc_neg[m] = lscale * (1.0 - t * t);
            } else {
                s_neg[m] = z;
            }
            if s_neg[m] > max_neg_s {
                max_neg_s = s_neg[m];
            }
        }

        let tail_lse_val = eff_tail_lse.unwrap_or(-1.0e9) as f64;
        let mut t_max = if use_neg { tail_lse_val } else { f64::NEG_INFINITY };
        for &v in &sample.top32_logits {
            if (v as f64) > t_max {
                t_max = v as f64;
            }
        }
        let mut p = [0.0f64; FRMT_TOP_K];
        let mut t_sum = 0.0f64;
        for k in 0..FRMT_TOP_K {
            p[k] = ((sample.top32_logits[k] as f64) - t_max).exp();
            t_sum += p[k];
        }
        let p_tail_raw = if use_neg { (tail_lse_val - t_max).exp() } else { 0.0 };
        t_sum += p_tail_raw;
        let inv_t = 1.0 / t_sum.max(1e-30);
        for v in &mut p {
            *v *= inv_t;
        }
        let p_tail = p_tail_raw * inv_t;
        let p_neg = if use_neg { p_tail / (m_neg as f64) } else { 0.0 };

        let mut s_max = s_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        for &sn in &s_neg {
            let sw = (sn as f64) + ln_w;
            if sw > s_max {
                s_max = sw;
            }
        }
        let mut q = [0.0f64; FRMT_TOP_K];
        let mut s_sum = 0.0f64;
        for k in 0..FRMT_TOP_K {
            q[k] = ((s_logits[k] as f64) - s_max).exp();
            s_sum += q[k];
        }
        let mut q_neg = vec![0.0f64; m_neg];
        for m in 0..m_neg {
            let qv = (((s_neg[m] as f64) + ln_w) - s_max).exp();
            q_neg[m] = qv;
            s_sum += qv;
        }
        let inv_s = 1.0 / s_sum.max(1e-30);
        for v in &mut q {
            *v *= inv_s;
        }
        let mut q_tail_sum = 0.0f64;
        for v in &mut q_neg {
            *v *= inv_s;
            q_tail_sum += *v;
        }

        let mut kl = 0.0f64;
        let mut best_k = 0usize;
        let mut best_s = f32::NEG_INFINITY;
        let mut dh_norm = vec![0.0f32; d];
        for k in 0..FRMT_TOP_K {
            if s_logits[k] > best_s {
                best_s = s_logits[k];
                best_k = k;
            }
            if p[k] > 1e-18 {
                kl += p[k] * (p[k].ln() - q[k].max(1e-18).ln());
            }
            let dz = ((q[k] - p[k]) as f32) * s_scales[k] * weight;
            let r = &rows[k * d..(k + 1) * d];
            for j in 0..d {
                dh_norm[j] += dz * r[j];
            }
        }
        if use_neg {
            if p_tail > 1e-18 {
                kl += p_tail * (p_tail.ln() - q_tail_sum.max(1e-18).ln());
            }
            for m in 0..m_neg {
                let dz = ((q_neg[m] - p_neg) as f32) * sc_neg[m] * weight;
                let r = &neg_rows[m * d..(m + 1) * d];
                for j in 0..d {
                    dh_norm[j] += dz * r[j];
                }
            }
        }
        let top1_match = (sample.top32_ids[best_k] == sample.target_tok) && (!use_neg || best_s > max_neg_s);
        (kl as f32, dh_norm, top1_match)
    }

    fn smooth_l1_and_grad(pred: &[f32], target: &[f32], weight: f32) -> (f32, Vec<f32>) {
        let d = pred.len().max(1);
        let inv_d = weight / (d as f32);
        let mut loss = 0.0f32;
        let mut grad = vec![0.0f32; pred.len()];
        for i in 0..pred.len() {
            let diff = pred[i] - target[i];
            let ad = diff.abs();
            if ad < 1.0 {
                loss += 0.5 * diff * diff;
                grad[i] = diff * inv_d;
            } else {
                loss += ad - 0.5;
                grad[i] = diff.signum() * inv_d;
            }
        }
        (loss / (d as f32), grad)
    }

    /// EAGLE scale-invariant Cosine + SmoothL1 feature alignment loss (`w_cos * (1 - cos(x2, tap2)) + w_l1 * SmoothL1`).
    /// Directly aligns the pre-`head_norm` direction of `x2` with the base trunk's next-step final hidden state,
    /// preventing large-magnitude outlier channels from dominating `SmoothL1` while `head_norm` projects onto the unit sphere.
    fn eagle_feature_loss_and_grad(pred: &[f32], target: &[f32], w_cos: f32, w_l1: f32) -> (f32, Vec<f32>) {
        let (l1_loss, mut grad) = Self::smooth_l1_and_grad(pred, target, w_l1);
        let n = pred.len().min(target.len());
        if n == 0 || w_cos == 0.0 {
            return (l1_loss, grad);
        }
        let mut nx2 = 0.0f64;
        let mut nt2 = 0.0f64;
        let mut dot = 0.0f64;
        for i in 0..n {
            let px = pred[i] as f64;
            let tx = target[i] as f64;
            nx2 += px * px;
            nt2 += tx * tx;
            dot += px * tx;
        }
        let nx = nx2.sqrt();
        let nt = nt2.sqrt();
        if nx < 1e-8 || nt < 1e-8 {
            return (l1_loss, grad);
        }
        let cos = (dot / (nx * nt)).clamp(-1.0, 1.0);
        let cos_loss = (1.0 - cos) as f32;
        let inv_nx = (1.0 / nx) as f32;
        let inv_nt = (1.0 / nt) as f32;
        let cos_f = cos as f32;
        let sc = w_cos * inv_nx;
        for i in 0..n {
            let x_hat = pred[i] * inv_nx;
            let t_hat = target[i] * inv_nt;
            grad[i] += sc * (cos_f * x_hat - t_hat);
        }
        (w_cos * cos_loss + w_l1 * l1_loss, grad)
    }

    /// Parallelized, batch-deduplicated GPU/CPU 64-Negative Contrastive Subspace KL + Focal Top-1 Hard-Negative Margin loss.
    /// Collapses `16 * 96 = 1,536` single-threaded `output.weight` row dequantizations + scalar dot products per step
    /// into ONE deduplicated vocab union `U` (`|U| ≈ 220..580`), parallel row dequantization across threads, and
    /// 2 GPU FP16 GEMM launches (`amtp_f16_gemm_nt_k` + `amtp_f16_gemm_nn_k`)!
    #[allow(clippy::too_many_arguments)]
    fn subspace_kl_batch(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        h_norms: &[&[f32]],
        samples: &[FrmtSample],
        sample_indices: &[usize],
        weight: f32,
        margin_weight: f32,
    ) -> (f32, Vec<Vec<f32>>, usize) {
        let nb = sample_indices.len().min(h_norms.len());
        if nb == 0 {
            return (0.0, Vec::new(), 0);
        }
        let d = self.cfg.n_embd;
        if nb == 1 || d < 32 {
            let mut kl_sum = 0.0f32;
            let mut hits = 0usize;
            let mut dhs = Vec::with_capacity(nb);
            for i in 0..nb {
                let (kl, dh, hit) = self.subspace_kl_and_grad(h_norms[i], &samples[sample_indices[i]], weight);
                kl_sum += kl;
                if hit {
                    hits += 1;
                }
                dhs.push(dh);
            }
            return (kl_sum, dhs, hits);
        }

        let lscale = if self.cfg.logit_scale > 0.0 { self.cfg.logit_scale } else { 1.0 };
        let cap = self.cfg.final_logit_softcap;
        let n_tail = self.vocab_size.saturating_sub(FRMT_TOP_K);

        // Shared deterministic candidate negative pool (`112` candidates so every sample gets up to `64` tail negatives
        // not colliding with its own `top32_ids`, while sharing 90%+ of negative row dequantizations across the batch!).
        let mut shared_neg_cands: Vec<u32> = Vec::new();
        if n_tail > 0 {
            if n_tail <= 64 {
                for vid in 0..self.vocab_size {
                    shared_neg_cands.push(vid as u32);
                }
            } else {
                let s0 = &samples[sample_indices[0]];
                let mut rng = ((s0.seq_id as u64) << 32)
                    ^ (s0.pos as u64)
                    ^ ((sample_indices.len() as u64).wrapping_mul(0x517c_c1b7_2722_0a95))
                    ^ 0x9e37_79b9_7f4a_7c15u64;
                let next_u64 = |st: &mut u64| -> u64 {
                    *st ^= *st << 13;
                    *st ^= *st >> 7;
                    *st ^= *st << 17;
                    *st
                };
                let target_pool = 112usize.min(self.vocab_size);
                shared_neg_cands.reserve(target_pool);
                if !self.neg_pool.is_empty() {
                    let p_take = (target_pool / 2).min(self.neg_pool.len());
                    for _ in 0..(p_take * 4) {
                        if shared_neg_cands.len() >= p_take {
                            break;
                        }
                        let cand = self.neg_pool[(next_u64(&mut rng) as usize) % self.neg_pool.len()];
                        if !shared_neg_cands.contains(&cand) {
                            shared_neg_cands.push(cand);
                        }
                    }
                }
                for _ in 0..(target_pool * 8) {
                    if shared_neg_cands.len() >= target_pool {
                        break;
                    }
                    let cand = (next_u64(&mut rng) as usize % self.vocab_size) as u32;
                    if !shared_neg_cands.contains(&cand) {
                        shared_neg_cands.push(cand);
                    }
                }
            }
        }

        let mut per_eff_tail: Vec<Option<f32>> = Vec::with_capacity(nb);
        let mut per_neg_ids: Vec<Vec<u32>> = Vec::with_capacity(nb);
        let mut union_ids: Vec<u32> = Vec::with_capacity(nb * FRMT_TOP_K + shared_neg_cands.len());

        for i in 0..nb {
            let sample = &samples[sample_indices[i]];
            let exact_tail = (sample.flags & crate::auto_mtp_daemon::FRMT_FLAG_NO_TAIL) == 0
                && sample.tail_lse.is_finite()
                && sample.tail_lse > -1.0e8;
            let eff_tail = if n_tail == 0 {
                None
            } else if exact_tail {
                Some(sample.tail_lse)
            } else {
                estimate_no_tail_lse(&sample.top32_logits, n_tail)
            };
            per_eff_tail.push(eff_tail);
            for &tid in &sample.top32_ids {
                union_ids.push(tid.min(self.vocab_size.saturating_sub(1) as u32));
            }
            let mut negs = Vec::new();
            if eff_tail.is_some() {
                let m_neg = n_tail.min(64);
                negs.reserve(m_neg);
                for &cand in &shared_neg_cands {
                    if negs.len() >= m_neg {
                        break;
                    }
                    if !sample.top32_ids.contains(&cand) {
                        negs.push(cand);
                        union_ids.push(cand);
                    }
                }
            }
            per_neg_ids.push(negs);
        }

        union_ids.sort_unstable();
        union_ids.dedup();
        let u_cnt = union_ids.len();
        if u_cnt == 0 {
            return (0.0, vec![vec![0.0f32; d]; nb], 0);
        }

        // Crossover guard (`u_cnt * d <= k.buf_elems * 2`, ~1.96 MiB at Glimmer d=6656):
        // above ~148 unique rows, uploading a 4..8 MiB pageable `Vec<u16>` via `raw_h2d_async`
        // twice per step incurs OS page-pinning staging overhead exceeding multi-threaded L3 `mat_fwd_cpu`.
        let want_gpu = self.use_gpu
            && dev.is_some()
            && self
                .gpu_k
                .as_ref()
                .map(|k| nb * d <= k.buf_elems && nb * u_cnt <= k.buf_elems && u_cnt * d <= k.buf_elems * 2)
                .unwrap_or(false);

        // Memoized + parallel dequantization of the `|U|` unique rows of `output.weight`!
        // Across a 16-step..128-step `train_loop`, >90% of `top32` + shared negative rows repeat.
        let mut w_u_f32 = if want_gpu { Vec::new() } else { vec![0.0f32; u_cnt * d] };
        let mut w_u_f16 = if want_gpu { vec![0u16; u_cnt * d] } else { Vec::new() };
        if let Some(ti) = self.base_gguf.tensors.get(&self.out_tensor_name) {
            let cols = ti.cols();
            let max_row = ti.rows().saturating_sub(1);
            let rb = ti.qtype.row_bytes(cols);
            let raw = self.base_gguf.tensor_bytes(ti);
            let n_copy = cols.min(d);
            let qt = ti.qtype;
            if want_gpu {
                let mut miss_ids: Vec<u32> = union_ids
                    .iter()
                    .copied()
                    .filter(|id| !self.out_f16_cache.contains_key(id))
                    .collect();
                miss_ids.dedup();
                if !miss_ids.is_empty() {
                    let m_cnt = miss_ids.len();
                    let n_thr = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1)
                        .min(8)
                        .min(m_cnt.max(1));
                    let mut miss_buf = vec![0u16; m_cnt * d];
                    let chunk_u = m_cnt.div_ceil(n_thr);
                    std::thread::scope(|sc| {
                        for (ci, out_chunk) in miss_buf.chunks_mut(chunk_u * d).enumerate() {
                            let u0 = ci * chunk_u;
                            let uids = &miss_ids[u0..(u0 + out_chunk.len() / d)];
                            sc.spawn(move || {
                                let mut tmp = vec![0.0f32; d];
                                for (off, &tok_id) in uids.iter().enumerate() {
                                    tmp.fill(0.0);
                                    let r_idx = (tok_id as usize).min(max_row);
                                    dequantize_row(qt, &raw[r_idx * rb..(r_idx + 1) * rb], &mut tmp[..n_copy]);
                                    let dst = &mut out_chunk[off * d..(off + 1) * d];
                                    for j in 0..d {
                                        dst[j] = f32_to_f16(tmp[j]);
                                    }
                                }
                            });
                        }
                    });
                    for (mi, &tok_id) in miss_ids.iter().enumerate() {
                        if self.out_f16_cache.len() < 4096 {
                            self.out_f16_cache.insert(tok_id, miss_buf[mi * d..(mi + 1) * d].to_vec());
                        }
                    }
                    for (ui, &tok_id) in union_ids.iter().enumerate() {
                        if let Some(cached) = self.out_f16_cache.get(&tok_id) {
                            w_u_f16[ui * d..(ui + 1) * d].copy_from_slice(cached);
                        } else if let Ok(mi) = miss_ids.binary_search(&tok_id) {
                            w_u_f16[ui * d..(ui + 1) * d].copy_from_slice(&miss_buf[mi * d..(mi + 1) * d]);
                        }
                    }
                } else {
                    for (ui, &tok_id) in union_ids.iter().enumerate() {
                        if let Some(cached) = self.out_f16_cache.get(&tok_id) {
                            w_u_f16[ui * d..(ui + 1) * d].copy_from_slice(cached);
                        }
                    }
                }
            } else {
                let mut miss_ids: Vec<u32> = union_ids
                    .iter()
                    .copied()
                    .filter(|id| !self.out_f32_cache.contains_key(id))
                    .collect();
                miss_ids.dedup();
                if !miss_ids.is_empty() {
                    let m_cnt = miss_ids.len();
                    let n_thr = std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(1)
                        .min(8)
                        .min(m_cnt.max(1));
                    let mut miss_buf = vec![0.0f32; m_cnt * d];
                    if n_thr <= 1 {
                        for (mi, &tok_id) in miss_ids.iter().enumerate() {
                            let r_idx = (tok_id as usize).min(max_row);
                            dequantize_row(qt, &raw[r_idx * rb..(r_idx + 1) * rb], &mut miss_buf[mi * d..mi * d + n_copy]);
                        }
                    } else {
                        let chunk_u = m_cnt.div_ceil(n_thr);
                        std::thread::scope(|sc| {
                            for (ci, out_chunk) in miss_buf.chunks_mut(chunk_u * d).enumerate() {
                                let u0 = ci * chunk_u;
                                let uids = &miss_ids[u0..(u0 + out_chunk.len() / d)];
                                sc.spawn(move || {
                                    for (off, &tok_id) in uids.iter().enumerate() {
                                        let r_idx = (tok_id as usize).min(max_row);
                                        dequantize_row(qt, &raw[r_idx * rb..(r_idx + 1) * rb], &mut out_chunk[off * d..off * d + n_copy]);
                                    }
                                });
                            }
                        });
                    }
                    for (mi, &tok_id) in miss_ids.iter().enumerate() {
                        if self.out_f32_cache.len() < 4096 {
                            self.out_f32_cache.insert(tok_id, miss_buf[mi * d..(mi + 1) * d].to_vec());
                        }
                    }
                    for (ui, &tok_id) in union_ids.iter().enumerate() {
                        if let Some(cached) = self.out_f32_cache.get(&tok_id) {
                            w_u_f32[ui * d..(ui + 1) * d].copy_from_slice(cached);
                        } else if let Ok(mi) = miss_ids.binary_search(&tok_id) {
                            w_u_f32[ui * d..(ui + 1) * d].copy_from_slice(&miss_buf[mi * d..(mi + 1) * d]);
                        }
                    }
                } else {
                    for (ui, &tok_id) in union_ids.iter().enumerate() {
                        if let Some(cached) = self.out_f32_cache.get(&tok_id) {
                            w_u_f32[ui * d..(ui + 1) * d].copy_from_slice(cached);
                        }
                    }
                }
            }
        }

        let mut h_flat = Vec::with_capacity(nb * d);
        for i in 0..nb {
            h_flat.extend_from_slice(&h_norms[i][..d]);
        }

        let mut used_gpu_subspace = false;
        let raw_dots: Vec<f32> = if want_gpu {
            if let (Some(d_gpu), Some(k)) = (dev, self.gpu_k.as_ref()) {
                if let Ok(s) = unsafe { k.subspace_logits_fwd(d_gpu, &h_flat, &w_u_f16, nb, u_cnt, d) } {
                    used_gpu_subspace = true;
                    s
                } else {
                    w_u_f32 = w_u_f16.iter().map(|&h| f16_to_f32(h)).collect();
                    mat_fwd_cpu(&h_flat, &w_u_f32, nb, u_cnt, d)
                }
            } else {
                w_u_f32 = w_u_f16.iter().map(|&h| f16_to_f32(h)).collect();
                mat_fwd_cpu(&h_flat, &w_u_f32, nb, u_cnt, d)
            }
        } else {
            mat_fwd_cpu(&h_flat, &w_u_f32, nb, u_cnt, d)
        };

        let mut dz_mat = vec![0.0f32; nb * u_cnt];
        let mut kl_sum = 0.0f32;
        let mut hits = 0usize;

        for i in 0..nb {
            let sample = &samples[sample_indices[i]];
            let row_dots = &raw_dots[i * u_cnt..(i + 1) * u_cnt];
            let row_dz = &mut dz_mat[i * u_cnt..(i + 1) * u_cnt];

            let mut top_u_idx = [0usize; FRMT_TOP_K];
            let mut s_logits = [0.0f32; FRMT_TOP_K];
            let mut s_scales = [lscale; FRMT_TOP_K];
            for k in 0..FRMT_TOP_K {
                let tid = sample.top32_ids[k].min(self.vocab_size.saturating_sub(1) as u32);
                let ui = union_ids.binary_search(&tid).unwrap_or(0);
                top_u_idx[k] = ui;
                let z = row_dots[ui] * lscale;
                if cap > 0.0 {
                    let t = (z / cap).tanh();
                    s_logits[k] = t * cap;
                    s_scales[k] = lscale * (1.0 - t * t);
                } else {
                    s_logits[k] = z;
                }
            }

            let negs = &per_neg_ids[i];
            let m_neg = negs.len();
            let use_neg = m_neg > 0;
            let ln_w = if use_neg { ((n_tail as f64) / (m_neg as f64)).ln() } else { 0.0 };
            let mut neg_u_idx = Vec::with_capacity(m_neg);
            let mut s_neg = Vec::with_capacity(m_neg);
            let mut sc_neg = Vec::with_capacity(m_neg);
            let mut max_neg_s = f32::NEG_INFINITY;
            let mut max_neg_pos = 0usize;
            for (m, &nid) in negs.iter().enumerate() {
                let ui = union_ids.binary_search(&nid).unwrap_or(0);
                neg_u_idx.push(ui);
                let z = row_dots[ui] * lscale;
                let (sv, scv) = if cap > 0.0 {
                    let t = (z / cap).tanh();
                    (t * cap, lscale * (1.0 - t * t))
                } else {
                    (z, lscale)
                };
                if sv > max_neg_s {
                    max_neg_s = sv;
                    max_neg_pos = m;
                }
                s_neg.push(sv);
                sc_neg.push(scv);
            }

            let tail_lse_val = per_eff_tail[i].unwrap_or(-1.0e9) as f64;
            let mut t_max = if use_neg { tail_lse_val } else { f64::NEG_INFINITY };
            for &v in &sample.top32_logits {
                if (v as f64) > t_max {
                    t_max = v as f64;
                }
            }
            let mut p = [0.0f64; FRMT_TOP_K];
            let mut t_sum = 0.0f64;
            for k in 0..FRMT_TOP_K {
                p[k] = ((sample.top32_logits[k] as f64) - t_max).exp();
                t_sum += p[k];
            }
            let p_tail_raw = if use_neg { (tail_lse_val - t_max).exp() } else { 0.0 };
            t_sum += p_tail_raw;
            let inv_t = 1.0 / t_sum.max(1e-30);
            for v in &mut p {
                *v *= inv_t;
            }
            let p_tail = p_tail_raw * inv_t;
            let p_neg = if use_neg { p_tail / (m_neg as f64) } else { 0.0 };

            let mut s_max = s_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            for &sn in &s_neg {
                let sw = (sn as f64) + ln_w;
                if sw > s_max {
                    s_max = sw;
                }
            }
            let mut q = [0.0f64; FRMT_TOP_K];
            let mut s_sum = 0.0f64;
            for k in 0..FRMT_TOP_K {
                q[k] = ((s_logits[k] as f64) - s_max).exp();
                s_sum += q[k];
            }
            let mut q_neg = vec![0.0f64; m_neg];
            for m in 0..m_neg {
                let qv = (((s_neg[m] as f64) + ln_w) - s_max).exp();
                q_neg[m] = qv;
                s_sum += qv;
            }
            let inv_s = 1.0 / s_sum.max(1e-30);
            for v in &mut q {
                *v *= inv_s;
            }
            let mut q_tail_sum = 0.0f64;
            for v in &mut q_neg {
                *v *= inv_s;
                q_tail_sum += *v;
            }

            let mut kl = 0.0f64;
            let mut best_k = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for k in 0..FRMT_TOP_K {
                if s_logits[k] > best_s {
                    best_s = s_logits[k];
                    best_k = k;
                }
                if p[k] > 1e-18 {
                    kl += p[k] * (p[k].ln() - q[k].max(1e-18).ln());
                }
                row_dz[top_u_idx[k]] += ((q[k] - p[k]) as f32) * s_scales[k] * weight;
            }
            if use_neg {
                if p_tail > 1e-18 {
                    kl += p_tail * (p_tail.ln() - q_tail_sum.max(1e-18).ln());
                }
                for m in 0..m_neg {
                    row_dz[neg_u_idx[m]] += ((q_neg[m] - p_neg) as f32) * sc_neg[m] * weight;
                }
            }

            // Focal Top-1 Hard-Negative Margin Hinge (`margin_target = 0.65`) on confident teacher tokens:
            // directly maximizes greedy speculative verification hit rate (`accept_rate`) and `d1_margin`!
            if margin_weight > 0.0 {
                if let Some(t_k) = sample.top32_ids.iter().position(|&id| id == sample.target_tok) {
                    if p[t_k] >= 0.40 {
                        let s_tgt = s_logits[t_k];
                        let mut rival_s = f32::NEG_INFINITY;
                        let mut rival_ui = 0usize;
                        let mut rival_sc = lscale;
                        for k in 0..FRMT_TOP_K {
                            if k != t_k && sample.top32_ids[k] != sample.target_tok && s_logits[k] > rival_s {
                                rival_s = s_logits[k];
                                rival_ui = top_u_idx[k];
                                rival_sc = s_scales[k];
                            }
                        }
                        if use_neg && max_neg_s > rival_s {
                            rival_s = max_neg_s;
                            rival_ui = neg_u_idx[max_neg_pos];
                            rival_sc = sc_neg[max_neg_pos];
                        }
                        if rival_s.is_finite() && (s_tgt - rival_s) < 0.65 {
                            let mw = margin_weight * (p[t_k] as f32) * weight;
                            row_dz[top_u_idx[t_k]] -= mw * s_scales[t_k];
                            row_dz[rival_ui] += mw * rival_sc;
                        }
                    }
                }
            }

            kl_sum += kl as f32;
            if (sample.top32_ids[best_k] == sample.target_tok) && (!use_neg || best_s > max_neg_s) {
                hits += 1;
            }
        }

        let dh_flat: Vec<f32> = if used_gpu_subspace {
            if let (Some(d_gpu), Some(k)) = (dev, self.gpu_k.as_ref()) {
                unsafe { k.subspace_grad_bwd(d_gpu, &dz_mat, nb, u_cnt, d) }.unwrap_or_else(|_| {
                    let w_tmp: Vec<f32> = w_u_f16.iter().map(|&h| f16_to_f32(h)).collect();
                    let mut dummy_dw = Vec::new();
                    Self::mat_bwd_dx_only_cpu(&dz_mat, &w_tmp, nb, u_cnt, d)
                        .unwrap_or_else(|| mat_bwd_cpu(&h_flat, &dz_mat, &w_tmp, &mut dummy_dw, 0, 0, 0))
                })
            } else {
                Vec::new()
            }
        } else {
            Self::mat_bwd_dx_only_cpu(&dz_mat, &w_u_f32, nb, u_cnt, d).unwrap_or_default()
        };

        let mut dh_rows = Vec::with_capacity(nb);
        for i in 0..nb {
            dh_rows.push(dh_flat[i * d..(i + 1) * d].to_vec());
        }
        (kl_sum, dh_rows, hits)
    }

    /// Fast `dH [m, k] = dZ [m, n] * W [n, k]` without computing `dW` (frozen `output.weight` rows).
    fn mat_bwd_dx_only_cpu(dz: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Option<Vec<f32>> {
        if m == 0 || n == 0 || k == 0 {
            return Some(vec![0.0f32; m * k]);
        }
        let mut dx = vec![0.0f32; m * k];
        let n_thr = trainer_threads(m * n * k * 4);
        if n_thr <= 1 || m == 1 {
            for r in 0..m {
                let dzr = &dz[r * n..(r + 1) * n];
                let dxr = &mut dx[r * k..(r + 1) * k];
                for c in 0..n {
                    let g = dzr[c];
                    if g == 0.0 {
                        continue;
                    }
                    let wr = &w[c * k..(c + 1) * k];
                    for j in 0..k {
                        dxr[j] += g * wr[j];
                    }
                }
            }
            return Some(dx);
        }
        let rows_per = m.div_ceil(n_thr);
        std::thread::scope(|sc| {
            for (ci, dx_chunk) in dx.chunks_mut(rows_per * k).enumerate() {
                let r0 = ci * rows_per;
                sc.spawn(move || {
                    for (off, dxr) in dx_chunk.chunks_mut(k).enumerate() {
                        let r = r0 + off;
                        let dzr = &dz[r * n..(r + 1) * n];
                        for c in 0..n {
                            let g = dzr[c];
                            if g == 0.0 {
                                continue;
                            }
                            let wr = &w[c * k..(c + 1) * k];
                            for j in 0..k {
                                dxr[j] += g * wr[j];
                            }
                        }
                    }
                });
            }
        });
        Some(dx)
    }

    #[allow(dead_code)]
    pub fn eval_samples(&mut self, dev: Option<&dyn StreamGpuDevice>, samples: &[FrmtSample]) -> (f32, f32) {
        self.eval_samples_in_context(dev, samples, 0, samples.len())
    }

    pub fn eval_samples_in_context(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        all_samples: &[FrmtSample],
        start: usize,
        end: usize,
    ) -> (f32, f32) {
        if start >= end || end > all_samples.len() {
            return (0.0, 0.0);
        }
        let d = self.cfg.n_embd;
        let eval_indices: Vec<usize> = (start..end).collect();
        let prefix_kvs = self.compute_batch_prefix_kv(dev, all_samples, &eval_indices);
        let mut inputs: Vec<BlockInput> = Vec::with_capacity(end - start);
        for (&idx, (k_hist, v_hist)) in eval_indices.iter().zip(prefix_kvs.into_iter()) {
            let cur_tok = all_samples[idx].cur_tok;
            let emb = self.cached_embed_vec(cur_tok);
            let s = &all_samples[idx];
            inputs.push(BlockInput {
                taps: [
                    s.taps_f32[..d].to_vec(),
                    s.taps_f32[d..2 * d].to_vec(),
                    s.taps_f32[2 * d..3 * d].to_vec(),
                ],
                emb,
                pos: s.pos as usize,
                k_hist,
                v_hist,
            });
        }
        let caches = self.forward_blocks(dev, &inputs);
        let mut kl_sum = 0.0f32;
        let mut hits = 0usize;
        for (a, b) in chunk_ranges(eval_indices.len(), self.micro_batch) {
            let h_refs: Vec<&[f32]> = caches[a..b].iter().map(|c| c.h_norm.as_slice()).collect();
            let (kl_c, _, hit_c) = self.subspace_kl_batch(dev, &h_refs, all_samples, &eval_indices[a..b], 1.0, 0.0);
            kl_sum += kl_c;
            hits += hit_c;
        }
        let n = (end - start) as f32;
        (kl_sum / n, hits as f32 / n)
    }

    /// Run 1 optimizer step over `batch` samples (with causal SWA prefix KV and automatic
    /// 2-step rollout whenever `next_sample` shares `(seq_id, pos+1)`).
    /// Forward/backward are stage-wise batched over the whole batch
    /// (micro-batch chunked); the optimizer update is GPU-resident when
    /// available, else the original grad-D2H + CPU AdamW + FP16-H2D path.
    pub fn train_one_step(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        samples: &[FrmtSample],
        batch_indices: &[usize],
        lr: f32,
        warmup_eh_steps: usize,
        rollout_gamma: f32,
        l2_anchor: f32,
    ) -> (f32, f32) {
        if batch_indices.is_empty() {
            // No samples: no grad, no optimizer step (an empty batch must
            // not decay weights through the L2 anchor alone).
            return (0.0, 0.0);
        }
        let d = self.cfg.n_embd;
        let in_warmup = (self.step_count + 1) <= warmup_eh_steps;
        if self.use_gpu {
            if let Some(d_gpu) = dev {
                self.zero_gpu_grads(d_gpu, in_warmup);
            }
        }
        let inv_b = 1.0 / batch_indices.len() as f32;
        let nb = batch_indices.len();

        // ---- Step-1 forward (batched) ----
        let prefix_kvs = self.compute_batch_prefix_kv(dev, samples, batch_indices);
        let mut inputs1: Vec<BlockInput> = Vec::with_capacity(nb);
        for (&idx, (k_hist, v_hist)) in batch_indices.iter().zip(prefix_kvs.into_iter()) {
            let cur_tok = samples[idx].cur_tok;
            let emb = self.cached_embed_vec(cur_tok);
            let s1 = &samples[idx];
            inputs1.push(BlockInput {
                taps: [
                    s1.taps_f32[..d].to_vec(),
                    s1.taps_f32[d..2 * d].to_vec(),
                    s1.taps_f32[2 * d..3 * d].to_vec(),
                ],
                emb,
                pos: s1.pos as usize,
                k_hist,
                v_hist,
            });
        }
        let c1s = self.forward_blocks(dev, &inputs1);
        let mut kl_sum = 0.0f32;
        let mut hits = 0usize;
        let mut dh1_rows: Vec<Vec<f32>> = Vec::with_capacity(nb);
        for (a, b) in chunk_ranges(nb, self.micro_batch) {
            let h_refs: Vec<&[f32]> = c1s[a..b].iter().map(|c| c.h_norm.as_slice()).collect();
            let (kl_c, mut dh_c, hit_c) = self.subspace_kl_batch(dev, &h_refs, samples, &batch_indices[a..b], inv_b, 0.25);
            kl_sum += kl_c;
            hits += hit_c;
            dh1_rows.append(&mut dh_c);
        }
        let mut dx2_feat_rows: Vec<Vec<f32>> = Vec::with_capacity(nb);
        let mut rollout_of: Vec<Option<usize>> = Vec::with_capacity(nb);
        for (bi, &idx) in batch_indices.iter().enumerate() {
            let s1 = &samples[idx];
            let next_opt = samples.get(idx + 1).filter(|s2| s2.seq_id == s1.seq_id && s2.pos == s1.pos + 1);
            match next_opt {
                Some(s2) => {
                    let (_fl, dx2_feat) = Self::eagle_feature_loss_and_grad(
                        &c1s[bi].x2,
                        &s2.taps_f32[2 * d..3 * d],
                        0.25 * inv_b,
                        0.10 * inv_b,
                    );
                    dx2_feat_rows.push(dx2_feat);
                    rollout_of.push(Some(idx + 1));
                }
                None => {
                    dx2_feat_rows.push(vec![0.0f32; d]);
                    rollout_of.push(None);
                }
            }
        }

        // ---- Rollout step-2 forward/backward (batched over subset when `rollout_gamma > 0`) ----
        let mut dk_extra_rows: Vec<Option<Vec<f32>>> = vec![None; nb];
        let mut dv_extra_rows: Vec<Option<Vec<f32>>> = vec![None; nb];
        let roll_bis: Vec<usize> = if rollout_gamma > 1e-6 {
            (0..nb).filter(|&bi| rollout_of[bi].is_some()).collect()
        } else {
            Vec::new()
        };
        if !roll_bis.is_empty() {
            let mut inputs2: Vec<BlockInput> = Vec::with_capacity(roll_bis.len());
            let mut roll_s2_indices: Vec<usize> = Vec::with_capacity(roll_bis.len());
            for &bi in &roll_bis {
                let idx = batch_indices[bi];
                roll_s2_indices.push(idx + 1);
                let tgt_tok = samples[idx].target_tok;
                let emb2 = self.cached_embed_vec(tgt_tok);
                let s1 = &samples[idx];
                let s2 = &samples[idx + 1];
                let mut k_hist = inputs1[bi].k_hist.clone();
                let mut v_hist = inputs1[bi].v_hist.clone();
                k_hist.push(c1s[bi].k_roped.clone());
                v_hist.push(c1s[bi].v_normed.clone());
                inputs2.push(BlockInput {
                    taps: [
                        s1.taps_f32[..d].to_vec(),
                        s1.taps_f32[d..2 * d].to_vec(),
                        c1s[bi].x2.clone(),
                    ],
                    emb: emb2,
                    pos: s2.pos as usize,
                    k_hist,
                    v_hist,
                });
            }
            let c2s = self.forward_blocks(dev, &inputs2);
            let mut dh2_rows: Vec<Vec<f32>> = Vec::with_capacity(roll_bis.len());
            for (a, b) in chunk_ranges(roll_s2_indices.len(), self.micro_batch) {
                let h_refs: Vec<&[f32]> = c2s[a..b].iter().map(|c| c.h_norm.as_slice()).collect();
                let (_, mut dh_c, _) = self.subspace_kl_batch(
                    dev,
                    &h_refs,
                    samples,
                    &roll_s2_indices[a..b],
                    rollout_gamma * inv_b,
                    0.15,
                );
                dh2_rows.append(&mut dh_c);
            }
            let zero_rows: Vec<Vec<f32>> = vec![vec![0.0f32; d]; roll_bis.len()];
            let none_rows: Vec<Option<Vec<f32>>> = vec![None; roll_bis.len()];
            let res2 = self.backward_blocks(
                dev, &c2s, &dh2_rows, &zero_rows, &none_rows, &none_rows, &inputs2, in_warmup,
            );
            let kv_dim = self.cfg.kv_dim();
            for (ri, &bi) in roll_bis.iter().enumerate() {
                let (dtap2_from_k2, dk_prev, dv_prev) = &res2[ri];
                for j in 0..d {
                    dx2_feat_rows[bi][j] += dtap2_from_k2[j];
                }
                dk_extra_rows[bi] = dk_prev
                    .as_ref()
                    .filter(|v| v.len() >= kv_dim)
                    .map(|v| v[v.len() - kv_dim..].to_vec());
                dv_extra_rows[bi] = dv_prev
                    .as_ref()
                    .filter(|v| v.len() >= kv_dim)
                    .map(|v| v[v.len() - kv_dim..].to_vec());
            }
        }

        // ---- Step-1 backward (batched) ----
        let _ = self.backward_blocks(
            dev, &c1s, &dh1_rows, &dx2_feat_rows, &dk_extra_rows, &dv_extra_rows, &inputs1, in_warmup,
        );

        // ---- Optimizer update ----
        if self.gpu_adamw && dev.is_none() {
            // Grads and master weights live on the GPU; a CPU update here
            // would run on stale host state and diverge. Skip the update
            // (grads are re-zeroed next step) rather than corrupt weights.
            eprintln!("auto-mtp trainer: GPU-resident AdamW active but no device handle; skipping optimizer step");
            // Host-accumulated (streaming) grads must not leak into the
            // next step; device grads are re-zeroed at step start.
            for pi in self.gpu_linear_param_indices() {
                if self.params[pi].d_dw_f32.is_null() {
                    self.params[pi].g.fill(0.0);
                }
            }
            return (kl_sum * inv_b, hits as f32 * inv_b);
        }
        self.step_count += 1;
        let step_n = self.step_count;
        let linear_idxs = self.gpu_linear_param_indices();
        if self.gpu_adamw {
            if let (Some(d_gpu), Some(k)) = (dev, self.gpu_k.as_ref()) {
                // Non-resident params (norms + linear params that did not
                // fit the resident budget): grads come back to host and
                // the CPU optimizer updates them, exactly as before.
                let non_resident_linear: Vec<usize> = linear_idxs
                    .iter()
                    .copied()
                    .filter(|&pi| !self.params[pi].gpu_resident())
                    .collect();
                if !non_resident_linear.is_empty() {
                    d_gpu.set_device_active();
                    for &pi in &non_resident_linear {
                        let p = &mut self.params[pi];
                        if (!in_warmup || p.is_eh_or_norm) && !p.d_dw_f32.is_null() {
                            unsafe {
                                let _ = d_gpu.raw_d2h_async(
                                    p.g.as_mut_ptr() as *mut _,
                                    p.d_dw_f32,
                                    p.w.len() * 4,
                                );
                            }
                        }
                    }
                    let _ = d_gpu.raw_stream_sync();
                }
                for (pi, p) in self.params.iter_mut().enumerate() {
                    if linear_idxs.contains(&pi) && p.gpu_resident() {
                        continue;
                    }
                    let freeze = in_warmup && !p.is_eh_or_norm;
                    let la = if freeze { 0.0 } else { l2_anchor };
                    let p_lr = lr * p.lr_mult;
                    p.apply_adamw(p_lr, 0.9, 0.95, 1e-8, la, step_n, freeze, self.use_gpu);
                }
                // Resident linear params: one kernel per parameter, no
                // grad D2H, no CPU AdamW, no FP16 H2D, single sync.
                // Non-resident linear mirrors are pushed back as before.
                d_gpu.set_device_active();
                for &pi in &linear_idxs {
                    let p = &self.params[pi];
                    let freeze = in_warmup && !p.is_eh_or_norm;
                    if freeze {
                        continue;
                    }
                    if p.gpu_resident() {
                        let p_lr = lr * p.lr_mult;
                        unsafe {
                            k.launch_adamw(d_gpu, p, p_lr, 0.9, 0.95, 1e-8, l2_anchor, step_n);
                        }
                    } else {
                        p.push_f16_async_only(d_gpu);
                    }
                }
                let _ = d_gpu.raw_stream_sync();
                self.resident_dirty = true;
                return (kl_sum * inv_b, hits as f32 * inv_b);
            }
        }
        if self.use_gpu {
            if let Some(d_gpu) = dev {
                self.sync_gpu_grads_to_host(d_gpu, in_warmup);
            }
        }
        // Serial over parameters; apply_adamw parallelizes over elements
        // internally (per-parameter parallelism left eh_proj as the
        // single-thread critical path).
        for p in &mut self.params {
            let freeze = in_warmup && !p.is_eh_or_norm;
            let la = if freeze { 0.0 } else { l2_anchor };
            let p_lr = lr * p.lr_mult;
            p.apply_adamw(p_lr, 0.9, 0.95, 1e-8, la, step_n, freeze, self.use_gpu);
        }
        if self.use_gpu {
            if let Some(d_gpu) = dev {
                d_gpu.set_device_active();
                for pi in self.gpu_linear_param_indices() {
                    if !in_warmup || self.params[pi].is_eh_or_norm {
                        self.params[pi].push_f16_async_only(d_gpu);
                    }
                }
                let _ = d_gpu.raw_stream_sync();
            }
        }
        (kl_sum * inv_b, hits as f32 * inv_b)
    }

    #[allow(dead_code)]
    pub fn zero_grads(&mut self) {
        for p in &mut self.params {
            p.g.fill(0.0);
        }
    }

    pub fn train_loop(
        &mut self,
        dev: Option<&dyn StreamGpuDevice>,
        samples: &[FrmtSample],
        steps: usize,
        batch_size: usize,
        lr: f32,
        warmup_eh_steps: usize,
        should_yield: &dyn Fn() -> bool,
    ) -> TrainMetrics {
        let t0 = Instant::now();
        if samples.is_empty() {
            return TrainMetrics {
                steps_done: 0,
                initial_kl: 0.0,
                final_kl: 0.0,
                val_kl: 0.0,
                tau_sim: 0.0,
                elapsed_s: 0.0,
                train_s: 0.0,
                eval_s: 0.0,
                preempted: false,
                used_gpu: self.use_gpu,
                gpu_adamw: self.gpu_adamw,
                q8_lora: self.q8_lora_active,
                trainable_params: self.trainable_param_count(),
                frozen_q8_bytes: self.frozen_q8_bytes(),
                micro_batch: self.micro_batch,
            };
        }
        self.set_neg_pool_from_samples(samples);
        let val_n = (samples.len() / 5).max(1).min(64);
        let tr_n = samples.len().saturating_sub(val_n).max(1);
        let val_start = samples.len() - val_n;
        let t_eval0 = Instant::now();
        let (init_kl, _) = self.eval_samples_in_context(dev, samples, val_start, samples.len());
        let mut eval_s = t_eval0.elapsed().as_secs_f64();
        let t_train = Instant::now();
        let mut last_kl = init_kl;
        let mut steps_done = 0usize;
        let mut preempted = false;
        let bs = batch_size.clamp(1, tr_n);
        let eff_warmup = warmup_eh_steps.min(steps / 6);
        // Priority-weighted 2-tournament sampling over `0..tr_n`: favors high-margin deterministic
        // teacher positions (`priority = top32[0] - top32[1]`) where greedy speculative decode wins most,
        // while keeping full support over the replay ring.
        let mut rng = 0x51a7_c0de_f00d_babeu64
            ^ (self.step_count as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ ((samples.len() as u64) << 17);
        if rng == 0 {
            rng = 0x2545_f491_4f6c_dd1d;
        }
        let short_budget = steps <= 32;
        let lr_boost = if short_budget && self.step_count < 32 { 1.45f32 } else { 1.0f32 };
        // Stage-1 d1 alignment before unrolling depth-2: while student KL is still above 2.5
        // (or during initial cold-start), focusing half the cycle on depth-1 avoids feeding
        // unaligned student d1 predictions into depth-2 and keeps step latency flat across cycles.
        let d1_focus_steps = if short_budget && (self.step_count < 32 || init_kl > 2.5) {
            (steps / 2).max(eff_warmup)
        } else if short_budget {
            (steps / 4).max(eff_warmup)
        } else {
            eff_warmup
        };
        let span_len = 4usize.min(bs).max(1);
        for step in 0..steps {
            if should_yield() {
                preempted = true;
                break;
            }
            let eff_lr = if step < eff_warmup {
                (lr * 2.5 * lr_boost).min(1.5e-3)
            } else {
                let p = (step - eff_warmup) as f32 / (steps.saturating_sub(eff_warmup).max(1) as f32);
                lr * lr_boost * (0.25 + 0.375 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let step_gamma = if step < d1_focus_steps { 0.0f32 } else { 0.7f32 };
            // Contiguous mini-span priority tournament sampling (4 spans x 4 consecutive tokens):
            // 16 independent random indices across a 4,347-sample ring shattered SWA prefix
            // deduplication (`unique_pidxs = 256` -> 16 GPU prefix chunks/step, +65 ms/step).
            // Sampling 4 priority-tournament anchor spans of length 4 shares 11/12 prefix positions
            // within each span, bounding `unique_pidxs <= 60` (`<= 4` GPU prefix chunks) at O(1)
            // regardless of replay ring size (`79 -> 100,000+`)!
            let mut bidx = Vec::with_capacity(bs);
            while bidx.len() < bs {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let c1 = (rng as usize) % tr_n;
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let c2 = (rng as usize) % tr_n;
                let anchor = if (rng & 3) != 0 && samples[c2].priority > samples[c1].priority {
                    c2
                } else {
                    c1
                };
                bidx.push(anchor);
                let base_seq = samples[anchor].seq_id;
                let base_pos = samples[anchor].pos;
                for off in 1..span_len {
                    if bidx.len() >= bs {
                        break;
                    }
                    let nxt = anchor + off;
                    if nxt < tr_n
                        && samples[nxt].seq_id == base_seq
                        && samples[nxt].pos == base_pos.wrapping_add(off as u32)
                    {
                        bidx.push(nxt);
                    } else {
                        break;
                    }
                }
            }
            let (l, _) = self.train_one_step(dev, samples, &bidx, eff_lr, eff_warmup, step_gamma, 1e-4);
            last_kl = l;
            steps_done += 1;
            if steps >= 50 && (step + 1) % 25 == 0 {
                eprintln!(
                    "auto-mtp train: step {}/{} kl={:.4} elapsed={:.1}s",
                    step + 1,
                    steps,
                    l,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        let train_s = t_train.elapsed().as_secs_f64();
        let t_eval1 = Instant::now();
        let (val_kl, tau_sim) = self.eval_samples_in_context(dev, samples, val_start, samples.len());
        eval_s += t_eval1.elapsed().as_secs_f64();
        self.trim_dequant_caches();
        TrainMetrics {
            steps_done,
            initial_kl: init_kl,
            final_kl: last_kl,
            val_kl,
            tau_sim,
            elapsed_s: t0.elapsed().as_secs_f64(),
            train_s,
            eval_s,
            preempted,
            used_gpu: self.use_gpu,
            gpu_adamw: self.gpu_adamw,
            q8_lora: self.q8_lora_active,
            trainable_params: self.trainable_param_count(),
            frozen_q8_bytes: self.frozen_q8_bytes(),
            micro_batch: self.micro_batch,
        }
    }

    pub fn params_all_finite(&mut self, dev: Option<&dyn StreamGpuDevice>) -> bool {
        if self.resident_dirty {
            self.sync_resident_to_host(dev, false);
        }
        self.params.iter().all(|p| p.w.iter().all(|x| x.is_finite()))
    }
}

fn apply_rope_transpose(v: &mut [f32], pos: usize, rope_dim: usize, freq_base: f32, is_norm: bool) {
    let half = rope_dim / 2;
    for i in 0..half {
        let theta = (pos as f32) * freq_base.powf(-2.0 * (i as f32) / (rope_dim as f32));
        let (s, c) = theta.sin_cos();
        let (a_idx, b_idx) = if is_norm { (2 * i, 2 * i + 1) } else { (i, i + half) };
        let x0 = v[a_idx];
        let x1 = v[b_idx];
        v[a_idx] = x0 * c + x1 * s;
        v[b_idx] = -x0 * s + x1 * c;
    }
}

/// GPU-vs-CPU single-step gradient parity probe used by unit tests.
#[cfg(test)]
pub fn check_gpu_vs_cpu_grad_parity(
    model: &Model,
    sidecar_path: &Path,
    sample: &FrmtSample,
) -> Result<f32, String> {
    let dev = model.engine.gpu.as_ref().and_then(|g| g.as_stream_device())
        .ok_or("no GPU device")?;
    let mut tr_cpu = HybridCpuGpuTrainer::from_model(model, sidecar_path, true, 1)?;
    let mut tr_gpu = HybridCpuGpuTrainer::from_model(model, sidecar_path, false, 1)?;
    if !tr_gpu.use_gpu {
        return Err("GPU trainer kernels failed to compile".to_string());
    }
    let d = tr_cpu.cfg.n_embd;
    let mut emb = vec![0.0f32; d];
    tr_cpu.embed_row(sample.cur_tok, &mut emb);
    let taps = [&sample.taps_f32[..d], &sample.taps_f32[d..2 * d], &sample.taps_f32[2 * d..3 * d]];
    let c_cpu = tr_cpu.forward_block(None, taps, &emb, sample.pos as usize, &[], &[], &[]);
    let c_gpu = tr_gpu.forward_block(Some(dev), taps, &emb, sample.pos as usize, &[], &[], &[]);
    let (_, dh_cpu, _) = tr_cpu.subspace_kl_and_grad(&c_cpu.h_norm, sample, 1.0);
    let (_, dh_gpu, _) = tr_gpu.subspace_kl_and_grad(&c_gpu.h_norm, sample, 1.0);
    let zero_e = vec![0.0f32; d];
    tr_gpu.zero_gpu_grads(dev, false);
    tr_cpu.backward_block(None, &c_cpu, &dh_cpu, &zero_e, None, None, sample.pos as usize, &[], &[], false);
    tr_gpu.backward_block(Some(dev), &c_gpu, &dh_gpu, &zero_e, None, None, sample.pos as usize, &[], &[], false);
    tr_gpu.sync_gpu_grads_to_host(dev, false);
    let mut max_rel = 0.0f32;
    for pi in tr_cpu.gpu_linear_param_indices() {
        let gc = &tr_cpu.params[pi].g;
        let gg = &tr_gpu.params[pi].g;
        let norm_c = gc.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let diff = gc.iter().zip(gg.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
        if norm_c > 1e-6 {
            let rel = (diff / norm_c) as f32;
            if rel > max_rel {
                max_rel = rel;
            }
        }
    }
    tr_gpu.release_gpu(Some(dev));
    Ok(max_rel)
}

/// Streaming GPU backward parity probe (forces `d_w_f16 = null`, `d_dw_f32 = null`,
/// and multi-chunk `w_stream_elems = 2 * cols` + poisoned `d_buf_d` scratch to
/// verify `gemm_nn` in-place `dX` accumulation and `gemm_tn` `accum=0` overwrite).
#[cfg(test)]
pub fn check_gpu_streaming_grad_parity(
    model: &Model,
    sidecar_path: &Path,
    sample: &FrmtSample,
) -> Result<f32, String> {
    let dev = model
        .engine
        .gpu
        .as_ref()
        .and_then(|g| g.as_stream_device())
        .ok_or("no GPU device")?;
    let mut tr_cpu = HybridCpuGpuTrainer::from_model(model, sidecar_path, true, 1)?;
    let mut tr_str = HybridCpuGpuTrainer::from_model(model, sidecar_path, false, 1)?;
    if !tr_str.use_gpu {
        return Err("GPU trainer kernels failed to compile".to_string());
    }
    // Force every linear parameter onto the streaming + host-grad path and
    // shrink stream scratch to 2 rows (`n_chunks >= rows/2 >= 4`) while
    // poisoning `d_buf_d` with non-zero bytes to catch unzeroed `+=` bugs.
    for pi in tr_str.gpu_linear_param_indices() {
        tr_str.params[pi].free_gpu(dev);
    }
    let max_cols = tr_str
        .gpu_linear_param_indices()
        .iter()
        .map(|&pi| tr_str.params[pi].cols)
        .max()
        .unwrap_or(64);
    if let Some(ref mut k) = tr_str.gpu_k {
        k.w_stream_elems = max_cols * 2;
        dev.set_device_active();
        unsafe {
            let _ = dev.raw_memset_async(k.d_buf_d, 0x3f, k.buf_elems * 4);
        }
        dev.raw_stream_sync()?;
    }
    tr_str.gpu_adamw = false;

    let d = tr_cpu.cfg.n_embd;
    let mut emb = vec![0.0f32; d];
    tr_cpu.embed_row(sample.cur_tok, &mut emb);
    let taps = [
        &sample.taps_f32[..d],
        &sample.taps_f32[d..2 * d],
        &sample.taps_f32[2 * d..3 * d],
    ];
    let c_cpu = tr_cpu.forward_block(None, taps, &emb, sample.pos as usize, &[], &[], &[]);
    let c_str = tr_str.forward_block(Some(dev), taps, &emb, sample.pos as usize, &[], &[], &[]);
    let (_, dh_cpu, _) = tr_cpu.subspace_kl_and_grad(&c_cpu.h_norm, sample, 1.0);
    let (_, dh_str, _) = tr_str.subspace_kl_and_grad(&c_str.h_norm, sample, 1.0);
    let zero_e = vec![0.0f32; d];
    tr_cpu.backward_block(None, &c_cpu, &dh_cpu, &zero_e, None, None, sample.pos as usize, &[], &[], false);
    tr_str.backward_block(Some(dev), &c_str, &dh_str, &zero_e, None, None, sample.pos as usize, &[], &[], false);
    let mut max_rel = 0.0f32;
    for pi in tr_cpu.gpu_linear_param_indices() {
        let gc = &tr_cpu.params[pi].g;
        let gs = &tr_str.params[pi].g;
        let norm_c = gc.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let diff = gc.iter().zip(gs.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
        if norm_c > 1e-6 {
            let rel = (diff / norm_c) as f32;
            if rel > max_rel {
                max_rel = rel;
            }
        }
    }
    tr_str.release_gpu(Some(dev));
    Ok(max_rel)
}


/// GPU-resident AdamW vs CPU AdamW parity probe (unit tests, GPU only).
/// Returns max relative weight diff after one update with hostile grads.
#[cfg(test)]
pub fn check_gpu_adamw_parity(model: &Model) -> Result<f32, String> {
    let dev = model
        .engine
        .gpu
        .as_ref()
        .and_then(|g| g.as_stream_device())
        .ok_or("no GPU device")?;
    let n = 100_003usize; // not a multiple of the 256-thread block
    let init: Vec<f32> = (0..n).map(|i| ((i % 2000) as f32 / 1000.0) - 1.0).collect();
    let mut cpu = ParamOptBuf::new("probe", true, n, 1, init.clone());
    let mut gpu = ParamOptBuf::new("probe", true, n, 1, init);
    for p in [&mut cpu, &mut gpu] {
        for (i, g) in p.g.iter_mut().enumerate() {
            *g = match i % 997 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => 1.0e6,
                _ => 0.01 * ((i % 13) as f32 - 6.0),
            };
        }
        for (i, m) in p.m.iter_mut().enumerate() {
            *m = 0.001 * ((i % 7) as f32 - 3.0);
        }
        for (i, v) in p.v.iter_mut().enumerate() {
            *v = 0.0001 * ((i % 5) as f32);
        }
    }
    gpu.alloc_gpu(dev)?;
    gpu.alloc_gpu_resident(dev)?;
    // Upload grads into the resident grad buffer.
    dev.set_device_active();
    unsafe {
        let _ = dev.raw_h2d_async(gpu.d_dw_f32, gpu.g.as_ptr() as *const _, n * 4);
    }
    dev.raw_stream_sync()?;
    let kernels = GpuTrainKernels::compile(dev, 256, 16, false)?;
    unsafe {
        kernels.launch_adamw(dev, &gpu, 2e-4, 0.9, 0.95, 1e-8, 1e-4, 3);
    }
    dev.raw_stream_sync()?;
    gpu.pull_gpu_resident(dev, true);
    kernels.unload(dev);
    gpu.free_gpu(dev);
    cpu.apply_adamw(2e-4, 0.9, 0.95, 1e-8, 1e-4, 3, false, true);
    let mut max_rel = 0.0f32;
    for i in 0..n {
        for (a, b) in [(cpu.w[i], gpu.w[i]), (cpu.m[i], gpu.m[i]), (cpu.v[i], gpu.v[i])] {
            let denom = a.abs().max(1e-6);
            let rel = (a - b).abs() / denom;
            if rel > max_rel {
                max_rel = rel;
            }
        }
        assert_eq!(cpu.w_f16[i], gpu.w_f16[i], "f16 mirror mismatch at {}", i);
    }
    Ok(max_rel)
}

/// Phase-2 Frozen-Q8_0 + 4d-Diag + LoRA + 100% GPU-resident AdamW parity &
/// GGUF fold/reload round-trip probe (unit tests, GPU only).
#[cfg(test)]
pub fn check_gpu_q8_lora_parity(
    model: &Model,
    sidecar_path: &Path,
    samples: &[FrmtSample],
) -> Result<f32, String> {
    let dev = model.engine.gpu.as_ref().and_then(|g| g.as_stream_device()).ok_or("no GPU device")?;
    let qcfg = Q8LoraConfig { enabled: true, eh_rank: 16, lora_rank: 8 };
    let mut tr_cpu = HybridCpuGpuTrainer::from_model_with_q8_lora(model, sidecar_path, true, 1, Some(qcfg))?;
    let mut tr_gpu = HybridCpuGpuTrainer::from_model_with_q8_lora(model, sidecar_path, false, 1, Some(qcfg))?;
    if !tr_cpu.q8_lora_active || !tr_gpu.q8_lora_active {
        return Err("Q8+LoRA mode did not activate".to_string());
    }
    if !tr_gpu.use_gpu || !tr_gpu.gpu_adamw {
        return Err(format!("expected 100% GPU-resident AdamW (use_gpu={}, gpu_adamw={})", tr_gpu.use_gpu, tr_gpu.gpu_adamw));
    }
    // Step 1 update makes LoRA B != 0 so dA is non-zero across every adapted matrix.
    let batch0 = [0usize, 1.min(samples.len() - 1)];
    let _ = tr_cpu.train_one_step(None, samples, &batch0, 8e-4, 0, 0.7, 1e-4);
    let _ = tr_gpu.train_one_step(Some(dev), samples, &batch0, 8e-4, 0, 0.7, 1e-4);
    tr_gpu.sync_resident_to_host(Some(dev), true);

    let probe_idx = (1..samples.len())
        .find(|&i| samples[i].seq_id == samples[i - 1].seq_id && samples[i].pos == samples[i - 1].pos + 1)
        .unwrap_or(0);
    let (k_p_cpu, v_p_cpu) = tr_cpu.compute_prefix_kv(None, samples, probe_idx);
    let (k_p_gpu, v_p_gpu) = tr_gpu.compute_prefix_kv(Some(dev), samples, probe_idx);
    let kh_c: Vec<&[f32]> = k_p_cpu.iter().map(|v| v.as_slice()).collect();
    let vh_c: Vec<&[f32]> = v_p_cpu.iter().map(|v| v.as_slice()).collect();
    let kh_g: Vec<&[f32]> = k_p_gpu.iter().map(|v| v.as_slice()).collect();
    let vh_g: Vec<&[f32]> = v_p_gpu.iter().map(|v| v.as_slice()).collect();

    tr_cpu.zero_grads();
    tr_gpu.zero_gpu_grads(dev, false);
    let s0 = &samples[probe_idx];
    let d = tr_cpu.cfg.n_embd;
    let mut emb = vec![0.0f32; d];
    tr_cpu.embed_row(s0.cur_tok, &mut emb);
    let taps = [&s0.taps_f32[..d], &s0.taps_f32[d..2 * d], &s0.taps_f32[2 * d..3 * d]];
    let c_cpu = tr_cpu.forward_block(None, taps, &emb, s0.pos as usize, &[], &kh_c, &vh_c);
    let c_gpu = tr_gpu.forward_block(Some(dev), taps, &emb, s0.pos as usize, &[], &kh_g, &vh_g);
    let (_, dh_cpu, _) = tr_cpu.subspace_kl_and_grad(&c_cpu.h_norm, s0, 1.0);
    let (_, dh_gpu, _) = tr_gpu.subspace_kl_and_grad(&c_gpu.h_norm, s0, 1.0);
    let zero_e = vec![0.0f32; d];
    tr_cpu.backward_block(None, &c_cpu, &dh_cpu, &zero_e, None, None, s0.pos as usize, &kh_c, &vh_c, false);
    tr_gpu.backward_block(Some(dev), &c_gpu, &dh_gpu, &zero_e, None, None, s0.pos as usize, &kh_g, &vh_g, false);
    tr_gpu.sync_gpu_grads_to_host(dev, false);

    let mut max_rel = 0.0f32;
    let mut non_zero_params = 0usize;
    for pi in tr_cpu.gpu_linear_param_indices() {
        let gc = &tr_cpu.params[pi].g;
        let gg = &tr_gpu.params[pi].g;
        let norm_c = gc.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let diff = gc.iter().zip(gg.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
        if norm_c > 1e-6 {
            non_zero_params += 1;
            let rel = (diff / norm_c) as f32;
            if rel > max_rel { max_rel = rel; }
        }
    }
    if non_zero_params < tr_cpu.gpu_linear_param_indices().len() {
        tr_gpu.release_gpu(Some(dev));
        return Err(format!("expected all {} Q8+LoRA params non-zero grad, got {}", tr_cpu.gpu_linear_param_indices().len(), non_zero_params));
    }

    // Multi-step training + release/reacquire + Q8_0 GGUF fold & gen-2 reload parity
    let eval_n = samples.len().min(8);
    let (kl_before, _) = tr_gpu.eval_samples(Some(dev), &samples[..eval_n]);
    let _ = tr_gpu.train_loop(Some(dev), samples, 12, 4, 8e-4, 2, &|| false);
    let (kl_after, _) = tr_gpu.eval_samples(Some(dev), &samples[..eval_n]);
    if !(kl_after < kl_before) {
        tr_gpu.release_gpu(Some(dev));
        return Err(format!("Q8+LoRA GPU KL did not drop: {kl_before} -> {kl_after}"));
    }
    tr_gpu.release_gpu(Some(dev));
    tr_gpu.reacquire_gpu(Some(dev));
    if !tr_gpu.use_gpu || !tr_gpu.gpu_adamw {
        return Err("Q8+LoRA reacquire_gpu failed".to_string());
    }
    let (kl_reacq, _) = tr_gpu.eval_samples(Some(dev), &samples[..eval_n]);
    if (kl_reacq - kl_after).abs() >= 1e-4 {
        tr_gpu.release_gpu(Some(dev));
        return Err(format!("Q8+LoRA release/reacquire drift: {kl_after} vs {kl_reacq}"));
    }
    let folded_p = sidecar_path.with_extension("q8_lora_folded.gguf");
    tr_gpu.save_sidecar(Some(dev), &folded_p, &[("ferrum.auto_mtp.val_kl", kl_after)])?;
    tr_gpu.release_gpu(Some(dev));

    // Verify folded GGUF preserves standard auto_mtp_v1 Q8_0 tensor format
    if !crate::auto_mtp::is_auto_mtp_v1_gguf(&folded_p) {
        let _ = std::fs::remove_file(&folded_p);
        return Err("folded Q8+LoRA sidecar missing auto_mtp_v1 header".to_string());
    }
    {
        let gf = GgufModelFile::open(&folded_p)?;
        let pre = format!("blk.{}", tr_gpu.cfg.base_layers);
        for suf in ["nextn.eh_proj.weight", "attn_q.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
            let nm = format!("{}.{}", pre, suf);
            let ti = gf.tensors.get(&nm).ok_or_else(|| format!("folded GGUF missing {}", nm))?;
            if ti.qtype != GgmlType::Q8_0 {
                let _ = std::fs::remove_file(&folded_p);
                return Err(format!("expected folded {} to be Q8_0, got {:?}", nm, ti.qtype));
            }
        }
    }
    let mut tr_gen2 = HybridCpuGpuTrainer::from_model_with_q8_lora(model, &folded_p, false, 1, Some(qcfg))?;
    let dev2 = if tr_gen2.use_gpu { Some(dev) } else { None };
    let (kl_gen2, _) = tr_gen2.eval_samples(dev2, &samples[..eval_n]);
    tr_gen2.release_gpu(dev2);
    let _ = std::fs::remove_file(&folded_p);
    if (kl_gen2 - kl_after).abs() > 1.5e-2 {
        return Err(format!("Q8+LoRA GGUF fold -> gen2 reload KL drift: {kl_after} vs {kl_gen2}"));
    }
    eprintln!(
        "q8_lora_parity_diag: max_grad_rel_err={:.6} kl_before={:.6} kl_after={:.6} kl_reacq={:.6} kl_gen2={:.6}",
        max_rel, kl_before, kl_after, kl_reacq, kl_gen2
    );
    Ok(max_rel)
}

// ---------------------------------------------------------------------------
// Offline CLI (`ferrum auto-mtp init|extract|train|bench`)
// ---------------------------------------------------------------------------

fn flag_val(args: &[String], names: &[&str]) -> Option<String> {
    let mut i = 0usize;
    while i + 1 < args.len() {
        if names.contains(&args[i].as_str()) {
            return Some(args[i + 1].clone());
        }
        i += 1;
    }
    None
}

fn has_flag(args: &[String], names: &[&str]) -> bool {
    args.iter().any(|a| names.contains(&a.as_str()))
}

fn build_engine_from_flags(args: &[String]) -> HybridEngine {
    let be = flag_val(args, &["--backend"]).map(|s| BackendChoice::parse(&s)).unwrap_or(BackendChoice::Auto);
    let dev = flag_val(args, &["--device", "--devices"]).and_then(|s| DeviceSpec::parse(&s)).unwrap_or(DeviceSpec::Auto);
    let mg = flag_val(args, &["--multi-gpu"]).map(|s| MultiGpuMode::parse(&s)).unwrap_or(MultiGpuMode::Auto);
    let thr = flag_val(args, &["-t", "--threads"]).and_then(|s| s.parse().ok()).unwrap_or_else(cpu_threads);
    HybridEngine::init_multi(be, dev, mg, None, thr, None)
}

pub fn run_cli(args: &[String]) -> i32 {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("");
    let rest = if args.is_empty() { &[] } else { &args[1..] };
    match sub {
        "init" => {
            let Some(mpath) = flag_val(rest, &["-m", "--model"]) else {
                eprintln!("usage: ferrum auto-mtp init -m <dense.gguf> -o <sidecar.gguf> [--ffn-ratio 0.375]");
                return 2;
            };
            let Some(opath) = flag_val(rest, &["-o", "--out"]) else {
                eprintln!("usage: ferrum auto-mtp init -m <dense.gguf> -o <sidecar.gguf> [--ffn-ratio 0.375]");
                return 2;
            };
            let ratio: f32 = flag_val(rest, &["--ffn-ratio"]).and_then(|s| s.parse().ok()).unwrap_or(0.375);
            match scaffold_sidecar(Path::new(&mpath), Path::new(&opath), ratio) {
                Ok(s) => {
                    println!(
                        "auto-mtp init: ok arch={} L={} taps={:?} d={} ff={}->{} params={} bytes={} out={}",
                        s.arch, s.base_layers, s.tap_layers, s.n_embd, s.base_ffn_dim, s.slim_ffn_dim,
                        s.params, s.bytes_written, s.out_path
                    );
                    0
                }
                Err(e) => {
                    eprintln!("auto-mtp init error: {}", e);
                    1
                }
            }
        }
        "extract" => {
            let Some(mpath) = flag_val(rest, &["-m", "--model"]) else {
                eprintln!("usage: ferrum auto-mtp extract -m <dense.gguf> --ring <ring.frmt> [--ring-mb N] [--max-prompts N] [--max-tokens N]");
                return 2;
            };
            let rpath = flag_val(rest, &["--ring"]).unwrap_or_else(|| "auto_mtp_ring.frmt".to_string());
            let ring_mb: usize = flag_val(rest, &["--ring-mb"]).and_then(|s| s.parse().ok()).unwrap_or(512);
            let max_prompts: usize = flag_val(rest, &["--max-prompts"]).and_then(|s| s.parse().ok()).unwrap_or(24);
            let max_tokens: usize = flag_val(rest, &["--max-tokens"]).and_then(|s| s.parse().ok()).unwrap_or(48);
            let max_samples: usize = flag_val(rest, &["--max-samples"]).and_then(|s| s.parse().ok()).unwrap_or(4096);
            let ctx: usize = flag_val(rest, &["-c", "--ctx-size"]).and_then(|s| s.parse().ok()).unwrap_or(2048);
            let eng = build_engine_from_flags(rest);
            let mut opts = LoadOptions::default();
            opts.n_ctx = ctx;
            opts.n_slots = 1;
            opts.ctk = KvQuant::Q8_0;
            opts.ctv = KvQuant::Q8_0;
            let model = match Model::load(&mpath, eng, opts, None) {
                Ok(m) => m,
                Err(e) => { eprintln!("auto-mtp extract load error: {}", e); return 1; }
            };
            let rp = PathBuf::from(&rpath);
            let plan = TieredBudgetPlanner::detect(rp.parent().unwrap_or(Path::new(".")), 0, Some(ring_mb), None);
            let mut ring = match FrmtMmapRing::open_or_create(Some(&rp), model.cfg.n_embd, 0, plan.ssd_ring_bytes, plan.hot_shard_ram_bytes) {
                Ok(r) => r,
                Err(e) => { eprintln!("auto-mtp extract ring error: {}", e); return 1; }
            };
            let seeds = builtin_auto_mtp_seeds();
            let take = max_prompts.min(seeds.len());
            let t0 = Instant::now();
            match extract_to_ring(&model, &mut ring, &seeds[..take], max_tokens, max_samples) {
                Ok(n) => {
                    println!(
                        "auto-mtp extract: ok samples={} valid_slots={} ring={} elapsed={:.2}s",
                        n, ring.valid_slots(), rpath, t0.elapsed().as_secs_f64()
                    );
                    0
                }
                Err(e) => { eprintln!("auto-mtp extract error: {}", e); 1 }
            }
        }
        "train" => {
            let Some(mpath) = flag_val(rest, &["-m", "--model"]) else {
                eprintln!("usage: ferrum auto-mtp train -m <dense.gguf> --in <init.gguf> --ring <ring.frmt> -o <out.gguf> [--steps N] [--warmup-eh-steps N] [--batch N] [--lr F] [--cpu]");
                return 2;
            };
            let Some(in_p) = flag_val(rest, &["--in"]) else { eprintln!("missing --in"); return 2; };
            let Some(ring_p) = flag_val(rest, &["--ring"]) else { eprintln!("missing --ring"); return 2; };
            let Some(out_p) = flag_val(rest, &["-o", "--out"]) else { eprintln!("missing -o"); return 2; };
            let steps: usize = flag_val(rest, &["--steps"]).and_then(|s| s.parse().ok()).unwrap_or(160);
            let warmup: usize = flag_val(rest, &["--warmup-eh-steps"]).and_then(|s| s.parse().ok()).unwrap_or(12);
            let batch: usize = flag_val(rest, &["--batch"]).and_then(|s| s.parse().ok()).unwrap_or(16);
            let lr: f32 = flag_val(rest, &["--lr"]).and_then(|s| s.parse().ok()).unwrap_or(4e-4);
            let force_cpu = has_flag(rest, &["--cpu"]);
            let thr = flag_val(rest, &["-t", "--threads"]).and_then(|s| s.parse().ok()).unwrap_or_else(cpu_threads);
            let max_load: usize = flag_val(rest, &["--max-samples"]).and_then(|s| s.parse().ok()).unwrap_or(2048);

            // Load base metadata only (single GPU 0 handle for HybridCpuGpuTrainer; n_gpu_layers=0 uploads 0 base bytes!)
            let eng = if force_cpu {
                HybridEngine::init_multi(BackendChoice::Cpu, DeviceSpec::Auto, MultiGpuMode::Off, None, thr, None)
            } else {
                let be = flag_val(rest, &["--backend"]).map(|s| BackendChoice::parse(&s)).unwrap_or(BackendChoice::Auto);
                HybridEngine::init_multi(be, DeviceSpec::Single(0), MultiGpuMode::Off, None, thr, None)
            };
            let mut opts = LoadOptions::default();
            opts.n_gpu_layers = 0;
            opts.n_ctx = 256;
            let model = match Model::load(&mpath, eng, opts, None) {
                Ok(m) => m,
                Err(e) => { eprintln!("auto-mtp train load error: {}", e); return 1; }
            };
            let ring = match FrmtMmapRing::open_or_create(Some(Path::new(&ring_p)), model.cfg.n_embd, 0, 0, 256 * 1024 * 1024) {
                Ok(r) => r,
                Err(e) => { eprintln!("auto-mtp train ring error: {}", e); return 1; }
            };
            let samples = ring.load_recent(max_load);
            if samples.len() < 4 {
                eprintln!("auto-mtp train error: ring has only {} sample(s)", samples.len());
                return 1;
            }
            let q8_opt = if has_flag(rest, &["--q8-lora"]) || has_flag(rest, &["--no-q8-lora"])
                || flag_val(rest, &["--eh-rank", "--lora-rank"]).is_some()
            {
                let mut qc = Q8LoraConfig::from_env_defaults();
                qc.enabled = !has_flag(rest, &["--no-q8-lora"]);
                if let Some(er) = flag_val(rest, &["--eh-rank"]).and_then(|v| v.parse::<usize>().ok()) {
                    qc.eh_rank = er.clamp(4, 256);
                }
                if let Some(lr_r) = flag_val(rest, &["--lora-rank"]).and_then(|v| v.parse::<usize>().ok()) {
                    qc.lora_rank = lr_r.clamp(4, 256);
                }
                Some(qc)
            } else {
                None
            };
            let mut trainer = match HybridCpuGpuTrainer::from_model_with_q8_lora(&model, Path::new(&in_p), force_cpu, thr, q8_opt) {
                Ok(t) => t,
                Err(e) => { eprintln!("auto-mtp trainer init error: {}", e); return 1; }
            };
            let dev = if trainer.use_gpu { model.engine.gpu.as_ref().and_then(|g| g.as_stream_device()) } else { None };
            let m = trainer.train_loop(dev, &samples, steps, batch, lr, warmup, &|| false);
            trainer.release_gpu(dev);
            if !trainer.params_all_finite(None) {
                eprintln!("auto-mtp train error: non-finite parameters detected");
                return 1;
            }
            let saved = match trainer.save_sidecar(
                None,
                Path::new(&out_p),
                &[("ferrum.auto_mtp.val_kl", m.val_kl), ("ferrum.auto_mtp.tau_sim", m.tau_sim)],
            ) {
                Ok(b) => b,
                Err(e) => { eprintln!("auto-mtp save error: {}", e); return 1; }
            };
            println!(
                "auto-mtp train: ok steps={} gpu={} gpu_adamw={} q8_lora={} q8_mb={:.1} trainable={} micro_batch={} init_kl={:.4} final_kl={:.4} val_kl={:.4} tau_sim={:.4} wall={:.2}s ms/step={:.1} eval_s={:.2} bytes={} out={}",
                m.steps_done, m.used_gpu, m.gpu_adamw, m.q8_lora, m.frozen_q8_bytes as f64 / 1_048_576.0, m.trainable_params, m.micro_batch, m.initial_kl, m.final_kl, m.val_kl, m.tau_sim, m.elapsed_s, m.ms_per_step(), m.eval_s, saved, out_p
            );
            0
        }
        "bench" => {
            let Some(mpath) = flag_val(rest, &["-m", "--model"]) else {
                eprintln!("usage: ferrum auto-mtp bench -m <dense.gguf> --mtp-patch <sidecar.gguf> [--n-tokens 128] [--ctx-size 4096] [--output-lang ko] [--json]");
                return 2;
            };
            let Some(spath) = flag_val(rest, &["--mtp-patch", "-md"]) else {
                eprintln!("missing --mtp-patch <sidecar.gguf>");
                return 2;
            };
            let n_tokens: usize = flag_val(rest, &["--n-tokens", "-n"]).and_then(|s| s.parse().ok()).unwrap_or(128);
            let ctx: usize = flag_val(rest, &["-c", "--ctx-size"]).and_then(|s| s.parse().ok()).unwrap_or(4096);
            let out_lang = flag_val(rest, &["--output-lang"]).unwrap_or_else(|| "off".to_string());
            // Opt-in speedup gate: bench historically exited 0 on parity
            // alone even when the sidecar was slower than raw (0.919x).
            // `--min-speedup 1.0` makes that a failing gate.
            let min_speedup: f64 = flag_val(rest, &["--min-speedup"]).and_then(|s| s.parse().ok()).unwrap_or(0.0);
            let as_json = has_flag(rest, &["--json"]);
            let eng = build_engine_from_flags(rest);
            let mut opts = LoadOptions::default();
            opts.n_ctx = ctx;
            opts.n_slots = 1;
            opts.ctk = KvQuant::Q8_0;
            opts.ctv = KvQuant::Q8_0;
            opts.output_lang = out_lang.clone();
            opts.spec_type = SpecType::None;
            let model = match Model::load(&mpath, eng, opts, None) {
                Ok(m) => m,
                Err(e) => { eprintln!("auto-mtp bench load error: {}", e); return 1; }
            };
            let suite = [
                ("prose_en", "Explain in two crisp paragraphs why speculative decoding accelerates autoregressive LLM inference without altering the greedy output distribution."),
                ("code_rust", "Write a compact Rust function implementing binary search on a sorted slice of i32 returning Result<usize, usize> with unit tests."),
                ("prose_ko", "트랜스포머 추론에서 KV 캐시가 메모리 대역폭을 절약하는 원리를 간결하게 설명해줘."),
                ("json_tool", "Return a JSON object with keys service, status, latency_ms, and checks describing a healthy inference backend."),
            ];
            let mut pool = model.new_kv_pool();
            let mut raw_ids_all: Vec<Vec<u32>> = Vec::with_capacity(suite.len());
            let mut raw_tot_toks = 0usize;
            let mut raw_tot_s = 0.0f64;
            let mut greedy = SamplingParams::default();
            greedy.temperature = 0.0;
            let lang_pol = crate::lang_guard::OutputLangPolicy::parse(&out_lang, false).unwrap_or_default();
            let is_muse = model.cfg.arch.is_muse_glimmer() || model.tok.eom_id.is_some();
            let think_end_tok = if is_muse { model.tok.eom_id } else { model.tok.think_end_id };
            let mut raw_smp = Sampler::new(42);

            for &(_, ptxt) in &suite {
                let ids = model.tok.encode(ptxt, model.tok.add_bos);
                let (sid, _, _) = pool.acquire_slot(&[]).unwrap();
                let sl = &mut pool.slots[sid];
                sl.reset();
                model.sync_gpu_slot_after_acquire(sl, 0);
                let lc = lang_pol.resolve_for_request(ptxt, "", ptxt);
                let started_in_think = ptxt.contains("<think>") && !ptxt.contains("</think>");
                let mut guard = crate::sampler::ThinkingGuard::new(
                    started_in_think,
                    None,
                    model.tok.think_start_id,
                    think_end_tok,
                    Vec::new(),
                );
                if let Some(ref c) = lc {
                    let bm = model.vocab_lang.build_mask(c.allowed_scripts, &c.exempt_chars);
                    model.set_slot_vocab_mask(sid, Some(&bm));
                    model.set_slot_vocab_mask_active(sid, !guard.in_think);
                } else {
                    model.set_slot_vocab_mask_active(sid, false);
                }
                let (first, _) = model.eval_tokens_prefill(sl, &ids, false, false);
                let t0 = Instant::now();
                let mut cur = first.unwrap_or(0);
                let mut out_ids = vec![cur];
                let mut hist = ids.clone();
                hist.push(cur);
                guard.observe(cur);
                let mut utf8_dec = crate::tokenizer::Utf8StreamDecoder::default();
                let pc0 = utf8_dec.push_token(&model.tok, cur);
                if is_muse && !pc0.is_empty() { guard.observe_piece_muse(&pc0); }
                if lc.is_some() { model.set_slot_vocab_mask_active(sid, !guard.in_think); }
                for _ in 1..n_tokens {
                    if model.tok.is_stop(cur) || sl.n_past >= sl.n_ctx {
                        break;
                    }
                    let nx = if let (Some(ref c), true) = (&lc, !guard.in_think && utf8_dec.has_pending()) {
                        let mut lg = model.forward_single_unmasked_with_spec_refresh(sl, cur, false, false, !guard.in_think);
                        model.vocab_lang.apply_mid_utf8_cpu_mask(&model.tok, utf8_dec.pending_bytes(), c.allowed_scripts, &c.exempt_chars, &mut lg);
                        raw_smp.sample(&mut lg, &hist, &greedy)
                    } else {
                        let (nx_opt, _) = model.eval_single_argmax(sl, cur);
                        nx_opt.unwrap_or(0)
                    };
                    cur = nx;
                    out_ids.push(cur);
                    hist.push(cur);
                    guard.observe(cur);
                    let pc = utf8_dec.push_token(&model.tok, cur);
                    if is_muse && !pc.is_empty() { guard.observe_piece_muse(&pc); }
                    if lc.is_some() { model.set_slot_vocab_mask_active(sid, !guard.in_think); }
                }
                raw_tot_s += t0.elapsed().as_secs_f64();
                raw_tot_toks += out_ids.len();
                raw_ids_all.push(out_ids);
                pool.release_slot(sid);
            }

            if let Err(e) = model.hot_swap_dense_auto_mtp(Path::new(&spath)) {
                eprintln!("auto-mtp bench mount error: {}", e);
                return 1;
            }
            let sidecar_vram_mb = model.dense_auto_mtp_vram_bytes() as f64 / (1024.0 * 1024.0);
            let mut mtp_tot_toks = 0usize;
            let mut mtp_tot_s = 0.0f64;
            let mut dp_tot = 0usize;
            let mut da_tot = 0usize;
            let mut steps_tot = 0usize;
            let mut parity_ok = true;
            let mut utf8_ok = true;
            let mut smp = Sampler::new(42);

            for (si, &(name, ptxt)) in suite.iter().enumerate() {
                let ids = model.tok.encode(ptxt, model.tok.add_bos);
                let (sid, _, _) = pool.acquire_slot(&[]).unwrap();
                let sl = &mut pool.slots[sid];
                sl.reset();
                model.sync_gpu_slot_after_acquire(sl, 0);
                let lc = lang_pol.resolve_for_request(ptxt, "", ptxt);
                let started_in_think = ptxt.contains("<think>") && !ptxt.contains("</think>");
                let mut guard = crate::sampler::ThinkingGuard::new(
                    started_in_think,
                    None,
                    model.tok.think_start_id,
                    think_end_tok,
                    Vec::new(),
                );
                if let Some(ref c) = lc {
                    let bm = model.vocab_lang.build_mask(c.allowed_scripts, &c.exempt_chars);
                    model.set_slot_vocab_mask(sid, Some(&bm));
                    model.set_slot_vocab_mask_active(sid, !guard.in_think);
                } else {
                    model.set_slot_vocab_mask_active(sid, false);
                }
                let (first, _) = model.eval_tokens_prefill(sl, &ids, false, false);
                let t0 = Instant::now();
                let mut cur = first.unwrap_or(0);
                let mut out_ids = vec![cur];
                let mut hist = ids.clone();
                hist.push(cur);
                guard.observe(cur);
                let mut utf8_dec = crate::tokenizer::Utf8StreamDecoder::default();
                let mut decoded = utf8_dec.push_token(&model.tok, cur);
                if is_muse && !decoded.is_empty() { guard.observe_piece_muse(&decoded); }
                if lc.is_some() { model.set_slot_vocab_mask_active(sid, !guard.in_think); }
                while out_ids.len() < n_tokens && !model.tok.is_stop(cur) && sl.n_past < sl.n_ctx {
                    greedy.stop_spec_after_tok = if lc.is_some() {
                        if guard.in_think { guard.think_end_id } else { guard.think_start_id }
                    } else {
                        None
                    };
                    greedy.stop_spec_after_tok_alt = if lc.is_some() && is_muse {
                        model.tok.token_to_id.get("<|message|>").copied()
                    } else {
                        None
                    };
                    greedy.stop_spec_on_partial_utf8 = lc.is_some() && !guard.in_think;
                    if let (Some(ref c), true) = (&lc, !guard.in_think && utf8_dec.has_pending()) {
                        let mut lg = model.forward_single_unmasked_with_spec_refresh(sl, cur, false, false, !guard.in_think);
                        model.vocab_lang.apply_mid_utf8_cpu_mask(&model.tok, utf8_dec.pending_bytes(), c.allowed_scripts, &c.exempt_chars, &mut lg);
                        let nx = smp.sample(&mut lg, &hist, &greedy);
                        out_ids.push(nx);
                        hist.push(nx);
                        guard.observe(nx);
                        let pc = utf8_dec.push_token(&model.tok, nx);
                        if is_muse && !pc.is_empty() { guard.observe_piece_muse(&pc); }
                        if lc.is_some() { model.set_slot_vocab_mask_active(sid, !guard.in_think); }
                        decoded.push_str(&pc);
                        cur = nx;
                        continue;
                    }
                    match model.gpu_auto_mtp_step_with_sampler(sl, cur, 2, &mut smp, &hist, &greedy) {
                        Ok((dp, da, toks)) => {
                            dp_tot += dp;
                            da_tot += da;
                            steps_tot += 1;
                            for &tid in &toks {
                                if out_ids.len() >= n_tokens {
                                    break;
                                }
                                out_ids.push(tid);
                                hist.push(tid);
                                guard.observe(tid);
                                let pc = utf8_dec.push_token(&model.tok, tid);
                                if is_muse && !pc.is_empty() { guard.observe_piece_muse(&pc); }
                                if lc.is_some() { model.set_slot_vocab_mask_active(sid, !guard.in_think); }
                                decoded.push_str(&pc);
                                cur = tid;
                                if model.tok.is_stop(tid) {
                                    break;
                                }
                            }
                            if toks.is_empty() {
                                break;
                            }
                        }
                        Err(e) => {
                            eprintln!("auto-mtp bench step error on {}: {}", name, e);
                            parity_ok = false;
                            break;
                        }
                    }
                }
                mtp_tot_s += t0.elapsed().as_secs_f64();
                mtp_tot_toks += out_ids.len();
                if out_ids.len() >= n_tokens {
                    utf8_dec.drop_incomplete_trailing_prefix();
                }
                decoded.push_str(&utf8_dec.flush());
                if decoded.contains('\u{FFFD}') {
                    utf8_ok = false;
                }
                pool.release_slot(sid);
                if out_ids != raw_ids_all[si] {
                    // Verify step-by-step on a clean B=1 reference slot to distinguish true IEEE-754
                    // batch-size/split-k near-ties (delta <= 2.5e-2) from real parity bugs.
                    let (rsid, _, _) = pool.acquire_slot(&[]).unwrap();
                    let rsl = &mut pool.slots[rsid];
                    rsl.reset();
                    model.sync_gpu_slot_after_acquire(rsl, 0);
                    let r_started_in_think = ptxt.contains("<think>") && !ptxt.contains("</think>");
                    let mut rguard = crate::sampler::ThinkingGuard::new(
                        r_started_in_think,
                        None,
                        model.tok.think_start_id,
                        think_end_tok,
                        Vec::new(),
                    );
                    let r_mask_opt = lc
                        .as_ref()
                        .map(|c| model.vocab_lang.build_mask(c.allowed_scripts, &c.exempt_chars));
                    if let Some(ref bm) = r_mask_opt {
                        model.set_slot_vocab_mask(rsid, Some(bm));
                        model.set_slot_vocab_mask_active(rsid, !rguard.in_think);
                    } else {
                        model.set_slot_vocab_mask_active(rsid, false);
                    }
                    let mut r_utf8 = crate::tokenizer::Utf8StreamDecoder::default();
                    let (r_first_opt, _) = model.eval_tokens_prefill(rsl, &ids, false, false);
                    let mut r_hist = ids.clone();
                    let mut real_fail: Option<(usize, u32, u32, f32)> = None;
                    let mut ties = 0usize;
                    if out_ids.is_empty() {
                        real_fail = Some((0, r_first_opt.unwrap_or(0), 0, f32::INFINITY));
                    } else {
                        let first_m = out_ids[0];
                        let first_r = r_first_opt.unwrap_or(0);
                        if first_m != first_r {
                            real_fail = Some((0, first_r, first_m, f32::INFINITY));
                        } else {
                            let mut r_cur = first_m;
                            r_hist.push(r_cur);
                            rguard.observe(r_cur);
                            let pc0 = r_utf8.push_token(&model.tok, r_cur);
                            if is_muse && !pc0.is_empty() { rguard.observe_piece_muse(&pc0); }
                            if lc.is_some() { model.set_slot_vocab_mask_active(rsid, !rguard.in_think); }
                            for i in 1..out_ids.len() {
                                let mtp_t = out_ids[i];
                                if lc.is_some() {
                                    model.set_slot_vocab_mask_active(rsid, !rguard.in_think);
                                }
                                let mut lg = model.forward_single_unmasked_with_spec_refresh(rsl, r_cur, false, false, false);
                                if let Some(ref c) = lc {
                                    if !rguard.in_think {
                                        if r_utf8.has_pending() {
                                            model.vocab_lang.apply_mid_utf8_cpu_mask(&model.tok, r_utf8.pending_bytes(), c.allowed_scripts, &c.exempt_chars, &mut lg);
                                        } else if let Some(ref bm) = r_mask_opt {
                                            for (tid, v) in lg.iter_mut().enumerate() {
                                                let w = bm.get(tid >> 5).copied().unwrap_or(0);
                                                if (w & (1u32 << (tid & 31))) == 0 {
                                                    *v = f32::NEG_INFINITY;
                                                }
                                            }
                                        }
                                    }
                                }
                                let ref_t = raw_smp.sample(&mut lg.clone(), &r_hist, &greedy);
                                if ref_t != mtp_t {
                                    let ref_logit = lg.get(ref_t as usize).copied().unwrap_or(f32::NEG_INFINITY);
                                    let mtp_logit = lg.get(mtp_t as usize).copied().unwrap_or(f32::NEG_INFINITY);
                                    let gap = ref_logit - mtp_logit;
                                    let rank = 1 + lg.iter().filter(|&&v| v.is_finite() && v > mtp_logit).count();
                                    let (max_gap, max_rank) = if model.has_dual_stream() {
                                        (0.20f32, 3usize)
                                    } else {
                                        (2.5e-2f32, 2usize)
                                    };
                                    if gap.is_finite() && gap <= max_gap && rank <= max_rank {
                                        eprintln!(
                                            "auto-mtp bench note: verified FP32/BF16 batch tie on {} at idx={} (rank={}, delta={:.5}, ref={:?} {:?} vs mtp={:?} {:?})",
                                            name, i, rank, gap, ref_t, model.tok.decode(&[ref_t]), mtp_t, model.tok.decode(&[mtp_t])
                                        );
                                        ties += 1;
                                    } else {
                                        real_fail = Some((i, ref_t, mtp_t, gap));
                                        break;
                                    }
                                }
                                r_cur = mtp_t;
                                r_hist.push(r_cur);
                                rguard.observe(r_cur);
                                let pc = r_utf8.push_token(&model.tok, r_cur);
                                if is_muse && !pc.is_empty() { rguard.observe_piece_muse(&pc); }
                                if lc.is_some() { model.set_slot_vocab_mask_active(rsid, !rguard.in_think); }
                            }
                        }
                    }
                    pool.release_slot(rsid);
                    if let Some((div, r_id, m_id, gap)) = real_fail {
                        eprintln!(
                            "auto-mtp parity mismatch on {} at idx={} (gap={:.5}, raw={} {:?} vs mtp={} {:?}; raw_len={} mtp_len={})",
                            name, div, gap, r_id, model.tok.decode(&[r_id]), m_id, model.tok.decode(&[m_id]),
                            raw_ids_all[si].len(), out_ids.len()
                        );
                        parity_ok = false;
                    } else if ties == 0 {
                        let div = raw_ids_all[si]
                            .iter()
                            .zip(out_ids.iter())
                            .position(|(a, b)| a != b)
                            .unwrap_or(raw_ids_all[si].len().min(out_ids.len()));
                        eprintln!(
                            "auto-mtp parity mismatch on {} at idx={} (raw_len={} mtp_len={})",
                            name, div, raw_ids_all[si].len(), out_ids.len()
                        );
                        parity_ok = false;
                    }
                }
            }
            let raw_tps = raw_tot_toks as f64 / raw_tot_s.max(1e-6);
            let mtp_tps = mtp_tot_toks as f64 / mtp_tot_s.max(1e-6);
            let speedup = mtp_tps / raw_tps.max(1e-6);
            let accept_rate = if dp_tot > 0 { da_tot as f64 / dp_tot as f64 } else { 0.0 };
            let tok_per_step = if steps_tot > 0 { mtp_tot_toks as f64 / steps_tot as f64 } else { 1.0 };
            if as_json {
                let mut m = BTreeMap::new();
                m.insert("raw_tps".into(), json::Val::Num((raw_tps * 100.0).round() / 100.0));
                m.insert("mtp_tps".into(), json::Val::Num((mtp_tps * 100.0).round() / 100.0));
                m.insert("speedup".into(), json::Val::Num((speedup * 1000.0).round() / 1000.0));
                m.insert("accept_rate".into(), json::Val::Num((accept_rate * 10000.0).round() / 10000.0));
                m.insert("tok_per_step".into(), json::Val::Num((tok_per_step * 1000.0).round() / 1000.0));
                m.insert("draft_proposed".into(), json::Val::Num(dp_tot as f64));
                m.insert("draft_accepted".into(), json::Val::Num(da_tot as f64));
                m.insert("sidecar_vram_mb".into(), json::Val::Num((sidecar_vram_mb * 10.0).round() / 10.0));
                m.insert("greedy_parity_ok".into(), json::Val::Bool(parity_ok));
                m.insert("min_speedup".into(), json::Val::Num(min_speedup));
                m.insert("speedup_gate_ok".into(), json::Val::Bool(speedup >= min_speedup));
                m.insert("utf8_clean_ok".into(), json::Val::Bool(utf8_ok));
                println!("{}", json::Val::Obj(m).to_json());
            } else {
                println!(
                    "auto-mtp bench: raw={:.2} tok/s | mtp={:.2} tok/s ({:.2}x) | accept={}/{} ({:.1}%) | tok/step={:.2} | vram={:.1} MiB | parity={} | utf8_clean={}",
                    raw_tps, mtp_tps, speedup, da_tot, dp_tot, accept_rate * 100.0,
                    tok_per_step, sidecar_vram_mb, parity_ok, utf8_ok
                );
            }
            if parity_ok && utf8_ok && speedup >= min_speedup { 0 } else { 1 }
        }
        _ => {
            eprintln!("usage: ferrum auto-mtp <init|extract|train|bench> ...");
            2
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s % 2000) as f32 / 1000.0) - 1.0
            })
            .collect()
    }

    #[test]
    fn parallel_mat_fwd_bwd_match_serial_reference() {
        // Sizes above the parallel threshold (work >= 2^21).
        let (m, n, k) = (8usize, 512usize, 1024usize);
        let x = pseudo(m * k, 0x1234_5678);
        let w = pseudo(n * k, 0x9abc_def0);
        let dy = pseudo(m * n, 0x0fed_cba9);
        let y = mat_fwd_cpu(&x, &w, m, n, k);
        for r in 0..m {
            for c in 0..n {
                let expect: f32 = (0..k).map(|j| x[r * k + j] * w[c * k + j]).sum();
                assert!((y[r * n + c] - expect).abs() < 1e-3, "fwd r={} c={}", r, c);
            }
        }
        // m=1 column-split path.
        let y1 = mat_fwd_cpu(&x[..k], &w, 1, n, k);
        assert_eq!(&y1[..], &y[..n]);
        let mut dw = vec![0.0f32; n * k];
        let dx = mat_bwd_cpu(&x, &dy, &w, &mut dw, m, n, k);
        for c in [0usize, 7, 255, 511] {
            for j in [0usize, 3, 511, 1023] {
                let expect: f32 = (0..m).map(|r| dy[r * n + c] * x[r * k + j]).sum();
                assert!((dw[c * k + j] - expect).abs() < 1e-3, "dw c={} j={}", c, j);
            }
        }
        for r in [0usize, 5] {
            for j in [0usize, 100, 1023] {
                let expect: f32 = (0..n).map(|c| dy[r * n + c] * w[c * k + j]).sum();
                assert!((dx[r * k + j] - expect).abs() < 1e-2, "dx r={} j={}", r, j);
            }
        }
    }


    #[test]
    fn chunk_ranges_empty_and_boundaries() {
        assert!(chunk_ranges(0, 16).is_empty());
        assert_eq!(chunk_ranges(1, 16), vec![(0, 1)]);
        assert_eq!(chunk_ranges(16, 16), vec![(0, 16)]);
        assert_eq!(chunk_ranges(17, 16), vec![(0, 16), (16, 17)]);
        assert_eq!(chunk_ranges(5, 0), vec![(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]);
        // Coverage: chunks tile [0, n) exactly for assorted shapes.
        for (n, c) in [(64usize, 16usize), (63, 16), (100, 7), (3, 64)] {
            let rs = chunk_ranges(n, c);
            assert_eq!(rs.first().unwrap().0, 0);
            assert_eq!(rs.last().unwrap().1, n);
            for w in rs.windows(2) {
                assert_eq!(w[0].1, w[1].0);
                assert!(w[0].1 - w[0].0 <= c);
            }
        }
    }

    #[test]
    fn residency_plan_degrades_per_parameter() {
        // Glimmer-like: mirrors 354+266+266+88 MiB, budget 400 MiB.
        // Largest-first greedy must keep a subset resident (never the
        // old all-or-nothing CPU fallback) and respect the budget.
        let mib = 1024 * 1024;
        let sizes = vec![354 * mib, 266 * mib, 266 * mib, 88 * mib];
        let plan = residency_plan(&sizes, 400 * mib);
        let used: usize = sizes.iter().zip(&plan).filter(|(_, &p)| p).map(|(s, _)| s).sum();
        assert!(used <= 400 * mib);
        assert!(plan.iter().any(|&p| p), "some mirror must stay resident");
        assert!(plan.iter().any(|&p| !p), "rest must stream, not fail");
        // Everything fits -> everything resident (small-model path).
        assert!(residency_plan(&sizes, 4096 * mib).iter().all(|&p| p));
        // Nothing fits -> all stream.
        assert!(residency_plan(&sizes, 0).iter().all(|&p| !p));
    }

    #[test]
    fn stream_chunk_rows_bounds_scratch() {
        // 64MiB FP16 scratch = 32M elems; eh_proj cols=26624.
        assert_eq!(stream_chunk_rows(26624, 32 * 1024 * 1024, 0), 1260);
        // Grad scratch bounds tighter when present.
        assert_eq!(stream_chunk_rows(6656, 32 * 1024 * 1024, 1_277_952), 192);
        // Degenerate sizes still make progress one row at a time.
        assert_eq!(stream_chunk_rows(6656, 100, 100), 1);
        assert_eq!(stream_chunk_rows(0, 100, 0), 100);
    }

    #[test]
    fn accum_grad_parallel_matches_serial_above_threshold() {
        let n = (1 << 19) + 37; // n * 8 >= 2^21 triggers parallel path
        let mut dst = pseudo(n, 0x1020_3040);
        let src = pseudo(n, 0x5060_7080);
        let expect: Vec<f32> = dst.iter().zip(src.iter()).map(|(&a, &b)| a + b).collect();
        accum_grad_parallel(&mut dst, &src);
        assert_eq!(dst, expect);
    }

    #[test]
    fn batched_mat_fwd_bwd_match_per_row() {
        // Batch boundary sizes around the micro-batch cap, incl. m=0.
        let (n, k) = (37usize, 53usize);
        let w = pseudo(n * k, 0xabcd_1234);
        for m in [0usize, 1, 15, 16, 17, 33] {
            let x = pseudo(m * k, 0x1111_2222 + m as u64);
            let dy = pseudo(m * n, 0x3333_4444 + m as u64);
            let y = mat_fwd_cpu(&x, &w, m, n, k);
            assert_eq!(y.len(), m * n);
            let mut dw_batch = vec![0.0f32; n * k];
            let dx_batch = mat_bwd_cpu(&x, &dy, &w, &mut dw_batch, m, n, k);
            let mut dw_rows = vec![0.0f32; n * k];
            for r in 0..m {
                let y_r = mat_fwd_cpu(&x[r * k..(r + 1) * k], &w, 1, n, k);
                assert_eq!(&y[r * n..(r + 1) * n], &y_r[..], "fwd m={} r={}", m, r);
                let dx_r = mat_bwd_cpu(
                    &x[r * k..(r + 1) * k],
                    &dy[r * n..(r + 1) * n],
                    &w,
                    &mut dw_rows,
                    1,
                    n,
                    k,
                );
                for j in 0..k {
                    assert!(
                        (dx_batch[r * k + j] - dx_r[j]).abs() < 1e-4,
                        "dx m={} r={} j={}",
                        m, r, j
                    );
                }
            }
            for i in 0..n * k {
                assert!(
                    (dw_batch[i] - dw_rows[i]).abs() < 1e-4,
                    "dw m={} i={} {} vs {}",
                    m, i, dw_batch[i], dw_rows[i]
                );
            }
        }
    }

    #[test]
    fn adamw_element_guards_and_reference() {
        let (coeff, eps_s) = adamw_coeffs(2e-4, 0.9, 0.95, 1e-8, 3);
        // NaN / inf grads are treated as zero (anchor still applies).
        let (w, m, v) = adamw_element(1.0, 0.5, 0.1, 0.2, f32::NAN, 0.9, 0.95, coeff, eps_s, 1e-4);
        let g_expect = 1e-4f32 * 0.5;
        assert!((m - (0.9 * 0.1 + 0.1 * g_expect)).abs() < 1e-9);
        assert!((v - (0.95 * 0.2 + 0.05 * g_expect * g_expect)).abs() < 1e-9);
        assert!(w.is_finite());
        let (w2, _, _) = adamw_element(1.0, 1.0, 0.0, 0.0, f32::INFINITY, 0.9, 0.95, coeff, eps_s, 0.0);
        assert_eq!(w2, 1.0, "inf grad with no anchor must not move the weight");
        // Grad clamp at +-5.
        let (_, m3, _) = adamw_element(0.0, 0.0, 0.0, 0.0, 1.0e6, 0.9, 0.95, coeff, eps_s, 0.0);
        assert!((m3 - 0.5).abs() < 1e-6, "clamped grad 5 * (1-beta1) = 0.5, got {}", m3);
        // Zero grad, zero state: no movement.
        let (w4, m4, v4) = adamw_element(0.25, 0.25, 0.0, 0.0, 0.0, 0.9, 0.95, coeff, eps_s, 1e-4);
        assert_eq!((w4, m4, v4), (0.25, 0.0, 0.0));
    }

    #[test]
    fn cpu_adamw_freeze_and_state_restore_identity() {
        let init = pseudo(1024, 0x5555_6666);
        let mut p = ParamOptBuf::new("t", false, 32, 32, init.clone());
        for (i, g) in p.g.iter_mut().enumerate() {
            *g = if i % 97 == 0 { f32::NAN } else { 0.01 * ((i % 7) as f32 - 3.0) };
        }
        let w_before = p.w.clone();
        p.apply_adamw(2e-4, 0.9, 0.95, 1e-8, 1e-4, 1, true, true);
        assert_eq!(p.w, w_before, "frozen param must not move");
        assert!(p.g.iter().all(|&g| g == 0.0), "frozen grads are cleared");
        // Two identical params stepped identically stay bit-identical
        // (save/restore of w/m/v is a plain copy, as in pull_gpu_resident).
        let mut a = ParamOptBuf::new("a", true, 32, 32, init.clone());
        let mut b = ParamOptBuf::new("b", true, 32, 32, init);
        for step in 1..=5usize {
            for p in [&mut a, &mut b] {
                for (i, g) in p.g.iter_mut().enumerate() {
                    *g = 0.001 * (((i + step) % 11) as f32 - 5.0);
                }
                p.apply_adamw(2e-4, 0.9, 0.95, 1e-8, 1e-4, step, false, true);
            }
            // Simulate checkpoint restore of b from a mid-training.
            if step == 3 {
                b.w = a.w.clone();
                b.m = a.m.clone();
                b.v = a.v.clone();
                b.w_f16 = a.w_f16.clone();
            }
        }
        assert_eq!(a.w, b.w);
        assert_eq!(a.m, b.m);
        assert_eq!(a.v, b.v);
        assert_eq!(a.w_f16, b.w_f16);
        assert!(a.w.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn top32_and_tail_match_brute_force() {
        let mut logits = pseudo(5000, 0x7777_1111);
        logits[10] = f32::NAN;
        logits[20] = f32::INFINITY;
        let (ids, vals, tail) = compute_top32_and_tail_lse(&logits);
        let mut finite: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite())
            .map(|(i, &v)| (i as u32, v))
            .collect();
        finite.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for i in 0..FRMT_TOP_K {
            assert_eq!(ids[i], finite[i].0, "rank {}", i);
            assert_eq!(vals[i], finite[i].1);
        }
        let tail_expect = finite[FRMT_TOP_K..]
            .iter()
            .map(|&(_, v)| (v as f64).exp())
            .sum::<f64>()
            .ln() as f32;
        assert!((tail - tail_expect).abs() < 1e-3, "tail {} vs {}", tail, tail_expect);
    }

    #[test]
    fn glimmer_30b_q8_lora_footprint_and_budget_fit() {
        let cfg = AutoMtpConfig {
            arch: crate::model::ModelArch::MuseGlimmer,
            embd_norm: false,
            base_layers: 52,
            tap_layers: [26, 39, 51],
            n_embd: 6656,
            n_heads: 52,
            n_kv_heads: 2,
            head_dim: 128,
            ffn_dim: 7680,
            rms_eps: 1e-5,
            post_norm_eps: 1e-5,
            rope_dim: 128,
            rope_freq_base: 10000.0,
            rope_is_norm: false,
            uses_rope: true,
            sliding_window: 512,
            attn_scale: 1.0 / (128.0f32).sqrt(),
            ffn_use_gelu: false,
            v_unit_norm: false,
            embd_scale: 1.0,
            logit_scale: 1.0,
            final_logit_softcap: 0.0,
        };
        assert!(q8_lora_eligible(&cfg));
        let (q8_64, tr_64, adam_64) =
            q8_lora_footprint(&cfg, false, false, true, true, false, false, 64, 32);
        assert_eq!(q8_64, 257_081_344, "exact 245.17 MiB Q8_0 base");
        assert_eq!(tr_64, 7_839_488, "7.84M trainable params at (r_eh=64, r=32)");
        assert!(q8_64 + adam_64 <= 400 * 1024 * 1024);

        let (q8_128, tr_128, adam_128) =
            q8_lora_footprint(&cfg, false, false, true, true, false, false, 128, 64);
        assert_eq!(q8_128, 257_081_344);
        assert_eq!(tr_128, 12_197_632, "12.20M trainable params at (r_eh=128, r=64)");
        assert!(q8_128 + adam_128 <= 485 * 1024 * 1024);

        let (fit_eh, fit_lo) = fit_q8_lora_ranks_to_budget(&cfg, true, false, 128, 64, 460 * 1024 * 1024);
        let (q8_fit, _, adam_fit) =
            q8_lora_footprint(&cfg, true, false, true, true, false, false, fit_eh, fit_lo);
        assert!(q8_fit + adam_fit <= 460 * 1024 * 1024);
    }

    #[test]
    fn q8_mat_fwd_bwd_cpu_match_dequantized_reference() {
        let (m, rows, cols) = (9usize, 192usize, 256usize);
        let w_f32 = pseudo(rows * cols, 0x4242_1337);
        let x = pseudo(m * cols, 0x1111_9999);
        let dy = pseudo(m * rows, 0x2222_8888);
        let q8 = encode_q8_0_matrix(&w_f32, cols, rows);
        let mut w_deq = vec![0.0f32; rows * cols];
        let rb = (cols / 32) * 34;
        for r in 0..rows {
            dequantize_row(GgmlType::Q8_0, &q8[r * rb..(r + 1) * rb], &mut w_deq[r * cols..(r + 1) * cols]);
        }
        let y_q8 = q8_mat_fwd_cpu(&x, &q8, m, rows, cols);
        let y_ref = mat_fwd_cpu(&x, &w_deq, m, rows, cols);
        for (a, b) in y_q8.iter().zip(y_ref.iter()) {
            assert!((a - b).abs() < 1e-3, "q8 fwd mismatch: {} vs {}", a, b);
        }
        let dx_q8 = q8_mat_bwd_dx_cpu(&dy, &q8, m, rows, cols);
        let mut dummy_dw = vec![0.0f32; rows * cols];
        let dx_ref = mat_bwd_cpu(&x, &dy, &w_deq, &mut dummy_dw, m, rows, cols);
        for (a, b) in dx_q8.iter().zip(dx_ref.iter()) {
            assert!((a - b).abs() < 1e-3, "q8 bwd dx mismatch: {} vs {}", a, b);
        }
    }

    #[test]
    fn factorize_low_rank_warmstart_recovers_exact_low_rank_residual() {
        let (rows, cols, rank) = (64usize, 256usize, 8usize);
        let a0 = kaiming_lora_a(rank, cols, 0xaaaa_bbbb);
        let b0 = kaiming_lora_a(rows, rank, 0xcccc_dddd);
        let mut a0_t = vec![0.0f32; cols * rank];
        for r in 0..rank {
            for c in 0..cols { a0_t[c * rank + r] = a0[r * cols + c]; }
        }
        let target = mat_fwd_cpu(&b0, &a0_t, rows, cols, rank);
        let (a_rec, b_rec) = factorize_low_rank_warmstart(&target, rows, cols, rank, 1.0);
        let mut ar_t = vec![0.0f32; cols * rank];
        for r in 0..rank {
            for c in 0..cols { ar_t[c * rank + r] = a_rec[r * cols + c]; }
        }
        let recon = mat_fwd_cpu(&b_rec, &ar_t, rows, cols, rank);
        let norm_t: f64 = target.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let diff: f64 = target.iter().zip(recon.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
        assert!(diff / norm_t.max(1e-12) < 1e-4);
    }

    #[test]
    fn no_tail_flag_preserves_64_negative_suppression_and_top1_honesty() {
        let mut top32 = [0.0f32; FRMT_TOP_K];
        for k in 0..FRMT_TOP_K { top32[k] = 12.0 - 0.25 * (k as f32); }
        let n_tail = 150_000usize;
        let est = estimate_no_tail_lse(&top32, n_tail).expect("must estimate tail_lse");
        let upper = top32[FRMT_TOP_K - 1] + (n_tail as f32).ln();
        assert!(est.is_finite() && est <= upper && est > top32[FRMT_TOP_K - 1]);
        assert!(estimate_no_tail_lse(&top32, 0).is_none());

        // End-to-end check on subspace_kl_and_grad with vocab=96 (n_tail=64) and FRMT_FLAG_NO_TAIL:
        // align h_norm with a rogue tail row (id=40, outside top32=0..32) so student puts its largest
        // logit outside Top-32. With negative-tail preservation active, top1_match MUST be false and
        // dh_norm MUST carry positive push-down projection along the rogue tail row!
        let (vocab, d) = (96usize, 32usize);
        let mut out_w = vec![0.0f32; vocab * d];
        for v in 0..FRMT_TOP_K {
            out_w[v * d + (v % d)] = 0.2;
        }
        // Rogue tail token 40 points strongly along dimension 0..d uniformly
        for j in 0..d {
            out_w[40 * d + j] = 1.5;
        }
        let gbytes = crate::gguf::GgufBuilder::new()
            .kv_str("general.architecture", "llama")
            .tensor_f32("token_embd.weight", vec![d, vocab], &out_w)
            .tensor_f32("output.weight", vec![d, vocab], &out_w)
            .build();
        let tmp_g = std::env::temp_dir().join(format!("ferrum_notail_test_{}.gguf", std::process::id()));
        std::fs::write(&tmp_g, &gbytes).unwrap();
        let gguf = Arc::new(GgufModelFile::open(&tmp_g).unwrap());
        let _ = std::fs::remove_file(&tmp_g);
        let cfg = AutoMtpConfig {
            arch: crate::model::ModelArch::Llama,
            base_layers: 4,
            tap_layers: [2, 3, 3],
            n_embd: d,
            n_heads: 2,
            n_kv_heads: 2,
            head_dim: 16,
            ffn_dim: 64,
            rms_eps: 1e-5,
            post_norm_eps: 1e-5,
            embd_norm: false,
            rope_dim: 16,
            rope_freq_base: 10000.0,
            rope_is_norm: false,
            uses_rope: true,
            sliding_window: 16,
            attn_scale: 0.25,
            ffn_use_gelu: false,
            v_unit_norm: false,
            embd_scale: 1.0,
            logit_scale: 1.0,
            final_logit_softcap: 0.0,
        };
        let tr = HybridCpuGpuTrainer {
            cfg,
            arch_str: "llama".to_string(),
            cpu_pool: Arc::new(CpuPool::new(1)),
            params: Vec::new(),
            idx_ag: None,
            idx_qn: None,
            idx_kn: None,
            idx_pan: None,
            idx_pfn: None,
            q8_adapters: Vec::new(),
            q8_lora_active: false,
            base_gguf: gguf,
            vocab_size: vocab,
            out_tensor_name: "output.weight".to_string(),
            neg_pool: vec![40],
            step_count: 0,
            gpu_k: None,
            force_cpu: true,
            use_gpu: false,
            gpu_adamw: false,
            resident_dirty: false,
            micro_batch: 16,
            emb_cache: std::collections::HashMap::new(),
            out_f16_cache: std::collections::HashMap::new(),
            out_f32_cache: std::collections::HashMap::new(),
        };
        let mut ids = [0u32; FRMT_TOP_K];
        for k in 0..FRMT_TOP_K { ids[k] = k as u32; }
        let sample = FrmtSample {
            seq_id: 1,
            pos: 5,
            cur_tok: 0,
            target_tok: 0,
            next_tok: 1,
            tail_lse: -1.0e9,
            priority: 1.0,
            flags: crate::auto_mtp_daemon::FRMT_FLAG_NO_TAIL,
            taps_f32: vec![0.0; 3 * d],
            top32_ids: ids,
            top32_logits: top32,
        };
        let h_norm = vec![1.0f32; d];
        let (kl, dh, hit) = tr.subspace_kl_and_grad(&h_norm, &sample, 1.0);
        assert!(kl.is_finite() && kl > 0.0);
        assert!(!hit, "rogue tail token beating top-1 must NOT be counted as top1_match");
        let rogue_proj: f32 = dh.iter().sum();
        assert!(rogue_proj > 0.5, "negative tail gradient must push down rogue tail direction, got {rogue_proj}");
    }
}

#[cfg(test)]
mod bench_tests {
    use super::*;

    /// Manual profiling: `cargo test -- --ignored trainer_kernel_timing --nocapture`
    /// Shapes approximate a d=2560 dense sidecar (eh_proj 4d->d dominant).
    #[test]
    #[ignore]
    fn phase2_vs_phase1_gpu_step_timing() {
        let eng = crate::HybridEngine::init(crate::BackendChoice::Auto, None, 1, None);
        let Some(dev) = eng.gpu.as_ref().and_then(|g| g.as_stream_device()) else {
            eprintln!("no stream GPU available");
            return;
        };
        let (d, ff, m, r_eh, r_lo) = (6656usize, 7680usize, 16usize, 64usize, 32usize);
        let max_dim = d.max(ff);
        // 1) Phase-2: 100% GPU-resident Frozen-Q8_0 (6 matrices) + 4d-Diag+LoRA + GPU AdamW
        let k2 = GpuTrainKernels::compile(dev, max_dim, m, false).unwrap();
        let mut p2 = vec![
            ParamOptBuf::new("eh_diag4", true, 4 * d, 1, vec![0.25f32; 4 * d]),
            ParamOptBuf::new("eh_a", true, 4 * d, r_eh, vec![0.01f32; r_eh * 4 * d]),
            ParamOptBuf::new("eh_b", true, r_eh, d, vec![0.01f32; d * r_eh]),
            ParamOptBuf::new("q_a", true, d, r_lo, vec![0.01f32; r_lo * d]),
            ParamOptBuf::new("q_b", true, r_lo, d, vec![0.01f32; d * r_lo]),
            ParamOptBuf::new("ff_a", true, d, r_lo, vec![0.01f32; r_lo * d]),
            ParamOptBuf::new("ff_b", true, r_lo, ff, vec![0.01f32; ff * r_lo]),
            ParamOptBuf::new("dn_a", true, ff, r_lo, vec![0.01f32; r_lo * ff]),
            ParamOptBuf::new("dn_b", true, r_lo, d, vec![0.01f32; d * r_lo]),
            ParamOptBuf::new("wk", true, d, 256, vec![0.01f32; 256 * d]),
        ];
        for p in &mut p2 {
            p.alloc_gpu(dev).unwrap();
            p.alloc_gpu_resident(dev).unwrap();
        }
        let mut ad_eh = Q8LoraAdapter {
            slot_idx: 0, cols: 4 * d, rows: d, rank: r_eh, lora_scale: 2.0,
            q8_bytes: Vec::new(), d_w_q8: std::ptr::null_mut(), diag_idx: Some(0), lora_a_idx: 1, lora_b_idx: 2,
        };
        let mut ad_dd = Q8LoraAdapter {
            slot_idx: 1, cols: d, rows: d, rank: r_lo, lora_scale: 2.0,
            q8_bytes: crate::auto_mtp::encode_q8_0_matrix(&vec![0.01f32; d * d], d, d),
            d_w_q8: std::ptr::null_mut(), diag_idx: None, lora_a_idx: 3, lora_b_idx: 4,
        };
        let mut ad_fd = Q8LoraAdapter {
            slot_idx: 2, cols: d, rows: ff, rank: r_lo, lora_scale: 2.0,
            q8_bytes: crate::auto_mtp::encode_q8_0_matrix(&vec![0.01f32; ff * d], d, ff),
            d_w_q8: std::ptr::null_mut(), diag_idx: None, lora_a_idx: 5, lora_b_idx: 6,
        };
        let mut ad_df = Q8LoraAdapter {
            slot_idx: 3, cols: ff, rows: d, rank: r_lo, lora_scale: 2.0,
            q8_bytes: crate::auto_mtp::encode_q8_0_matrix(&vec![0.01f32; d * ff], ff, d),
            d_w_q8: std::ptr::null_mut(), diag_idx: None, lora_a_idx: 7, lora_b_idx: 8,
        };
        for ad in [&mut ad_eh, &mut ad_dd, &mut ad_fd, &mut ad_df] {
            ad.alloc_gpu(dev).unwrap();
        }
        let x_eh = vec![0.01f32; m * 4 * d];
        let x_d = vec![0.01f32; m * d];
        let x_ff = vec![0.01f32; m * ff];
        let dy_d = vec![0.01f32; m * d];
        let dy_ff = vec![0.01f32; m * ff];
        let dy_kv = vec![0.01f32; m * 256];
        let iters = 20usize;
        let t0 = Instant::now();
        unsafe {
            for step in 0..iters {
                for p in &p2 { let _ = dev.raw_memset_async(p.d_dw_f32, 0, p.w.len() * 4); }
                let _ = k2.linear_fwd_adapted(dev, &x_eh, &ad_eh, &p2, m).unwrap();
                let _ = k2.linear_bwd_adapted(dev, &x_eh, &dy_d, &ad_eh, &p2, m, true).unwrap();
                for _ in 0..3 {
                    let _ = k2.linear_fwd_adapted(dev, &x_d, &ad_dd, &p2, m).unwrap();
                    let _ = k2.linear_bwd_adapted(dev, &x_d, &dy_d, &ad_dd, &p2, m, true).unwrap();
                }
                for _ in 0..2 {
                    let _ = k2.linear_fwd_adapted(dev, &x_d, &ad_fd, &p2, m).unwrap();
                    let _ = k2.linear_bwd_adapted(dev, &x_d, &dy_ff, &ad_fd, &p2, m, true).unwrap();
                }
                let _ = k2.linear_fwd_adapted(dev, &x_ff, &ad_df, &p2, m).unwrap();
                let _ = k2.linear_bwd_adapted(dev, &x_ff, &dy_d, &ad_df, &p2, m, true).unwrap();
                for _ in 0..2 {
                    let _ = k2.linear_fwd(dev, &x_d, &p2[9], m).unwrap();
                    let _ = k2.linear_bwd(dev, &x_d, &dy_kv, &mut p2[9], m, true).unwrap();
                }
                for p in &p2 {
                    k2.launch_adamw(dev, p, 2e-4, 0.9, 0.95, 1e-8, 1e-4, step + 1);
                }
                dev.raw_stream_sync().unwrap();
            }
        }
        let p2_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        for ad in [&mut ad_eh, &mut ad_dd, &mut ad_fd, &mut ad_df] { ad.free_gpu(dev); }
        for p in &mut p2 { p.free_gpu(dev); }
        k2.unload(dev);

        // 2) Phase-1 Streaming + CPU AdamW on exact same Glimmer 30B linear shapes
        let k1 = GpuTrainKernels::compile(dev, max_dim, m, true).unwrap();
        let mut p_eh_s = ParamOptBuf::new("eh_proj", true, 4 * d, d, vec![0.001f32; d * 4 * d]);
        let mut p_dd_s = ParamOptBuf::new("wq", true, d, d, vec![0.001f32; d * d]);
        let mut p_fd_s = ParamOptBuf::new("w_gate", true, d, ff, vec![0.001f32; ff * d]);
        let mut p_df_s = ParamOptBuf::new("w_down", true, ff, d, vec![0.001f32; d * ff]);
        let mut p_kv_s = ParamOptBuf::new("wk", true, d, 256, vec![0.001f32; 256 * d]);
        for p in [&mut p_dd_s, &mut p_fd_s, &mut p_df_s, &mut p_kv_s] {
            p.alloc_gpu_mirror(dev).unwrap();
        }
        let iters_p1 = 3usize;
        let t1 = Instant::now();
        unsafe {
            for step in 0..iters_p1 {
                let _ = k1.linear_fwd(dev, &x_eh, &p_eh_s, m).unwrap();
                let _ = k1.linear_bwd(dev, &x_eh, &dy_d, &mut p_eh_s, m, true).unwrap();
                for _ in 0..3 {
                    let _ = k1.linear_fwd(dev, &x_d, &p_dd_s, m).unwrap();
                    let _ = k1.linear_bwd(dev, &x_d, &dy_d, &mut p_dd_s, m, true).unwrap();
                }
                for _ in 0..2 {
                    let _ = k1.linear_fwd(dev, &x_d, &p_fd_s, m).unwrap();
                    let _ = k1.linear_bwd(dev, &x_d, &dy_ff, &mut p_fd_s, m, true).unwrap();
                }
                let _ = k1.linear_fwd(dev, &x_ff, &p_df_s, m).unwrap();
                let _ = k1.linear_bwd(dev, &x_ff, &dy_d, &mut p_df_s, m, true).unwrap();
                for _ in 0..2 {
                    let _ = k1.linear_fwd(dev, &x_d, &p_kv_s, m).unwrap();
                    let _ = k1.linear_bwd(dev, &x_d, &dy_kv, &mut p_kv_s, m, true).unwrap();
                }
                p_eh_s.apply_adamw(2e-4, 0.9, 0.95, 1e-8, 1e-4, step + 1, false, true);
                for _ in 0..3 { p_dd_s.apply_adamw(2e-4, 0.9, 0.95, 1e-8, 1e-4, step + 1, false, true); p_dd_s.push_f16_async_only(dev); }
                for _ in 0..2 { p_fd_s.apply_adamw(2e-4, 0.9, 0.95, 1e-8, 1e-4, step + 1, false, true); p_fd_s.push_f16_async_only(dev); }
                p_df_s.apply_adamw(2e-4, 0.9, 0.95, 1e-8, 1e-4, step + 1, false, true); p_df_s.push_f16_async_only(dev);
                for _ in 0..2 { p_kv_s.apply_adamw(2e-4, 0.9, 0.95, 1e-8, 1e-4, step + 1, false, true); p_kv_s.push_f16_async_only(dev); }
                dev.raw_stream_sync().unwrap();
            }
        }
        let p1_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters_p1 as f64;
        for p in [&mut p_dd_s, &mut p_fd_s, &mut p_df_s, &mut p_kv_s] { p.free_gpu(dev); }
        k1.unload(dev);
        eprintln!(
            "glimmer30b_linear_opt_bench (d={d}, ff={ff}, m={m}): phase1_streaming_cpu_adamw={p1_ms:.2} ms/step -> phase2_q8_diag_lora_gpu_adamw={p2_ms:.2} ms/step ({:.1}x speedup)",
            p1_ms / p2_ms
        );
    }

    #[test]
    #[ignore]
    fn trainer_kernel_timing() {
        let d = 2560usize;
        let x = vec![0.01f32; 4 * d];
        let w = vec![0.001f32; d * 4 * d];
        let dy = vec![0.01f32; d];
        let mut dw = vec![0.0f32; d * 4 * d];
        for (name, f) in [
            ("mat_fwd eh m=1", 0u8),
            ("mat_bwd eh m=1", 1u8),
        ] {
            let t0 = Instant::now();
            let iters = 20;
            for _ in 0..iters {
                if f == 0 {
                    std::hint::black_box(mat_fwd_cpu(&x, &w, 1, d, 4 * d));
                } else {
                    std::hint::black_box(mat_bwd_cpu(&x, &dy, &w, &mut dw, 1, d, 4 * d));
                }
            }
            eprintln!("{}: {:.2} ms/iter", name, t0.elapsed().as_secs_f64() * 1000.0 / iters as f64);
        }
        let mut p = ParamOptBuf::new("eh_proj", true, 4 * d, d, vec![0.001f32; d * 4 * d]);
        for v in p.g.iter_mut() {
            *v = 0.01;
        }
        let t0 = Instant::now();
        let iters = 20;
        for i in 0..iters {
            for v in p.g.iter_mut() {
                *v = 0.01;
            }
            p.apply_adamw(2e-4, 0.9, 0.95, 1e-8, 1e-4, i + 1, false, true);
        }
        eprintln!(
            "adamw eh_proj ({} elems): {:.2} ms/iter",
            d * 4 * d,
            t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
        );
    }
}









#[cfg(test)]
mod phase3_tests {
    use super::*;

    #[test]
    fn fit_q8_lora_ranks_smooth_step_retains_7m_params_on_glimmer30b_budget() {
        let cfg = AutoMtpConfig {
            arch: crate::model::ModelArch::MuseGlimmer,
            embd_norm: false,
            base_layers: 52,
            tap_layers: [26, 39, 51],
            n_embd: 6656,
            n_heads: 52,
            n_kv_heads: 2,
            head_dim: 128,
            ffn_dim: 7680,
            rms_eps: 1e-5,
            post_norm_eps: 1e-5,
            rope_dim: 128,
            rope_freq_base: 10000.0,
            rope_is_norm: false,
            uses_rope: true,
            sliding_window: 512,
            attn_scale: 1.0 / (128.0f32).sqrt(),
            ffn_use_gelu: false,
            v_unit_norm: false,
            embd_scale: 1.0,
            logit_scale: 1.0,
            final_logit_softcap: 0.0,
        };
        let (q8_64, tr_64, adam_64) =
            q8_lora_footprint(&cfg, false, false, false, false, false, false, 64, 32);
        let tight_budget = (q8_64 + adam_64).saturating_sub(1024);
        let (fit_eh, fit_lo) =
            fit_q8_lora_ranks_to_budget(&cfg, false, false, 64, 32, tight_budget);
        assert_eq!(
            (fit_eh, fit_lo),
            (56, 28),
            "smooth (8,4) step must retain (56,28) instead of halving to (32,16)"
        );
        let (q8_fit, tr_fit, adam_fit) =
            q8_lora_footprint(&cfg, false, false, true, true, false, false, fit_eh, fit_lo);
        assert!(q8_fit + adam_fit <= tight_budget + 256 * 1024);
        assert!(
            tr_fit > 6_800_000 && tr_fit < tr_64,
            "expected ~7.02M trainable params at (56,28), got {tr_fit}"
        );
    }

    #[test]
    fn eagle_feature_loss_grad_matches_finite_difference() {
        let d = 128usize;
        let pred: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.13).sin() * 0.8 + 0.1).collect();
        let target: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.09 + 0.4).cos() * 0.7 - 0.05).collect();
        let (loss0, grad) = HybridCpuGpuTrainer::eagle_feature_loss_and_grad(&pred, &target, 0.25, 0.10);
        assert!(loss0.is_finite() && loss0 > 0.0);
        assert_eq!(grad.len(), d);
        let eps = 1.0e-3f32;
        let mut max_err = 0.0f32;
        for i in 0..d {
            let mut p_plus = pred.clone();
            let mut p_minus = pred.clone();
            p_plus[i] += eps;
            p_minus[i] -= eps;
            let (lp, _) = HybridCpuGpuTrainer::eagle_feature_loss_and_grad(&p_plus, &target, 0.25, 0.10);
            let (lm, _) = HybridCpuGpuTrainer::eagle_feature_loss_and_grad(&p_minus, &target, 0.25, 0.10);
            let num_g = (lp - lm) / (2.0 * eps);
            let err = (grad[i] - num_g).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(max_err < 1.5e-3, "eagle_feature_loss_and_grad finite-diff max_err={max_err}");
    }

    #[test]
    fn subspace_kl_batch_gpu_cpu_parity_and_focal_margin_hinge() {
        let (vocab, d) = (128usize, 64usize);
        let mut out_w = vec![0.0f32; vocab * d];
        for v in 0..vocab {
            for j in 0..d {
                out_w[v * d + j] = (((v * 17 + j * 13) % 97) as f32 / 97.0 - 0.5) * 0.4;
            }
            out_w[v * d + (v % d)] += 0.9;
        }
        let gbytes = crate::gguf::GgufBuilder::new()
            .kv_str("general.architecture", "llama")
            .tensor_f32("token_embd.weight", vec![d, vocab], &out_w)
            .tensor_f32("output.weight", vec![d, vocab], &out_w)
            .build();
        let tmp_g = std::env::temp_dir().join(format!("ferrum_p3_klbatch_{}.gguf", std::process::id()));
        std::fs::write(&tmp_g, &gbytes).unwrap();
        let gguf = Arc::new(GgufModelFile::open(&tmp_g).unwrap());
        let _ = std::fs::remove_file(&tmp_g);

        let cfg = AutoMtpConfig {
            arch: crate::model::ModelArch::Llama,
            base_layers: 4,
            tap_layers: [2, 3, 3],
            n_embd: d,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            ffn_dim: 128,
            rms_eps: 1e-5,
            post_norm_eps: 1e-5,
            embd_norm: false,
            rope_dim: 16,
            rope_freq_base: 10000.0,
            rope_is_norm: false,
            uses_rope: true,
            sliding_window: 16,
            attn_scale: 0.25,
            ffn_use_gelu: false,
            v_unit_norm: false,
            embd_scale: 1.0,
            logit_scale: 1.0,
            final_logit_softcap: 0.0,
        };

        let eng = crate::HybridEngine::init(crate::BackendChoice::Auto, None, 1, None);
        let dev_opt = eng.gpu.as_ref().and_then(|g| g.as_stream_device());
        let gpu_k = dev_opt.and_then(|dev| GpuTrainKernels::compile(dev, 128, 16, false).ok());

        let mut tr = HybridCpuGpuTrainer {
            cfg,
            arch_str: "llama".to_string(),
            cpu_pool: Arc::new(CpuPool::new(2)),
            params: Vec::new(),
            idx_ag: None,
            idx_qn: None,
            idx_kn: None,
            idx_pan: None,
            idx_pfn: None,
            q8_adapters: Vec::new(),
            q8_lora_active: false,
            base_gguf: gguf,
            vocab_size: vocab,
            out_tensor_name: "output.weight".to_string(),
            neg_pool: (40..104).collect(),
            step_count: 0,
            gpu_k,
            force_cpu: false,
            use_gpu: dev_opt.is_some(),
            gpu_adamw: false,
            resident_dirty: false,
            micro_batch: 16,
            emb_cache: std::collections::HashMap::new(),
            out_f16_cache: std::collections::HashMap::new(),
            out_f32_cache: std::collections::HashMap::new(),
        };

        let mut samples = Vec::new();
        for b in 0..4usize {
            let mut ids = [0u32; FRMT_TOP_K];
            let mut logits = [0.0f32; FRMT_TOP_K];
            for k in 0..FRMT_TOP_K {
                ids[k] = ((b * 3 + k) % 36) as u32;
                logits[k] = if k == 0 { 8.0 } else { 4.5 - 0.1 * (k as f32) };
            }
            samples.push(FrmtSample {
                seq_id: 1,
                pos: b as u32,
                cur_tok: 0,
                target_tok: ids[0],
                next_tok: ids[1],
                tail_lse: 1.0,
                priority: 1.0,
                flags: 0,
                taps_f32: vec![0.0; 3 * d],
                top32_ids: ids,
                top32_logits: logits,
            });
        }
        let hvecs: Vec<Vec<f32>> = (0..4)
            .map(|b| (0..d).map(|j| ((b * 7 + j) as f32 * 0.11).sin() * 0.3).collect())
            .collect();
        let hrefs: Vec<&[f32]> = hvecs.iter().map(|v| v.as_slice()).collect();
        let idxs = [0usize, 1, 2, 3];

        let (kl_cpu0, dh_cpu0, hits_cpu0) = tr.subspace_kl_batch(None, &hrefs, &samples, &idxs, 1.0, 0.0);
        let (kl_cpu_m, dh_cpu_m, _) = tr.subspace_kl_batch(None, &hrefs, &samples, &idxs, 1.0, 0.25);
        assert!(
            (kl_cpu_m - kl_cpu0).abs() < 1e-5,
            "reported KL telemetry must remain pure KL divergence (kl_m={kl_cpu_m}, kl0={kl_cpu0})"
        );
        // Gradient with margin hinge must pull harder toward -w_top1 + w_runner_up
        let top1_id = samples[0].top32_ids[0] as usize;
        let w_top1 = &out_w[top1_id * d..(top1_id + 1) * d];
        let proj0: f32 = dh_cpu0[0].iter().zip(w_top1.iter()).map(|(g, w)| g * w).sum();
        let projm: f32 = dh_cpu_m[0].iter().zip(w_top1.iter()).map(|(g, w)| g * w).sum();
        assert!(
            projm < proj0,
            "margin hinge must push h_norm more strongly toward w_top1 (negative grad dot): projm={projm} vs proj0={proj0}"
        );

        if let Some(dev) = dev_opt {
            let (kl_gpu_m, dh_gpu_m, hits_gpu) =
                tr.subspace_kl_batch(Some(dev), &hrefs, &samples, &idxs, 1.0, 0.25);
            let (kl_cpu_chk, _, hits_cpu_chk) =
                tr.subspace_kl_batch(None, &hrefs, &samples, &idxs, 1.0, 0.25);
            assert_eq!(hits_gpu, hits_cpu_chk);
            assert!((kl_gpu_m - kl_cpu_chk).abs() < 2.5e-2, "kl_gpu={kl_gpu_m} vs kl_cpu={kl_cpu_chk}");
            for b in 0..4 {
                for j in 0..d {
                    let diff = (dh_gpu_m[b][j] - dh_cpu_m[b][j]).abs();
                    assert!(diff < 1.5e-2, "dh mismatch b={b} j={j}: diff={diff}");
                }
            }
            let _ = hits_cpu0;
        }
        if let (Some(dev), Some(k)) = (dev_opt, tr.gpu_k) {
            k.unload(dev);
        }
    }

    #[test]
    #[ignore]
    fn phase3_vs_phase2_full_glimmer30b_step_breakdown_bench() {
        let eng = crate::HybridEngine::init(crate::BackendChoice::Auto, None, 1, None);
        let Some(dev) = eng.gpu.as_ref().and_then(|g| g.as_stream_device()) else {
            eprintln!("no stream GPU available");
            return;
        };
        let (d, ff, m, m_pref, u_sub) = (6656usize, 7680usize, 16usize, 28usize, 480usize);
        let (r_eh, r_lo) = (56usize, 28usize);
        let max_dim = d.max(ff);
        let k = GpuTrainKernels::compile(dev, max_dim, m, false).unwrap();

        let mut p = vec![
            ParamOptBuf::new("eh_diag4", true, 4 * d, 1, vec![0.25f32; 4 * d]),
            ParamOptBuf::new("eh_a", true, 4 * d, r_eh, vec![0.01f32; r_eh * 4 * d]),
            ParamOptBuf::new("eh_b", true, r_eh, d, vec![0.01f32; d * r_eh]),
            ParamOptBuf::new("q_a", true, d, r_lo, vec![0.01f32; r_lo * d]),
            ParamOptBuf::new("q_b", true, r_lo, d, vec![0.01f32; d * r_lo]),
            ParamOptBuf::new("ff_a", true, d, r_lo, vec![0.01f32; r_lo * d]),
            ParamOptBuf::new("ff_b", true, r_lo, ff, vec![0.01f32; ff * r_lo]),
            ParamOptBuf::new("dn_a", true, ff, r_lo, vec![0.01f32; r_lo * ff]),
            ParamOptBuf::new("dn_b", true, r_lo, d, vec![0.01f32; d * r_lo]),
            ParamOptBuf::new("wk", true, d, 256, vec![0.01f32; 256 * d]),
            ParamOptBuf::new("wv", true, d, 256, vec![0.01f32; 256 * d]),
        ];
        for buf in &mut p {
            buf.alloc_gpu(dev).unwrap();
            buf.alloc_gpu_resident(dev).unwrap();
        }
        let mut w_u_f16 = vec![0u16; u_sub * d];

        let mut ad_eh = Q8LoraAdapter {
            slot_idx: 0, cols: 4 * d, rows: d, rank: r_eh, lora_scale: 2.0,
            q8_bytes: Vec::new(), d_w_q8: std::ptr::null_mut(), diag_idx: Some(0), lora_a_idx: 1, lora_b_idx: 2,
        };
        let mut ad_dd = Q8LoraAdapter {
            slot_idx: 1, cols: d, rows: d, rank: r_lo, lora_scale: 2.0,
            q8_bytes: crate::auto_mtp::encode_q8_0_matrix(&vec![0.01f32; d * d], d, d),
            d_w_q8: std::ptr::null_mut(), diag_idx: None, lora_a_idx: 3, lora_b_idx: 4,
        };
        let mut ad_fd = Q8LoraAdapter {
            slot_idx: 2, cols: d, rows: ff, rank: r_lo, lora_scale: 2.0,
            q8_bytes: crate::auto_mtp::encode_q8_0_matrix(&vec![0.01f32; ff * d], d, ff),
            d_w_q8: std::ptr::null_mut(), diag_idx: None, lora_a_idx: 5, lora_b_idx: 6,
        };
        let mut ad_df = Q8LoraAdapter {
            slot_idx: 3, cols: ff, rows: d, rank: r_lo, lora_scale: 2.0,
            q8_bytes: crate::auto_mtp::encode_q8_0_matrix(&vec![0.01f32; d * ff], ff, d),
            d_w_q8: std::ptr::null_mut(), diag_idx: None, lora_a_idx: 7, lora_b_idx: 8,
        };
        for ad in [&mut ad_eh, &mut ad_dd, &mut ad_fd, &mut ad_df] {
            ad.alloc_gpu(dev).unwrap();
        }

        // Empirically prove Phase-2 scratch overflow at m_pref=28 > 18!
        let x_eh_28 = vec![0.01f32; m_pref * 4 * d];
        let overflow_res = unsafe { k.linear_fwd_adapted(dev, &x_eh_28, &ad_eh, &p, m_pref) };
        assert!(overflow_res.is_err(), "m=28 unchunked 4*d input must trigger scratch overflow in Phase-2");

        // Phase-2 CPU prefix fallback (12 un-deduplicated chains of m=28 falling back to CPU mat_fwd_cpu)
        let w_kv_cpu = vec![0.01f32; 256 * d];
        let w_eh_lora_a = vec![0.01f32; r_eh * 4 * d];
        let w_eh_lora_b = vec![0.01f32; d * r_eh];
        let x_d_28 = vec![0.01f32; m_pref * d];
        let t_p2_pref = Instant::now();
        for _ in 0..12 {
            let tmp_a = mat_fwd_cpu(&x_eh_28, &w_eh_lora_a, m_pref, r_eh, 4 * d);
            std::hint::black_box(mat_fwd_cpu(&tmp_a, &w_eh_lora_b, m_pref, d, r_eh));
            std::hint::black_box(mat_fwd_cpu(&x_d_28, &w_kv_cpu, m_pref, 256, d));
            std::hint::black_box(mat_fwd_cpu(&x_d_28, &w_kv_cpu, m_pref, 256, d));
        }
        let p2_pref_ms = t_p2_pref.elapsed().as_secs_f64() * 1000.0;

        // Phase-2 single-threaded 32 x 96 Q8_0 row dequant + dot + axpy on output.weight (d=6656)
        let q8_sub_96 = crate::auto_mtp::encode_q8_0_matrix(&vec![0.01f32; 96 * d], d, 96);
        let rb = (d / 32) * 34;
        let h_vec = vec![0.01f32; d];
        let t_p2_kl = Instant::now();
        let mut row_buf = vec![0.0f32; d];
        let mut dh_acc = vec![0.0f32; d];
        let mut acc_dot = 0.0f32;
        for _ in 0..32 {
            for r in 0..96 {
                dequantize_row(GgmlType::Q8_0, &q8_sub_96[r * rb..(r + 1) * rb], &mut row_buf);
                let mut s = 0.0f32;
                for c in 0..d { s += row_buf[c] * h_vec[c]; }
                acc_dot += s;
                let g = 0.001f32 * s;
                for c in 0..d { dh_acc[c] += g * row_buf[c]; }
            }
        }
        std::hint::black_box((acc_dot, &dh_acc));
        let p2_kl_ms = t_p2_kl.elapsed().as_secs_f64() * 1000.0;

        // Phase-3 full 2-step EAGLE rollout + deduplicated chunked GPU prefix (16+12) + parallel dequant & GPU subspace KL + EAGLE feature loss + GPU AdamW
        let x_eh = vec![0.01f32; m * 4 * d];
        let x_d = vec![0.01f32; m * d];
        let x_ff = vec![0.01f32; m * ff];
        let dy_d = vec![0.01f32; m * d];
        let dy_ff = vec![0.01f32; m * ff];
        let dy_kv = vec![0.01f32; m * 256];
        let dy_sub = vec![0.01f32; m * u_sub];
        let q8_sub_u = crate::auto_mtp::encode_q8_0_matrix(&vec![0.01f32; u_sub * d], d, u_sub);

        let iters = 10usize;
        let mut p3_pref_ms = 0.0f64;
        let mut p3_rollout_ms = 0.0f64;
        let mut p3_kl_ms = 0.0f64;
        let mut p3_adamw_ms = 0.0f64;

        unsafe {
            for step in 0..iters {
                for buf in &p { let _ = dev.raw_memset_async(buf.d_dw_f32, 0, buf.w.len() * 4); }

                let t0 = Instant::now();
                for chunk_m in [16usize, 12usize] {
                    let _ = k.linear_fwd_adapted(dev, &x_eh[..chunk_m * 4 * d], &ad_eh, &p, chunk_m).unwrap();
                    let _ = k.linear_fwd(dev, &x_d[..chunk_m * d], &p[9], chunk_m).unwrap();
                    let _ = k.linear_fwd(dev, &x_d[..chunk_m * d], &p[10], chunk_m).unwrap();
                }
                dev.raw_stream_sync().unwrap();
                p3_pref_ms += t0.elapsed().as_secs_f64() * 1000.0;

                let t1 = Instant::now();
                let adapt_arr = [
                    Q8LoraAdapter {
                        slot_idx: 0, cols: 4 * d, rows: d, rank: r_eh, lora_scale: 2.0,
                        q8_bytes: Vec::new(), d_w_q8: ad_eh.d_w_q8, diag_idx: Some(0), lora_a_idx: 1, lora_b_idx: 2,
                    },
                    Q8LoraAdapter {
                        slot_idx: 1, cols: d, rows: d, rank: r_lo, lora_scale: 2.0,
                        q8_bytes: Vec::new(), d_w_q8: ad_dd.d_w_q8, diag_idx: None, lora_a_idx: 3, lora_b_idx: 4,
                    },
                    Q8LoraAdapter {
                        slot_idx: 2, cols: d, rows: ff, rank: r_lo, lora_scale: 2.0,
                        q8_bytes: Vec::new(), d_w_q8: ad_fd.d_w_q8, diag_idx: None, lora_a_idx: 5, lora_b_idx: 6,
                    },
                    Q8LoraAdapter {
                        slot_idx: 3, cols: ff, rows: d, rank: r_lo, lora_scale: 2.0,
                        q8_bytes: Vec::new(), d_w_q8: ad_df.d_w_q8, diag_idx: None, lora_a_idx: 7, lora_b_idx: 8,
                    },
                ];
                for _roll in 0..2 {
                    let _ = k.linear_fwd_adapted(dev, &x_eh, &adapt_arr[0], &p, m).unwrap();
                    let _ = k.linear_fwd_shared_x_params(dev, &x_d, d, m, &[1, 1, 9, 10], &adapt_arr, &p).unwrap();
                    let _ = k.linear_fwd_adapted(dev, &x_d, &adapt_arr[1], &p, m).unwrap();
                    let _ = k.linear_fwd_shared_x_params(dev, &x_d, d, m, &[2, 2], &adapt_arr, &p).unwrap();
                    let _ = k.linear_fwd_adapted(dev, &x_ff, &adapt_arr[3], &p, m).unwrap();

                    let _ = k.linear_bwd_adapted(dev, &x_ff, &dy_d, &adapt_arr[3], &p, m, true).unwrap();
                    let _ = k.linear_bwd_shared_x_sum_params(
                        dev, &x_d, d, m, &[(2, &dy_ff), (2, &dy_ff)], &adapt_arr, &p, true,
                    ).unwrap();
                    let _ = k.linear_bwd_adapted(dev, &x_d, &dy_d, &adapt_arr[1], &p, m, true).unwrap();
                    let _ = k.linear_bwd_shared_x_sum_params(
                        dev, &x_d, d, m,
                        &[(1, &dy_d), (1, &dy_d), (9, &dy_kv), (10, &dy_kv)],
                        &adapt_arr, &p, true,
                    ).unwrap();
                    let _ = k.linear_bwd_adapted(dev, &x_eh, &dy_d, &adapt_arr[0], &p, m, true).unwrap();
                }
                for b in 0..m {
                    let sl = &x_d[b * d..(b + 1) * d];
                    std::hint::black_box(HybridCpuGpuTrainer::eagle_feature_loss_and_grad(sl, sl, 0.25, 0.10));
                }
                dev.raw_stream_sync().unwrap();
                p3_rollout_ms += t1.elapsed().as_secs_f64() * 1000.0;

                let t2 = Instant::now();
                let q8_ref = &q8_sub_u;
                let rows_per = (u_sub + 7) / 8;
                std::thread::scope(|sc| {
                    for (ci, chunk_f16) in w_u_f16.chunks_mut(rows_per * d).enumerate() {
                        let r0 = ci * rows_per;
                        let r_cnt = chunk_f16.len() / d;
                        sc.spawn(move || {
                            let mut tmp = vec![0.0f32; d];
                            for lr in 0..r_cnt {
                                let r = r0 + lr;
                                dequantize_row(GgmlType::Q8_0, &q8_ref[r * rb..(r + 1) * rb], &mut tmp);
                                let dst = &mut chunk_f16[lr * d..(lr + 1) * d];
                                for c in 0..d {
                                    dst[c] = f32_to_f16(tmp[c]);
                                }
                            }
                        });
                    }
                });
                for _roll in 0..2 {
                    let _ = k.subspace_logits_fwd(dev, &x_d, &w_u_f16, m, u_sub, d).unwrap();
                    let _ = k.subspace_grad_bwd(dev, &dy_sub, m, u_sub, d).unwrap();
                }
                dev.raw_stream_sync().unwrap();
                p3_kl_ms += t2.elapsed().as_secs_f64() * 1000.0;

                let t3 = Instant::now();
                for buf in &p {
                    k.launch_adamw(dev, buf, 4e-4, 0.9, 0.95, 1e-8, 1e-4, step + 1);
                }
                dev.raw_stream_sync().unwrap();
                p3_adamw_ms += t3.elapsed().as_secs_f64() * 1000.0;
            }
        }
        p3_pref_ms /= iters as f64;
        p3_rollout_ms /= iters as f64;
        p3_kl_ms /= iters as f64;
        p3_adamw_ms /= iters as f64;
        let p3_total_ms = p3_pref_ms + p3_rollout_ms + p3_kl_ms + p3_adamw_ms;
        let p2_est_total_ms = p2_pref_ms + p3_rollout_ms + p2_kl_ms + p3_adamw_ms;

        for ad in [&mut ad_eh, &mut ad_dd, &mut ad_fd, &mut ad_df] { ad.free_gpu(dev); }
        for buf in &mut p { buf.free_gpu(dev); }
        k.unload(dev);

        eprintln!(
            "PHASE3_GLIMMER30B_BENCH_JSON={{\"p2_cpu_pref_ms\":{p2_pref_ms:.2},\"p2_cpu_kl_ms\":{p2_kl_ms:.2},\"p2_total_ms\":{p2_est_total_ms:.2},\"p3_gpu_pref_ms\":{p3_pref_ms:.2},\"p3_rollout_2step_ms\":{p3_rollout_ms:.2},\"p3_gpu_kl_ms\":{p3_kl_ms:.2},\"p3_adamw_ms\":{p3_adamw_ms:.2},\"p3_total_ms\":{p3_total_ms:.2}}}"
        );
    }

    #[test]
    fn phase4_short_16step_fast_convergence_and_glimmer30b_e2e_step_bench() {
        use crate::gguf::{GgufBuilder, GgufValue};
        use crate::tiered_store::FrmtSample;

        // Part A: Verify 16-step short-budget convergence + dequant cache population & cleanup.
        {
            let (d, ff, vocab) = (128usize, 256usize, 96usize);
            let mut seed = 0x4005_9001u64;
            let mut rf = || -> f32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((seed >> 33) as i32 % 1000) - 500) as f32 * 0.0005
            };
            let mut rvec = |n: usize| -> Vec<f32> { (0..n).map(|_| rf()).collect() };
            let ones = |n: usize| -> Vec<f32> { vec![1.0f32; n] };
            let toks: Vec<GgufValue> = (0..vocab).map(|i| GgufValue::Str(format!("w{i}"))).collect();
            let dir = std::env::temp_dir().join(format!("ferrum_p4_16step_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let base_p = dir.join("base.gguf");
            let init_p = dir.join("init.gguf");
            let mut gb = GgufBuilder::new()
                .kv_str("general.architecture", "muse-glimmer")
                .kv_u32("muse-glimmer.context_length", 128)
                .kv_u32("muse-glimmer.embedding_length", d as u32)
                .kv_u32("muse-glimmer.block_count", 4)
                .kv_u32("muse-glimmer.feed_forward_length", ff as u32)
                .kv_u32("muse-glimmer.attention.head_count", 4)
                .kv_u32("muse-glimmer.attention.head_count_kv", 2)
                .kv_u32("muse-glimmer.attention.key_length", 32)
                .kv_u32("muse-glimmer.attention.value_length", 32)
                .kv_u32("muse-glimmer.rope.dimension_count", 32)
                .kv_f32("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-6)
                .kv_u32("muse-glimmer.attention.sliding_window", 32)
                .kv_u32("muse-glimmer.full_attention_interval", 2)
                .kv_str("tokenizer.ggml.model", "gpt2")
                .kv_arr("tokenizer.ggml.tokens", toks)
                .kv_u32("tokenizer.ggml.eos_token_id", 1)
                .tensor_f32("token_embd.weight", vec![d, vocab], &rvec(vocab * d))
                .tensor_f32("output_norm.weight", vec![d], &ones(d))
                .tensor_f32("output.weight", vec![d, vocab], &rvec(vocab * d));
            for l in 0..4 {
                let p = format!("blk.{l}");
                gb = gb
                    .tensor_f32(&format!("{p}.attn_norm.weight"), vec![d], &ones(d))
                    .tensor_f32(&format!("{p}.attn_q.weight"), vec![d, d], &rvec(d * d))
                    .tensor_f32(&format!("{p}.attn_k.weight"), vec![d, 64], &rvec(d * 64))
                    .tensor_f32(&format!("{p}.attn_v.weight"), vec![d, 64], &rvec(d * 64))
                    .tensor_f32(&format!("{p}.attn_gate.weight"), vec![d, d], &rvec(d * d))
                    .tensor_f32(&format!("{p}.attn_output.weight"), vec![d, d], &rvec(d * d))
                    .tensor_f32(&format!("{p}.ffn_norm.weight"), vec![d], &ones(d))
                    .tensor_f32(&format!("{p}.ffn_gate.weight"), vec![d, ff], &rvec(d * ff))
                    .tensor_f32(&format!("{p}.ffn_up.weight"), vec![d, ff], &rvec(d * ff))
                    .tensor_f32(&format!("{p}.ffn_down.weight"), vec![ff, d], &rvec(ff * d));
            }
            std::fs::write(&base_p, gb.build()).unwrap();
            crate::auto_mtp::scaffold_sidecar(&base_p, &init_p, 0.5).unwrap();
            let eng = crate::HybridEngine::init(crate::BackendChoice::Auto, None, 1, None);
            let mut opts = crate::model::LoadOptions::default();
            opts.n_ctx = 128;
            opts.n_slots = 1;
            let model = crate::model::Model::load(&base_p, eng, opts, None).unwrap();
            let ring_p = dir.join("ring.frmt");
            let mut ring = crate::tiered_store::FrmtMmapRing::open_or_create(Some(&ring_p), d, 0, 4 * 1024 * 1024, 4 * 1024 * 1024).unwrap();
            let prompts = vec!["w2 w3 w4 w5 w6".to_string(), "w7 w8 w9 w10 w11".to_string(), "w12 w13 w14 w15 w16".to_string()];
            let _ = extract_to_ring(&model, &mut ring, &prompts, 12, 64).unwrap();
            let samples = ring.load_all(64);
            let mut tr = HybridCpuGpuTrainer::from_model_with_q8_lora(
                &model,
                &init_p,
                false,
                4,
                Some(Q8LoraConfig { enabled: true, eh_rank: 16, lora_rank: 8 }),
            ).unwrap();
            let dev = if tr.use_gpu { model.engine.gpu.as_ref().and_then(|g| g.as_stream_device()) } else { None };
            let m16 = tr.train_loop(dev, &samples, 16, 16, 4e-4, 2, &|| false);
            eprintln!(
                "PHASE4_16STEP_CONV_JSON={{\"init_kl\":{:.5},\"final_kl\":{:.5},\"val_kl\":{:.5},\"tau_sim\":{:.4},\"ms_per_step\":{:.2}}}",
                m16.initial_kl, m16.final_kl, m16.val_kl, m16.tau_sim, m16.ms_per_step()
            );
            assert!(m16.val_kl < m16.initial_kl, "16-step Q8+LoRA must reduce val_kl: {} -> {}", m16.initial_kl, m16.val_kl);
            assert!(tr.params_all_finite(dev));
            assert!(
                tr.emb_cache.len() <= 2048 && tr.out_f16_cache.len() <= 4096 && tr.out_f32_cache.len() <= 4096,
                "train_loop must bound persistent dequant caches"
            );
            tr.release_gpu(dev);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // Part B: Full end-to-end `HybridCpuGpuTrainer::train_one_step` + 16-step `train_loop` benchmark
        // at exact Muse-Glimmer 30B sidecar geometry (`d=6656, ff=7680, n_heads=52, n_kv=2, hd=128, vocab_sub=512`)!
        let eng = crate::HybridEngine::init(crate::BackendChoice::Auto, None, 1, None);
        let Some(dev) = eng.gpu.as_ref().and_then(|g| g.as_stream_device()) else {
            return;
        };
        if dev.free_vram() < 1200 * 1024 * 1024 {
            return;
        }
        let (d, ff, vocab) = (6656usize, 7680usize, 512usize);
        let q6_row_bytes = GgmlType::Q6K.row_bytes(d);
        let q4_row_bytes = GgmlType::Q4K.row_bytes(d);
        let mut emb_raw = vec![0u8; vocab * q4_row_bytes];
        let mut out_raw = vec![0u8; vocab * q6_row_bytes];
        for (i, b) in emb_raw.iter_mut().enumerate() { *b = ((i.wrapping_mul(17)) & 0x3f) as u8; }
        for (i, b) in out_raw.iter_mut().enumerate() { *b = ((i.wrapping_mul(29)) & 0x3f) as u8; }
        for r in 0..vocab {
            let e0 = r * q4_row_bytes;
            for sb in 0..(d / 256) {
                let o = e0 + sb * 144;
                emb_raw[o..o + 2].copy_from_slice(&0x2400u16.to_le_bytes());
                emb_raw[o + 2..o + 4].copy_from_slice(&0x2000u16.to_le_bytes());
            }
            let u0 = r * q6_row_bytes;
            for sb in 0..(d / 256) {
                let o = u0 + sb * 210 + 208;
                out_raw[o..o + 2].copy_from_slice(&0x2400u16.to_le_bytes());
            }
        }
        let gbytes = GgufBuilder::new()
            .kv_str("general.architecture", "muse-glimmer")
            .tensor_raw("token_embd.weight", vec![d, vocab], GgmlType::Q4K, emb_raw)
            .tensor_raw("output.weight", vec![d, vocab], GgmlType::Q6K, out_raw)
            .build();
        let dir2 = std::env::temp_dir().join(format!("ferrum_p4_glim30b_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir2);
        std::fs::create_dir_all(&dir2).unwrap();
        let gp = dir2.join("glim30b_stub.gguf");
        std::fs::write(&gp, gbytes).unwrap();
        let base_gguf = Arc::new(GgufModelFile::open(&gp).unwrap());

        let cfg = AutoMtpConfig {
            arch: crate::model::ModelArch::MuseGlimmer,
            base_layers: 52,
            tap_layers: [2, 26, 51],
            n_embd: d,
            n_heads: 52,
            n_kv_heads: 2,
            head_dim: 128,
            ffn_dim: ff,
            rms_eps: 1e-6,
            post_norm_eps: 1e-6,
            embd_norm: false,
            rope_freq_base: 10000.0,
            rope_dim: 128,
            rope_is_norm: false,
            uses_rope: true,
            sliding_window: 512,
            attn_scale: 1.0 / (128.0f32).sqrt(),
            ffn_use_gelu: false,
            v_unit_norm: false,
            embd_scale: 1.0,
            logit_scale: 1.0,
            final_logit_softcap: 0.0,
        };
        let (r_eh, r_lo, kv_dim) = (56usize, 28usize, 256usize);
        let mut params = vec![
            ParamOptBuf::new("tap_norms", true, 3 * d, 1, vec![1.0f32; 3 * d]),
            ParamOptBuf::new("enorm", true, d, 1, vec![1.0f32; d]),
            ParamOptBuf::placeholder("eh_proj", true),
            ParamOptBuf::new("attn_norm", false, d, 1, vec![1.0f32; d]),
            ParamOptBuf::placeholder("wq", false),
            ParamOptBuf::new("wk", false, d, kv_dim, vec![0.002f32; kv_dim * d]),
            ParamOptBuf::new("wv", false, d, kv_dim, vec![0.002f32; kv_dim * d]),
            ParamOptBuf::placeholder("wo", false),
            ParamOptBuf::new("ffn_norm", false, d, 1, vec![1.0f32; d]),
            ParamOptBuf::placeholder("w_gate", false),
            ParamOptBuf::placeholder("w_up", false),
            ParamOptBuf::placeholder("w_down", false),
            ParamOptBuf::new("head_norm", true, d, 1, vec![1.0f32; d]),
            ParamOptBuf::placeholder("w_attn_gate", false),
            ParamOptBuf::new("q_norm", false, 128, 1, vec![1.0f32; 128]),
            ParamOptBuf::new("k_norm", false, 128, 1, vec![1.0f32; 128]),
        ];
        let mut q8_adapters = Vec::new();
        let diag_idx = params.len();
        params.push(ParamOptBuf::new_with_lr("eh_diag", true, 1.5, 4 * d, 1, vec![0.25f32; 4 * d]));
        let eh_a = params.len();
        params.push(ParamOptBuf::new_with_lr("eh_a", true, 1.25, 4 * d, r_eh, kaiming_lora_a(r_eh, 4 * d, 0x11)));
        let eh_b = params.len();
        params.push(ParamOptBuf::new_with_lr("eh_b", true, 1.75, r_eh, d, vec![0.0f32; d * r_eh]));
        q8_adapters.push(Q8LoraAdapter {
            slot_idx: 2, cols: 4 * d, rows: d, q8_bytes: Vec::new(), d_w_q8: std::ptr::null_mut(),
            diag_idx: Some(diag_idx), lora_a_idx: eh_a, lora_b_idx: eh_b, rank: r_eh, lora_scale: 1.0,
        });
        let q8_dd = vec![0u8; d * (d / 32) * 34];
        let q8_fd = vec![0u8; ff * (d / 32) * 34];
        let q8_df = vec![0u8; d * (ff / 32) * 34];
        for &(slot, cols, rows, ref q8b, sd) in &[
            (4usize, d, d, &q8_dd, 0x21u64),
            (7usize, d, d, &q8_dd, 0x22u64),
            (9usize, d, ff, &q8_fd, 0x23u64),
            (10usize, d, ff, &q8_fd, 0x24u64),
            (11usize, ff, d, &q8_df, 0x25u64),
            (13usize, d, d, &q8_dd, 0x26u64),
        ] {
            let ia = params.len();
            params.push(ParamOptBuf::new_with_lr("la", false, 1.25, cols, r_lo, kaiming_lora_a(r_lo, cols, sd)));
            let ib = params.len();
            params.push(ParamOptBuf::new_with_lr("lb", false, 1.75, r_lo, rows, vec![0.0f32; rows * r_lo]));
            q8_adapters.push(Q8LoraAdapter {
                slot_idx: slot, cols, rows, q8_bytes: (*q8b).clone(), d_w_q8: std::ptr::null_mut(),
                diag_idx: None, lora_a_idx: ia, lora_b_idx: ib, rank: r_lo, lora_scale: 1.0,
            });
        }
        let mut tr = HybridCpuGpuTrainer {
            cfg,
            arch_str: "muse-glimmer".to_string(),
            cpu_pool: Arc::new(CpuPool::new(8)),
            params,
            idx_ag: Some(13),
            idx_qn: Some(14),
            idx_kn: Some(15),
            idx_pan: None,
            idx_pfn: None,
            q8_adapters,
            q8_lora_active: true,
            base_gguf,
            vocab_size: vocab,
            out_tensor_name: "output.weight".to_string(),
            neg_pool: (64..320).collect(),
            step_count: 0,
            gpu_k: None,
            force_cpu: false,
            use_gpu: false,
            gpu_adamw: false,
            resident_dirty: false,
            micro_batch: 16,
            emb_cache: std::collections::HashMap::new(),
            out_f16_cache: std::collections::HashMap::new(),
            out_f32_cache: std::collections::HashMap::new(),
        };
        tr.init_or_reacquire_gpu(Some(dev), false);
        assert!(tr.use_gpu && tr.gpu_adamw, "Glimmer-30B E2E trainer must engage GPU + GPU-AdamW");

        let mut samples = Vec::with_capacity(96);
        for i in 0..96usize {
            let mut ids = [0u32; FRMT_TOP_K];
            let mut lgs = [0.0f32; FRMT_TOP_K];
            for k in 0..FRMT_TOP_K {
                ids[k] = ((i * 5 + k * 7) % vocab) as u32;
                lgs[k] = 7.0 - 0.18 * (k as f32);
            }
            samples.push(FrmtSample {
                seq_id: (i / 32) as u32 + 1,
                pos: (i % 32) as u32,
                cur_tok: (i % vocab) as u32,
                target_tok: ids[0],
                next_tok: ids[1],
                flags: 0,
                priority: 2.0,
                tail_lse: 3.5,
                top32_ids: ids,
                top32_logits: lgs,
                taps_f32: vec![0.02f32; 3 * d],
            });
        }

        let bidx: Vec<usize> = (16..32).collect();
        let _ = tr.train_one_step(Some(dev), &samples, &bidx, 4e-4, 0, 0.7, 1e-4);

        // Micro-profile one step by stage!
        let t_p0 = Instant::now();
        let pkvs = tr.compute_batch_prefix_kv(Some(dev), &samples, &bidx);
        let ms_pref = t_p0.elapsed().as_secs_f64() * 1000.0;
        let t_p1 = Instant::now();
        let mut inp1 = Vec::with_capacity(16);
        for (&idx, (kh, vh)) in bidx.iter().zip(pkvs.into_iter()) {
            let emb = tr.cached_embed_vec(samples[idx].cur_tok);
            let s1 = &samples[idx];
            inp1.push(BlockInput {
                taps: [s1.taps_f32[..d].to_vec(), s1.taps_f32[d..2 * d].to_vec(), s1.taps_f32[2 * d..3 * d].to_vec()],
                emb, pos: s1.pos as usize, k_hist: kh, v_hist: vh,
            });
        }
        let c1s = tr.forward_blocks(Some(dev), &inp1);
        let ms_fwd1 = t_p1.elapsed().as_secs_f64() * 1000.0;
        let t_p2 = Instant::now();
        let hrefs: Vec<&[f32]> = c1s.iter().map(|c| c.h_norm.as_slice()).collect();
        let (_, dh1, _) = tr.subspace_kl_batch(Some(dev), &hrefs, &samples, &bidx, 1.0 / 16.0, 0.25);
        let ms_kl1 = t_p2.elapsed().as_secs_f64() * 1000.0;
        let t_p3 = Instant::now();
        let z_d = vec![vec![0.0f32; d]; 16];
        let n_kv = vec![None; 16];
        let _ = tr.backward_blocks(Some(dev), &c1s, &dh1, &z_d, &n_kv, &n_kv, &inp1, false);
        let ms_bwd1 = t_p3.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "PHASE4_STAGE_PROF_JSON={{\"pref_ms\":{ms_pref:.2},\"fwd1_ms\":{ms_fwd1:.2},\"kl1_ms\":{ms_kl1:.2},\"bwd1_ms\":{ms_bwd1:.2}}}"
        );

        let t_uncached = Instant::now();
        std::env::set_var("FERRUM_AUTO_MTP_TRAIN_SWA", "32");
        for _ in 0..4 {
            tr.clear_dequant_caches();
            let _ = tr.train_one_step(Some(dev), &samples, &bidx, 4e-4, 0, 0.7, 1e-4);
        }
        std::env::remove_var("FERRUM_AUTO_MTP_TRAIN_SWA");
        let e2e_uncached_swa32_ms = t_uncached.elapsed().as_secs_f64() * 1000.0 / 4.0;

        let t_roll = Instant::now();
        for _ in 0..4 {
            let _ = tr.train_one_step(Some(dev), &samples, &bidx, 4e-4, 0, 0.7, 1e-4);
        }
        let e2e_2step_rollout_ms = t_roll.elapsed().as_secs_f64() * 1000.0 / 4.0;

        let t_d1 = Instant::now();
        for _ in 0..4 {
            let _ = tr.train_one_step(Some(dev), &samples, &bidx, 4e-4, 0, 0.0, 1e-4);
        }
        let e2e_d1_focus_ms = t_d1.elapsed().as_secs_f64() * 1000.0 / 4.0;

        tr.clear_dequant_caches();
        tr.step_count = 0;
        let loop_m = tr.train_loop(Some(dev), &samples, 16, 16, 4e-4, 2, &|| false);
        eprintln!(
            "PHASE4_GLIMMER30B_E2E_JSON={{\"e2e_uncached_swa32_ms\":{:.2},\"e2e_2step_rollout_ms\":{:.2},\"e2e_d1_focus_ms\":{:.2},\"train_loop_16step_ms_per_step\":{:.2},\"eval_s\":{:.3}}}",
            e2e_uncached_swa32_ms,
            e2e_2step_rollout_ms,
            e2e_d1_focus_ms,
            loop_m.ms_per_step(),
            loop_m.eval_s
        );
        tr.release_gpu(Some(dev));
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn phase5_large_ring_4347_flat_step_time_regression() {
        use crate::gguf::{GgufBuilder, GgufValue};
        use crate::tiered_store::FrmtSample;

        let eng = crate::HybridEngine::init(crate::BackendChoice::Auto, None, 1, None);
        let Some(dev) = eng.gpu.as_ref().and_then(|g| g.as_stream_device()) else {
            return;
        };
        if dev.free_vram() < 1200 * 1024 * 1024 {
            return;
        }
        // Exact Muse-Glimmer 30B sidecar dimensions (`d=6656, ff=7680, n_heads=52, n_kv=2, hd=128`)
        // with `vocab=4096` so `neg_pool` (old=2048 vs new=1024) and `out_f16_cache` experience the
        // exact multi-cycle growth from `ring = 79 -> 4,347` observed on the 2x RTX 2080 Ti lab host!
        let (d, ff, vocab) = (6656usize, 7680usize, 4096usize);
        let q6_row_bytes = GgmlType::Q6K.row_bytes(d);
        let q4_row_bytes = GgmlType::Q4K.row_bytes(d);
        let mut emb_raw = vec![0u8; vocab * q4_row_bytes];
        let mut out_raw = vec![0u8; vocab * q6_row_bytes];
        for (i, b) in emb_raw.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(17)) & 0x3f) as u8;
        }
        for (i, b) in out_raw.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(29)) & 0x3f) as u8;
        }
        for r in 0..vocab {
            let e0 = r * q4_row_bytes;
            for sb in 0..(d / 256) {
                let o = e0 + sb * 144;
                emb_raw[o..o + 2].copy_from_slice(&0x2400u16.to_le_bytes());
                emb_raw[o + 2..o + 4].copy_from_slice(&0x2000u16.to_le_bytes());
            }
            let u0 = r * q6_row_bytes;
            for sb in 0..(d / 256) {
                let o = u0 + sb * 210 + 208;
                out_raw[o..o + 2].copy_from_slice(&0x2400u16.to_le_bytes());
            }
        }
        let dir = std::env::temp_dir().join(format!("ferrum_p5_ring4347_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_p = dir.join("glimmer30b_v4096.gguf");
        let gb = GgufBuilder::new()
            .kv_str("general.architecture", "muse-glimmer")
            .kv_u32("muse-glimmer.context_length", 2048)
            .kv_u32("muse-glimmer.embedding_length", d as u32)
            .kv_u32("muse-glimmer.block_count", 1)
            .kv_u32("muse-glimmer.feed_forward_length", ff as u32)
            .kv_u32("muse-glimmer.attention.head_count", 52)
            .kv_u32("muse-glimmer.attention.head_count_kv", 2)
            .kv_u32("muse-glimmer.attention.key_length", 128)
            .kv_f32("muse-glimmer.logit_scale", 0.25)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_arr(
                "tokenizer.ggml.tokens",
                (0..vocab).map(|i| GgufValue::Str(format!("v{i}"))).collect(),
            )
            .tensor_raw("token_embd.weight", vec![d, vocab], GgmlType::Q4K, emb_raw)
            .tensor_raw("output.weight", vec![d, vocab], GgmlType::Q6K, out_raw);
        std::fs::write(&gguf_p, gb.build()).unwrap();
        let base_gguf = Arc::new(GgufModelFile::open(&gguf_p).unwrap());

        let cfg = AutoMtpConfig {
            arch: crate::model::ModelArch::MuseGlimmer,
            base_layers: 52,
            tap_layers: [2, 26, 51],
            n_embd: d,
            n_heads: 52,
            n_kv_heads: 2,
            head_dim: 128,
            ffn_dim: ff,
            rms_eps: 1e-6,
            post_norm_eps: 1e-6,
            embd_norm: false,
            rope_freq_base: 10000.0,
            rope_dim: 128,
            rope_is_norm: false,
            uses_rope: true,
            sliding_window: 512,
            attn_scale: 1.0 / (128.0f32).sqrt(),
            ffn_use_gelu: false,
            v_unit_norm: false,
            embd_scale: 1.0,
            logit_scale: 0.25,
            final_logit_softcap: 0.0,
        };
        let (r_eh, r_lo, kv_dim) = (56usize, 28usize, 256usize);
        let mut params = vec![
            ParamOptBuf::new("tap_norms", true, 3 * d, 1, vec![1.0f32; 3 * d]),
            ParamOptBuf::new("enorm", true, d, 1, vec![1.0f32; d]),
            ParamOptBuf::placeholder("eh_proj", true),
            ParamOptBuf::new("attn_norm", false, d, 1, vec![1.0f32; d]),
            ParamOptBuf::placeholder("wq", false),
            ParamOptBuf::new("wk", false, d, kv_dim, vec![0.002f32; kv_dim * d]),
            ParamOptBuf::new("wv", false, d, kv_dim, vec![0.002f32; kv_dim * d]),
            ParamOptBuf::placeholder("wo", false),
            ParamOptBuf::new("ffn_norm", false, d, 1, vec![1.0f32; d]),
            ParamOptBuf::placeholder("w_gate", false),
            ParamOptBuf::placeholder("w_up", false),
            ParamOptBuf::placeholder("w_down", false),
            ParamOptBuf::new("head_norm", true, d, 1, vec![1.0f32; d]),
            ParamOptBuf::placeholder("w_attn_gate", false),
            ParamOptBuf::new("q_norm", false, 128, 1, vec![1.0f32; 128]),
            ParamOptBuf::new("k_norm", false, 128, 1, vec![1.0f32; 128]),
        ];
        let mut q8_adapters = Vec::new();
        let diag_idx = params.len();
        params.push(ParamOptBuf::new_with_lr("eh_diag", true, 1.5, 4 * d, 1, vec![0.25f32; 4 * d]));
        let eh_a = params.len();
        params.push(ParamOptBuf::new_with_lr("eh_a", true, 1.25, 4 * d, r_eh, kaiming_lora_a(r_eh, 4 * d, 0x11)));
        let eh_b = params.len();
        params.push(ParamOptBuf::new_with_lr("eh_b", true, 1.75, r_eh, d, vec![0.0f32; d * r_eh]));
        q8_adapters.push(Q8LoraAdapter {
            slot_idx: 2,
            cols: 4 * d,
            rows: d,
            q8_bytes: Vec::new(),
            d_w_q8: std::ptr::null_mut(),
            diag_idx: Some(diag_idx),
            lora_a_idx: eh_a,
            lora_b_idx: eh_b,
            rank: r_eh,
            lora_scale: 1.0,
        });
        let q8_dd = vec![0u8; d * (d / 32) * 34];
        let q8_fd = vec![0u8; ff * (d / 32) * 34];
        let q8_df = vec![0u8; d * (ff / 32) * 34];
        for &(slot, cols, rows, ref q8b, sd) in &[
            (4usize, d, d, &q8_dd, 0x21u64),
            (7usize, d, d, &q8_dd, 0x22u64),
            (9usize, d, ff, &q8_fd, 0x23u64),
            (10usize, d, ff, &q8_fd, 0x24u64),
            (11usize, ff, d, &q8_df, 0x25u64),
            (13usize, d, d, &q8_dd, 0x26u64),
        ] {
            let ia = params.len();
            params.push(ParamOptBuf::new_with_lr("la", false, 1.25, cols, r_lo, kaiming_lora_a(r_lo, cols, sd)));
            let ib = params.len();
            params.push(ParamOptBuf::new_with_lr("lb", false, 1.75, r_lo, rows, vec![0.0f32; rows * r_lo]));
            q8_adapters.push(Q8LoraAdapter {
                slot_idx: slot,
                cols,
                rows,
                q8_bytes: (*q8b).clone(),
                d_w_q8: std::ptr::null_mut(),
                diag_idx: None,
                lora_a_idx: ia,
                lora_b_idx: ib,
                rank: r_lo,
                lora_scale: 1.0,
            });
        }
        let mut tr = HybridCpuGpuTrainer {
            cfg,
            arch_str: "muse-glimmer".to_string(),
            cpu_pool: Arc::new(CpuPool::new(8)),
            params,
            idx_ag: Some(13),
            idx_qn: Some(14),
            idx_kn: Some(15),
            idx_pan: None,
            idx_pfn: None,
            q8_adapters,
            q8_lora_active: true,
            base_gguf,
            vocab_size: vocab,
            out_tensor_name: "output.weight".to_string(),
            neg_pool: Vec::new(),
            step_count: 0,
            gpu_k: None,
            force_cpu: false,
            use_gpu: false,
            gpu_adamw: false,
            resident_dirty: false,
            micro_batch: 16,
            emb_cache: std::collections::HashMap::new(),
            out_f16_cache: std::collections::HashMap::new(),
            out_f32_cache: std::collections::HashMap::new(),
        };
        tr.init_or_reacquire_gpu(Some(dev), false);
        assert!(tr.use_gpu && tr.gpu_adamw);

        // Build `4,347` contiguous burst samples (48-token live/self-play sequences) with Zipf-like
        // vocabulary distribution matching real live capture (`4,347` samples).
        let shared_taps = vec![0.02f32; 3 * d];
        let mut ring_samples = Vec::with_capacity(4347);
        for i in 0..4347usize {
            let mut ids = [0u32; FRMT_TOP_K];
            let mut lgs = [0.0f32; FRMT_TOP_K];
            let zipf_base = if i % 4 != 0 {
                (i * 13) % 384
            } else {
                384 + ((i * 97) % (vocab - 384))
            };
            for k in 0..FRMT_TOP_K {
                ids[k] = ((zipf_base + k * 29) % vocab) as u32;
                lgs[k] = 7.2 - 0.19 * (k as f32);
            }
            ring_samples.push(FrmtSample {
                seq_id: (i / 48) as u32 + 1,
                pos: (i % 48) as u32,
                cur_tok: ((zipf_base + 7) % vocab) as u32,
                target_tok: ids[0],
                next_tok: ids[1],
                flags: 0,
                priority: 1.5 + ((i % 7) as f32) * 0.2,
                tail_lse: 3.4,
                top32_ids: ids,
                top32_logits: lgs,
                taps_f32: shared_taps.clone(),
            });
        }

        // Baseline reproduction of Phase-4 pathology at `ring = 4,347`:
        // 16 scattered indices (`stride = 263`), `SWA = 16`, `neg_pool = 2048`, cold cache + full gamma=0.7.
        tr.clear_dequant_caches();
        tr.neg_pool = (0..2048u32).collect();
        std::env::set_var("FERRUM_AUTO_MTP_TRAIN_SWA", "16");
        let scattered_bidx: Vec<usize> = (0..16).map(|j| 24 + j * 263).collect();
        let t_old = Instant::now();
        for step in 0..4 {
            if step == 0 {
                tr.clear_dequant_caches();
            }
            let _ = tr.train_one_step(Some(dev), &ring_samples, &scattered_bidx, 4e-4, 0, 0.7, 1e-4);
        }
        let legacy_scattered_4347_ms = t_old.elapsed().as_secs_f64() * 1000.0 / 4.0;
        std::env::remove_var("FERRUM_AUTO_MTP_TRAIN_SWA");

        // Phase-5 5-cycle progression (`ring = 79 -> 400 -> 1600 -> 3000 -> 4347`) via `train_loop`:
        tr.clear_dequant_caches();
        tr.step_count = 0;
        let ring_sizes = [79usize, 400, 1600, 3000, 4347];
        let mut cycle_ms = Vec::with_capacity(ring_sizes.len());
        for &r_len in &ring_sizes {
            let m = tr.train_loop(Some(dev), &ring_samples[..r_len], 16, 16, 4e-4, 2, &|| false);
            cycle_ms.push(m.ms_per_step());
        }
        eprintln!(
            "PHASE5_RING_SCALING_JSON={{\"legacy_scattered_4347_ms\":{:.2},\"c1_ring79_ms\":{:.2},\"c2_ring400_ms\":{:.2},\"c3_ring1600_ms\":{:.2},\"c4_ring3000_ms\":{:.2},\"c5_ring4347_ms\":{:.2},\"emb_cache\":{},\"out_f16_cache\":{},\"out_f32_cache\":{},\"neg_pool\":{}}}",
            legacy_scattered_4347_ms,
            cycle_ms[0],
            cycle_ms[1],
            cycle_ms[2],
            cycle_ms[3],
            cycle_ms[4],
            tr.emb_cache.len(),
            tr.out_f16_cache.len(),
            tr.out_f32_cache.len(),
            tr.neg_pool.len(),
        );
        assert!(
            cycle_ms[4] < legacy_scattered_4347_ms * 0.72,
            "Phase-5 ring=4347 ms/step ({:.2}) must beat legacy scattered ring=4347 ({:.2}) by >28%",
            cycle_ms[4],
            legacy_scattered_4347_ms
        );
        assert!(
            cycle_ms[4] <= cycle_ms[0] * 1.30 + 5.0,
            "Phase-5 ms/step must stay flat across ring=79 -> 4347: c1={:.2} ms vs c5={:.2} ms",
            cycle_ms[0],
            cycle_ms[4]
        );
        assert!(!tr.out_f16_cache.is_empty() || !tr.out_f32_cache.is_empty());
        assert!(tr.emb_cache.len() <= 2048 && tr.out_f16_cache.len() <= 4096 && tr.out_f32_cache.len() <= 4096);
        assert!(tr.neg_pool.len() <= 1024);

        tr.release_gpu(Some(dev));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
