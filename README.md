<p align="center">
  <img src="assets/thumbnail.svg" alt="Ferrum v0.31.0-main — Zero-Dependency LLM Inference Engine, auto-MTP Loop & Autonomous Agent Harness" width="840"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.31.0--main-f59e0b?style=flat-square" alt="Version 0.31.0 (main, unreleased)"/>
  <img src="https://img.shields.io/badge/Rust-std_only_(0_crates)-0f172a?style=flat-square&logo=rust&logoColor=f8fafc" alt="Rust std only"/>
  <img src="https://img.shields.io/badge/binary-8.22_MB-16a34a?style=flat-square" alt="8.22 MB single binary"/>
  <img src="https://img.shields.io/badge/TUI_RSS-11.4_MB-0ea5e9?style=flat-square" alt="11.4 MB TUI RSS"/>
  <img src="https://img.shields.io/badge/backends-CUDA_%7C_ROCm_%7C_Vulkan_%7C_AVX2-1e293b?style=flat-square" alt="Backends"/>
  <img src="https://img.shields.io/badge/license-MIT-16a34a?style=flat-square" alt="MIT License"/>
</p>

<p align="center">
  <b>English</b> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="#benchmarks--comparison">Benchmarks</a> ·
  <a href="#how-is-a-326-mb-binary-this-fast">Why So Fast?</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#post-hoc-densemtp-grafting---auto-mtp">auto-MTP</a> ·
  <a href="#internal-architecture">Architecture</a> ·
  <a href="#agent-loop--built-in-tools">Tools</a> ·
  <a href="#configuration">Config</a>
</p>

<p align="center">
  <b>What if a single <code>8.22 MB</code> binary with <i>zero</i> external crates ran a 35B MoE model faster than a bloated multi-GB stack — and shipped an autonomous coding agent, stateful shell, <code>0.44 ms</code> SSH multiplexer, and <code>11.4 MB</code> live studio dashboard inside?</b><br/>
  No PyTorch · No Cargo crates · No compile-time GPU SDKs · No Node.js · Just <b>Ferrum</b>.
</p>

<p align="center">
  <img src="assets/hero-benchmarks.svg" alt="Ferrum Measured Benchmarks (PC decode 139.2 t/s, lab avg 135.0 t/s), Engine-Harness Co-Design & Radical Lightweighting" width="880"/>
</p>

---

## How Is a `8.22 MB` Binary This Fast?

Most local agent setups glue a multi-GB inference stack to an external Python/Node framework that knows nothing about KV prefix reuse, recurrent DeltaNet checkpoints, or speculative drafting. **Ferrum** co-designs the inference engine and the agent harness as **one cohesive zero-dependency runtime**.

| | Breakthrough | What It Unlocks |
| :-: | :--- | :--- |
| **0** | **True Zero-Dependency `8.22 MB` Single Binary** | Empty `[dependencies]` in `Cargo.toml` (`std` only) and `dependencies = []` in `pyproject.toml`. Dynamically loads `nvcuda`/`nvrtc`, `amdhip64`/`hiprtc`, or `vulkan-1` (with an in-memory **SPIR-V 1.3** bytecode emitter) at runtime — zero compile-time GPU SDK required. |
| **⚡** | **Zero-HTTP In-Process Fusion & Auto-Background** | `ferrum agent -m model.gguf "<task>"` runs the entire agent loop directly against `Arc<ServerState>` with **0 HTTP/JSON serialization overhead**. Long local/remote commands auto-handoff to non-killing background jobs on soft timeout and reactively inject `[Background Task Completed]` with KV prefix preserved. |
| **🧠** | **KV- & Recurrent-Cache Co-Design (`96.3%` Hit)** | Turn-0 `wire_level` anchoring + sampler-level `ThinkingGuard` (`reasoning_budget`), `SlotRole` (`Main` vs `Aux`) isolation so `critic_review` & subagents never evict `slot 0`'s hot cache, BPE system+tools prefix token caching, and DeltaNet checkpoint-aligned observation masking (`observe_mask_aligned`). |
| **🚀** | **`O(1)` Long-Context, DFlash2 (`90.30 t/s` Default3 / `82.09 t/s` sweep) & `0.44 ms` Tooling** | Single-stream CUDA (`mma.sync` INT8 TC + `dp4a`) / ROCm (`sudot4`) engine, GPU-resident **DFlash2 tree speculative decode** (**`90.30 tok/s`** Default3 mean / **`82.09 tok/s`** `cache_n=0` `n7` sweep on `2× RTX 2080 Ti` `TP=2` `250 W` @ `ctx 2048`; historical `v0.9.0`: `84.98 tok/s` @ `262K` ctx), zero-DMA `vec4` BF16 `TP=2` AllReduce, GPU **QSA Lightning Indexer** (`top_k=2048`), Unified Paged `Q8_0` KV Pool (`-kvu`), **Ring-Buffer SWA** (`W=2048` up to 1M ctx), pure-Rust **`SshMultiplexer`** (**`495×`** faster warm RTT), trigram Bloom **`fast_index`**, and `11.4 MB` 4-tab **`ferrum tui`**. |

---

## Benchmarks & Comparison

### Latest measured results (2027-01-02, separated by version and condition)

These are the newest observations. They were **not** all measured under the same conditions, so do not compare rows across versions as if they were one benchmark. Older tables below keep their own version and flags.

| What | Version / condition | Result | Status |
| :--- | :--- | :--- | :--- |
| Muse Glimmer 30B DFlash2 Phase-13 (TP=2) | Lab `2× RTX 2080 Ti` (`sm_75`, `TP=2`, `250 W` cap), `Muse-Glimmer-1.5-30B-INT4-Q4_K` + sibling `dflash` (5L, `n_max=7`), ctx `2048`, 1 slot, `f16` paged KV `8×256`, temp `0`, 256-token greedy, 2027-01-02 (vs base `3163b65`) | **Default3 mean `90.30 tok/s`** (prose `86.87` / explainer `67.37` / Python `116.65`, `cache_n=0/25/25`; base **`79.21 tok/s`**, **`+11.09` / `+14.00%`**; `tc_b8_only` `90.06`); **`dflash-sweep --phase9-n7` (`n7_p050`, `cache_n=0`) mean `82.09 tok/s`** (prose `71.59` / explainer `87.99` / Python `86.70`, acceptance `0.3880`, `3.7118 tok/step`; base **`78.40 tok/s`**, **`+3.69` / `+4.71%`**; `tc_b8_only` `82.22`, Dense `n=0` `45.74`) | **Clears `80 tok/s` on both Default3 and isolated `cache_n=0` sweep** (`parity_vs_verify_ref` `3/3` `true`, `utf8_clean` `true`, `sg1_warnings=0` vs base `2` at `126` regs). Serving emptied `294 s` (`0 s` build stop), restored (`:8080`/`:18080` `/health` + 20-tok probe ok). **Release hold maintained** (no tag/release yet) |
| PC Qwen4 decode, observed during real work | `v0.30.0`, ctx `49152`, 1 slot, 2026-12-31 | **`139.2 tok/s`** (vs `124.4 tok/s` observed on `v0.27.1`) | Observation, not a controlled A/B |
| Lab Qwen4 decode | `v0.26.1` release-note measurement, ctx `65536`, 3 slots, `q4_rot` KV, MTP draft n-max `2` | **avg `135.0 tok/s`** (code `144.7`, English prose `141.7`, Korean prose `134.7`), up from avg `80.4` | Release-note measurement |
| Muse Glimmer 30B Dense auto-MTP sidecar | Early trained sidecar, smoke training (160 steps) | Base `44.64 tok/s`, sidecar `41.01 tok/s` (**`0.919x`**); acceptance `2.31%` → `15.73%` | **Below the promotion gate — not mounted.** Break-even acceptance is roughly `50-65%+`, which needs on the order of `100k-300k` training tokens |
| Auto-MTP daemon loop on CPU | Qwen3VL-2B, CPU backend (lab, separate port) | Self-play filled the replay ring `0` → `733` samples; gate A/B incumbent `14.51` vs candidate `14.33 tok/s`, speedup `0.988` → **rejected**; trainer `1522 ms/step` | CPU numbers — **not comparable** to GPU ms/step |
| Trainer structure (GPU-resident AdamW + batched fwd/bwd) | Micro-batch `16`, by construction | Launches + syncs per step ~`576` → ~`38`; GEMM weight traffic ~`16x` lower | Structural count; GPU ms/step measured below |
| Auto-MTP GPU trainer | Qwen3VL-2B, 1 GPU, lab, main `5cc122e`, 2026-12-31 | GPU AdamW **`74.9-76.1 ms/step`** vs CPU `186.7-194.6 ms/step` (~`2.5x`); residency `8/8` params, `774 MiB`; self-play ring `0` → `4113`; gate speedup `1.006` → `1.012` → **rejected_speed**. Phase-2 run (main `6929d1e`): **`84.3-85.8 ms/step`** | Live capture **not supported on the 2B path** — fell back, `captured=0` |
| Auto-MTP Phase-2 on Glimmer 30B (TP=2) | Lab, main `6929d1e`, ctx `2048`, 1 slot, train `16` steps x `512` samples, 2026-12-31 | Trainer **`242.6 ms/step`** (Frozen Q8_0 `238.3 MiB` + Diag+LoRA, `4.06M` trainable, GPU AdamW `17/17`); live capture `291`, drops `0`; gate incumbent `46.82` vs candidate `43.70 tok/s`, speedup `0.933`, acceptance `0.161` → **rejected_speed**, not mounted | ~`32x` faster than the previous `7810 ms/step` CPU fallback, but slower than the `95-145 ms/step` estimate; **`0.1-0.2 s/step` and `100+ tok/s` still not reached.** Serving was emptied for `215 s`, then restored |
| Auto-MTP Phase-3 on Glimmer 30B (TP=2) | Lab, main `5bd6cbd`, ctx `2048`, 1 slot, train `16` steps x `512` samples, 2027-01-01 | Trainer **`124.3 ms/step`**; live capture `337`; gate incumbent `46.86` vs candidate `42.18 tok/s`, speedup `0.900`, acceptance `0.065` → **rejected_parity**, not mounted | `1.95x` faster than Phase-2 `242.6 ms/step` and inside the `0.1-0.2 s/step` trainer target, but acceptance is far below break-even and parity failed, so the sidecar still does not promote and `100+ tok/s` is **not reached**. Serving was emptied for `120 s`, then restored. **Release stays on hold** for this reason |
| Auto-MTP Phase-4 on Glimmer 30B (TP=2) | Lab, main `3a9c52f`, ctx `2048`, 1 slot, train `16` steps x `512` samples, cumulative `96` steps over `5` cycles, 2027-01-01 | Trainer **`67.9` → `155.6 ms/step`** (worsened over the run); live capture `4347`; gate incumbent `45.7-47.4` vs candidate `41.6-46.0 tok/s`, speedup `0.944-0.969`, acceptance `0.29-0.37`, parity rejected in `2/5` cycles, promotions `0/5` → not mounted | Standalone 1-layer auto-MTP path (without sibling DFlash2 GGUF): acceptance improved vs Phase-3 `0.065` but stayed below break-even, parity failed in `2/5` cycles, and trainer cost regressed `67.9` → `155.6 ms/step` (`331 s` outage, restored). Sibling **DFlash2 Phase-13** now clears `80 tok/s` (**`90.30` / `82.09 tok/s`** above); **release hold maintained** |

> **Honest status:** `v0.31.0` through **Phase-13** are on `main`, and on the auto-discovered sibling **DFlash2** path (`2× RTX 2080 Ti` `TP=2`, `250 W` cap, ctx `2048`, 1 slot, 2027-01-02) Glimmer 30B now clears the `80 tok/s` target on both Default3 (**mean `90.30 tok/s`** vs base `3163b65` **`79.21 tok/s`**, `+14.00%`) and isolated `dflash-sweep --phase9-n7` `cache_n=0` (**mean `82.09 tok/s`** vs base **`78.40 tok/s`**, `+4.71%`; `parity_vs_verify_ref` `3/3` `true`, `utf8_clean` `true`, `sg1_warnings=0`). **Tag, GitHub release, and OTA rollout remain on manual release hold** (no tag or release created): the standalone 1-layer **auto-MTP** self-training sidecar (fallback when no sibling DFlash2 GGUF is present) has not passed its `>= 1.03x` promotion gate on Glimmer TP=2 yet (Phase-4 main `3a9c52f`, 2027-01-01: `4347` captures over `96` steps / `5` cycles, incumbent `45.7-47.4` vs candidate `41.6-46.0 tok/s`, speedup `0.944-0.969`, acceptance `0.29-0.37`, parity rejected in `2/5` cycles, promotions `0/5`, trainer `67.9` → `155.6 ms/step`), and live lab serving remains on the pre-`v0.31.0` OTA incumbent until release hold is lifted.
> **Phase-1 hotfix (Gemini audit, verified):** streaming chunk grad scratch no longer accumulates stale data (`accum` flag; ROCm parity probe rel_err 946 -> <2e-2), trainer GPU residency is released before the live gate and re-acquired next cycle, AdamW NaN guards use IEEE bitmasks (fast-math safe) with FP16-snapped anchors, and `embd_scale` is applied in the trainer. **Phase-2 (implemented, Gemini patch verified and applied):** when full residency does not fit the VRAM budget, the trainer switches to Frozen Q8_0 base weights + eh_proj Diag+LoRA + Attn/FFN LoRA (7.8-12.2M trainable params, GPU-resident AdamW, folded back to a standard Q8_0 GGUF sidecar on save). Measured on an RX 9070 XT (ROCm) Glimmer-shape microbench (d=6656, ff=7680, m=16): Phase-1 `7755.83 ms/step` -> Phase-2 **`208.20 ms/step`** (37.3x). Lab 2x RTX 2080 Ti TP=2 **measured** (main `6929d1e`, ctx `2048`, 1 slot, train `16`x`512`): **`242.6 ms/step`** — slower than the analytical estimate `95-145 ms/step`, ~`32x` faster than the previous `7810 ms/step` CPU fallback, still short of `0.1-0.2 s/step`. **Phase-3 (implemented, Gemini patch verified and applied):** GEMM register tiling/split-N (fixes local-memory spill and 26-CTA starvation), GPU prefix-KV (fixes silent CPU fallback on scratch overflow), batched GPU subspace-KL, EMA draft-proposal thresholds relaxed to end cold-start self-lockout (promotion gate unchanged: speedup >=1.03, parity, UTF-8), default train steps 64->128 and lr 2e-4->4e-4 (`FERRUM_AUTO_MTP_LR`). RX 9070 XT (ROCm) Glimmer-shape bench: total **`68.4 ms/step`** vs Phase-2 shape total `322.19 ms/step`; linear microbench `31.14 ms/step`. Lab 2x RTX 2080 Ti TP=2 Phase-3 **measured** (main `5bd6cbd`, ctx `2048`, 1 slot, train `16`x`512`, 2027-01-01): **`124.3 ms/step`** (`1.95x` vs Phase-2 `242.6 ms/step`); live capture `337`; gate `46.86` vs `42.18 tok/s`, speedup `0.900`, acceptance `0.065` → **rejected_parity**, not mounted; serving emptied `120 s`, then restored. **Phase-4 (implemented, Gemini patch verified and applied):** fixes four parity bugs behind that rejection — multi-CTA flag publish race in TP=2 all-reduce (now single-CTA publish + atomicExch/threadfence_system), flag_gen/logits_seq desync between TopK(32) capture and Argmax steps (unified monotonic sequence), volatile cv.u16 peer loads, and gate cache/capture reset between arms; cold-start EMA now starts at `0.20` with calibrated margin tiers and depth-2/runner-up drafting gated on demonstrated acceptance (promotion gate unchanged: speedup >=1.03, per-prompt >=0.92, parity, UTF-8); trainer Split-N dz + 2D gemm_tn + dequant memoization + 8-thread SWA attention. RX 9070 XT (WDDM) Glimmer-shape E2E: 16-step train_loop **`82.11 ms/step`**, 2-step rollout `88.84 ms/step`, d1-focus `47.86 ms/step`. Lab 2x RTX 2080 Ti TP=2 Phase-4 **measured** (main `3a9c52f`, ctx `2048`, 1 slot, train `16`x`512`, cumulative `96` steps over `5` cycles, 2027-01-01): live capture `4347`; gate incumbent `45.7-47.4` vs candidate `41.6-46.0 tok/s`, speedup `0.944-0.969`, acceptance `0.29-0.37`, parity rejected in `2/5` cycles, promotions `0/5`, not mounted; trainer worsened `67.9` → `155.6 ms/step` over the run (projection was `54-76 ms/step`, ±`12 ms/step` — only the start of the run sat in that range); candidate below the `80 tok/s` target; serving emptied `331 s`, then restored. Acceptance recovered partway from Phase-3 `0.065` but parity and speedup still fail the gate, so the release stays on hold. **Phase-5 (implemented, Gemini patch verified and applied):** DFlash2 revival — a co-present sibling `dflash-<stem>.gguf` is auto-discovered and takes precedence over the 1-layer auto-MTP sidecar (tap capture/hot-swap blocked while DFlash2 is active), TP=2 b<=16 Flag-AR all-reduce, default `n_max=15` for Dense; without a DFlash2 GGUF, auto-MTP falls back to K=5 high-EMA rollout. Promotion gate unchanged (speedup >=1.03, per-prompt >=0.92, parity, UTF-8); greedy-parity tests cover TP=2 DFlash2, wide Flag-AR, and K=5 rollout (GPU-gated). Basis for the `80 tok/s` target: v0.9.0 DFlash2 measured `84.98 tok/s` on 2x RTX 2080 Ti at ctx `262144`. Lab TP=2 Phase-5 **measured** (main `18a66ac`, ctx `2048`, 1 slot, sibling `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` auto-discovered, `phase=dflash2_active`, n_max=15, 256-token greedy probes, 2027-01-01): prose `60.95 tok/s` (acceptance `0.313`), speculative-decoding explainer `51.96 tok/s` (`0.245`), Python code `81.65 tok/s` (`0.460`); mean `64.9 tok/s`. Only the code probe clears `80 tok/s`, so the 80 tok/s target is **not** met overall and the release stays on hold. DFlash2 supersedes the auto-MTP sidecar, so no promotion-gate cycle ran (promotions/rejections `0/0`); serving emptied `726 s`, then restored (health + generation probe ok). Tests `233 passed`. **Phase-6 Tier-1 (measured, REVERTED):** b16 Flag-AR boundary fix + fused Q4_K FFN b4/b8/b16 + b1_q8_lds + TP=2 CUDA graph with DFlash2 taps + adaptive B8/B16 tile + per-request spec overrides + TP=2 teacher extract (Gemini patch sha256 `7106016b`, commit `cbd82fb`). CPU tests passed (phase6 2/2, phase5 2/2, spec_adapt 12/12, full 225 passed / 11 pre-existing GPU-unavailable failures identical on base; gate unchanged speedup >=1.03, per-prompt >=0.92), but lab 2x RTX 2080 Ti TP=2 measurement (ctx 2048, 1 slot, 256-token greedy, 2027-01-01) regressed hard vs Phase-5: default prose `27.20 tok/s` (acceptance `0.062`), explainer `26.81` (`0.043`), Python `25.47` (`0.046`), mean `26.5 tok/s`; best sweep n_max=15 prose `38.52` / explainer `31.75` / Python `40.99`; dense n_max=0 `34.29 tok/s` (vs ~46.8 incumbent). The Tier-1 estimate (78.2-86.9) is falsified on real CUDA TP=2; likely suspects are the p_min=0 default draft-tree inflation (draft_n 1331 vs 614 prose), adaptive tile demotion, and the new fused/graph kernels, none of which the CPU parity tests exercise. Serving emptied `237 s`, then restored (health + OTA generation probe ok). Commit reverted so main stays at the Phase-5 measured state; 80 tok/s target not met, release stays on hold. **Phase-8 S0/S1 (implemented, Gemini patch verified and applied):** S0 removes Phase-6 dense-path confounds (spec_n_max=0 fully bypasses DFlash/MTP/AutoMTP/Ngram, RAII tap suspend on single slot, p_min default pinned 0.5, kernel/gate diff 0) and S1 adds a no-restart HTTP `dflash-sweep` harness with cache_prompt=false clean-slot isolation and judge_gate (1.03/0.92/1.05/128) Pareto p_min selection; tests 244 passed. Lab sweep pending; S2 design review returned blk=2 (sm_75 spill invariant, Flag-AR/FFN confound) so S2 code is not yet applied. 80 tok/s not met, release on hold. **Phase-10 (implemented, Gemini patch verified; lab A/B measured 2027-01-02):** per-token Flag-AR, b1/b8 parity canonicalization, tree-balance/ngram (now opt-in after lab ablation showed -1.94/-1.63 tok/s at n7), CUDA TC b8 (register guard <=96; <=128 activation regressed on lab recheck), and offline `quant-pack`. Lab 2x RTX 2080 Ti TP=2, ctx 2048, 1 slot, 256-token greedy: base n7 mean `72.85 tok/s`, Phase-10 all-on `75.10`, best arm (tree-balance off) `77.04 tok/s`; final main recheck default mean **`78.99 tok/s`** (prose `73.21` / explainer `60.46` / Python `103.29`), sweep best `78.20 tok/s`; Flag-AR alone worth `+4.11 tok/s`; parity_vs_verify_ref true, parity_vs_dense still false. Below `80 tok/s`, release stays on hold; serving emptied `542 s`, then restored (health + generation probe ok). **Phase-11/12 (implemented on main `3163b65`; lab A/B measured 2027-01-02):** TP=2 DFlash2 draft piecewise CUDA graph (`FERRUM_DFLASH_DRAFT_GRAPH`), persistent 256-CTA fused `Q6_K` LM-head argmax (`q4_lm_head_q6_k_argmax_b8`), fused post-conv residual+prenorm+`Q8_1` across DFlash2 sublayers, and `pos0 + 8` Split-K / `b1` parity alignment. Lab `2× RTX 2080 Ti` `TP=2` (`250 W` cap, ctx `2048`, 1 slot): Default3 mean `79.07-79.21 tok/s` and `dflash-sweep` `n7_p050` (`cache_n=0`) mean `78.30-78.40 tok/s` (`parity_vs_verify_ref` `3/3` `true`), still hitting `sg1_warnings=2` (`num_regs=126 > 96` scalar DP4A fallback on 52-layer `Q4_K` `b=8` verify). **Phase-13 (implemented on main, Gemini patch verified; lab A/B measured 2027-01-02):** retiled all five 128-thread (`N_TILE=4`, 128B coalesced `sW`, XOR-swizzled SMEM) `Q4_K` INT8 Tensor Core (`mma.sync.aligned.m8n8k16`) kernels — `q4_gemm_q4_k_tc_b8`, `q4_gemm_q4_k_tc_b8_m32`, `q4_qkvg_q4_k_tc_b8`, `q4_ffn_gate_up_swiglu_q4_k_tc_b8`, and `q4_lm_head_q4_k_argmax_b8` — to `<= 96` registers and `0` spill on `sm_75` (**`sg1_warnings=0`** vs base `2`). Lab `2× RTX 2080 Ti` `TP=2` (`250 W` cap, ctx `2048`, 1 slot, `f16` paged KV `8×256`, temp `0`, 256-token greedy): **Default3 mean `90.30 tok/s`** (prose `86.87` / explainer `67.37` / Python `116.65`, `cache_n=0/25/25`; **`+11.09 tok/s` / `+14.00%`** vs base `3163b65` **`79.21 tok/s`**; `tc_b8_only` `90.06`), and **`dflash-sweep --phase9-n7` (`n7_p050`, `cache_n=0`) mean `82.09 tok/s`** (prose `71.59` / explainer `87.99` / Python `86.70`, acceptance `0.3880`, `3.7118 tok/step`; **`+3.69 tok/s` / `+4.71%`** vs base **`78.40 tok/s`**; `tc_b8_only` `82.22`, Dense `n=0` `45.74`, `n15_p050` `66.39`), with `parity_vs_verify_ref` `3/3` `true` and `utf8_clean` `true`. Both measurements clear `80 tok/s`; serving emptied `294 s` (`0 s` build stop) and restored (`:8080`/`:18080` `/health` + 20-token probe ok); **release hold maintained** (no tag or release created).

### Benchmark history by version

Rows were measured under different versions, hardware, models, and flags. **Do not compare rows with different conditions as if they were one benchmark** — read each row with its condition column. Current performance is the latest table above.

**PC — Qwen4-35B-A3B, RX 9070 XT (single GPU, ROCm)**

| Version | Condition | Result |
| :--- | :--- | :--- |
| `v0.2.0` (early) | `-c 65536 -np 2`, draft-mtp n-max `2` | Cold load `36.2 s`; peak-clock tg `89.7 tok/s` |
| `v0.14.1` | Expert VRAM residency, warm, temp `0`, 384 tokens | Prose `94.3-100.0 tok/s`, code `97.5-100.2 tok/s` |
| `v0.14.1` + MTP draft | draft-mtp n-max `3` | Prose `109.7-113.6 tok/s`, code `148.5-156.6 tok/s` |
| `v0.15.4` binary (reported in `v0.16.0` notes) | Single 16 GB ROCm, PCIe spill, 5-workload average | Avg `119.66 tok/s` |
| `v0.27.1` | ctx `49152`, 1 slot, observed during real work | `124.4 tok/s` |
| `v0.30.0` | ctx `49152`, 1 slot, observed during real work | **`139.2 tok/s`** (observation, not a controlled A/B) |

**Lab — Qwen4-35B-A3B abliterated UD-IQ4_XS, 2× RTX 2080 Ti 11 GB (250 W), CUDA TP=2 — OTA autotune history**

Source: lab `~/qwen/ota/ota.log` autotune history (3-prompt mean; tg = decode tok/s, pp = prefill tok/s). Autotune conditions (ctx/slots) changed over time and are not recorded per row in the log, so **do not compare rows across the condition changes as a pure version effect**. In particular the drop around `v0.19.0` re-measure / `v0.20.0` (~`100` → ~`83 tg`) and the jump at `v0.26.1` (`80.4` → `122.1 tg`) may include condition changes, not only code changes. Current serving condition: ctx `65536`, 3 slots, `q4_rot` KV, TP=2, draft-mtp n-max `2`.

| Version | Date (KST) | Baseline tg | Winner | Winner tg | Baseline pp | Winner pp |
|---|---|---|---|---|---|---|
| `0.16.0` | 2026-12-29 21:54 | 100.15 | `phase_b_moe=1` | 102.00 | 381.0 | 381.4 |
| `0.17.0` | 2026-12-29 23:09 | 99.94 | `phase_b_moe=1` | 101.82 | 414.7 | 407.3 |
| `0.18.0` | 2026-12-29 23:46 | 100.61 | `baseline` | 100.61 | 407.9 | 407.9 |
| `0.19.0` | 2026-12-30 00:34 | 100.63 | `baseline` | 100.63 | 398.8 | 398.8 |
| `0.19.0 re-measure` | 2026-12-30 01:42 | 81.59 | `phase_b_moe=1` | 84.31 | 323.4 | 336.6 |
| `0.20.0` | 2026-12-30 02:17 | 83.32 | `phase_b_moe=1` | 85.18 | 335.0 | 337.7 |
| `0.21.0` | 2026-12-30 02:46 | 84.72 | `baseline` | 84.72 | 345.5 | 345.5 |
| `0.22.0` | 2026-12-30 04:00 | 83.75 | `baseline` | 83.75 | 335.2 | 335.2 |
| `0.22.1` | 2026-12-30 04:22 | 79.28 | `baseline` | 79.28 | 344.6 | 344.6 |
| `0.23.0` | 2026-12-30 05:17 | 79.49 | `baseline` | 79.49 | 345.0 | 345.0 |
| `0.24.0` | 2026-12-30 12:44 | 79.63 | `baseline` | 79.63 | 345.9 | 345.9 |
| `0.25.0` | 2026-12-30 20:07 | 79.41 | `baseline` | 79.41 | 340.3 | 340.3 |
| `0.25.1` | 2026-12-30 20:50 | 79.05 | `baseline` | 79.05 | 335.2 | 335.2 |
| `0.26.0` | 2026-12-30 22:39 | 80.43 | `baseline` | 80.43 | 331.0 | 331.0 |
| `0.26.1` | 2026-12-31 00:22 | 122.11 | `baseline` | 122.11 | 444.3 | 444.3 |
| `0.27.0` | 2026-12-31 02:23 | 122.74 | `tp_moe=ep` | 123.74 | 450.6 | 487.5 |
| `0.27.1` | 2026-12-31 03:09 | 122.36 | `tp_moe=ep` | 123.51 | 454.7 | 485.5 |
| `0.28.0` | 2026-12-31 04:07 | 120.21 | `tp_moe=ep` | 122.72 | 453.1 | 483.2 |
| `0.28.1` | 2026-12-31 04:50 | 122.00 | `tp_moe=ep` | 123.02 | 453.4 | 487.3 |
| `0.29.0` | 2026-12-31 05:50 | 121.82 | `tp_moe=ep` | 123.57 | 452.4 | 484.8 |
| `0.29.1` | 2026-12-31 06:08 | 122.28 | `tp_moe=ep` | 123.37 | 447.0 | 486.1 |
| `0.29.2` | 2026-12-31 06:33 | 121.87 | `baseline` | 121.87 | 442.0 | 442.0 |
| `0.30.0` | 2026-12-31 09:19 | 117.82 | `baseline` | 117.82 | 424.1 | 424.1 |

Per-prompt baseline tg where backups exist (code / English / Korean): `v0.16.0` `112.19 / 104.56 / 83.70`, `v0.19.0` `120.33 / 105.18 / 76.37`, `v0.20.0` `97.42 / 84.92 / 67.62`, `v0.23.0` `89.26 / 86.18 / 63.04`, `v0.30.0` `129.34 / 124.26 / 99.85`. The `v0.26.1` release-note measurement (avg `135.0 tok/s`, ctx `65536`, 3 slots) used a different measurement than autotune and is kept in the latest table above.

**Lab — Muse Glimmer 30B (Dense)**

| Version | Condition | Result |
| :--- | :--- | :--- |
| `v0.9.0` DFlash2 | Dual-GPU CUDA TP=2, ctx `262144`, temp `0` | Korean chat `84.98 tok/s`, Rust LRU `81.56 tok/s` — `2.7-3.3x` vs a `26-32 tok/s` llama-server baseline |
| `v0.30.0` auto-MTP (early) | Post-hoc MTP sidecar, smoke training (160 steps) | Base `44.64 tok/s`, sidecar `41.01 tok/s` (**`0.919x`**) — **below the promotion gate, not mounted.** Different path/condition from DFlash2 above; do not compare directly |
| `v0.31.0` (main `5cc122e`) | Auto-MTP loop closed + GPU-resident AdamW, lab TP=2, 2026-12-31 | Live capture `33 → 79 → 475` (drops `0`), suffix-only start, gate `46.75` vs `43.04 tok/s` speedup `0.921` **rejected**; trainer GPU allocation failed → CPU `7810 ms/step`. `100+ tok/s` / `0.1-0.2 s/step` **not reached** |
| main `6929d1e` Phase-2 | Frozen Q8_0 + Diag+LoRA trainer, lab TP=2, ctx `2048`, 1 slot, train `16`x`512`, 2026-12-31 | Trainer `242.6 ms/step` (Frozen Q8 `238.3 MiB`, `4.06M` trainable, GPU AdamW `17/17`); live capture `291` drops `0`; gate `46.82` vs `43.70 tok/s` speedup `0.933`, acceptance `0.161` **rejected**, not mounted. Slower than the `95-145 ms/step` estimate; `0.1-0.2 s/step` **not reached** |
| main `5bd6cbd` Phase-3 | GEMM tiling/split-N + GPU prefix-KV/KL + EMA fix, lab TP=2, ctx `2048`, 1 slot, train `16`x`512`, 2027-01-01 | Trainer `124.3 ms/step` (`1.95x` vs Phase-2 `242.6`, inside `0.1-0.2 s/step`); live capture `337`; gate `46.86` vs `42.18 tok/s` speedup `0.900`, acceptance `0.065` **rejected_parity**, not mounted. **Release on hold** until acceptance/parity pass |
| main `3a9c52f` Phase-4 | Parity-race fixes + cold-start EMA calibration + sub-100ms trainer work, lab TP=2, ctx `2048`, 1 slot, train `16`x`512`, cumulative `96` steps / `5` cycles, 2027-01-01 | Trainer `67.9` → `155.6 ms/step` (worsened over the run); live capture `4347`; gate incumbent `45.7-47.4` vs candidate `41.6-46.0 tok/s`, speedup `0.944-0.969`, acceptance `0.29-0.37`, parity rejected `2/5`, promotions `0/5`, not mounted. Standalone 1-layer sidecar below `80 tok/s`. Serving emptied `331 s`, then restored |
| main `3163b65` Phase-11/12 | DFlash2 TP=2 draft CUDA graph + fused `Q6_K` LM-head + post-conv prenorm, lab `2× RTX 2080 Ti` `TP=2` (`250 W`), ctx `2048`, 1 slot, temp `0`, 256-tok, 2027-01-02 | Default3 mean `79.21 tok/s` (prose `73.44` / explainer `60.60` / Python `103.60`), `n7_p050` `cache_n=0` sweep mean `78.40 tok/s` (prose `61.95` / explainer `84.37` / Python `88.88`, Dense `n=0` `45.70`); `sg1_warnings=2` (`126` regs → DP4A fallback), `parity_vs_verify_ref` `3/3` `true` |
| **main Phase-13** | 5 retiled 128-thread `sm_75` `<=96`-reg `0`-spill `Q4_K` INT8 TC `b8` + fused `Q4_K` LM-head kernels, lab `2× RTX 2080 Ti` `TP=2` (`250 W`), ctx `2048`, 1 slot, temp `0`, 256-tok, 2027-01-02 | **Default3 mean `90.30 tok/s`** (prose `86.87` / explainer `67.37` / Python `116.65`; `+14.00%` vs `79.21`; `tc_b8_only` `90.06`); **`n7_p050` `cache_n=0` sweep mean `82.09 tok/s`** (prose `71.59` / explainer `87.99` / Python `86.70`; `+4.71%` vs `78.40`; `tc_b8_only` `82.22`, Dense `n=0` `45.74`); `sg1_warnings=0`, `parity_vs_verify_ref` `3/3` `true`. Serving emptied `294 s`, restored. **Release hold maintained** |
| `v0.15.4` Glimmer profile | OnPolicy-v2-Hybrid drafter n_max `7`, ctx `32768`, `q4_rot`, temp `0`, 2026-12-29 | eval_7 mean `64.58 tok/s` (en `70.92`, code `61.39`, ko `54.74`); VRAM `16.5 GiB` total |

### vs llama.cpp / llama-server

Measured on the same machines this project actually runs on. Conditions differ between rows, so these are **not controlled A/B results** unless stated.

| Comparison | llama.cpp / llama-server | Ferrum | Note |
| :--- | :--- | :--- | :--- |
| PC Qwen4 decode (RX 9070 XT) | Bench `42.9-48.6 tok/s`, real work `52-56 tok/s` (ctx `65536`, Vulkan, MTP draft `2`) | **`139.2 tok/s`** observed in real work (`v0.30.0`, ctx `49152`, 1 slot) | ~`2.5-2.7x` on real-work numbers; different ctx/backend, not a controlled A/B |
| Glimmer 30B decode (`2× RTX 2080 Ti`, `TP=2`, `250 W`) | llama-server baseline `26-32 tok/s` | **`90.30 tok/s`** Default3 mean / **`82.09 tok/s`** `cache_n=0` `n7` sweep (Phase-13 DFlash2 + INT8 TC `b8`, ctx `2048`, 1 slot; historical `v0.9.0` @ ctx `262144`: `84.98 tok/s`) | `2.57-3.47x` vs baseline (base `3163b65`: `79.21` / `78.40 tok/s`) |
| Cold load (early ROCm) | — | `36.2 s` → `12.2 s` | Early Ferrum versions, same machine |
| Prefix reuse (lab) | — | 6,638-token prompt: first prefill `32.1 s` → repeat call `0.21 s` (6,637 tokens reused from cache) | `v0.12.0` release-note measurement |
| Slot count changes | Fixed by the startup flag; changing it means restarting llama-server | **Zero-downtime hot-swap** since `v0.27.0`: `POST /slots/resize`, auto-burst under load, busy slots reclaimed by draining (`v0.27.1` fixed draining telemetry) | Grow slots for parallel work, shrink for single-stream speed — no restart. Idle burst slots return to baseline automatically |

Beyond decode speed, the structural difference is scope: Ferrum is a zero-crate Rust single binary (`8.22 MB`) with the agent harness, Studio TUI, OTA updates, and the auto-MTP self-training loop built in. llama.cpp is an inference engine; it has no equivalent self-improving draft loop, so a Dense model without a native MTP head stays without speculative decode there.

### Historical co-design in Action: KV Stability & Zero-Timeout Async Execution

<p align="center">
  <img src="assets/codesign-timeline.svg" alt="40-Step KV Cache Stability, Zero-Timeout Async Handoff and auto-MTP Capture/Self-Play/Gated Promotion" width="880"/>
</p>

### Architecture Stack & Harness Evolution (`Early Prototype` → `Ferrum v0.31.0` on main)

| Dimension | Typical Local Stack / Early Prototype | **Ferrum `v0.31.0` (main)** |
| :--- | :--- | :--- |
| **External dependencies** | Dozens–hundreds of npm/pip/Cargo packages | **0 crates / 0 pip packages** (`std` + Python stdlib) |
| **Binary / runtime footprint** | Hundreds of MB – multi-GB stack | **`8.22 MB`** single stripped binary (engine + harness + shell + TUI + installer) |
| **GPU SDK at build time** | CUDA / ROCm / Vulkan SDK headers & `glslc`/`shaderc` | **None** (runtime FFI + JIT PTX/HIP + in-memory SPIR-V 1.3) |
| **Agent → LLM transport** | HTTP/TCP + JSON encode/decode every step | **In-process `Arc<ServerState>`** (or Keep-Alive HTTP/SSE for `ferrum serve`) |
| **Dynamic thinking effort** | Mutates system prompt → **100% KV prefix loss** | **Turn-0 `wire_level` anchor + sampler-level `ThinkingGuard`** (0% cache loss) |
| **Critic / subagent on `-np 2+`** | Trivial BOS overlap wipes `slot 0`'s hot cache | **`SlotRole::Aux` affinity** preserves active agent's hot KV slot |
| **Context compression** | Fixed char limit; triggers `<50%` ctx | `chars/tok` calibration + **72% hysteresis mask / 88% sparse compact** (**90–96.3% KV hit**) |
| **Tool-call reliability** | Raw native JSON only; truncated calls abort | Multi-format rescue (**Qwen XML**, **Muse ATEM**, JSON, Markdown, `</think>` tail), retry & alias normalization |
| **Execution & async jobs** | Fragile quoting; long runs die on timeout | Built-in **`lsh` (`ferrum sh`)**, **auto-background on soft timeout**, reactive `[Background Task Completed]`, `bg_process wait_any` |
| **Remote SSH dev workflow** | One-shot SSH handshake (**`217.8 ms`** avg/call) | Pure-Rust **`SshMultiplexer`** (**`0.44 ms` warm**, **`495×`** faster) + `fast_index.rs` Bloom filter & `remote.primary` |
| **Quality & self-improvement** | Single-pass answer, no verification gate | `todo`+`note` ledger, `head:`/`verify:` gate, `fact_log` critic, `adversarial_probe`, UCB1 + MemRL + RSI (`--evolve`) |
| **MTP / speculative decode for Dense models** | No native MTP head, no speculative decode | **Auto-discovered sibling DFlash2** (Glimmer `2× RTX 2080 Ti` `TP=2` `250 W` Phase-13: **`90.30 tok/s`** Default3 / **`82.09 tok/s`** `n7` sweep) + **post-hoc auto-MTP grafting** fallback (live capture + self-play + gated promotion; slower sidecars refused, 1-layer Glimmer sidecar not promoted yet) |
| **Live dashboard RSS** | Python ANSI TUI (`60.7 MB`) | Pure-Rust 4-tab **`ferrum tui`** (**`11.4 MB` WS / `1.37 MB` private**, **`5.3×`** lighter) |

---

## Quick Start

### 1. One-Command Installer (Backend-Only or Full Suite)

Choose **`full`** (inference server + agent harness + TUI + `ferrum sh`) or **`backend`** (inference server only), pick host & **port** (with live availability check), and optionally generate an OS CSPRNG API key (`fk-<40 hex>`, saved with restricted permissions and passed via `--api-key-file` so secrets never leak onto process args or logs).

```powershell
# Windows (PowerShell interactive wizard)
.\install.ps1

# Windows (non-interactive CLI)
.\bin\ferrum.exe install --mode full --port 8080 --gen-api-key --yes
.\bin\ferrum.exe install --mode backend --port 8080 --yes
```

```bash
# Linux / macOS
./install.sh

# Single-binary zero-Python execution
ferrum install --mode full --port 8080 --gen-api-key --yes
```

### 2. Zero-HTTP In-Process Agent (No Server Needed)

```bash
# Loads the GGUF directly into memory and runs the autonomous harness loop in-process
ferrum agent -m /path/to/Qwen4-35B-A3B.gguf "Inspect failing unit tests and fix the root cause"
```

### 3. Server + Built-in `FERRUM · STUDIO` TUI + Web Studio + `lsh`

```bash
# Start Ferrum inference server (Windows: .\examples\start-ferrum-server.ps1 -ModelPath ...)
./examples/start-ferrum-server.sh /path/to/Qwen4-35B-A3B.gguf

# Or launch directly
ferrum serve -m /path/to/Qwen4-35B-A3B.gguf --backend auto --hybrid-auto -c 65536 -np 2 -kvu -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2

# Open built-in pure-Rust 4-tab, 8-panel Studio TUI (11.4 MB RSS, --once for snapshot)
ferrum tui

# Open self-contained Web Studio in your browser (available when agent routes are enabled)
# http://127.0.0.1:8080/ui

# Standalone Local-LLM-optimized stateful shell
ferrum sh -c "ls && grep -n main rust_backend/src/main.rs | head -5"
```

<p align="center">
  <img src="assets/studio-preview.svg" alt="Ferrum Studio Pure-Rust 4-Tab 8-Panel TUI Dashboard Preview" width="880"/>
</p>

### 4. Build from Source & Optional Python Companion CLI

```bash
# Build pure-Rust single binary (empty [dependencies], zero warnings)
cargo build --release --manifest-path rust_backend/Cargo.toml

# Optional Python 3.10+ stdlib-only CLI & SVG Web GUI
python harness.py --doctor
python harness.py --chat
python harness.py --gui     # 4-tab SVG charts & live controls
python harness.py --tui     # 4-tab ANSI dashboard
```

### 5. Zero-Downtime OTA Updates from GitHub Releases

Every release ships prebuilt `ferrum-<version>-<target>[.exe]` binaries plus a `SHA256SUMS` file. `ferrum ota` installs them without dropping requests:

```bash
ferrum ota check -c ota.json                    # latest release vs installed binaries
ferrum ota apply -c ota.json                    # one-shot: download -> verify -> swap (backup + rollback)
ferrum ota daemon -c ota.json --port 8080       # gateway + backend supervisor, updates automatically
ferrum ota status -c ota.json                   # state file + live gateway counters
```

| Stage | What happens |
| :--- | :--- |
| **Detect** | Polls `/releases/latest` every `poll_interval_s` (drafts and prereleases are skipped). |
| **Verify** | The platform asset must match `SHA256SUMS` and its own `--version` must equal the tag. No asset for the platform: builds from source at the tag. |
| **Install** | Same-directory rename swap (works while the old binary is running), timestamped `.bak-*` copies, automatic rollback if the new binary fails to start. |
| **Drain** | Waits until no slot is generating, no agent task or background job is running, and the optional `idle_cmd` agrees. |
| **Swap** | The daemon's gateway owns the public port. While the backend restarts on its internal port, new requests are **held, never refused**, and flow on as soon as `/health` is green. |
| **Self-upgrade** | The daemon hands its listening socket to its successor, so even the gateway restarts without closing the port. |

Loopback control endpoints: `GET /ota/status`, `POST /ota/check`, `POST /ota/reinstall`, `POST /ota/handoff`. Sample configs (Windows daemon, Linux timer): [examples/ota](examples/ota).

---

## Post-hoc Dense→MTP Grafting (`--auto-mtp`)

Dense models without a native MTP head can grow one after the fact. `v0.30.0` added the 4-tier grafting sidecar (`auto_mtp_v1` GGUF) and cooperative suffix drafting; `v0.31.0` closed the loop so a single server command captures, self-plays, trains, and only mounts a sidecar that measurably wins:

```bash
# Dense model only (MoE models use their native MTP/DFlash paths instead)
ferrum serve -m /path/to/dense-model.gguf --auto-mtp --auto-mtp-dir ./auto-mtp
# Optional: --auto-mtp-ring-mb N caps the FRMT replay ring size
```

How the loop runs, with no offline preparation required:

1. **Live capture.** Decode steps pair committed 3-tap hidden rows with top-32 teacher rows (same `taps(p) + logits(p+1)` rule and ring format as offline `extract`) and send them over a bounded, non-blocking channel to the `replay.frmt` ring. Capture runs in duty-cycled bursts (default 16-step bursts with cooldown); a full channel drops samples and counts the drops instead of stalling traffic.
2. **Idle self-play.** When the ring is below target and the server has been idle for 3s+, 300 built-in seeds generate 48-token chunks in rotation to fill the ring, yielding between chunks when traffic arrives. The daemon no longer sits in `waiting_samples` forever. (On CPU-only serving, live capture is unavailable and self-play extraction fills the ring instead.)
3. **Suffix-only start.** The untrained `gen_000_init.gguf` is a training seed only and is **never mounted**. Serving starts with the CPU `SuffixCoopDrafter`, and after a restart only a previously gate-promoted incumbent is auto-mounted.
4. **Gated promotion.** A trained candidate must beat the incumbent (or suffix-only) in a 4-prompt greedy A/B: measured speedup **>= 1.03x**, per-prompt regression **>= 0.92x**, greedy parity, UTF-8 integrity, and an active draft (tok/step > 1.05). Failure rolls back to the incumbent; a slower sidecar never stays mounted.
5. **Training.** Cycles accumulate (default 64 steps x batch 16 = 1024 sample-tokens per cycle) across idle time, so 100k-300k-token distillation is reachable without one huge blocking run. Large linear parameters keep FP32 master weights, anchor, `m`/`v`, and grads GPU-resident within a free-VRAM budget (minus a 768 MiB reserve; ~20 B/param), and the AdamW kernel rewrites the FP16 mirror in the same pass — resident parameters skip the per-step grad D2H + CPU AdamW + FP16 H2D + sync. Parameters that do not fit keep the CPU optimizer. Forward/backward run stage-wise over a micro-batch (default 16).

Offline commands remain available for controlled runs:

```bash
ferrum auto-mtp init    -m dense.gguf -o sidecar.gguf [--ffn-ratio 0.375]
ferrum auto-mtp extract -m dense.gguf --ring replay.frmt [--max-prompts N] [--max-tokens N]
ferrum auto-mtp train   -m dense.gguf --in sidecar.gguf --ring replay.frmt -o out.gguf [--steps N] [--batch N]
ferrum auto-mtp bench   -m dense.gguf --mtp-patch out.gguf [--min-speedup 1.03] [--json]
```

| Environment variable | Default | Meaning |
| :--- | :--- | :--- |
| `FERRUM_AUTO_MTP_CAPTURE_DUTY` | `16` | Live-capture duty denominator (`0` disables live capture; self-play still captures) |
| `FERRUM_AUTO_MTP_TRAIN_STEPS` | `64` | Training steps per daemon cycle |
| `FERRUM_AUTO_MTP_TRAIN_SAMPLES` | `4096` | Sample pool size per cycle (clamped `64..32768`) |
| `FERRUM_AUTO_MTP_MICRO_BATCH` | `16` | Micro-batch rows for batched fwd/bwd (clamped `1..64`) |
| `FERRUM_AUTO_MTP_GPU_ADAMW` | on | `0`/`false`/`off` opts out of GPU-resident AdamW |
| `FERRUM_AUTO_MTP_RESIDENT_MB` | free VRAM - 256 MiB | Budget cap for trainer GPU residency (mirrors first, then resident AdamW) |
| `FERRUM_AUTO_MTP_Q8_LORA` | auto | Phase-2 Frozen Q8_0 + Diag+LoRA trainer. Auto-enables when full residency exceeds the VRAM budget; `1`/`force` forces on, `0`/`off` disables |
| `FERRUM_AUTO_MTP_EH_RANK` | `64` | eh_proj LoRA rank (clamped `4..256`, shrunk to fit budget) |
| `FERRUM_AUTO_MTP_LORA_RANK` | `32` | Attn/FFN LoRA rank (clamped `4..256`, shrunk to fit budget) |
| `FERRUM_AUTO_MTP_STREAM_MB` | `64` | FP16 weight-streaming scratch for mirrors that do not fit resident; allocation degrades per-parameter (resident mirror / streaming / host grads) instead of dropping to the CPU trainer. Lab TP=2 Phase-4 trainer measured `67.9` → `155.6 ms/step`, worsening over `5` cycles (see Benchmarks) |

Status (capture/drop counts, self-play position, gate result and speedup, trainer ms/step) is exposed in the server status/metrics. See the honest-status note in [Benchmarks](#benchmarks--comparison): the standalone 1-layer Glimmer auto-MTP sidecar (used when no sibling DFlash2 GGUF is present) has not passed the gate yet — lab TP=2 Phase-4 (main `3a9c52f`, cumulative `96` steps / `5` cycles, capture `4347`) reached acceptance `0.29-0.37` with speedup `0.944-0.969`, parity rejected in `2/5` cycles, promotions `0/5`, and trainer cost `67.9` → `155.6 ms/step`. With a co-present sibling `dflash-<stem>.gguf`, Phase-13 on lab `2× RTX 2080 Ti` `TP=2` (`250 W` cap, ctx `2048`, 1 slot) reaches Default3 mean **`90.30 tok/s`** (base `3163b65`: `79.21 tok/s`) and `cache_n=0` `n7` sweep mean **`82.09 tok/s`** (base: `78.40 tok/s`), clearing `80 tok/s` while manual release hold remains in effect.

---

## Internal Architecture

```mermaid
flowchart TB
    subgraph UX["Interfaces & Entrypoints"]
        CLI["ferrum agent / run / sh"]
        TUI["ferrum tui (11.4 MB) & Web Studio (/ui)"]
        PY["harness.py / harness_ui.py (Optional stdlib Python)"]
        HTTP["OpenAI HTTP/SSE & /v1/agent/run + /metrics"]
    end

    subgraph Harness["Autonomous Agent Harness (agent.rs)"]
        LEDGER["Ledger (todo + note) & ThinkRouter (Turn-0 Anchor)"]
        CTX["2-Stage Context Engine (72% Aligned Mask / 88% Compact)"]
        GATE["Quality Gate (head:/verify:) & fact_log Critic"]
        RL["Internal RL (UCB1 + MemRL Q) & RSI (--evolve)"]
        SUB["KV-Aware Subagents (delegate_subtasks + adversarial_probe)"]
    end

    subgraph Tools["Agent-Native Tool Suite (28+ Tools)"]
        LSH["llm_shell (lsh): 18 POSIX Built-ins + Spill Logs"]
        IDX["fast_index.rs / qh-fast (Trigram Bloom) & repo_map"]
        SSH["SshMultiplexer (0.44 ms Warm Pool + Auto-BG)"]
        WEB["2-Tier Web (MicroEngine + Lazy CDP + Tavily)"]
        EXT["MCP (HTTP+SSE / stdio) & A2A Client/Server"]
    end

    subgraph Engine["Hybrid Inference Engine (Arc&lt;ServerState&gt;)"]
        CACHE["BPE Prefix Token Cache + SlotRole (Main/Aux)"]
        KV["Unified Paged Q8_0 KV (-kvu) & Ring-Buffer SWA"]
        SAMP["On-GPU Top-K + ThinkingGuard + Stochastic MTP"]
        HYB["HybridEngine (Layer/Row/MoE Split + Shootout)"]
    end

    subgraph Backends["Zero-SDK Runtime GPU FFI + CPU"]
        CUDA["CUDA (nvcuda + nvrtc/nvcc, dp4a)"]
        ROCM["ROCm/HIP (amdhip64 + hiprtc, sudot4)"]
        VK["Vulkan 1.2/1.3 (In-Memory SPIR-V 1.3)"]
        CPU["AVX2+FMA CPU Threadpool (IQ4/K-quant + DeltaNet)"]
    end

    CLI --> LEDGER
    TUI --> HTTP
    PY --> HTTP
    HTTP --> CACHE
    LEDGER --> CTX --> GATE --> RL
    LEDGER --> SUB --> CACHE
    LEDGER --> Tools
    GATE -->|"In-Process (0 HTTP)"| CACHE
    CACHE --> KV --> SAMP --> HYB
    HYB --> CUDA
    HYB --> ROCM
    HYB --> VK
    HYB --> CPU
```

### Source Module Map

| Layer | File | Lines | Responsibility |
| :--- | :--- | ---: | :--- |
| **Inference Core** | `rust_backend/src/main.rs` | 1,118 | CLI router (`serve`, `agent`, `auto-mtp`, `tui`, `sh`, `bench`, `install`, `uninstall`, `run`) |
| | `rust_backend/src/server.rs` | 5,560 | Multi-threaded HTTP/1.1 + SSE server, BPE prefix cache, `/v1/agent/*`, `/ui`, `ferrum:*` `/metrics` |
| | `rust_backend/src/model.rs` | 9,844 | Multi-shard GGUF graph loader, priority tiering, `qwen4exp`/`muse-glimmer`/`qwen3`/`llama` forward & DFlash2 tree step |
| | `rust_backend/src/gguf.rs` | 722 | GGUF v2/v3 parser & mmap multi-shard loader |
| | `rust_backend/src/kv_cache.rs` | 1,608 | Per-layer `KvPool`, `SlotRole` isolation, Ring-Buffer SWA, Q8_0/F16 KV & recurrent checkpoints |
| | `rust_backend/src/quant.rs` | 1,650 | Dequantization & dot products for 11 GGUF quant types |
| | `rust_backend/src/sampler.rs` | 932 | `O(V)` / on-GPU Top-K, stochastic DFlash2 & Dirac residual tree verify, sampler-level `ThinkingGuard` |
| | `rust_backend/src/tokenizer.rs` | 792 | Exact Qwen4 `tiktoken` BPE, SentencePiece, UTF-16 surrogates, special-token boundaries |
| | `rust_backend/src/chat.rs` | 2,285 | Single-block Qwen4 XML & Muse Glimmer ATEM chat templates + real-time SSE splitter |
| **Auto-MTP** | `rust_backend/src/auto_mtp.rs` | 1,034 | `auto_mtp_v1` sidecar config/weights, scaffold, CPU reference forward, `SuffixCoopDrafter` |
| | `rust_backend/src/auto_mtp_daemon.rs` | 501 | Capture pairing, 300-seed self-play, promotion gate judging, persisted incumbent state |
| | `rust_backend/src/auto_mtp_train.rs` | 4,630 | Hybrid CPU/GPU trainer: GPU-resident AdamW, stage-wise micro-batched fwd/bwd, offline `init/extract/train/bench` CLI |
| | `rust_backend/src/tiered_store.rs` | 983 | FRMT v1 mmap replay ring and tiered RAM/SSD budget planning |
| **GPU & Hybrid** | `rust_backend/src/gpu_stream.rs` | 45,366 | Shared single/dual-GPU (`TP=2`/`PP=2`) stream engine for `qwen4exp` & `muse-glimmer` (CUDA `mma.sync` INT8 TC `b8` + `dp4a`/LDS `Q4_K`/`Q6_K`, fused `qkvg`, fused `Q4_K`/`Q6_K` LM-head argmax & `split-K` GQA, ROCm `sudot4`, zero-DMA `vec4` BF16 `TP=2` Flag-AR, GPU DFlash2 tree speculative decode & piecewise CUDA graph, QSA, SWA ring KV, MTP & N-gram) |
| | `rust_backend/src/backend_cuda.rs` | 2,254 | Dynamic `nvcuda` + `nvrtc`/`nvcc` JIT driver (Windows/Linux/WSL2, zero-copy mapped overflow) |
| | `rust_backend/src/backend_rocm.rs` | 1,749 | Dynamic `amdhip64` + `hiprtc` wave-per-row GEMV JIT with `.hsaco` disk cache |
| | `rust_backend/src/backend_vulkan.rs` | 1,087 | Dynamic Vulkan 1.2/1.3 compute backend (zero `glslc`/`shaderc`) |
| | `rust_backend/src/spirv.rs` | 927 | Runtime in-memory SPIR-V 1.3 bytecode emitter for all 11 quant types |
| | `rust_backend/src/backend_cpu.rs` | 590 | AVX2+FMA CPU threadpool (`IQ4_NL`/`IQ4_XS` 32-way LUT, K-quants, DeltaNet) |
| | `rust_backend/src/hybrid.rs` | 1,111 | Simultaneous GPU+CPU row/MoE split & automatic ROCm-vs-Vulkan `IQ4_XS` shootout |
| **Agent Harness** | `rust_backend/src/agent.rs` | 10,157 | Full loop: ledger, `ThinkRouter`, masking/compaction, auto-BG wakeup, gate, critic, RL/RSI, MCP/A2A |
| | `rust_backend/src/agent_tools.rs` | 1,823 | Sandboxed FS, SSH, SSRF-guarded HTTP, archives, data query, BM25 memory, Keep-Alive client |
| | `rust_backend/src/llm_shell.rs` | 2,251 | Stateful cross-platform `lsh` (`ferrum sh`), 18 zero-spawn POSIX built-ins, condenser, spill logs |
| | `rust_backend/src/fast_index.rs` | 670 | In-memory + disk-cached 2048-bit trigram Bloom filter, literal grep, `repo_map`, `symbol_impact` |
| | `rust_backend/src/ssh_mux.rs` | 1,299 | Persistent framed SSH multiplexer pool (`0.44 ms` warm RTT, auto-BG, EOF recovery) |
| | `rust_backend/src/tui.rs` | 3,879 | Full 4-tab, 8-panel `FERRUM · STUDIO` ANSI dashboard (CJK width, log tail, `11.4 MB` WS) |
| | `rust_backend/src/installer.rs` | 862 | Interactive & CLI installer/uninstaller (`full` vs `backend`, port check, CSPRNG API keys) |
| | `rust_backend/src/ota.rs` | 5,130 | Release-based OTA: GitHub release polling, `SHA256SUMS` + `--version` verification, rename-swap with rollback, request-holding gateway, socket-handoff self-upgrade |
| | `rust_backend/src/os.rs` | 2,203 | Headless flags, mmap, CSPRNG, UTF-8 console VT, zero-subprocess Windows PDH & Unix `/proc` telemetry |
| **Companions** | `harness.py` / `harness_ui.py` | 12.2K / 4.6K | Optional Python 3.10+ stdlib-only harness, 4-tab SVG Web GUI & ANSI TUI |
| | `native/qh_fast.c` / `.rs` | 1.1K / 0.8K | On-demand zero-dependency trigram Bloom filter + symbol table accelerator |

### Supported Architectures & Quantization

- **Model Architectures**: `qwen4exp` (**Qwen4-35B-A3B**: 4-stream Hyper-Connections, Engram PLE, Gated DeltaNet, QSA Lightning Indexer, top-K MoE, `blk.40` MTP), `qwen3` / `qwen3moe`, `qwen2` / `qwen2moe`, `muse-glimmer` (**Muse-Glimmer-1.0 / 1.5-30B**: Ring-Buffer SWA, NORM RoPE + NoPE, QK-Norm, ATEM channels), `llama` / `mistral`.
- **11 Quantization Formats**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`.

---

## Agent Loop & Built-in Tools

```text
  Plan (todo + note) ──▶ Explore (real reads/grep) ──▶ Execute (atomic edit / lsh / auto-BG)
          ▲                                                       │
          │            ┌── Quality Gate (head: + verify:) ◀──────┘
          │            ▼         + running-BG & no-exec-tool guards
          └── Revise ──┴── Adversarial Probe (auto) & fact_log Critic
                                    │
                                    ▼
                        Conclude + RL (UCB1 / MemRL) + RSI + SFT/DPO/GRPO Capture
```

| Category | Tools |
| :--- | :--- |
| **Ledger & Memory** | `todo`, `note`, `memory_append`, `memory_search` (Okapi BM25 + recency + $Q$-utility) |
| **Code & Filesystem** | `list_dir`, `find_files`, `read_file`, `grep`, `write_file`, `edit_file`, `multi_edit`, `fs_manage`, `repo_map`, `symbol_impact`, `git`, `git_commit` |
| **Shell & Async Jobs** | `llm_shell` (`lsh` / `ferrum sh`), `run_command` (auto-bg on soft timeout), `bg_process` (`start`/`status`/`logs`/`wait`/`wait_any`/`stop`/`list`, local & remote), `system_info`, `ask_user` |
| **Data, Network & Archives** | `data_query` (JSON/JSONL/CSV), `http_request` (SSRF-guarded), `archive_tool` (Zip/Tar-Slip guarded) |
| **Web (0 MB idle)** | `web_search` (Tavily / DDG / GitHub / SO / HN / Wiki), `web_browse` (`MicroEngine` + lazy CDP) |
| **Subagents & Federation** | `delegate_subtasks` (slot/KV-aware parallel read/probe), `a2a_send`, `a2a_get`, `a2a_card`, `mcp__<server>__<tool>` |
| **Remote SSH (when configured)** | `remote_exec`, `remote_read`, `remote_grep`, `remote_write`, `remote_edit` (`remote.primary` supported) |

---

## Configuration

Lookup order: `--config <path>` → `./ferrum-harness.json` (fallback `qwen-harness.json`) → `~/.ferrum-harness/config.json` → `<dir>/ferrum-harness.json` → built-in defaults.

See [config.example.json](config.example.json), [examples/config.full.json](examples/config.full.json), [AGENTS.example.md](AGENTS.example.md), and [MEMORY.example.md](MEMORY.example.md).

| Option | Default | Description |
| :--- | :--- | :--- |
| `api_base` | `http://127.0.0.1:8080/v1` | Ferrum / OpenAI-compatible base URL (`FERRUM_API_BASE` or `QWEN_API`) |
| `api_key_env` / `api_key_file` | `FERRUM_API_KEY` | Optional Bearer key (also checks `QWEN_API_KEY`, `OPENAI_API_KEY`) |
| `backend.provider` | `"ferrum"` | `"ferrum"` · `"openai-compat"` · `"custom"` (`backend.module_path`) |
| `backend.ferrum_backend` | `"auto"` | `"auto"` · `"cuda"` · `"rocm"` · `"vulkan"` · `"cpu"` |
| `think` | `"auto"` | `"auto"` · `"off"` · `"low"` · `"med"` · `"high"` · `"xhigh"` (KV-safe routing) |
| `default_shell` | `"auto"` | Resolves to stateful **`lsh`** (`llm_shell` / `ferrum sh`) |
| `quality.mode` | `"strict"` | `"strict"` · `"standard"` · `"fast"` |
| `context.n_ctx` | `0` | `0` = auto-detect from `/props` (fallback `65536`) |
| `context.mask_at_tokens` / `compact_at_tokens` | `0` / `0` | `0` = auto `72%` / `88%` of usable prompt budget |
| `subagents.adversarial_probe` | `"auto"` | Auto-runs read/probe refutation subagent before `critic_review` |
| `remote.primary` | `false` | Prunes local FS/shell tools and redirects tool hallucinations to SSH remote |
| `web.tavily_api_key_env` | `"TAVILY_API_KEY"` | Enables native Tavily Search/Extract (falls back to zero-key search when unset) |

<details>
<summary><b>Advanced: Dataset Export (SFT/DPO/GRPO), Benchmark Reports, MCP/A2A & Embedding API</b></summary>

### Cross-Model Benchmarks & Fine-Tuning Dataset Export

```bash
# Rebuild and print cross-model leaderboard (pass%, 1st-try tool%, tg p50/p95, ctx scaling, tok/W)
ferrum agent --report
python harness.py --report --output-format json

# Export secret-redacted, unmasked SFT / ShareGPT / DPO / GRPO datasets
ferrum agent --export-dataset ./export --dataset-format all --min-reward 0.35
python harness.py --export-dataset ./export --only-gold --strip-reasoning
```

### MCP & A2A Server

```bash
# Test bundled zero-dependency stdio MCP echo server
python harness.py --config examples/config.full.json --doctor

# Start optional A2A JSON-RPC server
export A2A_SERVER_TOKEN="change-me"
python harness.py --a2a-server 8787
```

### Python Embedding API

```python
import harness

extra_tools = {
    "ping_bridge": {
        "schema": harness._tool("ping_bridge", "Send a heartbeat.", {"id": {"type": "integer"}}, ["id"]),
        "fn": lambda id: f"pong {id}",
        "mutating": False,
    }
}

answer, summary = harness.run_agent(
    "Fix the failing test",
    cfg=harness.load_config("ferrum-harness.json"),
    extra_tools=extra_tools,
    remote_write_guard=lambda p: "/my-agent-" in p,
)
```

</details>

---

## Testing

```bash
# Pure-Rust unit, GPU, HTTP, agent, SSH mux, async BG, TUI & installer suite (256 passed, 0 failed, 4 ignored — `cargo test --offline`)
cargo test --offline --manifest-path rust_backend/Cargo.toml

# Python stdlib-only suite (60 tests: E2E mock server, MCP, A2A, browser, TUI/GUI, leak & dep audits)
python -m unittest discover -s tests -v
```

## References

- Yao et al. (2023), *ReAct: Synergizing Reasoning and Acting in Language Models*
- Shinn et al. (2023), *Reflexion* ([arXiv:2303.11366](https://arxiv.org/abs/2303.11366))
- Leviathan et al. (2023), *Fast Inference from Transformers via Speculative Decoding*
- Yang et al. (2024), *SWE-agent* (Agent-Computer Interfaces)
- JetBrains Research / TUM (2025), *The Complexity Trap* ([arXiv:2508.21433](https://arxiv.org/abs/2508.21433))
- Anthropic (2024–2025), *Building Effective Agents*, *Effective Context Engineering*

## License

Released under the [MIT License](LICENSE).
