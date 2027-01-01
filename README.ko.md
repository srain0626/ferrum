<p align="center">
  <img src="assets/thumbnail.svg" alt="Ferrum v0.31.0-main — 무의존성 LLM 추론 엔진, auto-MTP 루프 & 자율 에이전트 하네스" width="840"/>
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
  <a href="README.md">English</a> ·
  <b>한국어</b> ·
  <a href="#벤치마크-및-비교-결과">성능 그래프</a> ·
  <a href="#왜-326-mb-무의존성-단일-바이너리가-더-빠를까">왜 빠른가?</a> ·
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#사후-densemtp-이식---auto-mtp">auto-MTP</a> ·
  <a href="#내부-구조">내부 구조</a> ·
  <a href="#에이전트-루프-및-내장-도구">도구</a> ·
  <a href="#설정">설정</a>
</p>

<p align="center">
  <b>외부 크레이트 <code>0</code>개, 단 <code>8.22 MB</code>짜리 단일 바이너리가 수 GB짜리 로컬 스택보다 빠르게 35B MoE 모델을 추론하고 — 그 안에 자율 코딩 에이전트, 전용 쉘, <code>0.44 ms</code> 원격 SSH 멀티플렉서, <code>11.4 MB</code> 실시간 스튜디오 대시보드까지 전부 담았다면?</b><br/>
  PyTorch 없음 · Cargo 크레이트 없음 · 빌드 시 GPU SDK 없음 · Node.js 없음 · 오직 <b>Ferrum</b>.
</p>

<p align="center">
  <img src="assets/hero-benchmarks.ko.svg" alt="Ferrum 실측 벤치마크 (PC 디코드 139.2 t/s, lab 평균 135.0 t/s), 엔진-하네스 공동 최적화 및 극한 경량화 그래프" width="880"/>
</p>

---

## 왜 `8.22 MB` 무의존성 단일 바이너리가 더 빠를까?

대부분의 로컬 에이전트 환경은 수 GB짜리 추론 서버 위에 KV 캐시 재사용·재귀 상태 체크포인트·추측 디코딩을 전혀 모르는 외부 에이전트 프레임워크를 덧붙여 사용합니다. **Ferrum**은 추론 엔진과 에이전트 하네스를 **처음부터 하나의 무의존성 런타임으로 공동 설계**했습니다.

| | 핵심 돌파구 | 실제 체감 효과 |
| :-: | :--- | :--- |
| **0** | **완전 무의존성 `8.22 MB` 단일 바이너리** | `Cargo.toml`의 `[dependencies]`와 `pyproject.toml`의 `dependencies`가 완전히 비어 있습니다. 실행 시 `nvcuda`/`nvrtc`, `amdhip64`/`hiprtc`, `vulkan-1`(메모리 내 **SPIR-V 1.3** 바이트코드 생성기)을 동적 로드하므로 빌드 시 GPU SDK가 필요 없습니다. |
| **⚡** | **무HTTP 인프로세스 통합 & 자동 백그라운드** | `ferrum agent -m model.gguf "<작업>"`으로 `Arc<ServerState>` 위에서 **HTTP/JSON 직렬화 오버헤드 0**으로 에이전트 루프를 직접 돌립니다. 오래 걸리는 로컬·원격 명령은 소프트 타임아웃 시 강제 종료 없이 백그라운드로 전환하고, 완료 시 KV 캐시를 유지한 채 결과를 자동 주입합니다. |
| **🧠** | **KV · 재귀 캐시 공동 최적화 (`96.3%` 히트)** | 0턴 `wire_level` 고정 + 샘플러 레벨 `ThinkingGuard`(`reasoning_budget`), 비평가·하위 에이전트가 `slot 0` 핫 캐시를 밀어내지 못하게 막는 `SlotRole`(`Main`/`Aux`) 격리, BPE 프리픽스 토큰 캐시, DeltaNet 체크포인트 정렬 마스킹(`observe_mask_aligned`). |
| **🚀** | **`O(1)` 장문 컨텍스트 · DFlash2 (`90.30 t/s` Default3 / `82.09 t/s` 스윕) · `0.44 ms` 도구** | 단일 스트림 CUDA(`mma.sync` INT8 TC + `dp4a`) / ROCm(`sudot4`) 엔진, GPU 상주 **DFlash2 트리 투기적 디코딩**(`2× RTX 2080 Ti` `TP=2` `250 W` `ctx 2048`에서 Default3 평균 **`90.30 tok/s`** / `cache_n=0` `n7` 스윕 평균 **`82.09 tok/s`**; 과거 `v0.9.0` `262K` ctx: `84.98 tok/s`), 제로 DMA `vec4` BF16 `TP=2` AllReduce, GPU **QSA 라이트닝 인덱서**(`top_k=2048`), 통합 페이징 `Q8_0` KV 풀(`-kvu`), **링버퍼 SWA**(`W=2048`, 최대 1M ctx), 순수 Rust **`SshMultiplexer`**(**`495배`** 가속), 트라이그램 블룸 **`fast_index`**, `11.4 MB` 4탭 **`ferrum tui`**. |

---

## 벤치마크 및 비교 결과

### 최신 실측 (2027-01-02, 버전·조건별로 분리)

아래는 가장 최근 관측입니다. 전부 같은 조건에서 잰 값이 아니므로, 버전이 다른 행을 하나의 벤치처럼 비교하지 마세요. 아래쪽 옛 표는 각자의 버전과 플래그를 그대로 유지합니다.

| 항목 | 버전 / 조건 | 결과 | 상태 |
| :--- | :--- | :--- | :--- |
| Muse Glimmer 30B DFlash2 Phase-13 (TP=2) | lab `2× RTX 2080 Ti` (`sm_75`, `TP=2`, `250 W` cap), `Muse-Glimmer-1.5-30B-INT4-Q4_K` + 형제 `dflash` (5L, `n_max=7`), ctx `2048`, 슬롯 1, `f16` 페이징 KV `8×256`, temp `0`, 256토큰 greedy, 2027-01-02 (base `3163b65` 대비) | **Default3 평균 `90.30 tok/s`** (산문 `86.87` / 설명 `67.37` / Python `116.65`, `cache_n=0/25/25`; base **`79.21 tok/s`**, **`+11.09` / `+14.00%`**; `tc_b8_only` `90.06`); **`dflash-sweep --phase9-n7` (`n7_p050`, `cache_n=0`) 평균 `82.09 tok/s`** (산문 `71.59` / 설명 `87.99` / Python `86.70`, 수락률 `0.3880`, `3.7118 tok/step`; base **`78.40 tok/s`**, **`+3.69` / `+4.71%`**; `tc_b8_only` `82.22`, Dense `n=0` `45.74`) | **Default3·`cache_n=0` 스윕 모두 `80 tok/s` 돌파** (`parity_vs_verify_ref` `3/3` `true`, `utf8_clean` `true`, `sg1_warnings=0` vs base `2`건 `126` regs). 서빙 `294초` 비운 뒤 복구(`0초` 빌드 중단, `:8080`/`:18080` `/health` + 20토큰 probe ok). **릴리즈 보류(release hold) 유지**(태그·릴리즈 미생성) |
| PC Qwen4 디코드, 실작업 중 관측 | `v0.30.0`, ctx `49152`, 슬롯 1, 2026-12-31 | **`139.2 tok/s`** (`v0.27.1` 관측 `124.4 tok/s` 대비) | 통제된 A/B가 아닌 관측값 |
| lab Qwen4 디코드 | `v0.26.1` 릴리즈 노트 실측, ctx `65536`, 슬롯 3, `q4_rot` KV, MTP draft n-max `2` | **평균 `135.0 tok/s`** (코드 `144.7`, 영문 산문 `141.7`, 한국어 산문 `134.7`), 이전 평균 `80.4`에서 상승 | 릴리즈 노트 실측 |
| Muse Glimmer 30B Dense auto-MTP 사이드카 | 초기 학습 사이드카, 스모크 학습(160스텝) | 원본 `44.64 tok/s`, 사이드카 `41.01 tok/s` (**`0.919배`**); 수락률 `2.31%` → `15.73%` | **승격 게이트 미통과 — 마운트되지 않음.** 손익분기 수락률은 대략 `50~65%+`로, 10만~30만 토큰 규모 학습이 필요 |
| CPU에서 auto-MTP 데몬 루프 | Qwen3VL-2B, CPU 백엔드(lab, 별도 포트) | self-play로 replay 링 `0` → `733` 샘플; 게이트 A/B incumbent `14.51` vs 후보 `14.33 tok/s`, speedup `0.988` → **거부**; 트레이너 `1522 ms/step` | CPU 수치 — GPU ms/step과 **비교 불가** |
| 트레이너 구조 (GPU 상주 AdamW + 배치 fwd/bwd) | 마이크로배치 `16`, 구조상 수치 | 스텝당 런치+sync 약 `576` → 약 `38`회; GEMM 가중치 트래픽 약 `16배` 절감 | 구조 수치. GPU ms/step은 아래 실측 참조 |
| auto-MTP GPU 트레이너 | Qwen3VL-2B, GPU 1개, lab, main `5cc122e`, 2026-12-31 | GPU AdamW **`74.9~76.1 ms/step`** vs CPU `186.7~194.6 ms/step` (약 `2.5배`); 상주 `8/8`, `774 MiB`; self-play 링 `0` → `4113`; 게이트 speedup `1.006` → `1.012` → **rejected_speed**. Phase-2 실측(main `6929d1e`): **`84.3~85.8 ms/step`** | 라이브 캡처는 **2B 경로 미지원**으로 폴백, `captured=0` |
| Glimmer 30B auto-MTP Phase-2 (TP=2) | lab, main `6929d1e`, ctx `2048`, 슬롯 1, 학습 `16`스텝 x `512`샘플, 2026-12-31 | 트레이너 **`242.6 ms/step`**(Frozen Q8_0 `238.3 MiB` + Diag+LoRA, 학습 파라미터 `4.06M`, GPU AdamW `17/17`); 라이브 캡처 `291`, 드롭 `0`; 게이트 incumbent `46.82` vs 후보 `43.70 tok/s`, speedup `0.933`, 수락률 `0.161` → **rejected_speed**, 미마운트 | 기존 CPU 폴백 `7810 ms/step` 대비 약 `32배` 빠르지만 추정 `95~145 ms/step`보다는 느림. **`0.1~0.2초/step`·`100+ tok/s` 여전히 미달성.** 서빙을 `215초` 비웠다가 복구 |
| Glimmer 30B auto-MTP Phase-3 (TP=2) | lab, main `5bd6cbd`, ctx `2048`, 슬롯 1, 학습 `16`스텝 x `512`샘플, 2027-01-01 | 트레이너 **`124.3 ms/step`**; 라이브 캡처 `337`; 게이트 incumbent `46.86` vs 후보 `42.18 tok/s`, speedup `0.900`, 수락률 `0.065` → **rejected_parity**, 미마운트 | Phase-2 `242.6 ms/step` 대비 `1.95배` 빠르고 트레이너 `0.1~0.2초/step` 목표 구간에 들어왔지만, 수락률이 손익분기에 한참 못 미치고 패리티도 실패해 사이드카는 여전히 승격되지 않으며 `100+ tok/s`는 **미달성**. 서빙을 `120초` 비웠다가 복구. 이 사유로 **릴리즈 보류 유지** |
| Glimmer 30B auto-MTP Phase-4 (TP=2) | lab, main `3a9c52f`, ctx `2048`, 슬롯 1, 학습 `16`스텝 x `512`샘플, 누적 `96`스텝·`5`사이클, 2027-01-01 | 트레이너 **`67.9` → `155.6 ms/step`**(실행 중 악화); 라이브 캡처 `4347`; 게이트 incumbent `45.7~47.4` vs 후보 `41.6~46.0 tok/s`, speedup `0.944~0.969`, 수락률 `0.29~0.37`, 패리티 거부 `2/5`사이클, 승격 `0/5` → 미마운트 | 형제 DFlash2가 없을 때 쓰는 1레이어 auto-MTP 단독 경로: 수락률이 Phase-3 `0.065`보다 올랐으나 손익분기 미달, 패리티 `2/5` 실패, 트레이너 `67.9` → `155.6 ms/step` 악화(`331초` 비운 뒤 복구). 형제 **DFlash2 Phase-13** 경로는 `80 tok/s` 돌파(**`90.30` / `82.09 tok/s`**, 위 표 참조); **릴리즈 보류 유지** |

> **정직한 상태:** `v0.31.0`부터 **Phase-13**까지 `main`에 반영되어 있으며, 자동 발견되는 형제 **DFlash2** 경로(`2× RTX 2080 Ti` `TP=2`, `250 W` cap, ctx `2048`, 슬롯 1, 2027-01-02)에서는 Default3(**평균 `90.30 tok/s`** vs base `3163b65` **`79.21 tok/s`**, `+14.00%`)와 격리 `dflash-sweep --phase9-n7` `cache_n=0`(**평균 `82.09 tok/s`** vs base **`78.40 tok/s`**, `+4.71%`; `parity_vs_verify_ref` `3/3` `true`, `utf8_clean` `true`, `sg1_warnings=0`) 모두 `80 tok/s` 목표를 넘어섰습니다. 다만 프로젝트 정책에 따라 **태그·GitHub 릴리즈·OTA 배포는 여전히 수동 보류(release hold 유지)** 중입니다: 형제 DFlash2 GGUF가 없을 때 폴백하는 1레이어 **auto-MTP** 자가 학습 사이드카 단독 경로는 Glimmer TP=2에서 아직 `>= 1.03x` 승격 게이트를 통과하지 못했고(Phase-4 main `3a9c52f`, 2027-01-01: 누적 `96`스텝·`5`사이클 `4347`건 포집, incumbent `45.7~47.4` vs 후보 `41.6~46.0 tok/s`, speedup `0.944~0.969`, 수락률 `0.29~0.37`, 패리티 거부 `2/5`, 승격 `0/5`, 트레이너 `67.9` → `155.6 ms/step`), release hold 해제 전까지 라이브 lab 서빙은 기존 `v0.31.0` 이전 OTA incumbent를 유지합니다.
> **Phase-1 핫픽스(Gemini 검수, 검증 완료):** 스트리밍 청크 grad 스크래치의 stale 누적 제거(`accum` 플래그, ROCm 패리티 rel_err 946 -> <2e-2), 게이트 전 트레이너 GPU 상주 해제·다음 사이클 재획득, AdamW NaN 가드 비트마스크(fast-math 안전)와 FP16 스냅 anchor, 트레이너 `embd_scale` 적용. **Phase-2(구현 완료, Gemini 패치 검증·반영):** 전량 상주가 VRAM 예산에 안 들어가면 트레이너가 Frozen Q8_0 베이스 + eh_proj Diag+LoRA + Attn/FFN LoRA로 전환한다(학습 파라미터 7.8-12.2M, GPU 상주 AdamW, 저장 시 표준 Q8_0 GGUF 사이드카로 fold). RX 9070 XT(ROCm) Glimmer 형상 마이크로벤치(d=6656, ff=7680, m=16) 실측: Phase-1 `7755.83ms/step` -> Phase-2 **`208.20ms/step`**(37.3배). lab 2x RTX 2080 Ti TP=2 **실측**(main `6929d1e`, ctx `2048`, 슬롯 1, 학습 `16`x`512`): **`242.6ms/step`** — 분석 추정 `95-145ms/step`보다 느리고, 기존 CPU 폴백 `7810ms/step` 대비 약 `32배` 빠르지만 `0.1~0.2초/step`에는 못 미친다. **Phase-3(구현 완료, Gemini 패치 검증·적용):** GEMM 레지스터 타일링/split-N, GPU prefix-KV, 배치 GPU subspace-KL, EMA 드래프트 제안 임계 완화(승격 게이트 speedup 1.03·패리티·UTF-8 unchanged), 기본 train steps 64->128·lr 4e-4(`FERRUM_AUTO_MTP_LR`). RX 9070 XT ROCm Glimmer 형상 벤치 총 **68.4ms/step**(Phase-2 형상 322.19), 선형 마이크로벤치 31.14ms/step. lab 2x RTX 2080 Ti TP=2 Phase-3 **실측**(main `5bd6cbd`, ctx `2048`, 슬롯 1, 학습 `16`x`512`, 2027-01-01): **`124.3ms/step`**(Phase-2 `242.6ms/step` 대비 `1.95배`); 라이브 캡처 `337`; 게이트 `46.86` vs `42.18 tok/s`, speedup `0.900`, 수락률 `0.065` → **rejected_parity**, 미마운트; 서빙 `120초` 비웠다가 복구. **Phase-4(구현 완료, Gemini 패치 검증·적용):** 그 거부의 원인인 패리티 버그 4건 수정 — TP=2 all-reduce 멀티 CTA 플래그 발행 레이스(단일 CTA 발행 + atomicExch/threadfence_system), TopK(32) 캡처와 Argmax 스텝 간 flag_gen/logits_seq 비동기(단조 시퀀스 통합), volatile cv.u16 피어 로드, 게이트 arm 간 캐시/캡처 리셋. 콜드스타트 EMA는 `0.20`에서 시작하고 마진 티어·depth-2/runner-up 드래프트를 실증 수락률로 게이팅한다(승격 게이트 speedup 1.03·프롬프트별 0.92·패리티·UTF-8 unchanged). 트레이너는 Split-N dz + 2D gemm_tn + 역양자화 메모이제이션 + 8스레드 SWA 어텐션. RX 9070 XT(WDDM) Glimmer 형상 E2E: 16스텝 train_loop **`82.11ms/step`**, 2스텝 롤아웃 `88.84ms/step`, d1-focus `47.86ms/step`. lab 2x RTX 2080 Ti TP=2 Phase-4 **실측**(main `3a9c52f`, ctx `2048`, 슬롯 1, 학습 `16`x`512`, 누적 `96`스텝·`5`사이클, 2027-01-01): 라이브 캡처 `4347`; 게이트 incumbent `45.7~47.4` vs 후보 `41.6~46.0 tok/s`, speedup `0.944~0.969`, 수락률 `0.29~0.37`, 패리티 거부 `2/5`사이클, 승격 `0/5`, 미마운트; 트레이너는 실행 중 `67.9` → `155.6ms/step`으로 악화(추정은 `54~76ms/step`, ±`12ms/step` — 구간 안에 든 건 실행 초반뿐); 서빙 `331초` 비웠다가 복구. **Phase-5(구현·실측 완료):** 형제 `dflash-<stem>.gguf` 자동 발견 우선 적용 + TP=2 `b<=16` Flag-AR(없으면 K=5 고EMA 롤아웃 폴백); lab TP=2 실측(main `18a66ac`, `n_max=15`, 2027-01-01) 산문 `60.95` / 설명 `51.96` / Python `81.65`, 평균 `64.9 tok/s`(`726초` 중단 후 복구). **Phase-6 Tier-1(실측 후 REVERTED):** lab TP=2 평균 `26.5 tok/s` 회귀로 `cbd82fb` 롤백(`237초` 중단 후 복구). **Phase-8 S0/S1/S2 & Phase-9(구현·실측 완료):** 클린 dense 경로·무재시작 `dflash-sweep` 하네스·`b4/b16` 융합 FFN·`n_max=7` 기본 전환 및 TP=2 trunk CUDA graph/Flag-AR(`a0238be`; lab `n7_p050` 평균 `73.62 tok/s`). **Phase-10(구현, Gemini 패치 검증; lab A/B 실측 2027-01-02):** 토큰별 Flag-AR, b1/b8 패리티 정합, tree-balance/ngram(절제 실험 n7 구간 `-1.94/-1.63 tok/s`로 opt-in 전환), CUDA TC b8(레지스터 가드 `<=96`), 오프라인 `quant-pack`; lab 2x RTX 2080 Ti TP=2 base n7 `72.85`, 전부 켬 `75.10`, tree-balance 끔 `77.04`, main 재실측 기본 평균 `78.99 tok/s`(스윕 `78.20 tok/s`; `542 s` 중단 후 복구). **Phase-11/12(main `3163b65`; lab A/B 실측 2027-01-02):** TP=2 DFlash2 draft piecewise CUDA graph(`FERRUM_DFLASH_DRAFT_GRAPH`), 융합 `Q6_K` LM-head argmax(`q4_lm_head_q6_k_argmax_b8`), 융합 post-conv residual+prenorm+`Q8_1`, `pos0 + 8` Split-K / `b1` 패리티 정합; lab `2× RTX 2080 Ti` `TP=2`(`250 W` cap, ctx `2048`, 슬롯 1) Default3 평균 `79.07~79.21 tok/s`, `dflash-sweep` `n7_p050`(`cache_n=0`) 평균 `78.30~78.40 tok/s`(`sg1_warnings=2`, `126` regs 스칼라 DP4A 폴백). **Phase-13(main 반영, Gemini 패치 검증; lab A/B 실측 2027-01-02):** 128스레드(`N_TILE=4`, 128B 병합 `sW`, XOR 스위즐 SMEM) `Q4_K` INT8 Tensor Core(`mma.sync.aligned.m8n8k16`) 커널 5종(`q4_gemm_q4_k_tc_b8`, `q4_gemm_q4_k_tc_b8_m32`, `q4_qkvg_q4_k_tc_b8`, `q4_ffn_gate_up_swiglu_q4_k_tc_b8`, `q4_lm_head_q4_k_argmax_b8`)을 전부 `sm_75` `<=96` 레지스터·`0`-spill로 재타일링(**`sg1_warnings=0`** vs base `2`). lab `2× RTX 2080 Ti` `TP=2`(`250 W` cap, ctx `2048`, 슬롯 1, `f16` 페이징 KV `8×256`, temp `0`, 256토큰 greedy): **Default3 평균 `90.30 tok/s`**(산문 `86.87` / 설명 `67.37` / Python `116.65`, `cache_n=0/25/25`; base `3163b65` **`79.21 tok/s`** 대비 **`+11.09 tok/s` / `+14.00%`**; `tc_b8_only` `90.06`), **`dflash-sweep --phase9-n7` (`n7_p050`, `cache_n=0`) 평균 `82.09 tok/s`**(산문 `71.59` / 설명 `87.99` / Python `86.70`, 수락률 `0.3880`, `3.7118 tok/step`; base **`78.40 tok/s`** 대비 **`+3.69 tok/s` / `+4.71%`**; `tc_b8_only` `82.22`, Dense `n=0` `45.74`, `n15_p050` `66.39`), `parity_vs_verify_ref` `3/3` `true`, `utf8_clean` `true`. 두 측정 모두 `80 tok/s` 돌파; 서빙 `294 s` 비운 뒤 복구(`0 s` 빌드 중단, `:8080`/`:18080` `/health` + 20토큰 probe ok); **릴리즈 보류(release hold) 유지**(태그·릴리즈 미생성).

### 버전별 벤치마크 이력

행마다 버전·하드웨어·모델·플래그가 다릅니다. **조건이 다른 행끼리 하나의 벤치처럼 직접 비교하지 마세요.** 각 행은 조건 열과 함께 읽어야 합니다. 현재 성능은 위 최신 실측 표를 기준으로 합니다.

**PC — Qwen4-35B-A3B, RX 9070 XT (단일 GPU, ROCm)**

| 버전 | 조건 | 결과 |
| :--- | :--- | :--- |
| `v0.2.0` (초기) | `-c 65536 -np 2`, draft-mtp n-max `2` | 콜드 로딩 `36.2 s`; 피크 클럭 tg `89.7 tok/s` |
| `v0.14.1` | 전문가 VRAM 상주, warm, temp `0`, 384토큰 | 산문 `94.3~100.0 tok/s`, 코드 `97.5~100.2 tok/s` |
| `v0.14.1` + MTP draft | draft-mtp n-max `3` | 산문 `109.7~113.6 tok/s`, 코드 `148.5~156.6 tok/s` |
| `v0.15.4` 바이너리 (`v0.16.0` 노트에 보고) | 단일 16GB ROCm, PCIe 스필, 5종 평균 | 평균 `119.66 tok/s` |
| `v0.27.1` | ctx `49152`, 슬롯 1, 실작업 중 관측 | `124.4 tok/s` |
| `v0.30.0` | ctx `49152`, 슬롯 1, 실작업 중 관측 | **`139.2 tok/s`** (통제 A/B가 아닌 관측값) |

**lab — Qwen4-35B-A3B abliterated UD-IQ4_XS, 2× RTX 2080 Ti 11GB (250W), CUDA TP=2 — OTA autotune 이력**

출처: lab `~/qwen/ota/ota.log` autotune 이력(3프롬프트 평균, tg=디코드 tok/s, pp=프리필 tok/s). autotune 조건(ctx/슬롯)은 시기마다 바뀌었고 로그에 행별 조건이 기록되지 않아, **조건 변경 구간을 순수 버전 효과로 단순 비교하면 안 됩니다.** 특히 `v0.19.0` 재측정/`v0.20.0` 부근 하락(약 `100` → 약 `83 tg`)과 `v0.26.1` 점프(`80.4` → `122.1 tg`)는 코드 변경만이 아니라 조건 변경이 포함됐을 수 있습니다. 현재 서빙 조건: ctx `65536`, 슬롯 3, `q4_rot` KV, TP=2, draft-mtp n-max `2`.

| 버전 | 날짜(KST) | baseline tg | winner | winner tg | baseline pp | winner pp |
|---|---|---|---|---|---|---|
| `0.16.0` | 2026-12-29 21:54 | 100.15 | `phase_b_moe=1` | 102.00 | 381.0 | 381.4 |
| `0.17.0` | 2026-12-29 23:09 | 99.94 | `phase_b_moe=1` | 101.82 | 414.7 | 407.3 |
| `0.18.0` | 2026-12-29 23:46 | 100.61 | `baseline` | 100.61 | 407.9 | 407.9 |
| `0.19.0` | 2026-12-30 00:34 | 100.63 | `baseline` | 100.63 | 398.8 | 398.8 |
| `0.19.0 재측정` | 2026-12-30 01:42 | 81.59 | `phase_b_moe=1` | 84.31 | 323.4 | 336.6 |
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

per-prompt baseline tg(백업 있는 버전만, 코드/영문/한국어): `v0.16.0` `112.19 / 104.56 / 83.70`, `v0.19.0` `120.33 / 105.18 / 76.37`, `v0.20.0` `97.42 / 84.92 / 67.62`, `v0.23.0` `89.26 / 86.18 / 63.04`, `v0.30.0` `129.34 / 124.26 / 99.85`. `v0.26.1` 릴리즈 노트 실측(평균 `135.0 tok/s`, ctx `65536`, 슬롯 3)은 autotune과 다른 측정이라 위 최신 표에 따로 둡니다.

**lab — Muse Glimmer 30B (Dense)**

| 버전 | 조건 | 결과 |
| :--- | :--- | :--- |
| `v0.9.0` DFlash2 | 듀얼 GPU CUDA TP=2, ctx `262144`, temp `0` | 한국어 채팅 `84.98 tok/s`, Rust LRU `81.56 tok/s` — `llama-server` 기준선 `26~32 tok/s` 대비 `2.7~3.3배` |
| `v0.30.0` auto-MTP (초기) | 사후 이식 MTP 사이드카, 스모크 학습(160스텝) | 원본 `44.64 tok/s`, 사이드카 `41.01 tok/s` (**`0.919배`**) — **승격 게이트 미통과, 마운트되지 않음.** 위 DFlash2와 경로·조건이 달라 직접 비교 금지 |
| `v0.31.0` (main `5cc122e`) | auto-MTP 루프 마감 + GPU 상주 AdamW, lab TP=2, 2026-12-31 | 라이브 캡처 `33 → 79 → 475`(드롭 `0`), suffix-only 시작, 게이트 `46.75` vs `43.04 tok/s` speedup `0.921` **거부**; 트레이너 GPU 할당 실패로 CPU `7810 ms/step`. `100+ tok/s`·`0.1~0.2초/step` **미달성** |
| main `6929d1e` Phase-2 | Frozen Q8_0 + Diag+LoRA 트레이너, lab TP=2, ctx `2048`, 슬롯 1, 학습 `16`x`512`, 2026-12-31 | 트레이너 `242.6 ms/step`(Frozen Q8 `238.3 MiB`, 학습 `4.06M`, GPU AdamW `17/17`); 라이브 캡처 `291` 드롭 `0`; 게이트 `46.82` vs `43.70 tok/s` speedup `0.933`, 수락률 `0.161` **거부**, 미마운트. 추정 `95~145 ms/step`보다 느림. `0.1~0.2초/step` **미달성** |
| main `5bd6cbd` Phase-3 | GEMM 타일링/split-N + GPU prefix-KV/KL + EMA 수정, lab TP=2, ctx `2048`, 슬롯 1, 학습 `16`x`512`, 2027-01-01 | 트레이너 `124.3 ms/step`(Phase-2 `242.6` 대비 `1.95배`, `0.1~0.2초/step` 구간 진입); 라이브 캡처 `337`; 게이트 `46.86` vs `42.18 tok/s` speedup `0.900`, 수락률 `0.065` **rejected_parity**, 미마운트. 수락률·패리티 통과 전까지 **릴리즈 보류** |
| main `3a9c52f` Phase-4 | 패리티 레이스 수정 + 콜드스타트 EMA 캘리브레이션 + sub-100ms 트레이너 작업, lab TP=2, ctx `2048`, 슬롯 1, 학습 `16`x`512`, 누적 `96`스텝·`5`사이클, 2027-01-01 | 트레이너 `67.9` → `155.6 ms/step`(실행 중 악화); 라이브 캡처 `4347`; 게이트 incumbent `45.7~47.4` vs 후보 `41.6~46.0 tok/s`, speedup `0.944~0.969`, 수락률 `0.29~0.37`, 패리티 거부 `2/5`, 승격 `0/5`, 미마운트. 1레이어 단독 사이드카 `80 tok/s` 미달. 서빙 `331초` 비웠다가 복구 |
| main `3163b65` Phase-11/12 | DFlash2 TP=2 draft CUDA graph + 융합 `Q6_K` LM-head + post-conv prenorm, lab `2× RTX 2080 Ti` `TP=2`(`250 W`), ctx `2048`, 슬롯 1, temp `0`, 256토큰, 2027-01-02 | Default3 평균 `79.21 tok/s`(산문 `73.44` / 설명 `60.60` / Python `103.60`), `n7_p050` `cache_n=0` 스윕 평균 `78.40 tok/s`(산문 `61.95` / 설명 `84.37` / Python `88.88`, Dense `n=0` `45.70`); `sg1_warnings=2`(`126` regs → DP4A 폴백), `parity_vs_verify_ref` `3/3` `true` |
| **main Phase-13** | 128스레드 `sm_75` `<=96`-reg `0`-spill `Q4_K` INT8 TC `b8` + 융합 `Q4_K` LM-head 5종 커널, lab `2× RTX 2080 Ti` `TP=2`(`250 W`), ctx `2048`, 슬롯 1, temp `0`, 256토큰, 2027-01-02 | **Default3 평균 `90.30 tok/s`**(산문 `86.87` / 설명 `67.37` / Python `116.65`; `79.21` 대비 `+14.00%`; `tc_b8_only` `90.06`); **`n7_p050` `cache_n=0` 스윕 평균 `82.09 tok/s`**(산문 `71.59` / 설명 `87.99` / Python `86.70`; `78.40` 대비 `+4.71%`; `tc_b8_only` `82.22`, Dense `n=0` `45.74`); `sg1_warnings=0`, `parity_vs_verify_ref` `3/3` `true`. 서빙 `294초` 비운 뒤 복구. **릴리즈 보류 유지** |
| `v0.15.4` Glimmer 프로필 | OnPolicy-v2-Hybrid drafter n_max `7`, ctx `32768`, `q4_rot`, temp `0`, 2026-12-29 | eval_7 평균 `64.58 tok/s` (en `70.92`, code `61.39`, ko `54.74`); VRAM 총 `16.5 GiB` |

### llama.cpp / llama-server 대비

이 프로젝트가 실제로 돌아가는 머신에서 잰 수치입니다. 행마다 조건이 다르므로, 명시한 경우를 빼고는 **통제된 A/B 결과가 아닙니다.**

| 비교 | llama.cpp / llama-server | Ferrum | 비고 |
| :--- | :--- | :--- | :--- |
| PC Qwen4 디코드 (RX 9070 XT) | 벤치 `42.9~48.6 tok/s`, 실작업 `52~56 tok/s` (ctx `65536`, Vulkan, MTP draft `2`) | 실작업 관측 **`139.2 tok/s`** (`v0.30.0`, ctx `49152`, 슬롯 1) | 실작업 기준 약 `2.5~2.7배`. ctx·백엔드가 달라 통제 A/B 아님 |
| Glimmer 30B 디코드 (`2× RTX 2080 Ti`, `TP=2`, `250 W`) | llama-server 기준선 `26~32 tok/s` | **`90.30 tok/s`** Default3 평균 / **`82.09 tok/s`** `cache_n=0` `n7` 스윕 (Phase-13 DFlash2 + INT8 TC `b8`, ctx `2048`, 슬롯 1; 과거 `v0.9.0` ctx `262144`: `84.98 tok/s`) | 기준선 대비 `2.57~3.47배` (base `3163b65`: `79.21` / `78.40 tok/s`) |
| 콜드 로딩 (초기 ROCm) | — | `36.2 s` → `12.2 s` | 같은 머신, 초기 Ferrum 버전 간 비교 |
| prefix 재사용 (lab) | — | 6,638토큰 프롬프트: 첫 프리필 `32.1 s` → 재호출 `0.21 s` (캐시 6,637토큰 재사용) | `v0.12.0` 릴리즈 노트 실측 |
| 슬롯 수 변경 | 기동 인자로 고정, 바꾸려면 llama-server 재시작 필요 | `v0.27.0`부터 **무중단 핫스왑**: `POST /slots/resize`, 부하 시 auto-burst, 바쁜 슬롯은 draining으로 회수 (`v0.27.1` draining 텔레메트리 수정) | 병렬 작업 땐 슬롯을 늘리고 단일 작업 속도 우선이면 줄이는 운용이 재시작 없이 가능. 유휴 burst 슬롯은 자동으로 베이스라인 복귀 |

속도 외의 구조적 차이는 범위입니다. Ferrum은 zero-crate Rust 단일 바이너리(`8.22 MB`)에 에이전트 하네스, Studio TUI, OTA 업데이트, auto-MTP 자가 학습 루프까지 내장돼 있습니다. llama.cpp는 추론 엔진이라 이런 자가 개선 드래프트 루프가 없고, 네이티브 MTP 헤드가 없는 Dense 모델은 거기서 투기 디코딩을 쓸 수 없습니다.

### 공동 설계 동작: KV 캐시 안정성 & 무타임아웃 비동기 실행

<p align="center">
  <img src="assets/codesign-timeline.ko.svg" alt="40스텝 KV 캐시 유지율, 무타임아웃 비동기 전환 및 auto-MTP 포집·self-play·게이트 승격 타임라인" width="880"/>
</p>

### 아키텍처 스택 & 하네스 진화 (초기 프로토타입 → `Ferrum v0.31.0` main)

| 항목 | 일반 로컬 구성 / 초기 프로토타입 | **Ferrum `v0.31.0` (main)** |
| :--- | :--- | :--- |
| **외부 의존성** | npm / pip / Cargo 패키지 수십~수백 개 | **0 크레이트 / 0 pip 패키지** (`std` + Python 표준 라이브러리) |
| **바이너리/배포 크기** | 수백 MB ~ 수 GB 분리 스택 | **`8.22 MB`** 단일 바이너리 (엔진 + 하네스 + 쉘 + TUI + 인스톨러) |
| **빌드 시 GPU SDK** | CUDA / ROCm / Vulkan 헤더 및 `glslc`/`shaderc` 필수 | **불필요** (런타임 FFI + JIT PTX/HIP + 메모리 내 SPIR-V 1.3) |
| **에이전트 → LLM 호출** | 매 스텝 HTTP/TCP + JSON 직렬화 | **인프로세스 `Arc<ServerState>`** (`ferrum serve` 시 Keep-Alive HTTP/SSE) |
| **동적 `think` 조절** | 시스템 프롬프트 변조 → **KV 프리픽스 100% 무효화** | **0턴 `wire_level` 고정 + 샘플러 레벨 `ThinkingGuard`** (캐시 손실 0%) |
| **멀티슬롯 비평가/서브에이전트** | 단순 BOS 일치로 `slot 0` 핫 캐시 오염 | **`SlotRole::Aux` 친화도**로 실행 중 에이전트 슬롯 100% 보존 |
| **컨텍스트 관리** | 고정 문자수 기준, 절반도 안 써서 조기 압축 | 실측 `chars/tok` 보정 + **72% 히스테리시스 마스킹 / 88% 희소 요약** (**KV 히트 90–96.3%**) |
| **도구 호출 성공률** | 기본 JSON만 허용, 절단 시 즉시 중단 | 다중 포맷 복구(**Qwen XML**, **Muse ATEM**, JSON, Markdown, `</think>` 말미), 재시도·별칭 정규화 |
| **쉘 및 비동기 실행** | 쿼팅 깨짐·긴 명령 타임아웃 에러 중단 | 내장 **`lsh`(`ferrum sh`)**, **소프트 타임아웃 자동 백그라운드 전환**, `[Background Task Completed]` 자동 주입, `wait_any` |
| **원격 SSH 병목** | 단발 SSH 핸드셰이크 (평균 **`217.8 ms`**) | 순수 Rust **`SshMultiplexer`** (**`0.44 ms` 웜**, **`495배`** 가속) + `fast_index.rs` 블룸 필터 & `remote.primary` |
| **품질 & 자기 개선** | 단일 패스 답변, 검증 게이트 없음 | `todo`+`note` 원장, `head:`/`verify:` 게이트, `fact_log` 비평가, `adversarial_probe`, UCB1 + MemRL + RSI(`--evolve`) |
| **Dense 모델 MTP / 투기 디코딩** | 네이티브 MTP 헤드 없으면 투기 디코딩 불가 | **형제 DFlash2 자동 발견** (Glimmer `2× RTX 2080 Ti` `TP=2` `250 W` Phase-13: Default3 **`90.30 tok/s`** / `n7` 스윕 **`82.09 tok/s`**) + **사후 이식 auto-MTP** 폴백 (실시간 포집 + self-play + 게이트 승격; 느린 사이드카 마운트 거부, 1레이어 Glimmer 사이드카는 아직 미승격) |
| **실시간 대시보드 RSS** | Python ANSI TUI (`60.7 MB`) | 순수 Rust 4탭 **`ferrum tui`** (**`11.4 MB` WS / `1.37 MB` private**, **`5.3배`** 경량화) |

---

## 빠른 시작

### 1. 원커맨드 인스톨러 (백엔드 전용 vs 통합 설치)

**`full`**(추론 백엔드 + 에이전트 하네스 + TUI + `ferrum sh`) 또는 **`backend`**(추론 서버 전용)를 선택하고, 바인드 호스트·**서버 포트**(실시간 점유 검사 포함)와 OS CSPRNG API Key(`fk-<40 hex>`, 제한 권한 저장 후 `--api-key-file` 전달)를 설정할 수 있습니다.

```powershell
# Windows (PowerShell 대화형 마법사)
.\install.ps1

# Windows (비대화형 CLI)
.\bin\ferrum.exe install --mode full --port 8080 --gen-api-key --yes
.\bin\ferrum.exe install --mode backend --port 8080 --yes
```

```bash
# Linux / macOS
./install.sh

# 단일 바이너리 CLI 설치
ferrum install --mode full --port 8080 --gen-api-key --yes
```

### 2. 무HTTP 인프로세스 에이전트 (서버 기동 불필요)

```bash
# GGUF 모델을 메모리에 직접 올려 HTTP 오버헤드 없이 즉시 자율 작업 수행
ferrum agent -m /path/to/Qwen4-35B-A3B.gguf "실패하는 테스트를 찾아 원인을 수정해줘"
```

### 3. 서버 + 내장 `FERRUM · STUDIO` TUI + 웹 스튜디오 + `lsh`

```bash
# Ferrum 추론 서버 실행 (Windows: .\examples\start-ferrum-server.ps1 -ModelPath ...)
./examples/start-ferrum-server.sh /path/to/Qwen4-35B-A3B.gguf

# 또는 직접 실행
ferrum serve -m /path/to/Qwen4-35B-A3B.gguf --backend auto --hybrid-auto -c 65536 -np 2 -kvu -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 2

# 순수 Rust 내장 4탭 8패널 실시간 TUI 대시보드 (11.4 MB RSS, 스냅샷은 --once)
ferrum tui

# 내장 웹 스튜디오 (에이전트 라우트 활성화 시)
# http://127.0.0.1:8080/ui

# Local-LLM 전용 상태 유지형 쉘 단독 사용
ferrum sh -c "ls && grep -n main rust_backend/src/main.rs | head -5"
```

<p align="center">
  <img src="assets/studio-preview.ko.svg" alt="Ferrum Studio 순수 Rust 4탭 8패널 TUI 대시보드 미리보기" width="880"/>
</p>

### 4. 소스 빌드 및 선택형 Python CLI

```bash
# 순수 Rust 단일 바이너리 빌드 ([dependencies] 비어 있음, 경고 0개)
cargo build --release --manifest-path rust_backend/Cargo.toml

# 선택형 Python 3.10+ 표준 라이브러리 CLI 및 SVG 웹 GUI
python harness.py --doctor
python harness.py --chat
python harness.py --gui     # 4탭 SVG 차트 웹 스튜디오
python harness.py --tui     # 4탭 ANSI 터미널 대시보드
```

### 5. GitHub 릴리즈 기반 무중단 OTA 업데이트

모든 릴리즈에는 미리 빌드한 `ferrum-<버전>-<타깃>[.exe]` 바이너리와 `SHA256SUMS` 파일이 포함됩니다. `ferrum ota`는 요청을 끊지 않고 이를 설치합니다.

```bash
ferrum ota check -c ota.json                    # 최신 릴리즈와 설치된 바이너리 비교
ferrum ota apply -c ota.json                    # 1회성: 다운로드 -> 검증 -> 교체 (백업 + 롤백)
ferrum ota daemon -c ota.json --port 8080       # 게이트웨이 + 백엔드 관리, 자동 업데이트
ferrum ota status -c ota.json                   # 상태 파일 + 게이트웨이 실시간 카운터
```

| 단계 | 동작 |
| :--- | :--- |
| **감지** | `poll_interval_s`마다 `/releases/latest`를 확인합니다 (초안·프리릴리즈 제외). |
| **검증** | 플랫폼 바이너리가 `SHA256SUMS`와 일치하고 `--version`이 태그와 같아야 합니다. 해당 플랫폼 바이너리가 없으면 태그 기준으로 소스 빌드합니다. |
| **설치** | 같은 폴더 내 이름 바꾸기로 교체(실행 중인 바이너리도 가능), 시각이 붙은 `.bak-*` 백업, 새 바이너리가 시작하지 못하면 자동 롤백. |
| **대기** | 생성 중인 슬롯, 실행 중인 에이전트 작업·백그라운드 작업이 없고 선택형 `idle_cmd`도 한가하다고 할 때까지 기다립니다. |
| **교체** | 데몬의 게이트웨이가 공개 포트를 맡습니다. 백엔드가 내부 포트에서 재시작하는 동안 새 요청은 **거부되지 않고 대기**하다가 `/health`가 정상이 되는 즉시 처리됩니다. |
| **자기 업그레이드** | 데몬이 리스닝 소켓을 다음 프로세스에 넘겨주므로 게이트웨이 자신도 포트를 닫지 않고 재시작합니다. |

루프백 제어 엔드포인트: `GET /ota/status`, `POST /ota/check`, `POST /ota/reinstall`, `POST /ota/handoff`. 예제 설정(Windows 데몬, Linux 타이머): [examples/ota](examples/ota).

---

## 사후 Dense→MTP 이식 (`--auto-mtp`)

네이티브 MTP 헤드가 없는 Dense 모델에 사후로 MTP를 붙입니다. `v0.30.0`에서 4-tier 이식 사이드카(`auto_mtp_v1` GGUF)와 협력형 suffix 드래프팅이 들어왔고, `v0.31.0`에서 서버 명령 하나로 포집→self-play→학습→게이트 승격까지 도는 닫힌 루프가 됐습니다. 실제로 이긴 사이드카만 마운트됩니다.

```bash
# Dense 모델 전용 (MoE 모델은 네이티브 MTP/DFlash 경로 사용)
ferrum serve -m /path/to/dense-model.gguf --auto-mtp --auto-mtp-dir ./auto-mtp
# 선택: --auto-mtp-ring-mb N 으로 FRMT replay 링 크기 상한 지정
```

오프라인 준비 없이 루프가 도는 방식:

1. **실시간 포집.** 디코드 스텝이 커밋된 3-tap 히든 행과 top-32 teacher 행을 짝지어(오프라인 `extract`와 같은 `taps(p) + logits(p+1)` 규칙·링 포맷) bounded 비차단 채널로 `replay.frmt` 링에 보냅니다. 포집은 duty cycle 버스트(기본 16스텝 버스트 후 쿨다운)로 돌고, 채널이 차면 트래픽을 막는 대신 샘플을 버리고 드롭 카운트만 올립니다.
2. **유휴 self-play.** 링이 목표 미만이고 3초 이상 유휴이면 내장 300시드가 48토큰 청크를 번갈아 생성해 링을 채우고, 트래픽이 오면 청크 사이에서 양보합니다. 더 이상 `waiting_samples`에 고착되지 않습니다. (CPU 전용 서빙에서는 라이브 포집이 안 돼 self-play extract가 대신 링을 채웁니다.)
3. **suffix-only 시작.** 미학습 `gen_000_init.gguf`는 학습 시드로만 쓰고 **절대 마운트하지 않습니다.** 초기 서빙은 CPU `SuffixCoopDrafter`만으로 돌고, 재시작 시에도 게이트를 통과해 기록된 incumbent만 자동 마운트됩니다.
4. **게이트 승격.** 학습 후보는 incumbent(없으면 suffix-only) 대비 4프롬프트 greedy A/B에서 실측 speedup **1.03배 이상**, 프롬프트별 회귀 **0.92배 이상**, greedy 패리티, UTF-8 무결성, draft 활성(tok/step > 1.05)을 모두 통과해야 마운트됩니다. 실패하면 incumbent로 롤백하고, 느린 사이드카는 서빙에 남지 않습니다.
5. **학습.** 사이클이 누적됩니다(기본 64스텝 × 배치 16 = 사이클당 1024 샘플-토큰). 유휴 시간에 걸쳐 10만~30만 토큰 규모 증류에 닿을 수 있습니다. 큰 선형 파라미터는 여유 VRAM 예산(768 MiB reserve 제외, 약 20 B/param) 안에서 FP32 마스터 가중치·anchor·`m`/`v`·grad를 GPU에 상주시키고, AdamW 커널이 FP16 미러까지 같은 패스에서 갱신합니다. 상주 파라미터는 스텝당 grad D2H + CPU AdamW + FP16 H2D + sync를 건너뜁니다. 예산에 안 들어가는 파라미터만 CPU 옵티마이저를 씁니다. fwd/bwd는 마이크로배치(기본 16) 단위로 단계별 실행됩니다.

통제된 실행을 위한 오프라인 명령도 그대로 있습니다.

```bash
ferrum auto-mtp init    -m dense.gguf -o sidecar.gguf [--ffn-ratio 0.375]
ferrum auto-mtp extract -m dense.gguf --ring replay.frmt [--max-prompts N] [--max-tokens N]
ferrum auto-mtp train   -m dense.gguf --in sidecar.gguf --ring replay.frmt -o out.gguf [--steps N] [--batch N]
ferrum auto-mtp bench   -m dense.gguf --mtp-patch out.gguf [--min-speedup 1.03] [--json]
```

| 환경 변수 | 기본값 | 의미 |
| :--- | :--- | :--- |
| `FERRUM_AUTO_MTP_CAPTURE_DUTY` | `16` | 라이브 포집 duty 분모 (`0`이면 라이브 포집 끔, self-play 포집은 유지) |
| `FERRUM_AUTO_MTP_TRAIN_STEPS` | `64` | 데몬 사이클당 학습 스텝 |
| `FERRUM_AUTO_MTP_TRAIN_SAMPLES` | `4096` | 사이클당 샘플 풀 크기 (`64..32768`로 clamp) |
| `FERRUM_AUTO_MTP_MICRO_BATCH` | `16` | 배치 fwd/bwd 마이크로배치 행 수 (`1..64`로 clamp) |
| `FERRUM_AUTO_MTP_GPU_ADAMW` | 켜짐 | `0`/`false`/`off`면 GPU 상주 AdamW 옵트아웃 |
| `FERRUM_AUTO_MTP_RESIDENT_MB` | 여유 VRAM - 256 MiB | 트레이너 GPU 상주 예산 상한 (미러 우선, 이후 상주 AdamW) |
| `FERRUM_AUTO_MTP_Q8_LORA` | auto | Phase-2 Frozen Q8_0 + Diag+LoRA 트레이너. 전량 상주가 VRAM 예산을 넘으면 자동 활성화, `1`/`force` 강제, `0`/`off` 비활성화 |
| `FERRUM_AUTO_MTP_EH_RANK` | `64` | eh_proj LoRA rank (`4..256` clamp, 예산에 맞춰 축소) |
| `FERRUM_AUTO_MTP_LORA_RANK` | `32` | Attn/FFN LoRA rank (`4..256` clamp, 예산에 맞춰 축소) |
| `FERRUM_AUTO_MTP_STREAM_MB` | `64` | 상주하지 못하는 미러용 FP16 가중치 스트리밍 스크래치. 할당은 CPU 트레이너로 떨어지지 않고 파라미터 단위로 저하된다(상주 미러/스트리밍/호스트 grad). lab TP=2 Phase-4 트레이너 `67.9` → `155.6 ms/step` 실측, `5`사이클 동안 악화(벤치마크 참조) |

상태(포집/드롭 카운트, self-play 위치, 게이트 결과와 speedup, 트레이너 ms/step)는 서버 상태/메트릭에 노출됩니다. [벤치마크](#벤치마크-및-비교-결과)의 정직한 상태 표기를 보세요. 형제 DFlash2 GGUF가 없을 때 폴백하는 1레이어 Glimmer auto-MTP 단독 사이드카는 아직 게이트를 못 넘었습니다(lab TP=2 Phase-4 main `3a9c52f`, 누적 `96`스텝·`5`사이클, 캡처 `4347`: 수락률 `0.29~0.37`, speedup `0.944~0.969`, 패리티 거부 `2/5`사이클, 승격 `0/5`, 트레이너 `67.9` → `155.6 ms/step`). 반면 형제 `dflash-<stem>.gguf`가 함께 있는 DFlash2 경로는 Phase-13(lab `2× RTX 2080 Ti` `TP=2`, `250 W` cap, ctx `2048`, 슬롯 1)에서 Default3 평균 **`90.30 tok/s`**(base `3163b65`: `79.21 tok/s`), `cache_n=0` `n7` 스윕 평균 **`82.09 tok/s`**(base: `78.40 tok/s`)로 `80 tok/s`를 돌파했으며, 수동 릴리즈 보류(release hold)는 그대로 유지됩니다.

---

## 내부 구조

```mermaid
flowchart TB
    subgraph UX["인터페이스 및 진입점"]
        CLI["ferrum agent / run / sh"]
        TUI["ferrum tui (11.4 MB) & Web Studio (/ui)"]
        PY["harness.py / harness_ui.py (선택형 stdlib Python)"]
        HTTP["OpenAI HTTP/SSE & /v1/agent/run + /metrics"]
    end

    subgraph Harness["자율 에이전트 하네스 (agent.rs)"]
        LEDGER["원장 (todo + note) & ThinkRouter (0턴 고정)"]
        CTX["2단계 컨텍스트 관리 (72% 정렬 마스킹 / 88% 요약)"]
        GATE["품질 게이트 (head:/verify:) & fact_log 비평가"]
        RL["내부 RL (UCB1 + MemRL Q) & RSI (--evolve)"]
        SUB["KV-인지 하위 에이전트 (delegate + adversarial_probe)"]
    end

    subgraph Tools["에이전트 전용 도구 (28+ 종)"]
        LSH["llm_shell (lsh): POSIX 내장 18종 + 스필 로그"]
        IDX["fast_index.rs / qh-fast (트라이그램 블룸) & repo_map"]
        SSH["SshMultiplexer (0.44 ms 웜 풀 + 자동 BG)"]
        WEB["2계층 웹 브라우저 (MicroEngine + 지연 CDP + Tavily)"]
        EXT["MCP (HTTP+SSE / stdio) & A2A 클라이언트/서버"]
    end

    subgraph Engine["하이브리드 추론 엔진 (Arc&lt;ServerState&gt;)"]
        CACHE["BPE 프리픽스 토큰 캐시 + SlotRole (Main/Aux)"]
        KV["통합 페이징 Q8_0 KV (-kvu) & 링버퍼 SWA"]
        SAMP["GPU Top-K + ThinkingGuard + 확률적 MTP"]
        HYB["HybridEngine (레이어/행/MoE 분할 + 슛아웃)"]
    end

    subgraph Backends["무SDK 런타임 GPU FFI + CPU"]
        CUDA["CUDA (nvcuda + nvrtc/nvcc, dp4a)"]
        ROCM["ROCm/HIP (amdhip64 + hiprtc, sudot4)"]
        VK["Vulkan 1.2/1.3 (메모리 내 SPIR-V 1.3)"]
        CPU["AVX2+FMA CPU 스레드풀 (IQ4/K-quant + DeltaNet)"]
    end

    CLI --> LEDGER
    TUI --> HTTP
    PY --> HTTP
    HTTP --> CACHE
    LEDGER --> CTX --> GATE --> RL
    LEDGER --> SUB --> CACHE
    LEDGER --> Tools
    GATE -->|"인프로세스 (HTTP 0)"| CACHE
    CACHE --> KV --> SAMP --> HYB
    HYB --> CUDA
    HYB --> ROCM
    HYB --> VK
    HYB --> CPU
```

### 소스 모듈 구성

| 계층 | 파일 | 라인 수 | 역할 |
| :--- | :--- | ---: | :--- |
| **추론 코어** | `rust_backend/src/main.rs` | 1,118 | CLI 라우터 (`serve`, `agent`, `tui`, `sh`, `bench`, `install`, `uninstall`, `run`) |
| | `rust_backend/src/server.rs` | 5,560 | 멀티스레드 HTTP/1.1 + SSE 서버, BPE 프리픽스 캐시, `/v1/agent/*`, `/ui`, `ferrum:*` `/metrics` |
| | `rust_backend/src/model.rs` | 9,844 | 멀티 샤드 GGUF 로더, 우선순위 티어링, `qwen4exp`/`muse-glimmer`/`qwen3`/`llama` 포워드 및 DFlash2 트리 스텝 |
| | `rust_backend/src/gguf.rs` | 722 | GGUF v2/v3 파서 및 멀티 샤드 mmap 로더 |
| | `rust_backend/src/kv_cache.rs` | 1,608 | 레이어별 `KvPool`, `SlotRole` 격리, 링버퍼 SWA, Q8_0/F16 KV 및 재귀 체크포인트 |
| | `rust_backend/src/quant.rs` | 1,650 | 11종 GGUF 양자화 포맷 역양자화 및 내적 연산 |
| | `rust_backend/src/sampler.rs` | 932 | `O(V)` / GPU Top-K, 확률적 DFlash2·Dirac 잔차 트리 검증, 샘플러 레벨 `ThinkingGuard` |
| | `rust_backend/src/tokenizer.rs` | 792 | Qwen4 `tiktoken` BPE, SentencePiece, UTF-16 서로게이트, 특수 토큰 경계 |
| | `rust_backend/src/chat.rs` | 2,285 | 단일 블록 Qwen4 XML & Muse Glimmer ATEM 채팅 템플릿 + 실시간 SSE 분리기 |
| **Auto-MTP** | `rust_backend/src/auto_mtp.rs` | 1,034 | `auto_mtp_v1` 사이드카 설정/가중치, scaffold, CPU 레퍼런스 forward, `SuffixCoopDrafter` |
| | `rust_backend/src/auto_mtp_daemon.rs` | 501 | 포집 페어링, 300시드 self-play, 승격 게이트 판정, incumbent 상태 영속화 |
| | `rust_backend/src/auto_mtp_train.rs` | 4,630 | 하이브리드 CPU/GPU 트레이너: GPU 상주 AdamW, 단계별 마이크로배치 fwd/bwd, 오프라인 `init/extract/train/bench` CLI |
| | `rust_backend/src/tiered_store.rs` | 983 | FRMT v1 mmap replay 링과 RAM/SSD 계층 예산 계획 |
| **GPU & 하이브리드** | `rust_backend/src/gpu_stream.rs` | 45,366 | `qwen4exp`·`muse-glimmer` 공용 단일/듀얼 GPU(`TP=2`/`PP=2`) 스트림 엔진 (CUDA `mma.sync` INT8 TC `b8` + `dp4a`·LDS `Q4_K`/`Q6_K`, 융합 `qkvg`, 융합 `Q4_K`/`Q6_K` LM-head argmax·`split-K` GQA, ROCm `sudot4`, 제로 DMA `vec4` BF16 `TP=2` Flag-AR, GPU DFlash2 트리 투기적 디코딩·piecewise CUDA graph, QSA, SWA 링 KV, MTP·N-gram) |
| | `rust_backend/src/backend_cuda.rs` | 2,254 | 동적 `nvcuda` + `nvrtc`/`nvcc` JIT 드라이버 (Windows/Linux/WSL2, 제로카피 오버플로) |
| | `rust_backend/src/backend_rocm.rs` | 1,749 | 동적 `amdhip64` + `hiprtc` 웨이브-행 GEMV JIT 및 `.hsaco` 디스크 캐시 |
| | `rust_backend/src/backend_vulkan.rs` | 1,087 | 동적 Vulkan 1.2/1.3 컴퓨트 백엔드 (`glslc`/`shaderc` 불필요) |
| | `rust_backend/src/spirv.rs` | 927 | 11종 양자화용 런타임 메모리 내 SPIR-V 1.3 바이트코드 생성기 |
| | `rust_backend/src/backend_cpu.rs` | 590 | AVX2+FMA CPU 스레드풀 (`IQ4_NL`/`IQ4_XS` 32-way LUT, K-quant, DeltaNet) |
| | `rust_backend/src/hybrid.rs` | 1,111 | GPU+CPU 동시 행/MoE 분할 및 ROCm vs Vulkan `IQ4_XS` 자동 슛아웃 |
| **에이전트 하네스** | `rust_backend/src/agent.rs` | 10,157 | 전체 루프: 원장, `ThinkRouter`, 마스킹/요약, 자동 BG 수신, 게이트, 비평가, RL/RSI, MCP/A2A |
| | `rust_backend/src/agent_tools.rs` | 1,823 | 샌드박스 FS, SSH, SSRF 가드 HTTP, 아카이브, 데이터 질의, BM25 기억, Keep-Alive 클라이언트 |
| | `rust_backend/src/llm_shell.rs` | 2,251 | 상태 유지형 크로스플랫폼 `lsh`(`ferrum sh`), 무스폰 POSIX 내장 18종, 압축기, 스필 로그 |
| | `rust_backend/src/fast_index.rs` | 670 | 인메모리+디스크 캐시 2048비트 트라이그램 블룸 필터, 리터럴 검색, `repo_map`, `symbol_impact` |
| | `rust_backend/src/ssh_mux.rs` | 1,299 | 영속 프레이밍 SSH 멀티플렉서 풀 (`0.44 ms` 웜 RTT, 자동 BG, EOF 자동 복구) |
| | `rust_backend/src/tui.rs` | 3,879 | 4탭 8패널 `FERRUM · STUDIO` 순수 Rust TUI (CJK 폭 정렬, 로그 tail, `11.4 MB` WS) |
| | `rust_backend/src/installer.rs` | 862 | 대화형·CLI 인스톨러/언인스톨러 (`full` vs `backend`, 포트 점검, CSPRNG API Key) |
| | `rust_backend/src/ota.rs` | 5,130 | 릴리즈 기반 OTA: GitHub 릴리즈 감시, `SHA256SUMS`·`--version` 검증, 이름 바꾸기 교체·롤백, 요청 대기 게이트웨이, 소켓 인계 자기 업그레이드 |
| | `rust_backend/src/os.rs` | 2,203 | 헤드리스 플래그, mmap, CSPRNG, UTF-8 콘솔 VT, 서브프로세스 없는 PDH & `/proc` 텔레메트리 |
| **컴패니언** | `harness.py` / `harness_ui.py` | 12.2K / 4.6K | 선택형 Python 3.10+ 표준 라이브러리 하네스, 4탭 SVG 웹 GUI & ANSI TUI |
| | `native/qh_fast.c` / `.rs` | 1.1K / 0.8K | 자동 빌드 무의존성 트라이그램 블룸 필터 + 심볼 테이블 가속기 |

### 지원 모델 및 양자화

- **아키텍처**: `qwen4exp` (**Qwen4-35B-A3B**: 4-스트림 HC, Engram PLE, Gated DeltaNet, QSA 라이트닝 인덱서, top-K MoE, `blk.40` MTP), `qwen3` / `qwen3moe`, `qwen2` / `qwen2moe`, `muse-glimmer` (**Muse-Glimmer-1.0 / 1.5-30B**: 링버퍼 SWA, NORM RoPE + NoPE, QK-Norm, ATEM 채널), `llama` / `mistral`.
- **양자화 11종**: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`.

---

## 에이전트 루프 및 내장 도구

```text
  계획 (todo + note) ──▶ 탐색 (실제 읽기/검색) ──▶ 실행 (원자적 편집 / lsh / 자동 BG)
          ▲                                                 │
          │            ┌── 품질 게이트 (head: + verify:) ◀───┘
          │            ▼         + 실행중 BG & 거짓 no-exec-tool 차단
          └── 보완 ────┴── 적대적 반증 프로브(자동) & fact_log 비평가
                                    │
                                    ▼
                     결론 + RL(UCB1/MemRL) + RSI + SFT/DPO/GRPO 자동 수집
```

| 분류 | 내장 도구 |
| :--- | :--- |
| **원장 · 장기기억** | `todo`, `note`, `memory_append`, `memory_search` (Okapi BM25 + 최신성 + $Q$-효용) |
| **코드 · 파일시스템** | `list_dir`, `find_files`, `read_file`, `grep`, `write_file`, `edit_file`, `multi_edit`, `fs_manage`, `repo_map`, `symbol_impact`, `git`, `git_commit` |
| **쉘 · 비동기 작업** | `llm_shell` (`lsh` / `ferrum sh`), `run_command` (소프트 타임아웃 자동 백그라운드), `bg_process` (`start`/`status`/`logs`/`wait`/`wait_any`/`stop`/`list`, 로컬·원격), `system_info`, `ask_user` |
| **데이터 · 네트워크 · 압축** | `data_query` (JSON/JSONL/CSV), `http_request` (SSRF 가드), `archive_tool` (Zip/Tar-Slip 방어) |
| **웹 (유휴 0 MB)** | `web_search` (Tavily / DDG / GitHub / SO / HN / Wiki), `web_browse` (`MicroEngine` + 지연 CDP) |
| **하위 에이전트 · 연동** | `delegate_subtasks` (슬롯/KV-인지 병렬 읽기/프로브), `a2a_send`, `a2a_get`, `a2a_card`, `mcp__<server>__<tool>` |
| **원격 SSH (설정 시)** | `remote_exec`, `remote_read`, `remote_grep`, `remote_write`, `remote_edit` (`remote.primary` 지원) |

---

## 설정

탐색 순서: `--config <경로>` → `./ferrum-harness.json`(폴백 `qwen-harness.json`) → `~/.ferrum-harness/config.json` → 스크립트 폴더 `ferrum-harness.json` → 내장 기본값.

예제 파일: [config.example.json](config.example.json), [examples/config.full.json](examples/config.full.json), [AGENTS.example.md](AGENTS.example.md), [MEMORY.example.md](MEMORY.example.md).

| 옵션 | 기본값 | 설명 |
| :--- | :--- | :--- |
| `api_base` | `http://127.0.0.1:8080/v1` | Ferrum / OpenAI 호환 API 주소 (`FERRUM_API_BASE` 또는 `QWEN_API`) |
| `api_key_env` / `api_key_file` | `FERRUM_API_KEY` | 선택형 Bearer 키 (`QWEN_API_KEY`, `OPENAI_API_KEY`도 확인) |
| `backend.provider` | `"ferrum"` | `"ferrum"` · `"openai-compat"` · `"custom"` (`backend.module_path`) |
| `backend.ferrum_backend` | `"auto"` | `"auto"` · `"cuda"` · `"rocm"` · `"vulkan"` · `"cpu"` |
| `think` | `"auto"` | `"auto"` · `"off"` · `"low"` · `"med"` · `"high"` · `"xhigh"` (KV 보존 라우팅) |
| `default_shell` | `"auto"` | 상태 유지형 **`lsh`**(`llm_shell` / `ferrum sh`)로 자동 해석 |
| `quality.mode` | `"strict"` | `"strict"` · `"standard"` · `"fast"` |
| `context.n_ctx` | `0` | `0` = `/props` 자동 감지 (폴백 `65536`) |
| `context.mask_at_tokens` / `compact_at_tokens` | `0` / `0` | `0` = 가용 프롬프트 예산의 `72%` / `88%` |
| `subagents.adversarial_probe` | `"auto"` | `critic_review` 직전 읽기/프로브 반증 하위 에이전트 자동 기동 |
| `remote.primary` | `false` | 로컬 FS/쉘 스키마를 숨기고 원격 SSH 개발서버 도구만 우선 사용 |
| `web.tavily_api_key_env` | `"TAVILY_API_KEY"` | 설정 시 Tavily Search/Extract 우선 사용 (미설정 시 무키 폴백) |

<details>
<summary><b>심화: 파인튜닝 데이터셋 내보내기(SFT/DPO/GRPO), 벤치마크 리포트, MCP/A2A & 임베딩 API</b></summary>

### 모델 비교 리포트 및 데이터셋 내보내기

```bash
# 모델×양자화 리더보드 집계 및 출력 (완료율, 1회 성공률, tg p50/p95, ctx별 속도, tok/W)
ferrum agent --report
python harness.py --report --output-format json

# 비밀정보 마스킹·원본 도구 출력 보존 SFT / ShareGPT / DPO / GRPO 내보내기
ferrum agent --export-dataset ./export --dataset-format all --min-reward 0.35
python harness.py --export-dataset ./export --only-gold --strip-reasoning
```

### MCP & A2A 서버

```bash
# 내장 무의존성 stdio MCP 에코 서버 점검
python harness.py --config examples/config.full.json --doctor

# 선택형 A2A JSON-RPC 서버 기동
export A2A_SERVER_TOKEN="change-me"
python harness.py --a2a-server 8787
```

### Python 임베딩 API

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
    "실패하는 테스트를 수정해줘",
    cfg=harness.load_config("ferrum-harness.json"),
    extra_tools=extra_tools,
    remote_write_guard=lambda p: "/my-agent-" in p,
)
```

</details>

---

## 테스트

```bash
# 순수 Rust 단위 · GPU · HTTP · 에이전트 · SSH mux · 비동기 BG · TUI · 인스톨러 테스트 (256 passed, 0 failed, 4 ignored — `cargo test --offline`)
cargo test --offline --manifest-path rust_backend/Cargo.toml

# Python 표준 라이브러리 전용 테스트 (60개: 모의 서버, MCP, A2A, 브라우저, TUI/GUI, 누출/의존성 감사)
python -m unittest discover -s tests -v
```

## 참고 문헌

- Yao et al. (2023), *ReAct: Synergizing Reasoning and Acting in Language Models*
- Shinn et al. (2023), *Reflexion* ([arXiv:2303.11366](https://arxiv.org/abs/2303.11366))
- Leviathan et al. (2023), *Fast Inference from Transformers via Speculative Decoding*
- Yang et al. (2024), *SWE-agent* (Agent-Computer Interfaces)
- JetBrains Research / TUM (2025), *The Complexity Trap* ([arXiv:2508.21433](https://arxiv.org/abs/2508.21433))
- Anthropic (2024–2025), *Building Effective Agents*, *Effective Context Engineering*

## 라이선스

[MIT License](LICENSE)로 배포됩니다.
