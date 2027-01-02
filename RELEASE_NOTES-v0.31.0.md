# ferrum v0.31.0

`serve --auto-mtp` 단독 실행만으로 Dense 모델의 사후 MTP 이식이 실제로 닫힌 루프가 되도록, v0.30.0의 세 가지 연결 누락을 보완했습니다.

## 주요 변경 사항

- **실시간 샘플 포집**: 디코드 스텝이 커밋된 3-tap 히든 행과 top-32 teacher 행을 짝지어 `replay.frmt` 링에 비차단으로 보냅니다. 기본 duty cycle(16스텝 버스트/쿨다운, `FERRUM_AUTO_MTP_CAPTURE_DUTY`로 조정, `0`이면 라이브 포집 끔)로 트래픽 영향은 캡처 버스트 구간에만 국한되고, 채널이 차면 샘플을 버리고 카운트만 올립니다. 오프라인 `auto-mtp extract`와 같은 샘플 규칙(`taps(p) + logits(p+1)`)과 링 포맷을 유지합니다.
- **유휴 self-play**: 링이 학습 임계(64) 미만이거나 목표(4096) 미만이면, 3초 이상 유휴일 때 내장 300시드를 48토큰 청크로 번갈아 생성해 샘플을 채웁니다. 트래픽이 있으면 포집 드레인만 하고, 청크 사이마다 양보합니다. 더 이상 `waiting_samples`에 고착되지 않습니다.
- **미학습 사이드카 즉시 장착 금지**: `gen_000_init.gguf`는 학습 시드로만 쓰고 마운트하지 않습니다. 초기 서빙은 CPU `SuffixCoopDrafter`만으로 돌고, 재시작 시 자동 마운트도 게이트를 통과해 기록된 incumbent만 허용합니다(최신 `gen_*.gguf` 스캔 제거).
- **라이브 승격 게이트**: 후보는 incumbent(없으면 suffix-only) 대비 4프롬프트 greedy A/B에서 실측 speedup 1.03배 이상, 프롬프트별 회귀 0.92배 이상, greedy 패리티, UTF-8 무결성, draft 활성(tok/step > 1.05)을 모두 통과해야만 마운트됩니다. 실패하면 incumbent로 롤백하고, 속도 실패는 학습 시드만 전진, 패리티 실패는 시드도 전진시키지 않습니다. 오프라인 `auto-mtp bench`에도 `--min-speedup` 게이트를 추가했습니다.
- **트레이너 가속**: CPU 선형 fwd/bwd와 AdamW를 행/원소 청크 병렬화하고(기존에는 eh_proj가 단일 스레드 임계 경로), 데몬 트레이너가 CPU 강제 대신 GPU 트레이너를 쓰며, 사이클 간 트레이너를 유지해 옵티마이저 상태와 커널 컴파일을 상각합니다. 배치 RNG 시드를 누적 스텝으로 바꿔 매 사이클 같은 배치를 반복하던 문제도 고쳤습니다. 사이클당 64스텝×배치16=1024 샘플-토큰(`FERRUM_AUTO_MTP_TRAIN_STEPS`/`FERRUM_AUTO_MTP_TRAIN_SAMPLES` 조정 가능)이 누적되어 10만~30만 토큰 규모 학습이 유휴 시간에 걸쳐 진행됩니다.
- **상태 노출**: auto-MTP 상태에 포집/드롭 카운트, self-play 시드 위치, 게이트 결과·speedup·양쪽 tok/s·수락률, 트레이너 ms/step을 추가했습니다.

## 알려진 천장

Muse Glimmer 30B 실측(원본 44.64 tok/s, 미학습 사이드카 41.01 tok/s = 0.919배) 기준, 이 릴리즈는 느린 사이드카가 서빙에 붙는 것을 막고 학습 루프를 닫는 것이 목적입니다. 100+ tok/s는 수락률이 손익분기(50~65%+)를 넘는 대량 증류와 Dense 본체 베이스라인 자체의 상향이 함께 필요하며, 이 릴리즈만으로 보장하지 않습니다.

## DFlash2 Phase-5~13: lab 80 tok/s 돌파

- **형제 DFlash2 자동 발견**: 모델 옆 `dflash-<stem>.gguf`가 있으면 1레이어 auto-MTP 사이드카보다 우선 적용됩니다. TP=2 `b<=16` Flag-AR all-reduce, 기본 `n_max=7`(Phase-9), 무재시작 `dflash-sweep` 하네스(Phase-8)로 스윕할 수 있습니다. Phase-6 Tier-1은 lab 평균 26.5 tok/s 회귀로 revert됐습니다.
- **Phase-10~12**: 토큰별 Flag-AR, b1/b8 패리티 정합, CUDA TC b8(레지스터 가드 <=96), TP=2 DFlash2 draft piecewise CUDA graph, 융합 Q6_K LM-head argmax, 융합 post-conv residual+prenorm+Q8_1, Split-K/b1 패리티 정합. lab Default3 평균 79.07~79.21 tok/s까지 올랐습니다.
- **Phase-13**: 128스레드 Q4_K INT8 Tensor Core b8 커널 5종을 sm_75 <=96 레지스터·0-spill로 재타일링(`sg1_warnings=0`). lab 2× RTX 2080 Ti TP=2(250 W cap, ctx 2048, 슬롯 1, temp 0, 256토큰 greedy) 실측 **Default3 평균 90.30 tok/s**(base 79.21 대비 +14.00%), 격리 `cache_n=0` n7 스윕 **평균 82.09 tok/s**(base 78.40 대비 +4.71%), `parity_vs_verify_ref` 3/3 통과. 두 조건 모두 80 tok/s 목표를 넘겼습니다. 이 수치는 lab 조건이며 PC 속도가 아닙니다.
- **체크포인트 마스킹 패닉 수정**(v0.30.1 핫픽스 포함): "Bearer " 뒤 한글이 오면 문자 중간을 가리켜 패닉하던 비밀정보 마스킹을 문자 경계까지 전진하도록 고쳤습니다.
- **continuum 프로파일 자동 동기화**와 **에이전트 모드 디렉토리 자동 감지**가 포함됩니다.
- **정직한 한계**: 형제 DFlash2 GGUF가 없을 때 폴백하는 1레이어 auto-MTP 사이드카 단독 경로는 아직 승격 게이트(speedup >=1.03, 패리티)를 통과하지 못했습니다(Phase-4: speedup 0.944~0.969, 승격 0/5). 게이트를 통과하지 못한 사이드카는 마운트되지 않습니다.
