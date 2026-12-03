# 고정 테이블 F0 실험 기록

설치와 GPU 선택은 [프로젝트 README](../README.md)를 따른다. 명령은 저장소 루트에서 실행한다.

## F0 실험 설계

팔 관절 목표 7개와 그리퍼 열기·닫기를 50 Hz로 제어한다. 관측에는 관절 상태, 손끝·접시 상태, 테두리·목표 상대 위치, 음식 위치·활성 마스크, 접촉, 직전 행동이 들어간다. 새 실험은 들어 올린 이력, 목표 근처까지 들어 옮긴 이력, 유실 이력, 안정 시간도 제공한다. Critic은 음식의 상대 속도를 추가로 받는다. 학습 데이터는 시뮬레이터에서 수집한 on-policy 궤적이며 actor와 critic의 입력을 각각 정규화한다.

| 조건 | 보상 |
|---|---|
| `legacy` | 기존 가중합 17항과 기존 패널티 커리큘럼 |
| `goal` | 서빙 성공 전이에서 +1 |
| `potential` | 목표 보상과 `0.25 × (γ Φ(s′) − Φ(s))`의 합 |

세 조건 모두 목표에서 12 cm 이상 떨어진 곳에서 양손가락으로 접시를 4 cm 넘게 든 뒤, 운반 중 2 cm 초과 높이를 유지하고 목표 반경 5 cm 안에 들고 도달해야 한다. 이후 손을 떼고 목표 반경 3 cm 이내, 상판 높이 −5~10 mm, 법선 z 성분 0.97 초과, 선속도 3 cm/s 미만, 각속도 0.15 rad/s 미만을 0.30초 유지하면 안정 배치다. 활성 음식이 한 번도 접시 밖으로 벗어나지 않은 안정 배치를 서빙 성공으로 판정한다. 성공·낙하·과도한 기울기는 종료, 12초 시간 제한은 truncation이다.

Φ는 파지 전에는 두 거리 척도(10 cm, 1.5 cm)로 손끝의 테두리 접근을 측정한다. 양손가락이 접촉하면 접시 높이와 목표까지 수평 거리로 진척도를 계산한다. 실제 종료 상태의 Φ는 0, 시간 제한 시점에는 물리 상태에서 계산한 Φ를 사용한다. [환경](../galbot_plate/plate_env_cfg.py) · [성공 및 보상 수식](../galbot_plate/mdp/food.py)

## 실행 및 결과 해석

```bash
source .venv/bin/activate
export GALBOT_GPU_LAUNCHER=/root/tactile/.experiment-tools/run-gpu

# 무작위 행동 및 기존 체크포인트로 평가기 점검
bash scripts/on_gpu.sh 2 python -u scripts/f0/play_compare.py --task Galbot-Plate-F0-v0 --headless --eval 256 --random
bash scripts/on_gpu.sh 3 python -u scripts/f0/play_compare.py --task Galbot-Plate-F0-v0 --headless --eval 256 --trained checkpoints/F0_run4_model_50.pt

# 새 출력 경로를 지정한다. 세 조건 × 세 학습 seed, 조건당 동일 환경 스텝
python -u scripts/f0/run_f0.py --out runs/f0_rewards --seeds 41 42 43 --num-envs 256 --iterations 300 --eval-envs 256

# 보상을 선정한 뒤 같은 예산으로 감마를 비교한다. 예시는 potential을 선택했을 때의 실행이다.
python -u scripts/f0/run_f0.py --out runs/f0_gamma995 --rewards potential --gamma 0.995 --seeds 41 42 43 --num-envs 256 --iterations 300 --eval-envs 256

tensorboard --logdir runs
```

PPO 기본값은 rollout 24스텝, γ 0.99, GAE λ 0.95, 초기 학습률 1e−4, adaptive KL 목표 0.01, entropy 계수 0.006이다. 전체 설정은 각 실행의 `training/params/`에 저장한다. 256개 환경 × 24스텝 × 300회면 학습 seed 하나당 1,843,200개 전이다. 4초 후 보상의 할인 가중치는 γ 0.99에서 약 0.13, 0.995에서 약 0.37이다. [PPO 설정](../galbot_plate/agents/rsl_rl_ppo_cfg.py)

각 실행의 `eval.json`은 평가 seed에서 환경별 첫 에피소드를 끝까지 측정한 결과다. `grasped → lifted → lifted_near → settled → served`로 실패 지점을 찾는다. `grasped`는 적어도 한 스텝 양손가락이 닿은 비율이다. `success`와 `served`는 같은 주지표다. `food_retained`는 음식이 있는 환경에서만 집계한다. TensorBoard의 entropy, value loss, 업데이트 후 KL과 clip fraction은 정책 갱신 진단용이다. 후자의 두 값은 rollout의 마지막 스텝에 있던 모든 환경에서 측정한다.

`summary.json`에는 학습 seed별 결과, 평균 성공률, seed를 10,000회 재표집한 95% percentile bootstrap 구간이 들어간다. 단일 seed에서는 구간이 비어 있다. 예비 비교 뒤 최종 후보는 독립 학습 seed 5개 이상과 별도 평가 seed에서 재검증한다. 중간 체크포인트의 학습 곡선을 그릴 때는 각 체크포인트에 동일한 평가 seed와 `--reward`를 주고 x축을 누적 환경 스텝으로 맞춘다.

기존 `checkpoints/` 파일은 `--reward`를 생략해서 평가한다. 새 실행의 모델에는 학습 때와 같은 `--reward`를 지정한다. 기존 물리 보정, 로봇 에셋 생성, F0~F3 학습 이력은 [상세 가이드](../dish_serving.md)에 있다.

## F0 기준선 측정

평가 seed 10001에서 환경별 첫 에피소드를 측정했다. IK는 16개 환경에서 물리적으로 풀 수 있는지 확인한 값이다. 기존 PPO는 결정론적 추론으로, 무작위 정책은 매 스텝 8개 행동을 각각 균등분포에서 샘플링해 평가했다.

| 정책 | 에피소드 | 양손가락 접촉 | 4 cm 들기 | 목표 근처까지 들고 운반 | 서빙 성공 |
|---|---:|---:|---:|---:|---:|
| 무작위 행동 | 256 | 0 | 0 | 0 | 0 |
| 미학습 체크포인트, 결정론적 추론 | 256 | 0 | 0 | 0 | 0 |
| 기존 F0 run 3, model 500 | 256 | 174 | 13 | 0 | 0 |
| 기존 F0 run 4, model 50 | 256 | 50 | 1 | 0 | 0 |
| 스크립트 IK | 16 | 16 | 16 | — | 12 |

IK의 접촉·들기는 각 동작 구간 끝에서 읽은 값이고, PPO·무작위 정책은 에피소드 도중 한 번이라도 해당 조건에 도달한 횟수다. 기존 PPO에서 접촉한 50회 중 들어 올린 경우는 1회였다. 이 체크포인트의 우선 진단 대상은 파지 후 접시를 테이블에서 들어 올리는 동작이다.

## 50회 업데이트 예비 실험

GPU 2·3에서 초기화부터 독립적으로 학습했다. 위 실행 예시에서 `--iterations 50`을 사용한 결과다. 조건별 학습 seed는 41, 42, 43이고 seed당 학습량은 307,200 환경 스텝이다. 평가 seed는 10001이며 각 모델을 256회 평가했다. 표는 세 seed의 평균이고 괄호는 학습 seed를 재표집한 95% 구간이다.

| 보상 | γ | 양손가락 접촉 | 4 cm 들기 | 목표 근처 운반 | 안정 서빙 |
|---|---:|---:|---:|---:|---:|
| 기존 가중합 | 0.990 | 0% | 0% | 0% | 0% |
| 목표만 | 0.990 | 0% | 0% | 0% | 0% |
| 목표 + potential | 0.990 | 15.36% (0–41.41%) | 2.34% (0–7.03%) | 0% | 0% |
| 목표 + potential | 0.995 | 10.16% (0–30.47%) | 5.86% (0–17.58%) | 0.52% | 0% |

γ 0.990에서 seed별 들기 횟수는 18, 0, 0회였고 γ 0.995에서는 0, 45, 0회였다. 후자의 seed 42는 4회 목표 근처까지 들고 갔지만 안정 배치는 0회였다. 50회 업데이트로는 최종 성능과 γ의 우열을 판단하기 어렵다.

γ 0.990의 seed 41을 별도로 진단한 결과, 에피소드의 98.8%에서 손끝이 테두리 3 cm 이내에 도달했지만 8 mm 이내에 들어온 비율은 0.8%였다. 해당 범위에서 관측한 3스텝 모두 열기 명령이었다. 다음 비교에서는 같은 seed에서 정밀 접근에 도달하는 비율과 양손가락 접촉 후 들어 올리는 비율을 우선 확인한다. 예비 실험의 원시 결과는 로컬의 `runs/f0_pilot_50/summary.json`, `runs/f0_pilot_gamma995/summary.json`, 진단과 그래프는 `runs/f0_validation/`에 있다.

## F0 이어 학습과 초기 자세 비교

두 조건은 각 seed의 50번째 업데이트 체크포인트에서 모델, optimizer와 adaptive learning rate를 복원한다. 시뮬레이터 에피소드와 난수열은 재시작한다. 두 조건 모두 potential 보상과 γ 0.99를 유지하고 누적 100회와 300회 시점에 기본 초기 분포 256개 환경에서 평가한다. GPU 2는 기본 초기 자세를 유지하고, GPU 3은 매 리셋마다 50% 확률로 빈 접시의 테두리 가까이에 열린 그리퍼를 배치한다. 이 자세는 별도 seed에서 스크립트 IK로 수집하며 손가락 접촉이 없고 손끝과 테두리 거리가 8 mm 미만인 경우만 사용한다.

```bash
source .venv/bin/activate
export GALBOT_GPU_LAUNCHER=/root/tactile/.experiment-tools/run-gpu
mkdir -p runs/f0_continue
bash scripts/on_gpu.sh 3 python -u tools/scripted_check.py --task Galbot-Plate-F0-v0 --headless \
    --num_envs 256 --seed 7123 --save_pinch_starts runs/f0_continue/pinch_starts.pt
# 새 실험 디렉터리에서 각 명령을 별도 터미널 또는 tmux 세션으로 실행한다.
bash scripts/f0/continue_f0.sh 2 runs/f0_continue
bash scripts/f0/continue_f0.sh 3 runs/f0_continue
```

각 조건의 학습 seed는 41·42·43이다. `runs/f0_continue/{default,mixed}_s<seed>/updates_<100 또는 300>/` 아래에 학습 로그, 체크포인트와 평가 결과가 저장된다.

기본 자세와 근접 자세에서 동일한 모델을 평가한 결과는 [실험 5](../experiment_note/experiment_5.md)에 있다. 같은 300회 모델을 출발점으로 기본 자세 비율을 50%로 고정하고 테두리에서 1~8 cm 떨어진 시작 자세를 추가한 비교는 [실험 6](../experiment_note/experiment_6.md)에 실행 방법과 결과를 기록한다.

같은 시작 분포에서 관절 목표각과 손끝 상대 이동 IK로 각각 새로 학습한 비교는 [실험 7](../experiment_note/experiment_7.md)에 있다. IK 모델의 학습과 평가에는 모두 `--arm_action tcp`를 지정한다. 기존 체크포인트의 기본 행동은 `joint`다.

성공한 스크립트 시연으로 손끝 IK actor를 초기화한 뒤 같은 예산으로 PPO를 학습한 비교는 [실험 8](../experiment_note/experiment_8.md)에 기록했다. 모방 직후의 성능도 별도로 평가한다.

같은 모방 체크포인트에서 actor 관측 정규화의 고정 여부만 달리해 PPO 첫 50회의 파지와 들기를 비교한 기록은 [실험 9](../experiment_note/experiment_9.md)에 있다.

## SmolVLA 빈 접시 들기 비교

영상과 관절 상태로 빈 접시를 드는 비교 실험은 [실험 10](../experiment_note/experiment_10.md)에 기록한다. 시뮬레이터와 정책은 루트의 `.venv`를 사용한다. 아래 예시는 새 결과 디렉터리에 수집부터 평가까지 재현한다.

```bash
source .venv/bin/activate
export GALBOT_GPU_LAUNCHER=/root/tactile/.experiment-tools/run-gpu
out=runs/f0_smolvla_repeat

collect_visual() {
  bash scripts/on_gpu.sh "$1" .venv/bin/python tools/scripted_check.py \
    --task Galbot-Plate-F0-v0 --headless --benchmark --arm_action tcp \
    --num_envs "$2" --seed "$3" --visual_demos "$out/$4" \
    --phase_seconds 1.2 1.9 0.55 1.7 3.4 1.8 0.55 0.6
}
collect_visual 2 24 8201 train
collect_visual 3 8 8202 valid
collect_visual 2 48 8203 train

bash scripts/on_gpu.sh 3 .venv/bin/python -u scripts/smolvla_lift.py "$out"
bash scripts/on_gpu.sh 3 .venv/bin/python -u scripts/experiments/smolvla_online.py "$out"
```

최초 실행은 지정된 리비전의 공개 모델과 토크나이저를 다운로드한다. 지도학습 결과는 `supervised.pt`에 저장한다. 온라인 실행은 GPU 2의 Isaac Sim 프로세스를 직접 시작한다. GPU 3에서 고정된 지도 정책의 마지막 행동 출력에 선형 보정을 학습하고 critic을 업데이트한다. `online_heads.pt`는 해당 지도 체크포인트와 함께 사용한다. `online_metrics.json`의 `sft_eval`과 `ppo_eval`은 같은 초기 자세의 평가이고, `online_*`는 탐색을 포함한 학습 에피소드다.
