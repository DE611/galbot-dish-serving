# Galbot G1 Dish Serving RL: 음식이 담긴 접시를 쏟지 않고 옮기기

Isaac Sim 5.1 / Isaac Lab 2.3.2 기반으로, Galbot One Charlie(G1)의 왼팔 평행 그리퍼가 다음 과정을 강화학습(PPO, rsl_rl)으로 배우는 프로젝트입니다.

1. 음식이 랜덤하게 올라간 접시의 **rim(테두리)을 위에서 집는다** (rim pinch)
2. 들어 올린다
3. 목표 위치까지 **음식을 쏟지 않고** 옮긴다
4. 내려놓고 그리퍼를 연다

> 이 문서는 **다른 PC에서 환경을 처음부터 구성하고 학습을 이어서 진행**하기 위한 인수인계 문서입니다.
> 현재 진행 상황은 [7. 진행 기록](#7-진행-기록-2026-11-25-기준)과 [8. 다음 할 일](#8-다음-할-일)에 정리되어 있습니다.

---

## 1. 현재 상태 요약 (2026-11-25)

| 항목 | 상태 |
|---|---|
| 환경 (F0~F3 음식 단계) | 구현 완료 |
| 물리 검증 (스크립트 정책) | 통과. F3(음식 2~5개) 16 env에서 잡기 100%, 음식 유지 100%, 놓기 75~81% |
| 보상 자가점검 `test_food_mask.py` | 통과 |
| 학습 / 비교 / 평가 스크립트 | 구현 완료 |
| **F0 학습 (음식 없음)** | **진행 중에 중단.** 보상 shaping을 3번 수정했고, 4번째 run의 51 iteration에서 멈춤 |
| F1~F3 학습 | 아직 시작 안 함 |
| 모바일 베이스 (Stage 1/2) | 아직 구현 안 함. 현재는 베이스 고정, 같은 테이블 안에서 운반 |

---

## 2. 요구 환경

이 버전 조합으로 테스트했습니다.

| 항목 | 버전 |
|---|---|
| OS | Ubuntu 24.04 (x86_64) |
| GPU | RTX 4060 Laptop 8 GB (1024 env 학습 시 약 2.7 GB 사용) |
| Python | 3.11 (conda) |
| Isaac Sim | 5.1.0 (pip `isaacsim`) |
| Isaac Lab | v2.3.2 (커밋 `f4aa17f`, `v2.3.2-13`) |
| PyTorch | 2.7.0+cu128 |
| rsl-rl-lib | **5.0.1** (actor/critic 모델 구조가 4.x 이전과 다름) |
| gymnasium | 1.2.1 |

최초 실행 때 인터넷이 필요합니다. Galbot 로봇 USD를 NVIDIA Nucleus(S3)에서 받아옵니다.

### 2.1 설치

```bash
# 1) conda env
conda create -n env_isaaclab python=3.11 -y
conda activate env_isaaclab

# 2) PyTorch + Isaac Sim 5.1
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

# 3) Isaac Lab v2.3.2
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab && git checkout v2.3.2     # 원본 PC는 f4aa17f (v2.3.2 + 13 commits)
./isaaclab.sh --install                # isaaclab, isaaclab_assets, isaaclab_tasks, isaaclab_rl 설치
pip install rsl-rl-lib==5.0.1
cd ..

# 4) 이 레포
git clone https://github.com/DE611/galbot-dish-serving.git
cd galbot-dish-serving
```

이 레포는 pip로 설치하지 않습니다. 스크립트들이 레포 루트를 `sys.path`에 추가하는 방식으로 `galbot_plate` 패키지를 불러옵니다.
**모든 명령은 레포 루트에서** `python -u ...`로 실행하세요.

### 2.2 설치 확인

```bash
python -u test_food_mask.py                      # -> "test_food_mask: OK"
python -u tools/scripted_check.py --task Galbot-Plate-F3-v0 --num_envs 16 --headless
```

`scripted_check`의 정상 출력은 대략 아래와 같습니다. 핵심은 `close` 단계에서 grasped=1.00, `retreat` 단계에서 placed≈0.75~0.8입니다.

```
[close   ] tcp_err=0.001 ... grasped=1.00 on_frac=1.00 ...
[lift    ] ... plate_z=0.088 ... grasped=1.00 on_frac=1.00 ...
[retreat ] ... placed=0.75 ...
```

---

## 3. 레포 구조

```
dish_serving.md                 이 문서
galbot_plate/
  __init__.py                   gym 등록: Galbot-Plate-F0-v0 ~ F3-v0
  plate_env_cfg.py              Scene / Obs / Action / Command / Event / Reward / Termination (전체 설정)
  mdp/food.py                   접시·음식 관련 관측, 보상, 리셋 이벤트, 종료 조건
  agents/rsl_rl_ppo_cfg.py      PPO 하이퍼파라미터
assets/
  plate.usd                     tools/make_plate_usd.py로 생성 (rim이 있는 compound primitive 접시)
  galbot_pads.usd               tools/make_robot_usd.py로 생성 (Galbot USD 참조 + 손가락 패드 + mimic 제거)
scripts/
  train.py                      headless 학습 (단계마다 model_init.pt 저장)
  play_compare.py               좌(학습 전) / 우(학습 후) 렌더 비교, --eval 수치 평가
tools/
  make_plate_usd.py, make_robot_usd.py   에셋 생성
  scripted_check.py             IK 스크립트 정책으로 물리 검증 (학습 전에 반드시 실행)
  diag_policy.py                체크포인트 진단 (rim 근처에서 그리퍼 개폐 비율, rim과의 거리)
  inspect_*.py, jac_check.py    디버깅에 썼던 도구
checkpoints/                    인수인계용 체크포인트 (7장 참고)
test_food_mask.py               on_frac / spill / placed 로직 assert 테스트
```

에셋은 이미 커밋되어 있습니다. 접시 형상이나 손가락 패드를 바꿨을 때만 다시 생성하세요.

```bash
python -u tools/make_plate_usd.py
python -u tools/make_robot_usd.py      # 인터넷 필요 (원본 Galbot USD를 참조)
```

---

## 4. 실행 방법 (단계별 진행 루프)

정해진 진행 방식은 **각 단계를 headless로 학습한 뒤, GUI에서 학습 전과 학습 후 정책을 나란히 비교하고, 다음 단계로 넘어가는 것**입니다.

```bash
# TensorBoard (상시)
python -m tensorboard.main --logdir logs/rsl_rl/galbot_plate --port 6007

# 1) 학습: 첫 단계는 처음부터, 다음 단계부터는 이전 단계 체크포인트에서 시작
python -u scripts/train.py --task Galbot-Plate-F0-v0 --headless --num_envs 1024
python -u scripts/train.py --task Galbot-Plate-F1-v0 --headless --num_envs 1024 --init <F0 run>/model_XXXX.pt
#    -> logs/rsl_rl/galbot_plate/<시각>_<단계>/  (model_init.pt = 이 단계를 시작할 때의 가중치)

# 2) 렌더 비교: env 0(왼쪽) = 학습 전, env 1(오른쪽) = 학습 후. 두 env는 같은 초기 상태에서 시작
python -u scripts/play_compare.py --task Galbot-Plate-F0-v0 \
    --init <run>/model_init.pt --trained <run>/model_XXXX.pt --episodes 3 [--video]

# 3) 수치 평가 (다음 단계로 넘어가는 기준: 성공률 0.8 이상, 음식 유지율 0.9 이상)
python -u scripts/play_compare.py --task Galbot-Plate-F3-v0 --trained <ckpt> --eval 256 --headless

# 진단: 정책이 rim 근처에서 그리퍼를 열고 있는지 닫고 있는지, rim과의 거리
python -u tools/diag_policy.py --ckpt <ckpt>
```

`play_compare`는 두 env의 초기 조건(로봇 관절, 접시 pose와 질량, 음식 위치, 목표)을 동기화합니다. 비교 모드에서는 time_out 외의 종료 조건을 끕니다. 그래서 실패한 장면도 에피소드가 끝날 때까지 화면에 남아 있습니다.

---

## 5. 환경 설계 (MDP)

### 5.1 Scene

| 요소 | 내용 |
|---|---|
| 로봇 | `GALBOT_ONE_CHARLIE_CFG` (베이스 고정, `(-0.6, 0, -0.8)`). 왼팔 7DoF와 평행 그리퍼만 사용 |
| 테이블 | 0.7 × 1.4 × 0.8 m 큐보이드. 상판이 z = 0 |
| 접시 | 지름 22 cm, 바닥 두께 8 mm, **수직 rim** 높이 2.4 cm, 두께 4 mm (rim은 박스 16조각으로 구성). 질량 0.2 kg (DR ×0.8~1.2) |
| 음식 | `RigidObjectCollection` 5 슬롯. 쓰지 않는 슬롯은 바닥의 주차 위치로 보내고 mask로 제외 |
| 센서 | `ee_frame` (TCP = `left_gripper_tcp_link`), 손가락별 ContactSensor (접시만 필터). **센서 하나에 body 하나여야 필터가 동작함** |

TCP 좌표축: **x = 접근축** (손가락이 향하는 방향, 초기 자세에서 아래쪽), **y = 벌림축**. 손끝은 TCP보다 2.0 cm 앞(x 방향)에 있습니다.

### 5.2 음식 단계 (gym task)

| Task | 음식 |
|---|---|
| `Galbot-Plate-F0-v0` | 없음 |
| `Galbot-Plate-F1-v0` | 큐브 1~2개 (마찰 1.0) |
| `Galbot-Plate-F2-v0` | 2~5개. 큐브, 원통, 납작 디스크를 env마다 랜덤 |
| `Galbot-Plate-F3-v0` | 2~5개. 구른 구(방울토마토)를 포함하고 마찰을 낮춤 |

관측과 액션 차원은 모든 단계가 같습니다. 그래서 이전 단계 체크포인트를 그대로 `--init`으로 넘겨 이어 학습할 수 있습니다.

### 5.3 Observation (policy, 로봇 base frame 기준)
- 왼팔과 그리퍼의 joint pos (rel) / vel, last action
- TCP pose (pos + quat)
- 접시 위치, 법선 벡터, 선속도, 각속도
- rim 집기 지점 − TCP (집기 지점은 접시 둘레 중 TCP와 가장 가까운 점, 높이 `RIM_Z`)
- 목표 − 접시
- 음식 위치 (접시 frame, 5×3, 비활성 슬롯은 0), active mask (5)
- 손가락 접촉 flag (2)
- critic 전용: 음식의 접시 대비 상대 속도 (`obs_groups = {"actor": ["policy"], "critic": ["policy", "critic"]}`)

### 5.4 Action
- 왼팔 7 joint: `JointPositionAction` (scale 0.5, default offset)
- 그리퍼: `BinaryJointPositionAction` (음수 = 닫기 0.0, 0 이상 = 열기 **0.012**/손가락)

### 5.5 Command / Event / Termination
- **Command** `plate_goal`: 접시를 놓을 목표 위치. base frame 기준 x ∈ [0.55, 0.68], y ∈ [−0.08, 0.06], z = 테이블 상판
- **Reset 순서가 중요**:
  1. `reset_scene_to_default(reset_joint_targets=True)`
  2. 팔 관절 노이즈 ±0.05
  3. `reset_plate_and_food`: 접시 x ∈ [−0.12, −0.02], y ∈ [0.22, 0.30], yaw 랜덤. 음식은 반경 4.5 cm 안에 rejection sampling으로 배치
- **Startup**: 손가락 질량 80 g, 접시 질량 DR
- **Termination**: time_out 12 s, 접시 낙하 (z < −5 cm), 접시 기울기 > 45°

### 5.6 Reward (현재 값)

`on_frac` = 활성 음식 중 접시 위(반경 12 cm, 높이 −0.5 ~ 6 cm)에 남아 있는 비율입니다. 음식이 없으면 1입니다.

| Term | 정의 | weight |
|---|---|---|
| reach_rim | 1 − tanh(‖TCP − rim 지점‖ / 0.1) | 1.0 |
| reach_rim_fine | 같은 식, std 0.015 | 2.0 |
| tcp_align | 손가락이 아래를 향함 × 벌림축 ∥ 반지름 방향 | 0.5 |
| gripper_shaping | 첫 lift 전에만: rim 지점에서 0.8~5 cm일 때 열기 명령, 0.8 cm 이내일 때 닫기 명령이면 +1 | 1.0 |
| grasped | 양 손가락 모두 접시와 접촉 (> 0.5 N) | 2.0 |
| lifted | grasped이고 접시 높이 > 4 cm | 5.0 |
| transport_coarse / fine | carry(잡은 상태이면서 한 번 이상 들었음) × on_frac × (1 − tanh(d_goal / 0.3 또는 0.05)) | 10 / 5 |
| placed | 한 번 이상 들었음 & 목표 xy 3 cm 이내 & 테이블 위 & 수평 & 손을 놓음. on_frac을 곱함 | 40 |
| food_kept | grasped × on_frac (음식이 있는 env에서만) | 2.0 |
| spill_event | 이번 step에 접시를 벗어난 음식 수 (**전이 시점에만** 카운트) | −5 |
| food_slip | grasped × Σ‖v_food − v_plate‖² | −0.5 |
| plate_tilt | grasped × (1 − n_z) | −5 |
| plate_acc | grasped × (‖a‖² + 0.1‖α‖²) | −1e-3 |
| failure | 낙하 또는 기울기 초과로 종료 | −10 |
| action_rate / joint_vel | L2. 커리큘럼으로 2만 step에 걸쳐 −1e-4 → −1e-2 | |

설계 원칙:
- 운반 보상에 `on_frac`을 곱합니다. 쏟으면서 빨리 옮기는 해법을 막기 위해서입니다.
- placed에는 `was_lifted`가 필요합니다. 접시를 밀어서 목표까지 끌고 가는 hack을 막기 위해서입니다.
- spill은 음식이 접시를 벗어나는 순간에만 패널티를 줍니다. 계속 패널티를 주면 에피소드를 빨리 끝내려는 동기가 생기기 때문입니다.

---

## 6. 물리 이슈와 해결 (원본 Galbot 에셋에서 꼭 알아야 할 것)

| 증상 | 원인 | 해결 |
|---|---|---|
| IK가 발산하고 팔이 엉뚱한 곳으로 감 | `reset_scene_to_default`가 관절 목표를 0으로 남겨서 다리/토르소가 주저앉음 | `reset_joint_targets=True` |
| 팔 응답이 매우 느림 | USD 팔 게인 kd = 1e5 | 왼팔 kp 400, kd 40 (0.3 s 안에 수렴) |
| 쥐는 힘이 약 1.3 N뿐이라 접시가 빠짐 | USD 그리퍼 drive kd = 1e5, maxForce 2 N | 그리퍼 kp 2e4, kd 100, effort **40 N (가정값. 실제 G1 사양으로 보정 필요)** |
| 쥐는 순간 접시가 튀어 오름 | 오른 손가락이 PhysX **mimic joint**인데 drive까지 걸려 서로 충돌 | `make_robot_usd.py`가 mimic API를 제거하고 두 손가락을 독립 drive로 (Franka 방식) |
| 접시가 집힌 점을 축으로 회전하며 빠짐 | 손가락 collision이 convex hull이라 선 접촉 | 손끝 안쪽에 평평한 박스 패드 (5 × 2.2 cm, μ 1.2) 추가. 손가락 질량 80 g, articulation solver iteration 32 |
| rim이 기울어져 있으면 집히지 않음 | 바깥으로 20° 기울어진 rim은 두 점 접촉 → 짝힘이 생김 | **수직 rim** |
| 열린 손가락이 음식을 눌러 폭발 | 그리퍼를 0.04로 열면 안쪽 손가락이 음식 영역에 착지 | 지름 22 cm 접시, 열림 0.012, 음식 반경 4.5 cm |
| 손끝이 테이블에 닿음 | 손끝이 TCP보다 2 cm 앞에 있음 | `RIM_Z = 0.032` (손끝이 접시 바닥면 4 mm 위) |

스크립트 정책 검증 결과 (`tools/scripted_check.py`, 16 env):

| 조건 | 잡기 | 음식 유지 | 놓기 |
|---|---|---|---|
| F0 | 100% | n/a | 88% |
| F1 | 100% | 100% | 81% |
| F3 속도 1× | 100% | 100% | 75% |
| F3 속도 2× | 100% | 100% | 44% |

무거운 접시는 들었을 때 최대 약 35° 기울어집니다. 이걸 손목으로 보정하는 것도 RL이 배워야 할 부분입니다.

---

## 7. 진행 기록 (2026-11-25 기준)

모든 F0 학습은 1024 env, 1 iteration당 약 1.4~1.9 s로 돌렸습니다.

| Run | 보상 변경 | 결과 | 중단 이유 |
|---|---|---|---|
| 1 | 초기 설계 | reach_rim이 0.72에서 정체 (rim에서 약 3 cm), 300 it까지 grasp 0 | std 0.1 kernel이 cm 단위 정밀도를 끌어내지 못함 → `reach_rim_fine` 추가 |
| 2 | + reach_rim_fine | 369 it에서 grasp 약 0 | 진단해 보니 **그리퍼를 닫은 채로** rim 바깥 2 cm에서 맴돎 (닫힌 손가락은 rim을 사이에 넣을 수 없음) → "rim 근처에서 열기" 보상 추가 |
| 3 | + gripper_open_near | 500 it에서 rim 지점에 정확히 도달 (d≈0). 그러나 **열린 채로 멈춰서 닫지 않음** | 열고 있기만 해도 보상 +1이라 닫을 이유가 약함 → 거리에 따라 열기/닫기를 보상하는 `gripper_shaping`으로 교체 |
| 4 | gripper_shaping, run 3의 model_500에서 이어 학습 | 51 it에서 사용자 요청으로 중단 | — |

### 인수인계 체크포인트 (`checkpoints/`)

| 파일 | 내용 |
|---|---|
| `F0_untrained_init.pt` | 학습 전 랜덤 정책. F0 비교 시 **왼쪽(학습 전)**에 사용 |
| `F0_run3_model_500.pt` | rim 지점에 정확히 접근하지만 그리퍼를 닫지 않는 정책 |
| `F0_run4_model_50.pt` | run 4의 마지막 저장 (gripper_shaping으로 50 it 진행) |

run 4 중단 직전 로그 (51 it): `gripper_shaping 0.26, grasped 0.004, lifted 0.0007, placed 0.074`

> **확인 필요:** lifted는 거의 0인데 placed가 0.074로 나왔습니다. 짧게 들어 올렸다가(was_lifted 플래그가 켜짐) 접시를 끌어서 목표로 보내는 hack일 수 있습니다. 이어서 학습할 때 `play_compare`로 실제 동작을 확인하세요. hack이 맞다면 placed 조건에 "목표 근처에서 carry 상태였음"을 추가하는 방안이 있습니다.

---

## 8. 다음 할 일

1. **F0 학습 재개** (run 4를 이어서):
   ```bash
   python -u scripts/train.py --task Galbot-Plate-F0-v0 --headless --num_envs 1024 \
       --max_iterations 1000 --init checkpoints/F0_run4_model_50.pt
   ```
   - 확인할 지표: TensorBoard의 `Episode_Reward/grasped`, `lifted`, `placed`
   - 300~400 it가 지나도 grasped가 늘지 않으면 `tools/diag_policy.py`로 rim 근처 그리퍼 열기 비율과 rim 거리를 확인
2. F0 완료 후 렌더 비교:
   ```bash
   python -u scripts/play_compare.py --task Galbot-Plate-F0-v0 --init checkpoints/F0_untrained_init.pt --trained <F0 최종>
   ```
   그다음 `--eval 256`으로 수치 기준(성공률 0.8 이상, on_frac 0.9 이상)을 확인합니다.
3. F1 → F2 → F3 순서로 진행합니다. 각 단계는 이전 단계 최종 체크포인트를 `--init`으로 넘깁니다. 비교 렌더의 왼쪽은 그 run의 `model_init.pt`입니다.
4. 이후 확장 (설계만 되어 있음):
   - **Stage 1**: 테이블 A에서 B로 운반. 베이스는 스크립트로 이동
   - **Stage 2**: 베이스 (vx, vy, wz)까지 정책이 제어
   - 구현 방법: Galbot USD에 더미 prismatic x / y와 revolute yaw joint를 추가 (`tools/make_robot_usd.py` 확장). 액션은 `JointVelocityAction`, 실제 기구학에 맞추려면 `NonHolonomicActionCfg`

---

## 9. 주의사항

- **`app.close()`가 멈추는 경우가 있습니다** (원본 PC). 그래서 모든 스크립트는 `os._exit()`로 종료하고, excepthook에서도 강제 종료합니다. 출력이 버퍼링되지 않도록 항상 `python -u`로 실행하세요.
- 프로세스를 종료할 때 `pkill -f "scripts/train.py"`처럼 넓은 패턴을 쓰면, 그 문자열이 들어간 자기 셸까지 같이 죽습니다. 실행 경로로 앵커를 걸어 PID로 종료하세요:
  `kill $(pgrep -f "^$(which python) -u scripts/train.py")`
- 그리퍼 힘 40 N, 패드 마찰 1.2, 손가락 질량 80 g은 **시뮬레이션 안정성을 위한 가정값**입니다. sim-to-real을 하려면 실제 G1 사양으로 보정해야 합니다.
- `F2`/`F3`는 `MultiAssetSpawnerCfg`를 쓰기 때문에 `replicate_physics=False`입니다 (모든 단계 공통). 그래서 시작이 조금 느립니다.
- 학습 시작 직후 episode length가 짧게 나오는 건 `init_at_random_ep_len=True` 때문이며 정상입니다.
