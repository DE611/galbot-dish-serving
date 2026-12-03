# 실험 11. SmolVLA가 파지에 실패한 자세에서 회복 시연 수집

실험 10의 지도 미세조정 체크포인트로 F0 빈 접시를 조작하다가 테두리를 놓친 자세에서, IK가 그리퍼를 다시 열고 정렬해 접시를 드는 시연을 수집했다. 원래 학습 시연 57개는 모두 155번째 인덱스에서 닫았다. 이번 수집에서는 손끝이 실제 목표 파지점 3.5 mm 안으로 들어오면 닫기를 시작했다.

## 수집 방법

- 물리 GPU 3에서 지도 미세조정된 SmolVLA가 8개 행동을 연속 실행하고 GPU 2에서 Isaac Sim이 물리와 RGB를 계산했다. 기존 온라인 PPO 보정을 적용하지 않은 지도 정책이 초기 접근을 담당했다.
- 접시를 한 번도 들지 않았고, 닫기 명령을 연속 5스텝 이상 실행하는 동안 양손가락 동시 접촉이 없으며, 손끝에서 가장 가까운 테두리 파지점까지 거리가 8~120 mm인 경우에 개입했다. 개입은 300스텝 전까지만 허용했다. 개입 시 시뮬레이터 상태를 재설정하지 않았다.
- IK는 손을 열고 위로 물러나 접시의 +y쪽 테두리 위에 정렬한 뒤, 접시 위치에 맞춰 하강했다. 정렬 뒤 손을 닫고 들어 올렸다. 교정 구간만 50 Hz로 267스텝 기록했다. 선별 조건은 종료·리셋 없이 마지막 15스텝 연속 양손가락 접촉과 접시 높이 4 cm 초과였다.
- 파일별 `rgb`·`state`·`action`은 기존 지도학습 로더와 같은 형식이다. `takeover_step`은 정책 실행 시작부터 센 개입 시점, `expert_close_step`은 교정 구간 안에서 IK가 처음 닫은 시점이다. `lifted`와 `height`는 해당 행동 실행 후의 물리 판정과 높이다.

## 결과

| 구분 | 시드 | 정책 실행 | 개입 | 안정 들기 | 저장 |
|---|---:|---:|---:|---:|---:|
| 훈련 | 8301 | 40 | 28 | 28 | 24 |
| 검증 | 8311 | 16 | 6 | 6 | 6 |

선별된 안정 들기 중 훈련 상한 24개와 검증 상한 6개를 저장했다. 상한을 넘긴 훈련 샘플은 환경 인덱스 순으로 잘랐다. 총 8,010개 시점에 대해 192×192 RGB, 관절 상태 9개, 행동 7개를 기록했다. 개입 당시 테두리까지의 거리는 저장된 30개에서 24.6~83.9 mm였다. 교정 구간 안에서 첫 닫기 시점은 126~138번 인덱스였으며, 최종 15스텝의 에피소드별 최저 높이는 4.5~9.2 cm였다.

30개 파일의 크기·텐서 형식, 유한한 상태·행동 범위, 저장된 닫기 시점과 명령의 일치, 마지막 15스텝의 연속 들기 판정을 검사했다. 기존 SmolVLA 지도학습 로더로 두 분할 모두 행동 길이 16의 배치를 읽었다. 이번 결과는 개입 조건에 해당한 자세에서 IK가 회복시킨 데이터다. 미개입 에피소드의 최종 성공률이나 데이터 추가 후의 정책 성능은 이 수집에서 측정하지 않았다.

## 재현

저장소 루트에서 새 출력 경로로 실행한다. 시뮬레이터는 내부에서 물리 GPU 2의 프로젝트 가상환경으로 시작한다.

```bash
source .venv/bin/activate
export GALBOT_GPU_LAUNCHER=/root/tactile/.experiment-tools/run-gpu
export HF_HUB_OFFLINE=1
root=runs/f0_smolvla
out=runs/f0_smolvla_recovery_repeat
bash scripts/on_gpu.sh 3 "$root/.venv/bin/python" scripts/experiments/smolvla_online.py "$root" --collect-recovery "$out/train" --seed 8301 --eval-envs 40 --limit 24
bash scripts/on_gpu.sh 3 "$root/.venv/bin/python" scripts/experiments/smolvla_online.py "$root" --collect-recovery "$out/valid" --seed 8311 --eval-envs 16 --limit 6
```

실제 수집본은 `runs/f0_smolvla_recovery/{train,valid}`, 예시 영상은 `runs/f0_smolvla_recovery/recovery_example.gif`에 있다.
