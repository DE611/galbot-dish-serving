# Galbot 로봇의 접시 서빙

음식이 담긴 접시를 옮기려면 로봇은 접시 가장자리를 잡고, 음식이 쏟아지지 않도록 수평을 유지한 채 들어 올려야 한다. 이 프로젝트는 **시연을 보고 배운 로봇이 접시를 들어 올리는 동작을 강화학습으로 개선할 수 있을까?**라는 질문에서 출발했다.

Isaac Lab에서 Galbot이 한 테이블의 접시를 집어 다른 테이블에 내려놓는 상황을 구현했다. 음식과 도착 테이블의 위치를 바꾸어 가며 SmolVLA, ACT, Diffusion Policy의 서빙 성능을 비교했다. 각 모델에는 접시를 들어 올리는 동안 팔과 그리퍼의 움직임을 조정하는 보정기를 연결하고, 이를 PPO와 GRPO로 학습했다.

[서빙 시연 영상](demo/) · [실험 결과](experiment_note/experiment_53.md#새-장면-64개에서의-엄격-서빙)

## 파일 구성

| 경로 | 내용 |
|---|---|
| [galbot_plate/](galbot_plate/) · [assets/](assets/) | 서빙 환경, 보상과 성공 조건, 로봇·접시 모델 |
| [scripts/](scripts/) | 환경 설치, 시각 정책 학습, 강화학습 보정기 학습과 서빙 평가 |
| [tools/](tools/) | 전문가 시연 수집과 시뮬레이터 제어 |
| [checkpoints/](checkpoints/) | 평가에 사용하는 학습된 모델과 보정기 |
| `runs/` | 학습 데이터, 실험별 체크포인트와 실행 결과 |
| [demo/](demo/) · [experiment_note/](experiment_note/) | 시연 영상과 실험 기록 |

## 환경 설정

NVIDIA 드라이버, Docker, NVIDIA Container Toolkit이 설치된 Linux 호스트에서 시작한다. 프로젝트 폴더에서 다음 명령으로 실험에 사용한 CUDA 12.8.0·cuDNN 기반 이미지를 빌드하고 컨테이너를 연다.

```bash
docker build -t galbot - < Dockerfile
printf '사용할 GPU 번호를 입력하세요 (여러 개면 쉼표로 구분): '
read -r GPUS
docker run -it --name galbot --gpus "\"device=$GPUS\"" --shm-size=32g \
  --mount type=bind,source="$PWD",target=/workspace/galbot \
  --mount type=volume,source=galbot-venv,target=/workspace/galbot/.venv,volume-nocopy \
  galbot
```

서빙 데모는 GPU 한 장으로 실행할 수 있다. 아래의 전체 학습 실험에는 두 장을 선택한다.

컨테이너 안에서 프로젝트 패키지를 설치한다. 마지막 명령은 Isaac Sim을 처음 불러와 터미널에 이용약관을 표시한다.

```bash
bash scripts/setup.sh
source .venv/bin/activate
python -c 'import isaacsim'
```

## 학습된 모델 다운로드

[Google Drive에서 학습된 모델 다운로드](https://drive.google.com/drive/folders/1uBunT8dh35ehggDawkkKZDO-YmaoAK26?usp=sharing)

SmolVLA, ACT, Diffusion Policy의 학습된 가중치와 각 모델의 PPO·GRPO 보정기(시드 42, 51, 52)를 제공한다. 위 폴더에서 `galbot-serving-weights.tar.gz.part00`부터 `part04`까지 다섯 파일을 모두 내려받아 프로젝트 폴더에 둔다. Drive에서 ZIP으로 받았다면 먼저 ZIP을 푼다.

프로젝트 폴더에서 아래 명령을 실행하면 가중치가 `checkpoints/serving/`에 배치된다.

```bash
cat galbot-serving-weights.tar.gz.part0{0..4} | tar -xz
```

## 실험 실행

다음 예시는 **PPO로 보정한 SmolVLA**로 접시를 한 번 서빙하고 영상을 저장한다. 처음 실행할 때는 기본 모델과 로봇 에셋을 내려받으므로 인터넷 연결이 필요하다.

```bash
python scripts/eval_mobile_serving.py \
  checkpoints/serving/smolvla/supervised.pt runs/demo_smolvla_ppo \
  --scene-seeds 1953604 --num-envs 1 --episode-seconds 24 \
  --food-stage F1 --random-destination \
  --final-command-residual --lift-stage-residual \
  --residual-checkpoint checkpoints/serving/smolvla/seed42/ppo.pt
```

실행 후 `runs/demo_smolvla_ppo/`에서 영상과 결과 JSON을 확인한다. JSON의 `counts.strict_served`가 1이면 서빙에 성공한 것이다. 같은 장면에서 GRPO를 시험하려면 마지막 줄의 `ppo.pt`를 `grpo.pt`로 바꾸고 새 출력 폴더를 지정한다.

전체 학습은 위 데모에서 내려받은 기본 모델 캐시를 사용한다. 데모를 한 번 실행한 뒤, 아래 명령으로 세 모델의 PPO·GRPO 보정기를 학습하고 결과를 집계한다.

```bash
GALBOT_STUDY_DIR=runs/serving_repeat python scripts/lift_rl/study.py
GALBOT_STUDY_DIR=runs/serving_repeat python scripts/lift_rl/figures.py
```
