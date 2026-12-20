# AI/ML Final Project — 3D 운동 동작 분류 (MediaPipe BlazePose + 1D-CNN)

MediaPipe BlazePose 3D 키포인트와 1D-CNN을 이용해 3가지 운동 동작(`squat`, `lunge`, `jumping_jack`)을 분류하고, Viser로 3D 스켈레톤 예측 결과를 시각화하는 프로젝트입니다.

## 개발 환경
- **OS:** macOS (MacBook Pro)
- **IDE:** VS Code
- **가상환경:** Conda (Miniconda, `ai_ml`)
- **Python:** 3.9.25
- **주요 라이브러리:** OpenCV 4.11.0, MediaPipe, Viser, NumPy, Pandas, pytubefix, tqdm *(상세 패키지 버전은 `environment.yml` 및 `requirements.txt` 참고)*

## 프로젝트 구조
- `scripts/`
  - `p1_create_raw_keypoints.py`: 영상 다운로드 및 3D 키포인트 추출 (iPhone 세로 `.mov` 회전 메타데이터 보정 포함)
  - `p1_2_post_processing.py`: 키포인트 후처리
  - `p2_create_dataset.py`: 학습/검증/테스트 윈도우 데이터셋 생성
  - `p3_train_mlp.py`: Exp1~Exp4 학습·평가 및 혼동 행렬(`results/confusion_matrix.png`) 저장
  - `p4_predict.py`: 테스트 영상 예측 요약 및 Viser 3D 시각화
- `utils/`: 공용 유틸리티 모듈
- `checkpoints/`: 학습된 모델 체크포인트
- `data/`: 추출된 3D 키포인트(`.npz`) 및 데이터셋 *(원본 영상 `.mp4`/`.mov`는 용량 및 개인정보 보호로 제외)*
- `results/`: 평가 결과 시각화 이미지
- `environment.yml`, `requirements.txt`: 실행 환경 패키지 목록

## 실행 환경 설치
```bash
# Conda 환경 사용 시
conda env create -f environment.yml
conda activate ai_ml

# 또는 pip 사용 시
pip install -r requirements.txt
```

## 실행 방법
```bash
python scripts/p1_create_raw_keypoints.py
python scripts/p2_create_dataset.py
python scripts/p3_train_mlp.py
python scripts/p4_predict.py
```

특정 테스트 키포인트 파일을 지정해 Viser 3D 시각화를 실행할 수도 있습니다.
```bash
python scripts/p4_predict.py data/test_keypoints/jumping_jack/self_jumping_jack_front.npz
```

## 데이터셋 구성
- **Train / Val**: 유튜브 운동 영상 15개 (`X_train: (457, 30, 99)`, `X_val: (108, 30, 99)`)
- **Test**: 직접 촬영 실내 전신 영상 5개 (`X_test: (170, 30, 99)` — 스쿼트 정/측면, 런지 정/측면, 팔벌려뛰기 정면)
- **전처리 보정**: iPhone 세로 촬영 `.mov` 파일(`1080x1920`, `orientation=90°`)을 OpenCV가 자동 회전하지 않아 키포인트가 눕는 문제를 `CAP_PROP_ORIENTATION_AUTO=0` 및 `cv2.rotate()` 보정으로 해결했습니다.

## 실험 결과 요약
| Experiment | Input Shape | Val Acc | Test Acc | Test Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| Exp1_Baseline_MLP (Raw) | (30, 99) | 0.8426 | 0.5000 | 0.4254 |
| Exp2_MLP + Median & FloorAlign | (30, 99) | 0.8519 | 0.5000 | 0.4504 |
| Exp3_MLP + KneeAngle & WristH | (30, 103) | 0.8519 | 0.3882 | 0.3320 |
| **Exp4_Final_1DCNN + AllFeatures** | **(30, 103)** | **0.8889** | **0.4882** | **0.4557** |

### 영상별 최종 예측 (`p4_predict.py`)
- `[O]` `self_jumping_jack_front.npz`: `jumping_jack` (94.9%)
- `[O]` `self_squat_side.npz`: `squat` (97.1%)
- `[O]` `self_squat_front.npz`: `squat` (66.8%)
- `[X]` `self_lunge_front.npz`: `squat`으로 오분류 (92.7%)
- `[X]` `self_lunge_side.npz`: `squat`으로 오분류 (94.1%)

### 주요 실패 분석
- `lunge` 정·측면 테스트 영상(74윈도우)이 모두 `squat`으로 오분류되었습니다. 촬영 방향(Yaw) 회전 정규화 부재, 학습(유튜브)과 테스트(직접 촬영) 간 도메인 차이, 좌우 무릎 각도 비대칭 특징 부재가 주요 원인으로 확인되었습니다.
