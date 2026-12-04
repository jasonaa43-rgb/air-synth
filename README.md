# Air Synth — CNN 손 제스처 인식 기반 실시간 가상악기

## 1. 문제 정의
웹캠 ROI 안의 손 모양을 CNN으로 6개 클래스로 분류하고, 결과를 코드/신스 사운드로 바꾼다.
목표는 (1) 정확한 분류, (2) 실시간 응답, (3) 소리가 떨리지 않는 안정성이다.

| ID | 제스처 | 동작 |
|---|---|---|
| 0 | Fist | Mute / Stop |
| 1 | One | C Major (C4-E4-G4) |
| 2 | Two | A Minor (A3-C4-E4) |
| 3 | Three | F Major (F3-A3-C4) |
| 4 | Four | G Major (G3-B3-D4) |
| 5 | Five | Synth Pad (옥타브 코드) |

## 2. 구조
```
air_synth/
├── dataset/0 ~ 5/     클래스별 이미지
├── outputs/           체크포인트, 그래프, 지표, 오분류 샘플
├── sounds/            WAV (실행 시 자동 생성)
├── common.py          클래스 정의, ROI, 데이터 분할 (공유)
├── models.py          두 CNN, 전처리/증강, 체크포인트 로드 (공유)
├── collect_data.py    데이터 수집
├── train_eval.py      학습·비교·평가·오분류 분석
├── air_synth.py       실시간 추론 + 사운드
├── *.bat              Windows 더블클릭 실행 (Python 3.14)
└── requirements.txt
```

## 3. 설치
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
- MobileNetV2 사전학습 가중치는 첫 학습 때 자동 다운로드된다(인터넷 필요).
- Windows에서는 `1_install.bat` 등 bat 파일을 더블클릭해 실행할 수도 있다(Python 3.14).
- macOS는 터미널의 카메라 권한을 허용해야 한다.

## 4. 실행
### 4-1. 데이터 수집
```bash
python collect_data.py
```
`0`~`5` 저장, `n` 새 세션, `q` 종료. 화면을 한 번 클릭하고 **영문 입력 상태**에서 누른다.

권장 수집 방법:
- 클래스당 300장 이상, 클래스 간 개수는 비슷하게
- 최소 3~5개 세션(`n` 키)으로 나누고, 세션마다 조명·배경·거리·각도를 바꿈
- 각 세션에서 6개 클래스를 모두 촬영 (특정 배경이 특정 클래스의 단서가 되지 않게)
- Two/Three처럼 손가락 조합이 여러 가지면 어떤 조합을 쓸지 정해 기록

### 4-2. 학습 및 평가
```bash
python train_eval.py                       # 이미지 단위 계층 분할
python train_eval.py --split session --output-dir outputs/session   # 세션 단위 분할
```
주요 옵션: `--epochs 20 --batch-size 32 --lr 1e-3 --finetune-lr 1e-4 --freeze-epochs 5 --unfreeze-blocks 5 --hflip 0.5 --rotation 12`

### 4-3. 실시간 연주
```bash
python air_synth.py
python air_synth.py --model custom_cnn --threshold 0.8 --frames 5
python air_synth.py --checkpoint outputs/session/mobilenet_v2_best.pt
```
`m` 뮤트, `n` 모델 전환(`outputs/`의 체크포인트 사용), `q` 종료.
ROI 옵션(`--roi-side`, `--roi-ratio`)은 수집 때와 같게 맞춘다.

## 5. 방법
**전처리**: 224×224 리사이즈 → 텐서 → ImageNet mean/std 정규화.
**증강(Train만)**: 좌우 반전(p=0.5), 회전 ±12°, 밝기/대비 ±0.3, 채도 ±0.2.
**분할**: 70/15/15, seed 42. 파일 목록은 `outputs/split.json`에 남는다.

**누수 주의**: 분할 후 증강해도, 연속 촬영한 거의 같은 프레임이 Train과 Test에 나뉘면
성능이 부풀려진다. `--split session` 결과를 함께 보고하면 일반화 성능을 더 정직하게 보일 수 있다.

**모델**
- CustomCNN: Conv-BN-ReLU-MaxPool-Dropout 블록 5개(32-64-128-256-256) → 4×4 평균 풀링 → FC 256 → FC 6
- MobileNetV2Transfer: ImageNet 가중치, 5에폭 헤드 학습 → 뒤 5개 블록 미세조정

**공정 비교**: 같은 분할, 증강, 총 에폭, 배치 크기, 옵티마이저(AdamW), 스케줄러, 최고 모델 선택 기준.
차이는 사전학습 여부와 그에 따른 2단계 학습률이며 보고서에 명시한다.

**실시간 안정화**: 신뢰도 ≥ 0.75인 같은 클래스가 3회 연속이면 확정. 저신뢰가 10회 연속이면 정지.

## 6. 산출물 (outputs/)
| 파일 | 내용 |
|---|---|
| `<model>_best.pt` | Validation 최고 체크포인트 |
| `<model>_learning_curve.png` | 학습 곡선 |
| `<model>_confusion_matrix.png` | Test 혼동행렬 |
| `misclassified/<model>/True_Pred_conf.png` | 확신이 높은 오답 순 최대 12장 |
| `metrics_summary.json` | 설정, 환경, 분포, 지표, 클래스별 성능, 혼동 쌍 |
| `report_table.md` | 보고서용 비교표 |

## 7. 실험 결과
직접 수집한 1,367장 (Train 956 / Val 205 / Test 206), 이미지 단위 계층 분할, seed 42, 20 epoch, CPU.

| 모델 | Accuracy | Macro P | Macro R | Macro F1 | 추론(ms) | 파라미터 수 |
|---|---|---|---|---|---|---|
| CustomCNN | 71.8% | 71.3% | 70.2% | 70.2% | 11.31 | 2,029,606 |
| MobileNetV2 | 96.6% | 96.7% | 96.7% | 96.5% | 14.23 | 2,231,558 |

무작위 분할이므로 유사한 연속 촬영 사진 때문에 성능이 높게 측정되었을 수 있다.

데이터셋과 학습된 체크포인트는 저장소에 포함하지 않는다. 실행하려면 수집(4-1)과 학습(4-2)을 먼저 한다.

## 8. 한계
- "손 없음" 클래스가 없어 빈 ROI도 6개 중 하나로 확신 있게 분류될 수 있다.
  대응: 빈 배경을 `dataset/0`(정지)에 함께 수집하거나, 7번째 클래스를 추가한다. 선택한 방식은 보고서에 적는다.
- 한 사람/한 장소의 데이터는 다른 사용자에게 일반화되지 않을 수 있다.
- 재현성: 같은 장비·라이브러리·데이터에서 seed 42로 고정. 장비가 다르면 수치가 조금 달라질 수 있다.

## 9. AI 도구 사용 고지
본 프로젝트의 코드 초안, 실행 방법 안내, 오류 원인 파악, GitHub 업로드에 생성형 AI 도구(Anthropic Claude)를 사용하였다.
손 이미지 수집과 학습·평가 실행은 본인이 수행하였다.

## 10. 문제 해결
| 증상 | 확인 |
|---|---|
| 웹캠이 안 열림 | `--camera 1`, 다른 앱의 카메라 점유, OS 권한 |
| 소리가 안 남 | 화면의 Audio 상태 확인, pygame-ce 설치, 출력 장치 |
| 가중치 다운로드 실패 | 인터넷 연결 후 재실행 |
| 메모리 부족 | `--batch-size 16` |
| 실시간 성능이 낮음 | `--step 2` |
