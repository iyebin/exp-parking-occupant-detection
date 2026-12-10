# 기계식 주차장 차량 내 잔류 인원 감지 시스템 — AI 실험 및 검증

**On-Device AI for Vehicle Occupant Detection — Experiments**

> 현대 AI Campus · 온디바이스 AI 프로젝트  
> Team. 멈춰조 · 2026.11.25 ~ 2026.12.10

## 1. 저장소 소개

본 저장소는 기계식 주차장 차량 내 잔류 인원 감지 시스템 개발 과정에서 수행한 AI 모델 선정, 데이터셋 구축, 파인튜닝, 입력 해상도 최적화, 모델 경량화 및 성능 검증에 관한 소스 코드와 실험 결과를 관리합니다.

최종 시스템 구현 및 배포 코드는 메인 저장소에서 별도로 관리합니다.

## 2. 주요 실험 내용

- YOLOv8n, YOLO26n, SSD MobileNet V2 등 객체 검출 모델 비교
- Raspberry Pi 4 기반 모델별 추론 속도 및 처리 성능 분석
- 차량 측면 관심 영역(ROI) 기반 입력 해상도 최적화
- Blender 기반 근적외선 합성 데이터셋 구축
- 적외선 조명 조건에 따른 검출 성능 분석
- 합성 데이터, 웹 이미지 및 실차 데이터 기반 모델 파인튜닝
- ONNX Runtime 기반 INT8 양자화 및 모델 경량화
- 모델별 Precision, Recall, mAP 및 추론 속도 비교

## 3. 저장소 구성

| 경로 | 주요 내용 |
| --- | --- |
| [RESULTS.md](./RESULTS.md) | AI 실험 통합 결과 보고서 |
| [results(md)/](./results%28md%29/) | 개별 실험 결과 및 분석 문서 |
| [model_src/](./model_src/) | 모델 학습, 파인튜닝 및 성능 평가 코드 |
| [fineTuning/](./fineTuning/) | 파인튜닝 실험 코드 |
| [inference_test/](./inference_test/) | 모델 추론 속도 및 성능 측정 |
| [Data_OrigIRLed/](./Data_OrigIRLed/) | 기존 적외선 조명 기반 합성 데이터 생성 |
| [Data_StrongIRLED/](./Data_StrongIRLED/) | 고출력 적외선 조명 기반 합성 데이터 생성 |
| [1202_test_src/](./1202_test_src/) | 현장 데이터 수집 및 촬영 코드 |
| [ExitGuard_capture/](./ExitGuard_capture/) | 실차 데이터 취득 및 객체 검출 도구 |

## 4. 최종 모델 성능

최종 시스템에는 차량 내부 인원 검출에 특화된 YOLO26n 파인튜닝 모델(입력 해상도 640 × 192, 가로 × 세로)을 적용하였으며, 입력 해상도 최적화 및 INT8 양자화를 통해 Raspberry Pi 4 환경에서의 추론 성능을 개선하였습니다.

### 파인튜닝 성능 비교

| 평가 지표 | 사전학습 모델 | 파인튜닝 모델 |
| --- | ---: | ---: |
| Precision | 62.32% | 96.54% |
| Recall | 60.09% | 92.96% |
| mAP50 | 58.46% | 96.11% |
| mAP50-95 | 26.38% | 78.81% |

### 양자화 성능 비교

| 평가 지표 | FP32 | INT8 Percentile |
| --- | ---: | ---: |
| 평균 추론 시간 | 227.9 ms | 62.4 ms |
| 추론 FPS | 4.39 | 16.03 |
| 모델 크기 | 9.70 MB | 3.33 MB |
| mAP50-95 | 77.41% | 76.34% |

양자화 성능은 별도의 검증 데이터 168장(합성 140장, 웹 20장, 실측 8장)을 기준으로 평가하였습니다. 추론 FPS는 전체 시스템 처리 FPS와 구분됩니다. 상세 실험 조건 및 결과는 [실험 보고서](./RESULTS.md)와 [메인 저장소의 기술 문서](https://github.com/Hyundai-AI/parking-occupant-detection/blob/main/docs/EXPERIMENTS.md)를 참고하시기 바랍니다.

## 5. 최종 산출물 및 관련 저장소

본 프로젝트의 최종 산출물은 시스템 구현 저장소와 AI 실험 저장소로 구성됩니다.

**두 저장소는 하나의 프로젝트에 대한 상호 보완적인 산출물로, 최종 제출 시 두 저장소를 함께 다운로드하여 제출합니다.**

| 구분 | 저장소 | 주요 내용 |
| --- | --- | --- |
| Main Repository | [parking-occupant-detection](https://github.com/Hyundai-AI/parking-occupant-detection) | 최종 시스템 구현, 하드웨어 제어, 통신, UI 및 배포 |
| Experiment Repository | [exp-parking-occupant-detection](https://github.com/iyebin/exp-parking-occupant-detection) | AI 모델 개발, 데이터셋 구축, 학습 및 성능 검증 |

### Download

- [Main Repository 다운로드 (ZIP)](https://github.com/Hyundai-AI/parking-occupant-detection/archive/refs/heads/main.zip)
- [Experiment Repository 다운로드 (ZIP)](https://github.com/iyebin/exp-parking-occupant-detection/archive/refs/heads/main.zip)

### 제출 파일 구성

두 저장소를 다운로드한 후 압축을 해제하고, 아래와 같이 하나의 폴더에 구성하여 제출용 ZIP 파일로 압축합니다.

```text
멈춰조_최종산출물/
├── parking-occupant-detection-main/
└── exp-parking-occupant-detection-main/
```

최종 시스템의 실행 및 배포 방법은 [메인 저장소의 README](https://github.com/Hyundai-AI/parking-occupant-detection/blob/main/README.md)를 참고하시기 바랍니다. 본 실험 저장소는 메인 시스템 실행을 위한 필수 런타임 의존성이 아닙니다.

실험 재현 시에는 별도로 관리되는 데이터셋 및 모델 가중치가 필요할 수 있습니다. GitHub ZIP에는 외부 데이터셋이나 Git LFS 실제 파일 등이 포함되지 않을 수 있으므로 제출 전 필요한 파일의 포함 여부를 확인해야 합니다.
