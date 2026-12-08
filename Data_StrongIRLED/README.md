# 850nm NIR In-Cabin Occupant Detection — Synthetic Dataset Pipeline (Blender Cycles)

Blender Cycles 기반의 물리 정합적 **850nm 근적외선(NIR) 차량 내부 탑승자 탐지 합성 데이터셋 생성 파이프라인**입니다.

단순 시각적 연출 대신 **복사측정(Radiometry), 입체각(Solid Angle) 보정, Fresnel 반사(`IOR = 1.52`), 15% 세라믹 썬팅 분광 투과율($T_{850} = 0.35$)**을 물리적으로 모델링했습니다. 모든 시나리오 스크립트는 동일한 카메라 노출(`+4.9 EV`)과 해상도(`640 × 192`) 조건에서 **외장 850nm IR 투광기(UltraK 8IR)**와 **카메라 직결형 내장 IR 조광 모듈(YR-030)**을 A/B 비교 촬영하고, 유리 투과 레이캐스트 기반의 YOLO 라벨(`.txt`)을 자동 생성합니다.

---

## 1. 전 시나리오 공통 환경설정 (Fixed Physics & Camera Spec)

공정한 A/B 광원 비교와 데이터셋 일관성을 위해 아래 파라미터는 모든 시나리오 스크립트에서 동일하게 고정됩니다.

### 1.1 카메라 및 암실 환경 제어
| 파라미터 | 설정값 | 역할 및 설정 근거 |
| :--- | :--- | :--- |
| `RES_X`, `RES_Y` | `640`, `192` | 차량 측면 유리창 영역에 집중한 가로형 비율로 경량 객체 탐지(YOLO) 학습 및 렌더링 효율 최적화 |
| `EXPOSURE_EV` | `4.9` | 암실·썬팅 왕복 감쇠 조건에서 피사체 디테일을 확보하는 고정 노출값 (A/B 조명 비교 시 고정) |
| `WORLD_BG_STRENGTH` | `0.0001` | 월드 배경광을 차단해 외부 자연광·간접광 누수(Light Leak) 방지 |
| `BG_EMISSIVE_MULT` | `0.01` | 주차장 배경(`Indoor_Parking_BG` 등) 내 발광(`Emission`) 재질을 1/100로 감쇠해 간섭 제거 |
| `IR_NOIR_RGB` | `(0.88, 0.55, 1.00)` | IR-Cut 필터가 없는 NoIR RGB 센서의 850nm 대역 특유 보라빛 응답 색감 모사 |

### 1.2 차량 유리 광학 모델 (15% 열차단 세라믹 필름)
| 파라미터 | 설정값 | 역할 및 설정 근거 |
| :--- | :--- | :--- |
| `TINT_850NM_TRANS` | `0.35` | 850nm 단방향 투과율 35% (입사·출사 왕복 유효 투과율 $0.35^2 = 12.25\%$) |
| `GLASS_IOR` | `1.52` | 자동차 소다석회 유리의 굴절률 (입사각에 따른 Fresnel 정반사 강도 계산) |

### 1.3 비교 광원 스펙 및 Cycles 입체각 환산
복사 광속 $\Phi_e\,[\text{W}]$와 조사각 $\alpha$에 대해 입체각 $\Omega = 2\pi(1 - \cos(\alpha/2))$를 반영한 Cycles 스포트 에너지 환산식을 적용합니다.

$$P_{\text{blender}} = \frac{2\Phi_e}{1 - \cos(\alpha / 2)}$$

| 비교 광원 | 파라미터 | 설정값 | Cycles 환산 및 배치 특징 |
| :--- | :--- | :--- | :--- |
| **UltraK 8IR** (외장 투광기) | `UK_PHI_W`, `UK_BEAM_DEG` | `5.1W`, `90.0°` | **`≈ 34.82W`**, Off-axis 배치 (`UP 0.45m`, `FWD 0.50m`, `INWARD 0.15m`)로 유리 정반사 회피 |
| **YR-030** (내장 2구 모듈) | `YR_POD_PHI_W`, `YR_BEAM_DEG` | `0.15W` (×2구), `120.0°` | **포드당 `0.60W`**, 카메라 로컬 좌표계(`±0.028m`, `0.015m`) 직결 On-axis 배치 |

### 1.4 좌석별 Armature 매핑 (`Kona_2Female.blend` 기준)
* `Armature`: 1열 좌 (운전자)
* `Armature.002`: 1열 우 (조수석)
* `Armature.003`: 2열 좌 (뒷좌석 왼쪽)
* `Armature.001`: 2열 우 (뒷좌석 오른쪽)
* `_TMP_Rear_Center`: 2열 중 (5인 만석 시나리오 실행 시 런타임 동적 복제 후 종료 시 자동 삭제)

---

## 2. 시나리오별 스크립트 구성 및 변경 사항

각 스크립트는 탑승 인원수, 뒷좌석 착석 위치 변형, 상체·고개 숙임 조합, 그리고 리그 제어 방식에 따라 다음과 같이 달라집니다.

| 시나리오 | 탑승 구성 | 활성 Armature | 핵심 코드 변화 및 특이사항 | 촬영 장수 (조명당) |
| :--- | :--- | :--- | :--- | :--- |
| **빈 차량 (0인)** | 무탑승 (Negative Sample) | 전체 숨김 | • 모든 탑승자 비활성화 및 빈 YOLO 라벨(`.txt`) 생성<br>• 중복 컷 방지를 위한 **3D 카메라·조명 미세 지터** 및 **2D 노이즈·글레어 후처리 증강** 적용 | **10장**<br>(5쌍 × R/L) |
| **시나리오 1 (1인)** | 운전자 단독 | `Armature` | • 운전자 1인만 활성화<br>• 정자세 + 고개 숙임 2가지 자세 촬영<br>• 유리 투과 레이캐스트 YOLO 라벨링 적용 | **4장**<br>(2자세 × R/L) |
| **시나리오 2 (2인)** | 1열 2인<br>(운전자 + 조수석) | `Armature`<br>`Armature.002` | • 1열 2인 활성화 (2열 숨김)<br>• 4가지 자세 조합(`both_normal`, `drv_down`, `psg_down`, `both_down`)<br>• **UltraK / YR-030 통합 실행 스위치**(`RUN_ULTRAK`, `RUN_YR030`) 도입 | **8장**<br>(4자세 × R/L) |
| **시나리오 3 (3인)** | 1열 2인 +<br>뒷좌석 1인 (좌/우/중) | `Armature`, `.002`<br>+ `.003` 또는 `.001` | • **상체 전체 숙이기**(`apply_lean_forward_pose`) 도입: `Spine`(18°)→`Spine1`(14°)→`Spine2`(10°)→`Neck`(12°)→`Head`(18°) 누적 회전 (운전자 `0.75` 스케일)<br>• **뒷좌석 3위치 자동 이동(`setup_rear_seat`)**: `rear_L`, `rear_R`, `rear_C`(`.003`과 `.001` 정중앙 좌표 자동 계산) | **36장**<br>(3위치 × 6자세 × R/L) |
| **시나리오 4 (4인)** | 1열 2인 +<br>뒷좌석 2인 (왼중/오중) | 4개 기본 리그 전체 | • **뒷좌석 2인 배치 전환(`setup_rear_layout`)**: `rear_LC`(우측 모델을 중앙으로 이동), `rear_RC`(좌측 모델을 중앙으로 이동)<br>• 8가지 상체 숙임 조합(개별 숙임, 1열 숙임, 2열 숙임, 전원 숙임 등) | **32장**<br>(2배치 × 8자세 × R/L) |
| **시나리오 5 (5인)**<br>(`Kona_SetUp_IRLed_5.py`) | 5인 만석<br>(1열 2인 + 2열 좌/중/우) | 4개 기본 리그 +<br>`_TMP_Rear_Center` | • **5번째 탑승자 런타임 동적 복제**: `Armature.003`과 하위 메시를 복사해 2열 정중앙에 배치하고 `view_layer.update()`로 포즈 본 초기화<br>• 10가지 상체 숙임 조합(`POSE_COMBOS_5P`) 촬영 후 `finally`에서 복제 오브젝트·데이터블록 완전 삭제 | **20장**<br>(10자세 × R/L) |

---

## 3. 공통 핵심 코드 모듈 동작 원리

모든 스크립트 내부에는 아래 5개의 핵심 파이프라인 모듈이 공통으로 탑재되어 있습니다.

1. **`calc_blender_spot_power(phi_w, beam_deg)`**
   * 실제 IR LED의 복사 광속과 방사각을 Cycles 스포트라이트 에너지로 정확히 환산합니다.
2. **`is_car_window_material` & `apply_physical_850nm_glass`**
   * 창문 재질만 자동 선별(램프·크롬·미러 제외)한 뒤 `Fresnel(IOR 1.52)`로 외면 정반사와 `Transparent(0.35)` 투과를 혼합합니다. `Geometry.Backfacing` 분기를 통해 메쉬 뒷면은 `1.0` 투과로 처리하여 **유리 두께로 인한 이중 감쇠를 방지**합니다.
3. **`snapshot_pose` / `restore_pose` / `apply_lean_forward_pose`**
   * 촬영 전 모든 본의 회전 모드(`QUATERNION`, `AXIS_ANGLE`, `EULER`)와 변환값을 백업합니다. 매 조합마다 기준 자세로 복원한 뒤 허리(`Spine`)부터 머리(`Head`)까지 델타 쿼터니언을 누적 적용합니다.
4. **`compute_visible_yolo_bbox(cam_obj, rig, depsgraph, glass_mats)`**
   * 평가된(`evaluated_get`) 탑승자 메시의 정점 샘플을 추출해 카메라에서 레이캐스트(`scene.ray_cast`)를 수행합니다. **유리 재질(`is_glass_hit`)은 통과(`+0.003m` 전진)**시키고, **차체·시트·다른 탑승자에게 가려지는 점은 제외**해 실제 창문 너머 보이는 영역만 YOLO 정규화 좌표(`class x_center y_center width height`)로 기록합니다.
5. **안전한 씬 복원 (`try ... finally`)**
   * 촬영이 끝나거나 중간에 오류가 발생해도 원래 포즈, 좌석 위치, 카메라, 해상도, 가시성을 원복하고 임시 생성된 YR-030 포드 조명 및 복제 리그를 메모리에서 정리합니다.

---

## 4. 출력 디렉터리 구조

각 스크립트 실행 시 `RUN_ULTRAK`, `RUN_YR030` 설정에 따라 아래와 동일한 YOLO 데이터셋 구조로 저장됩니다.

```text
<OUTPUT_DIR>/
├── images/
│   ├── 01_<prefix>_<layout/pose>_R.png
│   ├── 02_<prefix>_<layout/pose>_L.png
│   └── ...
├── labels/
│   ├── 01_<prefix>_<layout/pose>_R.txt
│   ├── 02_<prefix>_<layout/pose>_L.txt
│   └── ...
└── classes.txt          # person