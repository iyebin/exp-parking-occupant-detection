YOLO26n INT8 calibration dataset — existing training data only

구성: 총 529장 = 아이오닉6 계열 230 + 코나 계열 230 + 웹 40 + 추가 실차 29.
새로운 실차 calibration 데이터를 수집한 패키지가 아니라 기존 학습 데이터로 구성한 초기 패키지입니다.
실차 29장만 포함되어 있으므로 실차 배포 환경을 충분히 대표한다고 보장할 수 없습니다.

제외: 기존 검증 160장, 추가 실차 검증 8장, 웹 테스트 34장, 원석_inout_lyb 영상의 테스트 20장.
기존 검증 168장 및 웹 테스트 34장과 이미지 바이트 SHA-256 중복이 없는 것을 확인했습니다.
유사 장면, 연속 프레임, 같은 촬영 세션의 중복을 배제했다는 뜻은 아닙니다.

사용: ZIP 전체를 압축 해제하고 calibration.yaml 경로를 내보내기 도구의 data에 지정하세요.
calibration.yaml의 val은 이 calibration용 images 폴더를 가리킵니다. 기존 평가용 val을 가리키지 않습니다.
529장 모두를 사용하려면 해당 도구에서 fraction=1.0을 지정하세요.
INT8 옵션은 ONNX Runtime/TensorRT/OpenVINO/Hailo 및 설치 버전에 따라 달라집니다.
이 ZIP은 모델 변환이나 성능 검증을 수행한 결과가 아닙니다.

전처리: 원본 이미지 바이트와 크기를 유지했습니다. 임의 크롭/리사이즈/증강을 하지 않았습니다.
실제 배포 시 사용할 전처리와 입력 shape를 calibration에도 동일하게 적용해야 합니다.
예: 배포에서 차량 ROI를 640x192로 잘라 넣으면 calibration에서도 동일한 ROI 처리가 필요합니다.
이 ZIP만으로 640x192 배포에 맞는 전처리가 완료된 것은 아닙니다.

라벨: 참고용으로 함께 제공합니다. 추가 실차 라벨의 클래스 ID는 노트북과 동일하게 0(person)으로 변환했습니다.
calibration 자체는 일반적으로 정답 박스 없이 입력 이미지만 사용합니다.
원본 실차 라벨에는 겹치는 박스가 있으므로 객체 단위 정확도 평가 전 라벨 검토가 필요합니다.

파일: images/ 이미지, labels/ 참고 라벨, calibration.yaml 설정, manifest.csv 출처·해시,
calibration_images.txt 이미지 목록, README.txt 안내.
