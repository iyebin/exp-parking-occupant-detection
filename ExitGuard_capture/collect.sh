#!/bin/bash
# 여러 Pi에서 동시에 데이터 촬영 + 이 PC로 모으기 (Git Bash에서 실행)
#   bash collect.sh <세션이름> <초> [사진간격초] [대상] [메모]
#   예: bash collect.sh s01 60 1.0 "A B" "앞좌석 1명, 주간"
#       bash collect.sh s02 0 2.0 RGB "사진만"        (초=0이면 사진만, 30장)
# 대상: pis.txt 의 카메라 이름을 공백으로 (기본: 전부). 모은 곳: ../../dataset/<세션이름>/<호스트>/
set -u
S=${1:?세션이름}; SEC=${2:-60}; EVERY=${3:-1.0}; TARGETS=${4:-}; TAG=${5:-}
# 노출 설정 (환경변수, 비우면 자동): CAP_FPS=15 CAP_EXP=66666 CAP_GAIN=4 CAP_AWB=lock bash collect.sh ...
FPS=${CAP_FPS:-30}; EXP=${CAP_EXP:-0}; GAIN=${CAP_GAIN:-0}; AWB=$(echo "${CAP_AWB:-auto}" | tr -cd '[:alnum:].,'); AWB=${AWB:-auto}
EXPO="--fps $FPS --exposure-us $EXP --gain $GAIN --awb $AWB"
# 실시간 검출 (선택): CAP_MODEL=v4_E2_640x192.onnx (Pi의 ~/models/ 안), CAP_CONF=0.45. 검출 영역은 crop.json (수동 촬영에서 정한 것)
MODEL=$(basename "${CAP_MODEL:-}" | tr -cd '[:alnum:]._-'); CONF=${CAP_CONF:-0.45}
PY='$( [ -x ~/eg/bin/python3 ] && echo ~/eg/bin/python3 || echo python3 )'
crop_of() { python -c "import json,sys; print(json.load(open('$HERE/crop.json')).get(sys.argv[1],'full'))" "$1" 2>/dev/null || echo full; }
declare -A IP; ALL=""
# Pi 주소는 pis.txt (카메라이름=IP)
while IFS='=' read -r k v; do
  k=$(echo "${k%%#*}" | tr -d '[:space:]' | tr '[:lower:]' '[:upper:]'); v=$(echo "${v%%#*}" | tr -d '[:space:]')
  [ -n "$k" ] && [ -n "$v" ] && { IP[$k]=$v; ALL="$ALL $k"; }
done < <(tr -d '\r' < "$(dirname "$0")/pis.txt")
TARGETS=$(echo "${TARGETS:-$ALL}" | tr '[:lower:],' '[:upper:] ')
for t in $TARGETS; do [ -n "${IP[$t]:-}" ] || { echo "대상 이름이 잘못됨: $t (pis.txt:$ALL)"; exit 1; }; done
SSH="ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new"
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT="${CAP_ROOT:-$(cd "$HERE/../.." && pwd)/dataset}/$S"; mkdir -p "$OUT"

echo "== 준비 (카메라 쓰는 노드가 있으면 중단)"
for t in $TARGETS; do
  h=${IP[$t]}
  busy=$($SSH linux@$h "pgrep -fc '[p]ython.*(psafe|node_rec|capture.py)'; true" 2>/dev/null) || { echo "  $t($h) 접속 실패 -> 중단"; exit 1; }
  [ "$busy" != "0" ] && { echo "  $t 카메라 사용 중(노드 실행 중) -> 먼저 끄세요 (시연 종료.bat)"; exit 1; }
  scp -q -o BatchMode=yes "$HERE/capture.py" "$HERE/detect.py" "linux@$h:"
  if [ -n "$MODEL" ]; then
    $SSH linux@$h "$PY -c 'import onnxruntime, cv2' && test -f ~/models/$MODEL" >/dev/null 2>&1 \
      || { echo "  $t: 검출 준비 안 됨 (~/models/$MODEL 또는 onnxruntime 없음) -> 4_model_setup.bat 먼저"; exit 1; }
  fi
  echo "  $t($h) 준비됨"
done

echo "== 촬영 시작: 세션 $S, ${SEC}s, 사진 ${EVERY}s 간격, 메모 '$TAG'"
echo "   노출: ${FPS}fps, 노출 ${EXP}us(0=자동), 게인 ${GAIN}(0=자동), 화이트밸런스 $AWB"
[ -n "$MODEL" ] && echo "   검출: ~/models/$MODEL, 점수 $CONF"
for t in $TARGETS; do
  h=${IP[$t]}
  DET=""; [ -n "$MODEL" ] && DET="--model ~/models/$MODEL --conf $CONF --crop $(crop_of $t)"
  $SSH linux@$h "$PY capture.py --session '$S' --seconds $SEC --photo-every $EVERY $EXPO $DET --tag '$TAG' > capture_$S.log 2>&1" &
done
wait
echo "== 촬영 끝, 가져오기"
for t in $TARGETS; do
  h=${IP[$t]}
  tail -1 <($SSH linux@$h "cat capture_$S.log") | sed "s/^/  $t: /"
  scp -q -r -o BatchMode=yes "linux@$h:dataset/$S/*" "$OUT/" || echo "  $t 가져오기 실패 (Pi의 ~/dataset/$S 확인)"
done
echo "== 모은 곳: $OUT"
find "$OUT" -maxdepth 1 -mindepth 1 -type d | while read d; do echo "  $(basename "$d"): 영상 $(ls "$d"/video_* 2>/dev/null | wc -l)개, 사진 $(ls "$d"/photos 2>/dev/null | wc -l)장"; done
