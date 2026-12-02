#!/bin/bash
# 여러 Pi에서 동시에 데이터 촬영 + 이 PC로 모으기 (Git Bash에서 실행)
#   bash collect.sh <세션이름> <초> [사진간격초] [대상] [메모]
#   예: bash collect.sh s01 60 1.0 "A B RGB" "앞좌석 1명, 주간"
#       bash collect.sh s02 0 2.0 RGB "사진만"        (초=0이면 사진만, 30장)
# 대상: A B RGB 중 공백으로 (기본: A B RGB). 모은 곳: ../../dataset/<세션이름>/<호스트>/
set -u
S=${1:?세션이름}; SEC=${2:-60}; EVERY=${3:-1.0}; TARGETS=${4:-"A B RGB"}; TAG=${5:-}
declare -A IP=([A]=192.168.20.22 [B]=192.168.20.10 [RGB]=192.168.20.30)
SSH="ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=accept-new"
HERE="$(cd "$(dirname "$0")" && pwd)"; OUT="${CAP_ROOT:-$(cd "$HERE/../.." && pwd)/dataset}/$S"; mkdir -p "$OUT"

echo "== 준비 (카메라 쓰는 노드가 있으면 중단)"
for t in $TARGETS; do
  h=${IP[$t]}
  busy=$($SSH linux@$h "pgrep -fc '[p]ython.*(psafe|node_rec|capture.py)'; true" 2>/dev/null) || { echo "  $t($h) 접속 실패 -> 중단"; exit 1; }
  [ "$busy" != "0" ] && { echo "  $t 카메라 사용 중(노드 실행 중) -> 먼저 끄세요 (시연 종료.bat)"; exit 1; }
  scp -q -o BatchMode=yes "$HERE/capture.py" "linux@$h:capture.py"
  echo "  $t($h) 준비됨"
done

echo "== 촬영 시작: 세션 $S, ${SEC}s, 사진 ${EVERY}s 간격, 메모 '$TAG'"
for t in $TARGETS; do
  h=${IP[$t]}
  $SSH linux@$h "python3 capture.py --session '$S' --seconds $SEC --photo-every $EVERY --tag '$TAG' > capture_$S.log 2>&1" &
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
