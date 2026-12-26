#!/bin/bash
# Downloads every published Backblaze Drive Stats archive into data/raw/, oldest first.
# Safe to rerun: a finished file is skipped, a partial one is resumed, and each is checked
# against the size the server reports. An archive that isn't published yet (404) is skipped.
#
#     bash scripts/download_history.sh            # everything from 2013
#     bash scripts/download_history.sh 2026       # only archives from that year on
#     JOBS=4 bash scripts/download_history.sh     # four downloads at a time
set -u
cd "$(dirname "$0")/.."
BASE=https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data
FROM=${1:-2013}
OUT=data/raw
mkdir -p "$OUT"
names=""
for y in 2013 2014 2015; do [ "$y" -ge "$FROM" ] && names="$names data_$y"; done
for y in $(seq 2016 "$(date +%Y)"); do
  [ "$y" -ge "$FROM" ] && for q in 1 2 3 4; do names="$names data_Q${q}_$y"; done
done
JOBS=${JOBS:-1}
FAILED=$(mktemp)
fetch() {
  n=$1; url="$BASE/$n.zip"; f="$OUT/$n.zip"
  head=$(curl -sI -m 30 "$url" | tr -d '\r')
  code=$(echo "$head" | awk 'NR==1{print $2}')
  want=$(echo "$head" | awk 'tolower($1)=="content-length:"{print $2}')
  if [ "$code" != "200" ]; then echo "$n: not published (HTTP $code)"; return; fi
  have=$(stat -f%z "$f" 2>/dev/null || stat -c%s "$f" 2>/dev/null || echo 0)
  if [ "$have" = "$want" ]; then echo "$n: already complete"; return; fi
  curl -sS -L -C - --retry 5 --retry-delay 10 -o "$f" "$url"
  have=$(stat -f%z "$f" 2>/dev/null || stat -c%s "$f" 2>/dev/null || echo 0)
  if [ "$have" = "$want" ]; then echo "$n: downloaded $((want / 1048576)) MB"; else echo "$n: INCOMPLETE $have of $want bytes"; echo "$n" >> "$FAILED"; fi
}
for n in $names; do
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 1; done
  fetch "$n" &
done
wait
if [ -s "$FAILED" ]; then rm -f "$FAILED"; exit 1; fi
rm -f "$FAILED"
