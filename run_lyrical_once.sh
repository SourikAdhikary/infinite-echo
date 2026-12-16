#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs

timestamp="$(date +%Y%m%d_%H%M%S)"
log_file="logs/lyrical_run_manual_${timestamp}.log"

echo "Writing log to ${log_file}"

.venv/bin/python pipeline/radio_station.py \
  --song-mode=lyrical \
  --music-prompt="late-night synthpop with intimate vocals and a wide chorus" \
  --lyric-theme="after hours in the city" \
  --vocal-language=en \
  --track-duration=30 \
  --music-steps=8 \
  --dj-script-mode=template \
  --duration=1 \
  > "${log_file}" 2>&1
