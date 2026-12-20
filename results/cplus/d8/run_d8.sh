#!/bin/bash
# D-8 driver: runs the frozen commands from d8_config.json in order; stops at the first failure.
# Before each timing stage the 1-min mean CPU load must be <= 10% (12 samples x 5 s); otherwise it waits
# 2 min and re-samples, up to 15 tries, then aborts. Nothing on the machine is stopped.
set -e
cd "$(dirname "$0")/../../.."
cpu1min() {
  powershell -NoProfile -Command '$s=@();for($i=0;$i -lt 12;$i++){$s+=(Get-CimInstance Win32_Processor|Measure-Object LoadPercentage -Average).Average;Start-Sleep 5};"{0}|{1:N1}" -f ($s -join ","),(($s|Measure-Object -Average).Average)' | tr -d '\r'
}
gate() {
  for t in $(seq 1 15); do
    r=$(cpu1min); mean=${r##*|}
    echo "[$(date -u +%FT%TZ)] cpu_1min_before_$1 try $t: ${r%|*} mean=$mean"
    if python -c "import sys;sys.exit(0 if float('$mean')<=10 else 1)"; then return 0; fi
    sleep 120
  done
  echo "[$(date -u +%FT%TZ)] ABORT: CPU load stayed above 10% before $1"; exit 3
}
cmd() { python -c "import json;print(json.load(open('results/cplus/d8/d8_config.json',encoding='utf-8'))['commands']['$1'])"; }
for step in preflight_timing timing_single timing_reps preflight_memory memory analysis; do
  if [[ $step == timing_single || $step == timing_reps ]]; then gate $step; fi
  if [[ $step == memory ]]; then echo "[$(date -u +%FT%TZ)] cpu_1min_before_memory (record only): $(cpu1min)"; fi
  c=$(cmd $step); echo "[$(date -u +%FT%TZ)] START $step: $c"
  eval "$c"
  echo "[$(date -u +%FT%TZ)] END $step"
done
echo "[$(date -u +%FT%TZ)] ALL DONE"
