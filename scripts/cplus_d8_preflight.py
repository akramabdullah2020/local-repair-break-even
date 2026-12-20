"""D-8 preflight: re-hash every file pinned in results/cplus/d8/d8_config.json, record CPU load and free memory.
It never stops or changes other programs. Exit code 1 (and no measurement) if any hash differs.
Writes results/cplus/d8/preflight_<UTC time>.json (never overwrites).
Usage: python scripts/cplus_d8_preflight.py [--stage timing|memory]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = os.path.join(BASE, 'results', 'cplus', 'd8', 'd8_config.json')
CFG_SHA = os.path.join(BASE, 'results', 'cplus', 'd8', 'd8_config.sha256')


def sha(p):
  h = hashlib.sha256()
  with open(p, 'rb') as f:
    for b in iter(lambda: f.read(1 << 20), b''):
      h.update(b)
  return h.hexdigest()


def ps(cmd):
  try:
    return subprocess.run(['powershell', '-NoProfile', '-Command', cmd], capture_output=True, text=True,
                          timeout=60).stdout.strip()
  except Exception as e:  # noqa: BLE001
    return f'unavailable: {e}'


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--stage', choices=['timing', 'memory'], required=True)
  a = ap.parse_args()
  ok = True
  rep = dict(stage=a.stage, utc=datetime.now(timezone.utc).isoformat(timespec='seconds'), checks={})
  want = open(CFG_SHA, encoding='utf-8').read().split()[0]
  got = sha(CFG)
  rep['checks']['d8_config.json'] = dict(expected=want, actual=got, ok=want == got)
  ok &= want == got
  cfg = json.load(open(CFG, encoding='utf-8'))
  for rel, h in cfg['pinned_sha256'].items():
    p = os.path.join(BASE, rel)
    act = sha(p) if os.path.exists(p) else 'MISSING'
    rep['checks'][rel] = dict(expected=h, actual=act, ok=act == h)
    ok &= act == h
  diff = subprocess.run(['git', 'diff', 'HEAD'], cwd=BASE, capture_output=True).stdout
  dh = hashlib.sha256(diff).hexdigest()
  rep['checks']['git diff HEAD'] = dict(expected=cfg['git']['diff_HEAD_sha256'], actual=dh,
                                        ok=dh == cfg['git']['diff_HEAD_sha256'])
  ok &= dh == cfg['git']['diff_HEAD_sha256']
  head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=BASE, capture_output=True, text=True).stdout.strip()
  rep['checks']['git HEAD'] = dict(expected=cfg['git']['HEAD'], actual=head, ok=head == cfg['git']['HEAD'])
  ok &= head == cfg['git']['HEAD']
  rep['cpu_load_percent'] = ps('(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average')
  rep['free_memory_mb'] = ps('[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)')
  rep['top_cpu_processes'] = ps('Get-Process | Sort-Object CPU -Descending | Select-Object -First 8 Name,CPU,'
                                '@{n="WS_MB";e={[int]($_.WS/1MB)}} | ConvertTo-Json -Compress')
  rep['note'] = 'Recorded only. No program was stopped; the user closes heavy programs themselves.'
  rep['all_ok'] = bool(ok)
  name = f"preflight_{a.stage}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
  with open(os.path.join(os.path.dirname(CFG), name), 'w', encoding='utf-8') as f:
    json.dump(rep, f, indent=1)
  bad = [k for k, v in rep['checks'].items() if not v['ok']]
  print(f"{name}: all_ok={ok}; cpu={rep['cpu_load_percent']}%; free={rep['free_memory_mb']} MB; mismatches={bad}")
  sys.exit(0 if ok else 1)


if __name__ == '__main__':
  main()
