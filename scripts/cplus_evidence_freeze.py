"""Evidence freeze (read-only): SHA-256 of every file the final evidence rests on.
Writes results/cplus/evidence_freeze_sha256.json. Run again only to verify; never to replace an earlier freeze."""
import glob
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

GROUPS = {
  'protocols_frozen': ['docs/protocol_frozen/*.md', 'docs/protocol_frozen/cplus_SHA256SUMS.txt', 'results/cplus/freeze_manifest.json',
                       'docs/v3_protocol.md'],
  'e1_inputs': ['results/cplus/e1_manifest_episodes.csv', 'results/cplus/e1_manifest.json', 'results/cplus/choices_e2.json',
                'results/v3_events/predictor.pkl', 'results/v3_events/choices.json'],
  'e1_outputs': ['results/cplus/e1_events/*', 'results/cplus/e1_closed_loop/*', 'results/cplus/e1_analysis/*.json',
                 'results/cplus/e1_audit/*.json', 'results/cplus/e1_preflight_verify.json', 'results/cplus/e1_preanalysis_verify.json'],
  'd8': ['results/cplus/d8/*.csv', 'results/cplus/d8/*.json', 'results/cplus/d8/d8_config.sha256', 'results/cplus/d8/run_d8.log',
         'results/cplus/d8/run_d8.sh', 'results/cplus/d8/git_diff_HEAD_d8.patch', 'results/cplus/d8/*/episodes.csv',
         'results/cplus/d8/*/events.csv', 'results/cplus/d8/*/metadata.json', 'results/cplus/d8/analysis/*',
         'results/cplus/d8_audit/audit.json'],
  'v3_outputs': ['results/v3_analysis/summary.json', 'results/v3_audit/audit_summary.json',
                 'results/v3_audit/v3_summary_publication.json', 'results/v3_audit/tables/hypothesis_table_H1_H7.md'],
  'code': ['analyze_cplus.py', 'analyze_v3.py', 'run_events.py', 'run_closed_loop.py', 'src/*.py',
           'scripts/cplus_e1_supplement.py', 'scripts/cplus_e1_audit.py', 'scripts/cplus_d8_sample.py',
           'scripts/cplus_d8_analyze.py', 'scripts/cplus_d8_preflight.py', 'scripts/cplus_d8_audit.py', 'scripts/phase_b_audit.py'],
  'frozen_code_archive': ['_release/cplus_e1_frozen_20261219/*'],
  'reports_final': ['docs/Phase_B_Report_AR.md', 'docs/Phase_B_Audit_AR.md', 'docs/Phase_C_Audit_AR.md',
                    'docs/Phase_CPlus_E1_Results_Report_AR.md', 'docs/Phase_CPlus_E1_Audit_AR.md',
                    'docs/Phase_CPlus_D8_Results_Report_AR.md', 'docs/Phase_CPlus_D8_Audit_AR.md', 'docs/cplus_drafts/CHANGELOG_AR.md'],
}


def sha(p):
  h = hashlib.sha256()
  with open(p, 'rb') as f:
    for b in iter(lambda: f.read(1 << 20), b''):
      h.update(b)
  return h.hexdigest()


out = dict(created_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
           git_HEAD=subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
           git_diff_HEAD_sha256=hashlib.sha256(subprocess.run(['git', 'diff', 'HEAD'], capture_output=True).stdout).hexdigest(),
           files={})
for g, pats in GROUPS.items():
  fs = sorted({f.replace('\\', '/') for p in pats for f in glob.glob(p) if os.path.isfile(f)})
  out['files'][g] = {f: sha(f) for f in fs}
json.dump(out, open('results/cplus/evidence_freeze_sha256.json', 'w', encoding='utf-8'), indent=1)
print({g: len(v) for g, v in out['files'].items()}, out['git_diff_HEAD_sha256'][:16])
