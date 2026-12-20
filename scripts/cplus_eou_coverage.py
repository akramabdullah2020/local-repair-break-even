"""EOU coverage at caps 6 and 8 on the training sample of the cap decision (decision D-5; readiness report).

Input: results/cplus/prep_cap8 (v3 training seeds 0-2, run at cap 8). The cap-6 subset is exact: an episode is
covered at cap 6 iff it is covered at cap 8 with EOU_branches <= 64 (verified in prep_ge2_eocap.json).
Reports, per cap: covered episodes (count and share of episodes with events), the share of policy cost (ARU_DSTAR,
OCU_DSTAR, G_DSTAR) carried by covered episodes, and the computational cost of the EOU reference itself
(EOU_total_edges over covered episodes; branch count). Wall time T6/T8 comes from prep_ge2_eocap.json.
Training data only; no E1 data. Writes results/cplus/prep_eou_coverage.json.
"""
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import analyze_cplus as ac  # noqa: E402


def main():
  ch = json.load(open(os.path.join(BASE, 'results', 'cplus', 'choices_e2.json'), encoding='utf-8'))
  ep, _ = ac.load_paired(os.path.join(BASE, 'results', 'cplus', 'prep_cap8'), ch, v3=True)
  E = ep[ep['n_events'] > 0]
  prior = json.load(open(os.path.join(BASE, 'results', 'cplus', 'prep_ge2_eocap.json'), encoding='utf-8'))
  out = dict(source='results/cplus/prep_cap8 (v3 training seeds 0-2; cap 8 run; cap-6 subset exact)',
             episodes_with_events=int(len(E)), wall_time_s=dict(cap6=prior['T6_s'], cap8=prior['T8_s'],
                                                                ratio_T8_T6=prior['ratio_T8_T6']))
  for cap, lim in [(6, 64), (8, 256)]:
    cov = E[(E['EOU_covered'] == 1) & (E['EOU_branches'] <= lim)]
    unc = E.drop(cov.index)
    d = dict(covered_episodes=int(len(cov)), covered_share_episodes=float(len(cov) / len(E)),
             uncovered_episodes=int(len(unc)))
    for p in ['ARU_DSTAR', 'OCU_DSTAR', 'G_DSTAR']:
      d[f'covered_share_{p}_cost'] = float(cov[p].sum() / E[p].sum())
    d['EOU_edges_on_covered'] = float(cov['EOU_total_edges'].sum())
    d['EOU_edges_over_OCU_edges_on_covered'] = float(cov['EOU_total_edges'].sum() / cov['OCU_DSTAR'].sum())
    d['EOU_branches_max'] = int(cov['EOU_branches'].max())
    d['EOU_branches_mean'] = float(cov['EOU_branches'].mean())
    out[f'cap{cap}'] = d
  p = os.path.join(BASE, 'results', 'cplus', 'prep_eou_coverage.json')
  with open(p, 'w', encoding='utf-8') as f:
    json.dump(out, f, indent=1)
  print(json.dumps(out, indent=1))


if __name__ == '__main__':
  main()
