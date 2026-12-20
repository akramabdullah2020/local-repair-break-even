"""D-8 sample for the timing and memory measurement (Phase C+, after E1; approved size 512 = deviation from 576).

Selection uses only the frozen E1 manifest (no cost, outcome or timing value):
  cell    = (family, size, R, blockage) over the 8 eligible families of groups G, P, N (S excluded): 8*4*4*4 = 512 cells
  episode = the manifest row of the cell with the smallest sha256(episode_key + '|20261219')
  order   = groups G, P, N; families in manifest order; size, R, blockage ascending in the frozen level order
            (d8_index 0..511; the run's cfg_index is the row index inside each run file)
Repetition subset (25%, 3 repetitions):
  the frozen rule `index % 4 == 0` is evaluated first on this order and on the manifest order; if it is not balanced
  (16 per family, 32 per size / R / blockage, G 32, P 48, N 48) the balanced deterministic design is used instead:
  for family f (0..7), size s and R r (0..3): blockage index b = (s + r + f) % 4  -> 16 cells per family, every
  (size, R) pair once per family, every blockage 4 times per family. It uses only the cell indices.
Outputs (results/cplus/d8/): d8_sample.csv (512), d8_single.csv (384, one repetition), d8_reps.csv (128, three
repetitions), d8_sample_report.json (balance, sources, frozen-rule check).
"""
import hashlib
import json
import os

import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, 'results', 'cplus', 'd8')
SIZES, RADII, BLOCK = [50, 100, 150, 200], [3, 5, 8, 12], ['point', 'wall', 'barrier', 'multi']
GROUPS = ['G', 'P', 'N']


def h(key):
  return hashlib.sha256(f'{key}|20261219'.encode()).hexdigest()


def counts(df):
  return dict(family=df['family'].value_counts().sort_index().to_dict(), size=df['size'].value_counts().sort_index().to_dict(),
              R=df['R'].value_counts().sort_index().to_dict(), blockage=df['blockage'].value_counts().sort_index().to_dict(),
              group=df['group'].value_counts().sort_index().to_dict())


def balanced(df, fam_n, n_per_level, grp):
  c = counts(df)
  return (all(v == fam_n for v in c['family'].values()) and len(c['family']) == 8
          and all(v == n_per_level for k in ['size', 'R', 'blockage'] for v in c[k].values())
          and all(len(c[k]) == 4 for k in ['size', 'R', 'blockage']) and c['group'] == grp)


def main():
  os.makedirs(OUT, exist_ok=True)
  m = pd.read_csv(os.path.join(BASE, 'results', 'cplus', 'e1_manifest_episodes.csv'), keep_default_na=False)
  m['manifest_row'] = range(len(m))
  m = m[m['group'].isin(GROUPS)].copy()
  fams = list(dict.fromkeys(m.sort_values('manifest_row')['family']))       # manifest order
  assert len(fams) == 8, fams
  m['h'] = m['episode_key'].map(h)
  pick = m.sort_values('h').groupby(['family', 'size', 'R', 'blockage'], as_index=False).first()
  assert len(pick) == 512
  pick['fi'] = pick['family'].map({f: i for i, f in enumerate(fams)})
  pick['si'] = pick['size'].map({v: i for i, v in enumerate(SIZES)})
  pick['ri'] = pick['R'].map({v: i for i, v in enumerate(RADII)})
  pick['bi'] = pick['blockage'].map({v: i for i, v in enumerate(BLOCK)})
  pick['gi'] = pick['group'].map({g: i for i, g in enumerate(GROUPS)})
  pick = pick.sort_values(['gi', 'fi', 'si', 'ri', 'bi']).reset_index(drop=True)
  pick['d8_index'] = range(len(pick))
  R = dict(rule='one episode per (family, size, R, blockage); min sha256(episode_key|20261219); no cost/outcome used',
           n=int(len(pick)), balance_512=counts(pick),
           balanced_512=balanced(pick, 64, 128, {'G': 128, 'N': 192, 'P': 192}))
  # sources represented
  src = pick.groupby(['group', 'source_id']).size()
  R['sources'] = {g: dict(distinct_sources=int(src[g].shape[0]), episodes_per_source_min=int(src[g].min()),
                          episodes_per_source_max=int(src[g].max()),
                          episodes_per_source_hist=src[g].value_counts().sort_index().to_dict(),
                          manifest_sources=int(m[m['group'] == g]['source_id'].nunique()))
                  for g in GROUPS}
  R['G_density_and_seed'] = dict(density=pick[pick['group'] == 'G']['density'].value_counts().sort_index().to_dict(),
                                 seed=pick[pick['group'] == 'G']['seed'].value_counts().sort_index().to_dict())
  # frozen repetition rule, on this order and on manifest order
  target = {'G': 32, 'N': 48, 'P': 48}
  fr = pick[pick['d8_index'] % 4 == 0]
  fr2 = pick.sort_values('manifest_row').reset_index(drop=True); fr2 = fr2[fr2.index % 4 == 0]
  R['frozen_rule_index_mod4'] = dict(on_d8_order=dict(counts=counts(fr), balanced=balanced(fr, 16, 32, target)),
                                     on_manifest_order=dict(counts=counts(fr2), balanced=balanced(fr2, 16, 32, target)))
  # balanced deterministic design
  pick['rep_subset'] = ((pick['si'] + pick['ri'] + pick['fi']) % 4 == pick['bi']).astype(int)
  rs = pick[pick['rep_subset'] == 1]
  R['rep_subset_design'] = 'blockage index = (size index + R index + family index) % 4'
  R['rep_subset'] = dict(n=int(len(rs)), counts=counts(rs), balanced=balanced(rs, 16, 32, target),
                         size_x_R_pairs_per_family=int(rs.groupby(['family', 'size', 'R']).size().max()),
                         blockage_per_family_min=int(rs.groupby(['family', 'blockage']).size().min()),
                         blockage_per_family_max=int(rs.groupby(['family', 'blockage']).size().max()),
                         distinct_sources={g: int(rs[rs['group'] == g]['source_id'].nunique()) for g in GROUPS})
  R['rep_subset_used'] = 'balanced design' if not R['frozen_rule_index_mod4']['on_d8_order']['balanced'] else 'frozen rule'
  cols = [c for c in m.columns if c not in ('h', 'manifest_row')] + ['d8_index', 'rep_subset']
  pick[cols].to_csv(os.path.join(OUT, 'd8_sample.csv'), index=False)
  pick[pick['rep_subset'] == 0][cols].to_csv(os.path.join(OUT, 'd8_single.csv'), index=False)
  rs[cols].to_csv(os.path.join(OUT, 'd8_reps.csv'), index=False)
  for f in ['d8_sample.csv', 'd8_single.csv', 'd8_reps.csv']:
    R.setdefault('sha256', {})[f] = hashlib.sha256(open(os.path.join(OUT, f), 'rb').read()).hexdigest()
  with open(os.path.join(OUT, 'd8_sample_report.json'), 'w', encoding='utf-8') as f:
    json.dump(R, f, indent=1, default=str)
  print(json.dumps(R, indent=1, default=str))


if __name__ == '__main__':
  main()
