"""Phase C+ E2 model-free table rules (decisions D-3, section 2). Fitted by scripts/fit_cplus.py on v3 training.

decide(choices, policy, ctx) -> True (repair-first, as AR_DSTAR) or False (D* Lite at every event, as G_DSTAR).
ctx carries only what the rule may use: MF_OBS (size, R); MF_OBS_FAM (size, R, family -> class, a system
configuration assumption); MF_CELL (size, R, map_type, blockage; reference only, blockage is not observable).
"""
CLASS_OF = {'random': 'random', 'rooms': 'rooms', 'room8': 'room', 'room16': 'room', 'room32': 'room',
            '64room': 'room', 'maze4': 'maze', 'maze8': 'maze', 'maze16': 'maze', 'maze512-1': 'maze',
            'maze512-2': 'maze', 'maze512-32': 'maze', 'street': 'street', 'street256_unused': 'street'}


def decide(choices, name, ctx):
  c = choices['tables']
  sR = f"{ctx['size']}|{ctx['R']}"
  if name == 'MF_OBS_DSTAR':
    return c['obs'].get(sR, False)
  if name == 'MF_OBS_FAM_DSTAR':
    cl = ctx['class'] if 'class' in ctx else CLASS_OF.get(ctx.get('family'))
    k = f'{cl}|{sR}'
    return c['fam'][k] if cl is not None and k in c['fam'] else c['obs'].get(sR, False)
  if name == 'MF_CELL_DSTAR':
    k = f"{ctx['map_type']}|{sR}|{ctx['blockage']}"
    if k in c['cell']:
      return c['cell'][k]
    return c['cell_pooled'].get(f"{sR}|{ctx['blockage']}", False)
  raise ValueError(name)
