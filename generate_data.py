"""Generate a synthetic firewall policy: allow rules between network objects, plus partial zone labels.

    python generate_data.py            # writes rules.csv, tags.csv, truth.csv

The network is a classic tiered design (users -> DMZ -> application -> database, with shared and
management zones on the side). Three complications found in real policy exports are planted on purpose:

1. Rules mix zones. Each rule side has a primary zone and some members from other zones.
2. Labels are not missing at random. Big zones and quiet objects are labeled far more often.
3. Object ids are allocated zone by zone, so the id leaks the zone. A model must not use it.

truth.csv holds the zone of every object. It exists only to check predictions afterwards.
"""
import numpy as np, pandas as pd

SEED, N_RULES = 7, 500
#        zone                 objects  labeled  src   dst    (src/dst: mean rule memberships as source / destination)
ZONES = {'app':               (2500,   1050,    5,    3),
         'users':             (2000,    880,    7,    2),
         'dmz_private':       (1400,    440,    5,    4),
         'database':          (1200,    320,    2,    8),
         'shared_services':   ( 900,    180,    3,    7),
         'dmz_public':        ( 800,     97,    4,    5),
         'management':        ( 450,     13,    7,    2),
         'guests':            ( 400,     11,    6,    2),
         'terminal_services': ( 350,      9,    4,    4)}
#        source zone          destination zone     weight: how many rules implement this flow
FLOWS = [('users',            'dmz_public',        12), ('users',             'app',               4),
         ('users',            'shared_services',   8), ('users',             'terminal_services', 4),
         ('guests',           'dmz_public',        5), ('users',             'dmz_private',       5),
         ('dmz_public',        'dmz_private',       10),
         ('dmz_private',      'app',               12), ('dmz_private',      'shared_services',   4),
         ('app',              'database',          14), ('app',              'shared_services',   8),
         ('app',              'dmz_private',       4), ('terminal_services', 'app',               4),
         ('terminal_services', 'database',         3), ('database',          'shared_services',   4),
         ('management',       'shared_services',   4), ('management',        'database',          3),
         ('management',       'dmz_private',       3), ('management',        'dmz_public',        2)]


def generate(seed=SEED):
    rng = np.random.default_rng(seed)
    names = list(ZONES); K = len(names); zi = {z: i for i, z in enumerate(names)}
    size = np.array([ZONES[z][0] for z in names])

    # objects: zone, activity (how many rules an object tends to sit in), id allocated zone by zone
    block_order = rng.permutation(K)
    zone = np.concatenate([np.full(size[k], k) for k in block_order])         # complication 3: contiguous id blocks
    N = len(zone); obj_id = np.array([f'obj_{i:05d}' for i in range(N)])
    activity = rng.lognormal(0, 0.35, N)

    # rules: each implements one flow; each side has a primary zone at some purity, the rest from 1-3 other zones
    w = np.array([f[2] for f in FLOWS], float); flow = rng.choice(len(FLOWS), N_RULES, p=w / w.sum())
    mix = np.zeros((2, N_RULES, K))                                           # [side, rule, zone] = zone mix of that rule side
    for r, f in enumerate(flow):
        for side in (0, 1):
            primary = zi[FLOWS[f][side]]; purity = np.clip(rng.beta(1.5, 1.1), 0.3, 1.0)
            others = rng.choice(np.delete(np.arange(K), primary), rng.integers(1, 4), replace=False, p=np.delete(size, primary) / np.delete(size, primary).sum())
            mix[side, r, primary] = purity; mix[side, r, others] = (1 - purity) * rng.dirichlet(np.ones(len(others)))
    weight = rng.lognormal(0, 0.5, N_RULES)                                   # some rules are much bigger than others

    # memberships: every object joins a few rules on each side, preferring rules whose mix favours its zone
    members = [[[] for _ in range(N_RULES)] for _ in (0, 1)]
    for side in (0, 1):
        for k in range(K):
            p = mix[side, :, k] * weight; p = p / p.sum(); mean = ZONES[names[k]][2 + side]
            for i in np.flatnonzero(zone == k):
                n = min(max(1, rng.poisson(mean * activity[i])), int((p > 0).sum()))
                for r in rng.choice(N_RULES, n, replace=False, p=p): members[side][r].append(i)

    # connections: a rule lists specific source -> destination pairs, never the full cross product
    rows = []
    for r in range(N_RULES):
        src, dst = np.array(members[0][r]), np.array(members[1][r])
        if not len(src) or not len(dst): continue
        pairs = {(s, d) for s in src for d in rng.choice(dst, min(len(dst), 1 + rng.poisson(0.6 * activity[s])), replace=False)}
        pairs |= {(rng.choice(src), d) for d in set(dst) - {d for _, d in pairs}}       # every destination is reached at least once
        rows += [(f'rule_{r:04d}', obj_id[s], obj_id[d]) for s, d in sorted(pairs)]
    rules = pd.DataFrame(rows, columns=['rule_id', 'src_obj_id', 'dst_obj_id'])
    rules = pd.concat([rules, rules.sample(300, random_state=seed)])                    # export noise: exact duplicate rows
    rules = rules.sample(frac=1, random_state=seed).reset_index(drop=True)

    # labels (complication 2): fixed count per zone, quiet objects preferred
    labeled = np.concatenate([rng.choice(np.flatnonzero(zone == k), ZONES[names[k]][1], replace=False,
                                         p=(lambda q: q / q.sum())(activity[zone == k] ** -2.0)) for k in range(K)])
    truth = pd.DataFrame({'obj_id': obj_id, 'tag': np.array(names)[zone]})
    tags = truth.iloc[rng.permutation(labeled)].reset_index(drop=True)
    assert set(truth.obj_id) == set(rules.src_obj_id) | set(rules.dst_obj_id), 'every object must appear in a rule'
    return rules, tags, truth


if __name__ == '__main__':
    rules, tags, truth = generate()
    rules.to_csv('rules.csv', index=False); tags.to_csv('tags.csv', index=False); truth.to_csv('truth.csv', index=False)
    print(f'rules.csv {len(rules):,} rows, {rules.rule_id.nunique()} rules; tags.csv {len(tags):,} labeled of {len(truth):,} objects')
