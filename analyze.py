"""Turn per-pitch features into a pitch-tipping report for one pitcher.

Statistics, in plain terms:
  * Every feature is centered within its game first. A tell only matters if
    it shows up inside a game (that's what a hitter sees), and centering
    removes camera, lighting and day-to-day drift between games.
  * For each feature and each pitch-group comparison we compute an effect
    size (Cohen's d), a permutation p-value that shuffles pitch labels only
    within games, and a false-discovery-rate correction across all tests.
  * "Hitter read": a one-threshold rule (e.g. "hands set high -> offspeed")
    learned on some games and scored on held-out games, shown as how often
    the pitch matches the read vs. the pitcher's normal mix.
  * Overall tip score: how much better a model predicts the pitch from early
    body cues on held-out games than count + batter side alone (AUC gain).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from data import pitch_group

TORSO_IN = 20.0  # approx. shoulder-to-hip length of an MLB pitcher, for inch estimates

# key -> (label, phase, unit, "higher means" phrase)
FEATURES = {
    'set_hands_height':        ('Hand height at set', 'set', 'in', 'hands set higher'),
    'set_hands_armside':       ('Hand position at set (arm side)', 'set', 'in', 'hands set farther toward arm side'),
    'set_hands_gap':           ('Gap between wrists at set', 'set', 'in', 'wrists set farther apart'),
    'set_elbow_width':         ('Elbow width at set', 'set', 'in', 'elbows set wider'),
    'set_glove_wrist_height':  ('Glove-hand height at set', 'set', 'in', 'glove hand higher'),
    'set_arm_wrist_height':    ('Throwing-hand height at set', 'set', 'in', 'throwing hand higher'),
    'set_head_armside':        ('Head position at set (arm side)', 'set', 'in', 'head shifted toward arm side'),
    'set_head_height':         ('Head height at set', 'set', 'in', 'head higher (more upright)'),
    'set_shoulder_width':      ('Shoulders open to home at set', 'set', 'in', 'shoulders more open to home'),
    'set_hip_width':           ('Hips open to home at set', 'set', 'in', 'hips more open to home'),
    'set_stance_width':        ('Stance width at set', 'set', 'in', 'wider stance'),
    'set_torso_lean':          ('Torso lean at set', 'set', 'in', 'torso leaning toward arm side'),
    'set_duration':            ('Time held in set', 'set', 's', 'holds the set longer'),
    'move_to_handbreak':       ('First move to hand break', 'early', 's', 'hands separate later'),
    'handbreak_hands_height':  ('Hand height at hand break', 'early', 'in', 'hands break higher'),
    'handbreak_hands_armside': ('Hand position at hand break', 'early', 'in', 'hands break farther toward arm side'),
    'peak_leg_lift':           ('Leg-lift height', 'delivery', 'in', 'higher leg lift'),
    'peak_hands_height':       ('Hand height at leg-lift peak', 'delivery', 'in', 'hands higher at leg lift'),
    'peak_hands_armside':      ('Hand position at leg-lift peak', 'delivery', 'in', 'hands farther toward arm side at leg lift'),
    'move_to_peak':            ('First move to leg-lift peak', 'delivery', 's', 'slower to leg-lift peak'),
    'peak_to_release':         ('Leg-lift peak to release', 'delivery', 's', 'slower from leg lift to release'),
    'move_to_release':         ('Total delivery time', 'delivery', 's', 'slower overall delivery'),
    'handbreak_vs_peak':       ('Hand break timing vs. leg lift', 'delivery', 's', 'hands break later relative to leg lift'),
    'relheight':               ('Release height (Statcast)', 'release', 'ft', 'higher release'),
    'relside':                 ('Release side (Statcast)', 'release', 'ft', 'release farther to arm side'),
    'extension':               ('Extension (Statcast)', 'release', 'ft', 'more extension'),
}
EARLY = [k for k, v in FEATURES.items() if v[1] in ('set', 'early')]
GROUP_NAMES = {'FB': 'fastballs', 'BR': 'breaking balls', 'OS': 'offspeed', 'NF': 'non-fastballs'}
MIN_N = 30
GRADE_RANK = {'major': 0, 'moderate': 1, 'minor': 2, 'none': 3}
PHASE_RANK = {'set': 0, 'early': 1, 'delivery': 2, 'release': 3}


SQUARE_MIN = 0.5  # shoulder width (torso units) when facing home; side-on is ~0.1-0.35


def delivery_from_kp(kp: np.ndarray, events: dict) -> str:
    """'windup', 'stretch' or 'unknown' from the frames before the set.

    The center-field camera sees a windup as the pitcher standing square to
    home (shoulders wide) and then pivoting side-on; after the pivot he looks
    just like he does in the stretch, so the set itself can't tell them apart.
    A stretch is side-on the whole time, and its set is held much longer
    (a windup's pause after the pivot is ~0.3-0.5 s; a stretch set is 1-2 s,
    and the clip usually opens with him already set). Otherwise 'unknown'.
    """
    kp = np.asarray(kp, float)
    s0 = int(events.get('set_start', 0))
    set_len = int(events.get('first_move', s0)) - s0
    if s0 < 3:
        return 'stretch' if set_len >= 24 else 'unknown'
    mid_sh = (kp[:, 5] + kp[:, 6]) / 2
    mid_hip = (kp[:, 11] + kp[:, 12]) / 2
    torso = np.median(np.linalg.norm(mid_sh - mid_hip, axis=1)[: max(10, len(kp) // 3)])
    if not np.isfinite(torso) or torso <= 0:
        return 'unknown'
    w = np.linalg.norm(kp[:s0, 5] - kp[:s0, 6], axis=1) / torso
    if (w > SQUARE_MIN).sum() >= 3:
        return 'windup'
    return 'stretch' if set_len >= 24 else 'unknown'


def fill_delivery(rows: list[dict]) -> None:
    """Pitches whose clip starts too late to see get his usual delivery for
    that base state, when he's consistent about it (e.g. windup with the
    bases empty, stretch with runners on)."""
    def on(r):
        return bool(r.get('on1') or r.get('on2') or r.get('on3'))
    usual = {}
    for state in (False, True):
        known = [r['delivery'] for r in rows if on(r) == state and r['delivery'] != 'unknown']
        if len(known) >= 10:
            for d in ('windup', 'stretch'):
                if known.count(d) / len(known) >= 0.85:
                    usual[state] = d
    for r in rows:
        if r['delivery'] == 'unknown' and on(r) in usual:
            r['delivery'] = usual[on(r)]
            r['delivery_inferred'] = True
        r['stretch'] = r['delivery'] == 'stretch'


def load(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if not r.get('ok'):
            continue
        r['group'] = pitch_group(r.get('taggedpitchtype'))
        if r['group']:
            rows.append(r)
    # older caches: work out the delivery from the saved keypoints
    for r in rows:
        if r.get('delivery') in (None, 'unknown') and 'delivery_raw' not in r:
            f = path.parent / 'crops' / f"{r['play_id']}.npz"
            r['delivery'] = delivery_from_kp(np.load(f)['kp'], r['events']) if f.exists() else 'unknown'
        elif 'delivery_raw' in r:
            r['delivery'] = r['delivery_raw']
    fill_delivery(rows)
    return rows


def value(r: dict, k: str):
    v = r['features'].get(k) if k in r['features'] else r.get(k)
    if v is None:
        return np.nan
    v = float(v)
    if k == 'relside' and str(r.get('pitcherthrows', 'R')).upper().startswith('L'):
        v = -v  # arm side positive for both hands
    return v


def to_display(k: str, d: float) -> float:
    """Convert a difference to display units (inches for body-position features)."""
    unit = FEATURES[k][2]
    if unit == 'in':
        return d * TORSO_IN
    return d


def matrix(rows, keys):
    X = np.array([[value(r, k) for k in keys] for r in rows], float)
    games = np.array([r['game_pk'] for r in rows])
    # center within game and delivery (windup and stretch put the body in
    # different spots, and pitch mix differs between them, so they're never
    # compared with each other). Small groups are dropped later.
    cells = np.array([f"{r['game_pk']}|{r.get('delivery', 'unknown')}" for r in rows])
    Xc = np.full_like(X, np.nan)
    for g in np.unique(cells):
        m = cells == g
        if m.sum() < 5:
            continue
        mu = np.nanmean(X[m], axis=0)
        Xc[m] = X[m] - mu
    return X, Xc, games


def bh(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = n - rank
        prev = min(prev, p[i] * n / k)
        q[i] = prev
    return q


def perm_p(x, y, games, rng, n=600):
    """Two-sided permutation test on the mean difference, shuffling labels within games."""
    obs = abs(x[y == 1].mean() - x[y == 0].mean())
    idx_by_g = [np.where(games == g)[0] for g in np.unique(games)]
    cnt = 0
    yy = y.copy()
    for _ in range(n):
        for ix in idx_by_g:
            yy[ix] = rng.permutation(y[ix])
        if abs(x[yy == 1].mean() - x[yy == 0].mean()) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n + 1)


def hitter_read(x, y, games):
    """Held-out accuracy of a one-threshold rule. Returns (rate_when_read,
    base_rate, share_of_pitches_flagged, direction)."""
    ug = np.unique(games)
    if len(ug) < 4:
        return None
    folds = GroupKFold(n_splits=min(5, len(ug)))
    hits = tot = flagged = 0
    dirs = []
    for tr, te in folds.split(x, y, games):
        xt, yt = x[tr], y[tr]
        sign = 1.0 if xt[yt == 1].mean() > xt[yt == 0].mean() else -1.0
        dirs.append(sign)
        # threshold: the training quantile that flags the most "1" pitches
        # while keeping at least 15% of pitches flagged
        best = None
        for q in np.linspace(0.5, 0.85, 8):
            thr = np.quantile(sign * xt, q)
            f = sign * xt > thr
            if f.mean() < 0.15 or f.sum() < 8:
                continue
            rate = yt[f].mean()
            if best is None or rate > best[0]:
                best = (rate, thr)
        if best is None:
            continue
        f = sign * x[te] > best[1]
        hits += y[te][f].sum(); flagged += f.sum(); tot += len(te)
    if flagged < 10:
        return None
    return float(hits / flagged), float(y.mean()), float(flagged / tot), float(np.sign(np.mean(dirs)))


def histogram(k, x, y, bins=16):
    """Within-game values for each side, binned on shared edges (display units),
    for the report's distribution chart."""
    v = np.array([to_display(k, val) for val in x])
    lo, hi = np.percentile(v, [2, 98])
    if hi <= lo:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    ca, _ = np.histogram(np.clip(v[y == 0], lo, hi), edges)
    cb, _ = np.histogram(np.clip(v[y == 1], lo, hi), edges)
    return {'edges': [round(float(e), 3) for e in edges], 'a': ca.tolist(), 'b': cb.tolist()}


def cv_pred(X, y, games):
    """Out-of-fold probabilities: every pitch is scored by a model that never
    saw its game. None when there isn't enough data to fit."""
    ug = np.unique(games)
    if len(ug) < 5 or y.sum() < 15 or (1 - y).sum() < 15:
        return None
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, games):
        if len(np.unique(y[tr])) < 2:
            return None
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        m = LogisticRegression(C=0.3, max_iter=2000)
        m.fit((X[tr] - mu) / sd, y[tr])
        pred[te] = m.predict_proba((X[te] - mu) / sd)[:, 1]
    return pred


def cv_auc(X, y, games, seed=0):
    pred = cv_pred(X, y, games)
    return None if pred is None else float(roc_auc_score(y, pred))


def body_probs(rows) -> dict[str, float]:
    """play_id -> held-out probability of a non-fastball from early body cues only."""
    sub, y = label(rows, 'FB', 'NF')
    keys = list(FEATURES)
    _, Xc, games = matrix(sub, keys)
    idx = [keys.index(k) for k in EARLY if k != 'set_duration']
    E = Xc[:, idx]
    good = ~np.isnan(E).any(1)
    pred = cv_pred(E[good], y[good], games[good])
    if pred is None:
        return {}
    ids = [r['play_id'] for r, g in zip(sub, good) if g]
    return {pid: float(p) for pid, p in zip(ids, pred)}


def context_matrix(rows):
    out = []
    for r in rows:
        b, s = int(r.get('balls') or 0), int(r.get('strikes') or 0)
        out.append([b, s, float(s == 2), float(b > s), float(str(r.get('batterside', 'R')).startswith('L'))])
    return np.array(out, float)


def contrasts(rows):
    """Pitch-group comparisons with enough pitches on both sides."""
    cnt = defaultdict(int)
    for r in rows:
        cnt[r['group']] += 1
    out = []
    if cnt['FB'] >= MIN_N and len(rows) - cnt['FB'] >= MIN_N:
        out.append(('FB', 'NF'))
    for a, b in (('FB', 'BR'), ('FB', 'OS'), ('BR', 'OS')):
        if cnt[a] >= MIN_N and cnt[b] >= MIN_N and len(cnt) > 2:
            out.append((a, b))
    return out


def label(rows, a, b):
    """y=1 for the non-fastball side (b), y=0 for a; rows not in either are dropped."""
    keep, y = [], []
    for r in rows:
        g = r['group']
        if b == 'NF':
            keep.append(r); y.append(0 if g == 'FB' else 1)
        elif g in (a, b):
            keep.append(r); y.append(1 if g == b else 0)
    return keep, np.array(y)


def situations(rows):
    s = {'all': rows}
    empty = [r for r in rows if not (r.get('on1') or r.get('on2') or r.get('on3'))]
    on = [r for r in rows if (r.get('on1') or r.get('on2') or r.get('on3'))]
    on2 = [r for r in rows if (r.get('on2') or r.get('on3'))]
    for name, sub in (('bases_empty', empty), ('runners_on', on), ('risp', on2)):
        if len(sub) >= 2 * MIN_N:
            s[name] = sub
    # windup vs stretch (see delivery_from_kp), only when he uses both
    wind = [r for r in rows if r.get('delivery') == 'windup']
    stre = [r for r in rows if r.get('delivery') == 'stretch']
    if len(wind) >= 2 * MIN_N and len(stre) >= 2 * MIN_N:
        s['windup'] = wind
        s['stretch'] = stre
    return s


def analyze_set(rows, rng):
    res = {'n': len(rows), 'mix': {}, 'contrasts': []}
    for r in rows:
        res['mix'][r['group']] = res['mix'].get(r['group'], 0) + 1
    keys = list(FEATURES)
    for a, b in contrasts(rows):
        sub, y = label(rows, a, b)
        X, Xc, games = matrix(sub, keys)
        ok_rows = ~np.isnan(Xc).all(1)
        feats = []
        for j, k in enumerate(keys):
            m = ok_rows & ~np.isnan(Xc[:, j])
            if m.sum() < 2 * MIN_N or y[m].sum() < MIN_N // 2 or (1 - y[m]).sum() < MIN_N // 2:
                continue
            x, yy, gg = Xc[m, j], y[m], games[m]
            sd = math.sqrt((x[yy == 1].var(ddof=1) + x[yy == 0].var(ddof=1)) / 2) or 1e-9
            diff = x[yy == 1].mean() - x[yy == 0].mean()
            raw = X[m, j]
            feats.append({
                'key': k, 'n': int(m.sum()), 'd': float(diff / sd),
                'diff': float(to_display(k, diff)),
                'mean_a': float(to_display(k, np.nanmean(raw[yy == 0]))) if FEATURES[k][2] != 'in' else None,
                'mean_b': float(to_display(k, np.nanmean(raw[yy == 1]))) if FEATURES[k][2] != 'in' else None,
                'p': perm_p(x, yy, gg, rng),
                'hist': histogram(k, x, yy),
                'read': hitter_read(x, yy, gg),
            })
        if not feats:
            continue
        q = bh([f['p'] for f in feats])
        for f, qq in zip(feats, q):
            f['q'] = float(qq)
            f['grade'] = grade_feature(f)
        # overall: early body cues on top of count + batter side
        early_idx = [keys.index(k) for k in EARLY if k != 'set_duration']
        E = Xc[:, early_idx]
        good = ~np.isnan(E).any(1)
        C = context_matrix(sub)
        auc_base = cv_auc(C[good], y[good], games[good])
        auc_full = cv_auc(np.hstack([C[good], E[good]]), y[good], games[good])
        auc_body = cv_auc(E[good], y[good], games[good])
        res['contrasts'].append({
            'a': a, 'b': b, 'n_a': int((y == 0).sum()), 'n_b': int((y == 1).sum()),
            'auc_context': auc_base, 'auc_with_body': auc_full, 'auc_body_only': auc_body,
            'auc_gain': None if (auc_base is None or auc_full is None) else auc_full - auc_base,
            # strongest grades first; within a grade, cues a hitter can see early first
            'features': sorted(feats, key=lambda f: (GRADE_RANK[f['grade']], PHASE_RANK[FEATURES[f['key']][1]], -abs(f['d']))),
        })
    return res


def grade_feature(f) -> str:
    """Absolute grade; replaced by league percentiles once the baseline exists."""
    d, q = abs(f['d']), f['q']
    if q < 0.01 and d >= 0.6:
        return 'major'
    if q < 0.05 and d >= 0.35:
        return 'moderate'
    if q < 0.1 and d >= 0.2:
        return 'minor'
    return 'none'


def analyze(path: Path, seed: int = 11) -> dict:
    rows = load(path)
    rng = np.random.default_rng(seed)
    out = {'pitcher': rows[0].get('pitcher') if rows else None, 'n_pitches': len(rows),
           'throws': rows[0].get('pitcherthrows') if rows else None,
           'games': len({r['game_pk'] for r in rows}),
           'seasons': sorted({str(r['season']) for r in rows}),
           'situations': {}}
    for name, sub in situations(rows).items():
        out['situations'][name] = analyze_set(sub, rng)
    return out


if __name__ == '__main__':
    import sys
    rep = analyze(Path(sys.argv[1]))
    for sname, s in rep['situations'].items():
        print(f"\n== {sname}  n={s['n']}  mix={s['mix']}")
        for c in s['contrasts']:
            print(f"  {c['a']} vs {c['b']}  ({c['n_a']}/{c['n_b']})  AUC ctx={c['auc_context']} body={c['auc_body_only']} ctx+body={c['auc_with_body']}")
            for f in c['features'][:6]:
                rd = f['read']
                rds = f"read {rd[0]:.0%} vs {rd[1]:.0%} base ({rd[2]:.0%} flagged)" if rd else ''
                print(f"    {f['grade']:8s} {f['key']:24s} d={f['d']:+.2f} diff={f['diff']:+.2f} q={f['q']:.3f} {rds}")
