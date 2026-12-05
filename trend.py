"""Game-by-game view of a pitcher's tells: game log, per-tell trend, flags.

For each tracked tell (the report's strongest early cues), every game gets the
size of the tell in that game: average non-fastball value minus average
fastball value, both relative to his own average that game, in display units.
That is compared with his season-long size:

  * a game is flagged "tell stronger" or "tell faded" when it differs from the
    season size by more than 2 standard errors (the SE uses the season's
    pitch-to-pitch spread and that game's pitch counts, so a 4-pitch reliever
    outing can't be flagged on noise);
  * the trend summary compares his last 5 games with the games before them
    (inverse-variance weighted), and labels the change shrinking / growing /
    steady.

Each pitch also carries a held-out "non-fastball read" probability from early
body cues only, and each game gets an AUC from those reads when it has enough
of both pitch types.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

import analyze

RECENT_GAMES = 5
MAX_TELLS = 3


def tracked_tells(rep: dict) -> list[dict]:
    """Up to three early (set / hand-break) tells: the best situation's first,
    then the all-pitches comparison, fastball vs. everything else."""
    out, seen = [], set()
    order = [rep['overall'].get('situation', 'all'), 'all']
    for sname in order:
        s = rep['situations'].get(sname)
        if not s:
            continue
        c = next((c for c in s['contrasts'] if c['b'] == 'NF'), None)
        if not c:
            continue
        for t in c['features']:
            if t['grade'] == 'none' or analyze.FEATURES[t['key']][1] not in ('set', 'early'):
                continue
            if t['key'] in seen:
                continue
            seen.add(t['key'])
            out.append({'key': t['key'], 'situation': sname, 'label': analyze.FEATURES[t['key']][0],
                        'unit': analyze.FEATURES[t['key']][2], 'season_gap': t['diff'], 'grade': t['grade']})
            if len(out) >= MAX_TELLS:
                return out
    return out


def in_situation(r: dict, sname: str) -> bool:
    on = bool(r.get('on1') or r.get('on2') or r.get('on3'))
    return {'all': True, 'bases_empty': not on, 'runners_on': on,
            'risp': bool(r.get('on2') or r.get('on3')),
            'windup': r.get('delivery') == 'windup', 'stretch': r.get('delivery') == 'stretch'}.get(sname, True)


def centered_values(rows: list[dict], key: str) -> dict[str, float]:
    """play_id -> value relative to his average in that game and delivery
    (windup / stretch), in display units."""
    by_game = defaultdict(list)
    for r in rows:
        v = analyze.value(r, key)
        if not math.isnan(v):
            by_game[(r['game_pk'], r.get('delivery'))].append((r['play_id'], v))
    out = {}
    for items in by_game.values():
        if len(items) < 4:
            continue
        mu = float(np.mean([v for _, v in items]))
        for pid, v in items:
            out[pid] = analyze.to_display(key, v - mu)
    return out


def weighted(gaps: list[tuple[float, float]]):
    if not gaps:
        return None, None
    w = np.array([1 / se ** 2 for _, se in gaps])
    g = np.array([gap for gap, _ in gaps])
    return float((w * g).sum() / w.sum()), float(1 / math.sqrt(w.sum()))


def build(rows: list[dict], rep: dict, opponents: dict[str, str]) -> dict:
    tells = tracked_tells(rep)
    probs = analyze.body_probs(rows)
    values = {t['key']: centered_values(rows, t['key']) for t in tells}

    # season pitch-to-pitch spread of each tell, per side, for game SEs
    spread = {}
    for t in tells:
        vs = [values[t['key']].get(r['play_id']) for r in rows if in_situation(r, t['situation'])]
        vs = [v for v in vs if v is not None]
        spread[t['key']] = float(np.std(vs)) if len(vs) > 10 else None

    games = defaultdict(list)
    for r in rows:
        games[r['game_pk']].append(r)

    log = []
    for gpk, grs in games.items():
        grs.sort(key=lambda r: (r.get('inning') or 0, r.get('at_bat_index') or 0, r.get('event_index') or 0))
        fb = [r for r in grs if r['group'] == 'FB']
        nf = [r for r in grs if r['group'] != 'FB']
        entry = {
            'game_pk': gpk, 'date': grs[0]['game_date'], 'season': str(grs[0]['season']),
            'opponent': opponents.get(gpk, ''), 'n': len(grs), 'n_fb': len(fb), 'n_nf': len(nf),
            'auc': None, 'tells': {},
        }
        ys = [0 if r['group'] == 'FB' else 1 for r in grs if r['play_id'] in probs]
        ps = [probs[r['play_id']] for r in grs if r['play_id'] in probs]
        if ys.count(0) >= 4 and ys.count(1) >= 4:
            entry['auc'] = round(float(roc_auc_score(ys, ps)), 3)
        for t in tells:
            vals = values[t['key']]
            a = [vals[r['play_id']] for r in fb if r['play_id'] in vals and in_situation(r, t['situation'])]
            b = [vals[r['play_id']] for r in nf if r['play_id'] in vals and in_situation(r, t['situation'])]
            if len(a) < 2 or len(b) < 2 or not spread[t['key']]:
                continue
            gap = float(np.mean(b) - np.mean(a))
            se = spread[t['key']] * math.sqrt(1 / len(a) + 1 / len(b))
            sign = 1.0 if t['season_gap'] >= 0 else -1.0
            z = sign * (gap - t['season_gap']) / se
            flag = 'stronger' if z >= 2 else 'faded' if z <= -2 else None
            entry['tells'][t['key']] = {'gap': round(gap, 3), 'se': round(se, 3), 'n_fb': len(a), 'n_nf': len(b),
                                        'z': round(z, 2), 'flag': flag}
        log.append(entry)
    log.sort(key=lambda e: e['date'])

    # trend summary per tell: last N games vs. everything before
    summary = []
    for t in tells:
        series = [(e['tells'][t['key']]['gap'], e['tells'][t['key']]['se'], e['date'])
                  for e in log if t['key'] in e['tells']]
        recent, prior = series[-RECENT_GAMES:], series[:-RECENT_GAMES]
        r_gap, r_se = weighted([(g, s) for g, s, _ in recent])
        p_gap, p_se = weighted([(g, s) for g, s, _ in prior])
        status, z = None, None
        if r_gap is not None and p_gap is not None:
            sign = 1.0 if t['season_gap'] >= 0 else -1.0
            z = sign * (r_gap - p_gap) / math.sqrt(r_se ** 2 + p_se ** 2)
            status = 'growing' if z >= 2 else 'shrinking' if z <= -2 else 'steady'
        summary.append({**t, 'games': len(series), 'recent_gap': r_gap, 'recent_se': r_se,
                        'recent_from': recent[0][2] if recent else None, 'prior_gap': p_gap, 'prior_se': p_se,
                        'change_z': None if z is None else round(z, 2), 'status': status,
                        'flagged_games': sum(1 for e in log if (e['tells'].get(t['key']) or {}).get('flag'))})

    pitches = []
    for r in rows:
        on = ''.join(b for b, k in (('1', 'on1'), ('2', 'on2'), ('3', 'on3')) if r.get(k))
        pitches.append({
            'id': r['play_id'], 'g': r['game_pk'], 'pt': r.get('taggedpitchtype'), 'grp': r['group'],
            'inn': r.get('inning'), 'b': r.get('balls'), 's': r.get('strikes'),
            'side': 'L' if str(r.get('batterside', '')).startswith('L') else 'R', 'on': on,
            'p': None if r['play_id'] not in probs else round(probs[r['play_id']], 3),
            'v': {t['key']: round(values[t['key']][r['play_id']], 3) for t in tells if r['play_id'] in values[t['key']]},
        })
    return {'tells': summary, 'games': log, 'pitches': pitches}
