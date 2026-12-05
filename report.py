"""Build the finished report: stills, AI write-up, and the stored JSON.

    .venv/bin/python report.py cache/trevor-rogers [--no-upload] [--no-ai]
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

import analyze
import data
import trend

MODEL_VERSION = 'tip-v1'
SIT_LABELS = {'all': 'All pitches', 'bases_empty': 'Bases empty', 'runners_on': 'Runners on',
              'risp': 'Runner on 2nd or 3rd', 'windup': 'Windup', 'stretch': 'Stretch'}
PT_NAMES = {'FB': 'Fastball', 'BR': 'Breaking', 'OS': 'Offspeed', 'NF': 'Non-fastball'}
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
COLORS = {'a': (73, 45, 210), 'b': (58, 190, 29)}  # BGR: red-ish fastball, green offspeed


# ---------------------------------------------------------------- stills

def crop_for(key: str) -> str | None:
    if key.startswith('set_'):
        return 'set'
    if key.startswith('handbreak_') or key == 'move_to_handbreak':
        return 'handbreak'
    if key.startswith('peak_'):
        return 'peak'
    return None


def frame_index(rec: dict, which: str) -> int:
    ev = rec['events']
    return {'set': ev['first_move'] - 1, 'handbreak': ev['hand_break'], 'peak': ev['peak']}[which]


def to_crop(pts: np.ndarray, kp_t: np.ndarray, torso: float, size: int) -> np.ndarray:
    hip = (kp_t[11] + kp_t[12]) / 2
    cx, cy, half = hip[0], hip[1] - 0.55 * torso, 1.7 * torso
    return (pts - np.array([cx - half, cy - half])) * (size / (2 * half))


HEIGHT_KEYS = {'set_hands_height', 'set_glove_wrist_height', 'set_arm_wrist_height', 'handbreak_hands_height',
               'set_head_height', 'peak_hands_height'}
SIDE_KEYS = {'set_hands_armside', 'handbreak_hands_armside', 'peak_hands_armside', 'set_head_armside'}
S = 448


def dashed(im, p0, p1, color, dash=12):
    p0, p1 = np.array(p0, float), np.array(p1, float)
    n = max(1, int(np.linalg.norm(p1 - p0) // dash))
    for i in range(0, n, 2):
        a = p0 + (p1 - p0) * i / n
        b = p0 + (p1 - p0) * min(n, i + 1) / n
        cv2.line(im, tuple(map(int, a)), tuple(map(int, b)), color, 2, cv2.LINE_AA)


def annotate(img: np.ndarray, kp_t: np.ndarray, torso: float, key: str, color, lines=()) -> np.ndarray:
    """Skeleton on the example pitch, rings on the joints that matter, and the
    two groups' average positions as lines (solid = this pitch's group)."""
    im = cv2.resize(img, (S, S), interpolation=cv2.INTER_CUBIC)
    p = to_crop(kp_t, kp_t, torso, S)
    over = im.copy()
    for a, b in SKELETON:
        cv2.line(over, tuple(map(int, p[a])), tuple(map(int, p[b])), (255, 255, 255), 2, cv2.LINE_AA)
    im = cv2.addWeighted(over, 0.45, im, 0.55, 0)
    for kind, px, c, is_dashed, text in lines:
        a, b = ((0, px), (S, px)) if kind == 'h' else ((px, 0), (px, S))
        (dashed if is_dashed else lambda im_, a_, b_, c_: cv2.line(im_, tuple(map(int, a_)), tuple(map(int, b_)), c_, 2, cv2.LINE_AA))(im, a, b, c)
        org = (S - 8 - 9 * len(text), int(px) - 6) if kind == 'h' else (int(px) + 5, 18)
        cv2.putText(im, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(im, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    joints = (0,) if 'head' in key else (13, 14) if key == 'peak_leg_lift' else (9, 10)
    for j in joints:
        cv2.circle(im, tuple(map(int, p[j])), 7, color, 2, cv2.LINE_AA)
    return im


def mean_lines(key, a_val, b_val, arm, a_name, b_name):
    """Group averages (torso units around the hip) -> pixel lines in the crop."""
    if key in HEIGHT_KEYS:
        kind, px = 'h', lambda v: (2.25 - v) * S / 3.4
    elif key in SIDE_KEYS:
        kind, px = 'v', lambda v: (1.7 + v * arm) * S / 3.4
    else:
        return None
    return kind, px(a_val), px(b_val)


def label_bar(img: np.ndarray, text: str, color) -> np.ndarray:
    bar = np.full((44, img.shape[1], 3), 18, np.uint8)
    cv2.rectangle(bar, (0, 40), (img.shape[1], 44), color, -1)
    cv2.putText(bar, text, (14, 29), cv2.FONT_HERSHEY_DUPLEX, 0.75, (245, 245, 245), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def pick_pair(rows, xc_by_pid, a_ids, b_ids):
    """One pitch from each side, same game, each close to its group's typical value."""
    a_med = np.nanmedian([xc_by_pid[p] for p in a_ids])
    b_med = np.nanmedian([xc_by_pid[p] for p in b_ids])
    by_game = {}  # same game and same delivery, so both frames are the same moment
    for r in rows:
        by_game.setdefault((r['game_pk'], r.get('delivery')), []).append(r['play_id'])
    best = None
    aset, bset = set(a_ids), set(b_ids)
    for g, pids in by_game.items():
        ga = [p for p in pids if p in aset and not np.isnan(xc_by_pid[p])]
        gb = [p for p in pids if p in bset and not np.isnan(xc_by_pid[p])]
        if not ga or not gb:
            continue
        pa = min(ga, key=lambda p: abs(xc_by_pid[p] - a_med))
        pb = min(gb, key=lambda p: abs(xc_by_pid[p] - b_med))
        cost = abs(xc_by_pid[pa] - a_med) + abs(xc_by_pid[pb] - b_med)
        if best is None or cost < best[0]:
            best = (cost, pa, pb)
    return None if best is None else best[1:]


def make_stills(cache: Path, rows, key, a, b, out_dir: Path, tag: str) -> list[dict]:
    which = crop_for(key)
    if which is None:
        return []
    sub, y = analyze.label(rows, a, b)
    # stills only ever compare one delivery: his most common one in this view
    deliveries = [r.get('delivery') for r in sub if r.get('delivery') in ('windup', 'stretch')]
    main = max(set(deliveries), key=deliveries.count) if deliveries else None
    if main:
        keep = [i for i, r in enumerate(sub) if r.get('delivery') == main]
        sub, y = [sub[i] for i in keep], y[keep]
    X, Xc, games = analyze.matrix(sub, [key])
    xc = {r['play_id']: Xc[i, 0] for i, r in enumerate(sub)}
    a_ids = [r['play_id'] for r, yy in zip(sub, y) if yy == 0]
    b_ids = [r['play_id'] for r, yy in zip(sub, y) if yy == 1]
    by_pid = {r['play_id']: r for r in sub}
    out = []
    pair = pick_pair(sub, xc, a_ids, b_ids)
    if pair:
        panels = []
        # this game's average plus each group's within-game offset, so the
        # lines sit where that group's hands usually are in this game
        g = by_pid[pair[0]]['game_pk']
        game_mean = np.nanmean(X[games == g, 0])
        a_val = game_mean + np.nanmean([xc[p] for p in a_ids])
        b_val = game_mean + np.nanmean([xc[p] for p in b_ids])
        arm = 1.0 if str(by_pid[pair[0]].get('pitcherthrows', 'R')).upper().startswith('R') else -1.0
        ml = mean_lines(key, a_val, b_val, arm, a, b)
        for side, pid in zip(('a', 'b'), pair):
            rec = by_pid[pid]
            z = np.load(cache / 'crops' / f'{pid}.npz')
            if which not in z:
                panels = []; break
            t = frame_index(rec, which)
            kp_t = z['kp'][t]
            lines = []
            if ml and abs(ml[1] - ml[2]) >= 8:  # below ~8 px the two lines just overlap
                kind, pa, pb = ml
                lines = [(kind, pa, COLORS['a'], side != 'a', f'{GROUP_ABBR[a]} avg'),
                         (kind, pb, COLORS['b'], side != 'b', f'{GROUP_ABBR[b]} avg')]
            img = annotate(z[which], kp_t, rec['torso_px'], key, COLORS[side], lines)
            name = rec.get('taggedpitchtype') or PT_NAMES[a if side == 'a' else b]
            panels.append(label_bar(img, f"{pretty_pitch(name)}  -  {rec['game_date']}", COLORS[side]))
        if panels:
            path = out_dir / f'{tag}-pair.jpg'
            cv2.imwrite(str(path), np.hstack([panels[0], np.full((panels[0].shape[0], 6, 3), 18, np.uint8), panels[1]]),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            out.append({'kind': 'pair', 'file': path.name,
                        'caption': f'Typical {PT_NAMES[a].lower()} vs. typical {PT_NAMES[b].lower()} from the same game{" (both from the " + main + ")" if main else ""}. Lines: average position for each group (solid = that pitch\'s group).'})
    # "ghost" average of every pitch on each side (crops are body-anchored, so they line up)
    avgs = []
    for side, ids in (('a', a_ids), ('b', b_ids)):
        acc, n = None, 0
        for pid in ids:
            f = cache / 'crops' / f'{pid}.npz'
            if not f.exists():
                continue
            z = np.load(f)
            if which not in z:
                continue
            im = z[which].astype(np.float32)
            acc = im if acc is None else acc + im
            n += 1
        if n < 10:
            avgs = []; break
        im = cv2.resize((acc / n).clip(0, 255).astype(np.uint8), (448, 448), interpolation=cv2.INTER_CUBIC)
        avgs.append(label_bar(im, f'Average of {n} {GROUP_LABEL[a if side == "a" else b]}', COLORS[side]))
    if len(avgs) == 2:
        path = out_dir / f'{tag}-avg.jpg'
        cv2.imwrite(str(path), np.hstack([avgs[0], np.full((avgs[0].shape[0], 6, 3), 18, np.uint8), avgs[1]]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        out.append({'kind': 'average', 'file': path.name,
                    'caption': f'Every pitch{" from the " + main if main else ""} averaged together. Sharp areas are consistent; a shift between the two sides is the tell.'})
    return out


GROUP_ABBR = {'FB': 'FB', 'BR': 'BRK', 'OS': 'OFF', 'NF': 'non-FB'}
GROUP_LABEL = {'FB': 'fastballs', 'BR': 'breaking balls', 'OS': 'offspeed', 'NF': 'non-fastballs'}


def pretty_pitch(pt: str) -> str:
    return {'Fastball': '4-Seam', 'ChangeUp': 'Changeup', 'FourSeamFastBall': '4-Seam'}.get(pt, pt)


# ---------------------------------------------------------------- grading

def letter(score: float) -> str:
    for cut, g in ((90, 'A'), (75, 'B'), (55, 'C'), (35, 'D')):
        if score >= cut:
            return g
    return 'F'


def tip_score(c: dict) -> float:
    """0-100, higher = easier to read: the held-out AUC gain over count +
    batter side, where a 0.15 gain (after the uncertainty below) scores 100. Provisional until the league
    baseline replaces it with a percentile."""
    gain = c.get('auc_gain')
    if gain is None:
        return 0.0
    # Subtract the AUC's standard error (Hanley-McNeil style approximation) so
    # small splits (50-80 pitches) can't score high on a lucky fold.
    auc, na, nb = c.get('auc_with_body') or 0.5, max(1, c.get('n_a', 1)), max(1, c.get('n_b', 1))
    se = (auc * (1 - auc) * (na + nb) / (na * nb)) ** 0.5
    return float(max(0.0, min(100.0, (gain - se) / 0.15 * 100)))


def with_league(rep: dict, league: list[dict]) -> dict:
    """Swap absolute feature grades for league percentiles when the baseline is big enough."""
    if len(league) < 30:
        rep['league'] = {'pitchers': len(league), 'ready': False}
        return rep
    gains = np.array([l['gain'] for l in league if l.get('gain') is not None])
    ds = {}
    for l in league:
        for k, v in (l.get('feature_d') or {}).items():
            ds.setdefault(k, []).append(abs(v))
    for s in rep['situations'].values():
        for c in s['contrasts']:
            if c.get('auc_gain') is not None and len(gains):
                c['gain_pct'] = float((gains < c['auc_gain']).mean() * 100)
            for t in c['features']:
                ref = ds.get(f"{c['a']}-{c['b']}:{t['key']}")
                if ref and len(ref) >= 30:
                    t['league_pct'] = float((np.array(ref) < abs(t['d'])).mean() * 100)
    rep['league'] = {'pitchers': len(league), 'ready': True}
    return rep


def summary_metrics(rep: dict) -> dict:
    c = next((c for c in rep['situations']['all']['contrasts'] if c['b'] == 'NF'), None)
    out = {'gain': None if c is None else c.get('auc_gain'), 'feature_d': {}}
    for c in rep['situations']['all']['contrasts']:
        for t in c['features']:
            out['feature_d'][f"{c['a']}-{c['b']}:{t['key']}"] = t['d']
    return out


# ---------------------------------------------------------------- AI write-up

WRITEUP_SCHEMA = {
    'type': 'object',
    'properties': {
        'headline': {'type': 'string'},
        'summary': {'type': 'string'},
        'what_to_look_for': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'cue': {'type': 'string'}, 'detail': {'type': 'string'}, 'situation': {'type': 'string'},
            'confidence': {'type': 'string', 'enum': ['high', 'medium', 'low']}},
            'required': ['cue', 'detail', 'situation', 'confidence'], 'additionalProperties': False}},
        'pitcher_fix': {'type': 'string'},
        'caveats': {'type': 'string'},
    },
    'required': ['headline', 'summary', 'what_to_look_for', 'pitcher_fix', 'caveats'],
    'additionalProperties': False,
}

SYSTEM = """You write pitch-tipping scouting notes for a professional baseball analytics site.
You are given measured results from computer-vision tracking of MLB center-field broadcast video
(home games only). Every number was computed on held-out games; only describe tells that the data
supports. Grades: major > moderate > minor > none. "Hitter read" means: when the cue shows, the
pitch was the named type X% of the time vs. Y% normally.

Write for hitters and hitting coaches: concrete, visual, short. Describe the cue the way it looks
from the dugout or the batter's box (e.g. "hands settle at the belt instead of the chest").
Use the provided inch/second values, rounded, and say "about". A body-position difference under
about 1 inch is consistent but subtle: say it is best seen on zoomed video or a high-frame-rate
feed rather than live from the dugout. Release-phase cues (Statcast release height/side/extension)
show up too late to react to; mention them only as supporting evidence. Never invent cues, numbers, or
situations that are not in the data. The trend list compares his last 5 games with earlier ones
for each tracked cue (shrinking = he may be fixing it, growing = getting worse, steady = no real
change); mention it in one sentence only when a cue is shrinking or growing. Each situation says what share of pitches came from the
stretch; never call a cue a windup cue unless the data shows he used the windup there. In the
windup, "at set" means the brief pause after he pivots onto the rubber, just before the leg lift;
in the stretch it is the set position itself. Windup and stretch pitches are never compared with
each other, so a cue found in one delivery says nothing about the other. If nothing is graded minor or better, say plainly that no
reliable tell was found. Broadcast video is one center-field angle at 720p, so grip and finger
details can't be seen: mention that limit once in caveats. Also give one sentence on what the
pitcher could change to hide it. Plain text only, no markdown."""


def ai_writeup(rep: dict) -> dict | None:
    try:
        import anthropic
    except ImportError:
        return None
    key = data.env('ANTHROPIC_API_KEY')
    client = anthropic.Anthropic(api_key=key)
    compact = {
        'pitcher': rep['pitcher'], 'throws': rep['throws'], 'pitches_tracked': rep['n_pitches'],
        'games': rep['games'], 'overall_grade': rep['overall'],
        'trend': [{
            'cue': t['label'], 'situation': SIT_LABELS.get(t['situation'], t['situation']),
            'season_size': f"{abs(t['season_gap']):.2f} {t['unit']}",
            'last_5_games_size': None if t['recent_gap'] is None else f"{t['recent_gap']:.2f} {t['unit']} (same sign as season = still there)",
            'earlier_games_size': None if t['prior_gap'] is None else f"{t['prior_gap']:.2f} {t['unit']}",
            'change': t['status'], 'games_flagged': t['flagged_games'], 'games_measured': t['games'],
        } for t in (rep.get('timeline') or {}).get('tells', [])],
        'situations': {
            SIT_LABELS[k]: {
                'pitches': s['n'], 'mix': s['mix'],
                'pitched_from_stretch': None if s.get('stretch_share') is None else f"{s['stretch_share']:.0%} of pitches",
                'comparisons': [{
                    'compare': f"{PT_NAMES[c['a']]} vs {PT_NAMES[c['b']]}",
                    'tip_score_0_100': c.get('tip_score'),
                    'tells': [{
                        'cue': analyze.FEATURES[t['key']][0], 'phase': analyze.FEATURES[t['key']][1],
                        'grade': t['grade'], 'direction': (analyze.FEATURES[t['key']][3] + ' on ' + PT_NAMES[c['b']].lower()) if t['diff'] > 0 else (analyze.FEATURES[t['key']][3] + ' on ' + PT_NAMES[c['a']].lower()),
                        'difference': f"{abs(t['diff']):.2f} {analyze.FEATURES[t['key']][2]}",
                        'hitter_read': None if not t.get('read') else f"{t['read'][0]:.0%} {PT_NAMES[c['b']].lower()} when cue shows vs {t['read'][1]:.0%} normally ({t['read'][2]:.0%} of pitches show the cue)",
                    } for t in c['features'] if t['grade'] != 'none'][:6],
                } for c in s['contrasts']],
            } for k, s in rep['situations'].items()
        },
    }
    resp = client.messages.create(
        model='claude-opus-5-5',
        max_tokens=16000,
        system=SYSTEM,
        output_config={'effort': 'medium', 'format': {'type': 'json_schema', 'schema': WRITEUP_SCHEMA}},
        messages=[{'role': 'user', 'content': json.dumps(compact)}],
    )
    if resp.stop_reason != 'end_turn':
        return None
    text = next((b.text for b in resp.content if b.type == 'text'), None)
    return json.loads(text) if text else None


# ---------------------------------------------------------------- storage

def ensure_tables(conn):
    with conn.cursor() as cur:
        cur.execute("""
          create table if not exists pro_tipping_reports (
            pitcher text primary key,
            throws text,
            model_version text not null,
            computed_at timestamptz not null default now(),
            n_pitches int not null default 0,
            score real,
            grade text,
            metrics jsonb,
            report jsonb not null
          )""")
        cur.execute("""
          create table if not exists pro_tipping_jobs (
            id bigserial primary key,
            pitcher text not null,
            status text not null default 'queued',
            requested_at timestamptz not null default now(),
            started_at timestamptz,
            finished_at timestamptz,
            progress int not null default 0,
            total int not null default 0,
            message text,
            requested_by text,
            priority int not null default 0
          )""")
        cur.execute("create unique index if not exists pro_tipping_jobs_active on pro_tipping_jobs (pitcher) where status in ('queued','running')")


def upload(files: list[Path], prefix: str) -> dict[str, str]:
    import boto3
    s3 = boto3.client('s3', endpoint_url=f"https://{data.env('R2_ACCOUNT_ID')}.r2.cloudflarestorage.com",
                      aws_access_key_id=data.env('R2_ACCESS_KEY_ID'), aws_secret_access_key=data.env('R2_SECRET_ACCESS_KEY'),
                      region_name='auto')
    bucket = data.env('R2_BUCKET_NAME') if _has('R2_BUCKET_NAME') else 'pcu'
    out = {}
    for f in files:
        key = f'{prefix}/{f.name}'
        s3.upload_file(str(f), bucket, key, ExtraArgs={'ContentType': 'image/jpeg', 'CacheControl': 'public, max-age=86400'})
        out[f.name] = key
    return out


def _has(name):
    try:
        data.env(name); return True
    except KeyError:
        return False


def build(cache: Path, do_upload=True, do_ai=True, log=print, pitcher: str | None = None) -> dict:
    rep = analyze.analyze(cache / 'features.jsonl')
    rep['pitcher'] = pitcher or rep['pitcher']
    rows = analyze.load(cache / 'features.jsonl')
    rows_by_sit = analyze.situations(rows)
    still_dir = cache / 'stills'
    still_dir.mkdir(exist_ok=True)
    for f in still_dir.glob('*.jpg'):
        f.unlink()

    best = None
    for sname, s in rep['situations'].items():
        sub = rows_by_sit[sname]
        s['stretch_share'] = float(np.mean([bool(r.get('stretch')) for r in sub])) if sub else None
        for c in s['contrasts']:
            c['tip_score'] = tip_score(c)
            c['tip_grade'] = letter(c['tip_score'])
            # headline grade: the most readable situation for fastball vs. everything
            # else. The score already subtracts its uncertainty, so a small lucky
            # split can't win; splits under 40 pitches a side are left out.
            if c['b'] == 'NF' and min(c['n_a'], c['n_b']) >= 40 and (best is None or c['tip_score'] > best['tip_score']):
                best = {**{k: c[k] for k in ('a', 'b', 'tip_score', 'tip_grade', 'auc_gain')}, 'situation': sname}
            shown = 0
            for t in c['features']:
                t['label'], t['phase'], t['unit'], t['higher_means'] = analyze.FEATURES[t['key']]
                t['images'] = []
                if t['grade'] in ('major', 'moderate', 'minor') and shown < 4:
                    tag = f"{sname}-{c['a']}-{c['b']}-{t['key']}".replace('_', '-').lower()
                    t['images'] = make_stills(cache, rows_by_sit[sname], t['key'], c['a'], c['b'], still_dir, tag)
                    shown += 1
    rep['overall'] = best or {'tip_score': 0, 'tip_grade': 'F', 'situation': 'all'}
    rep['situation_labels'] = {k: SIT_LABELS[k] for k in rep['situations']}
    rep['model_version'] = MODEL_VERSION
    rep['computed_at'] = datetime.now(timezone.utc).isoformat()

    conn = data.connect()
    ensure_tables(conn)
    with conn.cursor() as cur:
        # game_pk is a bigint: compare as numbers so the index is used
        cur.execute('select distinct game_pk::text, away_team from pro_pitch_events where game_pk = any(%s)',
                    ([int(g) for g in {r['game_pk'] for r in rows}],))
        opponents = dict(cur.fetchall())
    rep['timeline'] = trend.build(rows, rep, opponents)
    with conn.cursor() as cur:
        cur.execute('select metrics from pro_tipping_reports where model_version=%s and pitcher<>%s and metrics is not null',
                    (MODEL_VERSION, rep['pitcher']))
        league = [r[0] for r in cur.fetchall()]
    rep = with_league(rep, league)

    if do_upload:
        prefix = f"pitch-tipping/{MODEL_VERSION}/{re.sub(r'[^a-z0-9]+', '-', rep['pitcher'].lower())}"
        keys = upload(sorted(still_dir.glob('*.jpg')), prefix)
        for s in rep['situations'].values():
            for c in s['contrasts']:
                for t in c['features']:
                    for im in t['images']:
                        im['key'] = keys.get(im['file'])
    if do_ai:
        try:
            rep['writeup'] = ai_writeup(rep)
        except Exception as e:  # noqa: BLE001 - a failed write-up shouldn't lose the report
            log(f'AI write-up failed: {e}')
            rep['writeup'] = None

    with conn.cursor() as cur:
        cur.execute("""
          insert into pro_tipping_reports (pitcher, throws, model_version, computed_at, n_pitches, score, grade, metrics, report)
          values (%s,%s,%s,now(),%s,%s,%s,%s,%s)
          on conflict (pitcher) do update set throws=excluded.throws, model_version=excluded.model_version,
            computed_at=now(), n_pitches=excluded.n_pitches, score=excluded.score, grade=excluded.grade,
            metrics=excluded.metrics, report=excluded.report""",
                    (rep['pitcher'], rep['throws'], MODEL_VERSION, rep['n_pitches'], rep['overall']['tip_score'],
                     rep['overall']['tip_grade'], json.dumps(summary_metrics(rep)), json.dumps(rep, default=float)))
    return rep


def regrade_stored(do_ai=True, log=print):
    """Recompute grades (and optionally the write-up) for every stored report
    from its saved numbers, e.g. after a grading change."""
    conn = data.connect()
    with conn.cursor() as cur:
        cur.execute('select pitcher, report from pro_tipping_reports')
        rows = cur.fetchall()
    for name, rep in rows:
        best = None
        for sname, s in rep['situations'].items():
            for c in s['contrasts']:
                c['tip_score'] = tip_score(c)
                c['tip_grade'] = letter(c['tip_score'])
                if c['b'] == 'NF' and min(c['n_a'], c['n_b']) >= 40 and (best is None or c['tip_score'] > best['tip_score']):
                    best = {**{k: c[k] for k in ('a', 'b', 'tip_score', 'tip_grade', 'auc_gain')}, 'situation': sname}
        rep['overall'] = best or {'tip_score': 0, 'tip_grade': 'F', 'situation': 'all'}
        if do_ai:
            rep['writeup'] = ai_writeup(rep) or rep.get('writeup')
        with conn.cursor() as cur:
            cur.execute('update pro_tipping_reports set score=%s, grade=%s, report=%s where pitcher=%s',
                        (rep['overall']['tip_score'], rep['overall']['tip_grade'], json.dumps(rep, default=float), name))
        log(f"{name}: {rep['overall']['tip_grade']} ({rep['overall']['tip_score']:.0f})")


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['--regrade-stored']:
        regrade_stored()
        raise SystemExit
    ap = argparse.ArgumentParser()
    ap.add_argument('cache')
    ap.add_argument('--no-upload', action='store_true')
    ap.add_argument('--no-ai', action='store_true')
    ap.add_argument('--pitcher')
    a = ap.parse_args()
    r = build(Path(a.cache), not a.no_upload, not a.no_ai, pitcher=a.pitcher)
    print(json.dumps({'overall': r['overall'], 'writeup': r.get('writeup')}, indent=2))
