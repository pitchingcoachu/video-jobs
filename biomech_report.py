"""Pitcher-level biomechanics report for the PRO Biomechanics page.

Built from the same tracked pitches as the tipping report (features.jsonl +
crops/<play_id>.npz with the 60 fps keypoints). Steps:

  1. camera offset per game: where the catcher sits relative to the pitcher's
     line tells how far the center-field camera is off the mound-plate line;
     it is removed from side-to-side positions that also move toward home
     (stride direction, head drift),
  2. per-pitch measures are re-computed from the saved 60 fps tracks when
     biomech.BIO_VERSION changes, so a measurement fix needs no new tracking,
  3. summaries by delivery (windup / stretch), pitch type, pitch count
     (fatigue), game (trend), what moves his fastball velocity, and average
     movement curves around foot plant,
  4. one keypoint file per pitch to R2 so the page can draw the skeleton on
     any video, and a written summary from Claude.

    python biomech_report.py cache/trevor-rogers --pitcher "Trevor Rogers" [--no-upload] [--no-ai]
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import analyze
import biomech
import data

MODEL_VERSION = 'bio-v1'
FPS = 60

EVENT_LABELS = {
    'first_move': 'First move', 'lift_off': 'Front foot off', 'peak': 'Peak leg lift',
    'foot_plant': 'Foot plant', 'release': 'Release',
}

# key: (label, unit, group, explanation)
METRICS: dict[str, tuple[str, str, str, str]] = {}
for a, b in biomech.INTERVALS:
    METRICS[f't_{a}__{b}'] = (f'{EVENT_LABELS[a]} → {EVENT_LABELS[b].lower()}', 's', 'tempo',
                              f'Time from {EVENT_LABELS[a].lower()} to {EVENT_LABELS[b].lower()}.')
METRICS.update({
    't_load__foot_plant': ('Deepest back-leg bend → foot plant', 's', 'tempo', 'How long before foot plant the back knee is bent the most.'),
    'time_to_plate': ('Time to plate (est.)', 's', 'tempo', 'First move to the ball reaching the catcher: delivery time plus flight time from Statcast velocity and extension.'),
    'leg_lift_height': ('Leg-lift height', 'in', 'lower', 'Stride knee above the hips at the peak of the leg lift.'),
    'back_knee_peak': ('Back knee bend at peak leg lift', 'deg', 'lower', 'Knee bend of the back (drive) leg at the top of the leg lift. 0° = straight.'),
    'back_knee_max': ('Deepest back knee bend (load)', 'deg', 'lower', 'The most the back knee bends in the sit after the leg lift, as he starts down the mound.'),
    'stride_dir': ('Stride direction', 'in', 'lower', 'Where the front foot lands relative to the line from his back foot to home plate. + = toward his arm side (closed / crossfire), − = toward his glove side (open).'),
    'arm_up_t': ('Arm up (hand above elbow)', 'ms', 'arm', 'When the throwing hand gets above the elbow, relative to foot plant. Negative = before foot plant (on time); positive = after (late).'),
    'hand_over_elbow_fp': ('Hand above elbow at foot plant', 'in', 'arm', 'Throwing hand above (+) or below (−) the elbow when the front foot lands.'),
    'er_fp': ('Forearm angle at foot plant (≈ shoulder ER)', 'deg', 'arm', 'When the hand is already above the elbow at foot plant: 90° = forearm straight up, more = laid back toward second base, less = tipped toward the target. Close to shoulder external rotation because his upper arm points back at the camera then; an estimate.'),
    'elbow_height_fp': ('Elbow height at foot plant', 'in', 'arm', 'Throwing elbow above (+) or below (−) the throwing shoulder at foot plant.'),
    'arm_slot': ('Arm slot at release', 'deg', 'arm', 'Shoulder-to-hand angle at release seen from behind: 0° = sidearm, 90° = straight over the top.'),
    'trunk_tilt_rel': ('Trunk tilt at release', 'deg', 'trunk', 'Side bend toward the glove side at release (+). Negative = leaning to the arm side.'),
    'trunk_fwd_rel': ('Forward trunk bend at release (est.)', 'deg', 'trunk', 'Estimated from how much shorter his torso looks at release than at the set.'),
    'glove_out_rel': ('Glove position at release', 'in', 'trunk', 'Glove hand out to the glove side of the chest (+ = farther out, flying open).'),
    'glove_height_rel': ('Glove height at release', 'in', 'trunk', 'Glove hand above (+) or below the shoulders at release.'),
    'head_drift': ('Head drift to glove side', 'in', 'trunk', 'Sideways head movement from the start of the leg lift to release, toward the glove side (+).'),
})
GROUPS = {'tempo': 'Tempo', 'lower': 'Lower half', 'arm': 'Arm', 'trunk': 'Trunk & glove'}
HEADLINE = ['t_lift_off__peak', 't_peak__foot_plant', 't_foot_plant__release', 't_lift_off__release',
            'back_knee_peak', 'back_knee_max', 'stride_dir', 'arm_up_t', 'er_fp', 'arm_slot', 'trunk_tilt_rel', 'time_to_plate']


# ---------------------------------------------------------------- per pitch

def load_rows(cache: Path, log=print) -> list[dict]:
    rows = analyze.load(cache / 'features.jsonl')  # adds delivery (windup/stretch)
    rows = [r for r in rows if r.get('bio')]
    redo = 0
    for r in rows:
        if r['bio'].get('v') == biomech.BIO_VERSION:
            continue
        f = cache / 'crops' / f"{r['play_id']}.npz"
        try:
            z = np.load(f)
            kp, sc = z['kp60'].astype(float), z['sc60'].astype(float)
        except Exception:  # noqa: BLE001
            continue
        old = r['bio'].get('cal') or {}
        new = biomech.measure(kp, sc, r.get('pitcherthrows') or 'R', r['events'], 2, FPS, old.get('catcher_x'))
        if new.get('cal', {}).get('plate_dx_in') is None and old.get('plate_dx_in') is not None:
            new.setdefault('cal', {})['plate_dx_in'] = old['plate_dx_in']
        r['bio'] = new
        redo += 1
    if redo:
        log(f'biomech: re-measured {redo} pitches from saved tracks')
    return rows


def camera_offsets(rows: list[dict]) -> tuple[dict, float | None]:
    """Per-game camera offset (degrees, + = plate appears toward his arm side)."""
    by_game = defaultdict(list)
    for r in rows:
        dx = (r['bio'].get('cal') or {}).get('plate_dx_in')
        if dx is not None and abs(dx) < 150:
            by_game[r['game_pk']].append(dx)
    every = [v for vs in by_game.values() for v in vs]
    overall = float(np.median(every)) if len(every) >= 3 else None
    out = {}
    for g in {r['game_pk'] for r in rows}:
        vs = by_game.get(g, [])
        dx = float(np.median(vs)) if len(vs) >= 2 else overall
        out[g] = None if dx is None else dx
    return out, overall


def angle_deg(dx_in: float | None) -> float:
    if dx_in is None:
        return 0.0
    return math.degrees(math.asin(max(-1.0, min(1.0, dx_in / 12 / biomech.PLATE_FT))))


def derive(rows: list[dict]) -> tuple[list[dict], dict]:
    """Final per-pitch metrics with the camera offset removed."""
    offsets, overall = camera_offsets(rows)
    out = []
    for r in rows:
        b = r['bio']
        if not b.get('ok'):
            continue
        dx = offsets.get(r['game_pk'])
        ext = r.get('extension') or 6.2
        m = dict(b['m'])
        # the front foot and the head move toward home; with an off-center camera
        # part of that shows up as sideways movement on screen
        d_stride, d_head = 0.88 * ext, 0.8 * ext
        m['stride_dir'] = None if m.get('stride_raw') is None else m['stride_raw'] - (dx or 0.0) * d_stride / biomech.PLATE_FT
        m['head_drift'] = None if m.get('head_raw_rel') is None else -(m['head_raw_rel'] - (dx or 0.0) * d_head / biomech.PLATE_FT)
        # time to plate: delivery + flight (ball covers 60.5 ft - extension at ~92% of release speed)
        if r.get('delivery') == 'stretch' and m.get('t_first_move__release') is not None and r.get('relspeed'):
            m['time_to_plate'] = m['t_first_move__release'] + (60.5 - ext) / (r['relspeed'] * 1.4667 * 0.92)
        else:
            m['time_to_plate'] = None
        c = b['curves']
        curves = {k: np.array([np.nan if v is None else v for v in c[k]], float) for k in CURVE_KEYS}
        curves['lift'] = curves['lift'] * biomech.TORSO_IN
        out.append({**r, 'm': {k: (None if v is None or not np.isfinite(v) else float(v)) for k, v in m.items() if k in METRICS},
                    'curves': curves, 'theta': angle_deg(dx)})
    cal = {'offsets': {g: (None if v is None else round(angle_deg(v), 2)) for g, v in offsets.items()},
           'overall_offset': None if overall is None else round(angle_deg(overall), 2)}
    return out, cal


CURVE_KEYS = ('bk', 'lift', 'hand', 'tilt', 'slot')


# ---------------------------------------------------------------- summaries

def describe(vals: list[float]) -> dict | None:
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], float)
    if len(v) < 5:
        return None
    return {'n': int(len(v)), 'mean': float(v.mean()), 'median': float(np.median(v)), 'sd': float(v.std(ddof=1)),
            'p10': float(np.percentile(v, 10)), 'p90': float(np.percentile(v, 90))}


def summarize(rows: list[dict]) -> dict:
    return {k: s for k in METRICS if (s := describe([r['m'].get(k) for r in rows])) is not None}


def centered(rows: list[dict], key: str, by=('game_pk', 'delivery')) -> list[float | None]:
    cells = defaultdict(list)
    for r in rows:
        v = r['m'].get(key) if key in METRICS else r.get(key)
        if v is not None:
            cells[tuple(r.get(b) for b in by)].append(v)
    means = {c: float(np.mean(v)) for c, v in cells.items() if len(v) >= 3}
    out = []
    for r in rows:
        v = r['m'].get(key) if key in METRICS else r.get(key)
        c = tuple(r.get(b) for b in by)
        out.append(None if v is None or c not in means else v - means[c])
    return out


def ols_t(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """slope, r, t for y ~ x."""
    x = x - x.mean(); y = y - y.mean()
    sxx = float(x @ x)
    if sxx <= 0 or len(x) < 8:
        return 0.0, 0.0, 0.0
    b = float(x @ y) / sxx
    r = float(x @ y) / math.sqrt(sxx * float(y @ y) or 1)
    resid = y - b * x
    se = math.sqrt(float(resid @ resid) / (len(x) - 2) / sxx) or 1e-9
    return b, r, b / se


PITCH_BUCKETS = [(1, 15), (16, 30), (31, 45), (46, 60), (61, 75), (76, 90), (91, 200)]


def fatigue(rows: list[dict]) -> dict:
    """How each measure drifts with his pitch count in a game (relative to his
    own average that game and delivery)."""
    out = {'buckets': [], 'trends': []}
    keys = [k for k in METRICS if k != 'time_to_plate'] + ['relspeed']
    cen = {k: centered(rows, k) for k in keys}
    pn = np.array([r.get('pitch_num') or 0 for r in rows], float)
    for lo, hi in PITCH_BUCKETS:
        idx = [i for i, p in enumerate(pn) if lo <= p <= hi]
        if len(idx) < 8:
            continue
        b = {'label': f'{lo}–{hi}' if hi < 200 else f'{lo}+', 'n': len(idx), 'values': {}}
        for k in keys:
            v = np.array([cen[k][i] for i in idx if cen[k][i] is not None], float)
            if len(v) >= 6:
                b['values'][k] = [float(v.mean()), float(v.std(ddof=1) / math.sqrt(len(v)))]
        out['buckets'].append(b)
    for k in keys:
        pairs = [(pn[i], cen[k][i]) for i in range(len(rows)) if cen[k][i] is not None and pn[i] > 0]
        if len(pairs) < 40:
            continue
        x, y = np.array(pairs, float).T
        slope, r, t = ols_t(x, y)
        out['trends'].append({'key': k, 'per_25': slope * 25, 't': t, 'n': len(pairs), 'flag': abs(t) >= 3})
    out['trends'].sort(key=lambda d: -abs(d['t']))
    return out


def velo_drivers(rows: list[dict]) -> list[dict]:
    """Within a game, which of his fastball mechanics go with more velocity."""
    fb_types = defaultdict(int)
    for r in rows:
        if data.pitch_group(r.get('taggedpitchtype')) == 'FB':
            fb_types[r['taggedpitchtype']] += 1
    if not fb_types:
        return []
    main = max(fb_types, key=fb_types.get)
    sub = [r for r in rows if r.get('taggedpitchtype') == main and r.get('relspeed')]
    if len(sub) < 40:
        return []
    vel = centered(sub, 'relspeed')
    out = []
    for k in METRICS:
        if k == 'time_to_plate':
            continue
        cen = centered(sub, k)
        pairs = [(cen[i], vel[i]) for i in range(len(sub)) if cen[i] is not None and vel[i] is not None]
        if len(pairs) < 40:
            continue
        x, y = np.array(pairs, float).T
        sd = float(x.std(ddof=1))
        if sd <= 0:
            continue
        slope, r, t = ols_t(x, y)
        out.append({'key': k, 'pitch': main, 'r': r, 't': t, 'n': len(pairs), 'mph_per_sd': slope * sd, 'sd': sd})
    out.sort(key=lambda d: -abs(d['t']))
    return out[:10]


def by_pitch_type(rows: list[dict]) -> dict:
    """Mechanics by pitch group, relative to his fastball (within game)."""
    out = {}
    for k in METRICS:
        cen = centered(rows, k)
        g = defaultdict(list)
        for r, v in zip(rows, cen):
            grp = data.pitch_group(r.get('taggedpitchtype'))
            if v is not None and grp:
                g[grp].append(v)
        if len(g.get('FB', [])) < 15:
            continue
        fb = np.array(g['FB'])
        entry = {}
        for grp in ('BR', 'OS'):
            if len(g.get(grp, [])) < 15:
                continue
            o = np.array(g[grp])
            sd = math.sqrt((fb.var(ddof=1) + o.var(ddof=1)) / 2) or 1e-9
            entry[grp] = {'diff': float(o.mean() - fb.mean()), 'd': float((o.mean() - fb.mean()) / sd), 'n': len(o)}
        if entry:
            out[k] = {**entry, 'n_fb': len(fb)}
    return out


def game_log(rows: list[dict], opponents: dict) -> list[dict]:
    games = defaultdict(list)
    for r in rows:
        games[r['game_pk']].append(r)
    out = []
    for g, rs in games.items():
        entry = {'game_pk': g, 'date': rs[0]['game_date'], 'season': str(rs[0].get('season')), 'opponent': opponents.get(g, ''),
                 'n': len(rs), 'velo': float(np.mean([r['relspeed'] for r in rs if r.get('relspeed')] or [np.nan])),
                 'by': {}}
        for dl in ('windup', 'stretch'):
            sub = [r for r in rs if r.get('delivery') == dl]
            if len(sub) < 3:
                continue
            entry['by'][dl] = {'n': len(sub), **{k: float(np.mean(v)) for k in METRICS
                                                 if len(v := [r['m'][k] for r in sub if r['m'].get(k) is not None]) >= 3}}
        out.append(entry)
    out.sort(key=lambda e: e['date'])
    for e in out:
        if not np.isfinite(e['velo']):
            e['velo'] = None
    return out


def mean_curves(rows: list[dict]) -> dict:
    ks = list(range(-biomech.CURVE_PRE, biomech.CURVE_POST + 1, 2))
    idx = [k + biomech.CURVE_PRE for k in ks]
    out = {'t_ms': [round(k / FPS * 1000) for k in ks], 'by': {}}
    for dl in ('windup', 'stretch'):
        sub = [r for r in rows if r.get('delivery') == dl]
        if len(sub) < 10:
            continue
        entry = {}
        for name in CURVE_KEYS:
            M = np.array([r['curves'][name] for r in sub], float)[:, idx]
            with np.errstate(all='ignore'):
                mu = np.nanmedian(M, axis=0)
                q1, q3 = np.nanpercentile(M, 25, axis=0), np.nanpercentile(M, 75, axis=0)
            entry[name] = [[None if not np.isfinite(a) else round(float(a), 1) for a in arr] for arr in (mu, q1, q3)]
        # phase marks relative to foot plant (median seconds)
        marks = {}
        for e in ('first_move', 'lift_off', 'peak', 'release'):
            v = [(r['bio']['ev'][e] - r['bio']['ev']['foot_plant']) / FPS * 1000 for r in sub if r['bio']['ev'].get(e) is not None]
            if len(v) >= 5:
                marks[e] = round(float(np.median(v)))
        entry['marks'] = marks
        entry['n'] = len(sub)
        out['by'][dl] = entry
    return out


def pitch_numbers(conn, pitcher: str) -> dict[str, int]:
    pn = {}
    count = defaultdict(int)
    # home_pitches sorts newest game first; order inside each game by at-bat/event
    rows = sorted(data.home_pitches(conn, pitcher), key=lambda p: (p['game_pk'], p['at_bat_index'] or 0, p['event_index'] or 0))
    for p in rows:
        count[p['game_pk']] += 1
        pn[p['play_id']] = count[p['game_pk']]
    return pn


def statcast_arm_angles(pitcher: str, seasons: list[str]) -> dict:
    """Statcast's arm angle (Baseball Savant leaderboard), for comparison."""
    parts = pitcher.split(' ', 1)
    want = f'{parts[1]}, {parts[0]}' if len(parts) == 2 else pitcher
    out = {}
    for yr in seasons:
        try:
            r = data._session.get('https://baseballsavant.mlb.com/leaderboard/pitcher-arm-angles', params={
                'batSide': '', 'dateStart': '', 'dateEnd': '', 'gameType': 'R', 'groupBy': '', 'min': '1',
                'minGroupPitches': '1', 'perspective': 'back', 'pitchHand': '', 'pitchType': '', 'season': yr,
                'size': 'small', 'sort': 'ascending', 'team': '', 'csv': 'true'}, timeout=20)
            if r.status_code != 200:
                continue
            for row in csv.DictReader(io.StringIO(r.text.lstrip('﻿'))):
                if (row.get('pitcher_name') or '').strip().lower() == want.lower() and row.get('ball_angle'):
                    out[yr] = float(row['ball_angle'])
        except Exception:  # noqa: BLE001 - optional context
            continue
    return out


def summary_metrics(rep: dict) -> dict:
    """Small per-delivery summary stored in its own column for league percentiles."""
    out = {}
    for dl, s in rep['summary'].items():
        out[dl] = {k: {'mean': v['mean'], 'sd': v['sd'], 'n': v['n']} for k, v in s.items()}
    return out


def league_percentiles(rep: dict, league: list[dict]) -> dict:
    """For each delivery and metric: percentile of his mean, and of his
    consistency (lower spread = higher percentile)."""
    out = {}
    for dl, s in rep['summary'].items():
        out[dl] = {}
        for k, v in s.items():
            means = [L[dl][k]['mean'] for L in league if dl in L and k in L[dl] and L[dl][k]['n'] >= 10]
            sds = [L[dl][k]['sd'] for L in league if dl in L and k in L[dl] and L[dl][k]['n'] >= 10]
            if len(means) < 10:
                continue
            out[dl][k] = {'mean_pct': float(np.mean(np.array(means) < v['mean']) * 100),
                          'consistency_pct': float(np.mean(np.array(sds) > v['sd']) * 100), 'n': len(means)}
    return out


# ---------------------------------------------------------------- AI

WRITEUP_SCHEMA = {
    'type': 'object',
    'properties': {
        'headline': {'type': 'string'},
        'summary': {'type': 'string'},
        'strengths': {'type': 'array', 'items': {'type': 'object', 'properties': {'title': {'type': 'string'}, 'detail': {'type': 'string'}},
                                                  'required': ['title', 'detail'], 'additionalProperties': False}},
        'watch': {'type': 'array', 'items': {'type': 'object', 'properties': {'title': {'type': 'string'}, 'detail': {'type': 'string'}},
                                              'required': ['title', 'detail'], 'additionalProperties': False}},
        'fatigue': {'type': 'string'},
        'caveats': {'type': 'string'},
    },
    'required': ['headline', 'summary', 'strengths', 'watch', 'fatigue', 'caveats'],
    'additionalProperties': False,
}

SYSTEM = """You are a pitching biomechanist writing a short delivery report on an MLB pitcher for
pro coaches and front-office staff. The numbers come from pose tracking on the home-team center-field
broadcast camera (behind the pitcher, 60 fps). Percentiles compare him to other MLB pitchers measured
the same way. Be specific and use the numbers; explain what each one means in plain baseball terms.
Strengths and watch items: 2-4 each, each tied to a measurement. Only call something a strength or a
concern when the percentile or the fatigue/velocity data supports it; otherwise describe it neutrally.
Never make injury predictions or medical claims. Forward trunk bend and the forearm angle at foot plant
are estimates from one camera, and hip/shoulder rotation and separation can't be measured from center field:
say so once in caveats, along with the fact that anything moving toward home plate is hard to see from there. Windup and stretch are separate deliveries; say which
one a number comes from when it matters. Plain text only, no markdown."""


def ai_writeup(rep: dict) -> dict | None:
    try:
        import anthropic
    except ImportError:
        return None
    client = anthropic.Anthropic(api_key=data.env('ANTHROPIC_API_KEY'))

    def fmt(k, v):
        unit = METRICS[k][1]
        return f'{v:.2f} s' if unit == 's' else f'{v:.0f} ms' if unit == 'ms' else f'{v:.1f} {unit}'
    compact = {
        'pitcher': rep['pitcher'], 'throws': rep['throws'], 'pitches': rep['n_pitches'], 'games': rep['games'],
        'deliveries': {dl: {
            'pitches': rep['counts'].get(dl, 0),
            'measures': {METRICS[k][0]: {
                'median': fmt(k, s['median']), 'typical_range': f"{fmt(k, s['p10'])} to {fmt(k, s['p90'])}",
                'mlb_percentile': None if k not in rep.get('league', {}).get(dl, {}) else round(rep['league'][dl][k]['mean_pct']),
                'consistency_percentile': None if k not in rep.get('league', {}).get(dl, {}) else round(rep['league'][dl][k]['consistency_pct']),
                'what_it_is': METRICS[k][3],
            } for k, s in rep['summary'][dl].items()},
        } for dl in rep['summary'] if dl != 'all'},
        'statcast_arm_angle': rep.get('statcast_arm_angle'),
        'fatigue_trends_per_25_pitches': [
            {'measure': METRICS[t['key']][0] if t['key'] in METRICS else 'Velocity (mph)',
             'change': round(t['per_25'], 2), 'strength_t': round(t['t'], 1)} for t in rep['fatigue']['trends'][:8]],
        'velocity_links_within_games': [
            {'measure': METRICS[v['key']][0], 'pitch': v['pitch'], 'mph_per_1sd': round(v['mph_per_sd'], 2), 'r': round(v['r'], 2), 't': round(v['t'], 1)}
            for v in rep['velo'][:6]],
        'by_pitch_type_vs_fastball': {
            METRICS[k][0]: {g: f"{fmt(k, e[g]['diff'])} (effect {e[g]['d']:.2f})" for g in ('BR', 'OS') if g in e}
            for k, e in list(rep['pitch_types'].items())[:30] if any(abs(e[g]['d']) >= 0.4 for g in ('BR', 'OS') if g in e)},
    }
    resp = client.messages.create(
        model='claude-opus-5-5',
        max_tokens=16000,
        system=SYSTEM,
        output_config={'effort': 'medium', 'format': {'type': 'json_schema', 'schema': WRITEUP_SCHEMA}},
        messages=[{'role': 'user', 'content': json.dumps(compact, default=float)}],
    )
    if resp.stop_reason != 'end_turn':
        return None
    text = next((b.text for b in resp.content if b.type == 'text'), None)
    return json.loads(text) if text else None


# ---------------------------------------------------------------- storage

def ensure_tables(conn):
    with conn.cursor() as cur:
        cur.execute("""
          create table if not exists pro_biomech_reports (
            pitcher text primary key,
            throws text,
            model_version text not null,
            computed_at timestamptz not null default now(),
            n_pitches int not null default 0,
            metrics jsonb,
            report jsonb not null
          )""")


def track_payload(r: dict, npz: Path, cal: dict, throws: str) -> dict | None:
    """The 60 fps skeleton for one pitch, for drawing over the broadcast clip."""
    try:
        z = np.load(npz)
        kp, sc = z['kp60'], z['sc60']
    except Exception:  # noqa: BLE001
        return None
    return {
        'fps': FPS, 'start': int(r.get('start60') or 0), 'w': 1280, 'h': 720, 'throws': throws, 'feed': r.get('feed'),
        'kp': np.round(kp.reshape(len(kp), -1)).astype(int).tolist(),
        'c': [''.join(str(int(min(9, max(0, round(float(s) * 9))))) for s in row) for row in sc],
        'ev': r['bio'].get('ev'),
        'cal': {'torso_px': (r['bio'].get('cal') or {}).get('torso_px'), 'theta': r.get('theta', 0.0)},
    }


def upload_tracks(items: list[tuple[str, dict]], prefix: str, log=print) -> int:
    import boto3
    s3 = boto3.client('s3', endpoint_url=f"https://{data.env('R2_ACCOUNT_ID')}.r2.cloudflarestorage.com",
                      aws_access_key_id=data.env('R2_ACCESS_KEY_ID'), aws_secret_access_key=data.env('R2_SECRET_ACCESS_KEY'),
                      region_name='auto')
    try:
        bucket = data.env('R2_BUCKET_NAME')
    except KeyError:
        bucket = 'pcu'

    def put(item):
        pid, payload = item
        s3.put_object(Bucket=bucket, Key=f'{prefix}/{pid}.json', Body=json.dumps(payload, separators=(',', ':')).encode(),
                      ContentType='application/json', CacheControl='private, max-age=86400')
        return 1
    with ThreadPoolExecutor(16) as pool:
        n = sum(pool.map(put, items))
    log(f'uploaded {n} skeleton tracks')
    return n


def slug(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')


def build(cache: Path, pitcher: str, do_upload=True, do_ai=True, log=print, save=True) -> dict | None:
    rows = load_rows(cache, log)
    if not rows:
        log('biomech: no rows with biomechanics (old tracking run?)')
        return None
    conn = data.connect()
    ensure_tables(conn)
    pn = pitch_numbers(conn, pitcher)
    for r in rows:
        r['pitch_num'] = pn.get(r['play_id'])
    derived, cal = derive(rows)
    if len(derived) < 30:
        log(f'biomech: only {len(derived)} usable pitches')
        return None
    throws = 'L' if str(derived[0].get('pitcherthrows') or 'R').upper().startswith('L') else 'R'
    counts = defaultdict(int)
    for r in derived:
        counts[r.get('delivery') or 'unknown'] += 1
    summary = {'all': summarize(derived)}
    for dl in ('windup', 'stretch'):
        sub = [r for r in derived if r.get('delivery') == dl]
        if len(sub) >= 15:
            summary[dl] = summarize(sub)
    with conn.cursor() as cur:
        cur.execute('select distinct game_pk::text, away_team from pro_pitch_events where game_pk = any(%s)',
                    ([int(g) for g in {r['game_pk'] for r in derived}],))
        opponents = dict(cur.fetchall())
    seasons = sorted({str(r.get('season')) for r in derived if r.get('season')}, reverse=True)

    def pitch_row(r):
        return {
            'id': r['play_id'], 'g': r['game_pk'], 'd': r['game_date'], 'pt': r.get('taggedpitchtype'),
            'grp': data.pitch_group(r.get('taggedpitchtype')), 'inn': r.get('inning'), 'b': r.get('balls'), 's': r.get('strikes'),
            'pn': r.get('pitch_num'), 'v': r.get('relspeed'), 'dl': r.get('delivery'), 'feed': r.get('feed'),
            'on': ''.join(b for b, k in (('1', 'on1'), ('2', 'on2'), ('3', 'on3')) if r.get(k)),
            'm': {k: round(v, 3) for k, v in r['m'].items() if v is not None},
        }
    rep = {
        'pitcher': pitcher, 'throws': throws, 'model_version': MODEL_VERSION,
        'computed_at': datetime.now(timezone.utc).isoformat(),
        'n_pitches': len(derived), 'n_tracked': len(rows), 'games': len({r['game_pk'] for r in derived}), 'seasons': seasons,
        'counts': dict(counts),
        'metrics': {k: {'label': v[0], 'unit': v[1], 'group': v[2], 'about': v[3]} for k, v in METRICS.items()},
        'groups': GROUPS, 'events': EVENT_LABELS, 'headline': HEADLINE,
        'summary': summary,
        'pitch_types': by_pitch_type(derived),
        'fatigue': fatigue(derived),
        'velo': velo_drivers(derived),
        'games_log': game_log(derived, opponents),
        'curves': mean_curves(derived),
        'camera': {'overall_deg': cal['overall_offset'], 'by_game': cal['offsets']},
        'statcast_arm_angle': statcast_arm_angles(pitcher, seasons),
        'pitches': [pitch_row(r) for r in sorted(derived, key=lambda r: (r['game_date'], r.get('pitch_num') or 0))],
        'track_prefix': f'biomech/{MODEL_VERSION}/{slug(pitcher)}',
    }
    with conn.cursor() as cur:
        cur.execute('select metrics from pro_biomech_reports where model_version=%s and pitcher<>%s and metrics is not null',
                    (MODEL_VERSION, pitcher))
        league = [r[0] for r in cur.fetchall()]
    rep['league'] = league_percentiles(rep, league)
    rep['league_n'] = len(league)

    if do_upload:
        theta_by_id = {r['play_id']: r for r in derived}
        items = []
        for r in rows:
            d = theta_by_id.get(r['play_id'])
            if d is None:
                continue
            payload = track_payload(d, cache / 'crops' / f"{r['play_id']}.npz", cal, throws)
            if payload:
                items.append((r['play_id'], payload))
        upload_tracks(items, rep['track_prefix'], log)
    if do_ai:
        try:
            rep['writeup'] = ai_writeup(rep)
        except Exception as e:  # noqa: BLE001
            log(f'biomech AI write-up failed: {e}')
            rep['writeup'] = None

    if not save:
        (cache / 'biomech_report.json').write_text(json.dumps(rep, default=_json_default))
        log(f'biomech report written to {cache / "biomech_report.json"} (not saved)')
        return rep
    with conn.cursor() as cur:
        cur.execute("""
          insert into pro_biomech_reports (pitcher, throws, model_version, computed_at, n_pitches, metrics, report)
          values (%s,%s,%s,now(),%s,%s,%s)
          on conflict (pitcher) do update set throws=excluded.throws, model_version=excluded.model_version,
            computed_at=now(), n_pitches=excluded.n_pitches, metrics=excluded.metrics, report=excluded.report""",
                    (pitcher, throws, MODEL_VERSION, rep['n_pitches'], json.dumps(summary_metrics(rep)),
                     json.dumps(rep, default=_json_default)))
    log(f'biomech report saved: {rep["n_pitches"]} pitches')
    return rep


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return float(o)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cache')
    ap.add_argument('--pitcher', required=True)
    ap.add_argument('--no-upload', action='store_true')
    ap.add_argument('--no-ai', action='store_true')
    ap.add_argument('--dry', action='store_true', help='write biomech_report.json instead of saving')
    a = ap.parse_args()
    r = build(Path(a.cache), a.pitcher, not a.no_upload, not a.no_ai, save=not a.dry)
    if r:
        print(json.dumps({'n': r['n_pitches'], 'counts': r['counts'], 'writeup': r.get('writeup')}, indent=2, default=float))
