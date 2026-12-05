"""Track one pitcher's home-park pitches from video (tipping + biomechanics inputs).

    .venv/bin/python run_pitcher.py "Trevor Rogers" [--limit 600] [--out cache]

Results land in <out>/<slug>/: features.jsonl (one line per pitch) and
crops/<play_id>.npz (small images). Already-processed pitches are skipped,
so the run can be stopped and resumed.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import data
import extract

HERE = Path(__file__).resolve().parent


def slugify(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')


def choose(pitches: list[dict], limit: int) -> list[dict]:
    """Balance the sample across pitch groups so rarer groups still get enough
    pitches, newest season first."""
    by = {}
    for p in pitches:
        g = data.pitch_group(p['taggedpitchtype'])
        if g:
            by.setdefault(g, []).append(p)
    rnd = random.Random(7)
    if sum(len(v) for v in by.values()) <= limit:
        out = [p for v in by.values() for p in v]
        rnd.shuffle(out)
        return out
    share = {g: max(limit // (len(by) * 2), int(limit * len(v) / sum(len(x) for x in by.values()))) for g, v in by.items()}
    out = []
    for g, v in by.items():
        v = sorted(v, key=lambda p: (p['season'], rnd.random()), reverse=True)
        out += v[: share[g]]
    rnd.shuffle(out)  # mixed order, so a partial run is still balanced
    return out


NEW_GAMES_CAP = 400   # most pitches to add in one update (a few starts' worth)


def plan(conn, pitcher: str, limit: int, saved: list[dict]) -> list[dict]:
    """Which pitches still need tracking. First time: a balanced sample of up
    to `limit`. After that: every home pitch from games newer than the newest
    tracked game (each pitch is tracked once, ever)."""
    home = data.home_pitches(conn, pitcher)
    done = {r['play_id'] for r in saved}
    if not saved:
        return choose(home, limit)
    last = max((r.get('game_date') or '') for r in saved)
    new = [p for p in home if (p['game_date'] or '') > last and p['play_id'] not in done]
    new.sort(key=lambda p: (p['game_date'], p['at_bat_index'] or 0, p['event_index'] or 0), reverse=True)
    new = new[:NEW_GAMES_CAP]
    # a first run that was cut short (cancelled shard, test limit) gets topped up to the full sample
    short = limit - len(saved) - len(new)
    if short > 0:
        taken = done | {p['play_id'] for p in new}
        new += [p for p in choose(home, limit) if p['play_id'] not in taken][:short]
    return new


def process(todo: list[dict], out: Path, log=print, on_pitch=None) -> int:
    """Track each pitch in `todo` from video. Writes out/features.jsonl (one row
    per pitch, ok or not) and out/crops/<play_id>.npz; on_pitch(row, npz_path)
    runs after each one (the Actions shard saves it to R2 right away)."""
    (out / 'crops').mkdir(parents=True, exist_ok=True)
    feat_path = out / 'features.jsonl'

    def lookup(p):
        c = data.connect()
        try:
            return p, *data.home_clip_url(c, p['play_id'])
        finally:
            c.close()

    ok = fail = 0
    t0 = time.time()
    with ThreadPoolExecutor(3) as pool, feat_path.open('a') as fh:
        for i, (p, url, feed) in enumerate(pool.map(lookup, todo)):
            # failed rows keep the game so later updates know it was covered
            rec = {'play_id': p['play_id'], 'game_pk': p['game_pk'], 'game_date': p['game_date'], 'ok': False}
            npz = None
            if url:
                try:
                    res = extract.process_clip(url, p['pitcherthrows'] or 'R')
                except Exception as e:  # noqa: BLE001 - one bad clip shouldn't stop the run
                    res = None
                    log(f'  error on pitch {i + 1}: {type(e).__name__}')
                if res:
                    try:
                        rs = data.runner_states(p['game_pk']).get(p['play_id'], {})
                    except Exception:  # noqa: BLE001
                        rs = {}
                    crops = res.pop('crops')
                    npz = out / 'crops' / f"{p['play_id']}.npz"
                    np.savez_compressed(npz,
                                        **{k: np.asarray(v) for k, v in crops.items()},
                                        kp=np.asarray(res.pop('kp'), np.float32),
                                        kp_score=np.asarray(res.pop('kp_score'), np.float16),
                                        kp60=np.asarray(res.pop('kp60'), np.float32),
                                        sc60=np.asarray(res.pop('sc60'), np.float16))
                    rec = {**{k: (float(v) if hasattr(v, 'is_integer') else v) for k, v in p.items()},
                           **rs, **res, 'feed': feed, 'ok': True}
                    for k in ('relheight', 'relside', 'extension', 'relspeed'):
                        rec[k] = None if p[k] is None else float(p[k])
            fh.write(json.dumps(rec, default=str) + '\n'); fh.flush()
            if on_pitch:
                on_pitch(json.loads(json.dumps(rec, default=str)), npz)
            ok += rec['ok']; fail += not rec['ok']
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                el = time.time() - t0
                log(f'  {i + 1}/{len(todo)}  ok={ok} fail={fail}  {el / (i + 1):.1f}s/pitch')
    return ok


def run(pitcher: str, limit: int, out_root: Path, log=print) -> Path:
    """Local run (no R2): track a pitcher into out_root/<slug>, resuming."""
    out = out_root / slugify(pitcher)
    feat_path = out / 'features.jsonl'
    saved = [json.loads(line) for line in feat_path.read_text().splitlines()] if feat_path.exists() else []
    todo = plan(data.connect(), pitcher, limit, saved)
    log(f'{len(saved)} saved, {len(todo)} to process')
    if todo:
        process(todo, out, log)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('pitcher')
    ap.add_argument('--limit', type=int, default=600)
    ap.add_argument('--out', default=str(HERE / 'cache'))
    a = ap.parse_args()
    run(a.pitcher, a.limit, Path(a.out), log=lambda m: print(m, flush=True))
