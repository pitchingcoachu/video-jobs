"""Database access, Savant clip lookup and MLB runner state for the tipping worker."""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

import psycopg
import requests

HERE = Path(__file__).resolve().parent
# local runs: settings from this repo's .env.local, or the dashboard checkout next to it
ENV_FILES = [HERE / '.env.local', HERE.parent / 'pcudashboard' / '.env.local']
UA = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36'
CLIP_RE = re.compile(r'https://sporty-clips\.mlb\.com/(?:[A-Za-z0-9_=-]|&#x3D;|&#61;)+\.mp4')

FASTBALLS = {'Fastball', 'FourSeamFastBall', 'Four-Seam', 'Sinker', 'TwoSeamFastBall', 'Cutter'}
BREAKING = {'Slider', 'Curveball', 'Sweeper', 'Knuckle Curve', 'KnuckleCurve', 'Slurve', 'Slow Curve'}
OFFSPEED = {'ChangeUp', 'Changeup', 'Splitter', 'Forkball', 'Screwball'}


def pitch_group(pt: str | None) -> str | None:
    if not pt:
        return None
    if pt in FASTBALLS:
        return 'FB'
    if pt in BREAKING:
        return 'BR'
    if pt in OFFSPEED:
        return 'OS'
    return None


def env(name: str) -> str:
    v = os.environ.get(name)
    if v:
        return v
    for f in ENV_FILES:
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if line.startswith(name + '='):
                return line.split('=', 1)[1].strip().strip('"').strip("'")
    raise KeyError(name)


def connect():
    return psycopg.connect(env('DATABASE_URL'), autocommit=True)


def recent_seasons() -> list[str]:
    """This year and last (in the offseason the new year simply has no games yet)."""
    import datetime
    y = datetime.date.today().year
    return [str(y), str(y - 1)]


def home_pitches(conn, pitcher: str, seasons=None) -> list[dict]:
    """MLB regular-season pitches thrown in the pitcher's home park. Matches
    on the normalized name first so the per-pitcher index is used (a plain
    pitcher = name scan takes minutes under load), then on the exact name."""
    q = """
      select pitcher, play_id, game_pk::text, game_date::date::text, season, at_bat_index, event_index,
             balls, strikes, outs, inning, batterside, pitcherthrows, taggedpitchtype, pitcherteam,
             relheight, relside, extension, relspeed
        from pro_pitch_events
       where school_code = 'PRO'
         and regexp_replace(lower(coalesce(nullif(trim(both from pitcher), ''), '')), '[^a-z0-9]', '', 'g') = %s
         and pitcher = %s and sport_id = 1 and season = any(%s) and home_team = pitcherteam
         and play_id is not null and coalesce(game_type, 'R') = 'R'
       order by game_date desc, at_bat_index, event_index
    """
    norm = re.sub(r'[^a-z0-9]', '', pitcher.strip().lower())
    with conn.cursor(row_factory=psycopg.rows.dict_row) as cur:
        cur.execute(q, (norm, pitcher, list(seasons or recent_seasons())))
        return cur.fetchall()


_session = requests.Session()
_session.headers.update({'User-Agent': UA, 'Referer': 'https://baseballsavant.mlb.com/',
                         'Accept': 'text/html,application/xhtml+xml'})


def _savant_clip(play_id: str, video_type: str) -> str | None:
    """Clip URL, '' when Savant has no clip of that type, None on a network failure."""
    q = '' if video_type == 'DEFAULT' else f'&videoType={video_type}'
    for attempt in range(3):
        try:
            r = _session.get(f'https://baseballsavant.mlb.com/sporty-videos?playId={play_id}{q}', timeout=10)
            if r.status_code == 200:
                m = CLIP_RE.search(r.text)
                return m.group(0).replace('&#x3D;', '=').replace('&#61;', '=') if m else ''
        except requests.RequestException:
            pass
        time.sleep(1.5 * (attempt + 1))
    return None


def home_clip_url(conn, play_id: str) -> tuple[str, str]:
    """(url, feed). The home team's feed keeps one camera per park; national
    broadcasts only have Savant's default (network) feed, used as a fallback."""
    with conn.cursor() as cur:
        cur.execute('select home_url, network_url from mlb_savant_video_cache where play_id=%s', (play_id,))
        row = cur.fetchone()
    if row and row[0]:
        return row[0], 'HOME'
    if row and row[1]:
        return row[1], 'NETWORK'
    url = _savant_clip(play_id, 'HOME')
    if url:
        with conn.cursor() as cur:
            cur.execute("""insert into mlb_savant_video_cache (play_id, home_url) values (%s,%s)
                           on conflict (play_id) do update set home_url=excluded.home_url, fetched_at=now()""",
                        (play_id, url))
        return url, 'HOME'
    if url is None:
        return '', ''
    url = _savant_clip(play_id, 'DEFAULT')
    if url:
        with conn.cursor() as cur:
            cur.execute("""insert into mlb_savant_video_cache (play_id, network_url) values (%s,%s)
                           on conflict (play_id) do update set network_url=excluded.network_url, fetched_at=now()""",
                        (play_id, url))
        return url, 'NETWORK'
    return '', ''


_feed_cache: dict[str, dict] = {}


def runner_states(game_pk: str) -> dict[str, dict]:
    """play_id -> {'on1','on2','on3'} for the moment each pitch was thrown.

    Starts from the runners on base when each plate appearance began, then
    applies any runner movement (steals, wild pitches, pickoffs) that happened
    earlier in the same plate appearance.
    """
    if game_pk in _feed_cache:
        return _feed_cache[game_pk]
    r = requests.get(f'https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live', timeout=20,
                     headers={'User-Agent': 'pcu-pitch-tipping'})
    r.raise_for_status()
    plays = r.json()['liveData']['plays']['allPlays']
    out: dict[str, dict] = {}
    bases: dict[str, int] = {}
    half = None
    for play in plays:
        about = play['about']
        h = (about['inning'], about['halfInning'])
        if h != half:
            half = h
            bases = {}
        moves_by_idx: dict[int, list] = {}
        for rn in play.get('runners', []):
            moves_by_idx.setdefault(rn['details'].get('playIndex', 0), []).append(rn)
        cur = dict(bases)
        for idx, ev in enumerate(play.get('playEvents', [])):
            pid = ev.get('playId')
            if ev.get('isPitch') and pid:
                out[pid] = {'on1': '1B' in cur.values(), 'on2': '2B' in cur.values(), 'on3': '3B' in cur.values()}
            for rn in moves_by_idx.get(idx, []):
                rid = str(rn['details']['runner']['id'])
                end = rn['movement'].get('end')
                if rn['movement'].get('isOut') or end in (None, 'score'):
                    cur.pop(rid, None)
                else:
                    cur[rid] = end
        # state after the play
        bases = cur
    _feed_cache[game_pk] = out
    return out
