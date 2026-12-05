"""Entry points for the video-jobs GitHub Actions workflow.

    python actions.py claim                      -> claims queued jobs; writes the track/finish matrices to $GITHUB_OUTPUT
    python actions.py shard  --job ID --shard I --shards N
    python actions.py finish --job ID
    python actions.py fail   --job ID --message TEXT
    python actions.py enqueue --pitcher NAME [--priority 10]
    python actions.py queue-updates              -> queue every reported pitcher with new home games
    python actions.py seed-baseline --n 100      -> queue league-baseline pitchers
    python actions.py queue-league               -> queue every eligible pitcher without a current report (full pass)
    python actions.py queued                     -> count of queued jobs a dispatched run would take
    python actions.py refresh-pitchers           -> rebuild the dashboard's pitcher search list
    python actions.py seed-store --pitcher NAME --cache DIR   -> save an existing local cache to R2

Jobs live in pro_tipping_jobs (the dashboard inserts one when someone asks
for a report). Each pitch is tracked from video once and saved in R2
(store.py); a job only tracks what isn't saved yet, then rebuilds that
pitcher's pitch tipping and biomechanics reports from everything saved.

Only job numbers pass between GitHub jobs and appear in run titles. Pitcher
names are looked up from the database inside each step and masked in the logs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import biomech_report
import data
import report
import run_pitcher
import store

PITCHES_PER_REPORT = 600
BASELINE_PITCHES = 400
MIN_OK = 80
PITCHES_PER_SHARD = 75   # ~15 minutes of tracking on a GitHub runner
MAX_SHARDS = 8           # per workflow run (GitHub allows ~20 jobs at once per account)
MAX_JOBS = 10            # small jobs bundled into one run
WORK = Path('work')


def output(**kv):
    path = os.environ.get('GITHUB_OUTPUT')
    lines = [f'{k}={v}' for k, v in kv.items()]
    if path:
        with open(path, 'a') as fh:
            fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def mask(name: str):
    """Hide a pitcher's name (and its slug) everywhere in this job's log."""
    if not os.environ.get('GITHUB_ACTIONS'):
        return
    for v in {name, run_pitcher.slugify(name), json.dumps(name)[1:-1]}:
        if v:
            print(f'::add-mask::{v}', flush=True)


def job_row(conn, job_id: int) -> tuple[str, int]:
    with conn.cursor() as cur:
        cur.execute('select pitcher, priority from pro_tipping_jobs where id=%s', (job_id,))
        row = cur.fetchone()
    if not row:
        raise SystemExit(f'job {job_id} not found')
    mask(row[0])
    return row[0], row[1]


def limit_for(priority: int) -> int:
    if os.environ.get('VIDEO_JOBS_LIMIT'):  # local testing only
        return int(os.environ['VIDEO_JOBS_LIMIT'])
    return PITCHES_PER_REPORT if priority >= 0 else BASELINE_PITCHES


def plan_key(slug: str, job_id: int) -> str:
    return f'{store.base(slug)}/plan/{job_id}.json'


def claim(conn, min_priority: int):
    with conn.cursor() as cur:
        # a job left 'running' for hours belongs to a cancelled/crashed run
        cur.execute("update pro_tipping_jobs set status='queued' where status='running' and started_at < now() - interval '4 hours'")
    shards, jobs = [], []
    while len(jobs) < MAX_JOBS and len(shards) < MAX_SHARDS:
        with conn.cursor() as cur:
            cur.execute("""
              update pro_tipping_jobs set status='running', started_at=now(), progress=0, message='Checking saved video'
               where id = (select id from pro_tipping_jobs where status='queued' and priority >= %s
                            order by priority desc, id limit 1 for update skip locked)
              returning id, pitcher, priority""", (min_priority,))
            row = cur.fetchone()
        if not row:
            break
        job_id, name, priority = row
        mask(name)
        slug = run_pitcher.slugify(name)
        try:
            todo = run_pitcher.plan(conn, name, limit_for(priority), store.rows(slug))
        except Exception as e:  # noqa: BLE001 - a slow lookup shouldn't sink the whole run
            print(f'job {job_id}: planning failed ({type(e).__name__}); back in line', flush=True)
            with conn.cursor() as cur:
                cur.execute("update pro_tipping_jobs set status='queued', started_at=null, message=null where id=%s", (job_id,))
            break
        n = 0 if not todo else min(MAX_SHARDS, math.ceil(len(todo) / PITCHES_PER_SHARD))
        if jobs and len(shards) + n > MAX_SHARDS:
            with conn.cursor() as cur:  # doesn't fit in this run: back in line for the next one
                cur.execute("update pro_tipping_jobs set status='queued', started_at=null, message=null where id=%s", (job_id,))
            break
        store.put_bytes(plan_key(slug, job_id), json.dumps([p['play_id'] for p in todo]).encode(), 'application/json')
        with conn.cursor() as cur:
            cur.execute("update pro_tipping_jobs set total=%s, message=%s where id=%s",
                        (len(todo), 'Tracking pitches on video' if todo else 'Building reports', job_id))
        jobs.append(job_id)
        shards += [{'job': job_id, 'shard': i, 'shards': n} for i in range(n)]
        print(f'job {job_id}: {len(todo)} pitches to track in {n} shard(s)', flush=True)
    output(jobs=json.dumps(jobs), shards=json.dumps(shards),
           has_jobs=str(bool(jobs)).lower(), has_shards=str(bool(shards)).lower())


def shard(conn, job_id: int, i: int, n: int):
    name, _ = job_row(conn, job_id)
    slug = run_pitcher.slugify(name)
    ids = json.loads(store.get_text(plan_key(slug, job_id)) or '[]')[i::n]
    if not ids:
        print('nothing to track', flush=True)
        return
    wanted = set(ids)
    by_id = {p['play_id']: p for p in data.home_pitches(conn, name) if p['play_id'] in wanted}
    todo = [by_id[x] for x in ids if x in by_id]
    out = WORK / f'{slug}-shard{i}'
    shutil.rmtree(out, ignore_errors=True)
    part_key = f'{store.base(slug)}/parts/{job_id}-{i}.jsonl'
    saved_rows: list[str] = []
    state = {'last': 0}

    def on_pitch(row, npz):
        # save as we go, so a cancelled or timed-out shard keeps its work
        if npz is not None:
            store.put_file(f'{store.base(slug)}/npz/{npz.name}', npz)
        saved_rows.append(json.dumps(row))
        if len(saved_rows) % 10 == 0 or len(saved_rows) == len(todo):
            store.put_bytes(part_key, ('\n'.join(saved_rows) + '\n').encode(), 'application/x-ndjson')

    def log(msg: str):
        print(msg, flush=True)
        m = msg.strip()
        if '/' in m and 'ok=' in m:
            done = int(m.split('/')[0])
            with conn.cursor() as cur:  # shards add their own progress to the shared counter
                cur.execute('update pro_tipping_jobs set progress=progress+%s where id=%s', (done - state['last'], job_id))
            state['last'] = done

    print(f'tracking {len(todo)} pitches', flush=True)
    run_pitcher.process(todo, out, log=log, on_pitch=on_pitch)
    if saved_rows:
        store.put_bytes(part_key, ('\n'.join(saved_rows) + '\n').encode(), 'application/x-ndjson')


def finish(conn, job_id: int):
    name, _ = job_row(conn, job_id)
    slug = run_pitcher.slugify(name)
    cache = WORK / slug
    with conn.cursor() as cur:
        cur.execute("update pro_tipping_jobs set message='Building reports' where id=%s", (job_id,))
    rows = store.pull(slug, cache)
    ok = sum(1 for r in rows if r.get('ok'))
    if ok < MIN_OK:
        store.commit(slug, rows)
        set_status(conn, job_id, 'no_video', f'Only {ok} usable pitches on home video.')
        return
    report.build(cache, pitcher=name)
    with conn.cursor() as cur:
        cur.execute("update pro_tipping_jobs set message='Building biomechanics' where id=%s", (job_id,))
    try:  # a biomechanics failure shouldn't lose the tipping report
        rep = biomech_report.build(cache, name)
        bio_note = f", biomechanics on {rep['n_pitches']}" if rep else ', biomechanics unavailable'
    except Exception as e:  # noqa: BLE001
        print(f'biomechanics failed: {type(e).__name__}: {e}', flush=True)
        bio_note = ', biomechanics failed'
    store.commit(slug, rows)
    with conn.cursor() as cur:  # shards only log every 10 pitches; close the bar out
        cur.execute('update pro_tipping_jobs set progress=total where id=%s', (job_id,))
    set_status(conn, job_id, 'done', f'{ok} pitches analyzed{bio_note}')


def set_status(conn, job_id: int, status: str, message: str):
    with conn.cursor() as cur:
        cur.execute('update pro_tipping_jobs set status=%s, finished_at=now(), message=%s where id=%s',
                    (status, message[:500], job_id))


def queued(conn):
    with conn.cursor() as cur:
        cur.execute("select count(*) from pro_tipping_jobs where status='queued' and priority >= 0")
        print(cur.fetchone()[0])


def queue_league(conn):
    """Queue every pitcher on the search list who has no current biomechanics
    report (full 600-pitch sample), and lift old league-baseline jobs to match."""
    with conn.cursor() as cur:
        cur.execute("update pro_tipping_jobs set priority=0 where status='queued' and priority < 0")
        lifted = cur.rowcount
        cur.execute("""
          insert into pro_tipping_jobs (pitcher, priority, requested_by)
          select p.pitcher, 0, 'league' from pro_tipping_pitchers p
           where not exists (select 1 from pro_biomech_reports r where r.pitcher=p.pitcher and r.model_version=%s)
           order by p.home_pitches desc
          on conflict do nothing""", (biomech_report.MODEL_VERSION,))
        print(f'lifted {lifted} baseline jobs, queued {cur.rowcount} more')


def enqueue(conn, pitcher: str, priority: int):
    with conn.cursor() as cur:
        cur.execute("""insert into pro_tipping_jobs (pitcher, priority, requested_by) values (%s, %s, 'manual')
                       on conflict (pitcher) where status in ('queued','running')
                       do update set priority = greatest(pro_tipping_jobs.priority, excluded.priority)
                       returning id""", (pitcher, priority))
        print('job', cur.fetchone()[0])


def queue_updates(conn):
    """Queue every pitcher with a report whose home games go past his newest tracked game."""
    with conn.cursor() as cur:
        cur.execute("""
          with last as (
            select pitcher, max((g->>'date')) as last_game
              from pro_biomech_reports, jsonb_array_elements(report->'games_log') g group by pitcher)
          insert into pro_tipping_jobs (pitcher, priority, requested_by)
          select l.pitcher, 1, 'update' from last l
           where exists (select 1 from pro_pitch_events e
                          where e.sport_id = 1 and e.pitcher = l.pitcher and e.home_team = e.pitcherteam
                            and e.play_id is not null and e.game_date::date > l.last_game::date
                            and e.season = any(%s))
          on conflict do nothing""", (data.recent_seasons(),))
        print('queued', cur.rowcount, 'updates')


MIN_HOME_PITCHES = 150


def refresh_pitchers(conn):
    """Rebuild pro_tipping_pitchers: MLB pitchers with enough home-park pitches
    on video for a report. The dashboard search reads this table; the count
    itself scans millions of rows (minutes), too slow for a page request."""
    with conn.cursor() as cur:
        cur.execute("""
          create table if not exists pro_tipping_pitchers (
            pitcher text primary key, team text, throws text,
            home_pitches int not null default 0, refreshed_at timestamptz not null default now())""")
        cur.execute("""
          select pitcher, (array_agg(pitcherteam order by game_date desc))[1], max(pitcherthrows),
                 count(*) filter (where home_team = pitcherteam)
            from pro_pitch_events
           where sport_id = 1 and season = any(%s) and play_id is not null
           group by pitcher
          having count(*) filter (where home_team = pitcherteam) >= %s""", (data.recent_seasons(), MIN_HOME_PITCHES))
        rows = cur.fetchall()
    if not rows:
        print('refresh-pitchers: query returned nothing; keeping the old list')
        return
    with conn.transaction(), conn.cursor() as cur:
        cur.execute('delete from pro_tipping_pitchers')
        cur.executemany('insert into pro_tipping_pitchers (pitcher, team, throws, home_pitches) values (%s,%s,%s,%s)', rows)
    print(f'refresh-pitchers: {len(rows)} pitchers')


def seed_baseline(conn, n: int):
    """Queue the MLB pitchers with the most home pitches on video for the league baseline."""
    with conn.cursor() as cur:
        cur.execute("""
          insert into pro_tipping_jobs (pitcher, priority, requested_by)
          select pitcher, -1, 'baseline' from (
            select pitcher, home_pitches from pro_tipping_pitchers order by home_pitches desc limit %s) t
           where not exists (select 1 from pro_biomech_reports r where r.pitcher=t.pitcher and r.model_version=%s)
          on conflict do nothing""", (n, biomech_report.MODEL_VERSION))
        print('queued', cur.rowcount)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['claim', 'shard', 'finish', 'fail', 'enqueue', 'queue-updates', 'seed-baseline',
                                    'refresh-pitchers', 'seed-store', 'queued', 'queue-league'])
    ap.add_argument('--job', type=int)
    ap.add_argument('--pitcher', default='')
    ap.add_argument('--priority', type=int, default=10)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--message', default='Run failed')
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--min-priority', type=int, default=0)
    ap.add_argument('--cache', default='')
    a = ap.parse_args()
    conn = data.connect()
    report.ensure_tables(conn)
    if a.cmd == 'claim':
        claim(conn, a.min_priority)
    elif a.cmd == 'shard':
        shard(conn, a.job, a.shard, a.shards)
    elif a.cmd == 'finish':
        try:
            finish(conn, a.job)
        except Exception as e:  # noqa: BLE001
            set_status(conn, a.job, 'failed', f'{type(e).__name__}: {e}')
            raise
    elif a.cmd == 'fail':
        set_status(conn, a.job, 'failed', a.message)
    elif a.cmd == 'enqueue':
        enqueue(conn, a.pitcher, a.priority)
    elif a.cmd == 'queued':
        queued(conn)
    elif a.cmd == 'queue-league':
        queue_league(conn)
    elif a.cmd == 'queue-updates':
        queue_updates(conn)
    elif a.cmd == 'seed-baseline':
        seed_baseline(conn, a.n)
    elif a.cmd == 'refresh-pitchers':
        refresh_pitchers(conn)
    elif a.cmd == 'seed-store':
        store.seed(run_pitcher.slugify(a.pitcher), Path(a.cache))


if __name__ == '__main__':
    sys.exit(main())
