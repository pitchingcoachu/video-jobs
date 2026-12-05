"""Saved tracking in private R2, so each pitch is tracked from video only once.

Layout, per pitcher (slug = run_pitcher.slugify(name)):

    tracks/v1/<slug>/features.jsonl          every tracked pitch (ok or not), one JSON row each
    tracks/v1/<slug>/parts/<job>-<shard>.jsonl rows a shard added; merged into features.jsonl by finish
    tracks/v1/<slug>/npz/<play_id>.npz       keypoints (30 + 60 fps) and the small image crops

Shards write parts and npz files straight to R2 (nothing is passed between
GitHub jobs as downloadable artifacts). Finish pulls everything into a local
cache, builds the reports, writes the merged features.jsonl and removes the parts.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import data

PREFIX = 'tracks/v1'
_client = None


def client():
    global _client
    if _client is None:
        import boto3
        from botocore.config import Config
        _client = boto3.client('s3', endpoint_url=f"https://{data.env('R2_ACCOUNT_ID')}.r2.cloudflarestorage.com",
                               aws_access_key_id=data.env('R2_ACCESS_KEY_ID'), aws_secret_access_key=data.env('R2_SECRET_ACCESS_KEY'),
                               region_name='auto', config=Config(max_pool_connections=32, retries={'max_attempts': 5}))
    return _client


def bucket() -> str:
    try:
        return data.env('R2_BUCKET_NAME')
    except KeyError:
        return 'pcu'


def base(slug: str) -> str:
    return f'{PREFIX}/{slug}'


def keys(prefix: str) -> list[str]:
    out, token = [], None
    while True:
        kw = {'Bucket': bucket(), 'Prefix': prefix}
        if token:
            kw['ContinuationToken'] = token
        r = client().list_objects_v2(**kw)
        out += [o['Key'] for o in r.get('Contents', [])]
        if not r.get('IsTruncated'):
            return out
        token = r['NextContinuationToken']


def get_text(key: str) -> str | None:
    try:
        return client().get_object(Bucket=bucket(), Key=key)['Body'].read().decode()
    except client().exceptions.NoSuchKey:
        return None


def put_bytes(key: str, body: bytes, content_type: str):
    client().put_object(Bucket=bucket(), Key=key, Body=body, ContentType=content_type)


def put_file(key: str, path: Path, content_type: str = 'application/octet-stream'):
    client().upload_file(str(path), bucket(), key, ExtraArgs={'ContentType': content_type})


def rows(slug: str) -> list[dict]:
    """Every saved row for a pitcher: features.jsonl plus any parts not merged yet."""
    out: dict[str, dict] = {}
    texts = [get_text(f'{base(slug)}/features.jsonl') or '']
    texts += [get_text(k) or '' for k in keys(f'{base(slug)}/parts/')]
    for t in texts:
        for line in t.splitlines():
            if line.strip():
                r = json.loads(line)
                # an ok row wins over an earlier failed attempt at the same pitch
                if r['play_id'] not in out or r.get('ok'):
                    out[r['play_id']] = r
    return list(out.values())


def pull(slug: str, cache: Path, log=print) -> list[dict]:
    """Saved rows + npz files into a local cache laid out like run_pitcher's."""
    all_rows = rows(slug)
    (cache / 'crops').mkdir(parents=True, exist_ok=True)
    (cache / 'features.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in all_rows))
    want = [k for k in keys(f'{base(slug)}/npz/')]

    def get(k):
        dest = cache / 'crops' / k.rsplit('/', 1)[1]
        if not dest.exists():
            client().download_file(bucket(), k, str(dest))
    with ThreadPoolExecutor(24) as pool:
        list(pool.map(get, want))
    log(f'pulled {len(all_rows)} saved rows, {len(want)} track files')
    return all_rows


def commit(slug: str, all_rows: list[dict]):
    """Write the merged features.jsonl and drop the merged parts."""
    parts = keys(f'{base(slug)}/parts/')
    put_bytes(f'{base(slug)}/features.jsonl', ''.join(json.dumps(r) + '\n' for r in all_rows).encode(), 'application/x-ndjson')
    for k in parts:
        client().delete_object(Bucket=bucket(), Key=k)


def seed(slug: str, cache: Path, log=print):
    """Upload an existing local cache (features.jsonl + crops/*.npz) as saved tracking."""
    lines = [ln for ln in (cache / 'features.jsonl').read_text().splitlines() if ln.strip()]
    put_bytes(f'{base(slug)}/features.jsonl', ('\n'.join(lines) + '\n').encode(), 'application/x-ndjson')
    files = sorted((cache / 'crops').glob('*.npz'))
    with ThreadPoolExecutor(24) as pool:
        list(pool.map(lambda f: put_file(f'{base(slug)}/npz/{f.name}', f), files))
    log(f'seeded {len(lines)} rows, {len(files)} track files')
