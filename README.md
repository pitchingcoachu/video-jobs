# video-jobs

Background video processing for the PRO dashboard (pcudashboard): tracks MLB
broadcast clips frame by frame and builds the pitch tipping and biomechanics
reports.

- `actions.py` — workflow entry points (claim, shard, finish, queue upkeep)
- `run_pitcher.py` — which pitches to track and the tracking loop
- `extract.py` — pose tracking on a clip (30 fps for tipping, 60 fps for biomechanics)
- `analyze.py`, `report.py`, `trend.py` — pitch tipping report
- `biomech.py`, `biomech_report.py` — biomechanics measures and report
- `store.py` — saved tracking in private R2 (each pitch is tracked once)
- `data.py` — database and clip lookups

The workflow (`.github/workflows/video-jobs.yml`) needs these secrets:
`DASHBOARD_DATABASE_URL`, `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID`,
`R2_SECRET_ACCESS_KEY`, `R2_BUCKET_NAME`, `ANTHROPIC_API_KEY`.

Local runs read the same names from `.env.local` here, or from the
`pcudashboard` checkout next to this folder.

    python actions.py enqueue --pitcher "Name"    # queue a report
    gh workflow run video-jobs.yml                # start a run
