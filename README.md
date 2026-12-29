# ci-metrics-db

Every CI metrics snapshot ever collected, as DuckDB. This branch is an orphan:
it shares no history with `main` and holds nothing but the archive.

```bash
git clone --branch ci-metrics-db --single-branch --depth 1 \
    https://github.com/ROCm/xla.git ci-db
```

## Layout

`db/` holds a sequence of partitions, each covering a span of snapshots.
GitHub rejects any single file over 100 MB; at DuckDB's density the whole
archive is still one file, and the partitioning is what keeps it that way when
it stops fitting -- roughly four months out, at ~0.5 MB per snapshot.

| File | Size | Snapshots | Span |
|---|---|---|---|
| `db/ci_metrics-20261021T144252Z.duckdb` | 32.0 MB | 82 | `20261021T144252Z` .. `20261224T161748Z` |

A snapshot goes into the newest partition until it passes 90 MB, then a fresh
one starts, named for its first snapshot so the files sort chronologically.
At DuckDB's density the whole archive still fits in one file, so there is only
one; the rollover exists for when it stops fitting, in roughly four months.
Nothing ever moves between partitions, so a closed one is immutable.

Nothing queries across files, which is what makes this cheap rather than
awkward — a report covers one snapshot, and the trend roll-up walks them one
at a time. Pass the **directory**, not a file:

```bash
python3 report.py --db db --since <ISO> --until <ISO> --md report.md
python3 trends.py --db db --out trends.json
```

`report.py` covers the newest snapshot unless `--snapshot <stamp>` names
another; it finds the right partition itself. For ad-hoc SQL, open the
partition holding the span you care about — `run_v`, `job_v` and `step_abs`
undo the string interning and the step-offset encoding:

```sql
SELECT repo, lane, conclusion, count(*)
FROM run_v WHERE created_at > strftime('%s','now','-7 days')
GROUP BY 1,2,3;
```

## What is in it

Only what the report and the dashboard read. `RUN_KEYS`, `JOB_KEYS` and
`STEP_KEYS` in `ci-metrics/metrics_lib.py` are the whole field set; everything
else GitHub returns is discarded at collection. Runner names, step
conclusions, run/job `status`, `run.name`/`updated_at` and the whole
`runs--*.json` dump are gone -- 146 MB of database down to 93 MB over the same
82 snapshots, with both outputs byte-identical to the code that kept them.

A snapshot is one collection run, covering the 24h before it. Windows overlap,
and the same run can be seen more than once in different states. The `run` and
`job` rows carry the **final** state; `run_snapshot`, `job_snapshot`,
`step_observation` and `run_pr_snapshot` carry what each window actually saw.
So a snapshot reproduces exactly, while analysis still gets the finished
answer.

Strings are interned into `str`, SHAs are 20-byte blobs, timestamps are unix
seconds, and step times are offsets from their job's `created_at`. There is
deliberately no `UNIQUE` index on `str.s` or `job.job_id` — the builder
enforces that in memory instead, which keeps each partition append-mostly and
the nightly git delta small.

## How it is updated

`rocm_xla_jax_metrics_nightly.yml` collects into a scratch directory on the
runner, appends it here, checks it, and throws the directory away. The JSON is
never committed anywhere:

```bash
python3 build_db.py         --data $RUNNER_TEMP --partition-dir db
python3 verify_roundtrip.py --db db --data $RUNNER_TEMP --snapshot $STAMP
python3 report.py           --db db --snapshot $STAMP ...   # resolves fork PRs
git add -A db && git commit && git push
```

`build_db.py` ingests through a SQLite staging copy and republishes DuckDB
afterwards. DuckDB is excellent to store and query and useless to build:
row-at-a-time inserts measured ~380x slower than SQLite on this workload, so
the proven row-oriented builder stays, and the two formats are converted
around it (~1s out, ~4s back).

The report step runs for its side effect rather than its output: `lookup_pr()`
resolves the PR behind a fork run and writes it into `pr_lookup`, which is
where `trends.py` reads fork PR numbers from without spending an API call. The
Markdown it renders is not published and goes away with the runner.

`build_db.py` picks the partition and rolls over on its own. The build is deterministic and append-mostly, so a night costs about 0.31 MB
of history rather than rewriting a file. The files are stored uncompressed on
purpose: a compressed file cannot be delta'd, so it would cost its whole size
every night instead -- 32 MB rather than 0.149 MB. Two properties hold that up, both worth
a test before changing the builder:

- rebuilding with one more snapshot leaves every earlier row at the same key;
- `--append` never runs `VACUUM`, which would rewrite every page.

`verify_roundtrip.py` is the gate, not a formality: between the append and
deleting the scratch directory is the **only** moment that night's JSON and
this archive can be compared. A non-zero exit means do not commit.

## Provenance

Seeded from the `ci-metrics-data` branch, which it replaces.

| | |
|---|---|
| Source | `ci-metrics-data` @ `4cfdbdb360750121012cbdef635fcb9177d09c4e` |
| Snapshots | 82, `20261021T144252Z` .. `20261224T161748Z` |
| Contents | 66,859 runs · 370,260 jobs · 3,395,703 steps · 38,524 log samples |
| Field set | `metrics_lib.RUN_KEYS` / `JOB_KEYS` / `STEP_KEYS` |
| Verified | `verify_roundtrip.py` over all 82 — records, attempts, logs and pr_lookup all exact, plus `report.py` and `trends.py` byte-identical to the pre-cull code on the pre-cull JSON |
| Built by | `ci-metrics/build_db.py` |

The switch was made provable rather than assumed: for all 82 snapshots,
`report.py` and `trends.py` produce byte-identical output from this archive
and from the JSON it replaced.

> **This data cannot be re-collected.** Since 2026-10-01 GitHub applies the
> same 90-day Actions retention to workflow runs and checks that already
> covered logs, and the change is not retroactive. Anything older than that
> window is gone from the API. This is the archive of record — keep the
> `ci-metrics-data` branch tagged rather than deleted outright.
