# RBE metrics

Build metrics from the Buildbarn RBE cluster's portal (`portal.bb-rbe.amd.com`),
collected into the orphan **`rbe-metrics-data`** branch — the same arrangement as
[`ci-metrics/`](../ci-metrics) → `ci-metrics-data` and
[`perf-metrics/`](../perf-metrics) → `perf-metrics-data`.

```
python3 collect.py --out DATA_BRANCH_DIR --days 7            # nightly
python3 collect.py --out DATA_BRANCH_DIR --since 2026-12-01 --until 2026-12-05
python3 collect.py --out DATA_BRANCH_DIR                     # everything still retained
```

Stdlib only, no auth — the portal's GraphQL endpoint is open from the AMD internal
network, the same reachability as `--config=rocm_rbe_internal`.

`--out` is the **root of the branch working tree**, not a snapshot directory.

## Layout

Data is chunked one directory per UTC day, so a nightly run rewrites only the days
it collected and leaves the rest of the branch alone:

| Path | Contents |
|---|---|
| `data/<YYYY-MM-DD>/invocations.jsonl` | One flattened record per Bazel invocation that day |
| `data/<YYYY-MM-DD>/summary.json` | That day's rollup, plus `complete: false` while the day is still in progress |
| `daily.tsv` | Index: one row per day held in the branch |
| `summary.json` | Rollup over every day in the branch |
| `run.json` | Manifest for the last collection: window, days written, counts |

## Windowing

`--days N` means the last N **UTC days including today**, snapped to midnight. The
snapping is not cosmetic: collecting "the last 7 days" at 17:00Z without it would
return a half-day at the far end and overwrite a complete chunk with partial data.

The newest day is always partial — it is re-collected and completed on the next
run, after the UTC day rolls over.

Output is deterministic (sorted records, sorted keys, no timestamps inside the
data files), so re-collecting an unchanged day rewrites byte-identical files and
git sees nothing. A nightly job can gate its commit on:

```sh
git diff --quiet -- data daily.tsv summary.json || git commit ...
```

Only `run.json` changes on every run, since it carries the collection timestamp.

## What this data is — and is not

The portal is **BES-backed**. Everything here is what Bazel itself reported in its
`BuildMetrics` event at the end of each invocation. There are **no server-side
blobstore counters** — no CAS size, no percent-full, no eviction totals, no
retention figure. Those live on the `bb_storage` pods' own Prometheus `/metrics`
endpoint, which the portal neither proxies nor stores. Don't go looking for them
in this branch.

Four traps worth knowing before you use a field:

- **`remote_cache_hits` comes from `runnerCount["remote cache hit"]`.** The schema
  also offers `ActionSummary.remoteCacheHits`, which reads 0 on every invocation.
- **`local_ac_*` is Bazel's on-disk action cache, not Buildbarn.** In particular
  `local_ac_size_bytes` is the local cache file, nothing to do with the remote CAS.
- **`REMOTE_CACHE_EVICTED` is the only eviction signal available.** Bazel sets this
  exit code when Buildbarn drops blobs mid-build, so it is the client-side shadow of
  CAS eviction pressure — useful, but it undercounts (a build that survives an
  eviction by re-running the action never reports it).
- **Dead fields, excluded on purpose:** `memoryMetrics.peakPostGcHeapSize` and
  `targetMetrics.targetsLoaded` are non-null on 87% of invocations and zero on 100%
  of them; `criticalPathTimeInMs` is non-zero 3% of the time.

Roughly 13% of invocations emit no `BuildMetrics` at all. Those records keep `null`
rather than `0`, and `summary.json` counts them in `metrics_missing_invocations` —
folding them into zeros would quietly drag every average down.

## Retention

**The portal keeps only about the last 3000 invocations** (~45 days at current
volume). Anything older is gone for good, so a collection gap longer than the
retention window loses those days permanently — if the nightly job breaks, the
fix is time-sensitive.

This branch is the archive; the portal is not. A day directory is therefore
**never deleted or emptied** just because the portal stopped returning rows for
it. A window that comes back empty logs the days it skipped and touches nothing.

Rates in `daily.tsv` and `summary.json` are action-weighted (sum of hits ÷ sum of
total), not a mean of per-invocation rates — a 2-action build must not count the
same as a 35,000-action one.
