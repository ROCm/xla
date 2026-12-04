#!/usr/bin/env python3
"""Fetch Buildbarn RBE build metrics from the bb-rbe portal for the RBE metrics report.

Stdlib only, no auth: the portal's GraphQL endpoint is open from the AMD internal
network (same reachability as `--config=rocm_rbe_internal`). Everything collected
here is what Bazel itself reported in its BEP `BuildMetrics` event - the portal is
BES-backed and holds no server-side blobstore counters, so CAS size, usage and
eviction totals are NOT available here. The closest eviction signal is the
`REMOTE_CACHE_EVICTED` exit code, which Bazel sets when Buildbarn drops blobs
mid-build; it is collected and aggregated below.

`--out` is the root of the rbe-metrics-data branch. Data is chunked one directory
per UTC day, so a nightly run rewrites only the days it actually collected and
leaves the rest of the branch untouched:

  <out>/data/<YYYY-MM-DD>/invocations.jsonl   one flattened record per invocation
  <out>/data/<YYYY-MM-DD>/summary.json        that day's rollup
  <out>/daily.tsv                             index: one row per day in the branch
  <out>/summary.json                          rollup over every day in the branch
  <out>/run.json                              manifest for the last collection

  python3 collect.py --out DATA_BRANCH_DIR --days 7
  python3 collect.py --out DATA_BRANCH_DIR --since 2026-11-01 --until 2026-12-05
  python3 collect.py --out DATA_BRANCH_DIR            # everything still retained

The window always snaps to UTC midnight boundaries. That matters: collecting
"the last 7 days" at 17:00Z must not hand back a half-day at the far end and
overwrite a complete chunk with a partial one.

The portal retains only ~3000 invocations (~45 days at current volume), so the
branch is the archive, not the portal. A day directory is never deleted or
emptied just because the portal no longer returns rows for it.

Output is deterministic: re-collecting a day whose data has not changed rewrites
byte-identical files, so only `run.json` (which carries the collection
timestamp) differs. A nightly job can therefore gate its commit on

    git diff --quiet -- data daily.tsv summary.json

and skip the empty commit on a quiet day.
"""
import argparse
import datetime as dt
import glob
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request

PORTAL = "https://portal.bb-rbe.amd.com"
PAGE = 100
SCHEMA_VERSION = 2

# Bazel's own runner names, as they appear in ActionSummary.runnerCount.
# "remote cache hit" is the real remote CAS/AC hit counter - ActionSummary.
# remoteCacheHits exists in the schema but Bazel leaves it at 0, so do not use it.
RUNNERS = {
    "total": "actions_total",
    "remote cache hit": "remote_cache_hits",
    "disk cache hit": "disk_cache_hits",
    "remote": "actions_remote",
    "local": "actions_local",
    "internal": "actions_internal",
}

# Exit codes broken out in daily.tsv; everything else folds into "other".
OUTCOMES = ["SUCCESS", "TESTS_FAILED", "BUILD_FAILURE", "REMOTE_CACHE_EVICTED", "REMOTE_ERROR"]

QUERY = """
query($first:Int!, $after:Cursor, $where:BazelInvocationWhereInput){
 findBazelInvocations(first:$first, after:$after,
   orderBy:{direction:ASC, field:STARTED_AT}, where:$where){
  pageInfo{hasNextPage endCursor}
  edges{node{
   invocationID startedAt endedAt hostname username bazelVersion exitCodeName numFetches
   build{buildUUID}
   metrics{
    actionSummary{actionsCreated actionsExecuted
      runnerCount{name execKind actionsExecuted}
      actionCacheStatistics{hits misses sizeInBytes loadTimeInMs saveTimeInMs}}
    timingMetrics{cpuTimeInMs wallTimeInMs analysisPhaseTimeInMs executionPhaseTimeInMs}
    targetMetrics{targetsConfigured}
    packageMetrics{packagesLoaded}
    artifactMetrics{sourceArtifactsReadSizeInBytes sourceArtifactsReadCount
      outputArtifactsSeenSizeInBytes outputArtifactsSeenCount
      outputArtifactsFromActionCacheSizeInBytes outputArtifactsFromActionCacheCount
      topLevelArtifactsSizeInBytes topLevelArtifactsCount}
    buildGraphMetrics{actionCount outputArtifactCount postInvocationSkyframeNodeCount}
   }}}}}
"""


def post(endpoint, variables, retries=6):
    body = json.dumps({"query": QUERY, "variables": variables}).encode()
    req = urllib.request.Request(
        endpoint + "/graphql", data=body,
        headers={"content-type": "application/json", "accept": "application/json"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                d = json.loads(r.read())
            if "errors" in d:
                raise RuntimeError("graphql: " + json.dumps(d["errors"])[:500])
            return d["data"]["findBazelInvocations"]
        except urllib.error.HTTPError as e:
            if e.code >= 500:
                time.sleep(2 ** attempt)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ssl.SSLError, ConnectionError):
            time.sleep(2 ** attempt)
    raise RuntimeError(f"giving up on {endpoint}/graphql")


def flatten(n):
    """One BEP invocation -> one flat record. Missing metrics stay None rather
    than 0: ~13% of invocations never emit BuildMetrics at all, and folding that
    into a zero would quietly drag every average down."""
    m = n.get("metrics") or {}
    a = m.get("actionSummary") or {}
    t = m.get("timingMetrics") or {}
    ar = m.get("artifactMetrics") or {}
    g = m.get("buildGraphMetrics") or {}
    ac = a.get("actionCacheStatistics") or {}
    rec = {
        "invocation_id": n.get("invocationID"),
        "build_uuid": (n.get("build") or {}).get("buildUUID"),
        "started_at": n.get("startedAt"),
        "ended_at": n.get("endedAt"),
        "hostname": n.get("hostname") or None,
        "username": n.get("username") or None,
        "bazel_version": n.get("bazelVersion") or None,
        "exit_code": n.get("exitCodeName") or None,
        "num_fetches": n.get("numFetches"),
        "actions_created": a.get("actionsCreated"),
        "actions_executed": a.get("actionsExecuted"),
        # local on-disk action cache, NOT the remote cache - keep the names apart
        "local_ac_hits": ac.get("hits"),
        "local_ac_misses": ac.get("misses"),
        "local_ac_size_bytes": ac.get("sizeInBytes"),
        "wall_ms": t.get("wallTimeInMs"),
        "cpu_ms": t.get("cpuTimeInMs"),
        "analysis_ms": t.get("analysisPhaseTimeInMs"),
        "execution_ms": t.get("executionPhaseTimeInMs"),
        "targets_configured": (m.get("targetMetrics") or {}).get("targetsConfigured"),
        "packages_loaded": (m.get("packageMetrics") or {}).get("packagesLoaded"),
        "source_read_bytes": ar.get("sourceArtifactsReadSizeInBytes"),
        "source_read_count": ar.get("sourceArtifactsReadCount"),
        "output_seen_bytes": ar.get("outputArtifactsSeenSizeInBytes"),
        "output_seen_count": ar.get("outputArtifactsSeenCount"),
        "output_from_ac_bytes": ar.get("outputArtifactsFromActionCacheSizeInBytes"),
        "output_from_ac_count": ar.get("outputArtifactsFromActionCacheCount"),
        "top_level_bytes": ar.get("topLevelArtifactsSizeInBytes"),
        "top_level_count": ar.get("topLevelArtifactsCount"),
        "graph_action_count": g.get("actionCount"),
        "graph_output_artifacts": g.get("outputArtifactCount"),
        "skyframe_nodes": g.get("postInvocationSkyframeNodeCount"),
    }
    for v in RUNNERS.values():
        rec[v] = None
    for r in (a.get("runnerCount") or []):
        key = RUNNERS.get(r.get("name"))
        if key:
            rec[key] = r.get("actionsExecuted") or 0
    return rec


def collect(endpoint, since, until):
    where = {"startedAtNotNil": True, "bepCompleted": True}
    if since:
        where["startedAtGTE"] = since
    if until:
        where["startedAtLT"] = until
    out, after = [], None
    while True:
        c = post(endpoint, {"first": PAGE, "after": after, "where": where})
        out += [flatten(e["node"]) for e in c["edges"]]
        print(f"  fetched {len(out)}", flush=True)
        if not c["pageInfo"]["hasNextPage"]:
            break
        after = c["pageInfo"]["endCursor"]
        time.sleep(0.2)
    return out


def pct(sorted_vals, p):
    if not sorted_vals:
        return None
    i = max(0, min(len(sorted_vals) - 1, int(round(p * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def rollup(recs):
    """Aggregate a set of records. Rates are action-weighted (sum of hits / sum
    of total), not a mean of per-invocation rates - a 2-action build must not
    count the same as a 35,000-action one."""
    hits = sum(r["remote_cache_hits"] or 0 for r in recs)
    tot = sum(r["actions_total"] or 0 for r in recs)
    walls = sorted(r["wall_ms"] / 1000.0 for r in recs if r["wall_ms"])
    counts = {k: 0 for k in OUTCOMES}
    other = 0
    by_exit = {}
    for r in recs:
        code = r["exit_code"] or "NONE"
        by_exit[code] = by_exit.get(code, 0) + 1
        if r["exit_code"] in counts:
            counts[r["exit_code"]] += 1
        else:
            other += 1
    return {
        "invocations": len(recs),
        "actions_total": tot,
        "remote_cache_hits": hits,
        "hit_rate_pct": round(hits / tot * 100, 2) if tot else None,
        "wall_p50_s": round(pct(walls, 0.5), 1) if walls else None,
        "wall_p90_s": round(pct(walls, 0.9), 1) if walls else None,
        "wall_p99_s": round(pct(walls, 0.99), 1) if walls else None,
        "output_bytes": sum(r["output_seen_bytes"] or 0 for r in recs),
        "outcomes": dict(counts, OTHER=other),
        "invocations_by_exit_code": dict(sorted(by_exit.items(), key=lambda kv: -kv[1])),
        "cache_evicted_invocations": by_exit.get("REMOTE_CACHE_EVICTED", 0),
        "metrics_missing_invocations": sum(1 for r in recs if r["actions_total"] is None),
    }


COLS = ["day", "invocations", "actions_total", "remote_cache_hits", "hit_rate_pct",
        "wall_p50_s", "wall_p90_s", "output_bytes"] + [c.lower() for c in OUTCOMES] + ["other"]


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")


def day_dir(out, day):
    return os.path.join(out, "data", day)


def write_day(out, day, recs, today):
    """Replace one day's chunk. Records are sorted and keys are ordered so that
    re-collecting an unchanged day rewrites byte-identical files - git sees
    nothing, and the branch only grows when the data actually changed. Nothing
    here carries a collection timestamp for that reason; `run.json` records when
    the run happened and which days it wrote."""
    d = day_dir(out, day)
    os.makedirs(d, exist_ok=True)
    recs = sorted(recs, key=lambda r: (r["started_at"], r["invocation_id"] or ""))
    with open(os.path.join(d, "invocations.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    summary = {"day": day, "complete": day < today}
    summary.update(rollup(recs))
    write_json(os.path.join(d, "summary.json"), summary)
    return summary


def read_day(out, day):
    path = os.path.join(day_dir(out, day), "invocations.jsonl")
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def existing_days(out):
    base = os.path.join(out, "data")
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(base, "[0-9]*-[0-9]*-[0-9]*"))
                  if os.path.isfile(os.path.join(p, "invocations.jsonl")))


def rebuild_index(out, today):
    """Recompute daily.tsv and summary.json from every day chunk in the branch -
    not just the collected window - so the index always matches what is on disk."""
    days = existing_days(out)
    rows, every = [], []
    for day in days:
        recs = read_day(out, day)
        every += recs
        r = {"day": day, "complete": day < today}
        r.update(rollup(recs))
        rows.append(r)

    with open(os.path.join(out, "daily.tsv"), "w") as f:
        f.write("\t".join(COLS) + "\n")
        for r in rows:
            vals = [r[c] for c in COLS[:8]]
            vals += [r["outcomes"][c] for c in OUTCOMES] + [r["outcomes"]["OTHER"]]
            f.write("\t".join("" if v is None else str(v) for v in vals) + "\n")

    summary = {
        "days": len(rows),
        "first_day": rows[0]["day"] if rows else None,
        "last_day": rows[-1]["day"] if rows else None,
        "schema_version": SCHEMA_VERSION,
    }
    summary.update(rollup(every))
    summary.pop("outcomes", None)
    write_json(os.path.join(out, "summary.json"), summary)
    return rows, summary


def midnight(d):
    return d.replace(hour=0, minute=0, second=0, microsecond=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="root of the rbe-metrics-data branch")
    ap.add_argument("--days", type=int,
                    help="collect the last N UTC days including today; snaps to midnight")
    ap.add_argument("--since", help="YYYY-MM-DD (inclusive, UTC)")
    ap.add_argument("--until", help="YYYY-MM-DD (exclusive, UTC)")
    ap.add_argument("--portal", default=PORTAL)
    a = ap.parse_args()
    if a.days is not None and (a.since or a.until):
        ap.error("--days cannot be combined with --since/--until")
    if a.days is not None and a.days < 1:
        ap.error("--days must be >= 1")

    now = dt.datetime.now(dt.timezone.utc)
    today = now.strftime("%Y-%m-%d")
    now_iso = now.isoformat(timespec="seconds").replace("+00:00", "Z")

    def parse(d):
        return midnight(dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc))

    if a.days is not None:
        since_dt = midnight(now) - dt.timedelta(days=a.days - 1)
        until_dt = None
    else:
        since_dt = parse(a.since) if a.since else None
        until_dt = parse(a.until) if a.until else None

    def iso(d):
        return d.isoformat().replace("+00:00", "Z") if d else None

    since, until = iso(since_dt), iso(until_dt)
    os.makedirs(os.path.join(a.out, "data"), exist_ok=True)

    print(f"collecting from {a.portal} since={since or 'all-retained'} until={until or 'now'}", flush=True)
    recs = collect(a.portal, since, until)

    by_day = {}
    for r in recs:
        by_day.setdefault(r["started_at"][:10], []).append(r)

    # Only days the portal actually returned rows for are rewritten. A day that
    # has aged out of portal retention returns nothing, and its existing chunk
    # must survive untouched - that archive is the whole point of the branch.
    written = []
    for day in sorted(by_day):
        d = write_day(a.out, day, by_day[day], today)
        flag = "" if d["complete"] else "  (partial - today)"
        print(f"  wrote data/{day}/  {d['invocations']:>5} invocations{flag}", flush=True)
        written.append(day)

    empty = []
    if since_dt:
        cur = since_dt
        end = until_dt or midnight(now) + dt.timedelta(days=1)
        while cur < end:
            day = cur.strftime("%Y-%m-%d")
            if day not in by_day:
                empty.append(day)
            cur += dt.timedelta(days=1)
    if empty:
        print(f"  no rows for {len(empty)} day(s) in window, left untouched: "
              f"{', '.join(empty[:6])}{' ...' if len(empty) > 6 else ''}", flush=True)

    rows, summary = rebuild_index(a.out, today)

    write_json(os.path.join(a.out, "run.json"), {
        "timestamp": now_iso,
        "source": a.portal + "/graphql",
        "source_kind": "bb-portal (BES/BuildMetrics)",
        "query": "findBazelInvocations(where:{startedAtNotNil:true,bepCompleted:true})",
        "window_since": since,
        "window_until": until,
        "window_days": a.days,
        "invocations_collected": len(recs),
        "days_written": written,
        "days_in_window_without_rows": empty,
        "days_in_branch": len(rows),
        "schema_version": SCHEMA_VERSION,
        "notes": [
            "All figures are client-reported by Bazel via BEP; the portal exposes no "
            "server-side CAS size, usage or eviction counters.",
            "remote_cache_hits comes from runnerCount['remote cache hit']; "
            "ActionSummary.remoteCacheHits is present but always 0.",
            "local_ac_* is Bazel's on-disk action cache, not Buildbarn.",
            "Portal retention is roughly the last 3000 invocations; this branch is the archive.",
            "The newest day is partial until the UTC day rolls over and it is re-collected.",
        ],
    })

    print(f"collected {len(recs)} invocations into {len(written)} day chunk(s); "
          f"branch now holds {len(rows)} days", flush=True)
    window = f"{rollup(recs)['hit_rate_pct']}% hit rate" if recs else "no invocations"
    print(f"  window: {window}  |  branch: {summary['hit_rate_pct']}% hit rate  "
          f"p50 {summary['wall_p50_s']}s  p90 {summary['wall_p90_s']}s  "
          f"evicted {summary['cache_evicted_invocations']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
