#!/usr/bin/env python3
"""Build the rbe-metrics dashboard series from the published day chunks.

Stdlib only. Reads the `data/` directory of the rbe-metrics-data branch - one
directory per UTC day, as written by collect.py - and emits the single
trends.json the site loads.

  python3 trends.py --data path/to/rbe-metrics-data/data --out trends.json

Two series come out of it:

  days  one row per day: hit rate, wall p50/p90, outcome mix, output bytes.
        Taken verbatim from each chunk's own summary.json, so a figure on the
        dashboard is the same figure the collector published - the site never
        re-derives a number the collector already decided.

  tail  per day, the slowest invocations at or above that day's p90 wall time,
        capped at --top. The threshold is that same published wall_p90_s, so
        the tail tab and the p90 line on the trends tab cannot disagree.
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys

PORTAL = "https://portal.bb-rbe.amd.com"
OUTCOMES = ["SUCCESS", "TESTS_FAILED", "BUILD_FAILURE", "REMOTE_CACHE_EVICTED", "REMOTE_ERROR"]

# Per-invocation fields the tail table shows. Everything else in the chunk
# stays out of trends.json - the site is a view, not a second copy of the data.
TAIL_FIELDS = ["invocation_id", "started_at", "exit_code", "username", "hostname",
               "actions_total", "remote_cache_hits", "output_seen_bytes", "bazel_version"]


def pct(sorted_vals, p):
    if not sorted_vals:
        return None
    i = max(0, min(len(sorted_vals) - 1, int(round(p * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def read_day(data, day):
    d = os.path.join(data, day)
    with open(os.path.join(d, "summary.json")) as f:
        summary = json.load(f)
    with open(os.path.join(d, "invocations.jsonl")) as f:
        recs = [json.loads(line) for line in f if line.strip()]
    return summary, recs


def tail_for_day(summary, recs, top):
    """The slowest invocations at or above the day's published p90."""
    p90 = summary.get("wall_p90_s")
    if p90 is None:
        return None
    timed = [r for r in recs if r.get("wall_ms")]
    at_or_above = [r for r in timed if r["wall_ms"] / 1000.0 >= p90]
    at_or_above.sort(key=lambda r: -r["wall_ms"])
    rows = []
    for r in at_or_above[:top]:
        wall_s = round(r["wall_ms"] / 1000.0, 1)
        hits, tot = r.get("remote_cache_hits"), r.get("actions_total")
        row = {k: r.get(k) for k in TAIL_FIELDS}
        row["wall_s"] = wall_s
        # How far past the day's own p90 this invocation sat. 1.0 means it is
        # the p90; 4.0 means it took four times as long as the day's p90 build.
        row["x_p90"] = round(wall_s / p90, 2) if p90 else None
        row["hit_rate_pct"] = round(hits / tot * 100, 1) if (hits is not None and tot) else None
        rows.append(row)
    return {
        "day": summary["day"],
        "p90_s": p90,
        "at_or_above_p90": len(at_or_above),
        "timed_invocations": len(timed),
        "top": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="the data/ directory of rbe-metrics-data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--top", type=int, default=3, help="invocations per day in the tail tab")
    ap.add_argument("--portal", default=PORTAL)
    a = ap.parse_args()

    days = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.data, "[0-9]*-[0-9]*-[0-9]*"))
                  if os.path.isfile(os.path.join(p, "summary.json")))
    if not days:
        print(f"no day chunks under {a.data}", file=sys.stderr)
        return 1

    rows, tail, walls = [], [], []
    hits = tot = evicted = nbytes = ninv = nsucc = 0
    for day in days:
        summary, recs = read_day(a.data, day)
        inv = summary["invocations"]
        succ = summary["outcomes"].get("SUCCESS", 0)
        rows.append({
            "day": day,
            "complete": summary.get("complete", True),
            "invocations": inv,
            # Promoted out of `outcomes` because it is the headline health
            # figure, not just one slice of the mix. Denominator is every
            # invocation of the day, including the ~13% that emit no
            # BuildMetrics -- a build that reported nothing did not succeed.
            "success": succ,
            "success_pct": round(succ / inv * 100, 2) if inv else None,
            "actions_total": summary["actions_total"],
            "remote_cache_hits": summary["remote_cache_hits"],
            "hit_rate_pct": summary["hit_rate_pct"],
            "wall_p50_s": summary["wall_p50_s"],
            "wall_p90_s": summary["wall_p90_s"],
            "output_bytes": summary["output_bytes"],
            "outcomes": summary["outcomes"],
        })
        t = tail_for_day(summary, recs, a.top)
        if t:
            tail.append(t)
        walls += [r["wall_ms"] / 1000.0 for r in recs if r.get("wall_ms")]
        hits += summary["remote_cache_hits"]
        tot += summary["actions_total"]
        evicted += summary["cache_evicted_invocations"]
        nbytes += summary["output_bytes"]
        ninv += inv
        nsucc += succ

    walls.sort()
    out = {
        "generated_at": dt.datetime.now(dt.timezone.utc)
                          .isoformat(timespec="seconds").replace("+00:00", "Z"),
        "portal": a.portal,
        "top_n": a.top,
        "summary": {
            "days": len(rows),
            "first_day": rows[0]["day"],
            "last_day": rows[-1]["day"],
            "invocations": ninv,
            # Invocation-weighted across the window, not a mean of the daily
            # rates: a day with 192 invocations must not count the same as a
            # day with 14.
            "success_invocations": nsucc,
            "success_pct": round(nsucc / ninv * 100, 2) if ninv else None,
            "actions_total": tot,
            "remote_cache_hits": hits,
            "hit_rate_pct": round(hits / tot * 100, 2) if tot else None,
            "wall_p50_s": round(pct(walls, 0.5), 1) if walls else None,
            "wall_p90_s": round(pct(walls, 0.9), 1) if walls else None,
            "wall_p99_s": round(pct(walls, 0.99), 1) if walls else None,
            "cache_evicted_invocations": evicted,
            "output_bytes": nbytes,
        },
        "outcome_keys": OUTCOMES + ["OTHER"],
        "days": rows,
        "tail": tail,
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, separators=(",", ":"), sort_keys=True)
        f.write("\n")
    s = out["summary"]
    print(f"wrote {a.out}: {s['days']} days, {s['invocations']} invocations, "
          f"{s['success_invocations']} successful ({s['success_pct']}%), "
          f"{s['hit_rate_pct']}% hit rate, {len(tail)} tail day(s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
