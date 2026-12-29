#!/usr/bin/env python3
"""Check that the database reproduces the JSON it was built from.

The collectors still write `jobs.jsonl` and friends; the database ingests them
and the directory is thrown away. This is the gate before throwing it away: it
reads the JSON itself, asks `sources.DbSource` for the same snapshot, and
compares the two as data.

Deliberately independent of `build_db.py` -- it parses the JSON here rather
than reusing the ingest code, so a bug in the ingest cannot hide by being
present on both sides.

  python3 verify_roundtrip.py --db ci.db --data $RUNNER_TEMP        # one night
  python3 verify_roundtrip.py --db ci.db --repo . --ref origin/ci-metrics-data

Exits non-zero on any difference, so a workflow can stop before committing.
"""
import argparse
import json
import os
import subprocess
import sys

from metrics_lib import JOB_KEYS, RUN_KEYS, STEP_KEYS
from sources import DbSource, snapshots_of

WHAT = ("records", "attempts", "logs", "pr_lookup")
LOG_KEYS = ("cat", "job_id", "completed_at", "executed", "elapsed")


def project(rec):
    """Cut a collected record down to the fields that are kept.

    Snapshots collected before the cull still carry the dropped fields, so the
    comparison projects both sides onto the field set in collect.py rather than
    reporting every culled field as a difference.
    """
    return {"repo": rec.get("repo"), "workflow": rec.get("workflow"),
            "run": {**{k: rec["run"].get(k) for k in RUN_KEYS},
                    "prs": rec["run"].get("prs") or []},
            "jobs": [{**{k: j.get(k) for k in JOB_KEYS},
                      "steps": [{k: st.get(k) for k in STEP_KEYS}
                                for st in j.get("steps") or []]}
                     for j in rec.get("jobs") or []]}


class Git:
    def __init__(self, repo, ref):
        self.repo, self.ref = repo, ref

    def listdir(self, path):
        out = subprocess.run(["git", "-C", self.repo, "ls-tree", "--name-only",
                              self.ref, path], capture_output=True, check=True)
        return [l for l in out.stdout.decode().split("\n") if l]

    def show(self, path):
        return subprocess.run(["git", "-C", self.repo, "show", f"{self.ref}:{path}"],
                              capture_output=True, check=True).stdout


class Dir:
    def __init__(self, root):
        self.root = root

    def listdir(self, path):
        p = os.path.join(self.root, path)
        if not os.path.isdir(p):
            return []
        return sorted(os.path.join(path.rstrip("/"), n) for n in os.listdir(p))

    def show(self, path):
        with open(os.path.join(self.root, path), "rb") as f:
            return f.read()


class JsonSnapshot:
    """One snapshot directory, read straight from the JSON."""

    def __init__(self, reader, stamp):
        self.r, self.stamp = reader, stamp
        self.files = {p.split("/")[-1] for p in reader.listdir(f"data/{stamp}/")}

    def _jsonl(self, name):
        if name not in self.files:
            return []
        return [json.loads(l) for l in
                self.r.show(f"data/{self.stamp}/{name}").splitlines() if l.strip()]

    def records(self):
        return [project(r) for r in self._jsonl("jobs.jsonl")]

    def attempts(self):
        return [project(r) for r in self._jsonl("attempts.jsonl")]

    def logs(self):
        return [{k: r.get(k) for k in LOG_KEYS} for r in self._jsonl("logs.jsonl")]

    def pr_lookup(self):
        if "pr_lookup.json" not in self.files:
            return {}
        return json.loads(self.r.show(f"data/{self.stamp}/pr_lookup.json"))


def first_difference(a, b):
    """A short description of where two record lists diverge."""
    if len(a) != len(b):
        return f"{len(a)} records in JSON, {len(b)} in the database"
    for i, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        if isinstance(x, dict):
            for k in sorted(set(x) | set(y)):
                if x.get(k) != y.get(k):
                    if k == "jobs":
                        for jx, jy in zip(x[k], y[k]):
                            for f in jx:
                                if jx.get(f) != jy.get(f):
                                    return (f"record {i} job {jx.get('id')} "
                                            f"{f}: {str(jx.get(f))[:60]!r} != "
                                            f"{str(jy.get(f))[:60]!r}")
                        return f"record {i}: job lists differ"
                    return (f"record {i} {k}: {str(x.get(k))[:60]!r} != "
                            f"{str(y.get(k))[:60]!r}")
        return f"record {i} differs"
    return "equal"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--data", help="a directory holding data/<stamp>/")
    ap.add_argument("--repo", help="a git checkout, to read --ref from")
    ap.add_argument("--ref", help="a git ref holding data/<stamp>/")
    ap.add_argument("--snapshot", action="append",
                    help="only this snapshot; repeatable. Default is all of them.")
    a = ap.parse_args()

    if a.data:
        reader = Dir(a.data)
    elif a.ref:
        if not a.repo:
            raise SystemExit("--ref needs --repo")
        reader = Git(a.repo, a.ref)
    else:
        raise SystemExit("one of --data or --ref is required")

    have = set(snapshots_of(a.db))
    stamps = a.snapshot or sorted(p.split("/", 1)[1] for p in reader.listdir("data/"))
    if not stamps:
        raise SystemExit("no snapshots found to check")

    missing = [s for s in stamps if s not in have]
    bad = []
    for s in stamps:
        if s in missing:
            continue
        j, d = JsonSnapshot(reader, s), DbSource(a.db, s)
        for w in WHAT:
            x, y = getattr(j, w)(), getattr(d, w)()
            if x != y:
                detail = first_difference(x, y) if w != "pr_lookup" else \
                    f"{len(x)} entries in JSON, {len(y)} in the database"
                bad.append((s, w, detail))

    print(f"checked {len(stamps) - len(missing)} snapshot(s) against {a.db}")
    for s in missing:
        print(f"  MISSING from the database: {s}")
    for s, w, detail in bad:
        print(f"  {s} {w}: {detail}")
    ok = not bad and not missing
    print("ROUND-TRIP EXACT:", "YES" if ok else "NO")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
