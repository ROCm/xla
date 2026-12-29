"""Reading one snapshot back out of the ci-metrics database.

The reports used to read `jobs.jsonl` and friends straight out of a committed
snapshot directory. The database replaced that: `build_db.py` ingests what the
collectors write, and nothing downstream sees a directory again.

A source yields exactly the structures the collectors wrote, ISO-8601 strings
and all, because every helper in `metrics_lib` reads those dicts by key. That
is also what let the switch be verified: for every snapshot that ever existed,
these records compared equal to the JSON they replaced.
"""
import glob
import json
import os
import sqlite3

__all__ = ["DbSource", "open_source", "snapshots_of", "latest_snapshot",
           "db_files", "index_of"]


def _iso(t):
    if t is None:
        return None
    import datetime as dt
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class DbSource:
    """One snapshot inside a ci-metrics database.

    The reconstruction here is the one `verify_roundtrip.py` checks against the
    original JSON: for every snapshot it reproduces the run records, their jobs
    and every step, including the state a snapshot saw when a later one saw the
    run differently.
    """

    def __init__(self, db_path, snapshot):
        self.name = snapshot
        # db_path may be one file or a directory of them; writable either way,
        # because lookup_pr() folds a newly resolved fork PR back in.
        self.db_path = index_of(db_path).get(snapshot, db_path)
        self.c = sqlite3.connect(self.db_path)
        self.c.row_factory = sqlite3.Row
        row = self.c.execute("SELECT id FROM snapshot WHERE name=?",
                             (snapshot,)).fetchone()
        if row is None:
            raise KeyError(f"{db_path} holds no snapshot named {snapshot!r}")
        self.sid = row[0]
        self._str = {i: s for i, s in self.c.execute("SELECT id,s FROM str")}
        self._repo = {i: n for i, n in
                      self.c.execute("SELECT id,full_name FROM repo")}
        self._wf = {i: self._str.get(p) for i, p in
                    self.c.execute("SELECT id,path_id FROM workflow")}

    def _s(self, i):
        return self._str.get(i) if i is not None else None

    def _jobs_of(self, run_key):
        out = []
        for j in self.c.execute(
                "SELECT j.*, js.observed o_seen,"
                " js.observed_conclusion_id o_cl, js.observed_started_at o_sa,"
                " js.observed_completed_at o_ca, js.observed_steps o_steps"
                " FROM job j JOIN job_snapshot js ON js.job_key=j.job_key"
                " WHERE j.run_key=? AND js.snapshot_id=? ORDER BY j.job_key",
                (run_key, self.sid)):
            seen = bool(j["o_seen"])
            created = j["created_at"]
            # A snapshot that caught a step mid-flight keeps its own rows.
            if j["o_steps"]:
                rows = self.c.execute(
                    "SELECT number,name_id,started_off,completed_off"
                    " FROM step_observation WHERE job_key=? AND snapshot_id=?"
                    " ORDER BY number", (j["job_key"], self.sid)).fetchall()
            else:
                rows = self.c.execute(
                    "SELECT number,name_id,started_off,completed_off"
                    " FROM step WHERE job_key=? ORDER BY number",
                    (j["job_key"],)).fetchall()
            steps = [{"number": s["number"], "name": self._s(s["name_id"]),
                      "started_at": _iso(None if s["started_off"] is None
                                         else created + s["started_off"]),
                      "completed_at": _iso(None if s["completed_off"] is None
                                           else created + s["completed_off"])}
                     for s in rows]
            labels = self._s(j["labels_id"])
            out.append({
                "id": j["job_id"], "name": self._s(j["name_id"]),
                "labels": labels.split("\x1f") if labels else [],
                "conclusion": self._s(j["o_cl"] if seen else j["conclusion_id"]),
                "created_at": _iso(created),
                "started_at": _iso(j["o_sa"] if seen else j["started_at"]),
                "completed_at": _iso(j["o_ca"] if seen else j["completed_at"]),
                "run_attempt": j["run_attempt"], "steps": steps})
        return out

    def _records(self, bit):
        # Records come back in the order the snapshot's file held them: report
        # tables sort with ties, so a different order is a different table.
        ordcol = "rs.ord_jobs" if bit == 1 else "rs.ord_attempts"
        out = []
        for r in self.c.execute(
                "SELECT r.*, rs.observed o_seen, rs.observed_conclusion_id o_cl"
                " FROM run_snapshot rs JOIN run r ON r.run_key=rs.run_key"
                " WHERE rs.snapshot_id=? AND (rs.source & ?)!=0"
                f" ORDER BY {ordcol}, r.run_key", (self.sid, bit)):
            obs = bool(r["o_seen"])
            prs = [p[0] for p in self.c.execute(
                "SELECT pr FROM run_pr_snapshot WHERE run_key=? AND snapshot_id=?"
                " ORDER BY pr", (r["run_key"], self.sid))]
            path = self._wf.get(r["workflow_id"])
            out.append({
                "repo": self._repo.get(r["repo_id"]),
                "workflow": os.path.basename(path) if path else None,
                "run": {
                    "id": r["run_id"],
                    "path": path, "event": self._s(r["event_id"]),
                    "head_sha": r["head_sha"].hex() if r["head_sha"] else None,
                    "head_branch": self._s(r["head_branch_id"]),
                    "run_attempt": r["run_attempt"],
                    "created_at": _iso(
                        r["created_at_attempts"] if (bit == 2 and
                        r["created_at_attempts"] is not None) else r["created_at"]),
                    "run_started_at": _iso(r["run_started_at"]),
                    "conclusion": self._s(r["o_cl"] if obs else r["conclusion_id"]),
                    "prs": prs},
                "jobs": self._jobs_of(r["run_key"])})
        return out

    def records(self):
        return self._records(1)

    def attempts(self):
        return self._records(2)

    def logs(self):
        out = []
        for r in self.c.execute(
                "SELECT * FROM log_sample WHERE snapshot_id=? ORDER BY log_key",
                (self.sid,)):
            out.append({
                "cat": self._s(r["cat_id"]), "job_id": r["job_id"],
                "completed_at": _iso(r["completed_at"]),
                "executed": [[e, t] for e, t in self.c.execute(
                    "SELECT executed,total FROM log_executed WHERE log_key=?"
                    " ORDER BY idx", (r["log_key"],))],
                "elapsed": [[e, c] for e, c in self.c.execute(
                    "SELECT elapsed_s,critical_path_s FROM log_elapsed"
                    " WHERE log_key=? ORDER BY idx", (r["log_key"],))]})
        return out

    def pr_lookup(self):
        return {f"{self._repo[rid]}@{sha.hex()}": pr for rid, sha, pr in
                self.c.execute("SELECT repo_id,head_sha,pr FROM pr_lookup"
                               " WHERE snapshot_id=?", (self.sid,))}

    def save_pr_lookup(self, cache):
        """Fold newly resolved fork PRs back into the database."""
        rows = []
        byname = {n: i for i, n in self._repo.items()}
        for k, v in cache.items():
            repo, _, sha = k.partition("@")
            if repo in byname:
                rows.append((self.sid, byname[repo], bytes.fromhex(sha), v))
        self.c.executemany(
            "INSERT OR REPLACE INTO pr_lookup(snapshot_id,repo_id,head_sha,pr)"
            " VALUES(?,?,?,?)", rows)
        self.c.commit()


# One database outgrows GitHub's 100 MB file limit, so the archive is a
# directory of them, each holding a span of snapshots. Nothing queries across
# files: a report covers one snapshot, and trends walks them one at a time.
_INDEX = {}


def db_files(path):
    """The database files behind a --db argument, oldest span first."""
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.db")))
    return [path]


def index_of(path):
    """Which file holds which snapshot, as {stamp: path}."""
    key = os.path.abspath(path)
    if key not in _INDEX:
        out = {}
        for f in db_files(path):
            c = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
            try:
                for (n,) in c.execute("SELECT name FROM snapshot"):
                    out[n] = f
            finally:
                c.close()
        _INDEX[key] = out
    return _INDEX[key]


def snapshots_of(path):
    """Every snapshot the archive holds, oldest first.

    Stamps are `%Y%m%dT%H%M%SZ`, so a lexical sort is chronological.
    """
    return sorted(index_of(path))


def latest_snapshot(db_path):
    """The newest snapshot in a database, by collection time."""
    names = snapshots_of(db_path)
    if not names:
        raise SystemExit(f"{db_path} holds no snapshots")
    return names[-1]


def open_source(db, snapshot=None):
    """Open one snapshot; the newest one when none is named."""
    if not db:
        raise SystemExit("--db is required")
    return DbSource(db, snapshot or latest_snapshot(db))
