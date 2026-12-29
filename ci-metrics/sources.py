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

import duckdb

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

    Everything for a snapshot is fetched in a handful of bulk queries and
    assembled in Python. DuckDB is columnar -- a query per run would be both
    slow and wrong, since a connection holds one result set at a time.
    """

    def __init__(self, db_path, snapshot):
        self.name = snapshot
        # db_path may be one file or a directory of them; writable either way,
        # because lookup_pr() folds a newly resolved fork PR back in.
        self.db_path = index_of(db_path).get(snapshot, db_path)
        self.c = duckdb.connect(self.db_path)
        row = self.c.execute("SELECT id FROM snapshot WHERE name=?",
                             [snapshot]).fetchone()
        if row is None:
            raise KeyError(f"{db_path} holds no snapshot named {snapshot!r}")
        self.sid = row[0]
        self._str = dict(self.c.execute("SELECT id,s FROM str").fetchall())
        self._repo = dict(self.c.execute(
            "SELECT id,full_name FROM repo").fetchall())
        self._wf = {i: self._str.get(p) for i, p in
                    self.c.execute("SELECT id,path_id FROM workflow").fetchall()}
        self._recs = None

    def _s(self, i):
        return self._str.get(i) if i is not None else None

    def _q(self, sql, params=()):
        """Rows as dicts, fetched eagerly."""
        cur = self.c.execute(sql, list(params))
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def _build(self):
        """Assemble both source kinds for this snapshot in one pass."""
        if self._recs is not None:
            return self._recs
        sid = self.sid

        steps = {}
        for r in self._q("SELECT s.job_key,s.number,s.name_id,s.started_off,"
                         "s.completed_off FROM step s"
                         " JOIN job_snapshot js ON js.job_key=s.job_key"
                         " WHERE js.snapshot_id=?"
                         " ORDER BY s.job_key,s.number", (sid,)):
            steps.setdefault(r["job_key"], []).append(r)
        obs_steps = {}
        for r in self._q("SELECT job_key,number,name_id,started_off,"
                         "completed_off FROM step_observation"
                         " WHERE snapshot_id=? ORDER BY job_key,number", (sid,)):
            obs_steps.setdefault(r["job_key"], []).append(r)

        jobs = {}
        for j in self._q(
                "SELECT j.*, js.observed o_seen, js.observed_conclusion_id o_cl,"
                " js.observed_started_at o_sa, js.observed_completed_at o_ca,"
                " js.observed_steps o_steps"
                " FROM job j JOIN job_snapshot js ON js.job_key=j.job_key"
                " WHERE js.snapshot_id=? ORDER BY j.job_key", (sid,)):
            seen = bool(j["o_seen"])
            created = j["created_at"]
            rows = obs_steps.get(j["job_key"], []) if j["o_steps"] \
                else steps.get(j["job_key"], [])
            labels = self._s(j["labels_id"])
            jobs.setdefault(j["run_key"], []).append({
                "id": j["job_id"], "name": self._s(j["name_id"]),
                "labels": labels.split("\x1f") if labels else [],
                "conclusion": self._s(j["o_cl"] if seen else j["conclusion_id"]),
                "created_at": _iso(created),
                "started_at": _iso(j["o_sa"] if seen else j["started_at"]),
                "completed_at": _iso(j["o_ca"] if seen else j["completed_at"]),
                "run_attempt": j["run_attempt"],
                "steps": [{"number": s["number"], "name": self._s(s["name_id"]),
                           "started_at": _iso(None if s["started_off"] is None
                                              else created + s["started_off"]),
                           "completed_at": _iso(None if s["completed_off"] is None
                                                else created + s["completed_off"])}
                          for s in rows]})

        prs = {}
        for r in self._q("SELECT run_key,pr FROM run_pr_snapshot"
                         " WHERE snapshot_id=? ORDER BY run_key,pr", (sid,)):
            prs.setdefault(r["run_key"], []).append(r["pr"])

        out = {1: [], 2: []}
        for bit, ordcol in ((1, "ord_jobs"), (2, "ord_attempts")):
            for r in self._q(
                    "SELECT r.*, rs.observed o_seen,"
                    " rs.observed_conclusion_id o_cl"
                    " FROM run_snapshot rs JOIN run r ON r.run_key=rs.run_key"
                    " WHERE rs.snapshot_id=? AND (rs.source & ?)!=0"
                    f" ORDER BY rs.{ordcol}, r.run_key", (sid, bit)):
                obs = bool(r["o_seen"])
                path = self._wf.get(r["workflow_id"])
                sha = r["head_sha"]
                out[bit].append({
                    "repo": self._repo.get(r["repo_id"]),
                    "workflow": os.path.basename(path) if path else None,
                    "run": {
                        "id": r["run_id"], "path": path,
                        "event": self._s(r["event_id"]),
                        "head_sha": bytes(sha).hex() if sha is not None else None,
                        "head_branch": self._s(r["head_branch_id"]),
                        "run_attempt": r["run_attempt"],
                        "created_at": _iso(
                            r["created_at_attempts"] if (bit == 2 and
                            r["created_at_attempts"] is not None)
                            else r["created_at"]),
                        "run_started_at": _iso(r["run_started_at"]),
                        "conclusion": self._s(
                            r["o_cl"] if obs else r["conclusion_id"]),
                        "prs": prs.get(r["run_key"], [])},
                    "jobs": jobs.get(r["run_key"], [])})
        self._recs = out
        return out

    def records(self):
        return self._build()[1]

    def attempts(self):
        return self._build()[2]

    def logs(self):
        ex, el = {}, {}
        for r in self._q("SELECT e.log_key,e.executed,e.total FROM log_executed e"
                         " JOIN log_sample l ON l.log_key=e.log_key"
                         " WHERE l.snapshot_id=? ORDER BY e.log_key,e.idx",
                         (self.sid,)):
            ex.setdefault(r["log_key"], []).append([r["executed"], r["total"]])
        for r in self._q("SELECT e.log_key,e.elapsed_s,e.critical_path_s"
                         " FROM log_elapsed e JOIN log_sample l"
                         " ON l.log_key=e.log_key WHERE l.snapshot_id=?"
                         " ORDER BY e.log_key,e.idx", (self.sid,)):
            el.setdefault(r["log_key"], []).append(
                [r["elapsed_s"], r["critical_path_s"]])
        return [{"cat": self._s(r["cat_id"]), "job_id": r["job_id"],
                 "completed_at": _iso(r["completed_at"]),
                 "executed": ex.get(r["log_key"], []),
                 "elapsed": el.get(r["log_key"], [])}
                for r in self._q("SELECT * FROM log_sample WHERE snapshot_id=?"
                                 " ORDER BY log_key", (self.sid,))]

    def pr_lookup(self):
        return {f"{self._repo[rid]}@{bytes(sha).hex()}": pr for rid, sha, pr in
                self.c.execute("SELECT repo_id,head_sha,pr FROM pr_lookup"
                               " WHERE snapshot_id=?", [self.sid]).fetchall()}

    def save_pr_lookup(self, cache):
        """Fold newly resolved fork PRs back into the database."""
        byname = {n: i for i, n in self._repo.items()}
        rows = []
        for k, v in cache.items():
            repo, _, sha = k.partition("@")
            if repo in byname:
                rows.append((self.sid, byname[repo], bytes.fromhex(sha), v))
        if not rows:
            return
        for r in rows:
            self.c.execute("DELETE FROM pr_lookup WHERE snapshot_id=?"
                           " AND repo_id=? AND head_sha=?", [r[0], r[1], r[2]])
        self.c.executemany(
            "INSERT INTO pr_lookup(snapshot_id,repo_id,head_sha,pr)"
            " VALUES(?,?,?,?)", rows)


# One database outgrows GitHub's 100 MB file limit, so the archive is a
# directory of them, each holding a span of snapshots. Nothing queries across
# files: a report covers one snapshot, and trends walks them one at a time.
_INDEX = {}


def db_files(path):
    """The database files behind a --db argument, oldest span first."""
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.duckdb")))
    return [path]


def index_of(path):
    """Which file holds which snapshot, as {stamp: path}."""
    key = os.path.abspath(path)
    if key not in _INDEX:
        out = {}
        for f in db_files(path):
            c = duckdb.connect(f, read_only=True)
            try:
                for (n,) in c.execute("SELECT name FROM snapshot").fetchall():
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
