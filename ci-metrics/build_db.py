#!/usr/bin/env python3
"""Build a normalized SQLite database from collected ci-metrics snapshots.

Holds what the report and the dashboard read, and nothing else: the field set
is collect.py's RUN_KEYS/JOB_KEYS/STEP_KEYS. Re-adding a field means adding it
there, here, and in sources.py, then rebuilding.

Reads `data/<stamp>/` directories as the collectors write them (`--data`), or
out of a git ref holding the same layout (`--repo`/`--ref`, how the database
was first seeded from the retired ci-metrics-data branch).

The build is deterministic and append-only: snapshots are processed in
chronological order and surrogate keys are handed out in first-seen order, so
rebuilding with one extra snapshot leaves every previously written row at the
same key. That is what lets consecutive nightly builds delta against each
other in git.

  python3 build_db.py --data $RUNNER_TEMP --out ci_metrics.db --append
"""
import argparse
import calendar
import glob
import json
import os
import sqlite3
import subprocess
import sys
import time

SCHEMA = """
PRAGMA journal_mode = OFF;
PRAGMA synchronous = OFF;

-- Interned strings. Every repeated label in the dataset (step names, job
-- names, branches, conclusions) is stored once here.
--
-- Deliberately no UNIQUE on s: uniqueness is enforced by the builder's
-- in-memory map. A UNIQUE index here would be a btree keyed by the string,
-- so each night's new strings would land on random pages throughout the
-- index and dirty them. Without it the table is pure append, which is what
-- keeps the nightly git delta small.
CREATE TABLE str(id INTEGER PRIMARY KEY, s TEXT NOT NULL);

CREATE TABLE snapshot(
  id           INTEGER PRIMARY KEY,
  name         TEXT NOT NULL UNIQUE,   -- e.g. 20261224T034954Z
  collected_at INTEGER                 -- unix seconds, parsed from name
);

CREATE TABLE repo(id INTEGER PRIMARY KEY, full_name TEXT NOT NULL UNIQUE);

CREATE TABLE workflow(
  id      INTEGER PRIMARY KEY,
  repo_id INTEGER NOT NULL REFERENCES repo(id),
  path_id INTEGER NOT NULL REFERENCES str(id),   -- .github/workflows/x.yml
  UNIQUE(repo_id, path_id)
);

-- One row per (github run id, attempt). attempts.jsonl carries earlier
-- attempts of re-run workflows, which share a run id with the latest attempt.
CREATE TABLE run(
  run_key             INTEGER PRIMARY KEY,
  run_id              INTEGER NOT NULL,
  run_attempt         INTEGER NOT NULL,
  repo_id             INTEGER NOT NULL REFERENCES repo(id),
  workflow_id         INTEGER REFERENCES workflow(id),
  event_id            INTEGER REFERENCES str(id),
  head_sha            BLOB,            -- 20 raw bytes, not 40 hex chars
  head_branch_id      INTEGER REFERENCES str(id),
  created_at          INTEGER,
  -- The runs API and the attempts API disagree by a second on created_at for
  -- the same run and attempt. created_at is the runs-API value; this is the
  -- attempts-API one, and is NULL when they agree.
  created_at_attempts INTEGER,
  run_started_at      INTEGER,
  conclusion_id       INTEGER REFERENCES str(id),
  is_attempt          INTEGER NOT NULL DEFAULT 0,  -- 1 = from attempts.jsonl
  UNIQUE(run_id, run_attempt)
);

-- A run's state can change between overlapping windows. run holds the final
-- observation; `observed` marks a snapshot that saw an earlier, different one,
-- and the observed_* columns hold it. A flag rather than a NULL check, because
-- the superseded value is itself often NULL.
CREATE TABLE run_snapshot(
  run_key     INTEGER NOT NULL REFERENCES run(run_key),
  snapshot_id INTEGER NOT NULL REFERENCES snapshot(id),
  observed               INTEGER NOT NULL DEFAULT 0,
  observed_conclusion_id INTEGER REFERENCES str(id),
  -- Position in the snapshot's file. Report tables sort with ties, so the
  -- original record order has to come back with the records.
  ord_jobs               INTEGER,
  ord_attempts           INTEGER,
  source                 INTEGER NOT NULL DEFAULT 0,  -- bit1 jobs.jsonl,
                                                      -- bit2 attempts.jsonl
  PRIMARY KEY(run_key, snapshot_id)
) WITHOUT ROWID;

CREATE TABLE run_pr(
  run_key INTEGER NOT NULL REFERENCES run(run_key),
  pr      INTEGER NOT NULL,
  PRIMARY KEY(run_key, pr)
) WITHOUT ROWID;

-- The PR set each snapshot saw. GitHub drops the association once a PR closes,
-- so run_pr keeps the union (the better answer for analysis) while this table
-- reproduces a given day's view. No rows for a sighting means an empty set.
CREATE TABLE run_pr_snapshot(
  run_key     INTEGER NOT NULL REFERENCES run(run_key),
  snapshot_id INTEGER NOT NULL REFERENCES snapshot(id),
  pr          INTEGER NOT NULL,
  PRIMARY KEY(run_key, snapshot_id, pr)
) WITHOUT ROWID;

-- job_id carries no UNIQUE; the builder dedups in memory. Use --indexes to
-- add a lookup index for interactive querying.
CREATE TABLE job(
  job_key       INTEGER PRIMARY KEY,
  job_id        INTEGER NOT NULL,
  run_key       INTEGER NOT NULL REFERENCES run(run_key),
  name_id       INTEGER REFERENCES str(id),
  labels_id     INTEGER REFERENCES str(id),  -- joined with \x1f
  conclusion_id INTEGER REFERENCES str(id),
  created_at    INTEGER,
  started_at    INTEGER,
  completed_at  INTEGER,
  run_attempt   INTEGER
);

-- Which snapshots' records contained a given job, and the state that snapshot
-- saw when it differs from the state the job row now carries.
CREATE TABLE job_snapshot(
  job_key     INTEGER NOT NULL REFERENCES job(job_key),
  snapshot_id INTEGER NOT NULL REFERENCES snapshot(id),
  observed               INTEGER NOT NULL DEFAULT 0,
  observed_conclusion_id INTEGER REFERENCES str(id),
  observed_started_at    INTEGER,
  observed_completed_at  INTEGER,
  -- 1 = this snapshot's steps are in step_observation, even if it saw none
  observed_steps         INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY(job_key, snapshot_id)
) WITHOUT ROWID;

-- Step timestamps are stored as offsets in seconds from the parent job's
-- created_at, which keeps them 1-2 byte integers instead of 4. Use the
-- step_abs view for absolute unix times.
CREATE TABLE step(
  job_key       INTEGER NOT NULL REFERENCES job(job_key),
  number        INTEGER NOT NULL,
  name_id       INTEGER REFERENCES str(id),
  started_off   INTEGER,
  completed_off INTEGER,
  PRIMARY KEY(job_key, number)
) WITHOUT ROWID;

-- The step rows a snapshot saw, written only for the rare job re-sighted
-- while a step was still running.
CREATE TABLE step_observation(
  job_key       INTEGER NOT NULL REFERENCES job(job_key),
  snapshot_id   INTEGER NOT NULL REFERENCES snapshot(id),
  number        INTEGER NOT NULL,
  name_id       INTEGER REFERENCES str(id),
  started_off   INTEGER,
  completed_off INTEGER,
  PRIMARY KEY(job_key, snapshot_id, number)
) WITHOUT ROWID;

-- Sampled bazel log parses: 'Executed X out of Y tests' and
-- 'Elapsed time: Ns, Critical Path: Ms'. One job can hold several of each.
CREATE TABLE log_sample(
  log_key      INTEGER PRIMARY KEY,
  snapshot_id  INTEGER NOT NULL REFERENCES snapshot(id),
  cat_id       INTEGER REFERENCES str(id),
  job_id       INTEGER,
  completed_at INTEGER,
  UNIQUE(snapshot_id, job_id)
);

CREATE TABLE log_executed(
  log_key  INTEGER NOT NULL REFERENCES log_sample(log_key),
  idx      INTEGER NOT NULL,
  executed INTEGER,
  total    INTEGER,
  PRIMARY KEY(log_key, idx)
) WITHOUT ROWID;

CREATE TABLE log_elapsed(
  log_key         INTEGER NOT NULL REFERENCES log_sample(log_key),
  idx             INTEGER NOT NULL,
  elapsed_s       REAL,
  critical_path_s REAL,
  PRIMARY KEY(log_key, idx)
) WITHOUT ROWID;

-- report.py's cached head_sha -> PR number lookup. pr is NULL when the commit
-- belongs to no PR (a push to main).
CREATE TABLE pr_lookup(
  snapshot_id INTEGER NOT NULL REFERENCES snapshot(id),
  repo_id     INTEGER NOT NULL REFERENCES repo(id),
  head_sha    BLOB NOT NULL,
  pr          INTEGER,
  PRIMARY KEY(snapshot_id, repo_id, head_sha)
) WITHOUT ROWID;
"""

VIEWS = """
CREATE VIEW step_abs AS
SELECT s.job_key, s.number,
       sn.s AS name,
       j.created_at + s.started_off   AS started_at,
       j.created_at + s.completed_off AS completed_at,
       s.completed_off - s.started_off AS duration_s
FROM step s
JOIN job j ON j.job_key = s.job_key
LEFT JOIN str sn ON sn.id = s.name_id;

CREATE VIEW run_v AS
SELECT r.run_key, r.run_id, r.run_attempt,
       rp.full_name AS repo,
       wp.s AS workflow_path,
       ev.s AS event,
       lower(hex(r.head_sha)) AS head_sha,
       hb.s AS head_branch,
       r.created_at, r.run_started_at,
       cl.s AS conclusion,
       r.is_attempt
FROM run r
JOIN repo rp ON rp.id = r.repo_id
LEFT JOIN workflow w ON w.id = r.workflow_id
LEFT JOIN str wp ON wp.id = w.path_id
LEFT JOIN str ev ON ev.id = r.event_id
LEFT JOIN str hb ON hb.id = r.head_branch_id
LEFT JOIN str cl ON cl.id = r.conclusion_id;

CREATE VIEW job_v AS
SELECT j.job_key, j.job_id, j.run_key,
       nm.s AS name, lb.s AS labels,
       cl.s AS conclusion,
       j.created_at, j.started_at, j.completed_at, j.run_attempt,
       j.started_at   - j.created_at AS queue_s,
       j.completed_at - j.started_at AS run_s
FROM job j
LEFT JOIN str nm ON nm.id = j.name_id
LEFT JOIN str lb ON lb.id = j.labels_id
LEFT JOIN str cl ON cl.id = j.conclusion_id;
"""

# Without these, reading one snapshot back scans the whole job table per run,
# so they are part of the artifact rather than an option. Every other lookup
# the reader makes is already served by a primary key.
CORE_INDEXES = """
CREATE INDEX IF NOT EXISTS ix_job_run      ON job(run_key);
CREATE INDEX IF NOT EXISTS ix_runsnap_snap ON run_snapshot(snapshot_id);
CREATE INDEX IF NOT EXISTS ix_logsmp_snap  ON log_sample(snapshot_id);
"""

# Extra indexes for ad-hoc querying, off by default: they cost real space in an
# archive that is otherwise read a snapshot at a time.
INDEXES = """
CREATE INDEX IF NOT EXISTS ix_run_repo_created ON run(repo_id, created_at);
CREATE INDEX IF NOT EXISTS ix_run_head_sha     ON run(head_sha);
CREATE INDEX IF NOT EXISTS ix_job_id           ON job(job_id);
CREATE INDEX IF NOT EXISTS ix_job_completed    ON job(completed_at);
CREATE INDEX IF NOT EXISTS ix_str_s            ON str(s);
"""


def ts(s):
    """ISO-8601 Z string -> unix seconds."""
    if not s:
        return None
    try:
        return calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ"))
    except ValueError:
        return None



def snap_ts(name):
    try:
        return calendar.timegm(time.strptime(name, "%Y%m%dT%H%M%SZ"))
    except ValueError:
        return None


def sha_blob(h):
    if not h:
        return None
    try:
        return bytes.fromhex(h)
    except ValueError:
        return None


class Git:
    def __init__(self, repo, ref):
        self.repo = repo
        self.ref = ref

    def _run(self, args):
        p = subprocess.run(["git", "-C", self.repo] + args,
                           capture_output=True, check=True)
        return p.stdout

    def listdir(self, path):
        out = self._run(["ls-tree", "--name-only", self.ref, path]).decode()
        return [l for l in out.split("\n") if l]

    def show(self, path):
        return self._run(["show", f"{self.ref}:{path}"])


class Dir:
    """The same two reads as Git, against a directory holding `data/<stamp>/`.

    This is how a freshly collected snapshot gets in: `collect.py` and friends
    write a directory, and the database ingests it without it ever being
    committed anywhere.
    """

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


class Builder:
    def __init__(self, con):
        self.con = con
        self.cur = con.cursor()
        self._str = {}
        self._repo = {}
        self._wf = {}
        self._run = {}     # (run_id, attempt) -> run_key
        self._runstate = {}  # run_key -> (status_id, conclusion_id, updated_at)
        self._lastprs = {}   # run_key -> PR set the snapshot being read saw
        self._runcreated = {}  # run_key -> (created_at, came from attempts API)
        self._job = {}     # (run_key, job_id) -> job_key
        self._jobstate = {}   # job_key -> volatile job fields
        self._jobcreated = {}  # job_key -> created_at, for step offsets
        self._stepstate = {}   # job_key -> step rows as last written
        self._next = {"str": 1, "run": 1, "job": 1, "log": 1}

    def load_state(self):
        """Reload the builder's key maps from an existing database.

        Append mode must hand out exactly the keys a full rebuild would, so it
        reads back every id it has already assigned.
        """
        c = self.cur
        self._str = {s: i for i, s in c.execute("SELECT id,s FROM str")}
        self._repo = {n: i for i, n in c.execute("SELECT id,full_name FROM repo")}
        self._wf = {(r, p): i for i, r, p in c.execute(
            "SELECT w.id,w.repo_id,s.s FROM workflow w JOIN str s ON s.id=w.path_id")}
        self._run = {(r, a): k for k, r, a in c.execute(
            "SELECT run_key,run_id,run_attempt FROM run")}
        self._job = {(r, j): k for k, r, j in c.execute(
            "SELECT job_key,run_key,job_id FROM job")}
        self._jobstate = {k: tuple(r) for k, *r in c.execute(
            "SELECT job_key,conclusion_id,started_at,completed_at FROM job")}
        self._jobcreated = {k: t for k, t in c.execute(
            "SELECT job_key,created_at FROM job")}
        # Every known job needs an entry, including the ones with no steps
        # yet: an empty list is a real observation, a missing key is not.
        self._stepstate = {k: [] for k in self._jobcreated}
        for k, n, nm, so, co in c.execute(
                "SELECT job_key,number,name_id,started_off,completed_off"
                " FROM step ORDER BY job_key,number"):
            self._stepstate[k].append((k, n, nm, so, co))
        self._runstate = {k: v for k, v in c.execute(
            "SELECT run_key,conclusion_id FROM run")}
        self._lastprs = {}
        self._runcreated = {k: (t, False) for k, t in c.execute(
            "SELECT run_key,created_at FROM run")}
        nxt = lambda q: (c.execute(q).fetchone()[0] or 0) + 1
        self._next = {"str": nxt("SELECT max(id) FROM str"),
                      "run": nxt("SELECT max(run_key) FROM run"),
                      "job": nxt("SELECT max(job_key) FROM job"),
                      "log": nxt("SELECT max(log_key) FROM log_sample"),
}

    def s(self, v):
        """Intern a string, returning its id. None passes through."""
        if v is None:
            return None
        i = self._str.get(v)
        if i is None:
            i = self._next["str"]
            self._next["str"] = i + 1
            self._str[v] = i
            self.cur.execute("INSERT INTO str(id,s) VALUES(?,?)", (i, v))
        return i

    def repo(self, full_name):
        i = self._repo.get(full_name)
        if i is None:
            i = len(self._repo) + 1
            self._repo[full_name] = i
            self.cur.execute("INSERT INTO repo(id,full_name) VALUES(?,?)",
                             (i, full_name))
        return i


    def workflow(self, repo_id, path):
        key = (repo_id, path)
        i = self._wf.get(key)
        if i is None:
            i = len(self._wf) + 1
            self._wf[key] = i
            self.cur.execute(
                "INSERT INTO workflow(id,repo_id,path_id) VALUES(?,?,?)",
                (i, repo_id, self.s(path)))
        return i



    def _note_prs(self, rk, rec_run):
        self._lastprs[rk] = sorted({p for p in (rec_run.get("prs") or [])})

    def _observe(self, rk, rec_run):
        """Record a re-sighting of a run whose state may have advanced.

        The run row moves to the newer state and the superseded one is pushed
        down onto the snapshot rows that actually saw it, so no observation is
        lost. `observed` is the marker, because the old value is often NULL.
        """
        new = self.s(rec_run.get("conclusion"))
        old = self._runstate.get(rk)
        if old == new:
            return
        self.cur.execute(
            "UPDATE run_snapshot SET observed=1, observed_conclusion_id=?"
            " WHERE run_key=? AND observed=0", (old, rk))
        self.cur.execute("UPDATE run SET conclusion_id=? WHERE run_key=?",
                         (new, rk))
        self._runstate[rk] = new

    def _note_prs(self, rk, rec_run):
        self._lastprs[rk] = sorted({p for p in (rec_run.get("prs") or [])})

    def add_run(self, repo_id, rec_run, is_attempt):
        """Insert a run if new; return its surrogate key."""
        rid, att = rec_run["id"], rec_run.get("run_attempt") or 1
        key = (rid, att)
        rk = self._run.get(key)
        if rk is not None:
            self._observe(rk, rec_run)
            self._note_prs(rk, rec_run)
            c_new = ts(rec_run.get("created_at"))
            c_old, c_from_att = self._runcreated.get(rk, (None, False))
            if c_new is not None and c_new != c_old:
                if is_attempt:
                    self.cur.execute(
                        "UPDATE run SET created_at_attempts=? WHERE run_key=?",
                        (c_new, rk))
                elif c_from_att:
                    # run.created_at should hold the runs-API value; the one
                    # already there came from attempts, so move it aside.
                    self.cur.execute(
                        "UPDATE run SET created_at=?, created_at_attempts=?"
                        " WHERE run_key=?", (c_new, c_old, rk))
                    self._runcreated[rk] = (c_new, False)
            return rk
        rk = self._next["run"]
        self._next["run"] = rk + 1
        self._run[key] = rk
        self.cur.execute(
            "INSERT INTO run(run_key,run_id,run_attempt,repo_id,workflow_id,"
            "event_id,head_sha,head_branch_id,created_at,run_started_at,"
            "conclusion_id,is_attempt) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (rk, rid, att, repo_id,
             self.workflow(repo_id, rec_run.get("path")),
             self.s(rec_run.get("event")), sha_blob(rec_run.get("head_sha")),
             self.s(rec_run.get("head_branch")), ts(rec_run.get("created_at")),
             ts(rec_run.get("run_started_at")),
             self.s(rec_run.get("conclusion")), 1 if is_attempt else 0))
        self._runstate[rk] = self.s(rec_run.get("conclusion"))
        self._runcreated[rk] = (ts(rec_run.get("created_at")), bool(is_attempt))
        self._note_prs(rk, rec_run)
        return rk

    def _jstate(self, j):
        return (self.s(j.get("conclusion")), ts(j.get("started_at")),
                ts(j.get("completed_at")))

    def _steprows(self, jk, j, created):
        out = []
        for st in j.get("steps") or []:
            s0, s1 = ts(st.get("started_at")), ts(st.get("completed_at"))
            out.append((jk, st.get("number"), self.s(st.get("name")),
                        None if (s0 is None or created is None) else s0 - created,
                        None if (s1 is None or created is None) else s1 - created))
        return out

    def _observe_steps(self, jk, j):
        """Preserve the step rows earlier snapshots saw, if they have changed."""
        created = self._jobcreated.get(jk)
        new = self._steprows(jk, j, created)
        old = self._stepstate.get(jk)
        if old == new:
            return
        if old is not None:
            # Snapshots already carrying their own copy keep it; every other
            # snapshot that saw this job saw what `step` held until now. An
            # empty `old` is a real observation (a job still queued), so the
            # flag is what marks it, not the presence of rows.
            targets = [s for (s,) in self.cur.execute(
                "SELECT snapshot_id FROM job_snapshot"
                " WHERE job_key=? AND observed_steps=0", (jk,))]
            self.cur.executemany(
                "UPDATE job_snapshot SET observed_steps=1"
                " WHERE job_key=? AND snapshot_id=?", [(jk, s) for s in targets])
            self.cur.executemany(
                "INSERT OR IGNORE INTO step_observation(job_key,snapshot_id,"
                "number,name_id,started_off,completed_off) VALUES(?,?,?,?,?,?)",
                [(jk, sid, r[1], r[2], r[3], r[4])
                 for sid in targets for r in old])
        self.cur.execute("DELETE FROM step WHERE job_key=?", (jk,))
        self.cur.executemany(
            "INSERT OR IGNORE INTO step(job_key,number,name_id,"
            "started_off,completed_off) VALUES(?,?,?,?,?)", new)
        self._stepstate[jk] = new

    def add_job(self, rk, j):
        jid = j["id"]
        jk = self._job.get((rk, jid))
        if jk is not None:
            new = self._jstate(j)
            old = self._jobstate.get(jk)
            if old != new:
                self.cur.execute(
                    "UPDATE job_snapshot SET observed=1,"
                    " observed_conclusion_id=?, observed_started_at=?,"
                    " observed_completed_at=?"
                    " WHERE job_key=? AND observed=0", (*old, jk))
                self.cur.execute(
                    "UPDATE job SET conclusion_id=?, started_at=?,"
                    " completed_at=? WHERE job_key=?", (*new, jk))
                self._jobstate[jk] = new
            self._observe_steps(jk, j)
            return jk
        jk = self._next["job"]
        self._next["job"] = jk + 1
        self._job[(rk, jid)] = jk
        created = ts(j.get("created_at"))
        labels = j.get("labels") or []
        self.cur.execute(
            "INSERT INTO job(job_key,job_id,run_key,name_id,labels_id,"
            "conclusion_id,created_at,started_at,completed_at,run_attempt)"
            " VALUES(?,?,?,?,?,?,?,?,?,?)",
            (jk, jid, rk, self.s(j.get("name")),
             self.s("\x1f".join(labels) if labels else None),
             self.s(j.get("conclusion")), created,
             ts(j.get("started_at")), ts(j.get("completed_at")),
             j.get("run_attempt")))
        self._jobstate[jk] = self._jstate(j)
        self._jobcreated[jk] = created
        rows = self._steprows(jk, j, created)
        self._stepstate[jk] = rows
        if rows:
            self.cur.executemany(
                "INSERT OR IGNORE INTO step(job_key,number,name_id,"
                "started_off,completed_off) VALUES(?,?,?,?,?)",
                rows)
        return jk


# ---- SQLite <-> DuckDB ------------------------------------------------------
# DuckDB is the published format: far smaller, far faster to query, and much
# cheaper per night in git. It is useless for building, though -- it is
# columnar, and row-at-a-time inserts measured ~380x slower than SQLite on this
# workload. So ingest stays on SQLite and the two are converted around it.

def table_names(con):
    return [r[0] for r in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
        " AND name NOT LIKE 'sqlite_%' ORDER BY name")]


def to_duckdb(sqlite_path, duck_path):
    """Publish a built SQLite database as DuckDB. Bulk, so it is fast."""
    import duckdb
    if os.path.exists(duck_path):
        os.remove(duck_path)
    con = sqlite3.connect(sqlite_path)
    tabs = table_names(con)
    con.close()
    d = duckdb.connect(duck_path)
    try:
        d.execute("INSTALL sqlite; LOAD sqlite;")
        d.execute(f"ATTACH '{sqlite_path}' AS s (TYPE sqlite)")
        for t in tabs:
            d.execute(f'CREATE TABLE "{t}" AS SELECT * FROM s."{t}"')
        d.execute("CHECKPOINT")
    finally:
        d.close()


def to_sqlite(duck_path, sqlite_path):
    """Load a published DuckDB back into a SQLite database to append to.

    The schema is recreated from SCHEMA rather than copied: DuckDB's CREATE
    TABLE AS SELECT carries the rows but not the primary keys, and the builder
    leans on those for INSERT OR IGNORE. Copying rows into a correct schema is
    the whole point of this function.
    """
    import duckdb
    if os.path.exists(sqlite_path):
        os.remove(sqlite_path)
    con = sqlite3.connect(sqlite_path)
    con.executescript(SCHEMA)
    con.commit()
    tabs = table_names(con)
    d = duckdb.connect(duck_path, read_only=True)
    try:
        have = {r[0] for r in d.execute(
            "SELECT table_name FROM duckdb_tables()").fetchall()}
        for t in tabs:
            if t not in have:
                continue
            cur = d.execute(f'SELECT * FROM "{t}"')
            cols = [c[0] for c in cur.description]
            rows = cur.fetchall()
            if not rows:
                continue
            ph = ",".join("?" * len(cols))
            con.executemany(
                f'INSERT INTO "{t}"({",".join(cols)}) VALUES({ph})', rows)
    finally:
        d.close()
    con.commit()
    con.close()


def partition_files(d):
    """Partitions oldest-span first. Names sort chronologically by design."""
    return sorted(glob.glob(os.path.join(d, "*.duckdb")))


def duck_snapshots(path):
    import duckdb
    d = duckdb.connect(path, read_only=True)
    try:
        return {r[0] for r in d.execute("SELECT name FROM snapshot").fetchall()}
    finally:
        d.close()


def partitioned(a, g, snaps):
    """Append each missing snapshot to the archive, rolling over by size.

    The published files are DuckDB; ingest runs on a SQLite staging copy
    because DuckDB cannot take row-at-a-time writes at any useful speed. A
    partition is loaded into staging once, every snapshot bound for it is
    appended, and it is republished after each one so the size check that
    decides rollover sees the real file.

    A snapshot goes into the newest partition until that passes --max-mb, and
    into a fresh one after that. The size is checked after each snapshot, so a
    partition settles one snapshot's worth above the limit, not below it --
    which is why the default is 90 and not 100. Nothing ever moves between
    partitions, so every closed one keeps its bytes and costs nothing to push
    again.
    """
    os.makedirs(a.partition_dir, exist_ok=True)
    have = set()
    for f in partition_files(a.partition_dir):
        have |= duck_snapshots(f)
    todo = [s for s in snaps if s not in have]
    if not todo:
        print(f"{a.partition_dir}: already holds all {len(snaps)} snapshot(s)")
        return

    limit = a.max_mb * 1024 * 1024
    staging = os.path.join(a.partition_dir, ".staging.sqlite")
    i = 0
    while i < len(todo):
        files = partition_files(a.partition_dir)
        newest = files[-1] if files else None
        if newest and os.path.getsize(newest) < limit:
            target, fresh = newest, False
            to_sqlite(target, staging)
        else:
            target = os.path.join(a.partition_dir,
                                  f"ci_metrics-{todo[i]}.duckdb")
            fresh = True
            if os.path.exists(staging):
                os.remove(staging)
            if newest and not a.quiet:
                print(f"{os.path.basename(newest)} passed {a.max_mb} MB; "
                      f"starting {os.path.basename(target)}")
        first = True
        while i < len(todo):
            stamp = todo[i]
            quiet, a.quiet = a.quiet, True
            ingest(a, g, [stamp], staging, append=not (fresh and first))
            a.quiet = quiet
            to_duckdb(staging, target)
            i += 1
            first = False
            if not a.quiet:
                print(f"  {stamp} -> {os.path.basename(target)} "
                      f"({os.path.getsize(target) / 1048576:.1f} MB)")
            if os.path.getsize(target) >= limit:
                break
    if os.path.exists(staging):
        os.remove(staging)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="a directory holding data/<stamp>/, as the "
                                   "collectors write it")
    ap.add_argument("--repo", help="path to a git checkout, to read --ref from")
    ap.add_argument("--ref", help="a git ref holding data/<stamp>/ "
                                  "(the retired ci-metrics-data layout)")
    ap.add_argument("--out", help="the database file to write")
    ap.add_argument("--partition-dir", metavar="DIR",
                    help="a directory of partitions instead of one --out file. "
                         "Appends to the newest one, starting a fresh partition "
                         "once it passes --max-mb. This is what the nightly uses.")
    ap.add_argument("--max-mb", type=int, default=90,
                    help="roll over to a new partition once it passes this "
                         "size. The check runs before each snapshot, so a "
                         "partition settles just over the limit, not under it; "
                         "the default leaves room beneath GitHub's 100 MB "
                         "hard cap for a file.")
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N snapshots (chronological)")
    ap.add_argument("--only", action="append", metavar="PREFIX",
                    help="only snapshots whose stamp starts with PREFIX, e.g. "
                         "202611 for one month. Repeatable. This is how a "
                         "partition is built.")
    ap.add_argument("--page-size", type=int, default=8192,
                    help="SQLite page size for a freshly created database. "
                         "8192 measured ~0.31 MB of git delta per night "
                         "against 4096's ~0.40 MB, for the same file size; "
                         "the file itself is not compressed, because a "
                         "compressed one cannot be delta'd and would cost its "
                         "whole size every night.")
    ap.add_argument("--indexes", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--append", action="store_true",
                    help="ingest only snapshots missing from an existing --out, "
                         "leaving already-written pages untouched")
    a = ap.parse_args()
    if not a.out and not a.partition_dir:
        raise SystemExit("one of --out or --partition-dir is required")

    if a.data:
        g = Dir(a.data)
    elif a.ref:
        if not a.repo:
            raise SystemExit("--ref needs --repo")
        g = Git(a.repo, a.ref)
    else:
        raise SystemExit("one of --data or --ref is required")
    snaps = sorted(p.split("/", 1)[1] for p in g.listdir("data/"))
    if a.only:
        snaps = [s for s in snaps if any(s.startswith(p) for p in a.only)]
    if a.limit:
        snaps = snaps[:a.limit]

    if a.partition_dir:
        return partitioned(a, g, snaps)
    return ingest(a, g, snaps, a.out, a.append)


def ingest(a, g, snaps, out, append):
    """Write `snaps` into the database at `out`, creating or appending."""
    if append and os.path.exists(out):
        con = sqlite3.connect(out)
        con.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;")
        for v in ("step_abs", "run_v", "job_v"):
            con.execute(f"DROP VIEW IF EXISTS {v}")
        b = Builder(con)
        b.load_state()
        have = {n for (n,) in con.execute("SELECT name FROM snapshot")}
        next_sid = (con.execute("SELECT max(id) FROM snapshot").fetchone()[0] or 0) + 1
        snaps = [s for s in snaps if s not in have]
    else:
        append = False
        if os.path.exists(out):
            os.remove(out)
        con = sqlite3.connect(out)
        con.execute(f"PRAGMA page_size={a.page_size}")
        con.executescript(SCHEMA)
        b = Builder(con)
        next_sid = 1

    for n, snap in enumerate(snaps):
        base = f"data/{snap}"
        sid = next_sid + n
        b.cur.execute("INSERT INTO snapshot(id,name,collected_at) VALUES(?,?,?)",
                      (sid, snap, snap_ts(snap)))
        files = [p.split("/")[-1] for p in g.listdir(base + "/")]

        # runs--*.json is only collect.py's resume cache; everything it
        # carried beyond jobs.jsonl was archival and is no longer kept.
        seen_runs = {}
        seen_jobs = set()
        order = {}
        for fname, is_att in (("jobs.jsonl", False), ("attempts.jsonl", True)):
            if fname not in files:
                continue
            for idx, line in enumerate(g.show(f"{base}/{fname}").splitlines()):
                if not line.strip():
                    continue
                rec = json.loads(line)
                rk = b.add_run(b.repo(rec["repo"]), rec["run"], is_att)
                seen_runs[rk] = seen_runs.get(rk, 0) | (2 if is_att else 1)
                order.setdefault((rk, is_att), idx)
                for j in rec.get("jobs") or []:
                    seen_jobs.add(b.add_job(rk, j))

        b.cur.executemany(
            "INSERT OR IGNORE INTO run_snapshot(run_key,snapshot_id,ord_jobs,"
            "ord_attempts,source) VALUES(?,?,?,?,?)",
            [(rk, sid, order.get((rk, False)), order.get((rk, True)),
              seen_runs[rk]) for rk in sorted(seen_runs)])
        b.cur.executemany(
            "INSERT OR IGNORE INTO run_pr_snapshot(run_key,snapshot_id,pr)"
            " VALUES(?,?,?)",
            [(rk, sid, pr) for rk in sorted(seen_runs)
             for pr in b._lastprs.get(rk) or []])
        b._lastprs.clear()
        b.cur.executemany(
            "INSERT OR IGNORE INTO job_snapshot(job_key,snapshot_id) VALUES(?,?)",
            [(jk, sid) for jk in sorted(seen_jobs)])

        if "logs.jsonl" in files:
            for line in g.show(f"{base}/logs.jsonl").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                lk = b._next["log"]
                b._next["log"] = lk + 1
                b.cur.execute(
                    "INSERT OR IGNORE INTO log_sample(log_key,snapshot_id,"
                    "cat_id,job_id,completed_at) VALUES(?,?,?,?,?)",
                    (lk, sid, b.s(r.get("cat")), r.get("job_id"),
                     ts(r.get("completed_at"))))
                b.cur.executemany(
                    "INSERT OR IGNORE INTO log_executed(log_key,idx,executed,total)"
                    " VALUES(?,?,?,?)",
                    [(lk, i, e, t) for i, (e, t) in enumerate(r.get("executed") or [])])
                b.cur.executemany(
                    "INSERT OR IGNORE INTO log_elapsed(log_key,idx,elapsed_s,"
                    "critical_path_s) VALUES(?,?,?,?)",
                    [(lk, i, e, c) for i, (e, c) in enumerate(r.get("elapsed") or [])])

        if "pr_lookup.json" in files:
            rows = []
            for k, v in json.loads(g.show(f"{base}/pr_lookup.json")).items():
                repo_fn, _, sha = k.partition("@")
                sb = sha_blob(sha)
                if sb:
                    rows.append((sid, b.repo(repo_fn), sb, v))
            b.cur.executemany(
                "INSERT OR IGNORE INTO pr_lookup(snapshot_id,repo_id,head_sha,pr)"
                " VALUES(?,?,?,?)",
                rows)

        con.commit()
        if not a.quiet:
            print(f"[{n + 1}/{len(snaps)}] {snap}", flush=True)

    con.executescript(VIEWS)
    con.executescript(CORE_INDEXES)
    if a.indexes:
        con.executescript(INDEXES)
    con.commit()
    # VACUUM rewrites every page and would destroy the delta against last
    # night's file, so it only runs on a full rebuild.
    if not append:
        con.execute("VACUUM")
    con.close()
    if not a.quiet:
        print(f"wrote {out}  {os.path.getsize(out)/1048576:.1f} MB")


if __name__ == "__main__":
    main()
