#!/usr/bin/env python3
# Copyright 2026 The OpenXLA Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
#
# Resolve a ROCm version to the TheRock distribution tarball that carries it,
# and wrap the result in one `strategy.matrix` row.
#
# This module knows only how to turn a version into a tarball. Which versions
# a pipeline builds against, what it calls them, and the per-row fields only
# its own matrix understands are the workflow's business and live there - see
# the matrix steps in .github/workflows/rocm_xla_ci_nightly.yml and
# .github/workflows/rocm_xla_perf_nightly.yml, which both call resolved_row().
#
# A version is searched for across three channels, in descending order of
# stability, and the first one holding a usable build answers:
#
#   released    The shipped build. Quartz has no record of a release, so this
#               one comes from AMD's own tarball indexes - served under two
#               different layouts, the 7.x tarballs and the 10.x ones not
#               sharing a base, so both are searched.
#   prerelease  A release candidate for an upcoming release, from Quartz.
#   nightly     The automatic daily build, from Quartz.
#
# For the two Quartz covers, its builds are walked newest-first and the first
# one it reports as a completed, successful Linux ROCm build wins, so an
# in-progress or failed build is stepped over for the last good one rather
# than taken or given up on; the tarball URL then comes from that build's own
# status document. Quartz offers no per-version index for either stream, so
# the walk is by rc number for a prerelease and by date for a nightly, each
# starting from the stream's own `latest.json` pin - no directory listing and
# no GitHub API call is involved. See
# https://github.com/ROCm/Quartz/blob/main/docs/status-json/README.md
#
# Neither source carries a tarball checksum - there is no .sha256 sidecar to
# fetch - so rows always carry "no_hash" and the downloads they name are not
# verified against one.
#
# Usage:
#   compute_nightly_matrix.py VERSION [--channel released|prerelease|nightly]
#   compute_nightly_matrix.py --matrix FILE
#
# VERSION may name a release line ("7.14", "10.3") or an exact version
# ("7.14.1"); the newest usable build wins. Without --channel the channels are
# tried most-stable-first. Writes version/distro_url/distro_hash to
# $GITHUB_OUTPUT if set, always prints them, and exits non-zero if nothing
# matches.
#
# --matrix reads a JSON list of rows from FILE ("-" for stdin), each with a
# `name`, a `version` string and an optional `channel`; any other keys are
# copied onto the row unchanged. Every row goes through resolved_row(), rows
# with nothing published are dropped, and the result is written as one-line
# JSON under `modes`, the same way as above. The workflows keep their matrix
# as plain YAML and convert it to JSON with yq before piping it in.

import argparse
import datetime
import json
import os
import re
import sys
import urllib.request

REQUEST_TIMEOUT_SECONDS = 15

QUARTZ_BASE = "https://raw.githubusercontent.com/ROCm/quartz/main"

# Where released builds are published. Quartz has no record of a release, so
# these indexes are the only source for one. A given release line appears
# under exactly one of the layouts - the 7.x tarballs are not served from the
# 10.x base, and vice versa - so both are searched.
THEROCK_RELEASE_INDEXES = (
    "https://repo.amd.com/rocm/tarball-multi-arch/",
    "https://stable.repo.amd.com/rocm/core/tarball/",
)

# Most stable first, so that a version published on more than one channel
# resolves to the steadiest build of it rather than the newest.
CHANNELS = ("released", "prerelease", "nightly")

# How many builds of a line to try before giving up on it. A line whose last
# several builds all failed is a broken line, not one to paper over by
# reaching for something far older.
MAX_CANDIDATES = 10

# How far back to walk the nightly stream looking for one. Quartz keys
# nightlies by date and offers no per-version index, so reaching an older
# release line means stepping over every day since the stream left it.
NIGHTLY_SCAN_DAYS = 21

TARBALL_NAME = "therock-dist-linux-multiarch-{version}.tar.gz"
TARBALL_RE = re.compile(r"therock-dist-linux-multiarch-([0-9][^\"'<>\s]*)\.tar\.gz")

# A ROCm version is dotted numbers plus an optional prerelease suffix, e.g.
# 7.14.1, 10.3.0rc0, 10.4.0a20261209.
VERSION_RE = re.compile(r"^(\d+(?:\.\d+)*)(?:(a|b|rc)(\d+))?$")

NO_HASH = "no_hash"


def _fetch_text(url):
    with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
        return resp.read().decode("utf-8")


def _version_key(version):
    """Orders versions numerically, a release ahead of its own prereleases:
    10.2.0 > 10.2.0rc2 > 10.2.0a20261209."""
    m = VERSION_RE.match(version)
    if m is None:
        return ((), -1, 0)
    numbers = tuple(int(p) for p in m.group(1).split("."))
    stage = {"a": 0, "b": 1, "rc": 2, None: 3}[m.group(2)]
    return (numbers, stage, int(m.group(3) or 0))


def _version_matches(version, version_prefix):
    """Whether `version` belongs to the release line `version_prefix` names.

    Compared component-wise rather than as a string, so "10.1" selects 10.1.0
    and 10.1.0rc3 but not 10.10.0.
    """
    m = VERSION_RE.match(version)
    numbers = (m.group(1) if m else version).split(".")
    wanted = version_prefix.split(".")
    return numbers[: len(wanted)] == wanted


def version_from_url(tarball_url):
    """The version a TheRock tarball URL names, which is the only place a
    pinned distribution records it."""
    m = TARBALL_RE.search(tarball_url)
    return m.group(1) if m else ""


def release_line(version):
    """The `major.minor` line a version belongs to. Callers that track a line
    rather than a build label their rows with this, so that a patch release or
    a fresh RC stays on one series instead of starting a new one."""
    return ".".join(version.split(".")[:2])


def _pointer_target(latest_json_url):
    """The directory a Quartz `latest.json` pin names, e.g. "20261210" or
    "10.3.0rc0". The pin holds a path to the status document, not the
    document itself."""
    return _fetch_text(latest_json_url).strip().split("/")[0]


def _nightly_status_urls():
    """Quartz nightly status documents, newest first.

    Nightlies are keyed by build date with no per-version index, so the only
    way back through them is a day at a time from the newest. Days the stream
    skipped simply 404 when fetched.
    """
    newest = _pointer_target(f"{QUARTZ_BASE}/nightly/latest.json")
    day = datetime.datetime.strptime(newest, "%Y%m%d").date()
    for _ in range(NIGHTLY_SCAN_DAYS):
        yield f"{QUARTZ_BASE}/nightly/{day:%Y%m%d}/status.json"
        day -= datetime.timedelta(days=1)


def _prerelease_status_urls(version_prefix):
    """Quartz prerelease status documents for a release line, newest first.

    Prereleases are keyed by version, so the line's own pin gives the newest
    candidate and the ones before it are just lower rc numbers.
    """
    line = release_line(version_prefix)
    newest = _pointer_target(f"{QUARTZ_BASE}/prerelease/{line}/latest.json")
    m = VERSION_RE.match(newest)
    if m is None or m.group(2) != "rc":
        yield f"{QUARTZ_BASE}/prerelease/{line}/{newest}/status.json"
        return
    for candidate in range(int(m.group(3)), -1, -1):
        yield f"{QUARTZ_BASE}/prerelease/{line}/{m.group(1)}rc{candidate}/status.json"


def _resolve_quartz(version_prefix, channel):
    """The newest build of version_prefix on a Quartz-tracked channel that
    Quartz reports as a completed, successful Linux ROCm build.

    A build still running and one that failed are equally unusable, so both
    are stepped over for the one before them. The tarball URL comes from the
    status document itself, which records the base its channel publishes to.
    """
    try:
        status_urls = (_nightly_status_urls() if channel == "nightly"
                       else _prerelease_status_urls(version_prefix))
        tried = 0
        for status_url in status_urls:
            if tried >= MAX_CANDIDATES:
                break
            try:
                status = json.loads(_fetch_text(status_url))
            except Exception:
                # A day the stream skipped, or an rc that was never cut.
                continue
            version = status["rocm_version"]
            if not _version_matches(version, version_prefix):
                continue
            tried += 1
            linux = status["summary"]["linux"]
            if linux["rocm"]["build"]["status"] != "success":
                print(f"  {version} did not build successfully, trying the one before it",
                      file=sys.stderr)
                continue
            return version, linux["urls"]["tarballs"] + TARBALL_NAME.format(version=version)
    except Exception as e:
        print(f"Could not resolve a {channel} build for {version_prefix}: {e}", file=sys.stderr)
    return None


def _resolve_released(version_prefix):
    """The newest released build matching version_prefix, from AMD's indexes.

    Quartz has no record of a release, so the index is the only source and a
    shipped tarball stands on its own: it is the release.
    """
    for index_url in THEROCK_RELEASE_INDEXES:
        try:
            listing = _fetch_text(index_url)
        except Exception as e:
            print(f"Could not read the TheRock index {index_url}: {e}", file=sys.stderr)
            continue
        matching = [v for v in set(TARBALL_RE.findall(listing))
                    if _version_matches(v, version_prefix)]
        if matching:
            version = max(matching, key=_version_key)
            return version, index_url + TARBALL_NAME.format(version=version)
    return None


def resolve_tarball(version_prefix, channel=None):
    """Resolves the TheRock tarball for a ROCm version.

    version_prefix may name a release line ("7.14", "10.3") or an exact
    version ("7.14.1"); the newest usable build wins. channel restricts the
    lookup to one of CHANNELS; without it they are tried most-stable-first.

    Returns a (version, distro_url) tuple, or None when no channel searched
    has a usable build - which for a version that is not out yet is the
    ordinary state of affairs, and is for the caller to treat as it sees fit.
    """
    if channel is not None and channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel!r}, expected one of {', '.join(CHANNELS)}")
    for candidate in CHANNELS if channel is None else (channel,):
        resolved = (_resolve_released(version_prefix) if candidate == "released"
                    else _resolve_quartz(version_prefix, candidate))
        if resolved is not None:
            return resolved
    return None


def resolved_row(name, version, channel=None, **fields):
    """Builds one `strategy.matrix` row for a ROCm version, or None when
    nothing usable is published for it - which is how a caller drops a leg
    that is not out yet rather than failing over it.

    `name` labels the row and may carry a `{line}` or `{version}`
    placeholder, filled from the build that actually resolved: a caller
    tracking a release line names its rows "therock_release_{line}" so that a
    patch bump or a fresh RC stays on one series, while a caller pinned to a
    fixed leg just passes a literal name. Any further keyword arguments are
    copied onto the row, which is where a pipeline puts the per-row fields
    only its own matrix understands.
    """
    resolved = resolve_tarball(version, channel)
    if resolved is None:
        print(f"{name}: no {channel or 'published'} build for {version}, skipping", file=sys.stderr)
        return None
    found, distro_url = resolved
    row = {
        "name": name.format(line=release_line(found), version=found),
        "release": found,
        "distro_url": distro_url,
        "distro_hash": NO_HASH,
    }
    row.update(fields)
    print(f"{row['name']:28s} {found:18s} {distro_url}", file=sys.stderr)
    return row


def resolved_matrix(rows):
    """Runs every row of a static matrix through resolved_row() and drops the
    ones with nothing published."""
    if not isinstance(rows, list):
        raise ValueError(f"the matrix must be a list of rows, got {type(rows).__name__}")
    modes = []
    for row in rows:
        if not isinstance(row, dict) or "name" not in row or "version" not in row:
            raise ValueError(f"matrix row {row!r} needs at least a name and a version")
        fields = dict(row)
        name = fields.pop("name")
        version = fields.pop("version")
        channel = fields.pop("channel", None)
        # An unquoted 10.10 in YAML is the float 10.1, so insist on a string.
        if not isinstance(version, str):
            raise ValueError(f"{name}: version {version!r} must be a quoted string")
        resolved = resolved_row(name, version, channel, **fields)
        if resolved is not None:
            modes.append(resolved)
    return modes


def output(key, val):
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a") as f:
            f.write(f"{key}={val}\n")
    print(f"{key}={val}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Resolve a ROCm version to its TheRock tarball.")
    parser.add_argument("version", nargs="?",
                        help='a release line ("7.14") or exact version ("7.14.1")')
    parser.add_argument(
        "--channel",
        choices=CHANNELS,
        help="restrict the lookup to one channel (default: most stable first)",
    )
    parser.add_argument(
        "--matrix",
        metavar="FILE",
        help='resolve a JSON list of matrix rows from FILE ("-" for stdin) instead of one version',
    )
    args = parser.parse_args(argv)

    if args.matrix is not None:
        if args.version is not None or args.channel is not None:
            parser.error("--matrix takes neither VERSION nor --channel")
        if args.matrix == "-":
            rows = json.load(sys.stdin)
        else:
            with open(args.matrix) as f:
                rows = json.load(f)
        # One line: a GITHUB_OUTPUT value cannot span lines without a heredoc
        # delimiter, and the workflows read this back with fromJSON().
        output("modes", json.dumps(resolved_matrix(rows), separators=(",", ":")))
        return 0

    if args.version is None:
        parser.error("VERSION is required unless --matrix is given")

    resolved = resolve_tarball(args.version, args.channel)
    if resolved is None:
        where = args.channel or "any channel"
        print(f"No TheRock build found for {args.version} on {where}", file=sys.stderr)
        return 1
    version, distro_url = resolved
    output("version", version)
    output("distro_url", distro_url)
    output("distro_hash", NO_HASH)
    return 0


if __name__ == "__main__":
    sys.exit(main())
