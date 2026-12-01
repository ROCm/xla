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
# Build the `strategy.matrix.mode` list for rocm_xla_ci_nightly.yml's
# execute-xla-ut-nightly job.
#
# GitHub Actions doesn't reliably support a static matrix.mode list combined
# with a dynamic `exclude:` sibling (it silently produces zero jobs instead
# of applying the exclusion), so the whole list - including the legs that
# never change - is assembled here and consumed with a single
# ${{ fromJSON(...) }} in the workflow. therock_next_rc/therock_nightly are
# only appended when their respective TheRock build was actually published.
#
# The latest nightly/RC TheRock build is resolved straight from Quartz's
# published status documents, per
# https://github.com/ROCm/Quartz/blob/main/docs/tutorial/fetch-artifacts.md:
# a stream's `latest.json` pin points at the dated status.json for the most
# recent run, which records the resolved rocm_version plus per-platform
# tarball base URLs and build outcome.
#
# Output (written to $GITHUB_OUTPUT if set, always printed to stdout):
#   modes: compact JSON array of matrix.mode entries.

import json
import os
import sys
import urllib.request

QUARTZ_BASE = "https://raw.githubusercontent.com/ROCm/quartz/main"
REQUEST_TIMEOUT_SECONDS = 15

# Only the nightly/RC build matching this ROCm release is used; an older or
# newer one (e.g. the RC stream has moved on to the next release, or hasn't
# published this one yet) just drops that leg from the matrix.
THEROCK_TARGET_VERSION = "10.3"

THEROCK_LTS_RELEASE = {
    "name": "therock_lts_release_7.14.1",
    "distro_url": "https://repo.amd.com/rocm/tarball-multi-arch/therock-dist-linux-multiarch-7.14.1.tar.gz",
    "distro_hash": "no_hash",
    "runner": "amd-do-linux-xla-gpu-gfx950-dpx-1",
    "rbe_config": "rocm_rbe",
}

THEROCK_RELEASE = {
    "name": "therock_release",
    "distro_url": "https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-multiarch-10.2.0.tar.gz",
    "distro_hash": "6ac0b54de1a410b9727c37607c4c2cb6b4795c3db0a9b01393bccc8d8d01e87b",
    "runner": "amd-do-linux-xla-gpu-gfx950-dpx-4",
    "rbe_config": "rocm_rbe",
}

THEROCK_RELEASE_BB = {
    "name": "therock_release_bb",
    "distro_url": "https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-multiarch-10.2.0.tar.gz",
    "distro_hash": "6ac0b54de1a410b9727c37607c4c2cb6b4795c3db0a9b01393bccc8d8d01e87b",
    "runner": "amd-do-linux-xla-gpu-gfx950-dpx-1",
    "rbe_config": "rocm_rbe_dev",
}


def _fetch_text(url):
    with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
        return resp.read().decode("utf-8")


def _extract_hash(linux_summary):
    # Quartz's status.json schema doesn't currently publish a tarball hash
    # (checked against docs/status-json/status_json_reference.jsonc), but
    # pick one up automatically under either plausible key if it ever does.
    for key in ("tarball_sha256", "sha256"):
        value = linux_summary.get(key) or linux_summary.get("urls", {}).get(key)
        if value:
            return value
    return "no_hash"


def _resolve_latest_status(latest_json_url):
    """Follows a Quartz `latest.json` pointer to the status.json it names."""
    base = latest_json_url.rsplit("/", 1)[0]
    pointer = _fetch_text(latest_json_url).strip()
    return json.loads(_fetch_text(f"{base}/{pointer}"))


def resolve_quartz_tarball(stream, version_prefix):
    """Resolves the latest published Linux TheRock tarball matching
    version_prefix for a Quartz stream ("nightly" or "prerelease").

    Returns a (distro_url, distro_hash) tuple, or None if no matching build
    is available - the stream has no build yet, its latest build doesn't
    match version_prefix, or that build didn't actually produce a published
    ROCm tarball.
    """
    try:
        if stream == "prerelease":
            # Quartz keys prerelease builds by release version, so look up
            # that version's own latest.json directly instead of resolving
            # the stream's absolute latest and filtering after the fact.
            status = _resolve_latest_status(f"{QUARTZ_BASE}/prerelease/{version_prefix}/latest.json")
        else:
            # nightly is keyed by build date, not version, so there's no
            # equivalent per-version lookup; resolve the stream's overall
            # latest and filter below instead.
            status = _resolve_latest_status(f"{QUARTZ_BASE}/{stream}/latest.json")
        if not status["rocm_version"].startswith(version_prefix):
            return None
        linux = status["summary"]["linux"]
        if linux["rocm"]["build"]["status"] != "success":
            return None
        version = status["rocm_version"]
        tarball_base = linux["urls"]["tarballs"]
        distro_url = f"{tarball_base}therock-dist-linux-multiarch-{version}.tar.gz"
        return distro_url, _extract_hash(linux)
    except Exception as e:
        print(f"Could not resolve {stream} {version_prefix} TheRock build: {e}", file=sys.stderr)
        return None


def therock_nightly(distro_url, distro_hash):
    return {
        "name": "therock_nightly",
        "distro_url": distro_url,
        "distro_hash": distro_hash,
        "runner": "amd-do-linux-xla-gpu-gfx950-dpx-1",
        "rbe_config": "rocm_rbe",
    }


def therock_next_rc(distro_url, distro_hash):
    return {
        "name": "therock_next_rc",
        "distro_url": distro_url,
        "distro_hash": distro_hash,
        "runner": "amd-do-linux-xla-gpu-gfx950-dpx-1",
        "rbe_config": "rocm_rbe",
    }


def build_matrix():
    modes = [THEROCK_LTS_RELEASE, THEROCK_RELEASE, THEROCK_RELEASE_BB]
    nightly = resolve_quartz_tarball("nightly", THEROCK_TARGET_VERSION)
    if nightly is not None:
        modes.append(therock_nightly(*nightly))
    rc = resolve_quartz_tarball("prerelease", THEROCK_TARGET_VERSION)
    if rc is not None:
        modes.append(therock_next_rc(*rc))
    return modes


def output(key, val):
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a") as f:
            f.write(f"{key}={val}\n")
    print(f"{key}={val}")


if __name__ == "__main__":
    output("modes", json.dumps(build_matrix(), separators=(",", ":")))
