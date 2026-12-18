#!/usr/bin/env bash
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
# Print the number of the first OPEN issue, under the given label, whose
# body contains the given marker - the "find" half of the find-or-create
# pattern every automatic infra-tracking issue uses to stay idempotent
# across repeated monitoring runs.
#
# Usage: get_issue_by_marker.sh <repository> <label> <marker>
#
# Output:
#   The issue number on stdout, or nothing if no open issue matches.
#
# Exit codes:
#   0: Success (including "no match")
#   1: Error

set -euo pipefail

if [ $# -ne 3 ]; then
    echo "Usage: $0 <repository> <label> <marker>" >&2
    exit 1
fi

REPOSITORY="$1"
LABEL="$2"
MARKER="$3"

gh issue list --repo "$REPOSITORY" --state open --label "$LABEL" --limit 1000 \
    --json number,body \
    | jq -r --arg m "$MARKER" 'map(select(.body | contains($m))) | .[0].number // empty'
