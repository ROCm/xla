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
# Ensure a GitHub label exists (idempotent) - `gh issue edit --add-label`
# fails if the label doesn't exist as a repo label object yet, so every
# issue-creating script needs this done first.
#
# Usage: ensure_issue_label.sh <repository> <label> <color> <description>
#
# Exit codes:
#   0: Always - a label that couldn't be created/updated is only ever a
#      warning (stderr), never fatal: it must not block issue creation
#      itself.

set -uo pipefail

if [ $# -ne 4 ]; then
    echo "Usage: $0 <repository> <label> <color> <description>" >&2
    exit 1
fi

REPOSITORY="$1"
LABEL="$2"
COLOR="$3"
DESCRIPTION="$4"

gh label create "$LABEL" --repo "$REPOSITORY" --force \
    --color "$COLOR" --description "$DESCRIPTION" \
    >/dev/null 2>&1 \
    || echo "Warning: could not create/update label $LABEL" >&2

exit 0
