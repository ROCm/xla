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

# Env:
#   THRESHOLD_STUCK_ACTION_SECONDS: a stuck_action finding is reported only
#                                   once the action has been running this
#                                   long (default: 3600, the same as the
#                                   EngFlow check in
#                                   check_rbe_node_health.sh). The in-cluster
#                                   rbe-node-health DaemonSet applies its own,
#                                   lower threshold; this only filters what it
#                                   reports, so it can raise the bar for this
#                                   cluster but never lower it.
#   HEALTH_NAMESPACE, HEALTH_SELECTOR: the DaemonSet whose logs carry the
#                                   findings.
#   WORKER_NAMESPACE, WORKER_POD_PREFIX: the worker pods checked for
#                                   stuck_terminating.

set -euo pipefail

if [ $# -ne 1 ]; then
    echo "Usage: $0 <cutoff_iso8601>" >&2
    exit 1
fi

HEALTH_NAMESPACE="${HEALTH_NAMESPACE:-rbe-node-health}"
HEALTH_SELECTOR="${HEALTH_SELECTOR:-app in (rbe-node-health,rbe-ih-trace)}"
WORKER_NAMESPACE="${WORKER_NAMESPACE:-buildbarn}"
WORKER_POD_PREFIX="${WORKER_POD_PREFIX:-bb-worker-}"
THRESHOLD_STUCK_ACTION_SECONDS="${THRESHOLD_STUCK_ACTION_SECONDS:-3600}"

if ! [[ "$THRESHOLD_STUCK_ACTION_SECONDS" =~ ^[0-9]+$ ]]; then
    echo "error: THRESHOLD_STUCK_ACTION_SECONDS must be a whole number of seconds, got '$THRESHOLD_STUCK_ACTION_SECONDS'" >&2
    exit 1
fi

SINCE=$(date -u -d "$1" +%Y-%m-%dT%H:%M:%SZ)
export HEALTH_NAMESPACE SINCE

LOG_DIR=$(mktemp -d)
trap 'rm -rf "$LOG_DIR"' EXIT
export LOG_DIR

PODS=$(kubectl get pods -n "$HEALTH_NAMESPACE" -l "$HEALTH_SELECTOR" \
    --field-selector status.phase=Running -o name)
if [ -z "$PODS" ]; then
    echo "error: no running $HEALTH_SELECTOR pod in namespace $HEALTH_NAMESPACE" >&2
    exit 1
fi
echo "Reading $(wc -l <<< "$PODS") Buildbarn node health logs since $SINCE" >&2

# shellcheck disable=SC2016
xargs -P 8 -I{} bash -c '
    kubectl logs -n "$HEALTH_NAMESPACE" "$1" --since-time="$SINCE" > "$LOG_DIR/${1#pod/}" \
        || echo "warning: could not read the log of $1" >&2
' _ {} <<< "$PODS"

# keep_stuck_action measures from the action's start to now, which is a
# little past what the DaemonSet last saw, so a borderline action is kept
# rather than dropped. A finding with no parsable stuck_since is always kept.
find "$LOG_DIR" -type f -exec cat {} + | jq -Rnc \
    --argjson stuck_action_seconds "$THRESHOLD_STUCK_ACTION_SECONDS" '
    def keep_stuck_action:
        (.stuck_since // "" | try fromdateiso8601 catch null) as $since
        | $since == null or (now - $since) > $stuck_action_seconds;
    [inputs | fromjson? | select(type == "object" and has("kind") and has("node"))]
    | group_by(if .kind == "dmesg_log" then [.kind, .node] else [.kind, .node, .pod, .stuck_since] end)[]
    | if .[0].kind == "dmesg_log" then
        (map(.log_snippet // empty | split("\n")) | add // []) as $lines
        | (map(.detail | capture("^(?<n>[0-9]+)").n | tonumber) | add) as $count
        | (map(.ih_events // empty) | join("\n\n")) as $events
        | .[0]
        | if $count then .detail = "\($count) matching dmesg line(s) (showing up to 50)" else . end
        | if $lines != [] then .log_snippet = ($lines[:50] | join("\n")) else . end
        | if $events != "" then .ih_events = $events else . end
      else .[-1] end
    | select(.kind != "stuck_action" or keep_stuck_action)'

kubectl get pods -n "$WORKER_NAMESPACE" -o json | jq -c --arg prefix "$WORKER_POD_PREFIX" '
    .items[]
    | select(.metadata.name | startswith($prefix))
    | select(.metadata.deletionTimestamp != null)
    | ((now - (.metadata.deletionTimestamp | fromdateiso8601)) / 60 | floor) as $overdue
    | select($overdue > 0)
    | {
        kind: "stuck_terminating",
        node: (.spec.nodeName // "unknown"),
        pod: .metadata.name,
        stuck_since: .metadata.deletionTimestamp,
        detail: "Pod stuck Terminating, grace deadline exceeded by \($overdue)m"
      }'
