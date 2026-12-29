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
# Deterministic health check of the actinolite RBE GPU cluster (EngFlow
# workers in the linux_x64_gpu_perf pool), used by rocm_infra_monitor.yml's
# `check_node_health` job - no LLM involved, every signal below is a plain
# threshold/pattern check.
#
# Iterates every pod matching POD_PATTERN in NAMESPACE and flags:
#   - stuck_action:       a `docker exec` test action running longer than
#                         THRESHOLD_STUCK_ACTION_SECONDS.
#   - stuck_d_state:      a process inside a worker's container stuck in D
#                         (uninterruptible sleep) for longer than
#                         THRESHOLD_STUCK_ACTION_SECONDS - the signature of a
#                         hung GPU/kernel driver that even SIGKILL can't clear.
#   - wedged_executor:    a slot repeatedly rejecting work with
#                         BusyExecutorException while nothing is actually
#                         running on it.
#   - stuck_terminating:  a pod stuck Terminating past its own grace deadline
#                         (containers already gone, so none of the above can
#                         see it).
#   - dmesg_log:          a kernel ring buffer line matching FAILURE_LOG_PATTERN
#                         on the pod's node, at or after CUTOFF - read through
#                         the already-running, already-privileged
#                         amdgpu-metrics-exporter-container (part of the
#                         do-node-agent-amd-device-metrics-exporter DaemonSet
#                         in kube-system), so no new debug pod is created.
#                         For an IH ring overflow the finding also has the
#                         interrupts recorded by the ih-trace DaemonSet, see
#                         collect_ih_overflow_events.sh. A capture is reported
#                         even if the kernel log no longer has the overflow.
#
# Usage: check_rbe_node_health.sh <cutoff_iso8601> [namespace] [pod_pattern]
#
# Env:
#   THRESHOLD_STUCK_ACTION_SECONDS: see stuck_action and stuck_d_state above
#                                   (default: 3600).
#                                   Must stay above the longest --test_timeout
#                                   a client of this cluster asks for, or a
#                                   legitimately slow test reads as stuck. No
#                                   EngFlow client sets --test_timeout, so the
#                                   longest here is Bazel's own `eternal`,
#                                   3600s.
#   LOG_WINDOW_SECONDS:             worker log window used for the wedged-
#                                   executor check (default: 600)
#   KMSG_READ_SECONDS:              how long to drain /dev/kmsg per node
#                                   before giving up (default: 5)
#   DS_NAMESPACE, DS_POD_PREFIX, DS_CONTAINER: locate the metrics-exporter
#                                   DaemonSet pod used to read /dev/kmsg
#                                   (defaults: kube-system,
#                                   do-node-agent-amd-device-metrics-exporter,
#                                   amdgpu-metrics-exporter-container)
#   FAILURE_LOG_PATTERN:            extended regex of dmesg lines worth
#                                   reporting (default: the GPU IH ring
#                                   buffer overflow / reset / fence-timeout /
#                                   hung-task / page-fault set from the
#                                   theRock 10.1->10.2 overflow investigation)
#
# Output:
#   One compact JSON object per finding (JSON Lines) on stdout, each with
#   {kind, node, pod, docker_command?, stuck_since?, detail, log_snippet?,
#   ih_events?};
#   diagnostics on stderr. Nothing on stdout if the cluster is healthy.
#
# Exit codes:
#   0: Success (including "no findings")
#   1: Error

set -uo pipefail

if [ $# -lt 1 ] || [ $# -gt 3 ]; then
    echo "Usage: $0 <cutoff_iso8601> [namespace] [pod_pattern]" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CUTOFF="$1"
NS="${2:-actinolite}"
POD_PATTERN="${3:-worker-linux-x64-gpu}"

THRESHOLD_STUCK_ACTION_SECONDS="${THRESHOLD_STUCK_ACTION_SECONDS:-3600}"
LOG_WINDOW_SECONDS="${LOG_WINDOW_SECONDS:-600}"
KMSG_READ_SECONDS="${KMSG_READ_SECONDS:-5}"

DS_NAMESPACE="${DS_NAMESPACE:-kube-system}"
DS_POD_PREFIX="${DS_POD_PREFIX:-do-node-agent-amd-device-metrics-exporter}"
DS_CONTAINER="${DS_CONTAINER:-amdgpu-metrics-exporter-container}"

FAILURE_LOG_PATTERN="${FAILURE_LOG_PATTERN:-ih ring buffer overflow|clean up the vf2pf work item|GPU reset begin|GPU reset\(.*\) succeeded|Fence fallback timer expired|ring .* timeout|blocked for more than|retry page fault|no-retry page fault}"

for TOOL in kubectl jq python3; do
    if ! command -v "$TOOL" >/dev/null 2>&1; then
        echo "error: $TOOL not found on PATH" >&2
        exit 1
    fi
done

CUTOFF_EPOCH=$(date -u -d "$CUTOFF" +%s) || {
    echo "error: cannot parse cutoff '$CUTOFF'" >&2
    exit 1
}

# Prints one compact JSON finding on stdout. Optional fields are included
# only when non-empty, via jq --arg (handles quoting/escaping of arbitrary
# docker command lines and log snippets safely).
emit_finding() {
    local kind="$1" node="$2" pod="$3" docker_command="$4" stuck_since="$5" detail="$6" log_snippet="${7:-}" ih_events="${8:-}"
    jq -nc \
        --arg kind "$kind" --arg node "$node" --arg pod "$pod" \
        --arg docker_command "$docker_command" --arg stuck_since "$stuck_since" \
        --arg detail "$detail" --arg log_snippet "$log_snippet" \
        --arg ih_events "$ih_events" \
        '{kind: $kind, node: $node, pod: $pod}
         + (if $docker_command != "" then {docker_command: $docker_command} else {} end)
         + (if $stuck_since != "" then {stuck_since: $stuck_since} else {} end)
         + {detail: $detail}
         + (if $log_snippet != "" then {log_snippet: $log_snippet} else {} end)
         + (if $ih_events != "" then {ih_events: $ih_events} else {} end)'
}

# Converts a ps(1) ELAPSED field ([[DD-]hh:]mm:ss) to whole seconds, or fails
# if it is not in that form. `docker top` rejects ps' own `etimes` (seconds)
# column, so the human-readable one has to be parsed back here.
etime_to_seconds() {
    local etime="$1" days=0 rest parts
    [[ "$etime" =~ ^([0-9]+-)?([0-9]+:)?[0-9]+:[0-9]+$ ]] || return 1
    case "$etime" in
        *-*) days="${etime%%-*}"; rest="${etime#*-}" ;;
        *)   rest="$etime" ;;
    esac
    IFS=: read -ra parts <<< "$rest"
    # 10# forces base 10: a zero-padded field like 08 is not valid octal.
    case "${#parts[@]}" in
        3) echo $(( 10#$days * 86400 + 10#${parts[0]} * 3600 + 10#${parts[1]} * 60 + 10#${parts[2]} )) ;;
        2) echo $(( 10#$days * 86400 + 10#${parts[0]} * 60 + 10#${parts[1]} )) ;;
        *) return 1 ;;
    esac
}

# Prints the dmesg lines of a node that match FAILURE_LOG_PATTERN since CUTOFF.
matching_dmesg_lines() {
    local node="$1"
    local ds_pod raw

    ds_pod=$(kubectl get pods -n "$DS_NAMESPACE" --field-selector "spec.nodeName=${node},status.phase=Running" -o name 2>/dev/null \
        | grep -E "^pod/${DS_POD_PREFIX}" | sed 's#pod/##' | head -1)
    if [ -z "$ds_pod" ]; then
        echo "  [$node] no running ${DS_POD_PREFIX}-* pod - skipping dmesg check" >&2
        return
    fi

    raw=$(kubectl exec -n "$DS_NAMESPACE" "$ds_pod" -c "$DS_CONTAINER" -- \
        bash -c "date +%s; cat /proc/uptime; timeout ${KMSG_READ_SECONDS} cat /dev/kmsg" 2>/dev/null)
    if [ -z "$raw" ]; then
        echo "  [$node] no output reading /dev/kmsg via $ds_pod/$DS_CONTAINER - skipping" >&2
        return
    fi

    local formatted
    formatted=$(python3 -c '
import sys, datetime

lines = sys.stdin.read().splitlines()
now_epoch = float(lines[0])
uptime_seconds = float(lines[1].split()[0])
boot_epoch = now_epoch - uptime_seconds
start_epoch = float(sys.argv[1])

for line in lines[2:]:
    if not line or line[0].isspace():
        continue  # continuation/metadata line (SUBSYSTEM=, DEVICE=, ...)
    head, sep, msg = line.partition(";")
    if not sep:
        continue
    fields = head.split(",")
    if len(fields) < 3:
        continue
    try:
        ts_usec = int(fields[2])
    except ValueError:
        continue
    msg_epoch = boot_epoch + ts_usec / 1_000_000
    if msg_epoch < start_epoch:
        continue
    ts_str = datetime.datetime.utcfromtimestamp(msg_epoch).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    print(f"[{ts_str}] {msg}")
' "$CUTOFF_EPOCH" <<< "$raw")

    grep -E "$FAILURE_LOG_PATTERN" <<< "$formatted" || true
}

check_node_dmesg() {
    local node="$1" pod="$2"
    local matched ih_events has_capture=""

    matched=$(matching_dmesg_lines "$node")

    # A reboot or a flood of messages can drop the overflow from the kernel log
    # before this runs, so captures are looked up whatever the log says.
    ih_events=$("${SCRIPT_DIR}/collect_ih_overflow_events.sh" "$node" "$CUTOFF" "$NS") \
        || echo "  [$node] could not collect the IH overflow events" >&2
    grep -q '(capture `' <<< "$ih_events" && has_capture=1

    if [ -z "$matched" ]; then
        [ -z "$has_capture" ] && return
        echo "  [$node] IH ring overflow captured since ${CUTOFF}, not in dmesg" >&2
        emit_finding "dmesg_log" "$node" "$pod" "" "" \
            "IH ring overflow recorded by ih-trace since ${CUTOFF}. No matching line was read from the kernel log." \
            "$(grep "ring buffer overflow" <<< "$ih_events" | tr -d '`')" "$ih_events"
        return
    fi

    if [ -z "$has_capture" ] && ! grep -q "ih ring buffer overflow" <<< "$matched"; then
        ih_events=""
    fi

    local match_count snippet
    match_count=$(grep -c . <<< "$matched")
    # Cap the snippet so a flood (e.g. a long Fence-fallback-timer retry
    # storm) doesn't blow up the issue body - the first 50 matching lines
    # are enough to identify and act on the failure.
    snippet=$(head -n 50 <<< "$matched")

    echo "  [$node] ${match_count} dmesg line(s) matching failure pattern since ${CUTOFF}" >&2
    emit_finding "dmesg_log" "$node" "$pod" "" "" \
        "${match_count} matching dmesg line(s) since ${CUTOFF} (showing up to 50)" \
        "$snippet" "$ih_events"
}

pods_info=$(kubectl get pods -n "$NS" -o jsonpath='{range .items[*]}{.metadata.name}{"|"}{.spec.nodeName}{"|"}{.status.phase}{"|"}{.metadata.deletionTimestamp}{"\n"}{end}' 2>/dev/null)
if [ -z "$pods_info" ]; then
    echo "error: could not list pods in namespace $NS" >&2
    exit 1
fi

now_epoch=$(date -u +%s)
declare -A DMESG_CHECKED

while IFS='|' read -r name node phase deletion_ts; do
    [ -z "$name" ] && continue
    case "$name" in
        ${POD_PATTERN}*) ;;
        *) continue ;;
    esac

    echo "===== $name (node=${node:-unscheduled}) =====" >&2

    if [ -n "$deletion_ts" ]; then
        deletion_epoch=$(date -u -d "$deletion_ts" +%s 2>/dev/null || echo "")
        if [ -n "$deletion_epoch" ] && [ "$now_epoch" -gt "$deletion_epoch" ]; then
            overdue_mins=$(( (now_epoch - deletion_epoch) / 60 ))
            echo "  UNHEALTHY: stuck Terminating, grace deadline exceeded by ${overdue_mins}m" >&2
            emit_finding "stuck_terminating" "${node:-unknown}" "$name" "" "$deletion_ts" \
                "Pod stuck Terminating, grace deadline exceeded by ${overdue_mins}m"
        fi
        continue
    fi

    if [ "$phase" != "Running" ]; then
        echo "  SKIPPED: pod phase=$phase" >&2
        continue
    fi
    if [ -z "$node" ]; then
        echo "  SKIPPED: no node assigned yet" >&2
        continue
    fi

    if ! ps_out=$(kubectl exec "$name" -n "$NS" -c worker -- ps -eo pid,etimes,args --no-headers 2>&1); then
        echo "  SKIPPED (exec failed, pod likely not ready): $ps_out" >&2
        continue
    fi

    declare -A busy_slot_seen=()
    while IFS= read -r line; do
        [ -z "$line" ] && continue
        case "$line" in
            *" docker exec "*) ;;
            *) continue ;;
        esac
        pid=$(awk '{print $1}' <<< "$line")
        etimes=$(awk '{print $2}' <<< "$line")
        [[ "$etimes" =~ ^[0-9]+$ ]] || continue

        slot=$(grep -oE '/cas/work/[0-9]+/exec' <<< "$line" | head -1 | grep -oE '[0-9]+')
        [ -n "$slot" ] && busy_slot_seen["$slot"]=1

        if [ "$etimes" -gt "$THRESHOLD_STUCK_ACTION_SECONDS" ]; then
            mins=$((etimes / 60))
            docker_command=$(cut -c1-800 <<< "$line")
            stuck_since=$(date -u -d "@$((now_epoch - etimes))" +%Y-%m-%dT%H:%M:%SZ)
            echo "  UNHEALTHY: slot=${slot:-?} pid=$pid running=${mins}m (stuck_action)" >&2
            emit_finding "stuck_action" "$node" "$name" "$docker_command" "$stuck_since" \
                "Action running ${mins}m, exceeds ${THRESHOLD_STUCK_ACTION_SECONDS}s threshold (slot=${slot:-?} pid=$pid)"
        fi
    done <<< "$ps_out"

    # D-state check: a hung GPU/kernel driver can wedge a process even when
    # it isn't the `docker exec` test-runner itself (e.g. a child process of
    # the test binary), so this is scanned independently from the pass above.
    if docker_ids=$(timeout 15 kubectl exec "$name" -n "$NS" -c worker -- docker ps -q 2>&1); then
        for cid in $docker_ids; do
            [ -z "$cid" ] && continue
            top_out=$(timeout 15 kubectl exec "$name" -n "$NS" -c worker -- docker top "$cid" -eo pid,stat,etime,comm 2>/dev/null)
            while read -r pid stat etime comm; do
                [ "$pid" = "PID" ] && continue
                [ -z "$pid" ] && continue
                if [[ "$stat" == D* ]]; then
                    # etime is the process' age, not how long it has been in D,
                    # so this only filters out the short uninterruptible waits
                    # every process makes: a wedged one keeps ageing past the
                    # threshold and is caught on a later run.
                    etime_secs=$(etime_to_seconds "$etime") || continue
                    [ "$etime_secs" -gt "$THRESHOLD_STUCK_ACTION_SECONDS" ] || continue
                    echo "  UNHEALTHY: cid=$cid pid=$pid stat=$stat etime=$etime comm=$comm (stuck_d_state)" >&2
                    emit_finding "stuck_d_state" "$node" "$name" "$comm" "" \
                        "Process in D state, running ${etime}, exceeds ${THRESHOLD_STUCK_ACTION_SECONDS}s threshold (cid=$cid pid=$pid)"
                fi
            done <<< "$top_out"
        done
    else
        echo "  WARNING: docker ps failed/timed out on $name: $docker_ids" >&2
    fi

    # Wedged-executor check: a slot repeatedly rejecting new work with
    # BusyExecutorException while no action is actually running on it - the
    # same symptom as a known past incident, which never shows up as a
    # long-running action since no action ever starts.
    if log_out=$(kubectl logs "$name" -n "$NS" -c worker --since="${LOG_WINDOW_SECONDS}s" 2>/dev/null); then
        wedged_counts=$(grep -oE "BusyExecutorException: @[0-9]+" <<< "$log_out" | awk -F'@' '{print $2}' | sort | uniq -c)
        if [ -n "$wedged_counts" ]; then
            while read -r cnt slot; do
                [ -z "$slot" ] && continue
                if [ -z "${busy_slot_seen[$slot]:-}" ]; then
                    echo "  UNHEALTHY: slot=$slot $cnt BusyExecutorException in last $((LOG_WINDOW_SECONDS / 60))m, no active action (wedged_executor)" >&2
                    emit_finding "wedged_executor" "$node" "$name" "" "" \
                        "Slot $slot: $cnt BusyExecutorException in last $((LOG_WINDOW_SECONDS / 60))m with no active action"
                fi
            done <<< "$wedged_counts"
        fi
    fi
    unset busy_slot_seen

    if [ -z "${DMESG_CHECKED[$node]:-}" ]; then
        DMESG_CHECKED["$node"]=1
        check_node_dmesg "$node" "$name"
    fi
done <<< "$pods_info"

# Nodes without a usable worker pod, which an overflow can cause.
trace_pods=$(kubectl get pods -n "$NS" -l app=ih-trace --field-selector status.phase=Running \
    -o jsonpath='{range .items[*]}{.spec.nodeName}{"|"}{.metadata.name}{"\n"}{end}' 2>/dev/null)
while IFS='|' read -r node name; do
    if [ -z "$node" ] || [ -n "${DMESG_CHECKED[$node]:-}" ]; then
        continue
    fi
    DMESG_CHECKED["$node"]=1
    echo "===== $name (node=$node, no usable worker pod) =====" >&2
    check_node_dmesg "$node" "$name"
done <<< "$trace_pods"
