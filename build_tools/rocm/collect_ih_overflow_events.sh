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
# Print, as markdown, which GPU interrupts were recorded when a node's amdgpu
# IH (interrupt) ring overflowed. Reads the captures of the ih-trace DaemonSet
# (script and background: https://github.com/ROCm/xla/issues/1848).
#
# Usage: collect_ih_overflow_events.sh <node> <cutoff_iso8601> [namespace]
#
# Env:
#   MAX_CAPTURES: captures to print, oldest first (default: 3). One incident
#                 can produce several, and the first shows what led up to it.
#
# Output:
#   Markdown on stdout. If there is no capture, one line saying why.
#
# Exit codes:
#   0: Success (including "no capture")
#   1: Error

set -uo pipefail

if [ $# -lt 2 ] || [ $# -gt 3 ]; then
    echo "Usage: $0 <node> <cutoff_iso8601> [namespace]" >&2
    exit 1
fi

NODE="$1"
CUTOFF="$2"
NS="${3:-actinolite}"
MAX_CAPTURES="${MAX_CAPTURES:-3}"

SINCE=$(date -u -d "$CUTOFF" +%Y%m%dT%H%M%SZ) || {
    echo "error: cannot parse cutoff '$CUTOFF'" >&2
    exit 1
}

TRACE_POD=$(kubectl get pods -n "$NS" -l app=ih-trace \
    --field-selector "spec.nodeName=${NODE},status.phase=Running" -o name 2>/dev/null | head -1)
if [ -z "$TRACE_POD" ]; then
    echo "_No interrupt trace: no running ih-trace pod on this node._"
    exit 0
fi

# Capture directories are named <UTC time>-overflow, so they sort by time.
# shellcheck disable=SC2016
if ! RAW=$(timeout 60 kubectl exec -n "$NS" "$TRACE_POD" -- sh -c '
    ls /out | awk -v since="$1" "/-overflow\$/ && substr(\$0, 1, 16) >= since" | sort | head -n "$2" |
    while read -r c; do
        echo "@@capture $c"
        for f in summary.txt irq_map.txt pasids_recent.txt pasids_now.txt; do
            sed "s/^/$f /" "/out/$c/$f" 2>/dev/null || true
        done
    done' sh "$SINCE" "$MAX_CAPTURES" 2>/dev/null); then
    echo "_No interrupt trace: could not read captures from the ih-trace pod._"
    exit 0
fi
if [ -z "$RAW" ]; then
    echo "_No interrupt trace: ih-trace saved no capture for this overflow._"
    exit 0
fi

python3 -c '
import collections, os, re, sys

# amdgpu soc15_ih_clientid.h, soc15_int.h and mxgpu_ai.h.
SDMA_CLIENTS = {8, 9, 1, 4, 5, 17, 19, 24}
def event_name(client, src):
    if client in SDMA_CLIENTS and src == 224:
        return "SDMA trap (copy completion)"
    if client in (18, 27, 6) and src == 0:
        return "GPU page fault"
    if client in (10, 11, 12, 13) and src == 239:
        return "Shader interrupt (trap or exception)"
    return {
        (20, 181): "CP end of pipe (kernel/barrier completion)",
        (20, 183): "CP bad opcode",
        (20, 184): "CP privileged register fault",
        (20, 185): "CP privileged instruction fault",
        (3, 135): "SR-IOV mailbox message",
        (3, 138): "SR-IOV mailbox ack",
    }.get((client, src), "Unknown")

def table(counter, limit=10):
    total = sum(counter.values())
    print("| Event | client_id | src_id | Count | Share |")
    print("|---|---|---|---|---|")
    for (client, src), n in counter.most_common(limit):
        print(f"| {event_name(client, src)} | {client} | {src} | {n} | {100 * n / total:.1f}% |")

captures = []
for line in sys.stdin.read().splitlines():
    if line.startswith("@@capture "):
        captures.append((line.split()[1], collections.defaultdict(list)))
    elif captures:
        name, _, text = line.partition(" ")
        captures[-1][1][name].append(text)

for name, files in captures:
    print(f"**Interrupts recorded at the overflow** (capture `{name}`)\n")
    summary = files["summary.txt"]
    reason = next((l[8:] for l in summary if l.startswith("reason: ")), "")
    m = re.search(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]", reason)
    gpu = m.group(0) if m else None
    if reason:
        print(f"`{reason}`\n")

    # Each GPU has its own interrupt CPU, which tells events of the GPUs apart.
    cpus = set()
    for l in files["irq_map.txt"]:
        f = dict(p.split("=", 1) for p in l.split() if "=" in p)
        if f.get("gpu") == gpu and f.get("cpu", "").isdigit():
            cpus.add(int(f["cpu"]))

    total, last, pasids = (collections.Counter() for _ in range(3))
    for l in summary:
        p = l.split()
        if len(p) < 3 or p[0] not in ("total", "last100ms"):
            continue
        f = dict(x.split("=", 1) for x in p[2:])
        # Other rings (ih=1..3) have their own buffers.
        if f.get("ih") != "0":
            continue
        key = (int(f["client"]), int(f["src"]))
        if p[0] == "total":
            total[key] += int(p[1])
        elif not cpus or int(f["cpu"]) in cpus:
            last[key] += int(p[1])
            if f["pasid"] != "0":
                pasids[f["pasid"]] += int(p[1])

    if not total:
        print("_The trace has no events._\n")
        continue
    if last:
        where = f"GPU {gpu}" if cpus else "all GPUs of the node"
        print(f"Last 100 ms of the trace, {where}:\n")
        table(last)
        print()
    print("Whole trace, all GPUs of the node:\n")
    table(total)
    print()

    procs = {}
    for l in files["pasids_recent.txt"] + files["pasids_now.txt"]:
        f = dict(p.split("=", 1) for p in l.split(" ", 3) if "=" in p)
        # A pasid can be reused, the latest owner wins.
        procs[f.get("pasid")] = os.path.basename(f.get("exe", ""))
    if pasids:
        print("Processes behind the last 100 ms:\n")
        for pasid, n in pasids.most_common(5):
            proc = procs.get(pasid) or "unknown process"
            print(f"- pasid {pasid}: {n} events, `{proc}`")
        print()
' <<< "$RAW"
