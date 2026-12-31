#!/usr/bin/env python3
"""Roll the perf-nightly runs up into one run-by-run trend series.

  python3 trends.py --data <perf-metrics-data checkout>/data --out trends.json

`rocm_xla_perf_nightly.yml` publishes one `data/<stamp>-<sha6>/` directory per
run, holding `<mode>/hlo_eval.tsv` (one duration per HLO module) and
`<mode>/latency.csv` (the HIP latency tool). This turns every published run into
the series the dashboard plots, and computes nothing the raw files do not say
beyond ratios and the noise floor those ratios are read against.

One point per *run*, not per day. The sibling `ci-metrics/trends.py` pools its
snapshots by day because their 24h windows overlap unevenly; perf runs do not
overlap at all -- each is one measurement of one pinned `openxla/xla` commit,
and that commit is the thing a regression gets blamed on. Two runs on one day
are therefore two points, and the x axis is labelled by date only where the date
changes.

**Per module, and only per module.** Every module gets its own series, plotted
against its own past, because that is where a regression is actually visible.
The suite-wide aggregates this used to publish alongside them -- the geomean
index, the total, the per-category splits -- averaged exactly that away: a suite
that holds still can still contain a module that doubled, and no aggregate says
which one. They are still computed below (`mode_series`), because the summary
this prints reads them and the category list falls out of the same pass, but
`PUBLISHED_SERIES_KEYS` in `main` is what reaches `trends.json`.

`noise_pct` is the p90 of the module-level run-to-run change -- about 2.4% on
the release stacks and 3.1% on nightly. The tool reports one duration per module
per run, so that spread is the only evidence available for what run-to-run quiet
looks like, and it is what any wobble on these charts has to beat to mean
anything.

Latency is read for every stack, at every GPU count the tool was run on, so the
published series carry both dimensions: `latency.series[mode][gpus][metric]`.
The tool characterises the ROCm runtime rather than the XLA tree, which is what
makes the stack axis the interesting one -- a release and the nightly differ in
exactly the dispatch and copy overhead it times -- and the GPU axis says how
that overhead grows as the pipeline is spread wider.

The release stacks carry a gap. The nightly ran the tool on all three stacks
until 2026-11-04, then on the nightly alone until the condition was lifted, so
the release series break across that stretch. A break is drawn as a break:
nothing interpolates across it, and the two ends are measurements of the same
pinned release either side of a hole.
"""
import argparse
import collections
import csv
import datetime as dt
import json
import math
import os
import statistics

# The modes the dashboard plots, in a fixed order. The order is also the
# categorical colour order on the page, so a mode keeps its hue no matter how
# many modes a filter leaves on screen. Oldest stack first, so the colours run
# in the same direction as the versions.
MODES = (
    ("therock_release_10.0", "ROCm 10.0"),
    ("therock_release_10.1", "ROCm 10.1"),
    ("therock_nightly", "ROCm nightly"),
)

# The model categories, as `perf_tools/hlo_eval_tools/` lays them out on disk.
# A model name is `<category>_<model>`, and the categories themselves contain
# underscores, so this is a prefix match against the known set rather than a
# split -- `vision_diffusion_vit` is one model in `vision_diffusion`, not a
# model called `diffusion_vit` in `vision`. Longest first, so a category that
# is a prefix of another could never swallow it.
GROUPS = (
    ("large_language_models", "Language models"),
    ("vision_diffusion", "Vision + diffusion"),
    ("multimodal", "Multimodal"),
    ("science", "Science"),
)

# The latency tool's figures, as `rocm_latency_check_tool.cpp` names them.
#
# The median alone. The tool also writes p99, mean and qps, and the page used to
# offer all four behind a chip row -- which bought nothing: qps is 1e6/mean, the
# mean tracks the median except where a stall drags it, and the p99 of a
# 10-second run is a handful of requests that a single stall moves by an order of
# magnitude (4.4ms -> 67ms on 2026-11-12), so it counts stalls rather than
# measuring latency. Three more ways to draw one number, two of them misleading.
# Add a row back here and it reappears in the charts and the table together.
LATENCY_METRICS = (
    ("p50_us", "Median (p50)", "us"),
)

# The leaves `run_perf.sh` emits, in the order the page shows them: the tab
# order, and the column order on the overview. The nightly measures every model
# at 1, 2, 4 and 8 GPUs for both suites, so there is one leaf per
# workload+device count. Training leads because it is the larger suite -- its
# HLO carries the backward pass, the gradient all-reduce and the optimizer
# update, none of which inference runs, so it is where a compiler change shows
# up first.
#
# `training` is the pre-split name: training used to be a flat leaf before the
# corpus was dumped at 1/2/4/8 GPUs, so runs from before that emit
# `<model>_training.csv` rather than `<model>_training_1gpu.csv`. Both are
# listed so a page spanning the rename still shows the older runs; leaves that
# do not appear in the data are dropped below.
LEAVES = (
    ("training_1gpu", "Training 1 GPU"),
    ("training_2gpu", "Training 2 GPU"),
    ("training_4gpu", "Training 4 GPU"),
    ("training_8gpu", "Training 8 GPU"),
    ("training", "Training (pre-split)"),
    ("inference_1gpu", "Inference 1 GPU"),
    ("inference_2gpu", "Inference 2 GPU"),
    ("inference_4gpu", "Inference 4 GPU"),
    ("inference_8gpu", "Inference 8 GPU"),
)

# What `doc["series"][mode]` carries. The page reads one field per mode: the
# run-to-run noise floor it quotes under every per-module card. `mode_series`
# also computes the suite-wide index, the totals and the per-category splits --
# the summary this prints reads them, and the category list falls out of the
# same pass -- but nothing has drawn them since the aggregate page was removed,
# so they are not published. Add a key here to put one back in `trends.json`.
PUBLISHED_SERIES_KEYS = ("noise_pct",)

# The percentile of the module-level run-to-run change that counts as noise.
# At p90, one module-pair in ten clears the floor on a quiet night, which is
# the level any wobble on a per-module chart has to beat to be worth reading.
NOISE_PCT = 90


def pct(values, p):
    """The p-th percentile, nearest-rank, of an unsorted list."""
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, max(0, math.ceil(p / 100 * len(s)) - 1))]


def group_of(model):
    """The category a model name belongs to.

    An unknown model is kept under its own first segment rather than dropped:
    a model added to `perf_tools/hlo_eval_tools/` under a new category should
    appear on the page before anyone remembers to edit `GROUPS`.
    """
    for key, _ in GROUPS:
        if model == key or model.startswith(key + "_"):
            return key
    return model.split("_", 1)[0]


def clean(s):
    """Strip the stamping step's stray `$` from one field.

    `rocm_xla_perf_nightly.yml` stamps each row by prepending the timestamp,
    commit and mode with `awk -v OFS="$sep"`, where the workflow passes `$'\\t'`
    as `sep`. The shell that step runs under does not interpret that quoting, so
    `OFS` ends up as `$` followed by a tab and every stamped field is published
    as `therock_nightly$`. Reading it off here keeps the dashboard working on
    the snapshots already on the branch; it is a no-op on a clean field.
    """
    return s.strip().rstrip("$")


def read_table(path, delimiter):
    """One delimited file as a list of dicts, with the `$` taken off."""
    with open(path, newline="") as f:
        rows = list(csv.reader(f, delimiter=delimiter))
    if not rows:
        return []
    header = [clean(h) for h in rows[0]]
    return [dict(zip(header, (clean(v) for v in r))) for r in rows[1:] if any(r)]


def read_runs(data_dir):
    """Every published run, oldest first.

    Directory names are `<stamp>-<sha6>` as the nightly writes them
    (`20261113T021256Z-ced35e`), so a lexical sort is chronological. `run.json`
    is the manifest the publish step wrote; a directory without one is not a
    run directory and is left alone.
    """
    runs = []
    for name in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, name)
        manifest = os.path.join(path, "run.json")
        if not os.path.isdir(path) or not os.path.exists(manifest):
            continue
        with open(manifest) as f:
            meta = json.load(f)
        runs.append({"name": name, "path": path, "meta": meta})
    return runs


def read_modules(run):
    """`{mode: {(model, leaf, module): duration_ms}}` for one run.

    Keyed by the whole triple because the module id alone is not unique:
    `module_3910` is a different module in `multimodal_lit` than it is in
    `vision_diffusion_clip`, and both are measured.
    """
    out = {}
    for mode, _ in MODES:
        path = os.path.join(run["path"], mode, "hlo_eval.tsv")
        if not os.path.exists(path):
            continue
        durations = {}
        for row in read_table(path, "\t"):
            try:
                durations[(row["model"], row["leaf"], row["module"])] = float(row["duration_ms"])
            except (KeyError, ValueError):
                continue  # a row the runner could not time; absent, not zero
        if durations:
            out[mode] = durations
    return out


def read_latency(run):
    """`{mode: {num_gpus: row}}` for one run, from the `final` rows only.

    The tool appends a row every `--report-interval-sec` as well as one summary
    row per invocation; the interval rows are snapshots of the same run, so
    pooling them would weight a run by how long it happened to take. `final` is
    the figure the tool prints as its result.

    Every mode is read and every mode is plotted. The `hip_version` column
    beside the timings is what names the build each stack actually was -- ROCm
    10.0 is HIP 7.15 whenever it was measured -- and it is the only column in
    the published run that says so.
    """
    out = {}
    for mode, _ in MODES:
        path = os.path.join(run["path"], mode, "latency.csv")
        if not os.path.exists(path):
            continue
        by_gpus = {}
        for row in read_table(path, ","):
            if row.get("phase") != "final":
                continue
            try:
                by_gpus[int(row["num_gpus"])] = row
            except (KeyError, ValueError):
                continue
        if by_gpus:
            out[mode] = by_gpus
    return out


def geomean(ratios):
    """The geometric mean -- the right average for a set of ratios.

    An arithmetic mean of ratios is not symmetric: a module that halves (0.5)
    and one that doubles (2.0) average to 1.25, reporting a 25% regression
    where nothing changed. In logs they cancel, which is what this does.
    """
    return math.exp(sum(math.log(r) for r in ratios) / len(ratios)) if ratios else None


def core_set(per_run, mode):
    """The modules a mode's series is defined over: those its latest run timed.

    Anchoring on the latest run rather than on the intersection of every run
    keeps one truncated night from permanently shrinking the suite, and keeps
    a module added today from being excluded because last week's runs predate
    it.
    """
    for run in reversed(per_run):
        if mode in run:
            return set(run[mode])
    return set()


def noise_floor(per_run, mode, core):
    """The run-to-run change a quiet night produces anyway, as a fraction.

    Every module measured by two consecutive runs contributes one |change|, and
    the p90 of that pile is the floor. It is a property of the measurement, not
    of any one night: the modules are replayed in isolation on a shared runner,
    and nothing here reports a variance that could be used instead.
    """
    deltas = []
    for before, after in zip(per_run, per_run[1:]):
        a, b = before.get(mode, {}), after.get(mode, {})
        for key in core:
            if key in a and key in b and a[key] > 0:
                deltas.append(abs(b[key] / a[key] - 1))
    return pct(deltas, NOISE_PCT)


def baselines(per_run, mode, core):
    """Each core module's first measurement, and which run that was.

    The index is read as "against where this window started", so the baseline
    is per module: a module first timed halfway through the window still gets
    an index from that point rather than dropping the whole run's geomean.
    """
    base = {}
    for i, run in enumerate(per_run):
        for key, value in run.get(mode, {}).items():
            if key in core and key not in base and value > 0:
                base[key] = (value, i)
    return base


def mode_series(per_run, mode):
    """One mode's whole series: index, totals, per-group totals, coverage."""
    core = core_set(per_run, mode)
    base = baselines(per_run, mode, core)
    groups = [key for key, _ in GROUPS if any(group_of(k[0]) == key for k in core)]

    out = {
        "index": [],
        "total_ms": [],
        "n": [],
        "complete": [],
        **{f"group_{g}": [] for g in groups},
    }
    for run in per_run:
        durations = run.get(mode, {})
        measured = {k: v for k, v in durations.items() if k in core}
        whole = len(measured) == len(core) and bool(core)

        out["n"].append(len(measured) or None)
        out["complete"].append(whole)
        # A sum over a subset is smaller than a sum over the set, which on a
        # chart is indistinguishable from things getting faster. A run that did
        # not cover the suite reports no total at all.
        out["total_ms"].append(sum(measured.values()) if whole else None)
        for g in groups:
            out[f"group_{g}"].append(
                sum(v for k, v in measured.items() if group_of(k[0]) == g) if whole else None)
        # The index tolerates a partial run: it averages ratios, so a missing
        # module drops out of the average instead of deflating it. `n` says how
        # many modules are behind the point.
        ratios = [v / base[k][0] for k, v in measured.items() if k in base and v > 0]
        out["index"].append(geomean(ratios) * 100 if ratios else None)

    out["noise_pct"] = noise_floor(per_run, mode, core)
    out["core"] = len(core)
    return out, groups


def module_key(key):
    """One module's id in `trends.json`: `<model>|<leaf>|<module>`.

    A flat string because it is a JSON object key. `|` is the separator because
    none of the three parts can contain one -- they come from directory and
    file names under `perf_tools/hlo_eval_tools/`.
    """
    return "|".join(key)


def module_table(per_run, modes):
    """Every core module's whole series, per mode.

    This is the raw material the two aggregates are made of, and what the
    per-module charts plot directly: an aggregate answers "did the suite move",
    a module's own line answers "which one moved", and only the second names
    anything. Published as it is, so every figure on the page traces back to a
    duration the runner wrote.
    """
    keys = sorted({k for mode in modes for k in core_set(per_run, mode)})
    return (
        [{"key": module_key(k), "model": k[0], "leaf": k[1], "module": k[2],
          "group": group_of(k[0])} for k in keys],
        {mode: {module_key(k): [run.get(mode, {}).get(k) for run in per_run]
                for k in keys}
         for mode in modes},
    )


def latency_series(per_latency):
    """`{mode: {"<gpus>": {metric: [...]}}}`, plus the GPU counts measured.

    Two dimensions, because the nightly measures both: every stack in the
    matrix, at every GPU count the workflow runs the tool on. The page draws
    them as two sets of panels over the same series -- a stack per panel with
    the GPU counts as lines, and a GPU count per panel with the stacks as lines
    -- so neither dimension is the one that has to be held in the reader's
    head.

    A run that did not measure a (mode, GPU count) pair contributes `None`
    there rather than being skipped, so every series is one value per run and
    lines up with `runs` positionally. A pair no run ever measured is left out
    altogether instead of publishing a column of nulls.
    """
    gpu_counts = sorted({g for run in per_latency for by_gpus in run.values()
                         for g in by_gpus})
    series = {}
    for mode, _ in MODES:
        by_gpus = {}
        for gpus in gpu_counts:
            row = {metric: [] for metric, _, _ in LATENCY_METRICS}
            for run in per_latency:
                found = run.get(mode, {}).get(gpus)
                for metric, _, _ in LATENCY_METRICS:
                    try:
                        row[metric].append(float(found[metric]))
                    except (TypeError, KeyError, ValueError):
                        row[metric].append(None)
            if any(v is not None for v in row["p50_us"]):
                by_gpus[str(gpus)] = row
        if by_gpus:
            series[mode] = by_gpus
    return gpu_counts, series


def hip_versions(per_latency, modes):
    """The HIP runtime each mode measured with, per run.

    Only the latency tool records it, so this is the single place the page can
    say *which* ROCm a point was measured on. The `rocm_version` column beside
    it is not used: the tool writes the `--label` value into it, so on these
    snapshots it reads `therock_nightly`.
    """
    return {mode: [run.get(mode, {}).get(min(run[mode]), {}).get("hip_version")
                   if run.get(mode) else None
                   for run in per_latency]
            for mode in modes}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True,
                    help="the `data/` directory of a perf-metrics-data checkout")
    ap.add_argument("--out", required=True, help="where to write trends.json")
    ap.add_argument("--window-days", type=int, default=None,
                    help="only read runs from the last N days (default: all)")
    args = ap.parse_args()

    runs = read_runs(args.data)
    if args.window_days is not None:
        cut = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=args.window_days)
        runs = [r for r in runs
                if dt.datetime.strptime(r["name"].split("-")[0], "%Y%m%dT%H%M%SZ")
                .replace(tzinfo=dt.timezone.utc) >= cut]
    if not runs:
        raise SystemExit(f"no run directories under {args.data}")

    per_run = [read_modules(r) for r in runs]
    per_latency = [read_latency(r) for r in runs]

    # Only the modes that actually appear, so a mode retired from the matrix
    # stops being plotted rather than drawing an empty series forever.
    modes = [m for m, _ in MODES if any(m in r for r in per_run)]
    if not modes:
        raise SystemExit("no hlo_eval.tsv found in any run")

    series, groups = {}, []
    for mode in modes:
        series[mode], mode_groups = mode_series(per_run, mode)
        for g in mode_groups:
            if g not in groups:
                groups.append(g)

    modules, module_values = module_table(per_run, modes)
    gpu_counts, latency = latency_series(per_latency)
    # The stacks the tool measured, which need not be the stacks that produced
    # HLO timings: a mode can lose one step and publish the other.
    latency_modes = [m for m, _ in MODES if m in latency]
    # Every stack either half of the run produced, in MODES order.
    all_modes = [m for m, _ in MODES if m in modes or m in latency_modes]
    # Only the leaves that actually appear, in LEAVES order, so the page draws
    # a tab per suite the runner produced rather than an empty one.
    leaves = [(k, l) for k, l in LEAVES if any(m["leaf"] == k for m in modules)]

    labels = dict(MODES)
    group_labels = dict(GROUPS)
    doc = {
        "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "repository": runs[-1]["meta"].get("repository", "openxla/xla"),
        # One entry per published run, oldest first: the x axis of every chart.
        "runs": [{
            "stamp": r["name"],
            "iso": r["meta"].get("timestamp"),
            "day": (r["meta"].get("timestamp") or "")[:10],
            "commit": r["meta"].get("commit"),
            "sha": r["meta"].get("xla_sha"),
            "run": r["meta"].get("workflow_run"),
        } for r in runs],
        "modes": [{"key": m, "label": labels[m]} for m in modes],
        # The model categories, which order and head the per-module panels.
        "groups": [{"key": g, "label": group_labels.get(g, g)} for g in groups],
        # The two suites, one per-module tab each.
        "leaves": [{"key": k, "label": l} for k, l in leaves],
        "series": {m: {k: s[k] for k in PUBLISHED_SERIES_KEYS}
                   for m, s in series.items()},
        # Every module, and every module's own series: what the per-module
        # charts plot straight out of the file.
        "modules": modules,
        "module_values": module_values,
        # Not just the stacks with HLO timings: the page labels the latency
        # panels with the HIP version too.
        "hip": hip_versions(per_latency, all_modes),
        "latency": {
            # Its own mode list rather than the one above: the latency tool and
            # the HLO runner are separate steps of the same job, so a stack can
            # appear in one and not the other, and the latency charts are drawn
            # from this one.
            "modes": [{"key": m, "label": labels[m]} for m in latency_modes],
            "gpus": gpu_counts,
            "metrics": [{"key": k, "label": l, "unit": u} for k, l, u in LATENCY_METRICS],
            "series": latency,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, separators=(",", ":"))

    first, last = runs[0]["name"], runs[-1]["name"]
    print(f"{len(runs)} runs ({first} .. {last})")
    for mode in modes:
        s = series[mode]
        idx = [v for v in s["index"] if v is not None]
        partial = sum(1 for c in s["complete"] if not c)
        where = (f"index {min(idx):.1f}-{max(idx):.1f} (now {idx[-1]:.1f})"
                 if idx else "no index")
        print(f"  {mode:21s} {s['core']:3d} modules, {where}")
        print(f"  {'':21s} noise p{NOISE_PCT} {(s['noise_pct'] or 0) * 100:.1f}%"
              + (f", {partial} partial run(s)" if partial else ""))
    for key, label in leaves:
        n = sum(1 for m in modules if m["leaf"] == key)
        print(f"  {label.lower():21s} {n:3d} per-module charts")
    if latency:
        print(f"  latency: GPU counts {gpu_counts}")
        for mode in latency_modes:
            # How many runs actually carry each pair, so a stack that only
            # started being measured recently is visible here rather than only
            # as a short line on the page.
            covered = ", ".join(
                f"{g}gpu {sum(1 for v in latency[mode][g]['p50_us'] if v is not None)}"
                f"/{len(runs)}"
                for g in sorted(latency[mode], key=int))
            print(f"  {mode:21s} {covered}")
    else:
        print("  latency: no final rows found")
    print(f"wrote {args.out} ({os.path.getsize(args.out)} bytes)")


if __name__ == "__main__":
    main()
