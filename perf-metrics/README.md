# perf-metrics: the trend dashboard for the ROCm perf nightly

[`rocm_xla_perf_nightly.yml`](../.github/workflows/rocm_xla_perf_nightly.yml)
measures one night at a time and publishes it to the `perf-metrics-data`
branch. This turns every published night into one page:
<https://rocm.github.io/xla/perf-metrics/>.

The measuring lives in [`perf_tools/`](../perf_tools) and nothing here
re-measures anything. `trends.py` reads what the nightly wrote and computes
only ratios, sums and the noise floor those ratios are read against; the page
draws that and adds no definitions of its own.

> **Not the CI trends.** The site carries two trend dashboards, and this is the
> one about **performance**: how fast the benchmarked code runs, per ROCm
> stack. Its sibling [`ci-metrics/`](../ci-metrics) is about how long CI takes
> to answer a pull request -- different question, different data branch,
> different collector, and a point there is one day pooled from overlapping
> snapshots rather than one benchmark run. The two pages are deliberately built
> the same way -- same chart primitives, same filter row, same tabs -- so that
> knowing one is knowing both, and they share nothing else: neither reads the
> other's data, and no figure on one has a counterpart on the other. They are
> compared side by side in the [root README](../README.md#dashboards).

## What the nightly publishes

One directory per run, named `<stamp>-<sha6>`:

```
data/20261113T021256Z-ced35e/
  run.json                              timestamp, the openxla/xla commit, the matrix
  therock_release_10.0/hlo_eval.tsv     model, leaf, module, duration_ms
  therock_release_10.0/latency.csv      the HIP latency tool, one row per report
  therock_release_10.1/hlo_eval.tsv
  therock_release_10.1/latency.csv
  therock_nightly/hlo_eval.tsv
  therock_nightly/latency.csv
```

All three ROCm stacks replay the same HLO modules against the **same** pinned
`openxla/xla` commit, which is what makes a difference between them a statement
about the stack. Which stack each one *was* is in `run.json`: `matrix` records
the whole benchmark matrix as `rocm-config` built it -- every mode with the
TheRock release it pulled, the tarball URL and the digest that pinned it --
while `modes` lists the subset that actually published results, so a mode in
one list and not the other is a mode that failed. Nothing in the TSV or CSV
rows carries that, which is why the manifest has to.

`latency.csv` is written for **every** stack, at 1, 2 and 4 GPUs, with one
binary per stack compiled by that stack's own `hipcc`. The tool characterises
the ROCm runtime rather than the XLA tree, which is precisely why each stack has
to measure it: the dispatch and copy overhead it times is the part that differs
between a pinned release and the nightly.

Between 2026-11-04 and the day that became true the nightly ran the tool on the
newest stack alone, so the release stacks have a stretch of runs with no
`latency.csv` at all. `trends.py` publishes those runs as nulls and the page
draws the break as a break.

> **The stamped columns carry a stray `$`.** The nightly prepends the
> timestamp, commit and mode to each row with `awk -v OFS="$sep"`, where the
> workflow passes `$'\t'` as `sep`; the shell that step runs under does not
> interpret that quoting, so `OFS` becomes `$` followed by a tab and every
> stamped field is published as `therock_nightly$`. `clean()` in `trends.py`
> strips it, which reads the snapshots already on the branch and is a no-op on
> a clean field. Fixing the nightly would not remove the need for it.

## Run it

```bash
git clone --branch perf-metrics-data --depth 1 <repo> /tmp/perf-data
python3 trends.py --data /tmp/perf-data/data --out site/trends.json
python3 -m http.server -d site 8000     # then open localhost:8000
```

Python 3.10 or newer, standard library only -- no Jinja2, no pip install. That
is why the Pages job can build this section without installing anything.
`--window-days N` trims the read to recent runs, which is what would let a
caller sparse-checkout only those.

## The figures

**One point per run, not per day.** `ci-metrics` pools its snapshots by day
because their 24h windows overlap unevenly. Perf runs do not overlap at all:
each is one measurement of one pinned commit, and that commit is what a
regression gets blamed on. Two runs on one day are two points, and the x axis
is labelled by date, with the UTC time added only where a date repeats.

**One figure: the module.** Every HLO module gets its own line, one panel each,
split into the training and inference suites -- a module against its own past,
which is the only comparison these numbers support.

The page used to lead with two suite-wide aggregates, a geomean index and a
total. Both are gone. They averaged away the one thing the suite is watched for:
a suite that holds still can still contain a module that doubled, and no
aggregate says which one -- you had to open a per-module tab to find out, which
is where the reading actually happened. The total had a second problem of its
own: it is mostly the three heavy modules (alphafold3, stable diffusion 1.5,
sdxl), so it moved when they moved and said nothing about the other forty.

`trends.py` still computes them -- the summary it prints on the console reports
the index per stack, which is a quick sanity check on a nightly without opening
the page, and the model-category list falls out of the same pass. They are no
longer written to `trends.json`; `PUBLISHED_SERIES_KEYS` is the switch.

**The core set** of a mode is the modules its *latest* run measured. Anchoring
on the latest run rather than on the intersection of every run keeps one
truncated night from permanently shrinking the suite, and keeps a module added
today from being excluded because last week's runs predate it. It is what the
noise floor is measured over, and what the console summary counts.

**The noise floor** is the 90th percentile of every module's change between
consecutive runs: about 2.4% on the release stacks and 3.1% on nightly, against
medians near 0.5%. The tool times each module once per run, so that spread is
the only evidence available for what a quiet night looks like, and it is the
level a per-module line has to clear to be worth chasing. Every card that plots
a module quotes it, because the panels are close-ups and a close-up makes 1%
look like an event. A window of one run has no floor at all -- there is no
previous run to difference against -- and the page says so rather than leaving
the sentence blank.

**Reading a per-module panel.** Each has its **own** y axis, bounded by its own
readings. The suite runs from detr at 1.4ms to alphafold3 at 1597ms, so a shared
scale would flatten all but the heaviest into one flat line; the cost is that
panels are comparable with themselves over time and never with each other, which
is the comparison the page is for. Nothing here compares one module's absolute
cost with another's; the figures are in the table view for anyone who wants to.

Every chart on a detail tab is **one per row, full width** -- panels never sit
in columns there. Side by side they were narrow enough that the x axis could
only carry a few ticks, which is what had pushed the run's commit into a
tooltip; down the page each gets a labelled axis with a two-line tick (date,
then the commit the run benchmarked) and its end labels. The overview is the
one place a grid of charts is right, and it gives up those axes to earn it --
see *The overview* below.

The branch shows what that is for. qwen3 `module_0082` went to 451ms on
2026-11-07 and back to 44.7ms the next night, while reading 44.6-45.0ms on every
other run and on both release stacks -- a single-stack excursion on a shared
runner, which is what nearly every large move on these charts turns out to be.
A module that jumps and *stays* is the other kind, and the panel shows the
difference at a glance where an aggregate would not.

**Latency** is `rocm_latency_check_tool`, read from its `final` rows only --
the tool also appends an `interval` row every few seconds, and pooling those
would weight a run by how long it happened to take. A figure is addressed by a
**(stack, GPU count) pair**: every stack in the matrix, at 1, 2 and 4 GPUs.

Nine series on one chart would be a thicket that says nothing about which
dimension moved, so the tab draws the same numbers twice, each time giving one
dimension to the panels and the other to the lines:

| Card | A panel is | A line is | Answers |
|---|---|---|---|
| **Per stack** | one ROCm stack | one GPU count | how a runtime's latency grows as the pipeline is spread wider |
| **Across ROCm stacks** | one GPU count | one ROCm stack | what the stacks cost against each other, at a matched width |

Every panel on the tab shares **one** y axis, taken from the whole selection,
so a panel can be read against the ones above it and against the other card.
Colour always encodes the lines *within* a panel and the panel title names the
other dimension, which is why the two dimensions never share a hue: stacks keep
palette slots 1-3 on every tab, GPU counts take 5-7 (validated as a set, all
pairs, both themes -- worst CVD dE 17.6 light / 13.0 dark).

**One figure: the median.** The tool also writes p99, mean and QPS, and the page
used to offer all four behind a chip row. It bought nothing. QPS is `1e6/mean`;
the mean tracks the median except where a stall drags it; and the **p99 is a
handful of requests**, moved by an order of magnitude by one stall (4.4ms to
67ms on 2026-11-12), so it counts stalls rather than measuring latency. Three
more ways to draw one number, two of them misleading. `LATENCY_METRICS` in
`trends.py` is the single switch: add a row back and it returns to the charts
and the table together.

The `rocm_version` column is not used: the tool writes the `--label` value into
it, so a row reads `therock_nightly` rather than a version. `hip_version`
beside it is the real thing and is read for every stack -- a pinned release's
HIP version is a fact that does not go stale, so it names the build behind each
stack chip and under each per-stack panel.

## The page

```
site/index.html   the document: every heading and every sentence of guidance
site/app.js       plain SVG built in the DOM -- no chart library, no build step
site/styles.css   a copy of ci-metrics/site/styles.css, perf rules appended
```

Four tabs over one stack filter, which scopes all four:

- **Overview** -- a contact sheet of the other three: a row per tab, a
  thumbnail per chart that tab draws full size. See below.
- **Training** and **Inference** -- one chart per HLO module of that suite,
  grouped by model category, one line per stack. Two tabs rather than one list
  because they are two suites: training HLO carries the backward pass, the
  gradient all-reduce and the optimizer update, so a training module has no
  inference counterpart to sit beside. **Training leads** here and in the
  overview's rows: it is the larger suite and the one a compiler change moves
  first. A tab whose suite the data does not carry is removed rather than shown
  empty; `LEAVES` in `trends.py` is the order.
- **Latency** -- the HIP latency tool, every stack at every GPU count, as the
  two cards above. This tab adds one filter of its own: the GPU counts, which
  scope both cards at once -- and the overview, whose latency row draws the
  same lines.

### The overview

**Rows for the three views, columns for the charts inside one.** The row
headings -- `TRAINING`, `INFERENCE`, `LATENCY` -- are the page's three subjects,
so they read down the page in that order, each starting at the left margin where
the eye returns. Inside a row the thumbnails are peers and nothing orders them
but their category, so they flow across the full width. That is also what lets a
15-panel row and a 28-panel row sit under each other: as columns, the 3-panel
latency one was a stub beside a long one, with the right third of the card empty.

**The two suite rows are split by model category** -- Language models, Vision +
diffusion, Multimodal, Science -- the same grouping and order the detail tabs
use, from `GROUPS` in `trends.py`. A perf change rarely hits one model; it hits a
kind of model, and a category that has gone soft reads as a block of panels that
moved together rather than as a few scattered names. The latency row has no
category headings: its panels are ROCm stacks, which are not models.

**The cells are a grid, and hovering one pops its chart out full size.** A
thumbnail is cut to what still reads at a quarter of the card's width -- two
gridlines, the window's two end dates, no commit under them, the module id on
its own line because five inference model names cover two modules each. That is
small enough to fit forty-odd on a screen and too small to answer *when*, so it
does not try: hover (or tab to) any cell and the same chart is redrawn at
560px over the grid, with the full y ladder, a tick per run carrying that run's
commit, and the latest figure labelled on each line.

The pop-out **never takes the pointer** (`pointer-events: none`). One that could
be hovered would steal the hover from the cell that opened it, which closes it,
which gives the hover back -- a flicker loop. The cost is that the enlarged
chart has no crosshair of its own, so the thumbnails are drawn without one
either (`crosshair: false`) rather than putting two readouts under one pointer;
the crosshair lives on the detail tabs, where the chart is real. The pop-out
opens after a 90ms beat so sweeping across a row does not draw a chart for every
cell it crosses, follows the anchor on scroll, and closes on leave, blur,
Escape, a tab change or a redraw.

**Click** any panel and its full-size chart opens on the tab that owns it,
**scrolled to and briefly highlighted**; a row heading opens its tab at the top.
Both are real `<button>`s, so the keyboard reaches them in order. The table
toggle is hidden here for the same reason the thumbnail axes are thin -- each of
the other three tabs carries the table for its own charts.

Grids here, one chart per row there, and the two are not in tension: a detail tab
is *read* (one module across a month, with the axis and the commit under every
tick), the overview is *scanned* (forty-odd thumbnails at once, looking for the
one with a step in it).

`styles.css` is a copy rather than a shared file. The two dashboards are
separate sections of the Pages site deployed by separate workflows, a shared
stylesheet would let a restyle of one silently repaint the other, and each
`site/` has to be servable on its own for the preview command above to work.

A view whose `trends.json` lacks its keys says so rather than disappearing: the
page and its data are deployed together but built by different steps, and a
tab that is simply absent looks exactly like a deploy that never happened.

## How it reaches the web

[`perf_metrics_pages.yml`](../.github/workflows/perf_metrics_pages.yml) deploys
after every perf nightly, on a push to `perf-metrics/`, or on demand.

GitHub Pages serves one deployment per repository and a deployment replaces the
whole site, so **all three** Pages workflows -- `scaling_book_pages.yml`,
`ci_metrics_pages.yml` and this one -- build **all three** sections through the
shared [`build-pages-site`](../.github/actions/build-pages-site/action.yml)
action. A workflow that published only its own section would delete the others.
The three are serialised by the `pages` concurrency group.

Two things about the trigger are worth knowing:

- It deploys on a **failed** perf nightly too, and only skips a cancelled one.
  A nightly that loses one of its three matrix modes still publishes the modes
  that finished -- `publish-perf-metrics` runs `if: always()` -- so a `failure`
  conclusion routinely carries new results.
- `workflow_run` only fires for workflow files on the **default branch**, so
  until this file is merged there the `push` and `workflow_dispatch` triggers
  are what reach the page.
