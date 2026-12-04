/* ROCm perf metrics trends.
 *
 * Plain SVG built in the DOM: no chart library, no CDN, no build step -- the
 * page is three static files next to a trends.json, which is what the Pages
 * job uploads. Every definition lives in perf-metrics/trends.py; nothing is
 * recomputed here beyond axis scaling and the percentages the tooltips show.
 *
 * The chart primitives (lineChart, kpiRow, ticks, the crosshair) are the
 * ci-metrics ones with the day axis generalised to a run axis: a perf point is
 * one nightly against one pinned XLA commit, and two nightlies can land on the
 * same day.
 *
 * Every chart here plots one thing against its own past: an HLO module, or a
 * (stack, GPU count) latency pair. There is deliberately no suite-wide
 * aggregate -- see the Tabs note in perf-metrics/README.md.
 */
'use strict';

const SVG_NS = 'http://www.w3.org/2000/svg';

/* The only latency figure the page draws, and the one key `trends.json` now
 * carries (see LATENCY_METRICS in trends.py for why the other three went). A
 * constant rather than state: there is nothing left to switch between. */
const METRIC = 'p50_us';

const state = {
  data: null,
  // Resolved at boot from the data: the first suite the runner produced, or the
  // latency tab if it produced none. No tab is the page's permanent home.
  tab: null,
  // Every stack the trends.json names, in one order, whichever tab carries it.
  allModes: [],
  modes: new Set(),
  // The latency tab's second dimension; the other tabs have one series per
  // stack and ignore it.
  gpus: new Set(),
  // A module key parked by an overview thumbnail for `renderLeaf` to scroll to.
  scrollTo: null,
  table: false,
};

/* ---- formatting ---------------------------------------------------------- */

/* Module times span three orders of magnitude (detr at 1.4ms, alphafold3 at
 * 1597ms), so the unit follows the value rather than being fixed. */
const fmtMs = (v) => {
  if (v == null) return '--';
  if (v >= 10000) return `${(v / 1000).toFixed(1)}s`;
  if (v >= 100) return `${Math.round(v)}ms`;
  if (v >= 10) return `${v.toFixed(1)}ms`;
  return `${v.toFixed(2)}ms`;
};

const fmtUs = (v) => (v == null ? '--' : v >= 1000 ? `${(v / 1000).toFixed(2)}ms` : `${Math.round(v)}µs`);

/*
 * One number style per axis.
 *
 * The formatters above switch unit and precision with the value, which is right
 * for a lone figure and wrong for a ladder of them: an axis of 100ms, 80.0ms,
 * 60.0ms reads as two scales spliced together. `.axis` takes the style the
 * largest tick needs and gives it to every tick, so the ladder is uniform while
 * tooltips and end labels keep the full precision of each value.
 */
fmtMs.axis = (max) => {
  if (max >= 10000) return (v) => (v == null ? '--' : `${(v / 1000).toFixed(1)}s`);
  if (max >= 100) return (v) => (v == null ? '--' : `${Math.round(v)}ms`);
  if (max >= 10) return (v) => (v == null ? '--' : `${v.toFixed(1)}ms`);
  return (v) => (v == null ? '--' : `${v.toFixed(2)}ms`);
};

fmtUs.axis = (max) => (max >= 1000
  ? (v) => (v == null ? '--' : `${(v / 1000).toFixed(2)}ms`)
  : (v) => (v == null ? '--' : `${Math.round(v)}µs`));
const fmtQps = (v) => (v == null ? '--' : Math.round(v).toLocaleString());

const MONTHS = ['', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

const fmtDay = (iso) => {
  if (!iso) return '--';
  const [, m, d] = iso.split('-');
  return `${MONTHS[+m]} ${+d}`;
};

const hhmm = (iso) => (iso ? iso.slice(11, 16) : '');

/**
 * The x-axis label for one run: a date, and the commit it benchmarked.
 *
 * The date alone, except where another run shares it -- the nightly is also
 * run by hand, so two landed on Nov 4 and two on Nov 6. Those get the UTC time
 * as well, which is the only thing that tells them apart on an axis.
 */
function runLabel(i) {
  const runs = state.data.runs;
  const r = runs[i];
  const shared = runs.some((o, k) => k !== i && o.day === r.day);
  return {
    day: shared ? `${fmtDay(r.day)} ${hhmm(r.iso)}` : fmtDay(r.day),
    sha: r.commit || '',
  };
}

/**
 * One two-line x-axis tick: the date, with the run's `openxla/xla` commit set
 * under it.
 *
 * The commit is on the axis rather than only in the tooltip because it is what
 * a reader goes looking for the moment a line steps, and an axis of bare dates
 * sends them hunting for it. It is set one size down, in the monospace face the
 * rest of the page gives shas, so it reads as the date's footnote and not as a
 * second axis competing with it.
 */
function tickLabel(g, px, py, i, size = 11) {
  const { day, sha } = runLabel(i);
  const t = svg('text', {
    x: px, y: py, 'text-anchor': 'middle', fill: 'var(--text-muted)', 'font-size': size,
  });
  const top = svg('tspan', { x: px });
  top.textContent = day;
  t.append(top);
  if (sha) {
    const bot = svg('tspan', {
      x: px, dy: size + 1.5, class: 'tick-sha', 'font-size': size - 1.5,
    });
    bot.textContent = sha;
    t.append(bot);
  }
  g.append(t);
}

const modeColor = (i) => `var(--series-${i + 1})`;
/* GPU counts take slots 5-7, clear of the stacks in 1-3. The latency tab draws
 * both dimensions on one screen -- stacks as the lines of one set of panels,
 * GPU counts as the lines of the other -- so a hue that means "ROCm 10.1" in
 * one card must not mean "2 GPUs" in the next. Validated as a set, all pairs,
 * in both themes: worst CVD dE 17.6 light / 13.0 dark, normal-vision 28.1 /
 * 19.7. */
const gpuColor = (i) => `var(--series-${((i + 4) % 7) + 1})`;

/**
 * A stack's colour, by identity rather than by its rank in whatever list is
 * being drawn.
 *
 * `state.allModes` is the page's one ordered list of stacks, so a stack keeps
 * its hue across tabs and a filter that drops one never repaints the others.
 */
const modeColorOf = (key) => modeColor(state.allModes.findIndex((m) => m.key === key));

/** A GPU count's colour, likewise fixed to the count and not to its position. */
const gpuColorOf = (g) => gpuColor((state.data.latency?.gpus ?? []).indexOf(g));

const gpuLabel = (g) => `${g} GPU${g === 1 ? '' : 's'}`;

/* ---- tiny DOM helpers ---------------------------------------------------- */

function el(tag, attrs = {}, children = []) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    // An absent attribute is absent, not the string "undefined".
    if (v === null || v === undefined) continue;
    if (k === 'class') n.className = v;
    else if (k === 'text') n.textContent = v;
    else if (k === 'html') n.innerHTML = v;
    else n.setAttribute(k, v);
  }
  for (const c of [].concat(children)) if (c) n.append(c);
  return n;
}

function svg(tag, attrs = {}) {
  const n = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) n.setAttribute(k, v);
  }
  return n;
}

function swatch(color, dashed) {
  return el('span', { class: dashed ? 'swatch dashed' : 'swatch', style: `--c:${color}` });
}

/* ---- scales -------------------------------------------------------------- */

/** Round a maximum up to a readable tick step, and return the tick values. */
function ticks(max, count = 4, min = 0) {
  if (!(max > min)) return { min: 0, max: max > 0 ? max : 1, values: [0, max > 0 ? max : 1] };
  const raw = (max - min) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const bottom = Math.floor(min / step) * step;
  const top = Math.ceil(max / step) * step;
  const values = [];
  for (let v = bottom; v <= top + step / 2; v += step) values.push(+v.toFixed(6));
  return { min: bottom, max: top, values };
}

/** Which run indices get an x-axis label, without colliding with the last. */
function labelIndices(n, x, minGap) {
  const every = Math.max(1, Math.ceil(n / Math.max(1, Math.floor(x(n - 1) / minGap))));
  const idxs = [];
  for (let i = 0; i < n; i += every) idxs.push(i);
  const last = n - 1;
  if (idxs[idxs.length - 1] !== last) {
    // Drop any label the forced final one would sit on top of.
    while (idxs.length && x(last) - x(idxs[idxs.length - 1]) < minGap * 0.8) idxs.pop();
    idxs.push(last);
  }
  return idxs;
}

/**
 * Which points of a series get a drawn marker.
 *
 * All of them while the axis is short enough to carry them. Past that a dot per
 * run is more ink than line -- a month of nightlies times three stacks is over
 * 150 dots, and the shape of the line is the thing being read -- so only the
 * ends of each unbroken stretch are kept: the first and last reading, and both
 * sides of every gap. A stretch of one is a lone reading with no line to draw,
 * and is marked at any density.
 */
function markIndices(values, dense) {
  const out = [];
  for (let i = 0; i < values.length; i++) {
    if (values[i] == null) continue;
    // `values[-1]` and `values[length]` are undefined, so the series' own two
    // ends count as ends of a stretch without a special case.
    if (!dense || values[i - 1] == null || values[i + 1] == null) out.push(i);
  }
  return out;
}

/* ---- line chart ---------------------------------------------------------- */

/**
 * A multi-series line chart over the shared run axis.
 * `series` is [{label, color, values[], dash?}]; nulls break the line.
 *
 * `zeroBased` is false for indices and latencies, whose interesting range is a
 * few percent above a large floor: a zero-based axis would flatten every one
 * of them into the same straight line.
 *
 * `range` forces the y extent instead of taking it from this chart's own
 * values, which is what makes a row of panels share one axis: every panel is
 * handed the extent of the whole set, so the same height means the same figure
 * in all of them. `height` shrinks a panel; `directLabels` is dropped there,
 * since end labels from a neighbouring panel's lines have nowhere to go.
 *
 * `crosshair` false drops the hover layer. The overview's thumbnails set it:
 * hovering one pops out this same chart at full size (see `showPopout`), and a
 * tooltip under the pop-out would be two readouts fighting over one pointer.
 *
 * `compact` is the overview's thumbnail: a third of a column wide, so the axis
 * furniture is cut to what still reads at that size -- two gridlines instead of
 * a ladder, the window's two end dates instead of a tick per run, and no commit
 * under them (six characters of mono at 8px is a smudge). It keeps the
 * crosshair: the tooltip is where the overview gives back the figures its axes
 * dropped, and the panel it belongs to opens the full-size chart on click.
 */
function lineChart(host, {
  series, fmt, zeroBased = true, directLabels = true, height = 252, range = null,
  compact = false, crosshair = true,
}) {
  const runs = state.data.runs;
  host.textContent = '';
  const width = Math.max(compact ? 150 : 320, host.clientWidth);
  // The bottom band holds two lines of tick: the date and the commit under it.
  // Without end labels the right margin only has to hold the last x-axis
  // label's overhang: those are centred on the final run, and "Nov 13 02:12"
  // is half as wide again as "Nov 13".
  const M = compact
    ? { top: 8, right: 10, bottom: 16, left: 42 }
    : { top: 14, right: directLabels ? 92 : 38, bottom: 46, left: 62 };
  const H = height;
  const plotW = width - M.left - M.right;
  const plotH = H - M.top - M.bottom;

  const flat = series.flatMap((s) => s.values).filter((v) => v != null);
  if (!flat.length) {
    host.append(el('p', { class: 'note empty', text: 'Nothing measured for this selection.' }));
    return;
  }
  const hi = range ? Math.max(range[1], ...flat) : Math.max(...flat);
  const lo = range ? Math.min(range[0], ...flat) : Math.min(...flat);
  // A little headroom below the lowest point, so a line never rides the axis.
  // A series that never moves has no range to clip to, so it falls back to a
  // zero-based axis rather than to a band of zero height.
  const floor = zeroBased || !(hi > lo) ? 0 : Math.max(0, lo - (hi - lo) * 0.25);
  const scale = ticks(hi, compact ? 2 : 4, floor);
  const span = scale.max - scale.min || 1;
  const x = (i) => (runs.length === 1 ? plotW / 2 : (i / (runs.length - 1)) * plotW);
  const y = (v) => plotH - ((v - scale.min) / span) * plotH;

  const root = svg('svg', { viewBox: `0 0 ${width} ${H}`, height: H, role: 'img' });
  const g = svg('g', { transform: `translate(${M.left},${M.top})` });
  root.append(g);

  // Gridlines: solid hairlines, one step off the surface. The ticks take one
  // style for the whole ladder (see `fmt.axis`), not one per value.
  const tickFmt = fmt.axis ? fmt.axis(scale.max) : fmt;
  for (const v of scale.values) {
    g.append(svg('line', {
      x1: 0, x2: plotW, y1: y(v), y2: y(v), stroke: 'var(--grid)', 'stroke-width': 1,
    }));
    const t = svg('text', {
      x: compact ? -6 : -10, y: y(v) + (compact ? 3 : 4), 'text-anchor': 'end',
      fill: 'var(--text-muted)', 'font-size': compact ? 9.5 : 11,
      'font-variant-numeric': 'tabular-nums',
    });
    t.textContent = tickFmt(v);
    g.append(t);
  }

  if (compact) {
    // The window's two ends, anchored inward so neither overhangs the panel.
    for (const [i, anchor] of [[0, 'start'], [runs.length - 1, 'end']]) {
      if (i === 0 && runs.length === 1) continue;
      const t = svg('text', {
        x: x(i), y: plotH + 12, 'text-anchor': anchor,
        fill: 'var(--text-muted)', 'font-size': 9.5,
      });
      t.textContent = fmtDay(runs[i].day);
      g.append(t);
    }
  } else {
    for (const i of labelIndices(runs.length, x, 78)) {
      tickLabel(g, x(i), plotH + 19, i);
    }
  }
  g.append(svg('line', {
    x1: 0, x2: plotW, y1: plotH, y2: plotH, stroke: 'var(--axis)', 'stroke-width': 1,
  }));

  // A wash under a lone line, which has nothing to be confused with: it gives
  // the one series a body instead of a hairline adrift in the panel. Never with
  // two or more -- overlapping washes muddy into a colour that is in no
  // palette, and the lines themselves stop being the loudest thing.
  if (series.length === 1) {
    const s = series[0];
    const id = `wash-${Math.random().toString(36).slice(2, 9)}`;
    const grad = svg('linearGradient', { id, x1: 0, y1: 0, x2: 0, y2: 1 });
    grad.append(svg('stop', { offset: 0, 'stop-color': s.color, 'stop-opacity': 0.16 }));
    grad.append(svg('stop', { offset: 1, 'stop-color': s.color, 'stop-opacity': 0 }));
    const defs = svg('defs');
    defs.append(grad);
    root.append(defs);
    let run = [];
    const flush = () => {
      if (run.length > 1) {
        g.append(svg('path', {
          d: `M${run.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join('L')}`
            + `L${run[run.length - 1][0].toFixed(1)},${plotH}L${run[0][0].toFixed(1)},${plotH}Z`,
          fill: `url(#${id})`, stroke: 'none',
        }));
      }
      run = [];
    };
    s.values.forEach((v, i) => (v == null ? flush() : run.push([x(i), y(v)])));
    flush();
  }

  // Lines, broken across null runs.
  for (const s of series) {
    let run = [];
    const flush = () => {
      if (run.length > 1) {
        g.append(svg('path', {
          d: run.map((p, k) => `${k ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(''),
          fill: 'none', stroke: s.color, 'stroke-width': 2,
          'stroke-dasharray': s.dash || null,
          'stroke-linejoin': 'round', 'stroke-linecap': 'round',
        }));
      }
      run = [];
    };
    s.values.forEach((v, i) => (v == null ? flush() : run.push([x(i), y(v)])));
    flush();
  }

  // Markers, thinned on a long axis to the ends of each unbroken stretch --
  // see markIndices. The latest reading always survives the thinning: it is
  // where the eye goes first, and it carries the end label.
  const dense = runs.length > 18;
  for (const s of series) {
    const marks = new Set(markIndices(s.values, dense));
    const last = lastIndex(s.values);
    if (last >= 0) marks.add(last);
    for (const i of [...marks].sort((a, b) => a - b)) {
      g.append(svg('circle', {
        cx: x(i), cy: y(s.values[i]),
        r: compact ? (i === last ? 3 : 2.25) : (i === last ? 4.5 : 3.75),
        fill: s.color, stroke: 'var(--surface-1)', 'stroke-width': compact ? 1.5 : 2,
      }));
    }
  }

  // Direct labels in the right margin, skipped where they would collide.
  //
  // Only for a series that reaches the last run. A stack that stopped being
  // measured in the middle of the window ends mid-plot, where its label lands
  // on top of whatever is still being drawn there -- and it is not a current
  // figure anyway. Its last reading stays in the tooltip and the table.
  if (directLabels && !compact) {
    const ends = series
      .map((s) => {
        const i = lastIndex(s.values);
        return i === runs.length - 1 ? { s, i, v: s.values[i] } : null;
      })
      .filter(Boolean)
      .sort((a, b) => y(a.v) - y(b.v));

    let lastY = -Infinity;
    for (const e of ends) {
      const yy = y(e.v);
      if (yy - lastY < 14) continue;
      lastY = yy;
      const t = svg('text', {
        x: x(e.i) + 10, y: yy + 4, fill: 'var(--text-secondary)',
        'font-size': 11.5, 'font-variant-numeric': 'tabular-nums',
      });
      t.textContent = fmt(e.v);
      g.append(t);
    }
  }

  if (!crosshair) {
    host.append(root);
    return;
  }

  // Crosshair + tooltip layer.
  const rule = svg('line', { y1: 0, y2: plotH, stroke: 'var(--axis)', 'stroke-width': 1, opacity: 0 });
  g.append(rule);
  const dots = svg('g', { opacity: 0 });
  g.append(dots);

  host.append(root);
  const tip = el('div', { class: 'tip' });
  host.append(tip);

  const show = (i) => {
    rule.setAttribute('x1', x(i));
    rule.setAttribute('x2', x(i));
    rule.setAttribute('opacity', 1);
    dots.textContent = '';
    for (const s of series) {
      if (s.values[i] == null) continue;
      dots.append(svg('circle', {
        cx: x(i), cy: y(s.values[i]), r: 4.5, fill: s.color,
        stroke: 'var(--surface-1)', 'stroke-width': 2,
      }));
    }
    dots.setAttribute('opacity', 1);

    const r = runs[i];
    tip.textContent = '';
    tip.append(el('div', { class: 'tip-head' }, [
      el('span', { text: `${fmtDay(r.day)} ${hhmm(r.iso)}` }),
      el('span', { class: 'tip-flag', text: r.commit ? `xla ${r.commit}` : '' }),
    ]));
    for (const s of series) {
      tip.append(el('div', { class: 'tip-row' }, [
        swatch(s.color, s.dash),
        el('span', { text: s.label }),
        el('span', { class: 'v', text: fmt(s.values[i]) }),
      ]));
    }
    tip.classList.add('on');

    // Centred on the run, pulled back inside the panel. A compact panel can be
    // narrower than its own tooltip, so the right-hand clamp never goes below
    // the left-hand one -- it would otherwise win the Math.min and push the
    // tooltip off the left edge.
    const tw = tip.offsetWidth || 200;
    const left = Math.max(M.left + x(i) - tw / 2, 4);
    tip.style.left = `${Math.min(left, Math.max(width - tw - 4, 4))}px`;
    tip.style.top = `${M.top + 4}px`;
  };

  const hide = () => {
    rule.setAttribute('opacity', 0);
    dots.setAttribute('opacity', 0);
    tip.classList.remove('on');
  };

  const nearest = (clientX) => {
    const box = root.getBoundingClientRect();
    const px = ((clientX - box.left) / box.width) * width - M.left;
    return Math.max(0, Math.min(runs.length - 1, Math.round((px / plotW) * (runs.length - 1))));
  };

  // Hit surface spans the whole plot, so there is nothing to aim at.
  g.append(svg('rect', {
    x: 0, y: 0, width: plotW, height: plotH, fill: 'transparent', style: 'cursor:crosshair',
  }));
  root.addEventListener('mousemove', (e) => show(nearest(e.clientX)));
  root.addEventListener('mouseleave', hide);

  // Keyboard reaches the same values as hover.
  let focus = runs.length - 1;
  root.setAttribute('tabindex', '0');
  root.addEventListener('focus', () => show(focus));
  root.addEventListener('blur', hide);
  root.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    e.preventDefault();
    focus = Math.max(0, Math.min(runs.length - 1, focus + (e.key === 'ArrowRight' ? 1 : -1)));
    show(focus);
  });
}

/* ---- pieces -------------------------------------------------------------- */

function activeModes() {
  return state.data.modes
    .map((m) => ({ ...m, color: modeColorOf(m.key) }))
    .filter((m) => state.modes.has(m.key));
}

/** The stacks the latency tool measured, filtered by the same stack chips. */
function latencyModes() {
  return (state.data.latency?.modes ?? [])
    .map((m) => ({ ...m, color: modeColorOf(m.key) }))
    .filter((m) => state.modes.has(m.key));
}

/** The GPU counts the latency tool was run on, filtered by the GPU chips. */
function activeGpus() {
  return (state.data.latency?.gpus ?? []).filter((g) => state.gpus.has(g));
}

const lastIndex = (vals) => {
  for (let i = vals.length - 1; i >= 0; i--) if (vals[i] != null) return i;
  return -1;
};

const firstIndex = (vals) => {
  for (let i = 0; i < vals.length; i++) if (vals[i] != null) return i;
  return -1;
};

/**
 * One tile per series: where it stands now and how far that is from where the
 * window started. `better` names the direction that is good news, so a rising
 * throughput reads green where a rising latency reads red.
 */
function kpiRow(host, series, { fmt, better, fallback }) {
  host.textContent = '';
  for (const s of series) {
    const last = lastIndex(s.values);
    const first = firstIndex(s.values);
    const cur = last >= 0 ? s.values[last] : null;
    const was = first >= 0 && first !== last ? s.values[first] : null;

    let delta = null;
    if (cur != null && was != null && was > 0) {
      const change = (cur - was) / was;
      const rising = change > 0;
      delta = el('div', { class: 'kpi-delta' }, [
        el('span', {
          class: rising === (better === 'up') ? 'good' : 'bad',
          text: `${rising ? '▲' : '▼'} ${Math.abs(change * 100).toFixed(1)}%`,
        }),
        el('span', { text: ` vs ${fmtDay(state.data.runs[first].day)}` }),
      ]);
    }

    host.append(el('div', { class: 'kpi' }, [
      el('div', { class: 'kpi-label' }, [swatch(s.color, s.dash), el('span', { text: s.label })]),
      el('div', { class: 'kpi-value', text: fmt(cur) }),
      delta || el('div', { class: 'kpi-delta', text: fallback }),
    ]));
  }
}

/**
 * What a view says when its `trends.json` does not carry it.
 *
 * The page and its data deploy together but are built by different steps, and
 * a trends.json written by an older trends.py simply lacks the newer keys.
 * Saying so beats hiding the view: a missing card reads as "the change was
 * never deployed", which is indistinguishable from "the data is stale".
 */
function emptyState(host, what) {
  host.textContent = '';
  host.append(el('p', { class: 'note empty' }, [
    el('span', { text: `No ${what} in this trends.json. ` }),
    el('span', {
      text: `It was generated ${state.data.generated} by a trends.py older than this page `
        + '— the dashboard is ahead of its data. Re-running trends.py over the '
        + 'perf-metrics-data runs fills this in.',
    }),
  ]));
}

/* ---- per-module tabs ----------------------------------------------------- */

/* The noise floor needs two runs to exist, so a first run has none. Said out
 * loud wherever it is quoted: a blank line there reads as a missing figure,
 * and a chart with no floor under it invites reading every wobble as a move. */
const NO_NOISE_YET = 'No run-to-run noise floor yet — it is measured from the change '
  + 'between consecutive runs, so it appears once a second run is published. Until then, '
  + 'treat every movement on these charts as unexplained.';

const noiseSentence = (parts) =>
  `Run-to-run noise floor, the 90th percentile of every module's change between `
  + `consecutive runs: ${parts.join(', ')}. A move smaller than that is the measurement, `
  + `not the stack.`;

/** The modules of one suite, in the group order the page uses elsewhere. */
function leafModules(leaf) {
  const order = state.data.groups.map((g) => g.key);
  return state.data.modules
    .filter((m) => m.leaf === leaf)
    .sort((a, b) => (order.indexOf(a.group) - order.indexOf(b.group))
                 || a.model.localeCompare(b.model)
                 || a.module.localeCompare(b.module));
}

/** The model name without the category it is already filed under. */
const shortModel = (m) =>
  (m.model.startsWith(`${m.group}_`) ? m.model.slice(m.group.length + 1) : m.model);

/**
 * One module's own panel, drawn with the page's one line chart.
 *
 * Deliberately *not* zero-based and not shared with its neighbours. A panel
 * shows one module against its own past -- the comparison the page exists for
 * -- so each is zoomed to its own range. That magnifies noise by construction,
 * which is why the card states the run-to-run floor: a wobble under it is the
 * measurement.
 *
 * One panel per row, so there is room for the same axes, ticks, end labels and
 * crosshair as every other chart. The sparkline this replaced had none of them:
 * at four to a row it could only carry a shape, and the run a step happened on
 * -- the thing a reader opens this tab to find -- was reachable only by hovering
 * each panel in turn.
 */
function modulePanel(host, series) {
  lineChart(host, { series, fmt: fmtMs, zeroBased: false, height: 228 });
}

/** The run-to-run floor, for the card that has to be read against it. */
function leafNoise(host) {
  host.textContent = '';
  const parts = activeModes()
    .map((m) => [m, state.data.series[m.key].noise_pct])
    .filter(([, v]) => v != null)
    .map(([m, v]) => `${m.label} ±${(v * 100).toFixed(1)}%`);
  host.append(el('span', {
    text: parts.length
      ? `Each panel is scaled to its own module, so these are close-ups: a line that `
        + `looks dramatic may be moving by less than the run-to-run noise floor, which is `
        + `${parts.join(', ')}.`
      : `Each panel is scaled to its own module, so these are close-ups. ${NO_NOISE_YET}`,
  }));
}

/** One stack, one colour -- the same hue it has on every other tab. */
function moduleSeries(key) {
  return activeModes().map((m) => ({
    label: m.label,
    color: m.color,
    values: state.data.module_values[m.key]?.[key] ?? state.data.runs.map(() => null),
  }));
}

/**
 * Every module of one suite, grouped by model category.
 *
 * Inference and training are separate tabs because they are separate suites:
 * a training module carries the backward pass, the gradient all-reduce and the
 * optimizer update, and has no inference counterpart to be plotted beside.
 */
function renderLeaf(leaf) {
  const legend = document.getElementById(`legend-${leaf}`);
  legend.textContent = '';
  for (const m of activeModes()) {
    legend.append(el('span', { class: 'legend-item' }, [
      swatch(m.color), el('span', { text: m.label }),
    ]));
  }
  leafNoise(document.getElementById(`noise-${leaf}`));

  const host = document.getElementById(`grid-${leaf}`);
  host.textContent = '';
  const mods = leafModules(leaf);
  if (!mods.length) {
    emptyState(host, `${leaf} modules`);
    return;
  }
  const labels = Object.fromEntries(state.data.groups.map((g) => [g.key, g.label]));

  // Every panel is built before any is drawn: a panel measured while it is its
  // container's only child can report a width the container has not settled on
  // yet, leaving that panel's viewBox scaled against the wrong one.
  const plots = [];
  let group = null;
  let grid = null;
  let target = null;
  for (const m of mods) {
    if (m.group !== group) {
      group = m.group;
      host.append(el('h3', { class: 'grid-head', text: labels[group] || group }));
      grid = el('div', { class: 'module-grid' });
      host.append(grid);
    }
    const panel = el('div', { class: 'module-panel' });
    // Model and module id on one line: a full-width panel has the room, and two
    // stacked heading lines over every chart is a column of text down the tab.
    panel.append(el('div', { class: 'panel-head' }, [
      el('span', { class: 'panel-title', text: shortModel(m) }),
      el('span', { class: 'panel-sub', text: m.module || 'single module' }),
    ]));
    const plot = el('div', { class: 'plot' });
    panel.append(plot);
    grid.append(panel);
    if (m.key === state.scrollTo) target = panel;
    plots.push([plot, m.key]);
  }
  for (const [plot, key] of plots) modulePanel(plot, moduleSeries(key));

  // The panel an overview thumbnail asked for, now that it exists. Cleared
  // either way, so a redraw (a chip, a resize) does not jump the page again.
  state.scrollTo = null;
  if (target) {
    target.scrollIntoView({ block: 'center', behavior: 'smooth' });
    target.classList.add('flash');
    setTimeout(() => target.classList.remove('flash'), 1600);
  }
}

/* ---- latency tab --------------------------------------------------------- */

/*
 * The latency tool measures two dimensions, and the tab draws both.
 *
 * The nightly runs it on every stack in the matrix at 1, 2 and 4 GPUs, so a
 * figure is addressed by a (stack, GPU count) pair -- nine series, which on one
 * chart would be a thicket that says nothing about which dimension moved. Each
 * dimension gets its own set of panels instead, over the same numbers: a panel
 * per stack with the GPU counts as lines, and a panel per GPU count with the
 * stacks as lines. Colour always encodes the lines *within* a panel and the
 * panel title names the other dimension, which is why the two dimensions never
 * share a hue (see `gpuColor`).
 */

/** The row the tool wrote for one (stack, GPU count) pair, or undefined. */
const latencyRow = (mode, gpus) => state.data.latency?.series?.[mode]?.[String(gpus)];

/** One panel's lines: every selected GPU count, on one stack. */
function latencyLinesByGpu(mode) {
  return activeGpus()
    .map((g) => ({ g, row: latencyRow(mode, g) }))
    .filter((s) => s.row)
    .map((s) => ({
      key: `${mode}|${s.g}`,
      label: gpuLabel(s.g),
      color: gpuColorOf(s.g),
      values: s.row[METRIC],
    }));
}

/** One panel's lines: every selected stack, at one GPU count. */
function latencyLinesByMode(gpus) {
  return latencyModes()
    .map((m) => ({ m, row: latencyRow(m.key, gpus) }))
    .filter((s) => s.row)
    .map((s) => ({
      key: `${s.m.key}|${gpus}`,
      label: s.m.label,
      color: s.m.color,
      values: s.row[METRIC],
    }));
}

/**
 * The y extent of everything currently selected.
 *
 * Handed to every panel in both cards, so all of them share one axis: the two
 * cards are the same measurements transposed, and panels on their own scales
 * would make a 4-GPU panel and a 1-GPU panel look alike when the figures
 * behind them differ by milliseconds.
 */
function latencyRange() {
  const vals = [];
  for (const m of latencyModes()) {
    for (const g of activeGpus()) {
      for (const v of latencyRow(m.key, g)?.[METRIC] ?? []) {
        if (v != null) vals.push(v);
      }
    }
  }
  return vals.length ? [Math.min(...vals), Math.max(...vals)] : null;
}

function renderLegendInto(id, items) {
  const host = document.getElementById(id);
  if (!host) return;
  host.textContent = '';
  for (const s of items) {
    host.append(el('span', { class: 'legend-item' }, [
      swatch(s.color), el('span', { text: s.label }),
    ]));
  }
}

const metricDef = () =>
  state.data.latency?.metrics.find((m) => m.key === METRIC)
  ?? { key: METRIC, label: METRIC, unit: 'us' };

const latencyFmt = () => (metricDef().unit === 'qps' ? fmtQps : fmtUs);

/** The HIP runtime a stack was last measured with, or null. */
const hipOf = (mode) => state.data.hip?.[mode]?.filter(Boolean).pop() ?? null;

/**
 * The headline the latency card leads with: how the figure scales with GPUs on
 * the newest stack, and how the stacks compare at a matched GPU count.
 *
 * Each stack's figure is dated. The stacks are not measured in lockstep -- the
 * tool ran on the nightly alone for most of November -- so "latest" can mean
 * different nights for different stacks, and a sentence that quietly compared
 * last night with a fortnight ago would be the wrong kind of true.
 */
function latencyStat() {
  const host = document.getElementById('latency-stat');
  host.textContent = '';
  const d = state.data;
  const modes = latencyModes();
  const gpus = activeGpus();
  if (!modes.length || !gpus.length) return;

  const fmt = latencyFmt();
  const latest = (mode, g) => {
    const vals = latencyRow(mode, g)?.[METRIC];
    if (!vals) return null;
    const i = lastIndex(vals);
    return i < 0 ? null : { v: vals[i], day: fmtDay(d.runs[i].day) };
  };

  // The newest stack carries the scaling sentence: it is the one measured on
  // every run, so its figures are the ones that are certainly current.
  const newest = modes[modes.length - 1];
  const one = latest(newest.key, gpus[0]);
  const many = latest(newest.key, gpus[gpus.length - 1]);
  if (one && many && gpus.length > 1) {
    host.append(el('span', {
      html: `On <span class="hl">${newest.label}</span>`
        + `${hipOf(newest.key) ? ` (HIP ${hipOf(newest.key)})` : ''}: `
        + `<span class="hl">${fmt(one.v)}</span> at ${gpuLabel(gpus[0])} against `
        + `<span class="hl">${fmt(many.v)}</span> at ${gpuLabel(gpus[gpus.length - 1])}. `,
    }));
  }

  // The cross-stack sentence, at the narrowest selected GPU count.
  const across = modes
    .map((m) => ({ m, now: latest(m.key, gpus[0]) }))
    .filter((r) => r.now);
  if (across.length > 1) {
    host.append(el('span', {
      html: `At ${gpuLabel(gpus[0])}, latest per stack: `
        + across.map((r) => `${r.m.label} <span class="hl">${fmt(r.now.v)}</span> `
                            + `(${r.now.day})`).join(' · ') + '.',
    }));
  }
}

/**
 * One card of panels, one per row, built in two passes.
 *
 * Every panel is created before any is drawn: a panel measured while it is the
 * container's only child can report a width the container has not settled on
 * yet, leaving that panel's viewBox scaled against the wrong one.
 */
function panelRow(host, panels, { fmt, range }) {
  host.textContent = '';
  if (!panels.length) {
    host.append(el('p', { class: 'note empty', text: 'Nothing measured for this selection.' }));
    return;
  }
  const plots = panels.map((p) => {
    const panel = el('div', {});
    panel.append(el('div', { class: 'panel-head' }, [
      el('span', { class: 'panel-title', text: p.title }),
      p.sub ? el('span', { class: 'panel-sub', text: p.sub }) : null,
    ]));
    const plot = el('div', { class: 'plot' });
    panel.append(plot);
    host.append(panel);
    return plot;
  });
  // Full-width panels have room for the end labels a row of narrow ones had to
  // go without, so the latest figure of every line is on the chart itself.
  panels.forEach((p, i) => lineChart(plots[i], {
    series: p.series, fmt, range, zeroBased: false, height: 236,
  }));
}

/** One tile per (stack, GPU count) pair, stack-major so the swatches group. */
function latencyKpis() {
  const tiles = [];
  for (const m of latencyModes()) {
    for (const g of activeGpus()) {
      const row = latencyRow(m.key, g);
      if (!row) continue;
      tiles.push({
        label: `${m.label} · ${gpuLabel(g)}`,
        color: gpuColorOf(g),
        values: row[METRIC],
      });
    }
  }
  return tiles;
}

function renderLatency() {
  const d = state.data;
  const byStack = document.getElementById('chart-latency-stacks');
  const byGpu = document.getElementById('chart-latency-gpus');
  // `latency.modes` is what a trends.json built after the latency tool started
  // running on every stack carries; an older one keyed its series by GPU count
  // alone and has nothing to put in these panels.
  if (!d.latency?.modes || !Object.keys(d.latency.series ?? {}).length) {
    document.getElementById('latency-kpis').hidden = true;
    renderLegendInto('latency-legend', []);
    renderLegendInto('latency-mode-legend', []);
    emptyState(byStack, 'per-stack latency measurements');
    emptyState(byGpu, 'per-stack latency measurements');
    return;
  }

  const fmt = latencyFmt();
  const range = latencyRange();
  const modes = latencyModes();
  const gpus = activeGpus();

  document.getElementById('latency-kpis').hidden = false;
  latencyStat();
  kpiRow(document.getElementById('latency-kpis'), latencyKpis(), {
    fmt,
    better: metricDef().unit === 'qps' ? 'up' : 'down',
    fallback: metricDef().label,
  });

  renderLegendInto('latency-legend', gpus.map((g) => ({
    label: gpuLabel(g), color: gpuColorOf(g),
  })));
  panelRow(byStack, modes.map((m) => ({
    title: m.label,
    sub: hipOf(m.key) ? `HIP ${hipOf(m.key)}` : '',
    series: latencyLinesByGpu(m.key),
  })), { fmt, range });

  renderLegendInto('latency-mode-legend', modes);
  panelRow(byGpu, gpus.map((g) => ({
    title: gpuLabel(g),
    series: latencyLinesByMode(g),
  })), { fmt, range });
}

/* ---- tables -------------------------------------------------------------- */

/**
 * Every panel of one suite, as text: a row per module per stack, a column per
 * run. Wide rather than tall, because the thing being read across is time.
 */
function renderLeafTable(host, leaf) {
  const d = state.data;
  const mods = leafModules(leaf);
  if (!mods.length) { emptyState(host, `${leaf} modules`); return; }

  const table = el('table');
  const thead = el('thead');
  thead.append(el('tr', {}, [
    el('th', { text: 'Module', scope: 'col', class: 'lead' }),
    el('th', { text: 'Stack', scope: 'col', class: 'lead' }),
  // The same two-line tick the charts' x axis carries: date, then the commit
  // the run benchmarked.
  ].concat(d.runs.map((r) => el('th', { scope: 'col' }, [
    el('div', { text: fmtDay(r.day) }),
    r.commit ? el('div', { class: 'sha', text: r.commit }) : null,
  ])))));
  table.append(thead);

  const tbody = el('tbody');
  for (const m of mods) {
    activeModes().forEach((mode, k) => {
      const vals = d.module_values[mode.key]?.[m.key] ?? d.runs.map(() => null);
      tbody.append(el('tr', {}, [
        // The module is named once per group of its own stacks.
        el('td', { class: 'lead' }, k ? [] : [
          el('div', { class: 'mod' }, [
            el('span', { class: 'mod-model', text: shortModel(m) }),
            el('span', { class: 'mod-id', text: m.module || 'single module' }),
          ]),
        ]),
        el('td', { class: 'lead' }, [swatch(mode.color), el('span', { text: mode.label })]),
      ].concat(vals.map((v) => el('td', { text: fmtMs(v) })))));
    });
  }
  table.append(tbody);
  host.append(table);
  host.append(el('p', {
    class: 'note',
    text: 'Milliseconds per module per run, exactly as the runner reported them. '
      + 'Columns are runs, oldest first; two runs on one day share a column label.',
  }));
}

/**
 * Every latency figure as text: a lane per stack, a column per GPU count.
 *
 * This is the relief the palette's contrast check asks for: every value on the
 * tab is readable here without relying on a hue. The header is two rows only
 * while there is more than one metric to file under each GPU count -- with the
 * single one `trends.py` now publishes, the GPU count *is* the column name.
 */
function renderLatencyTable(host) {
  const d = state.data;
  const modes = latencyModes();
  const gpus = activeGpus();
  if (!d.latency?.modes || !modes.length || !gpus.length) {
    emptyState(host, 'latency measurements');
    return;
  }
  const metrics = d.latency.metrics;

  const table = el('table');
  const thead = el('thead');
  if (metrics.length > 1) {
    thead.append(el('tr', {}, [el('th', {})].concat(
      gpus.map((g) => el('th', { text: gpuLabel(g), scope: 'col', colspan: metrics.length })))));
  }
  thead.append(el('tr', {}, [el('th', { text: 'Run', scope: 'col' })].concat(
    gpus.flatMap((g) => metrics.map((m) => el('th', {
      text: metrics.length > 1 ? m.label : gpuLabel(g), scope: 'col', title: m.label,
    }))))));
  table.append(thead);

  const tbody = el('tbody');
  const width = 1 + gpus.length * metrics.length;
  for (const m of modes) {
    tbody.append(el('tr', {}, [
      el('td', { class: 'lane-head', colspan: width }, [
        swatch(m.color), el('span', { text: m.label }),
      ]),
    ]));
    d.runs.forEach((r, i) => {
      const row = gpus.flatMap((g) => metrics.map((mt) => {
        const v = latencyRow(m.key, g)?.[mt.key]?.[i];
        return el('td', { text: mt.unit === 'qps' ? fmtQps(v) : fmtUs(v) });
      }));
      // A run this stack was not measured on is left out rather than printed
      // as a row of dashes: for most of November that is most of the runs.
      if (row.every((td) => td.textContent === '--')) return;
      tbody.append(el('tr', {}, [el('td', { text: `${fmtDay(r.day)} ${hhmm(r.iso)}` })].concat(row)));
    });
  }
  table.append(tbody);
  host.append(table);
  host.append(el('p', {
    class: 'note',
    text: 'One row per run per stack: the median request of that run, in microseconds '
      + 'as the tool reported it. A stack shows only the runs it was measured on.',
  }));
}

/* ---- hover pop-out ------------------------------------------------------- */

/*
 * Hovering a thumbnail pops the same chart out at full size.
 *
 * The thumbnail is cut down to fit a grid cell -- two gridlines, two end dates,
 * no commit ticks, no end labels -- which is what makes forty-odd of them fit
 * on a screen, and also what stops any of them from answering "when?". The
 * pop-out gives all of it back for the one under the pointer, without the trip
 * to another tab: the full y ladder, a tick per run with the commit under it,
 * and the latest figure labelled on each line. Click still opens the real
 * panel; this is the look before the click.
 *
 * It never takes the pointer (`pointer-events: none`). A pop-out that could be
 * hovered would steal the hover from the thumbnail that opened it, which closes
 * the pop-out, which gives the hover back -- a flicker loop. The cost is that
 * the enlarged chart has no crosshair of its own, so the thumbnails are drawn
 * without one too rather than having two readouts under one pointer.
 */

const POPOUT_DELAY_MS = 90;
const POPOUT_WIDTH = 560;

let popTimer = null;
let popNode = null;
let popOwner = null;
let popFrame = null;

function hidePopout() {
  clearTimeout(popTimer);
  popTimer = null;
  popOwner = null;
  if (popFrame) {
    cancelAnimationFrame(popFrame);
    popFrame = null;
  }
  if (popNode) {
    popNode.remove();
    popNode = null;
  }
}

/**
 * Place the pop-out beside its thumbnail, inside the viewport.
 *
 * Below by default, flipped above when the space below is too short, and
 * clamped horizontally -- a panel in the last grid column is near the right
 * edge, and 560px centred on it would hang off the screen.
 */
function placePopout(node, panel) {
  const r = panel.getBoundingClientRect();
  const w = node.offsetWidth;
  const h = node.offsetHeight;
  const pad = 10;
  const left = Math.min(
    Math.max(r.left + r.width / 2 - w / 2, pad),
    Math.max(window.innerWidth - w - pad, pad));
  const below = r.bottom + 8;
  const top = below + h + pad <= window.innerHeight
    ? below
    : Math.max(r.top - h - 8, pad);
  node.style.left = `${Math.round(left)}px`;
  node.style.top = `${Math.round(top)}px`;
}

function showPopout(panel) {
  const spec = panel._chart;
  if (!spec) return;
  hidePopout();
  popOwner = panel;

  const node = el('div', { class: 'ov-pop', 'aria-hidden': 'true' });
  node.append(el('div', { class: 'ov-pop-head' }, [
    el('span', { class: 'ov-pop-title', text: spec.title }),
    spec.sub ? el('span', { class: 'ov-pop-sub', text: spec.sub }) : null,
    el('span', { class: 'ov-pop-hint', text: 'click to open' }),
  ]));
  const plot = el('div', { class: 'plot' });
  node.append(plot);
  // In the DOM before the chart is drawn: `lineChart` sizes itself from the
  // host's measured width, which is zero until the node is laid out.
  document.body.append(node);
  popNode = node;
  lineChart(plot, {
    series: spec.series, fmt: spec.fmt, range: spec.range,
    zeroBased: false, height: 236, crosshair: false,
  });
  placePopout(node, panel);
  // Shown only once it is both drawn and placed, so it never appears at the
  // wrong corner for a frame.
  node.classList.add('on');
}

/** Hover (after a beat) and keyboard focus (at once) both open the pop-out. */
function wirePopout(panel) {
  const canHover = window.matchMedia('(hover: hover)').matches;
  if (canHover) {
    panel.addEventListener('mouseenter', () => {
      // A beat, so sweeping the pointer across a row of thumbnails on the way
      // somewhere else does not draw a chart for every one it crosses.
      clearTimeout(popTimer);
      popTimer = setTimeout(() => showPopout(panel), POPOUT_DELAY_MS);
    });
    panel.addEventListener('mouseleave', () => {
      if (popOwner === panel || popTimer) hidePopout();
    });
  }
  panel.addEventListener('focus', () => showPopout(panel));
  panel.addEventListener('blur', hidePopout);
}

/*
 * The pop-out is fixed to the viewport, so a scroll moves its anchor out from
 * under it. It follows rather than closing: scrolling with the pointer resting
 * on a cell is how you read down the grid, and a pop-out that vanished there
 * would not come back until the pointer moved. An anchor that has been scrolled
 * off screen, or detached by a redraw, has nothing left to point at.
 */
function trackPopout() {
  if (!popNode || !popOwner || popFrame) return;
  popFrame = requestAnimationFrame(() => {
    popFrame = null;
    if (!popNode || !popOwner) return;
    const r = popOwner.getBoundingClientRect();
    if (!popOwner.isConnected || r.bottom < 0 || r.top > window.innerHeight) hidePopout();
    else placePopout(popNode, popOwner);
  });
}

window.addEventListener('scroll', trackPopout, { passive: true, capture: true });
window.addEventListener('resize', hidePopout);
window.addEventListener('keydown', (e) => { if (e.key === 'Escape') hidePopout(); });

/* ---- overview tab -------------------------------------------------------- */

/*
 * One screen over all three detail tabs: a row per view, and inside it a grid
 * of thumbnails of the charts that view draws full size.
 *
 * Rows for the three views, columns for the charts inside one -- the two axes
 * carry different things on purpose. The row headings are the page's three
 * subjects (what the training suite did, what inference did, what the runtime
 * cost), so they read down the page in that order, each starting at the left
 * margin where the eye returns. Inside a row the thumbnails are peers of each
 * other and nothing orders them but their category, so they flow across the
 * full width -- which is also what lets a 15-module row and a 28-module row sit
 * under each other without one of them being a thin strip beside a long one.
 *
 * Inside the two suite rows the thumbnails are grouped by model category, the
 * same grouping and order the detail tabs use. A perf change rarely hits one
 * model; it hits a kind of model, and a category that has gone soft shows up as
 * a block of panels that moved together rather than as a few scattered names.
 *
 * Grids here, one chart per row there, and the two are not in tension: they
 * answer different questions. A detail tab is read -- you follow one module's
 * line across a month and want the axis, the ticks and the commit under them.
 * This is scanned -- forty-odd thumbnails at once, looking for the one with a
 * step in it. Nothing is read off a thumbnail; it is a pointer. Clicking one
 * opens its full-size chart on the tab that owns it, which is where the axes,
 * the commit ticks and the table view live.
 *
 * Training leads: it is the suite with the backward pass, the gradient
 * all-reduce and the optimizer update in it, so it is the one a compiler change
 * moves first.
 */

/** The latest value of a series, for the figure beside a thumbnail's name. */
function latestOf(series) {
  for (const s of series) {
    const i = lastIndex(s.values);
    if (i >= 0) return s.values[i];
  }
  return null;
}

/**
 * One thumbnail: a name, its latest figure, and a small chart under both.
 *
 * A real <button>, so the whole panel is one hit target and the keyboard
 * reaches it in order. Returns the plot element rather than drawing into it, so
 * a whole grid can be built before any chart measures itself -- a panel
 * measured while its grid is still being filled reports a width the grid has
 * not settled on.
 */
function overviewPanel(grid, { title, sub, value, hint, chart, onOpen }) {
  const panel = el('button', {
    type: 'button', class: 'ov-panel',
    title: `${hint || `${title}${sub ? ` ${sub}` : ''}`} — open the full-size chart`,
  });
  // What the hover pop-out redraws at full size. Parked on the element rather
  // than in a lookup keyed by name: two inference modules share a model name,
  // and the panel itself is the only thing that is certainly unique.
  panel._chart = { ...chart, title, sub: sub && sub.trim() ? sub : '' };
  panel.append(el('span', { class: 'ov-panel-head' }, [
    el('span', { class: 'ov-panel-title', text: title }),
    el('span', { class: 'ov-panel-value', text: value }),
  ]));
  // The module id gets its own line: five model names in the inference suite
  // cover two modules each (deepseek2_16b, gemma3_4b, gp3_oss_20b, llama3_8b,
  // qwen3_14b), so without it those are two identical thumbnails -- and at a
  // quarter of the card's width there is no room for it beside the name. The
  // latency row passes none; a stack name is unique.
  if (sub) panel.append(el('span', { class: 'ov-panel-sub', text: sub }));
  const plot = el('span', { class: 'plot' });
  panel.append(plot);
  // The pop-out is a preview of what the click opens, so the click closes it.
  panel.addEventListener('click', () => { hidePopout(); onOpen(); });
  wirePopout(panel);
  grid.append(panel);
  return plot;
}

/** A row: its heading, which opens the tab, and the grids under it. */
function overviewRow(host, { tab, label, count, note }) {
  const row = el('section', { class: 'ov-row' });
  const head = el('button', {
    type: 'button', class: 'ov-head', title: `Open the ${label} tab`,
  }, [
    el('span', { class: 'ov-head-label', text: label }),
    el('span', { class: 'ov-head-note', text: note || '' }),
    el('span', { class: 'ov-head-count', text: count }),
  ]);
  head.addEventListener('click', () => showTab(tab));
  row.append(head);
  host.append(row);
  return row;
}

/** A grid of thumbnails under an optional category heading. */
function overviewGrid(row, label, count) {
  if (label) {
    row.append(el('p', { class: 'ov-group-head' }, [
      el('span', { text: label }),
      el('span', { class: 'ov-group-count', text: count }),
    ]));
  }
  const grid = el('div', { class: 'ov-grid' });
  row.append(grid);
  return grid;
}

function renderOverview() {
  const host = document.getElementById('overview-rows');
  // Every thumbnail is about to be replaced, including whichever one the
  // pop-out is anchored to.
  hidePopout();
  host.textContent = '';
  const plots = [];
  const groupLabels = Object.fromEntries(
    (state.data.groups ?? []).map((g) => [g.key, g.label]));

  // The two suites, training first, in the order trends.py publishes them.
  for (const leaf of state.data.leaves ?? []) {
    const mods = leafModules(leaf.key);
    if (!mods.length) continue;
    const row = overviewRow(host, {
      tab: leaf.key,
      label: leaf.label,
      count: `${mods.length} module${mods.length === 1 ? '' : 's'}`,
      note: 'by model category · each panel on its own scale',
    });
    // `leafModules` already sorts by category, so a change of category is the
    // start of the next block.
    let group = null;
    let grid = null;
    for (const m of mods) {
      if (m.group !== group) {
        group = m.group;
        const n = mods.filter((o) => o.group === group).length;
        grid = overviewGrid(row, groupLabels[group] || group, `${n}`);
      }
      const series = moduleSeries(m.key);
      const plot = overviewPanel(grid, {
        chart: { series, fmt: fmtMs, range: null },
        title: shortModel(m),
        // A module that is its model's only one has no id to print, but it
        // still holds the line: without it that panel's chart starts higher
        // than its neighbours' and the grid row stops lining up.
        sub: m.module || '\u00a0',
        hint: `${shortModel(m)}${m.module ? ` ${m.module}` : ''}`,
        value: fmtMs(latestOf(series)),
        onOpen: () => openModule(leaf.key, m.key),
      });
      plots.push([plot, series, fmtMs, null]);
    }
  }

  // Latency last: it characterises the ROCm runtime rather than the XLA tree,
  // so it is the row you check when both suites moved at once. No category
  // headings -- its panels are stacks, which are not models.
  const modes = latencyModes();
  if (modes.length) {
    const range = latencyRange();
    const fmt = latencyFmt();
    const row = overviewRow(host, {
      tab: 'latency',
      label: 'Latency',
      count: `${modes.length} stack${modes.length === 1 ? '' : 's'}`,
      note: 'a line per GPU count · all panels on one scale',
    });
    const grid = overviewGrid(row, null);
    for (const m of modes) {
      const series = latencyLinesByGpu(m.key);
      const plot = overviewPanel(grid, {
        chart: { series, fmt, range },
        title: m.label,
        value: fmt(latestOf(series)),
        hint: `${m.label}${hipOf(m.key) ? ` (HIP ${hipOf(m.key)})` : ''}`,
        onOpen: () => showTab('latency'),
      });
      plots.push([plot, series, fmt, range]);
    }
  }

  if (!plots.length) {
    emptyState(host, 'measurements');
    return;
  }
  for (const [plot, series, fmt, range] of plots) {
    lineChart(plot, {
      series, fmt, range, zeroBased: false, compact: true, height: 84,
      crosshair: false,
    });
  }
}

/**
 * Open one module's full-size panel from its overview thumbnail.
 *
 * The scroll cannot happen here: the target panel is built by `renderLeaf`,
 * which `showTab` has not called yet. The key is parked for it instead, and
 * cleared once used, so a later plain visit to the tab opens at the top.
 */
function openModule(leaf, key) {
  state.scrollTo = key;
  showTab(leaf);
}

/** Whether a tab name is one of the per-module suites. */
const isLeafTab = (tab) => (state.data.leaves ?? []).some((l) => l.key === tab);

/** The table the open tab's charts are made of. */
function renderTable() {
  const host = document.getElementById('table-host');
  host.textContent = '';
  if (isLeafTab(state.tab)) renderLeafTable(host, state.tab);
  else renderLatencyTable(host);
}

/* ---- controls ------------------------------------------------------------ */

function render() {
  // Only the open tab is drawn: a chart measured while its panel is hidden
  // reports zero width and lays itself out against that.
  if (state.tab === 'overview') renderOverview();
  else if (isLeafTab(state.tab)) renderLeaf(state.tab);
  else renderLatency();
  if (state.table) renderTable();
}

function buildModeChips() {
  const host = document.getElementById('mode-chips');
  host.textContent = '';
  // Every stack the page knows about, not just the ones with HLO timings: the
  // chips scope the latency tab too, and a stack measured only there would
  // otherwise have no way to be switched off.
  state.allModes.forEach((m) => {
    const on = state.modes.has(m.key);
    const hip = hipOf(m.key);
    const b = el('button', {
      type: 'button', class: `chip${on ? ' on' : ''}`, 'aria-pressed': String(on),
      // The only place the page can say which ROCm a stack actually was: the
      // latency tool records it, and nothing else in the run does.
      title: hip ? `HIP ${hip}` : null,
    }, [swatch(modeColorOf(m.key)), el('span', { text: m.label })]);
    b.addEventListener('click', () => {
      if (state.modes.has(m.key)) {
        // Never leave every chart empty.
        if (state.modes.size === 1) return;
        state.modes.delete(m.key);
      } else {
        state.modes.add(m.key);
      }
      buildModeChips();
      render();
    });
    host.append(b);
  });
}

/**
 * The GPU-count chips, the latency tab's second dimension.
 *
 * They scope both of its cards at once -- the panels-per-stack card loses a
 * line, the panels-per-GPU card loses a whole panel -- because the two are one
 * set of measurements drawn twice, and a filter that applied to only one of
 * them would put two different selections on one screen.
 */
function buildGpuChips() {
  const host = document.getElementById('gpu-chips');
  host.textContent = '';
  for (const g of state.data.latency?.gpus ?? []) {
    const on = state.gpus.has(g);
    const b = el('button', {
      type: 'button', class: `chip${on ? ' on' : ''}`, 'aria-pressed': String(on),
    }, [swatch(gpuColorOf(g)), el('span', { text: gpuLabel(g) })]);
    b.addEventListener('click', () => {
      if (state.gpus.has(g)) {
        // Never leave the tab empty.
        if (state.gpus.size === 1) return;
        state.gpus.delete(g);
      } else {
        state.gpus.add(g);
      }
      buildGpuChips();
      render();
    });
    host.append(b);
  }
}

/** Show one tab's panel, and only the filters that scope it. */
function showTab(tab) {
  hidePopout();
  state.tab = tab;
  for (const b of document.querySelectorAll('.tab')) {
    const on = b.dataset.tab === tab;
    b.classList.toggle('on', on);
    b.setAttribute('aria-selected', String(on));
    // A tab `hideMissingTabs` retired has had its panel removed with it.
    const panel = document.getElementById(`view-${b.dataset.tab}`);
    if (panel) panel.hidden = !on;
  }
  // The GPU-count chips are the latency tool's second dimension. They scope
  // the overview as well, whose latency column draws the same lines; the two
  // suite tabs have one series per stack and nothing for them to scope.
  document.getElementById('gpu-filter').hidden = tab !== 'latency' && tab !== 'overview';
  // No table on the overview: it is a contact sheet of charts that three other
  // tabs draw full size, and each of those carries the table for its own.
  document.getElementById('table-filter').hidden = tab === 'overview';
  // The stack chips scope every tab, latency included: the tool is run on each
  // stack in the matrix, so a stack is a line there as much as it is here.
  render();
}

function wireControls() {
  const tabs = [...document.querySelectorAll('.tab')].filter((t) => !t.hidden);
  for (const b of tabs) {
    b.addEventListener('click', () => showTab(b.dataset.tab));
    // A tablist is driven by the arrow keys, not by Tab.
    b.addEventListener('keydown', (e) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
      if (!step) return;
      e.preventDefault();
      const next = tabs[(tabs.indexOf(b) + step + tabs.length) % tabs.length];
      next.focus();
      showTab(next.dataset.tab);
    });
  }

  const tb = document.getElementById('table-toggle');
  tb.addEventListener('click', () => {
    state.table = !state.table;
    tb.classList.toggle('on', state.table);
    tb.setAttribute('aria-pressed', String(state.table));
    tb.textContent = state.table ? 'Hide table' : 'Show table';
    document.getElementById('table-card').hidden = !state.table;
    if (state.table) renderTable();
  });

  const theme = document.getElementById('theme');
  theme.addEventListener('click', () => {
    const cur = document.documentElement.getAttribute('data-theme');
    const sysDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
    const next = cur ? (cur === 'dark' ? 'light' : 'dark') : (sysDark ? 'light' : 'dark');
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem('ci-metrics-theme', next); } catch (_) { /* private mode */ }
    render();
  });

  let t;
  window.addEventListener('resize', () => {
    clearTimeout(t);
    t = setTimeout(render, 150);
  });
}

/* ---- boot ---------------------------------------------------------------- */

/**
 * Hide the tab of a suite this trends.json does not carry.
 *
 * The leaves come from the data -- `run_1gpu_perf.sh` writes one CSV per
 * model and leaf, and a run that produced no training modules has no training
 * tab to show. Unlike a missing *card*, a missing suite is not a deploy skew
 * worth explaining on screen: there is simply nothing to put in it.
 */
function hideMissingTabs(data) {
  const have = new Set((data.leaves ?? []).map((l) => l.key));
  for (const b of document.querySelectorAll('.tab[data-leaf]')) {
    const missing = !have.has(b.dataset.tab);
    b.hidden = missing;
    if (missing) document.getElementById(`view-${b.dataset.tab}`)?.remove();
  }
}

/**
 * The tab the page opens on: the first suite the runner produced.
 *
 * Taken from the data rather than hard-coded, because which suites exist is a
 * property of the run -- and `hideMissingTabs` has just removed the tabs for
 * the ones that do not. Latency is the fallback: it comes from a separate step
 * of the same job, so a run can publish it and no HLO timings at all.
 */
const firstTab = () =>
  [...document.querySelectorAll('.tab')].find((b) => !b.hidden)?.dataset.tab ?? 'latency';

(async function main() {
  try {
    // The same key as the CI dashboard: one site, one theme choice.
    const saved = localStorage.getItem('ci-metrics-theme');
    if (saved) document.documentElement.setAttribute('data-theme', saved);
  } catch (_) { /* private mode */ }

  let data;
  try {
    const res = await fetch('trends.json', { cache: 'no-cache' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    data = await res.json();
  } catch (e) {
    document.getElementById('subtitle').textContent = `Could not load trends.json: ${e.message}`;
    return;
  }

  state.data = data;
  // One ordered list of stacks for the whole page. Both lists come from the
  // same MODES order in trends.py and are normally identical; a stack that
  // published latency but no HLO timings (or the reverse) appears once, here,
  // so it gets a chip and a hue either way.
  state.allModes = [...data.modes];
  for (const m of data.latency?.modes ?? []) {
    if (!state.allModes.some((o) => o.key === m.key)) state.allModes.push(m);
  }
  for (const m of state.allModes) state.modes.add(m.key);
  for (const g of data.latency?.gpus ?? []) state.gpus.add(g);
  hideMissingTabs(data);
  state.tab = firstTab();

  const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
  const first = fmtDay(data.runs[0].day);
  const last = fmtDay(data.runs[data.runs.length - 1].day);
  const models = new Set((data.modules ?? []).map((m) => m.model)).size;
  document.getElementById('subtitle').textContent =
    `${first === last ? first : `${first} – ${last}`} · ${plural(data.runs.length, 'run')} · `
    + `${plural((data.modules ?? []).length, 'module')} from ${plural(models, 'model')} · `
    + `${plural(state.allModes.length, 'ROCm stack')}`;
  document.getElementById('provenance').textContent =
    `Generated ${data.generated}. Times are UTC.`;

  buildModeChips();
  buildGpuChips();
  wireControls();
  showTab(state.tab);
})();
