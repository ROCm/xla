/* ROCm RBE metrics dashboard.
 *
 * Two views of one window: the shape of the days (Trends) and the specific
 * invocations that made the tail of each one (p90 tail). Both are scoped by the
 * single range filter above them, so the KPI row, the charts and the table can
 * never be showing different slices.
 *
 * Everything is rendered from trends.json, which rbe-metrics/trends.py builds
 * from the published day chunks. The site never re-derives a figure the
 * collector already published -- notably the day p90 that the tail tab
 * thresholds on is the same p90 the chart draws.
 */
'use strict';

const SVGNS = 'http://www.w3.org/2000/svg';
const THEME_KEY = 'rbe-metrics-theme';

/* Outcome -> colour, used identically by the stacked chart and the tail table,
 * so a colour means the same thing on both tabs. REMOTE_CACHE_EVICTED takes the
 * status red because it is the one outcome that is a statement about the
 * cluster rather than about the build. */
const OUTCOMES = [
  { key: 'SUCCESS', name: 'Success', color: '--series-1' },
  { key: 'TESTS_FAILED', name: 'Tests failed', color: '--series-2' },
  { key: 'BUILD_FAILURE', name: 'Build failure', color: '--series-3' },
  { key: 'REMOTE_ERROR', name: 'Remote error', color: '--series-4' },
  { key: 'REMOTE_CACHE_EVICTED', name: 'Remote cache evicted', color: '--critical' },
  { key: 'OTHER', name: 'Other / none', color: '--text-muted' },
];
const OUTCOME_BY_KEY = Object.fromEntries(OUTCOMES.map((o) => [o.key, o]));

const RANGES = [
  { d: 7, label: 'Last 7 days' },
  { d: 30, label: 'Last 30 days' },
  { d: 0, label: 'All retained' },
];

let DATA = null;
let rows = [];
let tail = [];
let charts = [];

/* ---- DOM helpers. Labels come from an API, so textContent only. ---------- */

function s(tag, attrs, text) {
  const n = document.createElementNS(SVGNS, tag);
  for (const k in (attrs || {})) n.setAttribute(k, attrs[k]);
  if (text != null) n.textContent = text;
  return n;
}
function h(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}
function swatch(token, extra) {
  const i = h('span', 'swatch' + (extra ? ' ' + extra : ''));
  i.style.setProperty('--c', `var(${token})`);
  return i;
}
const cssv = (name) =>
  getComputedStyle(document.querySelector('.viz-root')).getPropertyValue(name).trim();

/* ---- formatting ---------------------------------------------------------- */

const nf = (n, d) => (n == null ? '—'
  : n.toLocaleString('en-US', { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }));

function mins(v) {           /* seconds -> a minutes figure, one unit per axis */
  if (v == null) return '—';
  return (v < 10 ? nf(v, 1) : nf(v, 0)) + ' min';
}
function dur(sec) {          /* seconds -> compact human duration, for the table */
  if (sec == null) return '—';
  if (sec < 90) return nf(sec, 0) + 's';
  if (sec < 5400) return nf(sec / 60, 0) + 'm';
  return nf(sec / 3600, 1) + 'h';
}
function bytes(b) {
  if (!b) return '—';
  const u = ['B', 'KB', 'MB', 'GB', 'TB', 'PB'];
  let i = 0;
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return nf(b, b < 10 && i > 1 ? 1 : 0) + ' ' + u[i];
}
const shortDay = (d) => d.slice(5).replace('-', '/');
const clockOf = (iso) => (iso || '').slice(11, 16);

/* ---- chart scaffolding --------------------------------------------------- */

const M = { top: 16, right: 58, bottom: 28, left: 52 };
const PLOT_H = 210;

function niceTicks(max, count) {
  if (max <= 0) return [0, 1];
  const raw = max / (count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((v) => v >= raw) || 10 * mag;
  /* The top tick must cover max, or marks overflow the plot. */
  const topv = Math.ceil(max / step) * step;
  const out = [];
  for (let i = 0; i * step <= topv + step * 1e-9; i++) out.push(+(i * step).toFixed(6));
  return out;
}

function roundTopRect(x, y, w, hgt, r) {
  const rr = Math.max(0, Math.min(r, w / 2, hgt));
  return `M${x},${y + hgt}L${x},${y + rr}Q${x},${y} ${x + rr},${y}`
       + `L${x + w - rr},${y}Q${x + w},${y} ${x + w},${y + rr}L${x + w},${y + hgt}Z`;
}

function buildCard(cfg) {
  const card = document.getElementById(cfg.el);
  card.textContent = '';
  card.appendChild(h('h2', null, cfg.title));
  if (cfg.note) card.appendChild(h('p', 'note', cfg.note));

  /* A legend is always present for two or more series; one series is named by
     the card title, so a one-swatch box would only restate it. */
  if (cfg.series.length > 1) {
    const lg = h('div', 'legend');
    cfg.series.forEach((se) => {
      const item = h('span', 'legend-item');
      item.appendChild(swatch(se.color));
      item.appendChild(document.createTextNode(se.name));
      lg.appendChild(item);
    });
    card.appendChild(lg);
  }

  const plot = h('div', 'plot');
  const tip = h('div', 'tip');
  plot.appendChild(tip);
  card.appendChild(plot);

  const btn = h('button', 'ghost', 'Show table');
  btn.type = 'button';
  btn.setAttribute('aria-expanded', 'false');
  const tw = h('div', 'table-wrap');
  tw.hidden = true;
  btn.onclick = () => {
    tw.hidden = !tw.hidden;
    btn.textContent = tw.hidden ? 'Show table' : 'Hide table';
    btn.setAttribute('aria-expanded', String(!tw.hidden));
  };
  const foot = h('div');
  foot.style.marginTop = '12px';
  foot.appendChild(btn);
  foot.appendChild(tw);
  card.appendChild(foot);

  return { plot, tip, tw, cfg };
}

function drawCardTable(tw, data, cfg) {
  tw.textContent = '';
  const t = h('table');
  const thead = h('thead');
  const tr = h('tr');
  tr.appendChild(h('th', 'lead', 'Day'));
  cfg.series.forEach((se) => tr.appendChild(h('th', null, se.name)));
  thead.appendChild(tr);
  t.appendChild(thead);
  const tb = h('tbody');
  data.forEach((r) => {
    const row = h('tr');
    row.appendChild(h('td', 'lead', r.day));
    cfg.series.forEach((se) => row.appendChild(h('td', null, cfg.fmt(se.get(r)))));
    tb.appendChild(row);
  });
  t.appendChild(tb);
  tw.appendChild(t);
}

/* One nearest-index overlay per chart: the pointer only has to be inside the
 * column, never on the mark, and arrow keys walk the same index. */
function renderChart(ch, data) {
  const { plot, tip, tw, cfg } = ch;
  drawCardTable(tw, data, cfg);
  const prev = plot.querySelector('svg');
  if (prev) prev.remove();

  const W = Math.max(340, plot.clientWidth || 640);
  const H = PLOT_H + M.top + M.bottom;
  const pw = W - M.left - M.right, ph = PLOT_H;
  const svg = s('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' });
  svg.setAttribute('aria-label', cfg.title);
  plot.insertBefore(svg, tip);

  const n = data.length || 1;
  const band = pw / n;
  const cx = (i) => M.left + band * (i + 0.5);
  const barW = Math.min(24, Math.max(3, band - 5));

  let max = 0;
  data.forEach((r) => {
    if (cfg.kind === 'stack') {
      let t = 0;
      cfg.series.forEach((se) => { t += se.get(r) || 0; });
      max = Math.max(max, t);
    } else {
      cfg.series.forEach((se) => { const v = se.get(r); if (v != null) max = Math.max(max, v); });
    }
  });
  const ticks = niceTicks(max * 1.02, 5);
  const top = ticks[ticks.length - 1] || 1;
  const y = (v) => M.top + ph - (v / top) * ph;

  ticks.forEach((t) => {
    svg.appendChild(s('line', {
      x1: M.left, x2: M.left + pw, y1: y(t), y2: y(t),
      stroke: t === 0 ? cssv('--axis') : cssv('--grid'), 'stroke-width': 1,
    }));
    svg.appendChild(s('text', { x: M.left - 9, y: y(t) + 4, 'text-anchor': 'end' }, cfg.ytick(t)));
  });

  /* x labels thinned; the final one is dropped if it would crowd its neighbour */
  const every = Math.max(1, Math.ceil(n / 8));
  const xi = [];
  for (let i = 0; i < n; i += every) xi.push(i);
  if (xi[xi.length - 1] !== n - 1 && n - 1 - xi[xi.length - 1] >= every * 0.6) xi.push(n - 1);
  xi.forEach((i) => svg.appendChild(
    s('text', { x: cx(i), y: M.top + ph + 18, 'text-anchor': 'middle' }, shortDay(data[i].day))));

  if (cfg.kind === 'line') {
    cfg.series.forEach((se) => {
      const pts = data.map((r, i) => [cx(i), se.get(r)]).filter((p) => p[1] != null);
      if (!pts.length) return;
      const d = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)},${y(p[1]).toFixed(1)}`).join('');
      if (cfg.series.length === 1) {
        svg.appendChild(s('path', {
          d: `${d}L${pts[pts.length - 1][0].toFixed(1)},${y(0)}L${pts[0][0].toFixed(1)},${y(0)}Z`,
          fill: `var(${se.color})`, 'fill-opacity': 0.10, stroke: 'none',
        }));
      }
      svg.appendChild(s('path', {
        d, fill: 'none', stroke: `var(${se.color})`, 'stroke-width': 2,
        'stroke-linejoin': 'round', 'stroke-linecap': 'round',
      }));
      const last = pts[pts.length - 1];
      svg.appendChild(s('circle', {
        cx: last[0], cy: y(last[1]), r: 4.5, fill: `var(${se.color})`,
        stroke: cssv('--surface-1'), 'stroke-width': 2,
      }));
      svg.appendChild(s('text', {
        class: 'dlabel', x: last[0] + 9, y: y(last[1]) + 4,
        fill: cssv('--text-secondary'), 'font-weight': 600,
      }, cfg.fmt(last[1])));
    });
  }

  if (cfg.kind === 'bar') {
    const se = cfg.series[0];
    let peak = -1, peakV = -1;
    data.forEach((r, i) => { const v = se.get(r) || 0; if (v > peakV) { peakV = v; peak = i; } });
    data.forEach((r, i) => {
      const v = se.get(r) || 0;
      if (v <= 0) return;
      svg.appendChild(s('path', {
        d: roundTopRect(cx(i) - barW / 2, y(v), barW, Math.max(1.5, y(0) - y(v)), 4),
        fill: `var(${se.color})`,
      }));
    });
    /* Label the extreme only; the axis and the tooltip carry the rest. */
    if (peakV > 0) {
      svg.appendChild(s('text', {
        x: cx(peak), y: y(peakV) - 8, 'text-anchor': 'middle',
        fill: cssv('--text-secondary'), 'font-weight': 600,
      }, cfg.fmt(peakV)));
    }
  }

  if (cfg.kind === 'stack') {
    data.forEach((r, i) => {
      let acc = 0;
      const parts = cfg.series.map((se) => ({ se, v: se.get(r) || 0 })).filter((p) => p.v > 0);
      parts.forEach((p, k) => {
        const y0 = y(acc), y1 = y(acc + p.v);
        acc += p.v;
        const isTop = k === parts.length - 1;
        /* 2px surface gap between touching segments -- never a stroke. */
        const hh = Math.max(1, y0 - y1 - (isTop ? 0 : 2));
        const d = isTop
          ? roundTopRect(cx(i) - barW / 2, y1, barW, hh, 4)
          : `M${cx(i) - barW / 2},${y1}h${barW}v${hh}h${-barW}Z`;
        svg.appendChild(s('path', { d, fill: `var(${p.se.color})` }));
      });
    });
  }

  /* hover layer */
  const g = s('g', {});
  svg.appendChild(g);
  const cross = s('line', { y1: M.top, y2: M.top + ph, stroke: cssv('--axis'), 'stroke-width': 1, opacity: 0 });
  const lift = s('rect', { fill: cssv('--text-primary'), opacity: 0, rx: 4 });
  g.appendChild(lift);
  g.appendChild(cross);
  const dots = cfg.kind === 'line' ? cfg.series.map((se) => {
    const c = s('circle', {
      r: 4.5, fill: `var(${se.color})`, stroke: cssv('--surface-1'), 'stroke-width': 2, opacity: 0,
    });
    g.appendChild(c);
    return c;
  }) : [];

  const over = s('rect', {
    x: M.left, y: M.top, width: pw, height: ph, fill: 'transparent',
    tabindex: 0, role: 'application',
  });
  over.setAttribute('aria-label', cfg.title + ' — arrow keys to step through days');
  svg.appendChild(over);

  let cur = -1;
  function show(i) {
    if (i < 0 || i >= n) return;
    cur = i;
    const r = data[i];
    cross.setAttribute('x1', cx(i));
    cross.setAttribute('x2', cx(i));
    cross.setAttribute('opacity', 0.55);
    if (cfg.kind !== 'line') {
      lift.setAttribute('x', cx(i) - barW / 2 - 3);
      lift.setAttribute('y', M.top);
      lift.setAttribute('width', barW + 6);
      lift.setAttribute('height', ph);
      lift.setAttribute('opacity', 0.06);
    }
    dots.forEach((c, k) => {
      const v = cfg.series[k].get(r);
      if (v == null) { c.setAttribute('opacity', 0); return; }
      c.setAttribute('cx', cx(i));
      c.setAttribute('cy', y(v));
      c.setAttribute('opacity', 1);
    });

    tip.textContent = '';
    tip.appendChild(h('div', 'tip-head', `${r.day} · ${nf(r.invocations)} invocations`));
    cfg.series.forEach((se) => {
      const v = se.get(r);
      if (cfg.kind === 'stack' && !v) return;
      const row = h('div', 'tip-row');
      row.appendChild(swatch(se.color));
      /* value leads, label follows: the reader has the series and wants the number */
      row.appendChild(h('b', null, cfg.fmt(v)));
      row.appendChild(h('span', null, se.name));
      tip.appendChild(row);
    });
    tip.style.opacity = 1;
    const tw2 = tip.offsetWidth || 190;
    const scale = (plot.clientWidth || W) / W;
    let left = (cx(i) + 14) * scale;
    if (left + tw2 > plot.clientWidth - 4) left = (cx(i) - 14) * scale - tw2;
    tip.style.left = Math.max(0, left) + 'px';
    tip.style.top = M.top + 4 + 'px';
  }
  function hide() {
    cur = -1;
    tip.style.opacity = 0;
    cross.setAttribute('opacity', 0);
    lift.setAttribute('opacity', 0);
    dots.forEach((c) => c.setAttribute('opacity', 0));
  }

  over.addEventListener('pointermove', (e) => {
    const b = svg.getBoundingClientRect();
    const px = (e.clientX - b.left) * (W / b.width);
    show(Math.max(0, Math.min(n - 1, Math.floor((px - M.left) / band))));
  });
  over.addEventListener('pointerleave', hide);
  over.addEventListener('focus', () => show(n - 1));
  over.addEventListener('blur', hide);
  over.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowLeft') { show(Math.max(0, (cur < 0 ? n - 1 : cur) - 1)); e.preventDefault(); }
    if (e.key === 'ArrowRight') { show(Math.min(n - 1, (cur < 0 ? 0 : cur) + 1)); e.preventDefault(); }
    if (e.key === 'Escape') hide();
  });
}

/* ---- chart definitions --------------------------------------------------- */

const CHARTS = [
  {
    el: 'c-hit', kind: 'line',
    title: 'Remote cache hit rate',
    note: 'Share of all actions served straight from Buildbarn rather than executed. '
        + 'Action-weighted per day, so a 2-action build does not count the same as a 35,000-action one.',
    series: [{ name: 'Remote cache hit rate', color: '--series-1', get: (r) => r.hit_rate_pct }],
    fmt: (v) => (v == null ? '—' : nf(v, 1) + '%'),
    ytick: (t) => nf(t, 0) + '%',
  },
  {
    el: 'c-evict', kind: 'bar',
    title: 'Builds killed by cache eviction',
    note: 'Invocations that exited REMOTE_CACHE_EVICTED — Bazel\'s signal that Buildbarn dropped '
        + 'blobs mid-build. The only eviction signal the portal carries, and it undercounts: a build '
        + 'that survives an eviction by re-running the action never reports it.',
    series: [{ name: 'REMOTE_CACHE_EVICTED', color: '--critical', get: (r) => r.outcomes.REMOTE_CACHE_EVICTED }],
    fmt: (v) => nf(v, 0),
    ytick: (t) => nf(t, 0),
  },
  {
    el: 'c-wall', kind: 'line',
    title: 'Wall-clock time per invocation — p50 vs p90',
    note: 'Both series are minutes on one shared axis, never a second y-scale. '
        + 'The p90 here is what the tail tab thresholds on.',
    series: [
      { name: 'p50', color: '--series-1', get: (r) => (r.wall_p50_s == null ? null : r.wall_p50_s / 60) },
      { name: 'p90', color: '--series-2', get: (r) => (r.wall_p90_s == null ? null : r.wall_p90_s / 60) },
    ],
    fmt: mins,
    ytick: (t) => nf(t, 0) + 'm',
  },
  {
    el: 'c-success', kind: 'line',
    /* Blue, matching SUCCESS's slot in the stacked chart directly below: this
     * line is that segment normalised, so sharing the hue is the point. The
     * status green is deliberately not used — it is reserved for state, and a
     * rate is a measurement. */
    title: 'Invocation success rate',
    note: 'Share of each day\'s invocations that exited SUCCESS. The denominator is every '
        + 'invocation, including the ~13% that emit no BuildMetrics at all — a build that '
        + 'reported nothing did not succeed. Most of the remainder is TESTS_FAILED, which is a '
        + 'statement about the tests, not about RBE; the stack below separates them.',
    series: [{ name: 'Success rate', color: '--series-1', get: (r) => r.success_pct }],
    fmt: (v) => (v == null ? '—' : nf(v, 1) + '%'),
    ytick: (t) => nf(t, 0) + '%',
  },
  {
    el: 'c-outcome', kind: 'stack',
    title: 'Invocation outcome mix',
    note: 'Daily invocation count split by Bazel exit code. Infrastructure trouble shows up here '
        + 'that the hit rate hides.',
    series: OUTCOMES.map((o) => ({ name: o.name, color: o.color, get: (r) => r.outcomes[o.key] })),
    fmt: (v) => nf(v, 0),
    ytick: (t) => nf(t, 0),
  },
];

/* ---- the p90 tail table -------------------------------------------------- */

function renderTail() {
  const host = document.getElementById('tail-table');
  host.textContent = '';
  if (!tail.length) {
    host.appendChild(h('p', 'note empty', 'No timed invocations in this range.'));
    return;
  }
  const t = h('table');
  const thead = h('thead');
  const tr = h('tr');
  [['Day', 'lead'], ['Invocation', 'lead'], ['Started', ''], ['Wall', ''], ['×p90', 'nocaps'],
   ['Actions', ''], ['Cache hit', ''], ['Outputs', ''], ['Outcome', 'lead'], ['Ran as', 'lead']]
    .forEach(([label, cls]) => tr.appendChild(h('th', cls, label)));
  thead.appendChild(tr);
  t.appendChild(thead);

  const tb = h('tbody');
  /* Newest day first: the tail you care about is usually today's. */
  tail.slice().reverse().forEach((d) => {
    const n = Math.max(1, d.top.length);
    d.top.forEach((inv, k) => {
      /* The rule above a block does the day grouping, so rows inside it stay
         hairline-light. */
      const row = h('tr', k === 0 ? 'block-start' : null);
      if (k === 0) {
        const cell = h('td', 'day-cell lead');
        cell.rowSpan = n;
        cell.appendChild(h('div', 'day-name', d.day));
        cell.appendChild(h('div', 'day-sub',
          `p90 ${dur(d.p90_s)} · ${d.at_or_above_p90} of ${d.timed_invocations} at or above`));
        row.appendChild(cell);
      }

      const idCell = h('td', 'lead');
      const a = h('a', 'inv', (inv.invocation_id || '').slice(0, 8));
      a.href = `${DATA.portal}/bazel-invocations/${encodeURIComponent(inv.invocation_id || '')}`;
      a.target = '_blank';
      a.rel = 'noopener';
      a.title = inv.invocation_id || '';
      idCell.appendChild(a);
      row.appendChild(idCell);

      row.appendChild(h('td', null, clockOf(inv.started_at)));
      row.appendChild(h('td', null, dur(inv.wall_s)));

      /* 2x the day's own p90 is where "slow day" stops explaining it. */
      const xp = h('td', 'xp90' + (inv.x_p90 >= 2 ? ' far' : ''),
        inv.x_p90 == null ? '—' : nf(inv.x_p90, 2) + '×');
      row.appendChild(xp);

      row.appendChild(h('td', null, inv.actions_total == null ? '—' : nf(inv.actions_total)));
      row.appendChild(h('td', null, inv.hit_rate_pct == null ? '—' : nf(inv.hit_rate_pct, 1) + '%'));
      row.appendChild(h('td', null, bytes(inv.output_seen_bytes)));

      /* Exit codes are Bazel's own literals — mono, because they get grepped. */
      const oc = OUTCOME_BY_KEY[inv.exit_code] || OUTCOME_BY_KEY.OTHER;
      const ocCell = h('td', 'lead code');
      ocCell.appendChild(swatch(oc.color));
      ocCell.appendChild(document.createTextNode(inv.exit_code || 'none'));
      row.appendChild(ocCell);

      const who = h('td', 'who lead', `${inv.username || '—'} @ ${inv.hostname || '—'}`);
      who.title = `${inv.username || ''} @ ${inv.hostname || ''}`;
      row.appendChild(who);

      tb.appendChild(row);
    });
  });
  t.appendChild(tb);
  host.appendChild(t);
}

/* ---- KPI row ------------------------------------------------------------- */

/* `alert` is a health state, not a formatting flag: only the eviction tile ever
 * passes it, and it is the one thing on the page allowed to go red. */
function kpi(label, value, unit, context, alert) {
  const k = h('div', 'kpi' + (alert ? ' alert' : ''));
  k.appendChild(h('div', 'kpi-label', label));
  const v = h('div', 'kpi-value', value);
  if (unit) v.appendChild(h('span', 'muted', unit));
  k.appendChild(v);
  k.appendChild(h('div', 'sub', context));
  return k;
}

function renderKpis() {
  const hits = rows.reduce((a, r) => a + (r.remote_cache_hits || 0), 0);
  const tot = rows.reduce((a, r) => a + (r.actions_total || 0), 0);
  const inv = rows.reduce((a, r) => a + r.invocations, 0);
  /* Invocation-weighted over the range, not a mean of the daily rates: a day
     with 192 invocations must not count the same as a day with 14. */
  const succ = rows.reduce((a, r) => a + (r.success || 0), 0);
  const ev = rows.reduce((a, r) => a + (r.outcomes.REMOTE_CACHE_EVICTED || 0), 0);
  const out = rows.reduce((a, r) => a + (r.output_bytes || 0), 0);
  const p50 = rows.map((r) => r.wall_p50_s).filter((v) => v != null).sort((a, b) => a - b);
  const p90 = rows.map((r) => r.wall_p90_s).filter((v) => v != null).sort((a, b) => a - b);
  const med = (x) => (x.length ? x[x.length >> 1] : null);

  const k = document.getElementById('kpis');
  k.textContent = '';
  k.appendChild(kpi('Invocations', nf(inv), '',
    `${rows.length} days · ${rows[0].day} → ${rows[rows.length - 1].day}`));
  k.appendChild(kpi('Successful invocations', nf(succ),
    ' · ' + nf(inv ? (succ / inv) * 100 : 0, 1) + '%',
    `exited SUCCESS, of ${nf(inv)} in range`));
  k.appendChild(kpi('Remote cache hit rate', nf(tot ? (hits / tot) * 100 : 0, 1), '%',
    `${nf(hits)} of ${nf(tot)} actions served from cache`));
  k.appendChild(kpi('Median daily p50 / p90', dur(med(p50)), ' / ' + dur(med(p90)),
    'wall-clock per invocation'));
  k.appendChild(kpi('Builds lost to eviction', nf(ev), '',
    inv ? `${nf((ev / inv) * 100, 1)}% of invocations in range` : '—', ev > 0));

  document.getElementById('range-note').textContent =
    `${rows[0].day} → ${rows[rows.length - 1].day} · ${nf(inv)} invocations · ${bytes(out)} of declared outputs`;
}

/* ---- filter, tabs, theme ------------------------------------------------- */

function applyRange(days) {
  rows = days ? DATA.days.slice(-days) : DATA.days.slice();
  const keep = new Set(rows.map((r) => r.day));
  tail = DATA.tail.filter((t) => keep.has(t.day));
  renderKpis();
  charts.forEach((ch) => renderChart(ch, rows));
  renderTail();
}

function selectTab(name) {
  document.querySelectorAll('.tab').forEach((b) => {
    const on = b.dataset.tab === name;
    b.classList.toggle('on', on);
    b.setAttribute('aria-selected', String(on));
    document.getElementById('view-' + b.dataset.tab).hidden = !on;
  });
  /* A chart sized while its panel was hidden has zero width, so redraw on show. */
  if (name === 'trends') charts.forEach((ch) => renderChart(ch, rows));
}

function init(data) {
  DATA = data;
  charts = CHARTS.map(buildCard);

  const sum = data.summary;
  document.getElementById('subtitle').textContent =
    `${nf(sum.invocations)} invocations over ${sum.days} days `
    + `(${sum.first_day} → ${sum.last_day}) · built ${data.generated_at}`;
  document.getElementById('topn').textContent =
    ({ 1: 'single', 2: 'two', 3: 'three' })[data.top_n] || String(data.top_n);

  const chips = document.getElementById('range-chips');
  RANGES.forEach((r) => {
    const b = h('button', 'chip', r.label);
    b.type = 'button';
    b.setAttribute('aria-pressed', String(r.d === 0));
    if (r.d === 0) b.classList.add('on');
    b.onclick = () => {
      chips.querySelectorAll('.chip').forEach((x) => {
        x.classList.toggle('on', x === b);
        x.setAttribute('aria-pressed', String(x === b));
      });
      applyRange(r.d);
    };
    chips.appendChild(b);
  });

  document.querySelectorAll('.tab').forEach((b) => {
    b.onclick = () => selectTab(b.dataset.tab);
  });

  const tbtn = document.getElementById('theme');
  tbtn.onclick = () => {
    const cur = document.documentElement.getAttribute('data-theme');
    const next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem(THEME_KEY, next); } catch (_) { /* private mode */ }
    charts.forEach((ch) => renderChart(ch, rows));
  };

  document.getElementById('foot').textContent =
    `Source: portal.bb-rbe.amd.com via the rbe-metrics-data branch · `
    + `${nf(sum.invocations)} invocations, ${sum.days} days · `
    + `${nf(sum.success_invocations)} successful (${sum.success_pct}%) · `
    + `branch hit rate ${sum.hit_rate_pct}%, p50 ${dur(sum.wall_p50_s)}, `
    + `p90 ${dur(sum.wall_p90_s)}, p99 ${dur(sum.wall_p99_s)} · `
    + `${sum.cache_evicted_invocations} invocations lost to cache eviction. `
    + `All figures client-reported by Bazel; the portal holds no server-side CAS counters.`;

  applyRange(0);
  selectTab('trends');

  let rt;
  addEventListener('resize', () => {
    clearTimeout(rt);
    rt = setTimeout(() => charts.forEach((ch) => renderChart(ch, rows)), 120);
  });
}

try {
  const saved = localStorage.getItem(THEME_KEY);
  if (saved) document.documentElement.setAttribute('data-theme', saved);
} catch (_) { /* private mode */ }

fetch('trends.json')
  .then((r) => {
    if (!r.ok) throw new Error(`trends.json: ${r.status}`);
    return r.json();
  })
  .then(init)
  .catch((err) => {
    document.getElementById('subtitle').textContent = 'Could not load trends.json — ' + err.message;
  });
