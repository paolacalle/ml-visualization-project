"""Build the self-contained HTML report for the logistic-regression model.

Reads results/logreg_{coefficients.csv,metrics.json,examples.json} (from train_logreg.py)
and writes figures/logreg_report.html (no external dependencies; open it in a browser).

The classifier uses 20 separate features; the report shows them individually in the coefficient
chart and grouped (fallacy types, good/evil words, numbers+years, ...) in the word-level views.

Usage (repo root):
    .venv/bin/python project/notebooks/interpretable-features/build_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS, FIGS = HERE / "results", HERE / "figures"

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Logistic regression on interpretable CMV features</title>
<style>
  :root { color-scheme: light dark; }
  .viz-root {
    --surface-1:#ffffff; --surface-2:#f6f6f6; --text-primary:#191919; --text-secondary:#666666;
    --grid:#e4e4e4; --axis:#b8b8b8;
    --pos:#257de0; --neg:#ec4647; --mid:#efefef; --null:#d4d4d4; --tip-bg:#ffffff; --tip-border:#8a8a8a;
    background:var(--surface-1); color:var(--text-primary);
  }
  @media (prefers-color-scheme: dark) {
    .viz-root {
      --surface-1:#191919; --surface-2:#222222; --text-primary:#efefef; --text-secondary:#9c9c9c;
      --grid:#2e2e2e; --axis:#555555;
      --pos:#338ced; --neg:#eb6263; --mid:#383838; --null:#4a4a4a; --tip-bg:#2c2c2c; --tip-border:#7a7a7a;
    }
  }
  body { margin:0; font:14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#fff; }
  @media (prefers-color-scheme: dark) { body { background:#191919; } }
  .viz-root { padding:32px 40px 64px; max-width:1320px; margin:0 auto; }
  h1 { font-size:24px; margin:0 0 4px; font-weight:650; }
  h2 { font-size:17px; margin:40px 0 4px; font-weight:650; }
  p.sub, .note { color:var(--text-secondary); margin:0 0 14px; max-width:880px; }
  .tiles { display:flex; gap:14px; flex-wrap:wrap; margin:18px 0 0; }
  .tile { background:var(--surface-2); border-radius:8px; padding:10px 16px; min-width:150px; }
  .tile b { display:block; font-size:22px; font-weight:650; }
  .tile span { color:var(--text-secondary); font-size:12px; }
  svg text { fill:var(--text-primary); font-size:12px; }
  svg .sec { fill:var(--text-secondary); }
  svg .ghead { font-weight:650; }
  .legend { display:flex; align-items:center; gap:10px; margin:6px 0 18px; font-size:12px; color:var(--text-secondary); flex-wrap:wrap; }
  .ramp { width:220px; height:10px; border-radius:2px; }
  .key-null { display:inline-block; width:6px; height:6px; margin:0 4px 0 14px; vertical-align:middle; }
  .quad { margin:26px 0 0; padding-bottom:4px; border-bottom:1px solid var(--grid); font-weight:650; font-size:14px; }
  .quad small { font-weight:400; color:var(--text-secondary); margin-left:8px; }
  .colhead, .row { display:grid; grid-template-columns:repeat(var(--n, 8), 108px); column-gap:12px; }
  .colhead { position:sticky; top:0; background:var(--surface-1); padding:8px 0 6px; z-index:2; border-bottom:1px solid var(--grid); font-size:12px; font-weight:600; }
  .exhead { margin:16px 0 4px; font-size:12px; color:var(--text-secondary); max-width:1240px; }
  .exhead b { color:var(--text-primary); font-weight:600; }
  .cell { display:flex; flex-direction:column; gap:3px; }
  .cell svg { display:block; }
  .cval { font-size:11px; color:var(--text-secondary); font-variant-numeric:tabular-nums; }
  .scroll { overflow-x:auto; padding-bottom:8px; }
  .tabs { display:flex; flex-wrap:wrap; gap:6px; margin:14px 0 2px; align-items:center; }
  .tabs .lbl { font-size:12px; color:var(--text-secondary); margin-right:4px; }
  .tab { font:inherit; font-size:12px; border:1px solid var(--axis); background:var(--surface-1); color:var(--text-primary);
         padding:4px 11px; border-radius:999px; cursor:pointer; }
  .tab:hover { background:var(--surface-2); }
  .tab[aria-pressed="true"] { background:var(--text-primary); color:var(--surface-1); border-color:var(--text-primary); }
  .toolbar { margin:16px 0 0; display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
  .toolbar .tab { padding:6px 14px; font-size:13px; }
  #mode-note { font-size:12px; color:var(--text-secondary); max-width:760px; }
  .toolbar[hidden] { display:none; }
  #lt-note { font-size:12px; color:var(--text-secondary); max-width:760px; }
  .colhead button { font:inherit; font-weight:600; background:none; border:0; padding:0; text-align:left; color:var(--text-primary);
                    cursor:pointer; text-decoration:underline dotted; text-underline-offset:3px; }
  .dhead { margin:18px 0 0; } .dhead h3 { font-size:16px; margin:0 0 4px; font-weight:650; }
  .cards { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:18px; margin-top:14px; min-width:1100px; }
  .card { background:var(--surface-2); border-radius:8px; padding:12px 14px; }
  .card .meta { font-size:12px; color:var(--text-secondary); margin-bottom:8px; line-height:1.5; }
  .card .meta b { color:var(--text-primary); }
  .txt { font-size:12.5px; line-height:2; margin:10px 0 0; }
  .txt span { padding:1px 2px; border-radius:2px; }
  #tip { position:fixed; pointer-events:none; background:var(--tip-bg); opacity:1; color:var(--text-primary); border:1px solid var(--tip-border);
         border-radius:6px; padding:8px 11px; font-size:13px; line-height:1.45; box-shadow:0 4px 16px rgba(0,0,0,.35); display:none; z-index:2147483647; max-width:340px; }
  #tip .k { color:var(--text-secondary); }
  details { margin-top:14px; } summary { cursor:pointer; color:var(--text-secondary); }
  table { border-collapse:collapse; margin-top:8px; font-size:12px; font-variant-numeric:tabular-nums; }
  th, td { padding:3px 14px 3px 0; text-align:left; border-bottom:1px solid var(--grid); }
</style>
</head>
<body>
<div class="viz-root" id="root">
  <h1>What drives a delta? Logistic regression on <span id="nfeat"></span> interpretable features</h1>
  <p class="sub">Each comment is reduced to transparent features: length, timing, sources, word and sentence length, numbers (with years split out),
  hedges, analogies, explicit moral vocabulary (good words, evil words, neutral moral framing), and one score per fallacy type from the fallacy classifier.
  An L2 logistic regression predicts whether it earned an OP delta. Only comments of more than <span id="minw"></span> words are used,
  so every row is a real argument. Predictions are out-of-fold (5-fold, split by post), so no comment is scored by a model that saw its thread.</p>
  <div class="tiles" id="tiles"></div>
  <div class="toolbar">
    <button class="tab" id="lt-toggle" type="button" aria-pressed="false">Argument features only: hide length &amp; time</button>
    <span id="lt-note"></span>
  </div>
  <div class="toolbar" id="mode-bar" hidden>
    <span class="lbl" style="font-size:12px;color:var(--text-secondary)">Coefficients shown:</span>
    <button class="tab" id="mode-refit" type="button" aria-pressed="true">Refit without length &amp; time</button>
    <button class="tab" id="mode-full" type="button" aria-pressed="false">Full model (adjusted for length &amp; time)</button>
    <span id="mode-note"></span>
  </div>

  <h2>1 · How each feature moves the odds of a delta</h2>
  <p class="note">Each line is one feature's coefficient: the change in log-odds of a delta for a +1 standard-deviation increase in that feature,
  holding the others fixed. Related features are listed together. Whiskers are 95% intervals from a bootstrap that resamples whole posts.
  Right of zero raises the odds, left lowers them. With this many features a few intervals will miss zero by chance, so read the small ones cautiously.</p>
  <div class="scroll"><svg id="coef" role="img" aria-label="Coefficient chart"></svg></div>
  <details><summary>Table view</summary><table id="coeftable"></table></details>

  <h2>2 · Where each feature's effect comes from, word by word</h2>
  <p class="note">Every word is one pixel, laid out in reading order (left→right, then down), as in
  <a href="https://arxiv.org/abs/1606.06352" style="color:inherit">word-as-pixel highlighting</a>. Each panel shows one <i>group</i> of related features for the same
  comment: the classifier treats the features inside a group separately, but here they're drawn together (Fallacy = the 8 fallacy types, Good / evil = good, evil and
  neutral moral words, Numbers = years plus other numbers). A pixel's colour is the group's effect on the prediction at that word (log-odds, summed over its features).
  Matched words (numbers, hedges, analogies, sources, moral words) light up their own pixels; word and sentence length shade every word by how far it sits from the average;
  the fallacy panel shades each scored 3-sentence window by how far its fallacy probabilities are from average (hover for the most likely type); length and time are
  properties of the whole comment, so every pixel carries them. If a feature is absent, its (usually small) effect applies to the whole comment, so the panel is tinted.
  Twelve comments were drawn at random (seeded) from those of <span id="minw2"></span>–220 words: three for each outcome.
  <b>Click a group's name or tab to see the three comments in each outcome where that group mattered most.</b></p>
  <div class="tabs" id="tabs" role="group" aria-label="Choose a view"></div>
  <div class="legend">
    <span>pushes toward <b>no delta</b></span><div class="ramp" id="ramp"></div><span>pushes toward <b>delta</b></span>
    <span><i class="key-null" id="keynull"></i>word not involved in this feature</span>
    <span>number under each panel = the group's total effect (log-odds)</span>
    <span id="scale"></span>
  </div>
  <div class="scroll"><div id="grid"></div></div>
  <div id="tip"></div>
</div>
<script>
const DATA = __DATA__;
const GROUPS = DATA.groups, G = Object.fromEntries(GROUPS.map(g => [g.key, g]));
const SHORT = Object.fromEntries(GROUPS.map(g => [g.key, g.short]));
const LABELS = DATA.labels, SUB = DATA.sublabels;
const root = document.getElementById('root'), tip = document.getElementById('tip');
const css = n => getComputedStyle(root).getPropertyValue(n).trim();
const fmt = (v, d=2) => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);
const NS = 'http://www.w3.org/2000/svg';
const el = (tag, attrs={}, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;');
function showTip(html, ev) {
  tip.innerHTML = html; tip.style.display = 'block';
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(ev.clientX + 14, innerWidth - w - 8) + 'px';
  tip.style.top = Math.min(ev.clientY + 14, innerHeight - h - 8) + 'px';
}
const hideTip = () => tip.style.display = 'none';

// Uniform panels are shipped as {u: value}; expand them once.
function expand(ex) {
  for (const k of ['panels', 'sub']) for (const f in ex[k]) { const v = ex[k][f]; if (!Array.isArray(v)) ex[k][f] = new Array(ex.n_tokens).fill(v.u); }
}
DATA.examples.forEach(expand);
Object.values(DATA.top).forEach(q => Object.values(q).forEach(list => list.forEach(expand)));

// ---- header + tiles ------------------------------------------------------------
document.getElementById('nfeat').textContent = DATA.metrics.n_features;
document.getElementById('minw').textContent = DATA.metrics.min_words;
document.getElementById('minw2').textContent = DATA.metrics.min_words + 1;
(function () {
  const m = DATA.metrics, pct = x => (100 * x).toFixed(1) + '%';
  const tiles = [
    [m.full_model.roc_auc.toFixed(3), 'ROC-AUC, all ' + m.n_features + ' features'],
    [m.base_8_features.roc_auc.toFixed(3), 'ROC-AUC, the 8 original features'],
    [m.length_only.roc_auc.toFixed(3), 'ROC-AUC, length alone'],
    [m.no_length_no_time.roc_auc.toFixed(3), 'ROC-AUC, without length and time (refit)'],
    [m.full_model.pr_auc.toFixed(3), 'PR-AUC (base rate ' + m.delta_rate.toFixed(3) + ')'],
    [pct(m.accuracy_at_0_5), 'accuracy at 0.5 (balanced weights)'],
    [m.n_comments.toLocaleString(), 'comments, ' + m.n_posts.toLocaleString() + ' posts'],
  ];
  document.getElementById('tiles').innerHTML = tiles.map(t => `<div class="tile"><b>${t[0]}</b><span>${t[1]}</span></div>`).join('');
})();

// ---- chart 1: coefficient lines, related features together ----------------------
function drawCoefs() {
  const svg = document.getElementById('coef'); svg.innerHTML = '';
  // With length and time hidden, optionally show the model refit without them.
  const useRefit = hideLT && coefMode === 'refit';
  const coefsEff = DATA.coefs.map(c => useRefit ? {...c, coef_per_sd: c.refit_coef_per_sd, ci_low: c.refit_ci_low, ci_high: c.refit_ci_high,
    odds_ratio_per_sd: c.refit_odds_ratio, or_low: c.refit_or_low, or_high: c.refit_or_high} : c);
  const rows = [];
  const byGroup = g => coefsEff.filter(c => c.group === g).sort((a, b) => Math.abs(b.coef_per_sd) - Math.abs(a.coef_per_sd));
  const singles = visibleOrder().filter(g => G[g].features.length === 1).map(g => byGroup(g)[0]);
  rows.push({type: 'head', label: 'Single features'});
  singles.forEach(c => rows.push({type: 'row', c, label: c.label, sub: true}));
  visibleOrder().filter(g => G[g].features.length > 1).forEach(g => {
    const cs = byGroup(g);
    rows.push({type: 'head', label: `${G[g].label} · ${cs.length} features`});
    cs.forEach(c => rows.push({type: 'row', c, label: c.sublabel, sub: true}));
  });
  const hH = 28, rH = 30, top = 10, left = 330, plotW = 480, right = 150;
  let y = top; rows.forEach(r => { r.y = y; r.h = r.type === 'head' ? hH : rH; y += r.h; });
  const H = y + 58, W = left + plotW + right, bottom = y;
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`); svg.setAttribute('width', W); svg.setAttribute('height', H);
  const cr = coefsEff.filter(c => visibleOrder().includes(c.group));
  const lo = Math.min(-0.25, ...cr.map(r => r.ci_low)) - 0.05, hi = Math.max(0.25, ...cr.map(r => r.ci_high)) + 0.05;
  const x = v => left + (v - lo) / (hi - lo) * plotW;
  const step = (hi - lo) > 2 ? 0.5 : 0.25;
  for (let t = Math.ceil(lo / step) * step; t <= hi + 1e-9; t += step) {
    el('line', {x1: x(t), x2: x(t), y1: top - 4, y2: bottom, stroke: css('--grid'), 'stroke-width': 1}, svg);
    el('text', {x: x(t), y: bottom + 16, 'text-anchor': 'middle', class: 'sec'}, svg).textContent = t.toFixed(2).replace(/\.?0+$/, '') || '0';
  }
  el('line', {x1: x(0), x2: x(0), y1: top - 4, y2: bottom, stroke: css('--axis'), 'stroke-width': 1.5}, svg);
  el('text', {x: left + plotW / 2, y: bottom + 38, 'text-anchor': 'middle', class: 'sec'}, svg).textContent = 'change in log-odds of a delta per +1 SD of the feature';
  el('text', {x: x(0) - 8, y: bottom + 54, 'text-anchor': 'end', class: 'sec'}, svg).textContent = '← lowers the odds';
  el('text', {x: x(0) + 8, y: bottom + 54, class: 'sec'}, svg).textContent = 'raises the odds →';
  rows.forEach(r => {
    if (r.type === 'head') {
      el('text', {x: 14, y: r.y + r.h - 8, class: 'ghead'}, svg).textContent = r.label;
      el('line', {x1: 14, x2: left + plotW, y1: r.y + r.h - 2, y2: r.y + r.h - 2, stroke: css('--grid'), 'stroke-width': 1}, svg);
      return;
    }
    const c = r.c, cy = r.y + r.h / 2, col = c.coef_per_sd >= 0 ? css('--pos') : css('--neg');
    el('text', {x: left - 14, y: cy + 4, 'text-anchor': 'end', class: r.sub ? 'sec' : ''}, svg).textContent = r.label;
    el('line', {x1: x(c.ci_low), x2: x(c.ci_high), y1: cy, y2: cy, stroke: css('--text-secondary'), 'stroke-width': 1.5, 'stroke-linecap': 'round', opacity: .55}, svg);
    el('line', {x1: x(0), x2: x(c.coef_per_sd), y1: cy, y2: cy, stroke: col, 'stroke-width': 3, 'stroke-linecap': 'round'}, svg);
    el('circle', {cx: x(c.coef_per_sd), cy, r: 5.5, fill: col, stroke: css('--surface-1'), 'stroke-width': 2}, svg);
    el('text', {x: left + plotW + 20, y: cy + 4, class: 'sec'}, svg).textContent = `${fmt(c.coef_per_sd)}  (OR ${c.odds_ratio_per_sd.toFixed(2)})`;
    const hit = el('rect', {x: 0, y: r.y, width: W, height: r.h, fill: 'transparent'}, svg);
    hit.addEventListener('mousemove', ev => showTip(`<b>${esc(c.label)}</b><br><span class="k">coefficient</span> ${fmt(c.coef_per_sd, 3)} per SD (1 SD = ${c.sd.toPrecision(2)})<br>` +
      `<span class="k">95% CI</span> ${fmt(c.ci_low, 3)} to ${fmt(c.ci_high, 3)}<br><span class="k">odds ratio</span> ${c.odds_ratio_per_sd.toFixed(2)} ` +
      `(${c.or_low.toFixed(2)}–${c.or_high.toFixed(2)})`, ev));
    hit.addEventListener('mouseleave', hideTip);
  });
  document.getElementById('coeftable').innerHTML = '<tr><th>Feature</th><th>Group</th><th>Coef / SD</th><th>95% CI</th><th>Odds ratio</th></tr>' +
    rows.filter(r => r.type === 'row').map(r => { const c = r.c; return `<tr><td>${esc(c.label)}</td><td>${G[c.group].short}</td><td>${fmt(c.coef_per_sd, 3)}</td><td>${fmt(c.ci_low, 3)} to ${fmt(c.ci_high, 3)}</td><td>${c.odds_ratio_per_sd.toFixed(2)}</td></tr>`; }).join('');
}

// ---- chart 2: word-as-pixel grid (groups) --------------------------------------------
const VMAX = 1.5, COLS = 16, PITCH = 6.6, PX = 5.6;
function hex(c) { c = c.replace('#', ''); return [0, 2, 4].map(i => parseInt(c.substr(i, 2), 16)); }
function mix(a, b, t) { return '#' + a.map((v, i) => Math.round(v + (b[i] - v) * t).toString(16).padStart(2, '0')).join(''); }
function colorFor(v, mid, pos, neg, vmax = VMAX) { const t = Math.min(Math.abs(v) / vmax, 1); return mix(mid, v >= 0 ? pos : neg, t); }

const QUADS = {
  correct_delta: ['Correct · delta awarded', 'true positives'],
  correct_none: ['Correct · no delta', 'true negatives'],
  missed_delta: ['Wrong · delta awarded, model said no', 'false negatives'],
  false_alarm: ['Wrong · no delta, model said delta', 'false positives'],
};
let view = 'overview', hideLT = false, coefMode = 'refit';
const HIDE_LT = ['length', 'time'];
const visibleOrder = () => hideLT ? DATA.order.filter(g => !HIDE_LT.includes(g)) : DATA.order;
function syncHash() {
  const parts = [view !== 'overview' ? 'feature=' + view : '', hideLT ? 'hide=lt' : '', hideLT && coefMode === 'full' ? 'coef=full' : ''].filter(Boolean);
  history.replaceState(null, '', parts.length ? '#' + parts.join('&') : location.pathname);
}
function toggleLT() { hideLT = !hideLT; if (hideLT) coefMode = 'refit'; if (hideLT && HIDE_LT.includes(view)) view = 'overview'; syncHash(); render(); }
const TOP_FLAT = [];
const FEATURE_NOTE = {
  length: 'Every word carries an equal share of the length effect: longer comments are more likely to earn a delta.',
  time: 'Time since the original post is a property of the comment, not its words, so every word carries it. Earlier replies earn more deltas.',
  source: 'Links and citation phrases ("according to", "a study", "source:") are highlighted. Comments with no source get a small whole-comment tint.',
  word_len: 'Words longer than the average push toward delta, shorter ones pull the other way.',
  sent_len: 'Words in sentences longer than average push one way, words in shorter sentences the other.',
  numbers: 'Two features share this panel: years (1500–2099) and all other numbers, percentages and quantities. Both are highlighted; hover to see which.',
  hedges: 'Hedges and concessions ("although", "unless", "I think", "probably") are highlighted.',
  analogy: 'Analogy and simile cues ("like a", "as if", "similar to") are highlighted.',
  moral: 'Three features share this panel: good words (righteous, noble), evil words (evil, immoral, wicked, villain) and neutral moral framing (moral, ethics). Hover to see which.',
  fallacy: 'Eight features share this panel, one per fallacy type. Each scored three-sentence window is shaded by how far its fallacy probabilities are from average; hover a word for the most likely type.',
};
const RAW_FMT = {
  log_n_words: v => Math.round(Math.expm1(v)) + ' words', log_hours_since_post: v => Math.expm1(v).toFixed(1) + ' h after the post',
  has_source: v => v ? 'cites a source' : 'no source', avg_word_len: v => v.toFixed(1) + ' letters per word',
  avg_sent_len: v => v.toFixed(0) + ' words per sentence', hedge_rate: v => v.toFixed(1) + ' per 100 words',
  analogy_rate: v => v.toFixed(1) + ' per 100 words',
};
function setView(v, scroll) {
  view = v; syncHash();
  drawGrid(); if (scroll) document.getElementById('tabs').scrollIntoView({block: 'start'});
}
function drawTabs() {
  const t = document.getElementById('tabs'); t.innerHTML = '<span class="lbl">View:</span>';
  [['overview', 'Overview'], ...visibleOrder().map(g => [g, SHORT[g]])].forEach(([k, label]) => {
    const b = document.createElement('button'); b.className = 'tab'; b.textContent = label; b.setAttribute('aria-pressed', k === view);
    b.addEventListener('click', () => setView(k, false)); t.appendChild(b);
  });
}
function textOn(bg) { const [r, g, b] = hex(bg).map(c => { c /= 255; return c <= .03928 ? c / 12.92 : ((c + .055) / 1.055) ** 2.4; });
  return (0.2126 * r + 0.7152 * g + 0.0722 * b) > 0.3 ? '#111111' : '#ffffff'; }

function drawGrid() {
  const grid = document.getElementById('grid'); grid.innerHTML = '';
  const mid = hex(css('--mid')), pos = hex(css('--pos')), neg = hex(css('--neg')), nullc = css('--null');
  document.getElementById('ramp').style.background = `linear-gradient(90deg, ${css('--neg')}, ${css('--mid')}, ${css('--pos')})`;
  document.getElementById('keynull').style.background = nullc;
  drawTabs();
  if (view === 'overview') drawOverview(grid, mid, pos, neg, nullc); else drawDetail(grid, view, mid, pos, neg, nullc);
}

function subEffects(ex, g, n = 4) {
  return G[g].features.map(f => [f, ex.contrib[f]]).filter(([, v]) => Math.abs(v) >= 0.005)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, n).map(([f, v]) => `${SUB[f]} ${fmt(v)}`).join(', ');
}

function drawDetail(grid, g, mid, pos, neg, nullc) {
  TOP_FLAT.length = 0;
  document.getElementById('scale').textContent = '';
  // Effects differ a lot between groups, so this view rescales colour to this group's own range.
  const vals = Object.values(DATA.top[g]).flat().flatMap(e => e.panels[g]).filter(v => v !== null).map(Math.abs);
  const vmax = Math.max(0.02, ...vals), cf = v => colorFor(v, mid, pos, neg, vmax);
  const multi = G[g].features.length > 1;
  const dh = document.createElement('div'); dh.className = 'dhead';
  dh.innerHTML = `<h3>${G[g].label}: where it mattered most</h3><p class="note">${FEATURE_NOTE[g] || ''} Each card is one of the three comments, within its outcome,
    where ${multi ? 'this group' : 'this feature'} moved the model's prediction the most (largest absolute ${multi ? 'net ' : ''}effect; ties broken at random). Pixel grid and text are shaded the same way:
    blue pushes toward a delta, red away. <b>Colour scale in this view: full colour = ±${vmax.toFixed(2)} log-odds</b> (rescaled per group so small effects are visible; the overview uses ±1.5).
    Punctuation is dropped from the text.</p>`;
  grid.appendChild(dh);
  Object.keys(QUADS).forEach(q => {
    const qh = document.createElement('div'); qh.className = 'quad'; qh.innerHTML = `${QUADS[q][0]}<small>${QUADS[q][1]}</small>`; grid.appendChild(qh);
    const cards = document.createElement('div'); cards.className = 'cards'; grid.appendChild(cards);
    (DATA.top[g][q] || []).forEach(ex => {
      const ei = TOP_FLAT.push(ex) - 1, v = ex.gcontrib[g], ok = (ex.p_delta >= 0.5) === (ex.truth === 1);
      const detail = multi ? subEffects(ex, g) : RAW_FMT[G[g].features[0]](ex.raw[G[g].features[0]]);
      const card = document.createElement('div'); card.className = 'card';
      card.innerHTML = `<div class="meta"><b>${ex.truth ? 'Delta awarded' : 'No delta'}</b> · model P(delta) <b>${(100 * ex.p_delta).toFixed(0)}%</b> ${ok ? '✓ correct' : '✗ wrong'} · ${ex.n_tokens} words<br>` +
        `${SHORT[g]} effect <b>${fmt(v)}</b> log-odds toward ${v >= 0 ? 'delta' : 'no delta'}${detail ? ' · ' + (multi ? 'mainly ' : '') + detail : ''}</div>`;
      const COLS_D = 34, P = 8.6, rowsN = Math.ceil(ex.n_tokens / COLS_D);
      const svg = el('svg', {width: COLS_D * P, height: rowsN * P, role: 'img', 'aria-label': `${SHORT[g]} contribution by word`});
      const txt = document.createElement('p'); txt.className = 'txt';
      ex.panels[g].forEach((val, i) => {
        const cx = (i % COLS_D) * P, cy = Math.floor(i / COLS_D) * P;
        const r = val === null
          ? el('rect', {x: cx + 3, y: cy + 3, width: 2.6, height: 2.6, fill: nullc}, svg)
          : el('rect', {x: cx, y: cy, width: 7.6, height: 7.6, rx: 1.2, fill: cf(val)}, svg);
        r.dataset.s = 't'; r.dataset.e = ei; r.dataset.f = g; r.dataset.i = i;
        const w = document.createElement('span'); w.textContent = ex.tokens[i]; w.dataset.s = 't'; w.dataset.e = ei; w.dataset.f = g; w.dataset.i = i;
        if (val !== null) { const bg = cf(val); w.style.background = bg; w.style.color = textOn(bg); }
        else w.style.color = css('--text-secondary');
        txt.appendChild(w); txt.appendChild(document.createTextNode(' '));
      });
      card.appendChild(svg); card.appendChild(txt); cards.appendChild(card);
    });
  });
}

function drawOverview(grid, mid, pos, neg, nullc) {
  const gs = visibleOrder();
  // Fixed ±1.5 normally; with length and time hidden, rescale to the largest remaining group total
  // (word-length pixels are per-word deviations that cancel out, so they saturate on this scale).
  const vmaxO = hideLT ? Math.max(0.1, Math.ceil(20 * Math.max(0, ...DATA.examples.flatMap(e => gs.map(g => Math.abs(e.gcontrib[g]))))) / 20) : VMAX;
  document.getElementById('scale').textContent = `colour scale: full colour = ±${vmaxO} log-odds` + (hideLT ? ' (largest group total shown)' : '');
  grid.style.setProperty('--n', gs.length);
  const head = document.createElement('div'); head.className = 'colhead';
  head.innerHTML = gs.map(g => `<div><button type="button" data-feature="${g}" title="Show the strongest examples of this group">${SHORT[g]}</button></div>`).join('');
  head.addEventListener('click', ev => { const b = ev.target.closest('button'); if (b) setView(b.dataset.feature, true); });
  grid.appendChild(head);
  let lastQ = null;
  DATA.examples.forEach((ex, ei) => {
    if (ex.quadrant !== lastQ) {
      lastQ = ex.quadrant;
      const q = document.createElement('div'); q.className = 'quad';
      q.innerHTML = `${QUADS[ex.quadrant][0]}<small>${QUADS[ex.quadrant][1]}</small>`; grid.appendChild(q);
    }
    const snippet = ex.tokens.slice(0, 16).join(' ') + (ex.tokens.length > 16 ? ' …' : '');
    const eh = document.createElement('div'); eh.className = 'exhead';
    const ok = (ex.p_delta >= 0.5) === (ex.truth === 1);
    eh.innerHTML = `<b>${ex.truth ? 'Delta awarded' : 'No delta'}</b> · model P(delta) = <b>${(100 * ex.p_delta).toFixed(0)}%</b> ${ok ? '✓ correct' : '✗ wrong'} · ${ex.n_tokens} words · “${esc(snippet)}”`;
    grid.appendChild(eh);
    const row = document.createElement('div'); row.className = 'row';
    const rowsN = Math.ceil(ex.n_tokens / COLS);
    gs.forEach(g => {
      const cell = document.createElement('div'); cell.className = 'cell';
      const svg = el('svg', {width: COLS * PITCH, height: rowsN * PITCH, role: 'img', 'aria-label': `${SHORT[g]} contribution by word`});
      ex.panels[g].forEach((v, i) => {
        const cx = (i % COLS) * PITCH, cy = Math.floor(i / COLS) * PITCH;
        const r = v === null
          ? el('rect', {x: cx + PX / 2 - 1, y: cy + PX / 2 - 1, width: 2.2, height: 2.2, fill: nullc}, svg)
          : el('rect', {x: cx, y: cy, width: PX, height: PX, rx: 1, fill: colorFor(v, mid, pos, neg, vmaxO)}, svg);
        r.dataset.e = ei; r.dataset.f = g; r.dataset.i = i;
      });
      cell.appendChild(svg);
      const c = document.createElement('div'); c.className = 'cval'; c.textContent = fmt(ex.gcontrib[g]); cell.appendChild(c);
      row.appendChild(cell);
    });
    grid.appendChild(row);
  });
}
document.getElementById('grid').addEventListener('mousemove', ev => {
  const d = ev.target.dataset; if (d.e === undefined) return hideTip();
  const ex = (d.s === 't' ? TOP_FLAT : DATA.examples)[+d.e], g = d.f, i = +d.i, v = ex.panels[g][i], w = ex.tokens[i];
  const ctx = ex.tokens.slice(Math.max(0, i - 4), i).map(esc).join(' ') + ' <b>' + esc(w) + '</b> ' + ex.tokens.slice(i + 1, i + 5).map(esc).join(' ');
  const body = v === null ? '<span class="k">not involved in this group</span>'
    : `<span class="k">${SHORT[g]}:</span> ${fmt(v)} log-odds toward ${v >= 0 ? 'delta' : 'no delta'}`;
  let parts = '';
  if (v !== null && G[g].features.length > 1) {
    const items = G[g].features.map(f => [f, ex.sub[f][i]]).filter(([, x]) => x !== null && Math.abs(x) >= 0.005)
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 5);
    if (items.length) parts = '<br><span class="k">of which:</span> ' + items.map(([f, x]) => `${SUB[f]} ${fmt(x)}`).join(', ');
  }
  const nt = ex.notes && ex.notes[g] && ex.notes[g][i] ? `<br><span class="k">window:</span> ${ex.notes[g][i]}` : '';
  const raw = G[g].features.length === 1 ? `; raw value ${ex.raw[G[g].features[0]]}` : '';
  showTip(`…${ctx}…<br>${body}${parts}${nt}<br><span class="k">group total ${fmt(ex.gcontrib[g])}${raw}</span>`, ev);
});
document.getElementById('grid').addEventListener('mouseleave', hideTip);

function render() {
  document.getElementById('lt-toggle').setAttribute('aria-pressed', hideLT);
  document.getElementById('lt-note').textContent = hideLT
    ? 'Length and time are hidden, and axes and colours are rescaled to the remaining features. The word-level grid still comes from the full model, so each comment\'s P(delta) is unchanged.'
    : 'Length and time are the two strongest effects, so they set the scale. Hide them to compare the argument features.';
  const bar = document.getElementById('mode-bar'); bar.hidden = !hideLT;
  document.getElementById('mode-refit').setAttribute('aria-pressed', coefMode === 'refit');
  document.getElementById('mode-full').setAttribute('aria-pressed', coefMode === 'full');
  const m = DATA.metrics;
  document.getElementById('mode-note').textContent = coefMode === 'refit'
    ? `A separate model trained without length or time (ROC-AUC ${m.no_length_no_time.roc_auc.toFixed(3)} vs ${m.full_model.roc_auc.toFixed(3)} with them). Features that correlate with length and timing absorb part of their effect here.`
    : 'The full model\'s coefficients: each is the effect holding length and time fixed.';
  drawCoefs(); drawGrid();
}
document.getElementById('mode-refit').addEventListener('click', () => { coefMode = 'refit'; syncHash(); render(); });
document.getElementById('mode-full').addEventListener('click', () => { coefMode = 'full'; syncHash(); render(); });
document.getElementById('lt-toggle').addEventListener('click', toggleLT);
const hashed = (location.hash.match(/feature=(\w+)/) || [])[1];
hideLT = /hide=lt/.test(location.hash); coefMode = /coef=full/.test(location.hash) ? 'full' : 'refit';
if (hashed && DATA.order.includes(hashed) && !(hideLT && HIDE_LT.includes(hashed))) view = hashed;
render();
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', render);
</script>
</body>
</html>
"""


def main() -> None:
    coefs = pd.read_csv(RESULTS / "logreg_coefficients.csv")
    coefs_json = coefs.astype(object).where(coefs.notna(), None).to_dict("records")  # NaN (length/time refit) -> null
    metrics = json.loads((RESULTS / "logreg_metrics.json").read_text())
    metrics["accuracy_at_0_5"] = metrics.pop("accuracy_at_0.5")
    ex = json.loads((RESULTS / "logreg_examples.json").read_text())
    # Group order (tabs, grid columns, chart): strongest feature in the group first.
    strength = coefs.assign(a=coefs["coef_per_sd"].abs()).groupby("group")["a"].max()
    order = strength.sort_values(ascending=False).index.tolist()
    data = {
        "coefs": coefs_json, "metrics": metrics, "order": order, "groups": ex["groups"],
        "labels": ex["labels"], "sublabels": ex["sublabels"], "examples": ex["examples"], "top": ex["top"],
    }
    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    FIGS.mkdir(exist_ok=True)
    out = FIGS / "logreg_report.html"
    out.write_text(html, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
