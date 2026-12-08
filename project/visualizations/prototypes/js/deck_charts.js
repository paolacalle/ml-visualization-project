// Static D3 charts for the findings slides in deck.html. Each chart fills its container's width and redraws on resize.
// Numbers are copied from the team's result files (sources next to each block) so the deck needs no extra data files.
window.DeckCharts = (() => {
  // Delta rate by reply delay, all top-level replies in the training archive.
  // Source: project/visualizations/delta_explorables/data.js (timing), from origin/main c24e497,
  // project/notebooks/linguistic-features/timing/reply_delay_delta_curve.ipynb.
  const TIMING = [
    ["0–1 h", 5.492], ["1–3 h", 3.825], ["3–6 h", 2.0], ["6–12 h", 1.235], ["12–24 h", 1.001],
    ["1–2 d", 0.832], ["2–3 d", 0.597], ["3–7 d", 0.424], ["7+ d", 0.123],
  ];
  // Evan's comment-level logistic regression, ROC AUC with 5-fold CV grouped by post (17,310 comments over 100 words).
  // Source: project/notebooks/interpretable-features/results/logreg_metrics.json (full precision).
  const MODELS = [
    { label: "All tested features except length and timing", auc: 0.5659522834901747, kind: "other", delay: 0 },
    { label: "Timing only", auc: 0.6314538468083545, kind: "single", delay: 520 },
    { label: "Length only", auc: 0.6365379928282665, kind: "single", delay: 520 },
    { label: "Length + timing", auc: 0.6994354308349342, kind: "combined", delay: 1060 },
    { label: "All 20 features", auc: 0.7054359341578595, kind: "all", delay: 1600 },
  ];
  // Evan's fallacy classifier: raw odds ratio vs. odds ratio adjusted for log length, with 95% CI.
  // Source: origin/evan-test-classifier, project/notebooks/fallacy-analysis/README.md (results table).
  const FALLACIES = [
    ["Any fallacy", 1.88, 0.99, 0.93, 1.06], ["Appeal to majority", 1.97, 1.08, 0.93, 1.26],
    ["Slippery slope", 1.96, 1.0, 0.86, 1.16], ["Appeal to worse problems", 1.9, 0.97, 0.85, 1.11],
    ["Appeal to authority", 1.84, 1.0, 0.88, 1.13], ["Appeal to tradition", 1.75, 0.9, 0.78, 1.04],
    ["Appeal to nature", 1.66, 0.86, 0.73, 1.0], ["False dilemma", 1.65, 0.91, 0.82, 1.02],
    ["Hasty generalization", 1.59, 0.87, 0.78, 0.97],
  ];
  // Pairwise logistic regression on 3,456 training pairs: feature difference + log-length and log-delay differences.
  // Odds ratio per SD of the difference, 95% bootstrap over posts. Computed for the deck from the raw pair data
  // with build_prototype_data.py's features (scratch analysis feature_effects.py, 2026-12-04).
  const FEATURES = [
    { label: "Includes a link", or: 1.298, lo: 1.214, hi: 1.414, hi_: true },
    { label: "Uses numbers", or: 1.119, lo: 1.029, hi: 1.204 },
    { label: "Evidence words (study, data)", or: 1.018, lo: 0.956, hi: 1.082 },
    { label: "Hedges (might, I think)", or: 1.009, lo: 0.942, hi: 1.087, hi_: true },
    { label: "“You”", or: 0.989, lo: 0.908, hi: 1.064 },
    { label: "Questions", or: 0.951, lo: 0.879, hi: 1.026 },
    { label: "Causal words (because, therefore)", or: 0.874, lo: 0.82, hi: 0.952, hi_: true },
  ];
  // Paola's P6 model: adjusted coefficients (log odds per SD of the A−B difference) on 3,451 training pairs,
  // controlling for word count, content-word rarity, reply delay and links. Shown as odds ratios (exp).
  // Source: origin/dev/trace-delta-path 9ef2455, linguistic-features/models/p6_adjusted_linguistic_strategies.ipynb.
  const SEMANTIC = [
    { label: "More positive tone", b: 0.1231, lo: 0.0459, hi: 0.1991, hi_: true },
    { label: "Starts directly (So, But, And…)", b: 0.0662, lo: -0.0161, hi: 0.1469 },
    { label: "Asks a direct question", b: 0.0456, lo: -0.0343, hi: 0.1294 },
    { label: "Factual wording", b: 0.0225, lo: -0.0601, hi: 0.1076 },
    { label: "“We”, “us”", b: 0.0073, lo: -0.0722, hi: 0.0846 },
    { label: "Similar to the post’s wording", b: -0.3354, lo: -0.4164, hi: -0.2621, hi_: true },
  ].map((d) => ({ ...d, or: Math.exp(d.b), lo: Math.exp(d.lo), hi: Math.exp(d.hi) }));

  const em = (node) => parseFloat(getComputedStyle(node).fontSize) || 16;
  const fmt2 = d3.format(".2f");
  const svgIn = (node, w, h) => d3.select(node).selectAll("svg").data([0]).join("svg").attr("width", w).attr("height", h);

  function timing(node) {
    const f = em(node), w = H.innerWidth(node), h = Math.max(190, Math.min(window.innerHeight * .43, f * 21));
    const m = { l: f * 2.6, r: f, t: f * 1.6, b: f * 2.4 };
    const svg = svgIn(node, w, h).attr("role", "img")
      .attr("aria-label", "Observed delta rate by reply delay. 5.5 percent within the first hour, 1.0 percent at 12 to 24 hours, and 0.1 percent at seven or more days.");
    const x = d3.scaleBand().domain(TIMING.map((d) => d[0])).range([m.l, w - m.r]).padding(0.28);
    const y = d3.scaleLinear().domain([0, 6]).range([h - m.b, m.t]);
    const highlights = TIMING.filter((_, i) => i === 0 || i === 4 || i === TIMING.length - 1);
    const xTicks = w < f * 40 ? TIMING.filter((_, i) => i % 2 === 0).map(([label]) => label) : x.domain();
    svg.selectAll("g.gy").data([0]).join("g").attr("class", "gy axis").attr("transform", `translate(${m.l},0)`)
      .call(d3.axisLeft(y).tickValues([0, 2, 4, 6]).tickFormat((v) => `${v}%`).tickSize(-(w - m.l - m.r)))
      .call((g) => g.select(".domain").remove()).call((g) => g.selectAll("line").attr("class", "gridline"));
    svg.selectAll("g.gx").data([0]).join("g").attr("class", "gx axis").attr("transform", `translate(0,${h - m.b})`)
      .call(d3.axisBottom(x).tickValues(xTicks).tickSize(0).tickPadding(f * 0.6)).call((g) => g.select(".domain").remove());
    svg.selectAll("rect.bar").data(TIMING).join("rect").attr("class", (d) => highlights.includes(d) ? "bar win timing-highlight" : "bar win timing-context")
      .attr("x", (d) => x(d[0])).attr("width", x.bandwidth()).attr("y", (d) => y(d[1])).attr("height", (d) => y(0) - y(d[1])).attr("rx", 2);
    svg.selectAll("text.val").data(highlights).join("text").attr("class", "val timing-callout")
      .attr("x", (d) => x(d[0]) + x.bandwidth() / 2).attr("y", (d) => y(d[1]) - f * 0.5).attr("text-anchor", "middle").text((d) => `${d[1].toFixed(1)}%`);
    svg.selectAll("text.unit").data([0]).join("text").attr("class", "muted unit").attr("x", w - m.r).attr("y", h - 2)
      .attr("text-anchor", "end").text("time between the post and the reply");
  }

  // Horizontal bars starting at a baseline (AUC 0.5 = coin flip).
  function models(node) {
    const f = em(node), w = H.innerWidth(node), rowH = f * 3.1, labelW = Math.min(w * 0.49, f * 22);
    const m = { t: f * 0.4, b: f * 2.6, r: f * 3.2 };
    const h = m.t + MODELS.length * rowH + m.b;
    const fmt3 = d3.format(".3f");
    const svg = svgIn(node, w, h).attr("role", "img")
      .attr("aria-label", `ROC-AUC. Random ranking is 0.50. ${MODELS.map(({ label, auc }) => `${label}, ${fmt3(auc)}.`).join(" ")}`);
    const x = d3.scaleLinear().domain([0.5, 0.75]).range([labelW, w - m.r]);
    svg.selectAll("g.gx").data([0]).join("g").attr("class", "gx axis").attr("transform", `translate(0,${m.t + MODELS.length * rowH})`)
      .call(d3.axisBottom(x).tickValues([0.5, 0.6, 0.7]).tickFormat(fmt2).tickSize(-MODELS.length * rowH))
      .call((g) => g.select(".domain").remove()).call((g) => g.selectAll("line").attr("class", "gridline"));
    svg.selectAll("line.ref").data([0]).join("line").attr("class", "ref")
      .attr("x1", x(0.5)).attr("x2", x(0.5)).attr("y1", m.t).attr("y2", h - m.b);
    const row = svg.selectAll("g.row").data(MODELS).join((enter) => {
      const g = enter.append("g").attr("class", "row model-row");
      g.append("text").attr("class", "lbl").attr("dy", "0.35em");
      g.append("rect").attr("rx", 2);
      g.append("text").attr("class", "val").attr("dy", "0.35em");
      return g;
    }).attr("transform", (d, i) => `translate(0,${m.t + i * rowH + rowH / 2})`)
      .style("--reveal-at", (d) => `${d.delay}ms`);
    const labelX = labelW - f * 0.6;
    row.select(".lbl").attr("x", labelX).attr("text-anchor", "end")
      .style("font-weight", (d) => (d.kind === "combined" ? 700 : null))
      .each(function (d) {
        const label = d3.select(this);
        if (d.kind !== "other" || labelW >= f * 21) {
          label.text(d.label);
          return;
        }
        label.text("");
        const lines = labelW < f * 11 ? ["All tested features", "except length", "and timing"] : ["All tested features", "except length and timing"];
        label.selectAll("tspan").data(lines).join("tspan").attr("x", labelX)
          .attr("y", (_, i) => (i - (lines.length - 1) / 2) * f * 1.1).text((line) => line);
      });
    row.select("rect").attr("class", (d) => `bar model-${d.kind}`).attr("x", x(0.5)).attr("y", -rowH * 0.28)
      .attr("height", rowH * 0.56).attr("width", (d) => x(d.auc) - x(0.5));
    row.select(".val").attr("x", (d) => x(d.auc) + f * 0.4).text((d) => fmt3(d.auc));
    svg.selectAll("text.unit").data([0]).join("text").attr("class", "muted unit").attr("x", labelW).attr("y", h - 2)
      .text("ROC-AUC · 0.50 = random ranking");
  }

  // Dot-and-interval chart of odds ratios on a log scale, with "no effect" at 1.
  function oddsChart(node, rows, { domain, raw = false } = {}) {
    // Short lists get taller rows so the chart fills more of the slide; the nine-row fallacy chart keeps compact rows.
    const f = em(node), w = H.innerWidth(node), rowH = f * (rows.length <= 7 ? 2.9 : 2.35), labelW = Math.min(w * 0.44, f * 16.5);
    const m = { t: f * 1.8, b: f * 2.8, r: f * 3.4 };
    const h = m.t + rows.length * rowH + m.b;
    const svg = svgIn(node, w, h);
    const x = d3.scaleLog().domain(domain).range([labelW, w - m.r]);
    const ticks = (raw ? [0.8, 1, 1.5, 2] : [0.7, 0.8, 0.9, 1, 1.25, 1.5, 2]).filter((v) => v >= domain[0] && v <= domain[1]);
    svg.selectAll("g.gx").data([0]).join("g").attr("class", "gx axis").attr("transform", `translate(0,${m.t + rows.length * rowH})`)
      .call(d3.axisBottom(x).tickValues(ticks).tickFormat((v) => `${v}×`).tickSize(-rows.length * rowH))
      .call((g) => g.select(".domain").remove()).call((g) => g.selectAll("line").attr("class", "gridline"));
    svg.selectAll("line.ref").data([1]).join("line").attr("class", "ref").attr("x1", x(1)).attr("x2", x(1))
      .attr("y1", m.t - f * 0.6).attr("y2", m.t + rows.length * rowH);
    svg.selectAll("text.dir").data(raw ? [] : [["← lower odds", "end", -0.6], ["higher odds →", "start", 0.6]]).join("text").attr("class", "muted dir")
      .attr("x", (d) => x(1) + d[2] * f).attr("y", m.t - f * 0.6).attr("text-anchor", (d) => d[1]).text((d) => d[0]);
    const row = svg.selectAll("g.row").data(rows, (d) => d.label).join((enter) => {
      const g = enter.append("g").attr("class", "row");
      g.append("text").attr("class", "lbl").attr("dy", "0.35em");
      g.append("line").attr("class", "link");
      g.append("line").attr("class", "ci");
      g.append("circle").attr("class", "dot raw");
      g.append("circle").attr("class", "dot");
      g.append("text").attr("class", "val").attr("dy", "0.35em");
      return g;
    }).attr("transform", (d, i) => `translate(0,${m.t + i * rowH + rowH / 2})`);
    row.select(".lbl").attr("x", labelW - f * 0.8).attr("text-anchor", "end").text((d) => d.label)
      .style("font-weight", (d) => (d.hi_ ? 600 : null));
    row.select(".ci").attr("x1", (d) => x(d.lo)).attr("x2", (d) => x(d.hi));
    row.select(".link").attr("x1", (d) => (raw ? x(d.raw) : 0)).attr("x2", (d) => (raw ? x(d.or) : 0)).attr("visibility", raw ? null : "hidden");
    row.select(".dot.raw").attr("r", f * 0.42).attr("cx", (d) => (raw ? x(d.raw) : 0)).attr("visibility", raw ? null : "hidden");
    row.select(".dot:not(.raw)").attr("r", f * 0.42).attr("class", (d) => `dot${d.hi_ && !raw ? " hi" : ""}`).attr("cx", (d) => x(d.or));
    row.select(".val").attr("x", w - m.r + f * 0.5).text((d) => `${fmt2(d.or)}×`);
    svg.selectAll("text.unit").data([0]).join("text").attr("class", "muted unit").attr("x", (labelW + w - m.r) / 2).attr("y", h - 2)
      .attr("text-anchor", "middle").text(raw ? "odds ratio for a delta (log scale)" : "odds ratio per standard deviation (log scale)");
    if (raw) {
      const first = rows[0];
      svg.selectAll("text.key").data([["raw", first.raw, -1], ["adjusted for length", first.or, 1]]).join("text").attr("class", "muted key")
        .attr("x", (d) => x(d[1])).attr("y", m.t + rowH / 2 - f * 0.95).attr("text-anchor", "middle").text((d) => d[0]);
    }
  }

  function argumentHeldout(node) {
    // Held-out primary comparison, Gemini complete. Source: evaluation/primary_comparison.csv.
    const low = -0.011333877810725548, point = -0.0014578904461943765, high = 0.00907730646046506;
    const f = em(node), w = H.innerWidth(node), h = f * 7;
    const x = d3.scaleLinear().domain([-0.015, 0.015]).range([f * 2.3, w - f * 2.3]);
    const mid = f * 3, axis = h - f * 1.75;
    const svg = svgIn(node, w, h).attr("role", "img")
      .attr("aria-label", "H10 minus H2 log loss. Point estimate minus 0.00146, with a 95% interval from minus 0.01133 to plus 0.00908, crossing zero.");
    svg.selectAll("g.axis").data([0]).join("g").attr("class", "axis").attr("transform", `translate(0,${axis})`)
      .call(d3.axisBottom(x).tickValues([-0.01, 0, 0.01]).tickFormat(value => value === 0 ? "0" : d3.format("+.3f")(value)));
    svg.selectAll("line.ref").data([0]).join("line").attr("class", "ref")
      .attr("x1", x(0)).attr("x2", x(0)).attr("y1", f * 1.2).attr("y2", axis);
    svg.selectAll("line.argument-interval").data([[low, high]]).join("line").attr("class", "ci argument-interval")
      .attr("x1", ([a]) => x(a)).attr("x2", ([, b]) => x(b)).attr("y1", mid).attr("y2", mid);
    svg.selectAll("line.argument-cap").data([low, high]).join("line").attr("class", "ci argument-cap")
      .attr("x1", x).attr("x2", x).attr("y1", mid - f * .35).attr("y2", mid + f * .35);
    svg.selectAll("circle.dot").data([point]).join("circle").attr("class", "dot").attr("cx", x).attr("cy", mid).attr("r", f * .42);
    svg.selectAll("text.dir").data([[-.01, "H10 improves"], [.01, "H10 worsens"]]).join("text")
      .attr("class", "muted dir").attr("x", ([value]) => x(value)).attr("y", f).attr("text-anchor", "middle").text(([, label]) => label);
  }

  return {
    timing,
    models,
    fallacies: (node) => oddsChart(node, FALLACIES.map(([label, raw, or, lo, hi]) => ({ label, raw, or, lo, hi })), { domain: [0.7, 2.2], raw: true }),
    features: (node) => oddsChart(node, FEATURES, { domain: [0.78, 1.5] }),
    semantic: (node) => oddsChart(node, SEMANTIC, { domain: [0.62, 1.3] }),
    "argument-heldout": argumentHeldout,
  };
})();
