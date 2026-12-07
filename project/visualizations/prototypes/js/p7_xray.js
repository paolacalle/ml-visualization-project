// Word markers: one marker at a time is highlighted in a winning and a losing reply of similar length.
// The chart shows the selected marker's average count by reply length (training replies) and places the
// current pair's two replies on it, so it moves with both the marker and the pair. All D3.
PROTOS.xray = {
  init(root) {
    const X = PROTO_DATA.xray;
    const lex = Object.fromEntries(Object.entries(X.lexicons).map(([k, v]) => [k, new Set(v)]));
    const MARKERS = [
      ["hedges", "Hedges", "might, perhaps, I think", "hedge", "hedges"],
      ["you", "\"You\"", "you, your", "use of \"you\"", "uses of \"you\""],
      ["certainty", "Certainty", "always, clearly, never", "certainty word", "certainty words"],
      ["research", "Evidence words", "study, data, source", "evidence word", "evidence words"],
      ["question", "Questions", "question marks", "question", "questions"],
    ];
    const info = Object.fromEntries(MARKERS.map(([k, name, examples, one, many]) => [k, { name, one, many }]));
    const unit = (k, n) => (n === 1 ? info[k].one : info[k].many);
    const T = H.reduceMotion ? 0 : 450;
    let marker = "hedges", index = 0;

    root.innerHTML = "";
    const R = d3.select(root);
    const seg = R.append("div").attr("class", "seg").attr("role", "group").attr("aria-label", "Marker to highlight");
    seg.selectAll("button").data(MARKERS).join("button").attr("type", "button")
      .attr("aria-pressed", (d) => String(d[0] === marker)).attr("title", (d) => d[2]).text((d) => d[1])
      .on("click", (event, d) => { marker = d[0]; seg.selectAll("button").attr("aria-pressed", (b) => String(b[0] === marker)); render(); });
    const nav = R.append("div").attr("class", "controls");
    nav.append("button").attr("type", "button").attr("class", "btn secondary").text("Previous pair").on("click", () => { index = (index + X.pairs.length - 1) % X.pairs.length; render(); });
    nav.append("button").attr("type", "button").attr("class", "btn secondary").text("Next pair").on("click", () => { index = (index + 1) % X.pairs.length; render(); });
    const pairTitle = nav.append("span").attr("class", "readout");

    const cols = R.append("div").attr("class", "xray-cols");
    const sides = [["win", "Won a delta", "won"], ["lose", "Didn't win", "lost"]].map(([key, title, cls]) => {
      const col = cols.append("article").attr("class", "xray-col");
      const head = col.append("header");
      head.append("span").attr("class", cls).text(title);
      return { key, meta: head.append("span").attr("class", "xmeta"), body: col.append("div").attr("class", "scroll-box"), words: 0, count: 0 };
    });
    const chartTitle = R.append("h4").style("margin-top", "8px");
    const chart = R.append("svg").attr("class", "markers-chart");
    const gGrid = chart.append("g").attr("class", "grid");
    const gX = chart.append("g").attr("class", "x-axis");
    const avgLine = chart.append("path").attr("class", "mline on");
    const avgLabel = chart.append("text").attr("class", "label-ink");
    const dots = chart.append("g");
    R.append("p").attr("class", "source").text(`Line: average across ${H.int(X.replies)} training replies, grouped into ten length bands. Dots: the two replies shown above. Pairs are held-out pairs whose opening replies differ by 30 words or less. Word lists come from eda/features.py and are rough proxies.`);

    // Marker hits in one text: spans to highlight, plus a count (a multi-word phrase counts once).
    function hits(text) {
      const re = /[A-Za-z]+(?:'[A-Za-z]+)?|\?/g, toks = [];
      let m;
      while ((m = re.exec(text))) toks.push({ start: m.index, end: m.index + m[0].length, tok: m[0].toLowerCase() });
      if (marker === "question") {
        const qs = toks.filter((t) => t.tok === "?");
        return { spans: qs, count: qs.length };
      }
      const words = toks.filter((t) => t.tok !== "?");
      const spans = new Set(words.filter((t) => lex[marker] && lex[marker].has(t.tok)));
      let count = spans.size;
      (X.phrases[marker] || []).forEach((phrase) => {
        const target = phrase.split(/\s+/);
        for (let i = 0; i + target.length <= words.length; i++) {
          if (!target.every((w, j) => words[i + j].tok === w)) continue;
          count += 1;
          for (let j = 0; j < target.length; j++) spans.add(words[i + j]);
        }
      });
      return { spans: d3.sort([...spans], (t) => t.start), count };
    }
    function renderSide(side, body) {
      const text = H.stripQuotes(body).replace(/\n{3,}/g, "\n\n").trim();
      const { spans, count } = hits(text);
      side.words = (text.match(/[A-Za-z]+(?:'[A-Za-z]+)?/g) || []).length;
      side.count = count;
      side.meta.text(`${H.int(side.words)} words, ${count} ${unit(marker, count)}`);
      side.body.selectAll("*").remove();
      let offset = 0;
      text.split(/\n\s*\n/).forEach((para) => {
        const start = text.indexOf(para, offset), end = start + para.length;
        offset = end;
        const p = side.body.append("p");
        let cursor = start;
        spans.filter((t) => t.start >= start && t.end <= end).forEach((t) => {
          if (t.start > cursor) p.append("span").text(text.slice(cursor, t.start));
          p.append("mark").text(text.slice(t.start, t.end));
          cursor = t.end;
        });
        if (cursor < end) p.append("span").text(text.slice(cursor, end));
      });
      H.scrollHint(side.body.node());
    }

    function renderChart() {
      const w = Math.min(720, H.innerWidth(R.node())), h = 250, m = { l: 34, r: 96, t: 14, b: 30 };
      chart.attr("width", w).attr("height", h);
      chartTitle.text(`Average number of ${info[marker].many} per reply, by reply length`);
      const x = d3.scaleLog().domain([50, 800]).range([m.l, w - m.r]).clamp(true);
      const yMax = Math.max(d3.max(X.deciles, (d) => d[marker]), ...sides.map((s) => s.count), 1);
      const y = d3.scaleLinear().domain([0, yMax]).nice(4).range([h - m.b, m.t]);
      const tr = chart.transition().duration(T).ease(d3.easeCubicOut);
      gGrid.attr("transform", `translate(${m.l},0)`)
        .call(d3.axisLeft(y).ticks(4).tickSize(-(w - m.l - m.r)));
      gX.attr("transform", `translate(0,${h - m.b})`)
        .call(d3.axisBottom(x).tickValues([50, 100, 200, 400, 800]).tickFormat((v) => (v === 800 ? "800 words" : v)).tickSize(4));
      const points = X.deciles.map((d) => [x(d.words), y(d[marker])]);
      avgLine.transition(tr).attr("d", d3.line()(points));
      const [lx, ly] = points[points.length - 1];
      avgLabel.transition(tr).attr("x", lx + 8).attr("y", ly).attr("dy", "0.35em");
      avgLabel.text("average");
      const shown = sides.map((s) => ({ key: s.key, words: s.words, count: s.count }));
      const dot = dots.selectAll("g.pdot").data(shown, (d) => d.key).join((enter) => {
        const g = enter.append("g").attr("class", "pdot");
        g.append("circle").attr("r", 6.5).attr("class", (d) => (d.key === "win" ? "pdot-win" : "pdot-lose"));
        g.append("text").attr("class", (d) => (d.key === "win" ? "label-win" : "label-lose")).attr("dy", "0.35em")
          .text((d) => (d.key === "win" ? "won" : "didn't"));
        return g;
      });
      // Winner label sits above its dot and the loser label below, so they stay apart when the dots overlap.
      dot.select("circle").transition(tr).attr("cx", (d) => x(Math.max(50, d.words))).attr("cy", (d) => y(d.count));
      dot.select("text").transition(tr).attr("x", (d) => x(Math.max(50, d.words)) + 10)
        .attr("y", (d) => y(d.count) + (d.key === "win" ? -9 : 9));
    }

    function render() {
      const pair = X.pairs[index];
      pairTitle.text(`Pair ${index + 1} of ${X.pairs.length}: ${pair.title.replace(/^CMV:?\s*/i, "").slice(0, 80)}`);
      sides.forEach((s) => renderSide(s, pair[s.key]));
      renderChart();
    }
    H.onResize(R.node(), render);
    render();
  },
};
