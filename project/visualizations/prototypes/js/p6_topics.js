// By topic: each dot is one post, placed by its text (TF-IDF, SVD, t-SNE; k-means clusters).
// Click a topic label or brush the map and the side charts recompute for the selection. All D3.
PROTOS.topics = {
  init(root) {
    const D = PROTO_DATA.dots;
    const pairs = D.rows.map(([ww, lw, wd, ld, topic, op]) => ({ ww, lw, wd, ld, op }));
    const pairsByOp = d3.group(pairs, (p) => p.op);
    const ops = Object.entries(D.ops).map(([op, o]) => ({ op, ...o, title: D.titles[op] ? D.titles[op].replace(/^CMV:?\s*/i, "") : null, pairs: pairsByOp.get(op) || [] }));
    const GENERIC = new Set(["really", "reddit", "view", "http", "life", "person", "know", "feel", "think", "people"]);
    const topicName = (t) => {
      const terms = D.topics[t].terms;
      return terms.filter((w) => GENERIC.has(w)).length >= 2 ? "Mixed topics" : terms.slice(0, 2).join(", ");
    };

    root.innerHTML = "";
    const R = d3.select(root);
    const layout = R.append("div").attr("class", "topic-layout");
    const mapBox = layout.append("div").attr("class", "topic-map");
    const svg = mapBox.append("svg");
    const side = layout.append("div").attr("class", "topic-side");
    const head = side.append("div").attr("class", "controls");
    const heading = head.append("div").attr("class", "sel-title");
    const reset = head.append("button").attr("type", "button").attr("class", "btn secondary").text("Show all").attr("hidden", "");
    const counts = side.append("div").attr("class", "readout");
    const ratePlot = side.append("svg").attr("class", "rates");
    side.append("h4").text("Length of opening replies");
    const histPlot = side.append("svg").attr("class", "hist");
    side.append("h4").text("Example posts");
    const titles = side.append("ul").attr("class", "titles");
    R.append("p").attr("class", "source").text("Topics are automatic clusters of the post text, named by their most common distinctive words. Lines on the rate chart are 95% intervals; the open circle is the rate across all posts.");

    let selected = new Set(ops.map((o) => o.op)), x, y, brush, brushG;
    const share = (list, test) => {
      const k = list.filter(test).length;
      return { p: list.length ? k / list.length : NaN, ci: H.wilson(k, list.length), n: list.length };
    };
    const summarize = (list) => ({
      longer: share(list.filter((p) => p.ww !== p.lw), (p) => p.ww > p.lw),
      earlier: share(list.filter((p) => p.wd != null && p.ld != null && p.wd !== p.ld), (p) => p.wd < p.ld),
      pairs: list.length,
    });
    const overall = summarize(pairs);

    function drawMap() {
      const w = H.widthOf(mapBox.node()), h = Math.min(560, Math.max(340, w * 0.78)), pad = 12;
      svg.attr("width", w).attr("height", h).selectAll("*").remove();
      x = d3.scaleLinear().domain([0, 1]).range([pad, w - pad]);
      y = d3.scaleLinear().domain([0, 1]).range([pad, h - pad]);
      svg.append("g").selectAll("circle").data(ops).join("circle").attr("class", "op-dot")
        .attr("cx", (o) => x(o.x)).attr("cy", (o) => y(o.y)).attr("r", 2.4);
      brush = d3.brush().extent([[0, 0], [w, h]]).on("brush end", ({ selection, sourceEvent }) => {
        if (!sourceEvent || !selection) return;
        const [[x0, y0], [x1, y1]] = selection;
        selected = new Set(ops.filter((o) => x(o.x) >= x0 && x(o.x) <= x1 && y(o.y) >= y0 && y(o.y) <= y1).map((o) => o.op));
        update("Selected area");
      });
      brushG = svg.append("g").attr("class", "brush").call(brush);
      const centers = D.topics.map((t) => {
        const members = ops.filter((o) => o.t === t.id);
        return { t: t.id, cx: d3.median(members, (o) => x(o.x)), cy: d3.median(members, (o) => y(o.y)) };
      });
      svg.append("g").selectAll("text").data(centers).join("text").attr("class", "cluster-label")
        .attr("x", (c) => c.cx).attr("y", (c) => c.cy).attr("text-anchor", "middle").attr("tabindex", 0).text((c) => topicName(c.t))
        .on("click keydown", (event, c) => {
          if (event.type === "keydown" && event.key !== "Enter") return;
          brushG.call(brush.move, null);
          selected = new Set(ops.filter((o) => o.t === c.t).map((o) => o.op));
          update(topicName(c.t));
        });
    }
    reset.on("click", () => { brushG.call(brush.move, null); selected = new Set(ops.map((o) => o.op)); update("All posts"); });

    function update(title) {
      svg.selectAll(".op-dot").classed("on", (o) => selected.has(o.op) && selected.size < ops.length).classed("off", (o) => !selected.has(o.op));
      const list = pairs.filter((p) => selected.has(p.op));
      const s = summarize(list);
      heading.text(title);
      reset.attr("hidden", selected.size === ops.length ? "" : null);
      counts.html(null);
      counts.append("b").text(H.int(selected.size));
      counts.append("span").text(" posts, ");
      counts.append("b").text(H.int(s.pairs));
      counts.append("span").text(" pairs");
      drawRates(s); drawHist(list); drawTitles();
    }
    function drawRates(s) {
      const w = H.widthOf(side.node()), rowH = 44, m = { l: 0, r: 40, t: 18 };
      const rows = [{ name: "Longer reply won", sel: s.longer, all: overall.longer }, { name: "Earlier reply won", sel: s.earlier, all: overall.earlier }];
      ratePlot.attr("width", w).attr("height", m.t + rows.length * rowH + 20);
      const xs = d3.scaleLinear().domain([0.3, 0.8]).range([8, w - m.r]);
      ratePlot.selectAll("g.x-axis").data([0]).join("g").attr("class", "x-axis").attr("transform", `translate(0,${m.t + rows.length * rowH})`)
        .call(d3.axisBottom(xs).tickValues([0.3, 0.5, 0.7]).tickFormat(d3.format(".0%")).tickSize(4));
      ratePlot.selectAll("line.ref").data([0.5]).join("line").attr("class", "ref").attr("x1", xs(0.5)).attr("x2", xs(0.5)).attr("y1", m.t - 4).attr("y2", m.t + rows.length * rowH);
      const row = ratePlot.selectAll("g.rrow").data(rows).join((enter) => {
        const g = enter.append("g").attr("class", "rrow");
        g.append("text").attr("class", "label-ink").attr("x", 8).attr("y", -12);
        g.append("line").attr("class", "rci");
        g.append("circle").attr("class", "rall").attr("r", 5);
        g.append("circle").attr("class", "rsel").attr("r", 6);
        g.append("text").attr("class", "num rval label-ink").attr("text-anchor", "end").attr("dy", "0.35em");
        return g;
      }).attr("transform", (d, i) => `translate(0,${m.t + i * rowH + 26})`);
      const tr = d3.transition().duration(H.reduceMotion ? 0 : 300);
      row.select("text.label-ink").text((d) => d.name);
      row.select(".rall").attr("cx", (d) => xs(d.all.p));
      row.select(".rci").transition(tr).attr("x1", (d) => xs(d.sel.ci[0])).attr("x2", (d) => xs(d.sel.ci[1]));
      row.select(".rsel").transition(tr).attr("cx", (d) => (Number.isFinite(d.sel.p) ? xs(d.sel.p) : xs(0.5)));
      row.select(".rval").attr("x", w).text((d) => (Number.isFinite(d.sel.p) ? H.pct(d.sel.p, 0) : "n/a"));
    }
    function drawHist(list) {
      const w = H.widthOf(side.node()), h = 120, m = { l: 4, r: 4, t: 12, b: 22 };
      histPlot.attr("width", w).attr("height", h);
      const xs = d3.scaleLog().domain([10, 1500]).range([m.l, w - m.r]).clamp(true);
      const bin = d3.bin().domain([10, 1600]).thresholds(d3.range(1, 3.2, 0.1).map((e) => 10 ** e));
      const series = [["win", "won", list.map((p) => Math.max(10, p.ww))], ["lose", "didn't", list.map((p) => Math.max(10, p.lw))]]
        .map(([key, name, values]) => ({ key, name, bins: bin(values).map((b) => ({ x: Math.sqrt(b.x0 * b.x1), v: values.length ? b.length / values.length : 0 })) }));
      const ys = d3.scaleLinear().domain([0, d3.max(series, (s) => d3.max(s.bins, (b) => b.v)) || 1]).range([h - m.b, m.t]);
      histPlot.selectAll("g.x-axis").data([0]).join("g").attr("class", "x-axis").attr("transform", `translate(0,${h - m.b})`)
        .call(d3.axisBottom(xs).tickValues([10, 30, 100, 300, 1000]).tickFormat((v) => (v === 1000 ? "1,000 words" : v)).tickSize(4));
      const line = d3.line().curve(d3.curveMonotoneX).x((b) => xs(b.x)).y((b) => ys(b.v));
      histPlot.selectAll("path.hline").data(series, (s) => s.key).join("path").attr("class", (s) => `hline ${s.key}`)
        .transition().duration(H.reduceMotion ? 0 : 300).attr("d", (s) => line(s.bins));
      histPlot.selectAll("text.hname").data(series, (s) => s.key).join("text").attr("class", (s) => `hname label-${s.key}`)
        .attr("text-anchor", (s) => (s.key === "win" ? "start" : "end"))
        .attr("x", (s) => { const peak = d3.greatest(s.bins, (b) => b.v); return xs(peak.x) + (s.key === "win" ? 8 : -8); })
        .attr("y", (s) => ys(d3.max(s.bins, (b) => b.v)) + 2).text((s) => s.name);
    }
    function drawTitles() {
      const sample = d3.shuffler(d3.randomLcg(selected.size))(ops.filter((o) => o.title && selected.has(o.op))).slice(0, 4);
      titles.selectAll("li").data(sample, (o) => o.op).join("li").text((o) => o.title);
    }

    H.onResize(mapBox.node(), () => { drawMap(); update(heading.text() || "All posts"); });
    drawMap();
    update("All posts");
  },
};
