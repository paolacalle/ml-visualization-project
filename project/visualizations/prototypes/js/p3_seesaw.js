// Length matching: a waffle grid with one square per pair. Dark = the reply with the chosen trait won (the
// longer reply, the reply with a link, or the reply with numbers); light = the other reply won. Dark squares
// fill first, so the dark share of the grid is the win rate. Lowering the length limit keeps only pairs whose
// replies are close in length, which separates the trait from length. D3 runs the physics loop and chart.
PROTOS.seesaw = {
  init(root) {
    const rows = PROTO_DATA.dots.rows;
    const limits = [10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 800, Infinity];
    const MODES = {
      length: {
        button: "Longer reply", won: "Longer reply won", lost: "Shorter reply won", lead: "went to the longer reply",
        chart: "Longer reply's win rate, by length limit",
        keep: ([ww, lw]) => ww !== lw, traitWon: ([ww, lw]) => ww > lw,
        note: "Pairs whose replies differ in length (all but 12).",
      },
      link: {
        button: "Reply with a link", won: "Reply with a link won", lost: "Reply without one won", lead: "went to the reply with a link",
        chart: "Win rate of the reply with a link, by length limit",
        keep: (r) => r[6] !== r[7], traitWon: (r) => r[6] === 1,
        note: "Pairs where only one reply contains a link (http or www).",
      },
      numbers: {
        button: "Reply with numbers", won: "Reply with numbers won", lost: "Reply without them won", lead: "went to the reply with numbers",
        chart: "Win rate of the reply with numbers, by length limit",
        keep: (r) => r[8] !== r[9], traitWon: (r) => r[8] === 1,
        note: "Pairs where only one reply contains a number such as 12, 3.5 or 40%.",
      },
    };
    const modeData = {};
    function dataFor(name) {
      if (modeData[name]) return modeData[name];
      const mode = MODES[name], kept = rows.filter(mode.keep);
      const order = d3.shuffler(d3.randomLcg(0.17))(d3.range(kept.length));
      const slotOf = new Map(order.map((pairIndex, slot) => [pairIndex, slot]));
      const pairs = kept.map((r, i) => ({ ww: r[0], lw: r[1], wLink: r[6], lLink: r[7], wNum: r[8], lNum: r[9],
        gap: Math.abs(r[0] - r[1]), traitWon: mode.traitWon(r), slot: slotOf.get(i) }));
      const curve = limits.map((limit) => {
        const inLimit = pairs.filter((p) => p.gap <= limit);
        const k = inLimit.filter((p) => p.traitWon).length, n = inLimit.length;
        const [lo, hi] = H.wilson(k, n);
        return { limit, share: n ? k / n : NaN, lo, hi, n };
      });
      return (modeData[name] = { pairs, curve });
    }

    root.innerHTML = "";
    const R = d3.select(root);
    const controls = R.append("div").attr("class", "controls");
    controls.append("span").attr("class", "readout").text("Compare:");
    const seg = controls.append("div").attr("class", "seg").attr("role", "group").attr("aria-label", "Trait to compare");
    const field = R.append("label").attr("class", "field grow");
    const fieldText = field.append("span");
    const slider = field.append("input").attr("type", "range").attr("id", "gap-slider")
      .attr("min", 0).attr("max", limits.length - 1).attr("step", 1).attr("value", limits.length - 1);

    const layout = R.append("div").attr("class", "seesaw-layout");
    const left = layout.append("div").attr("class", "seesaw-field");
    const key = left.append("div").attr("class", "key-list waffle-key");
    const keyWon = key.append("span"), keyLost = key.append("span");
    const canvas = left.append("canvas").node();
    const side = layout.append("div").attr("class", "seesaw-side");
    const big = side.append("div").attr("class", "big-num");
    const readout = side.append("div").attr("class", "readout");
    const chartTitle = side.append("h4");
    const chart = side.append("svg").attr("class", "curve");
    const source = R.append("p").attr("class", "source");

    let W = 0, Hh = 0, ctx, cell = 10, cols = 1, colors = H.palette(), timer = null, index = limits.length - 1, kept = [];
    let modeName = "length", pairs = [], curve = [];
    const slotXY = (slot) => ({ x: (slot % cols) * cell, y: Math.floor(slot / cols) * cell });

    function place(animate) {
      const limit = limits[index];
      kept = d3.sort(pairs.filter((p) => p.gap <= limit), (a, b) => (b.traitWon - a.traitWon) || (a.slot - b.slot));
      const keep = new Set(kept);
      kept.forEach((p, k) => {
        const t = slotXY(k);
        if (p.state === "out" || p.state === undefined) { p.x = t.x; p.y = p.state === "out" ? t.y - 24 : t.y; p.a = p.state === "out" ? 0 : 1; }
        p.tx = t.x; p.ty = t.y; p.state = "in";
      });
      pairs.forEach((p) => {
        if (!keep.has(p) && p.state === "in") { p.state = "falling"; p.vy = -1 - Math.random() * 2; p.vx = (Math.random() - 0.5) * 1.4; }
      });
      if (timer) timer.stop();
      if (!animate || H.reduceMotion) {
        pairs.forEach((p) => { if (p.state === "in") { p.x = p.tx; p.y = p.ty; p.a = 1; } else { p.state = "out"; p.a = 0; } });
        draw(); return;
      }
      let last = 0;
      timer = d3.timer((elapsed) => {
        const dt = Math.min(2, (elapsed - last) / 16.7); last = elapsed;
        let busy = false;
        for (const p of pairs) {
          if (p.state === "falling") {
            p.vy += 0.45 * dt; p.y += p.vy * dt; p.x += p.vx * dt;
            p.a = Math.max(0, Math.min(1, 1 - (p.y - Hh * 0.6) / (Hh * 0.5)));
            if (p.y > Hh + 20) { p.state = "out"; p.a = 0; } else busy = true;
          } else if (p.state === "in") {
            const ease = 1 - Math.pow(0.8, dt);
            p.x += (p.tx - p.x) * ease; p.y += (p.ty - p.y) * ease; p.a += (1 - p.a) * ease;
            if (Math.abs(p.tx - p.x) + Math.abs(p.ty - p.y) > 0.3 || p.a < 0.99) busy = true;
            else { p.x = p.tx; p.y = p.ty; p.a = 1; }
          }
        }
        draw();
        if (!busy) timer.stop();
      });
    }
    function draw() {
      if (!ctx) return;
      ctx.clearRect(0, 0, W, Hh);
      const size = cell - 2;
      for (const fill of [true, false]) {
        ctx.fillStyle = fill ? colors.ink : colors.plain;
        for (const p of pairs) {
          if (p.traitWon !== fill || !p.a || p.a < 0.02) continue;
          ctx.globalAlpha = p.a;
          ctx.fillRect(p.x, p.y, size, size);
        }
      }
      ctx.globalAlpha = 1;
    }

    const describe = (words, link, num) => {
      if (modeName === "link") return `${H.int(words)} words, ${link ? "has a link" : "no link"}`;
      if (modeName === "numbers") return `${H.int(words)} words, ${num ? "has numbers" : "no numbers"}`;
      return `${H.int(words)} words`;
    };
    d3.select(canvas).on("pointermove", (event) => {
      const [px, py] = d3.pointer(event);
      const slot = Math.floor(py / cell) * cols + Math.floor(px / cell);
      const p = px < cols * cell ? kept[slot] : null;
      if (!p) { H.hideTip(); return; }
      const rect = canvas.getBoundingClientRect(), mode = MODES[modeName];
      H.showTip({ x: rect.left + p.tx + cell / 2, y: rect.top + p.ty }, p.traitWon ? mode.won : mode.lost, [
        { value: describe(p.ww, p.wLink, p.wNum), label: "reply that won", color: colors.win },
        { value: describe(p.lw, p.lLink, p.lNum), label: "reply that didn't", color: colors.lose },
      ]);
    }).on("pointerleave", H.hideTip);

    const limitText = (l) => (l === Infinity ? "no limit" : `${l} words`);
    function updateSide() {
      const point = curve[index], mode = MODES[modeName];
      fieldText.text(`Maximum length difference: ${limitText(limits[index])}`);
      big.text(point.n ? H.pct(point.share, 0) : "–");
      readout.html(null);
      readout.append("span").text("of ");
      readout.append("b").text(H.int(point.n));
      readout.append("span").text(` pairs ${mode.lead}.`);
      if (point.n && point.n < 100) readout.append("span").text(" Few pairs, so this is a rough estimate.");
      drawCurve(point);
    }
    function drawCurve(point) {
      const k = H.k(root), w = H.innerWidth(side.node()), h = Math.round(180 * k), m = { l: 34 * k, r: 8 * k, t: 8 * k, b: 28 * k };
      chart.attr("width", w).attr("height", h);
      const valid = curve.filter((d) => d.n);
      const lo = Math.min(0.4, Math.floor(d3.min(valid, (d) => d.lo) * 10) / 10);
      const hi = Math.max(0.75, Math.ceil(d3.max(valid, (d) => d.hi) * 10) / 10);
      const x = d3.scalePoint().domain(d3.range(limits.length)).range([m.l, w - m.r]);
      const y = d3.scaleLinear().domain([lo, hi]).range([h - m.b, m.t]);
      chart.selectAll("g.grid").data([0]).join("g").attr("class", "grid").attr("transform", `translate(${m.l},0)`)
        .call(d3.axisLeft(y).tickValues(d3.range(Math.ceil(lo * 10), Math.floor(hi * 10) + 1).map((v) => v / 10)).tickFormat(d3.format(".0%")).tickSize(-(w - m.l - m.r)));
      chart.selectAll("g.x-axis").data([0]).join("g").attr("class", "x-axis").attr("transform", `translate(0,${h - m.b})`)
        .call(d3.axisBottom(x).tickValues([0, 3, 7, limits.length - 1]).tickFormat((i) => (limits[i] === Infinity ? "none" : limits[i])).tickSize(4 * k))
        .call((g) => g.selectAll(".tick:last-of-type text").attr("text-anchor", "end"));
      chart.selectAll("text.unit").data([0]).join("text").attr("class", "unit").attr("x", w - m.r).attr("y", h - 2 * k)
        .attr("text-anchor", "end").text("limit (words)");
      const defined = (d) => d.n > 0;
      chart.selectAll("path.band").data([curve]).join("path").attr("class", "band")
        .attr("d", d3.area().defined(defined).x((d, i) => x(i)).y0((d) => y(d.lo)).y1((d) => y(d.hi)));
      chart.selectAll("path.line").data([curve]).join("path").attr("class", "line")
        .attr("d", d3.line().defined(defined).x((d, i) => x(i)).y((d) => y(d.share)));
      chart.selectAll("line.ref").data([0.5]).join("line").attr("class", "ref").attr("x1", m.l).attr("x2", w - m.r).attr("y1", y(0.5)).attr("y2", y(0.5));
      chart.selectAll("text.coin").data([0]).join("text").attr("class", "coin").attr("x", w - m.r).attr("y", y(0.5) - 5 * k).attr("text-anchor", "end").text("coin flip");
      chart.selectAll("circle.now").data([point]).join("circle").attr("class", "now").attr("r", 5 * k)
        .attr("visibility", point.n ? null : "hidden")
        .transition().duration(H.reduceMotion ? 0 : 250).attr("cx", x(index)).attr("cy", (d) => y(d.n ? d.share : 0.5));
    }

    function setMode(name) {
      modeName = name;
      ({ pairs, curve } = dataFor(name));
      const mode = MODES[name];
      seg.selectAll("button").attr("aria-pressed", (d) => String(d === name));
      keyWon.html(null).call((s) => { s.append("i").attr("class", "sq").style("background", "var(--ink)"); s.append("span").text(mode.won); });
      keyLost.html(null).call((s) => { s.append("i").attr("class", "sq").style("background", "var(--plain)"); s.append("span").text(mode.lost); });
      chartTitle.text(mode.chart);
      source.text(`Training pairs of opening replies. ${mode.note} Shaded band: 95% interval.`);
      resize();
    }
    seg.selectAll("button").data(Object.keys(MODES)).join("button").attr("type", "button")
      .text((d) => MODES[d].button).on("click", (event, d) => { if (d !== modeName) setMode(d); });

    slider.on("input", function () { index = +this.value; updateSide(); place(true); });
    function resize() {
      W = H.innerWidth(left.node());
      if (W < 1) return;
      cell = Math.max(W < 480 ? 7 : 8, Math.min(20, Math.floor(Math.sqrt((W * 380) / pairs.length))));
      cols = Math.max(1, Math.floor(W / cell));
      if (Number.isFinite(H.fit(root))) fitCells();
      Hh = Math.ceil(pairs.length / cols) * cell;
      ctx = H.sizeCanvas(canvas, W, Hh);
      pairs.forEach((p) => { p.state = undefined; });
      updateSide();
      place(false);
    }
    // In a slide, make the squares as large as the space below the controls allows (all pairs shown).
    function fitCells() {
      const top = canvas.getBoundingClientRect().top - root.getBoundingClientRect().top + root.scrollTop;
      const room = H.fit(root) - top - 8;
      cell = Math.max(6, Math.min(32, Math.floor(Math.sqrt((W * room) / pairs.length))));
      while (cell > 6 && Math.ceil(pairs.length / Math.floor(W / cell)) * cell > room) cell -= 1;
      cols = Math.max(1, Math.floor(W / cell));
    }
    H.onTheme(() => { colors = H.palette(); draw(); });
    H.onResize(left.node(), resize);
    setMode("length");
  },
};
