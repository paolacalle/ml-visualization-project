// Step by step: 6,912 opening replies re-arrange as the reader scrolls.
// D3 does layout, scales, tweening (d3.timer) and hover lookup (d3.quadtree); canvas draws the dots.
PROTOS.dots = {
  // opts.stepper: presenter mode for slides. The steps advance with next()/prev() on root.__deckStep instead of scrolling.
  init(root, opts = {}) {
    const data = PROTO_DATA.dots;
    const dots = [];
    data.rows.forEach(([ww, lw, wd, ld, topic, op], pair) => {
      dots.push({ pair, win: true, words: ww, other: lw, delay: wd, otherDelay: ld, op });
      dots.push({ pair, win: false, words: lw, other: ww, delay: ld, otherDelay: wd, op });
    });
    d3.shuffler(d3.randomLcg(0.42))(d3.range(dots.length)).forEach((k, order) => { dots[k].order = order; });
    dots.forEach((d) => { d.x = 0; d.y = 0; d.a = 0; d.tc = "plain"; });

    const winners = dots.filter((d) => d.win), losers = dots.filter((d) => !d.win);
    const untied = winners.filter((d) => d.words !== d.other);
    const isClose = (d) => Math.abs(d.words - d.other) <= 50;
    const close = untied.filter(isClose);
    const share = (list, test) => list.filter(test).length / list.length;
    const longerShare = share(untied, (d) => d.words > d.other);
    const closeShare = share(close, (d) => d.words > d.other);
    const timed = winners.filter((d) => d.delay != null && d.otherDelay != null && d.delay !== d.otherDelay);
    const earlierShare = share(timed, (d) => d.delay < d.otherDelay);
    const medWords = [d3.median(winners, (d) => d.words), d3.median(losers, (d) => d.words)];
    const medDelay = [d3.median(winners, (d) => d.delay), d3.median(losers, (d) => d.delay)];
    const pct = (v) => H.pct(v, 0);
    const hours = (h) => (h < 1 ? `${Math.round(h * 60)} min` : `${h.toFixed(1)} h`);

    const steps = [
      { layout: "cloud", text: `Each dot is one opening reply to a post. There are ${H.int(dots.length)} of them.` },
      { layout: "split", text: "The replies come in pairs. In each pair, one reply <span class='won'>won a delta</span> and the other <span class='lost'>didn't</span>." },
      { layout: "length", text: `Sorted by length, winning replies are longer. The median winner has ${medWords[0]} words. The median for the others is ${medWords[1]}.` },
      { layout: "gap", text: `Here each dot is one pair, placed by how much longer the winner was. The longer reply won ${pct(longerShare)} of pairs.` },
      { layout: "close", text: `This keeps only the ${H.int(close.length)} pairs where the two replies are within 50 words of each other. Here the longer reply won ${pct(closeShare)}.`, more: " Try other limits in <a href='#seesaw'>Length matching</a>." },
      { layout: "timing", text: `Sorted by how soon each reply was posted, winners tend to arrive first. The earlier reply won ${pct(earlierShare)} of pairs.` },
    ];

    root.innerHTML = "";
    const wrap = d3.select(root).append("div").attr("class", opts.stepper ? "stepper" : "scrolly");
    const graphic = wrap.append("div").attr("class", "scrolly-graphic");
    const canvas = graphic.append("canvas").node();
    const overlay = graphic.append("svg").attr("class", "overlay");
    const stepsCol = wrap.append("div").attr("class", opts.stepper ? "stepper-caption" : "scrolly-steps");
    // Each step stores its own index: reading it back from bound data broke, because d3's .select() copies the
    // parent's data (the router's view record) onto the selected step.
    const stepNodes = opts.stepper ? d3.select(null) : stepsCol.selectAll("div.step").data(steps).join("div").attr("class", "step")
      .attr("data-index", (d, i) => i).classed("active", (d, i) => i === 0);
    stepNodes.append("p").html((d) => d.text + (d.more || ""));

    let W = 0, Hh = 0, ctx = null, radius = 2, colors = H.palette(), current = 0, quadtree = null, timer = null;
    const colorOf = (key) => ({ win: colors.win, lose: colors.lose, plain: colors.plain })[key];
    const margin = () => Math.max(28, W * 0.06);
    // Label lanes above and below the two strips. The strips stop short of them, so a label never sits on dots.
    let k = 1;
    const labelPx = () => 13 * k; // matches .overlay .anno (scaled by --k in the deck)
    const topLabelY = () => Hh * 0.1 + labelPx();
    const bottomLabelY = () => Hh * 0.88 - 4 * k;

    function phyllotaxis(list, cx, cy, R) {
      const spacing = R / Math.sqrt(list.length), golden = Math.PI * (3 - Math.sqrt(5));
      d3.sort(list, (d) => d.order).forEach((d, k) => {
        const r = spacing * Math.sqrt(k + 0.5);
        d.tx = cx + r * Math.cos(k * golden); d.ty = cy + r * Math.sin(k * golden);
      });
    }
    function stack(list, xOf, baseline, direction, maxHeight) {
      const colW = radius * 2 + 0.6;
      const columns = d3.group(list, (d) => Math.round(xOf(d) / colW));
      const step = Math.min(colW, maxHeight / (d3.max(columns.values(), (c) => c.length) || 1));
      for (const [col, members] of columns) {
        d3.sort(members, (d) => d.order).forEach((d, k) => { d.tx = col * colW; d.ty = baseline + direction * (k + 0.5) * step; });
      }
    }
    const paint = (list, alpha, color) => list.forEach((d) => { d.ta = alpha; d.tc = typeof color === "function" ? color(d) : color; });
    const byOutcome = (d) => (d.win ? "win" : "lose");
    const label = (x, y, text, anchor = "middle", cls = "") => ({ x, y, text, anchor, cls });

    // Two stacked strips (winners up, others down) along one horizontal scale.
    function strips(x, value, list, notes) {
      const mid = Hh * 0.5, gap = 6 * k;
      const room = Math.min(mid - 4 - (topLabelY() + gap), bottomLabelY() - labelPx() - gap - (mid + 4));
      stack(list.filter((d) => d.win), (d) => x(value(d)), mid - 4, -1, room);
      stack(list.filter((d) => !d.win), (d) => x(value(d)), mid + 4, 1, room);
      return notes;
    }

    const layouts = {
      cloud() {
        phyllotaxis(dots, W / 2, Hh / 2, Math.min(W, Hh) * 0.44);
        paint(dots, 0.85, "plain");
        return [];
      },
      split() {
        const R = Math.min(W * 0.2, Hh * 0.34);
        phyllotaxis(winners, W * 0.28, Hh / 2, R);
        phyllotaxis(losers, W * 0.72, Hh / 2, R);
        paint(dots, 0.9, byOutcome);
        return [label(W * 0.28, Hh / 2 - R - 16 * k, `Won a delta (${H.int(winners.length)})`, "middle", "won"),
          label(W * 0.72, Hh / 2 - R - 16 * k, `Didn't win (${H.int(losers.length)})`, "middle", "lost")];
      },
      length() {
        const x = d3.scaleLog().domain([8, 2000]).range([margin(), W - margin()]).clamp(true);
        paint(dots, 0.9, byOutcome);
        return strips(x, (d) => Math.max(d.words, 1), dots, [
          { axis: d3.axisBottom(x).tickValues([10, 30, 100, 300, 1000]).tickFormat((v) => `${v} words`), y: Hh * 0.88 + 8 },
          { rule: [x(medWords[0]), Hh * 0.1, Hh * 0.5] }, label(x(medWords[0]) + 6 * k, topLabelY(), `median ${medWords[0]}`, "start", "won"),
          { rule: [x(medWords[1]), Hh * 0.5, Hh * 0.88] }, label(x(medWords[1]) - 6 * k, bottomLabelY(), `median ${medWords[1]}`, "end", "lost"),
        ]);
      },
      gap() { return gapLayout(false); },
      close() { return gapLayout(true); },
      timing() {
        const x = d3.scaleLog().domain([1 / 60, 24 * 30]).range([margin(), W - margin()]).clamp(true);
        const placed = dots.filter((d) => d.delay != null);
        paint(dots, 0.9, byOutcome);
        dots.forEach((d) => { if (d.delay == null) d.ta = 0; });
        const ticks = new Map([[1 / 60, "1 min"], [1, "1 hour"], [24, "1 day"], [24 * 7, "1 week"]]);
        return strips(x, (d) => Math.max(d.delay, 1 / 60), placed, [
          { axis: d3.axisBottom(x).tickValues([...ticks.keys()]).tickFormat((v) => ticks.get(v)), y: Hh * 0.88 + 8 },
          { rule: [x(medDelay[0]), Hh * 0.1, Hh * 0.5] }, label(x(medDelay[0]) + 6 * k, topLabelY(), `median ${hours(medDelay[0])}`, "start", "won"),
          { rule: [x(medDelay[1]), Hh * 0.5, Hh * 0.88] }, label(x(medDelay[1]) + 6 * k, bottomLabelY(), `median ${hours(medDelay[1])}`, "start", "lost"),
        ]);
      },
    };
    function gapLayout(onlyClose) {
      const ratio = (d) => Math.log2(Math.max(d.words, 1) / Math.max(d.other, 1));
      const x = d3.scaleLinear().domain([-4, 4]).range([margin(), W - margin()]).clamp(true);
      const base = Hh * 0.78;
      stack(winners, (d) => x(ratio(d)), base, -1, Hh * 0.6);
      const byPair = new Map(winners.map((d) => [d.pair, d]));
      losers.forEach((d) => { const w = byPair.get(d.pair); d.tx = w.tx; d.ty = w.ty; d.ta = 0; d.tc = "plain"; });
      winners.forEach((d) => {
        d.tc = d.words === d.other ? "plain" : d.words > d.other ? "win" : "lose";
        d.ta = !onlyClose || isClose(d) ? 0.95 : 0.08;
      });
      const s = onlyClose ? closeShare : longerShare;
      const fmt = (v) => (v === 0 ? "same length" : v > 0 ? `winner ${2 ** v}× longer` : `winner ${2 ** -v}× shorter`);
      return [
        { axis: d3.axisBottom(x).tickValues([-2, 0, 2]).tickFormat(fmt), y: base + 10 },
        { rule: [x(0), Hh * 0.12, base] },
        label(x(0) + 10 * k, Hh * 0.16, `Longer reply won: ${pct(s)}`, "start", "won"),
        label(x(0) - 10 * k, Hh * 0.16, `Shorter reply won: ${pct(1 - s)}`, "end", "lost"),
      ];
    }

    function draw() {
      ctx.clearRect(0, 0, W, Hh);
      for (const d of dots) {
        if (d.a < 0.01) continue;
        ctx.globalAlpha = d.a;
        ctx.fillStyle = d.fill;
        ctx.beginPath(); ctx.arc(d.x, d.y, radius, 0, 2 * Math.PI); ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
    function drawNotes(notes, delay) {
      overlay.selectAll("*").interrupt().remove();
      const g = overlay.append("g").style("opacity", 0);
      notes.forEach((n) => {
        if (n.axis) {
          g.append("g").attr("class", "x-axis").attr("transform", `translate(0,${n.y})`).call(n.axis.tickSize(4 * k));
        } else if (n.rule) {
          const [x, y1, y2] = n.rule;
          g.append("line").attr("class", "ref").attr("x1", x).attr("x2", x).attr("y1", y1).attr("y2", y2);
        } else {
          g.append("text").attr("class", `anno ${n.cls}`).attr("x", n.x).attr("y", n.y).attr("text-anchor", n.anchor).text(n.text);
        }
      });
      g.transition().delay(delay).duration(H.reduceMotion ? 0 : 250).style("opacity", 1);
    }

    function goTo(index, animate = true) {
      current = index;
      if (!ctx) return; // not sized yet; resize() draws the current step once the view is visible
      const notes = layouts[steps[index].layout]();
      dots.forEach((d) => { d.fx = d.x; d.fy = d.y; d.fa = d.a; d.ic = d3.interpolateRgb(d.fill || colorOf(d.tc), colorOf(d.tc)); });
      if (timer) timer.stop();
      quadtree = null;
      const duration = animate && !H.reduceMotion ? 900 : 0, stagger = duration ? 300 : 0;
      drawNotes(notes, duration * 0.8);
      const finish = () => { quadtree = d3.quadtree(dots.filter((d) => d.a > 0.3), (d) => d.x, (d) => d.y); };
      if (!duration) {
        dots.forEach((d) => { d.x = d.tx; d.y = d.ty; d.a = d.ta; d.fill = colorOf(d.tc); });
        draw(); finish(); return;
      }
      timer = d3.timer((elapsed) => {
        let done = true;
        for (const d of dots) {
          const t = d3.easeCubicInOut(Math.max(0, Math.min(1, (elapsed - (d.order / dots.length) * stagger) / duration)));
          if (t < 1) done = false;
          d.x = d.fx + (d.tx - d.fx) * t; d.y = d.fy + (d.ty - d.fy) * t; d.a = d.fa + (d.ta - d.fa) * t; d.fill = d.ic(t);
        }
        draw();
        if (done) { timer.stop(); finish(); }
      });
    }

    function resize() {
      const box = graphic.node().getBoundingClientRect();
      W = box.width; Hh = box.height; size = [W, Hh];
      if (W < 1 || Hh < 1) return; // hidden (another view is open); redraw when it is shown again
      k = H.k(root);
      radius = Math.max(1.1, Math.min(2.4, Math.sqrt((W * Hh) / dots.length) / 3.4));
      ctx = H.sizeCanvas(canvas, W, Hh);
      overlay.attr("width", W).attr("height", Hh);
      goTo(current, false);
    }

    d3.select(canvas).on("pointermove", (event) => {
      if (!quadtree) return;
      const [px, py] = d3.pointer(event);
      const d = quadtree.find(px, py, 10);
      if (!d) { H.hideTip(); return; }
      const rect = canvas.getBoundingClientRect();
      H.showTip({ x: rect.left + d.x, y: rect.top + d.y }, d.win ? "Won a delta" : "Didn't win", [
        { value: `${H.int(d.words)} words`, label: `other reply: ${H.int(d.other)}`, color: d.win ? colors.win : colors.lose },
        { value: d.delay == null ? "n/a" : hours(d.delay), label: "after the post" },
      ]);
    }).on("pointerleave", H.hideTip);

    H.onTheme(() => { colors = H.palette(); goTo(current, false); });
    // The graphic's height follows its host, so redraw on height changes too (H.onResize only watches width).
    let size = [0, 0];
    new ResizeObserver(() => {
      const box = graphic.node().getBoundingClientRect();
      if (Math.abs(box.width - size[0]) > 1 || Math.abs(box.height - size[1]) > 1) resize();
    }).observe(graphic.node());

    if (opts.stepper) {
      graphic.style("height", `${Math.max(300, H.fit(root, 560))}px`);
      const counter = stepsCol.append("div").attr("class", "stepper-count");
      const caption = stepsCol.append("p");
      const show = (index) => {
        counter.text(`Step ${index + 1} of ${steps.length}`);
        caption.html(steps[index].text);
        if (index !== current) goTo(index);
      };
      root.__deckStep = {
        next: () => (current < steps.length - 1 ? (show(current + 1), true) : false),
        prev: () => (current > 0 ? (show(current - 1), true) : false),
      };
      show(0);
      resize();
      return;
    }

    const observer = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (!e.isIntersecting) return;
        const index = Number(e.target.dataset.index);
        if (!(index >= 0 && index < steps.length)) return;
        stepNodes.classed("active", (d, i) => i === index);
        if (index !== current) goTo(index);
      });
    }, { rootMargin: "-45% 0px -45% 0px" });
    stepNodes.each(function () { observer.observe(this); });
    resize();
  },
};
