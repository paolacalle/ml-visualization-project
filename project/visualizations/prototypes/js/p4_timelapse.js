// Thread growth: a real discussion grows as a radial tree (d3.stratify + d3.tree) on a log time scale.
// When the author awards a delta, a line traces from the winning comment back to the post.
// In a slide (H.fit is set) the tree takes the full height on the left and the controls stack on the right.
PROTOS.timelapse = {
  init(root) {
    const threads = PROTO_DATA.threads.threads;
    const inSlide = Number.isFinite(H.fit(root));
    root.innerHTML = "";
    const R = d3.select(root);

    const layout = R.append("div").attr("class", inSlide ? "tl-layout in-slide" : "tl-layout");
    const treeBox = layout.append("div").attr("class", "tl-tree");
    const svg = treeBox.append("svg").attr("role", "img").attr("aria-label", "Reply tree");
    const side = layout.append("div").attr("class", "tl-side");
    // In the gallery the picker and Play button sit above the tree; in a slide they head the right-hand column.
    const top = inSlide ? side : R.insert("div", ".tl-layout").attr("class", "tl-top");
    const threadPick = H.picker(top, { label: "Choose a discussion", items: threads,
      text: (d) => d.title.replace(/^CMV:?\s*/i, ""), meta: (d) => `${H.int(d.n)} comments`,
      onChange: () => { stop(); build(); } });
    // In a slide the picker cuts titles short to fit two columns, so the chosen discussion's full title goes under it.
    const fullTitle = inSlide ? side.append("p").attr("class", "tl-title") : null;
    const controls = top.append("div").attr("class", "controls");
    const play = controls.append("button").attr("type", "button").attr("class", "btn").text("Play");
    const clock = controls.append("span").attr("class", "readout");
    const stats = side.append("dl").attr("class", "stats");
    side.append("div").attr("class", "key-list tl-key").html(
      '<span><i class="key" style="background:var(--ink)"></i>Post author</span>' +
      '<span><i class="key" style="background:var(--plain)"></i>Other commenters</span>' +
      '<span><i class="key" style="background:var(--win)"></i>Won a delta</span>');
    const timeline = inSlide ? side : R;
    const growth = timeline.append("svg").attr("class", "growth");
    const scrub = timeline.append("input").attr("type", "range").attr("class", "scrub").attr("id", "tl-scrub")
      .attr("min", 0).attr("max", 1000).attr("value", 0).attr("aria-label", "Time since the post");
    R.append("p").attr("class", "source").text("Time runs on a log scale, so the first hour gets about as much playback as the rest of the first day. Hover a comment to read its first line.");

    let thread, rootNode, maxT, u = 0, timer = null, x = null, dotR = 3.2, k = 1;
    // Playback runs on a log time scale from logLo to logHi (log1p of minutes since the post). logLo sits just before
    // the first comment, so the tree starts growing almost at once instead of showing a lone post for several seconds.
    let logLo = 0, logHi = 1;
    const FIRST_COMMENT_AT = 0.03;
    const minutesAt = (v) => Math.expm1(logLo + v * (logHi - logLo));
    const uAt = (minutes) => (Math.log1p(minutes) - logLo) / (logHi - logLo);
    const radialLink = d3.linkRadial().angle((n) => n.x).radius((n) => n.y);
    const fmtTime = (m) => (m < 60 ? `${Math.round(m)} min` : m < 1440 ? `${Math.floor(m / 60)} h ${Math.round(m % 60)} min` : `${(m / 1440).toFixed(m < 14400 ? 1 : 0)} days`);
    const nodeR = (n, now) => (n.id === "post" ? 7 * k : n.data.d != null && n.data.d <= now ? dotR * 1.6 : dotR);

    function build() {
      thread = threads[threadPick.get()];
      if (fullTitle) {
        const title = thread.title.replace(/^CMV:?\s*/i, "").replace(/\s*\bCMV\.?$/i, "");
        fullTitle.html("").append("span").attr("class", "tl-title-label").text("Original post");
        fullTitle.append("span").text(`“${title}”`);
      }
      const rows = [{ id: "post", parent: null, t: 0, op: 1, d: null, s: thread.title }]
        .concat(thread.nodes.map((n, i) => ({ ...n, id: String(i), parent: n.p < 0 ? "post" : String(n.p) })));
      rootNode = d3.stratify().id((d) => d.id).parentId((d) => d.parent)(rows);
      maxT = d3.max(thread.nodes, (n) => Math.max(n.t, n.d ?? 0)) + 1;
      logHi = Math.log1p(maxT);
      const logFirst = Math.log1p(d3.min(thread.nodes, (n) => n.t));
      // Chosen so that uAt(first comment) = FIRST_COMMENT_AT.
      logLo = Math.max(0, (logFirst - FIRST_COMMENT_AT * logHi) / (1 - FIRST_COMMENT_AT));
      render();
      setU(0);
    }

    function treeSize() {
      if (!inSlide) return Math.min(H.widthOf(treeBox.node()), 620);
      // Square tree as tall as the slide allows, leaving at least 45% of the width for the right-hand column.
      return Math.floor(Math.max(240, Math.min(H.fit(root) - 6, H.innerWidth(root) * 0.55)));
    }

    // Radial layout with evenly spaced rings. Separation is divided by each ring's radius, so neighbors get similar
    // arc lengths on every ring. Direct replies that got no replies of their own are left out of the tree layout:
    // packed side by side on the short first ring they would take up a large slice of the circle and push every
    // branch to one side. The branches are laid out around the whole circle first, and those replies then fill the
    // widest gaps on the first ring. If the first ring is still crowded, it moves out a little at a time (never past
    // 1.6x the even spacing). The dot radius stays under 40% of the closest distance, leaving a gap between all dots.
    function layoutAt(radius, share) {
      const depth = rootNode.height, inner = depth > 1 ? radius * share : radius;
      const ring = (d) => (d === 0 ? 0 : inner + ((d - 1) * (radius - inner)) / Math.max(1, depth - 1));
      const separation = (a, b) => (a.parent === b.parent ? 1 : 2) / ring(a.depth);
      const replies = rootNode.children;
      const branches = replies.filter((n) => n.children), loners = replies.filter((n) => !n.children);
      if (branches.length) {
        rootNode.children = branches;
        d3.tree().nodeSize([1, 1]).separation(separation)(rootNode);
        rootNode.children = replies;
        // d3.tree().size() would close the circle with a gap set only by the leftmost and rightmost nodes, which can
        // put the first and last comments of a ring almost on top of each other. Instead, size the circle so that on
        // every ring the last comment is at least a normal separation away from the first.
        const placed = rootNode.descendants().filter((n) => n.depth > 0 && (n.depth > 1 || n.children));
        let span = 0;
        for (const nodes of d3.group(placed, (n) => n.depth).values()) {
          const first = d3.least(nodes, (n) => n.x), last = d3.greatest(nodes, (n) => n.x);
          span = Math.max(span, last.x - first.x + separation(first, last));
        }
        const start = d3.min(placed, (n) => n.x);
        for (const n of placed) n.x = ((n.x - start) / span) * 2 * Math.PI;
      }
      placeInGaps(loners, branches.map((n) => n.x));
      rootNode.x = 0;
      rootNode.each((n) => { n.y = ring(n.depth); });
      return closestPair();
    }
    // Spread nodes around the circle between fixed angles: each node goes to the gap where it leaves the most room,
    // then every gap's nodes are spaced evenly inside it.
    function placeInGaps(nodes, fixedAngles) {
      if (!nodes.length) return;
      const fixed = d3.sort(fixedAngles);
      if (!fixed.length) { nodes.forEach((n, i) => { n.x = (i / nodes.length) * 2 * Math.PI; }); return; }
      const gaps = fixed.map((a, i) => ({ from: a, size: (i + 1 < fixed.length ? fixed[i + 1] : fixed[0] + 2 * Math.PI) - a, count: 0 }));
      for (let i = 0; i < nodes.length; i++) d3.greatest(gaps, (g) => g.size / (g.count + 1)).count++;
      let next = 0;
      for (const gap of gaps) {
        for (let j = 1; j <= gap.count; j++) nodes[next++].x = (gap.from + (gap.size * j) / (gap.count + 1)) % (2 * Math.PI);
      }
    }
    function closestPair() {
      const pts = rootNode.descendants().map((n) => d3.pointRadial(n.x, n.y));
      let closest = Infinity;
      for (let i = 1; i < pts.length; i++) {
        for (let j = i + 1; j < pts.length; j++) closest = Math.min(closest, Math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]));
      }
      return closest;
    }
    function layoutTree(radius) {
      const depth = rootNode.height, even = depth > 1 ? 1 / depth : 1;
      const wanted = (3.4 * k) / 0.4; // closest distance that fits dots of radius 3.4k with a gap
      const shares = d3.range(even, even * 1.6 + 1e-9, 0.01);
      // The first share that fits readable dots is the most even spacing that works; otherwise take the roomiest.
      const share = shares.find((s) => layoutAt(radius, s) >= wanted) ?? d3.greatest(shares, (s) => layoutAt(radius, s));
      dotR = Math.max(1.5, Math.min(4.6 * k, layoutAt(radius, share) * 0.4));
    }

    function render() {
      k = H.k(root);
      const size = treeSize(), radius = size / 2 - 8 * k;
      if (inSlide) treeBox.style("width", `${size}px`);
      layoutTree(radius);
      svg.attr("width", size).attr("height", size).attr("viewBox", `${-size / 2} ${-size / 2} ${size} ${size}`).selectAll("*").remove();
      svg.append("g").selectAll("path").data(rootNode.links()).join("path").attr("class", "tl-link")
        .attr("stroke-width", Math.min(1.5, k)).attr("d", radialLink);
      svg.append("g").attr("class", "trails");
      svg.append("g").selectAll("circle").data(rootNode.descendants()).join("circle")
        .attr("class", (n) => (n.id === "post" ? "tl-node post" : n.data.op ? "tl-node op" : "tl-node"))
        .attr("transform", (n) => `translate(${d3.pointRadial(n.x, n.y)})`).attr("r", (n) => nodeR(n, 0))
        .on("pointerenter", function (event, n) {
          if (n.id !== "post" && n.data.t > minutesAt(u)) return;
          H.showTip(this, n.id === "post" ? "Original post" : n.data.op ? "Post author" : "Comment",
            [{ value: n.id === "post" ? "" : fmtTime(n.data.t), label: n.id === "post" ? n.data.s : n.data.s || "(no text)" }]);
        }).on("pointerleave", H.hideTip);
      drawGrowth();
    }

    function drawGrowth() {
      const w = H.innerWidth(growth.node().parentNode), h = Math.round((inSlide ? 64 : 76) * k);
      const m = { l: 4, r: 4 + 14 * k, t: 18 * k, b: 22 * k };
      growth.attr("width", w).attr("height", h).selectAll("*").remove();
      x = d3.scaleLinear().domain([0, 1]).range([m.l, w - m.r]);
      const times = d3.sort(thread.nodes.map((n) => n.t));
      const steps = d3.range(0, 1.0001, 0.005).map((v) => ({ v, n: d3.bisectRight(times, minutesAt(v)) }));
      const y = d3.scaleLinear().domain([0, times.length]).range([h - m.b, m.t]);
      growth.append("path").attr("class", "growth-area").datum(steps).attr("d", d3.area().x((d) => x(d.v)).y0(h - m.b).y1((d) => y(d.n)));
      const marks = [[10, "10 min"], [60, "1 hour"], [1440, "1 day"], [10080, "1 week"]].filter(([t]) => uAt(t) > 0.04 && t < maxT);
      growth.append("g").attr("class", "x-axis").attr("transform", `translate(0,${h - m.b})`)
        .call(d3.axisBottom(x).tickValues(marks.map(([t]) => uAt(t))).tickFormat((v, i) => marks[i][1]).tickSize(4 * k));
      growth.selectAll("text.dmark").data(thread.nodes.filter((n) => n.d != null)).join("text").attr("class", "dmark")
        .attr("x", (n) => x(uAt(n.d))).attr("y", m.t - 4 * k).attr("text-anchor", "middle").text("∆");
      // Top-left of the plot: the curve is still flat at the bottom there (time is on a log scale), so the two never meet.
      growth.append("text").attr("class", "growth-label").attr("x", m.l).attr("y", m.t + 12 * k).text("comments so far");
      growth.append("line").attr("class", "playhead").attr("y1", m.t).attr("y2", h - m.b);
      growth.on("pointerdown pointermove", (event) => {
        if (event.type === "pointermove" && event.buttons !== 1) return;
        stop(); setU(Math.max(0, Math.min(1, x.invert(d3.pointer(event)[0]))));
      });
    }

    function setU(value) {
      u = value;
      const now = minutesAt(u);
      scrub.property("value", Math.round(u * 1000));
      clock.text(u === 0 ? "" : `${fmtTime(now)} after the post`);
      svg.selectAll(".tl-node").classed("shown", (n) => n.id === "post" || n.data.t <= now)
        .classed("delta", (n) => n.data.d != null && n.data.d <= now)
        .attr("r", (n) => nodeR(n, now));
      svg.selectAll(".tl-link").classed("shown", (l) => l.target.data.t <= now);
      const awarded = rootNode.descendants().filter((n) => n.data.d != null && n.data.d <= now);
      const trails = svg.select(".trails").selectAll("path").data(awarded, (n) => n.id);
      trails.exit().remove();
      // Follow the tree's own curved links from the winning comment back to the post. Each link is drawn child to
      // parent (the same curve as the parent-to-child link, reversed), so the trail animates toward the post.
      trails.enter().append("path").attr("class", "trail").attr("stroke-width", 2.5 * k)
        .attr("d", (n) => n.ancestors().slice(0, -1).map((a) => radialLink({ source: a, target: a.parent })).join(""))
        .each(function () {
          const len = this.getTotalLength();
          d3.select(this).attr("stroke-dasharray", `${len} ${len}`).attr("stroke-dashoffset", len)
            .transition().duration(H.reduceMotion ? 0 : 800).ease(d3.easeCubicOut).attr("stroke-dashoffset", 0);
        });
      growth.select(".playhead").attr("x1", x(u)).attr("x2", x(u));
      const shown = thread.nodes.filter((n) => n.t <= now);
      stats.selectAll("div").data([["Comments", shown.length], ["Replies by the post author", shown.filter((n) => n.op).length], ["Deltas awarded", awarded.length]])
        .join((enter) => { const d = enter.append("div"); d.append("dt"); d.append("dd"); return d; })
        .call((d) => { d.select("dt").text((r) => r[0]); d.select("dd").text((r) => H.int(r[1])); });
    }

    function stop() { if (timer) { timer.stop(); timer = null; } play.text("Play"); }
    function start() {
      if (u >= 1) setU(0);
      const startU = u, duration = 24000 * (1 - startU);
      play.text("Pause");
      timer = d3.timer((elapsed) => {
        const next = Math.min(1, startU + (elapsed / duration) * (1 - startU));
        setU(next);
        if (next >= 1) stop();
      });
    }
    play.on("click", () => (timer ? stop() : start()));
    scrub.on("input", function () { stop(); setU(+this.value / 1000); });
    H.onResize(root, () => { render(); setU(u); });
    build();
  },
};
