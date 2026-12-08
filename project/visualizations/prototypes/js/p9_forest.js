// Comment trees: 140 discussions packed together (d3.pack), each drawn as its radial reply tree (d3.tree).
// Blue paths run from the post to a comment that won a delta. Clicking a discussion zooms in
// (d3.interpolateZoom) and shows the exchange along that path. Canvas draws the ~10k comments.
// opts.explore: map only, for the closing Questions slide. The side panel keeps the key and the way into a
// discussion, but drops the charts and figures about when and how deltas are won.
PROTOS.forest = {
  init(root, opts = {}) {
    const explore = Boolean(opts.explore);
    const F = PROTO_DATA.forest;
    const threads = F.threads.map(prepare);
    const ROLE = ["Another commenter", "OP", "Challenger"];

    // Unit-radius radial layout for one discussion; the post sits at the center.
    function prepare(t, id) {
      const items = [{ id: "post" }, ...t.nodes.map((n, i) => ({ id: String(i), parent: n[0] === -1 ? "post" : String(n[0]), i }))];
      const tree = d3.stratify().id((d) => d.id).parentId((d) => d.parent)(items);
      d3.tree().size([2 * Math.PI, 1]).separation((a, b) => (a.parent === b.parent ? 1 : 2) / a.depth)(tree);
      const nodes = t.nodes.map(([p, role, flag, minutes, snippet], i) => ({ i, p, role, flag, minutes, snippet }));
      tree.each((d) => {
        if (d.data.i === undefined) return;
        const n = nodes[d.data.i], angle = d.x - Math.PI / 2;
        n.ux = d.y * Math.cos(angle); n.uy = d.y * Math.sin(angle);
      });
      d3.sort(nodes, (n) => n.minutes).forEach((n, k) => { n.rank = (k + 1) / nodes.length; });
      const pathOf = new Map();
      t.paths.forEach((path, j) => path.forEach((i) => { if (!pathOf.has(i)) pathOf.set(i, j); }));
      return { id, title: t.title.replace(/^CMV:?\s*/i, ""), post: t.post, nodes, paths: t.paths, texts: t.texts, pathOf, n: nodes.length };
    }

    root.innerHTML = "";
    const R = d3.select(root);
    // In a slide (H.fit is set) the canvas is a square as tall as the slide, and the side panel takes the rest.
    const inSlide = Number.isFinite(H.fit(root));
    const layout = R.append("div").attr("class", inSlide ? "forest-layout in-slide" : "forest-layout");
    const stage = layout.append("div").attr("class", "forest-stage");
    const canvas = stage.append("canvas").node();
    const side = layout.append("div").attr("class", "forest-side");
    const treesSource = `Trees: ${threads.length} discussions with at least one delta, sampled at random from ${H.int(F.pool)} in the training period. `;
    const chartsSource = `Charts: all ${H.int(F.posts)} posts and ${H.int(F.deltas)} deltas in the training period. A chain is a top-level reply and everything below it. `;
    R.append("p").attr("class", "source").text(
      treesSource + (explore ? "" : chartsSource) + "Usernames are left out; \"Challenger\" is whoever wrote the chain's first comment.");

    // ---------------------------------------------------------------- side panel: overview
    const overview = side.append("div").attr("class", "forest-panel");
    const key = overview.append("div").attr("class", "key-list forest-key");
    key.append("span").html('<i class="kdot" style="background:var(--ink)"></i>The OP\'s comments');
    key.append("span").html('<i class="kdot" style="background:var(--plain)"></i>Other comments');
    key.append("span").html('<i class="kdot" style="background:var(--win)"></i>Won a delta');
    key.append("span").html('<i class="kline"></i>Path from the post');

    let whenChart = null, rateChart = null;
    if (explore) {
      overview.append("p").attr("class", "readout").text(
        `Each circle is one discussion, ${threads.length} in all. Click one to zoom in and read the exchange that won a delta.`);
    } else {
      overview.append("h4").text("When the delta was won");
      overview.append("p").attr("class", "chart-note").text("How many times the OP had already replied in that chain");
      whenChart = overview.append("svg").attr("class", "forest-bars");
      overview.append("h4").text("Chance a chain ends in a delta");
      overview.append("p").attr("class", "chart-note").text("By how many times the OP replies in it, not counting the award");
      rateChart = overview.append("svg").attr("class", "forest-rate");
      const who = overview.append("p").attr("class", "readout");
      who.append("span").text("The person who started the chain won ");
      who.append("b").text(H.pct(F.starter_won / F.deltas, 0));
      who.append("span").text(" of deltas. Someone who joined later won the rest.");
    }
    overview.append("button").attr("type", "button").attr("class", "btn secondary").text("Open a random discussion")
      .on("click", () => focusOn(threads[Math.floor(Math.random() * threads.length)]));
    overview.append("p").attr("class", "chart-note").text("Or click any discussion on the left.");

    // ---------------------------------------------------------------- side panel: one discussion
    const detail = side.append("div").attr("class", "forest-panel").attr("hidden", "");
    detail.append("button").attr("type", "button").attr("class", "btn secondary").text("Back to all discussions").on("click", () => focusOn(null));
    const detailTitle = detail.append("h3").attr("class", "panel-title");
    const detailMeta = detail.append("p").attr("class", "readout");
    const pathSeg = detail.append("div").attr("class", "seg").attr("role", "group").attr("aria-label", "Delta to show");
    const transcript = detail.append("div").attr("class", "scroll-box transcript");

    // ---------------------------------------------------------------- state and layout
    let W = 0, Hs = 0, ctx = null, colors = H.palette();
    let view = { k: 1, x: 0, y: 0 }, focus = null, pathIndex = 0, hover = null, hoverNode = null, grow = 0, quadtree = null;
    let zoomTimer = null, drawPending = false;
    const requestDraw = () => {
      if (drawPending) return;
      drawPending = true;
      requestAnimationFrame(() => { drawPending = false; draw(); });
    };
    const radiusOf = (t) => t.r * 0.94;
    const worldXY = (t, n) => [t.cx + n.ux * radiusOf(t), t.cy + n.uy * radiusOf(t)];
    const targetView = (t) => {
      if (!t) return { k: 1, x: 0, y: 0 };
      const k = Math.min(W, Hs) / (2 * t.r * 1.06);
      return { k, x: W / 2 - t.cx * k, y: Hs / 2 - t.cy * k };
    };

    function resize() {
      if (H.widthOf(root) < 1) return; // hidden; redraw once shown
      if (inSlide) {
        W = Hs = Math.floor(Math.max(240, Math.min(H.fit(root) - 6, H.innerWidth(root) * 0.5)));
        stage.style("width", `${W}px`);
      } else {
        W = stage.node().getBoundingClientRect().width; Hs = Math.round(Math.min(W, 760));
      }
      ctx = H.sizeCanvas(canvas, W, Hs);
      const packed = d3.pack().size([W, Hs]).padding(Math.max(2, W / 260))(d3.hierarchy({ children: threads }).sum((d) => d.n || 0));
      packed.leaves().forEach((leaf) => { Object.assign(leaf.data, { cx: leaf.x, cy: leaf.y, r: leaf.r }); });
      if (zoomTimer) zoomTimer.stop();
      view = targetView(focus);
      buildQuadtree();
      drawCharts();
      requestDraw();
    }

    // ---------------------------------------------------------------- drawing
    function draw() {
      if (!ctx) return;
      const { k, x: tx, y: ty } = view;
      const zoom = k, sx = (wx) => wx * k + tx, sy = (wy) => wy * k + ty;
      ctx.clearRect(0, 0, W, Hs);
      const plain = new Path2D(), opDots = new Path2D(), wins = new Path2D(), links = new Path2D();
      const paths = new Path2D(), chosen = new Path2D();
      for (const t of threads) {
        const cx = sx(t.cx), cy = sy(t.cy), r = radiusOf(t) * k;
        if (cx + r < 0 || cx - r > W || cy + r < 0 || cy - r > Hs) continue;
        const dotR = Math.max(0.7, Math.min(5, (r / Math.sqrt(t.n)) * 0.17));
        const pos = (n) => [cx + n.ux * r, cy + n.uy * r];
        for (const n of t.nodes) {
          if (n.rank > grow) continue;
          const [x, y] = pos(n), [px, py] = n.p === -1 ? [cx, cy] : pos(t.nodes[n.p]);
          links.moveTo(px, py); links.lineTo(x, y);
          const target = n.flag === 1 ? wins : n.role === 1 ? opDots : plain;
          const rr = n.flag === 1 ? dotR * 1.9 : dotR;
          target.moveTo(x + rr, y); target.arc(x, y, rr, 0, 2 * Math.PI);
        }
        t.paths.forEach((path, j) => {
          const into = t === focus && j === pathIndex ? chosen : paths;
          let [px, py] = [cx, cy];
          for (const i of path) {
            const n = t.nodes[i];
            if (n.rank > grow) break;
            const [x, y] = pos(n);
            into.moveTo(px, py); into.lineTo(x, y);
            [px, py] = [x, y];
          }
        });
        opDots.moveTo(cx + dotR * 2.2, cy); opDots.arc(cx, cy, dotR * 2.2, 0, 2 * Math.PI);
      }
      const z = Math.sqrt(zoom);
      ctx.lineCap = "round";
      ctx.strokeStyle = colors.axis; ctx.lineWidth = Math.min(1.4, 0.45 * z); ctx.stroke(links);
      ctx.strokeStyle = colors.win; ctx.lineWidth = Math.min(3, 1.3 * z); ctx.stroke(paths);
      ctx.lineWidth = Math.min(5, 2.4 * z); ctx.stroke(chosen);
      ctx.fillStyle = colors.plain; ctx.fill(plain);
      ctx.fillStyle = colors.ink; ctx.fill(opDots);
      ctx.fillStyle = colors.win; ctx.fill(wins);
      if (hover && !focus) {
        ctx.strokeStyle = colors.ink2; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(sx(hover.cx), sy(hover.cy), hover.r * k, 0, 2 * Math.PI); ctx.stroke();
      }
      if (hoverNode && focus) {
        const [wx, wy] = worldXY(focus, hoverNode);
        ctx.strokeStyle = colors.ink; ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(sx(wx), sy(wy), 8, 0, 2 * Math.PI); ctx.stroke();
      }
    }

    // ---------------------------------------------------------------- side charts
    function drawCharts() {
      if (!whenChart) return; // explore mode has no charts
      const w = H.innerWidth(side.node()), k = H.k(root);
      const labels = ["Not yet", "Once", "Twice", "Three or more times"];
      const shares = F.op_before.map((v) => v / F.deltas);
      const rowH = 26 * k, labelW = 132 * k;
      whenChart.attr("width", w).attr("height", labels.length * rowH);
      const x = d3.scaleLinear().domain([0, 1]).range([labelW, w - 40 * k]);
      const row = whenChart.selectAll("g.brow").data(labels).join((enter) => {
        const g = enter.append("g").attr("class", "brow");
        g.append("text").attr("class", "blabel").attr("dy", "0.35em");
        g.append("rect").attr("class", "bfill").attr("rx", 2);
        g.append("text").attr("class", "bval").attr("dy", "0.35em");
        return g;
      }).attr("transform", (d, i) => `translate(0,${i * rowH + rowH / 2})`);
      row.select(".blabel").attr("x", 0).text((d) => d);
      row.select(".bfill").attr("height", 12 * k).attr("y", -6 * k).attr("x", labelW).attr("width", (d, i) => Math.max(1, x(shares[i]) - labelW));
      row.select(".bval").attr("x", (d, i) => x(shares[i]) + 6 * k).text((d, i) => H.pct(shares[i], 0));

      const h = Math.round((inSlide ? 110 : 150) * k), m = { l: 34 * k, r: 12 * k, t: 16 * k, b: 34 * k };
      rateChart.attr("width", w).attr("height", h);
      const rates = F.chains.map((c) => ({ ...c, p: c.with_delta / c.chains, label: c.op_replies === 5 ? "5+" : String(c.op_replies) }));
      const xs = d3.scalePoint().domain(rates.map((d) => d.label)).range([m.l + 8 * k, w - m.r - 8 * k]);
      const ys = d3.scaleLinear().domain([0, Math.max(0.08, d3.max(rates, (d) => d.p))]).nice(4).range([h - m.b, m.t]);
      rateChart.selectAll("g.grid").data([0]).join("g").attr("class", "grid").attr("transform", `translate(${m.l},0)`)
        .call(d3.axisLeft(ys).ticks(inSlide ? 2 : 4).tickFormat(d3.format(".0%")).tickSize(-(w - m.l - m.r)));
      rateChart.selectAll("g.x-axis").data([0]).join("g").attr("class", "x-axis").attr("transform", `translate(0,${h - m.b})`)
        .call(d3.axisBottom(xs).tickSize(0).tickPadding(8 * k));
      rateChart.selectAll("text.unit").data([0]).join("text").attr("class", "unit").attr("x", (m.l + w - m.r) / 2).attr("y", h - 2 * k)
        .attr("text-anchor", "middle").text("OP replies in the chain");
      rateChart.selectAll("path.rline").data([rates]).join("path").attr("class", "rline")
        .attr("d", d3.line().x((d) => xs(d.label)).y((d) => ys(d.p)));
      rateChart.selectAll("circle.rdot").data(rates).join("circle").attr("class", "rdot").attr("r", 4.5 * k)
        .attr("cx", (d) => xs(d.label)).attr("cy", (d) => ys(d.p))
        .on("pointerenter", function (event, d) {
          H.showTip(this, `${d.label} OP ${d.label === "1" ? "reply" : "replies"}`, [
            { value: H.pct(d.p, 1), label: "of chains ended in a delta" }, { value: H.int(d.chains), label: "chains" }]);
        })
        .on("pointerleave", H.hideTip);
      const ends = [rates[0], d3.greatest(rates, (d) => d.p)];
      rateChart.selectAll("text.rval").data(ends).join("text").attr("class", "rval")
        // The first point sits next to the y axis, so its label starts right of the dot instead of over the tick labels.
        .attr("x", (d, i) => xs(d.label) + (i === 0 ? 8 * k : 0)).attr("y", (d) => ys(d.p) - 10 * k)
        .attr("text-anchor", (d, i) => (i === 0 ? "start" : "middle")).text((d) => H.pct(d.p, 1));
    }

    // ---------------------------------------------------------------- one discussion
    function showTranscript() {
      const t = focus, path = t.paths[pathIndex];
      transcript.selectAll("*").remove();
      const post = transcript.append("div").attr("class", "msg op");
      post.append("div").attr("class", "who").text("OP · the post");
      post.append("p").append("b").text(t.title);
      if (t.post) paragraphs(post, t.post);
      path.forEach((i) => {
        const n = t.nodes[i];
        const cls = n.flag === 1 ? "won" : n.role === 1 ? "op" : "";
        const msg = transcript.append("div").attr("class", `msg ${cls}`);
        msg.append("div").attr("class", "who").text(n.flag === 1 ? `${ROLE[n.role]} · won a delta` : n.flag === 2 ? "OP · awards the delta" : ROLE[n.role]);
        paragraphs(msg, t.texts[i] || n.snippet);
      });
      H.scrollHint(transcript.node());
    }
    function paragraphs(sel, text) {
      text.split(/\n\s*\n/).map((s) => s.trim()).filter(Boolean).slice(0, 8).forEach((s) => sel.append("p").text(s));
    }
    function showDetail() {
      detailTitle.text(focus.title);
      const deltas = focus.paths.length;
      detailMeta.text(`${H.int(focus.n)} comments, ${deltas} ${deltas === 1 ? "delta" : "deltas"}. The highlighted path leads to the comment that won.`);
      pathSeg.attr("hidden", deltas > 1 ? null : "");
      pathSeg.selectAll("button").data(focus.paths.map((p, j) => j)).join("button").attr("type", "button")
        .text((j) => `Delta ${j + 1}`).attr("aria-pressed", (j) => String(j === pathIndex))
        .on("click", (event, j) => choosePath(j));
      showTranscript();
    }
    function choosePath(j) {
      pathIndex = j;
      pathSeg.selectAll("button").attr("aria-pressed", (b) => String(b === pathIndex));
      showTranscript();
      requestDraw();
    }

    function focusOn(t) {
      focus = t; pathIndex = 0; hover = null; hoverNode = null; H.hideTip();
      overview.attr("hidden", t ? "" : null);
      detail.attr("hidden", t ? null : "");
      if (t) showDetail();
      buildQuadtree();
      const target = targetView(t);
      const asCenter = (v) => [(W / 2 - v.x) / v.k, (Hs / 2 - v.y) / v.k, W / v.k];
      const interp = d3.interpolateZoom(asCenter(view), asCenter(target));
      if (zoomTimer) zoomTimer.stop();
      const duration = H.reduceMotion ? 0 : Math.min(1100, Math.max(500, interp.duration * 0.5));
      if (!duration) { view = target; requestDraw(); return; }
      zoomTimer = d3.timer((elapsed) => {
        const s = d3.easeCubicInOut(Math.min(1, elapsed / duration));
        const [ux, uy, uw] = interp(s), k = W / uw;
        view = { k, x: W / 2 - ux * k, y: Hs / 2 - uy * k };
        draw();
        if (s >= 1) zoomTimer.stop();
      });
    }
    function buildQuadtree() {
      quadtree = focus ? d3.quadtree(focus.nodes, (n) => worldXY(focus, n)[0], (n) => worldXY(focus, n)[1]) : null;
    }

    // ---------------------------------------------------------------- pointer
    const toWorld = (px, py) => [(px - view.x) / view.k, (py - view.y) / view.k];
    const threadAt = (wx, wy) => threads.find((t) => Math.hypot(wx - t.cx, wy - t.cy) <= t.r);
    d3.select(canvas).on("pointermove", (event) => {
      const [px, py] = d3.pointer(event), [wx, wy] = toWorld(px, py);
      const rect = canvas.getBoundingClientRect();
      if (!focus) {
        const t = threadAt(wx, wy);
        if (t !== hover) { hover = t || null; requestDraw(); }
        canvas.style.cursor = t ? "pointer" : "default";
        if (!t) { H.hideTip(); return; }
        H.showTip({ x: rect.left + t.cx * view.k + view.x, y: rect.top + (t.cy - t.r) * view.k + view.y }, t.title, [
          { value: H.int(t.n), label: "comments" },
          { value: String(t.paths.length), label: t.paths.length === 1 ? "delta" : "deltas", color: colors.win }]);
        return;
      }
      const n = quadtree.find(wx, wy, 12 / view.k);
      if (n !== hoverNode) { hoverNode = n || null; requestDraw(); }
      canvas.style.cursor = n && focus.pathOf.has(n.i) ? "pointer" : "default";
      if (!n) { H.hideTip(); return; }
      const [nx, ny] = worldXY(focus, n);
      const label = n.flag === 1 ? `${ROLE[n.role]} · won a delta` : n.flag === 2 ? "OP · awards the delta" : ROLE[n.role];
      const hours = n.minutes < 60 ? `${n.minutes} min` : `${(n.minutes / 60).toFixed(1)} h`;
      H.showTip({ x: rect.left + nx * view.k + view.x, y: rect.top + ny * view.k + view.y }, label, [
        { value: hours, label: "after the post" }, { value: n.snippet ? `"${n.snippet}…"` : "(empty)", label: "" }]);
    }).on("pointerleave", () => { hover = null; hoverNode = null; H.hideTip(); requestDraw(); })
      .on("click", (event) => {
        const [wx, wy] = toWorld(...d3.pointer(event));
        if (!focus) { const t = threadAt(wx, wy); if (t) focusOn(t); return; }
        const n = quadtree.find(wx, wy, 12 / view.k);
        if (n && focus.pathOf.has(n.i)) { choosePath(focus.pathOf.get(n.i)); return; }
        if (Math.hypot(wx - focus.cx, wy - focus.cy) > focus.r) focusOn(null);
      });
    d3.select(window).on("keydown.forest", (event) => { if (event.key === "Escape" && focus && root.offsetParent) focusOn(null); });

    // Grow every tree in time order once, then stay still.
    function growIn() {
      if (H.reduceMotion) { grow = 1; requestDraw(); return; }
      const timer = d3.timer((elapsed) => {
        grow = d3.easeCubicOut(Math.min(1, elapsed / 2600));
        draw();
        if (grow >= 1) timer.stop();
      });
    }

    H.onTheme(() => { colors = H.palette(); requestDraw(); });
    H.onResize(root, resize);
    resize();
    growIn();
  },
};
