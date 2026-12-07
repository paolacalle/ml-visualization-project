// One day: every comment posted on one real day flies into the post it answers; posts grow with recent
// activity and flash when the author awards a delta. D3 drives the clock (d3.timer),
// scales, the timeline histogram, seeking and hover lookup (d3.quadtree); canvas draws the field.
PROTOS.day = {
  init(root) {
    const D = PROTO_DATA.day;
    const DAY = 86400, TAU = 5400;
    const order = d3.sort(d3.range(D.posts.length), (i) => D.posts[i].t);
    const posts = D.posts.map((p, i) => ({ ...p, i, glow: 0, count: 0, flash: 0 }));
    order.forEach((i, rank) => { posts[i].rank = rank; });
    const comments = D.events.map(([t, post, op]) => ({ t, post, op }));
    const deltas = D.deltas.map(([t, post]) => ({ t, post }));

    root.innerHTML = "";
    const R = d3.select(root);
    const controls = R.append("div").attr("class", "controls");
    const play = controls.append("button").attr("type", "button").attr("class", "btn").text("Play");
    const clock = controls.append("span").attr("class", "readout");
    const feed = R.append("div").attr("class", "feed").attr("aria-live", "polite");

    const field = R.append("div").attr("class", "day-field");
    const canvas = field.append("canvas").node();
    const timeline = R.append("svg").attr("class", "day-timeline");
    R.append("p").attr("class", "source").text(
      `${H.int(comments.length)} comments on ${H.int(posts.length)} posts, and ${H.int(deltas.length)} deltas, over 24 hours (UTC). ` +
      "Older posts sit in the center; new posts appear farther out as they are created. A ring marks a reply from the post's author. The day plays in one minute.");

    let W = 0, Hh = 0, ctx, colors = H.palette(), now = 0, secondsPerDay = 60, timer = null, last = 0;
    let particles = [], rings = [], bursts = [], cursor = 0, deltaCursor = 0, quadtree = null;

    function placePosts() {
      const cx = W / 2, cy = Hh / 2, R0 = Math.min(W, Hh) * 0.46;
      const spacing = R0 / Math.sqrt(posts.length), golden = Math.PI * (3 - Math.sqrt(5));
      posts.forEach((p) => {
        const r = spacing * Math.sqrt(p.rank + 0.5), a = p.rank * golden;
        p.x = cx + r * Math.cos(a); p.y = cy + r * Math.sin(a);
      });
      quadtree = d3.quadtree(posts, (p) => p.x, (p) => p.y);
    }
    function seek(t) {
      now = Math.max(0, Math.min(DAY, t));
      particles = []; rings = []; bursts = [];
      posts.forEach((p) => { p.glow = 0; p.count = 0; p.flash = 0; });
      cursor = d3.bisectRight(comments.map((c) => c.t), now);
      comments.slice(0, cursor).forEach((c) => {
        const p = posts[c.post];
        p.glow += Math.exp(-(now - c.t) / TAU); p.count += 1;
      });
      deltaCursor = d3.bisectRight(deltas.map((d) => d.t), now);
      draw(); drawPlayhead();
    }
    function advance(dtReal) {
      const dtSim = (dtReal / 1000) * (DAY / secondsPerDay);
      const decay = Math.exp(-dtSim / TAU);
      posts.forEach((p) => { p.glow *= decay; p.flash = Math.max(0, p.flash - dtReal / 1600); });
      const next = Math.min(DAY, now + dtSim);
      while (cursor < comments.length && comments[cursor].t <= next) {
        const c = comments[cursor++], p = posts[c.post];
        p.count += 1;
        if (c.op) rings.push({ p, age: 0 });
        else {
          const angle = Math.random() * 2 * Math.PI, reach = Math.hypot(W, Hh) / 2 + 20;
          particles.push({ p, sx: W / 2 + Math.cos(angle) * reach, sy: Hh / 2 + Math.sin(angle) * reach, age: 0 });
        }
        p.glow += 1;
      }
      while (deltaCursor < deltas.length && deltas[deltaCursor].t <= next) {
        const d = deltas[deltaCursor++], p = posts[d.post];
        p.flash = 1;
        bursts.push({ p, age: 0 });
        feed.text(p.title ? `${fmtClock(d.t).slice(0, 5)}  Delta awarded on "${p.title.replace(/^CMV:?\s*/i, "").slice(0, 90)}"` : `${fmtClock(d.t).slice(0, 5)}  Delta awarded`);
      }
      particles.forEach((q) => { q.age += dtReal; });
      rings.forEach((q) => { q.age += dtReal; });
      bursts.forEach((q) => { q.age += dtReal; });
      particles = particles.filter((q) => q.age < 1200);
      rings = rings.filter((q) => q.age < 900);
      bursts = bursts.filter((q) => q.age < 2600);
      now = next;
    }
    const fmtClock = (t) => { const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60); return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")} UTC`; };

    function draw() {
      ctx.clearRect(0, 0, W, Hh);
      for (const p of posts) {
        if (p.t > now) continue;
        const r = 2 + Math.sqrt(p.glow) * 2.2;
        ctx.globalAlpha = 0.18 + Math.min(0.6, p.glow * 0.12);
        ctx.fillStyle = colors.ink;
        ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 2 * Math.PI); ctx.fill();
        if (p.flash > 0) {
          ctx.globalAlpha = p.flash;
          ctx.fillStyle = colors.win;
          ctx.beginPath(); ctx.arc(p.x, p.y, r + 3, 0, 2 * Math.PI); ctx.fill();
        }
      }
      ctx.fillStyle = colors.muted;
      for (const q of particles) {
        const t = d3.easeCubicIn(q.age / 1200);
        ctx.globalAlpha = 0.25 + 0.6 * t;
        ctx.beginPath(); ctx.arc(q.sx + (q.p.x - q.sx) * t, q.sy + (q.p.y - q.sy) * t, 1.4, 0, 2 * Math.PI); ctx.fill();
      }
      ctx.strokeStyle = colors.ink; ctx.lineWidth = 1.5;
      for (const q of rings) {
        const t = q.age / 900;
        ctx.globalAlpha = 0.7 * (1 - t);
        ctx.beginPath(); ctx.arc(q.p.x, q.p.y, 4 + t * 18, 0, 2 * Math.PI); ctx.stroke();
      }
      ctx.strokeStyle = colors.win; ctx.fillStyle = colors.win; ctx.lineWidth = 2.5;
      ctx.font = "700 17px Inter, Arial, sans-serif"; ctx.textAlign = "center";
      for (const q of bursts) {
        const t = q.age / 2600;
        ctx.globalAlpha = 1 - t;
        ctx.beginPath(); ctx.arc(q.p.x, q.p.y, 6 + d3.easeCubicOut(Math.min(1, t * 2)) * 46, 0, 2 * Math.PI); ctx.stroke();
        ctx.fillText("∆", q.p.x, q.p.y - 12 - t * 24);
      }
      ctx.globalAlpha = 1;
      clock.text(fmtClock(now));
    }

    let tx = null;
    function drawTimeline() {
      const w = H.innerWidth(field.node()), h = 74, m = { l: 8, r: 8, t: 16, b: 22 };
      timeline.attr("width", w).attr("height", h).selectAll("*").remove();
      tx = d3.scaleLinear().domain([0, DAY]).range([m.l, w - m.r]);
      const bins = d3.bin().domain([0, DAY]).thresholds(d3.range(0, DAY, 900))(comments.map((c) => c.t));
      const y = d3.scaleLinear().domain([0, d3.max(bins, (b) => b.length)]).range([h - m.b, m.t]);
      timeline.append("g").selectAll("rect").data(bins).join("rect").attr("class", "tl-bin")
        .attr("x", (b) => tx(b.x0) + 0.5).attr("width", (b) => Math.max(0.5, tx(b.x1) - tx(b.x0) - 1))
        .attr("y", (b) => y(b.length)).attr("height", (b) => y(0) - y(b.length));
      timeline.append("g").selectAll("text").data(deltas).join("text").attr("class", "dmark")
        .attr("x", (d) => tx(d.t)).attr("y", m.t - 3).attr("text-anchor", "middle").text("∆");
      timeline.append("g").attr("class", "x-axis").attr("transform", `translate(0,${h - m.b})`)
        .call(d3.axisBottom(tx).tickValues(d3.range(0, DAY + 1, 6 * 3600)).tickFormat((t) => fmtClock(t).slice(0, 5)).tickSize(4))
        .call((g) => g.select(".domain").remove());
      timeline.append("line").attr("class", "playhead").attr("y1", m.t).attr("y2", h - m.b);
      timeline.on("pointerdown pointermove", (event) => {
        if (event.type === "pointermove" && event.buttons !== 1) return;
        seek(tx.invert(d3.pointer(event)[0]));
      });
      drawPlayhead();
    }
    function drawPlayhead() { if (tx) timeline.select(".playhead").attr("x1", tx(now)).attr("x2", tx(now)); }

    function start() {
      if (now >= DAY) seek(0);
      play.text("Pause");
      last = 0;
      timer = d3.timer((elapsed) => {
        advance(Math.min(64, elapsed - last)); last = elapsed;
        draw(); drawPlayhead();
        if (now >= DAY) stop();
      });
    }
    function stop() { if (timer) timer.stop(); timer = null; play.text(now >= DAY ? "Replay" : "Play"); }
    play.on("click", () => (timer ? stop() : start()));
    d3.select(canvas).on("pointermove", (event) => {
      const [px, py] = d3.pointer(event);
      const p = quadtree && quadtree.find(px, py, 14);
      if (!p || p.t > now) { H.hideTip(); return; }
      const rect = canvas.getBoundingClientRect();
      H.showTip({ x: rect.left + p.x, y: rect.top + p.y }, p.title || "A post on r/ChangeMyView", [
        { value: H.int(p.count), label: `comments so far today` },
        { value: p.t < 0 ? "before today" : fmtClock(p.t).slice(0, 5), label: p.t < 0 ? "posted" : "posted at" },
      ]);
    }).on("pointerleave", H.hideTip);

    function resize() {
      W = H.innerWidth(field.node()); Hh = Math.min(620, Math.max(360, W * 0.62));
      ctx = H.sizeCanvas(canvas, W, Hh);
      placePosts(); drawTimeline(); seek(now || 9 * 3600);
    }
    H.onTheme(() => { colors = H.palette(); draw(); });
    H.onResize(field.node(), resize);
    resize();
  },
};
