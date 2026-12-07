// Score a reply: a pairwise logistic model (fit in build_prototype_data.py) compares the reader's reply
// with the reply that actually won the delta on the same post. D3 builds the panels, score bar and drivers.
PROTOS.write = {
  init(root) {
    const M = PROTO_DATA.write;
    const lex = Object.fromEntries(Object.entries(M.lexicons).map(([k, v]) => [k, new Set(v)]));
    const URL_RE = /https?:\/\/|www\./i;
    const RATE = ["question", "you", "i", "we", "hedges", "certainty", "causal", "research", "contrast", "examples", "acknowledge", "hostile"];
    const LABELS = {
      log_words: "Length", question_rate: "Questions", you_rate: "\"You\"", i_rate: "\"I\"", we_rate: "\"We\"",
      hedges_rate: "Hedges", certainty_rate: "Certainty words", causal_rate: "\"Because\", \"therefore\"",
      research_rate: "Evidence words", contrast_rate: "\"But\", \"however\"", examples_rate: "Examples",
      acknowledge_rate: "Agreeing with the post", hostile_rate: "Hostile words", has_link: "Includes a link", quotes: "Quotes the post",
    };

    function features(body) {
      const text = H.stripQuotes(body), toks = H.tokens(text), words = Math.max(toks.length, 1);
      const count = (name) => toks.reduce((n, t) => n + (lex[name].has(t) ? 1 : 0), 0);
      const phrases = (name) => M.phrases[name].reduce((n, p) => n + H.phraseCount(toks, p), 0);
      const c = {
        you: count("you"), i: count("i"), we: count("we"), hedges: count("hedges") + phrases("hedges"),
        certainty: count("certainty"), causal: count("causal"), research: count("research"), contrast: count("contrast"),
        hostile: count("hostile"), examples: phrases("examples"), acknowledge: phrases("acknowledge"),
        question: (text.match(/\?/g) || []).length,
      };
      const f = { log_words: Math.log1p(toks.length), has_link: URL_RE.test(text) ? 1 : 0,
        quotes: body.split("\n").some((l) => l.trimStart().startsWith(">")) ? 1 : 0, words: toks.length };
      RATE.forEach((n) => { f[`${n}_rate`] = (100 * c[n]) / words; });
      return f;
    }
    function score(mine, theirs) {
      const parts = M.features.map((name, i) => ({ name, value: (M.coef[i] * (mine[name] - theirs[name])) / M.scale[i] }));
      return { p: 1 / (1 + Math.exp(-d3.sum(parts, (p) => p.value))), parts };
    }

    root.innerHTML = "";
    const R = d3.select(root);
    const posts = H.picker(R, { label: "Choose a post", items: M.examples,
      text: (d) => d.title.replace(/^CMV:?\s*/i, ""), onChange: loadExample });

    const grid = R.append("div").attr("class", "write-grid");
    const panel = (parent, label, extra = "") => {
      const p = parent.append("section").attr("class", `panel ${extra}`);
      p.append("div").attr("class", "panel-label").text(label);
      return p;
    };
    const postPanel = panel(R, "The post", "post-panel");
    const postTitle = postPanel.append("h3").attr("class", "panel-title");
    const postBody = postPanel.append("div").attr("class", "scroll-box");
    const winPanel = panel(R, "The reply that won", "won-panel");
    const winToggle = winPanel.append("button").attr("type", "button").attr("class", "btn secondary").attr("aria-expanded", "false").text("Show it");
    const winBody = winPanel.append("div").attr("class", "scroll-box").attr("hidden", "");
    winToggle.on("click", () => {
      const open = winBody.attr("hidden") !== null;
      winBody.attr("hidden", open ? null : "");
      winToggle.attr("aria-expanded", String(open)).text(open ? "Hide it" : "Show it");
      if (open) H.scrollHint(winBody.node()); else winBody.node().nextElementSibling.hidden = true;
    });

    const mine = panel(grid, "Your reply", "reply-panel");
    const box = mine.append("textarea").attr("id", "write-box").attr("rows", 11).attr("aria-label", "Your reply");
    const actions = mine.append("div").attr("class", "controls");
    actions.append("span").attr("class", "readout").text("Start from:");
    const act = (text, fn) => actions.append("button").attr("type", "button").attr("class", "btn secondary").text(text).on("click", () => { fn(); update(); });
    act("The losing reply", () => box.property("value", ex().lose));
    act("The winning reply", () => box.property("value", ex().win));
    act("Repeat my reply", () => box.property("value", `${box.property("value")}\n\n${box.property("value")}`));

    const result = panel(grid, "Result", "result-panel");
    const num = result.append("div").attr("class", "score-num");
    result.append("div").attr("class", "score-label").text("chance your reply beats the one that won");
    const bar = result.append("svg").attr("class", "score-bar");
    const words = result.append("p").attr("class", "readout");
    result.append("h4").text("What moves the score");
    const contrib = result.append("svg").attr("class", "contrib");
    const source = R.append("p").attr("class", "source").text(
      `Logistic regression trained on ${H.int(M.train_pairs)} pairs of opening replies. On ${H.int(M.heldout_pairs)} held-out pairs it picks the winner ${H.pct(M.heldout_accuracy, 0)} of the time. Length alone picks it ${H.pct(M.length_only_accuracy, 0)} of the time.`);

    // Reading order: choose a post, read it, write beside the result, then the winning reply for reference.
    grid.raise(); winPanel.raise(); source.raise();

    const ex = () => M.examples[posts.get()];
    const paragraphs = (sel, text) => sel.selectAll("p").data(text.split(/\n\s*\n/).map((t) => t.trim()).filter(Boolean)).join("p")
      .classed("quote", (t) => t.startsWith(">")).text((t) => t.replace(/^>\s?/gm, ""));
    function loadExample() {
      postTitle.text(ex().title.replace(/^CMV:?\s*/i, ""));
      paragraphs(postBody, ex().op);
      paragraphs(winBody, ex().win);
      H.scrollHint(postBody.node());
      if (winBody.attr("hidden") === null) H.scrollHint(winBody.node());
      box.property("value", ex().lose);
      update();
    }

    function update() {
      const me = features(box.property("value") || ""), them = features(ex().win);
      const { p, parts } = score(me, them);
      num.text(H.pct(p, 0));
      drawBar(p);
      words.html(null);
      words.append("span").text("Your reply: ");
      words.append("b").text(`${H.int(me.words)} words`);
      words.append("span").text(". The reply that won: ");
      words.append("b").text(`${H.int(them.words)} words`);
      words.append("span").text(".");
      drawDrivers(parts);
    }
    function drawBar(p) {
      const w = H.innerWidth(result.node()), h = 36;
      bar.attr("width", w).attr("height", h);
      const x = d3.scaleLinear().domain([0, 1]).range([0, w]);
      bar.selectAll("rect.track").data([0]).join("rect").attr("class", "track").attr("width", w).attr("y", 4).attr("height", 10).attr("rx", 2);
      bar.selectAll("rect.fill").data([p]).join("rect").attr("class", (d) => `fill${d < 0.5 ? " low" : ""}`)
        .attr("y", 4).attr("height", 10).attr("rx", 2)
        .transition().duration(H.reduceMotion ? 0 : 300).attr("width", (d) => x(d));
      bar.selectAll("line.ref").data([0.5]).join("line").attr("class", "ref").attr("x1", x(0.5)).attr("x2", x(0.5)).attr("y1", 0).attr("y2", 18);
      bar.selectAll("text.mid").data([0.5]).join("text").attr("class", "mid").attr("x", x(0.5)).attr("y", 31).attr("text-anchor", "middle").text("50%");
    }
    function drawDrivers(parts) {
      const rows = d3.sort(parts, (a, b) => Math.abs(b.value) - Math.abs(a.value)).slice(0, 5);
      const width = H.innerWidth(result.node()), rowH = 28, labelW = Math.min(170, width * 0.42);
      contrib.attr("width", width).attr("height", rows.length * rowH + 24);
      const lim = Math.max(0.5, d3.max(rows, (r) => Math.abs(r.value)));
      const x = d3.scaleLinear().domain([-lim, lim]).range([labelW, width - 4]);
      contrib.selectAll("line.zero").data([0]).join("line").attr("class", "zero")
        .attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", rows.length * rowH);
      contrib.selectAll("text.end").data([["← lowers", "end", x(0) - 6], ["raises →", "start", x(0) + 6]]).join("text").attr("class", "end")
        .attr("x", (d) => d[2]).attr("y", rows.length * rowH + 16).attr("text-anchor", (d) => d[1]).text((d) => d[0]);
      const row = contrib.selectAll("g.crow").data(rows, (r) => r.name).join((enter) => {
        const g = enter.append("g").attr("class", "crow");
        g.append("text").attr("class", "clabel").attr("x", 0).attr("dy", "0.35em");
        g.append("rect").attr("class", "cbar").attr("height", 12).attr("y", -6).attr("x", x(0)).attr("width", 0);
        return g;
      });
      row.attr("transform", (r, i) => `translate(0,${i * rowH + rowH / 2})`);
      row.select(".clabel").text((r) => LABELS[r.name]);
      row.select(".cbar").attr("class", (r) => `cbar ${r.value >= 0 ? "up" : "down"}`)
        .transition().duration(H.reduceMotion ? 0 : 300)
        .attr("x", (r) => Math.min(x(0), x(r.value))).attr("width", (r) => Math.abs(x(r.value) - x(0)));
    }

    box.on("input", update);
    H.onResize(result.node(), update);
    loadExample();
  },
};
