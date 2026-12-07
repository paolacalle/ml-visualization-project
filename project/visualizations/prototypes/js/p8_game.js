// Guess the winner: ten rounds of real held-out pairs. The reader picks the reply they think won the
// delta; the summary compares them with "pick the longer reply" and the model on the same rounds (D3).
PROTOS.game = {
  init(root) {
    const G = PROTO_DATA.game;
    const ROUNDS = 10;
    const MODES = [["any", "Any two replies"], ["close", "Similar length only (harder)"]];
    let mode = "any", rounds = [], at = 0, picks = [];

    root.innerHTML = "";
    const R = d3.select(root);
    const stage = R.append("div").attr("class", "game");

    const paragraphs = (sel, text) => {
      sel.selectAll("p").data(text.split(/\n\s*\n/).map((t) => t.trim()).filter(Boolean)).join("p")
        .classed("quote", (t) => t.startsWith(">")).text((t) => t.replace(/^>\s?/gm, ""));
    };
    const clean = (title) => title.replace(/^CMV:?\s*/i, "");

    function startScreen() {
      stage.selectAll("*").remove();
      const box = stage.append("div").attr("class", "game-start");
      box.append("p").text(`Each round shows a real post and two replies to it. One of them convinced the author to award a delta. You get ${ROUNDS} rounds.`);
      const seg = box.append("div").attr("class", "seg").attr("role", "group").attr("aria-label", "Which pairs");
      seg.selectAll("button").data(MODES).join("button").attr("type", "button")
        .attr("aria-pressed", (d) => String(d[0] === mode)).text((d) => d[1])
        .on("click", (event, d) => { mode = d[0]; seg.selectAll("button").attr("aria-pressed", (b) => String(b[0] === mode)); });
      box.append("button").attr("type", "button").attr("class", "btn").text("Start").on("click", newGame);
    }

    function newGame() {
      rounds = d3.shuffle(G[mode].slice()).slice(0, ROUNDS).map((r) => ({ ...r, winFirst: Math.random() < 0.5 }));
      at = 0; picks = [];
      showRound();
    }

    function showRound() {
      const r = rounds[at];
      const replies = r.winFirst ? [["win", r.win, r.win_words], ["lose", r.lose, r.lose_words]] : [["lose", r.lose, r.lose_words], ["win", r.win, r.win_words]];
      stage.selectAll("*").remove();
      const top = stage.append("div").attr("class", "controls game-top");
      top.append("span").attr("class", "readout").html(`Round <b>${at + 1}</b> of ${ROUNDS}`);
      top.append("span").attr("class", "readout").html(`<b>${picks.filter((p) => p.correct).length}</b> correct so far`);

      const post = stage.append("section").attr("class", "panel game-post");
      post.append("div").attr("class", "panel-label").text("The post");
      post.append("h3").attr("class", "panel-title").text(clean(r.title));
      const body = post.append("div").attr("class", "scroll-box");
      paragraphs(body, r.op);
      H.scrollHint(body.node());

      const cards = stage.append("div").attr("class", "game-cards");
      const card = cards.selectAll("article").data(replies).join("article").attr("class", "reply-card");
      const head = card.append("header");
      head.append("span").attr("class", "reply-name").text((d, i) => `Reply ${"AB"[i]}`);
      head.append("span").attr("class", "reply-tag");
      card.append("div").attr("class", "scroll-box").each(function (d) { paragraphs(d3.select(this), d[1]); H.scrollHint(this); });
      card.append("button").attr("type", "button").attr("class", "btn secondary pick").text("This one won")
        .on("click", (event, d) => reveal(d[0], replies, card));
      stage.append("div").attr("class", "game-feedback").attr("aria-live", "polite");
    }

    function reveal(choice, replies, card) {
      const r = rounds[at];
      const correct = choice === "win";
      const longer = r.win_words > r.lose_words ? "win" : "lose";
      const modelPick = r.model_win >= 0.5 ? "win" : "lose";
      picks.push({ correct, pickedLonger: choice === longer, longerCorrect: longer === "win", modelCorrect: modelPick === "win" });

      card.classed("won", (d) => d[0] === "win").classed("lost", (d) => d[0] === "lose").classed("chosen", (d) => d[0] === choice);
      card.select(".reply-tag").attr("class", (d) => `reply-tag ${d[0] === "win" ? "won" : "lost"}`)
        .text((d) => `${d[0] === "win" ? "Won the delta" : "Didn't win"}, ${H.int(d[2])} words`);
      card.select(".pick").remove();

      const letter = (key) => "AB"[replies.findIndex((d) => d[0] === key)];
      const fb = stage.select(".game-feedback").html(null);
      fb.append("p").attr("class", "verdict-line").text(correct ? "Correct." : `Not this one. Reply ${letter("win")} won.`);
      const detail = fb.append("p").attr("class", "readout");
      detail.text(`The longer reply was ${letter(longer)}. The model picked ${letter(modelPick)}.`);
      fb.append("button").attr("type", "button").attr("class", "btn")
        .text(at + 1 < ROUNDS ? "Next round" : "See results")
        .on("click", () => { at += 1; if (at < ROUNDS) { showRound(); window.scrollTo(0, 0); } else showResults(); });
    }

    function showResults() {
      stage.selectAll("*").remove();
      const you = picks.filter((p) => p.correct).length;
      const longerPicks = picks.filter((p) => p.pickedLonger).length;
      stage.append("p").attr("class", "game-score").text(`You got ${you} of ${ROUNDS}.`);
      stage.append("p").attr("class", "readout").text(`You picked the longer reply in ${longerPicks} of ${ROUNDS} rounds.`);

      const rows = [
        { name: "You", hits: picks.map((p) => p.correct) },
        { name: "Always pick the longer reply", hits: picks.map((p) => p.longerCorrect) },
        { name: "Model", hits: picks.map((p) => p.modelCorrect) },
      ];
      const w = Math.min(640, H.widthOf(stage.node())), labelW = Math.min(210, w * 0.42), rowH = 34, r = 7;
      const svg = stage.append("svg").attr("class", "game-chart").attr("width", w).attr("height", rows.length * rowH + 8)
        .attr("role", "img").attr("aria-label", rows.map((d) => `${d.name}: ${d3.sum(d.hits)} of ${ROUNDS}`).join(". "));
      const x = d3.scalePoint().domain(d3.range(ROUNDS)).range([labelW + r, w - 46]);
      const row = svg.selectAll("g").data(rows).join("g").attr("transform", (d, i) => `translate(0,${i * rowH + rowH / 2})`);
      row.append("text").attr("class", (d, i) => (i === 0 ? "label-ink" : "")).attr("dy", "0.35em").text((d) => d.name);
      row.selectAll("circle").data((d) => d.hits).join("circle").attr("cx", (d, i) => x(i)).attr("r", r)
        .attr("class", (d) => (d ? "hit" : "miss"));
      row.append("text").attr("class", "num label-ink").attr("x", w).attr("text-anchor", "end").attr("dy", "0.35em")
        .text((d) => `${d3.sum(d.hits)}/${ROUNDS}`);
      stage.append("p").attr("class", "readout").text("Filled circle: right that round. Empty circle: wrong.");

      stage.append("p").attr("class", "source").text(mode === "any"
        ? `Across all ${H.int(G.pairs_any)} held-out pairs, the longer reply won ${H.pct(G.rate_any, 0)} of the time. Switch to similar-length pairs and that advantage mostly goes away.`
        : `Across all ${H.int(G.pairs_close)} held-out pairs within 30 words of each other, the longer reply won ${H.pct(G.rate_close, 0)} of the time, close to a coin flip.`);
      const again = stage.append("div").attr("class", "controls");
      again.append("button").attr("type", "button").attr("class", "btn").text("Play again").on("click", newGame);
      again.append("button").attr("type", "button").attr("class", "btn secondary").text("Change pairs").on("click", startScreen);
    }

    startScreen();
  },
};
