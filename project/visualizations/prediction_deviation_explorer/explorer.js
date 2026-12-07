"use strict";

const transitions = {
  corrected: { label: "Corrected predictions", color: "#127365" },
  "both-correct": { label: "Both correct", color: "#365ba5" },
  "both-incorrect": { label: "Both incorrect", color: "#606b78" },
  introduced: { label: "Introduced errors", color: "#ad4c3d" },
};
const regimes = { short_short: "Short–Short", mixed: "Mixed", long_long: "Long–Long" };
const annotators = { gemini: "Gemini", gpt: "GPT" };
const relationshipColors = {
  supports: "#16a34a",
  attacks: "#dc2626",
  concedes: "#2563eb",
  qualifies: "#d97706",
  references: "#9333ea",
};
const relationshipDescriptions = {
  supports: "Provides justification",
  attacks: "Challenges or contradicts",
  concedes: "Acknowledges validity",
  qualifies: "Introduces conditions or limitations",
  references: "Refers to another component",
};
const readable = {
  word_count: "Word count", mean_content_word_zipf: "Mean content word frequency (Zipf)",
  log1p_reply_delay_minutes: "Log reply delay (minutes)", op_cosine: "Cosine similarity to OP",
  has_external_link: "External link", net_sentiment: "Net sentiment",
  op_relevance: "OP relevance", op_claim_reference: "OP claim reference",
};
const $ = id => document.getElementById(id);
const percent = d3.format(".2%");
const precisePercent = d3.format(".4%");
const signed = d3.format("+.4f");
const nearZeroThreshold = 0.001;
const sumContributions = rows => d3.fsum(rows, row => row.value);
const contributionControls = {
  word_count: { label: "Word Count", base: "Raw word count", spline: "Length spline basis" },
  log1p_reply_delay_minutes: { label: "Reply Timing", base: "Log reply delay (log1p minutes)", spline: "Timing spline basis" },
};
const pp = value => `${d3.format("+.2f")(100 * value)} pp`;
const score = value => value == null ? "Missing" : d3.format(".5~g")(value);
const logit = p => Math.log(p) - Math.log1p(-p);
const delta = pair => pair.p10 - pair.p2;
const overlaps = (left, right) => left[0] < right[1] && right[0] < left[1];
const statusText = status => status.replaceAll("_", " ");

function featureLabel(feature) {
  if (readable[feature]) return readable[feature];
  if (feature.startsWith("strategy::")) return feature.slice("strategy::".length);
  const words = feature.replaceAll("_", " ");
  return words[0].toUpperCase() + words.slice(1);
}

function breakdown(children) {
  const tiny = children.filter(child => Math.abs(child.value) < nearZeroThreshold);
  return { children, value: sumContributions(children), hidden: { count: tiny.length, value: sumContributions(tiny) } };
}

function contributionHierarchy(modelTerms, linguisticFeatures, argumentativeGroups) {
  const families = new Map([
    ["controls", { label: "Length and timing", predictors: [] }],
    ["p6", { label: "P6 linguistic features", predictors: [] }],
    ["counts", { label: "Argumentative counts", predictors: [] }],
    ["strategies", { label: "Argumentative strategies", predictors: [] }],
    ["quality", { label: "Argumentative quality", predictors: [] }],
  ]);
  const argumentativeFamily = new Map(["counts", "strategies", "quality"].flatMap(family =>
    argumentativeGroups[family].map(feature => [feature, family])));
  const terms = Object.entries(modelTerms).map(([feature, [h2, h10]]) => {
    const spline = /^(length|timing)_spline_(\d+)$/.exec(feature);
    const original = spline ? (spline[1] === "length" ? "word_count" : "log1p_reply_delay_minutes") : feature;
    return { feature, h2, h10, original, basisIndex: spline ? Number(spline[2]) : -1, value: h10 - (h2 ?? 0) };
  });

  for (const [feature, basis] of d3.group(terms, term => term.original)) {
    const control = contributionControls[feature];
    const family = control ? "controls" : argumentativeFamily.get(feature) ?? "p6";
    if (family === "p6" && !linguisticFeatures.includes(feature)) {
      throw new Error(`Contribution has no original predictor: ${feature}`);
    }
    const predictor = control ? {
      feature, label: control.label,
      ...breakdown(basis.sort((a, b) => a.basisIndex - b.basisIndex).map(term => ({
        ...term, label: term.basisIndex < 0 ? control.base : `${control.spline} ${term.basisIndex}`,
      }))),
    } : { ...basis[0], label: featureLabel(feature) };
    families.get(family).predictors.push(predictor);
  }

  return {
    rawTotal: sumContributions(terms),
    families: Array.from(families, ([id, { label, predictors }]) => ({
      id, label, ...breakdown(predictors.sort((a, b) => Math.abs(b.value) - Math.abs(a.value))),
    })),
  };
}

function element(parent, tag, className, text) {
  const child = document.createElement(tag);
  if (className) child.className = className;
  if (text != null) child.textContent = text;
  parent.append(child);
  return child;
}

function options(select, entries, value) {
  select.replaceChildren(...entries.map(([key, label]) => new Option(label, key)));
  select.value = value;
}

function activate(selection, action) {
  selection.on("click", action).on("keydown", (event, row) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      action(event, row);
    }
  });
}

async function readData() {
  const payload = $("heldout-data");
  const bytes = Uint8Array.from(atob(payload.textContent), value => value.charCodeAt(0));
  payload.remove();
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).json();
}

function start(data) {
  const { pairs, posts, replies, featureGroups } = data;
  const pairIndex = new Map(pairs.map(pair => [pair.id, pair]));
  const state = {
    category: "corrected", pair: data.demo.pair, feature: data.demo.feature, annotator: "gemini",
    run: 1, length: "", discussion: "", axis: "change", hideNearZero: false,
    mode: data.demo.feature ? "feature" : "components", selection: null, relationship: "",
  };
  const title = discussion => posts[discussion].split("\n", 1)[0];
  const reply = (pair, side) => replies[pair.discussion][pair[side]];
  const winner = pair => pair.aWins ? "A" : "B";
  const pairNumber = pair => pair.id.split("#").at(-1);
  const casesByNumber = (left, right) => Number(pairNumber(left)) - Number(pairNumber(right));
  const maxChange = Math.ceil(d3.max(pairs, pair => Math.abs(delta(pair))) * 10) / 10;

  let visible = [];
  let display;
  const expandedContributions = new Set();

  $("cohort").textContent = `Gemini-complete cohort · ${pairs.length} pairs · ${Object.keys(posts).length} discussions`;
  const counts = d3.rollup(pairs, cases => cases.length, pair => pair.category);
  for (const button of $("matrix").querySelectorAll("button")) {
    const category = button.dataset.category;
    button.style.setProperty("--transition", transitions[category].color);
    button.querySelector("span").textContent = counts.get(category);
    button.onclick = () => setFilter("category", category);
  }
  $("all-transitions").onclick = () => setFilter("category", "");
  options($("length"), [["", "All lengths"], ...Object.entries(regimes)], state.length);
  options($("discussion"), [["", "All discussions"], ...Object.keys(posts)
    .sort((a, b) => title(a).localeCompare(title(b))).map(id => [id, `${title(id)} · ${id}`])], state.discussion);
  options($("annotator"), Object.entries(annotators), state.annotator);
  options($("feature"), [["", "Choose a feature"], ...[...featureGroups.all].sort()
    .map(feature => [feature, featureLabel(feature)])], state.feature);
  const relationshipButtons = d3.select("#relationship-filters").selectAll("button")
    .data(["", ...Object.keys(relationshipColors)]).join("button")
    .attr("type", "button").attr("class", "relationship-filter").attr("data-relationship", type => type)
    .attr("title", type => relationshipDescriptions[type] ?? "Show every relationship type")
    .style("--edge-color", type => relationshipColors[type] ?? null)
    .on("click", (_, type) => {
      state.relationship = state.relationship === type ? "" : type;
      renderRelationshipFilter();
      display.pointerEdge = null;
      display.focusedEdge = null;
      previewEdge();
    });
  relationshipButtons.filter(Boolean).append("svg").attr("class", "relationship-arrow")
    .attr("viewBox", "0 0 24 10").attr("aria-hidden", "true")
    .append("path").attr("d", "M0,4H17V0L24,5L17,10V6H0Z").attr("fill", "currentColor");
  relationshipButtons.append("span").text(type => type ? featureLabel(type) : "All types");

  $("length").onchange = event => setFilter("length", event.target.value);
  $("discussion").onchange = event => setFilter("discussion", event.target.value);
  $("axis").onchange = event => { state.axis = event.target.value; renderScatter(); };
  $("case").onchange = event => selectPair(event.target.value);
  $("near-zero-threshold").textContent = `(|Δ| < ${nearZeroThreshold.toFixed(4)} log-odds)`;
  $("hide-near-zero").onchange = event => {
    state.hideNearZero = event.target.checked;
    renderDecomposition({ preserveScroll: true });
  };
  $("feature").onchange = event => selectFeature(event.target.value, false);
  $("highlight").onchange = event => {
    state.mode = event.target.value;
    state.selection = null;
    renderAnatomy();
  };
  $("annotator").onchange = event => {
    state.annotator = event.target.value;
    state.selection = null;
    renderAnatomy();
  };
  $("run").onchange = event => {
    state.run = Number(event.target.value);
    state.selection = null;
    renderAnatomy();
  };

  function setFilter(field, value) {
    state[field] = value;
    updateCases();
  }

  function updateCases() {
    for (const button of $("matrix").querySelectorAll("button")) {
      button.setAttribute("aria-pressed", button.dataset.category === state.category);
    }
    $("all-transitions").setAttribute("aria-pressed", !state.category);
    visible = pairs.filter(pair => (!state.category || pair.category === state.category) &&
      (!state.length || pair.regime === state.length) && (!state.discussion || pair.discussion === state.discussion))
      .sort(casesByNumber);
    if (!visible.some(pair => pair.id === state.pair)) {
      state.pair = visible.find(pair => pair.id === data.demo.pair)?.id ?? visible[0]?.id ?? "";
      state.selection = null;
    }
    $("visible-count").textContent = `${visible.length} of ${pairs.length} pairs`;
    options($("case"), visible.length
      ? visible.map(pair => [pair.id, `#${pairNumber(pair)} · ${title(pair.discussion)}`])
      : [["", "No matching pairs"]], state.pair);
    $("case").disabled = !visible.length;
    renderScatter();
    renderAnatomy();
    renderDecomposition();
  }

  function selectPair(id) {
    state.pair = id;
    state.selection = null;
    $("case").value = id;
    $("scatter-tip").hidden = true;
    updatePoints();
    renderAnatomy();
    renderDecomposition();
  }

  function updatePoints() {
    const dots = d3.select("#scatter").selectAll(".case-dot");
    dots.attr("r", pair => pair.id === state.pair ? 6 : visible.length > 150 ? 2.8 : 4)
      .attr("fill-opacity", pair => pair.id === state.pair ? 1 : visible.length > 150 ? 0.56 : 0.8)
      .attr("stroke", pair => pair.id === state.pair ? "#101c26" : null)
      .attr("stroke-width", pair => pair.id === state.pair ? 1.8 : null)
      .attr("aria-pressed", pair => String(pair.id === state.pair))
      .attr("tabindex", pair => pair.id === state.pair ? 0 : -1);
    dots.filter(pair => pair.id === state.pair).raise();
  }

  function showTip(event, pair) {
    const tip = $("scatter-tip");
    const a = reply(pair, "a").linguistic.word_count;
    const b = reply(pair, "b").linguistic.word_count;
    tip.replaceChildren();
    element(tip, "b", "", title(pair.discussion));
    const details = [
      pair.id, `Actual Δ · A ${Number(pair.aWins)}, B ${Number(!pair.aWins)}`,
      `Actual-winner probability · H2 ${percent(pair.p2)}, H10 ${percent(pair.p10)}`,
      `Change · ${pp(delta(pair))}`, `A ${a} words · B ${b} words · ${regimes[pair.regime]}`,
    ];
    for (const detail of details) element(tip, "span", "", detail);
    tip.hidden = false;
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.type === "focus" ? bounds.right : event.clientX;
    const y = event.type === "focus" ? bounds.bottom : event.clientY;
    tip.style.left = `${Math.max(6, Math.min(x + 12, innerWidth - tip.offsetWidth - 8))}px`;
    tip.style.top = `${Math.max(6, Math.min(y + 12, innerHeight - tip.offsetHeight - 8))}px`;
  }

  function renderScatter() {
    $("scatter-tip").hidden = true;
    const container = $("scatter");
    const width = container.clientWidth;
    const height = container.clientHeight;
    if (!width || !height) return;
    container.replaceChildren();
    const margin = { left: 62, right: 20, top: 8, bottom: 40 };
    const probability = state.axis === "probability";
    const x = d3.scaleLinear(probability ? [0, 1] : [-maxChange, maxChange], [margin.left, width - margin.right]);
    const y = d3.scaleLinear([0, 1], [height - margin.bottom, margin.top]);
    const svg = d3.select(container).append("svg").attr("class", "scatter-svg")
      .attr("viewBox", `0 0 ${width} ${height}`).attr("role", "group")
      .attr("aria-label", "Held-out cases by actual-winner probability. Use the selected pair menu to navigate cases.");
    svg.append("g").attr("class", "grid").attr("transform", `translate(${margin.left},0)`)
      .call(d3.axisLeft(y).ticks(4).tickSize(-(width - margin.left - margin.right)).tickFormat(""));
    const line = (x1, y1, x2, y2) => svg.append("line").attr("class", "reference-line")
      .attr("x1", x1).attr("y1", y1).attr("x2", x2).attr("y2", y2);
    line(x.range()[0], y(0.5), x.range()[1], y(0.5));
    const threshold = x(probability ? 0.5 : 0);
    line(threshold, y(0), threshold, y(1));
    if (probability) line(x(0), y(0), x(1), y(1)).attr("stroke-opacity", 0.48);

    svg.append("g").attr("transform", `translate(0,${y(0)})`)
      .call(d3.axisBottom(x).ticks(width < 520 ? 4 : 8).tickSizeOuter(0)
        .tickFormat(probability ? d3.format(".0%") : p => p === 0 ? "0" : `${d3.format("+.0f")(p * 100)} pp`));
    svg.append("g").attr("transform", `translate(${margin.left},0)`)
      .call(d3.axisLeft(y).ticks(4).tickSizeOuter(0).tickFormat(d3.format(".0%")));
    svg.append("text").attr("class", "axis-title").attr("text-anchor", "middle")
      .attr("x", (margin.left + width - margin.right) / 2).attr("y", height - 5)
      .text(probability ? "H2 actual-winner probability" : "Change in actual-winner probability (H10 − H2)");
    svg.append("text").attr("class", "axis-title").attr("text-anchor", "middle")
      .attr("transform", `translate(13,${(y(0) + y(1)) / 2}) rotate(-90)`)
      .text("H10 actual-winner probability");
    if (!visible.length) {
      svg.append("text").attr("text-anchor", "middle").attr("x", (margin.left + width - margin.right) / 2)
        .attr("y", y(0.62)).text("No pairs match these filters");
    }

    const dots = svg.append("g").selectAll("circle").data(visible, pair => pair.id).join("circle")
      .attr("class", "case-dot").attr("role", "button")
      .attr("aria-label", pair => `Pair ${pairNumber(pair)}, ${title(pair.discussion)}, ${pp(delta(pair))}`)
      .attr("data-pair", pair => pair.id)
      .attr("cx", pair => x(probability ? pair.p2 : delta(pair))).attr("cy", pair => y(pair.p10))
      .attr("fill", pair => transitions[pair.category].color)
      .on("pointerenter pointermove focus", showTip)
      .on("pointerleave blur", () => { $("scatter-tip").hidden = true; });
    activate(dots, (_, pair) => selectPair(pair.id));
    updatePoints();
  }

  function selectFeature(feature, bringEvidenceIntoView) {
    state.feature = feature;
    state.selection = null;
    if (state.mode !== "compare") state.mode = feature ? "feature" : "components";
    renderAnatomy();
    markContributions();
    if (bringEvidenceIntoView) {
      $("annotation-summary").scrollIntoView({ block: "nearest" });
    }
  }

  function runViews(pair) {
    const activeAnnotators = state.mode === "compare"
      ? [state.annotator, ...Object.keys(annotators).filter(name => name !== state.annotator)]
      : [state.annotator];
    const runs = ["a", "b"].flatMap(side => reply(pair, side).runs);
    const numbers = [...new Set(runs.filter(run => activeAnnotators.includes(run.annotator))
      .map(run => run.number))].sort((a, b) => a - b);
    if (!numbers.includes(state.run)) state.run = numbers[0] ?? state.run;
    options($("run"), numbers.map(number => [number, `Run ${number}`]), state.run);
    $("run").disabled = !numbers.length;
    return ["a", "b"].flatMap(side => activeAnnotators.map(annotator => ({
      side, annotator, number: state.run,
      run: reply(pair, side).runs.find(run => run.annotator === annotator && run.number === state.run),
    })));
  }

  function collectAnnotations(views) {
    const annotations = { op: [], a: [], b: [] };
    const nodes = new Map();
    for (const { side, annotator, number, run } of views) {
      if (!run?.nodes) continue;
      const add = (source, span, entry) => {
        if (span) annotations[source].push({ source, span, annotator, number, side, ...entry });
      };
      const featuresByNode = new Map();
      for (const [feature, evidence] of Object.entries(run.features)) {
        for (const id of evidence.nodes) {
          if (!featuresByNode.has(id)) featuresByNode.set(id, []);
          featuresByNode.get(id).push(feature);
        }
        for (const item of evidence.text) {
          add(item.source === "op" ? "op" : side, item.span, { features: [feature] });
        }
      }
      for (const [id, node] of Object.entries(run.nodes)) {
        const key = `${side}/${run.id}/${id}`;
        const source = node.source === "op" ? "op" : side;
        const entry = { key, id, roles: node.roles, features: featuresByNode.get(id) ?? [] };
        nodes.set(key, { ...entry, ...node, source, side, annotator, number });
        add(source, node.span, entry);
      }
    }
    return { annotations, nodes };
  }

  function renderAnatomy() {
    const pair = pairIndex.get(state.pair);
    $("feature").value = state.feature;
    $("highlight").value = state.mode;
    $("anatomy-content").hidden = !pair;
    for (const control of ["highlight", "annotator", "feature", "run"]) $(control).disabled = !pair;
    if (!pair) {
      $("case-context").textContent = "Select a matching pair to inspect its arguments.";
      display = undefined;
      return;
    }

    $("case-context").textContent = `Pair #${pairNumber(pair)} · ${pair.discussion} · ${regimes[pair.regime]} · Actual winner: Reply ${winner(pair)}`;
    const views = runViews(pair);
    display = {
      ...collectAnnotations(views), views, panels: {}, edgePreview: null,
      texts: { op: posts[pair.discussion], a: reply(pair, "a").text, b: reply(pair, "b").text },
    };

    const summary = $("annotation-summary");
    summary.replaceChildren();
    const selectedFeature = state.feature && state.mode !== "components" && state.mode !== "plain";
    const available = views.filter(view => view.run?.status === "success").length;
    if (state.mode === "plain") {
      summary.textContent = "Original text";
    } else if (selectedFeature) {
      const label = featureLabel(state.feature);
      const spans = Object.values(display.annotations).flat().filter(item => item.features.includes(state.feature));
      const unplaced = views.reduce((total, { run }) => {
        const feature = run?.features?.[state.feature];
        return total + (feature?.text.filter(item => !item.span).length ?? 0) +
          (feature?.nodes.filter(id => !run.nodes[id]?.span).length ?? 0);
      }, 0);
      const missing = views.filter(({ run }) =>
        run?.features?.[state.feature]?.value == null).length;
      summary.textContent = `${label} · ${spans.length ? `${spans.length} source link${spans.length === 1 ? "" : "s"}` : "No located evidence"}` +
        (unplaced ? ` · ${unplaced} without a unique offset` : "") +
        (missing ? ` · Missing score in ${missing} of ${views.length} run slots` : "");
    } else if (state.mode === "feature") {
      summary.textContent = "Choose an argumentative feature or click its contribution.";
    } else {
      summary.textContent = `${available} of ${views.length} run slots have validated annotations`;
    }
    if (state.mode === "compare") {
      element(summary, "span", "comparison-key").textContent = " · ";
      for (const name of Object.keys(annotators)) {
        const key = element(summary, "span", "comparison-key", annotators[name]);
        key.dataset.tone = name;
      }
    }

    const documents = $("documents");
    documents.replaceChildren();
    for (const source of ["op", "a", "b"]) {
      const column = element(documents, "article", "document");
      const head = element(column, "header", "document-head");
      const heading = source === "op" ? "Original post" : `Reply ${source.toUpperCase()}`;
      element(head, "h3", "", heading);
      if (source !== "op") {
        const won = winner(pair) === source.toUpperCase();
        const words = reply(pair, source).linguistic.word_count;
        element(head, "span", won ? "reply-outcome winner" : "reply-outcome",
          `Δ ${Number(won)} · ${words} words`);
      }
      const text = element(column, "div", "source-text");
      text.dataset.source = source;
      text.tabIndex = 0;
      text.setAttribute("aria-label", heading);
      display.panels[source] = text;
      if (source !== "op") {
        for (const view of views.filter(view => view.side === source)) drawGraph(column, view);
      }
    }
    renderRelationshipFilter();
    renderMarks();
    renderScores(pair, views);
    if (selectedFeature) {
      for (const panel of Object.values(display.panels)) revealMark(panel);
    }
  }

  function revealMark(panel) {
    const mark = panel.querySelector(".text-mark.active") ?? panel.querySelector(".text-mark");
    scrollToMark(panel, mark);
  }

  function scrollToMark(panel, mark) {
    if (mark) panel.scrollTop += mark.getBoundingClientRect().top - panel.getBoundingClientRect().top - 16;
  }

  function shouldHighlight(annotation, source) {
    if (state.mode === "plain") return false;
    const selection = state.selection;
    if (selection?.source === source && selection.range && overlaps(selection.range, annotation.span)) return true;
    const matchesFeature = annotation.features.includes(state.feature);
    if (state.mode === "feature") return matchesFeature;
    return Boolean(annotation.key) || (state.mode === "compare" && matchesFeature);
  }

  function renderMarks(focusSegment) {
    const edge = display.edgePreview;
    const endpoints = new Set(edge ? [edge.source.key, edge.target.key] : []);
    const focused = document.activeElement;
    if (!focusSegment && focused?.matches(".text-mark")) {
      focusSegment = { source: focused.parentElement.dataset.source, start: focused.dataset.start };
    }
    for (const [source, panel] of Object.entries(display.panels)) {
      const scrollTop = panel.scrollTop;
      const annotations = display.annotations[source].filter(item => endpoints.has(item.key) || shouldHighlight(item, source));
      const text = display.texts[source];
      const boundaries = [...new Set([0, text.length, ...annotations.flatMap(item => item.span)])]
        .sort((a, b) => a - b);
      const content = document.createDocumentFragment();
      for (let i = 0; i < boundaries.length - 1; i += 1) {
        const range = [boundaries[i], boundaries[i + 1]];
        const excerpt = text.slice(...range);
        const active = annotations.filter(item => overlaps(item.span, range));
        if (!active.length) {
          content.append(excerpt);
          continue;
        }
        const mark = element(content, "mark", "text-mark", excerpt);
        const found = display.annotations[source].filter(item => overlaps(item.span, range));
        const models = new Set(active.map(item => item.annotator));
        const selected = state.selection?.source === source && state.selection.range &&
          overlaps(state.selection.range, range);
        const feature = (state.mode === "feature" || state.mode === "compare") &&
          active.some(item => item.features.includes(state.feature));
        if (state.mode === "compare") mark.dataset.tone = models.size > 1 ? "both" : [...models][0];
        mark.classList.toggle("active", Boolean(selected || (feature && state.mode === "feature")));
        mark.classList.toggle("feature-evidence", Boolean(feature && state.mode === "compare"));
        mark.classList.toggle("edge-endpoint", active.some(item => endpoints.has(item.key)));
        mark.classList.toggle("overlap", found.length > 1);
        mark.tabIndex = 0;
        mark.dataset.start = range[0];
        mark.setAttribute("role", "button");
        mark.setAttribute("aria-label", `Inspect annotations for: ${excerpt.trim()}`);
        activate(d3.select(mark), () => {
          state.selection = { source, range };
          renderMarks({ source, start: range[0] });
        });
      }
      panel.replaceChildren(content);
      panel.scrollTop = scrollTop;
      if (focusSegment?.source === source) {
        const mark = panel.querySelector(`[data-start="${focusSegment.start}"]`);
        (mark ?? panel).focus({ preventScroll: true });
      }
    }
    renderSpanDetails();
    markGraphNodes(endpoints);
  }

  function selectedAnnotations() {
    const selection = state.selection;
    if (!selection?.range) return [];
    return display.annotations[selection.source].filter(item => overlaps(item.span, selection.range));
  }

  function renderSpanDetails() {
    const panel = $("span-details");
    panel.replaceChildren();
    const selection = state.selection;
    panel.hidden = !selection;
    if (!selection) return;
    const node = display.nodes.get(selection.node);
    const excerpt = selection.range ? display.texts[selection.source].slice(...selection.range) : node.quote;
    const location = { op: "Original post", a: "Reply A", b: "Reply B" }[selection.source];
    const heading = element(panel, "p");
    element(heading, "strong", "", location + " · ");
    element(heading, "q", "", excerpt);
    if (!selection.range) element(panel, "p", "muted", "The archived validation did not resolve a unique source offset.");
    const associations = selection.range ? selectedAnnotations() : [node];
    const byRun = d3.group(associations, item => `Reply ${item.side.toUpperCase()} · ${annotators[item.annotator]} run ${item.number}`);
    for (const [label, entries] of byRun) {
      const nodes = [...new Set(entries.filter(item => item.id).map(item => item.id))];
      const roles = [...new Set(entries.flatMap(item => item.roles ?? []))].map(featureLabel);
      const features = [...new Set(entries.flatMap(item => item.features))].map(featureLabel);
      const row = element(panel, "p");
      element(row, "strong", "", label);
      row.append(` · Roles ${roles.join(", ") || "—"} · Features ${features.join(", ") || "—"} · Nodes ${nodes.join(", ") || "—"}`);
    }
  }

  function markGraphNodes(endpoints) {
    const linked = new Set(selectedAnnotations().map(item => item.key).filter(Boolean));
    if (state.selection?.node) linked.add(state.selection.node);
    if (state.mode !== "plain" && state.mode !== "components") {
      for (const [key, node] of display.nodes) {
        if (node.features.includes(state.feature)) linked.add(key);
      }
    }
    d3.select("#documents").selectAll(".graph-node")
      .classed("linked", node => linked.has(node.key))
      .classed("edge-endpoint", node => endpoints.has(node.key))
      .classed("dimmed", node => display.edgePreview?.graphId === node.graphId && !endpoints.has(node.key))
      .attr("aria-pressed", node => String(linked.has(node.key)));
  }

  function renderRelationshipFilter() {
    const edges = d3.select("#documents").selectAll(".graph-edge");
    const shown = edges.filter(edge => !state.relationship || edge.type === state.relationship);
    relationshipButtons.attr("aria-pressed", type => String(type === state.relationship));
    edges.attr("display", edge => state.relationship && edge.type !== state.relationship ? "none" : null);
    const count = shown.size();
    $("relationship-count").textContent = `${count} of ${edges.size()} relationships shown`;
  }

  function previewEdge() {
    const edge = display.pointerEdge ?? display.focusedEdge ?? null;
    if (edge === display.edgePreview) return;
    const panels = Object.values(display.panels);
    if (!display.edgePreview) display.scrollBeforePreview = panels.map(panel => panel.scrollTop);
    display.edgePreview = edge;
    d3.select("#documents").selectAll(".graph-edge")
      .classed("dimmed", item => edge?.graphId === item.graphId && item !== edge);
    renderMarks();
    panels.forEach((panel, index) => {
      panel.scrollTop = display.scrollBeforePreview[index];
      if (edge) scrollToMark(panel, panel.querySelector(".edge-endpoint"));
    });
  }

  function selectNode(node) {
    state.selection = { source: node.source, range: node.span, node: node.key };
    if (state.mode === "plain") {
      state.mode = "components";
      renderAnatomy();
      d3.select("#documents").selectAll(".graph-node").filter(item => item.key === node.key)
        .node()?.focus({ preventScroll: true });
    } else {
      renderMarks();
    }
    if (node.span) {
      const panel = display.panels[node.source];
      const mark = panel.querySelector(`[data-start="${node.span[0]}"]`) ?? panel.querySelector(".text-mark.active");
      scrollToMark(panel, mark);
    }
  }

  function drawGraph(column, view) {
    const { side, annotator, number, run } = view;
    const card = element(column, "div", "graph-card");
    element(card, "p", "graph-label", `${annotators[annotator]} · Run ${number} · Argument graph`);
    if (run?.status !== "success" || !Object.keys(run.nodes).length) {
      const reason = run?.status === "success" ? "No components extracted"
        : run ? `Missing annotation · ${statusText(run.status)}` : "Missing annotation · no checkpoint";
      element(card, "p", "empty", reason);
      return;
    }

    const graphId = `${side}-${annotator}-${number}`;
    const positions = new Map();
    const groupLabels = [];
    let top = 30;
    for (const source of ["op", side]) {
      const nodes = [...display.nodes.values()].filter(node =>
        node.side === side && node.annotator === annotator && node.number === number && node.source === source);
      if (!nodes.length) continue;
      groupLabels.push({ source, y: top - 14 });
      for (const [i, node] of nodes.entries()) {
        positions.set(node.id, { ...node, graphId, x: 23 + (i % 6) * 43, y: top + Math.floor(i / 6) * 37 });
      }
      top += 37 * Math.ceil(nodes.length / 6) + 9;
    }
    const graph = element(card, "div", "graph-scroll");
    const svg = d3.select(graph).append("svg").attr("class", "graph-svg")
      .attr("viewBox", `0 0 263 ${top - 22}`).attr("role", "group")
      .attr("aria-label", `Reply ${side.toUpperCase()} graph, ${annotators[annotator]} run ${number}`);
    const markerId = type => `arrow-${graphId}-${type}`;
    const markers = svg.append("defs").selectAll("marker").data(Object.keys(relationshipColors)).join("marker")
      .attr("id", markerId).attr("viewBox", "0 -5 10 10").attr("refX", 9).attr("refY", 0)
      .attr("markerWidth", 6).attr("markerHeight", 6).attr("orient", "auto");
    markers.append("path").attr("d", "M0,-5L10,0L0,5Z").attr("fill", type => relationshipColors[type]);
    svg.selectAll("text.lane").data(groupLabels).join("text").attr("class", "lane")
      .attr("x", 9).attr("y", label => label.y)
      .text(label => label.source === "op" ? "OP components" : `Reply ${side.toUpperCase()} components`);
    const edgePath = ({ source: a, target: b, separation }) => {
      const length = Math.hypot(b.x - a.x, b.y - a.y);
      const ux = (b.x - a.x) / length;
      const uy = (b.y - a.y) / length;
      const bend = Math.min(24, length / 5) + separation;
      return `M${a.x + 12 * ux},${a.y + 12 * uy} Q${(a.x + b.x) / 2 - bend * uy},${(a.y + b.y) / 2 + bend * ux} ${b.x - 13 * ux},${b.y - 13 * uy}`;
    };
    const edgesByEndpoints = d3.group(run.edges, ([sourceId, targetId]) => `${sourceId}/${targetId}`);
    const relationships = [...edgesByEndpoints.values()].flatMap(edges =>
      edges.map(([sourceId, targetId, type, inferred], index) => ({
        source: positions.get(sourceId), target: positions.get(targetId), type, inferred, graphId,
        separation: (index - (edges.length - 1) / 2) * 16,
      })));
    const edgeLabel = edge => `${edge.source.id} → ${edge.target.id} · ${featureLabel(edge.type)} · ${edge.inferred ? "Inferred" : "Explicit"}`;
    const edges = svg.append("g").selectAll("g").data(relationships).join("g")
      .attr("class", "graph-edge").attr("data-relationship", edge => edge.type)
      .attr("tabindex", 0).attr("role", "img").attr("aria-label", edgeLabel)
      .on("pointerenter", (_, edge) => { display.pointerEdge = edge; previewEdge(); })
      .on("pointerleave", () => { display.pointerEdge = null; previewEdge(); })
      .on("focus", (_, edge) => { display.focusedEdge = edge; previewEdge(); })
      .on("blur", () => { display.focusedEdge = null; previewEdge(); });
    edges.append("path").attr("class", "graph-edge-hit").attr("d", edgePath).attr("fill", "none")
      .attr("stroke", "transparent").attr("stroke-width", 9);
    edges.append("path").attr("class", "graph-edge-line")
      .attr("d", edgePath).attr("fill", "none").attr("stroke-width", 1.8).attr("stroke-opacity", 0.8)
      .attr("stroke-dasharray", edge => edge.inferred ? "6,4" : null)
      .attr("stroke", edge => relationshipColors[edge.type]).attr("marker-end", edge => `url(#${markerId(edge.type)})`);
    edges.append("title").text(edgeLabel);
    const nodes = svg.append("g").selectAll("g").data([...positions.values()]).join("g")
      .attr("class", "graph-node").attr("role", "button").attr("tabindex", 0)
      .attr("data-node", node => node.id).attr("transform", node => `translate(${node.x},${node.y})`)
      .attr("aria-label", node => `${node.id} · ${node.roles.join(", ")}`);
    nodes.append("circle").attr("r", 12).attr("fill", node => node.source === "op" ? "#dbe5ef" : "#e9f3ef");
    nodes.append("text").attr("text-anchor", "middle").attr("dy", "0.34em").text(node => node.id);
    nodes.append("title").text(node => {
      const quote = node.span ? display.texts[node.source].slice(...node.span) : node.quote;
      return `${node.id} · ${node.roles.join(", ")}\n${quote}`;
    });
    activate(nodes, (_, node) => selectNode(node));
  }

  function makeTable(container, caption, headers) {
    const table = element(container, "table", "score-table");
    element(table, "caption", "", caption);
    const header = element(element(table, "thead"), "tr");
    for (const label of headers) element(header, "th", "", label).scope = "col";
    return element(table, "tbody");
  }

  function renderScores(pair, views) {
    const container = $("scores");
    container.replaceChildren();
    const linguistic = makeTable(container, "Linguistic features · P6 input values", ["Feature", "Reply A", "Reply B"]);
    const a = reply(pair, "a").linguistic;
    const b = reply(pair, "b").linguistic;
    for (const feature of Object.keys(a)) {
      const row = element(linguistic, "tr");
      element(row, "th", "", featureLabel(feature)).scope = "row";
      element(row, "td", "", score(a[feature]));
      element(row, "td", "", score(b[feature]));
    }
    const labels = views.map(view => `${view.side.toUpperCase()} · ${annotators[view.annotator]} ${view.number}`);
    const argumentative = makeTable(container, "Argumentative features · H10 means use valid Gemini runs",
      ["Feature", "A · H10 mean", "B · H10 mean", ...labels]);
    for (const feature of [...featureGroups.all].sort()) {
      const row = element(argumentative, "tr");
      const head = element(row, "th");
      head.scope = "row";
      const button = element(head, "button", "feature-button", featureLabel(feature));
      button.type = "button";
      button.dataset.feature = feature;
      button.setAttribute("aria-pressed", feature === state.feature);
      button.onclick = () => {
        selectFeature(feature, true);
        $("scores").querySelector(`[data-feature="${feature}"]`)?.focus({ preventScroll: true });
      };
      const [meanA, meanB, runsA, runsB] = pair.argument[feature];
      for (const [value, runs] of [[meanA, runsA], [meanB, runsB]]) {
        const cell = element(row, "td", "", score(value));
        if (runs != null) element(cell, "small", "", `${runs} valid run${runs === 1 ? "" : "s"}`);
      }
      for (const { run } of views) {
        const annotation = run?.features?.[feature];
        const cell = element(row, "td", "", score(annotation?.value));
        if (annotation && annotation.value == null) element(cell, "small", "", statusText(annotation.status));
      }
    }
  }

  function markContributions() {
    for (const family of $("contributions").querySelectorAll(".term-family")) family.classList.remove("has-feature");
    for (const button of $("contributions").querySelectorAll("button[data-feature]")) {
      const selected = button.dataset.feature === state.feature;
      button.setAttribute("aria-pressed", selected);
      if (selected) button.closest(".term-family").classList.add("has-feature");
    }
  }

  function renderDecomposition({ preserveScroll = false } = {}) {
    const pair = pairIndex.get(state.pair);
    const prediction = $("prediction");
    const contributions = $("contributions");
    const scrollTop = preserveScroll ? contributions.scrollTop : 0;
    for (const detail of contributions.querySelectorAll("details")) {
      if (detail.open) expandedContributions.add(detail.dataset.breakdown);
      else expandedContributions.delete(detail.dataset.breakdown);
    }
    prediction.replaceChildren();
    contributions.replaceChildren();
    $("hide-near-zero").disabled = !pair;
    const check = $("decomp-check");
    check.textContent = "";
    delete check.dataset.verified;
    if (!pair) {
      element(prediction, "p", "empty", "Select a matching pair to compare its predictions.");
      return;
    }
    const metrics = element(prediction, "div", "prediction-metrics");
    const change = logit(pair.p10) - logit(pair.p2);
    for (const [label, value, detail] of [
      ["H2 · Baseline", precisePercent(pair.p2), `Predicts ${pair.p2 > 0.5 ? winner(pair) : pair.aWins ? "B" : "A"}`],
      ["H10 · Augmented", precisePercent(pair.p10), `Predicts ${pair.p10 > 0.5 ? winner(pair) : pair.aWins ? "B" : "A"}`],
      ["H10 − H2", `${signed(100 * delta(pair))} pp`, `${signed(change)} log-odds`],
    ]) {
      const metric = element(metrics, "div", "prediction-metric");
      element(metric, "span", "muted", label);
      element(metric, "strong", "", value);
      element(metric, "span", "muted", detail);
    }
    const { families, rawTotal } = contributionHierarchy(pair.terms, Object.keys(reply(pair, "a").linguistic), featureGroups);
    const familyTotal = sumContributions(families);
    const verified = Math.abs(familyTotal - rawTotal) <= data.tolerance && Math.abs(familyTotal - change) <= data.tolerance;
    check.dataset.verified = String(verified);
    check.textContent = `Σ families ${signed(familyTotal)} · Actual Δ ${signed(change)} log-odds · ${verified ? "Verified" : "Mismatch"}`;

    const scaleRows = families.flatMap(family => [family, family.hidden, ...family.children.flatMap(predictor =>
      predictor.children ? [predictor, predictor.hidden, ...predictor.children] : [predictor])]);
    const maximum = d3.max(scaleRows, row => Math.abs(row.value)) || 1;
    const x = d3.scaleLinear([-maximum, maximum], [1, 99]);

    function drawTerm(parent, item, level, tag, className = "") {
      const { label, value, feature, h2, h10 } = item;
      const row = element(parent, tag, `term-row level-${level}`);
      if (className) row.classList.add(className);
      const interactive = tag === "button";
      if (interactive) {
        row.type = "button";
        row.dataset.feature = feature;
        row.onclick = () => selectFeature(feature, true);
      }
      if (h10 != null) {
        const baseline = h2 == null ? "absent" : signed(h2);
        row.title = `H2 ${baseline} · H10 ${signed(h10)} · Change ${signed(value)} log-odds`;
      } else {
        row.title = `Subtotal ${signed(value)} log-odds`;
      }
      element(row, "span", "term-label", label);
      const svg = d3.select(row).append("svg").attr("class", "term-bar").attr("viewBox", "0 0 100 12")
        .attr("preserveAspectRatio", "none").attr("aria-hidden", "true");
      svg.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", 12).attr("stroke", "#91a3ad");
      svg.append("rect").attr("x", Math.min(x(0), x(value))).attr("y", 2)
        .attr("width", Math.abs(x(value) - x(0))).attr("height", 8)
        .attr("fill", value < 0 ? "#a54338" : "#126958");
      element(row, "span", "term-number", signed(value));
    }

    function drawBreakdown(parent, item, id, level, className) {
      const details = element(parent, "details", className);
      details.dataset.breakdown = id;
      details.open = expandedContributions.has(id);
      drawTerm(details, item, level, "summary");
      for (const child of item.children) {
        if (state.hideNearZero && Math.abs(child.value) < nearZeroThreshold) continue;
        if (child.children) {
          drawBreakdown(details, child, child.feature, level + 1, "term-predictor");
        } else {
          drawTerm(details, child, level + 1, child.h2 == null ? "button" : "div");
        }
      }
      if (state.hideNearZero && item.hidden.count) {
        const unit = level === 0 ? "predictor" : "basis term";
        const { count, value } = item.hidden;
        drawTerm(details, { label: `${count} hidden ${unit}${count === 1 ? "" : "s"}`, value }, level + 1, "div", "term-remainder");
      }
    }

    for (const family of families) drawBreakdown(contributions, family, family.id, 0, "term-family");
    contributions.scrollTop = scrollTop;
    markContributions();
  }

  $("load-status").hidden = true;
  $("workspace").hidden = false;
  updateCases();
  const resize = new ResizeObserver(renderScatter);
  resize.observe($("scatter"));
}

readData().then(start).catch(error => {
  $("load-status").hidden = false;
  $("load-status").textContent = `The explorer could not open its embedded data. ${error.message}`;
  console.error(error);
});
