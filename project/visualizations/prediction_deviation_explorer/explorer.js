"use strict";

const transitions = {
  corrected: { label: "Corrected predictions", color: "#127365" },
  "both-correct": { label: "Both correct", color: "#365ba5" },
  "both-incorrect": { label: "Both incorrect", color: "#606b78" },
  introduced: { label: "Introduced errors", color: "#ad4c3d" },
};
const regimes = { short_short: "Short–Short", mixed: "Mixed", long_long: "Long–Long" };
const annotators = { gemini: "Gemini", gpt: "GPT" };
const availabilityFilters = { full: "Fully successful", shared: "Shared successful run", partial: "Partially available" };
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
const replyModels = { h2: "H2", h10: "H10" };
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
const succeeded = run => run?.status === "success";
const successfulReplies = slot => [slot?.a, slot?.b].filter(succeeded).length;
const annotationStatus = run => run?.status === "api_failed" ? "API failed" : run ? featureLabel(run.status) : "No checkpoint";

function replyJitter(key) {
  let hash = 2166136261;
  for (let i = 0; i < key.length; i += 1) hash = Math.imul(hash ^ key.charCodeAt(i), 16777619);
  return (hash >>> 0) / 0x100000000 * 2 - 1;
}

function replyPrediction(probability, outcome) {
  const predicted = probability > 0.5 ? 1 : probability < 0.5 ? 0 : null;
  return { probability, predicted, error: probability - outcome, correct: predicted == null ? null : predicted === outcome };
}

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
  const { pairs, posts, replies, featureGroups, annotationSchedule } = data;
  const pairIndex = new Map(pairs.map(pair => [pair.id, pair]));
  const state = {
    category: "corrected", pair: data.demo.pair, feature: data.demo.feature, annotator: "gemini",
    run: null, length: "", availability: "", discussion: "", axis: "change", hideNearZero: false,
    mode: data.demo.feature ? "feature" : "components", selection: null, relationship: "",
    replySide: "", replyModel: "compare", replyAxis: "probability", minimumError: 0, errorModel: "either",
  };
  const title = discussion => posts[discussion].split("\n", 1)[0];
  const reply = (pair, side) => replies[pair.discussion][pair[side]];
  const runSlots = new Map(pairs.map(pair => [pair.id, Object.fromEntries(Object.keys(annotators).map(annotator => [
    annotator, annotationSchedule[annotator].map(number => ({
      annotator, number,
      a: reply(pair, "a").runs.find(run => run.annotator === annotator && run.number === number),
      b: reply(pair, "b").runs.find(run => run.annotator === annotator && run.number === number),
    })),
  ]))]));
  const observationsByPair = new Map(pairs.map(pair => [pair.id, ["a", "b"].map(side => {
    const isA = side === "a";
    const replyId = pair[side];
    const occurrenceId = `${pair.id}/${side}`;
    const outcome = Number(pair.aWins === isA);
    const source = reply(pair, side);
    const annotationAvailability = Object.fromEntries(Object.entries(runSlots.get(pair.id)).map(([name, slots]) => [
      name, { successful: slots.filter(slot => succeeded(slot[side])).length, scheduled: slots.length },
    ]));
    return {
      occurrenceId, pairId: pair.id, replyId, side, outcome, postTitle: title(pair.discussion),
      replyKey: JSON.stringify([pair.discussion, replyId]), category: pair.category, words: source.linguistic.word_count,
      annotationAvailability, jitter: replyJitter(occurrenceId),
      h2: replyPrediction(isA ? pair.p2A : 1 - pair.p2A, outcome),
      h10: replyPrediction(isA ? pair.p10A : 1 - pair.p10A, outcome),
    };
  })]));
  const occurrencesByReply = d3.rollup([...observationsByPair.values()].flat(), rows => rows.length, row => row.replyKey);
  const winner = pair => pair.aWins ? "A" : "B";
  const pairNumber = pair => pair.id.split("#").at(-1);
  const casesByNumber = (left, right) => Number(pairNumber(left)) - Number(pairNumber(right));
  const maxChange = Math.ceil(d3.max(pairs, pair => Math.abs(delta(pair))) * 10) / 10;

  let visible = [];
  let visibleReplies = [];
  let scatterHover = null;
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
  options($("availability"), [["", "All statuses"], ...Object.entries(annotators).flatMap(([annotator, label]) =>
    Object.entries(availabilityFilters).map(([filter, description]) => [`${annotator}:${filter}`, `${label} · ${description}`]))], state.availability);
  options($("discussion"), [["", "All discussions"], ...Object.keys(posts)
    .sort((a, b) => title(a).localeCompare(title(b))).map(id => [id, `${title(id)} · ${id}`])], state.discussion);
  options($("annotator"), Object.entries(annotators), state.annotator);
  options($("reply-error-min"), [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    .map(value => [value, value ? `${Math.round(100 * value)} pp` : "Any error"]), state.minimumError);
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
  $("availability").onchange = event => setFilter("availability", event.target.value);
  $("discussion").onchange = event => setFilter("discussion", event.target.value);
  $("axis").onchange = event => { state.axis = event.target.value; renderScatter(); };
  $("case").onchange = event => selectPair(event.target.value);
  $("reply-model").onchange = event => { state.replyModel = event.target.value; renderReplyScatter(); };
  $("reply-axis").onchange = event => { state.replyAxis = event.target.value; renderReplyScatter(); };
  $("reply-error-min").onchange = event => setFilter("minimumError", Number(event.target.value));
  $("reply-error-model").onchange = event => setFilter("errorModel", event.target.value);
  $("reply-case").onchange = event => {
    const selected = visibleReplies.find(observation => observation.occurrenceId === event.target.value);
    if (selected) selectPair(selected.pairId, selected.side);
  };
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
    state.run = null;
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

  function matchesAvailability(pair, annotator, filter) {
    if (!filter) return true;
    const slots = runSlots.get(pair.id)[annotator];
    if (filter === "full") return slots.every(slot => successfulReplies(slot) === 2);
    if (filter === "shared") return slots.some(slot => successfulReplies(slot) === 2);
    return slots.some(slot => successfulReplies(slot) > 0) && slots.some(slot => successfulReplies(slot) < 2);
  }

  function pairAbsoluteError(pair) {
    // For complementary win probabilities and outcomes, both replies have the same absolute error.
    if (state.errorModel === "h2") return 1 - pair.p2;
    if (state.errorModel === "h10") return 1 - pair.p10;
    return 1 - Math.min(pair.p2, pair.p10);
  }

  function updateCases() {
    for (const button of $("matrix").querySelectorAll("button")) {
      button.setAttribute("aria-pressed", button.dataset.category === state.category);
    }
    $("all-transitions").setAttribute("aria-pressed", !state.category);
    const [availabilityAnnotator, availabilityFilter] = state.availability.split(":");
    visible = pairs.filter(pair => (!state.category || pair.category === state.category) &&
      (!state.length || pair.regime === state.length) && (!state.discussion || pair.discussion === state.discussion) &&
      matchesAvailability(pair, availabilityAnnotator, availabilityFilter) && pairAbsoluteError(pair) >= state.minimumError)
      .sort(casesByNumber);
    visibleReplies = visible.flatMap(pair => observationsByPair.get(pair.id));
    scatterHover = null;
    if (!visible.some(pair => pair.id === state.pair)) {
      state.pair = visible.find(pair => pair.id === data.demo.pair)?.id ?? visible[0]?.id ?? "";
      state.replySide = "";
      state.run = null;
      state.selection = null;
    }
    $("visible-count").textContent = `${visible.length} of ${pairs.length} pairs`;
    options($("case"), visible.length
      ? visible.map(pair => [pair.id, `#${pairNumber(pair)} · ${title(pair.discussion)}`])
      : [["", "No matching pairs"]], state.pair);
    $("case").disabled = !visible.length;
    const unique = new Set(visibleReplies.map(row => row.replyKey)).size;
    $("reply-count").textContent = `${visibleReplies.length} of ${pairs.length * 2} reply occurrences · ${unique} of ${occurrencesByReply.size} unique replies`;
    options($("reply-case"), [["", visibleReplies.length ? "Choose a reply occurrence" : "No matching replies"], ...visibleReplies.map(row => [
      row.occurrenceId, `Pair #${pairNumber(pairIndex.get(row.pairId))} · Reply ${row.side.toUpperCase()} · ${row.replyId} · ${row.postTitle}`,
    ])], selectedOccurrence());
    $("reply-case").disabled = !visibleReplies.length;
    renderScatter();
    renderReplyScatter();
    renderAnatomy();
    renderDecomposition();
  }

  function selectedOccurrence() {
    return state.replySide ? `${state.pair}/${state.replySide}` : "";
  }

  function selectPair(id, side = "") {
    if (id !== state.pair) state.run = null;
    state.pair = id;
    state.replySide = side;
    state.selection = null;
    scatterHover = null;
    $("case").value = id;
    $("reply-case").value = selectedOccurrence();
    $("scatter-tip").hidden = true;
    $("reply-tip").hidden = true;
    updatePoints();
    updateReplyPoints();
    renderAnatomy();
    renderDecomposition();
    if (side) {
      const source = display.panels[side];
      source.focus({ preventScroll: true });
      source.scrollIntoView({ block: "nearest" });
    }
  }

  function highlightScatter(pairId, side = "") {
    if (scatterHover?.pairId === pairId && scatterHover?.side === side) return;
    scatterHover = pairId ? { pairId, side } : null;
    updatePoints();
    updateReplyPoints();
  }

  function updatePoints() {
    const dots = d3.select("#scatter").selectAll(".case-dot");
    const emphasized = pair => pair.id === state.pair || pair.id === scatterHover?.pairId;
    dots.attr("r", pair => emphasized(pair) ? 6 : visible.length > 150 ? 2.8 : 4)
      .attr("fill-opacity", pair => emphasized(pair) ? 1 : visible.length > 150 ? 0.56 : 0.8)
      .attr("stroke", pair => emphasized(pair) ? "#101c26" : null)
      .attr("stroke-width", pair => emphasized(pair) ? 1.8 : null)
      .attr("aria-pressed", pair => String(pair.id === state.pair))
      .attr("tabindex", pair => pair.id === state.pair ? 0 : -1);
    dots.filter(function (pair) { return emphasized(pair) && this !== document.activeElement; }).raise();
  }

  function showTip(event, pair) {
    const tip = $("scatter-tip");
    const a = reply(pair, "a").linguistic.word_count;
    const b = reply(pair, "b").linguistic.word_count;
    tip.replaceChildren();
    element(tip, "b", "", title(pair.discussion));
    const details = [
      pair.id, `Actual Δ · A ${Number(pair.aWins)}, B ${Number(!pair.aWins)}`,
      `Actual winner’s pairwise win probability · H2 ${percent(pair.p2)}, H10 ${percent(pair.p10)}`,
      `Change · ${pp(delta(pair))}`, `A ${a} words · B ${b} words · ${regimes[pair.regime]}`,
    ];
    for (const detail of details) element(tip, "span", "", detail);
    highlightScatter(pair.id);
    positionTip(event, tip);
  }

  function positionTip(event, tip) {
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
      .attr("aria-label", "Held-out cases by the actual winner’s pairwise win probability. Use the selected pair menu to navigate cases.");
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
      .text(probability ? "H2 pairwise win probability" : "Change in pairwise win probability (H10 − H2)");
    svg.append("text").attr("class", "axis-title").attr("text-anchor", "middle")
      .attr("transform", `translate(13,${(y(0) + y(1)) / 2}) rotate(-90)`)
      .text("H10 pairwise win probability");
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
      .on("pointerleave blur", () => { $("scatter-tip").hidden = true; highlightScatter(null); });
    activate(dots, (_, pair) => selectPair(pair.id));
    updatePoints();
  }

  function updateReplyPoints() {
    const active = scatterHover ?? { pairId: state.pair, side: state.replySide };
    const related = row => row.pairId === active.pairId;
    const panel = d3.select("#reply-scatter").classed("has-hover", Boolean(scatterHover));
    const dots = panel.selectAll(".reply-dot")
      .classed("is-related", related)
      .classed("is-competing", row => related(row) && Boolean(active.side) && row.side !== active.side)
      .attr("r", row => related(row) ? 5.2 : visibleReplies.length > 260 ? 2.35 : 3.4)
      .attr("aria-pressed", row => String(row.pairId === state.pair && row.side === state.replySide))
      .attr("tabindex", row => row.pairId === state.pair ? 0 : -1);
    dots.filter(function (row) { return related(row) && this !== document.activeElement; }).raise();
  }

  function showReplyTip(event, row) {
    const tip = $("reply-tip");
    tip.replaceChildren();
    element(tip, "b", "", row.postTitle);
    element(tip, "span", "", row.pairId);
    const count = occurrencesByReply.get(row.replyKey);
    element(tip, "span", "", `Reply ${row.side.toUpperCase()} · ${row.replyId} · ${count} ${count === 1 ? "occurrence" : "occurrences"} in cohort`);
    element(tip, "span", "", `Actual delta ${row.outcome} · ${row.words} words · ${transitions[row.category].label}`);
    for (const [model, name] of Object.entries(replyModels)) {
      const { probability, predicted, error } = row[model];
      const classification = predicted == null ? "tie" : `class ${predicted}`;
      element(tip, "span", "", `${name} pairwise win ${percent(probability)} · ${classification} · error ${pp(error)}`);
    }
    const coverage = Object.entries(row.annotationAvailability)
      .map(([name, runs]) => `${annotators[name]} ${runs.successful}/${runs.scheduled}`).join(" · ");
    element(tip, "span", "", `Successful annotation runs · ${coverage}`);
    highlightScatter(row.pairId, row.side);
    positionTip(event, tip);
  }

  function renderReplyScatter() {
    $("reply-tip").hidden = true;
    if (scatterHover?.side) highlightScatter(null);
    const container = $("reply-scatter");
    if (!container.clientWidth) return;
    const models = state.replyModel === "compare" ? Object.keys(replyModels) : [state.replyModel];
    const errorAxis = state.replyAxis === "error";
    $("reply-axis-note").textContent = errorAxis
      ? "Signed error = pairwise win probability − actual delta."
      : "Each point represents a reply within a matched pair.";
    container.classList.toggle("single-model", models.length === 1);
    container.classList.toggle("dense-replies", visibleReplies.length > 260);
    container.replaceChildren();
    for (const model of models) drawReplyPlot(container, model, errorAxis);
    updateReplyPoints();
  }

  function drawReplyPlot(container, model, errorAxis) {
    const chart = element(container, "div", "reply-chart");
    chart.dataset.model = model;
    element(chart, "h3", "", replyModels[model]);
    const frame = element(chart, "div", "reply-frame");
    const { clientWidth: width, clientHeight: height } = frame;
    const plot = { left: 64, right: width - 13, top: 10, bottom: height - 39 };
    const x = d3.scaleBand([0, 1], [plot.left, plot.right]);
    const y = d3.scaleLinear(errorAxis ? [-1, 1] : [0, 1], [plot.bottom, plot.top]);
    const center = outcome => x(outcome) + x.bandwidth() / 2;
    const atProbability = (p, outcome) => y(errorAxis ? p - outcome : p);
    const svg = d3.select(frame).append("svg").attr("class", "scatter-svg")
      .attr("viewBox", `0 0 ${width} ${height}`).attr("role", "group")
      .attr("aria-label", `${replyModels[model]} ${errorAxis ? "signed prediction error" : "pairwise win probability"} by actual delta outcome`);

    svg.append("g").attr("class", "grid").attr("transform", `translate(${plot.left},0)`)
      .call(d3.axisLeft(y).ticks(4).tickSize(-(plot.right - plot.left)).tickFormat(""));
    const line = (x1, y1, x2, y2, className) => svg.append("line").attr("class", className)
      .attr("x1", x1).attr("y1", y1).attr("x2", x2).attr("y2", y2);
    const boundary = x(1);
    line(boundary, plot.top, boundary, plot.bottom, "reply-divider");
    if (errorAxis) {
      line(plot.left, y(0), plot.right, y(0), "reply-divider");
      for (const outcome of [0, 1]) {
        const threshold = atProbability(0.5, outcome);
        line(x(outcome), threshold, x(outcome) + x.bandwidth(), threshold, "reference-line reply-decision");
      }
    } else {
      line(plot.left, y(0.5), plot.right, y(0.5), "reference-line reply-decision");
    }

    svg.append("g").attr("transform", `translate(0,${plot.bottom})`)
      .call(d3.axisBottom(x).tickSizeOuter(0).tickFormat(outcome => `Δ ${outcome}`));
    svg.append("g").attr("transform", `translate(${plot.left},0)`)
      .call(d3.axisLeft(y).ticks(4).tickSizeOuter(0)
        .tickFormat(errorAxis ? value => value ? `${d3.format("+.0f")(100 * value)} pp` : "0" : d3.format(".0%")));
    svg.append("text").attr("class", "axis-title").attr("text-anchor", "middle")
      .attr("x", (plot.left + plot.right) / 2).attr("y", height - 5).text("Actual delta outcome");
    svg.append("text").attr("class", "axis-title").attr("text-anchor", "middle")
      .attr("transform", `translate(13,${(plot.top + plot.bottom) / 2}) rotate(-90)`)
      .text(errorAxis ? "Signed prediction error" : "Pairwise win probability");

    const dots = svg.append("g").selectAll("circle").data(visibleReplies, row => row.occurrenceId).join("circle")
      .attr("class", "reply-dot").attr("role", "button").attr("data-occurrence", row => row.occurrenceId)
      .attr("aria-label", row => `Reply ${row.side.toUpperCase()} ${row.replyId}, ${row.postTitle}, ${replyModels[model]} pairwise win ${percent(row[model].probability)}`)
      .attr("cx", row => center(row.outcome) + row.jitter * x.bandwidth() * 0.41)
      .attr("cy", row => y(errorAxis ? row[model].error : row[model].probability))
      .attr("fill", row => row[model].correct == null ? "#606b78" : row[model].correct ? "#11745d" : "#ae4639")
      .on("pointerenter pointermove focus", showReplyTip)
      .on("pointerleave blur", () => { $("reply-tip").hidden = true; highlightScatter(null); });
    activate(dots, (_, row) => selectPair(row.pairId, row.side));

    const regions = [[0, 0.93, "False positive"], [1, 0.93, "True positive"],
      [0, 0.08, "True negative"], [1, 0.08, "False negative"]];
    svg.append("g").attr("class", "reply-regions").selectAll("text").data(regions).join("text")
      .attr("text-anchor", "middle").attr("x", ([outcome]) => center(outcome))
      .attr("y", ([outcome, probability]) => atProbability(probability, outcome)).text(([, , label]) => label);
    if (!visibleReplies.length) {
      svg.append("text").attr("text-anchor", "middle").attr("x", boundary).attr("y", y(errorAxis ? 0.4 : 0.64))
        .text("No replies match these filters");
    }
  }

  function selectFeature(feature, bringEvidenceIntoView) {
    state.feature = feature;
    state.selection = null;
    if (state.mode !== "compare") state.mode = feature ? "feature" : "components";
    renderAnatomy();
    markContributions();
    if (bringEvidenceIntoView) {
      $("feature-provenance").scrollIntoView({ block: "nearest" });
    }
  }

  function runViews(pair) {
    const activeAnnotators = state.mode === "compare"
      ? [state.annotator, ...Object.keys(annotators).filter(name => name !== state.annotator)]
      : [state.annotator];
    const byAnnotator = runSlots.get(pair.id);
    const preferred = activeAnnotators.flatMap(name => byAnnotator[name]);
    const byNumber = d3.group(preferred, slot => slot.number);
    const numbers = [...byNumber.keys()].sort((a, b) => a - b);
    const usable = numbers.filter(number => byNumber.get(number).some(slot => successfulReplies(slot) > 0));
    if (!usable.includes(state.run)) {
      state.run = preferred.find(slot => successfulReplies(slot) === 2)?.number ??
        preferred.find(slot => successfulReplies(slot) === 1)?.number ?? null;
    }
    const menu = $("run");
    const entries = numbers.map(number => {
      const label = byNumber.get(number).map(slot => {
        const status = successfulReplies(slot) === 2 ? "both replies" : succeeded(slot.a) ? "A only"
          : succeeded(slot.b) ? "B only" : "unavailable";
        return activeAnnotators.length === 1 ? status : `${annotators[slot.annotator]} ${status}`;
      }).join(" / ");
      const option = new Option(`Run ${number} · ${label}`, number);
      option.disabled = !usable.includes(number);
      return option;
    });
    if (!usable.length) entries.unshift(new Option("No successful run", ""));
    menu.replaceChildren(...entries);
    menu.value = state.run ?? "";
    menu.disabled = !usable.length;

    return ["a", "b"].flatMap(side => activeAnnotators.map(annotator => {
      const slot = byAnnotator[annotator].find(item => item.number === state.run);
      return { side, annotator, number: state.run, scheduled: Boolean(slot), run: slot?.[side] };
    }));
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

    $("case-context").textContent = `Pair #${pairNumber(pair)} · ${pair.discussion} · ${regimes[pair.regime]} · Actual winner: Reply ${winner(pair)}` +
      (state.replySide ? ` · Focused reply ${state.replySide.toUpperCase()} (${pair[state.replySide]})` : "");
    $("annotator").value = state.annotator;
    const views = runViews(pair);
    const slots = Object.values(runSlots.get(pair.id)).flat();
    renderRunAvailability(slots);
    renderFeatureProvenance(pair, slots);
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
      const evidence = views.map(({ run }) => featureEvidence(run, state.feature));
      const placed = d3.sum(evidence, item => item.placed);
      const unplaced = d3.sum(evidence, item => item.unplaced);
      const missing = evidence.filter(item => item.observation?.value == null).length;
      summary.textContent = `${label} · ${placed ? `${placed} source link${placed === 1 ? "" : "s"}` : "No located evidence"}` +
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
      const column = element(documents, "article", source === state.replySide ? "document focused-reply" : "document");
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
    const { side, annotator, number, scheduled, run } = view;
    const card = element(column, "div", "graph-card");
    const runLabel = number == null ? "No successful run" : `Run ${number}`;
    element(card, "p", "graph-label", `${annotators[annotator]} · ${runLabel} · Argument graph`);
    if (run?.status !== "success" || !Object.keys(run.nodes).length) {
      const reason = succeeded(run) ? "No components extracted" : number == null ? "Missing annotation"
        : `Missing annotation · ${scheduled ? annotationStatus(run) : "Run not scheduled"}`;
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

  function runButton(parent, slot, panel, fromFeature = false) {
    const { annotator, number } = slot;
    const key = `${annotator}-${number}`;
    const button = element(parent, "button", "run-link", `${annotators[annotator]} run ${number}`);
    button.type = "button";
    button.dataset.run = key;
    button.disabled = !successfulReplies(slot);
    button.setAttribute("aria-pressed", state.annotator === annotator && state.run === number);
    button.onclick = () => {
      state.annotator = annotator;
      state.run = number;
      state.selection = null;
      if (fromFeature && state.mode !== "compare") state.mode = "feature";
      renderAnatomy();
      panel.querySelector(`[data-run="${key}"]`)?.focus({ preventScroll: true });
      if (fromFeature) $("annotation-summary").scrollIntoView({ block: "nearest" });
    };
  }

  function renderRunAvailability(slots) {
    const panel = $("run-availability");
    panel.replaceChildren();
    const table = element(panel, "table", "score-table run-availability");
    element(table, "caption", "", "Run availability");
    const header = element(element(table, "thead"), "tr");
    element(header, "th", "", "Reply").scope = "col";
    for (const slot of slots) {
      const head = element(header, "th");
      head.scope = "col";
      runButton(head, slot, panel);
    }
    const body = element(table, "tbody");
    for (const side of ["a", "b"]) {
      const row = element(body, "tr");
      element(row, "th", "", side.toUpperCase()).scope = "row";
      for (const slot of slots) {
        const run = slot[side];
        const cell = element(row, "td", succeeded(run) ? "run-success" : "run-missing", annotationStatus(run));
        cell.dataset.status = run?.status ?? "missing";
      }
    }
  }

  function featureEvidence(run, feature) {
    const observation = run?.features?.[feature];
    if (!observation) return { observation, placed: 0, unplaced: 0 };
    const locations = [...observation.text.map(item => item.span), ...observation.nodes.map(id => run.nodes[id]?.span)];
    const placed = locations.filter(Boolean).length;
    return { observation, placed, unplaced: locations.length - placed };
  }

  function renderFeatureProvenance(pair, slots) {
    const panel = $("feature-provenance");
    panel.replaceChildren();
    const feature = state.feature;
    const aggregate = pair.argument[feature];
    panel.hidden = !aggregate;
    if (!aggregate) return;

    const heading = element(panel, "h3", "", `${featureLabel(feature)} · H10 feature provenance`);
    heading.id = "feature-provenance-heading";
    panel.setAttribute("aria-labelledby", heading.id);
    const summary = element(panel, "p", "provenance-summary muted");
    for (const side of ["a", "b"]) {
      const { value, count } = aggregate[side];
      element(summary, "span", "", `Reply ${side.toUpperCase()} mean ${score(value)} · ${count}/${annotationSchedule.gemini.length} valid Gemini observations`);
    }
    if (aggregate.a.value != null && aggregate.b.value != null) {
      element(summary, "span", "", `A − B ${score(aggregate.a.value - aggregate.b.value)}`);
    }

    const body = makeTable(panel, "Individual run scores and evidence", ["Extraction run", "Reply A", "Reply B"]);
    body.closest("table").classList.add("provenance-table");
    for (const slot of slots) {
      const row = element(body, "tr");
      const head = element(row, "th");
      head.scope = "row";
      runButton(head, slot, panel, true);
      for (const side of ["a", "b"]) {
        const run = slot[side];
        const { observation, placed, unplaced } = featureEvidence(run, feature);
        const included = slot.annotator === "gemini" && aggregate[side].runs.includes(slot.number);
        const value = observation?.value;
        const cell = element(row, "td", "", score(value));
        cell.dataset.inH10 = String(included);
        if (value == null) {
          const reason = observation ? featureLabel(observation.status) : succeeded(run) ? "No feature score" : annotationStatus(run);
          element(cell, "small", "", reason);
          continue;
        }
        element(cell, "small", "", `${value === 0 ? "Valid zero · " : ""}${included ? "Used in H10 mean" : "Comparison score"}`);
        const links = placed ? `${placed} source link${placed === 1 ? "" : "s"}` : "No located evidence";
        element(cell, "small", "", links + (unplaced ? ` · ${unplaced} without a unique offset` : ""));
      }
    }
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
    const labels = views.map(view => `${view.side.toUpperCase()} · ${annotators[view.annotator]}${view.number == null ? "" : ` ${view.number}`}`);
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
      for (const side of ["a", "b"]) {
        const { value, count } = pair.argument[feature][side];
        const cell = element(row, "td", "", score(value));
        element(cell, "small", "", `${count} valid run${count === 1 ? "" : "s"}`);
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
    element(prediction, "p", "muted prediction-orientation", "Pairwise win probability for the actual winner");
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
  const resize = new ResizeObserver(() => {
    renderScatter();
    renderReplyScatter();
  });
  resize.observe($("scatter"));
  resize.observe($("reply-scatter"));
}

readData().then(start).catch(error => {
  $("load-status").hidden = false;
  $("load-status").textContent = `The explorer could not open its embedded data. ${error.message}`;
  console.error(error);
});
