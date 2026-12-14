"use strict";

const transitions = {
  "comparison-only": { label: "Comparison only correct", color: "#127365" },
  "both-correct": { label: "Both correct", color: "#365ba5" },
  "both-incorrect": { label: "Both incorrect", color: "#606b78" },
  "reference-only": { label: "Reference only correct", color: "#ad4c3d" },
  tie: { label: "Tie involved", color: "#796681" },
};
const presets = [
  ["H2", "H3", "Linguistic vs. argumentative"],
  ["H2", "H10", "Linguistic vs. combined"],
  ["H3", "H10", "Argumentative vs. combined"],
  ["H2", "H11", "Linguistic vs. compact quality model"],
  ["H1", "H3", "Basic controls vs. argumentative"],
  ["H2", "Latent", "Linguistic vs. latent"],
  ["H3", "Latent", "Argumentative vs. latent"],
];
const regimes = { short_short: "Both under 100 words", long_long: "Both 100 words or more", mixed: "One under 100 words, one 100 or more" };
// GPT annotations are in the data but are not used by the models, so the page shows Gemini only.
const annotators = { gemini: "Gemini" };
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
const confidenceOutcomes = {
  linguistic: { label: "H2 correct", color: "#365ba5" },
  argumentative: { label: "H3 correct", color: "#127365" },
  both: { label: "Both correct", color: "#66528e" },
  neither: { label: "Both incorrect", color: "#a54338" },
  tie: { label: "Tie involved", color: "#606b78" },
};
const readable = {
  word_count: "Word count", mean_content_word_zipf: "Mean content word frequency (Zipf)",
  log1p_reply_delay_minutes: "Log reply delay (minutes)", op_cosine: "Cosine similarity to OP",
  has_external_link: "External link", net_sentiment: "Net sentiment",
  op_relevance: "OP relevance", op_claim_reference: "OP claim reference",
};
const $ = id => document.getElementById(id);
const pageConfig = JSON.parse(document.getElementById("explorer-config")?.textContent || "{}");
const displayNames = pageConfig.modelNames ?? {};
const shortName = id => displayNames[id] ?? id;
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
const tipPercent = d3.format(".1%");
const shortScore = value => value == null ? "–" : d3.format(".2~f")(value);
const tipPoints = value => `${d3.format("+.1f")(100 * value)} pp`;
const score = value => value == null ? "Missing" : d3.format(".5~g")(value);
const logit = p => Math.log(p) - Math.log1p(-p);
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

function contributionDifferences(reference, comparison) {
  return [...new Set([...Object.keys(reference), ...Object.keys(comparison)])].map(feature => {
    const before = reference[feature] ?? null;
    const after = comparison[feature] ?? null;
    const source = before == null ? "comparison" : after == null ? "reference" : "shared";
    return { feature, before, after, source, value: (after ?? 0) - (before ?? 0) };
  });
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
  const terms = modelTerms.map(term => {
    const spline = /^(length|timing)_spline_(\d+)$/.exec(term.feature);
    const original = spline ? (spline[1] === "length" ? "word_count" : "log1p_reply_delay_minutes") : term.feature;
    return { ...term, original, basisIndex: spline ? Number(spline[2]) : -1 };
  });

  for (const [feature, basis] of d3.group(terms, term => term.original)) {
    const control = contributionControls[feature];
    const family = control ? "controls" : argumentativeFamily.get(feature) ?? "p6";
    if (family === "p6" && !linguisticFeatures.includes(feature)) {
      return null;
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

const svgNS = "http://www.w3.org/2000/svg";
const enhancedControls = [];
const syncControls = () => enhancedControls.forEach(control => control.sync());

function modelIcon(id) {
  if (!document.getElementById(`icon-${id}`)) return null;
  const svg = document.createElementNS(svgNS, "svg");
  svg.setAttribute("class", "model-icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(svgNS, "use");
  use.setAttribute("href", `#icon-${id}`);
  svg.append(use);
  return svg;
}

function withIcon(parent, id, text) {
  const icon = modelIcon(id);
  if (icon) parent.append(icon);
  element(parent, "span", "", text);
  return parent;
}

// Replaces a native select with a menu that can show model icons. The select stays the source of truth.
function iconSelect(select) {
  const wrap = document.createElement("div");
  wrap.className = "icon-select";
  select.after(wrap);
  select.hidden = true;
  const button = element(wrap, "button", "icon-select-button");
  button.type = "button";
  button.setAttribute("aria-haspopup", "listbox");
  button.setAttribute("aria-expanded", "false");
  const list = element(wrap, "ul", "icon-select-list");
  list.setAttribute("role", "listbox");
  list.hidden = true;
  const label = select.closest("label")?.firstChild?.textContent.trim() ?? "";
  const items = () => [...list.children].filter(item => item.getAttribute("aria-disabled") !== "true");

  function close(focusButton) {
    list.hidden = true;
    button.setAttribute("aria-expanded", "false");
    if (focusButton) button.focus();
  }
  function open() {
    list.hidden = false;
    button.setAttribute("aria-expanded", "true");
    (list.querySelector('[aria-selected="true"]') ?? items()[0])?.focus();
  }
  function choose(value) {
    close(true);
    if (value === select.value) return;
    select.value = value;
    select.dispatchEvent(new Event("change"));
  }
  button.onclick = () => list.hidden ? open() : close(false);
  button.onkeydown = event => {
    if (["ArrowDown", "ArrowUp"].includes(event.key)) {
      event.preventDefault();
      open();
    }
  };
  list.onkeydown = event => {
    const choices = items();
    const index = choices.indexOf(document.activeElement);
    if (event.key === "Escape") close(true);
    else if (event.key === "Tab") close(false);
    else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      choices[(index + (event.key === "ArrowDown" ? 1 : choices.length - 1)) % choices.length]?.focus();
    } else if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      if (index >= 0) choose(choices[index].dataset.value);
    }
  };
  document.addEventListener("click", event => {
    if (!wrap.contains(event.target)) close(false);
  });

  const control = {
    sync() {
      const current = select.selectedOptions[0];
      button.replaceChildren();
      withIcon(button, select.value, current?.textContent ?? "");
      button.setAttribute("aria-label", `${label}: ${current?.textContent ?? ""}`);
      const chevron = document.createElementNS(svgNS, "svg");
      chevron.setAttribute("class", "chevron");
      chevron.setAttribute("viewBox", "0 0 24 24");
      chevron.setAttribute("aria-hidden", "true");
      chevron.innerHTML = '<path d="M6 9l6 6 6-6" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>';
      button.append(chevron);
      list.replaceChildren(...[...select.options].map(option => {
        const item = withIcon(document.createElement("li"), option.value, option.textContent);
        item.setAttribute("role", "option");
        item.tabIndex = -1;
        item.dataset.value = option.value;
        item.setAttribute("aria-selected", String(option.value === select.value));
        item.setAttribute("aria-disabled", String(option.disabled));
        if (!option.disabled) item.onclick = () => choose(option.value);
        return item;
      }));
    },
  };
  enhancedControls.push(control);
  return control;
}

// Replaces a long native select with a search box. The select stays the source of truth.
function searchSelect(select, placeholder, { limit = 40, noMatch = "No matches", clearable = true } = {}) {
  const wrap = document.createElement("div");
  wrap.className = "search-select";
  select.after(wrap);
  select.hidden = true;
  const listId = `${select.id}-results`;
  const input = element(wrap, "input", "search-input");
  input.type = "search";
  input.placeholder = placeholder;
  input.autocomplete = "off";
  input.setAttribute("role", "combobox");
  input.setAttribute("aria-autocomplete", "list");
  input.setAttribute("aria-controls", listId);
  input.setAttribute("aria-expanded", "false");
  input.setAttribute("aria-label", select.closest("label")?.firstChild?.textContent.trim() ?? placeholder);
  const clear = element(wrap, "button", "search-clear", "×");
  clear.type = "button";
  clear.setAttribute("aria-label", "Clear the search and show all");
  const list = element(wrap, "ul", "search-results");
  list.id = listId;
  list.setAttribute("role", "listbox");
  list.hidden = true;
  let choices = [];
  let shown = [];
  let active = -1;

  const currentLabel = () => select.value ? select.selectedOptions[0]?.textContent ?? "" : "";
  function highlight(index) {
    active = index;
    [...list.querySelectorAll('[role="option"]')].forEach((item, i) => item.setAttribute("aria-selected", String(i === index)));
    const item = list.querySelectorAll('[role="option"]')[index];
    if (item) {
      input.setAttribute("aria-activedescendant", item.id);
      item.scrollIntoView({ block: "nearest" });
    } else input.removeAttribute("aria-activedescendant");
  }
  function render() {
    const query = input.value.trim().toLowerCase();
    const matches = query && input.value !== currentLabel() ? choices.filter(choice => choice.label.toLowerCase().includes(query)) : choices;
    shown = matches.slice(0, limit);
    list.replaceChildren(...shown.map((choice, i) => {
      const item = document.createElement("li");
      item.id = `${listId}-${i}`;
      item.setAttribute("role", "option");
      item.textContent = choice.label;
      item.onmousedown = event => event.preventDefault();
      item.onclick = () => choose(choice.value);
      return item;
    }));
    if (!matches.length) element(list, "li", "search-note", noMatch);
    else if (matches.length > limit) {
      element(list, "li", "search-note", `Showing ${limit} of ${matches.length.toLocaleString()}. Type to narrow the list.`);
    }
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
    highlight(-1);
  }
  function close() {
    list.hidden = true;
    input.setAttribute("aria-expanded", "false");
    input.removeAttribute("aria-activedescendant");
  }
  function choose(value) {
    close();
    if (value !== select.value) {
      select.value = value;
      select.dispatchEvent(new Event("change"));
    }
    control.sync();
    input.value = currentLabel();
  }
  input.onfocus = () => { input.select(); render(); };
  input.oninput = render;
  input.onblur = () => { close(); input.value = currentLabel(); };
  input.onkeydown = event => {
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      if (list.hidden) render();
      const step = event.key === "ArrowDown" ? 1 : -1;
      highlight(shown.length ? (active + step + shown.length) % shown.length : -1);
    } else if (event.key === "Enter") {
      event.preventDefault();
      if (active >= 0) choose(shown[active].value);
      else if (shown.length === 1) choose(shown[0].value);
    } else if (event.key === "Escape") {
      close();
      input.value = currentLabel();
    }
  };
  clear.onclick = () => choose("");
  const control = {
    sync() {
      choices = [...select.options].filter(option => option.value).map(option => ({ value: option.value, label: option.textContent }));
      if (document.activeElement !== input) input.value = currentLabel();
      clear.hidden = !clearable || !select.value;
    },
  };
  enhancedControls.push(control);
  return control;
}

// Replaces a short native select with a sliding segmented control.
function segmentedSelect(select) {
  const wrap = document.createElement("div");
  wrap.className = "segmented";
  wrap.setAttribute("role", "radiogroup");
  select.after(wrap);
  select.hidden = true;
  const thumb = element(wrap, "span", "segmented-thumb");
  let buttons = [];
  // Options can be replaced later (the run switch), so buttons are rebuilt to match them.
  function build() {
    buttons.forEach(button => button.remove());
    buttons = [...select.options].map(option => {
      const button = element(wrap, "button", "", option.textContent);
      button.type = "button";
      button.setAttribute("role", "radio");
      button.onclick = () => {
        if (option.value === select.value) return;
        select.value = option.value;
        control.sync();
        select.dispatchEvent(new Event("change"));
      };
      return button;
    });
    wrap.style.setProperty("--segments", Math.max(1, buttons.length));
  }
  build();
  const control = {
    sync() {
      if (buttons.length !== select.options.length) build();
      const index = Math.max(0, select.selectedIndex);
      thumb.style.transform = `translateX(${index * 100}%)`;
      thumb.hidden = select.selectedIndex < 0;
      buttons.forEach((button, i) => {
        const option = select.options[i];
        button.textContent = option.textContent;
        button.title = option.title;
        button.className = option.className;
        button.setAttribute("aria-checked", String(i === index && select.selectedIndex >= 0));
        button.disabled = select.disabled || option.disabled;
      });
    },
  };
  enhancedControls.push(control);
  return control;
}

async function readData(id) {
  const payload = $(id);
  const bytes = Uint8Array.from(atob(payload.textContent), value => value.charCodeAt(0));
  payload.remove();
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).json();
}

function start(data) {
  const { pairs, posts, replies, featureGroups, annotationSchedule, models } = data;
  const pairIndex = new Map(pairs.map(pair => [pair.id, pair]));
  const registry = new Map(models.map(model => [model.id, model]));
  const availableModels = models.filter(model => model.coverage > 0).map(model => model.id);
  const commonPairs = pairs.filter(pair => availableModels.every(model => pair.predictions[model]));
  const isTraining = data.dataset === "train";
  const datasetLabel = isTraining ? "Training pairs" : "Test pairs";
  const comparisonPresets = data.comparisonPresets ?? (isTraining ? [
    ["H2", "H3", "Linguistic vs. argumentative"], ["H2", "H10", "Linguistic vs. combined"],
    ["H2", "E1", "Linguistic vs. static weighting"], ["E1", "E3", "Static vs. length-adaptive weighting"],
    ["E3", "E4", "Length vs. length and confidence"], ["E4", "E5", "With vs. without annotation reliability"],
    ["H10", "E5", "Feature fusion vs. full adaptive weighting"],
    ["H2", "E6", "Linguistic vs. raw confidence selection"], ["E6", "E7", "Raw vs. calibrated confidence"],
    ["E6", "E8", "Raw vs. learned confidence multipliers"],
  ] : presets);
  const ensembleModels = isTraining ? availableModels.filter(id => pairs.some(pair => pair.predictions[id]?.weights)) : [];
  const [defaultReference, defaultComparison] = pageConfig.defaultModels ?? data.defaultModels ?? ["H2", "H10"];
  // The team page can name its own opening example for the test pairs (by pair number).
  const configured = !isTraining && pageConfig.demo
    ? pairs.find(pair => pair.id.split("#").at(-1) === String(pageConfig.demo.pair)) : null;
  const demo = configured ? { pair: configured.id, feature: pageConfig.demo.feature ?? data.demo.feature } : data.demo;
  const state = {
    reference: defaultReference, comparison: defaultComparison, cohort: "overlap",
    category: "", pair: demo.pair, feature: demo.feature, annotator: "gemini",
    run: null, length: "", availability: "", discussion: "", axis: "probability", hideNearZero: true,
    mode: demo.feature ? "feature" : "components", selection: null, relationship: "",
    replySide: "", minimumError: 0,
    weightModel: ensembleModels.includes("E3") ? "E3" : ensembleModels[0],
    decisiveConfidenceOnly: true,
  };
  if (!availableModels.includes(state.reference) || !availableModels.includes(state.comparison)) {
    [state.reference, state.comparison] = availableModels;
    state.category = "";
  }
  if (!state.comparison) throw new Error("At least two frozen models are needed for comparison.");
  const selectedModels = () => [state.reference, state.comparison];
  const reference = pair => pair.predictions[state.reference];
  const comparison = pair => pair.predictions[state.comparison];
  const modelName = id => displayNames[id] ?? `${id} · ${registry.get(id).label}`;
  const delta = pair => comparison(pair).win - reference(pair).win;
  const categoryFor = pair => {
    const a = reference(pair).credit;
    const b = comparison(pair).credit;
    if (a === 0.5 || b === 0.5) return "tie";
    return a ? (b ? "both-correct" : "reference-only") : (b ? "comparison-only" : "both-incorrect");
  };
  const categoryLabel = category => category === "comparison-only" ? `Only ${shortName(state.comparison)} correct`
    : category === "reference-only" ? `Only ${shortName(state.reference)} correct` : transitions[category].label;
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
      replyKey: JSON.stringify([pair.discussion, replyId]), words: source.linguistic.word_count,
      annotationAvailability, jitter: replyJitter(occurrenceId),
      models: Object.fromEntries(Object.entries(pair.predictions).map(([id, prediction]) => [
        id, replyPrediction(isA ? prediction.a : 1 - prediction.a, outcome),
      ])),
    };
  })]));
  const occurrencesByReply = d3.rollup([...observationsByPair.values()].flat(), rows => rows.length, row => row.replyKey);
  const winner = pair => pair.aWins ? "A" : "B";
  const pairNumber = pair => pair.id.split("#").at(-1);
  const casesByNumber = (left, right) => Number(pairNumber(left)) - Number(pairNumber(right));
  let comparable = [];
  let counts = new Map();
  let maxChange = 0.1;
  let visible = [];
  let pairSearchSource = null;
  let visibleReplies = [];
  let scatterHover = null;
  let display;
  const expandedContributions = new Set();

  $("cohort").textContent = `${isTraining ? "Training" : "Test"} set · ${pairs.length.toLocaleString()} pairs · ${Object.keys(posts).length.toLocaleString()} discussions`;
  $("evaluation-cohort").value = state.cohort;
  $("axis").value = state.axis;
  $("hide-near-zero").checked = state.hideNearZero;
  $("ensemble-weights").hidden = !ensembleModels.length;
  $("confidence-comparison").hidden = !ensembleModels.length;
  $("confidence-disagreements").checked = true;
  $("confidence-disagreements").onchange = event => {
    state.decisiveConfidenceOnly = event.target.checked;
    renderConfidenceScatter();
  };
  options($("weight-model"), ensembleModels.map(id => [id, modelName(id)]), state.weightModel);
  $("weight-model").onchange = event => { state.weightModel = event.target.value; renderWeights(); };
  $("manual-h3").oninput = renderManualBlend;
  for (const button of document.querySelectorAll("#matrix button, #tie-filter")) {
    const category = button.dataset.category;
    button.style.setProperty("--transition", transitions[category].color);
    button.onclick = () => setFilter("category", state.category === category ? "" : category);
  }
  $("all-transitions").onclick = () => setFilter("category", "");
  $("reference-model").onchange = event => changeModels(event.target.value, state.comparison);
  $("comparison-model").onchange = event => changeModels(state.reference, event.target.value);
  $("swap-models").onclick = () => changeModels(state.comparison, state.reference);
  $("model-preset").onchange = event => {
    if (event.target.value) changeModels(...event.target.value.split("/"));
  };
  $("evaluation-cohort").onchange = event => {
    state.cohort = event.target.value;
    refreshComparison();
  };
  const regimeCounts = d3.rollup(pairs, cases => cases.length, pair => pair.regime);
  options($("length"), [["", "All lengths"], ...Object.entries(regimes)
    .map(([regime, label]) => [regime, `${label} (${(regimeCounts.get(regime) ?? 0).toLocaleString()})`])], state.length);
  options($("availability"), [["", "All statuses"], ...Object.entries(annotators).flatMap(([annotator, label]) =>
    Object.entries(availabilityFilters).map(([filter, description]) => [`${annotator}:${filter}`, `${label} · ${description}`]))], state.availability);
  setErrorSlider(state.minimumError);
  options($("feature"), [["", "Choose a feature"], ...[...featureGroups.all].sort()
    .map(feature => [feature, featureLabel(feature)])], state.feature);
  $("relationship-filters").replaceChildren();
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
      display.pointerNode = null;
      display.focusedNode = null;
      previewEdge();
    });
  relationshipButtons.filter(Boolean).append("svg").attr("class", "relationship-arrow")
    .attr("viewBox", "0 0 24 10").attr("aria-hidden", "true")
    .append("path").attr("d", "M0,4H17V0L24,5L17,10V6H0Z").attr("fill", "currentColor");
  relationshipButtons.append("span").text(type => type ? featureLabel(type) : "All types");

  $("length").onchange = event => setFilter("length", event.target.value);
  $("availability").onchange = event => setFilter("availability", event.target.value);
  $("axis").onchange = event => { state.axis = event.target.value; renderScatter(); };
  $("pair-search").onchange = event => findPair(event.target.value);
  $("clear-pair").onclick = () => selectPair("");
  $("scatter").closest("section").addEventListener("click", event => {
    if (!state.pair || event.target.closest("button, input, select, label, a, .search-select, .case-dot")) return;
    selectPair("");
  });
  // Both sliders set one filter. Redrawing takes up to a second, so the labels follow the drag
  // and the filter applies on release.
  for (const slider of document.querySelectorAll(".error-range")) {
    slider.oninput = event => setErrorSlider(Number(event.target.value) / 100);
    slider.onchange = event => setFilter("minimumError", Number(event.target.value) / 100);
  }
  $("reply-search").onchange = event => findReply(event.target.value);
  $("clear-reply").onclick = () => selectPair("");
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
  $("run").onchange = event => {
    state.run = Number(event.target.value);
    state.selection = null;
    renderAnatomy();
  };

  function changeModels(first, second) {
    if (first === second || !availableModels.includes(first) || !availableModels.includes(second)) return;
    state.reference = first;
    state.comparison = second;
    refreshComparison();
  }

  function refreshComparison() {
    const selected = selectedModels();
    // The team page fixes this line to its credits.
    if (!$("comparison-subtitle").hasAttribute("data-fixed")) {
      $("comparison-subtitle").textContent = `${datasetLabel} · ${shortName(state.reference)} vs. ${shortName(state.comparison)}`;
    }
    for (const [id, current, opposite] of [
      ["reference-model", state.reference, state.comparison], ["comparison-model", state.comparison, state.reference],
    ]) {
      const menu = $(id);
      options(menu, models.map(model => [model.id, `${modelName(model.id)}${model.coverage ? "" : " · unavailable"}`]), current);
      for (const option of menu.options) option.disabled = option.value === opposite || !registry.get(option.value).coverage;
    }
    const preset = $("model-preset");
    const presetId = selected.join("/");
    options(preset, [["", "Custom comparison"], ...comparisonPresets.map(([a, b, label]) => [
      `${a}/${b}`, `${displayNames[a] && displayNames[b] ? `${shortName(a)} vs. ${shortName(b)}` : label}${availableModels.includes(a) && availableModels.includes(b) ? "" : " · unavailable"}`,
    ])], comparisonPresets.some(([a, b]) => `${a}/${b}` === presetId) ? presetId : "");
    for (const option of [...preset.options].slice(1)) {
      option.disabled = !option.value.split("/").every(model => availableModels.includes(model));
    }

    const overlap = pairs.filter(pair => reference(pair) && comparison(pair));
    comparable = state.cohort === "common" ? commonPairs : overlap;
    counts = d3.rollup(comparable, cases => cases.length, categoryFor);
    maxChange = Math.max(0.1, Math.ceil((d3.max(comparable, pair => Math.abs(delta(pair))) ?? 0) * 10) / 10);
    const chosen = pairIndex.get(state.pair);
    if (chosen && comparable.includes(chosen)) {
      if (state.category && categoryFor(chosen) !== state.category) state.category = "";
      if (pairAbsoluteError(chosen) < state.minimumError) {
        state.minimumError = 0;
        setErrorSlider(0);
      }
    }
    if (state.category && !counts.get(state.category)) state.category = "";

    const missing = pairs.length - overlap.length;
    $("cohort-detail").textContent = `${comparable.length.toLocaleString()} ${isTraining ? "training" : "test"} pairs` +
      (missing ? ` · ${missing.toLocaleString()} left out because a selected model has no prediction` : "");
    if (ensembleModels.includes(state.comparison)) state.weightModel = state.comparison;
    else if (ensembleModels.includes(state.reference)) state.weightModel = state.reference;
    $("weight-model").value = state.weightModel ?? "";
    $("matrix").setAttribute("aria-label", `${shortName(state.reference)} versus ${shortName(state.comparison)} prediction correctness`);
    for (const [id, model] of [["matrix-reference", state.reference], ["matrix-comparison", state.comparison]]) {
      $(id).replaceChildren();
      withIcon($(id), model, shortName(model));
    }
    for (const button of $("matrix").querySelectorAll("button")) {
      const category = button.dataset.category;
      button.querySelector(".quadrant-count").textContent = counts.get(category) ?? 0;
      button.querySelector(".quadrant-label").textContent = categoryLabel(category);
      button.disabled = !counts.get(category);
    }
    const ties = counts.get("tie") ?? 0;
    $("tie-filter").hidden = !ties;
    $("tie-filter").textContent = `Tie involved · ${ties}`;
    syncControls();
    renderComparisonSummary(ties);
    updateCases();
  }

  function renderComparisonSummary(ties) {
    const decisive = comparable.length - ties;
    const agreement = (counts.get("both-correct") ?? 0) + (counts.get("both-incorrect") ?? 0);
    const firstAccuracy = d3.mean(comparable, pair => reference(pair).credit);
    const secondAccuracy = d3.mean(comparable, pair => comparison(pair).credit);
    const refMean = d3.mean(comparable, pair => reference(pair).win);
    const compMean = d3.mean(comparable, pair => comparison(pair).win);
    const centered = comparable.map(pair => [reference(pair).win - refMean, comparison(pair).win - compMean]);
    const denominator = Math.sqrt(d3.fsum(centered, ([a]) => a * a) * d3.fsum(centered, ([, b]) => b * b));
    const correlation = denominator ? d3.fsum(centered, ([a, b]) => a * b) / denominator : undefined;
    const deviations = comparable.map(delta);
    const summary = $("model-summary");
    summary.replaceChildren();
    const percentage = value => value == null ? "—" : percent(value);
    const tieNote = `${ties} tie-involved pairs excluded from decision agreement. Ties earn half credit in accuracy.`;
    const [first, second] = [state.reference, state.comparison];
    for (const [heading, metrics] of [
      ["Accuracy", [
        [shortName(first), percentage(firstAccuracy), tieNote, first, { share: firstAccuracy, chance: true }],
        [shortName(second), percentage(secondAccuracy), tieNote, second, { share: secondAccuracy, chance: true }],
        ["Difference", comparable.length ? pp(secondAccuracy - firstAccuracy) : "—", "", "", {}],
      ]],
      ["Agreement", [
        ["Same prediction", percentage(decisive ? agreement / decisive : undefined), tieNote, "",
          { share: decisive ? agreement / decisive : null }],
        ["Different prediction", percentage(decisive ? (decisive - agreement) / decisive : undefined), tieNote, "",
          { share: decisive ? (decisive - agreement) / decisive : null }],
      ]],
      ["Probabilities", [
        ["Mean change", comparable.length ? pp(d3.mean(deviations)) : "—",
          `Average change in the probability given to the reply that won, ${shortName(second)} minus ${shortName(first)}.`],
        ["Correlation", correlation == null ? "—" : correlation.toFixed(3),
          "Pearson correlation of the two models’ probabilities for the reply that won."],
      ]],
    ]) {
      const group = element(summary, "section", "metric-group");
      element(group, "h3", "", heading);
      const withBars = metrics.some(metric => metric.length > 4);
      const list = element(group, "dl", withBars ? "accuracy-list" : "");
      for (const [label, value, hint, model, { share, chance } = {}] of metrics) {
        const item = element(list, "div", "metric");
        const term = element(item, "dt");
        if (model) withIcon(term, model, label);
        else term.textContent = label;
        if (withBars) {
          const track = element(item, "dd", share == null ? "accuracy-bar empty" : "accuracy-bar");
          track.setAttribute("aria-hidden", "true");
          if (share != null) {
            element(track, "span", "accuracy-fill").style.width = `${100 * share}%`;
          }
          if (share != null && chance) {
            track.title = "The mark shows 50%, the accuracy of random guessing.";
            element(track, "span", "chance-mark");
          }
        }
        const amount = element(item, "dd", "", value);
        if (hint) term.title = amount.title = hint;
      }
    }
  }

  function renderWeights() {
    if (!ensembleModels.length) return;
    const estimates = visible.map(pair => pair.predictions[state.weightModel]).filter(item => item?.weights);
    const plot = $("weight-plot");
    plot.replaceChildren();
    const coefficients = estimates[0]?.weightKind === "logit_coefficients";
    const hard = estimates[0]?.weightKind === "hard_selection";
    $("weight-detail").textContent = hard ? "Base models selected across visible training validation pairs."
      : coefficients ? "H3 logit coefficients by validation pair. Each fold uses a fixed pair of stacking coefficients."
        : "Learned H3 probability weights across visible training validation pairs.";
    if (!estimates.length) {
      element(plot, "p", "empty", "No estimated weights match these filters.");
      renderSelectedWeight();
      return;
    }
    const values = estimates.map(item => item.weights[1]);
    const domain = coefficients ? [Math.min(0, ...values), Math.max(1, ...values)] : [0, 1];
    const x = d3.scaleLinear(domain, [39, 387]);
    const bins = hard ? [0, 1].map((value, index) => ({ x0: index * .5 + .10, x1: index * .5 + .40,
      length: values.filter(item => item === value).length })) : d3.bin().domain(domain).thresholds(x.ticks(20))(values);
    const y = d3.scaleLinear([0, d3.max(bins, bin => bin.length)], [76, 6]);
    const svg = d3.select(plot).append("svg").attr("viewBox", "0 0 400 100").attr("role", "img")
      .attr("aria-label", `Distribution of ${state.weightModel} ${hard ? "base selections" : coefficients ? "H3 stacking coefficients" : "H3 probability weights"}`);
    svg.selectAll("rect").data(bins).join("rect").attr("x", bin => x(bin.x0) + .5).attr("y", bin => y(bin.length))
      .attr("width", bin => Math.max(0, x(bin.x1) - x(bin.x0) - 1)).attr("height", bin => y(0) - y(bin.length))
      .attr("fill", "#127365").append("title").text(bin => `${bin.length} pairs`);
    const axis = d3.axisBottom(x).ticks(5).tickFormat(coefficients ? d3.format(".2f") : d3.format(".0%"));
    if (hard) axis.tickValues([.25, .75]).tickFormat(value => value < .5 ? "H2" : "H3");
    svg.append("g").attr("transform", "translate(0,76)").call(axis);
    svg.append("g").attr("transform", "translate(39,0)").call(d3.axisLeft(y).ticks(3).tickSizeOuter(0));
    renderSelectedWeight();
  }

  function renderSelectedWeight() {
    if (!ensembleModels.length) return;
    const pair = pairIndex.get(state.pair);
    const prediction = pair?.predictions[state.weightModel];
    const format = prediction?.weightKind === "logit_coefficients" ? signed : percent;
    if (prediction?.weightKind === "hard_selection") {
      $("pair-weight").textContent = `Pair #${pairNumber(pair)} · Outer fold ${pair.fold} · Selected ${prediction.weights[1] ? "H3" : "H2"}`;
    } else {
      $("pair-weight").textContent = prediction?.weights
        ? `Pair #${pairNumber(pair)} · Outer fold ${pair.fold} · H2 ${format(prediction.weights[0])} · H3 ${format(prediction.weights[1])}`
        : "Select a comparable pair to inspect its model reliance.";
    }
    renderManualBlend();
  }

  function renderManualBlend() {
    if (!isTraining) return;
    const pair = pairIndex.get(state.pair);
    const weight = Number($("manual-h3").value);
    const first = pair?.predictions.H2;
    const second = pair?.predictions.H3;
    $("manual-h3").disabled = !first || !second;
    if (!first || !second) {
      $("manual-result").textContent = "Select a training pair with both H2 and H3 predictions.";
      return;
    }
    const p = first.a + weight * (second.a - first.a);
    $("manual-result").textContent = `Exploratory preview · H2 weight ${percent(1-weight)} · H3 weight ${percent(weight)} · ` +
      `Pairwise win probability A ${percent(p)} and B ${percent(1-p)}`;
  }

  function confidenceOutcome(pair) {
    const a = pair.predictions.H2.credit;
    const b = pair.predictions.H3.credit;
    if (a === .5 || b === .5) return "tie";
    if (a && b) return "both";
    if (a) return "linguistic";
    return b ? "argumentative" : "neither";
  }

  function renderConfidenceScatter() {
    if (!ensembleModels.length) return;
    $("confidence-tip").hidden = true;
    const plot = $("confidence-plot");
    plot.replaceChildren();
    const rows = visible.filter(pair => pair.predictions.H2 && pair.predictions.H3)
      .map(pair => ({ pair, outcome: confidenceOutcome(pair) }))
      .filter(row => !state.decisiveConfidenceOnly || row.outcome === "linguistic" || row.outcome === "argumentative");
    $("confidence-count").textContent = `${rows.length.toLocaleString()} ${state.decisiveConfidenceOnly ? "decisive disagreements" : "pairs"}`;
    const legend = $("confidence-legend");
    legend.replaceChildren();
    const keys = state.decisiveConfidenceOnly ? ["linguistic", "argumentative"] : Object.keys(confidenceOutcomes);
    for (const key of keys) {
      const { label, color } = confidenceOutcomes[key];
      element(legend, "span", "confidence-key", label).style.setProperty("--confidence-color", color);
    }
    element(legend, "span", "reply-threshold", "Equal confidence");

    const left = 52, top = 12, span = 276, bottom = top + span;
    const x = d3.scaleLinear([0, .5], [left, left + span]);
    const y = d3.scaleLinear([0, .5], [bottom, top]);
    const svg = d3.select(plot).append("svg").attr("class", "scatter-svg")
      .attr("viewBox", "0 0 342 333").attr("role", "group")
      .attr("aria-label", "H2 and H3 absolute probability margins. Select a point to open the argument inspector.");
    svg.append("g").attr("class", "grid").attr("transform", `translate(${left},0)`)
      .call(d3.axisLeft(y).ticks(5).tickSize(-span).tickFormat(""));
    svg.append("line").attr("class", "reference-line confidence-boundary").attr("x1", x(0)).attr("x2", x(.5))
      .attr("y1", y(0)).attr("y2", y(.5));
    const ticks = value => `${Math.round(value * 100)} pp`;
    svg.append("g").attr("transform", `translate(0,${bottom})`).call(d3.axisBottom(x).ticks(5).tickFormat(ticks));
    svg.append("g").attr("transform", `translate(${left},0)`).call(d3.axisLeft(y).ticks(5).tickFormat(ticks));
    svg.append("text").attr("class", "axis-title").attr("text-anchor", "middle").attr("x", left + span / 2)
      .attr("y", 325).text("Linguistic confidence margin (H2)");
    svg.append("text").attr("class", "axis-title").attr("text-anchor", "middle")
      .attr("transform", `translate(11,${top + span / 2}) rotate(-90)`).text("Argumentative confidence margin (H3)");
    if (!rows.length) {
      svg.append("text").attr("text-anchor", "middle").attr("x", x(.25)).attr("y", y(.3)).text("No pairs match these filters");
    }
    const margin = (pair, base) => Math.abs(pair.predictions[base].a - .5);
    const dots = svg.append("g").selectAll("circle").data(rows, row => row.pair.id).join("circle")
      .attr("class", "confidence-dot").attr("role", "button").attr("data-pair", row => row.pair.id)
      .attr("cx", row => x(margin(row.pair, "H2"))).attr("cy", row => y(margin(row.pair, "H3")))
      .attr("fill", row => confidenceOutcomes[row.outcome].color)
      .attr("aria-label", row => `Pair ${pairNumber(row.pair)}. ${confidenceOutcomes[row.outcome].label}. Open argument inspector.`)
      .on("pointerenter pointermove focus", (event, { pair, outcome }) => {
        const tip = $("confidence-tip");
        tip.replaceChildren();
        element(tip, "b", "", title(pair.discussion));
        element(tip, "span", "", `Pair #${pairNumber(pair)} · ${confidenceOutcomes[outcome].label}`);
        const preciseMargin = base => `${(100 * margin(pair, base)).toFixed(2)} pp`;
        element(tip, "span", "", `Margin · H2 ${preciseMargin("H2")} · H3 ${preciseMargin("H3")}`);
        for (const name of ["E6", "E7", "E8"]) {
          const estimate = pair.predictions[name];
          if (estimate) element(tip, "span", "", `${name} selected ${estimate.weights[1] ? "H3" : "H2"}`);
        }
        positionTip(event, tip);
      }).on("pointerleave blur", () => { $("confidence-tip").hidden = true; });
    activate(dots, (_, row) => {
      selectPair(row.pair.id);
      const inspector = $("anatomy-heading");
      inspector.focus({ preventScroll: true });
      inspector.scrollIntoView({ block: "start" });
    });
    updateConfidenceSelection();
  }

  function updateConfidenceSelection() {
    if (!ensembleModels.length) return;
    const dots = d3.select("#confidence-plot").selectAll(".confidence-dot");
    const selected = row => row.pair.id === state.pair;
    const tabStop = dots.filter(selected).node() ?? dots.node();
    dots.attr("r", row => selected(row) ? 5 : 2.3).attr("fill-opacity", row => selected(row) ? 1 : .55)
      .attr("stroke", row => selected(row) ? "#101c26" : null).attr("stroke-width", 1.5)
      .attr("aria-pressed", row => String(selected(row))).attr("tabindex", function () { return this === tabStop ? 0 : -1; });
    dots.filter(function (row) { return selected(row) && this !== document.activeElement; }).raise();
  }

  // Selecting a pair from the search clears the scatter filters if they hide it.
  function findPair(id) {
    if (!id) return selectPair("");
    if (!visible.some(pair => pair.id === id)) {
      Object.assign(state, { category: "", length: "", discussion: "" });
      $("length").value = "";
      state.pair = id;
      state.pairCleared = false;
      updateCases();
    }
    selectPair(id);
  }

  // Same as findPair, for one reply; also clears the minimum-error filter if it hides the reply.
  function findReply(occurrenceId) {
    if (!occurrenceId) return selectPair("");
    const [pairId, side] = [occurrenceId.slice(0, occurrenceId.lastIndexOf("/")), occurrenceId.slice(occurrenceId.lastIndexOf("/") + 1)];
    if (!visible.some(pair => pair.id === pairId)) {
      Object.assign(state, { category: "", length: "", discussion: "", minimumError: 0 });
      $("length").value = "";
      setErrorSlider(0);
      state.pair = pairId;
      state.pairCleared = false;
      updateCases();
    }
    selectPair(pairId, side);
  }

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

  function setErrorSlider(value) {
    for (const slider of document.querySelectorAll(".error-range")) slider.value = String(Math.round(100 * value));
    for (const label of document.querySelectorAll(".error-value")) label.textContent = `${Math.round(100 * value)} pp`;
  }

  function pairAbsoluteError(pair) {
    // For complementary win probabilities and outcomes, both replies have the same absolute error.
    // The larger of the two models' misses, so a pair stays if either model missed by the threshold.
    return 1 - Math.min(reference(pair).win, comparison(pair).win);
  }

  function updateCases() {
    for (const button of $("matrix").querySelectorAll("button")) {
      button.setAttribute("aria-pressed", button.dataset.category === state.category);
    }
    $("tie-filter").setAttribute("aria-pressed", state.category === "tie");
    $("all-transitions").setAttribute("aria-pressed", !state.category);
    const [availabilityAnnotator, availabilityFilter] = state.availability.split(":");
    visible = comparable.filter(pair => (!state.category || categoryFor(pair) === state.category) &&
      (!state.length || pair.regime === state.length) && (!state.discussion || pair.discussion === state.discussion) &&
      matchesAvailability(pair, availabilityAnnotator, availabilityFilter) && pairAbsoluteError(pair) >= state.minimumError)
      .sort(casesByNumber);
    visibleReplies = visible.flatMap(pair => observationsByPair.get(pair.id));
    scatterHover = null;
    if (!state.pairCleared && !visible.some(pair => pair.id === state.pair)) {
      state.pair = visible.find(pair => pair.id === demo.pair)?.id ?? visible[0]?.id ?? "";
      state.replySide = "";
      state.run = null;
      state.selection = null;
    }
    $("visible-count").textContent = `${visible.length} of ${comparable.length} comparable pairs`;
    if (state.pairCleared) state.pair = "";
    if (pairSearchSource !== comparable) {
      pairSearchSource = comparable;
      const ordered = [...comparable].sort(casesByNumber);
      options($("pair-search"), [["", "No pair selected"], ...ordered
        .map(pair => [pair.id, `#${pairNumber(pair)} · ${title(pair.discussion)}`])], state.pair);
      options($("reply-search"), [["", "No reply selected"], ...ordered.flatMap(pair => observationsByPair.get(pair.id))
        .map(row => [row.occurrenceId, `#${pairNumber(pairIndex.get(row.pairId))} · Reply ${row.side.toUpperCase()} · ${row.postTitle}`])], selectedOccurrence());
    }
    $("pair-search").value = state.pair;
    $("reply-search").value = selectedOccurrence();
    $("clear-pair").disabled = !state.pair;
    $("clear-reply").disabled = !state.pair;
    syncControls();
    const unique = new Set(visibleReplies.map(row => row.replyKey)).size;
    $("reply-count").textContent = `${visibleReplies.length} of ${pairs.length * 2} reply occurrences · ${unique} of ${occurrencesByReply.size} unique replies`;
    renderScatter();
    renderReplyScatter();
    renderAnatomy();
    renderDecomposition();
    renderWeights();
    renderConfidenceScatter();
  }

  function selectedOccurrence() {
    return state.replySide ? `${state.pair}/${state.replySide}` : "";
  }

  function selectPair(id, side = "") {
    if (id !== state.pair) state.run = null;
    state.pair = id;
    state.pairCleared = !id;
    $("clear-pair").disabled = !id;
    $("clear-reply").disabled = !id;
    $("pair-search").value = id;
    state.replySide = side;
    state.selection = null;
    scatterHover = null;
    $("reply-search").value = selectedOccurrence();
    syncControls();
    $("scatter-tip").hidden = true;
    $("reply-tip").hidden = true;
    $("confidence-tip").hidden = true;
    updatePoints();
    updateReplyPoints();
    renderAnatomy();
    renderDecomposition();
    renderSelectedWeight();
    updateConfidenceSelection();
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

  // Shared by both scatters: title, the two replies, each model's prediction, and the difference.
  function fillPairTip(tip, pair, hoveredSide = "") {
    tip.replaceChildren();
    element(tip, "div", "tip-title", title(pair.discussion));
    const sides = element(tip, "div", "tip-line");
    for (const side of ["a", "b"]) {
      if (side === "b") element(sides, "span", "tip-separator", "•");
      const won = winner(pair) === side.toUpperCase();
      const words = reply(pair, side).linguistic.word_count.toLocaleString();
      const classes = ["tip-reply", won ? "won" : "", side === hoveredSide ? "hovered" : ""].filter(Boolean).join(" ");
      element(sides, "span", classes, `${side.toUpperCase()}${won ? " (won delta)" : ""} (${words} words)`);
    }
    for (const model of selectedModels()) {
      const prediction = pair.predictions[model];
      const line = element(tip, "div", "tip-line");
      const chance = { a: prediction.a, b: 1 - prediction.a };
      const other = prediction.side === "a" ? "b" : "a";
      withIcon(line, model, `${shortName(model)}: ${prediction.side
        ? `predicted ${prediction.side.toUpperCase()} (${tipPercent(chance[prediction.side])}) over ${other.toUpperCase()} (${tipPercent(chance[other])})`
        : "tie (50.0% each)"}`);
      if (prediction.side) {
        const right = prediction.side.toUpperCase() === winner(pair);
        const mark = element(line, "span", `tip-mark ${right ? "right" : "wrong"}`, right ? "✓" : "✗");
        mark.setAttribute("aria-label", right ? "correct" : "incorrect");
      }
    }
    const change = delta(pair);
    const diff = element(tip, "div", "tip-line");
    element(diff, "span", "", "Diff:");
    element(diff, "span", change > 0 ? "tip-gain" : change < 0 ? "tip-loss" : "", tipPoints(change));
    element(tip, "div", "tip-id", pair.id);
  }

  // Mouse clicks also focus a dot; only keyboard focus should open its tooltip.
  const mouseFocus = event => event.type === "focus" && !event.currentTarget.matches(":focus-visible");

  function showTip(event, pair) {
    if (mouseFocus(event)) return;
    const tip = $("scatter-tip");
    fillPairTip(tip, pair);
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
    const probability = state.axis === "probability";
    const [first, second] = [shortName(state.reference), shortName(state.comparison)];
    $("scatter-note").textContent = probability
      ? `Each dot is a pair of replies. Its position shows the probability each model gave to the reply that won. Dots above the diagonal are pairs where ${second} gave the winner more probability than ${first}.`
      : `Each dot is a pair of replies, grouped by which model was correct. Its position shows how much more probability one model gave to the reply that won.`;
    const margin = probability ? { left: 56, right: 14, top: 22, bottom: 48 } : { left: 14, right: 14, top: 8, bottom: 48 };
    const svg = d3.select(container).append("svg").attr("class", "scatter-svg")
      .attr("viewBox", `0 0 ${width} ${height}`).attr("role", "group")
      .attr("aria-label", `${datasetLabel}. Win probability for the reply that won. Use the pair search to find a case.`);
    const line = (x1, y1, x2, y2) => svg.append("line").attr("class", "reference-line")
      .attr("x1", x1).attr("y1", y1).attr("x2", x2).attr("y2", y2);
    const axisTitle = (text, model, transform, anchor = "middle") => {
      const group = svg.append("g").attr("transform", transform);
      const label = group.append("text").attr("class", "axis-title").attr("text-anchor", anchor).text(text);
      if (model && document.getElementById(`icon-${model}`)) {
        const length = label.node().getComputedTextLength();
        const start = anchor === "middle" ? -length / 2 : anchor === "end" ? -length : 0;
        group.append("use").attr("class", "axis-icon").attr("href", `#icon-${model}`)
          .attr("x", start - 19).attr("y", -12).attr("width", 15).attr("height", 15);
      }
    };
    const plotMiddle = (margin.left + width - margin.right) / 2;
    let cx;
    let cy;
    let labels = null;

    if (probability) {
      const x = d3.scaleLinear([0, 1], [margin.left, width - margin.right]);
      const y = d3.scaleLinear([0, 1], [height - margin.bottom, margin.top]);
      const quadrants = [
        { key: "comparison-only", lowX: 0, lowY: 0.5 },
        { key: "both-correct", lowX: 0.5, lowY: 0.5 },
        { key: "both-incorrect", lowX: 0, lowY: 0 },
        { key: "reference-only", lowX: 0.5, lowY: 0 },
      ];
      svg.append("g").selectAll("rect").data(quadrants).join("rect")
        .attr("class", "case-quadrant").attr("data-category", row => row.key)
        .attr("x", row => x(row.lowX)).attr("width", x(0.5) - x(0))
        .attr("y", row => y(row.lowY + 0.5)).attr("height", y(0) - y(0.5))
        .attr("fill", row => transitions[row.key].color)
        .attr("fill-opacity", row => row.key === state.category ? 0.11 : 0.045);
      svg.append("g").attr("class", "grid").attr("transform", `translate(${margin.left},0)`)
        .call(d3.axisLeft(y).ticks(4).tickSize(-(width - margin.left - margin.right)).tickFormat(""));
      line(x.range()[0], y(0.5), x.range()[1], y(0.5));
      line(x(0.5), y(0), x(0.5), y(1));
      line(x(0), y(0), x(1), y(1)).attr("stroke-opacity", 0.48);
      svg.append("g").attr("transform", `translate(0,${y(0)})`)
        .call(d3.axisBottom(x).ticks(width < 520 ? 4 : 8).tickSizeOuter(0).tickFormat(d3.format(".0%")));
      svg.append("g").attr("transform", `translate(${margin.left},0)`)
        .call(d3.axisLeft(y).ticks(4).tickSizeOuter(0).tickFormat(d3.format(".0%")));
      axisTitle(`${first} win probability`, state.reference, `translate(${plotMiddle},${height - 8})`);
      axisTitle(`${second} win probability`, state.comparison, `translate(14,${(y(0) + y(1)) / 2}) rotate(-90)`);
      cx = pair => x(reference(pair).win);
      cy = pair => y(comparison(pair).win);
      labels = quadrants.map(row => ({
        key: row.key, x: x(row.lowX + 0.25), y: row.lowY ? y(1) + 12 : y(0) - 6, anchor: "middle",
      }));
    } else {
      const rows = ["comparison-only", "both-correct", "both-incorrect", "reference-only"];
      if (counts.get("tie")) rows.push("tie");
      const x = d3.scaleLinear([-maxChange, maxChange], [margin.left, width - margin.right]);
      const band = d3.scaleBand(rows, [margin.top, height - margin.bottom]).paddingInner(0.08);
      svg.append("g").selectAll("rect").data(rows).join("rect")
        .attr("class", "case-quadrant").attr("data-category", row => row)
        .attr("x", margin.left).attr("width", width - margin.left - margin.right)
        .attr("y", row => band(row)).attr("height", band.bandwidth())
        .attr("fill", row => transitions[row].color)
        .attr("fill-opacity", row => row === state.category ? 0.11 : 0.045);
      line(x(0), margin.top, x(0), height - margin.bottom);
      svg.append("g").attr("transform", `translate(0,${height - margin.bottom})`)
        .call(d3.axisBottom(x).ticks(width < 520 ? 4 : 8).tickSizeOuter(0)
          .tickFormat(p => p === 0 ? "0" : `${d3.format("+.0f")(p * 100)} pp`));
      axisTitle(`← ${first} gave the winner more`, null, `translate(${margin.left},${height - 8})`, "start");
      axisTitle(`${second} gave the winner more →`, null, `translate(${width - margin.right},${height - 8})`, "end");
      const spread = Math.max(0, band.bandwidth() - 30);
      cx = pair => x(delta(pair));
      cy = pair => band(categoryFor(pair)) + 22 + (replyJitter(pair.id) + 1) / 2 * spread;
      labels = rows.map(row => ({ key: row, x: margin.left + 6, y: band(row) + 14, anchor: "start" }));
    }

    if (!visible.length) {
      svg.append("text").attr("text-anchor", "middle").attr("x", plotMiddle)
        .attr("y", height / 2).text("No pairs match these filters");
    }
    const dots = svg.append("g").selectAll("circle").data(visible, pair => pair.id).join("circle")
      .attr("class", "case-dot").attr("role", "button")
      .attr("aria-label", pair => `Pair ${pairNumber(pair)}, ${title(pair.discussion)}, ${pp(delta(pair))}`)
      .attr("data-pair", pair => pair.id)
      .attr("cx", cx).attr("cy", cy)
      .attr("fill", pair => transitions[categoryFor(pair)].color)
      .on("pointerenter pointermove focus", showTip)
      .on("pointerleave blur", () => { $("scatter-tip").hidden = true; highlightScatter(null); });
    activate(dots, (_, pair) => selectPair(state.pair === pair.id ? "" : pair.id));
    svg.append("g").attr("class", "case-quadrant-labels").selectAll("text").data(labels).join("text")
      .attr("x", row => row.x).attr("y", row => row.y).attr("text-anchor", row => row.anchor)
      .text(row => `${categoryLabel(row.key)} · ${counts.get(row.key) ?? 0}`);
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
    if (mouseFocus(event)) return;
    const tip = $("reply-tip");
    fillPairTip(tip, pairIndex.get(row.pairId), row.side);
    highlightScatter(row.pairId, row.side);
    positionTip(event, tip);
  }

  function renderReplyScatter() {
    $("reply-tip").hidden = true;
    if (scatterHover?.side) highlightScatter(null);
    const container = $("reply-scatter");
    if (!container.clientWidth) return;
    const models = selectedModels();
    $("reply-axis-note").textContent = "Each point is one reply. Hover to see its pair.";
    container.classList.toggle("dense-replies", visibleReplies.length > 260);
    container.replaceChildren();
    for (const model of models) drawReplyPlot(container, model);
    updateReplyPoints();
  }

  function drawReplyPlot(container, model) {
    const chart = element(container, "div", "reply-chart");
    chart.dataset.model = model;
    withIcon(element(chart, "h3", "reply-chart-title"), model, shortName(model));
    const frame = element(chart, "div", "reply-frame");
    const { clientWidth: width, clientHeight: height } = frame;
    const plot = { left: 64, right: width - 13, top: 10, bottom: height - 39 };
    const x = d3.scaleBand([0, 1], [plot.left, plot.right]);
    const y = d3.scaleLinear([0, 1], [plot.bottom, plot.top]);
    const center = outcome => x(outcome) + x.bandwidth() / 2;
    const atProbability = p => y(p);
    const svg = d3.select(frame).append("svg").attr("class", "scatter-svg")
      .attr("viewBox", `0 0 ${width} ${height}`).attr("role", "group")
      .attr("aria-label", `${shortName(model)} win probability by actual delta outcome`);

    svg.append("g").attr("class", "grid").attr("transform", `translate(${plot.left},0)`)
      .call(d3.axisLeft(y).ticks(4).tickSize(-(plot.right - plot.left)).tickFormat(""));
    const line = (x1, y1, x2, y2, className) => svg.append("line").attr("class", className)
      .attr("x1", x1).attr("y1", y1).attr("x2", x2).attr("y2", y2);
    const boundary = x(1);
    line(boundary, plot.top, boundary, plot.bottom, "reply-divider");
    line(plot.left, y(0.5), plot.right, y(0.5), "reference-line reply-decision");

    svg.append("g").attr("transform", `translate(0,${plot.bottom})`)
      .call(d3.axisBottom(x).tickSizeOuter(0).tickFormat(outcome => `Δ ${outcome}`));
    svg.append("g").attr("transform", `translate(${plot.left},0)`)
      .call(d3.axisLeft(y).ticks(4).tickSizeOuter(0)
        .tickFormat(d3.format(".0%")));
    svg.append("text").attr("class", "axis-title").attr("text-anchor", "middle")
      .attr("x", (plot.left + plot.right) / 2).attr("y", height - 5).text("Actual delta outcome");
    svg.append("text").attr("class", "axis-title").attr("text-anchor", "middle")
      .attr("transform", `translate(13,${(plot.top + plot.bottom) / 2}) rotate(-90)`)
      .text("Win probability");

    const dots = svg.append("g").selectAll("circle").data(visibleReplies, row => row.occurrenceId).join("circle")
      .attr("class", "reply-dot").attr("role", "button").attr("data-occurrence", row => row.occurrenceId)
      .attr("aria-label", row => `Reply ${row.side.toUpperCase()} ${row.replyId}, ${row.postTitle}, ${shortName(model)} pairwise win ${percent(row.models[model].probability)}`)
      .attr("cx", row => center(row.outcome) + row.jitter * x.bandwidth() * 0.41)
      .attr("cy", row => y(row.models[model].probability))
      .attr("fill", row => row.models[model].correct == null ? "#606b78" : row.models[model].correct ? "#11745d" : "#ae4639")
      .on("pointerenter pointermove focus", showReplyTip)
      .on("pointerleave blur", () => { $("reply-tip").hidden = true; highlightScatter(null); });
    activate(dots, (_, row) => selectPair(row.pairId, row.side));

    const regions = [[0, 0.93, "False positive"], [1, 0.93, "True positive"],
      [0, 0.08, "True negative"], [1, 0.08, "False negative"]];
    svg.append("g").attr("class", "reply-regions").selectAll("text").data(regions).join("text")
      .attr("text-anchor", "middle").attr("x", ([outcome]) => center(outcome))
      .attr("y", ([, probability]) => atProbability(probability)).text(([, , label]) => label);
    if (!visibleReplies.length) {
      svg.append("text").attr("text-anchor", "middle").attr("x", boundary).attr("y", y(0.64))
        .text("No replies match these filters");
    }
  }

  function selectFeature(feature, bringEvidenceIntoView) {
    state.feature = feature;
    state.selection = null;
    if (feature) state.mode = "feature";
    renderAnatomy();
    markContributions();
    if (bringEvidenceIntoView) {
      $("feature-provenance").scrollIntoView({ block: "nearest" });
    }
  }

  function runViews(pair) {
    const activeAnnotators = ["gemini"];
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
      const slot = byNumber.get(number)[0];
      const option = new Option(`Run ${number}`, number);
      option.disabled = !usable.includes(number);
      const both = successfulReplies(slot) === 2;
      option.className = option.disabled ? "unavailable" : both ? "" : "partial";
      option.title = both ? "Annotated for both replies"
        : succeeded(slot.a) ? "This run failed for reply B" : succeeded(slot.b) ? "This run failed for reply A"
          : "This run failed for both replies";
      return option;
    });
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
    for (const control of ["highlight", "feature", "run"]) $(control).disabled = !pair;
    document.querySelector(".feature-control").hidden = state.mode !== "feature";
    if (!pair) {
      $("case-context").textContent = "Select a matching pair to inspect its arguments.";
      display = undefined;
      return;
    }

    $("case-context").textContent = `Pair #${pairNumber(pair)} · ${pair.discussion} · ${regimes[pair.regime]} · Actual winner: Reply ${winner(pair)}` +
      (state.replySide ? ` · Focused reply ${state.replySide.toUpperCase()} (${pair[state.replySide]})` : "");
    const views = runViews(pair);
    const slots = Object.values(runSlots.get(pair.id)).flat();
    renderFeatureOptions(views, pair);
    renderFeatureProvenance(pair, slots);
    syncControls();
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
      const evidence = views.map(({ run }) => featureEvidence(run, state.feature));
      const placed = d3.sum(evidence, item => item.placed);
      const unplaced = d3.sum(evidence, item => item.unplaced);
      const missing = evidence.filter(item => item.observation?.value == null).length;
      summary.textContent = `${placed ? `${placed} highlighted passage${placed === 1 ? "" : "s"} in this run` : "No passages located for this feature"}` +
        (unplaced ? ` · ${unplaced} without a unique offset` : "") +
        (missing ? ` · No score for ${missing === views.length ? "either reply" : "one reply"} in this run` : "");
    } else if (state.mode === "feature") {
      summary.textContent = "Choose an argumentative feature or click its contribution.";
    } else {
      const failed = views.filter(view => view.run?.status !== "success").map(view => `reply ${view.side.toUpperCase()}`);
      summary.textContent = "Highlighted passages are the claims and reasons Gemini found in this run." +
        (failed.length ? ` This run failed for ${failed.join(" and ")}.` : "");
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
        const outcome = element(head, "span", "reply-outcome");
        element(outcome, "span", won ? "delta-badge won" : "delta-badge", won ? "Δ Received a delta" : "No delta");
        element(outcome, "span", "muted", `${words.toLocaleString()} words`);
      }
      const text = element(column, "div", "source-text");
      text.dataset.source = source;
      text.tabIndex = 0;
      text.setAttribute("aria-label", heading);
      display.panels[source] = text;
      if (source !== "op") {
        for (const view of views.filter(view => view.side === source)) drawGraph(column, view);
      } else {
        element(column, "p", "graph-hint", "Each reply’s graph shows the points Gemini found and how they connect. " +
          "Hover over a point or an arrow to see its text, and click a point to select it.");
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
    const endpoints = new Set(previewKeys(display.edgePreview));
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
        // Yellow marks only what the user selected; the chosen feature's evidence keeps the normal highlight.
        mark.classList.toggle("active", Boolean(selected));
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
    const featureNodes = new Set(state.mode === "feature" ? [...display.nodes]
      .filter(([, node]) => node.features.includes(state.feature)).map(([key]) => key) : []);
    // When a node is previewed, the nodes it connects to stay at full strength.
    const preview = display.edgePreview;
    const neighbours = new Set(preview && !preview.target ? d3.select("#documents").selectAll(".graph-edge").data()
      .filter(edge => edge.graphId === preview.graphId && (edge.source.key === preview.key || edge.target.key === preview.key))
      .flatMap(edge => [edge.source.key, edge.target.key]) : []);
    d3.select("#documents").selectAll(".graph-node")
      .classed("linked", node => linked.has(node.key))
      .classed("feature-node", node => featureNodes.has(node.key) && !linked.has(node.key))
      .classed("edge-endpoint", node => endpoints.has(node.key))
      .classed("dimmed", node => display.edgePreview?.graphId === node.graphId && !endpoints.has(node.key) && !neighbours.has(node.key))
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

  // A preview is either an arrow (highlights both ends) or a node (highlights that node and its arrows).
  function previewKeys(preview) {
    if (!preview) return [];
    return preview.source && preview.target ? [preview.source.key, preview.target.key] : [preview.key];
  }

  function previewEdge() {
    const edge = display.pointerEdge ?? display.pointerNode ?? display.focusedEdge ?? display.focusedNode ?? null;
    if (edge === display.edgePreview) return;
    const panels = Object.values(display.panels);
    if (!display.edgePreview) display.scrollBeforePreview = panels.map(panel => panel.scrollTop);
    display.edgePreview = edge;
    const isNode = Boolean(edge && !edge.target);
    const touches = item => isNode && (item.source.key === edge.key || item.target.key === edge.key);
    d3.select("#documents").selectAll(".graph-edge")
      .classed("previewed", item => item === edge || touches(item))
      .classed("dimmed", item => edge?.graphId === item.graphId && item !== edge && !touches(item));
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
    if (run?.status !== "success" || !Object.keys(run.nodes ?? {}).length) {
      const reason = succeeded(run) ? (isTraining ? "Argument graphs and highlights are only available for the test pairs" : "No components extracted") : number == null ? "Missing annotation"
        : `This run failed for this reply (${scheduled ? annotationStatus(run).toLowerCase() : "not scheduled"})`;
      element(card, "p", "empty", reason);
      return;
    }

    const graphId = `${side}-${annotator}-${number}`;
    const positions = new Map();
    const groupLabels = [];
    // Drawn at 1 unit per pixel: nodes keep a fixed size and each row holds as many as fit the
    // card's width, so the whole graph shows at once without scrolling.
    const width = Math.max(263, card.clientWidth - 2);
    const [step, rowStep] = [50, 62];
    const perRow = Math.max(6, Math.floor((width - 46) / step) + 1);
    let top = 58;
    for (const source of ["op", side]) {
      const nodes = [...display.nodes.values()].filter(node =>
        node.side === side && node.annotator === annotator && node.number === number && node.source === source);
      if (!nodes.length) continue;
      groupLabels.push({ source, y: top - 14 });
      for (const [i, node] of nodes.entries()) {
        positions.set(node.id, { ...node, graphId, x: 23 + (i % perRow) * step, y: top + Math.floor(i / perRow) * rowStep });
      }
      top += rowStep * Math.ceil(nodes.length / perRow) + 9;
    }
    const graph = element(card, "div", "graph-scroll");
    const svg = d3.select(graph).append("svg").attr("class", "graph-svg")
      .attr("viewBox", `0 0 ${width} ${top - 22}`).attr("role", "group")
      .attr("aria-label", `Reply ${side.toUpperCase()} graph, ${annotators[annotator]} run ${number}`);
    const markerId = type => `arrow-${graphId}-${type}`;
    const markers = svg.append("defs").selectAll("marker").data(Object.keys(relationshipColors)).join("marker")
      .attr("id", markerId).attr("viewBox", "0 -5 10 10").attr("refX", 9).attr("refY", 0)
      // Sized in pixels rather than stroke widths, so bold arrows keep the same arrowhead.
      .attr("markerUnits", "userSpaceOnUse").attr("markerWidth", 11).attr("markerHeight", 11).attr("orient", "auto");
    markers.append("path").attr("d", "M0,-5L10,0L0,5Z").attr("fill", type => relationshipColors[type]);
    // Arrows within a row arc above it, higher for longer spans, so they nest instead of piling up
    // on the row line. Arrows between rows keep a gentle bend. Each end leaves the node along the curve.
    const edgePath = ({ source: a, target: b, separation }) => {
      const length = Math.hypot(b.x - a.x, b.y - a.y);
      const ux = (b.x - a.x) / length;
      const uy = (b.y - a.y) / length;
      let cx;
      let cy;
      if (Math.abs(a.y - b.y) < 1) {
        const height = Math.min(rowStep * 0.75, 10 + length * 0.16) + Math.abs(separation);
        [cx, cy] = [(a.x + b.x) / 2, a.y - 2 * height];
      } else {
        const bend = Math.min(24, length / 5) + separation;
        [cx, cy] = [(a.x + b.x) / 2 - bend * uy, (a.y + b.y) / 2 + bend * ux];
      }
      const toward = (from, x, y, distance) => {
        const size = Math.hypot(x - from.x, y - from.y) || 1;
        return [from.x + distance * (x - from.x) / size, from.y + distance * (y - from.y) / size];
      };
      const [sx, sy] = toward(a, cx, cy, 12);
      const [ex, ey] = toward(b, cx, cy, 13);
      return `M${sx},${sy} Q${cx},${cy} ${ex},${ey}`;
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
    // Row labels go on top of the arrows, with a halo so arcs passing behind them stay readable.
    svg.append("g").selectAll("text").data(groupLabels).join("text").attr("class", "lane")
      .attr("x", 9).attr("y", label => label.y)
      .text(label => label.source === "op" ? "OP components" : `Reply ${side.toUpperCase()} components`);
    nodes.append("circle").attr("r", 12).attr("fill", node => node.source === "op" ? "#dbe5ef" : "#e9f3ef");
    nodes.append("text").attr("text-anchor", "middle").attr("dy", "0.34em").text(node => node.id);
    nodes.append("title").text(node => {
      const quote = node.span ? display.texts[node.source].slice(...node.span) : node.quote;
      return `${node.id} · ${node.roles.join(", ")}\n${quote}`;
    });
    nodes.on("pointerenter", (_, node) => { display.pointerNode = node; previewEdge(); })
      .on("pointerleave", () => { display.pointerNode = null; previewEdge(); })
      .on("focus", (_, node) => { display.focusedNode = node; previewEdge(); })
      .on("blur", () => { display.focusedNode = null; previewEdge(); });
    activate(nodes, (_, node) => selectNode(node));
  }

  function makeTable(container, caption, headers) {
    const table = element(container, "table", "score-table");
    element(table, "caption", "", caption);
    const header = element(element(table, "thead"), "tr");
    for (const label of headers) element(header, "th", "", label).scope = "col";
    return element(table, "tbody");
  }

  function featureEvidence(run, feature) {
    const observation = run?.features?.[feature];
    if (!observation) return { observation, placed: 0, unplaced: 0 };
    const locations = [...observation.text.map(item => item.span), ...observation.nodes.map(id => run.nodes[id]?.span)];
    const placed = locations.filter(Boolean).length;
    return { observation, placed, unplaced: locations.length - placed };
  }

  // Lists features by how many passages Gemini marked for them in the run shown (Reply A + Reply B).
  // A newly selected pair starts on its most frequent feature; the opening example keeps its configured one.
  function renderFeatureOptions(views, pair) {
    const counts = new Map([...featureGroups.all].map(feature =>
      [feature, d3.sum(views, ({ run }) => featureEvidence(run, feature).placed)]));
    const ordered = [...featureGroups.all].sort((a, b) => counts.get(b) - counts.get(a) || featureLabel(a).localeCompare(featureLabel(b)));
    if (pair.id !== featurePairId) {
      featurePairId = pair.id;
      if (counts.get(ordered[0]) > 0) state.feature = ordered[0];
    }
    options($("feature"), [["", "Choose a feature"], ...ordered.map(feature =>
      [feature, `${featureLabel(feature)} (${counts.get(feature)})`])], state.feature);
  }

  let featurePairId = demo.pair;

  const listJoin = items => items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`;

  // Spells out the score each reply gets for the chosen feature and the runs behind it.
  function renderFeatureProvenance(pair, slots) {
    const line = $("feature-provenance");
    line.replaceChildren();
    const feature = state.feature;
    const aggregate = pair.argument[feature];
    line.hidden = state.mode !== "feature" || !aggregate;
    if (line.hidden) return;
    const kind = featureGroups.counts?.includes(feature) ? "count" : featureGroups.quality?.includes(feature) ? "rating" : "presence";
    const head = element(line, "span", "feature-line-head");
    element(head, "b", "", featureLabel(feature));
    head.append(" · The models use each reply’s average across Gemini’s runs.");
    const geminiSlots = slots.filter(slot => slot.annotator === "gemini");
    for (const side of ["a", "b"]) {
      const runs = geminiSlots.map(slot => ({ number: slot.number, value: featureEvidence(slot[side], feature).observation?.value }));
      const valid = runs.filter(run => run.value != null);
      const failed = runs.filter(run => run.value == null).map(run => `run ${run.number}`);
      const row = element(line, "span", "feature-line-row");
      element(row, "b", "", `Reply ${side.toUpperCase()}${winner(pair) === side.toUpperCase() ? " (won the delta)" : ""}: `);
      const values = valid.map(run => shortScore(run.value));
      const average = shortScore(aggregate[side].value);
      if (!valid.length) row.append("no run produced a score");
      else if (kind === "presence") {
        row.append(`found in ${valid.filter(run => run.value > 0).length} of ${valid.length} run${valid.length === 1 ? "" : "s"} (score ${average})`);
      } else if (kind === "rating") {
        row.append(`rated ${average} on average · runs rated ${listJoin(values)}`);
      } else {
        row.append(`${average} on average · runs found ${listJoin(values)}`);
      }
      if (failed.length) row.append(` · ${listJoin(failed)} failed`);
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
    const argumentative = makeTable(container, "Argumentative features · Means use valid Gemini runs",
      ["Feature", "A · Gemini mean", "B · Gemini mean", ...labels]);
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
    $("hide-near-zero").disabled = true;
    const check = $("decomp-check");
    check.textContent = "";
    delete check.dataset.verified;
    if (!pair) {
      element(prediction, "p", "empty", "Select a matching pair to compare its predictions.");
      return;
    }
    // The same pair details as the scatter tooltips: title, the two replies, and the pair ID.
    const pairSummary = element(prediction, "div", "pair-summary");
    element(pairSummary, "div", "tip-title", title(pair.discussion)).title = title(pair.discussion);
    const sides = element(pairSummary, "div", "tip-line");
    for (const side of ["a", "b"]) {
      if (side === "b") element(sides, "span", "tip-separator", "•");
      const won = winner(pair) === side.toUpperCase();
      element(sides, "span", won ? "tip-reply won" : "tip-reply",
        `${side.toUpperCase()}${won ? " (won delta)" : ""} (${reply(pair, side).linguistic.word_count.toLocaleString()} words)`);
    }
    element(pairSummary, "div", "tip-id", pair.id);
    element(prediction, "p", "muted prediction-orientation", "Probability each model gave the reply that won");
    const metrics = element(prediction, "div", "prediction-metrics");
    const before = reference(pair);
    const after = comparison(pair);
    const change = logit(after.win) - logit(before.win);
    const outcome = (parent, prediction) => {
      if (!prediction.side) return void element(parent, "span", "muted predicted", "Tie (50.0% each)");
      const right = prediction.side.toUpperCase() === winner(pair);
      // The mark sits in its own column, so it stays beside the text when the text wraps.
      const line = element(parent, "span", `predicted ${right ? "right" : "wrong"}`);
      const chance = { a: prediction.a, b: 1 - prediction.a };
      const other = prediction.side === "a" ? "b" : "a";
      element(line, "span", "predicted-text",
        `Predicted ${prediction.side.toUpperCase()} (${tipPercent(chance[prediction.side])}) over ${other.toUpperCase()} (${tipPercent(chance[other])})`);
      const mark = element(line, "span", "tip-mark", right ? "✓" : "✗");
      mark.setAttribute("aria-label", right ? "correct" : "incorrect");
    };
    for (const [model, label, value, detail] of [
      [state.reference, shortName(state.reference), precisePercent(before.win), before],
      [state.comparison, shortName(state.comparison), precisePercent(after.win), after],
      [null, "Diff", `${signed(100 * delta(pair))} pp`, null],
    ]) {
      const metric = element(metrics, "div", "prediction-metric");
      if (!model) metric.title = `${shortName(state.comparison)} minus ${shortName(state.reference)}`;
      const name = element(metric, "span", "muted metric-name");
      if (model) withIcon(name, model, label);
      else name.textContent = label;
      element(metric, "strong", "", value);
      if (detail) outcome(metric, detail);
      else element(metric, "span", "muted predicted", `${shortName(state.comparison)} − ${shortName(state.reference)}`);
    }
    const terms = before.terms && after.terms ? contributionDifferences(before.terms, after.terms) : null;
    const hierarchy = terms && contributionHierarchy(terms, Object.keys(reply(pair, "a").linguistic), featureGroups);
    if (!hierarchy || !Number.isFinite(change)) {
      check.textContent = "Exact feature decomposition unavailable for this model pair.";
      return;
    }
    const { families, rawTotal } = hierarchy;
    const familyTotal = sumContributions(families);
    const labels = { shared: "Shared features", comparison: `${shortName(state.comparison)}-only terms`, reference: `${shortName(state.reference)}-only terms removed` };
    const subtotals = Object.keys(labels).map(source => sumContributions(terms.filter(term => term.source === source)));
    const verified = Math.abs(familyTotal - rawTotal) <= data.tolerance && Math.abs(familyTotal - change) <= data.tolerance &&
      Math.abs(d3.fsum(subtotals) - familyTotal) <= data.tolerance;
    check.dataset.verified = String(verified);
    const possessive = name => name.endsWith("s") ? `${name}’` : `${name}’s`;
    check.textContent = `Each bar shows how much a group of features moved ${possessive(shortName(state.comparison))} prediction compared with ` +
      `${possessive(shortName(state.reference))}. Green bars moved it toward the reply that won; red bars moved it away.`;
    // The bars should add up to the change between the models; say so only when they don't.
    if (!verified) element(check, "span", "decomp-warning", "These bars do not add up to the difference between the two models.");
    $("hide-near-zero").disabled = false;
    const header = element(contributions, "div", "term-header");
    element(header, "span", "", "Feature group");
    element(header, "span");
    const unit = element(header, "span", "unit", "Log-odds");
    unit.title = "Models add up evidence on the log-odds scale, so these values sum exactly to the difference between " +
      "the two models. Positive values favour the reply that won. Equal steps are equal amounts of evidence, " +
      "but they do not translate into a fixed number of percentage points.";

    const scaleRows = families.flatMap(family => [family, family.hidden, ...family.children.flatMap(predictor =>
      predictor.children ? [predictor, predictor.hidden, ...predictor.children] : [predictor])]);
    const maximum = d3.max(scaleRows, row => Math.abs(row.value)) || 1;
    const x = d3.scaleLinear([-maximum, maximum], [1, 99]);

    function drawTerm(parent, item, level, tag, className = "") {
      const { label, value, feature, before, after, source } = item;
      const row = element(parent, tag, `term-row level-${level}`);
      if (className) row.classList.add(className);
      const interactive = tag === "button";
      if (interactive) {
        row.type = "button";
        row.dataset.feature = feature;
        row.onclick = () => selectFeature(feature, true);
      }
      if (source) {
        row.title = `${labels[source]} · ${shortName(state.reference)} ${before == null ? "absent" : signed(before)} · ` +
          `${shortName(state.comparison)} ${after == null ? "absent" : signed(after)} · Change ${signed(value)} log-odds`;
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
          drawTerm(details, child, level + 1, Object.hasOwn(pair.argument, child.feature) ? "button" : "div");
        }
      }
      if (state.hideNearZero && item.hidden.count) {
        const unit = level === 0 ? "predictor" : "basis term";
        const { count, value } = item.hidden;
        drawTerm(details, { label: `${count} hidden ${unit}${count === 1 ? "" : "s"}`, value }, level + 1, "div", "term-remainder");
      }
    }

    for (const family of families.filter(item => item.children.length)) {
      drawBreakdown(contributions, family, family.id, 0, "term-family");
    }
    contributions.scrollTop = scrollTop;
    markContributions();
  }

  $("load-status").hidden = true;
  $("workspace").hidden = false;
  refreshComparison();
  const resize = new ResizeObserver(() => {
    renderScatter();
    renderReplyScatter();
  });
  resize.observe($("scatter"));
  resize.observe($("reply-scatter"));
  return () => resize.disconnect();
}

async function launch() {
  const menu = $("dataset");
  for (const id of pageConfig.hiddenControls ?? []) {
    const control = $(id);
    if (control) (control.closest("label") ?? control).hidden = true;
  }
  segmentedSelect(menu);
  iconSelect($("reference-model"));
  iconSelect($("comparison-model"));
  segmentedSelect($("axis"));
  segmentedSelect($("highlight"));
  segmentedSelect($("run"));
  searchSelect($("feature"), "Search the 25 argument features", { noMatch: "No matching features" });
  searchSelect($("pair-search"), "Search by discussion title or pair number", { noMatch: "No matching pairs", clearable: false });
  searchSelect($("reply-search"), "Search by discussion title or pair number", { noMatch: "No matching replies", clearable: false });
  const datasets = { heldout: await readData("heldout-data") };
  const hasTraining = Boolean($("training-data").textContent.length);
  menu.closest("label").hidden = !hasTraining;
  let current = "heldout";
  let cleanup = start(datasets[current]);
  // Tooltips are fixed to the window, so they would stay put while the page scrolls under them.
  // Focus outlines are for keyboard users. After a mouse click the charts already show the selection,
  // so the outline is hidden until the keyboard is used again.
  document.addEventListener("pointerdown", () => document.documentElement.classList.add("pointer-input"), true);
  document.addEventListener("keydown", () => document.documentElement.classList.remove("pointer-input"), true);
  addEventListener("scroll", () => {
    for (const tip of document.querySelectorAll(".tooltip")) tip.hidden = true;
  }, { passive: true });
  // Speech-bubble tails alternate between the bottom-left and bottom-right of each visible card.
  [...document.querySelectorAll("main .panel")]
    .filter(card => !card.closest("[hidden]") && !card.parentElement.closest(".panel"))
    .forEach((card, index) => card.classList.add(index % 2 ? "tail-right" : "tail-left"));
  if (!hasTraining) return;
  menu.onchange = async () => {
    const next = menu.value;
    if (next === current || menu.selectedOptions[0]?.disabled) return;
    menu.disabled = true;
    syncControls();
    try {
      datasets[next] ??= await readData("training-data");
      cleanup();
      cleanup = start(datasets[next]);
      current = next;
    } catch (error) {
      cleanup = start(datasets[current]);
      $("load-status").hidden = false;
      $("load-status").textContent = `The training ensemble export could not open. ${error.message}`;
      console.error(error);
    } finally {
      menu.value = current;
      menu.disabled = false;
      syncControls();
    }
  };
}

launch().catch(error => {
  $("load-status").hidden = false;
  $("load-status").textContent = `The explorer could not open its embedded data. ${error.message}`;
  console.error(error);
});
