// Interactions for the argumentative feature slides and their on-demand references.
(() => {
  const stages = {
    prompt: "The prompt builder pairs the original post and one opening reply with the annotation definitions. Delta outcomes are reserved for classifier training and evaluation.",
    annotate: "Gemini 2.5 Flash-Lite and GPT-5 Nano independently return structured nodes, directed relationships, semantic scores, and quoted source evidence. Gemini is scheduled for three runs per reply and GPT for one.",
    validate: "The validator checks the response schema, matches quoted evidence to its source, and checks graph references. Failed and uncertain annotations stay distinguishable from valid zero scores.",
    derive: "Python computes six features with deterministic graph rules. The LLM directly scores the other nineteen using definitions, rubrics and source evidence.",
    aggregate: "Average valid observations for each feature. A binary feature scored 1, 1, and 0 has a mean of 0.667. This records detection frequency across runs. Features without valid observations stay missing.",
  };
  const rubric = [
    "Better bus service is worth funding.",
    "Better bus service is worth funding. A transit study reports fewer car trips after bus service expanded.",
    "A study reports fewer car trips after bus service expanded. That supports the proposal because replacing car trips with bus trips reduces road demand.",
  ];
  const op = "Expanding bus service will do little to reduce traffic.";
  const reply = "Frequent buses can replace car trips and reduce traffic.";
  const byId = id => document.getElementById(id);

  function selectControl(button, group) {
    for (const other of group) other.setAttribute("aria-pressed", String(other === button));
  }

  const stageButtons = document.querySelectorAll("[data-argument-stage]");
  stageButtons.forEach(button => button.addEventListener("click", () => {
    selectControl(button, stageButtons);
    byId("argument-stage-detail").querySelector("p").textContent = stages[button.dataset.argumentStage];
  }));
  const rubricButtons = document.querySelectorAll("[data-argument-rubric]");
  rubricButtons.forEach(button => button.addEventListener("click", () => {
    selectControl(button, rubricButtons);
    byId("argument-rubric-example").textContent = rubric[Number(button.dataset.argumentRubric)];
  }));

  const edge = byId("argument-graph-edge");
  edge.addEventListener("click", () => {
    const hasEdge = edge.getAttribute("aria-pressed") !== "true";
    edge.setAttribute("aria-pressed", String(hasEdge));
    edge.textContent = hasEdge ? "attacks →" : "No edge";
    byId("argument-graph-result").textContent = hasEdge
      ? "An attacks edge from the reply to the OP sets direct rebuttal to 1."
      : "With a valid graph and no reply-to-OP attacks edge, direct rebuttal is 0.";
  });

  document.querySelectorAll("[data-open-argument]").forEach(button => button.addEventListener("click", () => {
    byId(button.dataset.openArgument).showModal();
  }));

  const protocol = JSON.parse(byId("argument-protocol")?.textContent || "{}");
  const documents = {
    system: ["Frozen system instructions used in the held-out extraction.", protocol.system],
    user: ["Illustrative user payload. The prompt builder sends the original post and one opening reply.",
      JSON.stringify({ op, reply }, null, 2)],
    response: ["Illustrative excerpt of the structured response. The full schema defines all required features.",
      JSON.stringify({
        nodes: [
          { local_id: "O1", source: "op", text: op, roles: ["claim"] },
          { local_id: "R1", source: "reply", text: reply, roles: ["claim"] },
        ],
        edges: [{ source: "R1", target: "O1", type: "attacks", inferred: false }],
        features: { causal_reasoning: { value: 1, status: "valid", evidence: [{ source: "reply", text: reply }] } },
      }, null, 2)],
    schema: ["Frozen JSON Schema used to validate the extraction response.", protocol.schema],
  };
  const docButtons = document.querySelectorAll("[data-argument-doc]");

  function showDocument(button) {
    selectControl(button, docButtons);
    const [note, content] = documents[button.dataset.argumentDoc];
    byId("argument-doc-note").textContent = note;
    const pre = byId("argument-doc-text");
    pre.textContent = content ?? "Build the standalone deck to embed the frozen protocol documents.";
    pre.scrollTop = 0;
  }
  docButtons.forEach(button => button.addEventListener("click", () => showDocument(button)));
  showDocument(docButtons[0]);

  const featureList = byId("argument-feature-select");
  const detail = byId("argument-feature-detail");
  const family = { count: "Quantity · count", binary: "Strategy · binary", ordinal: "Quality · ordinal (0–2)" };
  const method = { graph: "Graph-derived", llm: "Direct LLM" };
  const catalog = window.ARGUMENTATIVE_CATALOG;
  const label = id => id[0].toUpperCase() + id.slice(1).replaceAll("_", " ");

  function showFeature() {
    const feature = catalog.find(item => item.id === featureList.value);
    detail.replaceChildren();
    if (!feature) {
      detail.textContent = "No matching features.";
      return;
    }
    const heading = document.createElement("h4");
    heading.textContent = label(feature.id);
    const type = document.createElement("span");
    type.className = "who";
    type.textContent = `${method[feature.method]} · ${family[feature.type]}`;
    const description = document.createElement("p");
    description.textContent = feature.description;
    detail.append(heading, type, description);
  }

  function filterFeatures() {
    const term = byId("argument-feature-search").value.trim().toLowerCase();
    const current = featureList.value;
    const matches = catalog.filter(feature =>
      `${label(feature.id)} ${feature.description} ${method[feature.method]} ${family[feature.type]}`.toLowerCase().includes(term));
    featureList.replaceChildren(...matches.map(feature => new Option(label(feature.id), feature.id)));
    featureList.value = matches.some(feature => feature.id === current) ? current : (matches[0]?.id ?? "");
    showFeature();
  }
  featureList.addEventListener("change", showFeature);
  byId("argument-feature-search").addEventListener("input", filterFeatures);
  filterFeatures();
})();
