// Toy graph interactions and frozen protocol references.
(() => {
  const byId = id => document.getElementById(id);
  const graph = document.querySelector("[data-arg-graph]");
  const spans = [...graph.querySelectorAll("[data-arg-span]")];
  const nodes = [...graph.querySelectorAll("[data-arg-node]")];
  const edges = [...graph.querySelectorAll("[data-arg-edge]")];
  const filters = [...graph.querySelectorAll("[data-arg-filter]")];
  const status = graph.querySelector("[data-arg-status]");
  let relationship = "";

  function highlight(ids = [], selectedEdge = null) {
    for (const span of spans) span.classList.toggle("is-active", ids.includes(span.dataset.argSpan));
    for (const node of nodes) node.classList.toggle("is-active", ids.includes(node.dataset.argNode));
    for (const edge of edges) edge.classList.toggle("is-active", edge === selectedEdge);
  }

  function filterEdges(type) {
    relationship = type;
    highlight();
    for (const button of filters) button.setAttribute("aria-pressed", String(button.dataset.argFilter === type));
    let count = 0;
    for (const edge of edges) {
      const visible = !type || edge.dataset.argEdge === type;
      edge.classList.toggle("is-filtered", !visible);
      edge.setAttribute("tabindex", visible ? "0" : "-1");
      count += Number(visible);
    }
    status.textContent = type && !count ? `No edges of type “${type}” in this example.` : "";
  }

  function makeSelectable(element, activate) {
    element.setAttribute("role", "button");
    element.setAttribute("tabindex", "0");
    element.addEventListener("click", activate);
    element.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      activate();
    });
  }

  for (const node of nodes) {
    const id = node.dataset.argNode;
    const span = spans.find(item => item.dataset.argSpan === id);
    node.setAttribute("aria-label", `${id} · ${span.dataset.roles.replaceAll(" ", ", ")}. Highlight source text.`);
    makeSelectable(node, () => {
      highlight([id]);
      status.textContent = `${id} · ${span.dataset.roles.replaceAll(" ", ", ")} highlighted in the source.`;
    });
  }
  for (const edge of edges) {
    const hit = edge.querySelector("path").cloneNode();
    hit.classList.add("arg-edge-hit");
    hit.removeAttribute("marker-end");
    edge.prepend(hit);
    makeSelectable(edge, () => {
      highlight([edge.dataset.source, edge.dataset.target], edge);
      status.textContent = edge.getAttribute("aria-label") + " · Both spans highlighted.";
    });
  }
  for (const button of filters) button.addEventListener("click", () => {
    const type = button.dataset.argFilter;
    filterEdges(relationship === type ? "" : type);
  });

  new MutationObserver(() => {
    if (!graph.hidden) filterEdges("");
  }).observe(graph, { attributeFilter: ["hidden"] });

  function selectControl(button, group) {
    for (const other of group) other.setAttribute("aria-pressed", String(other === button));
  }

  document.querySelectorAll("[data-open-argument]").forEach(button => {
    button.hidden = false;
    button.addEventListener("click", () => byId(button.dataset.openArgument).showModal());
  });

  const protocol = JSON.parse(byId("argument-protocol")?.textContent || "{}");
  const user = Object.fromEntries([...graph.querySelectorAll("[data-arg-source]")]
    .map(element => [element.dataset.argSource, element.textContent]));
  const response = {
    nodes: spans.map(span => ({
      local_id: span.dataset.argSpan,
      source: span.closest("[data-arg-source]").dataset.argSource,
      text: span.textContent,
      roles: span.dataset.roles.split(" "),
    })),
    edges: edges.map(edge => ({
      source: edge.dataset.source, target: edge.dataset.target,
      type: edge.dataset.argEdge, inferred: edge.hasAttribute("data-inferred"),
    })),
    features: {
      hypothetical_example: {
        value: 1, status: "valid",
        evidence: [{ source: "reply", text: graph.querySelector("[data-arg-evidence]").textContent }],
      },
    },
  };
  const documents = {
    system: ["Frozen system instructions used in the held-out extraction.", protocol.system],
    user: ["Illustrative user payload using the same synthetic transit example.", JSON.stringify(user, null, 2)],
    response: ["Manually constructed excerpt. The frozen schema requires all 19 direct features in a complete response.", JSON.stringify(response, null, 2)],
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
