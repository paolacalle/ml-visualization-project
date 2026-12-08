// The diagram ships in its final state. This script adds the interactive sequence.
(() => {
  const slide = document.querySelector(".pair-slide");
  if (!slide) return;

  const diagram = slide.querySelector(".pair-diagram");
  const steps = [...slide.querySelectorAll(".pair-steps li")];
  const winner = diagram.querySelector(".pair-winner");
  const winnerLabel = winner.dataset.pairReply;
  const candidates = [...diagram.querySelectorAll("[data-pair-score]")].map((element) => {
    const label = element.dataset.pairScore;
    return {
      label,
      score: Number(element.dataset.score),
      bar: element,
      reply: diagram.querySelector(`[data-pair-reply="${label}"]`),
      connector: diagram.querySelector(`[data-pair-connector="${label}"]`),
    };
  });
  const match = candidates.reduce((best, candidate) => candidate.score > best.score ? candidate : best);
  const matchLabel = match.reply.querySelector(".pair-node-status");
  const selectStage = candidates.length + 1;
  const finalStage = selectStage + 1;
  const autoplayDelay = 1650;
  const messages = [
    `Reply ${winnerLabel} received the delta. The other replies are candidates.`,
    ...candidates.map(({ label, score }) => `Comparing ${winnerLabel} with ${label}. Illustrative Jaccard similarity: ${score.toFixed(2)}.`),
    `Reply ${match.label} is the closest match, with an illustrative score of ${match.score.toFixed(2)}.`,
    `Replies ${winnerLabel} and ${match.label} form the matched pair.`,
  ];

  const status = slide.querySelector("[data-pair-status]");
  const controls = slide.querySelector("[data-pair-controls]");
  const backButton = controls.querySelector("[data-pair-back]");
  const nextButton = controls.querySelector("[data-pair-next]");
  const playButton = controls.querySelector("[data-pair-play]");
  let stage = 0;
  let timer = null;

  function show(nextStage) {
    stage = nextStage;
    const selecting = stage >= selectStage;
    const paired = stage === finalStage;
    const activeStep = selecting ? 2 : Math.min(stage, 1);

    steps.forEach((step, index) => {
      if (index === activeStep) step.setAttribute("aria-current", "step");
      else step.removeAttribute("aria-current");
    });
    diagram.dataset.pairPhase = paired ? "matched" : "tree";
    winner.classList.toggle("is-paired", paired);
    matchLabel.textContent = selecting ? "Closest match" : "No Δ";

    candidates.forEach((candidate, index) => {
      const { reply, bar, connector } = candidate;
      const selected = candidate === match;
      const comparing = stage === index + 1;
      reply.classList.toggle("is-comparing", comparing);
      reply.classList.toggle("is-match", selecting && selected);
      reply.classList.toggle("is-dismissed", selecting && !selected);
      reply.classList.toggle("is-paired", paired && selected);
      connector.classList.toggle("is-comparing", comparing);
      connector.classList.toggle("is-match", stage === selectStage && selected);
      bar.classList.toggle("is-revealed", stage > index);
      bar.classList.toggle("is-match", selecting && selected);
    });

    backButton.disabled = stage === 0;
    nextButton.disabled = paired;
    status.textContent = messages[stage];
  }

  function jump(nextStage) {
    diagram.classList.add("pair-instant");
    show(nextStage);
    // Apply the snapshot before restoring transitions for the next interaction.
    diagram.getBoundingClientRect();
    diagram.classList.remove("pair-instant");
  }

  function pause() {
    clearTimeout(timer);
    timer = null;
    playButton.textContent = "Play";
  }

  function play() {
    playButton.textContent = "Pause";
    timer = setTimeout(() => {
      if (slide.hidden || document.hidden) {
        pause();
        return;
      }
      show(stage + 1);
      if (stage === finalStage) pause();
      else play();
    }, autoplayDelay);
  }

  backButton.addEventListener("click", () => { pause(); show(stage - 1); });
  nextButton.addEventListener("click", () => { pause(); show(stage + 1); });
  playButton.addEventListener("click", () => {
    if (timer !== null) {
      pause();
      return;
    }
    if (stage === finalStage) jump(0);
    play();
  });
  controls.querySelector("[data-pair-replay]").addEventListener("click", () => { pause(); jump(0); play(); });
  controls.querySelector("[data-pair-final]").addEventListener("click", () => { pause(); jump(finalStage); });

  new MutationObserver(() => {
    if (slide.hidden) pause();
  }).observe(slide, { attributeFilter: ["hidden"] });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause();
  });

  jump(matchMedia("(prefers-reduced-motion: reduce)").matches ? finalStage : 0);
  controls.hidden = false;
})();
