// Catalog from the frozen argumentative feature definitions in config/features.yaml.
window.ARGUMENTATIVE_CATALOG = [
  {
    "id": "claim_count",
    "type": "count",
    "method": "graph",
    "description": "Number of distinct components in the reply identified as claims according to the component taxonomy."
  },
  {
    "id": "premise_count",
    "type": "count",
    "method": "graph",
    "description": "Number of distinct components in the reply identified as premises according to the component taxonomy."
  },
  {
    "id": "multi_step_reasoning",
    "type": "binary",
    "method": "graph",
    "description": "Whether the reply contains a chain of at least two consecutive supporting relationships between distinct argumentative components."
  },
  {
    "id": "direct_rebuttal",
    "type": "binary",
    "method": "graph",
    "description": "Whether the reply contains an argumentative component that directly challenges a component identified in the original post."
  },
  {
    "id": "contradiction_identification",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply identifies an apparent logical contradiction or inconsistency between propositions, principles, or positions expressed in the original post."
  },
  {
    "id": "anticipated_objection",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply anticipates a potential objection to its own argument and provides a response addressing that objection."
  },
  {
    "id": "alternative_explanation",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply proposes an alternative explanation for an event, observation, or outcome discussed in the original post."
  },
  {
    "id": "causal_reasoning",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply presents a cause-and-effect relationship as part of its argumentative reasoning."
  },
  {
    "id": "counterexample",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply presents a specific real or hypothetical example that challenges a general proposition, assumption, or rule expressed in the original post."
  },
  {
    "id": "assumption_challenge",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply challenges an explicit or reasonably inferable assumption underlying the original poster's argument."
  },
  {
    "id": "reasoning_development",
    "type": "ordinal",
    "method": "llm",
    "description": "The extent to which the reply develops and explains the reasoning used to justify its argumentative propositions."
  },
  {
    "id": "empirical_evidence",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply uses findings from systematic observation, experimentation, or data collection to support an argumentative proposition."
  },
  {
    "id": "statistical_evidence",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply uses quantitative data or statistical findings to support an argumentative proposition."
  },
  {
    "id": "personal_anecdote",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply uses a personal experience or an experience involving someone personally known to the author to support an argumentative proposition."
  },
  {
    "id": "analogy",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply draws a comparison between distinct situations, concepts, or systems to explain or support an argumentative proposition based on a relevant similarity."
  },
  {
    "id": "hypothetical_example",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply presents an imagined scenario or hypothetical situation to illustrate, support, or challenge an argumentative proposition."
  },
  {
    "id": "concession",
    "type": "binary",
    "method": "graph",
    "description": "Whether the reply explicitly acknowledges the full or partial validity of an argumentative proposition expressed in the original post."
  },
  {
    "id": "common_ground",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply explicitly identifies a shared belief, value, concern, or objective between the author and the original poster."
  },
  {
    "id": "perspective_acknowledgment",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply explicitly recognizes or demonstrates understanding of the original poster's perspective, concerns, motivations, or reasoning without necessarily agreeing."
  },
  {
    "id": "op_claim_reference",
    "type": "binary",
    "method": "graph",
    "description": "Whether the reply contains an argumentative component that engages with a component identified as a claim in the original post."
  },
  {
    "id": "qualified_disagreement",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply expresses disagreement with the original poster's position while recognizing conditions, exceptions, or circumstances under which that position may be valid."
  },
  {
    "id": "emotional_appeal",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply appeals to emotions as a means of supporting an argumentative proposition or influencing the reader's judgment."
  },
  {
    "id": "reframing",
    "type": "binary",
    "method": "llm",
    "description": "Whether the reply introduces a substantially different conceptual framework, perspective, or evaluative criterion through which the original poster's issue can be understood."
  },
  {
    "id": "op_relevance",
    "type": "ordinal",
    "method": "llm",
    "description": "The extent to which the reply addresses the original poster's argumentative position, reasoning, or central concerns."
  },
  {
    "id": "evidence_integration",
    "type": "ordinal",
    "method": "llm",
    "description": "The extent to which the reply connects and integrates its supporting evidence into the reasoning used to justify argumentative propositions."
  }
];
