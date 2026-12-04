"""Ground direct extraction results in the blinded smoke-test text."""

from collections.abc import Mapping


def validate_counterexample_grounding(
    extraction: Mapping[str, Mapping[str, str | None]],
    model_input: Mapping[str, str],
) -> None:
    """Raise ValueError if a schema-validated result has ungrounded quotes."""
    counterexample = extraction["counterexample"]
    
    if counterexample["status"] != "present":
        # counterexample is absent, so no grounding to check
        return

    op_claim = counterexample["op_claim"]
    op_sources = (model_input["op_title"], model_input["op_body"])
    
    if not op_claim or not op_claim.strip() or not any(op_claim in text for text in op_sources):
        raise ValueError("op_claim must be an exact quote from the OP title or body.")

    reply_span = counterexample["reply_span"]
    if not reply_span or not reply_span.strip() or reply_span not in model_input["opening_reply"]:
        raise ValueError("reply_span must be an exact quote from the opening reply.")
