import json
import re

from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator
from dataclasses import dataclass, field, asdict
from normalizer import bold_text_with_offsets, deduplicate_roles

@dataclass
class ValidationIssue:
    code: str
    path: str
    message: str
    
@dataclass
class ValidationReport:

    errors: list[ValidationIssue] = field(
        default_factory=list
    )

    warnings: list[ValidationIssue] = field(
        default_factory=list
    )

    statistics: dict[str, Any] = field(
        default_factory=lambda: {
            "exact_span_count": 0,
            "recovered_span_count": 0,
            "ambiguous_span_count": 0,
            "unmatched_span_count": 0,
        }
    )
    
    spans: dict[str, dict[str, Any]] = field(
        default_factory=dict
    )

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0

    def add_error(
        self,
        code: str,
        path: str,
        message: str,
    ) -> None:

        self.errors.append(
            ValidationIssue(code, path, message)
        )

    def add_warning(
        self,
        code: str,
        path: str,
        message: str,
    ) -> None:

        self.warnings.append(
            ValidationIssue(code, path, message)
        )
        
    def to_dict(self) -> dict:
        """serialize the report to a dictionary for JSON output"""

        return {
            "is_valid": self.is_valid,

            "errors": [
                asdict(error)
                for error in self.errors
            ],

            "warnings": [
                asdict(warning)
                for warning in self.warnings
            ],

            "statistics": self.statistics,

            "spans": self.spans,
        }
        
@dataclass
class SpanMatch:
    """Validate the span of a text match within the original text.
    
    Status can be one of:
    - exact: Extracted text matches the original exactly
    - recovered: Text matches after whitespace reconciliation
    - ambiguous: Multiple possible source locations
    - unmatched: No match found in the original text
    """

    status: str

    text: str | None = None

    start: int | None = None

    end: int | None = None

    candidate_count: int = 0
    normalization: tuple[str, ...] = ()
    
    
def match_span(
    extracted_text: str,
    source_text: str,
    *,
    allow_markdown_bold: bool = False,
) -> SpanMatch:

    if not extracted_text.strip():
        return SpanMatch(status="unmatched")

    # Step 1: Look for exact matches
    exact_matches = [
        (match.start(), match.end())
        for match in re.finditer(
            rf"(?=({re.escape(extracted_text)}))",
            source_text,
        )
    ]

    if len(exact_matches) > 1:
        return SpanMatch(
            status="ambiguous",
            candidate_count=len(exact_matches),
        )

    if len(exact_matches) == 1:

        start = exact_matches[0][0]
        end = start + len(extracted_text)

        return SpanMatch(
            status="exact",
            text=source_text[start:end],
            start=start,
            end=end,
            candidate_count=1,
        )

    # Step 2: Allow whitespace differences only
    tokens = extracted_text.split()

    pattern = r"\s+".join(
        re.escape(token)
        for token in tokens
    )

    recovered_matches = list(
        re.finditer(
            rf"(?=({pattern}))",
            source_text,
        )
    )

    if len(recovered_matches) > 1:
        return SpanMatch(
            status="ambiguous",
            candidate_count=len(recovered_matches),
        )

    if len(recovered_matches) == 1:

        match = recovered_matches[0]

        start = match.start(1)
        end = match.end(1)

        return SpanMatch(
            status="recovered",
            text=source_text[start:end],
            start=start,
            end=end,
            candidate_count=1,
            normalization=("whitespace",),
        )

    if allow_markdown_bold:
        plain_source, offsets = bold_text_with_offsets(source_text)
        plain_quote, _ = bold_text_with_offsets(extracted_text)
        if plain_quote.strip() and (plain_source != source_text or plain_quote != extracted_text):
            pattern = r"\s+".join(re.escape(token) for token in plain_quote.split())
            candidates = list(re.finditer(rf"(?=({pattern}))", plain_source))
            if len(candidates) == 1:
                match = candidates[0]
                start, end = offsets[match.start(1)], offsets[match.end(1) - 1] + 1
                operations = ("markdown_bold",)
                if match.group(1) != plain_quote:
                    operations += ("whitespace",)
                return SpanMatch(
                    status="recovered", text=source_text[start:end], start=start, end=end,
                    candidate_count=1, normalization=operations,
                )

    return SpanMatch(status="unmatched")
        
class ExtractionValidator:

    def __init__(
        self,
        configs: dict,
        schema: dict,
    ):

        self.configs = configs

        self.schema = schema
        execution = configs.get("experiment", {}).get("execution", {})
        self.remediate = execution.get("validation_version") == 2

        Draft202012Validator.check_schema(schema)

        self.schema_validator = (
            Draft202012Validator(schema)
        )
        
    def parse_response(
        self,
        response: dict,
        report: ValidationReport,
    ) -> dict | None:
        
        """Validate and parse the raw response from the LLM extraction model"""

        finish_reason = response.get("finish_reason")

        if finish_reason != "stop":

            report.add_error(
                code="INCOMPLETE_RESPONSE",
                path="finish_reason",
                message=(
                    f"Unexpected finish reason: "
                    f"{finish_reason}"
                ),
            )

            return None

        content = response.get("content")

        if not isinstance(content, str) or not content.strip():

            report.add_error(
                code="EMPTY_RESPONSE",
                path="content",
                message="Response content is missing or empty.",
            )

            return None

        try:
            parsed = json.loads(content)

        except json.JSONDecodeError as e:

            report.add_error(
                code="INVALID_JSON",
                path="content",
                message=str(e),
            )

            return None

        if not isinstance(parsed, dict):

            report.add_error(
                code="INVALID_ROOT_TYPE",
                path="content",
                message="Expected a JSON object.",
            )

            return None

        return parsed
        
    def validate_schema(
        self,
        extraction: dict,
        report: ValidationReport,
    ) -> None:
        
        """Validate the extraction against the JSON schema"""

        # runs the schema validator and collects all errors
        # will not raise an exception, but will populate the report with errors
        for error in self.schema_validator.iter_errors(
            extraction
        ):

            path = error.json_path

            report.add_error(
                code="SCHEMA_VIOLATION",
                path=path,
                message=error.message,
            )
            
    def validate_span(
        self,
        text: str,
        source_text: str,
        path: str,
        report: ValidationReport,
    ) -> SpanMatch:

        match = match_span(
            extracted_text=text,
            source_text=source_text,
            allow_markdown_bold=self.remediate,
        )
        
        report.spans[path] = {
            "extracted_text": text,
            **asdict(match),
            "normalization": list(match.normalization),
        }

        statistic_key = f"{match.status}_span_count"

        report.statistics[statistic_key] = (
            report.statistics.get(statistic_key, 0) + 1
        )

        if match.status == "recovered":

            report.add_warning(
                code="MARKDOWN_RECOVERED" if "markdown_bold" in match.normalization else "WHITESPACE_RECOVERED",
                path=path,
                message="Original span recovered.",
            )

        elif match.status == "ambiguous":

            report.add_warning(
                code="AMBIGUOUS_SPAN",
                path=path,
                message=(
                    f"Found {match.candidate_count} "
                    "possible source locations."
                ),
            )

        elif match.status == "unmatched":

            report.add_error(
                code="UNMATCHED_SPAN",
                path=path,
                message="Text not found in source.",
            )

        return match

    def validate_nodes(
        self,
        extraction: dict,
        op_text: str,
        reply_text: str,
        report: ValidationReport,
    ) -> None:

        nodes = extraction["nodes"]

        sources = {
            "op": op_text,
            "reply": reply_text,
        }

        seen_ids = set()

        seen_components = set()

        reply_node_count = 0

        report.statistics["node_count"] = len(nodes)

        for index, node in enumerate(nodes):

            path = f"nodes[{index}]"

            local_id = node["local_id"]

            source = node["source"]

            text = node["text"]

            # Check 1: Duplicate node IDs
            if local_id in seen_ids:

                report.add_error(
                    code="DUPLICATE_NODE_ID",
                    path=f"{path}.local_id",
                    message=f"Duplicate ID: {local_id}",
                )

            seen_ids.add(local_id)

            # Check 2: ID and source consistency
            expected_prefix = (
                "O" if source == "op" else "R"
            )

            if not local_id.startswith(expected_prefix):

                report.add_error(
                    code="NODE_SOURCE_MISMATCH",
                    path=f"{path}.local_id",
                    message=(
                        f"Expected prefix {expected_prefix} "
                        f"for source {source}."
                    ),
                )

            # Check 3: Duplicate components
            component_key = (
                source,
                " ".join(text.split()),
            )

            if component_key in seen_components:

                report.add_error(
                    code="DUPLICATE_COMPONENT",
                    path=f"{path}.text",
                    message="Duplicate argumentative component.",
                )

            seen_components.add(component_key)

            # Check 4: Validate the source span
            self.validate_span(
                text=text,
                source_text=sources[source],
                path=f"{path}.text",
                report=report,
            )

            if source == "reply":
                reply_node_count += 1

        report.statistics["reply_node_count"] = (
            reply_node_count
        )

        report.statistics["op_node_count"] = (
            len(nodes) - reply_node_count
        )

        # Check 5: Missing reply decomposition
        if reply_node_count == 0:

            report.add_warning(
                code="NO_REPLY_NODES",
                path="nodes",
                message=(
                    "No argumentative components "
                    "extracted from reply."
                ),
            )        
            
    def validate_relationships(
        self,
        extraction: dict,
        report: ValidationReport,
    ) -> None:

        nodes = extraction["nodes"]
        edges = extraction["edges"]

        node_lookup = {
            node["local_id"]: node
            for node in nodes
        }

        seen_edges = set()

        relationships_by_pair = {}

        report.statistics["edge_count"] = len(edges)

        for index, edge in enumerate(edges):

            path = f"edges[{index}]"

            source = edge["source"]
            target = edge["target"]
            relationship = edge["type"]

            # Check 1: Both endpoints exist
            if source not in node_lookup:

                report.add_error(
                    code="UNKNOWN_EDGE_SOURCE",
                    path=f"{path}.source",
                    message=f"Unknown node: {source}",
                )

            if target not in node_lookup:

                report.add_error(
                    code="UNKNOWN_EDGE_TARGET",
                    path=f"{path}.target",
                    message=f"Unknown node: {target}",
                )

            # Check 2: No self-loops
            if source == target:

                report.add_error(
                    code="SELF_LOOP",
                    path=path,
                    message=f"Self-loop detected: {source}",
                )

            # Check 3: No duplicate relationships
            edge_key = (
                source,
                target,
                relationship,
            )

            if edge_key in seen_edges:

                report.add_error(
                    code="DUPLICATE_EDGE",
                    path=path,
                    message=f"Duplicate edge: {edge_key}",
                )

            seen_edges.add(edge_key)

            # Store relationship types for each directed pair
            pair_key = (source, target)

            relationships_by_pair.setdefault(
                pair_key, set()
            ).add(relationship)

            # Skip direction check if endpoints do not exist
            if (
                source not in node_lookup
                or target not in node_lookup
            ):
                continue

            # Check 4: Relationship direction
            source_type = node_lookup[source]["source"]

            target_type = node_lookup[target]["source"]

            if source_type == "op" and target_type == "reply":

                report.add_error(
                    code="INVALID_EDGE_DIRECTION",
                    path=path,
                    message=(
                        "OP components cannot reference "
                        "reply components."
                    ),
                )

        # Check 5: References must be a fallback
        for pair, relationship_types in (
            relationships_by_pair.items()
        ):

            if (
                "references" in relationship_types
                and len(relationship_types) > 1
            ):

                report.add_error(
                    code="REDUNDANT_REFERENCE",
                    path="edges",
                    message=(
                        f"Node pair {pair} contains references "
                        "alongside a more specific relationship."
                    ),
                )
                
    def validate_features(
        self,
        extraction: dict,
        op_text: str,
        reply_text: str,
        report: ValidationReport,
    ) -> None:

        features = extraction["features"]

        sources = {
            "op": op_text,
            "reply": reply_text,
        }

        report.statistics["feature_count"] = len(features)

        status_counts = {
            "valid": 0,
            "uncertain": 0,
            "not_applicable": 0,
        }

        positive_count = 0
        zero_count = 0
        null_count = 0
        evidence_count = 0

        for feature_name, feature in features.items():

            path = f"features.{feature_name}"

            value = feature["value"]
            status = feature["status"]
            evidence = feature["evidence"]

            status_counts[status] += 1

            # Check 1: Valid status requires a numerical value
            if status == "valid" and value is None:

                report.add_error(
                    code="VALID_FEATURE_WITH_NULL",
                    path=f"{path}.value",
                    message=(
                        "A valid feature must have "
                        "a numerical value."
                    ),
                )

            # Check 2: Uncertain/N/A requires null
            if (
                status in {"uncertain", "not_applicable"}
                and value is not None
            ):

                report.add_error(
                    code="INVALID_STATUS_VALUE",
                    path=f"{path}.value",
                    message=(
                        f"Feature with status '{status}' "
                        "must have a null value."
                    ),
                )

            # Record value statistics
            if value is None:
                null_count += 1

            elif value == 0:
                zero_count += 1

            elif value > 0:
                positive_count += 1

            # Validate evidence
            evidence_count += len(evidence)

            has_grounded_reply_evidence = False

            for index, item in enumerate(evidence):

                evidence_path = f"{path}.evidence[{index}]"

                source = item["source"]
                text = item["text"]

                # Check 3: Evidence must occur in source
                match = self.validate_span(
                    text=text,
                    source_text=sources[source],
                    path=f"{evidence_path}.text",
                    report=report,
                )

                if (
                    source == "reply"
                    and match.status in {
                        "exact",
                        "recovered",
                        "ambiguous",
                    }
                ):
                    has_grounded_reply_evidence = True

            # Check 4: Positive values require reply evidence
            if (
                status == "valid"
                and value is not None
                and value > 0
                and not has_grounded_reply_evidence
            ):

                report.add_error(
                    code="MISSING_REPLY_EVIDENCE",
                    path=f"{path}.evidence",
                    message=(
                        "A positive feature must contain "
                        "grounded evidence from the reply."
                    ),
                )

        # Save statistics
        report.statistics["feature_status_counts"] = (
            status_counts
        )

        report.statistics["positive_feature_count"] = (
            positive_count
        )

        report.statistics["zero_feature_count"] = (
            zero_count
        )

        report.statistics["null_feature_count"] = (
            null_count
        )

        report.statistics["evidence_count"] = (
            evidence_count
        )

        # Check 5: Potential extraction failure
        if features and zero_count == len(features):

            report.add_warning(
                code="ALL_FEATURES_ZERO",
                path="features",
                message=(
                    "All semantic features are zero. "
                    "Review for potential extraction failure."
                ),
            )
            
    def validate(
        self,
        response: dict,
        op_text: str,
        reply_text: str,
    ) -> tuple[dict | None, ValidationReport]:

        report = ValidationReport()

        # Stage 1: Response parsing
        extraction = self.parse_response(
            response,
            report,
        )

        if extraction is None:
            return None, report

        if self.remediate:
            for index in deduplicate_roles(extraction):
                report.add_warning(
                    code="DUPLICATE_ROLES_REMOVED",
                    path=f"nodes[{index}].roles",
                    message="Repeated identical roles were removed.",
                )

        # Stage 2: Schema validation
        self.validate_schema(
            extraction,
            report,
        )

        if not report.is_valid:
            return None, report

        # Stage 3: Node validation
        self.validate_nodes(
            extraction=extraction,
            op_text=op_text,
            reply_text=reply_text,
            report=report,
        )

        if not report.is_valid:
            return None, report

        # Stage 4: Relationship validation
        self.validate_relationships(
            extraction=extraction,
            report=report,
        )

        # Stage 5: Semantic feature validation
        self.validate_features(
            extraction=extraction,
            op_text=op_text,
            reply_text=reply_text,
            report=report,
        )

        if not report.is_valid:
            return None, report

        return extraction, report
