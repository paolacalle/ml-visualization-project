import json
import re

from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator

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
        
class ExtractionValidator:

    def __init__(
        self,
        configs: dict,
        schema: dict,
    ):

        self.configs = configs

        self.schema = schema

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
            
    def validate(
        self,
        response: dict,
        op_text: str,
        reply_text: str,
    ) -> tuple[dict | None, ValidationReport]:
        
        """Validate the LLM response and return the parsed extraction and a validation report"""

        report = ValidationReport()

        extraction = self.parse_response(
            response,
            report,
        )

        if extraction is None:
            return None, report

        self.validate_schema(
            extraction,
            report,
        )

        if not report.is_valid:
            return None, report

        return extraction, report
