from dataclasses import dataclass

from extractor import (
    ArgumentativeExtractor,
    ExtractionInput,
)

from storage import ExtractionStore


@dataclass
class RunOutcome:

    extraction_id: str

    skipped: bool

    result: dict

    @property
    def is_successful(self) -> bool:

        return self.result["status"] == "success"


class ExperimentRunner:

    def __init__(
        self,
        extractor: ArgumentativeExtractor,
        store: ExtractionStore,
        resume: bool = True,
    ):

        self.extractor = extractor

        self.store = store

        self.resume = resume
        
    def run_one(
        self,
        extraction_input: ExtractionInput,
        model_name: str,
        phase: str,
        run_number: int,
    ) -> RunOutcome:

        # Compute identity before making any API requests.

        initialized = self.extractor.initialize_result(
            extraction_input=extraction_input,
            model_name=model_name,
            phase=phase,
            run_number=run_number,
        )

        extraction_id = initialized.extraction_id

        # Check for a completed extraction.

        existing = self.store.get_result(
            extraction_id
        )

        if existing is not None:

            if not self.resume:

                raise FileExistsError(
                    f"Extraction already exists: "
                    f"{extraction_id}"
                )

            return RunOutcome(
                extraction_id=extraction_id,
                skipped=True,
                result=existing,
            )

        # No checkpoint exists. Execute extraction.

        result = self.extractor.extract(
            extraction_input=extraction_input,
            model_name=model_name,
            phase=phase,
            run_number=run_number,
        )

        # Verify identity consistency before persistence.

        if result.extraction_id != extraction_id:

            raise RuntimeError(
                "Extraction identity changed during execution."
            )

        # Persist immediately after completion.

        self.store.save_result(result)

        return RunOutcome(
            extraction_id=extraction_id,
            skipped=False,
            result=result.to_dict(),
        )