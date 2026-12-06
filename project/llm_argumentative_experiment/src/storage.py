import json
import sqlite3

from pathlib import Path
from contextlib import closing

from extractor import ExtractionResult


class ExtractionStore:

    def __init__(self, database_path: Path, *, read_only: bool = False):

        self.database_path = Path(database_path)
        self.read_only = read_only
        if not read_only:
            self.database_path.parent.mkdir(parents=True, exist_ok=True)
            self.initialize_database()
        
    def connect(self) -> sqlite3.Connection:

        location = self.database_path
        if self.read_only:
            location = f"{location.resolve().as_uri()}?mode=ro"
        connection = sqlite3.connect(location, timeout=30, uri=self.read_only)

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        return connection
    
    def initialize_database(self):

        with closing(self.connect()) as connection:

            connection.execute(
                "PRAGMA journal_mode = WAL"
            )

            with connection:

                connection.executescript("""
                    CREATE TABLE IF NOT EXISTS extractions (

                        extraction_id TEXT PRIMARY KEY,

                        reply_id TEXT NOT NULL,
                        discussion_id TEXT NOT NULL,

                        phase TEXT NOT NULL,
                        model_name TEXT NOT NULL,
                        run_number INTEGER NOT NULL,

                        input_hash TEXT NOT NULL,
                        config_hash TEXT NOT NULL,
                        prompt_hash TEXT NOT NULL,

                        status TEXT NOT NULL,
                        attempt_count INTEGER NOT NULL,

                        total_cost REAL,

                        timestamp TEXT NOT NULL,

                        result_json TEXT NOT NULL

                    );

                    CREATE TABLE IF NOT EXISTS attempts (

                        extraction_id TEXT NOT NULL,

                        attempt_number INTEGER NOT NULL,

                        status TEXT NOT NULL,

                        retryable INTEGER NOT NULL,

                        timestamp TEXT NOT NULL,

                        cost REAL,

                        latency_seconds REAL,

                        elapsed_seconds REAL,

                        attempt_json TEXT NOT NULL,

                        PRIMARY KEY (
                            extraction_id,
                            attempt_number
                        ),

                        FOREIGN KEY (extraction_id)
                            REFERENCES extractions(extraction_id)
                            ON DELETE CASCADE

                    );

                    CREATE INDEX IF NOT EXISTS
                        idx_extractions_status
                    ON extractions(status);

                    CREATE INDEX IF NOT EXISTS
                        idx_extractions_phase_model
                    ON extractions(phase, model_name);

                    CREATE INDEX IF NOT EXISTS
                        idx_extractions_reply
                    ON extractions(reply_id);

                """)

    def save_result(
        self,
        result: ExtractionResult,
    ) -> None:

        serialized = json.dumps(
            result.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
        )

        with closing(self.connect()) as connection:

            with connection:

                connection.execute(
                    """
                    INSERT INTO extractions (
                        extraction_id,
                        reply_id,
                        discussion_id,
                        phase,
                        model_name,
                        run_number,
                        input_hash,
                        config_hash,
                        prompt_hash,
                        status,
                        attempt_count,
                        total_cost,
                        timestamp,
                        result_json
                    )
                    VALUES (
                        ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        result.extraction_id,
                        result.reply_id,
                        result.discussion_id,
                        result.phase,
                        result.model_name,
                        result.run_number,
                        result.input_hash,
                        result.config_hash,
                        result.prompt_hash,
                        result.status.value,
                        result.attempt_count,
                        result.total_cost,
                        result.timestamp,
                        serialized,
                    ),
                )

                for attempt in result.attempts:

                    connection.execute(
                        """
                        INSERT INTO attempts (
                            extraction_id,
                            attempt_number,
                            status,
                            retryable,
                            timestamp,
                            cost,
                            latency_seconds,
                            elapsed_seconds,
                            attempt_json
                        )
                        VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?
                        )
                        """,
                        (
                            result.extraction_id,
                            attempt.attempt_number,
                            attempt.status.value,
                            int(attempt.retryable),
                            attempt.timestamp,
                            attempt.cost,
                            attempt.latency_seconds,
                            attempt.elapsed_seconds,
                            json.dumps(
                                attempt.to_dict(),
                                ensure_ascii=False,
                                allow_nan=False,
                            ),
                        ),
                    )
                    
    def exists(
        self,
        extraction_id: str,
    ) -> bool:

        with closing(self.connect()) as connection:

            row = connection.execute(
                """
                SELECT 1
                FROM extractions
                WHERE extraction_id = ?
                """,
                (extraction_id,),
            ).fetchone()

            return row is not None
        
    def get_result(
        self,
        extraction_id: str,
    ) -> dict | None:

        with closing(self.connect()) as connection:

            row = connection.execute(
                """
                SELECT result_json
                FROM extractions
                WHERE extraction_id = ?
                """,
                (extraction_id,),
            ).fetchone()

            if row is None:
                return None

            return json.loads(
                row["result_json"]
            )
            
    def get_attempts(
        self,
        extraction_id: str,
    ) -> list[dict]:

        with closing(self.connect()) as connection:

            rows = connection.execute(
                """
                SELECT attempt_json
                FROM attempts
                WHERE extraction_id = ?
                ORDER BY attempt_number
                """,
                (extraction_id,),
            ).fetchall()

            return [
                json.loads(row["attempt_json"])
                for row in rows
            ]
            
    def get_status(
        self,
        extraction_id: str,
    ) -> str | None:

        with closing(self.connect()) as connection:

            row = connection.execute(
                """
                SELECT status
                FROM extractions
                WHERE extraction_id = ?
                """,
                (extraction_id,),
            ).fetchone()

            if row is None:
                return None

            return row["status"]
        
    def get_summary(self) -> list[dict]:

        with closing(self.connect()) as connection:

            rows = connection.execute(
                """
                SELECT
                    phase,
                    model_name,
                    status,
                    COUNT(*) AS extraction_count,
                    SUM(attempt_count) AS attempt_count,
                    SUM(total_cost) AS total_cost
                FROM extractions
                GROUP BY
                    phase,
                    model_name,
                    status
                ORDER BY
                    phase,
                    model_name,
                    status
                """
            ).fetchall()

            return [
                dict(row)
                for row in rows
            ]
