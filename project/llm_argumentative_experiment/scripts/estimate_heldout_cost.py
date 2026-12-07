"""Project the held-out cost from read-only attempt-level training telemetry."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
from math import ceil
from pathlib import Path
import sqlite3

from prepare_heldout_extraction import FULL, HELDOUT, json_file
from prepare_full_training import RESERVE, ROUTES


def historical_statistics(path):
    statistics = {
        name: {"slots": 0, "pilot_slots": 0, "pilot_attempts": 0, "pilot_reported_cost": 0.0,
               "attempts": 0, "unpriced": 0, "token_usage_attempts": 0,
               "prompt_tokens": 0, "cached_prompt_tokens": 0, "completion_tokens": 0,
               "reported_cost": 0.0, "reported_prompt_cost": 0.0, "uncached_prompt_cost": 0.0,
               "uncached_prompt_tokens": 0, "requests_by_kind": Counter(), "routes": Counter()}
        for name in ROUTES
    }
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as database:
        for name, reused, slots in database.execute("""
            SELECT e.model_name, p.extraction_id IS NOT NULL, COUNT(*)
            FROM extractions e LEFT JOIN pilot_reuse p USING (extraction_id)
            GROUP BY 1,2
        """):
            statistics[name]["pilot_slots" if reused else "slots"] = slots
        archived_attempts, archived_cost = database.execute(
            "SELECT count(*), coalesce(sum(cost),0) FROM account_blocked_attempts"
        ).fetchone()
        for name, reused, cost, encoded in database.execute("""
            SELECT e.model_name, p.extraction_id IS NOT NULL, a.cost, a.attempt_json
            FROM attempts a JOIN extractions e USING (extraction_id)
            LEFT JOIN pilot_reuse p USING (extraction_id)
        """):
            row = statistics[name]
            if reused:
                row["pilot_attempts"] += 1
                row["pilot_reported_cost"] += cost or 0.0
                continue
            attempt = json.loads(encoded)
            response = attempt.get("response") or {}
            provider = response.get("provider")
            if provider:
                route = (provider, response["returned_model"])
                row["routes"][" | ".join(route)] += 1
                if route != ROUTES[name]:
                    raise ValueError(f"Training telemetry contains an unapproved route: {route}")
            row["attempts"] += 1
            row["unpriced"] += cost is None
            row["reported_cost"] += cost or 0.0
            row["requests_by_kind"][attempt["request_kind"]] += 1
            usage = response.get("usage") or {}
            if usage.get("prompt_tokens") is None:
                continue
            prompt = usage["prompt_tokens"]
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            if cached > prompt:
                raise ValueError("Cached tokens exceed reported prompt tokens.")
            completion = usage.get("completion_tokens") or 0
            prompt_cost = (usage.get("cost_details") or {}).get("upstream_inference_prompt_cost")
            row["token_usage_attempts"] += 1
            row["prompt_tokens"] += prompt
            row["cached_prompt_tokens"] += cached
            row["completion_tokens"] += completion
            if prompt_cost is not None:
                row["reported_prompt_cost"] += prompt_cost
                if not cached:
                    row["uncached_prompt_cost"] += prompt_cost
                    row["uncached_prompt_tokens"] += prompt

    return statistics, {"archived_attempts": archived_attempts, "archived_reported_cost": archived_cost}


def forecast(stats, schedule, archive):
    models = {}
    for name, slots in schedule.items():
        row = stats[name]
        ratio = slots / row["slots"]
        if not row["uncached_prompt_tokens"]:
            raise ValueError(f"No uncached prompt-rate observations for {name}.")
        rate = row["uncached_prompt_cost"] / row["uncached_prompt_tokens"]
        estimates = {key: row[key] * ratio for key in
                     ("attempts", "prompt_tokens", "cached_prompt_tokens", "completion_tokens", "unpriced")}
        estimates["validation_repairs"] = row["requests_by_kind"]["validation_repair"] * ratio
        estimates["other_additional_attempts"] = estimates["attempts"] - slots - estimates["validation_repairs"]
        expected = row["reported_cost"] * ratio
        uncached = expected + estimates["cached_prompt_tokens"] * rate
        models[name] = {
            "slots": slots, **estimates, "expected_reported_usd": expected,
            "observed_uncached_prompt_usd_per_million_tokens": rate * 1_000_000,
            "no_cache_usd_upper_estimate": uncached,
            "unpriced_reserve_usd": estimates["unpriced"] * float(RESERVE),
        }
    expected = sum(row["expected_reported_usd"] for row in models.values())
    no_cache_plus_reserve = sum(row["no_cache_usd_upper_estimate"] + row["unpriced_reserve_usd"]
                                for row in models.values())
    return {
        "expected_reported_usd": expected, "no_cache_plus_unpriced_reserve_usd": no_cache_plus_reserve,
        "contingency_fraction": 0.25, "proposed_budget_usd": ceil(1.25 * no_cache_plus_reserve),
        "planned_pilot_reuse": 0, "training_new_slots": stats, "training_recovery_archive": archive,
        "expected": models,
    }


def run(output, training):
    schedule = json.loads((output / "extraction_preparation.json").read_text())["scheduled"]
    historic, archive = historical_statistics(training / "results.sqlite3")
    report = forecast(historic, schedule, archive)
    json_file(output / "cost_estimate.json", report)
    text = [
        "# Held-out extraction cost estimate", "",
        "| Annotator | Scheduled slots | Expected repairs | Other added attempts | Total attempts | Prompt tokens | Cached prompt tokens | Completion tokens | Expected USD |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in report["expected"].items():
        text.append(f"| {name} | {row['slots']:,} | {row['validation_repairs']:,.0f} | "
                    f"{row['other_additional_attempts']:,.0f} | {row['attempts']:,.0f} | "
                    f"{row['prompt_tokens']:,.0f} | {row['cached_prompt_tokens']:,.0f} | "
                    f"{row['completion_tokens']:,.0f} | ${row['expected_reported_usd']:.2f} |")
    text.extend([
        "", f"Expected reported cost is **${report['expected_reported_usd']:.2f}**. "
        f"Removing the observed cache savings and reserving for unpriced attempts raises the estimate to "
        f"**${report['no_cache_plus_unpriced_reserve_usd']:.2f}**. A 25% contingency rounded up to the "
        f"next dollar yields a proposed **${report['proposed_budget_usd']}** budget.", "",
        "Rates use actual prompt, cache, completion, and reported cost measurements from new training slots, "
        "including validation repairs and transient retries. The cold-cache forecast conservatively charges the "
        "observed uncached rate for all historically cached tokens. The separate recovery archive and reused pilot "
        "slots are excluded from per-slot rates and recorded in the machine-readable estimate. The held-out plan "
        "uses fresh annotations. Provider usage and cache behavior can vary in the future.", "",
        "The estimate uses historical prices and the training attempt mix. It does not query live routes or execute requests.", "",
    ])
    (output / "cost_estimate.md").write_text("\n".join(text), encoding="utf-8")
    print(f"Estimated ${report['expected_reported_usd']:.2f}; proposed cap ${report['proposed_budget_usd']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, default=FULL)
    parser.add_argument("--output", type=Path, default=HELDOUT)
    args = parser.parse_args()
    run(args.output, args.training)
