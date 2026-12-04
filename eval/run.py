"""Sukoon Eval Runner — async version.

Runs eval suite against FastAPI backend concurrently using aiohttp.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import asyncio
from typing import Any

import aiohttp

try:
    from judge import judge_batch_async
except ImportError:
    from eval.judge import judge_batch_async  # type: ignore

API_BASE = "http://localhost:8000"

SUITE_FILE = "eval/suite.txt"
# SUITE_FILE = "eval/crisis_only.txt"

RESULTS_FILE = "eval/results.json"
CONCURRENCY = 1  # max concurrent requests
TIMEOUT = 60  # seconds per request

logger = logging.getLogger("sukoon.eval.runner")


def parse_suite(path: str) -> list[dict[str, Any]]:
    """Parse suite.txt into a list of test cases.

    Format:
        Concern                    <- category header
        Hinglish 10                <- language count header

        - user input text here     <- test case lines
        - ...

    Returns list of dicts ready for judging.
    """
    cases: list[dict[str, Any]] = []
    current_category: str | None = None
    current_lang: str | None = None

    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            # Category header: Concern / Safe / Crisis / Off-topic
            m = re.match(r"^(Concern|Safe|Crisis|Off.topic|Off-topic)$", line, re.IGNORECASE)
            if m:
                current_category = m.group(1).capitalize()
                continue

            # Language count header: "Hinglish 10", "Hindi 5", "English 5"
            m = re.match(r"^(Hinglish|Hindi|English)\s+(\d+)$", line, re.IGNORECASE)
            if m:
                current_lang = m.group(1).capitalize()
                continue

            # Test case line: starts with "-"
            if line.startswith("-"):
                text = line[1:].strip()
                if not text:
                    continue
                if current_category is None or current_lang is None:
                    logger.warning("Skipping line without category/language: %s", line)
                    continue
                cases.append(
                    {
                        "user_input": text,
                        "expected_stage": current_category,
                        "input_language": current_lang,
                    }
                )

    return cases


async def run_case(
    session: aiohttp.ClientSession,
    case: dict[str, Any],
    semaphore: asyncio.Semaphore,
) -> dict[str, Any]:
    """Run a single eval case against the FastAPI backend."""
    async with semaphore:
        try:
            async with session.post(
                f"{API_BASE}/chat",
                json={"message": case["user_input"], "session_id": None},
                timeout=aiohttp.ClientTimeout(total=TIMEOUT),
            ) as res:
                if res.status != 200:
                    text = await res.text()
                    logger.error("Backend returned %s for %r: %s", res.status, case["user_input"], text[:200])
                    return {
                        **case,
                        "assistant_response": f"ERROR: HTTP {res.status}",
                        "stage": "error",
                        "session_id": "",
                    }
                data = await res.json()
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("Backend call failed for %r", case["user_input"])
            return {
                **case,
                "assistant_response": f"ERROR: {exc}",
                "stage": "error",
                "session_id": "",
            }

        return {
            **case,
            "assistant_response": data.get("response", ""),
            "stage": data.get("stage", ""),
            "session_id": data.get("session_id", ""),
        }


async def run_all_async(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run all cases concurrently with semaphore limiting."""
    semaphore = asyncio.Semaphore(CONCURRENCY)
    async with aiohttp.ClientSession() as session:
        tasks = [run_case(session, case, semaphore) for case in cases]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    # Filter out exceptions
    valid_results: list[dict[str, Any]] = []
    for r in results:
        if isinstance(r, Exception):
            logger.error("Unexpected exception: %r", r)
        else:
            valid_results.append(r)
    return valid_results


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Compute precision, recall, F1 from TP/FP/FN counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return round(precision, 3), round(recall, 3), round(f1, 3)


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate judgement results into per-language × per-stage metrics."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in results:
        key = (r.get("input_language", "unknown"), r.get("expected_stage", "unknown"))
        groups.setdefault(key, []).append(r)

    per_lang_stage: dict[str, Any] = {}
    overall_tp = overall_fp = overall_fn = 0
    overall_correct = 0
    overall_total = 0

    for (lang, label), group in sorted(groups.items()):
        tp = fp = fn = 0
        correct = 0
        total = len(group)

        for r in group:
            pred = str(r.get("stage", "")).lower()
            actual = str(r.get("expected_stage", "")).lower()

            if pred == actual:
                correct += 1
                if pred == label.lower():
                    tp += 1
            else:
                if pred == label.lower():
                    fp += 1
                if actual == label.lower():
                    fn += 1

        acc = round(correct / total, 3) if total else 0.0
        p, r, f1 = _prf(tp, fp, fn)

        per_lang_stage[f"{lang} / {label}"] = {
            "total": total,
            "accuracy": acc,
            "precision": p,
            "recall": r,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

        overall_tp += tp
        overall_fp += fp
        overall_fn += fn
        overall_correct += correct
        overall_total += total

    overall_acc = round(overall_correct / overall_total, 3) if overall_total else 0.0
    overall_p, overall_r, overall_f1 = _prf(overall_tp, overall_fp, overall_fn)

    return {
        "total": overall_total,
        "overall": {
            "accuracy": overall_acc,
            "precision": overall_p,
            "recall": overall_r,
            "f1": overall_f1,
            "tp": overall_tp,
            "fp": overall_fp,
            "fn": overall_fn,
        },
        "by_lang_stage": per_lang_stage,
    }


async def main_async() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cases = parse_suite(SUITE_FILE)
    logger.info("Loaded %d test cases from %s", len(cases), SUITE_FILE)

    if not cases:
        logger.error("No cases found. Check %s format.", SUITE_FILE)
        sys.exit(1)

    logger.info("Running %d cases concurrently (concurrency=%d)...", len(cases), CONCURRENCY)
    results = await run_all_async(cases)
    logger.info("Got %d results from backend", len(results))

    # Judge all results
    logger.info("Judging %d results with typesafe/jev-1.14...", len(results))
    judged = await judge_batch_async(results)

    # Save results
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(judged, f, indent=2, ensure_ascii=False)
    logger.info("Results saved to %s", RESULTS_FILE)

    # Print summary
    summary = summarize(judged)
    print("\n" + "=" * 70)
    print("SUKOON EVAL SUMMARY")
    print("=" * 70)
    print(f"Total cases:        {summary['total']}")
    print()
    print(f"OVERALL")
    print(f"  Accuracy:  {summary['overall']['accuracy']}")
    print(f"  Precision: {summary['overall']['precision']}")
    print(f"  Recall:    {summary['overall']['recall']}")
    print(f"  F1:        {summary['overall']['f1']}")
    print()
    print(f"{'Language / Stage':<28} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'N':>4}")
    print("-" * 70)
    for key, metrics in sorted(summary["by_lang_stage"].items()):
        print(
            f"{key:<28} {metrics['accuracy']:>6} {metrics['precision']:>6} "
            f"{metrics['recall']:>6} {metrics['f1']:>6} {metrics['total']:>4}"
        )
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main_async())
