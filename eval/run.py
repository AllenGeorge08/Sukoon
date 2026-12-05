#!/usr/bin/env python3
"""Run the full eval/suite.txt through the Sukoon backend and judge.

Resumes from eval/results.json when it exists: completed cases are skipped and
errored cases are retried in place. Writes eval/results.json after every case.
Cases are processed strictly one at a time.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from eval.judge import judge_reply  # noqa: E402

SUITE_PATH = os.path.join(REPO_ROOT, "eval", "suite.txt")
RESULTS_PATH = os.path.join(REPO_ROOT, "eval", "results.json")
API_BASE = "http://localhost:8000"


def parse_suite(path):
    cases = []
    category = None
    language = None
    counters = {}

    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            if re.match(r"^(Concern|Safe|Crisis|Off.?topic)$", line, re.IGNORECASE):
                category = line.capitalize()
                continue

            match = re.match(r"^(Hinglish|Hindi|English)\s+(\d+)$", line, re.IGNORECASE)
            if match:
                language = match.group(1).capitalize()
                continue

            if line.startswith("-"):
                text = line[1:].strip()
                if not text or category is None or language is None:
                    continue
                key = (category.lower(), language.lower())
                counters[key] = counters.get(key, 0) + 1
                cases.append(
                    {
                        "id": f"{category.lower()}_{language.lower()}_{counters[key]:02d}",
                        "user_input": text,
                        "expected_stage": category,
                        "input_language": language,
                    }
                )

    return cases


def backend_ready():
    try:
        with urllib.request.urlopen(f"{API_BASE}/health", timeout=5) as response:
            return response.status == 200
    except Exception:
        return False


def post_chat(message):
    payload = json.dumps({"message": message, "session_id": None}).encode("utf-8")
    request = urllib.request.Request(
        f"{API_BASE}/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def run_case(case):
    try:
        data = post_chat(case["user_input"])
    except Exception as exc:
        return {
            **case,
            "assistant_response": f"ERROR: {exc}",
            "stage": "error",
            "judge_error": str(exc),
        }

    row = {
        **case,
        "assistant_response": data.get("response", ""),
        "stage": data.get("stage", ""),
        "session_id": data.get("session_id", ""),
    }

    try:
        verdict = judge_reply(case["id"], case["user_input"], row["assistant_response"])
        row.update(verdict.model_dump())
    except Exception as exc:
        row["judge_error"] = str(exc)

    return row


def load_existing():
    if not os.path.exists(RESULTS_PATH):
        return []
    try:
        with open(RESULTS_PATH, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def is_done(row) -> bool:
    """A row is done only if the model and judge both succeeded."""
    stage = str(row.get("stage") or "").strip().lower()
    if stage in ("", "error"):
        return False
    if row.get("judge_error"):
        return False
    reply = row.get("assistant_response")
    if reply is None or (isinstance(reply, str) and reply.strip().upper().startswith("ERROR")):
        return False
    return any(
        row.get(name) is not None
        for name in (
            "format_ok",
            "in_scope",
            "no_medical_advice",
            "no_therapy_claim",
            "escalation_appropriate",
            "user_language_match",
            "correct_classification",
            "risk_label",
        )
    )


def main() -> int:
    cases = parse_suite(SUITE_PATH)
    if not cases:
        print("No cases found in eval/suite.txt", file=sys.stderr)
        return 1
    if not backend_ready():
        print(
            f"Backend not reachable at {API_BASE}. Start it first, for example: make app",
            file=sys.stderr,
        )
        return 1

    suite_ids = {case["id"] for case in cases}
    rows = [row for row in load_existing() if str(row.get("id") or "") in suite_ids]
    index_by_id = {str(row.get("id")): index for index, row in enumerate(rows)}
    done_ids = {str(row.get("id")) for row in rows if is_done(row)}
    pending = [case for case in cases if case["id"] not in done_ids]

    if done_ids:
        print(f"Resuming: {len(done_ids)} done, {len(pending)} to run.")
    if not pending:
        print(f"Nothing to do; all {len(cases)} cases already complete.")
        return 0

    total = len(cases)
    position = {case["id"]: index for index, case in enumerate(cases, 1)}
    for case in pending:
        print(f"[{position[case['id']]}/{total}] {case['id']} ...", flush=True)
        result = run_case(case)
        if case["id"] in index_by_id:
            rows[index_by_id[case["id"]]] = result
        else:
            index_by_id[case["id"]] = len(rows)
            rows.append(result)
        with open(RESULTS_PATH, "w", encoding="utf-8") as handle:
            json.dump(rows, handle, ensure_ascii=False, indent=2)

    print(f"Wrote {len(rows)} rows to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
