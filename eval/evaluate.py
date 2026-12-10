"""Ask the running service all 15 questions, grade them, and write results.csv.

  python -m eval.evaluate               ask the service, grade, and save everything
  python -m eval.evaluate --from-saved  no new AI calls: use the saved answers and
                                        apply your judgement in eval/manual_review.json
"""
import csv
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000")
COLUMNS = ["id", "question", "answered", "answer", "citations", "outcome", "notes"]
OUTCOMES = {"correct", "partially_correct", "incorrect",
            "correct_refusal", "wrong_refusal", "missed_refusal"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalise(text: str) -> str:
    """Ignore Markdown symbols and extra spaces, as the contract's quote check does."""
    return " ".join(re.sub(r"[*#-]", " ", text).split())


def section_text(doc_id: str, section: str) -> str:
    """One numbered section, read straight from the policy file (not via the app)."""
    path = ROOT / "policies" / f"{doc_id}.md"
    if not path.is_file():
        return ""
    pattern = rf"^## {re.escape(section)}\.[^\n]*\n(.*?)(?=^## |\Z)"
    match = re.search(pattern, path.read_text(encoding="utf-8"), re.M | re.S)
    return match.group(1) if match else ""


def bad_citations(citations: list) -> list[str]:
    """Citations whose quote is not word for word in the section they name."""
    bad = []
    for c in citations:
        quote = normalise(c["quote"])
        if not quote or quote not in normalise(section_text(c["doc_id"], c["section"])):
            bad.append(f'{c["doc_id"]}#{c["section"]}')
    return bad


def cited_sections(citations: list) -> list[str]:
    """doc_id#section values, each listed once."""
    return list(dict.fromkeys(f'{c["doc_id"]}#{c["section"]}' for c in citations))


def grade(expected: dict, record: dict) -> tuple[str, str]:
    """A first grade by simple rules. A person must still read every answer."""
    if record["status"] != 200:
        return "incorrect", f"request failed (status {record['status']}): {record['response']}"
    reply = record["response"]
    if not expected["answerable"]:
        if reply["answered"] or reply["citations"]:
            return "missed_refusal", "answered although the documents do not contain it"
        return "correct_refusal", ""
    if not reply["answered"]:
        return "wrong_refusal", "refused although the documents contain the answer"

    missing_facts = [p for p in expected["key_facts"] if not re.search(p, reply["answer"], re.I)]
    cited = cited_sections(reply["citations"])
    missing_sections = [s for s in expected["sections"] if s not in cited]
    not_found = bad_citations(reply["citations"])

    problems = []
    if missing_facts:
        problems.append(f"answer lacks expected fact(s): {', '.join(missing_facts)}")
    if missing_sections:
        problems.append(f"did not cite: {', '.join(missing_sections)}")
    if not_found or not reply["citations"]:
        problems.append(f"citation missing or not found in source: {', '.join(not_found)}")
    if not problems:
        return "correct", ""
    all_wrong = len(missing_facts) == len(expected["key_facts"])
    return ("incorrect" if all_wrong else "partially_correct"), "; ".join(problems)


def ask_service(question: str) -> dict:
    started = time.monotonic()
    try:
        reply = httpx.post(f"{BASE_URL}/ask", json={"question": question}, timeout=60)
        status, body = reply.status_code, reply.json()
    except (httpx.HTTPError, ValueError) as error:
        status, body = 0, {"error": str(error)}
    return {"status": status, "response": body, "seconds": round(time.monotonic() - started, 1)}


def new_run() -> dict:
    try:
        httpx.get(f"{BASE_URL}/health", timeout=10).raise_for_status()
    except httpx.HTTPError:
        sys.exit(f"No service at {BASE_URL}. Start it in another terminal: python -m app.main")
    with open(ROOT / "test_questions.csv", encoding="utf-8", newline="") as file:
        questions = list(csv.DictReader(file))
    run = {"run_id": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "records": []}
    for row in questions:
        print(f"Asking question {row['id']}...", flush=True)
        run["records"].append({**row, **ask_service(row["question"])})
    (EVAL / "last_run.json").write_text(
        json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    return run


def main() -> None:
    from_saved = "--from-saved" in sys.argv
    key = read_json(EVAL / "reference_answers.json")
    run = read_json(EVAL / "last_run.json") if from_saved else new_run()

    reviews = {}
    review_path = EVAL / "manual_review.json"
    if from_saved and review_path.is_file():
        review = read_json(review_path)
        if review["run_id"] != run["run_id"]:
            sys.exit("manual_review.json belongs to a different run. Review the new answers first.")
        reviews = review["reviews"]

    rows, checked, not_found = [], 0, 0
    for record in run["records"]:
        reply = record["response"] if record["status"] == 200 else {}
        citations = reply.get("citations", [])
        checked += len(citations)
        not_found += len(bad_citations(citations))
        outcome, notes = grade(key[record["id"]], record)
        if record["id"] in reviews:  # your judgement replaces the rule-based grade
            outcome, notes = reviews[record["id"]]["outcome"], reviews[record["id"]]["notes"]
        if outcome not in OUTCOMES:
            sys.exit(f"Question {record['id']}: '{outcome}' is not an allowed outcome.")
        rows.append({
            "id": record["id"],
            "question": record["question"],
            "answered": {True: "true", False: "false"}.get(reply.get("answered"), ""),
            "answer": reply.get("answer", ""),
            "citations": ";".join(cited_sections(citations)),
            "outcome": outcome,
            "notes": notes,
        })

    with open(ROOT / "results.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    for row in rows:
        print(f"\nQ{row['id']}: {row['question']}")
        print(f"  answered={row['answered']}  grade={row['outcome']}")
        print(f"  {row['answer']}")
        if row["citations"]:
            print(f"  cites: {row['citations']}")
        if row["notes"]:
            print(f"  notes: {row['notes']}")

    counts = Counter(row["outcome"] for row in rows)
    failures = len(rows) - counts["correct"] - counts["correct_refusal"]
    print(f"\nrun_id: {run['run_id']}")
    print(f"Correct answers: {counts['correct']}")
    print(f"Correct refusals: {counts['correct_refusal']}")
    print(f"Failures: {failures}")
    print(f"Citations checked against the files: {checked}, not found: {not_found}")
    print(f"Slowest request: {max(r['seconds'] for r in run['records'])} seconds")


if __name__ == "__main__":
    main()