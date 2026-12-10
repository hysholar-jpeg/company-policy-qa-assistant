"""Does the search find the sections that hold each answer?

Uses only the search (no AI), so it is free and fast to run.
Run from the project folder:  python -m eval.retrieval_check
"""
import csv
import json
from pathlib import Path

from app.ingest import load_chunks
from app.retrieval import Retriever

ROOT = Path(__file__).resolve().parent.parent
K_VALUES = (4, 6, 8, 10, 12)


def main() -> None:
    key = json.loads((ROOT / "eval" / "reference_answers.json").read_text(encoding="utf-8"))
    with open(ROOT / "test_questions.csv", encoding="utf-8", newline="") as file:
        questions = {row["id"]: row["question"] for row in csv.DictReader(file)}

    chunks = load_chunks()
    retriever = Retriever(chunks)
    print("Mode:", retriever.mode)

    all_ranks = []  # one list per answerable question: the place of each needed section
    for qid, entry in key.items():
        if not entry["answerable"]:
            continue
        # Ask for every section, so we can see the place of the ones we need.
        order = [c.chunk_id for c in retriever.search(questions[qid], k=len(chunks))]
        ranks = [order.index(s) + 1 if s in order else 999 for s in entry["sections"]]
        all_ranks.append(ranks)
        places = ", ".join(f"{s} = {r}" for s, r in zip(entry["sections"], ranks))
        print(f"Q{qid}: {places}")

    needed = sum(len(ranks) for ranks in all_ranks)
    for k in K_VALUES:
        found = sum(1 for ranks in all_ranks for r in ranks if r <= k)
        complete = sum(1 for ranks in all_ranks if max(ranks) <= k)
        print(f"k={k}: found {found}/{needed} sections, "
              f"{complete}/{len(all_ranks)} questions complete")


if __name__ == "__main__":
    main()