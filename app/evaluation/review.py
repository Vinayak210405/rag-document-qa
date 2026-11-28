"""Human label review and question authoring for the evaluation dataset.

Labels written by an AI are hypotheses. ``review`` walks you through each unverified question, shows the gold
quotes in their surrounding text, and records ``human_verified: true`` only when you say yes. ``add`` lets you
write your own questions; quotes are checked against the corpus as you type, so label rot cannot be introduced.

    uv run python -m app.evaluation.review review          # verify existing labels
    uv run python -m app.evaluation.review add             # author new questions (label_source=human_authored)

Edits are written back to the dataset JSON only when you finish (or quit) a session.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable

from app.evaluation.dataset import (
    DEFAULT_CORPUS_DIR, DEFAULT_DATASET_PATH, ABSTAIN_CATEGORIES, Category, EvalDataset, Question,
    load_dataset, validate_dataset,
)

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


def _context(text: str, quote: str, lines: int = 1) -> str:
    """The quote's line plus ``lines`` neighbours each side, with the quote marked."""
    all_lines = text.splitlines()
    pos = text.find(quote)
    if pos < 0:
        return "  (quote NOT FOUND in document)"
    idx = text.count("\n", 0, pos)
    lo, hi = max(0, idx - lines), min(len(all_lines), idx + lines + 1)
    return "\n".join(("  >> " if i == idx else "     ") + all_lines[i] for i in range(lo, hi))


def _show_question(q: Question, corpus: Path, out: OutputFn) -> None:
    out(f"\n[{q.id}] {q.category}  (label source: {q.label_source})")
    out(f"  QUESTION : {q.question}")
    out(f"  REF ANSWER: {q.reference_answer}")
    if not q.answerable:
        out("  EXPECTED : the system should REFUSE (the corpus does not answer this).")
    for kind, passages in (("EVIDENCE", q.evidence), ("DISTRACTOR (must not be relied on)", q.distractors)):
        for p in passages:
            grade = f" grade {p.grade}" if hasattr(p, "grade") else ""
            out(f"  {kind}{grade} in {p.doc}:")
            path = corpus / p.doc
            out(_context(path.read_text(encoding="utf-8"), p.quote) if path.is_file() else "  (document missing)")


def review(dataset_path: Path, corpus: Path, ask: InputFn = input, out: OutputFn = print) -> dict[str, list[str]]:
    """Interactive verification. Returns {'verified': [...], 'flagged': [...], 'skipped': [...]}."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in raw["questions"]}
    todo = [q for q in load_dataset(dataset_path).questions if not q.human_verified]
    result: dict[str, list[str]] = {"verified": [], "flagged": [], "skipped": []}
    out(f"{len(todo)} unverified question(s). For each: does the reference answer follow from the quoted text, "
        "and would you accept it as correct?")
    for q in todo:
        _show_question(q, corpus, out)
        while True:
            choice = ask("  Verify? [y]es correct / [n]o wrong (flag) / [s]kip / [q]uit: ").strip().lower()
            if choice in {"y", "n", "s", "q"}:
                break
        if choice == "q":
            break
        if choice == "y":
            by_id[q.id]["human_verified"] = True
            result["verified"].append(q.id)
        elif choice == "n":
            result["flagged"].append(q.id)
        else:
            result["skipped"].append(q.id)
    if result["verified"]:
        dataset_path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out(f"\nVerified {len(result['verified'])}, flagged {len(result['flagged'])}, skipped {len(result['skipped'])}.")
    if result["flagged"]:
        out(f"Flagged for fixing (edit or tell Claude): {', '.join(result['flagged'])}")
    return result


def _next_id(raw: dict) -> str:
    nums = [int(q["id"][1:]) for q in raw["questions"] if q["id"][1:].isdigit()]
    return f"q{max(nums, default=0) + 1:03d}"


def _ask_quote(corpus: Path, ask: InputFn, out: OutputFn) -> dict | None:
    doc = ask("    document file name (blank to finish evidence): ").strip()
    if not doc:
        return None
    path = corpus / doc
    if not path.is_file():
        out(f"    no such file in corpus: {doc}")
        return {}
    quote = ask("    exact quote (copy-paste from the document): ").strip()
    n = path.read_text(encoding="utf-8").count(quote) if quote else 0
    if n != 1:
        out(f"    quote must occur exactly once in {doc} (found {n}). Try again.")
        return {}
    return {"doc": doc, "quote": quote}


def add(dataset_path: Path, corpus: Path, ask: InputFn = input, out: OutputFn = print) -> list[str]:
    """Interactively author questions. Returns the new ids."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    cats = [c.value for c in Category]
    created: list[str] = []
    while True:
        qid = _next_id(raw)
        out(f"\nNew question {qid}. Categories: {', '.join(cats)}")
        cat = ask("  category: ").strip()
        if cat not in cats:
            out("  unknown category")
            continue
        question = ask("  question: ").strip()
        answer = ask("  reference answer (for unanswerable: what a good refusal says): ").strip()
        entry: dict = {"id": qid, "category": cat, "question": question, "answerable": Category(cat) not in ABSTAIN_CATEGORIES,
                       "reference_answer": answer, "evidence": [], "distractors": [],
                       "label_source": "human_authored", "human_verified": True}
        if entry["answerable"]:
            out("  evidence (grade 2 = required, 1 = helpful):")
            while True:
                p = _ask_quote(corpus, ask, out)
                if p is None:
                    break
                if p:
                    grade = ask("    grade [2]: ").strip() or "2"
                    entry["evidence"].append({**p, "grade": int(grade) if grade in {"1", "2"} else 2})
        try:
            Question.model_validate(entry)
        except ValueError as exc:
            out(f"  rejected: {exc}")
            continue
        raw["questions"].append(entry)
        created.append(qid)
        if ask("  add another? [y/N]: ").strip().lower() != "y":
            break
    if created:
        _write_checked(dataset_path, raw, corpus)
        out(f"Saved {len(created)} question(s): {', '.join(created)}")
    return created


def _write_checked(path: Path, raw: dict, corpus: Path) -> None:
    EvalDataset.model_validate(raw)
    path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    problems = validate_dataset(load_dataset(path), corpus)
    if problems:
        print("WARNING: dataset now has problems:\n  " + "\n  ".join(problems))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify labels or add human-authored questions.")
    p.add_argument("mode", choices=["review", "add"])
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    p.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_DIR)
    args = p.parse_args(argv)
    (review if args.mode == "review" else add)(args.dataset, args.corpus)
    return 0


if __name__ == "__main__":
    sys.exit(main())
