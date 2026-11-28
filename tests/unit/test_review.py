import json
import shutil
from pathlib import Path

from app.evaluation.dataset import DEFAULT_CORPUS_DIR, DEFAULT_DATASET_PATH, load_dataset, validate_dataset
from app.evaluation.review import add, review


def _scripted(answers):
    it = iter(answers)
    return lambda prompt: next(it)


def _copy(tmp_path: Path) -> Path:
    dst = tmp_path / "d.json"
    shutil.copy(DEFAULT_DATASET_PATH, dst)
    return dst


def test_review_marks_only_yes(tmp_path):
    ds = _copy(tmp_path)
    res = review(ds, DEFAULT_CORPUS_DIR, _scripted(["y", "n", "s", "q"]), lambda s: None)
    assert (len(res["verified"]), len(res["flagged"]), len(res["skipped"])) == (1, 1, 1)
    loaded = load_dataset(ds)
    assert sum(q.human_verified for q in loaded.questions) == 1
    assert validate_dataset(loaded, DEFAULT_CORPUS_DIR) == []


def test_review_quit_without_yes_leaves_file_untouched(tmp_path):
    ds = _copy(tmp_path)
    before = ds.read_text("utf-8")
    review(ds, DEFAULT_CORPUS_DIR, _scripted(["n", "q"]), lambda s: None)
    assert ds.read_text("utf-8") == before


def test_add_validates_quote_and_saves(tmp_path):
    ds = _copy(tmp_path)
    quote = "Passwords must contain at least 14 characters."
    answers = ["direct_factual", "How long must a password be?", "14 characters.",
               "it_security_handbook.txt", "not a real quote", "it_security_handbook.txt", quote, "2", "", "n"]
    new = add(ds, DEFAULT_CORPUS_DIR, _scripted(answers), lambda s: None)
    assert new == ["q025"]
    q = [x for x in load_dataset(ds).questions if x.id == "q025"][0]
    assert q.label_source == "human_authored" and q.human_verified and q.evidence[0].quote == quote
    assert validate_dataset(load_dataset(ds), DEFAULT_CORPUS_DIR) == []


def test_add_unanswerable_needs_no_evidence(tmp_path):
    ds = _copy(tmp_path)
    new = add(ds, DEFAULT_CORPUS_DIR, _scripted(["unanswerable", "Who won the 2030 World Cup?", "Not in the documents.", "n"]),
              lambda s: None)
    assert new and not json.loads(ds.read_text("utf-8"))["questions"][-1]["answerable"]
