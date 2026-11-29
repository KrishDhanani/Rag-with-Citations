"""
Check the gold pages in the question set against the PDFs (Dev 4).

For every answerable question it opens the gold page(s) in the PDF named in
`gold_source` and looks for the question's `answer_terms`. Every term must be
found on at least one of the gold pages.

    python -m scripts.check_gold_pages                 # all answerable questions
    python -m scripts.check_gold_pages --only a18 a21  # a few questions
    python -m scripts.check_gold_pages --show          # also print the matching text

FOUND      all answer terms are on the gold page(s)
NOT FOUND  a term is missing; the script then searches the whole book and
           suggests pages where it does appear. Check those and fix gold_pages.

Page numbers are 1-based PDF pages, exactly as the system cites them.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pymupdf

from src import config

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUESTIONS = REPO_ROOT / "eval" / "questions.jsonl"


def flat(text):
    return " ".join(text.split())


def page_texts(pdf_path, cache={}):
    if pdf_path not in cache:
        with pymupdf.open(pdf_path) as pdf:
            cache[pdf_path] = [flat(page.get_text()) for page in pdf]
    return cache[pdf_path]


def snippet(text, pattern, width=90):
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return ""
    return "…" + text[max(0, m.start() - width):m.end() + width] + "…"


def check(question, data_dir, show):
    source = question.get("gold_source")
    terms = question.get("answer_terms") or []
    pages = question.get("gold_pages") or []
    if not source or not terms or not pages:
        return "SKIP", "needs gold_source, gold_pages and answer_terms"
    pdf_path = data_dir / source
    if not pdf_path.is_file():
        return "SKIP", f"PDF not found: {pdf_path}"
    texts = page_texts(pdf_path)

    missing = []
    for term in terms:
        if not any(1 <= p <= len(texts) and re.search(term, texts[p - 1], re.IGNORECASE) for p in pages):
            missing.append(term)
    # pages in other books (also_in) must contain every answer term themselves
    for ref in question.get("also_in") or []:
        other = data_dir / ref["source"]
        if not other.is_file():
            return "SKIP", f"PDF not found: {other}"
        other_texts = page_texts(other)
        for p in ref["pages"]:
            if not (1 <= p <= len(other_texts)
                    and all(re.search(t, other_texts[p - 1], re.IGNORECASE) for t in terms)):
                missing.append(f"{ref['source'][:2]}p.{p}")
    if not missing:
        detail = ""
        if show:
            p = next(p for p in pages if re.search(terms[0], texts[p - 1], re.IGNORECASE))
            detail = f"p.{p}: {snippet(texts[p - 1], terms[0])}"
        return "FOUND", detail

    # suggest pages in the same book that contain every term
    suggestions = [i + 1 for i, t in enumerate(texts)
                   if all(re.search(term, t, re.IGNORECASE) for term in terms)]
    return "NOT FOUND", (f"missing {missing} on pages {pages}; "
                         f"pages with all terms: {suggestions[:10] or 'none'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--only", nargs="+", help="question ids to check")
    parser.add_argument("--show", action="store_true", help="print the matching text")
    args = parser.parse_args(argv)

    with open(args.questions, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    questions = [q for q in questions if q.get("answerable")]
    if args.only:
        questions = [q for q in questions if q["id"] in set(args.only)]

    counts = {"FOUND": 0, "NOT FOUND": 0, "SKIP": 0}
    for q in questions:
        status, detail = check(q, args.data_dir, args.show)
        counts[status] += 1
        print(f"{status:9} {q['id']}  {q['question']}")
        if detail:
            print(f"          {detail}")
    print(f"\n{counts['FOUND']} found, {counts['NOT FOUND']} not found, {counts['SKIP']} skipped")
    return 1 if counts["NOT FOUND"] else 0


if __name__ == "__main__":
    sys.exit(main())