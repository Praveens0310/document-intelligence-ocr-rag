#!/usr/bin/env python3
"""Stage 4 — Honest evaluation of the whole pipeline.

1. OCR quality: character- and word-level similarity (difflib ratio) between
   Tesseract output and the ground-truth document text.
2. Field extraction: per-field exact match (after normalisation) between the
   Hugging Face QA extraction and the ground-truth fields.
3. RAG Q&A: fixed questions with expected answers and expected source docs;
   an answer counts as correct if it contains the expected value, and
   retrieval counts as correct if the expected doc is among the sources.

Reads  data/ground_truth.json, output/ocr_text.json, output/structured.json.
Writes output/evaluation.json and prints a summary.

Run:  python src/evaluate.py [--data data] [--out output]
"""
import argparse
import difflib
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

RAG_QUESTIONS = [
    {"q": "What drug was prescribed to Aarav Sharma?",
     "expected": "Amoxicillin", "source": "RX-001"},
    {"q": "What is the total amount of invoice INV-2026-0142?",
     "expected": "2185.95", "source": "INV-001"},
    {"q": "What was Priya Verma's Vitamin D result?",
     "expected": "22", "source": "LAB-002"},
    {"q": "What is Aarav Sharma's diagnosis?",
     "expected": "Acute bacterial sinusitis", "source": "CF-001"},
    {"q": "What is the haemoglobin result in LAB-001?",
     "expected": "13.8", "source": "LAB-001"},
    {"q": "Who is the attending physician for Priya Verma?",
     "expected": "Arjun Patel", "source": "CF-002"},
    {"q": "What is the invoice number of the LabCare Reagents invoice?",
     "expected": "INV-2026-0143", "source": "INV-002"},
    {"q": "What is the dosage of Cetirizine prescribed to Priya Verma?",
     "expected": "10 mg", "source": "RX-002"},
]


def normalise(s):
    s = str(s).lower()
    # OCR often splits decimals: "2185. 95" -> "2185.95"
    s = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", s)
    s = re.sub(r"[^a-z0-9.]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def numbers(s):
    s = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", str(s))
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]


def field_matches(expected, got):
    """Exact match after normalisation, or numeric equality for numbers."""
    if not str(got).strip():
        return False
    e, g = normalise(expected), normalise(got)
    if e == g:
        return True
    en, gn = numbers(expected), numbers(got)
    if en and gn and len(en) == len(gn):
        return all(abs(a - b) < 0.01 for a, b in zip(en, gn))
    # allow the expected value to appear inside a longer answer
    return e in g or g in e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()

    with open(os.path.join(args.data, "ground_truth.json")) as f:
        gt = {d["doc_id"]: d for d in json.load(f)}
    with open(os.path.join(args.out, "ocr_text.json")) as f:
        ocr = {d["doc_id"]: d for d in json.load(f)}
    with open(os.path.join(args.out, "structured.json")) as f:
        structured = {d["doc_id"]: d for d in json.load(f)}

    # --- 1. OCR quality -----------------------------------------------------
    ocr_rows = []
    for doc_id, g in gt.items():
        o = ocr[doc_id]["text"]
        char_acc = difflib.SequenceMatcher(None, g["text"], o).ratio()
        word_acc = difflib.SequenceMatcher(
            None, g["text"].split(), o.split()).ratio()
        ocr_rows.append({
            "doc_id": doc_id, "doc_type": g["doc_type"],
            "char_accuracy": round(char_acc, 3),
            "word_accuracy": round(word_acc, 3),
            "mean_confidence": ocr[doc_id]["mean_confidence"],
        })
    ocr_summary = {
        "mean_char_accuracy": round(
            sum(r["char_accuracy"] for r in ocr_rows) / len(ocr_rows), 3),
        "mean_word_accuracy": round(
            sum(r["word_accuracy"] for r in ocr_rows) / len(ocr_rows), 3),
        "mean_confidence": round(
            sum(r["mean_confidence"] for r in ocr_rows) / len(ocr_rows), 1),
    }

    # --- 2. Field extraction ------------------------------------------------
    field_rows = []
    total, correct = 0, 0
    for doc_id, g in gt.items():
        for name, expected in g["fields"].items():
            got = structured[doc_id]["fields"].get(name, {}).get("value", "")
            ok = field_matches(expected, got)
            total += 1
            correct += int(ok)
            field_rows.append({
                "doc_id": doc_id, "doc_type": g["doc_type"], "field": name,
                "expected": expected, "got": got, "correct": ok,
            })
    field_summary = {
        "correct": correct, "total": total,
        "accuracy": round(correct / total, 3) if total else 0,
    }

    # --- 3. RAG Q&A ---------------------------------------------------------
    import rag_query

    if not os.path.isdir(rag_query.INDEX_DIR):
        rag_query.build_index(os.path.join(args.out, "ocr_text.json"))
    store = rag_query.load_index()
    qa = rag_query.load_qa()
    rag_rows = []
    rag_correct = 0
    for item in RAG_QUESTIONS:
        res = rag_query.answer(item["q"], store, qa, top_k=4)
        ok = field_matches(item["expected"], res["answer"])
        src_ok = item["source"] in res["sources"]
        rag_correct += int(ok)
        rag_rows.append({**item, **res, "correct": ok, "source_correct": src_ok})
    rag_summary = {
        "correct": rag_correct, "total": len(RAG_QUESTIONS),
        "accuracy": round(rag_correct / len(RAG_QUESTIONS), 3),
        "retrieval_accuracy": round(
            sum(r["source_correct"] for r in rag_rows) / len(rag_rows), 3),
    }

    evaluation = {
        "ocr": {"per_document": ocr_rows, "summary": ocr_summary},
        "field_extraction": {"per_field": field_rows, "summary": field_summary},
        "rag_qa": {"questions": rag_rows, "summary": rag_summary},
    }
    out_path = os.path.join(args.out, "evaluation.json")
    with open(out_path, "w") as f:
        json.dump(evaluation, f, indent=2)

    print("\n===== EVALUATION =====")
    print(f"OCR:      mean char accuracy {ocr_summary['mean_char_accuracy']}, "
          f"mean word accuracy {ocr_summary['mean_word_accuracy']}, "
          f"mean Tesseract confidence {ocr_summary['mean_confidence']}")
    print(f"Fields:   {field_summary['correct']}/{field_summary['total']} "
          f"= {field_summary['accuracy']}")
    print(f"RAG Q&A:  {rag_summary['correct']}/{rag_summary['total']} "
          f"= {rag_summary['accuracy']} (retrieval {rag_summary['retrieval_accuracy']})")
    for r in field_rows:
        if not r["correct"]:
            print(f"  MISS {r['doc_id']} {r['field']}: expected "
                  f"'{r['expected']}' got '{r['got']}'")
    for r in rag_rows:
        mark = "OK  " if r["correct"] else "MISS"
        print(f"  {mark} RAG: {r['q']} -> '{r['answer']}' "
              f"(expected '{r['expected']}', sources {r['sources']})")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
