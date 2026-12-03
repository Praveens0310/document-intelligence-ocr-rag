#!/usr/bin/env python3
"""End-to-end driver: runs every pipeline stage in its own process (so each
model's memory is released between stages), then prints the evaluation.

Usage (from the repo root, with the venv active):
    python run_pipeline.py [--skip-generate]

Stages:
  1. generate_docs.py  — synthetic pharma documents (images + ground truth)
  2. ocr_extract.py    — Tesseract OCR
  3. hf_extract.py     — Hugging Face QA transformer -> structured JSON
  4. rag_query.py --build — LangChain + FAISS index
  5. evaluate.py       — OCR / field / RAG accuracy
"""
import argparse
import subprocess
import sys


def run(cmd, label):
    print(f"\n### {label}: {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, check=False)
    if r.returncode != 0:
        print(f"FAILED: {label} (exit {r.returncode})")
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-generate", action="store_true")
    args = ap.parse_args()
    py = sys.executable

    if not args.skip_generate:
        run([py, "src/generate_docs.py", "--out", "data"], "1/5 generate docs")
    run([py, "src/ocr_extract.py", "--data", "data", "--out", "output"],
        "2/5 OCR (Tesseract)")
    run([py, "src/hf_extract.py", "--ocr", "output/ocr_text.json",
         "--out", "output"], "3/5 HF extraction")
    run([py, "src/rag_query.py", "--build", "--ocr", "output/ocr_text.json"],
        "4/5 build FAISS index")
    run([py, "src/evaluate.py", "--data", "data", "--out", "output"],
        "5/5 evaluate")
    print("\nPipeline complete. See output/evaluation.json and README.md.")


if __name__ == "__main__":
    main()
