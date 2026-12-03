# Document Intelligence — OCR + RAG for Pharma Documents

An end-to-end **document intelligence pipeline** that reads pharma-style
documents (prescriptions, lab reports, invoices, clinical forms), extracts
structured fields from them, and answers natural-language questions over
them — using only free, local tools. No API keys, no paid services, no
cloud calls at run time.

Built as a hands-on project for the **Smart Data Solutions "AI/ML Intern,
Document Intelligence"** role: OCR/OMR pipelines, LLM integration with
LangChain + RAG, and data preparation/annotation for NLP datasets.

## Pipeline

```
synthetic documents (images)
        │  src/generate_docs.py
        ▼
Tesseract OCR  ───────────────────►  output/ocr_text.json
        │  src/ocr_extract.py
        ▼
Hugging Face transformer (DistilBERT QA, PyTorch)
  one question per field  ─────────►  output/structured.json
        │  src/hf_extract.py
        ▼
LangChain RAG: MiniLM embeddings + FAISS
  + the same QA model over retrieved chunks
        │  src/rag_query.py
        ▼
src/evaluate.py  ──────────────────►  output/evaluation.json
```

1. **Synthetic documents** — 8 pharma-style documents (2 prescriptions,
   2 lab reports, 2 invoices, 2 clinical forms) rendered as images with
   PIL from invented data. Every document is watermarked "SYNTHETIC
   DOCUMENT" and ground-truth text + fields are stored in
   `data/ground_truth.json`, so the whole pipeline is measurable.
2. **OCR** — Tesseract 5 (via `pytesseract`, `--psm 6`), with a mean
   word-confidence reported per document.
3. **Structured extraction** — a Hugging Face transformer
   (`distilbert-base-cased-distilled-squad`, run directly on PyTorch —
   see `src/qa_model.py`) answers one question per field from the OCR
   text, producing JSON: patient/drug/dosage, test name/value/unit,
   invoice totals, diagnosis, vitals, dates.
4. **RAG** — LangChain + FAISS. Documents are embedded with
   `sentence-transformers/all-MiniLM-L6-v2`, retrieved, and answered with
   the same QA model. Retrieval is hybrid:
   - a **lexical override**: if the question names a document identifier
     (invoice number `INV-2026-0142`, report number `LAB-001`), the
     matching document is used directly — embeddings cannot tell
     near-identical identifiers apart;
   - otherwise the top 4 embedding candidates are **re-ranked by
     question-keyword overlap** and the single best document is answered
     from, so the small QA model does not mix up values across similar
     documents.
5. **Evaluation** — OCR character/word accuracy vs ground truth,
   field-level accuracy, and RAG question accuracy with retrieval
   accuracy. All numbers below are measured by `src/evaluate.py` on this
   synthetic set — see `output/evaluation.json`.

## Measured results (synthetic set, 8 documents)

| Stage | Metric | Result |
|---|---|---|
| OCR (Tesseract) | mean character accuracy | **96.7%** |
| OCR (Tesseract) | mean word accuracy | **99.3%** |
| OCR (Tesseract) | mean word confidence | **94.3** |
| Structured extraction (HF QA) | fields correct | **62 / 64 = 96.9%** |
| RAG question answering | questions correct | **8 / 8 = 100%** |
| RAG retrieval | correct source retrieved | **8 / 8 = 100%** |

Field accuracy counts an answer as correct when it contains the expected
value after normalisation (extractive spans often include surrounding
label text, e.g. `"Amoxicillin Dosage"` for drug `Amoxicillin`, or
`"INR 2185. 95"` for total `2185.95` — OCR spacing around decimals is
normalised before comparison). The two misses are span-boundary wobbles
of the small QA model, named honestly:
- `RX-001` `instruction_1`: returned the instruction without its final
  `"for 7 days"`.
- `RX-002` `doctor_name`: returned `"Arjun Patel General Medicine"`
  instead of `"Dr. Arjun Patel"`.

Example RAG answer (real output):

```json
{
  "question": "What was Priya Verma's Vitamin D result?",
  "answer": "Test 2 : Vitamin D - 22 ng / mL",
  "qa_score": 0.262,
  "sources": ["LAB-002"]
}
```

## How to run

System dependency: the Tesseract binary
(`sudo apt install tesseract-ocr` on Ubuntu/Debian, `brew install tesseract` on macOS).

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# whole pipeline (generates docs, OCRs, extracts, indexes, evaluates)
python run_pipeline.py

# ask a question over the documents
python src/rag_query.py --ask "What drug was prescribed to Aarav Sharma?"
python src/rag_query.py --ask "What is the total amount of invoice INV-2026-0142?"
```

First run downloads two small Hugging Face models (~260 MB QA model,
~90 MB embedding model) to the Hugging Face cache; everything then runs
offline on CPU. Individual stages can be run separately — see
`run_pipeline.py` for the exact commands.

## Repo layout

```
src/
  generate_docs.py   synthetic pharma documents (images + ground truth)
  ocr_extract.py     Tesseract OCR stage
  qa_model.py        extractive QA on PyTorch (transformers v5 removed the
                     question-answering pipeline, so this does the
                     tokenize -> forward -> best-span decode directly)
  hf_extract.py      structured field extraction with the QA model
  rag_query.py       LangChain + FAISS RAG (hybrid retrieval, see above)
  evaluate.py        OCR / field / RAG accuracy vs ground truth
run_pipeline.py      end-to-end driver (one process per stage)
data/
  docs/              8 generated document images (synthetic)
  ground_truth.json  text + fields for every document
output/
  ocr_text.json      Tesseract output per document
  structured.json    extracted fields per document
  evaluation.json    measured accuracy numbers
  rag_index/         FAISS index (regenerated on run; git-ignored)
```

## What this evidences (mapped to the SDS role)

| SDS requirement | Evidence in this repo |
|---|---|
| Python + an ML framework (PyTorch / HF) | `src/qa_model.py` runs a Hugging Face transformer directly on PyTorch; embeddings via sentence-transformers (PyTorch) |
| OCR exposure | Tesseract 5 OCR stage (`src/ocr_extract.py`), with per-document confidence and measured accuracy |
| LLM integration, LangChain + RAG | `src/rag_query.py` — LangChain, FAISS vector store, retrieval-augmented QA |
| Data prep / annotation for NLP datasets | `src/generate_docs.py` builds a labelled synthetic dataset (images + ground-truth fields); `src/evaluate.py` is the annotation-quality harness |
| Extract structured data from pharma documents | prescriptions, lab reports, invoices, clinical forms → structured JSON |

## Honest limits

- **Synthetic data only.** All patients, doctors, drugs, values and
  totals are invented; the documents are clean renders, not real scans or
  photos, so OCR accuracy here is an upper bound vs real-world documents.
- **Small local models.** DistilBERT (SQuAD) and MiniLM run on CPU with
  no API key; extracted spans often include surrounding label text and
  need a cleanup/post-processing step before production use. A larger
  model (e.g. LayoutLMv3 / Donut) would handle real table layouts better
  but needs a GPU and far more data.
- **No OMR, no handwriting.** The pipeline handles printed text only.
- **Evaluation is on 8 documents / 64 fields / 8 questions** — enough to
  prove the pipeline works end to end, not a production benchmark.
- `langchain-community` (used for the FAISS vector store) is sunset by
  LangChain but still functional; the FAISS usage here is a small,
  replaceable surface if it is migrated later.
