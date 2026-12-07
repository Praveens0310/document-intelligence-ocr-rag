# AI Model Risk & Controls Assessment — Document Intelligence (OCR + RAG)

**System:** `document-intelligence-ocr-rag` — an end-to-end document
intelligence pipeline (Tesseract OCR → Hugging Face extractive QA →
LangChain + FAISS RAG) over pharma-style documents.
**Assessment date:** 7 December 2026.
**Scope:** the pipeline exactly as it exists in this repository — local,
CPU-only, synthetic data, 8 documents. This is an assessment of the
project, not a production-readiness sign-off. Nothing in this document
claims the pipeline is safe for real patient, financial, or legal
documents; §6 states what would have to change first.

All performance numbers below are measured by `src/evaluate.py` and
recorded in `output/evaluation.json` (see §2). No number in this
document is estimated.

---

## 1. Scope and system description

### 1.1 What the pipeline does

```
synthetic document images (8)
        │  src/generate_docs.py
        ▼
Tesseract 5 OCR  (--psm 6)              ──►  output/ocr_text.json
        │  src/ocr_extract.py
        ▼
Hugging Face transformer, extractive QA
  (distilbert-base-cased-distilled-squad, PyTorch)
  one question per field                 ──►  output/structured.json
        │  src/hf_extract.py
        ▼
LangChain RAG: MiniLM embeddings + FAISS
  hybrid retrieval + the same QA model
        │  src/rag_query.py
        ▼
src/evaluate.py                          ──►  output/evaluation.json
```

- **Documents:** 8 synthetic pharma-style documents — 2 prescriptions,
  2 lab reports, 2 invoices, 2 clinical forms — rendered as images with
  PIL from invented data (`src/generate_docs.py`, `random.seed(42)`).
  Every document is watermarked "SYNTHETIC DOCUMENT" and carries the
  line "This is a synthetic test document. No real patient data."
- **OCR:** Tesseract 5 via `pytesseract`, `--psm 6`. A mean
  word-confidence is reported per document (`src/ocr_extract.py`).
- **Structured extraction:** the QA model answers one fixed question per
  field from the OCR text (e.g. "What is the total amount?"). Each
  extracted field is stored with the model's span score
  (`src/hf_extract.py`, `src/qa_model.py`).
- **RAG:** documents are embedded with
  `sentence-transformers/all-MiniLM-L6-v2`, stored in FAISS (one chunk
  per document section, chunk size 800, overlap 100). Retrieval is
  hybrid: a lexical override wins when the question names a document
  identifier verbatim (e.g. `INV-2026-0142`); otherwise the top 4
  embedding candidates are re-ranked by question-keyword overlap and the
  single best document is answered from (`src/rag_query.py`). Answering
  is **extractive** — the model returns a span copied from the document
  text; it cannot generate new wording.
- **Evaluation:** OCR accuracy (character/word, via difflib against
  ground truth), field-level accuracy, and RAG question/retrieval
  accuracy, all against `data/ground_truth.json` (`src/evaluate.py`).

### 1.2 What data it handles

- **Today: synthetic data only.** All patients, doctors, drugs, values
  and totals are invented (e.g. Aarav Sharma, Priya Verma). Ground-truth
  text and fields live in `data/ground_truth.json`, separate from the
  document images.
- **No data leaves the machine at run time.** The two models are
  downloaded once from the Hugging Face Hub on first run (~260 MB QA
  model, ~90 MB embedding model) and then run offline on CPU. There are
  no API keys and no cloud calls in the pipeline.
- **Outputs are plain JSON on disk:** `output/ocr_text.json`,
  `output/structured.json`, `output/evaluation.json`, plus a FAISS index
  in `output/rag_index/` (regenerated on each run; git-ignored). Anyone
  with access to the machine or the repository can read the extracted
  fields.

### 1.3 What it is not

- Not a clinical or financial system. Not validated on real scans,
  photos, handwriting, or table layouts (see R9). Not a generative
  model: it cannot draft, summarise, or reason beyond copying spans.
- The evaluation set is 8 documents / 64 fields / 8 questions — enough
  to prove the pipeline works end to end, not a production benchmark.

---

## 2. Measured performance (ground truth, synthetic set)

From `output/evaluation.json`, produced by `src/evaluate.py`:

| Stage | Metric | Result |
|---|---|---|
| OCR (Tesseract) | mean character accuracy | 96.7% |
| OCR (Tesseract) | mean word accuracy | 99.3% |
| OCR (Tesseract) | mean word confidence | 94.3 |
| Structured extraction (HF QA) | fields correct | 62 / 64 = 96.9% |
| RAG question answering | questions correct | 8 / 8 = 100% |
| RAG retrieval | correct source retrieved | 8 / 8 = 100% |

The two extraction misses are named in the README and in the
evaluation output — both are span-boundary wobbles of the small QA
model, not data errors:

- `RX-001` `instruction_1`: returned the instruction without its final
  "for 7 days".
- `RX-002` `doctor_name`: returned "Arjun Patel General Medicine"
  instead of "Dr. Arjun Patel".

A correct RAG answer in the README carries a `qa_score` of 0.262 — the
span score is a relative ranking signal, not a calibrated probability,
so a raw threshold on it would be wrong without calibration (see C13).

---

## 3. Risk register

Likelihood and impact are assessed judgements for this system in its
current state (synthetic data, local use, 8 documents). Ratings:
**L** Low, **M** Medium, **H** High.

| ID | Risk | Likelihood | Impact | Owner area |
|---|---|---|---|---|
| R1 | **OCR misread changes a field value.** Tesseract reads 96.7% of characters correctly, so ~3 in 100 characters are wrong. A misread digit changes a dosage, a lab value, or an invoice total. Known artefact: OCR splits decimals ("2185. 95" for 2185.95). | M | H | OCR stage (`src/ocr_extract.py`) |
| R2 | **Extractive QA returns a wrong or truncated span.** The model copies the highest-scoring span, not the true value. Two of 64 fields were wrong in measurement, both span-boundary wobbles (R2 is measured, not hypothetical). | M | H | Extraction stage (`src/hf_extract.py`, `src/qa_model.py`) |
| R3 | **RAG answers from the wrong document.** Near-identical documents exist for different patients (two prescriptions, two lab reports). A wrong source means a wrong patient's drug, result, or total in the answer. | M | H | RAG stage (`src/rag_query.py`) |
| R4 | **RAG answer is misleading even when the source is right.** The model is extractive, so it cannot invent facts — but it can return a span that answers a different question than the one asked (e.g. test 1's value for a question about test 2). The returned `qa_score` is not acted on anywhere, so a low-confidence answer looks identical to a confident one. | M | H | RAG stage (`src/rag_query.py`) |
| R5 | **Hostile document content is surfaced as fact.** Document text is the model's context. A document containing crafted text (a fake dosage, a fake instruction, an inserted line) would be extracted and presented as a field value or a RAG answer, because nothing distinguishes "document content" from "instruction to the system". The extractive design bounds this — the model cannot be made to *follow* instructions — but it can be made to *repeat* attacker-chosen text. | L today (synthetic docs only) | H if real documents are ever ingested | Ingestion / extraction |
| R6 | **Personal data exposure if real documents are ever used.** The pipeline has no redaction, no access control, no encryption at rest, no retention rule, and no audit log. Outputs are plain JSON and a FAISS index on disk. Pointing the same code at real documents would copy patient/financial data into readable files with no protection. | L today (synthetic only) | H | Data handling / operations |
| R7 | **Model and dependency drift.** Model IDs are named in code but no revision is pinned (`from_pretrained` with no `revision=`), so a fresh download can silently change model behaviour. `requirements.txt` pins minimum versions only (`>=`), with no upper bounds or hashes. `langchain-community` (used for the FAISS store) is sunset by LangChain. There is no regression gate beyond the 8-document evaluation. | M | M | Release / versioning |
| R8 | **Over-reliance: extraction runs without human review.** Per-document OCR confidence and per-field QA scores are recorded, but nothing in the pipeline gates on them — a low-confidence field flows into `structured.json` exactly like a high-confidence one, and a low-score RAG answer is returned exactly like a high-score one. In current use this is the default behaviour, not an edge case. | H (current behaviour) | H for clinical / financial fields | Human review / operations |
| R9 | **Evaluation coverage is too narrow to generalise.** 8 clean rendered documents; no real scans, photos, handwriting, skewed pages, or table layouts. The README states the measured accuracy is an upper bound vs real-world documents. Any claim beyond this set is unsupported. | M | M | Evaluation (`src/evaluate.py`) |
| R10 | **Unsafe deserialisation of the FAISS index.** `load_index` calls `FAISS.load_local(..., allow_dangerous_deserialization=True)` (`src/rag_query.py`). A tampered index file on disk could execute code when loaded. | L (local, single user) | H | RAG stage (`src/rag_query.py`) |
| R11 | **Silent truncation of long documents.** The QA tokenizer truncates context at 512 tokens (`src/qa_model.py`). A long document loses content without any warning, and fields in the truncated part silently return wrong or empty spans. | L (current docs are short) | M | Extraction stage (`src/qa_model.py`) |
| R12 | **Synthetic records mistaken for real data.** The ground truth contains person-like records (names, dates of birth, diagnoses) in a public repository. The watermark and "SYNTHETIC" labels mitigate this, but anyone reusing the data files out of context could mistake them for real patient records. | L | M | Data handling |

---

## 4. Data-handling notes

1. **Synthetic by construction.** All documents are generated from
   invented data with a fixed seed (`random.seed(42)` in
   `src/generate_docs.py`), so the dataset is reproducible and contains
   no real personal data. Treat the files as if they were real anyway:
   never mix real documents into `data/`.
2. **Local processing only.** Models run on CPU via PyTorch after a
   one-time download. No document text, embedding, or question is sent
   to any external service at run time. The only network use is the
   first-run model download from the Hugging Face Hub.
3. **Outputs are unprotected.** `output/*.json` and the FAISS index are
   plain files on disk with no encryption, access control, or retention
   policy. That is acceptable for synthetic data and unacceptable for
   real data (see C15).
4. **No audit trail.** The pipeline does not log which questions were
   asked or which answers were returned. If answers are ever relied on,
   a log is required (see C22).
5. **No deletion story.** Because the data is synthetic there is nothing
   to delete under data-protection rules — but there is also no
   procedure for removing a document and its embeddings from the index;
   today the only way is to delete `output/rag_index/` and rebuild.

---

## 5. Controls

### 5.1 Implemented — present in the code or repository today

| ID | Control | Where |
|---|---|---|
| C1 | Synthetic-only data, watermarked "SYNTHETIC DOCUMENT" on every rendered page, with ground truth stored separately from the images. Bounds R6 and R12 at the source. | `src/generate_docs.py`, `data/ground_truth.json` |
| C2 | Local-only processing: no API keys, no cloud calls at run time; models run offline on CPU after a one-time download. No document text leaves the machine. | README; `src/qa_model.py`, `src/rag_query.py` |
| C3 | Per-document OCR mean word-confidence recorded with the OCR output, so low-quality reads are visible per document. | `src/ocr_extract.py` → `output/ocr_text.json` (`mean_confidence`) |
| C4 | Per-field QA span score recorded with every extracted field. | `src/hf_extract.py` → `output/structured.json` (`fields.<name>.score`); `src/qa_model.py` |
| C5 | QA score returned with every RAG answer, alongside the source document ID, so an answer is always traceable to its source. | `src/rag_query.py` (`answer()` returns `qa_score`, `sources`) |
| C6 | Extractive-only answering: the model can only return spans copied from the document. It cannot generate new facts, which bounds R4 and R5 (it can repeat hostile text, but it cannot invent or follow instructions). | `src/qa_model.py` (best-span decode) |
| C7 | Hybrid retrieval to stop cross-document mix-ups: lexical override when the question names a document identifier verbatim; otherwise top-4 embedding candidates re-ranked by question-keyword overlap, answering from the single best document only. | `src/rag_query.py` (`_lexical_override`, `_rerank`, `answer()`) |
| C8 | Ground-truth evaluation harness with per-field and per-question results; the two extraction misses are named, not hidden. | `src/evaluate.py` → `output/evaluation.json`; README "Measured results" |
| C9 | Deterministic synthetic data (`random.seed(42)`), so the dataset and the measured numbers are reproducible. | `src/generate_docs.py` |
| C10 | Known OCR artefact handled in scoring: decimal splitting ("2185. 95" → "2185.95") is normalised before comparison, so the evaluation measures real errors, not formatting noise. | `src/evaluate.py` (`normalise`, `numbers`) |
| C11 | Model identities named in code, so what ran is auditable from the source. | `src/qa_model.py` (`MODEL`), `src/rag_query.py` (`EMBED_MODEL`, `QA_MODEL`) |

### 5.2 Recommended — not built; do not treat as present

| ID | Control | Addresses | Note |
|---|---|---|---|
| C12 | Confidence threshold + human-review queue. Flag any field below a calibrated QA-score / OCR-confidence threshold for human review before the value is used; never auto-accept low-confidence clinical or financial fields. | R1, R2, R8 | Thresholds must be calibrated first (C13) — the scores exist today (C3–C5) but nothing acts on them. |
| C13 | Calibrate thresholds before fixing them. Measure the score distribution of correct vs incorrect fields on a larger set. A correct RAG answer in this repo carries a `qa_score` of 0.262, so a naive threshold would reject good answers. | R4, R8 | Evidence: README example answer. |
| C14 | Field-level validation rules: format/range checks (dosage patterns, dates that parse, invoice total = subtotal + tax recomputed from the extracted numbers) before a field is accepted. | R1, R2 | Recomputing the total from extracted line items would have caught a digit misread. |
| C15 | PII handling policy before any real document is ingested: a redaction step, access control on `output/`, encryption at rest, and a retention/deletion rule for extracted data and the FAISS index. | R6 | Today the policy is "synthetic only" (C1). That policy must be written down and enforced at the ingestion point, not assumed. |
| C16 | Ingestion screen for hostile content: flag documents containing instruction-like text in field areas; keep the extractive design and do not switch to generative answering, which would widen the injection surface. | R5 | The extractive bound (C6) is the current mitigation; a screen is the additional control. |
| C17 | Pin model revisions (`revision=` in every `from_pretrained` call), record the exact model versions in `evaluation.json`, and re-run the full evaluation on any model or dependency change. | R7 | Model IDs are named (C11) but not pinned. |
| C18 | Expand the evaluation set — more documents, real scans, skewed pages, handwriting, table layouts — and report accuracy per document type before any production claim. | R9 | Current set is 8 clean renders; measured accuracy is an upper bound. |
| C19 | Remove `allow_dangerous_deserialization=True`: regenerate the FAISS index from source documents instead of loading index files from untrusted locations, or verify index provenance before loading. | R10 | `src/rag_query.py` (`load_index`). |
| C20 | Truncation guard: warn and flag when a document exceeds the 512-token QA window instead of silently truncating context. | R11 | `src/qa_model.py` (`max_length=512`). |
| C21 | Pin dependency versions in `requirements.txt` (upper bounds or a lockfile) and replace the sunset `langchain-community` FAISS usage with a supported path. | R7 | Current pins are minimum versions only (`>=`). |
| C22 | Audit log: record each question asked, the answer returned, its `qa_score`, and its source document, so any relied-on answer can be traced and reviewed later. | R4, R6, R8 | No logging exists today. |

---

## 6. Residual risk and what changes before production use

**As it stands, the pipeline is a working demonstration with honest
measurement — not a system to trust with real documents.** The residual
risks that matter most are R8 (no human review — scores are recorded
but never acted on), R6 (no data protection of any kind beyond
"synthetic only"), and R9 (an 8-document clean-render evaluation).

Before this pipeline touches a real document, the minimum would be:
C12 + C13 (calibrated confidence gating with human review), C14
(field-level validation), C15 (written PII policy + redaction +
access control), C17 (pinned model revisions + re-evaluation), and
C18 (a larger, realistic evaluation set). Until then, the correct
operating rule is: synthetic data only, local use only, and every
extracted value treated as unverified until a human checks it.

---

*Assessment method: read of the repository source (`src/*.py`,
`run_pipeline.py`, `requirements.txt`), the README, and the measured
output in `output/evaluation.json`. Likelihood/impact ratings are
assessed judgements, not measured quantities; the performance numbers
in §2 are measured. No capability, metric, or test result in this
document is stated beyond what the code and the evaluation output
show.*
