#!/usr/bin/env python3
"""Stage 2 — Structured extraction with a Hugging Face transformer.

A question-answering transformer (distilbert-base-cased-distilled-squad,
a DistilBERT model fine-tuned on SQuAD, running on PyTorch) reads the OCR
text of each document and answers one question per structured field.
Answers are assembled into JSON — this is the "document understanding"
step of the pipeline: OCR text in, structured fields out.

Reads  output/ocr_text.json  (OCR output, NOT ground truth — end-to-end).
Writes output/structured.json: [{doc_id, doc_type, fields: {name: {value, score}}}]

Run:  python src/hf_extract.py [--ocr output/ocr_text.json] [--out output]
First run downloads the model (~260 MB) from Hugging Face Hub.
"""
import argparse
import json
import os

# Field -> question, per document type. The QA model answers each question
# from the OCR text; the answer becomes the extracted field value.
QUESTIONS = {
    "prescription": {
        "patient_name": "What is the patient name?",
        "age": "What is the age of the patient?",
        "doctor_name": "Who is the doctor?",
        "date": "What is the date of the prescription?",
        "drug_1": "What is medicine 1?",
        "dosage_1": "What is the dosage of medicine 1?",
        "instruction_1": "What are the instructions for medicine 1?",
        "drug_2": "What is medicine 2?",
        "dosage_2": "What is the dosage of medicine 2?",
    },
    "lab_report": {
        "patient_name": "What is the patient name?",
        "age": "What is the age of the patient?",
        "date": "When was the sample collected?",
        "test_1": "What is test 1?",
        "test_1_value": "What is the result of test 1?",
        "test_1_unit": "What is the unit of the result of test 1?",
        "test_1_range": "What is the reference range of test 1?",
        "test_2": "What is test 2?",
        "test_2_value": "What is the result of test 2?",
    },
    "invoice": {
        "invoice_no": "What is the invoice number?",
        "vendor": "What is the vendor name?",
        "date": "What is the invoice date?",
        "subtotal": "What is the subtotal?",
        "tax": "What is the GST amount?",
        "total": "What is the total amount?",
    },
    "clinical_form": {
        "patient_name": "What is the patient name?",
        "dob": "What is the date of birth?",
        "visit_date": "What is the visit date?",
        "diagnosis": "What is the diagnosis?",
        "blood_pressure": "What is the blood pressure?",
        "heart_rate": "What is the heart rate?",
        "temperature": "What is the temperature?",
        "physician": "Who is the attending physician?",
    },
}

MODEL = "distilbert-base-cased-distilled-squad"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", default="output/ocr_text.json")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()

    from qa_model import LocalQA

    print(f"loading QA model {MODEL} (PyTorch, CPU)...")
    qa = LocalQA(MODEL)

    with open(args.ocr) as f:
        docs = json.load(f)

    os.makedirs(args.out, exist_ok=True)
    results = []
    for doc in docs:
        context = doc["text"]
        fields = {}
        for name, question in QUESTIONS[doc["doc_type"]].items():
            ans = qa.ask(question, context)
            fields[name] = {
                "value": ans["answer"].strip(),
                "score": round(float(ans["score"]), 3),
            }
        results.append({
            "doc_id": doc["doc_id"], "doc_type": doc["doc_type"], "fields": fields,
        })
        print(f"{doc['doc_id']}: extracted {len(fields)} fields")

    out_path = os.path.join(args.out, "structured.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
