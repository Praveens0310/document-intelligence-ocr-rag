#!/usr/bin/env python3
"""Stage 1 — OCR: extract text from the synthetic document images with
Tesseract OCR (tesseract 5.x binary via pytesseract).

Reads  data/ground_truth.json  for the image list.
Writes output/ocr_text.json: [{doc_id, doc_type, text, mean_confidence}]

Run:  python src/ocr_extract.py [--data data] [--out output]
"""
import argparse
import json
import os

import pytesseract
from PIL import Image


def ocr_image(path, lang="eng", psm=6):
    img = Image.open(path)
    # Upscale small images slightly; our renders are already 150 dpi, so keep as-is.
    text = pytesseract.image_to_string(img, lang=lang, config=f"--psm {psm}")
    data = pytesseract.image_to_data(
        img, lang=lang, config=f"--psm {psm}", output_type=pytesseract.Output.DICT
    )
    confs = [float(c) for c in data["conf"] if str(c).strip() not in ("-1", "")]
    mean_conf = round(sum(confs) / len(confs), 1) if confs else 0.0
    return text.strip(), mean_conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()

    with open(os.path.join(args.data, "ground_truth.json")) as f:
        docs = json.load(f)

    os.makedirs(args.out, exist_ok=True)
    results = []
    for doc in docs:
        img_path = os.path.join(args.data, doc["image"])
        text, conf = ocr_image(img_path)
        results.append({
            "doc_id": doc["doc_id"],
            "doc_type": doc["doc_type"],
            "text": text,
            "mean_confidence": conf,
        })
        print(f"{doc['doc_id']}: {len(text)} chars, mean conf {conf}")

    out_path = os.path.join(args.out, "ocr_text.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
