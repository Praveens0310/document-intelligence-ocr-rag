#!/usr/bin/env python3
"""Generate synthetic pharma-style documents (prescriptions, lab reports,
invoices, clinical forms) as images, with ground-truth text + fields.

All data is invented and clearly marked SYNTHETIC. No real patient data.
Run:  python src/generate_docs.py [--out data]
"""
import argparse
import json
import os
import random

from PIL import Image, ImageDraw, ImageFont

random.seed(42)

PAGE_W, PAGE_H = 1240, 1754
MARGIN = 90
LINE_H = 46

FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]
BOLD_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def load_font(bold=False, size=30):
    paths = BOLD_PATHS if bold else FONT_PATHS
    for p in paths:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Document definitions: each doc is (doc_id, doc_type, title, lines, fields)
# lines: list of (text, is_bold, font_size)
# fields: dict of structured values the extraction stage must recover
# ---------------------------------------------------------------------------

def prescription(doc_id, patient, age, doctor, date, drugs):
    lines = [
        ("PRESCRIPTION", True, 40),
        ("Sunrise Multispeciality Clinic (Demo) - SYNTHETIC DOCUMENT", False, 26),
        ("", False, 26),
        (f"Patient Name: {patient}", True, 30),
        (f"Age: {age} years", False, 30),
        (f"Doctor: {doctor}", True, 30),
        ("General Medicine | Reg. No. DEMO-12345", False, 28),
        (f"Date: {date}", False, 30),
        (f"Prescription No: {doc_id}", False, 30),
        ("", False, 26),
        ("Prescribed Medicines:", True, 32),
    ]
    for i, d in enumerate(drugs, 1):
        lines.append((f"Medicine {i}: {d['drug']}", False, 30))
        lines.append((f"Dosage {i}: {d['strength']}", False, 30))
        lines.append((f"Instructions {i}: {d['instruction']}", False, 30))
        lines.append(("", False, 26))
    lines += [
        ("", False, 26),
        ("This is a synthetic test document. No real patient data.", False, 24),
    ]
    fields = {
        "patient_name": patient,
        "age": str(age),
        "doctor_name": doctor,
        "date": date,
        "drug_1": drugs[0]["drug"],
        "dosage_1": drugs[0]["strength"],
        "instruction_1": drugs[0]["instruction"],
    }
    if len(drugs) > 1:
        fields["drug_2"] = drugs[1]["drug"]
        fields["dosage_2"] = drugs[1]["strength"]
    return doc_id, "prescription", lines, fields


def lab_report(doc_id, patient, age, date, tests):
    lines = [
        ("LABORATORY REPORT", True, 40),
        ("CityCare Diagnostics (Demo) - SYNTHETIC DOCUMENT", False, 26),
        ("", False, 26),
        (f"Patient Name: {patient}", True, 30),
        (f"Age: {age} years", False, 30),
        (f"Sample collected: {date}", False, 30),
        (f"Report No: {doc_id}", False, 30),
        ("", False, 26),
        ("Test Results:", True, 32),
    ]
    for i, t in enumerate(tests, 1):
        lines.append(
            (f"Test {i}: {t['name'].strip()} - {t['value']} {t['unit']} "
             f"(Reference Range: {t['range']})", False, 28)
        )
    lines += [
        ("", False, 26),
        ("Method: Automated analyser. Results to be correlated clinically.", False, 28),
        ("Authorised by: Dr. R. Iyer, Pathologist (Demo)", False, 28),
        ("", False, 26),
        ("This is a synthetic test document. No real patient data.", False, 24),
    ]
    fields = {
        "patient_name": patient,
        "age": str(age),
        "date": date,
        "test_1": tests[0]["name"].strip(),
        "test_1_value": tests[0]["value"],
        "test_1_unit": tests[0]["unit"],
        "test_1_range": tests[0]["range"],
    }
    if len(tests) > 1:
        fields["test_2"] = tests[1]["name"].strip()
        fields["test_2_value"] = tests[1]["value"]
    return doc_id, "lab_report", lines, fields


def invoice(doc_id, inv_no, date, vendor, items, tax_rate=0.18):
    subtotal = sum(i["qty"] * i["price"] for i in items)
    tax = round(subtotal * tax_rate, 2)
    total = round(subtotal + tax, 2)
    lines = [
        ("TAX INVOICE", True, 40),
        (f"{vendor} (Demo) - SYNTHETIC DOCUMENT", False, 26),
        ("", False, 26),
        (f"Invoice No: {inv_no}", True, 30),
        (f"Date: {date}", False, 30),
        ("Billed to: Sunrise Multispeciality Clinic (Demo)", False, 30),
        ("", False, 26),
        ("Item                  Qty    Unit Price    Amount", True, 28),
    ]
    for i in items:
        amt = i["qty"] * i["price"]
        lines.append(
            (f"{i['name']:<20} {i['qty']:<6} {i['price']:<13.2f} {amt:.2f}", False, 28)
        )
    lines += [
        ("", False, 26),
        (f"Subtotal: INR {subtotal:.2f}", False, 30),
        (f"GST Amount: INR {tax:.2f} (rate 18%)", False, 30),
        (f"Total: INR {total:.2f}", True, 32),
        ("", False, 26),
        ("Payment due within 30 days.", False, 28),
        ("This is a synthetic test document. No real patient data.", False, 24),
    ]
    fields = {
        "invoice_no": inv_no,
        "vendor": vendor,
        "date": date,
        "subtotal": f"{subtotal:.2f}",
        "tax": f"{tax:.2f}",
        "total": f"{total:.2f}",
    }
    return doc_id, "invoice", lines, fields


def clinical_form(doc_id, patient, dob, visit_date, diagnosis, vitals, physician):
    lines = [
        ("CLINICAL VISIT FORM", True, 40),
        ("Sunrise Multispeciality Clinic (Demo) - SYNTHETIC DOCUMENT", False, 26),
        ("", False, 26),
        (f"Patient Name: {patient}", True, 30),
        (f"Date of Birth: {dob}", False, 30),
        (f"Visit Date: {visit_date}", False, 30),
        (f"Form No: {doc_id}", False, 30),
        ("", False, 26),
        (f"Diagnosis: {diagnosis}", True, 30),
        ("", False, 26),
        ("Vital Signs:", True, 30),
        (f"Blood Pressure: {vitals['bp']}", False, 30),
        (f"Heart Rate: {vitals['hr']}", False, 30),
        (f"Temperature: {vitals['temp']}", False, 30),
        ("", False, 26),
        (f"Attending Physician: {physician}", False, 30),
        ("Follow-up in 2 weeks.", False, 28),
        ("", False, 26),
        ("This is a synthetic test document. No real patient data.", False, 24),
    ]
    fields = {
        "patient_name": patient,
        "dob": dob,
        "visit_date": visit_date,
        "diagnosis": diagnosis,
        "blood_pressure": vitals["bp"],
        "heart_rate": vitals["hr"],
        "temperature": vitals["temp"],
        "physician": physician,
    }
    return doc_id, "clinical_form", lines, fields


def build_docs():
    docs = []
    docs.append(prescription(
        "RX-001", "Aarav Sharma", 34, "Dr. Meera Nair", "12 March 2026",
        [{"drug": "Amoxicillin", "strength": "500 mg",
          "instruction": "1 tablet three times a day for 7 days"},
         {"drug": "Paracetamol", "strength": "650 mg",
          "instruction": "1 tablet twice a day for 5 days"}]))
    docs.append(prescription(
        "RX-002", "Priya Verma", 28, "Dr. Arjun Patel", "18 March 2026",
        [{"drug": "Cetirizine", "strength": "10 mg",
          "instruction": "1 tablet once a day at night for 10 days"},
         {"drug": "Omeprazole", "strength": "20 mg",
          "instruction": "1 capsule once a day before breakfast for 14 days"}]))
    docs.append(lab_report(
        "LAB-001", "Aarav Sharma", 34, "12 March 2026",
        [{"name": "Haemoglobin", "value": "13.8", "unit": "g/dL", "range": "13.0 - 17.0"},
         {"name": "Fasting Glucose", "value": "98", "unit": "mg/dL", "range": "70 - 99"},
         {"name": "Total Cholesterol", "value": "186", "unit": "mg/dL", "range": "0 - 200"}]))
    docs.append(lab_report(
        "LAB-002", "Priya Verma", 28, "19 March 2026",
        [{"name": "Haemoglobin", "value": "12.1", "unit": "g/dL", "range": "12.0 - 15.5"},
         {"name": "Vitamin D", "value": "22", "unit": "ng/mL", "range": "30 - 100"},
         {"name": "TSH", "value": "2.4", "unit": "mIU/L", "range": "0.4 - 4.0"}]))
    docs.append(invoice(
        "INV-001", "INV-2026-0142", "15 March 2026", "MediSupply Pharma Distributors",
        [{"name": "Amoxicillin 500mg", "qty": 100, "price": 8.50},
         {"name": "Paracetamol 650mg", "qty": 200, "price": 2.20},
         {"name": "Cetirizine 10mg", "qty": 150, "price": 3.75}]))
    docs.append(invoice(
        "INV-002", "INV-2026-0143", "20 March 2026", "LabCare Reagents Pvt Ltd",
        [{"name": "Glucose Test Strips", "qty": 50, "price": 320.00},
         {"name": "HbA1c Test Kits", "qty": 20, "price": 450.00}]))
    docs.append(clinical_form(
        "CF-001", "Aarav Sharma", "05 June 1991", "12 March 2026",
        "Acute bacterial sinusitis",
        {"bp": "122/78 mmHg", "hr": "76 bpm", "temp": "99.1 F"},
        "Dr. Meera Nair"))
    docs.append(clinical_form(
        "CF-002", "Priya Verma", "22 November 1997", "18 March 2026",
        "Allergic rhinitis",
        {"bp": "118/74 mmHg", "hr": "82 bpm", "temp": "98.6 F"},
        "Dr. Arjun Patel"))
    return docs


def render(lines, path):
    img = Image.new("RGB", (PAGE_W, PAGE_H), "white")
    draw = ImageDraw.Draw(img)
    y = 80
    for text, bold, size in lines:
        if text == "":
            y += 14
            continue
        font = load_font(bold=bold, size=size)
        draw.text((MARGIN, y), text, fill="black", font=font)
        y += LINE_H if size <= 30 else LINE_H + 10
        if size >= 40:  # title underline
            draw.line([(MARGIN, y - 8), (PAGE_W - MARGIN, y - 8)], fill="black", width=3)
    img.save(path, dpi=(150, 150))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    docs_dir = os.path.join(args.out, "docs")
    os.makedirs(docs_dir, exist_ok=True)

    ground_truth = []
    for doc_id, doc_type, lines, fields in build_docs():
        path = os.path.join(docs_dir, f"{doc_id}.png")
        render(lines, path)
        text = "\n".join(t for t, _, _ in lines if t != "")
        ground_truth.append({
            "doc_id": doc_id, "doc_type": doc_type,
            "image": f"docs/{doc_id}.png", "fields": fields, "text": text,
        })
        print(f"generated {path}  ({doc_type}, {len(fields)} fields)")

    gt_path = os.path.join(args.out, "ground_truth.json")
    with open(gt_path, "w") as f:
        json.dump(ground_truth, f, indent=2)
    print(f"wrote {gt_path} ({len(ground_truth)} documents)")


if __name__ == "__main__":
    main()
