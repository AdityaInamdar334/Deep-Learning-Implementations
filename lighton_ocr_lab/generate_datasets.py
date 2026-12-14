import json
import math
import random
from pathlib import Path

import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from reportlab.lib import colors
from reportlab.pdfgen import canvas


PARITY_SRC = Path("../ocr_benchmark_lab/manifest.json")
HARD_DIR = Path("hard_dataset")


def build_parity_manifest():
    src = json.loads(PARITY_SRC.read_text())
    out = []
    for row in src:
        r = dict(row)
        r["file"] = str((Path("../ocr_benchmark_lab") / row["file"]).resolve())
        r["suite"] = "parity"
        out.append(r)
    Path("parity_manifest.json").write_text(json.dumps(out, indent=2))
    print(f"Wrote parity_manifest.json ({len(out)} PDFs)")


def rasterize_pdf(src_pdf: Path, dst_pdf: Path, dpi: int, degrade: dict | None = None, seed: int = 0):
    with fitz.open(src_pdf) as doc:
        pix = doc[0].get_pixmap(dpi=dpi)
    im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    if degrade:
        rng = np.random.default_rng(seed)
        arr = np.asarray(im, dtype=np.float32)

        # Uneven illumination / shadow gradient
        if degrade.get("shadow"):
            h, w, _ = arr.shape
            gx = np.linspace(1.0, 0.80, w, dtype=np.float32)[None, :, None]
            gy = np.linspace(1.0, 0.88, h, dtype=np.float32)[:, None, None]
            arr = arr * (0.55 * gx + 0.45 * gy)

        # Mild paper speckle / thermal noise
        if degrade.get("noise_std"):
            arr = arr + rng.normal(0.0, degrade["noise_std"], arr.shape).astype(np.float32)

        # Contrast compression
        if degrade.get("low_contrast"):
            arr = 128.0 + (arr - 128.0) * degrade["low_contrast"]

        arr = np.clip(arr, 0, 255).astype(np.uint8)
        im = Image.fromarray(arr)

        if degrade.get("angle"):
            im = im.rotate(degrade["angle"], fillcolor=(235, 235, 235), resample=Image.BICUBIC)
        if degrade.get("blur"):
            im = im.filter(ImageFilter.GaussianBlur(degrade["blur"]))

    im.save(dst_pdf, "PDF", resolution=dpi)


def make_two_column(i: int, tmp_pdf: Path, dst_pdf: Path) -> dict:
    rng = random.Random(100 + i)
    q = (i % 4) + 1
    yr = 2024 + (i // 2)
    rev = rng.randint(120, 480)
    margin = round(rng.uniform(18.5, 34.5), 1)
    headcount = rng.randint(410, 980)
    capex = rng.randint(15, 75)
    churn = round(rng.uniform(1.2, 4.8), 1)
    backlog = rng.randint(60, 240)

    title = f"Quarterly Operations Brief Q{q} {yr} Report ID OPS-{2000 + i}"
    left_heading = "1. Revenue and Margin Summary"
    left_lines = [
        f"Total quarterly revenue reached ${rev}.4M,",
        f"representing a gross margin of {margin}%.",
        "Enterprise cloud contracts accounted for",
        "the primary expansion across North America.",
        f"Active engineering headcount ended at {headcount}.",
        "Operating discipline reduced unit compute",
        "costs while sustaining uptime targets.",
    ]
    right_heading = "2. Capital Outlook and Risk"
    right_lines = [
        f"Planned capital expenditure is ${capex}.0M,",
        "focused on edge inference capacity and",
        "regional storage redundancy upgrades.",
        f"Annualized customer churn held at {churn}%.",
        f"Committed contract backlog stands at ${backlog}M,",
        "providing strong visibility into next year.",
        "Foreign exchange hedging remains active.",
    ]

    c = canvas.Canvas(str(tmp_pdf), pagesize=(612, 792))
    c.setFont("Helvetica-Bold", 15)
    c.drawString(50, 742, title)
    c.line(50, 732, 562, 732)

    # Left column (x=50..285)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, 702, left_heading)
    c.setFont("Helvetica", 10.5)
    y = 678
    for ln in left_lines:
        c.drawString(50, y, ln)
        y -= 20

    # Vertical divider line
    c.setStrokeColor(colors.lightgrey)
    c.line(306, 715, 306, 500)
    c.setStrokeColor(colors.black)

    # Right column (x=322..562)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(322, 702, right_heading)
    c.setFont("Helvetica", 10.5)
    y = 678
    for ln in right_lines:
        c.drawString(322, y, ln)
        y -= 20

    c.save()
    rasterize_pdf(tmp_pdf, dst_pdf, dpi=180)

    ref_parts = [title, left_heading, " ".join(left_lines), right_heading, " ".join(right_lines)]
    fields = [
        f"OPS-{2000 + i}",
        f"${rev}.4M",
        f"{margin}%",
        f"headcount ended at {headcount}",
        f"${capex}.0M",
        f"{churn}%",
        f"${backlog}M",
    ]
    return dict(file=str(dst_pdf), kind="two_column", suite="hard", reference="\n".join(ref_parts), fields=fields, pages=1)


def make_dense_table(i: int, tmp_pdf: Path, dst_pdf: Path) -> dict:
    rng = random.Random(200 + i)
    regions = ["North America", "Europe", "Asia Pacific", "Latin America", "Middle East"]
    title = f"FY{2024 + (i % 3)} Regional Revenue Breakdown Table FIN-{3000 + i}"
    headers = ["Region", "Q1 ($M)", "Q2 ($M)", "Q3 ($M)", "Q4 ($M)", "YoY"]

    rows = []
    totals = [0.0, 0.0, 0.0, 0.0]
    for r_idx, reg in enumerate(regions):
        vals = [round(rng.uniform(12.0, 95.0), 1) for _ in range(4)]
        # Make one cell negative parenthesized to test accounting notation
        if r_idx == (i % len(regions)):
            vals[2] = -round(rng.uniform(3.2, 18.9), 1)
        for j in range(4):
            totals[j] += vals[j]
        yoy = round(rng.uniform(-9.5, 24.5), 1)
        if abs(yoy) < 0.05:
            yoy = 0.5
        yoy_s = f"+{yoy:.1f}%" if yoy > 0 else f"{yoy:.1f}%"
        fmt_vals = [f"({abs(v):.1f})" if v < 0 else f"{v:.1f}" for v in vals]
        rows.append([reg, *fmt_vals, yoy_s])

    tot_yoy = round(rng.uniform(2.1, 14.9), 1)
    total_row = ["Total", *[f"{t:.1f}" for t in totals], f"+{tot_yoy:.1f}%"]
    footnote = f"Note: Parentheses indicate net adjustments. Audit Ref AUD-{3100 + i}."

    c = canvas.Canvas(str(tmp_pdf), pagesize=(612, 792))
    c.setFont("Helvetica-Bold", 13.5)
    c.drawString(48, 740, title)

    xs = [48, 178, 250, 322, 394, 472]
    y = 700
    # Header bar (borderless light gray)
    c.setFillColor(colors.Color(0.90, 0.92, 0.96))
    c.rect(42, y - 6, 520, 22, fill=1, stroke=0)
    c.setFillColor(colors.black)
    c.setFont("Helvetica-Bold", 10.5)
    for x, h in zip(xs, headers):
        c.drawString(x, y, h)

    c.setFont("Helvetica", 10.5)
    for idx, row in enumerate(rows):
        y -= 26
        if idx % 2 == 1:
            c.setFillColor(colors.Color(0.96, 0.96, 0.96))
            c.rect(42, y - 6, 520, 22, fill=1, stroke=0)
            c.setFillColor(colors.black)
        for x, val in zip(xs, row):
            c.drawString(x, y, val)

    y -= 28
    c.line(42, y + 16, 562, y + 16)
    c.setFont("Helvetica-Bold", 10.5)
    for x, val in zip(xs, total_row):
        c.drawString(x, y, val)
    c.line(42, y - 6, 562, y - 6)

    c.setFont("Helvetica-Oblique", 9)
    c.drawString(48, y - 30, footnote)
    c.save()

    rasterize_pdf(tmp_pdf, dst_pdf, dpi=180)

    ref_lines = [title, " ".join(headers)] + [" ".join(r) for r in rows] + [" ".join(total_row), footnote]
    # Fields check row-level numeric preservation including parenthesized negative and totals
    fields = [f"FIN-{3000 + i}", f"AUD-{3100 + i}"]
    for r in rows:
        fields.append(f"{r[0]} {r[1]}")
        if "(" in r[3]:
            fields.append(r[3])
    fields.append(f"Total {total_row[1]}")
    fields.append(total_row[-1])
    return dict(file=str(dst_pdf), kind="dense_table", suite="hard", reference="\n".join(ref_lines), fields=fields, pages=1)


def make_noisy_receipt(i: int, tmp_pdf: Path, dst_pdf: Path) -> dict:
    rng = random.Random(300 + i)
    store = f"NORTHSTAR HARDWARE #{400 + i}"
    date_s = f"DATE 2026-11-{10 + i:02d} 14:{20 + i:02d}"
    tx_id = f"TXN-88{i:02d}-K9"
    items = [
        (f"SKU-{101 + i} HEX BOLT PACK", rng.randint(1, 5), round(rng.uniform(4.5, 19.9), 2)),
        (f"SKU-{205 + i} EPOXY ADHESIVE", rng.randint(1, 3), round(rng.uniform(8.2, 24.5), 2)),
        (f"SKU-{319 + i} SANDING DISCS", rng.randint(1, 4), round(rng.uniform(6.0, 18.0), 2)),
        (f"SKU-{442 + i} WORK GLOVES L", rng.randint(1, 2), round(rng.uniform(11.0, 29.0), 2)),
    ]
    subtotal = sum(q * p for _, q, p in items)
    tax = round(subtotal * 0.0825, 2)
    total = round(subtotal + tax, 2)

    lines = [
        store,
        "418 INDUSTRIAL WAY SUITE B",
        date_s,
        f"RECEIPT {tx_id}",
        "ITEM QTY TOTAL",
    ]
    for name, q, p in items:
        lines.append(f"{name} {q} ${q * p:.2f}")
    lines.extend([
        f"SUBTOTAL ${subtotal:.2f}",
        f"TAX 8.25% ${tax:.2f}",
        f"TOTAL DUE ${total:.2f}",
        f"AUTH CODE {731000 + i * 137}",
    ])

    c = canvas.Canvas(str(tmp_pdf), pagesize=(380, 560))
    c.setFont("Courier", 11)
    y = 510
    for idx, ln in enumerate(lines):
        if idx in (0, len(lines) - 2):
            c.setFont("Courier-Bold", 12)
        else:
            c.setFont("Courier", 10.5)
        c.drawString(28, y, ln)
        y -= 28
    c.save()

    rasterize_pdf(
        tmp_pdf,
        dst_pdf,
        dpi=110,
        degrade=dict(shadow=True, noise_std=14.0, low_contrast=0.78, angle=3.2 if i % 2 == 0 else -2.8, blur=0.75),
        seed=300 + i,
    )

    fields = [
        tx_id,
        f"SKU-{101 + i}",
        f"SKU-{442 + i}",
        f"${subtotal:.2f}",
        f"${tax:.2f}",
        f"${total:.2f}",
        f"{731000 + i * 137}",
    ]
    return dict(file=str(dst_pdf), kind="noisy_receipt", suite="hard", reference="\n".join(lines), fields=fields, pages=1)


def make_mixed_fineprint(i: int, tmp_pdf: Path, dst_pdf: Path) -> dict:
    rng = random.Random(400 + i)
    doc_id = f"SPEC-{5000 + i}"
    lr = f"{rng.choice([1, 2, 3, 5])}e-4"
    eps = f"1e-{rng.choice([6, 7, 8])}"
    n_layers = rng.randint(12, 32)
    clause = f"Section 14.{i + 2}(b)"
    penalty = rng.randint(25, 95)

    title = f"Technical Specification {doc_id}: Quantized Attention Kernel"
    body = [
        f"1. Complexity and Convergence: The fused block-sparse operator runs in O(n log n) time",
        f"with learning rate lr = {lr}, stability constant eps = {eps}, and L = {n_layers} layers.",
        "2. Reference Formula: Loss(x, y) = -sum_k y_k * log(softmax(z_k)) + 0.01 * ||W||_2^2",
        "3. Configuration Snippet:",
    ]
    code = [
        f"def configure_kernel(layers={n_layers}, eps={eps}):",
        f"    return dict(dtype='bfloat16', lr={lr}, clip_norm=1.0)",
    ]
    fineprint = [
        f"LEGAL NOTICE ({clause}): Unauthorized redistribution outside approved evaluation clusters",
        f"incurs liquidated damages of ${penalty},000 per incident under Agreement REF-{5500 + i}.",
        "All benchmark metrics must report cold-start and warm steady-state latencies separately.",
    ]

    c = canvas.Canvas(str(tmp_pdf), pagesize=(612, 792))
    c.setFont("Helvetica-Bold", 14)
    c.drawString(50, 740, title)

    c.setFont("Helvetica", 11)
    y = 706
    for ln in body:
        c.drawString(50, y, ln)
        y -= 22

    c.setFillColor(colors.Color(0.95, 0.95, 0.97))
    c.rect(48, y - 34, 514, 48, fill=1, stroke=0)
    c.setFillColor(colors.black)
    c.setFont("Courier", 10)
    for ln in code:
        c.drawString(58, y - 4, ln)
        y -= 18

    y -= 44
    c.line(50, y + 14, 562, y + 14)
    c.setFont("Helvetica", 7.5)
    for ln in fineprint:
        c.drawString(50, y, ln)
        y -= 12

    c.save()
    rasterize_pdf(tmp_pdf, dst_pdf, dpi=160)

    ref_lines = [title, *body, *code, *fineprint]
    fields = [
        doc_id,
        "O(n log n)",
        f"lr = {lr}",
        f"eps = {eps}",
        "||W||_2^2",
        f"layers={n_layers}",
        clause,
        f"${penalty},000",
        f"REF-{5500 + i}",
    ]
    return dict(file=str(dst_pdf), kind="mixed_fineprint", suite="hard", reference="\n".join(ref_lines), fields=fields, pages=1)


def build_hard_dataset():
    HARD_DIR.mkdir(exist_ok=True)
    tmp_dir = HARD_DIR / "_tmp"
    tmp_dir.mkdir(exist_ok=True)

    records = []
    generators = [
        ("two_column", make_two_column),
        ("dense_table", make_dense_table),
        ("noisy_receipt", make_noisy_receipt),
        ("mixed_fineprint", make_mixed_fineprint),
    ]
    for i in range(6):
        for name, fn in generators:
            tmp_pdf = tmp_dir / f"{i:02d}_{name}_vec.pdf"
            dst_pdf = HARD_DIR / f"{i:02d}_{name}.pdf"
            records.append(fn(i, tmp_pdf, dst_pdf))
            tmp_pdf.unlink(missing_ok=True)
    tmp_dir.rmdir()

    Path("hard_manifest.json").write_text(json.dumps(records, indent=2))
    print(f"Wrote hard_manifest.json ({len(records)} PDFs)")


if __name__ == "__main__":
    build_parity_manifest()
    build_hard_dataset()
