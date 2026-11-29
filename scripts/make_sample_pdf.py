"""Generate a sample, text-based Income Tax PDF for demos and tests.

This is a tiny, dependency-free PDF writer sufficient for producing a
single-or-multi-page text PDF that pypdf can read back. It is NOT a general
PDF library — it only emits simple Helvetica text pages.

Usage:
    python -m scripts.make_sample_pdf  -> writes data/sample_income_tax.pdf
"""
from __future__ import annotations

import sys
from pathlib import Path

SAMPLE_TEXT = [
    (
        "Income Tax Guide - Excerpts (Sample)",
        [
            "Section 80C - Deductions",
            "An individual or Hindu Undivided Family can claim a deduction "
            "under Section 80C of up to INR 1,50,000 in a financial year for "
            "eligible investments such as life insurance premiums, Public "
            "Provident Fund, Equity Linked Savings Schemes, and principal "
            "repayment on a home loan.",
            "",
            "Section 80D - Health Insurance",
            "A deduction of up to INR 25,000 is available under Section 80D for "
            "health insurance premiums paid for self and family. An additional "
            "deduction of up to INR 50,000 may be claimed for senior citizen "
            "parents.",
            "",
            "Section 24(b) - Home Loan Interest",
            "Interest on a home loan for a self-occupied property is deductible "
            "up to INR 2,00,000 per financial year under Section 24(b).",
            "",
            "Section 10(14) - Special Allowances",
            "Special allowances such as conveyance and children education "
            "allowance may be exempt under Section 10(14) to the extent "
            "prescribed.",
        ],
    ),
    (
        "Income Tax Guide - Excerpts (Sample) - Page 2",
        [
            "New Tax Regime - Section 115BAC",
            "Under the default new tax regime (Section 115BAC), several "
            "deductions including 80C and 80D are not available. A standard "
            "deduction of INR 50,000 is allowed for salaried individuals.",
            "",
            "Advance Tax",
            "Advance tax is payable in instalments if the estimated tax "
            "liability for the year is INR 10,000 or more.",
        ],
    ),
]


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _content_stream(lines: list[str]) -> bytes:
    parts = ["BT", "/F1 11 Tf", "14 TL", "50 800 Td"]
    for line in lines:
        parts.append(f"({_escape(line)}) Tj")
        parts.append("T*")
    parts.append("ET")
    return "\n".join(parts).encode("latin-1", errors="replace")


def _wrap(lines: list[str], width: int = 95) -> list[str]:
    out: list[str] = []
    for line in lines:
        if not line:
            out.append("")
            continue
        while len(line) > width:
            cut = line.rfind(" ", 0, width)
            cut = cut if cut > 0 else width
            out.append(line[:cut])
            line = line[cut:].lstrip()
        out.append(line)
    return out


def build_pdf(path: str | Path) -> Path:
    """Write a valid, text-bearing PDF to ``path`` and return it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Assign explicit, consistent object numbers up front.
    #   1 = Catalog, 2 = Pages, 3 = Font,
    #   then for each page a (Page, Contents) pair: 4/5, 6/7, ...
    catalog_num, pages_num, font_num = 1, 2, 3
    next_num = 4

    children: list[bytes] = []

    page_entries: list[tuple[int, int]] = []
    for title, body in SAMPLE_TEXT:
        lines = [title, ""] + _wrap(body)
        stream = _content_stream(lines)
        page_num = next_num
        content_num = next_num + 1
        next_num += 2
        page_entries.append((page_num, content_num))
        children.append(
            (
                f"<< /Type /Page /Parent {pages_num} 0 R "
                f"/MediaBox [0 0 612 842] "
                f"/Resources << /Font << /F1 {font_num} 0 R >> >> "
                f"/Contents {content_num} 0 R >>"
            ).encode()
        )
        children.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
            + stream + b"\nendstream"
        )

    kids = " ".join(f"{p} 0 R" for p, _ in page_entries)
    catalog = f"<< /Type /Catalog /Pages {pages_num} 0 R >>".encode()
    pages = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_entries)} >>"
    ).encode()
    font = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"

    # objects[i] is object number (i+1)
    objects: list[bytes] = [catalog, pages, font] + children

    # Serialise with correct xref offsets.
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0] * (len(objects) + 1)
    for i, obj in enumerate(objects, start=1):
        offsets[i] = len(out)
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"

    xref_pos = len(out)
    n = len(objects) + 1
    out += f"xref\n0 {n}\n".encode()
    out += b"0000000000 65535 f \n"
    for i in range(1, n):
        out += f"{offsets[i]:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {n} /Root {catalog_num} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode()

    path.write_bytes(bytes(out))
    return path


def main(argv: list[str] | None = None) -> int:
    target = "data/sample_income_tax.pdf"
    out = build_pdf(target)
    print(f"Wrote sample PDF: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
