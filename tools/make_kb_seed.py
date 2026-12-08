"""Build the knowledge-base seed files: the Markdown sources in knowledge/docs converted to a mix of
PDF and DOCX (plus two kept as Markdown) in knowledge/seed. The app ingests knowledge/seed through
the same pipeline as uploads, so every format is exercised on every fresh install.

    python tools/make_kb_seed.py          (needs fpdf2 and python-docx: pip install -r requirements-dev.txt)

knowledge/docs stays the editable source; re-run this after editing it.
"""
import os
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from extract import extract  # noqa: E402

SRC = os.path.join(HERE, "knowledge", "docs")
OUT = os.path.join(HERE, "knowledge", "seed")
FORMATS = ["pdf", "docx"]          # alternate; the last two documents stay Markdown


def write_pdf(doc, path):
    from fpdf import FPDF
    pdf = FPDF(format="A4")
    pdf.set_title(doc.title)
    pdf.set_author(doc.publisher)
    pdf.set_subject(doc.source_url)
    pdf.set_creation_date(__import__("datetime").datetime(2026, 1, 1))   # reproducible bytes
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 18)
    pdf.multi_cell(0, 9, doc.title, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    for heading, text in doc.sections:
        if heading:
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(0, 7, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10.5)
        pdf.multi_cell(0, 5.5, text, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)
    pdf.output(path)


def write_docx(doc, path):
    import docx
    from datetime import datetime
    d = docx.Document()
    d.core_properties.title = doc.title
    d.core_properties.author = doc.publisher
    d.core_properties.comments = doc.source_url
    d.core_properties.created = d.core_properties.modified = datetime(2026, 1, 1)
    d.add_paragraph(doc.title, style="Title")
    for heading, text in doc.sections:
        if heading:
            d.add_paragraph(heading, style="Heading 2")
        d.add_paragraph(text)
    d.save(path)


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    names = sorted(n for n in os.listdir(SRC) if n.endswith(".md"))
    for i, name in enumerate(names):
        slug = name[:-3]
        data = open(os.path.join(SRC, name), "rb").read()
        if i >= len(names) - 2:
            shutil.copy(os.path.join(SRC, name), os.path.join(OUT, name))
            print(f"md    {name}")
            continue
        fmt = FORMATS[i % 2]
        doc = extract(name, data)
        path = os.path.join(OUT, f"{slug}.{fmt}")
        (write_pdf if fmt == "pdf" else write_docx)(doc, path)
        print(f"{fmt:<5} {os.path.basename(path)}")


if __name__ == "__main__":
    main()
