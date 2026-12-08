"""Build the document-update demo: two versions of a (fictional) team policy as Word files.

    python tools/make_demo_docs.py   ->  demo/gas-safety-policy-v1.docx, demo/gas-safety-policy-v2.docx

v2 changes one rule (book the engineer 8 weeks ahead instead of 4); the other three sections are
word for word the same, so replacing v1 with v2 re-embeds one passage and reuses three.
Demo question: "How far ahead should we book the annual gas safety check?"
"""
import os
from datetime import datetime

import docx

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "demo")

TITLE = "Gas safety check booking policy"
PUBLISHER = "Property Triage project team (demo policy, not legal guidance)"
SECTIONS = {
    "Purpose": "This team policy explains when we arrange the annual landlord gas safety check for the homes we "
               "manage, so that no property is ever let without a current gas safety record.",
    "Booking the annual check": {
        1: "Book a Gas Safe registered engineer at least 4 weeks before the current gas safety record expires. "
           "Record the booking date on the property file.",
        2: "Book a Gas Safe registered engineer at least 8 weeks before the current gas safety record expires, "
           "because engineers are fully booked for weeks in winter. Record the booking date on the property file.",
    },
    "When the tenant refuses access": "Write to the tenant three times, keep copies of every letter and note each "
                                      "attempt on the property file. Escalate to the lettings manager after the third letter.",
    "Triage guidance": "If a submission mentions a gas appliance and the gas safety record expires within the booking "
                       "window, list the gas safety check as missing information and recommend booking the engineer.",
}


def build(version):
    d = docx.Document()
    props = d.core_properties
    props.title, props.author = TITLE, PUBLISHER
    props.created = props.modified = datetime(2026, 12, version)
    d.add_paragraph(TITLE, style="Title")
    for heading, text in SECTIONS.items():
        d.add_paragraph(heading, style="Heading 2")
        d.add_paragraph(text[version] if isinstance(text, dict) else text)
    path = os.path.join(OUT, f"gas-safety-policy-v{version}.docx")
    d.save(path)
    print(path)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    build(1)
    build(2)
