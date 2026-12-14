"""Audit Step 6: Extract and verify text, tables, images, and speaker notes from
reports/presentation/PTBXL_ECG_forecasting.pptx and reports/explainability/explainability.tex.
"""

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path("/Users/omarfaruk/Project/ptbxl-patient-conditioned-ecg-forecasting")
OUT = ROOT / "audit/outputs/06_report_pptx_audit.json"
PPTX = ROOT / "reports/presentation/PTBXL_ECG_forecasting.pptx"

NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}


def extract_texts(root: ET.Element) -> list[str]:
    lines = []
    for p in root.findall(".//a:p", NS):
        txt = "".join(t.text or "" for t in p.findall(".//a:t", NS)).strip()
        if txt:
            lines.append(txt)
    return lines


def extract_tables(root: ET.Element) -> list[list[list[str]]]:
    tables = []
    for tbl in root.findall(".//a:tbl", NS):
        rows = []
        for tr in tbl.findall("./a:tr", NS):
            cells = []
            for tc in tr.findall("./a:tc", NS):
                cells.append(" ".join(t.text or "" for t in tc.findall(".//a:t", NS)).strip())
            rows.append(cells)
        tables.append(rows)
    return tables


slides_data = []
with zipfile.ZipFile(PPTX, "r") as zf:
    slide_names = sorted(
        [n for n in zf.namelist() if n.startswith("ppt/slides/slide") and n.endswith(".xml")],
        key=lambda s: int(s.replace("ppt/slides/slide", "").replace(".xml", "")),
    )
    for idx, sname in enumerate(slide_names, start=1):
        root = ET.fromstring(zf.read(sname))
        rels_name = f"ppt/slides/_rels/slide{idx}.xml.rels"
        notes_text = []
        images = []
        if rels_name in zf.namelist():
            rels_root = ET.fromstring(zf.read(rels_name))
            for rel in rels_root:
                target = rel.attrib.get("Target", "")
                rtype = rel.attrib.get("Type", "")
                if "notesSlide" in rtype:
                    npath = "ppt/" + target.replace("../", "")
                    if npath in zf.namelist():
                        notes_text = extract_texts(ET.fromstring(zf.read(npath)))
                elif "image" in rtype:
                    images.append(target)
        slides_data.append(
            {
                "slide_number": idx,
                "texts": extract_texts(root),
                "tables": extract_tables(root),
                "images": images,
                "notes": notes_text,
            }
        )

res = {
    "total_slides": len(slides_data),
    "slides_24_33_34": [s for s in slides_data if s["slide_number"] in (24, 33, 34)],
    "slide_summaries": [
        {"slide_number": s["slide_number"], "title_lines": s["texts"][:3]} for s in slides_data
    ],
    "explainability_tex": (ROOT / "reports/explainability/explainability.tex").read_text(),
}

OUT.write_text(json.dumps(res, indent=2))
print(
    json.dumps(
        {"total_slides": len(slides_data), "slides_24_33_34": res["slides_24_33_34"]}, indent=2
    )
)
