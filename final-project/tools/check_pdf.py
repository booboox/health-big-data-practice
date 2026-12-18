"""Check text transfer, page counts, hyperlinks and embedded fonts of both submitted PDFs."""
from xml.etree import ElementTree as ET
from zipfile import ZipFile
from pypdf import PdfReader
from check_materials import PAPER, SLIDES, OUT, text, check


def simple(s):
    return "".join(s.split())


def pages(path, total):
    reader = PdfReader(path)
    check(len(reader.pages), total, "page count")
    for page in reader.pages:
        for resource in page["/Resources"]["/Font"].values():
            obj = resource.get_object()
            font = obj.get("/DescendantFonts", [obj])[0].get_object()
            desc = font["/FontDescriptor"]
            if not any(k in desc for k in ("/FontFile","/FontFile2","/FontFile3")):
                raise ValueError("Font not embedded: " + str(font["/BaseFont"]))
    return reader.pages


def main():
    paper = pages(PAPER.with_suffix(".pdf"), 17)
    with ZipFile(PAPER) as z:
        source = simple(text(ET.fromstring(z.read("word/document.xml"))))
        links = {e.attrib["Target"] for e in ET.fromstring(z.read("word/_rels/document.xml.rels"))
                 if e.attrib.get("TargetMode") == "External"}
    converted = "".join(simple(p.extract_text()).removeprefix(str(i))
                        for i,p in enumerate(paper, 1))
    if source != converted:
        raise ValueError("Word text and paper PDF differ after removing whitespace and page numbers")
    found = {a.get_object()["/A"].get("/URI") for p in paper for a in p.get("/Annots",[])
             if a.get_object().get("/A")}
    check(found, links, "paper PDF hyperlinks")
    print(f"PASS  Paper PDF: 17 pages, {len(source):,} non-space characters, {len(links)} hyperlinks.")
    guide = pages(OUT / "一页读懂研究.pdf", 1)
    import re
    guide_text = simple(guide[0].extract_text()).removeprefix("1")
    md = (OUT.parent / "docs/一页读懂研究.md").read_text(encoding="utf-8")
    expected = simple("".join(re.sub(r"[#*>|]","",line) for line in md.splitlines() if "---" not in line))
    check(guide_text,expected,"one-page guide")
    backup = pages(OUT / "易生物降解性_投影备份.pdf", 11)
    with ZipFile(SLIDES) as z:
        for i, page in enumerate(backup,1):
            slide = ET.fromstring(z.read(f"ppt/slides/slide{i}.xml"))
            converted = simple(page.extract_text())
            for node in slide.findall(".//{*}t"):
                if node.text and simple(node.text) not in converted:
                    raise ValueError(f"Slide {i} text not found: {node.text}")
    print("PASS  All slides have matching shape and table text. Both PDFs have embedded fonts.")


if __name__ == "__main__":
    main()
