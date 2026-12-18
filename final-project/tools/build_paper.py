"""Lay out docs/paper.md as an editable Word paper. No model fitting or downloads."""
from pathlib import Path
import argparse
import re

from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
TEXT = ROOT/"docs/paper.md"
OUT = ROOT/"submission/易生物降解性预测与候选物筛选.docx"
SERIF, CJK, SANS = "Times New Roman", "Songti SC", "Noto Sans CJK SC"
BLACK = "000000"
WIDTH = 16.51


def xml(tag, **kw):
    el=OxmlElement(tag)
    for k,v in kw.items():
        el.set(qn("w:"+k), str(v))
    return el


def font(item, pts, *, cjk=CJK, bold=False, color=BLACK):
    item.font.name=SERIF
    item.font.size=Pt(pts)
    item.font.bold=bold
    item.font.color.rgb=RGBColor.from_string(color)
    rpr=item._element.get_or_add_rPr()
    f=rpr.find(qn("w:rFonts"))
    for key in list(f.attrib):
        if "theme" in key.lower():
            del f.attrib[key]
    for key,value in [("ascii",SERIF),("hAnsi",SERIF),("eastAsia",cjk),("cs",SERIF)]:
        f.set(qn("w:"+key),value)
    lang=rpr.find(qn("w:lang"))
    if lang is None: rpr.append(xml("w:lang",val="en-US",eastAsia="zh-CN"))


def label(para,txt,size,bold=False,cjk=CJK):
    run=para.add_run(txt)
    font(run,size,cjk=cjk,bold=bold)
    return run


def link(para,txt,url,pt):
    hid=para.part.relate_to(url,RT.HYPERLINK,is_external=True)
    el=OxmlElement("w:hyperlink")
    el.set(qn("r:id"),hid)
    run=para.add_run(txt)
    font(run,pt,color="144972")
    el.append(run._r)
    para._p.append(el)


def inline(p, text, size=12, refs=False):
    # A narrow, deliberately auditable subset of Markdown for this manuscript.
    pat=r"\[([^\]]+)\]\((https?://[^\s]+?)\)(?=$|[\s。，])|(\[\d+(?:[-,，–]\d+)*\])|\*\*(.+?)\*\*|`([^`]+)`"
    at=0
    for m in re.finditer(pat,text):
        if m.start()>at: label(p,text[at:m.start()],size)
        if m[1]:
            link(p,m[1],m[2],size)
        elif m[3]:
            r=label(p,m[3],size)
            if not refs: r.font.superscript=True
        elif m[4]:
            label(p,m[4],size,True,cjk=SANS)
        elif m[5]: label(p,m[5],size-.5)
        at=m.end()
    if at<len(text):label(p,text[at:],size)


def style_doc(doc):
    sec=doc.sections[0]
    sec.page_width=Cm(21.59);sec.page_height=Cm(27.94)
    sec.left_margin=sec.right_margin=Cm(2.54)
    sec.top_margin=sec.bottom_margin=Cm(2.54)
    sec.header_distance=sec.footer_distance=Cm(1.10)
    s=doc.styles["Normal"]
    font(s,12)
    pf=s.paragraph_format
    pf.space_before=Pt(0);pf.space_after=Pt(5.5);pf.line_spacing=Pt(20);pf.widow_control=True
    for key,size,before,after in [("Title",18.5,0,7),("Heading 1",15,10,5),("Heading 2",13,6,4)]:
        s=doc.styles[key]
        font(s,size,cjk=SANS,bold=True)
        ppr=s.element.get_or_add_pPr()
        for t in ("pBdr","contextualSpacing"):
            for old in ppr.findall(qn("w:"+t)):ppr.remove(old)
        pf=s.paragraph_format
        pf.keep_with_next=True;pf.keep_together=True
        pf.space_before=Pt(before);pf.space_after=Pt(after);pf.line_spacing=1.10
        pf.alignment=A.CENTER if key=="Title" else A.LEFT
        for el in s.element.get_or_add_rPr().findall(qn("w:spacing")):el.getparent().remove(el)
    for name,pt in [("TableTitle",10.5),("FigureTitle",10.5),("Explanation",10),("CitationEntry",10.5),("PaperMeta",11)]:
        s=doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        s.base_style=doc.styles["Normal"]
        font(s,pt)
        p=s.paragraph_format
        p.line_spacing=Pt(16);p.space_after=Pt(5);p.keep_together=True
        if name in ("TableTitle","FigureTitle"):
            p.alignment=A.CENTER;p.keep_with_next=True
            p.space_before=Pt(5);p.space_after=Pt(4)
        if name=="CitationEntry":
            p.left_indent=Cm(.78);p.first_line_indent=Cm(-.78);p.space_after=Pt(9);p.line_spacing=Pt(17)
    foot=sec.footer.paragraphs[0]
    foot.alignment=A.CENTER
    foot.paragraph_format.space_before=Pt(0)
    foot.paragraph_format.space_after=Pt(0)
    r=foot.add_run()
    font(r,10,color="475665")
    r._r.append(xml("w:fldChar",fldCharType="begin"))
    code=OxmlElement("w:instrText")
    code.text=" PAGE "
    r._r.append(code);r._r.append(xml("w:fldChar",fldCharType="separate"))
    label(foot,"1",10)
    foot.add_run()._r.append(xml("w:fldChar",fldCharType="end"))
    doc.settings.element.append(xml("w:updateFields",val="true"))


def build_table(doc,lines,table_id):
    matrix=[[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    align=matrix.pop(1)
    cols=len(matrix[0])
    if not all(len(row)==cols for row in matrix):raise ValueError(f"Malformed table {table_id}")
    weights={
       1:[3.5,1.9,1.65,1.75,1.95,2.45,3.3],
       2:[3.2,1.4,1.4,1.4,2.2,2.2,2.2,2.1],
       3:[4,3,3,3,3],
       4:[3.6,2.6,2.6,2.6,2.6,2.6],
       5:[4,3,3,3,3],
       6:[5.2,1.8,2.5,2.5,2.5,2.5],
       7:[2.7,2.85,1.8,2.25,2.85,1.8,2.25],
       8:[2.95,1.6,3.95,3.95,4.06],
    }.get(table_id,[])
    if cols==3:weights=[3.3,9.6,3.61]
    if len(weights)!=cols:weights=[3.6]+[2]*(cols-1)
    widths=[Cm(WIDTH*v/sum(weights)) for v in weights]
    t=doc.add_table(rows=len(matrix),cols=cols)
    t.alignment=WD_TABLE_ALIGNMENT.CENTER
    t.autofit=False
    for j,w in enumerate(widths):t.columns[j].width=w
    props=t._tbl.tblPr
    borders=xml("w:tblBorders")
    for side in ["top","left","bottom","right","insideH","insideV"]:
        borders.append(xml("w:"+side,val="single",sz=4,color="D9D9D9"))
    props.append(borders)
    margins=xml("w:tblCellMar")
    for side,v in [("top",54),("bottom",54),("left",49),("right",49)]:
        margins.append(xml("w:"+side,w=v,type="dxa"))
    props.append(margins)
    for i,values in enumerate(matrix):
        row=t.rows[i]
        rp=row._tr.get_or_add_trPr()
        rp.append(xml("w:cantSplit"))
        if i==0:rp.append(xml("w:tblHeader",val="true"))
        for j,cell in enumerate(row.cells):
            cell.width=widths[j]
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell._tc.get_or_add_tcPr().append(xml("w:shd",fill="E7EEF4" if i==0 else "FFFFFF"))
            p=cell.paragraphs[0]
            p.alignment=A.CENTER if align[j].startswith(":") and align[j].endswith(":") else (A.RIGHT if align[j].endswith(":") else A.LEFT)
            pf=p.paragraph_format
            pf.line_spacing=Pt(15.6);pf.space_before=Pt(0);pf.space_after=Pt(0);pf.keep_with_next=True
            label(p,values[j].replace("<br>","\n"),(9.5 if table_id==7 else 10) if cols>7 or table_id in (7,8) else 10.5,i==0,cjk=CJK)
    return t


def create(source,dest):
    doc=Document()
    style_doc(doc)
    lines=source.read_text(encoding="utf-8").splitlines()
    doc.core_properties.title=lines[0].removeprefix("# ")
    doc.core_properties.author="booboox"
    doc.core_properties.last_modified_by="booboox"
    doc.core_properties.subject="健康大数据实践"
    doc.core_properties.keywords="易生物降解性, QSAR, 外部验证, 随机森林, 逻辑回归"
    doc.core_properties.comments=""
    references=False
    table_id=0
    k=0
    while k<len(lines):
        line=lines[k].strip()
        k+=1
        if not line: continue
        if line.startswith("# "):
            p=doc.add_paragraph(style="Title")
            label(p,line[2:],18.5,True,SANS)
        elif line.startswith("## "):
            name=line[3:]
            references=name=="参考文献"
            p=doc.add_paragraph(style="Heading 1")
            label(p,name,15,True,SANS)
            if name.startswith(("附录 A","附录 B","参考文献")):p.paragraph_format.page_break_before=True
        elif line.startswith("### "):
            p=doc.add_paragraph(style="Heading 2")
            label(p,line[4:],13,True,SANS)
            if line.startswith(("### B.2","### B.3","### 3.3 ")):p.paragraph_format.page_break_before=True
        elif line.startswith("booboox"):
            p=doc.add_paragraph(style="PaperMeta")
            p.alignment=A.CENTER;p.paragraph_format.keep_with_next=True;p.paragraph_format.space_after=Pt(10)
            label(p,line,10.5)
        elif line.startswith("|"):
            block=[line]
            while k<len(lines) and lines[k].startswith("|"):block.append(lines[k]);k+=1
            table_id+=1
            build_table(doc,block,table_id)
        elif line.startswith("!["):
            alt,path=re.fullmatch(r"!\[(.*)\]\((.*)\)",line).groups()
            p=doc.add_paragraph()
            pf=p.paragraph_format
            pf.alignment=A.CENTER;pf.keep_with_next=True;pf.line_spacing=1;pf.space_before=Pt(4);pf.space_after=Pt(0)
            img=p.add_run().add_picture(str(source.parent/path),width=Cm(WIDTH-.1))
            img._inline.docPr.set("descr",alt)
        elif line.startswith(("**表 ","**图 ")):
            p=doc.add_paragraph(style="TableTitle" if line.startswith("**表") else "FigureTitle")
            label(p,line.strip("*"),10.5,True,cjk=SANS)
        elif line.startswith("> "):
            p=doc.add_paragraph(style="Explanation");p.paragraph_format.space_before=Pt(3)
            inline(p,line[2:],10)
        elif references:
            p=doc.add_paragraph(style="CitationEntry");inline(p,line,10.5,True)
        else:
            p=doc.add_paragraph()
            p.alignment=A.JUSTIFY
            lead=line.startswith(("**摘要","**关键词","**目的","**方法","**结果","**结论"))
            if not lead:p.paragraph_format.first_line_indent=Pt(24)
            if lead:p.paragraph_format.line_spacing=Pt(18.0)
            inline(p,line,11 if lead else 12)
    if source.stem=="一页读懂研究":
        section=doc.sections[0]
        section.page_height=Cm(29.7)
        section.top_margin=section.bottom_margin=Cm(1.65)
        section.left_margin=section.right_margin=Cm(2.0)
        doc.styles["Normal"].paragraph_format.line_spacing=Pt(18)
        for para in doc.paragraphs:
            if para.style.name=="Normal":
                para.paragraph_format.first_line_indent=Pt(0)
            if para.style.name in ("Title","Heading 1"):
                for run in para.runs:run.font.color.rgb=RGBColor.from_string("135D62")
        for run in doc.tables[0].rows[-1].cells[-1].paragraphs[0].runs:
            run.bold=True
            run.font.color.rgb=RGBColor.from_string("135D62")
    dest.parent.mkdir(exist_ok=True,parents=True)
    doc.save(dest)
    print("Created",dest.name, "tables",table_id,"figures",len(doc.inline_shapes))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=TEXT)
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    create(args.source,args.out)
