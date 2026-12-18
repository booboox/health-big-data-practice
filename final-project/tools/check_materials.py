"""Check manuscript tables, plots, slide data and the offline calculator. No fitting."""
import csv
import io
import json
import math
from pathlib import Path
import re
from urllib.parse import unquote
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission"
MODELS = ("LR", "RF")
PAPER = OUT / "易生物降解性预测与候选物筛选.docx"
SLIDES = OUT / "易生物降解性_课堂汇报.pptx"


def rows(name):
    with (ROOT / "results" / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def index(name, *keys):
    data = rows(name)
    result = {tuple(r[k] for k in keys): r for r in data}
    assert len(result) == len(data)
    return result


def three(x):
    return format(float(x), ".3f").replace("-", "−")


def pct(x):
    return format(float(x), ".1%")


def check(actual, expected, msg):
    if actual != expected:
        raise ValueError(f"{msg}\nFound: {actual}\nExpected: {expected}")


def expected_tables():
    metrics = index("metrics", "scenario", "model")
    counts = index("counts", "dataset", "subgroup")
    sub = index("subgroups", "scenario", "model")
    budget = index("budget", "budget_pct", "model")
    ret = [[] for _ in range(8)]
    for cohort in ("dev", "external_raw", "external_clean"):
        all_rows, halo = counts[cohort, "all"], counts[cohort, "nX>0"]
        ret[0].append([f'{int(all_rows["n"]):,}', all_rows["rb"], all_rows["nrb"],
                       pct(all_rows["prev"]), halo["n"], halo["rb"]])
    for j, scenarios, fields in (
        (1, ("oof", "structure_oof"), ("precision","recall","f1","ap")),
        (2, ("external_clean","external_dev_threshold"), ("precision","recall","specificity","f1")),
    ):
        for scenario in scenarios:
            for model in MODELS:
                r = metrics[scenario, model]
                values = [r[f] for f in ("tp","fp","fn","tn")] + [three(r[f]) for f in fields]
                if j == 2:
                    values.insert(0, format(float(r["threshold"]),".2f"))
                ret[j].append(values)
    for level in ("10","20","30","50"):
        a,b = [budget[level,m] for m in MODELS]
        ret[3].append([a["k"],format(float(a["random_mean"]),".1f"),a["hits"],b["hits"],
                       pct(a["recall"]),pct(b["recall"])])
    for label in ("nX=0","nX>0","similarity<0.50","similarity>=0.50"):
        a,b = [sub[label,m] for m in MODELS]
        ret[4].append([a["n"],a["positives"],a["tp"],b["tp"],pct(b["recall"])])
    for scenario in ("external_raw","external_structure_only","external_clean",
                     "external_dedup_train","similarity<0.70"):
        a,b = [(sub if scenario.startswith("sim") else metrics)[scenario,m] for m in MODELS]
        ret[5].append([a["n"],three(a["f1"]),three(b["f1"]),three(a["ap"]),three(b["ap"])])
    calibration = index("calibration","model","lower")
    for i in range(5):
        line = []
        for model in MODELS:
            c = calibration[model,str(i/5)]
            line.extend([c["positives"]+"/"+c["n"],three(c["mean_score"]),three(c["observed"])])
        ret[6].append(line)
    ci = index("intervals","method","model","metric")
    for key in ("f1","precision","recall","ap","precision20","brier"):
        line = [three(ci["fixed","RF-LR",key]["estimate"])]
        for method in ("fixed","cluster","refit"):
            r = ci[method,"RF-LR",key]
            line.append(three(r["low"])+" 至 "+three(r["high"]))
        ret[7].append(line)
    return ret


def text(element):
    return "".join(n.text or "" for n in element.findall(".//{*}t"))


def doc_tables(root):
    return [[[text(cell) for cell in row.findall("{*}tc")] for row in table.findall("{*}tr")]
            for table in root.findall(".//{*}tbl")]


def check_paper():
    s = (ROOT / "docs/paper.md").read_text(encoding="utf-8")
    assert "{{" not in s and "TODO" not in s
    parts = re.findall(r"(?m)(?:^\|.+\|\n)+",s)
    tables = [[[c.strip() for c in line.strip("|").split("|")]
               for line in p.splitlines() if "---" not in line] for p in parts]
    check(len(tables),8,"table count")
    for i,(table,expect) in enumerate(zip(tables,expected_tables()),1):
        check([r[1:] for r in table[1:]],expect,f"Table {i} / saved results")
    before, after = s.split("## 参考文献")
    numbers = sorted(set(int(a) for item in re.findall(r"\[([0-9,]+)\]",before)
                         for a in item.split(",")))
    check(numbers,list(range(1,15)),"citation numbers")
    dois = re.findall(r"\]\((https://doi.org/[^\s]+)\)",after)
    check(len(set(dois)),14,"DOI count")
    prose = "".join(line for line in before.split("## 1 引言")[1].splitlines()
                    if not line.startswith(("#","*","!","|",">")))
    chars = len(re.findall("[一-鿿]",prose))
    assert 5000 <= chars <= 8000
    with ZipFile(PAPER) as z:
        root = ET.fromstring(z.read("word/document.xml"))
        check(doc_tables(root),tables,"DOCX and Markdown")
        media = [name for name in z.namelist() if name.startswith("word/media/")]
        check(len(media),4,"figure count")
        check({z.read(name) for name in media},
              {p.read_bytes() for p in (ROOT/"figures").glob("*.png")},"figure content")
        urls = {n.attrib.get("Target") for n in ET.fromstring(z.read("word/_rels/document.xml.rels"))}
        assert set(dois) <= urls
        simple = lambda t: re.sub(r"\s+", "", t)
        body_text = simple(text(root))
        for line in s.splitlines():
            if not line.strip() or line.startswith(("!","|")):
                continue
            line = re.sub(r"\[([^\]]+)\]\(https://[^\s]+\)", r"\1", line)
            line = line.lstrip("#> ").replace("**","")
            if simple(line) not in body_text:
                raise ValueError(f"Missing DOCX text: {line[:70]}")
    print(f"PASS  {chars} Chinese characters in main prose. Word, 8 tables, 4 figures, 14 DOIs.")


def check_slides():
    metrics = index("metrics","scenario","model")
    budget = index("budget","budget_pct","model")
    levels = ["10","20","30","50"]
    expected = [
        [[metrics["external_clean",m][k] for k in ("fp","fn")] for m in MODELS],
        [[budget[k,"LR"]["random_mean"] for k in levels]] +
        [[budget[k,m]["hits"] for k in levels] for m in MODELS],
    ]
    with ZipFile(SLIDES) as z:
        assert z.testzip() is None
        names = z.namelist()
        check(len([p for p in names if re.fullmatch(r'ppt/slides/slide\d+\.xml',p)]),11,"slides")
        for i in range(1,12):
            note = text(ET.fromstring(z.read(f"ppt/notesSlides/notesSlide{i}.xml")))
            assert len(note)>100 and "Sources" in note
        native = [i for i in range(1,12)
                  if doc_tables(ET.fromstring(z.read(f"ppt/slides/slide{i}.xml")))]
        check(native,[3,4,5,7,9],"slides with editable tables")
        chart_files = sorted(n for n in names if re.search(r"/charts/chart\d+\.xml$",n))
        check(len(chart_files),2,"chart count")
        for name,source in zip(chart_files,expected):
            root = ET.fromstring(z.read(name))
            series = root.findall(".//{*}ser")
            check(len(series),len(source),"bar series")
            for s,values in zip(series,source):
                found = [float(n.text) for n in s.findall("./{*}val//{*}pt/{*}v")]
                check(len(found),len(values),"series length")
                assert all(math.isclose(a,float(b),abs_tol=1e-7) for a,b in zip(found,values))
        books = [p for p in names if p.endswith(".xlsx")]
        check(len(books),2,"embedded workbooks")
        for book in books:
            with ZipFile(io.BytesIO(z.read(book))) as x:
                assert x.testzip() is None
    print("PASS  11 slides with notes, 5 editable tables, 2 chart data series sets and embedded workbooks.")


def check_viewer():
    page = (ROOT/"docs/复核工具.html").read_text(encoding="utf-8")
    chunk = re.search(r"const sample=(\[.*\]);",page).group(1)
    vals = [[int(r["y"]), int(r["nX"])>0, float(r["LR"]), float(r["RF"]),
             int(r["LR_rank"]), int(r["RF_rank"])] for r in rows("external_clean")]
    check(json.loads(chunk),vals,"offline calculator inputs")
    assert page == (ROOT/"tools/explorer.html.in").read_text(encoding="utf-8").replace("__SCORES__",chunk)
    print("PASS  All 647 rows of the offline calculator match the archived prediction file.")


def check_links():
    total = 0
    for folder in (ROOT, ROOT/"data", ROOT/"docs"):
        for f in folder.glob("*.md"):
            for ref in re.findall(r"\]\(([^\s)]+)\)",f.read_text(encoding="utf-8")):
                if ref.startswith(("http:", "https:", "#", "mailto:")):
                    continue
                target=(f.parent/unquote(ref.split("#")[0])).resolve()
                if not target.is_relative_to(ROOT) or not target.exists():
                    raise ValueError(f"Invalid local link {f.name} -> {ref}")
                total+=1
    print(f"PASS  {total} local links.")


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Do not use -O. The checks require assertions.")
    check_paper()
    check_slides()
    check_viewer()
    check_links()
