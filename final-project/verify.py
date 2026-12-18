"""Recompute reported scores from original labels and saved predictions. Standard library only."""
import argparse
import csv
from collections import Counter, defaultdict
import gzip
import hashlib
import io
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import quantiles
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
MODELS = ["LR", "RF"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def same(a,b,msg="mismatch"):
    if a is None:
        require(b in ("",None),msg)
    else:
        require(math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-11),f"{msg}: {a} vs {b}")


def read(path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path,"rt",encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def sheet(book, index, count, end, strings):
    # The specific source file has no inline text in these ranges.
    root = ET.fromstring(book.read(f"xl/worksheets/sheet{index}.xml"))
    rows=[]
    for tr in root.findall("{*}sheetData/{*}row"):
        rownum = int(tr.attrib["r"])
        if not 2 <= rownum <= count+1:
            continue
        out={}
        for cell in tr.findall("{*}c"):
            col=cell.attrib["r"].rstrip("0123456789")
            value=cell.findtext("{*}v")
            if value is not None:
                out[col]=strings[int(value)] if cell.get("t")=="s" else value
        # Class is always C. The final unlabelled column intentionally is not read.
        require(out["C"] in ("RB","NRB"),f"bad target {rownum}")
        cols=[chr(65+i) if i<26 else "A"+chr(65+i-26) for i in range(end-41,end)]
        rows.append((int(out["C"]=="RB"),tuple(float(out[c]) for c in cols)))
    require(len(rows)==count,"sheet length")
    return rows


def source():
    raw=(ROOT/"data/biodeg.csv").read_bytes()
    zipdata=(ROOT/"data/ijerph-17-09322-s001.zip").read_bytes()
    require(hashlib.sha256(raw).hexdigest()=="c66ac1a23aba11fb166fd5054fea14ac97b8e4f7e4940ae679dc863d1cc4b3c9","UCI digest")
    require(hashlib.sha256(zipdata).hexdigest()=="dc98f7bcf3aa6a51059abf73c6d433d8d681d7cd4b4740fb8d6dac479a031f76","archive digest")
    original=list(csv.reader(io.StringIO(raw.decode("ascii")),delimiter=";"))
    with ZipFile(io.BytesIO(zipdata)) as z:
        excel=z.read("ijerph-986986-supplementary.xlsx")
    with ZipFile(io.BytesIO(excel)) as book:
        strings=["".join(e.itertext()) for e in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        dev=sheet(book,1,1055,45,strings)
        ext=sheet(book,2,670,44,strings)
    require(len(dev)==len(original),"UCI count")
    for row,(y,vec) in zip(original,dev):
        require(len(row)==42 and int(row[-1]=="RB")==y,"label alignment")
        for a,b in zip(row[:-1],vec):
            same(a,b,"feature alignment")
    return ({f"D{i:04d}":y for i,(y,_) in enumerate(dev,1)},
            {f"E{i:04d}":y for i,(y,_) in enumerate(ext,1)}, dev, ext)


def recompute(pairs, cutoff=.5):
    # Explicit counting, independent of scikit-learn and the fitting modules.
    counts=Counter((y,int(s>=cutoff)) for y,s in pairs)
    tp,fp,fn,tn=[counts[p] for p in [(1,1),(0,1),(1,0),(0,0)]]
    n=len(pairs)
    pos=tp+fn
    neg=tn+fp
    true=seen=0
    ap=wins=0.
    for _, batch in groupby(sorted(pairs,key=lambda z:-z[1]),key=lambda z:z[1]):
        block=list(batch)
        rb=sum(y for y,s in block)
        nrb=len(block)-rb
        wins+=nrb*(true+rb/2)
        true+=rb
        seen+=len(block)
        ap+=rb*true/seen
    return dict(n=n,positives=pos,tp=tp,fp=fp,fn=fn,tn=tn,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/pos if pos else None,
                specificity=tn/neg if neg else None,accuracy=(tp+tn)/n,
                f1=2*tp/(2*tp+fn+fp) if 2*tp+fn+fp else None,
                ap=ap/pos if pos and neg else None,auc=wins/(pos*neg) if pos and neg else None,
                brier=sum((y-p)**2 for y,p in pairs)/n,mean_score=sum(p for y,p in pairs)/n)


def check_scores(rows,labels,key,summary):
    pairs=[(labels[r["id"]],float(r[key])) for r in rows]
    require(all(0<=s<=1 for y,s in pairs),"probability bounds")
    met=recompute(pairs,float(summary["threshold"]))
    for name,val in met.items():
        same(val,summary[name],f'{summary["scenario"]}/{key}/{name}')


def check_details(tab, clean, exty, metrics, ext):
    """Recount the subgroup, calibration and allocation tables using ordinary lists."""
    raw={f"E{i:04d}":x for i,(_,x) in enumerate(ext,1)}
    for row in clean:
        same(raw[row["id"]][-1],row["nX"],"halogen descriptor")
    for row in tab("joint_calls.csv"):
        key=tuple(int(row[k]) for k in ("y","LR","RF"))
        same(sum((int(r["y"]),int(r["LR_call"]),int(r["RF_call"]))==key for r in clean),
             row["n"],"joint classification")
    for row in tab("selection_overlap.csv"):
        rows=[r for r in clean if all(int(row[m+"_selected"])==(int(r[m+"_rank"])<=129)
                                      for m in MODELS)]
        same(len(rows),row["n"],"intersection")
        same(sum(int(r["y"]) for r in rows),row["rb"],"intersection hits")
    for row in tab("calibration.csv"):
        lo,hi=float(row["lower"]),float(row["upper"])
        m=row["model"]
        rows=[r for r in clean if lo<=float(r[m]) and (float(r[m])<hi or hi==1)]
        same(len(rows),row["n"])
        npos=sum(int(r["y"]) for r in rows)
        same(npos,row["positives"]);same(npos/len(rows),row["observed"])
        same(sum(float(r[m]) for r in rows)/len(rows),row["mean_score"])
    for row in tab("subgroups.csv"):
        label=row["scenario"]
        if label.startswith("nX"):
            subset=[r for r in clean if (int(r["nX"])>0)==(label=="nX>0")]
        elif label.startswith("similarity"):
            limit=float(label[-4:])
            subset=[r for r in clean if (float(r["max_similarity"])<limit)==("<" in label)]
        else:
            require(label in ("outside_range","within_range"),"unknown subset")
            subset=[r for r in clean if (r["outside_range"]=="True")==(label=="outside_range")]
        check_scores(subset,exty,row["model"],row)
    for row in tab("exploratory_quota.csv"):
        m=row["model"]
        ordered=sorted(clean,key=lambda r:int(r[m+"_rank"]))
        k=len(ordered)//5
        halo=[r for r in ordered if int(r["nX"])]
        rest=[r for r in ordered if not int(r["nX"])]
        h=round(k*len(halo)/len(ordered))
        take=ordered[:k] if row["rule"]=="pooled" else halo[:h]+rest[:k-h]
        chosen=[r for r in take if int(r["nX"])]
        pos=sum(int(r["y"]) for r in take)
        hits=sum(int(r["y"]) for r in chosen)
        same(k,row["slots"]);same(pos,row["total"]);same(hits,row["halogen_hits"])
        same(pos-hits,row["no_halogen_hits"]);same(len(chosen),row["halogen_slots"])
        same(pos/k,row["hit_rate"])
    for row in tab("exploratory_selection.csv"):
        m=row["model"]
        filtered={"overall":lambda r:True,"halogen_quota":lambda r:int(r["nX"])>0,
                  "no_halogen_quota":lambda r:int(r["nX"])==0,
                  "sim_below_0.70":lambda r:float(r["max_similarity"])<.70}
        subset=[r for r in clean if filtered[row["scenario"]](r)]
        take=sorted(subset,key=lambda r:int(r[m+"_rank"]))[:int(row["k"])]
        same(len(subset),row["n"]);same(sum(int(r["y"]) for r in take),row["hits"])
        same(sum(int(r["y"]) for r in subset),row["rb"])
    # Point estimates and denominators for all three uncertainty schemes.
    quota={r["model"]:r for r in tab("budget.csv") if r["budget_pct"]=="20"}
    results=tab("intervals.csv")
    require(len(results)==60 and len({(r["model"],r["method"],r["metric"])
                                     for r in results})==60,"interval table incomplete")
    for row in results:
        met=row["metric"]
        same(row["B"],1000 if row["method"]=="refit" else 10000)
        values={}
        for m in MODELS:
            if met in ("hits20","precision20"):
                values[m]=float(quota[m][met[:-2]])
            else:
                values[m]=float(metrics["external_clean",m][met])
        values["RF-LR"]=values["RF"]-values["LR"]
        same(values[row["model"]],row["estimate"],"resampling estimate")
        require(float(row["low"])<=float(row["median"])<=float(row["high"]),"percentile order")


def verify(path):
    devy,exty,dev,ext=source()
    tab=lambda name:read(path/name)
    audit=tab("external_audit.csv")
    oof=tab("oof.csv")
    clean=tab("external_clean.csv")
    all_ext=tab("external_scores_all.csv")
    require([r["id"] for r in oof]==list(devy),"dev ID order")
    require([r["id"] for r in all_ext]==[r["id"] for r in audit]==list(exty),"ext ID order")
    for data,labels in [(oof,devy),(all_ext,exty),(clean,exty)]:
        for row in data:
            same(row["y"],labels[row["id"]],"target encoding")
            for m in MODELS:
                same(row[m+"_call"],float(row[m])>=.5,"classification")
    venn=Counter((a["same_vector"],a["same_cas"]) for a in audit)
    require(venn=={("False","False"):648,("True","False"):9,("False","True"):8,
                   ("True","True"):5},"cross-dataset overlap")
    expected=[a["id"] for a in audit if a["keep"]=="True"]
    require(expected==[r["id"] for r in clean],"cohort selection")
    require(len(clean)==647 and sum(exty[k] for k in expected)==185,"external prevalence")
    require(sum(devy.values())==356 and sum(exty.values())==191,"source balance")
    all_vec={x for y,x in dev}
    seen=set()
    for a,(y,x) in zip(audit,ext):
        require((x in all_vec)==(a["same_vector"]=="True"),"descriptor match")
        if a["keep"]=="True":
            require(x not in all_vec and x not in seen,"leakage")
            seen.add(x)
    lookup={r["id"]:r for r in all_ext}
    metrics={(r["scenario"],r["model"]):r for r in tab("metrics.csv")}
    structural=[lookup[a["id"]] for a in audit if a["structure_only"]=="True"]
    for m in MODELS:
        for r in clean:
            same(r[m],lookup[r["id"]][m],"external score")
        for name,data,labels,key in [
            ("oof",oof,devy,m),("structure_oof",oof,devy,m+"_structural"),
            ("dedup_oof",[r for r in oof if r[m+"_dedup"]!=""],devy,m+"_dedup"),
            ("external_raw",all_ext,exty,m),("external_structure_only",structural,exty,m),
            ("external_clean",clean,exty,m),("external_dev_threshold",clean,exty,m),
            ("external_dedup_train",[lookup[k] for k in expected],exty,m+"_dedup")]:
            check_scores(data,labels,key,metrics[name,m])
        # Select the secondary threshold solely on development predictions.
        pairs=[(devy[r["id"]],float(r[m])) for r in oof]
        best=max((recompute(pairs,h/100)["f1"],h/100) for h in range(10,91))[1]
        same(best,metrics["external_dev_threshold",m]["threshold"],"locked threshold")
    reps=tab("repeat_scores.csv.gz")
    grouped=defaultdict(list)
    for r in reps:
        grouped[r["repeat"]].append(r)
    require(len(grouped)==20,"number of repeated splits")
    for run in tab("repeat_metrics.csv"):
        rows=grouped[run["repeat"]]
        require([r["id"] for r in rows]==list(devy),"repeat coverage")
        assignments=defaultdict(set)
        for r,(_,vec) in zip(rows,dev):
            assignments[vec].add(r["fold"])
        require(len(assignments)==1052 and max(map(len,assignments.values()))==1,"group leakage")
        check_scores(rows,devy,run["model"],run)
    for name in ("fold","structural_fold"):
        groups=defaultdict(set)
        for r in oof:
            groups[r["group" if name=="fold" else "cluster"]].add(r[name])
        require(max(map(len,groups.values()))==1,"groups cross folds")
    curve=tab("cumulative.csv")
    for m in MODELS:
        ordered=sorted(clean,key=lambda r:(-float(r[m]),int(r["tie_key"])))
        hits=0
        for i,r in enumerate(ordered,1):
            hits+=int(r["y"])
            same(i,r[m+"_rank"])
            same(hits,curve[i-1][m],"cumulative hit count")
        for entry in tab("budget.csv"):
            if entry["model"]!=m:
                continue
            k=len(clean)*int(entry["budget_pct"])//100
            n=sum(int(r["y"]) for r in ordered[:k])
            same(k,entry["k"]);same(n,entry["hits"]);same(n/k,entry["precision"])
            same(n/185,entry["recall"]);same(k*185/647,entry["random_mean"])
            require(int(entry["hits_low"])<=n<=int(entry["hits_high"]),"tie bound")
    check_details(tab,clean,exty,metrics,ext)
    boots=tab("refit_replicates.csv")
    require(len(boots)==1000,"bootstrap size")
    for b in boots:
        for key in b:
            if key.startswith("diff_"):
                metric=key[5:]
                same(b[key],float(b["RF_"+metric])-float(b["LR_"+metric]),"replicate pair")
    for row in tab("intervals.csv"):
        if row["method"]!="refit":
            continue
        key=("diff" if row["model"]=="RF-LR" else row["model"])+"_"+row["metric"]
        values=[float(r[key]) for r in boots]
        q=quantiles(values,n=40,method="inclusive")
        same(q[0],row["low"],"bootstrap lower limit")
        same(q[-1],row["high"],"bootstrap upper limit")
    print("PASS  Raw hashes, 43,255 features, 1,055 development labels, 670 external labels")
    print("PASS  647 external records, 20 grouped splits, thresholds, F1, AP, AUC, Brier")
    print("PASS  Subgroups, calibration, overlap, quota decisions and all 60 point estimates")
    print("PASS  Ranked prefixes, budget counts and 1,000 refit replicate intervals")
    for m in MODELS:
        r=metrics["external_clean",m]
        print(f'{m}  TP {r["tp"]}  FP {r["fp"]}  FN {r["fn"]}  TN {r["tn"]}  F1 {float(r["f1"]):.4f}')


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    verify(parser.parse_args().results)
