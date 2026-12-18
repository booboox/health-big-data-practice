"""Post hoc, fixed-score questions. The test labels never determine rank or quotas."""
from pathlib import Path
import argparse
import math
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from .models import MODELS, ranking
from .data import ROOT


def summarise(d, name, model, k):
    ix = d.nsmallest(k,model+"_rank")
    r = ranking(d.y.to_numpy(), d[model].to_numpy(), d.tie_key.to_numpy(), k)
    assert r["hits"]==ix.y.sum()
    return dict(scenario=name,model=model,rb=int(d.y.sum()),**r)


def run(path):
    d = pd.read_csv(path/"external_clean.csv",float_precision="round_trip")
    k = len(d)//5
    # Allocation based on the candidate mix, not on outcomes or a grid search.
    halo = d.nX>0
    quota = math.floor(k*halo.mean()+.5)
    take = {m:d[m+"_rank"]<=k for m in MODELS}
    audit, comparison, subgroup, overlap = [], [], [], []
    for m in MODELS:
        base = summarise(d,"overall",m,k)
        a = summarise(d[halo],"halogen_quota",m,quota)
        b = summarise(d[~halo],"no_halogen_quota",m,k-quota)
        new = d[d.max_similarity<.70]
        audit += [base,a,b,summarise(new,"sim_below_0.70",m,len(new)//5)]
        comparison.append(dict(model=m,rule="pooled",slots=k,
                               halogen_slots=int((take[m]&halo).sum()),
                               halogen_hits=int(d.y[take[m]&halo].sum()),
                               no_halogen_hits=int(d.y[take[m]&~halo].sum()),
                               total=base["hits"], hit_rate=base["precision"],
                               hits_low=base["hits_low"],hits_high=base["hits_high"]))
        comparison.append(dict(model=m,rule="proportional",slots=k,halogen_slots=quota,
                               halogen_hits=a["hits"],no_halogen_hits=b["hits"],
                               total=a["hits"]+b["hits"],hit_rate=(a["hits"]+b["hits"])/k,
                               hits_low=a["hits_low"]+b["hits_low"],
                               hits_high=a["hits_high"]+b["hits_high"]))
        for h,v in [("nX=0",~halo),("nX>0",halo),("all",np.ones(len(d),dtype=bool))]:
            for group,w in [("all",np.ones(len(d),dtype=bool)),("low",d.max_similarity<.50),
                            ("high",d.max_similarity>=.50)]:
                positive=d[v & w & d.y.eq(1)]
                hit=int(positive[m+"_call"].sum())
                ci=binomtest(hit,len(positive)).proportion_ci(method="wilson")
                subgroup.append(dict(model=m,halogen=h,similarity=group,n=int((v&w).sum()),
                                     rb=len(positive),identified=hit,recall=hit/len(positive),
                                     wilson_low=ci.low,wilson_high=ci.high,
                                     top_hits=int((positive[m+"_rank"]<=k).sum())))
    for a in (1,0):
        for b in (1,0):
            which=(take["LR"]==a)&(take["RF"]==b)
            overlap.append(dict(LR_selected=a,RF_selected=b,n=int(which.sum()),
                                rb=int(d.y[which].sum())))
    for f,rows in [("exploratory_selection",audit),("exploratory_quota",comparison),
                   ("exploratory_recall",subgroup),("selection_overlap",overlap)]:
        pd.DataFrame(rows).to_csv(path/(f+".csv"),index=False,lineterminator="\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    run(ap.parse_args().results)
