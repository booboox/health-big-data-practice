"""Build the manuscript figures from CSV files only. This module never fits models."""
from pathlib import Path
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MultipleLocator
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
NAVY, TEAL, GRAY, RED = "#244E83", "#007F77", "#586B7B", "#A64322"
COLORS = {"LR":NAVY,"RF":TEAL}
MARKS = {"LR":"o","RF":"D"}


def use_font():
    user = os.getenv("QSAR_FONT")
    if user:
        fm.fontManager.addfont(user)
        family=fm.FontProperties(fname=user).get_name()
    else:
        choices = ["Noto Sans CJK SC","Source Han Sans CN","Noto Sans SC","Microsoft YaHei",
                   "PingFang SC","WenQuanYi Zen Hei","Heiti SC","Noto Sans CJK JP"]
        families={f.name for f in fm.fontManager.ttflist}
        family=next((s for s in choices if s in families), None)
    plt.rcParams.update({
        "font.family":family or "DejaVu Sans","font.size":10,"axes.labelsize":10.2,
        "axes.titleweight":"bold","axes.titlesize":10.8,"axes.titlepad":11,
        "xtick.labelsize":9,"ytick.labelsize":9,"axes.linewidth":.8,
        "axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":"#8999A5",
        "axes.labelcolor":"#1B334C","text.color":"#1B334C","xtick.color":"#354D64",
        "ytick.color":"#354D64","legend.frameon":False,"legend.fontsize":9.2,
        "axes.unicode_minus":False,"figure.facecolor":"white","savefig.facecolor":"white",
        "savefig.dpi":320,"pdf.fonttype":42})
    return bool(family)


def grid(ax,axis="y"):
    ax.set_axisbelow(True)
    ax.grid(True,axis=axis,color="#DFE6EC",lw=.65)
    ax.tick_params(length=3,pad=4)


def finish(fig, path):
    fig.savefig(path, dpi=320, metadata={"Software":"Matplotlib"})
    plt.close(fig)


def produce(source, target, english=False):
    target.mkdir(parents=True,exist_ok=True)
    cn=use_font() and not english
    if not cn:
        plt.rcParams["font.family"]="DejaVu Sans"
    def tr(a,b):
        return a if cn else b
    names={"LR":tr("逻辑回归","Logistic regression"),"RF":tr("随机森林","Random forest")}
    def read(f):
        return pd.read_csv(source/(f+".csv"),float_precision="round_trip")
    metrics=read("metrics").set_index(["scenario","model"]).sort_index()
    reps=read("repeat_metrics").pivot(index="repeat",columns="model",values="f1")
    # Each connector is a single paired comparison, not a confidence interval.
    fig,ax=plt.subplots(figsize=(7.2,2.77))
    fig.subplots_adjust(left=.114,right=.968,bottom=.211,top=.81)
    grid(ax)
    ax.vlines(reps.index,reps.LR,reps.RF,lw=1.6,color="#A2AFBC",zorder=2)
    for m in names:
        ax.scatter(reps.index,reps[m],marker=MARKS[m],c=COLORS[m],s=31,
                   zorder=3,label=names[m],edgecolors="white",linewidth=.45)
    ax.set(xlim=(.35,20.65),xticks=np.arange(1,21),ylabel=tr("折外 F1","Out-of-fold F1"),
           xlabel=tr("重复轮次","Split number"))
    low=np.floor((reps.min().min()-.006)*100)/100
    high=np.ceil((reps.max().max()+.006)*100)/100
    ax.set_ylim(low,high)
    ax.yaxis.set_major_locator(MultipleLocator(.02 if high-low>.075 else .01))
    ax.legend(ncol=2,loc="lower center",bbox_to_anchor=(.5,1.015),columnspacing=2.4)
    finish(fig,target/"01_repeats.png")

    external=read("external_clean")
    y=external.y.to_numpy()
    bins=read("calibration")
    fig,axes=plt.subplots(ncols=2,figsize=(7.3,3.64))
    fig.subplots_adjust(left=.103,right=.968,wspace=.32,bottom=.20,top=.80)
    for ax in axes:
        grid(ax,"both")
        ax.set(xlim=(0,1.01),ylim=(0,1.025),xticks=np.linspace(0,1,6),yticks=np.linspace(0,1,6))
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.tick_params(labelsize=8.4)
    a,b=axes
    a.axhline(y.mean(),lw=1.2,ls=(0,(4,3)),color=GRAY)
    b.plot([0,1],[0,1],lw=1.2,ls=(0,(4,3)),color=GRAY)
    for m in names:
        score=external[m].to_numpy()
        prec,rec,_=precision_recall_curve(y,score)
        a.step(rec,prec,where="post",lw=1.45,color=COLORS[m],alpha=.94)
        q=metrics.loc[("external_clean",m)]
        a.scatter(q.recall,q.precision,marker=MARKS[m],s=42,edgecolor="white",lw=.65,
                  color=COLORS[m],zorder=4)
        sub=bins[bins.model==m]
        b.plot(sub.mean_score,sub.observed,marker=MARKS[m],lw=1.8,color=COLORS[m],ms=5.7,
               mec="white",mew=.5,label=names[m])
    a.set(xlabel=tr("召回率","Recall"),ylabel=tr("精确率","Precision"))
    b.set(xlabel=tr("组内平均预测得分","Mean predicted score"),ylabel=tr("实际达标比例","Observed RB rate"))
    a.set_title(tr("A  精确率与召回率","A  Precision and recall"),loc="left",pad=6)
    b.set_title(tr("B  得分与达标比例","B  Calibration"),loc="left",pad=6)
    fig.legend(*b.get_legend_handles_labels(),loc="upper center",ncol=2,
               bbox_to_anchor=(.51,1.018),columnspacing=2)
    finish(fig,target/"02_external.png")

    curve=read("cumulative")
    fig,ax=plt.subplots(figsize=(7.25,3.52))
    fig.subplots_adjust(left=.107,right=.955,bottom=.175,top=.837)
    grid(ax)
    n=len(external)
    total=int(y.sum())
    k=np.arange(n+1)
    low,high=hypergeom.ppf(np.array([[.025],[.975]]),n,total,k)
    ax.fill_between(k,low,high,color="#DDE3E8",alpha=.80,lw=0)
    budgets=read("budget")
    for m in names:
        ax.step(k,np.r_[0,curve[m].values],color=COLORS[m],where="post",lw=1.8,label=names[m])
    ax.plot(k,k*total/n,color=GRAY,lw=1.2,ls=(0,(4,2)),label=tr("随机抽取期望","Random mean"))
    slots=n//5
    ax.axvline(slots,color="#88939A",lw=1,ls=(0,(2,2)))
    for m in names:
        t=budgets[(budgets.model==m)&(budgets.budget_pct==20)].iloc[0]
        ax.scatter(slots,t.hits,c=COLORS[m],edgecolor="white",marker=MARKS[m],linewidth=.55,s=32,zorder=4)
    ax.set(xlim=(0,n),ylim=(0,total*1.06),xticks=[0,slots,260,390,520,n],
           yticks=[0,40,80,120,160,total],xlabel=tr("按得分优先核验的记录数","Number selected"),
           ylabel=tr("累计找回的达标数","Cumulative RB hits"))
    ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,1.015),columnspacing=2.3)
    finish(fig,target/"03_budget.png")

    intervals=read("intervals")
    diff=intervals[intervals.model=="RF-LR"].set_index(["method","metric"])
    fig,ax=plt.subplots(figsize=(7.3,3.23))
    fig.subplots_adjust(left=.206 if cn else .238,right=.96,bottom=.20,top=.82)
    grid(ax,"x")
    ax.axvline(0,c=GRAY,lw=1.1)
    ticks=["f1","precision","recall","ap","precision20"]
    labels=["F1",tr("精确率","Precision"),tr("召回率","Recall"),"AP",tr("前 20% 命中率","Top 20% precision")]
    for name,marker,dy,col,legend in [
            ("fixed","o",.20,NAVY,tr("逐条重抽","Records")),
            ("cluster","s",0,TEAL,tr("按结构组重抽","Clusters")),
            ("refit","D",-.20,RED,tr("重抽并重训","Refitting"))]:
        block=diff.loc[[(name,k) for k in ticks]]
        pt=block.estimate.to_numpy()
        ax.errorbar(pt,np.array([4,3,2,1,0])+dy,xerr=[pt-block.low,block.high-pt],
                    color=col,fmt=marker,ms=4.6,capsize=2.1,capthick=1,lw=1.3,label=legend)
    ax.set(yticks=np.arange(5),yticklabels=labels[::-1],ylim=(-.48,4.48),
           xlabel=tr("随机森林减逻辑回归的指标差","Difference (random forest minus logistic regression)"))
    ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,1.005),columnspacing=1.6)
    finish(fig,target/"04_uncertainty.png")
    print(f"Four figures written to {target} ({'Chinese' if cn else 'English'}).")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results",type=Path,default=ROOT/"results")
    ap.add_argument("--out",type=Path,default=ROOT/"figures")
    ap.add_argument("--english",action="store_true")
    args=ap.parse_args()
    produce(args.results,args.out,args.english)
