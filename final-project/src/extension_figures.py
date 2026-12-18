"""Draw from the original table and archived CSV outputs only."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'figures/extension'
OUT.mkdir(exist_ok=True,parents=True)
if os.getenv('QSAR_FONT'):
    font_manager.fontManager.addfont(os.environ['QSAR_FONT'])
    family = font_manager.FontProperties(fname=os.environ['QSAR_FONT']).get_name()
else:
    family = 'Noto Sans CJK SC'
font_manager.findfont(family, fallback_to_default=False)
plt.rcParams.update({'font.family':family,'font.size':11,'axes.spines.top':False,
    'axes.spines.right':False,'axes.edgecolor':'#BCCBD0','axes.titlepad':13,
    'axes.titleweight':'bold','axes.labelcolor':'#193950','text.color':'#193950',
    'xtick.color':'#334C5B','ytick.color':'#334C5B','axes.unicode_minus':False})
teal, navy, rust = '#067E78','#24547D','#BF512E'


def read(name):
    return pd.read_csv(ROOT/f'results/extension/{name}.csv')


def save(fig, name):
    fig.savefig(OUT/f'{name}.png',dpi=210,bbox_inches='tight',pad_inches=.14)
    plt.close(fig)


def describe():
    names = pd.read_csv(ROOT/'data/dictionary.csv').name.tolist()
    d = pd.read_csv(ROOT/'data/biodeg.csv',sep=';',names=names).drop_duplicates(names[:-1])
    fig, ax = plt.subplots(1,3,figsize=(10.8,4),gridspec_kw={'width_ratios':[1,1,1.62]})
    fig.subplots_adjust(wspace=.55)
    for a,f,label in zip(ax,['nO','C%'],['A   氧原子数','B   碳原子百分比']):
        b=a.boxplot([d[f][d.Class==c] for c in ('RB','NRB')],tick_labels=['达标','未达标'],
            patch_artist=True,widths=.52,medianprops={'color':'#102D40','linewidth':2},
            flierprops={'marker':'.','markersize':4,'markeredgecolor':'#56727A'})
        for patch,c in zip(b['boxes'],['#91D6CB','#B1CDE7']):
            patch.set_facecolor(c)
        a.set_title(label)
        a.set_axisbelow(True)
        a.grid(axis='y', color='#E5ECEE')
    keys=['nO','nN','nX','C%','SpMax_B(m)','SM6_B(m)']
    cor=read('correlations').set_index('feature').loc[keys,keys].values
    a=ax[-1]
    a.imshow(cor,vmin=-1,vmax=1,cmap=LinearSegmentedColormap.from_list('corr',[rust,'#FFFFFF',navy]))
    a.set_xticks(range(6),keys,rotation=45,ha='right',fontsize=9)
    a.set_yticks(range(6),keys,fontsize=9)
    a.set_title('C   六个特征的秩相关')
    for (i,j),z in np.ndenumerate(cor):
        a.text(j,i,f'{z:.2f}',ha='center',va='center',fontsize=8.4,
               color='white' if abs(z)>.6 else '#193950')
    save(fig,'structure')


def contributions():
    importance=read('importance').head(10)
    s=read('shap').set_index('id')
    x=read('external_features').set_index('id').loc[s.index]
    fig,(a,b)=plt.subplots(1,2,figsize=(11.6,5.25),gridspec_kw={'width_ratios':[1,1.65]})
    fig.subplots_adjust(wspace=.12)
    names=list(importance.feature)
    labels={'nN':'氮原子数 nN','nO':'氧原子数 nO','nX':'卤素原子数 nX'}
    ticks=np.arange(len(names))[::-1]
    bars=a.barh(ticks,importance.mean_abs,color=teal,height=.54)
    a.bar_label(bars,fmt='%.3f',padding=4,fontsize=10)
    a.set_yticks(ticks,[labels.get(f,f) for f in names])
    a.set_xlim(0,.85)
    a.set_title('A   哪些特征影响较大？')
    a.set_xlabel('平均绝对贡献')
    b.set_title('B   每条记录的贡献方向')
    b.axvline(0,c='#5E707B',lw=1)
    cmap=LinearSegmentedColormap.from_list('value',['#2165A6','#A1ADB1','#CB432A'])
    rng=np.random.default_rng(42)
    for f,tick in zip(names,ticks):
        b.axhline(tick,color='#E6EBEE',lw=.8,zorder=0)
        v=s[f].to_numpy()
        z=x[f].to_numpy()
        colour=np.clip((z-z.min())/max(1e-12,np.percentile(z,98)-z.min()),0,1)
        bins=np.round(v/.042)
        offsets=np.zeros(len(v))
        for k in np.unique(bins):
            ids=rng.permutation(np.flatnonzero(bins==k))
            offsets[ids]=(np.arange(len(ids))-(len(ids)-1)/2)*min(.062,.74/len(ids))
        b.scatter(v,tick+offsets,c=colour,s=4.5,alpha=.72,edgecolors='none',cmap=cmap,vmin=0,vmax=1)
    for axis in (a,b):
        axis.set_ylim(-.55,9.55)
    b.set_yticks([])
    b.set_xlabel('降低达标得分       ←      SHAP 值      →       提高达标得分')
    cb=fig.colorbar(ScalarMappable(cmap=cmap),ax=b,fraction=.04,pad=.03,ticks=[0,1])
    cb.ax.set_yticklabels(['低','高'])
    cb.set_label('特征值')
    save(fig,'shap')


def capacity():
    b=read('budget')
    fig,(a,c)=plt.subplots(1,2,figsize=(11.3,4.3),gridspec_kw={'width_ratios':[1.15,1]})
    fig.subplots_adjust(wspace=.39)
    labels=['随机抽取','决策树','逻辑回归','XGBoost','支持向量机','随机森林']
    v=b[b.k==129].set_index('model')
    counts=[v.random_mean.iloc[0]]+[v.loc[i,'hits'] for i in ['DT','LR','XGB','SVM','RF']]
    bars=a.barh(labels,counts,color=['#93A5AF']+[navy]*4+[teal],height=.66)
    a.bar_label(bars,labels=[f'{counts[0]:.1f}']+list(map(str,counts[1:])),padding=4)
    a.set_xlim(0,129)
    a.set_title('A   先测 129 种时找到多少种达标物？')
    a.set_xlabel('入选且达标的数量')
    k=np.arange(4)
    for m,col,marker,label in [('LR',navy,'o','逻辑回归'),('RF',teal,'D','随机森林')]:
        h=b.loc[b.model==m,'hits'].to_numpy()
        c.plot(k,h,color=col,marker=marker,label=label,lw=2)
        for i,z in enumerate(h):
            c.annotate(str(z),(i,z),xytext=(0,10 if (m=='RF')!=(i==3) else -17),
                textcoords='offset points',ha='center',color=col)
    c.set_ylim(27,199)
    c.set_xlim(-.15,3.15)
    c.set_xticks(k,['64','129','194','323'])
    c.set_title('B   名额变多，两种方法的次序会变')
    c.set_xlabel('检测名额')
    c.set_ylabel('入选且达标的数量')
    c.legend(frameon=False,loc='lower right')
    save(fig,'capacity')


if __name__=='__main__':
    describe()
    contributions()
    capacity()
