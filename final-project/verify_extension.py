"""Recheck the extension from source records and saved predictions. No training."""
import math
from collections import Counter
from verify import ROOT, read, source, require, same, recompute


def main():
    folder = ROOT/'results'/'extension'
    data = lambda name: read(folder/(name+'.csv'))
    dev, ext, raw, external = source()
    oof = {r['id']:r for r in read(ROOT/'results/oof.csv')}
    clean = {r['id']:r for r in read(ROOT/'results/external_clean.csv')}
    y = dev | {key:ext[key] for key in clean}
    rows = {(int(r['k']), r['id']):r for r in data('predictions')}
    require(len(rows)==len(data('predictions'))==4*len(y),'prediction count')
    for (k,key), row in rows.items():
        require(int(row['y'])==y[key],'label')
        require(int(row['fold'])==int(oof[key]['fold'] if key in dev else 0),'fold')
        if k == 41:
            for model in ('LR','RF'):
                a, b = float(row[model]),float((oof if key in dev else clean)[key][model])
                # Allow numerical tolerance only for the internal L-BFGS scores.
                tol = 2e-8 if key in dev and model=='LR' else 1e-12
                require(abs(a-b)<=tol and (a>=.5)==(b>=.5),'original predictions')
    require(len(data('metrics'))==40 and len(data('budget'))==20,'summaries')
    for r in data('metrics'):
        ids = dev if r['stage']=='oof' else clean
        pairs = [(y[i],float(rows[int(r['k']),i][r['model']])) for i in ids]
        require(all(0<=score<=1 for _,score in pairs),'invalid scores')
        for name,value in recompute(pairs).items():
            if name!='mean_score': same(value,r[name],name)
    for r in data('budget'):
        k = int(r['k'])
        score = {i:float(rows[41,i][r['model']]) for i in clean}
        ordered = sorted(clean,key=lambda i:(-score[i],int(clean[i]['tie_key'])))
        selected = ordered[:k]
        same(sum(y[i] for i in selected), r['hits'])
        same(sum(y[i] for i in selected if int(clean[i]['nX'])),r['halogen_hits'])
        limit = score[selected[-1]]
        above = [i for i in clean if score[i]>limit]
        tied = [y[i] for i in clean if score[i]==limit]
        for reverse,key in [(False,'hits_low'),(True,'hits_high')]:
            same(sum(y[i] for i in above)+sum(sorted(tied,reverse=reverse)[:k-len(above)]),r[key])
    features = [r['name'] for r in read(ROOT/'data/dictionary.csv')][:41]
    require(len(data('selection'))==24,'selection count')
    for r in data('selection'):
        # Recalculate the train-only U ranking with integer pair counts.
        indices = [i for i in dev if oof[i]['fold']!=r['fold']]
        group = [raw[int(i[1:])-1] for i in indices]
        effects = []
        for j in range(41):
            vals = Counter((v[j],target) for target,v in group)
            preceding, signed = 0, 0
            neg = sum(1-target for target,v in group)
            for v in sorted({v for v,t in vals}):
                signed += vals[v,1]*(2*preceding+vals[v,0]-neg)
                preceding += vals[v,0]
            effects.append(abs(signed))
        keep = sorted(sorted(range(41), key=lambda j:-effects[j])[:int(r['k'])])
        require([features[j] for j in keep]==r['features'].split('|'),'selection')
    shap = data('shap')
    require(len(shap)==len(clean) and {r['id'] for r in shap}==set(clean),'SHAP ids')
    for r in shap:
        margin = float(r['base'])+sum(float(r[f]) for f in features)
        require(abs(margin-float(r['margin']))<2e-5,'margin')
        require(abs(1/(1+math.exp(-margin))-float(rows[41,r['id']]['XGB']))<5e-6,'probability')
    for r in data('importance'):
        same(sum(abs(float(s[r['feature']])) for s in shap)/len(shap),r['mean_abs'])
    for r in data('external_features'):
        for name,val in zip(features,external[int(r['id'][1:])-1][1]):
            same(r[name],val)
    print('PASS  40 model evaluations, 20 lists and tie ranges, 24 feature subsets, 647 SHAP sums.')


if __name__=='__main__':
    main()
