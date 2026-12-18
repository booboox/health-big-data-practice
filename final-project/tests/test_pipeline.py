"""Data integrity, leakage guards and metric definitions. No model fitting."""
import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.data import FEATURES, load, vector_groups, valid_cas, SEED
from src.models import folds_for, measures, threshold_on_dev, ranking, tie_keys
from src.uncertainty import paired, fixed, QUANTITIES
from verify import recompute


@pytest.fixture(scope="module")
def c():
    return load()


def test_input_and_target(c):
    assert len(FEATURES)==len(set(FEATURES))==41
    assert not set(FEATURES)&{"Class","class","id","Status","Smiles","y","CAS-RN","cluster"}
    assert (len(c.dev),len(c.ext),len(c.clean))==(1055,670,647)
    assert (c.dev.y.sum(),c.ext.y.sum(),c.clean.y.sum())==(356,191,185)
    assert c.dev[FEATURES].duplicated().sum()==3
    assert c.dev.group.nunique()==1052
    assert c.dev.groupby("group").y.nunique().max()==1


def test_cas_handling(c):
    assert valid_cas("50-70-4") and valid_cas("1120-21-4")
    assert not valid_cas("-") and not valid_cas("1985-01-8")
    assert (~c.ext.valid_cas).sum()==6
    assert not c.ext.loc[~c.ext.valid_cas,"same_cas"].any()


def test_overlap(c):
    e, d = c.ext, c.dev
    assert (e.same_structure.sum(),e.same_vector.sum(),e.same_cas.sum())==(14,14,13)
    assert (e.same_vector & e.same_cas).sum()==5
    assert (e.cross_match.sum(),e.repeat_after_match.sum())==(22,1)
    assert e.loc[e.discordant_label,"id"].tolist()==["E0206"]
    assert len(e[e.structure_only])==655
    assert set(c.clean.group).isdisjoint(d.group)
    assert set(c.clean.connectivity).isdisjoint(d.connectivity)
    assert set(c.clean[c.clean.valid_cas].cas).isdisjoint(d.cas)
    assert not c.clean.group.duplicated().any()


@pytest.mark.parametrize("seed",[SEED,SEED+1,SEED+19])
def test_folds(c,seed):
    f=folds_for(c.dev,seed=seed)
    for k in range(1,6):
        seen=c.dev[f!=k]
        valid=c.dev[f==k]
        assert set(seen.group).isdisjoint(valid.group)
        assert len(valid) in range(209,215)
        assert 69<=valid.y.sum()<=74


def test_structural_split(c):
    f=folds_for(c.dev,by_structure=True)
    assert c.dev_sim[f[:,None]!=f[None,:]].max()<.70
    assert c.dev.cluster.nunique()==959
    assert c.clean.cluster.nunique()==544


def test_numeric_identity():
    x=np.array([[0.,7.],[1.,0.],[0.,7.],[3.,0.],[1.,0.]])
    assert vector_groups(x).tolist()==[0,1,0,2,1]


def test_ties_and_boundary():
    y=np.array([1,0,1,0,0,1])
    p=np.array([.90,.50,.50,.50,.35,.1])
    r=ranking(y,p,tie_keys(6),2)
    assert r["hits_low"]==1 and r["hits_high"]==2 and r["boundary_size"]==3
    assert r["hits_low"]<=r["hits"]<=r["hits_high"]
    assert measures(y,p)["tp"]==2 and measures(y,p)["fp"]==2
    assert threshold_on_dev(np.array([1,0]), np.array([.7,.2]))==.7


@pytest.mark.parametrize("seed",[405,12,1605])
def test_fast_and_independent_metrics(seed):
    rng=np.random.default_rng(seed)
    y=rng.integers(2,size=51)
    scores=np.round(rng.uniform(size=(51,2)),1)
    simple=paired(y,scores,tie_keys(len(y)))
    for j in range(2):
        p=scores[:,j]
        via_python=recompute(list(zip(y.tolist(),p.tolist())))
        via_sklearn=measures(y,p)
        for k in ["f1","ap","auc","precision","recall","specificity","brier","accuracy"]:
            assert via_python[k]==pytest.approx(via_sklearn[k])
        assert via_python["f1"]==pytest.approx(f1_score(y,p>=.5))
        assert via_python["ap"]==pytest.approx(average_precision_score(y,p))
        assert via_python["auc"]==pytest.approx(roc_auc_score(y,p))
        for k in ["f1","ap","precision","recall","brier"]:
            assert simple[j,QUANTITIES.index(k)]==pytest.approx(via_python[k])
    assert np.allclose(simple[1]-simple[0],simple[2])


def test_identical_predictions_paired():
    y=np.tile([0,1,1,0],20)
    scores=np.tile(np.linspace(0,1,len(y))[:,None],(1,2))
    for g in (None,np.arange(len(y))//4):
        samples=fixed(y,scores,tie_keys(len(y)),40,g)
        assert np.all(samples[:,2]==0)
