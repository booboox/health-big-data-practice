"""Read, check and reconcile the two source files. No predictors are fitted here."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SHA = {"biodeg.csv": "c66ac1a23aba11fb166fd5054fea14ac97b8e4f7e4940ae679dc863d1cc4b3c9",
       "ijerph-17-09322-s001.zip": "dc98f7bcf3aa6a51059abf73c6d433d8d681d7cd4b4740fb8d6dac479a031f76",
       "ijerph-986986-supplementary.xlsx": "945d4b119b4ae2a0074c2dd737ca4616357842000eb4797f1305369009cb76f9"}

FEATURES = ("SpMax_L J_Dz(e) nHM F01[N-N] F04[C-N] NssssC nCb- C% nCp nO "
            "F03[C-N] SdssC HyWi_B(m) LOC SM6_L F03[C-O] Me Mi nN-N nArNO2 "
            "nCRX3 SpPosA_B(p) nCIR B01[C-Br] B03[C-Cl] N-073 SpMax_A Psi_i_1d "
            "B04[C-Br] SdO TI2_L nCrt C-026 F02[C-N] nHDon SpMax_B(m) Psi_i_A "
            "nN SM6_B(m) nArCOOR nX").split()
SEED = 20261218


def check_bytes(name, content):
    if hashlib.sha256(content).hexdigest() != SHA[name]:
        raise ValueError(f"Unrecognised bytes for {name}. Check the source and version.")
    return content


def valid_cas(s: str) -> bool:
    if not re.fullmatch(r"[1-9][0-9]{1,6}-[0-9]{2}-[0-9]", s):
        return False
    digits = s.replace("-", "")
    return sum(i * int(c) for i, c in enumerate(digits[-2::-1], 1)) % 10 == int(digits[-1])


def _raw():
    raw = check_bytes("biodeg.csv", (DATA / "biodeg.csv").read_bytes())
    uci = pd.read_csv(BytesIO(raw), header=None, sep=";", keep_default_na=False)
    archive = "ijerph-17-09322-s001.zip"
    book = "ijerph-986986-supplementary.xlsx"
    with ZipFile(BytesIO(check_bytes(archive, (DATA / archive).read_bytes()))) as zf:
        xlsx = check_bytes(book, zf.read(book))
    # Explicit ranges exclude the repeated target and the trailing descriptor list.
    with pd.ExcelFile(BytesIO(xlsx), engine="openpyxl") as xl:
        dev = xl.parse("Train+Test", nrows=1055, usecols="A:AS", dtype={"CAS-RN": str},
                       keep_default_na=False)
        ext = xl.parse("External validation", nrows=670, usecols="A:AR", dtype={"CAS-RN": str},
                       keep_default_na=False).rename(columns={"class": "Class"})
    assert uci.shape == (1055, 42) and dev.shape == (1055, 45) and ext.shape == (670, 44)
    assert list(dev.columns[4:]) == list(ext.columns[3:]) == FEATURES
    assert dev["Status"].value_counts().to_dict() == {"Train": 837, "Test": 218}
    np.testing.assert_allclose(uci.iloc[:, :41], dev[FEATURES], rtol=0, atol=1e-10)
    np.testing.assert_array_equal(uci[41], dev["Class"])
    # Actual development inputs come from the UCI CSV, not the metadata columns.
    dev[FEATURES] = uci.iloc[:, :41].set_axis(FEATURES, axis=1)
    dev["Class"] = uci[41]
    for table, prefix in [(dev, "D"), (ext, "E")]:
        assert set(table.Class) == {"RB", "NRB"}
        assert np.isfinite(table[FEATURES].to_numpy(float)).all()
        table["id"] = [f"{prefix}{v:04d}" for v in range(1, len(table)+1)]
        table["y"] = table["Class"].eq("RB").astype(int)
        table["cas"] = table["CAS-RN"].str.strip().str.strip("'").str.strip()
        table["valid_cas"] = table.cas.map(valid_cas)
    return dev, ext


def vector_groups(x):
    """Stable group labels, preserving first appearance; independent of target."""
    _, first, inv = np.unique(x, axis=0, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inv.ravel()]


def _similarity(fingerprints, refs):
    return np.array([DataStructs.BulkTanimotoSimilarity(fp, refs) for fp in fingerprints])


def components(sim, cutoff=0.70):
    count, labels = connected_components(sim >= cutoff, directed=False)
    assert len(np.unique(labels)) == count
    return labels


@dataclass
class Cohorts:
    dev: pd.DataFrame
    ext: pd.DataFrame
    dev_sim: np.ndarray
    ext_sim: np.ndarray
    ext_to_dev: np.ndarray

    @property
    def clean(self):
        return self.ext[self.ext.keep].copy().reset_index(drop=True)

    @property
    def clean_sim(self):
        take = np.flatnonzero(self.ext.keep)
        return self.ext_sim[np.ix_(take, take)]


def load() -> Cohorts:
    d, e = _raw()
    whole = pd.concat([d, e], ignore_index=True)
    mols = [Chem.MolFromSmiles(s.strip()) for s in whole.Smiles]
    if not all(mols):
        raise ValueError("Unparsed SMILES. Inspect before matching.")
    # Ignore stereochemistry for the conservative overlap audit only.
    vectors = vector_groups(whole[FEATURES].to_numpy(float))
    keys = np.array([Chem.MolToInchiKey(m).split("-")[0] for m in mols])
    flat = np.array([Chem.MolToSmiles(m, isomericSmiles=False) for m in mols])
    assert all(len(k) == 14 for k in keys)
    n = len(d)
    for table, sl in [(d, slice(None, n)), (e, slice(n, None))]:
        table["group"] = vectors[sl]
        table["connectivity"] = keys[sl]
        table["flat_smiles"] = flat[sl]
        for key in ["group", "connectivity", "flat_smiles"]:
            assert table.groupby(key).y.nunique().max() == 1
        # Any stereoisomers with the same vector must stay in the same fold.
        assert table.groupby("connectivity").group.nunique().max() == 1
        assert table.groupby("group").connectivity.nunique().max() == 1
        assert not table.loc[table.valid_cas, "cas"].duplicated().any()

    e["same_vector"] = e.group.isin(d.group)
    e["same_structure"] = e.connectivity.isin(d.connectivity)
    e["same_cas"] = e.valid_cas & e.cas.isin(d.loc[d.valid_cas, "cas"])
    # The three structure checks happen to agree for these files.
    np.testing.assert_array_equal(e.same_structure, e.flat_smiles.isin(d.flat_smiles))
    np.testing.assert_array_equal(e.same_vector, e.same_structure)
    e["cross_match"] = e.same_vector | e.same_structure | e.same_cas
    e["repeat_after_match"] = False
    elig = ~e.cross_match
    e.loc[elig, "repeat_after_match"] = e.loc[elig, "group"].duplicated().to_numpy()
    e["keep"] = elig & ~e.repeat_after_match
    e["structure_only"] = ~(e.same_vector | e.same_structure) & ~e.group.duplicated()
    e["matching_dev_id"] = e.group.map(dict(zip(d.group, d.id))).fillna(
        e.cas.map(dict(zip(d.loc[d.valid_cas, "cas"], d.loc[d.valid_cas, "id"]))))
    e["discordant_label"] = e.cross_match & e.y.ne(e.matching_dev_id.map(dict(zip(d.id, d.y))))
    assert not e.loc[e.keep, "connectivity"].duplicated().any()
    assert not set(e.loc[e.keep, "group"]) & set(d.group)
    assert not set(e.loc[e.keep & e.valid_cas, "cas"]) & set(d.loc[d.valid_cas, "cas"])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    fps = [gen.GetFingerprint(m) for m in mols]
    sim_d = _similarity(fps[:n], fps[:n])
    sim_e = _similarity(fps[n:], fps[n:])
    sim_ed = _similarity(fps[n:], fps[:n])
    d["cluster"] = components(sim_d)
    idx = np.flatnonzero(e.keep)
    e["cluster"] = -1
    e.loc[idx, "cluster"] = components(sim_e[np.ix_(idx, idx)])
    e["max_similarity"] = sim_ed.max(axis=1)
    e["nearest_dev_id"] = d.id.to_numpy()[sim_ed.argmax(axis=1)]
    e["outside_range"] = ((e[FEATURES] < d[FEATURES].min()) |
                          (e[FEATURES] > d[FEATURES].max())).any(axis=1)
    return Cohorts(d, e, sim_d, sim_e, sim_ed)
