"""Tests der AF3-Brücke (`biooptomd.af3`): Laden, Clustering, Basenpaare, Aufbereitung.

Die AF3-Ausgabe wird aus dem Testsystem `tests/reference/inputs/dna_duplex_ions.pdb` nachgebaut
(nur Schweratome wie bei AF3, 5'-Phosphat am ersten Nukleotid, Konfidenzdateien). Echte AF3-Ausgaben
(Nutzungsbedingungen!) gehören nicht ins Repo. Nur OpenMM nötig, keine GPU.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from biooptomd import af3

pytestmark = pytest.mark.reference

openmm = pytest.importorskip("openmm")
from openmm import app, unit

PDB = Path(__file__).resolve().parents[1] / "reference" / "inputs" / "dna_duplex_ions.pdb"


def _heavy(chains):
    """Schweratom-Topologie und Positionen [nm] der gewünschten Ketten."""
    pdb = app.PDBFile(str(PDB))
    mod = app.Modeller(pdb.topology, pdb.positions)
    mod.delete([c for c in mod.topology.chains() if c.id not in chains])
    mod.delete([a for a in mod.topology.atoms() if a.element.symbol == "H"])
    return mod.topology, np.array(mod.positions.value_in_unit(unit.nanometer))


def _with_5p_phosphate(top, pos):
    """Wie AF3: freies 5'-Phosphat (OP3, P, OP1, OP2) am ersten Nukleotid."""
    new = app.Topology()
    chain = new.addChain("A")
    out = []
    for ri, res in enumerate(top.residues()):
        r = new.addResidue(res.name, chain)
        atoms = list(res.atoms())
        if ri == 0:
            o5 = pos[next(a.index for a in atoms if a.name == "O5'")]
            for k, name in enumerate(af3._PHOSPHATE_5P):
                new.addAtom(name, app.Element.getBySymbol(name[0]), r)
                out.append(o5 + 0.15 * np.eye(3)[k % 3])
        for a in atoms:
            new.addAtom(a.name, a.element, r)
            out.append(pos[a.index])
    return new, np.array(out)


def _write_run(run_dir, name, top, pos, score):
    d = Path(run_dir) / name
    d.mkdir(parents=True)
    with open(d / "x_model.cif", "w") as fh:
        app.PDBxFile.writeFile(top, pos * unit.nanometer, fh)
    (d / "x_summary_confidences.json").write_text(json.dumps({"ranking_score": score, "ptm": 0.5}))
    (d / "x_confidences.json").write_text(json.dumps({"atom_plddts": [60.0] * top.getNumAtoms()}))


def test_load_cluster_representatives(tmp_path):
    """Laden (sortiert nach Score), RMSD-Matrix (symmetrisch, Diagonale 0, starre Verschiebung
    ändert nichts), Leader-Clustering und Vertreter je Cluster."""
    top, pos = _with_5p_phosphate(*_heavy("A"))
    rng = np.random.default_rng(0)
    rot = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    models = {
        "seed-1_sample-0": (pos + 0.01 * rng.normal(size=pos.shape), 0.30),
        "seed-1_sample-1": (pos @ rot.T + [1.0, 2.0, 3.0], 0.40),  # starr bewegt, gleiche Struktur
        "seed-2_sample-0": (pos * 1.6, 0.20),  # gestreckt → großer RMSD
    }
    for name, (x, s) in models.items():
        _write_run(tmp_path, name, top, x, s)
    loaded = af3.load_models(tmp_path)
    assert [m.name for m in loaded] == ["seed-1_sample-1", "seed-1_sample-0", "seed-2_sample-0"]
    assert loaded[0].positions.shape == (top.getNumAtoms(), 3)
    assert loaded[0].plddt.shape == (top.getNumAtoms(),)

    rmsd = af3.rmsd_matrix(loaded)
    assert np.allclose(rmsd, rmsd.T) and np.all(np.diag(rmsd) == 0.0)
    assert rmsd[0, 1] < 0.02  # nur Rauschen (CIF rundet auf 1e-3 Å)
    assert rmsd[0, 2] > 0.5
    labels = af3.cluster_models(loaded, threshold_nm=0.2)
    assert list(labels) == [0, 0, 1]
    reps = af3.representatives(loaded, labels)
    assert [m.name for m in reps] == ["seed-1_sample-1", "seed-2_sample-0"]
    with pytest.raises(FileNotFoundError):
        af3.load_models(tmp_path / "leer")


def test_base_pairs_duplex(tmp_path):
    """Dodecamer-Duplex (CGCGAATTCGCG): antiparallele Watson-Crick-Paare i ↔ 23 − i."""
    top, pos = _heavy("AB")
    _write_run(tmp_path, "seed-1_sample-0", top, pos, 0.9)
    model = af3.load_models(tmp_path)[0]
    pairs = af3.base_pairs(model)
    assert 10 <= len(pairs) <= 12
    assert all(i + j == 23 for i, j in pairs)
    db = af3.dot_bracket(pairs, 24)
    assert len(db) == 24 and db.count("(") == db.count(")") == len(pairs)
    # Einzelstrang A allein: keine Paare
    top1, pos1 = _heavy("A")
    _write_run(tmp_path / "single", "seed-1_sample-0", top1, pos1, 0.1)
    assert af3.base_pairs(af3.load_models(tmp_path / "single")[0]) == set()


def test_prepare_structure(tmp_path):
    """5'-Phosphat entfernt, H ergänzt, Ladung = −(n−1) e, Schweratome bleiben nahe am Modell,
    Energie sinkt, SystemSpec passt zur Topologie."""
    top, pos = _with_5p_phosphate(*_heavy("A"))
    _write_run(tmp_path, "seed-1_sample-0", top, pos, 0.5)
    model = af3.load_models(tmp_path)[0]
    prep = af3.prepare_structure(model, steps=1500)

    res = list(prep.topology.residues())
    assert len(res) == 12
    assert not {a.name for a in res[0].atoms()} & set(af3._PHOSPHATE_5P)
    assert prep.spec.n_atoms == prep.topology.getNumAtoms() == prep.positions.shape[0]
    assert np.isclose(prep.spec.charges.sum(), -11.0, atol=1e-3)  # 11 Phosphate bei 12 nt
    assert np.all(np.isfinite(prep.positions))
    assert prep.heavy_rmsd_nm < 0.1  # < 1 Å: Relaxation verändert die Faltung nicht
    assert prep.energy_end < prep.energy_start
    np.testing.assert_allclose(prep.spec.positions, prep.positions)
