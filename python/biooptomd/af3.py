"""Brücke AlphaFold 3 → BioOptoMD (Phase 7+, Hilfsmodul ohne GPU-Anteil).

Ablauf::

    models = af3.load_models("…/aptamers/out/R10C5")      # 5 Seeds × 5 Samples
    labels = af3.cluster_models(models, threshold_nm=0.5)  # Leader-Clustering nach RMSD
    reps = af3.representatives(models, labels)             # bestes Modell je Cluster
    prep = af3.prepare_structure(reps[0])                  # H ergänzen, 5'-OH, relaxieren
    spec = prep.spec                                       # builder.SystemSpec

Einheiten: Koordinaten in nm (AF3 liefert Å, wird beim Laden umgerechnet), Energien in kJ/mol.

Hinweise:
* AF3 liefert nur Schweratome und am 5'-Ende eine freie Phosphatgruppe. ``prepare_structure``
  entfernt sie (5'-OH wie in den AMBER-Vorlagen; dort setzen später Fluorophor oder Linker an).
* Die Relaxation läuft in implizitem Wasser (GBn2) mit Restraint auf den Schweratomen, nicht im
  Vakuum: Bei −(n−1) e Gesamtladung bläht eine Vakuum-Minimierung das Modell um > 2 nm auf.
* ASSUMPTION(OQ-03): Kraftfeld Default ``amber14/DNA.OL15.xml`` (in OpenMM 8.4 enthalten);
  OL21 ist dort nicht verfügbar und kann über ``forcefield=`` als eigene ffxml übergeben werden.
* AF3-Ausgaben und -Gewichte unterliegen eigenen Nutzungsbedingungen (nicht ins Repo committen).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ANGSTROM_NM = 0.1  # 1 Å in nm

#: Wasserstoffbrücken (Donor/Akzeptor-Schweratome) der Watson-Crick-Paare, je (Base i, Base j).
_WC_HBONDS = {
    ("G", "C"): (("N1", "N3"), ("N2", "O2"), ("O6", "N4")),
    ("C", "G"): (("N3", "N1"), ("O2", "N2"), ("N4", "O6")),
    ("A", "T"): (("N1", "N3"), ("N6", "O4")),
    ("T", "A"): (("N3", "N1"), ("O4", "N6")),
}
_PHOSPHATE_5P = ("OP3", "P", "OP1", "OP2")


@dataclass
class Af3Model:
    """Ein AF3-Modell: Name, Koordinaten [nm], OpenMM-Topologie und Konfidenzen."""

    name: str
    positions: np.ndarray  # (n_atoms, 3) [nm]
    topology: object  # openmm.app.Topology
    ranking_score: float
    ptm: float
    plddt: np.ndarray  # (n_atoms,) pLDDT je Atom, 0…100


def load_models(run_dir) -> list[Af3Model]:
    """Liest alle ``seed-*_sample-*``-Modelle eines AF3-Laufs (Ausgabeordner eines Jobs).

    Args:
        run_dir: Ordner mit den Unterordnern ``seed-<s>_sample-<n>/`` (AF3-Ausgabe).

    Returns:
        Modelle, sortiert nach absteigendem ``ranking_score``.
    """
    from openmm import app

    run_dir = Path(run_dir)
    out = []
    for d in sorted(run_dir.glob("seed-*_sample-*")):
        cif = next(d.glob("*_model.cif"), None)
        if cif is None:
            continue
        pdbx = app.PDBxFile(str(cif))
        pos = np.array([[v.x, v.y, v.z] for v in pdbx.getPositions()], dtype=float)
        summ = json.loads(next(d.glob("*_summary_confidences.json")).read_text())
        conf_file = next(f for f in d.glob("*_confidences.json") if "summary" not in f.name)
        conf = json.loads(conf_file.read_text())
        out.append(
            Af3Model(
                name=d.name,
                positions=pos,  # PDBxFile liefert nm
                topology=pdbx.topology,
                ranking_score=float(summ["ranking_score"]),
                ptm=float(summ["ptm"]),
                plddt=np.asarray(conf["atom_plddts"], dtype=float),
            )
        )
    if not out:
        raise FileNotFoundError(f"keine seed-*_sample-*/…_model.cif in {run_dir}")
    return sorted(out, key=lambda m: -m.ranking_score)


def _kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(((a @ rot - b) ** 2).sum(axis=1).mean()))


def rmsd_matrix(models) -> np.ndarray:
    """Paarweiser RMSD [nm] über alle Atome nach optimaler Überlagerung (Kabsch), symmetrisch."""
    n = len(models)
    m = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            m[i, j] = m[j, i] = _kabsch_rmsd(models[i].positions, models[j].positions)
    return m


def cluster_models(models, threshold_nm: float = 0.5) -> np.ndarray:
    """Leader-Clustering: das am besten bewertete freie Modell gründet ein Cluster, alle freien
    Modelle mit RMSD < ``threshold_nm`` (Å·0.1) zu ihm kommen hinzu.

    Returns:
        Cluster-Labels 0…k−1 je Modell, Cluster 0 enthält das beste Modell.
    """
    order = np.argsort([-m.ranking_score for m in models], kind="stable")
    rmsd = rmsd_matrix(models)
    labels = -np.ones(len(models), dtype=int)
    k = 0
    for i in order:
        if labels[i] >= 0:
            continue
        labels[(rmsd[i] < threshold_nm) & (labels < 0)] = k
        labels[i] = k
        k += 1
    return labels


def representatives(models, labels) -> list[Af3Model]:
    """Bestes Modell (höchster ``ranking_score``) je Cluster, geordnet nach Cluster-Label."""
    labels = np.asarray(labels)
    return [
        max((m for m, lab in zip(models, labels) if lab == c), key=lambda m: m.ranking_score)
        for c in range(int(labels.max()) + 1)
    ]


def base_pairs(model: Af3Model, max_dist_nm: float = 0.35) -> set[tuple[int, int]]:
    """Watson-Crick-Basenpaare (i < j, 0-basiert, Abstand j − i ≥ 4) aus den Schweratomen.

    Ein Paar zählt, wenn ≥ 3 (G–C) bzw. ≥ 2 (A–T) Donor-Akzeptor-Abstände < ``max_dist_nm``
    sind. Nicht-kanonische Paare und Quadruplex-Hoogsteen-Paare werden nicht erkannt.
    """
    res = list(model.topology.residues())
    kinds = [r.name[-1] for r in res]
    idx = [{a.name: a.index for a in r.atoms()} for r in res]
    x = model.positions
    pairs = set()
    for i in range(len(res)):
        for j in range(i + 4, len(res)):
            hb = _WC_HBONDS.get((kinds[i], kinds[j]))
            if hb is None:
                continue
            n = sum(
                np.linalg.norm(x[idx[i][a]] - x[idx[j][b]]) < max_dist_nm
                for a, b in hb
                if a in idx[i] and b in idx[j]
            )
            if n >= (3 if kinds[i] in "GC" else 2):
                pairs.add((i, j))
    return pairs


def dot_bracket(pairs, n: int) -> str:
    """Punkt-Klammer-Notation für ``n`` Nukleotide (nur verschachtelte Paare)."""
    s = ["."] * n
    for i, j in pairs:
        s[i], s[j] = "(", ")"
    return "".join(s)


@dataclass
class PreparedStructure:
    """Ergebnis von :func:`prepare_structure`."""

    spec: object  # builder.SystemSpec (Positionen [nm], relaxiert)
    topology: object  # openmm.app.Topology (mit H)
    positions: np.ndarray  # (n_atoms, 3) [nm]
    heavy_rmsd_nm: float  # Abweichung der Schweratome vom AF3-Modell [nm]
    energy_start: float  # [kJ/mol] vor der Relaxation (GBn2, nach H-Ergänzung)
    energy_end: float  # [kJ/mol] nach der Relaxation


def prepare_structure(
    model: Af3Model,
    forcefield=("amber14/DNA.OL15.xml",),
    restraint_k: float = 1000.0,
    steps: int = 3000,
    platform: str = "CPU",
) -> PreparedStructure:
    """AF3-Modell → relaxiertes ``SystemSpec`` für :func:`biooptomd.builder.build_context`.

    1. 5'-Phosphat des ersten Nukleotids entfernen (5'-OH), Wasserstoffe ergänzen.
    2. Minimierung in GBn2 (ε_in = 1, ε_out = 78.5): erst mit Restraint ``restraint_k``
       [kJ/mol/nm²] auf allen Schweratomen, dann ohne.
    3. ``builder.from_openmm`` auf dem unabgeschirmten System (``NoCutoff``, keine Constraints).

    Args:
        model: Modell aus :func:`load_models`.
        forcefield: ffxml-Dateien für DNA (Default OL15, ASSUMPTION(OQ-03)).
        restraint_k: Federkonstante [kJ/mol/nm²] der ersten Stufe.
        steps: maximale Minimierungsschritte je Stufe.
        platform: OpenMM-Plattform für die Minimierung.
    """
    import openmm as mm
    from openmm import app, unit

    from . import builder

    ff = app.ForceField(*forcefield)
    mod = app.Modeller(model.topology, model.positions * unit.nanometer)
    first = next(mod.topology.residues())
    mod.delete([a for a in first.atoms() if a.name in _PHOSPHATE_5P])
    mod.addHydrogens(ff)
    x0 = np.array(mod.positions.value_in_unit(unit.nanometer))
    heavy = [a.index for a in mod.topology.atoms() if a.element.symbol != "H"]

    implicit = app.ForceField(*forcefield, "implicit/gbn2.xml")
    sys_gb = implicit.createSystem(
        mod.topology, nonbondedMethod=app.NoCutoff, constraints=None, removeCMMotion=False,
        soluteDielectric=1.0, solventDielectric=78.5,
    )  # fmt: skip
    plat = mm.Platform.getPlatformByName(platform)
    x, e_start, e_end = x0, None, None
    for k in (restraint_k, 0.0):
        system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(sys_gb))
        if k > 0.0:
            f = mm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
            f.addGlobalParameter("k", k)
            for name in ("x0", "y0", "z0"):
                f.addPerParticleParameter(name)
            for i in heavy:
                f.addParticle(i, list(x[i]))
            system.addForce(f)
        sim = app.Simulation(mod.topology, system, mm.VerletIntegrator(0.001), plat)
        sim.context.setPositions(x)
        if e_start is None:
            e_start = sim.context.getState(getEnergy=True).getPotentialEnergy()
        sim.minimizeEnergy(maxIterations=steps)
        st = sim.context.getState(getEnergy=True, getPositions=True)
        x = np.array(st.getPositions().value_in_unit(unit.nanometer))
        e_end = st.getPotentialEnergy()

    plain = ff.createSystem(
        mod.topology, nonbondedMethod=app.NoCutoff, constraints=None, removeCMMotion=False
    )
    spec = builder.from_openmm(plain, mod.topology, x)
    rmsd = float(np.sqrt(((x - x0)[heavy] ** 2).sum(axis=1).mean()))
    return PreparedStructure(
        spec, mod.topology, x, rmsd,
        float(e_start.value_in_unit(unit.kilojoule_per_mole)),
        float(e_end.value_in_unit(unit.kilojoule_per_mole)),
    )  # fmt: skip
