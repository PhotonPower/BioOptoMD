"""3D-Startstruktur aus einer ViennaRNA-Faltung: Paare per Distanz-Restraints erzwingen.

Nimmt eine relaxierte AF3-Struktur (PDB mit H, z. B. ``R10C5_starts/cluster0*.pdb``) und zieht die
Watson-Crick-H-Brücken der Paare aus ``mfe`` (Punkt-Klammer-Notation in der Vienna-JSON) per
Annealing (320 → 350 → 320 → 300 K) in OpenMM/GBn2 zusammen. Danach Restraints aus, kurze
Entspannung, Minimierung. Ergebnis: PDB als Start für ``aptamer_on_gold_remd.py --starts-dir``.

Einheiten: nm, ps, K, kJ/mol/nm². Der Restraint ist einseitig (nur r > 0.29 nm wird bestraft).
ASSUMPTION(OQ-15): GBn2, ε_in = 1, ε_out = 78.5. Die Paare werden nicht garantiert vollständig
gebildet (R10C5: 5 von 13 Paaren nach strenger Paarerkennung) – ``af3.base_pairs`` prüfen.

    python examples/aptamer_on_gold/build_vienna_start.py --out vienna_start/cluster0_vienna.pdb
"""

import argparse
import json
from pathlib import Path

import numpy as np

AFDIR = Path.home() / "alphafold3/aptamers"
HB_R0_NM = 0.29  # Donor–Akzeptor-Sollabstand [nm]
#: Wasserstoffbrücken (Donor/Akzeptor-Schweratome) je Basenpaar, wie ``af3._WC_HBONDS``.
HBONDS = {
    ("G", "C"): (("N1", "N3"), ("N2", "O2"), ("O6", "N4")),
    ("C", "G"): (("N3", "N1"), ("O2", "N2"), ("N4", "O6")),
    ("A", "T"): (("N1", "N3"), ("N6", "O4")),
    ("T", "A"): (("N3", "N1"), ("O4", "N6")),
}
#: Annealing-Stufen: (k [kJ/mol/nm²], T [K], Schritte à 1 fs).
STAGES = ((1500, 320, 50000), (4000, 350, 100000), (4000, 320, 100000), (4000, 300, 50000))


def pairs_from_dot_bracket(db: str) -> list[tuple[int, int]]:
    """Paare (i, j), 0-basiert, aus Punkt-Klammer-Notation (nur verschachtelte)."""
    stack, pairs = [], []
    for i, c in enumerate(db):
        if c == "(":
            stack.append(i)
        elif c == ")":
            pairs.append((stack.pop(), i))
    return pairs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--start", type=Path, default=next((AFDIR / "R10C5_starts").glob("cluster0*.pdb"), None)
    )
    p.add_argument("--vienna", type=Path, default=AFDIR / "R10C5_vienna.json")
    p.add_argument("--salt", default="0.15", help="Schlüssel in der Vienna-JSON (Salz in M)")
    p.add_argument("--out", type=Path, default=AFDIR / "R10C5_vienna_start/cluster0_vienna.pdb")
    p.add_argument("--platform", default="CUDA")
    args = p.parse_args(argv)

    import openmm as mm
    from openmm import app

    pdb = app.PDBFile(str(args.start))
    pairs = pairs_from_dot_bracket(json.loads(args.vienna.read_text())[args.salt]["mfe"])
    ff = app.ForceField("amber14/DNA.OL15.xml", "implicit/gbn2.xml")
    system = ff.createSystem(
        pdb.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds,
        soluteDielectric=1.0, solventDielectric=78.5,
    )  # fmt: skip
    res = list(pdb.topology.residues())
    idx = [{a.name: a.index for a in r.atoms()} for r in res]
    force = mm.CustomBondForce(f"0.5*kr*(r-{HB_R0_NM})^2*step(r-{HB_R0_NM})")
    force.addGlobalParameter("kr", 0.0)
    n_skipped = 0
    for i, j in pairs:
        hb = HBONDS.get((res[i].name[-1], res[j].name[-1]))
        if hb is None:
            n_skipped += 1
            continue
        for a, b in hb:
            force.addBond(idx[i][a], idx[j][b])
    system.addForce(force)
    print(f"{len(pairs)} Paare, {n_skipped} nicht Watson-Crick, {force.getNumBonds()} Restraints")

    integrator = mm.LangevinMiddleIntegrator(300, 1.0, 0.001)  # 1 fs: bei k = 4000 stabil
    sim = app.Simulation(
        pdb.topology, system, integrator, mm.Platform.getPlatformByName(args.platform)
    )
    sim.context.setPositions(pdb.positions)
    sim.minimizeEnergy()
    for kr, temp, n_steps in STAGES:
        sim.context.setParameter("kr", kr)
        integrator.setTemperature(temp)
        sim.step(n_steps)
        x = sim.context.getState(getPositions=True).getPositions(asNumpy=True)._value
        d = [
            np.linalg.norm(x[a] - x[b])
            for a, b, _ in (force.getBondParameters(k) for k in range(force.getNumBonds()))
        ]
        print(
            f"k = {kr}, T = {temp} K: H-Brücken-Abstand mittel {np.mean(d):.3f} nm, max {np.max(d):.3f} nm"
        )
    sim.context.setParameter("kr", 0.0)
    sim.step(10000)
    sim.minimizeEnergy()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        app.PDBFile.writeFile(
            pdb.topology, sim.context.getState(getPositions=True).getPositions(), fh
        )
    print("geschrieben", args.out)


if __name__ == "__main__":
    main()
