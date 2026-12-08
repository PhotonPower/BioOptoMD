"""Thiol-fixiertes Aptamer (R10C5, 69 nt ssDNA) auf Gold mit MCH-Backfill.

Ablauf: AF3-Modelle (biooptomd.af3) → Cluster-Vertreter als Startstrukturen (je eine Replica) →
Gold-Wand (9-3, INTERFACE-FF) + MCH-Wand (9-3-wca, ADR 0013) + Thiol-Stellvertreter (z-Restraint
des 5'-O5') → Langevin-Dynamik (4 fs, HMR, H-Constraints) → Zeitreihen (Rg, Höhe, Ende-Ende, Anteil
erhaltener Basenpaare Q) und DCD je Replica.

Modellannahmen (klar markiert, siehe docs/OPEN_QUESTIONS.md):
- ASSUMPTION(OQ-07): Linker HS-C6 nicht explizit. Der 5'-O5' wird per z-Restraint (k = 1e4 kJ/mol/nm²)
  auf LINKER_HEIGHT über der obersten Au-Lage gehalten, ohne Wandwechselwirkung (Oberflächen-Typ 0).
  MCH-Wand bei MCH_HEIGHT über z_top. Beide Höhen sind unkalibriert.
- ASSUMPTION(OQ-05): λ (Lösungsmittelskalierung der Goldwand) = LAMBDA_GOLD ohne Kalibrierung.
- ASSUMPTION(OQ-03): Kraftfeld AMBER OL15 (OL21 nicht in OpenMM 8.4); kein Fluorophor.
- ASSUMPTION(OQ-01/02): Optik-Tabellen (n(z)) unkalibriert; Ergebnisse nur qualitativ.
- Lösungsmittel GBn2 (OQ-15; Debye-Hückel schirmt auch die Basenpaar-H-Brücken mit ε_r = 78 ab und
  löst das Aptamer auf), Salz 0.15 M über κ (PBS wie im Paper), keine Oberflächenladung (OQ-06: Φ0 = 0), kein Mg²⁺.

Die Startstrukturen liegen als PDB vor (``--starts-dir``, Ausgabe von ``af3.prepare_structure``) oder
werden aus ``--af3-dir`` erzeugt (≈ 2 min je Cluster auf der CPU).

Aufruf:  python examples/aptamer_on_gold/aptamer_on_gold.py --steps 250000 --out run_gold
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from biooptomd import af3, builder, surface
from biooptomd import io as bio

FORCEFIELD = ("amber14/DNA.OL15.xml",)
GB_XML = "implicit/gbn2.xml"  # OQ-15: GBn2 als Default für Nukleinsäuren (assumption)
LINKER_HEIGHT = 1.2  # nm über z_top: O5' des 5'-Thiol-Linkers (S ≈ 0.25 + C6 ≈ 0.8 + Phosphat)
MCH_HEIGHT = 0.8  # nm über z_top: Lage z0 der MCH-Wand (OQ-07: 0.8–1.0 nm)
LAMBDA_GOLD = 0.1  # ASSUMPTION(OQ-05)
LAMBDA_MCH = 1.0
K_ANCHOR = 1.0e4  # kJ/mol/nm²
DT_PS = 0.004  # mit HMR + H-Constraints
FRICTION = 1.0  # 1/ps
CHUNK = 2500  # Schritte je Beobachtungsintervall = 10 ps


def load_starts(starts_dir: Path, af3_dir: Path | None, n: int, solvent: str = "gb-gbn2"):
    """(topology, spec, [Positionen nm]) der Cluster-Vertreter aus PDB-Dateien; fehlen sie, werden
    sie zuerst aus der AF3-Ausgabe aufbereitet und geschrieben."""
    from openmm import app, unit

    files = sorted(starts_dir.glob("cluster*.pdb")) if starts_dir.is_dir() else []
    if not files:
        if af3_dir is None:
            raise SystemExit("weder --starts-dir mit cluster*.pdb noch --af3-dir angegeben")
        models = af3.load_models(af3_dir)
        reps = af3.representatives(models, af3.cluster_models(models, 0.5))[:n]
        starts_dir.mkdir(parents=True, exist_ok=True)
        for k, m in enumerate(reps):
            p = af3.prepare_structure(m, forcefield=FORCEFIELD)
            with open(starts_dir / f"cluster{k}_{m.name}.pdb", "w") as fh:
                app.PDBFile.writeFile(p.topology, p.positions * unit.nanometer, fh)
        files = sorted(starts_dir.glob("cluster*.pdb"))
    pdbs = [app.PDBFile(str(f)) for f in files[:n]]
    top = pdbs[0].topology
    ff = app.ForceField(*FORCEFIELD, *([GB_XML] if solvent == "gb-gbn2" else []))
    system = ff.createSystem(
        top, nonbondedMethod=app.NoCutoff, constraints=None, removeCMMotion=False
    )
    pos = [np.array(p.positions.value_in_unit(unit.nanometer)) for p in pdbs]
    return top, builder.from_openmm(system, top, pos[0]), pos


def orient(pos: np.ndarray, anchor: int) -> np.ndarray:
    """Dreht die Struktur um den Anker (im Ursprung): Hauptachse (größte Varianz) nach +z, Anker am
    unteren Ende. Das Aptamer steht damit aufrecht; die laterale Ausdehnung bleibt klein (wichtig bei
    kleiner Box, sonst überlappen periodische Bilder, L_xy < Länge der Haarnadel)."""
    d = pos - pos[anchor]
    c = d - d.mean(axis=0)
    u = np.linalg.eigh(c.T @ c)[1][:, -1]
    if d.mean(axis=0) @ u < 0:
        u = -u
    v = np.cross(u, [0.0, 0.0, 1.0])
    s, cos = np.linalg.norm(v), u[2]
    if s > 1e-12:
        kk = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s
        rot = np.eye(3) + s * kk + (1 - cos) * kk @ kk
    else:
        rot = np.eye(3) if cos > 0 else np.diag([1.0, -1.0, -1.0])
    return d @ rot.T


def build(args):
    top, spec, starts = load_starts(args.starts_dir, args.af3_dir, args.replicas, args.solvent)
    names = {(a.residue.index, a.name): a.index for a in top.atoms()}
    res = list(top.residues())
    anchor, end = names[(res[0].index, "O5'")], names[(res[-1].index, "O3'")]
    au = surface.MATERIALS["gold"]
    z_top, z_mch = au.z_top_nm, au.z_top_nm + args.mch_height
    rotated = [orient(starts[i % len(starts)], anchor) for i in range(args.replicas)]
    # Anker so hoch, dass kein Atom unter MCH-Wand + 0.3 nm liegt (gleiche Ankerhöhe für alle).
    lift = max(0.0, *(z_mch + 0.3 - (p[:, 2].min() + z_top + args.linker_height) for p in rotated))
    anchor_h = args.linker_height + lift
    ext_xy = max((p[:, :2].max(axis=0) - p[:, :2].min(axis=0)).max() for p in rotated)
    if ext_xy > args.box - 1.0:
        raise SystemExit(
            f"laterale Ausdehnung {ext_xy:.1f} nm passt nicht in die Box {args.box:.1f} nm "
            "(periodische Bilder würden überlappen): --box vergrößern (kleinere Bedeckung)"
        )
    pos = np.stack([p + [args.box / 2, args.box / 2, z_top + anchor_h] for p in rotated])
    spec.positions = pos[0]

    temps = np.full(args.replicas, args.temperature)
    types, alpha, volume, names_t = builder.optical_tables(spec, anchor_atoms=[anchor])
    ctx, info = builder.build_context(
        spec, args.replicas, (args.box, args.box), temps, args.ionic_strength,
        positions=pos, hmr=True, constraints=True, types=types, solvent=args.solvent,
    )  # fmt: skip
    lam_au = np.full(len(names_t), args.lambda_gold)
    gold = surface.wall_table("gold", info.lj_table, lam_au)
    ctx.add_planar_surface(gold["prefactor"], gold["sigma"], form=gold["form"], delta=gold["delta"])
    mch = surface.wall_table("mch", info.lj_table, np.full(len(names_t), LAMBDA_MCH))
    ctx.add_planar_surface(
        mch["prefactor"], mch["sigma"], form=mch["form"], delta=mch["delta"], z0=z_mch
    )
    builder.add_anchors(ctx, [anchor], height_nm=anchor_h, z_top_nm=z_top, k_z=K_ANCHOR)
    ctx.set_integrator(DT_PS, FRICTION, args.seed)
    nz = ctx.add_refractive_index_profiler(0.05, 200, alpha, volume, z_min=0.0, stride=CHUNK)
    energy = ctx.add_energy_tracker(CHUNK, 4096)
    meta = {
        "top": top, "spec": spec, "anchor": anchor, "end": end, "z_top": z_top, "z_mch": z_mch,
        "anchor_h": anchor_h, "box": args.box,
    }  # fmt: skip
    return ctx, meta, {"nz": nz, "energy": energy}


def frame_metrics(frame: np.ndarray, meta, pairs0: list[set]) -> np.ndarray:
    """Je Replica: Rg [nm], Schwerpunkthöhe und tiefstes Atom über z_top [nm], Ende-Ende [nm],
    Anteil Q der Start-Basenpaare, Anzahl Watson-Crick-Paare. Unveränderte Atomgewichte (alle 1)."""
    top, a, e, box = meta["top"], meta["anchor"], meta["end"], meta["box"]
    out = np.zeros((len(frame), 6))
    for r, x in enumerate(frame):
        d = x - x[a]
        d[:, :2] -= box * np.round(d[:, :2] / box)  # Minimum Image um den Anker (x/y periodisch)
        x = d + x[a]
        model = af3.Af3Model("frame", x, top, 0.0, 0.0, np.zeros(len(x)))
        p = af3.base_pairs(model)
        q = len(p & pairs0[r]) / max(1, len(pairs0[r]))
        rg = np.sqrt(((x - x.mean(axis=0)) ** 2).sum(axis=1).mean())
        out[r] = (rg, x[:, 2].mean() - meta["z_top"], x[:, 2].min() - meta["z_top"],
                  np.linalg.norm(x[e] - x[a]), q, len(p))  # fmt: skip
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--steps", type=int, default=250_000, help="Zeitschritte (4 fs)")
    p.add_argument("--replicas", type=int, default=8, help="Replicas (je eine AF3-Startstruktur)")
    p.add_argument("--out", type=Path, default=Path("aptamer_on_gold_out"))
    p.add_argument(
        "--starts-dir", type=Path, default=Path.home() / "alphafold3/aptamers/R10C5_starts"
    )
    p.add_argument(
        "--af3-dir", type=Path, default=None, help="AF3-Ausgabe, falls keine PDBs vorliegen"
    )
    p.add_argument("--temperature", type=float, default=298.15, help="K (25 °C wie im Paper)")
    p.add_argument("--ionic-strength", type=float, default=0.15, help="mol/L (PBS)")
    p.add_argument("--solvent", choices=("gb-gbn2", "debye-huckel"), default="gb-gbn2")
    p.add_argument("--box", type=float, default=10.0, help="L_x = L_y [nm], Γ = 1/L²")
    p.add_argument("--lambda-gold", type=float, default=LAMBDA_GOLD)
    p.add_argument("--linker-height", type=float, default=LINKER_HEIGHT)
    p.add_argument("--mch-height", type=float, default=MCH_HEIGHT)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    ctx, meta, obs = build(args)
    n = meta["spec"].n_atoms
    pairs0 = [af3.base_pairs(af3.Af3Model("s", x, meta["top"], 0, 0, np.zeros(n)))
              for x in ctx.positions()[:, :n, :3].astype(float)]  # fmt: skip
    series = []
    with bio.DCDWriter(ctx, str(args.out / "replica_{replica:02d}.dcd"), interval=CHUNK) as dcd:
        for _ in range(max(1, args.steps // CHUNK)):
            ctx.step(CHUNK)
            dcd.write()
            series.append(frame_metrics(ctx.positions()[:, :n, :3].astype(float), meta, pairs0))
    bio.save_checkpoint(ctx, args.out / "checkpoint.npz")
    ts = np.stack(series, axis=1)  # (replica, frame, 6)
    np.savez(args.out / "timeseries.npz", t_ps=np.arange(1, ts.shape[1] + 1) * CHUNK * DT_PS, data=ts,
             columns=np.array(["Rg_nm", "z_com_nm", "z_min_nm", "end_to_end_nm", "Q", "n_pairs"]))  # fmt: skip
    nz = obs["nz"].result()
    from biooptomd import analysis

    analysis.export_refractive_index(args.out / "n_of_z.csv", nz["z"], nz["n"])
    half = ts[:, ts.shape[1] // 2 :]
    print(f"Anker {meta['anchor_h']:.2f} nm über z_top, MCH-Wand bei {meta['z_mch']:.2f} nm")
    for r in range(ts.shape[0]):
        m = half[r].mean(axis=0)
        print(f"Replica {r}: Rg {m[0]:.2f} nm  z_com {m[1]:.2f} nm  z_min {m[2]:.2f} nm  "
              f"R_ee {m[3]:.2f} nm  Q {m[4]:.2f}  Paare {m[5]:.1f}")  # fmt: skip
    print(f"Status {ctx.status()}, Ausgabe in {args.out}")


if __name__ == "__main__":
    main()
