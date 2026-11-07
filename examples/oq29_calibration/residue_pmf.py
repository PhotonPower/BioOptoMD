"""Adsorptions-PMF gecappter Aminosäuren Ace-X-NMe über Gold (OQ-29, Kalibrierplan Stufen A/B).

Ablauf je Residuum X: Ace-X-NMe aus dem Rückgrat (NeRF) mit ``pdbfixer`` (Seitenkette) und
``openmm.app.Modeller`` (Wasserstoffe, pH 7; His als HID/HIE/HIP) → AMBER ff14SB + GBn2
(``implicit/gbn2.xml``) → ``biooptomd.builder`` (GBn2 mit ACE, HMR + Constraints, Δt = 4 fs) →
Gold-Wand (9-3, ADR 0007) mit λ_atom für alle Atome + Bildladungen (ADR 0013) → Umbrella-Fenster
auf die z-Lage des Cα über der obersten Goldlage (``biooptomd.umbrella.add_umbrella_z``; die
CG-Perle sitzt am Cα, ADR 0017 Punkt 2) × unabhängige Starts (zufällige Orientierung und Lage in
x/y), alle als Replicas eines Kontexts bei derselben Temperatur. Auswertung: ``analyse_pmf.py``.

Bezugsebenen: Die 9-3-Wand hat ihren Ursprung bei z0 = 0 (wie im CG-Beispiel), die Bildebene und
die Teilungsfläche für z liegen in der obersten Au-Lage z_top = 0.118 nm darüber. Alle z in der
Ausgabe sind Höhen über z_top. Mitgeschrieben wird zusätzlich die Höhe des Schwerpunkts (über
eine Kraft mit k = 0; Massen nach HMR, Abweichung vom physikalischen Schwerpunkt wenige pm) für
den Vergleich mit Literatur-PMFs des Schwerpunkts (Umgewichtung mit den WHAM-Gewichten).
Cys: Ace-Cys-NMe bildet auf Gold real eine Au–S-Bindung (Chemisorption, OQ-07), die Wand
beschreibt nur Physisorption.

Platzhalter (siehe docs/OPEN_QUESTIONS.md):
- ASSUMPTION(OQ-29): λ_atom gleich für alle Atome; Stufe A legt λ_atom an Ace-Phe-NMe fest.
- ASSUMPTION(OQ-18): Bildebene in der obersten Goldlage, f = 1; bei GB nur Fernfeld (OQ-16).
- ASSUMPTION(OQ-10): ε_r(T) von Wasser; Ionenstärke 0.15 M als Debye-Abschirmung im GB.

Ausgabe je Lauf in ``<out>/<RES>_lam<λ>/`` (λ im Format ``:g``, also ``0.30`` → ``lam0.3``):
``series.npz`` (z des Cα und des Schwerpunkts über z_top [nm] je Replica und Frame,
Fenstermitten, k, Metadaten), ``checkpoint.npz`` (bitgleich fortsetzbar: derselbe
Aufruf setzt fort), ``peptide.npz`` (Startstruktur), ``meta.json``. Mehrere Residuen bzw. λ
laufen nacheinander; für parallele Läufe auf einer GPU mehrere Prozesse mit getrennten
``--residues`` starten (ein Laufverzeichnis ist mit einer Sperrdatei gegen zwei Prozesse
geschützt).

Aufruf (Server):  python examples/oq29_calibration/residue_pmf.py --residues PHE --lam 0.3 0.4 \\
                      --ns 20 --out runs/oq29
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import time
from pathlib import Path

import numpy as np

from biooptomd import builder, surface
from biooptomd import io as bio
from biooptomd.umbrella import add_umbrella_z, centers32

RESIDUES = ("ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HID", "HIE", "HIP", "ILE",
            "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL")  # fmt: skip
HIS_VARIANTS = ("HID", "HIE", "HIP")
FORCEFIELD = ("amber14/protein.ff14SB.xml", "implicit/gbn2.xml")
BOX = (10.0, 10.0)  # lateral periodisch; r_c = 4 nm bei 0.15 M, Bilder des Peptids ≥ 10 nm entfernt
DT, FRICTION, IONIC, TEMPERATURE = 0.004, 1.0, 0.15, 300.0
K_UMBRELLA = 2000.0  # kJ/mol/nm², σ_z = 0.035 nm bei 300 K
CENTERS = np.round(np.arange(0.20, 3.0 + 1e-9, 0.05), 3)  # Cα über z_top [nm]
STRIDE = 250  # 1 ps je Frame
CHUNK_FRAMES = 1000  # Checkpoint je 1 ns
MIN_ATOM_GAP = 0.25  # Start: kein Atom näher als 0.25 nm an z_top


def _place(a, b, c, bond, angle, torsion):
    """NeRF: Punkt d mit |cd| = bond, ∠bcd = angle, Torsion abcd = torsion [Grad]."""
    angle, torsion = np.deg2rad(angle), np.deg2rad(torsion)
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    d = [-bond * np.cos(angle), bond * np.sin(angle) * np.cos(torsion),
         bond * np.sin(angle) * np.sin(torsion)]  # fmt: skip
    return c + d[0] * bc + d[1] * np.cross(n, bc) + d[2] * n


def backbone_pdb(res3: str, phi: float | None = None, psi: float = 130.0) -> str:
    """PDB-Text mit Rückgrat Ace(CH3, C, O)–X(N, CA, C, O)–NMe(N, C) [Å], beide Peptidbindungen
    trans; Cβ (außer Gly) explizit mit L-Chiralität (Torsion C–N–Cα–Cβ = −122.5°), für Pro dazu
    der Ring (χ1 = +30°, χ2 = −35°) und φ = −65° (sonst φ = −120°, gestreckt). Den Rest der
    Seitenkette ergänzt ``pdbfixer``; ohne explizites Cβ baut es Pro als D-Pro mit cis-Ace–Pro."""
    if phi is None:
        phi = -65.0 if res3 == "PRO" else -120.0
    ch3, c0 = np.zeros(3), np.array([1.52, 0.0, 0.0])
    o0 = _place(np.array([0.0, 1.0, 0.0]), ch3, c0, 1.23, 121.0, 0.0)
    n1 = _place(o0, ch3, c0, 1.33, 116.0, 180.0)
    ca1 = _place(ch3, c0, n1, 1.46, 122.0, 180.0)
    c1 = _place(c0, n1, ca1, 1.52, 111.0, phi)
    n2 = _place(n1, ca1, c1, 1.33, 116.0, psi)
    o1 = _place(n2, ca1, c1, 1.23, 121.0, 180.0)
    c2 = _place(ca1, c1, n2, 1.46, 122.0, 180.0)
    atoms = [("C", "CH3", "ACE", 1, ch3), ("C", "C", "ACE", 1, c0), ("O", "O", "ACE", 1, o0),
             ("N", "N", res3, 2, n1), ("C", "CA", res3, 2, ca1), ("C", "C", res3, 2, c1),
             ("O", "O", res3, 2, o1), ("N", "N", "NME", 3, n2),
             ("C", "C", "NME", 3, c2)]  # fmt: skip
    if res3 != "GLY":
        cb = _place(c1, n1, ca1, 1.53, 110.5, -122.5)
        atoms.insert(7, ("C", "CB", res3, 2, cb))
        if res3 == "PRO":
            cg = _place(n1, ca1, cb, 1.50, 104.5, 30.0)
            cd = _place(ca1, cb, cg, 1.50, 105.5, -35.0)
            atoms[8:8] = [("C", "CG", res3, 2, cg), ("C", "CD", res3, 2, cd)]
    lines = [f"ATOM  {i:5d} {name:<4s} {res:3s} A{rid:4d}    "
             f"{x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00          {el:>2s}"
             for i, (el, name, res, rid, x) in enumerate(atoms, 1)]  # fmt: skip
    return "\n".join(lines) + "\nTER\nEND\n"


def build_peptide(residue: str, positions=None, seed: int = 29):
    """Ace-X-NMe als ``SystemSpec`` (ff14SB + GBn2), im Vakuum+GB minimiert (OpenMM Reference).

    ``pdbfixer`` relaxiert die ergänzten Atome mit Langevin-Dynamik, ``Modeller.addHydrogens``
    setzt Wasserstoffe zufällig (Modul ``random``); beide mit ``seed`` und auf der
    Reference-Plattform (der globale Zustand von ``random`` und ``OPENMM_DEFAULT_PLATFORM`` bleibt
    erhalten). ``positions`` [nm] ersetzt die erzeugte Geometrie (Fortsetzen mit derselben
    Struktur). Geprüft (ValueError): L-Chiralität am Cα, beide Peptidbindungen trans (|ω| > 150°).

    Returns:
        (spec, Index des Cα von X, Atomnamen (Residuum, Atom)).
    """
    import openmm as mm
    from openmm import app, unit
    from pdbfixer import PDBFixer

    if residue not in RESIDUES:
        raise ValueError(f"Residuum {residue!r} unbekannt, erlaubt: {RESIDUES}")
    res3 = "HIS" if residue in HIS_VARIANTS else residue
    state, platform = random.getstate(), os.environ.get("OPENMM_DEFAULT_PLATFORM")
    random.seed(seed)
    os.environ["OPENMM_DEFAULT_PLATFORM"] = "Reference"  # pdbfixer/Modeller minimieren bitgleich
    try:
        fx = PDBFixer(pdbfile=io.StringIO(backbone_pdb(res3)))
        fx.findMissingResidues()
        fx.missingResidues = {}
        fx.findMissingAtoms()
        fx.addMissingAtoms(seed=seed)
        ff = app.ForceField(*FORCEFIELD)
        mod = app.Modeller(fx.topology, fx.positions)
        variants = [None, residue if residue in HIS_VARIANTS else None, None]
        ref = mm.Platform.getPlatformByName("Reference")
        mod.addHydrogens(ff, pH=7.0, variants=variants, platform=ref)
    finally:
        random.setstate(state)
        if platform is None:
            os.environ.pop("OPENMM_DEFAULT_PLATFORM", None)
        else:
            os.environ["OPENMM_DEFAULT_PLATFORM"] = platform
    system = ff.createSystem(mod.topology, nonbondedMethod=app.NoCutoff, constraints=None,
                             removeCMMotion=False)  # fmt: skip
    if positions is None:
        ctx = mm.Context(system, mm.VerletIntegrator(0.001), ref)
        ctx.setPositions(mod.positions)
        mm.LocalEnergyMinimizer.minimize(ctx, 1.0, 2000)
        x = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    else:
        x = np.asarray(positions, np.float64)
        if x.shape != (system.getNumParticles(), 3):
            raise ValueError("build_peptide: positions passen nicht zur Topologie")
    spec = builder.from_openmm(system, mod.topology, np.asarray(x, np.float64))
    names = [(a.residue.name, a.name) for a in mod.topology.atoms()]
    check_geometry(spec.positions, names, residue)
    ca = _index(names, 1, "CA", mod.topology)
    return spec, ca, names


def _index(names, residue_index, atom, topology):
    hits = [
        a.index for a in topology.atoms() if a.residue.index == residue_index and a.name == atom
    ]
    if len(hits) != 1:
        raise ValueError(f"Atom {atom} im Residuum {residue_index} nicht eindeutig")
    return hits[0]


def _dihedral(a, b, c, d):
    b0, b1, b2 = a - b, c - b, d - c
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
    return float(np.degrees(np.arctan2(np.cross(b1, v) @ w, v @ w)))


def check_geometry(x, names, residue):
    """L-Chiralität am Cα ((N − Cα) × (C − Cα) · (Cβ − Cα) > 0) und trans-Peptidbindungen."""
    idx = {}
    for i, (res, atom) in enumerate(names):
        rid = 0 if res == "ACE" else 2 if res == "NME" else 1
        idx.setdefault((rid, atom), i)
    p = {key: np.asarray(x[i], np.float64) for key, i in idx.items()}
    omegas = (_dihedral(p[0, "CH3"], p[0, "C"], p[1, "N"], p[1, "CA"]),
              _dihedral(p[1, "CA"], p[1, "C"], p[2, "N"], p[2, "C"]))  # fmt: skip
    if min(abs(o) for o in omegas) < 150.0:
        raise ValueError(f"{residue}: Peptidbindung nicht trans (ω = {omegas})")
    if (1, "CB") in p:
        n, ca, c, cb = p[1, "N"], p[1, "CA"], p[1, "C"], p[1, "CB"]
        if np.cross(n - ca, c - ca) @ (cb - ca) <= 0:
            raise ValueError(f"{residue}: Cα nicht L-chiral")


def _random_rotation(rng):
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def start_positions(x0, ca, centers_abs, z_top, rng):
    """Je Replica zufällige Orientierung und Lage in x/y, Cα auf der Fenstermitte; liegt dann ein
    Atom näher als MIN_ATOM_GAP an z_top, wird das Molekül angehoben (das Fenster zieht es in der
    Äquilibrierung hinunter, soweit die Wand es zulässt)."""
    out = np.empty((len(centers_abs), len(x0), 3))
    for r, zc in enumerate(centers_abs):
        x = (x0 - x0[ca]) @ _random_rotation(rng).T
        x[:, :2] += rng.uniform(0.0, 1.0, 2) * np.asarray(BOX)
        x[:, 2] += max(zc, z_top + MIN_ATOM_GAP - x[:, 2].min())
        out[r] = x
    return out


def build(residue: str, lam_atom: float, n_starts: int = 3, seed: int = 2026, *,
          centers=CENTERS, temperature: float = TEMPERATURE, solvent: str = "gb-gbn2",
          peptide_positions=None):  # fmt: skip
    """Kontext mit n_windows × n_starts Replicas (Replica r: Fenster r % n_windows, Start
    r // n_windows). Returns (ctx, pull, meta)."""
    spec, ca, names = build_peptide(residue, peptide_positions)
    if solvent == "debye-huckel":
        spec.gb_radius = None
    mat = surface.MATERIALS["gold"]
    z_top = float(mat.z_top_nm)
    centers1 = np.asarray(centers, np.float64)
    n_win = len(centers1)
    centers_abs = np.tile(z_top + centers1, n_starts)
    rng = np.random.default_rng(seed)
    pos = start_positions(spec.positions, ca, centers_abs, z_top, rng)
    ctx, info = builder.build_context(spec, n_win * n_starts, BOX, temperature, IONIC,
                                      positions=pos, hmr=True, constraints=True,
                                      solvent=solvent)  # fmt: skip
    wall = surface.wall_table("gold", info.lj_table, np.array([0.0, lam_atom]))
    ctx.add_planar_surface(wall["prefactor"], wall["sigma"], form=wall["form"], delta=wall["delta"],
                           z0=0.0)  # fmt: skip
    builder.add_image_charges(ctx, info, "gold")
    pull = add_umbrella_z(ctx, [ca], centers_abs, K_UMBRELLA)
    com = add_umbrella_z(ctx, list(range(spec.n_atoms)), centers_abs, 0.0)  # nur Messung
    ctx.set_integrator(DT, FRICTION, seed)
    meta = {"residue": residue, "lam_atom": float(lam_atom), "n_atoms": int(spec.n_atoms),
            "ca_index": int(ca), "charge": float(np.sum(spec.charges)), "z_top_nm": z_top,
            "centers_nm": centers1.tolist(), "n_starts": int(n_starts), "k": K_UMBRELLA,
            "temperature_k": float(temperature), "ionic_strength_m": IONIC, "solvent": solvent,
            "dt_ps": DT, "friction_per_ps": FRICTION, "stride": STRIDE, "seed": int(seed),
            "r_cutoff_nm": float(info.r_cutoff), "box_nm": list(BOX)}  # fmt: skip
    extra = {"_centers_abs": centers_abs, "_names": names, "_x0": spec.positions, "_com": com}
    return ctx, pull, {**meta, **extra}


def _atomic_savez(path: Path, **arrays) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def run(residue: str, lam_atom: float, out: Path, ns: float, *, n_starts: int = 3,
        seed: int = 2026, centers=CENTERS, solvent: str = "gb-gbn2",
        chunk_frames: int = CHUNK_FRAMES, log=print) -> Path:  # fmt: skip
    """Ein Lauf (Residuum, λ_atom) bis ``ns`` je Replica; setzt aus ``checkpoint.npz`` fort."""
    suffix = "" if solvent == "gb-gbn2" else f"_{solvent}"
    d = Path(out) / f"{residue}_lam{lam_atom:g}{suffix}"
    d.mkdir(parents=True, exist_ok=True)
    lock = d / "lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"{lock} existiert: läuft schon ein Prozess? Sonst Datei löschen.")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    try:
        return _run(d, residue, lam_atom, ns, n_starts, seed, centers, solvent, chunk_frames, log)
    finally:
        lock.unlink(missing_ok=True)


def _run(d, residue, lam_atom, ns, n_starts, seed, centers, solvent, chunk_frames, log):
    pep = d / "peptide.npz"  # Struktur einmal erzeugen, beim Fortsetzen wiederverwenden
    x0 = np.load(pep)["positions"] if pep.exists() else None
    ctx, pull, meta = build(residue, lam_atom, n_starts, seed, centers=centers, solvent=solvent,
                            peptide_positions=x0)  # fmt: skip
    centers_abs = meta.pop("_centers_abs")
    names = np.array([f"{r}:{a}" for r, a in meta.pop("_names")])
    x0, com = meta.pop("_x0"), meta.pop("_com")
    if pep.exists():
        if not np.array_equal(np.load(pep)["names"], names):
            raise RuntimeError(f"{pep}: Atomnamen passen nicht zur erzeugten Topologie")
    else:
        _atomic_savez(pep, positions=x0, names=names)
    meta_path = d / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        diff = sorted(k for k in set(old) | set(meta) if old.get(k) != meta.get(k))
        if diff:
            raise RuntimeError(f"{meta_path}: andere Parameter beim Fortsetzen ({diff})")
    zc = centers32(centers_abs)
    n_frames = round(ns * 1000 / (STRIDE * DT))
    series_path, ckpt = d / "series.npz", d / "checkpoint.npz"
    z = np.zeros((ctx.n_replicas, 0), np.float32)
    z_com = np.zeros((ctx.n_replicas, 0), np.float32)
    if ckpt.exists():
        with np.load(series_path) as f:
            z_old, zcom_old = f["z"], f["z_com"]
        step = bio.load_checkpoint(ctx, ckpt)
        k = step // STRIDE
        if step % STRIDE or k > z_old.shape[1]:
            raise RuntimeError(f"Checkpoint (Schritt {step}) passt nicht zur Zeitreihe")
        z, z_com = z_old[:, :k], zcom_old[:, :k]
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    t0, f0 = time.perf_counter(), z.shape[1]
    while z.shape[1] < n_frames:
        n = min(chunk_frames, n_frames - z.shape[1])
        blk = np.empty((2, ctx.n_replicas, n), np.float32)
        for i in range(n):
            ctx.step(STRIDE)
            blk[0, :, i] = zc + pull.extension() - meta["z_top_nm"]
            blk[1, :, i] = zc + com.extension() - meta["z_top_nm"]
        if ctx.status() != 0:
            raise RuntimeError(f"Statuswort {ctx.status()}")
        z = np.concatenate([z, blk[0]], axis=1)
        z_com = np.concatenate([z_com, blk[1]], axis=1)
        _atomic_savez(series_path, z=z, z_com=z_com, centers=np.asarray(meta["centers_nm"]),
                      n_starts=meta["n_starts"], k=meta["k"], frame_ps=STRIDE * DT,
                      temperature_k=meta["temperature_k"])  # fmt: skip
        tmp = ckpt.with_name(ckpt.name + ".tmp")
        bio.save_checkpoint(ctx, tmp)
        os.replace(tmp, ckpt)
        el = time.perf_counter() - t0
        rate = (z.shape[1] - f0) * STRIDE * DT / 1000 / el * 86400
        log(f"{residue} λ={lam_atom:g}: {z.shape[1] * STRIDE * DT / 1000:.1f} ns, {el:.0f} s, "
            f"{rate:.0f} ns/Tag je Replica ({ctx.n_replicas} Replicas)", flush=True)  # fmt: skip
    return d


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--residues", nargs="+", default=["PHE"], help=f"aus {', '.join(RESIDUES)}")
    p.add_argument("--lam", type=float, nargs="+", default=[1.0], help="λ_atom ∈ (0, 1]")
    p.add_argument("--ns", type=float, default=20.0, help="Simulationszeit je Replica [ns]")
    p.add_argument("--starts", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--solvent", default="gb-gbn2", choices=["gb-gbn2", "debye-huckel"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    for res in args.residues:
        for lam in args.lam:
            run(res.upper(), lam, args.out, args.ns, n_starts=args.starts, seed=args.seed,
                solvent=args.solvent)  # fmt: skip


if __name__ == "__main__":
    main()
