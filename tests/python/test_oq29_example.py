"""examples/oq29_calibration (OQ-29, Kalibrierplan Stufen A/B): Aufbau Ace-X-NMe, Auswertung gegen
eine exakte PMF (ohne GPU), Fortsetzen eines kurzen Laufs bitgleich (GPU)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from biooptomd import units

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "oq29_calibration"))

# Atome je Residuum in ff14SB (mit H), Caps Ace und NMe je 6
N_ATOMS = {"ALA": 10, "ARG": 24, "ASN": 14, "ASP": 12, "CYS": 11, "GLN": 17, "GLU": 15, "GLY": 7,
           "HID": 17, "HIE": 17, "HIP": 18, "ILE": 19, "LEU": 19, "LYS": 22, "MET": 17, "PHE": 20,
           "PRO": 14, "SER": 11, "THR": 14, "TRP": 24, "TYR": 21, "VAL": 16}  # fmt: skip
CHARGE = {"ARG": 1, "LYS": 1, "HIP": 1, "ASP": -1, "GLU": -1}


@pytest.mark.slow
@pytest.mark.reference
def test_oq29_peptides():
    """Alle 22 Residuen (His als HID/HIE/HIP): Atomzahl = Ace + X + NMe nach ff14SB, ganzzahlige
    Ladung wie bei pH 7 erwartet (1e-6), Cα des Residuums gefunden, GBn2-Parameter vorhanden,
    L-Chiralität am Cα (signiertes Volumen > 0, alle außer Gly) und beide Peptidbindungen trans
    (|ω| > 150°; ohne explizites Cβ entstand D-Pro mit cis-Ace–Pro), Startgeometrie ohne
    Überlappung (Schweratome mit Graphabstand ≥ 3 weiter als 0.25 nm), Aufbau reproduzierbar
    (bitgleiche Positionen). ``check_geometry`` weist D-Form und cis ab."""
    pytest.importorskip("pdbfixer")
    import residue_pmf as rp

    assert set(N_ATOMS) == set(rp.RESIDUES)
    for res in rp.RESIDUES:
        spec, ca, names = rp.build_peptide(res)
        assert spec.n_atoms == 12 + N_ATOMS[res], res
        assert abs(float(np.sum(spec.charges)) - CHARGE.get(res, 0)) < 1e-6, res
        assert names[ca][1] == "CA" and names[ca][0] in (res, "HIS"), (res, names[ca])
        assert spec.gb_model == "gbn2" and spec.gb_radius is not None
        near = np.eye(spec.n_atoms, dtype=bool)
        ex = np.asarray(spec.excluded).reshape(-1, 2)  # AMBER: 1-2 und 1-3 ausgeschlossen
        near[ex[:, 0], ex[:, 1]] = near[ex[:, 1], ex[:, 0]] = True
        heavy = np.array([not n[1].startswith("H") for n in names])
        d = np.linalg.norm(spec.positions[:, None] - spec.positions[None], axis=-1)
        far = ~near & heavy[:, None] & heavy[None, :]
        assert d[far].min() > 0.25, (res, d[far].min())
        idx = {
            (0 if r == "ACE" else 2 if r == "NME" else 1, a): i for i, (r, a) in enumerate(names)
        }
        x = spec.positions
        quads = (((0, "CH3"), (0, "C"), (1, "N"), (1, "CA")),
                 ((1, "CA"), (1, "C"), (2, "N"), (2, "C")))  # fmt: skip
        om = [rp._dihedral(*(x[idx[k]] for k in q)) for q in quads]
        assert min(abs(o) for o in om) > 150.0, (res, om)
        if res != "GLY":
            n_, ca_, c_, cb_ = (x[idx[1, a]] for a in ("N", "CA", "C", "CB"))
            assert np.cross(n_ - ca_, c_ - ca_) @ (cb_ - ca_) > 0, res
            mirror = x * np.array([1.0, 1.0, -1.0])  # Spiegelbild: D-Form
            with pytest.raises(ValueError):
                rp.check_geometry(mirror, names, res)
    spec2, _, _ = rp.build_peptide("PHE")  # pdbfixer mit festem Seed: reproduzierbar
    np.testing.assert_array_equal(rp.build_peptide("PHE")[0].positions, spec2.positions)
    with pytest.raises(ValueError):
        rp.build_peptide("XYZ")
    with pytest.raises(ValueError):
        rp.build_peptide("GLY", positions=np.zeros((5, 3)))


@pytest.mark.slow
def test_oq29_analysis_exact(tmp_path):
    """``analyse`` gegen eine bekannte PMF: W(z) = 9-3-Wand (Tiefe ≈ 14 kJ/mol, z⁻³-Schwanz wie
    beim Peptid), Samples je Fenster exakt aus e^{−β(W + U_i)} (inverse CDF), Fenster wie im
    Skript (0.20–3.00 nm), 8 Starts × 4000 Samples. K (einschließlich Schwanzanbindung und
    analytischem Rest bis ∞), Tiefe und z_min innerhalb 4σ des Mittels über die Starts von den
    exakten Werten (8 Starts, t₇: P(|t| > 4) ≈ 0.005 je Größe); relative Unsicherheit
    σ(K)/K < 0.15 (gemessen 0.073, Schranke = 2 × gemessen; bei 7 Freiheitsgraden
    P(s > 2.05 σ) ≈ 1e-4 nach χ²₇; K reagiert exponentiell, σ(K)/K ≈ β σ(ΔW)). Die Bin-Mitte des
    Minimums weicht um höchstens eine halbe Binbreite (5 pm) ab, als Toleranz für z_min
    zusätzlich zugelassen. Erste/zweite Hälfte in ``result.json``; ein Profil mit Lücke über dem
    Minimum wird abgewiesen."""
    import analyse_pmf as ap
    import residue_pmf as rp

    temp = 300.0
    kt = units.KB * temp
    c, sigma = 13.0, 0.4
    grid = np.linspace(0.05, 3.6, 142001)
    s3 = (sigma / grid) ** 3
    v = c * (2.0 / 15.0 * s3**3 - s3)
    zz = np.linspace(1e-4, 200.0, 4_000_001)
    s3z = (sigma / zz) ** 3
    k_exact = float(
        np.trapezoid(np.exp(-np.minimum(c * (2 / 15 * s3z**3 - s3z), 700) / kt) - 1, zz)
    )
    i = np.argmin(v)
    depth_exact, zmin_exact = -float(v[i]), float(grid[i])
    centers, k = rp.CENTERS, rp.K_UMBRELLA
    n_starts, n = 8, 4000
    rng = np.random.default_rng(2929)
    z = np.empty((n_starts * len(centers), n), np.float32)
    for s in range(n_starts):
        for j, zc in enumerate(centers):
            u = v + 0.5 * k * (grid - zc) ** 2
            p = np.exp(-(u - u.min()) / kt)
            cdf = np.cumsum(p)
            cdf /= cdf[-1]
            z[s * len(centers) + j] = np.interp(rng.uniform(size=n), cdf, grid)
    np.savez(tmp_path / "series.npz", z=z, centers=centers, n_starts=n_starts, k=k, frame_ps=1.0,
             temperature_k=temp)  # fmt: skip
    meta = {"residue": "TEST", "lam_atom": 1.0, "solvent": "exact"}
    (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    r = ap.analyse(tmp_path, skip_ns=0.0)
    print(f"K {r['K_nm']:.4f} ± {r['K_nm_sem']:.4f} (exakt {k_exact:.4f}); Tiefe "
          f"{r['depth_kj']:.3f} ± {r['depth_kj_sem']:.3f} ({depth_exact:.3f}); z_min "
          f"{r['z_min_nm']:.4f} ± {r['z_min_nm_sem']:.4f} ({zmin_exact:.4f})")  # fmt: skip
    assert abs(r["K_nm"] - k_exact) < 4.0 * r["K_nm_sem"]
    assert r["K_nm_sem"] < 0.15 * r["K_nm"]
    assert abs(r["depth_kj"] - depth_exact) < 4.0 * r["depth_kj_sem"]
    assert abs(r["z_min_nm"] - zmin_exact) < 4.0 * r["z_min_nm_sem"] + 0.5 * ap.BIN_NM
    assert (tmp_path / "pmf.npz").exists() and (tmp_path / "result.json").exists()
    assert len(r["K_nm_halves"]) == 2 and r["z_min_nm_sem"] >= ap.BIN_NM / np.sqrt(12.0)
    with pytest.raises(ValueError):
        ap.tail_fit(np.array([2.3, 2.4]), np.array([0.0, 0.0]), 2.2, 2.9)
    mid = np.arange(0.005, 3.0, 0.01)
    w = np.where(mid > 0.3, -1.0 / mid**3, np.nan)
    w[(mid > 1.0) & (mid < 1.1)] = np.nan  # Lücke über dem Minimum
    with pytest.raises(ValueError):
        ap.profile_quantities(mid, w, temp)


@pytest.mark.gpu
@pytest.mark.reference
def test_oq29_run_resume(tmp_path):
    """Kurzer Lauf Ace-Gly-NMe (4 Fenster × 2 Starts, λ = 0.3): Fortsetzen über den Checkpoint
    (0.02 ns, dann bis 0.04 ns) liefert bitgleich dieselbe Zeitreihe (Cα und Schwerpunkt) wie der
    Lauf in einem Zug; Statuswort 0, z endlich und im Mittel nahe der Fenstermitte für die oberen
    Fenster, wo die Wand nicht sperrt (≤ 0.15 nm ≈ 4 σ_z eines Einzelframes, σ_z = 0.035 nm; das
    Mittel über 40 korrelierte Frames streut weniger). Schwerpunkt höchstens 0.5 nm vom Cα
    (Ace-Gly-NMe ≈ 0.3 nm Radius). Fortsetzen mit anderen Parametern und ein zweiter Prozess
    (Sperrdatei) werden abgewiesen."""
    pytest.importorskip("pdbfixer")
    import residue_pmf as rp

    centers = np.array([0.5, 1.0, 1.5, 2.0])
    kw = {"n_starts": 2, "centers": centers, "chunk_frames": 5, "log": lambda *a, **k: None}
    rp.run("GLY", 0.3, tmp_path / "a", 0.02, **kw)
    da = rp.run("GLY", 0.3, tmp_path / "a", 0.04, **kw)
    db = rp.run("GLY", 0.3, tmp_path / "b", 0.04, **kw)
    za, zb = (np.load(d / "series.npz")["z"] for d in (da, db))
    ca_com, cb_com = (np.load(d / "series.npz")["z_com"] for d in (da, db))
    assert za.shape == (8, 40) and ca_com.shape == (8, 40)
    np.testing.assert_array_equal(za, zb)
    np.testing.assert_array_equal(ca_com, cb_com)
    assert np.all(np.abs(ca_com - za) < 0.5)
    assert not (da / "lock").exists()
    with pytest.raises(RuntimeError):
        rp.run("GLY", 0.3, tmp_path / "a", 0.06, **{**kw, "seed": 7})
    (da / "lock").write_text("1")
    with pytest.raises(RuntimeError):
        rp.run("GLY", 0.3, tmp_path / "a", 0.06, **kw)
    assert np.isfinite(za).all()
    upper = np.tile(centers, 2) >= 1.0
    assert np.all(np.abs(za[upper].mean(axis=1) - np.tile(centers, 2)[upper]) < 0.15)
    meta = json.loads((da / "meta.json").read_text(encoding="utf-8"))
    assert meta["residue"] == "GLY" and meta["n_atoms"] == 19 and meta["solvent"] == "gb-gbn2"
