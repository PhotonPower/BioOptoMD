"""Tests der rein repulsiven Wand `9-3-wca` (ADR 0013, MCH-Backfill nach OQ-07 Punkt 4).

V = C[(2/15)s⁹ − s³ + (2/3)√(5/2)] für ζ < ζ* = (2/5)^(1/6) σ, sonst 0 (s = σ/ζ); F stetig bei ζ*.
Die NumPy-Referenz steht in tests/reference/surface_ref.py; GPU-Tests brauchen CUDA.
"""

import numpy as np
import pytest
from surface_ref import WCA_CUT, WCA_FORM, wall, wall_energy_force, wall_minimum

from biooptomd import surface

C, SIGMA = 1.7, 0.32


def test_wca_reference_properties():
    """V ≥ 0, V(ζ*) = 0 = F(ζ*), V = 9-3 + Konstante innen, 0 außen; F = −dV/dζ (FD, rel. < 1e-4)."""
    zc = WCA_CUT * SIGMA
    assert wall_minimum(WCA_FORM, C, SIGMA) == (zc, 0.0)
    z = np.linspace(0.4 * SIGMA, 3.0 * SIGMA, 2000)
    e, f = wall_energy_force(z, WCA_FORM, C, SIGMA)
    e93, f93 = wall_energy_force(z, "9-3", C, SIGMA)
    inside = z < zc
    assert (e >= 0).all() and (f[inside] > 0).all()
    assert (e[~inside] == 0).all() and (f[~inside] == 0).all()
    np.testing.assert_allclose(f[inside], f93[inside], rtol=1e-12)
    # Verschiebung = −V_9-3(ζ*) (Tiefe des 9-3-Minimums, ADR 0007)
    shift = e[inside] - e93[inside]
    np.testing.assert_allclose(shift, np.sqrt(10.0) / 3.0 * C, rtol=1e-12)
    # Stetigkeit bei ζ*
    ev, fv = wall_energy_force(np.array([zc * (1 - 1e-9), zc]), WCA_FORM, C, SIGMA)
    assert ev[0] == pytest.approx(0.0, abs=1e-6) and fv[0] == pytest.approx(0.0, abs=1e-4)
    h = 1e-6
    f_fd = -(
        wall_energy_force(z + h, WCA_FORM, C, SIGMA)[0]
        - wall_energy_force(z - h, WCA_FORM, C, SIGMA)[0]
    ) / (2 * h)
    big = (np.abs(f) > 1e-3 * np.abs(f).max()) & (np.abs(z - zc) > 2 * h)
    assert (np.abs(f_fd - f)[big] / np.abs(f[big])).max() < 1e-4


def test_mch_wall_table():
    """`mch`-Material: Form 9-3-wca, Zeile 0 (Anker/Padding) ohne Wand, C > 0 sonst."""
    lj = (np.array([0.34, 0.25]), np.array([0.36, 0.06]))
    t = surface.wall_table("mch", lj, np.array([1.0, 1.0]))
    assert t["form"] == "9-3-wca"
    assert (t["prefactor"][0] == 0).all() and (t["prefactor"][1] > 0).all()
    mat = surface.MATERIALS["mch"]
    sig = 0.5 * (0.34 + mat.sigma_nm)
    c = 2.0 * np.pi / 3.0 * mat.density * np.sqrt(0.36 * mat.epsilon_kj_mol) * sig**3
    assert t["prefactor"][1, 0] == pytest.approx(c, rel=1e-6)


@pytest.mark.gpu
def test_wca_wall_gpu_vs_numpy():
    """GPU-Kernel `9-3-wca` gegen NumPy (Kraft rel. < 1e-4, Energie rel. < 1e-5) mit z0 ≠ 0;
    außerhalb von ζ* exakt 0, kein Clamp-Ereignis."""
    _core = pytest.importorskip("biooptomd._core")
    term = {name: 1 + j for j, name in enumerate(_core.ENERGY_TERMS)}
    z0, n = 0.9, 300
    zeta = np.linspace(0.5 * SIGMA, 3.0 * SIGMA, n)
    ctx = _core.SimulationContext(1, n)
    ctx.set_box(np.full((1, 2), 5.0, np.float32))
    ctx.set_masses(np.full((1, n), 20.0, np.float32))
    ctx.set_temperatures(np.full(1, 300.0, np.float32))
    xyz = np.zeros((1, n, 3), np.float32)
    xyz[0, :, 0] = np.linspace(0.0, 5.0, n, endpoint=False)
    xyz[0, :, 2] = z0 + zeta
    ctx.set_positions(xyz)
    ctx.set_types(np.broadcast_to(np.int32([0, 1]), (1, n, 2)).copy())
    surf = ctx.add_planar_surface(
        np.array([0.0, C], np.float32), np.array([0.0, SIGMA], np.float32), form=WCA_FORM, z0=z0
    )
    ctx.compute_forces()
    zf = xyz[0, :, 2].astype(np.float64)
    e_ref, f_ref, clamped = wall(
        zf, WCA_FORM, float(np.float32(C)), float(np.float32(SIGMA)), z0=float(np.float32(z0))
    )
    assert not clamped.any() and surf.clamp_count() == 0
    f_gpu = ctx.forces()[0, :n, 2].astype(np.float64)
    np.testing.assert_allclose(f_gpu, f_ref, rtol=1e-4, atol=1e-5 * np.abs(f_ref).max())
    assert (f_gpu[zeta > 1.001 * WCA_CUT * SIGMA] == 0.0).all()
    e_gpu = ctx.energies()[0, term["surface"]]
    assert abs(e_gpu - e_ref.sum()) < 1e-5 * np.abs(e_ref).sum()
