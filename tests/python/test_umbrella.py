"""biooptomd.umbrella (OQ-29, Kalibrierplan Stufe 0): WHAM und Exzesslänge ohne GPU, Pipeline
Umbrella → WHAM auf der GPU an einem Einzelatom über der Goldwand gegen das analytische V_93."""

import numpy as np
import pytest

from biooptomd import units
from biooptomd.umbrella import add_umbrella_z, excess_length, wham

T = 300.0
KT = units.KB * T


def _wall93(z, c, sigma):
    s3 = (sigma / z) ** 3
    return c * (2.0 / 15.0 * s3**3 - s3)


def _bin_average(grid, v, edges):
    """−k_BT ln ⟨e^{−βV}⟩ je Bin (exakte Referenz für gebinnte PMFs)."""
    w = np.exp(-v / KT)
    out = np.empty(len(edges) - 1)
    for b in range(len(out)):
        m = (grid >= edges[b]) & (grid < edges[b + 1])
        out[b] = -KT * np.log(w[m].mean())
    return out


def _coarse(mid, w, coarse_edges):
    """Feine PMF auf grobe Bins: −k_BT ln (Mittel von e^{−βW} im Bin)."""
    out = np.empty(len(coarse_edges) - 1)
    for b in range(len(out)):
        m = (mid >= coarse_edges[b]) & (mid < coarse_edges[b + 1])
        out[b] = -KT * np.log(np.mean(np.exp(-w[m] / KT)))
    return out


def test_excess_length():
    """K = ∫ (e^{−βW} − 1) dz für W = −ε e^{−z/ℓ}: ℓ (Ei(βε) − γ − ln βε) (Trapezregel auf feinem
    Gitter, rel. 1e-6); eine Verschiebung der PMF um d nach außen mit hartem Kern darunter senkt K
    um d (bis auf den Trapezfehler am Sprung des harten Kerns, ≈ h e^{βε}/2 bei Gitterweite h,
    geprüft < h e^{βε}); NaN, falsche Länge und fallendes z werden abgewiesen."""
    from scipy.special import expi

    eps, ell = 8.0, 0.1
    z = np.linspace(0.0, 4.0, 400001)
    w = -eps * np.exp(-z / ell)
    b = eps / KT
    k_exact = ell * (expi(b) - np.euler_gamma - np.log(b))
    assert excess_length(z, w, T) == pytest.approx(k_exact, rel=1e-6)
    d = 0.3
    w_shift = np.where(z < d, 1e4, -eps * np.exp(-(z - d) / ell))
    h = z[1] - z[0]
    assert abs(excess_length(z, w_shift, T) - (k_exact - d)) < h * np.exp(b)
    with pytest.raises(ValueError):
        excess_length(z, np.where(z > 1.0, np.nan, w), T)
    with pytest.raises(ValueError):
        excess_length(z[:-1], w, T)
    with pytest.raises(ValueError):
        excess_length(z[::-1], w, T)


def test_wham_exact_samples():
    """WHAM gegen eine bekannte PMF (9-3-Wand, Tiefe ≈ 10 kJ/mol): Samples je Fenster exakt aus
    e^{−β(W + U_i)} gezogen (inverse CDF), 21 Fenster (k = 2000 kJ/mol/nm²) mit ungleichen
    Sample-Zahlen (8000/32000 abwechselnd, prüft die Gewichtung mit n_i), 16 unabhängige
    Wiederholungen. Je grobem Bin (0.05 nm) weicht die über die Wiederholungen gemittelte PMF
    (feine Bins 2.5 pm, Bias-Diskretisierung ≤ 7e-3 kJ/mol an der Wand, sonst ≤ 4e-4 ≪ Statistik)
    um weniger als 4σ des Mittels von der exakten Bin-PMF ab (σ aus der Streuung der
    Wiederholungen, zusätzlich σ < 0.05 kJ/mol); Konstante frei. Die erste Wiederholung läuft mit
    Samples als 2D-Array (gleich lange Fenster). Fehlerpfade: Fenster ohne Samples, NaN-Samples,
    nicht überlappende Fenster, ``add_umbrella_z`` mit falschen Formen."""
    c, sigma = 9.5, 0.3
    grid = np.linspace(0.15, 1.6, 600001)
    v = _wall93(grid, c, sigma)
    centers = np.linspace(0.22, 1.02, 21)
    k = 2000.0
    edges = np.arange(0.18, 1.12 + 1e-9, 0.0025)
    coarse = np.arange(0.21, 1.11 + 1e-9, 0.05)  # unter 0.21 nm W > 10 kJ/mol, kaum Samples
    exact = _bin_average(grid, v, coarse)
    rng = np.random.default_rng(29)
    reps = []
    for rep in range(16):
        samples = []
        for i, zc in enumerate(centers):
            p = np.exp(-(v + 0.5 * k * (grid - zc) ** 2 - v.min()) / KT)
            cdf = np.cumsum(p)
            cdf /= cdf[-1]
            n = 20000 if rep == 0 else 8000 + 24000 * (i % 2)
            samples.append(np.interp(rng.uniform(size=n), cdf, grid))
        mid, w, counts, f = wham(np.array(samples) if rep == 0 else samples, centers, k, T, edges)
        assert np.isfinite(f).all()
        valid = counts > 0
        assert valid[(mid > coarse[0]) & (mid < coarse[-1])].all()
        wc = _coarse(mid[valid], w[valid], coarse)
        reps.append(wc - exact - np.mean(wc - exact))
    reps = np.array(reps)
    mean = reps.mean(axis=0)
    sem = reps.std(axis=0, ddof=1) / np.sqrt(len(reps))
    print(f"max |Δ|/σ = {np.max(np.abs(mean) / sem):.2f}, max σ {sem.max():.3f} kJ/mol")
    assert np.all(np.abs(mean) < 4.0 * sem)
    assert sem.max() < 0.05
    with pytest.raises(ValueError):
        wham([np.array([5.0])] + samples[1:], centers, k, T, edges)
    with pytest.raises(ValueError):
        wham([np.array([np.nan])] + samples[1:], centers, k, T, edges)
    with pytest.raises(ValueError):  # zwei getrennte Gruppen von Fenstern
        wham([np.full(10, 0.3), np.full(10, 0.31), np.full(10, 0.9)], [0.3, 0.31, 0.9], k, T,
             edges)  # fmt: skip

    class _Ctx:
        n_replicas = 2

    for groups, zcs in (([0], [0.5]), ([[0]], [0.5, 0.6]), ([[0], []], [0.5, 0.6])):
        with pytest.raises(ValueError):
            add_umbrella_z(_Ctx(), groups, zcs, k)


@pytest.mark.gpu
@pytest.mark.slow
def test_umbrella_pipeline_wall():
    """Pipeline Stufe 0 (OQ-29): Einzelatom (σ = 0.34 nm, ε = 0.36 kJ/mol, 12 amu) über Gold (9-3,
    INTERFACE-FF, λ = 1, Tiefe 10.1 kJ/mol), Fenster über ``add_umbrella_z`` (k = 2000 kJ/mol/nm²,
    31 Fenster 0.18–1.38 nm über z = 0) × 16 unabhängige Starts als Replicas, Langevin 300 K
    (γ = 5/ps, Δt = 2 fs), 20 ps Äquilibrierung, 1 ns Messung (``sample_umbrella`` alle 20
    Schritte). WHAM je Start; gegen das analytische V_93: (a) je grobem Bin (0.05 nm,
    0.21–1.31 nm) Abweichung des Mittels < 4σ des Mittels (σ aus den 16 Starts, Konstante frei);
    (b) Exzesslänge K über 0.21–1.3 nm innerhalb 4σ, die Konstante wie in der Produktion nur am
    Schwanz angebunden (Mittel von W − V_93 über 1.2–1.3 nm, dann auf V_93(1.3 nm) bezogen).
    Schranken für σ (Profil, K) aus der Messung × 2. Dazu: ``extension`` entspricht der
    z-Position des Atoms nach dem Schritt."""
    from biooptomd import _core, surface
    from biooptomd.umbrella import sample_umbrella

    sig_a, eps_a, mass = 0.34, 0.36, 12.0
    centers1 = np.arange(0.18, 1.38 + 1e-9, 0.04)
    n_win, n_start = len(centers1), 16
    centers = np.tile(centers1, n_start)
    n_rep = len(centers)
    k = 2000.0
    t = surface.wall_table("gold", (np.array([0.0, sig_a]), np.array([0.0, eps_a])),
                           np.array([0.0, 1.0]))  # fmt: skip
    c, sigma_iw = float(t["prefactor"][1, 1]), float(t["sigma"][1, 1])

    ctx = _core.SimulationContext(n_rep, 1)
    ctx.set_box(np.full((n_rep, 2), 5.0, np.float32))
    ctx.set_masses(np.full((n_rep, 1), mass, np.float32))
    rng = np.random.default_rng(31)
    pos = np.zeros((n_rep, 1, 3), np.float32)
    pos[:, 0, :2] = rng.uniform(0.0, 5.0, (n_rep, 2))
    pos[:, 0, 2] = np.maximum(centers, 0.26)
    ctx.set_positions(pos)
    ctx.set_types(np.broadcast_to(np.int32([1, 1]), (n_rep, 1, 2)).copy())
    ctx.set_temperatures(np.full(n_rep, T, np.float32))
    ctx.add_planar_surface(t["prefactor"], t["sigma"], form=t["form"], delta=t["delta"], z0=0.0)
    pull = add_umbrella_z(ctx, [0], centers, k)
    ctx.set_integrator(0.002, 5.0, seed=17)
    ctx.step(10000)
    ctx.step(1)
    z_now = ctx.positions_precise()[:, 0, 2].astype(np.float64)
    np.testing.assert_allclose(centers + pull.extension(), z_now, atol=1e-6)
    z = sample_umbrella(ctx, pull, centers, n_frames=25000, stride=20)
    assert ctx.status() == 0

    grid = np.linspace(0.15, 1.6, 600001)
    v = _wall93(grid, c, sigma_iw)
    edges = np.arange(0.17, 1.40 + 1e-9, 0.0025)
    coarse = np.arange(0.21, 1.31 + 1e-9, 0.05)  # unter 0.21 nm W > 5 kJ/mol über dem Minimum
    exact = _bin_average(grid, v, coarse)
    kz = np.linspace(0.21, 1.3, 2181)
    k_exact = excess_length(kz, np.interp(kz, grid, v) - np.interp(1.3, grid, v), T)
    profiles, ks = [], []
    for s in range(n_start):
        sl = slice(s * n_win, (s + 1) * n_win)
        mid, w, counts, _ = wham(z[sl], centers1, k, T, edges)
        valid = counts > 0
        assert valid[(mid > coarse[0]) & (mid < coarse[-1])].all()
        wc = _coarse(mid[valid], w[valid], coarse)
        off = np.mean(wc - exact)
        profiles.append(wc - exact - off)
        tail = valid & (mid >= 1.2) & (mid <= 1.3)
        off_k = np.mean(w[tail] - np.interp(mid[tail], grid, v))
        wk = np.interp(kz, mid[valid], w[valid] - off_k) - np.interp(1.3, grid, v)
        ks.append(excess_length(kz, wk, T))
    profiles = np.array(profiles)
    mean = profiles.mean(axis=0)
    sem = profiles.std(axis=0, ddof=1) / np.sqrt(n_start)
    ks = np.array(ks)
    k_sem = ks.std(ddof=1) / np.sqrt(n_start)
    print(f"Tiefe {v.min():.2f} kJ/mol; Profil max |Δ|/σ = {np.max(np.abs(mean) / sem):.2f} "
          f"(σ ≤ {sem.max():.3f} kJ/mol); K = {ks.mean():.3f} ± {k_sem:.3f} nm, exakt "
          f"{k_exact:.3f} nm")  # fmt: skip
    assert np.all(np.abs(mean) < 4.0 * sem)
    assert abs(ks.mean() - k_exact) < 4.0 * k_sem
    assert sem.max() < 0.045 and k_sem < 0.14  # gemessen 0.021 kJ/mol bzw. 0.067 nm
