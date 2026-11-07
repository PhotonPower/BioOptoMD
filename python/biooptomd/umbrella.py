"""Umbrella-Sampling über den Schwerpunkt in z und WHAM (OQ-29, Kalibrierplan Stufe 0).

- :func:`add_umbrella_z`: je Replica ein harmonisches Fenster ½ k (Z_G − z_c)² auf die z-Komponente
  des Schwerpunkts einer Atomgruppe (``add_com_pulling`` mit Geschwindigkeit 0, Richtung +z).
- :func:`sample_umbrella`: Zeitreihe Z_G je Replica aus der Auslenkung des Restraints
  (``extension``), ohne Positionen herunterzuladen.
- :func:`wham`: PMF W(z) aus den Fenstern (binned WHAM nach Kumar et al., J. Comput. Chem. 13, 1011
  (1992), Iteration nach Roux, Comput. Phys. Commun. 91, 275 (1995)).
- :func:`excess_length`: Gibbs-Exzesslänge K = ∫ (e^{−βW} − 1) dz eines Wand-PMF, ohne
  Standardzustand (Kalibriergröße der CG-Wand, OQ-29). K bezieht sich auf die untere Grenze als
  Teilungsfläche: Liegt die Koordinate um d weiter außen (z. B. Schwerpunkt statt Cα), sinkt K um
  d; wird die Untergrenze um d angehoben, steigt K um d. Vernachlässigbar nur für K ≫ d.

Einheiten: nm, ps, kJ/mol, K.
"""

from __future__ import annotations

import numpy as np

from . import units


def add_umbrella_z(ctx, groups, z_centers, k):
    """Harmonische Fenster in z: U_r = ½ k_r (Z_G,r − z_c,r)², Z_G = Schwerpunkt der Gruppe.

    Args:
        ctx: ``SimulationContext`` mit gesetzten Massen.
        groups: Atomindizes der Gruppe, eine Liste je Replica oder eine Liste für alle.
        z_centers: z_c [nm] je Replica (n_replicas,); auf der GPU float32 (siehe :func:`centers32`).
        k: Federkonstante [kJ/mol/nm²], Skalar oder (n_replicas,).

    Returns:
        ``HarmonicRestraintPullingForce`` (``extension()`` = Z_G − z_c [nm] aus dem letzten
        compute).
    """
    n_rep = ctx.n_replicas
    zc = centers32(z_centers)
    if zc.shape != (n_rep,):
        raise ValueError("add_umbrella_z: z_centers (n_replicas,)")
    if len(groups) and np.ndim(groups[0]) == 0:  # eine Gruppe für alle Replicas
        groups = [groups] * n_rep
    if len(groups) != n_rep or any(len(g) == 0 for g in groups):
        raise ValueError("add_umbrella_z: je Replica eine nichtleere Gruppe")
    offsets = np.concatenate([[0], np.cumsum([len(g) for g in groups])]).astype(np.int32)
    atoms = np.concatenate([np.asarray(g, np.int32) for g in groups])
    r0 = np.zeros((n_rep, 3), np.float32)
    r0[:, 2] = zc
    direction = np.tile(np.float32([0.0, 0.0, 1.0]), (n_rep, 1))
    kk = np.broadcast_to(np.asarray(k, np.float32), (n_rep,)).copy()
    return ctx.add_com_pulling(offsets, atoms, r0, direction, np.zeros(n_rep, np.float32), kk)


def centers32(z_centers):
    """Fenstermitten wie auf der GPU (float32), als float64 für Rekonstruktion und WHAM."""
    return np.asarray(z_centers, np.float32).reshape(-1).astype(np.float64)


def sample_umbrella(ctx, pull, z_centers, n_frames: int, stride: int):
    """Läuft n_frames × stride Schritte und liefert Z_G [nm] (n_replicas, n_frames) je Frame.

    ``extension`` stammt aus der Kraftauswertung am Ende von ``step`` (also zur aktuellen
    Position); jeder Frame lädt sie herunter und synchronisiert, stride daher ≫ 1 und etwa in der
    Größe der Korrelationszeit von Z_G wählen.
    """
    zc = centers32(z_centers)
    out = np.empty((len(zc), n_frames))
    for f in range(n_frames):
        ctx.step(stride)
        out[:, f] = zc + pull.extension()
    return out


def wham(samples, z_centers, k, temperature_k: float, edges, *, tol: float = 1e-10,
         max_iter: int = 100000):  # fmt: skip
    """PMF aus Umbrella-Fenstern (binned WHAM, Bias an den Bin-Mitten).

    Args:
        samples: Z je Fenster, Liste von Arrays oder (n_windows, n_samples) [nm].
        z_centers: Fenstermitten [nm] (n_windows,); k: [kJ/mol/nm²], Skalar oder (n_windows,).
        temperature_k: T [K]. edges: Bin-Grenzen [nm] (n_bins + 1,); Samples außerhalb fallen weg.
        tol: Konvergenz der freien Energien f_i [kJ/mol] (max. Änderung je Iteration).

    Returns:
        (Bin-Mitten [nm], W [kJ/mol] mit min W = 0 und NaN in leeren Bins, Counts je Bin,
        f_i [kJ/mol] je Fenster).

    Fehler: Der Bias an der Bin-Mitte statt am Sample erzeugt je Bin einen Fehler
    ≈ (Δz²/24) |k − β U_i'² − 2 β U_i' W'|; Δz ≪ min(sqrt(k_BT/k), k_BT/|W'|) wählen (an steilen
    Wänden dominiert der Kreuzterm). Fenster, die über belegte Bins nicht zusammenhängen, machen
    die f_i unbestimmt und werden abgewiesen, ebenso NaN/inf-Samples.
    """
    beta = 1.0 / (units.KB * temperature_k)
    zc = centers32(z_centers)
    kk = np.broadcast_to(np.asarray(k, np.float64), zc.shape)
    edges = np.asarray(edges, np.float64)
    mid = 0.5 * (edges[1:] + edges[:-1])
    samples = [np.asarray(s, np.float64) for s in samples]
    if not all(np.isfinite(s).all() for s in samples):
        raise ValueError("wham: Samples enthalten NaN/inf")
    counts_i = np.array([np.histogram(s, edges)[0] for s in samples], np.float64)
    if counts_i.shape[0] != len(zc):
        raise ValueError("wham: samples und z_centers passen nicht zusammen")
    n_i = counts_i.sum(axis=1)
    if np.any(n_i == 0):
        raise ValueError("wham: Fenster ohne Samples im Bereich der Bins")
    _check_overlap(counts_i > 0)
    counts = counts_i.sum(axis=0)
    bias = 0.5 * kk[:, None] * (mid[None, :] - zc[:, None]) ** 2  # (n_windows, n_bins)
    occ = counts > 0
    f = np.zeros(len(zc))
    for _ in range(max_iter):
        # P(b) ∝ N(b) / Σ_i n_i exp(β(f_i − U_i(b))), in log-Form gegen Über-/Unterlauf
        log_den = _logsumexp(np.log(n_i)[:, None] + beta * (f[:, None] - bias[:, occ]), axis=0)
        log_p = np.log(counts[occ]) - log_den
        f_new = -_logsumexp(log_p[None, :] - beta * bias[:, occ], axis=1) / beta
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < tol:
            f = f_new
            break
        f = f_new
    else:
        raise RuntimeError("wham: keine Konvergenz")
    w = np.full(len(mid), np.nan)
    w[occ] = -log_p / beta
    w -= np.nanmin(w)
    return mid, w, counts, f


def _check_overlap(occ_i):
    """Fenster i, j hängen zusammen, wenn sie einen Bin teilen; der Graph muss zusammenhängen."""
    link = (occ_i.astype(np.int64) @ occ_i.T.astype(np.int64)) > 0
    seen = np.zeros(len(occ_i), bool)
    seen[0] = True
    while True:
        new = link[seen].any(axis=0) & ~seen
        if not new.any():
            break
        seen |= new
    if not seen.all():
        raise ValueError("wham: Fenster überlappen nicht (f_i unbestimmt)")


def _logsumexp(a, axis):
    m = np.max(a, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis)


def excess_length(z, w, temperature_k: float):
    """Gibbs-Exzesslänge K = ∫ (e^{−βW(z)} − 1) dz [nm] (Trapezregel) eines Wand-PMF.

    W [kJ/mol] auf dem Gitter z [nm] muss am oberen Ende auf 0 abgeklungen sein (Bezug: gelöster
    Zustand) und am unteren Ende so groß, dass e^{−βW} dort vernachlässigbar ist. Der Bereich ab
    z[0] mit W ≫ k_BT zählt mit −1 je nm (ausgeschlossenes Volumen): K hängt daher von der
    Teilungsfläche z[0] ab: Liegt die Koordinate um d weiter außen (W'(z) = W(z − d), harter Kern
    darunter), sinkt K um d; wird z[0] um d angehoben, steigt K um d. Vergleiche daher nur mit
    derselben Grenze (z. B. z_top = Ursprung der CG-Wand) und derselben Koordinate. NaN-Werte
    (leere Bins) sind nicht erlaubt; z muss streng steigen.

    Returns:
        K [nm].
    """
    z = np.asarray(z, np.float64)
    w = np.asarray(w, np.float64)
    if z.ndim != 1 or z.shape != w.shape or np.any(np.diff(z) <= 0):
        raise ValueError("excess_length: z streng steigend und gleich lang wie W")
    if not np.isfinite(w).all():
        raise ValueError("excess_length: W enthält NaN/inf")
    y = np.exp(-w / (units.KB * temperature_k)) - 1.0
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(z)))
