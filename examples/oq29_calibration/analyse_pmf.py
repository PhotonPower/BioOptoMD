"""Auswertung der Läufe von ``residue_pmf.py`` (OQ-29): PMF des Cα über z_top, Exzesslänge K,
Tiefe und Lage des Minimums je Residuum und λ_atom.

Je Start eigenes WHAM (Unsicherheit aus der Streuung der Starts, σ des Mittels); das Profil aus
allen Starts zusammen nur zur Darstellung. Die Konstante der PMF wird am Schwanz angebunden: Die
9-3-Wand fällt wie z⁻³ ab und ist bei 2–3 nm für ein ganzes Peptid noch ≈ 0.1–1 kJ/mol tief.
Fit W(z) = a + b/z³ über ``--tail`` (Default 2.2–2.9 nm), W − a ist auf den gelösten Zustand
bezogen. K = ∫₀^{z_e} (e^{−βW} − 1) dz + ∫_{z_e}^∞ (e^{−βb/z³} − 1) dz (zweiter Term numerisch
bis 50 nm, darüber analytisch −βb/(2·50²)); unterhalb des zusammenhängenden Profils um das
Minimum e^{−βW} = 0 (ausgeschlossenes Volumen, zählt −1 je nm; vereinzelt belegte Bins darunter
ebenso). Koordinate: Cα; Teilungsfläche z_top = oberste Au-Lage, 0.118 nm über dem Wandursprung
z0 = 0 (dort liegt auch die Bildebene, nicht am Wandursprung). Stufe 4 muss die CG-PMF daher als
W_CG(ζ) = V_93(ζ + z_top) + Selbstbild über ζ ≥ 0 integrieren (gleiche Bezugsebene), sonst
verschieben sich K und z_min um 0.118 nm.

Unsicherheiten: σ des Mittels über die Starts (bei 3 Starts nur 2 Freiheitsgrade, 95 % ≈ ±4.3σ);
für z_min mindestens Binbreite/√12. Zusätzlich die Werte aus erster und zweiter Hälfte der
Messzeit (Konvergenz) und die Einzelwerte je Start in ``result.json``.

Aufruf:  python examples/oq29_calibration/analyse_pmf.py runs/oq29/PHE_lam0.3 [...] --skip-ns 2
Ausgabe je Lauf: ``pmf.npz`` (Bin-Mitten, W je Start und gesamt), ``result.json``; Tabelle auf
stdout.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from biooptomd import units
from biooptomd.umbrella import excess_length, wham

BIN_NM = 0.01
HARD_CORE = 1.0e3  # kJ/mol unterhalb des ersten belegten Bins (e^{−βW} = 0)


def tail_fit(mid, w, lo, hi):
    """(a, b) aus W = a + b/z³ über [lo, hi] (kleinste Quadrate, nur belegte Bins)."""
    m = (mid >= lo) & (mid <= hi) & np.isfinite(w)
    if m.sum() < 3:
        raise ValueError(f"tail_fit: zu wenige belegte Bins in [{lo}, {hi}] nm")
    a_mat = np.column_stack([np.ones(m.sum()), mid[m] ** -3])
    (a, b), *_ = np.linalg.lstsq(a_mat, w[m], rcond=None)
    return float(a), float(b)


def profile_quantities(mid, w, temperature_k, tail=(2.2, 2.9)):
    """K [nm], Tiefe [kJ/mol], z_min [nm] und die angebundene PMF aus einem WHAM-Profil."""
    kt = units.KB * temperature_k
    a, b = tail_fit(mid, w, *tail)
    wa = w - a
    z_end = tail[1]
    valid = np.isfinite(wa) & (mid <= z_end)
    i_min = int(np.nanargmin(np.where(valid, wa, np.nan)))
    # zusammenhängender Block um das Minimum; vereinzelte Bins darunter zählen als harter Kern
    first = i_min
    while first > 0 and valid[first - 1]:
        first -= 1
    last = int(np.nonzero(valid)[0].max())
    if not valid[i_min : last + 1].all():
        raise ValueError("Lücke im Profil (leere Bins zwischen Minimum und Schwanz)")
    inside = np.zeros_like(valid)
    inside[first : last + 1] = True
    z = np.concatenate([[0.0], mid[inside], [z_end]])
    wz = np.concatenate([[HARD_CORE], wa[inside], [b / z_end**3]])
    # Bins unterhalb des ersten belegten: hartes Kern-Stück als Stufe direkt vor dem ersten Bin
    z = np.insert(z, 1, mid[first] - 1e-9)
    wz = np.insert(wz, 1, HARD_CORE)
    k_ex = excess_length(z, wz, temperature_k)
    zt = np.linspace(z_end, 50.0, 200001)
    k_ex += excess_length(zt, b / zt**3, temperature_k) - b / kt / (2.0 * zt[-1] ** 2)
    i = i_min
    return {"K_nm": k_ex, "depth_kj": float(-wa[i]), "z_min_nm": float(mid[i]),
            "tail_a_kj": a, "tail_b_kj_nm3": b, "kT_kj": kt}, wa  # fmt: skip


def analyse(run_dir: Path, skip_ns: float = 2.0, tail=(2.2, 2.9)):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    with np.load(run_dir / "series.npz") as f:
        z, centers, n_starts = f["z"].astype(np.float64), f["centers"], int(f["n_starts"])
        frame_ps, k, temp = float(f["frame_ps"]), float(f["k"]), float(f["temperature_k"])
    skip = round(skip_ns * 1000 / frame_ps)
    if z.shape[1] <= skip:
        raise ValueError(f"{run_dir}: nur {z.shape[1] * frame_ps / 1000:.2f} ns, skip {skip_ns} ns")
    z = z[:, skip:]
    n_win = len(centers)
    edges = np.arange(0.0, centers[-1] + 0.2 + 1e-9, BIN_NM)
    per_start, profiles = [], []
    for s in range(n_starts):
        mid, w, _, _ = wham(z[s * n_win : (s + 1) * n_win], centers, k, temp, edges)
        q, wa = profile_quantities(mid, w, temp, tail)
        per_start.append(q)
        profiles.append(wa)
    halves = []
    for part in np.array_split(np.arange(z.shape[1]), 2):
        zh = z[:, part]
        mid_h, w_h, _, _ = wham([zh[r::n_win].ravel() for r in range(n_win)], centers, k, temp,
                                edges)  # fmt: skip
        halves.append(profile_quantities(mid_h, w_h, temp, tail)[0])
    mid, w_all, counts, _ = wham([z[r::n_win].ravel() for r in range(n_win)], centers, k, temp,
                                 edges)  # fmt: skip
    q_all, wa_all = profile_quantities(mid, w_all, temp, tail)
    res = {"residue": meta["residue"], "lam_atom": meta["lam_atom"], "solvent": meta["solvent"],
           "ns_used": z.shape[1] * frame_ps / 1000, "n_starts": n_starts, "all": q_all}  # fmt: skip
    for key in ("K_nm", "depth_kj", "z_min_nm"):
        v = np.array([q[key] for q in per_start])
        res[key] = float(v.mean())
        res[key + "_sem"] = float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
        res[key + "_halves"] = [h[key] for h in halves]
    res["z_min_nm_sem"] = max(res["z_min_nm_sem"], BIN_NM / np.sqrt(12.0))
    res["per_start"] = per_start
    np.savez(run_dir / "pmf.npz", mid=mid, w_starts=np.array(profiles), w_all=wa_all, counts=counts)
    (run_dir / "result.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", type=Path, nargs="+", help="Verzeichnisse <RES>_lam<λ>")
    p.add_argument("--skip-ns", type=float, default=2.0, help="Äquilibrierung je Replica [ns]")
    p.add_argument("--tail", type=float, nargs=2, default=(2.2, 2.9))
    args = p.parse_args(argv)
    print(f"{'Lauf':<22s} {'ns':>5s} {'n':>2s} {'Tiefe kJ/mol':>16s} {'z_min nm':>14s} "
          f"{'K nm':>16s}  K je Hälfte")  # fmt: skip
    failed = 0
    for d in args.runs:
        try:
            r = analyse(d, args.skip_ns, tuple(args.tail))
        except (OSError, ValueError, KeyError) as e:
            print(f"{d.name:<22s} übersprungen: {e}")
            failed += 1
            continue
        kh = ", ".join(f"{v:.3f}" for v in r["K_nm_halves"])
        print(f"{d.name:<22s} {r['ns_used']:5.1f} {r['n_starts']:2d} {r['depth_kj']:8.2f} ± "
              f"{r['depth_kj_sem']:5.2f} {r['z_min_nm']:6.3f} ± {r['z_min_nm_sem']:5.3f} "
              f"{r['K_nm']:8.3f} ± {r['K_nm_sem']:5.3f}  {kh}")  # fmt: skip
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
