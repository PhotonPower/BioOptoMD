# ADR 0013: Rein repulsive Wand für den MCH-Backfill (`9-3-wca`)

- **Status:** Proposed
- **Datum:** 2026-12-08
- **Bezug:** OQ-07 (Punkt 4), OQ-05, ADR 0007

## Kontext
Reale Gold-Aptamersensoren tragen fast immer eine Mercaptohexanol-(MCH-)Schicht, die das Flachliegen des
Aptamers auf dem Gold verhindert (OQ-07, Punkt 4). OQ-07 schlägt dafür eine weiche, rein repulsive Wand bei
z ≈ 0,8–1,0 nm über der obersten Au-Lage vor. Die vorhandenen Formen (ADR 0007) haben alle einen
anziehenden Anteil (−s³ bzw. −s⁴): Als MCH-Ersatz würden sie das Aptamer künstlich an die Schicht binden.
Die Schicht ist hydrophil (OH-terminiert); Adsorption an ihr ist nicht das gesuchte Verhalten.

## Entscheidung
Neue Wandform `9-3-wca` im bestehenden `PlanarSurfaceForce` (WCA-Konstruktion, Weeks-Chandler-Andersen):

    V(ζ) = C [ (2/15) s⁹ − s³ + (2/3)√(5/2) ]   für ζ < ζ* = (2/5)^(1/6) σ,   sonst V = 0,   s = σ/ζ
    F(ζ) = C [ (6/5) s⁹ − 3 s³ ] / ζ             für ζ < ζ*,                   sonst F = 0

ζ* ist das Minimum der 9-3-Wand; V und F sind dort stetig (V(ζ*) = F(ζ*) = 0). C wie bei `9-3`
(Lorentz-Berthelot, Halbraumdichte). Der Clamp (ADR 0008) gilt unverändert; der Nulldurchgang der Kraft
liegt bei ζ*. Die Wand sitzt bei `z0` (frei wählbar, relativ zu `z_top` des Goldes).

Material `mch` in `biooptomd.surface.MATERIALS`: CH2-Ersatzatom (TraPPE-UA σ = 0,395 nm, ε/k_B = 46 K),
ρ ≈ 37 nm⁻³. **ASSUMPTION(OQ-07):** unkalibriert; die Eindringtiefe (Wandlage z0, Höhe der Schicht)
und Weichheit müssen gegen MCH-Schichtdicken bzw. explizite Simulationen geprüft werden.

## Alternativen
- **`9-3` mit kleinem ε:** behält den anziehenden r⁻³-Schwanz, bindet das Aptamer an die SAM.
- **Einseitiger Restraint (Flat-Bottom):** nicht vorhanden, harmonisch zweiseitig; weniger passend zu
  den Atomtypen/Wandtabellen und ohne Lorentz-Berthelot-Parameter.
- **Explizite MCH-Atome:** physikalisch genauer, zerstört das Batch-Regime (ADR 0007, „Explizite
  Wandatome“).

## Konsequenzen
- Eine weitere Wandform im Kernel (Template-Zweig, gleiche Struktur wie `9-3`); Bindings `form="9-3-wca"`.
- Zwei Wände gleichzeitig (Gold bei z0 = 0, MCH bei z0 = z_top + h) sind zwei `PlanarSurfaceForce`-Plugins mit
  getrennten Tabellen; Oberflächen-Typ 0 (Ankeratom) bleibt von beiden ausgenommen (ADR 0007 Punkt 4).
- Tests: `tests/python/test_wca_wall.py` (Stetigkeit, V ≥ 0, F = −dV/dζ, GPU vs. NumPy mit z0 ≠ 0,
  `mch`-Tabelle), `test_wall_boltzmann` für `9-3-wca` (χ² gegen Boltzmann zwischen Wand und Restraint).
- Offen: Kalibrierung von z0 und Weichheit; Sensitivität von n(z) und Aptamerhöhe gegen die Wandlage.
