# ADR 0014: MCH-/SAM-Rückfüllschicht als weiche Zusatzwand

- **Status:** Proposed (Vorschlag Claude, 2026-12-16; Projektinhaber hat nicht entschieden)
- **Datum:** 2026-12-16
- **Bezug:** OQ-07, OQ-20, ADR 0007 (z_top), ADR 0003 (x/y-Periodizität), PHYSICS_MODEL §4.1, ROADMAP Phase 7 Punkt 2

## Kontext
Thiol-Aptamere werden praktisch mit Mercaptohexanol (MCH) rückgefüllt. Die Schicht verdrängt unspezifisch
adsorbierte DNA-Basen vom Gold und lässt die Aptamere aufrechter stehen. Für die Löschung des Farbstoffs ist das
die zentrale Stellgröße (aufrecht = Farbstoff weit weg = weniger Löschung).

Dokumentiert ist die Schicht als „optionale SAM/MCH-Wand“ (PHYSICS_MODEL §4.2 „Thiol-Anker und SAM“, OQ-07,
ROADMAP Phase 7 Aufgabe 2). **Im Code gibt es sie nicht** (kein Treffer in `python/`, `src/`); Phase 7 wurde
ohne sie abgenommen. Das ist ein bekannter Unterschied zwischen Roadmap und Umsetzung und wird hier nachgeholt.

## Entscheidung
1. **Zusatzwand, keine expliziten MCH-Moleküle.** Rein repulsive, weiche Wand (WCA-artig) bei der Höhe
   z_MCH über z_top, Voreinstellung 0,8–1,0 nm (OQ-07), nur wirksam auf Atome, die **oberhalb des Linkers**
   liegen, d. h. alle Atome außer Anker und den Linkeratomen bis zur Kette (Auswahl über Optik-/Oberflächen-Typ,
   `s_t = 0` für Ausnahmen).
2. **Bedeckung θ_MCH als Parameter:** Wandhöhe fest, die Wandstärke (Barrierehöhe ε_MCH) skaliert mit θ_MCH
   (0 = keine Schicht, 1 = dichte Schicht). Die Beziehung ist ein Modell mit freien Parametern und wird an
   Messungen (Fluoreszenz bzw. Schichtdicke) kalibriert (OQ-20), nicht aus ihnen abgeleitet.
3. **Umsetzung ohne neuen CUDA-Kernel:** als 1D-Potential in `VoxelGridForce3D` (Gitter 2×2×n_z, periodisch in
   x/y mit Δx = L_x/2 bzw. L_y/2, `scale_by_type` je Typ). Der Kernel ist getestet, hat Fixed-Point-
   Kraftakkumulation und Statusflags. Hilfsfunktion `surface.mch_wall_potential(z0, width, height, theta)`.
   Die Box darf sich nach dem Anlegen nicht ändern (Box-Versionszähler des Plugins wird geprüft).
4. **Form (Vorschlag):** Mit r′ = z − z_s und σ_w = z_MCH − z_s gilt
   V(z) = ε_MCH · [ (σ_w/r′)¹² − 2 (σ_w/r′)⁶ + 1 ] für 0 < r′ < σ_w, sonst V = 0.
   Die Wand setzt also bei z_MCH mit V = 0 und stetiger Kraft (F = 0) ein und steigt darunter steil an
   (WCA-Form: Minimum bei r′ = σ_w, rein repulsiv). Freie Parameter: z_MCH, σ_w (Weichheit; Voreinstellung
   0,3 nm), ε_MCH. Unterhalb eines Schwellwerts r′_min wird wie bei den übrigen Wänden geklemmt
   (Kraftschranke F_max, ADR 0008). Die endgültige Form wird in Phase 10.2 gegen die Anforderungen „Energie und
   Kraft stetig, Kraft unter F_max, Fixed-Point-Bereich“ geprüft.

## Alternativen
- **Neue Wandform im `PlanarSurfaceForce`-Kernel:** sauber, aber Template-Erweiterung, Tabelle pro (Oberflächen-
  Typ, LJ-Typ) und neue Kernel-Tests; ohne Nutzen gegenüber dem Gitter. Spätere Option, wenn die Voxel-Lösung
  stört.
- **Explizite MCH-Moleküle als Atome:** realistischer, vervielfacht aber das System (Bedeckung ≈ 10¹⁴ cm⁻²
  bei Boxen von einigen nm: viele Dutzend Moleküle). Das widerspricht dem Batch-Ziel (viele kleine Systeme).
  Als Validierungsstichprobe gegen die Zusatzwand denkbar, nicht im Umfang.
- **Gar keine Schicht:** Aptamere würden am Gold liegen; das entspricht keinem realen Chip.

## Konsequenzen
- Voxel-Gitter mit 2×2 Stützstellen in x/y: Interpolation trilinear, Potential konstant in x/y, daher exakt.
- Atome in Typ 0 (Anker) und Linkertypen erhalten `s = 0`; ein Test belegt, dass sie keine Kraft erfahren.
- Der Kalibrierbedarf (OQ-20) bleibt: ohne Messung ist die Bedeckung ein Scanparameter, kein Vorhersagewert.
- Ergebnisse sind Sensitivitätsstudien über θ_MCH, z_MCH und λ (OQ-05), keine absoluten Vorhersagen.
