# Beispiele

## `aptamer_on_graphene/`
Oberflächenfixiertes Aptamer auf Graphen (ROADMAP Phase 7): Builder aus einem AMBER-Kraftfeld
(OpenMM), Graphen-Wand (10-4, ADR 0007), Anker (OQ-07), 8 Replicas bei 300–340 K mit HMR und
H-Constraints (Δt = 4 fs), Observer (Dipol, FRET, n(z), Energie), Auswertung mit `biooptomd.analysis`.

```bash
python examples/aptamer_on_graphene/aptamer_on_graphene.py --steps 250000 --out run1
```

Ausgabe in `run1/`: DCD je Replica (10 ps je Frame), `n_of_z.csv`, `checkpoint.npz`; auf der Konsole
FRET-Effizienz (dynamisch/statisch), ⟨R_DA⟩ und ⟨d⟩ je Replica.

Platzhalter (siehe Kopf des Skripts und `docs/OPEN_QUESTIONS.md`): DNA-Strang aus 1BNA statt eines
Aptamers mit Fluorophor (OQ-03), O5'-Anker statt Linker (OQ-07), unkalibrierte Optik- und
Wandparameter (OQ-01/02/05). Die Zahlen sind daher nur qualitativ. Die Optikparameter sind
inzwischen an dn/dc kalibriert (Phase 10.0).

## `aptamer_spr_gold/`
Aptamerschicht über Gold im Kretschmann-Aufbau mit selbstkonsistenter Optik (ROADMAP Phase 10.4,
ADR 0016): derselbe Strang über einer Gold-Wand mit Bildladungen und Anker, 4 Replicas bei 300 K,
`biooptomd.coupling.SelfConsistentOptics` mit dem TMM-Referenzsolver (BK7 | Au 50 nm | ⟨ε⟩(z) |
Wasser, p, 72.6°, 633 nm).

```bash
python examples/aptamer_spr_gold/aptamer_spr_gold.py --iterations 10 --out spr_run
```

Ausgabe: Verlauf je Iteration (Δε, ΔW, Rauschen, Selbstfeld), `profiles.npz` (ε(z), W(z), W₀(z)),
`history.json`, Checkpoints je Iteration; auf der Konsole R mit und ohne Schicht (Sensorsignal δR).
Referenzlauf (2026-11-06, RTX 3090, 1 m 33 s, ε-Gitter damals bis 8 nm): δR ≈ −4.0e-3; ΔW sinkt in 10 Iterationen von 1.1e-2
auf 1.7e-3. Δε ist anfangs vor allem die Relaxation des Strangs zum Gold (bei 1 MW/cm² ist die
optische Kraft klein), dabei wächst der Selbstfeldanteil auf ≈ 17 % (Warnung OQ-24). Für Produktion
länger äquilibrieren, bevor die Iteration beginnt.

## `igg_on_gold/`
CG-Antikörper (IgG, PDB 1IGT) über Gold mit Replica Exchange (ROADMAP Phase 11.4, ADR 0017):
`biooptomd.cg.enm_go_from_pdb` mit sieben Domänen (je Arm Fv und CL/CH1, zwei CH2, CH3-Paar; Gelenk
ohne Domäne), Gold-Wand mit λ je Residuum (`cg.solvent_scale`, unkalibriert, OQ-29), Bildladungen,
Decke bei 30 nm (Gitterpotential), 4 Leitern × 8 Temperaturen (300–370 K), Δt = 20 fs.

```bash
python examples/igg_on_gold/igg_on_gold.py --ns 2000 --out run_igg
```

Ausgabe: `series.npz` (Höhe, Kontakte und Achsen-Kosinus je Gruppe Fab 1/Fab 2/Fc, Zustand je
Slot, alle 100 ps), `summary.json` (je Leiter bei 300 K: adsorbierter Anteil, Orientierungsklassen
desorbiert/„Fc unten“/„Fab unten“/seitlich/flach), `checkpoint.npz` (bitgleich fortsetzbar).
Durchsatz (RTX 3090, 1316 Perlen, Wand + Bilder + Decke, Paarliste): 9.7 µs/Tag je Replica bei
8 Replicas, 4.6 µs/Tag je Replica (148 µs/Tag gesamt) bei 32 Replicas. Die Adsorptionsstärke ist
mit λ = 1 nur qualitativ (OQ-29): Je Perle ist die Wand ≈ 5 kJ/mol tief, eine aufliegende Domäne
bindet mit Hunderten kJ/mol und löst sich auch bei 370 K praktisch nicht. Die Klassenanteile spiegeln
dann Startorientierung und Kinetik des ersten Kontakts, kein Gleichgewicht; `summary.json` zählt
die Desorptionsereignisse je Walker als Indikator. Decke und Reibung: OQ-31.

Ergebnis des Laufs 4 × 8 × 2 µs (2026-11-07): Bei 300 K liegen in der zweiten Hälfte alle vier
Leitern zu 100 % „flach“ (beide Fab + Fc, ≈ 200 Kontakte); teiladsorbierte Orientierungen gehen
ohne Desorption in „flach“ über. Über den ganzen Lauf gab es nur 10 Desorptionen bei 32 Walkern,
obwohl die Walker die Leiter gut durchlaufen (2620 Rundläufe). Die Orientierung ist damit bei
λ = 1 nicht ergodisch; „flach“ ist eine Folge der unkalibrierten Wand, keine Vorhersage (Neulauf
nach OQ-29). Ein Walker erreicht die Oberfläche in 2 µs nie: Bei γ = 1/ps diffundiert das ganze
IgG nur mit ≈ 17 µm²/s (OQ-31).

## `oq29_calibration/`
Kalibrierung der CG-Wand je Residuum (OQ-29, Stufen A/B; Plan in `docs/OPEN_QUESTIONS.md`
§OQ-29). `residue_pmf.py` baut Ace-X-NMe (ff14SB + GBn2, `pdbfixer` für die Seitenkette, His als
HID/HIE/HIP) und rechnet Umbrella-Fenster auf die z-Lage des Cα über der obersten Goldlage
(0.20–3.00 nm, 57 Fenster × 3 Starts als Replicas eines Kontexts, HMR + Constraints 4 fs,
Bildladungen; Höhe des Schwerpunkts wird mitgeschrieben), fortsetzbar über `checkpoint.npz`.
Alle Höhen beziehen sich auf die oberste Au-Lage z_top (0.118 nm über dem Wandursprung z0 = 0). `analyse_pmf.py` liefert je Lauf PMF, Tiefe,
Lage des Minimums und Exzesslänge K (Konstante über W = a + b/z³ am Schwanz angebunden, Rest bis
∞ analytisch), Unsicherheit aus den Starts.

```bash
python examples/oq29_calibration/residue_pmf.py --residues PHE --lam 0.3 --ns 20 --out runs/oq29
python examples/oq29_calibration/analyse_pmf.py runs/oq29/PHE_lam0.3 --skip-ns 2
```

Durchsatz (RTX 3090, Ace-Phe-NMe, 171 Replicas): ≈ 1050 ns/Tag je Replica, ein Lauf mit 20 ns je
Fenster also ≈ 0.5 h. Die langen Läufe gehören auf den Server (`SERVER.md`, Auftrag für den
Agenten dort). K reagiert exponentiell auf die PMF: σ(K)/K ≈ β σ(ΔW), für 10 % in K braucht es
σ(W) ≈ 0.25 kJ/mol zwischen Mulde und Schwanz.
