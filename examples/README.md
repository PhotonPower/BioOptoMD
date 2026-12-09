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
Wandparameter (OQ-01/02/05). Die Zahlen sind daher nur qualitativ.

## `aptamer_on_gold/`
Thiol-fixiertes Aptamer R10C5 (69 nt ssDNA, Saad et al. 2020) auf Gold mit MCH-Backfill: AF3-Cluster-Vertreter
(`biooptomd.af3`) als Startstrukturen je Replica, Gold-Wand (9-3) + MCH-Wand (`9-3-wca`, ADR 0013), 5'-O5'-Anker als
Stellvertreter für HS-C6 (OQ-07), GBn2 (OQ-15), 298.15 K, 0.15 M, Box 10 nm (Γ ≈ 1·10¹² cm⁻²).

```bash
python examples/aptamer_on_gold/aptamer_on_gold.py --steps 250000 --out run_gold   # 1 ns, ≈ 14 min (RTX 6000 Ada)
```

Der Anker wird in `--ramp-ps` (Standard 200 ps) von 2.37 auf 1.2 nm abgesenkt, danach hält ein weicher Tether (`--k-anchor`).

Replica Exchange über eine Temperaturleiter (12 Slots, 298.15–370 K, 4 ns ≈ 75 min):

```bash
python examples/aptamer_on_gold/aptamer_on_gold_remd.py --cycles 4000 --out run_gold_remd
```

Ausgabe: `remd.npz` (Zeitreihen je Zustand, Akzeptanz), DCD je Slot.

Start aus einer ViennaRNA-Faltung (Paare per Distanz-Restraints in GBn2 erzwungen, ≈ 2 min GPU; Paare werden nicht garantiert vollständig gebildet):

```bash
python examples/aptamer_on_gold/build_vienna_start.py --out vienna_start/cluster0_vienna.pdb
python examples/aptamer_on_gold/aptamer_on_gold_remd.py --starts-dir vienna_start --out run_gold_remd_vienna
```

Ausgabe: DCD je Replica, `timeseries.npz` (Rg, Höhe, Ende-Ende, Q, Paare je 10 ps), `n_of_z.csv`, `checkpoint.npz`.
Platzhalter (im Skriptkopf): λ_Gold = 0.1 (OQ-05), Linker-/MCH-Höhe (OQ-07), OL15 statt OL21 (OQ-03), Optik (OQ-01/02).

