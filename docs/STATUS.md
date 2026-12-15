# Projektstatus

> Diese Datei wird am Ende **jeder** Arbeitssitzung aktualisiert (AGENTS.md §2.4).

**Aktive Phase:** 9+ – nächste Erweiterung nach Entscheidung des Projektinhabers.
**Phase 9.3 (GB-neck2) abgenommen** am 2026-11-05, ADR 0012 und Abnahmekriterien bestätigt.
**Phase 9.2 (Replica Exchange) abgenommen** am 2026-11-05, ADR 0011 und Abnahmekriterien bestätigt.
**Phase 8 abgenommen** am 2026-11-05 durch den Projektinhaber (RTX 3090, PR #11).
**Phase 7 abgenommen** am 2026-11-05 durch den Projektinhaber (RTX 3090).
**Nachrüstung (PR #9) abgenommen** am 2026-11-05 durch den Projektinhaber (RTX 3090).
**Phase 6 abgenommen** am 2026-11-04 durch den Projektinhaber (RTX 3090), vor den neuen Abnahmetests.
**Referenz-Hardware:** RTX 6000 Ada 48 GB (CC 8.9), Host 1 TB RAM

## Abgeschlossen
- Phase 0: Repository-Gerüst, Dokumentation, Agenten-Anweisungen.
- Phase 1 (PR #1): Build, `DeviceState`, `SimulationContext`, Plugin-Interfaces, Kern-Kernels, nanobind-Modul.
- Phase 2 (PR #2): Langevin-BAOAB, `PlanarSurfaceForce`, `HarmonicRestraintPullingForce`, `EnergyTracker`,
  ADR 0008.
- Phase 3 (PR #3): `BondedForce`, präzises Minimum Image, ADR 0009 (Mixed Precision), NVE-Protokoll 100 ps.
  Alle drei vom Projektinhaber am 2026-11-03 auf RTX 3090 abgenommen.

- Phase 4 (PR #4): Tiled All-Pairs (LJ + Debye-Hückel, Switching), Builder `biooptomd.nonbonded`.
  Abgenommen 2026-11-03.

- Phase 5 (PR #5): HMR, SHAKE/RATTLE auf H-Bindungen, N_dof. Abgenommen 2026-11-03; Nacharbeit nach
  Review siehe unten.

## AlphaFold 3 (außerhalb des Repos, installiert 2026-12-08)
- Pfad `~/alphafold3/` (nativ, kein Docker): Quellcode `src/`, venv `venv/` (Python 3.12, `uv sync --frozen`, JAX 0.10.2),
  HMMER 3.4 mit AF3-Patches `hmmer/`, Gewichte `models/af3.bin.zst`, Datenbanken `databases/` (~630 GB entpackt),
  JAX-Cache `jax-cache/`. Start: `~/alphafold3/run_af3.sh <input.json|dir> <out_dir> [Flags]`.
- Smoke-Test (nur Inferenz, DNA 15 nt `GGTTGGTGGTTGGTT`, `--run_data_pipeline=false`) auf der RTX 6000 Ada (CC 8.9) erfolgreich;
  erster Lauf 243 s inkl. JIT-Kompilierung. Ergebnis zeigt pTM 0.01 – für kurze ssDNA/G-Quadruplex erwartet schlecht,
  Struktur nur als Startgeometrie verwenden und per MD relaxieren.
- Gewichte nur nichtkommerziell, nicht weitergeben (WEIGHTS_TERMS_OF_USE.md). Nichts davon ins Repo committen.
- Aptamer R10C5 (Saad et al., Sci. Rep. 2020, 69 nt ssDNA, KD 116 nM; R10C1 vorbereitet, nicht gerechnet): 5 Seeds × 5 Samples,
  bestes Modell Ranking 0.25 / pLDDT 52.6 – niedrig. Die 25 Modelle haben fast identische Basenpaare (20–21), aber RMSD bis 13 Å
  (8 Cluster bei 5 Å). ViennaRNA (DNA, 25 °C): MFE bei 0.15 M = zwei Haarnadeln (−8.45 kcal/mol), AF3-Konsens 3.7 kcal/mol darüber
  (Boltzmann 1e-4) → mehrere Startstrukturen verwenden, Faltung nicht gesichert (OQ-15). Ergebnisse in `~/alphafold3/aptamers/`.
- Brücke `python/biooptomd/af3.py` (`load_models`, `cluster_models`, `representatives`, `base_pairs`, `prepare_structure`) mit
  `tests/python/test_af3.py` (3/3). `prepare_structure`: 5'-Phosphat weg, H ergänzen, Relaxation in GBn2 mit Schweratom-Restraint
  (Vakuum bläht wegen −68 e um 25 Å auf), `builder.from_openmm`. Kraftfeld OL15 (OL21 nicht in OpenMM 8.4, ASSUMPTION(OQ-03)).
  Funktionstest: 8 Cluster-Vertreter → 8 Replicas, 20 ps (4 fs, HMR, Constraints, DH 0.15 M, Box 14 nm) in 17 s, Status 0.
- Kontrolllauf auf der RTX 6000 Ada (Linux, CUDA 12.6, erster Build des echten `_core`): `pytest -m "not slow"` 117/117 grün;
  `slow`-Tests (10), memcheck/racecheck und Nsight Compute stehen noch aus.
- Offen: Lauf der vollen Datenpipeline (Protein/RNA-MSA) nach Abschluss des Datenbank-Downloads (`~/alphafold3/fetch_databases.log`);
  Brücke AF3-CIF → OpenMM/AMBER (OL21) → `builder.from_openmm`.

## Aptamer auf Gold mit Thiol-Stellvertreter und MCH-Wand (2026-12-08, Branch `phase-9/aptamer-gold`, PR #25)
- Entscheidungen des Projektinhabers: Gold; HS-C6 am 5'-Ende als Stellvertreter (O5'-z-Restraint, OQ-07); L = 10 nm
  (Γ ≈ 1·10¹² cm⁻²); MCH-Backfill als weiche, rein repulsive Wand.
- Neu: Wandform `9-3-wca` (ADR 0013, Proposed): Kernel, Bindings, `surface_ref`, Material `mch` (ASSUMPTION(OQ-07)),
  `tests/python/test_wca_wall.py` (3), `test_wall_boltzmann` für alle 4 Formen, `test_wall_mixing_rules` kennt die Form.
  `pytest -m "not slow"` 121/121 (RTX 6000 Ada).
- Beispiel `examples/aptamer_on_gold/aptamer_on_gold.py`: 8 AF3-Cluster-Vertreter von R10C5 als Startstrukturen, Gold-Wand (λ = 0.1,
  ASSUMPTION(OQ-05)) + MCH-Wand bei 0.8 nm über z_top, GBn2, 298.15 K, 0.15 M, Box 10 nm, Δt = 4 fs; Zeitreihen Rg, Höhe, Ende-Ende,
  Q (Anteil der Start-Basenpaare).
- Funktionstest 50 ps: alle 8 Replicas stabil (Status 0), Q = 0.89–0.97 (18.7–20.3 von 21 Paaren), Rg 2.7–3.3 nm. Kurz, keine Produktion.
- Gefunden: (1) Debye-Hückel (ε_r = 78 für alle Paare) löst die Basenpaare binnen 100 ps auf (Q ≈ 0.02) → GBn2 ist nötig (OQ-15).
  (2) Die 9–11 nm lange Haarnadel überlappt bei waagerechter Lage mit ihrem periodischen Bild (Box 10 nm) und explodiert →
  Ausrichtung per Hauptachse nach +z, Fehlermeldung, wenn die laterale Ausdehnung nicht in die Box passt.
- Linker-Rampe (2026-12-09): Der Anker startet bei 2.37 nm und wird in 200 ps per `set_restraints` (neu: Positions-Restraints zur Laufzeit
  ändern, `tests/python/test_restraint_update.py`) auf 1.2 nm abgesenkt, danach weicher Tether k = 40 kJ/mol/nm². `pytest -m "not slow"` 123/123.
- REMD `examples/aptamer_on_gold/aptamer_on_gold_remd.py`: 12 Replicas 298.15–370 K (geometrisch), 4 ns je Replica, GBn2, Gold + MCH.
  Akzeptanz 0.41–0.44 je Nachbarpaar; jede Replica durchläuft die ganze Leiter (4–11 Wechsel der Enden), wenige Rundreisen.
  Ergebnis: Q_AF3 0.82–0.86 bei allen T (kein Schmelzen bis 370 K), Q_Vienna 0.32–0.35 (max. 0.38 je Zustand) → Vienna-Haarnadeln
  erscheinen nicht; 4 ns reichen nicht für Faltungsbarrieren, Becken des AF3-Starts. Unterstes Atom 1.2 nm über z_top (wie Soll),
  Anker im Mittel 1.7 nm (0.49 nm über dem tiefsten Atom, Streuung 0.2 nm): Gleichgewicht zwischen weichem Tether und MCH-Wand, kein Fehler.
- REMD aus Vienna-Start (4 ns, gleiche Einstellungen, Ausgabe `~/alphafold3/aptamers/runs/gold_remd_vienna/`): Start per Distanz-Restraints
  auf die H-Brücken der 13 Vienna-MFE-Paare in GBn2 (OpenMM, `examples/aptamer_on_gold/build_vienna_start.py`) erzeugt; nur 5 von 13 Paaren
  erfüllen die strenge Paarerkennung. Akzeptanz 0.37–0.42. Q_Vienna 0.38 → 0.36 (Max 0.54 kurzzeitig), Q_AF3 0.24, Paare ≈ 6.5, Rg ≈ 2.45 nm,
  kein Aufschmelzen bis 370 K. Beide Starts bleiben in ihrem Becken: 4 ns reichen nicht für Faltungsübergänge, daher weder Stabilitäts- noch
  Faltungsaussage. Nächster Schritt dafür: ≥ 100 ns, Metadynamik oder besserer Vienna-Start.
- REMD 100 ns (2026-12-09 bis 12-11, ≈ 32 h, Ausgabe `~/alphafold3/aptamers/runs/gold_remd_100ns/`, Seed 7): 12 Replicas 298–370 K,
  Starts abwechselnd AF3-Cluster 0 und Vienna-Start (`R10C5_mixed_start/`). Akzeptanz 0.37–0.43, ≈ 120 Rundreisen durch die Leiter.
  Q_AF3 (2. Hälfte) 0.79 bei 298 K → 0.47 bei 335 K → 0.25 bei 370 K (Schmelzübergang bei ≈ 335 K, modellabhängig); Q_Vienna ≈ 0.3 bei
  allen T (Max 0.46), die Vienna-Faltung bildet sich nicht. Anker 1.56 → 1.45 nm, tiefstes Atom 1.2 nm. Im Modell (GBn2, OL15, Platzhalter
  OQ-05/07) ist die AF3-Faltung bei 298 K bevorzugt. Einzellauf, ein Seed, Konvergenz über Wiederholungen nicht geprüft, kein Experimentvergleich.
- Fehler in `ctx.positions()`: liefert 4 Spalten (x, y, z, Ladung); immer `[..., :3]` verwenden.

## Phase 9.3 – GB-neck2: abgenommen 2026-11-05 (Branch `phase-9/gbn2`)
- ADR 0012 (Accepted 2026-11-05): Modell wie OpenMM `implicit/gbn2.xml`, Parameter und interpolierte Neck-Tabellen
  aus der CustomGBForce (asymmetrisch, Ausrichtung geprüft), Neck-Stufe wie AMBER.
- `gb_ref`: Modell-dict (`obc2_model`, `gbn2_model`), Neck-Term mit Ableitung; vs. OpenMM 2·10⁻⁷.
- Kernel: α/β/γ je Atom, Offset als Parameter, Neck-Term in Born-Integralen und Kettenregel; OBC2 als
  Spezialfall (alle OBC2-Tests unverändert grün). Bindings `set_nonbonded_gb(..., offset,
  alpha_beta_gamma, neck_index, neck_m0, neck_d0)`; Builder `solvent="gb-gbn2"`.
- Tests `test_phase9_gbn2.py` 10/10 grün (GPU vs. Referenz: Born-Radien 1.7e-6, Energie 5e-8, Kräfte
  3e-6 RMS); NVE-Drift ≈ 5e-5 (wie OBC2). pytest gesamt 124/124; memcheck/racecheck sauber.
- Review-Agent: Physik korrekt; umgesetzt: OBC2 wieder mit double-Konstanten (bitgleich zu Phase 9.1),
  Formprüfungen in `set_nonbonded_gb` (abg (n, 3), quadratische Neck-Tabellen gleicher Shape, Integer-
  Index, endliche Werte), Neck nur mit α/β/γ, Offset global dokumentiert, Builder akzeptiert
  handgebaute OBC2-Specs ohne `gb_model`, FD-Schutz am Neck-Cutoff über alle Bilder, Test mit mehreren
  Topologien (verschiedene U, ACE aus) und Negativtests.

## Phase 9.2 – Replica Exchange: abgenommen 2026-11-05 (Branch `phase-9/remd`)
- ADR 0011 (Accepted 2026-11-05): Zustände (T, κ, ε) statt Koordinaten tauschen, Hamiltonian-Kriterium mit
  Kreuzenergien (κ(T), ε(T), γ(T) nach OQ-10), Geschwindigkeits-Skalierung, fester r_c der Leiter.
- C++: Plugin-Hook `set_screening` (Bonded mit `follow_screening`, PlanarSurface, TiledAllPairs/GB),
  `SimulationContext::set_screening`, `scale_velocities`; Bindings.
- `biooptomd.remd.ReplicaExchange` (attempt/run, Akzeptanzstatistik, state_dict für Checkpoints).
- Tests `test_phase9_remd.py` 5/5 grün: Entscheidungen = unabhängige Metropolis-Rechnung mit frischen
  Kontexten, Parameter/Energie/Geschwindigkeiten nach Tausch, set_screening (DH/GB/Gouy-Chapman),
  Sampling harmonischer Atome (⟨U⟩ und Akzeptanzraten vs. Gamma-Erwartung, 4σ), Checkpoint bitgenau.
  pytest gesamt 114/114; memcheck 0 Fehler.
- Hinweis: ε_r(T) von Wasser gilt bis 373 K – Leitern darüber brauchen eine andere Fitformel (OQ-10).
- Review-Agent: Kriterium korrekt; umgesetzt: REMD-Zustand im npz-Checkpoint (RNG als JSON-Bytes,
  `save/load_checkpoint(..., remd=…)`), Prüfung Temperaturen ↔ Austauschzustand und Frische der
  Energien in `attempt()`, Warnung bei zu kleinem r_c, Sampling-Test mit 1 ps Abstand und
  Blockmittelung, Nachweis des Hamiltonian-Anteils (|Δ_H − Δ_T| > 0.1), nicht zirkulärer
  set_screening-Vergleich (`build_context(kappa=…)`), `set_temperatures` invalidiert Kräfte,
  OQ-17 (Φ0(T) bei fester Oberflächenladung).

## Phase 9.1 – GB-OBC2: abgenommen 2026-11-05 (PR #12)
- ADR 0010 (Accepted 2026-11-05): Modell, Kopplung an Cutoff/Switching/Bildsumme, Passes; OQ-15 (OBC2 vs. GBn2),
  OQ-16 (dielektrische Grenze an der Oberfläche, offen). Abnahmetests als Vorschlag in ROADMAP 9.1.
- NumPy-Referenz `tests/reference/gb_ref.py` (vs. OpenMM-CustomGBForce 2·10⁻⁷, FD 2·10⁻⁸).
- `TiledGeneralizedBorn` (`src/nonbonded/generalized_born.*`, abgeleitet von `TiledAllPairs`, gemeinsame
  Bausteine in `tile_common.cuh`): Born-Integrale, Born-Radien/Selbst-/ACE-Energie, Paarterme,
  Kettenregel; Fixed-Point, Vorauswahl, Bildsumme. Bindings `set_nonbonded_gb`, `nonbonded_born_radii`.
- Builder: `from_openmm` liest ρ, s aus `implicit/obc2.xml`; `build_context(solvent="gb-obc2", ace=...)`
  (1-4 unabgeschirmt mit ε_in = 1).
- Tests `test_phase9.py`: 15/15 grün (Referenz vs. OpenMM inkl. Born-Radien einzelner Atome, FD,
  GPU-Born-Radien, GPU vs. OpenMM gesamt, Cutoff/Bildsumme, Salz-Fernfeld nahe r_c, Replicas mit
  verschiedenen Topologien/κ/ε_out in beiden Pfaden, Kraft-Energie-Konsistenz, NVE); compute-sanitizer
  memcheck 0 Fehler, racecheck 0 Hazards. Kosten ≈ 3× DH (`benchmarks/README.md`).
- Review-Agent: keine Fehler; umgesetzt: auslöschungsfreie Form von E_C + E_GB im Fernfeld (vorher bis
  2e-3 relativer FP32-Fehler nahe r_c), Born-Radien direkt gegen OpenMM, Tests für mehrere Topologien/κ
  und Bildpfad, NVE mit r_c < Molekülgröße. Dabei gefunden: harter Born-Cutoff erzeugt Energiesprünge →
  Born-Integrale jetzt mit S(r) geglättet (ADR 0010). NVE ohne Constraints: bei 1 fs Drift ≈ 1.5e-4
  (Integrationsfehler, ∝ Δt, unabhängig von r_c/ACE, Kraft-Energie-Konsistenz geprüft); Test mit 0.5 fs.
  Bitte bestätigen (geänderter Vorschlag in ROADMAP 9.1).

## Phase 8 – erledigt, abgenommen 2026-11-05 (PR #11)
- `benchmarks/throughput.py`: BioOptoMD vs. OpenMM 8.6.1 (CUDA, mixed) mit gleichem Modell (DH, r_c aus κ
  = 3.92 nm, HMR, H-Constraints 1e-6, 4 fs). Ergebnis (RTX 3090, 3 Läufe, `benchmarks/README.md`):
  1 × 20 k Faktor 0.59, **32 × 2 k Faktor 3.52 (3.46–3.68), Ziel ≥ 3 erfüllt**, 128 × 1 k Faktor 9.7.
- Optimierungen: Tile-Vorauswahl über achsenparallele Hüllen (Minimum-Image-Dreiecksungleichung,
  bitidentisch; im Bildsummen-Pfad aus), M-SHAKE und direktes RATTLE (gekoppeltes Cluster-System statt
  Gauss-Seidel; Toleranzen unverändert).
- Tests: `test_tile_culling_vs_numpy`, `test_constraints_immobile_atoms` (inv_mass = 0, Fallback,
  STATUS_CONSTRAINT_FAILURE); `test_constraint_step_vs_numpy` vergleicht auf 1e-12 auskonvergierte
  Lösungen (verfahrensunabhängig, Schranke 1e-9 nm unverändert).
- Getestet: `pytest` 94/94 grün (inkl. `slow`); compute-sanitizer memcheck 0 Fehler, racecheck 0 Hazards
  (k_tile_bounds, Tiled-Kernel, SHAKE/RATTLE).
- Review-Agent: keine Ergebnisfehler; umgesetzt: GPU-Test für unbewegliche Atome, relativer
  Sicherheitsabstand der Vorauswahl, Randpaar-Relevanz im Culling-Test belegt, gleiche
  Constraint-Toleranz in OpenMM, Endlichkeitsprüfung, Spanne über 3 Läufe, README-Begründungen
  (Multi-Process unter WDDM, abweichende Atomzahlen).
- Für den Vergleich wurde das OpenMM-CUDA-Plugin (`openmm[cuda12]`) ins venv installiert; conda-forge-
  OpenMM aus `environment.yml` enthält CUDA bereits.
- Offen: Zellliste für große Einzelsysteme (Phase 9+); Kontrolllauf auf der RTX 6000 Ada; Nsight Compute.

## Phase 7 – erledigt, abgenommen 2026-11-05 (Branch `phase-7/builder-io`, PR #10)
1. `biooptomd.builder`: `from_openmm`/`from_parmed` → `SystemSpec`; `build_context` (LJ-Typen,
   Exclusion-Tiles, HMR, H-Constraints, κ_r/ε_r(T_r), Cutoff aus κ, Box unverändert, Typ-Default 1).
   Lehnt mehrfache Kräfte gleichen Typs, Parameter-Offsets und virtuelle Sites ab.
2. Helfer: `add_anchors` (Höhe über z_top, OQ-07), `assign_types`, `dipole_probe`, `optical_tables`
   (α′, v je Element, ASSUMPTION(OQ-01/02), unkalibriert).
3. `biooptomd.io`: bitgenaue Checkpoints (`save/restore_dynamic_state`, prüft Ladungen/Massen gegen den
   Kontext; Pulling beginnt die Arbeitsakkumulation nach dem Restore neu, W selbst und Observer-Puffer
   sind nicht im Checkpoint), `DCDWriter` je Replica (C = 0, z nicht periodisch), `read_dcd`,
   `HDF5Writer`. Neue Konstante `AKMA_TIME_PS`.
4. `biooptomd.analysis`: FRET-Regime dynamic/static/static_isotropic/static_distance, Blockmittelung
   (Flyvbjerg-Petersen mit Plateau-Kriterium), n(z)-Schichtstapel, CSV-Export.
5. `examples/aptamer_on_graphene/` (Platzhalter OQ-01/02/03/05/07 markiert).
- Abnahmetests: `test_builder_roundtrip_openmm` (ParmEd und OpenMM, Energie rel. ≈ 5e-8),
  `test_checkpoint_bitexact` (mit/ohne Constraints, mit zeitabhängigem Pulling, Imagezähler ≠ 0),
  `test_end_to_end_biosensor` (`slow`, 8 Replicas, 1 ns in ≈ 80 s). Dazu `test_builder_options`,
  `test_checkpoint_mismatch`, `test_trajectory_writers`, `test_analysis.py`.
- Review-Agent: keine Fehler mit Auswirkung; umgesetzt: Typ-Default 1 statt 0, strengere
  OpenMM-Prüfungen, Ankerhöhe im Beispiel (0.35 nm wie dokumentiert, Höhe relativ zu z_top),
  datenbasierte n(z)-Prüfung, Checkpoint-Test schärfer, Massen-/Ladungsprüfung beim Laden,
  DCD-ISTART/NSTEP wie OpenMM, Plateau-Kriterium, 4σ-Toleranzen in test_analysis.
- Getestet (RTX 3090, CUDA 12.9): `pytest` 92/92 grün (inkl. `slow`), compute-sanitizer memcheck 0 Fehler
  auf Checkpoint-/Trajektorientests.
- Hinweis: ParmEd rundet Massen (bis 0.004 amu Abweichung zu OpenMM); ohne Einfluss auf Energien.

## Integration von `main` (2026-11-05)
`origin/main` (PR #7: Review, ADR 0006 Rev. 2 und ADR 0007 Accepted, OQ-01…10 entschieden; PR #8:
Build-Umgebung RTX 6000 Ada mit conda, CUDA 12.6) wurde kaskadierend in die Branches der PRs #1 → #6
gemergt und gepusht. Doppelte Nummern: unsere ADR 0006 → **0008** (Kraftschranke/Statusflags),
ADR 0007 → **0009** (Mixed Precision), unsere OQ-08…11 → **OQ-11…14**.

## Nachrüstung (Branch `phase-6/nachruestung-adr0006-0007`, PR #9 auf PR #6)
- Phase 2 (`9255cae`): Wandformen 9-3/10-4/10-4-3 (ADR 0007), Tabelle pro (Oberflächen-Typ, LJ-Typ),
  `biooptomd.surface.wall_table` (Lorentz-Berthelot, λ pro Oberflächen-Typ, Typ 0 reserviert und im
  C++-Kern erzwungen), nichtlineares Gouy-Chapman (OQ-06) mit γ aus T_r und κ_r je Replica.
- Phase 4 (`7c57edd`): Cutoff aus κ (`cutoff_from_kappa`, `debye_kappa`, `water_permittivity`, OQ-10),
  Summe über periodische Bilder bei L < 2 r_c (ADR 0006 Rev. 2); Box wird nie geändert.
- Phase 6 (siehe Commit unten): Kugelschnitt-Verschmierung (Default), Gauß σ = R/√5, Punkt (OQ-02);
  `biooptomd.voxel.optical_scale(..., amplitude=...)` mit Überschusspolarisierbarkeit (OQ-04).
- Review-Agent: keine Rechenfehler. Umgesetzt: Fehler bei nichtlinearem GC mit T_r = 0 statt stillem
  Wegfall; Oberflächen-Typ 0 im Kern erzwungen; Test mit Φ0 < 0; Φ0 = 1 V prüft V(0) = qΦ0 und
  F(0) = 2k_BTκ sinh(Φ0/2k_BT); Voxel-Normierungstest mit Kräften weit über der Fixed-Point-Auflösung;
  Energietoleranz im Wandformtest 1e-5; GC-Fernfeld über 2·atanh(u).
- Getestet (RTX 3090, CUDA 12.9): `pytest` 82/82 grün (inkl. `slow`); compute-sanitizer memcheck 0 Fehler,
  racecheck 0 Hazards (Wandformen, GC, Bildsumme, Profiler Kugel/Gauß).
- **Offen (ROADMAP Phase 6, `reference`):** `test_refractive_index_dn_dc` braucht die Kalibrierung der
  Parameter (OQ-01/02, `assumption`); `test_voxel_optical_sphere_consistency` braucht eine eigene
  Clausius-Mossotti-Vergleichsrechnung. Beide nicht umgesetzt.
- Hinweis für Phase 7 (REMD): GC liest T_r live, κ_r und ε_r (GC, Bonded, Nonbonded) bleiben auf den
  Startwerten – beim Temperaturtausch mitführen. λ derzeit nur pro Oberflächen-Typ (Atomklassen über
  eigene Oberflächen-Typen).

## Phase 6 – erledigt (Branch `phase-6/observers-voxel`, baut auf Phase 5 auf)
1. `DipoleAndDistanceTracker`, `FRETTracker` (Rohzeitreihen R_DA, κ², optional E), `RefractiveIndexProfiler`
   (S_α, S_V mit Varianz, n(z) nach Lorentz-Lorenz, optionale normierte Gauß-Verschmierung) –
   `src/observers/optics.*`, PHYSICS_MODEL §6.
2. Ringpuffer im VRAM (`src/observers/ring_buffer.hpp`), Download nur auf Anfrage, `reset()`;
   `ctx.observe_now()` für statische Auswertungen.
3. `VoxelGridForce3D` (`src/forces/voxel_grid.*`): 3D-Textur, Laden aus NumPy (Ursprung, Spacing in nm),
   Skalierung je Optik-Typ, optional periodisch in x/y; `biooptomd.voxel.values_from_potential`.
- Referenzen `tests/reference/observers_ref.py`.
- Parameter α′ und v je Typ sind Eingaben (OQ-01, OQ-02 weiter offen); optische Kopplungsnormierung OQ-04.

- Review-Agent: keine Codefehler; umgesetzt: schärfere Tests (anisotropes Voxelgitter, FRET über die Boxgrenze,
  Verschmierung pro Schicht gegen Referenz), Quantifizierung der Voxel-Energienicht-Erhaltung (O(Δ), 5 % bei
  Δ = 0.1 nm, PHYSICS_MODEL §4.3), Statusbit bei Schwerpunkt ohne Massen, Box-Versionszähler (periodisches
  Voxelgitter und Profiler erkennen `set_box` nach dem Hinzufügen), n = NaN bei L ≥ 1 dokumentiert.

## Getestet (RTX 3090, Windows 11, MSVC 17.14, CUDA 12.9, Python 3.11, nanobind 3.1, OpenMM 8.6.1)
- `pytest`: 63/63 grün (57 schnell + 6 `slow`); Phase 6: alle 6 Abnahmetests + Ringpuffer-, FRET-Minimum-
  Image-, Voxel-Interpolations-, Konsistenz- und Schutztests.
- `compute-sanitizer`: memcheck 0 Fehler, racecheck 0 Hazards (Dipol-/FRET-/Profiler-/Voxel-Kernels).

## Phase 5 – Nacharbeit nach Review (2026-11-04)
- `test_stability_4fs` statistisch neu aufgebaut (AGENTS.md Regel 8): Review maß im alten Fenster 50–250 ps
  noch Relaxation (Drift ≈ 0.65σ) und korrelierte 5-ps-Samples. Jetzt: ein Duplex, 8 unabhängige Replicas,
  beide Läufe 1 ns, Auswertung ab 500 ps; ⟨E_pot⟩-Vergleich mit σ aus Replica-Mittelwerten (4σ) und KS auf
  50-ps-Samples. Grün (330 s, `slow`).
- `inv_mass = 0` in Clustern: SHAKE bewegt solche Atome nicht mehr, RATTLE überspringt Nenner 0 (kein NaN).
- `repartition_hydrogen_mass` lehnt H-Atome mit mehreren Bindungen ab.
- Bekannte Testlücke (vom Review als physikalisch irrelevant eingestuft): Das RATTLE nach dem ersten B und
  nach O ist durch keinen Test einzeln abgesichert (die SHAKE-Geschwindigkeitskorrektur kompensiert es).

## Rote Tests
– keine.

## Offene Punkte / Hinweise für den nächsten Agenten
- Nsight Compute nachholen, sobald GPU-Counter freigeschaltet sind (Befehl in `benchmarks/README.md`).
- ADR 0008 und ADR 0009 auf `Accepted` setzen; OQ-12 bestätigen. OQ-03 ist entschieden (OL21, AMBER-DYES);
  das Phase-4-Testsystem nutzt noch OL15 ohne Fluorophor.
- Build auf der RTX 6000 Ada (conda-forge, CUDA 12.6, Python 3.12): Kontrolllauf `pytest -m "not slow"` 117/117 grün (2026-12-08);
  `slow`-Tests und Sanitizer dort stehen aus.
- Tiled All-Pairs überspringt Tile-Paare außerhalb r_c (Phase 8), Aufwand aber weiter O(N²) Tile-Paare;
  Zellliste später (Phase 9+).
- nanobind-„leaked instances“ nur unter compute-sanitizer mit mehreren Tests pro Prozess (siehe frühere Notiz).
- Explodierende Trajektorien setzen Statusbits; `step()` prüft sie nicht selbst.
- clang-format: CI (ubuntu) nutzt Version 21, lokal (pip) Version 18; sie richten nachgestellte Kommentare in
  Structs unterschiedlich aus. Vor dem Push mit beiden prüfen oder Kommentare über die Member setzen.

## Nächster konkreter Schritt
1. Validierung GBn2 + OL21 (OQ-15: Duplex-Stabilität, Hairpin-Faltung) oder nächste Erweiterung
   (Cell-List, ImageChargeForce, CG, MD↔FEM) – Entscheidung des Projektinhabers;
   OQ-14/15/16/17 entscheiden; PRs #1 → #6, #9 → #13 nacheinander mergen.
2. Danach Phase 9+ nach Forschungsbedarf (ROADMAP); offen aus Phase 6: zwei `reference`-Tests
   (dn/dc-Kalibrierung, Clausius-Mossotti-Konsistenz).
3. Nachholen: Kontrolllauf auf der RTX 6000 Ada; Nsight Compute (Counter-Freigabe).

## Sitzungslog
| Datum | Agent/Person | Zusammenfassung |
|---|---|---|
| 2026-11-03 | Claude (Setup) | Phase 0 angelegt. Build-Dateien sind ungetestete Entwürfe. |
| 2026-11-03 | Claude Opus 5.5 | Phase 1 implementiert (PR #1), vom Projektinhaber auf RTX 3090 abgenommen. |
| 2026-11-03 | Claude Opus 5.5 | Phase 2 implementiert (PR #2), ADR 0008; abgenommen. |
| 2026-11-03 | Claude Opus 5.5 | Phase 3 implementiert, ADR 0009 (Mixed Precision), NVE-Protokoll 100 ps; 39/39 Tests grün. |
| 2026-11-03 | Claude Opus 5.5 | Phase 4 implementiert (Tiled All-Pairs, Builder, OpenMM-Vergleich), 47/47 Tests grün; Nsight Compute blockiert (Counter-Rechte). |
| 2026-11-03 | Claude Opus 5.5 | Phase 5 implementiert (HMR, SHAKE/RATTLE, N_dof), 52/52 Tests grün; BAOAB-Kinetikbias dokumentiert (OQ-14). |
| 2026-11-04 | Claude Opus 5.5 | Phase-5-Review-Nacharbeit (Stabilitätstest nach Regel 8); Phase 6 implementiert (Optik-Observer, Ringpuffer, VoxelGridForce3D), Review umgesetzt, 63/63 Tests grün. |
| 2026-11-04 | Claude Opus 5.5 | Phase 6 abgenommen (PR #6). Sitzungsende; nächster Schritt: Phase 7 auf neuem Branch `phase-7/...` ab `phase-6/observers-voxel`. |
| 2026-11-04 | Claude (Review) | Review der offenen Fragen. Vorschläge zu OQ-01…07 in `OPEN_QUESTIONS.md`, neue OQ-08 (Mg²⁺). ADR 0006 (Cutoff aus Debye-Länge) und ADR 0007 (Wandformen) als *Proposed*. Korrekturen in PHYSICS_MODEL (falsche Cutoff-Aussage, Gouy-Chapman nichtlinear, Optik-Normierung, Verschmierung), ARCHITECTURE (Shape `dip.result()`), ROADMAP (neue Abnahmetests), `test_units.py` (prüft jetzt auch `float`-Konstanten). **Offen: Entscheidung des Projektinhabers zu ADR 0006/0007 und OQ-01…08.** |
| 2026-11-04 | Claude (Review 2) | Literatur-Checkliste per Websuche geprüft (Stand in `OPEN_QUESTIONS.md`). Nachträge zu OQ-01…08 (u. a. OL24, AMBER-DYES nur Protein-Linker, NucProt, Überschusspolarisierbarkeit, microMg). Neue OQ-09 (Box/Bedeckung vs. Cutoff) und OQ-10 (κ(T)). ADR 0006 Rev. 2: Box aus Bedeckung, Bildsummation bei L < 2 r_c (ändert ADR 0003, Entscheidung nötig). ADR 0007: Lage von z = 0. **Offen: Entscheidung zu ADR 0003/0006/0007 und OQ-01…10.** |
| 2026-11-04 | Projektinhaber (eingetragen von Claude) | Vorschläge aus Review 1 und 2 angenommen: ADR 0006 Rev. 2 und ADR 0007 → Accepted, Nachtrag in ADR 0003 (Bildsummation für Non-Bonded bei L < 2 r_c). OQ-03/04/05/06/09/10 → `resolved`; OQ-01/02/07/08 → `assumption` (Vorgehen entschieden, Kalibrierung bzw. Verifikation laut Checkliste offen). |
| 2026-11-04 | Claude (Build) | Env angelegt (CUDA 12.6), Build + leeres `_core`-Modul laufen, 2 Tests grün. Keine Quelländerungen außer dieser Datei. |
| 2026-11-05 | Claude Opus 5.5 | `origin/main` (PR #7 Review/ADR-Entscheidungen, PR #8 Build-Umgebung RTX 6000 Ada) in den Phasen-Stapel gemergt. Doppelte Nummern aufgelöst: unsere ADR 0006 → **0008** (Kraftschranke/Statusflags), ADR 0007 → **0009** (Mixed Precision), unsere OQ-08…11 → **OQ-11…14**. ADR 0006/0007 auf `main` (Cutoff aus κ, Wandformen) gelten unverändert. |
| 2026-11-05 | Projektinhaber | Nachrüstung (PR #9) abgenommen; weiter mit Phase 7. |
| 2026-11-05 | Projektinhaber | Phase 7 (PR #10) abgenommen; weiter mit Phase 8. |
| 2026-11-05 | Projektinhaber | Phase 8 (PR #11) abgenommen; weiter mit Phase 9+. |
| 2026-11-05 | Projektinhaber | Phase 9: GB-OBC2 zuerst (mbondi2, Salz, ACE optional/Default an, erweiterbar für GBn2). |
| 2026-11-05 | Projektinhaber | Phase 9.1 (PR #12) abgenommen, ADR 0010 Accepted; nächste Erweiterung: Replica Exchange. |
| 2026-11-05 | Projektinhaber | Phase 9.2 abgenommen, ADR 0011 und Kriterien bestätigt; nächste Erweiterung: GB-neck2. |
| 2026-11-05 | Claude Opus 5.5 | Phase 9.3 GB-neck2 implementiert (ADR 0012). |
| 2026-11-05 | Projektinhaber | Phase 9.3 abgenommen, ADR 0012 und Kriterien bestätigt; Vorschlag zu OQ-15 angenommen (GBn2 Default für Nukleinsäuren, Validierung offen). |
| 2026-11-05 | Claude Opus 5.5 | Phase 9.2 Replica Exchange implementiert (ADR 0011 Proposed), 113/113 Tests grün. |
| 2026-11-05 | Claude Opus 5.5 | Phase 9.1 GB-OBC2 implementiert (ADR 0010 Proposed, gb_ref, TiledGeneralizedBorn, Builder), 12/12 Phase-9-Tests grün. |
| 2026-11-05 | Claude Opus 5.5 | Phase 8: Benchmark vs. OpenMM (32×2k Faktor 3.5), Tile-Vorauswahl, M-SHAKE/RATTLE; Review umgesetzt, 94/94 Tests grün. |
| 2026-11-05 | Claude Opus 5.5 | Phase 7 implementiert (PR #10): Builder, Checkpoints, DCD/HDF5, Analyse, Beispiel + End-to-End-Test; Review umgesetzt. |
| 2026-11-05 | Claude Opus 5.5 | Nachrüstung Phasen 2/4/6 (PR #9): Wandformen + Mischungsregeln, nichtlineares GC, κ-Cutoff + Bildsumme, Kugelschnitt-Verschmierung, optische Normierung; Review umgesetzt. Offen: zwei `reference`-Tests aus Phase 6 (s. o.). |
| 2026-12-08 | Claude Sonnet 5.5 | AlphaFold 3 nativ unter `~/alphafold3/` installiert, Smoke-Test (DNA, nur Inferenz) auf RTX 6000 Ada grün. Datenbank-Download lief noch. |
| 2026-12-08 | Claude Sonnet 5.5 | AF3-Auswertung R10C5 (Streuung, Vienna), Brücke `biooptomd.af3` + Tests, `_core` unter Linux gebaut, Kontrolllauf 117/117, 8-Replica-Funktionstest. Nicht committet. |
| 2026-12-08 | Claude Sonnet 5.5 | Gold-Aptamer: Wandform `9-3-wca` (ADR 0013 Proposed), MCH-Material, Beispiel `aptamer_on_gold` (GBn2, 8 AF3-Starts), 50-ps-Funktionstest stabil, 121/121 schnelle Tests. Nicht committet. |
| 2026-12-09 | Claude Sonnet 5.5 | Linker-Rampe (`set_restraints`), REMD-Skript, 4-ns-REMD (12 Replicas) aus AF3- und Vienna-Start sowie 100-ns-REMD ausgewertet, 123/123 schnelle Tests. |
