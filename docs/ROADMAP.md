# Roadmap

Phasen werden **strikt sequenziell** abgearbeitet (AGENTS.md §2.1). Jede Phase endet mit grünen Abnahmetests auf der Referenz-GPU (RTX 6000 Ada). Die Testnamen sind verbindlich, damit `docs/STATUS.md` eindeutig darauf verweisen kann.

---

## Phase 0 – Repository-Gerüst ✅
Dokumentation, Verzeichnisstruktur, Agenten-Anweisungen, Build-Entwürfe.

---

## Phase 1 – Build-System, DeviceState, Plugin-Gerüst, Python-Bindings

**Aufgaben**
1. `CMakeLists.txt` + `pyproject.toml` (scikit-build-core, nanobind) lauffähig machen; Architekturen `86;89`; Release-Flags `-O3`, Debug mit `-G -lineinfo`.
2. `include/biooptomd/cuda_check.hpp`: `BOMD_CUDA_CHECK`, `BOMD_LAUNCH_CHECK`.
3. `DeviceState` (trivially copyable, nur Pointer + Dimensionen) und `SimulationContext` (RAII-Besitzer aller Puffer, Stream). Layout exakt nach ARCHITECTURE.md §2, inklusive Fixed-Point-Kraftpuffer, Box pro Replica, Imagezähler.
4. Abstrakte Klassen `ForcePlugin`, `ObserverPlugin`, `NonbondedStrategy` (Host).
5. Kernels: `clear_forces`, `fixed_point_to_float`, `wrap_xy`.
6. nanobind-Modul `biooptomd._core`; Arrays als NumPy (Kopie) **und** DLPack (Zero-Copy) exportieren.
7. pytest-Infrastruktur: Marker `gpu`, `slow`, `reference`; automatischer Skip von `gpu`-Tests ohne CUDA.

**Abnahmetests**
- `test_units.py::test_cpp_python_constants_identical`
- `test_phase1.py::test_allocate_batch` – 4 Replicas × 500 Atome → `N_pad = 512`, alle Arrays korrekt dimensioniert, Padding-Atome korrekt initialisiert (q = 0, inv_mass = 0).
- `test_phase1.py::test_roundtrip_numpy_and_dlpack` – Positionen setzen, Dummy-Kernel (+1.0 nm in x) ausführen, über NumPy und über DLPack (CuPy) zurücklesen.
- `test_phase1.py::test_fixed_point_roundtrip` – Zufallskräfte im Bereich ±10⁴ kJ/mol/nm akkumulieren, Fehler < 1e-6 relativ; Ergebnis unabhängig von der Atomic-Reihenfolge (bitidentisch über 10 Läufe).
- `test_phase1.py::test_wrap_xy` – Wrap in [0, L) und Imagezähler, ungewrappte Rekonstruktion exakt.

---

## Phase 2 – Langevin-BAOAB & Basis-Umgebungsplugins

**Aufgaben**
1. `LangevinIntegrator` (BAOAB, Philox mit Zähler (seed, replica, step, atom), T pro Replica, γ = 0 ⇒ NVE).
2. Plugin `PlanarSurfaceForce` (Wandform als Template-Parameter `Wall93`/`Wall104`/`Wall1043` nach ADR 0007 + optional Gouy-Chapman, nichtlinear nach OQ-06), Parameter pro (LJ-Typ, Oberflächen-Typ).
3. Plugin `HarmonicRestraintPullingForce` (Positions-Restraint, COM-Pulling, Arbeit auf Device akkumuliert, Umbrella-Modus).
4. Energieausgabe pro Replica und Term.

**Abnahmetests**
- `test_phase2.py::test_equipartition_per_replica` – 4 Replicas bei 250/300/350/400 K, 2000 freie Atome, keine Wechselwirkung. ⟨E_kin⟩ = ½ N_dof k_B T_r innerhalb 4σ (σ aus Blockmittelung).
- `test_phase2.py::test_velocity_distribution` – Maxwell-Boltzmann-Verteilung der Geschwindigkeitskomponenten, KS-Test p > 0.001.
- `test_phase2.py::test_restraint_boltzmann` – unabhängige Atome im harmonischen Restraint: Histogramm P(x) vs. exp(−V/k_BT), χ²-Test p > 0.001.
- `test_phase2.py::test_wall_boltzmann` – Atome zwischen 9-3-Wand und harmonischem z-Restraint: P(z) vs. Boltzmann, χ²-Test.
- `test_phase2.py::test_gouy_chapman_force` – Kraft vs. finite Differenzen der Energie, rel. Fehler < 1e-4 (nichtlineare Form, Φ₀ ∈ {25, 100, 200} mV).
- `test_phase2.py::test_gouy_chapman_linear_limit` – nichtlineare Form → lineare Form für Φ₀ → 0 (rel. Abweichung < 1e-3 bei 1 mV); γ wird pro Replica aus T_r berechnet.
- `test_phase2.py::test_wall_forms_vs_numpy` – alle Wandformen: Energie/Kraft vs. NumPy-Referenz und finite Differenzen, rel. Fehler < 1e-4; Lage und Tiefe des Minimums analytisch (ADR 0007).
- `test_phase2.py::test_wall_mixing_rules` – Builder-Parametertabelle vs. manuell berechnete Lorentz-Berthelot-Werte.
- `test_phase2.py::test_determinism` – zwei Läufe mit gleichem Seed bitidentisch, anderer Seed verschieden.
- `test_phase2.py::test_jarzynski_harmonic` – Pulling in rein harmonischem Potential: ⟨exp(−βW)⟩ liefert ΔG = 0 innerhalb Fehlerbalken.

---

## Phase 3 – Kovalente Kräfte

**Aufgaben**
1. NumPy-Referenz für alle Terme in `tests/reference/bonded_ref.py` mit Finite-Differenzen-Test.
2. CUDA-Kernels für Bonds, Angles (atan2), Periodic Torsions/Impropers, 1-4-Paare (LJ + Debye-Hückel skaliert).
3. Topologie-Upload pro Replica (Offsets nach ADR 0005).
4. OpenMM-Referenzgenerator: Testmolekül (DNA-Trinukleotid, AMBER OL15 oder bsc1) in Vakuum/NoCutoff mit CustomBondForce für 1-4-DH.

**Abnahmetests**
- `test_phase3.py::test_bonded_vs_numpy` – jeder Term einzeln, rel. Kraftfehler < 1e-5.
- `test_phase3.py::test_bonded_vs_openmm` – Gesamtkraft aller Atome, max. Abweichung < 1e-4 relativ zur RMS-Kraft.
- `test_phase3.py::test_degenerate_geometries` – kollineare Winkel, Torsion bei 0/π, kein NaN/Inf.
- `test_phase3.py::test_nve_energy_conservation` – γ = 0, Δt = 0.5 fs, 200 000 Schritte (100 ps; geändert am 2026-11-03 durch den Projektinhaber, da 5000 Schritte eine Drift von 1e-4 statistisch nicht auflösen): Drift (Regressionssteigung) < 1e-4 kJ/mol/ps/Atom, Fluktuation < 1e-3 der mittleren E_kin.

---

## Phase 4 – Nicht-kovalente Kräfte (Tiled All-Pairs)

**Aufgaben**
1. 32×32-Tile-Kernel, Shared-Memory, LJ + Debye-Hückel, Switching zwischen r_s und r_c, Minimum Image in x/y. Cutoff aus der Debye-Länge (ADR 0006); bei L < 2 r_c Summation über periodische Bilder statt Minimum Image.
2. Exclusion-Bitmasken (1-2, 1-3, 1-4), Generierung im Builder (Python), Upload als Tile-Liste.
3. LJ-Typ-Paar-Tabelle pro Replica.
4. Elektrostatik als Template-Parameter (`DebyeHuckel`), vorbereitet für `GeneralizedBornOBC`.
5. Kernel-Profiling mit Nsight Compute; Ergebnis in `benchmarks/README.md`.

**Abnahmetests**
- `test_phase4.py::test_pair_vs_numpy` – kleine Systeme gegen O(N²)-NumPy mit Minimum Image, rel. Fehler < 1e-5.
- `test_phase4.py::test_full_system_vs_openmm` – Aptamer + Fluorophor (~1500 Atome) inkl. Ionen, OpenMM mit CustomNonbondedForce (DH + Switching) und identischen Exclusions; max. Kraftabweichung < 1e-4 relativ zur RMS-Kraft, Energie < 1e-4 relativ.
- `test_phase4.py::test_padding_and_batch_independence` – dasselbe System in Replica 0 von 1 und in Replica 7 von 16 liefert identische Kräfte; Replicas beeinflussen sich nicht.
- `test_phase4.py::test_nve_full_system` – NVE 10 ps, Δt = 1 fs, Drift im Rahmen von Phase 3.
- `test_phase4.py::test_cutoff_from_kappa` – r_c korrekt für I = 10/150/1000 mM und Replicas unterschiedlicher T; Builder ändert L nie (ADR 0006 Rev. 2).
- `test_phase4.py::test_image_sum_vs_lattice_reference` – L < 2 r_c: elektrostatische Energie und Kräfte vs. NumPy-Gittersumme, rel. RMS-Kraftfehler < 1e-3, elektrostatische Energie rel. < 1e-3.
- `test_phase4.py::test_image_sum_self_images` – einzelnes geladenes Atom: Energie = ½ Σ_{n≠0} V_DH(|n|), Kraft = 0.
- `test_phase4.py::test_image_sum_reduces_to_minimum_image` – L ≥ 2 r_c: beide Pfade bis auf Rundung identisch.

---

## Phase 5 – Constraints & Hydrogen Mass Repartitioning

**Aufgaben**
1. HMR im Builder.
2. SHAKE/RATTLE auf H-Bindungen, parallel über Cluster, integriert in BAOAB.
3. Korrekte N_dof in Temperaturberechnung.

**Abnahmetests**
- `test_phase5.py::test_constraint_tolerance` – max. relative Bindungslängenabweichung < 1e-6 nach jedem Schritt.
- `test_phase5.py::test_equipartition_with_constraints` – Temperatur stimmt mit korrigierten N_dof (4σ).
- `test_phase5.py::test_stability_4fs` – Aptamer an Oberfläche, Δt = 4 fs, 1 ns bei 300 K ohne Explosion; Energieverteilung konsistent mit Δt = 1 fs-Lauf (KS-Test).

---

## Phase 6 – In-situ Observer & VoxelGridForce3D

**Aufgaben**
1. `DipoleAndDistanceTracker`, `FRETTracker` (Rohzeitreihen), `RefractiveIndexProfiler` (S_α, S_V, n(z)) nach PHYSICS_MODEL.md §6.
2. Ringpuffer auf dem Device, Download nur auf Anfrage, `reset()`.
3. `VoxelGridForce3D` mit 3D-Textur, Lade-Funktion aus NumPy-Array (Gitterursprung, Spacing in nm).

**Abnahmetests**
- `test_phase6.py::test_dipole_static_geometry` – bekannte Geometrie → exakte Werte für μ̂, θ, d.
- `test_phase6.py::test_kappa2_isotropic` – zufällig isotrop orientierte Dipole: ⟨κ²⟩ = 2/3 innerhalb 4σ.
- `test_phase6.py::test_refractive_index_pure_water` – keine Atome → n(z) = n_w exakt.
- `test_phase6.py::test_refractive_index_uniform_layer` – synthetische homogene Atomschicht bekannter Dichte → analytisches Lorentz-Lorenz-Ergebnis, rel. Fehler < 1e-4.
- `test_phase6.py::test_voxel_linear_field` – lineares Potential im Gitter → konstante Kraft exakt; harmonisches Potential → Boltzmann-Verteilung (χ²).
- `test_phase6.py::test_observer_ignores_padding`.
- `test_phase6.py::test_refractive_index_smearing` – einzelnes Atom: Summe über Schichten von S_α und S_V exakt erhalten; Kugelschnitt (Default) entspricht der analytischen Schichtvolumenformel, keine Beiträge unter z = 0; Gauß-Option mit σ = R/√5.
- `test_phase6.py::test_refractive_index_dn_dc` (`reference`) – homogene Protein- bzw. DNA-Lösung der Konzentration c: n = n_w + c·dn/dc innerhalb der Kalibriertoleranz (OQ-01/02).
- `test_phase6.py::test_voxel_optical_normalization` – konstantes |E₀|²-Gradientenfeld: Kraft = −s_i ∇W mit s_i aus α′_eff nach OQ-04; `amplitude="rms"` ergibt Faktor 2; Atom mit α′_i = (3/4π) v_i L_w erfährt keine Kraft.
- `test_phase6.py::test_voxel_optical_sphere_consistency` (`reference`) – dichte Atomkugel mit Brechungsindex n_p (aus dem Profiler) im Feldgradienten: Gesamtkraft vs. Dipolkraft einer dielektrischen Kugel (Clausius-Mossotti mit n_p/n_w); Abweichung dokumentieren (klärt den Lokalfeldfaktor, OQ-04).

---

## Phase 7 – Python-Builder, I/O & End-to-End

**Aufgaben**
1. `biooptomd.builder.from_parmed()` / `from_openmm()`: Topologie → gepaddete SoA, Exclusions, 1-4-Liste, HMR, Debye-Länge aus I, T, ε_r.
2. Helfer: Ankeratome auswählen (Oberflächen-Typ 0, z-Restraint auf Chemisorptionshöhe, OQ-07), Fluorophor-Gruppe/Dipolachse definieren (Tabelle pro Farbstoff, OQ-03), Oberflächen-Typen zuweisen, Atom-Polarisierbarkeiten und -Volumina zuweisen (OQ-01/02), automatischer Cutoff (ADR 0006), optionale SAM/MCH-Wand.
3. I/O: Trajektorien als DCD oder HDF5 (pro Replica), Checkpoints (Positionen, Geschwindigkeiten, RNG-Zähler, Schrittzähler) bitgenau wiederherstellbar.
4. `biooptomd.analysis`: FRET-Mittelungsregime, Blockmittelung, n(z)-Export für Transfer-Matrix-Solver.
5. Beispiel `examples/aptamer_on_graphene/`.

**Abnahmetests**
- `test_phase7.py::test_builder_roundtrip_openmm` – Energie eines aus ParmEd gebauten Systems = OpenMM-Energie.
- `test_phase7.py::test_checkpoint_bitexact` – Lauf 2N Schritte == N Schritte + Checkpoint + N Schritte.
- `test_phase7.py::test_end_to_end_biosensor` (`slow`) – oberflächenfixiertes Aptamer, 8 Replicas, 1 ns: Observer liefern endliche, normierte Zeitreihen; n(z) → n_w für z ≫ Molekülhöhe.

---

## Phase 8 – Performance & Benchmark

- Durchsatz (Gesamt-ns/Tag über alle Replicas) für 1×20 k, 32×2 k, 128×1 k Atome vs. OpenMM (gleiches Modell, CUDA-Plattform, ein Context pro Replica bzw. Multi-Process).
- Ziel: ≥ 3× OpenMM-Gesamtdurchsatz im Batch-Regime 32×2 k. Ergebnisse in `benchmarks/README.md`.

---

## Phase 9+ – Erweiterungen (Reihenfolge nach Forschungsbedarf)

### Phase 9.1 – Generalized Born OBC2 (ADR 0010, Proposed; Reihenfolge vom Projektinhaber am 2026-11-05 festgelegt)

**Aufgaben**
1. NumPy-Referenz `tests/reference/gb_ref.py` (Born-Radien, Energie, analytische Kräfte).
2. Nonbonded-Strategie `TiledGeneralizedBorn` (LJ + Coulomb + GB-OBC2 mit Salz, ACE optional, Switching
   und Bildsumme wie ADR 0006, Tile-Vorauswahl); Bindings.
3. Builder: GB-Parameter (ρ, s) aus OpenMM (`implicit/obc2.xml`), Auswahl `solvent="debye-huckel" | "gb-obc2"`.

**Abnahmetests (Vorschlag, mit ADR 0010 vom Projektinhaber zu bestätigen)**
- `test_phase9.py::test_gb_reference_vs_openmm` (`reference`) – NumPy-Referenz vs. OpenMM-`CustomGBForce`
  (obc2.xml, κ > 0, ACE an/aus): Energie rel. < 1e-6; Born-Radien einzelner Atome (aus dem Selbstterm
  mit Einzelladung rekonstruiert, OpenMM stellt sie nicht bereit) rel. < 1e-6.
- `test_phase9.py::test_gb_reference_forces_fd` – Referenzkräfte vs. finite Differenzen, rel. < 1e-5.
- `test_phase9.py::test_gb_born_radii_vs_numpy` – GPU-Born-Radien vs. Referenz, rel. < 1e-5.
- `test_phase9.py::test_gb_vs_openmm` (`reference`) – isolierter Duplex (r_c größer als das Molekül):
  Gesamtenergie und Kräfte vs. OpenMM, Energie rel. < 1e-4, Kräfte < 1e-4 der größten RMS-Kraft eines Terms.
- `test_phase9.py::test_gb_cutoff_and_images_vs_numpy` – r_c < Molekülgröße und L < 2 r_c: GPU vs. Referenz
  (gleiches Switching, Bildsumme), Kräfte < 1e-4 RMS.
- `test_phase9.py::test_gb_salt_far_field` – zwei Ionen bei r ≫ B: E_C + E_GB → Debye-Hückel, rel. < 1e-3.
- `test_phase9.py::test_gb_padding_batch_determinism` – Padding ohne Beitrag, Replicas mit verschiedenen
  Topologien, κ und ε_out unabhängig und bitidentisch (Minimum-Image- und Bildsummenpfad).
- `test_phase9.py::test_gb_force_energy_consistency` – GPU-Kraft = −∇(GPU-Energie) (Richtungsableitung), rel. < 1e-3.
- `test_phase9.py::test_gb_nve` (`slow`) – NVE 10 ps, Δt = 0.5 fs ohne Constraints, r_c kleiner als das Molekül:
  Drift im Rahmen von Phase 3. (Bei 1 fs ohne Constraints driftet GB mit ≈ 1.5e-4 – Integrationsfehler, skaliert
  stark mit Δt, unabhängig von r_c; mit H-Constraints bei 1 fs gleichauf mit DH.)

### Phase 9.2 – Replica Exchange (ADR 0011, Accepted; abgenommen 2026-11-05)

**Aufgaben**
1. Plugin-Hook `set_screening` (κ_r, ε_r je Replica zur Laufzeit), `scale_velocities`.
2. `biooptomd.remd.ReplicaExchange`: Zustandstausch mit Hamiltonian-Kriterium (Kreuzenergien), Statistik,
   Checkpoint.

**Abnahmetests (vom Projektinhaber am 2026-11-05 bestätigt)**
- `test_phase9_remd.py::test_remd_exchange_mechanics` – jede Entscheidung gleich der unabhängig (frische Kontexte)
  berechneten Metropolis-Entscheidung; nach Tausch T, κ, ε je Slot getauscht (Energien gleich frischem Kontext),
  Geschwindigkeiten exakt mit sqrt(T_neu/T_alt) skaliert.
- `test_phase9_remd.py::test_remd_sampling_harmonic` (`slow`) – unabhängige harmonische Atome, 4 Zustände:
  ⟨U⟩_k = (3/2) N k_B T_k innerhalb 4σ; Akzeptanzraten vs. analytische Erwartung (Gamma-Verteilungen) innerhalb 4σ.
- `test_phase9_remd.py::test_remd_checkpoint_bitexact` – 2M Zyklen == M + Checkpoint (inkl. Austauschzustand) + M.
- `test_phase9_remd.py::test_set_screening` – set_screening wirkt auf Nonbonded (DH/GB) und Gouy-Chapman, im GB-Modus
  nicht auf die 1-4-Terme.

### Phase 9.3 – GB-neck2 (ADR 0012, Accepted; abgenommen 2026-11-05)

**Aufgaben**
1. NumPy-Referenz um GBn2 erweitern (Offset, α/β/γ je Atom, Neck-Term).
2. Kernel: Neck-Term und α/β/γ je Atom im bestehenden GB-Kernel; Bindings.
3. Builder: Parameter und Neck-Tabellen aus `implicit/gbn2.xml`, `solvent="gb-gbn2"`.

**Abnahmetests (vom Projektinhaber am 2026-11-05 bestätigt)**
- `test_phase9_gbn2.py::test_gbn2_reference_vs_openmm` (`reference`) – Energie rel. < 1e-6, Kräfte < 1e-5 RMS;
  Tabellenausrichtung geprüft.
- `test_phase9_gbn2.py::test_gbn2_reference_forces_fd` – Kräfte inkl. Neck vs. finite Differenzen, rel. < 1e-5.
- `test_phase9_gbn2.py::test_gbn2_gpu_vs_numpy` (`reference`), `::test_gbn2_cutoff_and_images_vs_numpy` – Born-Radien
  rel. < 1e-5, Energie rel. < 1e-5, Kräfte < 1e-4 RMS (Minimum-Image- und Bildsummenpfad).
- `test_phase9_gbn2.py::test_gbn2_vs_openmm` (`reference`) – Builder-Weg gesamt vs. OpenMM, Energie/Kräfte < 1e-4.
- `test_phase9_gbn2.py::test_gbn2_nve` (`slow`) – NVE wie test_gb_nve (0.5 fs), Drift < 1e-4.

- Generalized Born OBC2 (ADR 0004)
- Replica-Exchange-Moves (Temperatur-Austausch auf Host-Seite)
- `ImageChargeForce` für Metalloberflächen
- Cell-List-Strategy für > 10 k Atome
- Coarse-Grained-Kraftfelder (MARTINI, ENM für Antikörper)
- Gekoppelte MD ↔ FEM-Iteration (optische Kräfte rückgekoppelt)

---

## Phase 10 – FAM-Aptamer auf Gold: Löschung und Konstruktdesign (freigegeben 2026-12-16)

Stand 2026-12-16, Vorschlag von Claude. ADR 0013–0015 sind am 2026-12-16 vom Projektinhaber auf `Accepted` gesetzt. **Die Phase ist am 2026-12-16 vom
Projektinhaber freigegeben (aktiv, siehe `docs/STATUS.md`).** Kontext und Anweisungen: `docs/ANWENDUNGSFALL_FAM_GOLD.md`.
Abhängigkeit: QM-Daten für FAM (elliDFT Plan `Parametrisierung-Farbstoffe.md` oder ein anderes QM-Programm, Format
ADR 0015). Die Abnahmekriterien sind vom Projektinhaber bestätigt (2026-12-16); Änderungen daran nur mit Eintrag in `docs/STATUS.md`. Jede Teilphase endet
einzeln mit grünen Tests (AGENTS §2.1).

### Empfohlene Reihenfolge innerhalb Phase 10 (Vorschlag Claude, 2026-12-16)

Weil die FAM-Parameter erst aus elliDFT kommen (K1/K2 → P3 → P10 → K5, mehrere große Blöcke), hängt 10.1 am
längsten. Daher: **10.3 und 10.4** zuerst (reines Python, ohne GPU und ohne QM-Daten testbar), dann **10.2** (MCH-Wand),
**10.5** (Gegenwand) und ein erster **Proxy-Lauf ohne Farbstoff** (Höhe und Orientierung des 5′-Endes/der 5′-Endbase als
Stellvertreter für den Farbstoff, wie im Beispiel `aptamer_on_graphene`), danach **10.1**, sobald `dye.json` aus elliDFT
vorliegt, zuletzt **10.6**. Der Proxy-Lauf liefert früh die geometrische Aussage (Endhöhe gegen Sequenz, MCH, λ),
nicht aber die Farbstoff-Stapelung oder -Wandhaftung.

### Phase 10.1 – FAM-Rest und Konstruktaufbau (ADR 0015)

**Aufgaben**
1. `data/dyes/fam_c6/` mit `STRUCTURE.md` (Lieferantenstruktur), `dye.json`, `frcmod`, `lib`/`mol2`; Quelle und
   Herkunft laut ADR 0015. Dateien < 1 MB.
2. `tools/build_construct.py`: Sequenz + Konstruktparameter → Topologie aus Nukleotid-Bausteinen und FAM-Rest
   (OpenMM-ForceField-XML `fam_c6.xml`, von Hand typisiert, ADR 0015) → `builder.from_openmm`. Kein `tleap`/
   `antechamber` im Produktionsweg (Vorgabe: Drittsoftware nur für Tests); OL21-Verfügbarkeit in OpenMM vorher prüfen (OQ-24).
3. `builder.from_openmm`-Weg für Sonderrest prüfen (GB-Parameter, Neck-Index); bei Lücke Builder erweitern,
   OBC2/GBn2-Pfade unverändert lassen.
4. `builder.dye_probe(spec, dye_json)`: Gruppe und Achse des Übergangsdipols (Kabsch-Ausrichtung).
5. Referenzdaten per Skript `tests/reference/make_fam_ssdna.py` (OpenMM, expliziter Wasser-Referenzlauf kurz,
   nicht committen, AGENTS Regel 17).

**Abnahmetests (Vorschlag)**
- `test_phase10.py::test_fam_builder_vs_openmm` (`reference`) – FAM-Fragment mit angehängtem Dinukleotid:
  Energie und Kräfte aus dem Builder-Weg gegen OpenMM (Debye-Hückel und GBn2), Energie rel. < 1e-6, Kräfte
  < 1e-4 der größten RMS-Kraft eines Terms.
- `test_phase10.py::test_fam_gb_parameters` – Born-Radien und α/β/γ des Sonderrests gegen eine unabhängige
  Zuordnung der mbondi3-Regeln (Referenz in `tests/reference/`), rel. < 1e-6.
- `test_phase10.py::test_dye_probe_alignment` – Kabsch-RMSD des Referenzrahmens < 0.01 nm; berechnete Achse
  gegen die Achse im JSON < 1°; Padding und Mehrfach-Replicas unabhängig.
- `test_phase10.py::test_dye_json_schema` – Schema-Version, Einheiten, Gesamtladung = −2 (Rest) bzw. Summe der
  RESP-Ladungen auf 1e-6 e, Herkunftsfelder vorhanden.
- `test_phase10.py::test_fam_torsions_vs_qm` (`reference`, dokumentierend) – MM-Torsionsprofile gegen die QM-
  Profile in `dye.json`; Abweichung (RMSE, maximale Barriere) wird ausgegeben und in STATUS dokumentiert, kein
  automatisches Nachfitten im Test.
- `test_phase10.py::test_fam_dinucleotide_vs_explicit` (`reference`, `slow`, dokumentierend) – Verteilung des
  Abstands Farbstoff–Endbase (Stapelung) in GBn2 gegen expliziten Wasserlauf; Abweichung dokumentieren.

### Phase 10.2 – MCH-/SAM-Wand (ADR 0014)

**Aufgaben**
1. `surface.mch_wall_potential(z0, sigma_w, eps, theta, ...)` → 1D-Potential und Gradient als 2×2×n_z-Gitter.
2. `builder.add_mch_wall(ctx, ...)` über `VoxelGridForce3D`, Typauswahl (Anker/Linker `s = 0`).
3. Sensitivitätsskript für Kennwerte (θ_MCH, z_MCH): Mittel- und Maximalhöhe des Farbstoffs.

**Abnahmetests (Vorschlag)**
- `test_phase10.py::test_mch_wall_force_energy` – Kraft = −dV/dz (finite Differenzen, rel. < 1e-4); V = 0 und F = 0
  oberhalb z_MCH; stetig am Einsatz; Kraft unter F_max.
- `test_phase10.py::test_mch_wall_type_selection` – Atome mit `s = 0` (Anker, Linker) spüren nichts; andere Atome
  die berechnete Energie.
- `test_phase10.py::test_mch_wall_xy_independence` – Energie unabhängig von x/y; Box-Änderung nach dem Anlegen
  wird erkannt (Versionszähler).
- `test_phase10.py::test_mch_wall_standing_height` (`slow`) – starres Testobjekt (z. B. ssDNA, 12 nt) mit/ohne
  Wand: mittlere Endhöhe mit Wand größer; Ergebnis dokumentieren.

### Phase 10.3 – Löschmodell und Kalibrierung (ADR 0013)

**Aufgaben**
1. `biooptomd.quench`: `nset_efficiency`, `planar_mirror_efficiency`, `fluorescence_ratio(d, regime, ...)`,
   `from_table`, `fit_d0` (Least Squares mit Blockanalyse/Bootstrap), Ausgabe mit Unsicherheit.
2. Integration in `analysis`: Auswerte-Funktion aus Observer-Rohdaten (`dipole`-Ergebnis) nach F/F₀(t).

**Abnahmetests (Vorschlag)**
- `test_quench.py::test_models_analytic` – E(d₀) = 1/2 für alle n; Grenzwerte d → 0 und ∞ auf 1e-12.
- `test_quench.py::test_regimes_hand_calc` – synthetische Zeitreihe d(t): `static` und `dynamic` gegen
  Handrechnung auf 1e-12; `dynamic` und `static` stimmen für konstantes d überein.
- `test_quench.py::test_fit_recovers_d0` – synthetische Daten mit bekanntem (d₀, n) und Rauschen:
  Parameter innerhalb 4σ; Unsicherheit wächst mit dem Rauschen.
- `test_quench.py::test_from_table_interpolation` – Tabelle F/F₀(d, cos θ): Interpolation gegen analytische
  Funktion auf 1e-6.

### Phase 10.4 – Freie Energien: WHAM/MBAR und Jarzynski

**Aufgaben**
1. `analysis.wham` (1D, Umbrella-Fenster aus `HarmonicRestraintPullingForce` im Umbrella-Modus) und
   `analysis.mbar` bzw. alternativ eine Kopplung an `pymbar` (nur mit Begründung, AGENTS Regel 15).
2. `analysis.jarzynski(works, beta)`, Fehlerabschätzung per Bootstrap.
3. Skript für Zug-/Umbrella-Läufe an Konstrukten (Gedankenexperiment „Endabstand ändern“).

**Abnahmetests (Vorschlag)**
- `test_analysis.py::test_wham_harmonic` – unabhängige harmonische Atome, mehrere Fenster: PMF gegen analytisch
  innerhalb 4σ (Blockanalyse).
- `test_analysis.py::test_wham_double_well` (`slow`) – bekannte Doppelmulde (analytisches Potential über
  `VoxelGridForce3D`): Barriere innerhalb 4σ.
- `test_analysis.py::test_jarzynski_gaussian` – Gauß-verteilte Arbeiten: ΔF = ⟨W⟩ − βσ²/2 innerhalb 4σ.

### Phase 10.5 – Gegenwand („Bakterium“) als Potentialfeld

**Aufgaben**
1. `voxel.slab_potential(z_surface, height, kind=...)`: obere Wand über der Aptamerschicht (sterisch rein
   repulsiv; optional exponentielle Abstoßung für DLVO-artige Elektrostatik, Parameter aus Debye-Länge).
2. Skript, das die Höhe h der Gegenwand vorgibt (statisch und langsam herangefahren) und die Fluoreszenz-
   Observable F/F₀(h) ausgibt.

**Abnahmetests (Vorschlag)**
- `test_phase10.py::test_slab_potential_force` – Kraft = −dV/dz (FD, rel. < 1e-4); Wirkung nur auf Atome mit
  `s ≠ 0`.
- `test_phase10.py::test_slab_compression` (`slow`) – Gegenwand komprimiert die Aptamerschicht: mittlere
  Atomhöhe nimmt mit abnehmender Wandhöhe ab (monoton, 4σ).

### Phase 10.6 – Screening-Workflow

**Aufgaben**
1. `tools/screen_constructs.py`: CSV (Name, Sequenz, Linker, θ_MCH, Faltungsvorgabe) → Batch aus Konstrukten
   (ADR 0005, verschiedene Topologien) → Lauf mit/ohne REMD → Tabelle: ⟨d⟩, Verteilung von d, ⟨cos θ⟩, F/F₀
   (ADR 0013), Faltungskennwerte (Endabstand, Anteil nativer Basenpaare), Unsicherheiten.
2. Prüfen, ob `ReplicaExchange` mehrere unabhängige Gruppen (Konstrukt × Temperaturleiter) in einem Kontext
   unterstützt; falls nein, ADR/Erweiterung vorschlagen, nicht stillschweigend umgehen.
3. Beispiel `examples/fam_aptamer_on_gold/` (ersetzt für diesen Anwendungsfall `aptamer_on_graphene`).

**Abnahmetests (Vorschlag)**
- `test_phase10.py::test_screen_smoke` (`slow`) – 2 Konstrukte × 4 Replicas, 100 ps: endliche, normierte
  Ausgaben, d > 0, Statusbits = 0, Wiederholung mit gleichem Seed bitidentisch.
- `test_phase10.py::test_screen_batch_independence` – Ergebnis eines Konstrukts unabhängig von den übrigen im
  Batch (Test aus ADR 0005 erweitert).

### Gesamtabnahme Phase 10
- `pytest` gesamt grün auf der Referenz-GPU (RTX 6000 Ada), `compute-sanitizer memcheck` ohne Fehler auf den neuen
  GPU-Tests (Wand, Gegenwand).
- Dokumentationsteil: Sensitivitätsstudie über λ (OQ-05), θ_MCH, Ankerhöhe (±0,05 nm, OQ-07), mit Aussage, welche
  Konstruktreihenfolge davon abhängt (Rangstabilität) und welche nicht.
- `docs/STATUS.md`, `docs/OPEN_QUESTIONS.md` (OQ-18 bis OQ-23) aktualisiert.

### Nicht im Umfang von Phase 10
- Bindung an das Bakterium (Zielmodell), Variante 2 (SIA mit komplementärem Fangstrang auf Gold), vollständige
  Elektrodynamik der Löschung, plasmonische Fluoreszenzverstärkung, `ImageChargeForce` (OQ-16, nur als
  Fehlerquelle dokumentieren), explizite MCH-Moleküle, Cell-List.
