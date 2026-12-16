# ADR 0015: Farbstoff-Aptamer-Konstrukte – Daten, Herkunft und Aufbau-Pipeline

- **Status:** Proposed (Vorschlag Claude, 2026-12-16; Projektinhaber hat nicht entschieden)
- **Datum:** 2026-12-16
- **Bezug:** OQ-03, OQ-18, OQ-01/02, ADR 0005 (Topologie pro Replica), ADR 0010/0012 (GB), `docs/ANWENDUNGSFALL_FAM_GOLD.md`

## Kontext
Das Ziel sind Simulationen von DNA-Aptameren mit 5′-6-FAM und 3′-Thiol auf Gold. Der Farbstoff ist als Standard-
Kraftfeldrest nicht verfügbar (OQ-03: AMBER-DYES enthält laut Review 2 keine Linker zu Nukleinsäuren; ob Fluorescein
enthalten ist, wurde nicht geprüft). Der Rest muss parametrisiert werden. Die QM-Eingaben (Ladungen, Torsionen,
Übergangsdipol) kommen aus dem Schwesterprojekt elliDFT oder aus einem anderen QM-Programm.

## Entscheidung
1. **Chemie des Konstrukts** wird vor jeder Parametrisierung als Dokument festgehalten
   (`data/dyes/fam_c6/STRUCTURE.md` mit Strukturformel/SMILES, Quelle: Datenblatt des Oligo-Lieferanten):
   5′-6-FAM mit dem vom Lieferanten verwendeten Linker, 3′-Thiolmodifikation (C3 oder C6) im reduzierten,
   am Gold gebundenen Zustand (Thiolat). Protonierungszustand von FAM: Dianion (pH > 7, Phenolat und
   Carboxylat), Gesamtladung des Rests −2 plus Phosphat.
2. **Parameterquelle:** GAFF2 für Typen und Bindungsparameter, RESP-Ladungen aus QM am gekappten Fragment
   (Anschlussatome an die DNA-Konvention angepasst), relevante Torsionen (Xanthen–Phenyl, Amid, Linkerkette)
   per QM-Scan nachgefittet. Ergebnis: `frcmod`, `lib`/`mol2` und ein JSON mit Herkunft.
3. **Datenformat `data/dyes/<name>/dye.json`** (Schema-Version 1), von beiden Projekten verwendet:
   ```
   {
     "schema": 1, "name": "fam_c6", "charge": -2,
     "atoms": [{"name": "...", "element": "...", "xyz_nm": [x,y,z], "resp_charge": q}],
     "probe": {"group_atoms": ["..."], "axis_atoms": ["...","..."],
               "transition_dipole_unit": [ux,uy,uz], "state": "S1",
               "reference_frame_atoms": ["..."]},
     "torsion_scans": [{"dihedral": ["..","..","..",".."], "angles_deg": [...],
                        "energy_kj_mol": [...], "relaxed": true}],
     "alpha": {"wavelength_nm": [...], "isotropic_nm3": [...]},
     "provenance": {"program": "...", "version": "...", "functional": "...", "basis": "...",
                    "solvent": "...", "geometry_source": "...", "date": "YYYY-MM-DD"}
   }
   ```
   Einheiten wie `UNITS_AND_CONVENTIONS.md` (nm, kJ/mol, e). Dateien bleiben unter 1 MB (AGENTS Regel 17).
4. **Aufbau-Pipeline** (`tools/build_construct.py`, Python): Sequenz + Konstruktparameter (Linker, Thiol,
   Kappe) → `tleap` (OL21 + GAFF2 + Dye-frcmod, `set default PBradii mbondi3`) → `prmtop/inpcrd` →
   OpenMM `AmberPrmtopFile` → `builder.from_openmm` → `build_context`. AmberTools ist **Werkzeug**, nicht
   Laufzeitabhängigkeit des Kerns; Eintrag in `environment.yml` mit Begründung im PR (AGENTS Regel 15).
5. **Startstruktur:** 3D-Struktur aus Sekundärstrukturvorhersage (NUPACK/mfold, extern) und Aufbau in `tleap`
   oder aus einer vorgegebenen PDB. Das Werkzeug erzwingt keine bestimmte Faltung; der Nutzer gibt sie vor
   (z. B. gestreckt, Haarnadel).
6. **Sonderrest in GB:** Der Aufbau prüft, dass der Builder für den Sonderrest GBn2-Parameter (mbondi3,
   α/β/γ, Neck-Index) aus dem `prmtop`-Weg erhält. Falls die OpenMM-GB-Kraft für den Sonderrest keine passenden
   Parameter liefert, wird der Builder erweitert (Phase 10.1) und ein Test belegt die Gleichheit gegen OpenMM.
7. **Dipolgruppe:** `builder.dye_probe(spec, dye_json)` richtet den Referenzrahmen des JSON per Kabsch an den
   Atomen des Konstrukts aus und liefert die CSR-Eingaben für `add_dipole_tracker` (Gruppe = Xanthenkern,
   Achse = Atompaar mit der kleinsten Abweichung zur Dipolrichtung).

## Alternativen
- **AMBER-DYES verwenden:** fertige Parameter für andere Farbstoffe (Cy, Alexa, ATTO); Fluorescein und
  Linker zur DNA sind nicht belegt. Bei einem Wechsel des Farbstoffs bleibt die Pipeline gültig.
- **CGenFF/CHARMM:** anderes Kraftfeld als OL21, Mischung unerwünscht.
- **Farbstoff als reiner Punkt/Kugel:** verliert Orientierung und Größe, die für Löschung und Stapelung zählen.

## Konsequenzen
- Neue Abhängigkeit für Werkzeuge: AmberTools (conda-forge `ambertools`).
- Reproduzierbarkeit: jede `dye.json` trägt Programm, Version, Methode und Quelle der Geometrie.
- Validierung (ROADMAP Phase 10.1): Torsionsprofile MM gegen QM, Abstandsverteilung Farbstoff–Endbase gegen
  Rechnung in explizitem Wasser (Referenzlauf, `reference`). Abweichungen werden **dokumentiert, nicht
  wegkalibriert** (AGENTS §4).
