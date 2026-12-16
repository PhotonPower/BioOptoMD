# ADR 0015: Farbstoff-Aptamer-Konstrukte – Daten, Herkunft und Aufbau-Pipeline

- **Status:** Proposed (Vorschlag Claude, 2026-12-16; Projektinhaber hat nicht entschieden)
- **Datum:** 2026-12-16 (Revision 1 am selben Tag nach Vorgabe des Projektinhabers: Eigenimplementierung, Drittsoftware nur für Tests)
- **Bezug:** OQ-03, OQ-18, OQ-01/02, ADR 0005 (Topologie pro Replica), ADR 0010/0012 (GB), `docs/ANWENDUNGSFALL_FAM_GOLD.md`

## Kontext
Das Ziel sind Simulationen von DNA-Aptameren mit 5′-6-FAM und 3′-Thiol auf Gold. Der Farbstoff ist als Standard-
Kraftfeldrest nicht verfügbar (OQ-03: AMBER-DYES enthält laut Review 2 keine Linker zu Nukleinsäuren; ob Fluorescein
enthalten ist, wurde nicht geprüft). Der Rest muss parametrisiert werden. Die QM-Eingaben (Ladungen, Torsionen,
Übergangsdipol) kommen **ausschließlich aus dem Schwesterprojekt elliDFT**. Vorgabe des Projektinhabers
(2026-12-16): alles wird selbst implementiert, Drittsoftware dient nur für Tests (Referenzrechnungen,
Vergleiche), nicht zur Erzeugung von Produktionsparametern.

## Entscheidung
1. **Chemie des Konstrukts** wird vor jeder Parametrisierung als Dokument festgehalten
   (`data/dyes/fam_c6/STRUCTURE.md` mit Strukturformel/SMILES, Quelle: Datenblatt des Oligo-Lieferanten):
   5′-6-FAM mit dem vom Lieferanten verwendeten Linker, 3′-Thiolmodifikation (C3 oder C6) im reduzierten,
   am Gold gebundenen Zustand (Thiolat). Protonierungszustand von FAM: Dianion (pH > 7, Phenolat und
   Carboxylat), Gesamtladung des Rests −2 plus Phosphat.
2. **Parameterquelle:** Atomtypen und Bindungs-/LJ-Parameter des FAM-Rests werden **von Hand zugeordnet** (GAFF2-
   Parametertabellen als Daten, Quelle und Version im JSON; ob die Tabellen frei weitergegeben werden dürfen, ist
   vor dem Commit zu prüfen, OQ-24). Es gibt keine automatische Typzuordnung durch Drittsoftware. RESP-Ladungen
   kommen aus elliDFT (K2), am gekappten Fragment, Anschlussatome an die DNA-Konvention angepasst; relevante
   Torsionen (Xanthen–Phenyl, Amid, Linkerkette) aus relaxierten elliDFT-Scans (K3) nachgefittet. Ergebnis:
   OpenMM-ForceField-XML des Rests (`fam_c6.xml`) und ein JSON mit Herkunft.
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
4. **Aufbau-Pipeline** (`tools/build_construct.py`, Python, eigene Implementierung): Sequenz + Konstruktparameter
   (Linker, Thiol, Kappe) → Topologie aus Nukleotid-Bausteinen plus FAM-Rest → OpenMM `ForceField`/`Modeller`
   (die vorhandene Eingangsschnittstelle `builder.from_openmm`, Phase 7; OpenMM ist dort schon Abhängigkeit)
   → `build_context`. `tleap`, `antechamber`, `parmchk2` werden **nicht** im Produktionsweg verwendet; sie
   dürfen in Referenztests vorkommen. Welche OL21-Parameter OpenMM mitliefert und ob der Aufbau der 3D-Startstruktur
   ohne `tleap` ausreicht, ist vor Phase 10.1 zu prüfen (OQ-24); notfalls OL15 mit Kennzeichnung.
5. **Startstruktur:** aus einer vorgegebenen PDB oder, in Phase 10.1 zu entwickeln, aus einem eigenen einfachen
   Aufbau (gestreckter Einzelstrang aus Nukleotid-Bausteinen, Haarnadel aus vorgegebenen Basenpaaren). Eine
   Sekundärstrukturvorhersage (NUPACK/mfold) liefert höchstens die Paarliste als Eingabe und ist keine
   Produktionsabhängigkeit. Das Werkzeug erzwingt keine bestimmte Faltung; der Nutzer gibt sie vor.
6. **Sonderrest in GB:** Der Aufbau prüft, dass der Builder für den Sonderrest GBn2-Parameter (mbondi3,
   α/β/γ, Neck-Index) über das ForceField-XML des Rests erhält (OpenMM-GB-Kraft, `implicit/gbn2.xml` kennt nur
   Standardtypen; der Rest braucht Einträge für seine Atomklassen). Fehlen sie, werden sie von Hand ergänzt
   (mbondi3-Regeln, dokumentiert) bzw. der Builder erweitert (Phase 10.1); ein Test belegt die Gleichheit gegen
   OpenMM.
7. **Dipolgruppe:** `builder.dye_probe(spec, dye_json)` richtet den Referenzrahmen des JSON per Kabsch an den
   Atomen des Konstrukts aus und liefert die CSR-Eingaben für `add_dipole_tracker` (Gruppe = Xanthenkern,
   Achse = Atompaar mit der kleinsten Abweichung zur Dipolrichtung).

## Alternativen
- **Automatische Typzuordnung mit `antechamber`/`tleap`:** bequem, widerspricht aber der Vorgabe
  „Drittsoftware nur für Tests“. Verworfen für Produktion, erlaubt als Referenz in Tests.
- **AMBER-DYES verwenden:** fertige Parameter für andere Farbstoffe (Cy, Alexa, ATTO); Fluorescein und
  Linker zur DNA sind nicht belegt. Bei einem Wechsel des Farbstoffs bleibt die Pipeline gültig.
- **CGenFF/CHARMM:** anderes Kraftfeld als OL21, Mischung unerwünscht.
- **Farbstoff als reiner Punkt/Kugel:** verliert Orientierung und Größe, die für Löschung und Stapelung zählen.

## Konsequenzen
- Keine neue Abhängigkeit im Produktionsweg. AmberTools nur optional in Referenztests (`reference`), dann mit
  Eintrag in `environment.yml` und Begründung im PR (AGENTS Regel 15).
- Reproduzierbarkeit: jede `dye.json` trägt Programm, Version, Methode und Quelle der Geometrie.
- Validierung (ROADMAP Phase 10.1): Torsionsprofile MM gegen QM, Abstandsverteilung Farbstoff–Endbase gegen
  Rechnung in explizitem Wasser (Referenzlauf, `reference`). Abweichungen werden **dokumentiert, nicht
  wegkalibriert** (AGENTS §4).
