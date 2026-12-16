# Anwendungsfall: FAM-markiertes Thiol-Aptamer auf Gold (Fluoreszenzlöschung)

Stand: 2026-12-16 (Planung von Claude; ADR und Phase vom Projektinhaber am selben Tag bestätigt). Dieses Dokument ist die
Arbeitsgrundlage für Phase 10 (`docs/ROADMAP.md`) und verbindet BioOptoMD mit dem Schwesterprojekt
**elliDFT** (`github.com/PhotonPower/elliDFT`, Plan: `docs/Parametrisierung-Farbstoffe.md` dort).

## 1. Ziel und Fragestellung

Legionellen sollen mit Aptameren auf Gold nachgewiesen werden. Der direkte plasmonische Nachweis ganzer Bakterien
ist begrenzt (geringe Feldreichweite, ähnlicher Brechungsindex, langsamer Stofftransport). Als Ausleseweg wird eine
**Fluoreszenzlöschung durch Gold** untersucht. Ausgangspunkt sind **veröffentlichte Aptamere** (Entscheidung des
Projektinhabers, 2026-12-16): AY-19 (Startkandidat), AY-29, R10C5 (Benchmark, patentiert), optional S29. Für keines ist eine
Konformationsänderung beim Binden belegt; das ist Teil der Weiterentwicklung im Labor (Laborplan des Projektinhabers, nicht im Repository) und nicht Gegenstand des Codes.

- **Variante 1 (Schalter):** Das Aptamer ist an Gold gebunden (3′-Thiol), trägt 5′-6-FAM, und der Farbstoff ist
  im ungebundenen Zustand durch das Gold gelöscht. Bindet das Bakterium, soll sich der Farbstoff vom Gold
  entfernen und die Fluoreszenz ansteigen.
- **Variante 2 (SIA):** Freie, nicht an Bakterien gebundene Aptamere werden an einen komplementären Strang auf
  dem Gold gebunden; dort löscht das Gold den Farbstoff.

Die Simulation soll **nicht** die Bindung an das Bakterium berechnen (Ziel unbekannt, µm-Objekt). Sie soll
beantworten:

1. Welche Konstrukte (Sequenz, Linker, MCH-Bedeckung) halten den Farbstoff im ungebundenen Zustand nahe am Gold
   (hohe Grundlöschung) und haben eine eindeutige Faltung?
2. Wie groß ist die Abstandsänderung, die ein Schalten mindestens bewirken müsste (Obergrenze, Gedankenexperiment
   mit festgehaltenen/gezogenen Abschnitten)?
3. Wie empfindlich sind die Ergebnisse gegen die schwach bekannten Parameter (Goldwand λ, MCH, Ankerhöhe)?

Die Antworten sind **relative Vergleiche zwischen Konstrukten**; Absolutwerte werden erst durch eine
Messung (Abstandsreihe, §4) belastbar.

## 2. Arbeitsteilung der Projekte

| Aufgabe | Projekt | Stand |
|---|---|---|
| Übergangsdipolachse von FAM (TD-DFT), α(ω) für Optik-Tabellen | elliDFT | heute möglich, Plan K0 |
| ESP-Punkte, RESP-Fit, relaxierte Torsionsscans, C-PCM | elliDFT (Eigenimplementierung) | fehlt in elliDFT, Plan K1–K4 |
| FAM-Rest, Konstruktaufbau, MD auf Gold, Observer | BioOptoMD | Phase 10.1 |
| MCH-Rückfüllschicht | BioOptoMD | Phase 10.2 (ADR 0014) |
| Löschmodell, Kalibrierung, PMF/WHAM | BioOptoMD (Python) | Phase 10.3/10.4 (ADR 0013) |
| Gegenwand („Bakterium“), Screening-Workflow | BioOptoMD | Phase 10.5/10.6 |
| Abstandsreihe auf Gold, Oligobestellung | Labor (Projektinhaber) | siehe §4 |

**Vorgabe des Projektinhabers (2026-12-16): alles wird selbst implementiert, Drittsoftware nur für Tests.** QM-Daten
für die Produktionsparameter kommen deshalb nur aus elliDFT; PySCF, ORCA, AmberTools u. Ä. dienen als Referenz in Tests.
**Gold wird in keinem DFT-Schritt gerechnet** (elliDFT kann nur H bis Cl); die Löschung wird im Modell
(ADR 0013) behandelt und experimentell kalibriert.

## 3. Konstrukt (vorgeschlagen, zu bestätigen)

- Orientierung **5′-6-FAM … 3′-Thiol** als Ausgangskonstrukt. Die veröffentlichten Bindungsstudien nutzten 5′-FAM bzw.
  5′-FITC; ob Farbstoff und Thiol an diesen Positionen die Bindung stören, ist nicht gezeigt. Die Markierungsposition
  (5′, 3′, intern) ist daher eine Variable der Konstruktfamilie, kein Fixpunkt.
- Jedes Konstrukt in zwei Längen: nur Zufallsregion und mit Primerbereichen. Ob die Primerbereiche zur Bindung beitragen,
  ist offen (Xiong et al. vermuten es für S-Aptamere).
- Linker und Thiolmodifikation (C3 oder C6) laut Datenblatt des Lieferanten, vor Parametrisierung als
  `data/dyes/fam_c6/STRUCTURE.md` festhalten (ADR 0015).
- Kontrollen für die Simulation und das Experiment: ohne Thiol, ohne FAM, gekürzte Sequenz, Scramble
  oder zufällige Sequenz gleicher Länge und Zusammensetzung.

## 4. Experimentelle Kalibrierung (Labor, nicht Teil des Codes)

Ohne sie bleibt das Löschmodell qualitativ:

1. **Abstandsreihe:** FAM-markierte Thiol-DNA mit starren Abstandshaltern (doppelsträngige DNA verschiedener
   Länge, z. B. 5 bis 40 Basenpaare) auf einem Goldfilm gleicher Herstellung wie der Sensorchip,
   MCH-rückgefüllt. Fluoreszenz gegen Abstand liefert d₀, n und δ_ref (ADR 0013).
2. **Grundlöschung** der interessierenden Aptamere gegen die Abstandsreihe und gegen ein Konstrukt ohne Gold
   (Referenzfluoreszenz F₀).
3. **Einflussgrößen:** pH (Fluorescein ist pH-empfindlich, pKa um 6,4), Salz, Temperatur, Bleichen.
4. **Goldfilm:** Dicke, Rauigkeit und Kristallinität angeben; die Wand im Modell ist ein glatter
   Au(111)-Halbraum (ADR 0007).

## 5. Anweisungen für Agenten (verbindlich zusätzlich zu `AGENTS.md`)

1. **Reihenfolge:** Phase 10 ist seit 2026-12-16 freigegeben (`docs/STATUS.md`), ebenso die Abnahmekriterien;
   ADR 0013–0015 sind `Accepted`. Gearbeitet wird in der Reihenfolge der ROADMAP („Empfohlene Reihenfolge
   innerhalb Phase 10“). Abhängigkeiten von elliDFT (`dye.json`) blockieren nur 10.1, nicht die übrigen Teilphasen.
2. **Kein Raten bei Chemie:** Die Struktur von FAM-Linker und Thiolmodifikation kommt vom Lieferanten-Datenblatt.
   Ohne dieses Dokument keine Parametrisierung (Eintrag in `docs/OPEN_QUESTIONS.md`, OQ-18).
3. **Parameter nicht wegkalibrieren:** d₀, n, δ_ref, λ, θ_MCH, ε_MCH sind Kalibrier- bzw. Scanparameter. Sie
   werden aus Messdaten gefittet und mit Unsicherheit ausgegeben, nie so lange verändert, bis ein gewünschtes
   Ergebnis erscheint. Ein Test wird nicht durch Lockern der Toleranz grün (AGENTS §4).
4. **Ergebnisse als relative Vergleiche formulieren,** solange keine Abstandsreihe vorliegt. Berichte nennen
   immer: Kraftfeld (OL21 + GAFF2-Rest), GB-Modell, Wandparameter, λ, θ_MCH, Ankerhöhe, Sampling (Länge,
   Replicas, Austauschrate, Autokorrelation).
5. **Grenzen offen benennen:** implizites Wasser ohne dielektrische Grenze am Gold (OQ-16), Platzhalter für
   Goldparameter (OQ-05), GBn2 + OL21 nicht validiert (OQ-15), kein Zielmodell für das Bakterium.
6. **Datenherkunft:** Jede Datei in `data/dyes/` trägt Programm, Version/Commit, Methode, Basis, Lösungsmittel
   und Quelle der Geometrie (ADR 0015). QM-Eingaben ohne diese Angaben werden nicht übernommen.
7. **Keine Rechnungen mit unverifizierten Literaturwerten als Fakten:** Zahlen aus dem Gedächtnis (NSET-
   Exponenten, d₀, Lebensdauer von Fluorescein) sind in `OPEN_QUESTIONS.md` (Checkliste) als `[ ]` zu führen und
   vor der Verwendung an der Quelle zu prüfen.
8. **Zusammenarbeit mit elliDFT:** Schnittstelle ist ausschließlich das Datenformat aus ADR 0015. Änderungen am
   Schema brauchen einen ADR-Eintrag hier und einen Eintrag in `docs/Entscheidungen.md` dort.
9. **Drittsoftware:** Weder Produktionsparameter noch Produktionsergebnisse werden mit Drittsoftware erzeugt.
   Referenzrechnungen in Tests sind erlaubt und als `reference` zu markieren. Zweifelsfälle (Parametertabellen als
   Daten, OpenMM als Eingabeleser) nicht selbst entscheiden, sondern in `OPEN_QUESTIONS.md` (OQ-24) eintragen.
10. **Statusübergabe:** Am Ende jeder Sitzung `docs/STATUS.md` aktualisieren (AGENTS §2.4), mit Commit-Hashes,
   offenen Punkten und dem nächsten konkreten Schritt.

## 6. Offene Entscheidungen des Projektinhabers (Auswahl)

- (erledigt 2026-12-16) Bestätigung der Teilphasen 10.1–10.6 und der Abnahmekriterien; ADR 0013–0015 sind angenommen.
- Lieferantenstruktur von FAM und Thiolmodifikation; pH- und Salzbedingungen des Sensors; Goldfilmspezifikation.
- Ob die Abstandsreihe (§4) im Labor durchgeführt wird und wann.
- Ob Variante 2 (SIA) in Phase 10 mitgeplant wird (aktuell nur Variante 1 im Umfang).
- Zugang zur Referenz-GPU (RTX 6000 Ada) für die Abnahmeläufe.
