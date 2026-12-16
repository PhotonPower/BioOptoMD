# ADR 0013: Fluoreszenzlöschung durch Gold (Auswertemodell, kein Kraftfeldterm)

- **Status:** Proposed (Vorschlag Claude, 2026-12-16; Projektinhaber hat nicht entschieden)
- **Datum:** 2026-12-16
- **Bezug:** `docs/ANWENDUNGSFALL_FAM_GOLD.md`, OQ-19, OQ-23, ADR 0007 (Lage von z = 0, z_top), PHYSICS_MODEL §6.1

## Kontext
Anwendungsfall: ein Aptamer trägt am einen Ende ein Thiol (Bindung an Gold) und am anderen 6-FAM. Die
Fluoreszenz soll durch das Gold gelöscht werden, solange der Farbstoff nahe an der Oberfläche liegt; die
Frage ist, welche Konstrukte (Sequenz, Linker, MCH-Bedeckung) im ungebundenen Zustand stark gelöscht sind und
welche Abstandsänderung ein Schaltvorgang bewirken müsste.

Die Löschung ist ein optischer Prozess (Energietransfer an Metallelektronen, Änderung der strahlenden Rate
durch das Metall) und **nicht** Teil der klassischen Kräfte. Sie beeinflusst die Dynamik nicht. BioOptoMD
liefert bereits die Observablen (Höhe des Farbstoffs d(t) über der Oberfläche, cos θ des Übergangsdipols,
`DipoleAndDistanceTracker`). Es fehlt die Abbildung von (d, θ) auf eine relative Fluoreszenz F/F₀.

## Entscheidung
1. **Reine Nachbearbeitung in Python**, neues Modul `biooptomd.quench`. Kein Kernel, keine Rückwirkung auf
   die Trajektorie. Eingabe sind die Observer-Rohzeitreihen (nm).
2. **Modellfamilie wählbar, Voreinstellung NSET-artig:**
   `E(d) = 1 / (1 + (d/d₀)ⁿ)` mit n = 4 (Voreinstellung), `F/F₀ = 1 − E`. d₀ [nm] und n sind Parameter,
   keine Konstanten des Programms. Zweite Variante: Planarspiegelmodell (n = 3) als Option. Eine
   vollständige elektrodynamische Rechnung (Chance-Prock-Silbey, Schichtsysteme mit Au-Dielektrizitäts-
   funktion) ist **nicht** Teil dieser Phase; die Schnittstelle erlaubt, eine Tabelle F/F₀(d, cos θ) aus
   einem Solver zu übergeben (`quench.from_table`).
3. **Abstandsdefinition:** d = z(R_F) − z_ref, mit R_F = Schwerpunkt der Fluorophorgruppe (Xanthenkern von FAM,
   ADR 0015) und z_ref = z_top + δ_ref. δ_ref (Offset zwischen oberster Atomlage und effektiver
   Löschebene) ist ein Parameter mit Voreinstellung 0 und Teil der Kalibrierung. So bleibt die
   Konvention von ADR 0007 (alle Höhen relativ zu z_top) erhalten.
4. **Mittelung:** Der Farbstoff bewegt sich auf der ns-Skala, die Fluoreszenzlebensdauer von Fluorescein liegt
   in derselben Größenordnung (Literaturwert etwa 4 ns, vor Verwendung zu belegen). Daher beide Grenzfälle
   ausgeben: `static` (Mittel von F/F₀ über Schnappschüsse, Farbstoff „eingefroren“) und `dynamic`
   (Mittel der Löschrate k_q(d) = k_f·E/(1−E), danach F/F₀ = k_f/(k_f + k₀ + ⟨k_q⟩)), analog zu den
   FRET-Regimen in `analysis.fret_efficiency`. k_f, k₀ sind Eingaben.
5. **Orientierung:** Das Modell ist zunächst isotrop in θ. cos θ wird mitgeführt und ausgegeben, damit ein
   orientierungsabhängiges Modell (aus der Tabelle) nachrüstbar ist.
6. **Kalibrierung:** `quench.fit_d0(d_distributions, f_measured)` passt (d₀, n, optional δ_ref) an eine
   gemessene Reihe F/F₀ gegen Konstrukt an (starre Abstandshalter, siehe Anwendungsfall §4). Unsicherheiten
   über Blockanalyse (`analysis.block_analysis`) und Bootstrap über Replicas.
7. **Ausdrücklich nicht modelliert:** Plasmonische Verstärkung (Metall-verstärkte Fluoreszenz) und die
   Anregungsabschwächung durch Gold bei etwa 495 nm. Beide hängen von der Nanostruktur ab. FAM liegt im Bereich
   der Interbandabsorption von Gold; der Löschanteil ist daher groß und das Modell ist für FAM der einfache Fall.

## Alternativen
- **Löschung als zusätzliche Kraft/Observer im GPU-Kern:** keine Rückwirkung nötig, Aufwand und Testlast ohne
  Nutzen. Verworfen.
- **Ab-initio-Elektrodynamik (FDTD/BEM mit Farbstoff als Dipol):** wäre genauer, braucht aber die
  Gold-Nanostruktur und gehört in den Solver-Teil (Lumerical-Modell des Projekts). Als Tabellenschnittstelle
  offen gehalten.
- **d₀ aus der Literatur fest einbauen:** Werte hängen von Goldfilm, Wellenlänge und Modell ab und sind hier
  nicht verifiziert. Verworfen; d₀ wird kalibriert.

## Konsequenzen
- Neue Tests (ROADMAP Phase 10.3): Modellformeln gegen analytische Werte, Mittelungsregime gegen
  Handrechnung, Fit gegen synthetische Daten mit bekanntem d₀.
- Ohne die experimentelle Abstandsreihe bleiben Absolutwerte F/F₀ qualitativ; **relative Vergleiche zwischen
  Konstrukten** sind das belastbare Ergebnis.
- Literaturangaben zu NSET und Planarspiegelmodell stehen bisher nur aus dem Gedächtnis in
  `docs/OPEN_QUESTIONS.md` (Checkliste) und müssen vor der Umsetzung eingesehen werden.
