# OQ-29 Kalibrierung – Auftrag für den Server (RTX 6000 Ada, Linux)

Dieser Auftrag ist für einen Agenten in einer tmux-Konsole auf dem Server. Er baut das Projekt,
prüft es kurz und startet die langen Läufe der Stufen A und B (Plan: `docs/OPEN_QUESTIONS.md`
§OQ-29). Code und Tests werden **nicht** geändert; bei Fehlern abbrechen und berichten.

## 1. Umgebung

Nur conda-forge verwenden (Lehre aus PR #8: kein `defaults`-Kanal, sonst greifen die
Anaconda-Nutzungsbedingungen):

```bash
git clone https://github.com/PhotonPower/BioOptoMD.git && cd BioOptoMD   # oder: git fetch
git checkout phase-11/cg-adr && git pull
conda config --remove channels defaults 2>/dev/null; conda config --add channels conda-forge
# einmalig; bestehende Umgebung stattdessen: conda env update -f environment.yml
conda env create -f environment.yml --override-channels -c conda-forge
conda activate biooptomd               # enthält openmm, parmed, pdbfixer (neu für OQ-29)
pip install -v -e . --no-build-isolation
nvidia-smi                             # GPU frei? Andere Jobs notieren
```

Bei mehreren GPUs alle folgenden Befehle mit `CUDA_VISIBLE_DEVICES=<Nummer>` auf die RTX 6000 Ada
legen.

## 2. Kurzprüfung (wenige Minuten)

```bash
pytest -q tests/python/test_umbrella.py tests/python/test_oq29_example.py
```

Alle Tests müssen bestehen (zusammen ≈ 5 min). Optional als Kontrolllauf der Engine auf dieser
Karte (STATUS, nächster Schritt 4): `pytest -q -m "not slow"`.

## 3. Lange Läufe immer losgelöst starten

Lange Befehle **nie** im eigenen Shell-Werkzeug im Vordergrund laufen lassen (Timeout,
Sitzungsende). Stattdessen je Prozess eine eigene tmux-Sitzung mit aktivierter Umgebung, Log
und Exit-Marker; diese Hilfsfunktion einmal in der Shell definieren:

```bash
cd ~/BioOptoMD   # Pfad des Klons
mkdir -p logs runs
CONDA_SH=$(conda info --base)/etc/profile.d/conda.sh
start() {  # start <Name> <Argumente für residue_pmf.py ...>
  local name=$1; shift
  local gpu=${CUDA_VISIBLE_DEVICES:+export CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES;}
  tmux new-session -d -s "$name" "bash -c 'set -o pipefail; cd $PWD; $gpu \
    source $CONDA_SH && conda activate biooptomd && \
    python examples/oq29_calibration/residue_pmf.py $* 2>&1 | tee -a logs/$name.log; \
    echo EXIT \$? >> logs/$name.log'"
}
```

(Eine neue tmux-Sitzung erbt die Umgebung des tmux-Servers, nicht die dieser Shell; deshalb
werden `conda.sh` und `CUDA_VISIBLE_DEVICES` ausdrücklich übergeben.) Vor dem ersten echten Lauf
einmal prüfen: `start t0 --help; sleep 5; cat logs/t0.log` zeigt die Hilfe und `EXIT 0`.

Fortschritt nur mit `tail -n 3 logs/*.log` prüfen (eine Zeile je ns und Lauf), nicht im
Vordergrund warten. `EXIT 0` am Ende eines Logs = fertig; `EXIT` ≠ 0 = Fehler, Log berichten.
Ein abgebrochener Lauf wird mit **demselben** Befehl neu gestartet und setzt bitgleich aus
`checkpoint.npz` fort. Bleibt nach einem Absturz `runs/…/lock` liegen, die Datei löschen, wenn
kein Prozess mehr auf dem Verzeichnis läuft (`tmux ls`).

## 4. Durchsatztest (≈ 5 min)

```bash
rm -rf runs/probe*
start p1 --residues PHE --lam 0.3 --ns 0.5 --out runs/probe1
# nach EXIT 0 in logs/p1.log:
start p2a --residues PHE --lam 0.3 --ns 0.5 --out runs/probe2a
start p2b --residues PHE --lam 0.3 --ns 0.5 --out runs/probe2b
# nach beiden EXIT 0:
for x in a b c d; do start p4$x --residues PHE --lam 0.3 --ns 0.5 --out runs/probe4$x; done
grep "ns/Tag" logs/p*.log | tail -n 20
```

Je Prozesszahl (1, 2, 4) die Summe der letzten `… ns/Tag je Replica`-Werte notieren. Die Systeme
sind klein (171 Replicas à 20–40 Atome), eine GPU ist mit einem Prozess nicht ausgelastet. Für die
Stufen die Prozesszahl mit dem höchsten Gesamtdurchsatz verwenden (unten für 3 bzw. 4 Prozesse
aufgeteilt; bei anderer Zahl die Residuen entsprechend umverteilen).

## 5. Stufe A: λ_atom an Ace-Phe-NMe, Gegenprobe Ser/Gly

```bash
start A1 --residues PHE --lam 0.2 0.25 0.3 --ns 20 --out runs/oq29
start A2 --residues PHE --lam 0.35 0.4 0.5 --ns 20 --out runs/oq29
start A3 --residues SER GLY --lam 0.25 0.35 --ns 20 --out runs/oq29
```

Nach `EXIT 0` in allen drei Logs auswerten (CPU, Sekunden):

```bash
python examples/oq29_calibration/analyse_pmf.py runs/oq29/*_lam* --skip-ns 2 | tee logs/A_result.txt
```

Dann **anhalten und berichten** (Inhalt von `logs/A_result.txt`, Durchsatz, Auffälligkeiten). Der
Projektinhaber legt λ_atom fest, bevor Stufe B startet.

## 6. Stufe B: alle Residuen (erst nach Freigabe, mit dem festgelegten λ_atom = L)

`L` so schreiben, wie es im Verzeichnisnamen erscheint (Format `:g`: `0.30` → `lam0.3`).

```bash
start B1 --residues ALA ARG ASN ASP CYS GLN --lam L --ns 20 --out runs/oq29
start B2 --residues GLU GLY HID HIE HIP ILE --lam L --ns 20 --out runs/oq29
start B3 --residues LEU LYS MET PHE PRO --lam L --ns 20 --out runs/oq29
start B4 --residues SER THR TRP TYR VAL --lam L --ns 20 --out runs/oq29
# nach EXIT 0 in allen vier Logs:
python examples/oq29_calibration/analyse_pmf.py runs/oq29/*_lamL --skip-ns 2 | tee logs/B_result.txt
```

## 7. Ergebnis zurückgeben

Ohne Checkpoints, aber mit den Rohdaten (`series.npz`, ≈ 15 MB je Lauf), damit Schwanzbereich,
Äquilibrierzeit und Blockanalyse nachträglich variiert werden können:

```bash
tar czf oq29_results.tgz logs runs/oq29/*/result.json runs/oq29/*/pmf.npz \
    runs/oq29/*/meta.json runs/oq29/*/series.npz runs/oq29/*/peptide.npz
```

Der Bericht enthält: Commit (`git rev-parse HEAD`), GPU und Treiber (`nvidia-smi`),
Testergebnis, Durchsatz je Prozesszahl, die Tabelle aus `analyse_pmf.py` und Fehlermeldungen.
