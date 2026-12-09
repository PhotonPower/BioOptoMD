"""Temperatur-Replica-Exchange für R10C5 auf Gold (Fortsetzung von ``aptamer_on_gold.py``).

Frage: Bleibt die AF3-Haarnadel stabil, oder werden die Haarnadeln des ViennaRNA-Optimums bzw. andere
Paarungen besetzt? Slot r startet von AF3-Cluster-Vertreter r mod 8 (``--replicas`` Slots). Ablauf:
Aufbau wie ``aptamer_on_gold.py`` (Gold-/MCH-Wand, weicher 5'-Tether, GBn2) → Absenken des Ankers →
REMD über eine geometrische Temperaturleiter (``biooptomd.remd.ReplicaExchange``, ADR 0011; κ(T),
ε_r(T) folgen dem Zustand, OQ-10; ε_r(T) von Wasser gilt bis 373 K).

Ausgabe in ``--out``: ``remd.npz`` (je Zustand k: Rg, Höhe, Ende-Ende, Q_AF3, Q_Vienna, Paare, U;
Slot-Zuordnung je Zyklus), DCD je Slot (kontinuierliche Koordinaten, Zustände wechseln),
``checkpoint.npz`` (mit REMD-Zustand). Referenzen: ``--ref-af3`` (Punkt-Klammer-Datei der AF3-
Konsens-Paare) und ``--ref-vienna`` (JSON von ViennaRNA, Schlüssel ``--ref-salt`` → ``mfe``).

Platzhalter wie in ``aptamer_on_gold.py`` (OQ-01/02/03/05/07). Q_x = Anteil der Referenzpaare x, die im
Frame gebildet sind (Watson-Crick, Schweratomkriterium in ``biooptomd.af3.base_pairs``).

Aufruf:  python examples/aptamer_on_gold/aptamer_on_gold_remd.py --cycles 4000 --out run_remd
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import aptamer_on_gold as ag
import numpy as np

from biooptomd import af3
from biooptomd import io as bio
from biooptomd.remd import ReplicaExchange

COLUMNS = (
    "Rg_nm", "z_com_nm", "z_min_nm", "end_to_end_nm", "Q_af3", "Q_vienna", "n_pairs", "U_kj_mol",
    "z_anchor_nm",
)  # fmt: skip


def pairs_from_dot_bracket(db: str) -> set[tuple[int, int]]:
    """Paare (i < j, 0-basiert) einer verschachtelten Punkt-Klammer-Struktur."""
    stack, out = [], set()
    for i, ch in enumerate(db):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            out.add((stack.pop(), i))
    return out


def sample_metrics(frames, meta, refs, energies):
    """(n_slots, 9): Rg, Höhe, tiefstes Atom, Ende-Ende, Q_AF3, Q_Vienna, Paare, U, Ankerhöhe je Slot."""
    top, a, e, box = meta["top"], meta["anchor"], meta["end"], meta["box"]
    out = np.zeros((len(frames), len(COLUMNS)))
    for s, x in enumerate(frames):
        d = x - x[a]
        d[:, :2] -= box * np.round(d[:, :2] / box)  # Minimum Image um den Anker
        x = d + x[a]
        pairs = af3.base_pairs(af3.Af3Model("frame", x, top, 0.0, 0.0, np.zeros(len(x))))
        q = [len(pairs & ref) / max(1, len(ref)) for ref in refs]
        rg = np.sqrt(((x - x.mean(axis=0)) ** 2).sum(axis=1).mean())
        out[s] = (rg, x[:, 2].mean() - meta["z_top"], x[:, 2].min() - meta["z_top"],
                  np.linalg.norm(x[e] - x[a]), *q, len(pairs), energies[s],
                  x[a, 2] - meta["z_top"])  # fmt: skip
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ag.add_common_arguments(p)
    p.add_argument("--out", type=Path, default=Path("aptamer_on_gold_remd_out"))
    p.add_argument("--replicas", type=int, default=12, help="Slots = Zustände der Leiter")
    p.add_argument("--t-min", type=float, default=298.15)
    p.add_argument("--t-max", type=float, default=370.0, help="K (ε_r(T) gilt bis 373 K)")
    p.add_argument("--cycles", type=int, default=4000)
    p.add_argument("--steps-per-cycle", type=int, default=250, help="Schritte je Zyklus (1 ps)")
    p.add_argument("--sample-every", type=int, default=5, help="Zyklen zwischen Messungen")
    p.add_argument(
        "--ref-af3", type=Path, default=Path.home() / "alphafold3/aptamers/R10C5_af3_consensus.db"
    )
    p.add_argument(
        "--ref-vienna", type=Path, default=Path.home() / "alphafold3/aptamers/R10C5_vienna.json"
    )
    p.add_argument("--ref-salt", default="0.15")
    args = p.parse_args(argv)
    args.temps = np.geomspace(args.t_min, args.t_max, args.replicas)
    args.out.mkdir(parents=True, exist_ok=True)

    refs = [
        pairs_from_dot_bracket(args.ref_af3.read_text().strip()),
        pairs_from_dot_bracket(json.loads(args.ref_vienna.read_text())[args.ref_salt]["mfe"]),
    ]
    ctx, meta, _ = ag.build(args)
    n = meta["spec"].n_atoms
    remd = ReplicaExchange(
        ctx, args.temps, ionic_strength_molar=args.ionic_strength, seed=args.seed
    )
    ag.lower_anchor(ctx, meta, args.k_anchor, args.ramp_ps)

    n_samples = args.cycles // args.sample_every
    data = np.full((args.replicas, n_samples, len(COLUMNS)), np.nan)  # je Zustand (Temperatur)
    slot_of_state = np.zeros((args.cycles, args.replicas), np.int16)
    k = 0
    pattern = str(args.out / "slot_{replica:02d}.dcd")
    with bio.DCDWriter(ctx, pattern, interval=args.steps_per_cycle * args.sample_every) as dcd:

        def record(r):
            nonlocal k
            slot_of_state[r.n_cycles - 1] = r.slot_of_state
            if r.n_cycles % args.sample_every:
                return
            frames = ctx.positions()[:, :n, :3].astype(float)
            m = sample_metrics(frames, meta, refs, r._potential())
            data[r.state, k] = m  # Slot s → Zustand r.state[s]
            dcd.write()
            k += 1
            if k % 100 == 0:
                np.savez(args.out / "remd.npz", data=data[:, :k], columns=np.array(COLUMNS),
                         temperatures=args.temps, slot_of_state=slot_of_state[: r.n_cycles],
                         acceptance=r.acceptance_ratio())  # fmt: skip
                bio.save_checkpoint(ctx, args.out / "checkpoint.npz", remd=r)
                print(
                    f"Zyklus {r.n_cycles}: Akzeptanz {np.round(r.acceptance_ratio(), 2)}",
                    flush=True,
                )

        remd.run(args.cycles, args.steps_per_cycle, callback=record)
    bio.save_checkpoint(ctx, args.out / "checkpoint.npz", remd=remd)
    np.savez(args.out / "remd.npz", data=data[:, :k], columns=np.array(COLUMNS),
             temperatures=args.temps, slot_of_state=slot_of_state, acceptance=remd.acceptance_ratio())  # fmt: skip
    print(
        f"Status {ctx.status()}, Akzeptanz {np.round(remd.acceptance_ratio(), 2)}, Ausgabe {args.out}"
    )
    half = data[:, k // 2 : k]
    for s, t in enumerate(args.temps):
        m = np.nanmean(half[s], axis=0)
        print(
            f"T = {t:6.1f} K: Rg {m[0]:.2f}  z_min {m[2]:.2f}  Q_AF3 {m[4]:.2f}  Q_Vienna {m[5]:.2f}  Paare {m[6]:.1f}"
        )


if __name__ == "__main__":
    main()
