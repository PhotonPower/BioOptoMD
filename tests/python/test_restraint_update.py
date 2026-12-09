"""Test `HarmonicRestraintPullingForce.set_restraints`: Referenzen und k eines Positions-Restraints
zwischen zwei Schritten neu setzen (Verwendung: Absenken des Thiol-Ankers, OQ-07)."""

import numpy as np
import pytest
from restraint_ref import position_restraint

pytestmark = pytest.mark.gpu

_core = pytest.importorskip("biooptomd._core")
TERM = {name: 1 + j for j, name in enumerate(_core.ENERGY_TERMS)}


def _setup(n_rep=2, n=16, box=5.0):
    ctx = _core.SimulationContext(n_rep, n)
    ctx.set_box(np.full((n_rep, 2), box, np.float32))
    ctx.set_masses(np.full((n_rep, n), 20.0, np.float32))
    ctx.set_temperatures(np.full(n_rep, 300.0, np.float32))
    rng = np.random.default_rng(5)
    ctx.set_positions(rng.uniform(0.5, 4.5, (n_rep, n, 3)).astype(np.float32))
    return ctx


def _check(ctx, plugin_args, n_rep, box):
    replica, atom, ref, k = plugin_args
    ctx.compute_forces()
    pos = ctx.positions()[:, :, :3].astype(np.float64)
    e, f = position_restraint(
        pos[replica, atom], ref.astype(np.float64), k.astype(np.float64), [0, 0, 1],
        np.full((len(atom), 2), box),
    )  # fmt: skip
    f_ref = np.zeros_like(pos)
    np.add.at(f_ref, (replica, atom), f)
    np.testing.assert_allclose(ctx.forces()[:, : pos.shape[1], :3], f_ref, rtol=1e-5, atol=1e-4)
    assert ctx.energies()[:, TERM["restraint"]].sum() == pytest.approx(e.sum(), rel=1e-5)


def test_set_restraints_updates_reference_and_k():
    n_rep, box = 2, 5.0
    ctx = _setup(n_rep, box=box)
    replica = np.array([0, 1, 1], np.int32)
    atom = np.array([3, 3, 7], np.int32)
    ref = np.array([[0, 0, 1.0], [0, 0, 1.5], [0, 0, 2.0]], np.float32)
    k = np.array([100.0, 200.0, 300.0], np.float32)
    plugin = ctx.add_position_restraints(replica, atom, ref, k, dims=(False, False, True))
    ctx.set_integrator(0.002, 1.0, seed=1)
    _check(ctx, (replica, atom, ref, k), n_rep, box)

    ref2 = np.array([[0, 0, 0.3], [0, 0, 2.5], [0, 0, 4.0]], np.float32)
    k2 = np.array([0.0, 50.0, 1000.0], np.float32)
    plugin.set_restraints(ref2, k2)
    _check(ctx, (replica, atom, ref2, k2), n_rep, box)

    with pytest.raises(ValueError):
        plugin.set_restraints(ref2[:2], k2[:2])  # falsche Anzahl
    with pytest.raises(ValueError):
        plugin.set_restraints(ref2, -k2)  # k < 0
    with pytest.raises(ValueError):
        plugin.set_restraints(np.full_like(ref2, np.nan), k2)
    _check(ctx, (replica, atom, ref2, k2), n_rep, box)  # abgelehnte Aufrufe ändern nichts


def test_set_restraints_rejected_for_pulling():
    ctx = _setup()
    ctx.set_integrator(0.002, 1.0, seed=1)
    pull = ctx.add_com_pulling(
        np.array([0, 4, 8], np.int32), np.arange(8, dtype=np.int32), np.zeros((2, 3), np.float32),
        np.tile(np.float32([0, 0, 1]), (2, 1)), np.zeros(2, np.float32), np.full(2, 10.0, np.float32),
    )  # fmt: skip
    with pytest.raises(ValueError):
        pull.set_restraints(np.zeros((1, 3), np.float32), np.zeros(1, np.float32))
