#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""SDF pool records: SEAMM|XYZ|json| must agree with the atom block."""

import pytest

import molsystem
from molsystem import SDFConsistencyError, sdf_set_coordinates
from active_learning_step.pool import iter_frames


def _sdf(smiles="CCO"):
    """An SDF record written by SEAMM, with coordinates beyond four decimals."""
    db = molsystem.SystemDB(filename="file:seamm_db?mode=memory&cache=shared")
    configuration = db.create_system(name=smiles).create_configuration(name="c0")
    configuration.from_smiles(smiles)
    xyz = [[x + 1.234567e-5, y, z] for x, y, z in configuration.coordinates]
    configuration.coordinates = xyz
    text = configuration.to_sdf_text()
    db.close()
    return text, xyz


def _move_block(text, dx):
    """Shift the x of the atom block only, as a hand edit would."""
    lines = text.split("\n")
    n = int(lines[3][0:3])
    for k in range(4, 4 + n):
        x = float(lines[k][0:10]) + dx
        lines[k] = f"{x:10.4f}" + lines[k][10:]
    return "\n".join(lines)


def test_consistent_record_full_precision(tmp_path):
    text, xyz = _sdf()
    path = tmp_path / "pool.sdf"
    path.write_text(text)
    ((index, atoms),) = list(iter_frames(path))
    assert atoms.positions.flatten().tolist() == pytest.approx(
        [v for row in xyz for v in row], abs=1e-10
    )
    assert atoms.info["SEAMM/configuration_name"] == "c0"


def test_stale_record_refused(tmp_path):
    text, xyz = _sdf()
    path = tmp_path / "pool.sdf"
    path.write_text(_move_block(text, 0.5))
    with pytest.raises(SDFConsistencyError, match="'c0'"):
        list(iter_frames(path))
    ((_, atoms),) = list(iter_frames(path, xyz_mismatch="use atom block"))
    assert atoms.positions[0][0] == pytest.approx(round(xyz[0][0], 4) + 0.5, abs=1e-4)
    ((_, atoms),) = list(iter_frames(path, xyz_mismatch="use property"))
    assert atoms.positions[0][0] == pytest.approx(xyz[0][0], abs=1e-10)


def test_fixed_record_reads(tmp_path):
    text, xyz = _sdf()
    moved = [[x + 0.5, y, z] for x, y, z in xyz]
    path = tmp_path / "pool.sdf"
    path.write_text(sdf_set_coordinates(text, moved))
    ((_, atoms),) = list(iter_frames(path))
    assert atoms.positions[0][0] == pytest.approx(moved[0][0], abs=1e-10)


def test_charge_mismatch_warns(tmp_path, caplog):
    text, _ = _sdf("[NH4+]")
    # a net charge that disagrees with the M  CHG line
    lines = text.split("\n")
    k = next(i for i, line in enumerate(lines) if "<SEAMM|net charge|int|>" in line)
    lines[k + 1] = "0"
    path = tmp_path / "pool.sdf"
    path.write_text("\n".join(lines))
    with caplog.at_level("WARNING"):
        ((_, atoms),) = list(iter_frames(path))
    assert atoms.info["total_charge"] == 0.0
    assert any("formal charges" in r.getMessage() for r in caplog.records)
