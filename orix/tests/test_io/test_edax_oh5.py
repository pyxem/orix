#
# Copyright 2018-2027 the orix developers
#
# This file is part of orix.
#
# orix is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# orix is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with orix. If not, see <http://www.gnu.org/licenses/>.
#

from h5py import File
import numpy as np
import pytest

from orix._utils._diffpy_structure_utils import get_cell_parms
from orix.crystal_map import CrystalMap, Phase, create_coordinate_arrays
from orix.io import load, save
from orix.io.plugins.edax_oh5 import _get_nrows_ncols_step_sizes


@pytest.fixture
def temp_edax_oh5_file(tmp_path, request):
    """Create a dummy EDAX OIM .oh5 file from input parameters."""
    params = (
        (5, 3),
        (0.1, 0.1),
        np.array([[1.6, 2.4, 4.5], [1.5, 2.3, 4.4]]),
        "9.1.0",
        True,
    )
    map_shape, (dy, dx), example_rot, version, include_pq = getattr(
        request, "param", params
    )
    ny, nx = map_shape
    d, map_size = create_coordinate_arrays(map_shape, (dy, dx))
    rng = np.random.default_rng(0)
    phase_id = rng.choice([1, 2] if version == "8.6" else [0, 1], map_size)
    ci = rng.random(map_size).astype(np.float32)
    iq = rng.uniform(1e3, 1e6, size=map_size).astype(np.float32)
    fit = rng.uniform(0, 3, size=map_size).astype(np.float32)
    rot = example_rot[rng.choice(len(example_rot), map_size)].astype(np.float32)

    non_indexed = rng.choice(map_size, replace=False, size=int(map_size * 0.1))
    phase_id[non_indexed] = 0
    ci[non_indexed], fit[non_indexed], iq[non_indexed], rot[non_indexed] = (
        -1.0,
        180.0,
        0.0,
        0.0,
    )

    with File(tmp_path / "edax_oh5_file.oh5", mode="w") as f:
        f.create_dataset("Manufacturer", data=b"EDAX")
        f.create_dataset("Version", data=f"OIM Analysis {version}".encode("latin-1"))
        ebsd = f.create_group("Scan 1/EBSD")
        header, data, sem = (
            ebsd.create_group("Header"),
            ebsd.create_group("Data"),
            ebsd.create_group("SEM"),
        )
        header.create_dataset("Grid Type", data=b"SqrGrid")
        for k, val, dt in [
            ("nRows", ny, np.int32),
            ("nColumns", nx, np.int32),
            ("Step Y", dy, np.float32),
            ("Step X", dx, np.float32),
        ]:
            header.create_dataset(k, data=np.array([val], dtype=dt))

        pids = ("1", "2") if version == "8.6" else ("0", "1")
        for pid, name, sg, lg, lat in [
            (pids[0], "Aluminum", 225, 43, (4.04, 4.04, 4.04, 90, 90, 90)),
            (pids[1], "Iron", 229, 43, (2.867, 2.867, 2.867, 90, 90, 90)),
        ]:
            pg = header.create_group(f"Phase/{pid}")
            pg.create_dataset("MaterialName", data=name.encode("latin-1"))
            pg.create_dataset("LGsymID", data=np.array([lg], dtype=np.int32))
            if version == "9.1.0":
                pg.create_dataset(
                    "SpaceGroupNumber", data=np.array([sg], dtype=np.int32)
                )
            for label, val in zip(["a", "b", "c", "alpha", "beta", "gamma"], lat):
                pg.create_dataset(
                    f"Lattice Constant {label}", data=np.array([val], dtype=np.float32)
                )

        for k, arr in [
            ("Phi1", rot[:, 0]),
            ("Phi", rot[:, 1]),
            ("Phi2", rot[:, 2]),
            ("CI", ci),
            ("IQ", iq),
            ("Fit", fit),
            ("Phase", phase_id.astype(np.int8)),
            ("X Position", d["x"].astype(np.float32)),
            ("Y Position", d["y"].astype(np.float32)),
        ]:
            data.create_dataset(k, data=arr)
        if include_pq:
            data.create_dataset("Pattern Quality", data=iq)
        map_rows, map_cols = np.indices(map_shape)
        sem.create_dataset("IX", data=map_cols.ravel())
        sem.create_dataset("IY", data=map_rows.ravel())
        yield f.filename


class TestEDAXOH5Reader:
    @pytest.mark.parametrize(
        "temp_edax_oh5_file, map_shape, step_sizes, example_rot, version, include_pq",
        [
            (
                (
                    (5, 3),
                    (0.1, 0.1),
                    np.array([[1.6, 2.4, 4.5], [1.5, 2.3, 4.4]]),
                    "9.1.0",
                    True,
                ),
                (5, 3),
                (0.1, 0.1),
                np.array([[1.6, 2.4, 4.5], [1.5, 2.3, 4.4]]),
                "9.1.0",
                True,
            ),
            (
                (
                    (8, 4),
                    (1.5, 1.5),
                    np.array([[5.8, 2.3, 4.4], [6.1, 0.8, 1.3]]),
                    "8.6",
                    False,
                ),
                (8, 4),
                (1.5, 1.5),
                np.array([[5.8, 2.3, 4.4], [6.1, 0.8, 1.3]]),
                "8.6",
                False,
            ),
        ],
        indirect=["temp_edax_oh5_file"],
    )
    def test_load_edax_oh5(
        self,
        temp_edax_oh5_file,
        map_shape,
        step_sizes,
        example_rot,
        version,
        include_pq,
    ):
        xmap = load(temp_edax_oh5_file)
        assert int(np.prod(map_shape) * 0.1) == np.sum(~xmap.is_indexed)
        assert list(xmap.prop.keys()) == (
            ["ci", "fit", "iq", "y", "x", "pq"]
            if include_pq
            else ["ci", "fit", "iq", "y", "x"]
        )
        ny, nx = map_shape
        dy, dx = step_sizes
        assert np.allclose(xmap.x, np.tile(np.arange(nx) * dx, ny), atol=1e-5)
        assert np.allclose(xmap.y, np.sort(np.tile(np.arange(ny) * dy, nx)), atol=1e-5)
        assert xmap.scan_unit == "um" and xmap.shape == map_shape
        assert np.allclose(xmap["not_indexed"].fit, 180) and np.allclose(
            xmap["not_indexed"].ci, -1
        )

        rot_unique = np.unique(xmap["indexed"].rotations.to_euler(), axis=0)
        assert np.allclose(
            np.sort(rot_unique, axis=0), np.sort(example_rot, axis=0), atol=1e-5
        )

        expected_ids = [-1, 1, 2] if version == "8.6" else [-1, 0, 1]
        assert xmap.phases.ids == expected_ids
        p0 = xmap.phases[expected_ids[1]]
        assert p0.name == "Aluminum"
        assert p0.point_group.name == ("m-3m" if version == "9.1.0" else "432")
        assert np.allclose(
            get_cell_parms(p0.structure.lattice),
            (4.04, 4.04, 4.04, 90, 90, 90),
            atol=1e-5,
        )

    def test_different_sem_group_file_location(self, temp_edax_oh5_file):
        xmap1 = load(temp_edax_oh5_file)
        for src, dst in [
            ("Scan 1/EBSD/SEM", "Scan 1/SEM"),
            ("Scan 1/SEM", "Scan 1/SEM-PRIAS Images"),
        ]:
            with File(temp_edax_oh5_file, mode="r+") as f:
                f[dst] = f[src]
                del f[src]
            assert load(temp_edax_oh5_file).shape == xmap1.shape
        with File(temp_edax_oh5_file, mode="r+") as f:
            del f["Scan 1/SEM-PRIAS Images"]
        assert load(temp_edax_oh5_file).shape == xmap1.shape

    def test_non_square_grid_raises(self, temp_edax_oh5_file):
        with File(temp_edax_oh5_file, mode="r+") as f:
            del f["Scan 1/EBSD/Header/Grid Type"]
            f.create_dataset("Scan 1/EBSD/Header/Grid Type", data=b"HexGrid")
        with pytest.raises(ValueError, match="Cannot return a crystal map"):
            _ = load(temp_edax_oh5_file)


class TestEDAXOH5Writer:
    @staticmethod
    def _make_xmap(crystal_map_input, point_group="m-3m", name="al"):
        xmap = CrystalMap(**crystal_map_input)
        xmap.phases[0].point_group = point_group
        xmap.phases[0].name = name
        return xmap

    @pytest.mark.parametrize("version", ["9.1.0", "8.6"])
    def test_write_read_loop(self, crystal_map_input, tmp_path, version):
        xmap = self._make_xmap(crystal_map_input)
        fname = tmp_path / f"test_{version}.oh5"
        save(filename=fname, object2write=xmap, version=version)
        xmap_reload = load(filename=fname)

        assert np.allclose(
            xmap_reload.rotations.to_euler(), xmap.rotations.to_euler(), atol=1e-5
        )
        offset = 1 if version == "8.6" else 0
        assert np.allclose(xmap_reload.phase_id - offset, xmap.phase_id)
        assert xmap_reload.scan_unit == "um" and xmap_reload.phases[offset].name == "al"

    @pytest.mark.parametrize(
        "crystal_map_input, desired_shape, desired_step_sizes",
        [
            (((4, 3), (2, 3), 1, [0]), (4, 3), (2, 3)),
            (((1, 6), (1, 3.14), 1, [0]), (1, 6), (1, 3.14)),
        ],
        indirect=["crystal_map_input"],
    )
    def test_get_nrows_ncols_step_sizes(
        self, crystal_map_input, desired_shape, desired_step_sizes
    ):
        nrows, ncols, dy, dx = _get_nrows_ncols_step_sizes(
            CrystalMap(**crystal_map_input)
        )
        assert (nrows, ncols) == desired_shape and (dy, dx) == desired_step_sizes

    def test_properties_and_custom_names(self, crystal_map_input, tmp_path):
        xmap = self._make_xmap(crystal_map_input)
        n = xmap.size
        xmap.prop["iq"] = np.arange(n, dtype=np.float32) + 1
        xmap.prop["ci"] = np.linspace(0.1, 0.9, n, dtype=np.float32)
        xmap.prop["fit"] = np.linspace(0.2, 2.5, n, dtype=np.float32)
        fname = tmp_path / "test_props.oh5"
        save(fname, xmap)
        xmap_reload = load(fname)
        assert np.allclose(xmap_reload.iq, xmap.iq) and np.allclose(
            xmap_reload.pq, xmap.iq
        )
        assert np.allclose(xmap_reload.ci, xmap.ci) and np.allclose(
            xmap_reload.fit, xmap.fit
        )

        xmap.prop["custom_ci"] = np.full(n, 0.75, dtype=np.float32)
        fname2 = tmp_path / "test_custom_props.oh5"
        save(fname2, xmap, confidence_index_prop="custom_ci")
        assert np.allclose(load(fname2).ci, 0.75)

    def test_non_indexed_and_masked_points(self, crystal_map_input, tmp_path):
        xmap = self._make_xmap(crystal_map_input, name="")
        xmap[1, 1].phase_id = -1
        fname = tmp_path / "test_non_indexed.oh5"
        save(fname, xmap)
        xmap_reload = load(fname)
        assert xmap_reload.phases[0].name == "phase0"
        assert not xmap_reload[1, 1].is_indexed.any()
        assert np.allclose(xmap_reload[1, 1].ci, -1) and np.allclose(
            xmap_reload[1, 1].fit, 180
        )
        assert np.allclose(xmap_reload.phase_id, xmap.phase_id)

        xmap2 = self._make_xmap(crystal_map_input)
        xmap2.prop["iq"] = np.ones(xmap2.size)
        xmap2[1, 2].iq = 0
        xmap2 = xmap2[xmap2.iq == 1]
        fname2 = tmp_path / "test_masked.oh5"
        save(fname2, xmap2)
        assert np.allclose(xmap2.is_in_data, load(fname2).is_indexed)

    def test_extra_phases_and_missing_point_group(
        self, crystal_map, crystal_map_input, tmp_path
    ):
        with pytest.raises(ValueError, match="has no point group"):
            save(tmp_path / "missing_pg.oh5", crystal_map)

        xmap = self._make_xmap(crystal_map_input)
        xmap.phases.add_not_indexed()
        for i, name in enumerate(["ferrite", "austenite"]):
            xmap.phases.add(Phase(name=name, space_group=225))
            xmap[i].phase_id = xmap.phases.id_from_name(name)
        fname = tmp_path / "test_extra_phases.oh5"
        save(fname, xmap)
        xmap_reload = load(fname)
        assert np.allclose(xmap_reload.phase_id, xmap.phase_id)
        pl = xmap.phases.deepcopy()
        del pl[-1]
        assert xmap_reload.phases.names == pl.names

    @pytest.mark.parametrize(
        "point_group, expected_pg",
        [("432", "m-3m"), ("121", "2/m"), ("321", "-3m"), ("622", "6/mmm")],
    )
    def test_point_group_aliases(
        self, crystal_map_input, tmp_path, point_group, expected_pg
    ):
        xmap = self._make_xmap(crystal_map_input, point_group=point_group)
        fname = tmp_path / "test_pg.oh5"
        save(fname, xmap)
        assert load(fname).phases[0].point_group.name == expected_pg

    @pytest.mark.parametrize(
        "crystal_map_input", [((1, 5), (1, 2), 1, [0])], indirect=["crystal_map_input"]
    )
    def test_1d_map(self, crystal_map_input, tmp_path):
        xmap = self._make_xmap(crystal_map_input)
        fname = tmp_path / "test_1d_map.oh5"
        save(fname, xmap)
        xmap_reload = load(fname)
        assert xmap_reload.ndim == 1
        assert np.allclose(
            xmap.rotations.to_euler(), xmap_reload.rotations.to_euler(), atol=1e-5
        )

    @pytest.mark.parametrize(
        "crystal_map_input, index",
        [(((4, 3), (2, 3), 5, [0]), 1), (((4, 3), (2, 3), 5, [0]), None)],
        indirect=["crystal_map_input"],
    )
    def test_write_data_index(self, crystal_map_input, tmp_path, index):
        xmap = self._make_xmap(crystal_map_input)
        xmap.prop["ci"] = np.arange(
            xmap.size * xmap.rotations_per_point, dtype=np.float32
        ).reshape(xmap.size, -1)
        fname = tmp_path / "test_index.oh5"
        save(fname, xmap, index=index)
        xmap_reload = load(fname)
        idx = 0 if index is None else index
        assert np.allclose(
            xmap_reload.rotations.to_euler(),
            xmap.rotations[:, idx].to_euler(),
            atol=1e-5,
        )
        assert np.allclose(xmap_reload.ci, xmap.ci[:, idx])

        with pytest.raises(IndexError):
            save(tmp_path / "test_index_err.oh5", xmap, index=5)
