#
# Copyright 2018-2026 the orix developers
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
from orix.io import load
from orix.io.plugins.edax_oh5 import file_reader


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
        assert p0.point_group.name == "432"
        assert np.allclose(
            get_cell_parms(p0.structure.lattice),
            (4.04, 4.04, 4.04, 90, 90, 90),
            atol=1e-5,
        )

    def test_nested_scan_group(self, temp_edax_oh5_file):
        """The scan can be nested in groups for project, sample, etc."""
        xmap1 = load(temp_edax_oh5_file)
        # Groups named "EBSD" above the scan should not confuse the reader
        with File(temp_edax_oh5_file, mode="r+") as f:
            f.move("Scan 1", "Project 1/EBSD/Area 1/OIM Map 1")
        xmap2 = load(temp_edax_oh5_file)
        assert xmap2.shape == xmap1.shape
        assert np.allclose(xmap2.rotations.data, xmap1.rotations.data)
        assert np.allclose(xmap2.phase_id, xmap1.phase_id)

    def test_scan_group_name(self, temp_edax_oh5_file):
        name2 = "Project 1/Scan 2"
        with File(temp_edax_oh5_file, mode="r+") as f:
            f.copy("Scan 1", name2)
            f[name2 + "/EBSD/Data/IQ"][...] = 2
            f["Scan 1/EBSD/Data/IQ"][...] = 1
            f[name2 + "/EBSD/Header/Phase/0/LGsymID"][...] = 62

        xmap1 = load(temp_edax_oh5_file, scan="Scan 1")
        assert np.allclose(xmap1.iq, 1)
        assert xmap1.phases[0].point_group.name == "432"

        xmap2 = load(temp_edax_oh5_file, scan=name2)
        assert np.allclose(xmap2.iq, 2)
        assert xmap2.phases[0].point_group.name == "622"

        # First is read by default
        xmap3 = load(temp_edax_oh5_file)
        assert np.allclose(xmap3.iq, 2)

        with pytest.raises(ValueError, match="Scan 'Scan 3' is not among the availabl"):
            _ = load(temp_edax_oh5_file, scan="Scan 3")

        # File is closed also when reading fails
        with File(temp_edax_oh5_file, mode="r+"):
            pass

    def test_no_scan_group_raises(self, temp_edax_oh5_file):
        with File(temp_edax_oh5_file, mode="r+") as f:
            del f["Scan 1/EBSD"]
        with pytest.raises(ValueError, match="No scan with EBSD data found in "):
            _ = load(temp_edax_oh5_file)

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

    @pytest.mark.parametrize(
        "laue_group_id, point_group", [(23, "23"), (43, "432"), (2, "2/m"), (6, "6")]
    )
    def test_point_group(self, temp_edax_oh5_file, laue_group_id, point_group):
        with File(temp_edax_oh5_file, mode="r+") as f:
            f["Scan 1/EBSD/Header/Phase/0/LGsymID"][...] = laue_group_id
        xmap = load(temp_edax_oh5_file)
        assert xmap.phases[0].point_group.name == point_group

    def test_atoms(self, temp_edax_oh5_file):
        xmap1 = load(temp_edax_oh5_file)
        # One atom
        structure = xmap1.phases[0].structure
        assert len(structure) == 1
        assert structure[0].element == "Al"
        assert np.allclose(structure[0].xyz, 0)
        assert np.isclose(structure[0].occupancy, 1)
        # No table of atoms
        assert len(xmap1.phases[1].structure) == 0

        # More than one atom, the last with an unknown element
        name = "Scan 1/EBSD/Header/Phase/{}/Atoms"
        with File(temp_edax_oh5_file, mode="r+") as f:
            dtype = f[name.format(0)].dtype
            atoms = [
                (0, 0, 0, 1, 0, 1, 0),
                (0.1, 0.2, 0.3, 0.5, 0, 118, 0),
                (0.5, 0.5, 0.5, 1, 0, 0, 0),
            ]
            f.create_dataset(name.format(1), data=np.array(atoms, dtype=dtype))
            # Empty table
            del f[name.format(0)]
            f.create_dataset(name.format(0), shape=(0,), dtype=dtype)
        xmap2 = load(temp_edax_oh5_file)
        assert len(xmap2.phases[0].structure) == 0
        structure = xmap2.phases[1].structure
        assert list(structure.element) == ["H", "Og", ""]
        assert np.allclose(structure.xyz, [[0, 0, 0], [0.1, 0.2, 0.3], [0.5, 0.5, 0.5]])
        assert np.allclose(structure.occupancy, [1, 0.5, 1])

    def test_phase_name_is_stripped(self, temp_edax_oh5_file):
        name = "Scan 1/EBSD/Header/Phase/0/MaterialName"
        with File(temp_edax_oh5_file, mode="r+") as f:
            del f[name]
            f.create_dataset(name, data=b" Ni\r\n")
        assert load(temp_edax_oh5_file).phases[0].name == "Ni"

    def test_all_indexed(self, temp_edax_oh5_file):
        with File(temp_edax_oh5_file, mode="r+") as f:
            f["Scan 1/EBSD/Data/CI"][...] = 1
        xmap = load(temp_edax_oh5_file)
        assert xmap.phases.ids == [0, 1]
        assert xmap.all_indexed

    def test_file_reader_returns_dictionary(self, temp_edax_oh5_file):
        """The reader itself returns only built-in types and arrays."""
        d = file_reader(temp_edax_oh5_file)
        assert list(d) == [
            "euler",
            "phase_id",
            "x",
            "y",
            "prop",
            "scan_unit",
            "phases",
        ]
        assert d["euler"].shape == (15, 3)
        for key in ["phase_id", "x", "y"]:
            assert d[key].shape == (15,)
        assert list(d["phases"]) == [0, 1]
        phase = d["phases"][0]
        assert phase["name"] == "Aluminum"
        assert phase["point_group"] == "432"
        assert np.allclose(
            list(phase["lattice"].values()), [4.04, 4.04, 4.04, 90, 90, 90]
        )
        assert phase["atoms"] == [{"element": "Al", "xyz": [0, 0, 0], "occupancy": 1}]
        assert d["phases"][1]["atoms"] == []
