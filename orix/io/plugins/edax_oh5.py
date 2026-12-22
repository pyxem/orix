#
# Copyright 2018-2025 the orix developers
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

"""Reader and writer of a crystal map to and from EDAX's (OIM) .oh5 file
format."""

from diffpy.structure import Atom, Lattice, Structure
import h5py
import numpy as np

from orix._utils._diffpy_structure_utils import get_cell_parms
from orix.crystal_map import CrystalMap, Phase, PhaseList, create_coordinate_arrays
from orix.io.plugins._h5ebsd import H5ebsdFile
from orix.quaternion import Rotation
from orix.quaternion.symmetry import _get_laue_group_name

__all__ = ["file_reader", "file_writer"]

# Plugin description
format_name = "edax_oh5"
manufacturer = "EDAX"
file_extensions = ["oh5"]
writes = True
writes_this = CrystalMap


def file_reader(filename: str, **kwargs) -> CrystalMap:
    """Return a crystal map from a file in EDAX OIM's oh5
    file format.

    Parameters
    ----------
    filename
        Path and file name.
    **kwargs
        Keyword arguments passed to :class:`h5py.File`.

    Returns
    -------
    xmap
        Crystal map.
    """
    f = EDAXH5ebsdFile(filename)
    f.open(**kwargs)
    f.set_scan_group_names()
    f.set_sem_group_file_location()
    f.read_data_into_dictionaries()
    f.close()
    f.set_map_shape()  # Necessary when checking if we can read the data
    if not f.can_read():
        raise ValueError(
            "Cannot return a crystal map from the file data because only a rectangular"
            "region of interest is supported"
        )
    f.set_crystal_map_data()
    return f.get_crystal_map()


class EDAXH5ebsdFile(H5ebsdFile):
    """EDAX OIM's HDF5 file in the oh5 format containing
    orientation data from Hough indexing, to be returned as a crystal
    map.
    """

    dont_read_in_data = ["Pattern"]
    dont_read_in_header = [
        "Camera Azimuthal Angle",
        "Camera Diameter",
        "Camera Elevation Angle",
        "Comments",
        "Coordinate System",
        "Dictionary Pattern Count",
        "File Index",
        "Hough Details",
        "Notes",
        "Pattern Center Calibration",
        "Sample Tilt",
        "Voltage[KV]",
        "Working Distance",
    ]
    dont_read_in_sem = []
    is_rectangular = True
    map_cols = None
    map_rows = None
    scan_unit = "um"

    def can_read(self) -> bool:
        """Return whether the file can be read.

        Returns
        -------
        can_read
        """
        square_grid = self.header_dict["Grid Type"] == "SqrGrid"
        return self.is_rectangular * square_grid

    def final_preparations(self):
        """Final preparations of data before creation of a crystal map."""
        if self.map_rows is not None and self.map_cols is not None:
            # Sort data points into correct order
            rc = np.array([self.map_rows, self.map_cols])
            map_order = np.ravel_multi_index(rc, self.map_shape).argsort()
            self.x = self.x[map_order]
            self.phase_id = self.phase_id[map_order]
            self.rotations = self.rotations[map_order]
            for key, value in self.properties.items():
                self.properties[key] = value[map_order]

    def read_data_into_dictionaries(self):
        """Read data from the HDF5 file into dictionaries."""
        if self.sem_group_location is not None:
            self.sem_dict = self.get_dictionary(
                self.sem_group_location, recursive=True, dont_read=self.dont_read_in_sem
            )
        eg_name = self.scan_groups[0] + "/EBSD/"
        self.header_dict = self.get_dictionary(
            eg_name + "Header", recursive=True, dont_read=self.dont_read_in_header
        )
        self.data_dict = self.get_dictionary(
            eg_name + "Data", recursive=True, dont_read=self.dont_read_in_data
        )

    def set_sem_group_file_location(self):
        """Set 'SEM' group HDF5 file location. This can either be
        'Scan 1/SEM' or 'Scan 1/EBSD/SEM'.
        """
        sg = self.scan_groups[0]
        potential_places = [sg, sg + "/EBSD"]
        location = None
        for pp in potential_places:
            if "SEM-PRIAS Images" in self.file[pp].keys():
                location = pp + "/SEM-PRIAS Images"
            elif "SEM" in self.file[pp].keys():
                location = pp + "/SEM"
        self.sem_group_location = location

    def set_coordinate_arrays(self):
        """Set coordinate arrays from dictionaries."""
        y = self.properties["y"]
        x = self.properties["x"]
        self.y = y - np.min(y)
        self.x = x - np.min(x)

    def set_crystal_map_data(self):
        """Set necessary crystal map data from dictionaries."""
        self.set_properties()
        self.set_coordinate_arrays()
        self.set_phase_id()
        self.set_phase_list()
        self.set_rotations()
        self.final_preparations()

    def set_map_shape(self):
        """Set the number of map rows and columns. It is assumed that the
        order of the data points is correct and can be reshaped into a
        2D map without changing the order.
        """

        nrows = self.header_dict["nRows"]
        ncols = self.header_dict["nColumns"]
        self.map_shape = (nrows, ncols)

    def set_phase_id(self):
        """Set phase ID array from dictionaries."""
        self.phase_id = self.data_dict["Phase"]

    def set_phase_list(self):
        """Set phase list from dictionaries.

        OIM 8.6 uses 1-based phase IDs in ``Header/Phase`` with ``0`` in
        ``Data/Phase`` reserved for unindexed points. OIM 9.x uses
        0-based phase IDs in ``Header/Phase`` where ``0`` is the first
        indexed phase and unindexed points have ``CI == -1`` (or
        ``Phase < 0``).
        """
        phase_list = dict2phaselist(self.header_dict.get("Phase", {}))
        phase_id = self.phase_id.astype(int)
        ci = self.properties["ci"]
        if 0 not in phase_list.ids:
            not_indexed = (phase_id <= 0) | np.isclose(ci, -1.0)
        else:
            not_indexed = (phase_id < 0) | np.isclose(ci, -1.0)
        if np.any(not_indexed):
            phase_list.add_not_indexed()
            phase_id[not_indexed] = -1
        self.phase_id = phase_id
        self.phase_list = phase_list

    def set_properties(self):
        """Set dictionary of property arrays from dictionaries."""
        self.properties = dict(
            ci=self.data_dict["CI"],
            fit=self.data_dict["Fit"],
            iq=self.data_dict["IQ"],
            y=self.data_dict["Y Position"],
            x=self.data_dict["X Position"],
        )
        if "Pattern Quality" in self.data_dict:
            self.properties["pq"] = self.data_dict["Pattern Quality"]

    def set_rotations(self):
        """Set rotations from dictionaries. EDAX saves angles in radians."""
        dd = self.data_dict
        euler = np.column_stack([dd["Phi1"], dd["Phi"], dd["Phi2"]])
        self.rotations = Rotation.from_euler(euler)


def _roi_is_rectangular(map_rows: np.ndarray, map_cols: np.ndarray) -> bool:
    """Return whether points in a map from EDAX OIM's oh5 file
    are in a rectangle.

    Parameters
    ----------
    map_rows
    map_cols

    Returns
    -------
    is_rectangular
    """
    map_rows_unique, map_rows_unique_counts = np.unique(map_rows, return_counts=True)
    map_cols_unique, map_cols_unique_counts = np.unique(map_cols, return_counts=True)
    return (
        np.all(np.diff(np.sort(map_rows_unique)) == 1)
        and np.all(np.diff(np.sort(map_cols_unique)) == 1)
        and np.unique(map_rows_unique_counts).size == 1
        and np.unique(map_cols_unique_counts).size == 1
    )


def dict2phaselist(dictionary: dict) -> PhaseList:
    """Return a list of phases from a dictionary with keys and values
    from an EDAX oh5 file.

    Parameters
    ----------
    dictionary

    Returns
    -------
    phase_list
    """
    return PhaseList(phases={int(k): dict2phase(v) for k, v in dictionary.items()})


def dict2phase(dictionary: dict) -> Phase:
    """Return a phase from a dictionary with keys and values from an EDAX oh5
    file.

    Parameters
    ----------
    dictionary

    Returns
    -------
    phase
    """
    lattice_dict = dict(
        zip(
            ["a", "b", "c", "alpha", "beta", "gamma"],
            [
                dictionary["Lattice Constant a"],
                dictionary["Lattice Constant b"],
                dictionary["Lattice Constant c"],
                dictionary["Lattice Constant alpha"],
                dictionary["Lattice Constant beta"],
                dictionary["Lattice Constant gamma"],
            ],
        )
    )
    lattice = Lattice(**lattice_dict)
    # atoms = [str2atom(atom) for atom in dictionary["AtomPositions"].values()]
    structure = Structure(lattice=lattice)  # , atoms=atoms)
    structure.title = dictionary["MaterialName"]
    sg = dictionary.get("SpaceGroupNumber")
    if sg is not None and 1 <= int(sg) <= 230:
        return Phase(
            name=dictionary["MaterialName"],
            space_group=int(sg),
            structure=structure,
        )
    laue_group = str(dictionary["LGsymID"])
    return Phase(
        name=dictionary["MaterialName"],
        point_group=_REVERSE_EDAX_POINT_GROUP_ALIASES.get(laue_group, [laue_group])[0],
        structure=structure,
    )


def str2atom(atom_positions: str) -> Atom:
    """Return an atom from a string in the format used by EDAX
    in their oh5 file.

    Parameters
    ----------
    atom_positions

    Returns
    -------
    atom
    """
    atom_positions = atom_positions.split(",")
    return Atom(
        atype=atom_positions[0],
        xyz=np.array(atom_positions[1:4]),
        occupancy=int(atom_positions[-1]),
    )


# Point group alias mapping. This is needed because in EDAX TSL OIM
# Analysis 7.2, e.g. point group 432 is entered as 43.
# Used when reading a phase's point group from an EDAX OH5 file header
_REVERSE_EDAX_POINT_GROUP_ALIASES = {
    "20": ["121"],
    "2": ["2/m"],
    "22": ["222"],
    "42": ["422"],
    "32": ["321"],
    "62": ["622"],
    "43": ["432"],
    "m3m": ["m-3m"],
}


def file_writer(
    filename: str,
    xmap: CrystalMap,
    index: int | None = None,
    image_quality_prop: str | None = None,
    confidence_index_prop: str | None = None,
    pattern_fit_prop: str | None = None,
    gridtype: str = "SqrGrid",
    datasetname: str = "Scan 1",
    version: str = "9.1.0",
) -> None:
    """Write a crystal map to a file in EDAX OIM's oh5 file format.

    For ``version="9.1.0"`` (default), phases in the file are assigned
    contiguous 0-based IDs and not-indexed points have phase ID 0 and
    confidence index ``-1``. For ``version="8.6"``, phases are assigned
    contiguous 1-based IDs with phase ID 0 reserved for not-indexed
    points.

    Parameters
    ----------
    filename
        Path and file name.
    xmap
        Crystal map to write to file.
    index
        If the crystal map has more than one rotation per point, this
        index can be set to write that "layer" of data to the file.
        If not given (default), the first rotation is written.
    image_quality_prop
        Which map property to use as the image quality. If not given
        (default), ``"iq"`` or ``"imagequality"``, if present, is used,
        otherwise just zeros. If the property has more than one value
        per point and *index* is not given, only the first value is
        used.
    confidence_index_prop
        Which map property to use as the confidence index. If not given
        (default), ``"ci"``, ``"confidenceindex"``, ``"scores"``, or
        ``"correlation"``, if present, is used, otherwise just zeros.
        If the property has more than one value per point and *index*
        is not given, only the first value is used.
    pattern_fit_prop
        Which map property to use as the pattern fit. If not given
        (default), ``"fit"`` or ``"patternfit"``, if present, is used,
        otherwise just zeros. If the property has more than one value
        per point and *index* is not given, only the first value is
        used.
    gridtype
        Grid type to write to the file. Default is ``"SqrGrid"``.
    datasetname
        Name of the scan group in the file. Default is ``"Scan 1"``.
    version
        EDAX OIM Analysis version to report in the file's ``Version``
        dataset. Either ``"9.1.0"`` (default) or ``"8.6"``.

    Notes
    -----
    The oh5 format only supports one rotation per point, a square
    (rectangular) grid, and one header/scan group per file. Properties
    other than image quality, confidence index and pattern fit are not
    written. Phases without a point group cannot be written, as the
    oh5 format has no equivalent for non-crystallographic phases.
    """
    nrows, ncols, dy, dx = _get_nrows_ncols_step_sizes(xmap)
    map_size = nrows * ncols

    # Rotations
    if index is not None:
        eulers = xmap.get_map_data(xmap.rotations[:, index].to_euler(), fill_value=0)
    else:
        eulers = xmap.get_map_data("rotations", fill_value=0)
    eulers = eulers.reshape(map_size, 3)

    # Whether points are indexed (not masked out and not not-indexed)
    indexed_points = xmap.get_map_data(xmap.is_indexed, fill_value=False).reshape(
        map_size
    )
    eulers[~indexed_points] = 0.0

    # Coordinate arrays
    d, _ = create_coordinate_arrays((nrows, ncols), (dy, dx))
    x = d["x"]
    y = d["y"]

    # Properties
    prop_arrays = _get_prop_arrays(
        xmap=xmap,
        prop_names=list(xmap.prop.keys()),
        desired_prop_names=[
            image_quality_prop,
            confidence_index_prop,
            pattern_fit_prop,
            None,
        ],
        map_size=map_size,
        index=index,
    )
    iq = prop_arrays[:, 0]
    ci = prop_arrays[:, 1]
    fit = prop_arrays[:, 2]
    pq = prop_arrays[:, 3]
    if not np.any(pq):
        pq = iq.copy()
    # Set values for not-indexed points
    iq[~indexed_points] = 0
    pq[~indexed_points] = 0
    ci[~indexed_points] = -1
    fit[~indexed_points] = 180.0

    # Get the phases in the map
    pl = xmap.phases.deepcopy()
    if -1 in pl.ids:
        del pl[-1]

    # OIM 8.6 uses 1-based phase IDs (0 = not indexed); OIM 9.x uses 0-based
    # phase IDs (not-indexed points are clipped to 0 with CI = -1).
    phase_id_offset = 1 if version == "8.6" else 0
    new_ids = {}
    for i, (phase_id, _) in enumerate(pl):
        new_ids[phase_id] = i + phase_id_offset

    original_phase_ids = xmap.get_map_data("phase_id", fill_value=-1).reshape(map_size)
    phase_ids = np.zeros(map_size, dtype=int)
    for original_id, new_id in new_ids.items():
        phase_ids[original_phase_ids == original_id] = new_id

    with h5py.File(filename, "w") as f:
        # Write standard header information
        f.create_dataset(
            datasetname + "/EBSD/Header/Camera Azimuthal Angle",
            data=np.array([np.float64(0.0)]),
        )
        f.create_dataset(
            datasetname + "/EBSD/Header/Camera Diameter",
            data=np.array([np.float64(0.0)]),
        )
        f.create_dataset(
            datasetname + "/EBSD/Header/Camera Elevation Angle",
            data=np.array([np.float64(0.0)]),
        )
        _create_chararray_dataset(f, datasetname + "/EBSD/Header/Comments", " ")
        f.create_dataset(
            datasetname + "/EBSD/Header/Coordinate System/ID",
            data=np.array([np.int32(2)]),
        )
        _create_chararray_dataset(f, datasetname + "/EBSD/Header/Grid Type", gridtype)
        f.create_dataset(
            datasetname + "/EBSD/Header/Pattern Center Calibration/AdjMode",
            data=np.array([np.int32(3)]),
        )
        f.create_dataset(
            datasetname + "/EBSD/Header/Pattern Center Calibration/x-star",
            data=np.array([np.float64(0.0)]),
        )
        f.create_dataset(
            datasetname + "/EBSD/Header/Pattern Center Calibration/y-star",
            data=np.array([np.float64(0.0)]),
        )
        f.create_dataset(
            datasetname + "/EBSD/Header/Pattern Center Calibration/z-star",
            data=np.array([np.float64(0.0)]),
        )
        for coeff in [
            "xAdjCoeff0",
            "xAdjCoeff1",
            "xAdjCoeff2",
            "yAdjCoeff0",
            "yAdjCoeff1",
            "yAdjCoeff2",
            "zAdjCoeff0",
            "zAdjCoeff1",
            "zAdjCoeff2",
        ]:
            f.create_dataset(
                datasetname + "/EBSD/Header/Pattern Center Calibration/" + coeff,
                data=np.array([np.float64(0.0)]),
            )

        # Write phases. If there are no indexed phases, create an empty Phase
        # group so the file remains readable.
        if pl.size == 0:
            f[datasetname + "/EBSD/Header"].create_group("Phase")
        for phase_id, phase in pl:
            if phase.point_group is None:
                raise ValueError(
                    f"Cannot write phase '{phase.name}' to an oh5 file: "
                    "the phase has no point group, which the oh5 format requires."
                )
            header_id = new_ids[phase_id]
            phase_group = datasetname + "/EBSD/Header/Phase/" + str(header_id)
            lgsymid, space_group_number = _get_edax_laue_and_space_group(phase)
            f.create_dataset(
                phase_group + "/LGsymID",
                data=np.array([np.int32(lgsymid)]),
            )
            f.create_dataset(
                phase_group + "/SpaceGroupNumber",
                data=np.array([np.int32(space_group_number)]),
            )
            a, b, c, alpha, beta, gamma = get_cell_parms(phase.structure.lattice)
            for name, value in zip(
                ["a", "alpha", "b", "beta", "c", "gamma"],
                [a, alpha, b, beta, c, gamma],
            ):
                f.create_dataset(
                    phase_group + f"/Lattice Constant {name}",
                    data=np.array([np.float32(value)]),
                )
            phase_name = str(phase.name) if phase.name != "" else f"phase{header_id}"
            _create_chararray_dataset(f, phase_group + "/MaterialName", phase_name)
            hkl_families = _default_hkl_families(lgsymid)
            f.create_dataset(
                phase_group + "/NumberFamilies",
                data=np.array([np.int32(len(hkl_families))]),
            )
            f.create_dataset(phase_group + "/hkl Families", data=hkl_families)

        f.create_dataset(
            datasetname + "/EBSD/Header/Sample Tilt", data=np.array([np.float64(0.0)])
        )
        f.create_dataset(
            datasetname + "/EBSD/Header/Step X",
            data=np.atleast_1d(np.array([np.float32(dx)]).squeeze()),
        )
        f.create_dataset(
            datasetname + "/EBSD/Header/Step Y",
            data=np.atleast_1d(np.array([np.float32(dy)]).squeeze()),
        )
        f.create_dataset(
            datasetname + "/EBSD/Header/nColumns",
            data=np.atleast_1d(np.array([np.int32(ncols)]).squeeze()),
        )
        f.create_dataset(
            datasetname + "/EBSD/Header/nRows",
            data=np.atleast_1d(np.array([np.int32(nrows)]).squeeze()),
        )

        # Write data
        phi1 = eulers[:, 0].astype(np.float32)
        phi = eulers[:, 1].astype(np.float32)
        phi2 = eulers[:, 2].astype(np.float32)

        f.create_dataset(datasetname + "/EBSD/Data/Phi1", data=phi1)
        f.create_dataset(datasetname + "/EBSD/Data/Phi", data=phi)
        f.create_dataset(datasetname + "/EBSD/Data/Phi2", data=phi2)
        f.create_dataset(datasetname + "/EBSD/Data/IQ", data=iq.astype(np.float32))
        f.create_dataset(
            datasetname + "/EBSD/Data/Pattern Quality", data=pq.astype(np.float32)
        )
        f.create_dataset(datasetname + "/EBSD/Data/Fit", data=fit.astype(np.float32))
        f.create_dataset(
            datasetname + "/EBSD/Data/Phase", data=phase_ids.astype(np.int8)
        )
        f.create_dataset(datasetname + "/EBSD/Data/CI", data=ci.astype(np.float32))
        f.create_dataset(
            datasetname + "/EBSD/Data/X Position", data=x.astype(np.float32)
        )
        f.create_dataset(
            datasetname + "/EBSD/Data/Y Position", data=y.astype(np.float32)
        )
        f.create_dataset(
            datasetname + "/EBSD/Data/Valid", data=np.zeros(map_size, dtype=np.int8)
        )
        sem_sig = iq.copy()
        sem_sig -= sem_sig.min()
        if sem_sig.max() > 0:
            sem_sig *= float(2**8 - 1) / sem_sig.max()
            sem_sig = (np.round(sem_sig) - (2**7 - 1)).astype(np.int8)
        else:
            sem_sig = np.zeros(map_size, dtype=np.int8)
        f.create_dataset(datasetname + "/EBSD/Data/SEM Signal", data=sem_sig)
        f.create_dataset(
            datasetname + "/EBSD/Data/Grain ID", data=np.zeros(map_size, dtype=np.int32)
        )

        version_txt = {
            "8.6": "OIM Analysis 8.6.103 x64 [29 Sep 2022]",
            "9": "OIM Analysis 9.1.0",
            "9.1": "OIM Analysis 9.1.0",
            "9.1.0": "OIM Analysis 9.1.0",
        }.get(version, version)
        _create_chararray_dataset(f, "Version", version_txt)
        _create_chararray_dataset(f, "Manufacturer", "EDAX")


# Mapping from Laue group symbol to (EDAX integer LGsymID, default SpaceGroupNumber)
_LAUE_GROUP_TO_EDAX_LGSYMID: dict[str, tuple[int, int]] = {
    "-1": (1, 2),
    "2/m": (2, 10),
    "mmm": (22, 47),
    "4/m": (4, 83),
    "4/mmm": (42, 123),
    "-3": (3, 147),
    "-3m": (32, 162),
    "6/m": (6, 175),
    "6/mmm": (62, 191),
    "m-3": (23, 200),
    "m-3m": (43, 225),
}


def _get_edax_laue_and_space_group(phase: Phase) -> tuple[int, int]:
    """Return EDAX integer ``LGsymID`` and ``SpaceGroupNumber`` for a phase."""
    pg_name = phase.point_group.name
    laue_name = "2/m" if pg_name == "m" else _get_laue_group_name(pg_name)
    if laue_name not in _LAUE_GROUP_TO_EDAX_LGSYMID:
        raise ValueError(
            f"Cannot map point group '{pg_name}' of phase '{phase.name}' "
            "to an EDAX LGsymID."
        )
    lgsymid, default_sg = _LAUE_GROUP_TO_EDAX_LGSYMID[laue_name]
    sg_num = phase.space_group.number if phase.space_group is not None else default_sg
    return lgsymid, sg_num


def _default_hkl_families(lgsymid: int) -> np.ndarray:
    """Return a populated ``hkl Families`` compound dataset for ``lgsymid``."""
    if lgsymid in (43, 23):
        poles = np.array([[1, 1, 1], [0, 0, 2], [0, 2, 2], [1, 1, 3]], dtype=np.int32)
    elif lgsymid in (62, 6, 32, 3):
        poles = np.array([[1, 0, 0], [1, 0, 1], [0, 0, 2], [1, 1, 0]], dtype=np.int32)
    else:
        poles = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], dtype=np.int32)

    famtype = np.ones(
        len(poles),
        dtype=[
            ("H", "i4"),
            ("K", "i4"),
            ("L", "i4"),
            ("Diffraction Intensity", "f4"),
            ("Use in Indexing", "i1"),
            ("Show bands", "i1"),
            ("Hough Rank", "f4"),
            ("Beta Rank", "f4"),
        ],
    )
    famtype["Hough Rank"][:] = -1.0
    famtype["Beta Rank"][:] = -1.0
    famtype["H"] = poles[:, 0]
    famtype["K"] = poles[:, 1]
    famtype["L"] = poles[:, 2]
    return famtype


def _create_chararray_dataset(f, name: str, value: str) -> None:
    """Create a dataset with a NUL-padded chararray of the given string."""
    dtype = f"S{len(value) + 1}"
    f.create_dataset(name, data=np.array([value.encode("latin-1")], dtype=dtype))


def _get_nrows_ncols_step_sizes(xmap: CrystalMap) -> tuple[int, int, float, float]:
    """Get crystal map shape and step sizes.

    Parameters
    ----------
    xmap
        Crystal map.

    Returns
    -------
    nrows
    ncols
    dy
    dx
    """
    nrows = ncols = 1
    dy, dx = xmap.dy, xmap.dx
    if xmap.ndim == 1:
        ncols = xmap.shape[0]
        dy = 1
    else:  # xmap.ndim == 2:
        nrows, ncols = xmap.shape
    return nrows, ncols, dy, dx


def _get_prop_arrays(
    xmap: CrystalMap,
    prop_names: list[str],
    desired_prop_names: list[str | None],
    map_size: int,
    index: int | None = None,
) -> np.ndarray:
    """Return a 2D array (n_points, n_properties) with desired property
    values in, or just zeros.

    This function tries to get as many properties as possible from the
    orix crystal map properties.

    Parameters
    ----------
    xmap
        Crystal map.
    prop_names
        Names of the map properties.
    desired_prop_names
        Desired property names (e.g. ``"iq"``). If not given, default
        expected names are used.
    map_size
        Number of map points.
    index
        Which rotation per point to use if the property has more than
        one value per point. If not given, the first value is used.

    Returns
    -------
    prop_arrays
        Array with shape ``(map_size, len(desired_prop_names))``.
    """
    prop_names_lower = [k.lower().replace("_", "") for k in prop_names]
    expected_prop_names = [
        ["iq", "imagequality"],
        ["ci", "confidenceindex", "scores", "correlation"],
        ["fit", "patternfit"],
        ["pq", "patternquality"],
    ]
    prop_arrays = np.zeros((map_size, len(desired_prop_names)), dtype=np.float32)
    for i, (name, names) in enumerate(zip(desired_prop_names, expected_prop_names)):
        if not name:
            # Search for a suitable property
            for k in names:
                is_equal = k == np.array(prop_names_lower)
                if is_equal.any():
                    name = prop_names[np.argmax(is_equal)]
                    break
            else:  # If no suitable property was found
                continue
        prop = xmap.prop[name]
        if prop.ndim == 1:
            prop_arrays[:, i] = xmap.get_map_data(name, fill_value=0).reshape(map_size)
        else:
            idx = 0 if index is None else index
            prop_arrays[:, i] = xmap.get_map_data(prop[:, idx], fill_value=0).reshape(
                map_size
            )
    return prop_arrays
