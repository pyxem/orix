#
# Copyright 2018-2026 the orix developers
#
# SPDX-License-Identifier: BSD-3-Clause
#

"""Reader of a crystal map from EDAX's (OIM) .oh5 file format.

The reader returns a dictionary. Use :func:`~orix.io.load` to directly
obtain a :class:`~orix.crystal_map.CrystalMap`.
"""

from typing import Any

from h5py import Group
import numpy as np

from orix.io.plugins._h5ebsd import H5ebsdFile

__all__ = ["file_reader"]

# Plugin description
format_name = "edax_oh5"
manufacturer = "EDAX"
file_extensions = ["oh5"]
writes = False
writes_this = None


def file_reader(filename: str, **kwargs) -> dict[str, Any]:
    """Return crystal map data from a file in EDAX OIM's oh5 file format.

    Use :func:`~orix.io.load` to get a crystal map.

    Parameters
    ----------
    filename
        Path and file name.
    **kwargs
        Keyword arguments passed to :class:`h5py.File`.

    Returns
    -------
    xmap_dict
        Dictionary with the following keys:

        * "euler": Bunge Euler angles in radians in an array of shape
          (n, 3).
        * "phase_id": Phase IDs in an array of shape (n,). Points not
          indexed have ID -1.
        * "x" and "y": Coordinates in arrays of shape (n,).
        * "prop": Dictionary of property arrays of shape (n,).
        * "scan_unit": Unit of the coordinates.
        * "phases": Dictionary with phase IDs as keys and dictionaries
          with the keys "name", "point_group", and "lattice" as values.
          The lattice is a dictionary with the keys "a", "b", "c",
          "alpha", "beta", and "gamma", with lengths in Angstrom and
          angles in degrees.

    Raises
    ------
    ValueError
        If the map is not on a square grid.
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
            "Cannot return a crystal map from the file data because only a square grid "
            "is supported"
        )
    f.set_crystal_map_data()
    return {
        "euler": f.euler,
        "phase_id": f.phase_id,
        "x": f.x,
        "y": f.y,
        "prop": f.properties,
        "scan_unit": f.scan_unit,
        "phases": f.phases,
    }


class EDAXH5ebsdFile(H5ebsdFile):
    """EDAX OIM's HDF5 file in the oh5 format containing
    orientation data from Hough indexing.
    """

    dont_read_in_data: list[str] = ["Pattern"]
    dont_read_in_header: list[str] = [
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
    dont_read_in_sem: list[str] = []
    euler: np.ndarray | None = None
    phases = None
    scan_unit: str = "um"

    def can_read(self) -> bool:
        """Return whether the file can be read.

        Returns
        -------
        can_read
        """
        return self.header_dict["Grid Type"] == "SqrGrid"

    def read_data_into_dictionaries(self) -> None:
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

    def set_scan_group_names(self) -> None:
        """Set names of scan HDF5 groups as a list of strings.

        A scan group is either in the top group, e.g. 'Scan 1', or
        nested inside other groups, e.g.
        'Project 1/Sample 1/Area 1/OIM Map 1'.
        """
        scan_groups = []

        def append_scan_group(name: str, obj) -> None:
            if isinstance(obj, Group) and "EBSD/Header" in obj:
                scan_groups.append(name)

        self.file.visititems(append_scan_group)
        if len(scan_groups) == 0:
            raise ValueError(f"No scan with EBSD data found in '{self.filename}'")
        self.scan_groups = scan_groups

    def set_sem_group_file_location(self) -> None:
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

    def set_coordinate_arrays(self) -> None:
        """Set coordinate arrays from dictionaries."""
        y = self.properties["y"]
        x = self.properties["x"]
        self.y = y - np.min(y)
        self.x = x - np.min(x)

    def set_crystal_map_data(self) -> None:
        """Set necessary crystal map data from dictionaries."""
        self.set_properties()
        self.set_coordinate_arrays()
        self.set_phase_id()
        self.set_phases()
        self.set_euler()

    def set_map_shape(self) -> None:
        """Set the number of map rows and columns. It is assumed that the
        order of the data points is correct and can be reshaped into a
        2D map without changing the order.
        """
        nrows = self.header_dict["nRows"]
        ncols = self.header_dict["nColumns"]
        self.map_shape = (nrows, ncols)

    def set_phase_id(self) -> None:
        """Set phase ID array from dictionaries."""
        self.phase_id = self.data_dict["Phase"]

    def set_phases(self) -> None:
        """Set phases from dictionaries, and set the phase ID of points
        not indexed to -1.

        OIM 8.6 uses 1-based phase IDs in ``Header/Phase`` with ``0`` in
        ``Data/Phase`` reserved for unindexed points. OIM 9.x uses
        0-based phase IDs in ``Header/Phase`` where ``0`` is the first
        indexed phase and unindexed points have ``CI == -1`` (or
        ``Phase < 0``).
        """
        phases = {}
        for phase_id, phase_dict in self.header_dict.get("Phase", {}).items():
            phases[int(phase_id)] = _get_phase_dict(phase_dict)

        phase_id = self.phase_id.astype(int)
        ci = self.properties["ci"]
        if 0 not in phases:
            not_indexed = (phase_id <= 0) | np.isclose(ci, -1.0)
        else:
            not_indexed = (phase_id < 0) | np.isclose(ci, -1.0)
        phase_id[not_indexed] = -1

        self.phase_id = phase_id
        self.phases = phases

    def set_properties(self) -> None:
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

    def set_euler(self) -> None:
        """Set Euler angles from dictionaries. EDAX saves angles in
        radians.
        """
        dd = self.data_dict
        self.euler = np.column_stack([dd["Phi1"], dd["Phi"], dd["Phi2"]])


def _get_phase_dict(dictionary: dict[str, Any]) -> dict[str, Any]:
    """Return a dictionary describing a phase from a dictionary with
    keys and values from an EDAX oh5 file.

    Parameters
    ----------
    dictionary

    Returns
    -------
    phase_dict
        See :func:`file_reader` for the keys.
    """
    # TODO: Add atom parsing once a test file with such is available
    lattice = {}
    for name in ["a", "b", "c", "alpha", "beta", "gamma"]:
        lattice[name] = dictionary[f"Lattice Constant {name}"]
    laue_group = str(dictionary["LGsymID"])
    return {
        "name": dictionary["MaterialName"],
        "point_group": _REVERSE_EDAX_POINT_GROUP_ALIASES.get(laue_group, laue_group),
        "lattice": lattice,
    }


# Point group alias mapping. This is needed because in EDAX TSL OIM
# Analysis 7.2, e.g. point group 432 is entered as 43.
# Used when reading a phase's point group from an EDAX OH5 file header
#
# TODO: Replace with function in symmetry module once that file carries
# a BSD-3-CLAUSE license
_REVERSE_EDAX_POINT_GROUP_ALIASES: dict[str, str] = {
    "20": "121",
    "2": "2/m",
    "22": "222",
    "42": "422",
    "32": "321",
    "62": "622",
    "43": "432",
    "m3m": "m-3m",
}
