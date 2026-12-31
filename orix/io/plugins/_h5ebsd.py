#
# Copyright 2018-2026 the orix developers
#
# SPDX-License-Identifier: BSD-3-Clause
#

from typing import Any

from h5py import File, Group
import numpy as np


def hdf5group2dict(
    group: Group,
    dictionary: dict | None = None,
    recursive: bool = False,
    dont_read: list[str] | None = None,
) -> dict:
    """Return a dictionary with values from datasets in a group in an
    opened HDF5 file.

    Parameters
    ----------
    group
        HDF5 group object.
    dictionary
        To fill dataset values into. If not given, a new dictionary is
        created.
    recursive
        Whether to add subgroups to dictionary. Default is ``False``.
    dont_read
        List of strings of names of HDF data sets to not read.

    Returns
    -------
    dictionary
        Dataset values in group (and subgroups if ``recursive=True``).
    """
    if dictionary is None:
        dictionary = {}
    if dont_read is None:
        dont_read = []
    for key, value in group.items():
        # Check whether to extract subgroup or write value the dictionary
        if isinstance(value, Group):
            if recursive:
                dictionary[key] = {}
                hdf5group2dict(
                    group=group[key], dictionary=dictionary[key], recursive=recursive
                )
            else:
                dictionary[key] = value
        elif key not in dont_read:
            value = value[()]
            # Prepare value for entry in dictionary
            if isinstance(value, np.ndarray) and len(value) == 1:
                value = value[0]
            if isinstance(value, bytes):
                value = value.decode("latin-1")
            dictionary[key] = value
    return dictionary


class H5ebsdFile:
    """Base class for HDF5 files in the h5ebsd format containing
    orientation data.

    Parameters
    ----------
    filename
        File name.
    """

    file = None
    scan_groups = None
    data_dict = dict()
    header_dict = dict()
    sem_dict = dict()
    map_shape = (1, 1)
    rotations = None
    x = None
    y = None
    properties = None
    phase_id = None
    phase_list = None
    scan_unit = None

    def __init__(self, filename: str) -> None:
        self.filename = filename

    @property
    def map_size(self) -> int:
        """Number of map points."""
        return int(np.prod(self.map_shape))

    def open(self, **kwargs) -> None:
        """Open the HDF5 file.

        Parameters
        ----------
        **kwargs
            Keyword arguments passed to :class:`h5py.File`.
        """
        mode = kwargs.pop("mode", "r")
        self.file = File(self.filename, mode=mode, **kwargs)

    def close(self) -> None:
        """Close the HDF5 file."""
        self.file.close()

    def get_dictionary(self, group_name: str, **kwargs) -> dict:
        """Return a dictionary with values from datasets in a group
        within the file.

        Parameters
        ----------
        group_name
            Name of the group.
        **kwargs
            Keyword arguments passed to
            :func:`~orix.io.plugins._h5ebsd.hdf5group2dict`.

        Returns
        -------
        dictionary
            Dictionary.

        See Also
        --------
        orix.io.plugins._h5ebsd.hdf5group2dict
        """
        return hdf5group2dict(self.file[group_name], **kwargs)

    def get_crystal_map_dict(self) -> dict[str, Any]:
        """Return a dictionary of keyword arguments for creating a
        crystal map from instance properties.

        Returns
        -------
        xmap_dict
            Dictionary with the keys "rotations", "phase_id", "x", "y",
            "phase_list", "prop", and "scan_unit".
        """
        return {
            "rotations": self.rotations,
            "phase_id": self.phase_id,
            "x": self.x,
            "y": self.y,
            "phase_list": self.phase_list,
            "prop": self.properties,
            "scan_unit": self.scan_unit,
        }

    def set_scan_group_names(self) -> None:
        """Set name of scan HDF5 groups in top group as a list of
        strings.
        """
        scan_groups = []
        f = self.file
        for key in f["/"].keys():
            if key.lstrip().lower() not in ["manufacturer", "version"]:
                scan_groups.append(key)
        self.scan_groups = scan_groups
