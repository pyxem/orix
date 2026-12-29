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

r"""
====================================
Orientation from aligning directions
====================================

This example demonstrates how to use
:meth:`~orix.quaternion.Orientation.from_align_vectors` to estimate an orientation
:math:`O` from two sets of aligned vectors.
One set of vectors :math:`\mathbf{v}` is given in the sample reference reference frame,
:math:`(x, y, z)`, the other set :math:`\mathbf{t}` is given in the crystal reference
frame, :math:`(e_1, e_2, e_3)`.
"""

# %%
from diffpy.structure import Lattice, Structure
import matplotlib.pyplot as plt
import numpy as np

import orix.crystal_map as ocm
import orix.quaternion as oqu
import orix.vector as ove

plt.rcParams.update({"figure.figsize": (5, 5), "lines.markersize": 8})

# Specify an hexagonal crystal structure and symmetry
phase = ocm.Phase(
    point_group="6/mmm",
    structure=Structure(lattice=Lattice(1, 1, 2, 90, 90, 120)),
)

# Define a reference orientation (goal)
O_ref = oqu.Orientation.from_axes_angles(
    [1, 1, 1], -45, phase.point_group, degrees=True
)

# Specify two crystal directions (any will do)
t = ove.Miller(uvw=[[2, 1, 1], [1, 3, 1]], phase=phase)

# Find out where these directions in the reference orientation (crystal)
# point in the sample reference frame
v = ove.Vector3d(~O_ref * t)

# Plot the reference orientation sample directions as empty circles
fig = v.scatter(
    c="none",
    ec=["r", "b"],
    grid=True,
    axes_labels=["X", "Y"],
    return_figure=True,
    figure_kwargs={"layout": "tight", "figsize": (5, 5)},
)

# Add some randomness to the sample directions (0 error magnitude gives
# exact result)
err_magnitude = 0.1
v_err = v + ove.Vector3d(np.random.normal(0, err_magnitude, 3))
angle_err = v_err.angle_with(v, degrees=True).mean()
print("Vector angle deviation [deg]: ", angle_err)

# Obtain the orientation which aligns the crystal directions with the
# sample directions
O_new, err = oqu.Orientation.from_align_vectors(t, v_err, return_rmsd=True)
print("Error distance: ", err)

# Plot the crystal directions in the new orientation
v2 = ove.Vector3d(~O_new * t)
v2.scatter(c=["r", "b"], figure=fig)
