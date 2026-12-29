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

"""
==========================
Clustering misorientations
==========================

This example shows how to cluster crystal misorientations.
The example data is from an orientation map of a highly deformed titanium sample, as
presented in :cite:`johnstone2020density`.
The data can be downloaded to your local cache using the :mod:`orix.data` module.

.. note::

    Clustering of (mis)orientations was what orix was initially written for.
"""

# %%
# Import necessary dependencies and orix tools.

from matplotlib.colors import to_rgb
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
from skimage.color import label2rgb
from sklearn.cluster import DBSCAN

import orix.data as oda
import orix.plot as opl
import orix.quaternion as oqu
import orix.vector as ove

plt.rcParams.update({"font.size": 20, "figure.figsize": (10, 10)})

opl.register_projections()  # Register custom Matplotlib projections

# %%
# Import data
# ===========
#
# Load Ti orientations with the point group symmetry *D6* (*622*).
# We have to explicitly allow downloading from an external source.

ori = oda.ti_orientations(allow_download=True)
print(ori)

# %%
# Extract the symmetry
sym = ori.symmetry

# %%
# Reshape the orientation mapping data to the correct spatial dimension for the scan
# and select a subset of the orientations with a suitable size for this demonstration
# (bottom left corner)
ori = ori.reshape(381, 507)
ori = ori[-100:, :200]

# %%
# Plot orientation maps
ckey = opl.IPFColorKeyTSL(sym)

directions = [(1, 0, 0), (0, 1, 0)]
titles = ["X", "Y"]

fig, axes = plt.subplots(ncols=2, figsize=(15, 4.5), layout="constrained")
for i, ax in enumerate(axes):
    ckey.direction = ove.Vector3d(directions[i])
    ax.imshow(ckey.orientation2color(ori))
    ax.set_title(f"IPF-{titles[i]}")
    ax.axis("off")

# Add color key
ax_ipfkey = fig.add_axes(
    [0.85, 0.2, 0.13, 0.13],  # (Left, bottom, width, height)
    projection="ipf",
    symmetry=ori.symmetry.laue,
)
ax_ipfkey.plot_ipf_color_key(show_title=False)

# %%
# Map the orientations into the Rodrigues fundamental zone (find symmetrically
# equivalent orientations with the smallest angle of rotation) of *622*
ori = ori.reduce()

# %%
# Compute misorientations :math:`m_{AB} = g_B \cdot g_A^{-1}` (in the horizontal
# direction)
mori_all = oqu.Misorientation(ori[:, :-1] * ~ori[:, 1:], symmetry=(sym, sym))

# %%
# Keep only misorientations with a disorientation angle :math:`> 7^{\circ}`, assumed to
# represent grain boundaries
boundary_mask = mori_all.angle > np.deg2rad(7)
mori = mori_all[boundary_mask]

# %%
# Map the misorientations into the fundamental zone of *622-622*
mori = mori.reduce()

# %%
# Compute distance matrix
# =======================
D = mori.get_distance_matrix(lazy=False)

# %%
# Clustering
# ==========
#
# Apply mask to remove small misorientations associated with grain orientation spread
small_mask = mori.angle < np.deg2rad(7)
D = D[~small_mask][:, ~small_mask]
mori = mori[~small_mask]

# %%
# For parameter explanations of the DBSCAN algorithm (Density-Based Spatial Clustering
# for Applications with Noise), see the :class:`sklearn.cluster.DBSCAN` documentation.
D = D.astype("float32")
dbscan = DBSCAN(eps=0.05, min_samples=10, metric="precomputed").fit(D)

unique_labels, all_cluster_sizes = np.unique(dbscan.labels_, return_counts=True)
print("Labels:", unique_labels)

n_clusters = unique_labels.size - 1
print("Number of clusters:", n_clusters)

# %%
# Calculate the mean misorientation associated with each cluster
unique_cluster_labels = unique_labels[1:]  # Drop "no-cluster" label
cluster_sizes = all_cluster_sizes[1:]

rc = oqu.Rotation.from_axes_angles((0, 0, 1), 15, degrees=True)

mori_mean = []
for label in unique_cluster_labels:
    # Rotate
    mori_i = rc * mori[dbscan.labels_ == label]

    # Map into the fundamental zone
    mori_i.symmetry = (sym, sym)
    mori_i = mori_i.reduce()

    # Get the cluster mean
    mori_i = mori_i.mean()

    # Rotate back and add to list
    cluster_mean_local = (~rc) * mori_i
    mori_mean.append(cluster_mean_local)

cluster_means = oqu.Misorientation.stack(mori_mean).flatten()

# Map into the fundamental zone
cluster_means.symmetry = (sym, sym)
cluster_means = cluster_means.reduce()
print(cluster_means)

# %%
# Inspect misorientations in the axis-angle representation.
print(cluster_means.axis)
print(np.rad2deg(cluster_means.angle))

# %%
# Define reference misorientations associated with twinning orientation relationships

# From Krakow et al.
twin_theory = oqu.Rotation.from_axes_angles(
    axes=[
        (1, 0, 0),  # sigma7a
        (1, 0, 0),  # sigma11a
        (2, 1, 0),  # sigma11b
        (1, 0, 0),  # sigma13a
        (2, 1, 0),  # sigma13b
    ],
    angles=[64.40, 34.96, 85.03, 76.89, 57.22],
    degrees=True,
)

# %%
# Calculate difference, defined as minimum rotation angle, between measured and
# theoretical values.
# This procedure accounts for the edges of the fundamental zone.
mori2 = twin_theory.outer(cluster_means)
sym_ops = sym.outer(sym).unique()
mori2_equiv = sym.outer(twin_theory).outer(sym_ops).outer(cluster_means).outer(sym)
D2 = mori2_equiv.angle.min(axis=(0, 2, 4))

print(np.rad2deg(D2))

# %%
# We see that the first, second, third, and fourth clusters are within
# :math:`4.5^{\circ}` of :math:`\Sigma7`a, :math:`\Sigma13`a,
# :math:`\Sigma11`a, and :math:`\Sigma13`b, respectively.

# %%
# Visualisation
# =============
#
# Associate colours with clusters for plotting
colors = [to_rgb(f"C{i}") for i in range(cluster_means.size)]
labels_rgb = label2rgb(dbscan.labels_, colors=colors, bg_label=-1)

# %%
# Inspect misorientation axes of clusters in an inverse pole figure
cluster_sizes = all_cluster_sizes[1:]
cluster_sizes_scaled = 1000 * cluster_sizes / cluster_sizes.max()

fig, ax = plt.subplots(
    figsize=(6, 6), subplot_kw={"projection": "ipf", "symmetry": sym}
)
ax.scatter(cluster_means.axis, c=colors, s=cluster_sizes_scaled, alpha=0.5, ec="k")

# %%
# Plot a top view of the misorientation clusters within the fundamental zone for the
# *622-622* bicrystal symmetry

wireframe_kws = {"color": "k", "lw": 0.5, "alpha": 0.1, "rcount": 361, "ccount": 361}
fig = mori.scatter(
    projection="axangle",
    wireframe_kwargs=wireframe_kws,
    c=labels_rgb.reshape(-1, 3),
    s=4,
    alpha=0.5,
    return_figure=True,
)
ax = fig.axes[0]
ax.view_init(elev=90, azim=-60)

handle_kwds = {"marker": "o", "color": "none", "markersize": 10}
handles = []
for i in range(n_clusters):
    line = mlines.Line2D(
        [0], [0], label=i + 1, markerfacecolor=colors[i], **handle_kwds
    )
    handles.append(line)
_ = ax.legend(
    handles=handles,
    loc="upper left",
    numpoints=1,
    labelspacing=0.15,
    columnspacing=0.15,
    handletextpad=0.05,
)
