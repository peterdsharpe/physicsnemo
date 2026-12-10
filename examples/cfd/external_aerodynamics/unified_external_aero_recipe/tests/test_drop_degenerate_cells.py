# SPDX-FileCopyrightText: Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``DropDegenerateCells`` drops the cells whose measure is zero or not finite,
with their cell data, in any manifold dimension, and keeps everything else."""

import torch
from domain_transforms import DropDegenerateCells

from physicsnemo.mesh import DomainMesh, Mesh
from physicsnemo.mesh.calculus.measure import cell_measures, set_cell_measures


def _triangles() -> Mesh:
    """Two good triangles, then a repeated vertex, collinear points, and a NaN point."""
    points = torch.tensor(
        [[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0], [0, 0, torch.nan]]
    )
    cells = torch.tensor([[0, 1, 2], [1, 3, 2], [1, 1, 3], [0, 1, 4], [0, 1, 5]])
    return Mesh(
        points=points,
        cells=cells,
        cell_data={"pressure": torch.arange(5.0), "normals": torch.randn(5, 3)},
        point_data={"sdf": torch.arange(6.0)},
    )


def test_zero_and_non_finite_triangles_are_dropped_with_their_data():
    """The zero-area and NaN-area triangles go, with their rows of cell data.
    The good cells, their measures and every point stay."""
    mesh = _triangles()
    out = DropDegenerateCells()(mesh)
    assert torch.equal(out.cells, mesh.cells[:2])
    assert torch.equal(out.cell_data["pressure"], torch.tensor([0.0, 1.0]))
    assert torch.equal(out.cell_data["normals"], mesh.cell_data["normals"][:2])
    assert torch.equal(cell_measures(out), torch.tensor([0.5, 0.5]))
    assert out.n_points == mesh.n_points
    assert torch.equal(out.point_data["sdf"], mesh.point_data["sdf"])


def test_a_mesh_without_degenerate_cells_comes_back_as_it_is():
    """Nothing to drop: the same mesh object, a tiny cell included (no tolerance)."""
    mesh = Mesh(
        points=torch.tensor([[0.0, 0, 0], [1e-15, 0, 0], [0, 1e-15, 0]]),
        cells=torch.tensor([[0, 1, 2]]),
    )
    assert bool(cell_measures(mesh) > 0)
    assert DropDegenerateCells()(mesh) is mesh


def test_segments_of_zero_length_are_dropped():
    """A 1-D manifold: the zero-length segment goes, the others stay."""
    mesh = Mesh(
        points=torch.tensor([[0.0, 0], [1, 0], [1, 0], [1, 2]]),
        cells=torch.tensor([[0, 1], [1, 2], [2, 3]]),
        cell_data={"bc": torch.tensor([10.0, 11.0, 12.0])},
    )
    out = DropDegenerateCells()(mesh)
    assert torch.equal(out.cells, torch.tensor([[0, 1], [2, 3]]))
    assert torch.equal(out.cell_data["bc"], torch.tensor([10.0, 12.0]))


def test_the_stored_effective_measure_decides_and_stays_aligned():
    """With an effective measure, it is the measure tested, and it is sliced
    with the cells: a zero or infinite measure drops a cell of nonzero area."""
    mesh = _triangles().slice_cells(torch.tensor([0, 1, 1, 0]))
    set_cell_measures(mesh, torch.tensor([0.25, 0.0, torch.inf, 0.75]))
    out = DropDegenerateCells()(mesh)
    assert torch.equal(out.cells, mesh.cells[[0, 3]])
    assert torch.equal(cell_measures(out), torch.tensor([0.25, 0.75]))


def test_on_a_domain_every_boundary_is_cleaned_and_a_point_cloud_kept():
    """On a DomainMesh each boundary loses its degenerate cells. The interior
    point cloud, which has no cells, and the global data stay."""
    wall = _triangles()
    domain = DomainMesh(
        interior=Mesh(points=torch.rand(7, 3), point_data={"p": torch.rand(7)}),
        boundaries={"vehicle": wall, "inlet": wall.slice_cells(torch.tensor([0]))},
        global_data={"U_inf": torch.tensor([1.0, 0.0, 0.0])},
    )
    out = DropDegenerateCells().apply_to_domain(domain)
    assert out.boundaries["vehicle"].n_cells == 2
    assert out.boundaries["inlet"].n_cells == 1
    assert torch.equal(out.interior.points, domain.interior.points)
    assert torch.equal(out.interior.point_data["p"], domain.interior.point_data["p"])
    assert torch.equal(out.global_data["U_inf"], domain.global_data["U_inf"])
