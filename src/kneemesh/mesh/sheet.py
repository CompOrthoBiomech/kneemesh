"""Hexahedral meshing of cartilage sheets: a quadrilateral mesh of one side, extruded through the thickness.

A sheet's solid (geo.sheet.sheet_to_brep) has two sides that share one
parameterization and walls ruled straight between them. One side is meshed
with quadrilaterals, and each node's column runs straight to the other side:
from interior nodes to the other side's point at the same parameters, and
from nodes on a rim along the wall's straight line through them. The columns
are divided into layers, so the elements stack through the thickness, evenly
or by given fractions of it.

The quadrilaterals can be graded from a smaller (or larger) size at the
sheet's perimeter to the element size inside, so the sharp edge where the
articular side meets the wall, where contact concentrates, is finely
resolved: Frontal-Delaunay quadrilaterals in every direction, through a gmsh
size field of the distance to the side's rims, and quasi-structured ones
across the rims only, by dividing their rows along the rims anew, which
keeps their layout and their size along the rims.

The quadrilaterals come from gmsh, by default from its quasi-structured
algorithm, which aligns a cross field (a 4-RoSy field) with the boundary,
places the field's singularities where the shape needs them, and meshes
along it, leaving few irregular nodes. The regions those few nodes' straight
lines of edges bound are a partition of the sheet into four-sided blocks,
which sheet_partition_brep can build.

Both meshes of a sheet have the sets "articular_side" and "bone_side"
besides "surface" (mesh_sets): the faces on the side away from the bone,
the side above, and on the side against it.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import gmsh
import numpy as np
from loguru import logger
from scipy.spatial import KDTree

from kneemesh.brep import BRep, add_swept_surface, clamped_interpolation, export_brep, gmsh_session
from kneemesh.mesh_sets import boundary_faces
from kneemesh.tet_meshing import Mesh, gmsh_options, import_solid, require_element_order

type QuadAlgorithm = Literal["quasi_structured", "frontal_delaunay"]
"""gmsh's algorithm for the side's quadrilaterals: quasi-structured along a cross field, or Frontal-Delaunay for quads with full-quad recombination."""

_GMSH_ALGORITHMS: dict[QuadAlgorithm, int] = {"quasi_structured": 11, "frontal_delaunay": 8}
# gmsh's recombination for each algorithm: the quasi-structured one recombines on its own, and full-quad
# recombination would subdivide its mesh, halving the size. For Frontal-Delaunay, "simple full-quad" left
# triangles least often and made the best quadrilaterals.
_RECOMBINATIONS = {11: 0, 8: 2}
_BLOSSOM = 1
# Relative changes of the element size tried in turn when a mesh keeps triangles.
_SIZE_RETRIES = (0.0, 0.02, -0.02, 0.04, -0.04, 0.06, -0.06)
# Laplacian smoothing sweeps of the Frontal-Delaunay quadrilaterals.
_SMOOTHING_SWEEPS = 5
_HEXAHEDRON_TYPES = {(1, False): 5, (2, False): 12, (2, True): 17}
_QUADRANGLE_TYPES = {1: 3, 2: 10}
_SPLINE_ORDER = 3
# gmsh's quasi-structured size map from the background mesh, which follows a size field. Its default combines the field
# with the cross field's conformal scaling, which halved the elements everywhere on the real lateral tibial cartilage.
_QUADQS_SIZEMAP_FROM_BACKGROUND = 3
# Points the Distance field of a graded mesh samples on its curves, per smallest element size along them.
_GRADING_SAMPLES_PER_SIZE = 4
# Least median ratio of a graded quasi-structured mesh's edges to the size field's, below which Frontal-Delaunay replaces it.
# Where the cross field keeps its four singularities, as on the disk-like patellar cartilage and the synthetic sheet, its
# conformal scaling shrank the inside to a tenth of the field's size, a median of 0.19-0.2; where it adds singularities, as
# on the tibial and femoral cartilage, the median was 0.71-0.79.
_GRADING_FIDELITY = 0.45
# Samples of a chain's length its graded size is integrated over, and of a rim curve new rim nodes are placed on.
_BAND_SAMPLES = 400
# Samples per edge of a band's chains along the surface.
_PATH_SAMPLES = 16
# The rim row's size across the rim must be within this of edge_size on this share of the rim, and the band takes at most so many rows.
_RIM_ROW_TOLERANCE = 0.15
_RIM_ROW_QUANTILE = 0.75
_MAX_BAND_ROWS = 50
_CURVE_SAMPLES = 20001
DEFAULT_PERIMETER_GRADIENT = 0.25
"""Default change of the sheet's quadrilaterals' edge length per unit of distance from its perimeter, toward element_size."""
ARTICULAR_SIDE = "articular_side"
"""Name of a sheet mesh's set of the faces on its articular side, away from the bone, and of their nodes."""
BONE_SIDE = "bone_side"
"""Name of a sheet mesh's set of the faces on its side against the bone, and of their nodes."""


@dataclass(frozen=True)
class _Side:
    """The quadrilaterals of one side and the far end of each node's column."""

    near: np.ndarray  # (N, 3) node positions on the meshed side
    far: np.ndarray  # (N, 3) the far end of each node's column, on the other side
    quadrangles: np.ndarray  # (Q, 4 or 9) node indices in gmsh's ordering
    rim: np.ndarray  # (R,) indices of the corner nodes on the side's rims


@dataclass(frozen=True)
class EdgeGrading:
    """Quadrilaterals graded from edge_size at some curves to the mesh's size away from them.

    The size changes linearly by gradient per unit of distance from the
    curves, so it reaches the mesh's size abs(size - edge_size) / gradient away.
    """

    curves: list[int]
    edge_size: float
    gradient: float


def hexahedral_mesh(
    brep: BRep,
    element_size: float,
    elements_through: int = 3,
    element_order: int = 1,
    second_order_incomplete: bool = False,
    quad_algorithm: QuadAlgorithm = "quasi_structured",
    layer_fractions: Sequence[float] | None = None,
    perimeter_size: float | None = None,
    perimeter_gradient: float = DEFAULT_PERIMETER_GRADIENT,
) -> Mesh:
    """Mesh a cartilage sheet's solid with hexahedra about element_size across and elements_through thick.

    The larger side is meshed with quadrilaterals by quad_algorithm. If gmsh
    leaves triangles, which Frontal-Delaunay recombination occasionally does,
    the element size is changed by 2, 4, then 6% each way in turn, and as a
    last resort a mesh at twice the size is subdivided, each triangle into
    three quadrilaterals and each quadrilateral into four. Each node's column
    runs straight to the other side, and the columns through the walls are
    the mesh's straight_lines, so optimization keeps the walls straight.

    The layers divide each column evenly, or by layer_fractions from the
    articular side to the bone side. With perimeter_size, the quadrilaterals
    are perimeter_size at the side's rims and change by perimeter_gradient
    per unit of distance from them to element_size. Frontal-Delaunay
    quadrilaterals are sized so in every direction. Quasi-structured ones
    keep their layout and their size along the rims, and only their rows
    along the rims are divided anew across them, measured on the articular
    side (_grade_rim_band); a rim with a concave corner, which that cannot
    grade, falls back to a size field, with a warning.

    Args:
        brep: A sheet's solid, such as geo.sheet.sheet_to_brep gives.
        element_size: Target length of the elements' edges along the sheet.
        elements_through: Elements through the thickness.
        element_order: Polynomial order of the elements. 2 gives 27-node hexahedra.
        second_order_incomplete: Omit face and interior nodes from high-order
            elements, giving 20-node instead of 27-node second-order hexahedra.
        quad_algorithm: gmsh's algorithm for the side's quadrilaterals.
        layer_fractions: Relative thicknesses of the layers, one per element
            through, from the articular side to the bone side, scaled to sum
            to 1; None divides the thickness evenly.
        perimeter_size: Edge length of the quadrilaterals at the perimeter,
            or None for element_size throughout.
        perimeter_gradient: Change of the edge length per unit of distance
            from the perimeter, from perimeter_size to element_size.

    Raises:
        ValueError: If element_size, perimeter_size, or perimeter_gradient is
            not positive, elements_through is below 1, layer_fractions does
            not hold elements_through positive values, element_order is out
            of range, brep is not a sheet's solid, or no quadrilateral mesh
            could be made.
    """
    if element_size <= 0:
        raise ValueError(f"element_size must be positive, got {element_size}")
    if elements_through < 1:
        raise ValueError(f"elements_through must be at least 1, got {elements_through}")
    fractions = layer_positions(elements_through, element_order, layer_fractions)
    _check_grading(perimeter_size, perimeter_gradient)
    require_element_order(element_order)
    if element_order > 2:
        raise ValueError(f"Sheet hexahedra are linear or quadratic, got element_order {element_order}")

    with gmsh_session():
        import_solid(brep)
        top, bottom = _sheet_sides()
        top_is_articular = _articular_side(top, bottom) == top
        side = _quadrangulate(top, bottom, element_size, element_order, quad_algorithm, _perimeter_grading(top, perimeter_size, perimeter_gradient))
    # The positions run from the articular side; the columns run from the meshed side, the top.
    return _extrude(side, fractions if top_is_articular else 1 - fractions[::-1], element_order, second_order_incomplete, top_is_articular)


def layer_positions(elements: int, order: int, fractions: Sequence[float] | None = None) -> np.ndarray:
    """Return the positions of the layers of nodes through a column as fractions of its length, (elements * order + 1,).

    The elements' thicknesses are fractions scaled to sum to 1, or equal if
    fractions is None; the middle layers of quadratic elements lie midway
    through them.

    Raises:
        ValueError: If fractions does not hold elements positive values.
    """
    if fractions is None:
        return np.linspace(0.0, 1.0, elements * order + 1)
    thicknesses = np.asarray(fractions, dtype=float)
    if thicknesses.shape != (elements,) or not np.all(thicknesses > 0) or not np.all(np.isfinite(thicknesses)):
        raise ValueError(f"layer_fractions must hold {elements} positive values, one per element through, got {list(fractions)}")
    bounds = np.concatenate(([0.0], np.cumsum(thicknesses) / thicknesses.sum()))
    steps = np.arange(order) / order
    return np.append((bounds[:-1, np.newaxis] + np.diff(bounds)[:, np.newaxis] * steps).ravel(), 1.0)


def _check_grading(edge_size: float | None, gradient: float) -> None:
    if edge_size is not None and edge_size <= 0:
        raise ValueError(f"perimeter_size must be positive, got {edge_size}")
    if gradient <= 0:
        raise ValueError(f"perimeter_gradient must be positive, got {gradient}")


def _perimeter_grading(top: int, perimeter_size: float | None, gradient: float) -> EdgeGrading | None:
    return EdgeGrading(_rims(top), perimeter_size, gradient) if perimeter_size is not None else None


def sheet_face_groups() -> dict[str, list[int]]:
    """Name the current model's sheet sides, for tet_meshing.tetrahedral_mesh's face_groups: articular_side and bone_side.

    Raises:
        ValueError: If the model is not a sheet's solid.
    """
    top, bottom = _sheet_sides()
    articular = _articular_side(top, bottom)
    return {ARTICULAR_SIDE: [articular], BONE_SIDE: [bottom if articular == top else top]}


def _articular_side(top: int, bottom: int) -> int:
    """Return which of a sheet's two sides is the articular one.

    Both sides share their parameterization, whose normal, the cross product
    of the derivatives along s and t, points from the bone toward the
    articular side (geo.sheet.SheetFrame). A solid's faces are oriented so
    their normals point out of it, so the articular side's normal agrees
    with its parameterization's and the bone side's opposes it.

    Raises:
        ValueError: If both sides' normals agree with their parameterizations, or neither's does.
    """
    agrees = []
    for face in (top, bottom):
        _, parameters = gmsh.model.getClosestPoint(2, face, gmsh.model.occ.getCenterOfMass(2, face))
        along_s, along_t = np.reshape(gmsh.model.getDerivative(2, face, parameters), (2, 3))
        agrees.append(float(np.dot(gmsh.model.getNormal(face, parameters), np.cross(along_s, along_t))) > 0)
    if agrees[0] == agrees[1]:
        raise ValueError("Cannot tell the sheet's articular side from its bone side; its sides need one parameterization")
    return top if agrees[0] else bottom


def _sheet_sides() -> tuple[int, int]:
    """Return the current model's two sides, the larger first, after checking that it is a sheet's solid.

    Raises:
        ValueError: If the model is not one volume whose two largest faces each
            border only walls that join them.
    """
    error = "Hexahedral meshing needs a cartilage sheet's solid, such as sheet_to_brep gives"
    if len(gmsh.model.getEntities(3)) != 1:
        raise ValueError(f"{error}; got {len(gmsh.model.getEntities(3))} volumes")
    faces = sorted((tag for _, tag in gmsh.model.getEntities(2)), key=lambda face: -gmsh.model.occ.getMass(2, face))
    if len(faces) < 3:
        raise ValueError(f"{error}; got {len(faces)} faces")
    top, bottom = faces[:2]
    for rim in _rims(top):
        if not any(bottom in _faces_of(curve) for wall in _faces_of(rim) if wall != top for curve in _rims(wall)):
            raise ValueError(f"{error}; a wall from one side's rim does not reach the other side")
    return top, bottom


def _rims(face: int) -> list[int]:
    return sorted({abs(tag) for _, tag in gmsh.model.getBoundary([(2, face)], combined=False, oriented=False)})


def _faces_of(curve: int) -> list[int]:
    return [int(face) for face in gmsh.model.getAdjacencies(1, curve)[0]]


def _quadrangulate(top: int, bottom: int, size: float, order: int, algorithm: QuadAlgorithm, grading: EdgeGrading | None = None) -> _Side:
    """Mesh the top side with quadrilaterals, graded if given, and find each node's column to the bottom side."""
    gmsh.model.setVisibility(gmsh.model.getEntities(), False)
    gmsh.model.setVisibility([(2, top)], True, recursive=True)
    with gmsh_options({"Mesh.MeshOnlyVisible": 1}):
        if grading is not None and algorithm == "quasi_structured":
            # A structured mesh grades across the rim only, keeping the cross field's layout and its size along the rim.
            quadrangulate([top], size, algorithm, "the sheet's side")
            if not _grade_rim_band(top, bottom, grading, size):
                logger.warning(
                    "Cannot grade the quasi-structured quadrilaterals' rows along the sheet's rim, which has a concave corner; "
                    + "grading them with a size field instead"
                )
                quadrangulate([top], size, algorithm, "the sheet's side", grading)
        else:
            quadrangulate([top], size, algorithm, "the sheet's side", grading)
    if order == 2:
        with gmsh_options({"Mesh.SecondOrderIncomplete": 0}):
            gmsh.model.mesh.setOrder(2)
    return _columns(top, bottom, order)


@dataclass
class _SideMesh:
    """The current model's mesh of a sheet's side, with every node's surface parameters, for editing it."""

    quadrangles: list[list[int]]  # node tags, in gmsh's order
    positions: dict[int, np.ndarray]
    parameters: dict[int, np.ndarray]  # (u, v) on the side
    rim: dict[int, int]  # rim node tag -> a curve it lies on
    rim_parameters: dict[int, float]  # rim node tag -> its parameter on that curve
    rim_edges: dict[frozenset[int], int]  # the curve of each mesh edge along a rim


def _grade_rim_band(top: int, bottom: int, grading: EdgeGrading, size: float) -> bool:
    """Grade the current model's quadrilaterals on top across its rims, keeping their layout; return whether it could.

    Every rim node of a quasi-structured mesh, but at a corner, is regular,
    so the rows of quadrilaterals along the rims form closed strips, and the
    chains of edges running in from the rim nodes cross them straight. The
    first m rows, as many as cover the grading's width where no chain meets
    an irregular node first, are replaced by n rows: each chain is divided
    at the same fractions of the integral of 1 / h along it, h growing from
    grading.edge_size at the rim to size, so the edges across the rim are
    graded while the count along it, and everything inside the band, stays.
    A convex corner, a rim node of one quadrilateral, limits the band to one
    row, and its quadrilateral becomes an n by n grid graded toward it, its
    rim edges divided like the chains opposite them. A concave corner, a rim
    node of three, cannot be graded so.

    The chains are measured on the articular side, where contact is, even
    if top is the bone side: the walls tilt outward toward the articular
    side, so its rim row is wider, 0.80-1.12 of edge_size on the synthetic
    sheet where the bone side's, which was meshed, was 0.55-0.73.
    """
    side = _side_mesh(top)
    articular = top if _articular_side(top, bottom) == top else bottom
    measured = side.positions if articular == top else _far_positions(top, bottom, side)
    quads_of: dict[int, list[int]] = {}
    for index, quad in enumerate(side.quadrangles):
        for node in quad:
            quads_of.setdefault(node, []).append(index)
    valence = {node: len(quads) for node, quads in quads_of.items()}
    if any(valence[node] not in (1, 2) for node in side.rim):
        return False
    corners = [node for node in side.rim if valence[node] == 1]
    neighbors: dict[int, set[int]] = {}
    for quad in side.quadrangles:
        for first, second in zip(quad, quad[1:] + quad[:1], strict=True):
            neighbors.setdefault(first, set()).add(second)
            neighbors.setdefault(second, set()).add(first)

    def onward(previous: int, node: int) -> int | None:
        """The node straight on from previous through a regular interior node."""
        if node in side.rim or valence[node] != 4:
            return None
        beside = {other for quad in quads_of[node] if previous in side.quadrangles[quad] for other in side.quadrangles[quad]}
        ahead = neighbors[node] - beside
        return ahead.pop() if len(ahead) == 1 else None

    chains: dict[int, list[int]] = {}
    for node in side.rim:
        if valence[node] == 2:
            inward = [other for other in neighbors[node] if frozenset((node, other)) not in side.rim_edges]
            if len(inward) != 1 or inward[0] in side.rim:
                return False
            chain = [node, inward[0]]
            while (following := onward(chain[-2], chain[-1])) is not None:
                chain.append(following)
            chains[node] = chain
    width = abs(size - grading.edge_size) / grading.gradient
    paths = {node: _chain_path(chain, side, measured, articular) for node, chain in chains.items()}

    def chain_length(chain: list[int], rows: int) -> float:
        return float(paths[chain[0]].lengths[rows * _PATH_SAMPLES])

    rows = min(len(chain) - 1 for chain in chains.values())
    if corners:
        rows = 1
    rows = next((row for row in range(1, rows + 1) if np.mean([chain_length(c, row) for c in chains.values()]) >= width), rows)
    quad_index = {frozenset(quad): index for index, quad in enumerate(side.quadrangles)}
    corner_quads = {corner: quads_of[corner][0] for corner in corners}
    band = None
    while rows >= 1 and (band := _band_quadrangles(side, chains, rows, quad_index, corner_quads)) is None:
        rows -= 1
    if rows < 1 or band is None:
        return False

    lengths = [chain_length(chain, rows) for chain in chains.values()]
    elements = _band_elements(lengths, size, grading, rows)
    fractions = {node: _graded_fractions(length, size, grading, elements) for node, length in zip(chains, lengths, strict=True)}
    next_tag = int(gmsh.model.mesh.getMaxNodeTag()) + 1
    new_points: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # interior node tag -> (position, parameters)
    new_rim: dict[int, list[tuple[int, float, np.ndarray]]] = {}  # curve -> (tag, curve parameter, position)
    graded: dict[int, list[int]] = {}
    for node, chain in chains.items():
        path = paths[node]
        end = rows * _PATH_SAMPLES
        tags = [node]
        for target in fractions[node][1:-1] * path.lengths[end]:
            uv = np.array([np.interp(target, path.lengths[: end + 1], path.parameters[: end + 1, axis]) for axis in range(2)])
            new_points[next_tag] = (np.reshape(gmsh.model.getValue(2, top, uv.tolist()), 3), uv)
            tags.append(next_tag)
            next_tag += 1
        graded[node] = [*tags, chain[rows]]

    replaced: set[int] = set()
    added: list[list[int]] = []
    for edge, index in band.items():
        first, second = edge
        quad = side.quadrangles[index]
        forward = quad[(quad.index(first) + 1) % 4] == second
        for row in range(elements):
            cell = [graded[first][row], graded[second][row], graded[second][row + 1], graded[first][row + 1]]
            added.append(cell if forward else cell[::-1])
        replaced.update(_band_rows(side, chains, edge, rows, quad_index))
    for corner, index in corner_quads.items():
        cell, next_tag = _corner_grid(top, side, corner, side.quadrangles[index], graded, elements, next_tag, new_points, new_rim)
        added.extend(cell)
        replaced.add(index)
    kept = [quad for index, quad in enumerate(side.quadrangles) if index not in replaced]
    _replace_side_mesh(top, side, kept + added, new_points, new_rim)
    logger.debug(
        "Graded the side's quadrilaterals across its rims: {} rows of {:.3g}-{:.3g} replaced by {}, {} convex corners",
        rows,
        min(lengths),
        max(lengths),
        elements,
        len(corners),
    )
    return True


@dataclass(frozen=True)
class _ChainPath:
    """A chain of nodes sampled densely along the surface, _PATH_SAMPLES samples per edge, with lengths on the articular side."""

    parameters: np.ndarray  # (K, 2) on the meshed side, linear between the nodes
    lengths: np.ndarray  # (K,) cumulative length on the articular side


def _chain_path(chain: list[int], side: _SideMesh, measured: dict[int, np.ndarray], articular: int) -> _ChainPath:
    """Sample a chain between its nodes' parameters on the articular side, its rim node at its measured position.

    The sides' parameterization is stretched near the rim by the walls' tilt
    (geo.sheet), so a point linear in the parameters between two nodes is
    not as far along as it is in the parameters: placing nodes so left the
    synthetic sheet's rim row 9% wider than its chains' lengths gave.
    """
    nodes = np.array([side.parameters[tag] for tag in chain])
    steps = np.linspace(0.0, 1.0, _PATH_SAMPLES + 1)[:-1]
    parameters = np.vstack([*(start + np.outer(steps, finish - start) for start, finish in pairwise(nodes)), nodes[-1:]])
    points = np.reshape(gmsh.model.getValue(2, articular, parameters.ravel().tolist()), (-1, 3))
    points[0] = measured[chain[0]]
    lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    return _ChainPath(parameters, lengths)


def _far_positions(top: int, bottom: int, side: _SideMesh) -> dict[int, np.ndarray]:
    """Return the far end of every node's column, as _columns finds them: on bottom at the same parameters, or along a wall's ruling."""
    interior = [tag for tag in side.positions if tag not in side.rim]
    parameters = np.ravel([side.parameters[tag] for tag in interior]).tolist()
    far = dict(zip(interior, np.reshape(gmsh.model.getValue(2, bottom, parameters), (-1, 3)), strict=True))
    for tag, curve in side.rim.items():
        wall = next(face for face in _faces_of(curve) if face != top)
        on_wall = np.reshape(gmsh.model.reparametrizeOnSurface(1, curve, [side.rim_parameters[tag]], wall), 2)
        low, high = gmsh.model.getParametrizationBounds(2, wall)
        end = high[1] if abs(on_wall[1] - low[1]) < abs(on_wall[1] - high[1]) else low[1]
        far[tag] = np.reshape(gmsh.model.getValue(2, wall, [float(on_wall[0]), float(end)]), 3)
    return far


def _side_mesh(top: int) -> _SideMesh:
    element_tags, element_nodes = gmsh.model.mesh.getElementsByType(_QUADRANGLE_TYPES[1], top)
    quadrangles = np.asarray(element_nodes, dtype=np.int64).reshape(len(element_tags), 4).tolist()
    tags, coordinates, parameters = gmsh.model.mesh.getNodes(2, top, includeBoundary=False, returnParametricCoord=True)
    positions = {int(tag): point for tag, point in zip(tags, np.reshape(coordinates, (-1, 3)), strict=True)}
    surface = {int(tag): uv for tag, uv in zip(tags, np.reshape(parameters, (-1, 2)), strict=True)}
    rim: dict[int, int] = {}
    rim_parameters: dict[int, float] = {}
    rim_edges: dict[frozenset[int], int] = {}
    for curve in _rims(top):
        tags, coordinates, parameters = gmsh.model.mesh.getNodes(1, curve, includeBoundary=True, returnParametricCoord=True)
        on_surface = np.reshape(gmsh.model.reparametrizeOnSurface(1, curve, parameters, top), (-1, 2))
        for tag, point, uv, parameter in zip(tags, np.reshape(coordinates, (-1, 3)), on_surface, parameters, strict=True):
            positions.setdefault(int(tag), point)
            surface.setdefault(int(tag), uv)
            if int(tag) not in rim:
                rim[int(tag)] = curve
                rim_parameters[int(tag)] = float(parameter)
        _, lines = gmsh.model.mesh.getElementsByType(1, curve)
        for first, second in np.reshape(lines, (-1, 2)):
            rim_edges[frozenset((int(first), int(second)))] = curve
    return _SideMesh(quadrangles, positions, surface, rim, rim_parameters, rim_edges)


def _band_rows(side: _SideMesh, chains: dict[int, list[int]], edge: frozenset[int], rows: int, quad_index: dict[frozenset[int], int]) -> list[int]:
    """Return the quadrilaterals between the chains from a rim edge's nodes, row by row, or raise KeyError if one is missing."""
    first, second = edge
    return [quad_index[frozenset((chains[first][row], chains[second][row], chains[second][row + 1], chains[first][row + 1]))] for row in range(rows)]


def _band_quadrangles(
    side: _SideMesh, chains: dict[int, list[int]], rows: int, quad_index: dict[frozenset[int], int], corner_quads: dict[int, int]
) -> dict[frozenset[int], int] | None:
    """Return each rim edge between regular rim nodes with its quadrilateral on the rim, or None if the band's rows are not strips."""
    band: dict[frozenset[int], int] = {}
    used: set[int] = set(corner_quads.values())
    for edge in side.rim_edges:
        if not all(node in chains for node in edge):
            continue
        try:
            quads = _band_rows(side, chains, edge, rows, quad_index)
        except KeyError:
            return None
        if used & set(quads):
            return None
        used.update(quads)
        band[edge] = quads[0]
    for corner, index in corner_quads.items():
        quad = side.quadrangles[index]
        across = quad[(quad.index(corner) + 2) % 4]
        if across in side.rim or any(node not in chains for node in quad if node not in (corner, across)):
            return None
    return band


def _band_elements(lengths: list[float], size: float, grading: EdgeGrading, rows: int) -> int:
    """Return the fewest rows the band's chains can take that leave the rim row edge_size across, within _RIM_ROW_TOLERANCE.

    The chains are divided alike, but differ in length along the rim, so
    the rim row's size varies too: it must be within the tolerance on
    _RIM_ROW_QUANTILE of them. A coarser rim than inside never needs more
    rows than the band has.
    """
    if grading.edge_size >= size:
        return max(1, min(rows, round(float(np.mean(lengths)) / grading.edge_size)))
    limit = grading.edge_size * (1 + _RIM_ROW_TOLERANCE)
    elements = 1
    while elements < _MAX_BAND_ROWS:
        firsts = [length * _graded_fractions(length, size, grading, elements)[1] for length in lengths]
        if float(np.quantile(firsts, _RIM_ROW_QUANTILE)) <= limit:
            break
        elements += 1
    return elements


def _graded_fractions(length: float, size: float, grading: EdgeGrading, elements: int) -> np.ndarray:
    """Return the fractions of a chain's length at which elements edges divide the integral of 1 / h along it equally."""
    along = np.linspace(0.0, length, _BAND_SAMPLES)
    density = 1 / graded_size(along, size, grading.edge_size, grading.gradient)
    counts = np.concatenate(([0.0], np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(along))))
    return np.interp(np.linspace(0.0, counts[-1], elements + 1), counts, along) / length


def _corner_grid(
    top: int,
    side: _SideMesh,
    corner: int,
    quad: list[int],
    graded: dict[int, list[int]],
    elements: int,
    next_tag: int,
    new_points: dict[int, tuple[np.ndarray, np.ndarray]],
    new_rim: dict[int, list[tuple[int, float, np.ndarray]]],
) -> tuple[list[list[int]], int]:
    """Divide a convex corner's quadrilateral into an elements by elements grid graded toward the corner.

    With the quadrilateral (a, corner, c, d), the chains a-d and c-d are
    graded from the rim; the rim edge a-corner is divided as the chain d-c
    opposite it, and corner-c as a-d, so the grid is finest at the corner.
    """
    position = quad.index(corner)
    a, c = quad[(position - 1) % 4], quad[(position + 1) % 4]
    chain_a, chain_c = graded[a], graded[c]  # from the rim to the node across from the corner
    fraction_a = _fractions_of(side, new_points, chain_a)
    fraction_c = _fractions_of(side, new_points, chain_c)
    to_corner, next_tag = _rim_nodes(top, side, a, corner, 1 - fraction_c[::-1], next_tag, new_rim)
    from_corner, next_tag = _rim_nodes(top, side, corner, c, fraction_a, next_tag, new_rim)
    # grid[i][j]: i from a's row (rim a-corner) to d's row (d-c), j from a's column (a-d) to the corner's (corner-c).
    grid = np.zeros((elements + 1, elements + 1), dtype=np.int64)
    grid[0, :] = to_corner
    grid[:, 0] = chain_a
    grid[-1, :] = chain_c[::-1]
    grid[:, -1] = from_corner
    uv = {tag: _parameters_of(side, new_points, tag) for tag in grid[[0, -1], :].ravel().tolist() + grid[:, [0, -1]].ravel().tolist()}
    xi = (_fractions_of(side, new_points, grid[0].tolist()) + _fractions_of(side, new_points, grid[-1].tolist())) / 2
    eta = (_fractions_of(side, new_points, grid[:, 0].tolist()) + _fractions_of(side, new_points, grid[:, -1].tolist())) / 2
    for i in range(1, elements):
        for j in range(1, elements):
            e, x = eta[i], xi[j]
            point = (
                (1 - e) * uv[grid[0, j]]
                + e * uv[grid[-1, j]]
                + (1 - x) * uv[grid[i, 0]]
                + x * uv[grid[i, -1]]
                - (1 - x) * (1 - e) * uv[grid[0, 0]]
                - x * (1 - e) * uv[grid[0, -1]]
                - (1 - x) * e * uv[grid[-1, 0]]
                - x * e * uv[grid[-1, -1]]
            )
            new_points[next_tag] = (np.reshape(gmsh.model.getValue(2, top, point.tolist()), 3), point)
            grid[i, j] = next_tag
            next_tag += 1
    # Each cell runs from a's corner toward the corner, then toward c, as the quadrilateral lists a, corner, c, d.
    cells = [[int(grid[i, j]), int(grid[i, j + 1]), int(grid[i + 1, j + 1]), int(grid[i + 1, j])] for i in range(elements) for j in range(elements)]
    return cells, next_tag


def _parameters_of(side: _SideMesh, new_points: dict[int, tuple[np.ndarray, np.ndarray]], tag: int) -> np.ndarray:
    return new_points[tag][1] if tag in new_points else side.parameters[tag]


def _fractions_of(side: _SideMesh, new_points: dict[int, tuple[np.ndarray, np.ndarray]], tags: list[int]) -> np.ndarray:
    """Return the fractions of the way along a chain of nodes, by length."""
    points = np.array([new_points[tag][0] if tag in new_points else side.positions[tag] for tag in tags])
    lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    return lengths / lengths[-1]


def _rim_nodes(
    top: int, side: _SideMesh, start: int, end: int, fractions: np.ndarray, next_tag: int, new_rim: dict[int, list[tuple[int, float, np.ndarray]]]
) -> tuple[list[int], int]:
    """Divide a rim edge at fractions of its length with new nodes on its curve, returning the edge's nodes from start to end."""
    curve = side.rim_edges[frozenset((start, end))]
    low, high = gmsh.model.getParametrizationBounds(1, curve)
    samples = np.linspace(low[0], high[0], _CURVE_SAMPLES)
    points = np.reshape(gmsh.model.getValue(1, curve, samples.tolist()), (-1, 3))
    tree = KDTree(points)
    tags = [start]
    for fraction in fractions[1:-1]:
        nearest = int(tree.query((1 - fraction) * side.positions[start] + fraction * side.positions[end])[1])
        uv = np.reshape(gmsh.model.reparametrizeOnSurface(1, curve, [float(samples[nearest])], top), 2)
        side.parameters[next_tag] = uv
        side.positions[next_tag] = points[nearest]
        new_rim.setdefault(curve, []).append((next_tag, float(samples[nearest]), points[nearest]))
        tags.append(next_tag)
        next_tag += 1
    return [*tags, end], next_tag


def _replace_side_mesh(
    top: int,
    side: _SideMesh,
    quadrangles: list[list[int]],
    new_points: dict[int, tuple[np.ndarray, np.ndarray]],
    new_rim: dict[int, list[tuple[int, float, np.ndarray]]],
) -> None:
    """Replace the current model's mesh of top by quadrangles, adding new interior nodes and new nodes on rim curves."""
    used = {node for quad in quadrangles for node in quad}
    interior = sorted(node for node in used if node not in side.rim and not any(node == tag for tags in new_rim.values() for tag, _, _ in tags))
    gmsh.model.mesh.clear([(2, top)])
    for curve, nodes in new_rim.items():
        tags, coordinates, parameters = gmsh.model.mesh.getNodes(1, curve, includeBoundary=False, returnParametricCoord=True)
        _, lines = gmsh.model.mesh.getElementsByType(1, curve)
        by_tag = {
            int(tag): (float(parameter), point) for tag, parameter, point in zip(tags, parameters, np.reshape(coordinates, (-1, 3)), strict=True)
        }
        by_tag |= {tag: (parameter, point) for tag, parameter, point in nodes}
        segments = [(int(first), int(second)) for first, second in np.reshape(lines, (-1, 2))]
        ends = {int(tag) for _, tag in gmsh.model.getBoundary([(1, curve)], oriented=False)}
        vertex_nodes = {int(gmsh.model.mesh.getNodes(0, point)[0][0]) for point in ends}
        # Each segment's new nodes, ordered by curve parameter between its ends.
        parameter_of = {tag: value for tag, (value, _) in by_tag.items()}
        split: list[int] = []
        for first, second in segments:
            inside = [tag for tag, _, _ in nodes if _between(tag, first, second, side)]
            if not inside:
                split.extend((first, second))
                continue
            ordered = sorted(inside, key=lambda tag: float(np.linalg.norm(side.positions[tag] - side.positions[first])))
            chain = [first, *ordered, second]
            for one, two in pairwise(chain):
                split.extend((one, two))
        gmsh.model.mesh.clear([(1, curve)])
        own = sorted(tag for tag in by_tag if tag not in vertex_nodes)
        gmsh.model.mesh.addNodes(1, curve, own, np.ravel([by_tag[tag][1] for tag in own]).tolist(), [parameter_of[tag] for tag in own])
        start = int(gmsh.model.mesh.getMaxElementTag()) + 1
        gmsh.model.mesh.addElementsByType(curve, 1, list(range(start, start + len(split) // 2)), split)
    positions = [new_points[node][0] if node in new_points else side.positions[node] for node in interior]
    parameters = [new_points[node][1] if node in new_points else side.parameters[node] for node in interior]
    gmsh.model.mesh.addNodes(2, top, interior, np.ravel(positions).tolist(), np.ravel(parameters).tolist())
    start = int(gmsh.model.mesh.getMaxElementTag()) + 1
    gmsh.model.mesh.addElementsByType(top, _QUADRANGLE_TYPES[1], list(range(start, start + len(quadrangles))), np.ravel(quadrangles).tolist())


def _between(tag: int, first: int, second: int, side: _SideMesh) -> bool:
    """Whether a new rim node lies on the segment between two rim nodes."""
    a, b, point = side.positions[first], side.positions[second], side.positions[tag]
    length = float(np.linalg.norm(b - a))
    return float(np.linalg.norm(point - a) + np.linalg.norm(b - point)) < length * (1 + 1e-3)


def quadrangulate(surfaces: list[int], size: float, algorithm: QuadAlgorithm, name: str = "the surface", grading: EdgeGrading | None = None) -> None:
    """Mesh the current model's surfaces with quadrilaterals only, about size across, or graded from some curves.

    If gmsh leaves triangles on any of surfaces, which Frontal-Delaunay
    recombination occasionally does, the size is changed by 2, 4, then 6%
    each way in turn, and as a last resort a mesh at twice the size is
    subdivided, each triangle into three quadrilaterals and each
    quadrilateral into four. Also used for the bones' surfaces (mesh.bone).

    A grading's sizes change with the size in each attempt. The
    quasi-structured algorithm follows a grading only where its cross field
    can add singularities: if its edges' median ratio to the graded size
    falls below _GRADING_FIDELITY, Frontal-Delaunay meshes the surfaces
    instead, with a warning.

    Args:
        surfaces: Tags of the surfaces that must hold quadrilaterals only.
        size: Target length of the edges.
        algorithm: gmsh's algorithm for the quadrilaterals.
        name: What the surfaces are, for messages.
        grading: Curves to grade the edges' length from, or None for size throughout.

    Raises:
        ValueError: If no mesh of quadrilaterals only could be made.
    """
    base: dict[str, float] = {
        "Mesh.RecombineAll": 1,
        "Mesh.MeshSizeFromCurvature": 0,
        "Mesh.MeshSizeExtendFromBoundary": 0,
        "Mesh.MeshSizeFromPoints": 0,
    }
    if grading is not None:
        base["Mesh.QuadqsSizemapMethod"] = _QUADQS_SIZEMAP_FROM_BACKGROUND
    quasi_structured, frontal_delaunay = _GMSH_ALGORITHMS["quasi_structured"], _GMSH_ALGORITHMS["frontal_delaunay"]
    attempts = [(_GMSH_ALGORITHMS[algorithm], size * (1 + change), False) for change in _SIZE_RETRIES]
    if grading is not None and algorithm == "quasi_structured":
        attempts += [(frontal_delaunay, size * (1 + change), False) for change in _SIZE_RETRIES]
    attempts.append((frontal_delaunay, 2 * size, True))
    abandoned = False
    for number, attempt_size, subdivide in attempts:
        if abandoned and number == quasi_structured:
            continue
        # Subdividing a blossom-recombined mesh, as in gmsh's own full-quad recombination, makes quadrilaterals only.
        options = base | {"Mesh.Algorithm": number, "Mesh.RecombinationAlgorithm": _BLOSSOM if subdivide else _RECOMBINATIONS[number]}
        smallest, largest = attempt_size, attempt_size
        edge_size = attempt_size
        _clear_size_maps()
        if grading is not None:
            edge_size = grading.edge_size * attempt_size / size
            smallest, largest = min(edge_size, attempt_size), max(edge_size, attempt_size)
            _set_grading(grading, edge_size, attempt_size)
        options |= {"Mesh.MeshSizeMin": smallest, "Mesh.MeshSizeMax": largest}
        options["Mesh.SubdivisionAlgorithm"] = 1 if subdivide else 0
        with gmsh_options(options):
            gmsh.model.mesh.clear()
            gmsh.model.mesh.generate(2)
            if number == _GMSH_ALGORITHMS["frontal_delaunay"]:
                gmsh.model.mesh.optimize("Laplace2D", niter=_SMOOTHING_SWEEPS)
        triangles = sum(
            len(tags)
            for surface in surfaces
            for element_type, tags in zip(*gmsh.model.mesh.getElements(2, surface)[:2], strict=True)
            if element_type not in _QUADRANGLE_TYPES.values()
        )
        if not triangles and grading is not None and number == quasi_structured:
            fidelity = _grading_fidelity(surfaces, grading, edge_size, attempt_size)
            logger.debug("Quasi-structured quadrilaterals are {:.3g} of the graded size at the median", fidelity)
            if fidelity < _GRADING_FIDELITY:
                logger.warning(
                    "The quasi-structured quadrilaterals on {} are {:.2g} of the graded size at the median, not following "
                    + "the perimeter grading; meshing with frontal_delaunay instead",
                    name,
                    fidelity,
                )
                abandoned = True
                continue
        if not triangles:
            if attempt_size != size or (number != _GMSH_ALGORITHMS[algorithm] and not abandoned):
                logger.warning("Meshed {} with quadrilaterals only at size {:.4g}{}", name, attempt_size, ", subdivided" if subdivide else "")
            return
        logger.debug("gmsh left {} triangles at size {:.4g}", triangles, attempt_size)
    raise ValueError(f"gmsh could not mesh {name} with quadrilaterals only")


def graded_size(distances: np.ndarray, size: float, edge_size: float, gradient: float) -> np.ndarray:
    """Return the target edge length at distances from an edge: edge_size there, changing linearly by gradient per unit of distance to size."""
    if edge_size == size:
        return np.full(np.shape(distances), size)
    return size + (edge_size - size) * np.clip(1 - np.asarray(distances) * gradient / abs(size - edge_size), 0.0, None)


def _grading_fidelity(surfaces: list[int], grading: EdgeGrading, edge_size: float, size: float) -> float:
    """Return the median ratio of the surfaces' quadrilaterals' mean edge length to the graded size at their centers."""
    tags, coordinates, _ = gmsh.model.mesh.getNodes()
    positions = np.zeros((int(np.max(tags)) + 1, 3))
    positions[np.asarray(tags, dtype=np.int64)] = np.reshape(coordinates, (-1, 3))
    corners = np.concatenate(
        [
            positions[np.reshape(nodes, (len(elements), -1))[:, :4]]
            for surface in surfaces
            for element_type, elements, nodes in zip(*gmsh.model.mesh.getElements(2, surface), strict=True)
            if element_type in _QUADRANGLE_TYPES.values()
        ]
    )
    on_curves = np.concatenate([np.reshape(gmsh.model.mesh.getNodes(1, curve, includeBoundary=True)[1], (-1, 3)) for curve in grading.curves])
    distances = KDTree(on_curves).query(corners.mean(axis=1))[0]
    edges = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2).mean(axis=1)
    return float(np.median(edges / graded_size(distances, size, edge_size, grading.gradient)))


def _clear_size_maps() -> None:
    """Remove the current session's size fields and views.

    The quasi-structured algorithm leaves its size map behind as a view and
    a field reading it, and a later quasi-structured mesh sizing itself from
    the background mesh took that stale map: the real lateral tibial
    cartilage, graded after an ungraded mesh, got 38 quadrilaterals instead of 567.
    """
    for tag in gmsh.model.mesh.field.list():
        gmsh.model.mesh.field.remove(tag)
    for tag in gmsh.view.getTags():
        gmsh.view.remove(tag)


def _set_grading(grading: EdgeGrading, edge_size: float, size: float) -> None:
    """Size the current model's mesh by distance from grading's curves, edge_size there and size from abs(size - edge_size) / gradient away.

    gmsh's Distance field samples the curves at points about a quarter of the
    smaller size apart, and a Threshold field interpolates the size linearly
    in the distance.
    """
    field = gmsh.model.mesh.field
    longest = max(gmsh.model.occ.getMass(1, curve) for curve in grading.curves)
    distance = field.add("Distance")
    field.setNumbers(distance, "CurvesList", grading.curves)
    field.setNumber(distance, "Sampling", max(2, math.ceil(longest / min(edge_size, size) * _GRADING_SAMPLES_PER_SIZE)))
    threshold = field.add("Threshold")
    field.setNumber(threshold, "InField", distance)
    field.setNumber(threshold, "SizeMin", edge_size)
    field.setNumber(threshold, "SizeMax", size)
    field.setNumber(threshold, "DistMin", 0.0)
    field.setNumber(threshold, "DistMax", max(abs(size - edge_size) / grading.gradient, 1e-9 * size))
    field.setAsBackgroundMesh(threshold)


def _columns(top: int, bottom: int, order: int) -> _Side:
    """Return the top side's mesh with each node's column end on the bottom side.

    Interior nodes pair with the bottom side's point at the same parameters.
    A rim node's column is the straight line of the wall through it, from
    the rim's parameter mapped onto the wall, so columns stay on the walls.
    """
    quadrangle_type = _QUADRANGLE_TYPES[order]
    element_tags, element_nodes = gmsh.model.mesh.getElementsByType(quadrangle_type, top)
    tags = np.asarray(element_nodes, dtype=np.int64).reshape(len(element_tags), -1)
    unique = np.unique(tags)
    index = {int(tag): position for position, tag in enumerate(unique)}
    near, far = np.zeros((len(unique), 3)), np.zeros((len(unique), 3))

    node_tags, coordinates, parameters = gmsh.model.mesh.getNodes(2, top, includeBoundary=False, returnParametricCoord=True)
    rows = [index[int(tag)] for tag in node_tags]
    near[rows] = np.reshape(coordinates, (-1, 3))
    far[rows] = np.reshape(gmsh.model.getValue(2, bottom, parameters), (-1, 3))

    rim_nodes: list[int] = []
    for rim in _rims(top):
        wall = next(face for face in _faces_of(rim) if face != top)
        node_tags, coordinates, parameters = gmsh.model.mesh.getNodes(1, rim, includeBoundary=True, returnParametricCoord=True)
        on_wall = np.reshape(gmsh.model.reparametrizeOnSurface(1, rim, parameters, wall), (-1, 2))
        low, high = gmsh.model.getParametrizationBounds(2, wall)
        ends = np.where(np.abs(on_wall[:, 1] - low[1]) < np.abs(on_wall[:, 1] - high[1]), high[1], low[1])
        rows = [index[int(tag)] for tag in node_tags]
        near[rows] = np.reshape(coordinates, (-1, 3))
        far[rows] = np.reshape(gmsh.model.getValue(2, wall, np.column_stack((on_wall[:, 0], ends)).ravel().tolist()), (-1, 3))
        rim_nodes.extend(rows)
    quadrangles = np.vectorize(index.__getitem__)(tags)
    corners = np.unique(quadrangles[:, :4])
    rim = np.intersect1d(np.unique(rim_nodes), corners)
    logger.debug("Meshed the sheet's side with {} quadrilaterals and {} nodes, {} on its rims", len(quadrangles), len(unique), len(rim))
    return _Side(near, far, quadrangles, rim)


def _extrude(side: _Side, positions: np.ndarray, order: int, incomplete: bool, top_is_articular: bool) -> Mesh:
    """Stack hexahedra through the thickness on a side's quadrilaterals, along their nodes' columns.

    positions are the layers' fractions of the way along each column, from
    the meshed side, the top; top_is_articular says whether it is the
    articular side, naming the sides' sets.
    """
    through = (len(positions) - 1) // order
    fractions = positions[:, np.newaxis, np.newaxis]
    mesh, layer = stack_layers((1 - fractions) * side.near + fractions * side.far, side.quadrangles, order, incomplete, side.rim)
    # The faces wholly in the first layer lie on the top side, those in the last on the bottom.
    faces = boundary_faces(mesh.elements)
    on_top = np.concatenate([np.all(layer[connectivity] == 0, axis=1) for connectivity in faces.values()])
    on_bottom = np.concatenate([np.all(layer[connectivity] == through * order, axis=1) for connectivity in faces.values()])
    mesh = mesh.with_face_sets(
        {ARTICULAR_SIDE: on_top, BONE_SIDE: on_bottom} if top_is_articular else {ARTICULAR_SIDE: on_bottom, BONE_SIDE: on_top}, faces
    )
    logger.debug("Extruded {} hexahedra through {} layers", sum(len(rows) for rows in mesh.elements.values()), through)
    return mesh


def stack_layers(
    layers: np.ndarray, quadrangles: np.ndarray, order: int, incomplete: bool, columns: np.ndarray | None = None
) -> tuple[Mesh, np.ndarray]:
    """Stack hexahedra on quadrilaterals through layers of their nodes' positions, without faces or sets.

    Each hexahedron spans order + 1 consecutive layers, its nodes matched
    to the quadrilateral's nodes at the same reference (u, v). The
    quadrilaterals' orientation does not matter: if the hexahedra would come
    out inverted, the layers are stacked in reverse.

    Also used for the meniscus's swept hexahedra (mesh.meniscus).

    Args:
        layers: (L, N, 3) positions of the quadrilaterals' N nodes in each
            layer, L = elements * order + 1, the middle layers of quadratic
            elements included.
        quadrangles: (Q, 4 or 9) indices of each quadrilateral's nodes, in gmsh's ordering.
        order: Polynomial order of the quadrilaterals and hexahedra, 1 or 2.
        incomplete: Make 20-node instead of 27-node hexahedra at order 2.
        columns: Indices of corner nodes whose columns through the layers
            stay straight, which become the mesh's straight_lines.

    Returns:
        The mesh, and the index of each of its nodes' layer in layers.
    """
    layer_count, count = layers.shape[:2]
    through = (layer_count - 1) // order
    hexahedron_type = _HEXAHEDRON_TYPES[order, incomplete and order == 2]
    quadrangle_type = _QUADRANGLE_TYPES[order]
    with gmsh_session():
        name = gmsh.model.mesh.getElementProperties(hexahedron_type)[0]
        hexahedron_local = np.reshape(gmsh.model.mesh.getElementProperties(hexahedron_type)[4], (-1, 3))
        quadrangle_local = np.reshape(gmsh.model.mesh.getElementProperties(quadrangle_type)[4], (-1, 2))
    # Each hexahedron node is a quadrilateral node at the same (u, v), w steps of order up its element's first layer.
    matches = np.all(np.isclose(hexahedron_local[:, np.newaxis, :2], quadrangle_local[np.newaxis]), axis=-1)
    which = np.argmax(matches, axis=1)
    rise = np.rint((hexahedron_local[:, 2] + 1) / 2 * order).astype(np.int64)
    elements = np.vstack([(layer * order + rise) * count + quadrangles[:, which] for layer in range(through)])

    order_of_layers = np.arange(layer_count)
    nodes = layers.reshape(-1, 3)
    corners = nodes[elements[:, :8]]
    determinants = np.einsum("ij,ij->i", np.cross(corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0]), corners[:, 4] - corners[:, 0])
    if np.median(determinants) < 0:
        order_of_layers = order_of_layers[::-1]
        nodes = layers[order_of_layers].reshape(-1, 3)
    lines = np.zeros((0, 2), dtype=np.int64)
    if columns is not None and len(columns):
        lines = np.stack([columns + layer * count for layer in range(0, layer_count, order)], axis=1)

    used, elements = np.unique(elements, return_inverse=True)
    remap = np.full(len(nodes), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    mesh = Mesh(nodes[used], {name: elements.reshape(-1, len(hexahedron_local))}, {name: hexahedron_type}, remap[lines])
    return mesh, order_of_layers[used // count]


def sheet_partition_brep(
    brep: BRep,
    element_size: float,
    quad_algorithm: QuadAlgorithm = "quasi_structured",
    perimeter_size: float | None = None,
    perimeter_gradient: float = DEFAULT_PERIMETER_GRADIENT,
) -> BRep:
    """Build the partition of a sheet's solid into blocks that its hexahedral mesh's irregular nodes define, one volume per block.

    The side is meshed as hexahedral_mesh meshes it. The straight lines of
    edges through the quadrilaterals' irregular nodes, interior nodes with
    other than four quadrilaterals and rim nodes with other than two, run
    until they reach a rim or another irregular node. They divide the
    quadrilaterals into four-sided patches of regular grids, the mesh's base
    complex. Each patch becomes a block: a patch on each side through its
    nodes' columns' ends, and ruled walls along its columns. The blocks are
    fragmented so neighbors share faces, as for transfinite meshing.

    The quasi-structured algorithm leaves few irregular nodes and so few
    blocks: 10 on the real lateral tibial cartilage and 32 on the femoral at
    2 mm. Frontal-Delaunay quadrilaterals leave many, and most of their
    blocks would be single elements. Grading toward the perimeter
    (perimeter_size) adds irregular nodes where the size changes.

    Raises:
        ValueError: If perimeter_size or perimeter_gradient is not positive, brep is not a sheet's solid, a patch is not a regular
            grid, as around a hole no line crosses, or fragmenting the blocks fails.
    """
    _check_grading(perimeter_size, perimeter_gradient)
    with gmsh_session():
        import_solid(brep)
        top, bottom = _sheet_sides()
        side = _quadrangulate(top, bottom, element_size, 1, quad_algorithm, _perimeter_grading(top, perimeter_size, perimeter_gradient))
    grids = [_right_handed(grid, side) for grid in _base_complex(side.quadrangles, side.rim)]
    logger.debug("The side's base complex has {} patches", len(grids))
    blocks = [(side.near[grid], side.far[grid]) for grid in grids]
    return _blocks_to_brep(blocks, grids, float(np.median(np.linalg.norm(side.far - side.near, axis=1))))


def _right_handed(grid: np.ndarray, side: _Side) -> np.ndarray:
    """Return a patch's grid, transposed if needed so its rows, columns, and columns toward the far side form a right-handed frame.

    Open Cascade makes a block with the other handedness a volume of negative size, which fragmenting then mishandles.
    """
    corner = side.near[grid[0, 0]]
    frame = np.array([side.near[grid[1, 0]] - corner, side.near[grid[0, 1]] - corner, side.far[grid[0, 0]] - corner])
    return grid if np.linalg.det(frame) > 0 else grid.T


# Fuzzy tolerances of fragmenting blocks, tried in turn, as fractions of the sheet's median thickness.
_FRAGMENT_TOLERANCES = (1e-3, 3e-2, 1e-1)


def _base_complex(quadrangles: np.ndarray, rim: np.ndarray) -> list[np.ndarray]:
    """Return the patches of a quadrilateral mesh's base complex as (rows, columns) grids of node indices.

    Raises:
        ValueError: If a patch is not a regular grid.
    """
    boundary = {int(node) for node in rim}
    edge_quads: dict[frozenset[int], list[int]] = {}
    for number, quad in enumerate(quadrangles[:, :4].tolist()):
        for a, b in zip(quad, quad[1:] + quad[:1], strict=True):
            edge_quads.setdefault(frozenset((a, b)), []).append(number)
    neighbors: dict[int, set[int]] = {}
    for edge in edge_quads:
        a, b = tuple(edge)
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    # A regular interior node has four edges, and a regular rim node three.
    irregular = [node for node, around in neighbors.items() if len(around) != (3 if node in boundary else 4)]

    def onward(previous: int, node: int) -> int | None:
        """The edge leaving a regular interior node straight on: the one sharing no quadrilateral with the edge arriving."""
        if node in boundary or len(neighbors[node]) != 4:
            return None
        arriving = set(edge_quads[frozenset((previous, node))])
        return next(other for other in neighbors[node] if other != previous and not arriving & set(edge_quads[frozenset((node, other))]))

    separatrices: set[frozenset[int]] = set()
    for start in irregular:
        for first in neighbors[start]:
            if len(edge_quads[frozenset((start, first))]) == 1:
                continue
            previous, node = start, first
            separatrices.add(frozenset((previous, node)))
            while (following := onward(previous, node)) is not None:
                previous, node = node, following
                separatrices.add(frozenset((previous, node)))

    patch = np.full(len(quadrangles), -1)
    grids = []
    for seed in range(len(quadrangles)):
        if patch[seed] >= 0:
            continue
        members, stack = [seed], [seed]
        patch[seed] = len(grids)
        while stack:
            quad = quadrangles[stack.pop(), :4].tolist()
            for a, b in zip(quad, quad[1:] + quad[:1], strict=True):
                edge = frozenset((a, b))
                if edge in separatrices:
                    continue
                for other in edge_quads[edge]:
                    if patch[other] < 0:
                        patch[other] = len(grids)
                        members.append(other)
                        stack.append(other)
        grids.append(_patch_grid(quadrangles[members, :4]))
    return grids


def _patch_grid(quads: np.ndarray) -> np.ndarray:
    """Return the (rows, columns) grid of node indices of a patch of quadrilaterals forming a regular grid.

    Grid coordinates spread from the first quadrilateral across shared edges:
    the node beyond each end of a shared edge lies as far past it as the
    node before it.

    Raises:
        ValueError: If the quadrilaterals do not form one regular grid.
    """
    error = "The base complex has a patch that is not a regular grid of quadrilaterals"
    first = quads[0].tolist()
    coordinates = {first[0]: (0, 0), first[1]: (1, 0), first[2]: (1, 1), first[3]: (0, 1)}
    edge_quads: dict[frozenset[int], list[int]] = {}
    for number, quad in enumerate(quads.tolist()):
        for a, b in zip(quad, quad[1:] + quad[:1], strict=True):
            edge_quads.setdefault(frozenset((a, b)), []).append(number)

    def beside(quad: list[int], node: int, other: int) -> int:
        """The node of quad joined to node by an edge, other than other."""
        position = quad.index(node)
        return next(candidate for candidate in (quad[position - 1], quad[(position + 1) % 4]) if candidate != other)

    done, stack = {0}, [0]
    while stack:
        quad = quads[stack.pop()].tolist()
        for a, b in zip(quad, quad[1:] + quad[:1], strict=True):
            for number in edge_quads[frozenset((a, b))]:
                if number in done:
                    continue
                neighbor = quads[number].tolist()
                for node, other in ((a, b), (b, a)):
                    inside, outside = beside(quad, node, other), beside(neighbor, node, other)
                    expected = tuple(2 * np.array(coordinates[node]) - np.array(coordinates[inside]))
                    if coordinates.setdefault(outside, expected) != expected:
                        raise ValueError(error)
                done.add(number)
                stack.append(number)
    positions = np.array(list(coordinates.values()))
    positions -= positions.min(axis=0)
    rows, columns = (int(extent) + 1 for extent in positions.max(axis=0))
    grid = np.full((rows, columns), -1, dtype=np.int64)
    grid[positions[:, 0], positions[:, 1]] = list(coordinates)
    if (grid < 0).any() or len(set(coordinates.values())) != len(coordinates) or (rows - 1) * (columns - 1) != len(quads):
        raise ValueError(error)
    return grid


def _blocks_to_brep(blocks: list[tuple[np.ndarray, np.ndarray]], grids: list[np.ndarray], thickness: float) -> BRep:
    """Build one six-sided volume per block, from its (rows, columns, 3) points on each side, fragmented so neighbors share faces.

    Each block's sides are B-spline patches through its points, and a ruled
    wall stands on each of its grid's sides, built once for sides that
    neighboring blocks share; grids give the node indices that identify them.
    Fragmenting is fuzzy, because where the sheet is thin the sides meet the
    walls nearly tangentially, and exact fragmenting left slivers where three
    blocks meet on the real femoral cartilage's rim, while neighboring
    patches there can also overlap by about 0.05 mm. Each of
    _FRAGMENT_TOLERANCES, as fractions of the thickness, is tried in turn
    until every block comes out as one volume of six four-sided faces.

    Raises:
        ValueError: If at every tolerance fragmenting splits blocks or leaves one without six four-sided faces.
    """
    problem = ""
    for tolerance in _FRAGMENT_TOLERANCES:
        with gmsh_session():
            problem = _fragment_blocks(blocks, grids, tolerance * thickness)
            if not problem:
                return export_brep()
        logger.debug("Fragmenting the blocks at tolerance {:.3g} of the thickness failed: {}", tolerance, problem)
    raise ValueError(problem)


def _fragment_blocks(blocks: list[tuple[np.ndarray, np.ndarray]], grids: list[np.ndarray], tolerance: float) -> str:
    """Add the blocks to the current gmsh model and fragment them with a fuzzy tolerance, returning what is wrong with the result, or "" if nothing."""
    walls: dict[tuple[int, ...], int] = {}
    volumes = []
    for (near, far), grid in zip(blocks, grids, strict=True):
        faces = [_add_patch(near), _add_patch(far)]
        for select in (np.s_[0], np.s_[-1], np.s_[:, 0], np.s_[:, -1]):
            nodes = tuple(grid[select].tolist())
            key = min(nodes, nodes[::-1])
            if key not in walls:
                walls[key] = _add_wall(near[select], far[select])
            faces.append(walls[key])
        volumes.append((3, gmsh.model.occ.addVolume([gmsh.model.occ.addSurfaceLoop(faces, sewing=True)])))
    # Sewing copies the shared walls into each block. They are identical
    # surfaces, so fragmenting merges them back into one each.
    with gmsh_options({"Geometry.ToleranceBoolean": tolerance}):
        gmsh.model.occ.fragment(volumes[:1], volumes[1:])
    gmsh.model.occ.synchronize()
    if len(gmsh.model.getEntities(3)) != len(blocks):
        return f"The {len(blocks)} blocks overlap; fragmenting them gave {len(gmsh.model.getEntities(3))} volumes"
    for _, volume in gmsh.model.getEntities(3):
        faces = gmsh.model.getBoundary([(3, volume)], oriented=False)
        sides = [len(gmsh.model.getBoundary([face], combined=False)) for face in faces]
        if sides != [4] * 6:
            return f"Fragmenting the blocks left a volume with {len(faces)} faces of {sides} sides instead of six four-sided faces"
    return ""


def _add_patch(points: np.ndarray) -> int:
    """Add a B-spline surface through a (rows, columns, 3) grid of points, returning its tag.

    Rows and columns are interpolated at uniform parameters, so a patch's
    edge depends only on that edge's points and matches its neighbor's and
    its wall's exactly.
    """
    degree = min(_SPLINE_ORDER, points.shape[0] - 1, points.shape[1] - 1)
    parameters = np.linspace(0.0, 1.0, points.shape[1])
    rows = [clamped_interpolation(parameters, row, min(_SPLINE_ORDER, points.shape[1] - 1)) for row in points]
    return add_swept_surface(rows, min(_SPLINE_ORDER, points.shape[1] - 1), np.linspace(0.0, 1.0, points.shape[0]), degree)


def _add_wall(near: np.ndarray, far: np.ndarray) -> int:
    """Add a ruled surface of straight lines between two (K, 3) rows of points, returning its tag."""
    degree = min(_SPLINE_ORDER, len(near) - 1)
    parameters = np.linspace(0.0, 1.0, len(near))
    rows = [clamped_interpolation(parameters, points, degree) for points in (near, far)]
    return add_swept_surface(rows, degree, np.array([0.0, 1.0]), 1)
