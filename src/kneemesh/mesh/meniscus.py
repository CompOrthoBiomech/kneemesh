"""Hexahedral meshing of the meniscus, swept or in butterfly blocks, and the meniscus's named sets of faces.

hexahedral_mesh takes either B-rep a meniscus's hexahedra are made from:

- The lofted solid with planar caps (geo.meniscus.contours_to_brep). One
  cross-section is meshed with unstructured quadrilaterals (gmsh's
  Frontal-Delaunay for quads), and its nodes are mapped onto stations
  evenly spaced along the loft and joined into hexahedra.
- The five-block butterfly solid (geo.meniscus.contours_to_hex_blocks),
  whose blocks are meshed with structured, transfinite hexahedra.

Either can be graded along its length, from a horn size at both caps to the
circumferential size along the body.

Both meshes of a meniscus have the sets "anterior_horn", "posterior_horn",
and "body" besides "surface" (mesh_sets): the faces on the caps at either
end and on the rest of its surface.
"""

from dataclasses import dataclass, replace
from itertools import pairwise

import gmsh
import numpy as np
from loguru import logger

from kneemesh.brep import BRep, gmsh_session
from kneemesh.mesh.sheet import graded_size, quadrangulate, stack_layers
from kneemesh.mesh_sets import boundary_faces
from kneemesh.tet_meshing import Mesh, gmsh_mesh, gmsh_options, import_solid, require_element_order

# Points sampled around each station of the loft, as the polygon interior nodes are mapped by.
_RING_SAMPLES = 400
# Fewest ring samples on any wall, such as a clipped inner edge's narrow face.
_MIN_WALL_SAMPLES = 16
# Stations along the loft its length is measured through, and samples along each butterfly face's sides.
_LENGTH_SAMPLES = 200
_BLOCK_SAMPLES = 33
_QUADRANGLE_TYPES = {1: 3, 2: 10}
# Samples along the length that a graded size is integrated over, and along each butterfly curve its nodes are placed by.
_GRADING_SAMPLES = 2001
DEFAULT_HORN_GRADIENT = 0.25
"""Default change of the meniscus's hexahedra's edge length along it per unit of length from a horn's cap, toward circumferential_size."""


def hexahedral_mesh(
    brep: BRep,
    transverse_size: float = 1.0,
    circumferential_size: float = 2.0,
    element_order: int = 1,
    second_order_incomplete: bool = False,
    radial_divisions: int | None = None,
    horn_size: float | None = None,
    horn_gradient: float = DEFAULT_HORN_GRADIENT,
) -> Mesh:
    """Mesh a meniscus's lofted solid with swept hexahedra, or its butterfly blocks with structured ones.

    Elements are about transverse_size across the meniscus's cross-section
    and circumferential_size along it, its length measured through the
    sections' centroids. With horn_size, the edges along it are horn_size
    at both caps and change by horn_gradient per unit of length from the
    nearer cap to circumferential_size (see graded_positions).

    A solid of one lofted face and two planar caps, as
    geo.meniscus.contours_to_brep makes with planar caps, is swept: its
    middle cross-section is meshed with quadrilaterals of transverse_size,
    and the section's nodes are mapped onto stations evenly spaced in length
    along the loft (see _swept_layers). These hexahedra can start inverted,
    so optimize them (mesh_optimization.optimize_hexahedral_mesh).

    A solid of six-sided blocks with planar caps, such as the five blocks
    from geo.meniscus.contours_to_hex_blocks, is meshed with transfinite
    surfaces and volumes: each boundary arc on the caps gets the longer of its
    and the opposite arc's length at the middle section over transverse_size,
    so transverse_size holds on the longer and edges are shorter on the
    other, as across a thin inner edge, each spoke from the boundary to the inner block its own mean length over
    transverse_size (or radial_divisions), and the edges running between the
    caps the length over circumferential_size, so each block is a grid of
    quadrilaterals swept along the solid. Opposite arcs and the inner block's
    sides between them have equal divisions, since each outer block's arc
    faces an inner side.

    Args:
        brep: A meniscus's lofted solid with planar caps, or its butterfly blocks.
        transverse_size: Target length of the elements' edges across the meniscus.
        circumferential_size: Target length of the elements' edges along the meniscus.
        element_order: Polynomial order of the elements. 2 gives 27-node hexahedra.
        second_order_incomplete: Omit face and interior nodes from high-order
            elements, giving 20-node instead of 27-node second-order hexahedra.
        radial_divisions: Butterfly blocks only: elements along each spoke,
            from the boundary to the inner block, or None to size them by
            the spokes' length over transverse_size.
        horn_size: Edge length along the meniscus at the horns' caps, or None
            for circumferential_size throughout.
        horn_gradient: Change of the edge length along the meniscus per unit
            of length from a cap, from horn_size to circumferential_size.

    Returns:
        The hexahedral mesh.

    Raises:
        ValueError: If a size or horn_gradient is not positive, radial_divisions is less than 1,
            element_order is out of range, or brep is neither a lofted solid with planar caps nor a solid of
            six-sided blocks with planar caps.
    """
    if transverse_size <= 0 or circumferential_size <= 0:
        raise ValueError(f"Element sizes must be positive, got {transverse_size} and {circumferential_size}")
    if radial_divisions is not None and radial_divisions < 1:
        raise ValueError(f"radial_divisions must be at least 1, got {radial_divisions}")
    if horn_size is not None and horn_size <= 0:
        raise ValueError(f"horn_size must be positive, got {horn_size}")
    if horn_gradient <= 0:
        raise ValueError(f"horn_gradient must be positive, got {horn_gradient}")
    require_element_order(element_order)
    grading = _Grading(circumferential_size, horn_size, horn_gradient)

    with gmsh_session():
        import_solid(brep)
        volumes = [tag for _, tag in gmsh.model.getEntities(3)]
        caps = [tag for _, tag in gmsh.model.getEntities(2) if gmsh.model.getType(2, tag) == "Plane"]
        others = [tag for _, tag in gmsh.model.getEntities(2) if tag not in caps]
        if len(volumes) == 1 and len(caps) == 2 and others:
            if element_order > 2:
                raise ValueError(f"Swept meniscus hexahedra are linear or quadratic, got element_order {element_order}")
            layers, quadrangles = _swept_layers(_walls(others, caps), transverse_size, grading, element_order)
        else:
            return _block_mesh(volumes, caps, transverse_size, grading, radial_divisions, element_order, second_order_incomplete)
    return _swept_mesh(layers, quadrangles, element_order, second_order_incomplete)


@dataclass(frozen=True)
class _Grading:
    """Edge lengths along the meniscus: size, or graded from horn_size at the caps by gradient per unit of length."""

    size: float
    horn_size: float | None
    gradient: float

    def positions(self, length: float, order: int = 1) -> np.ndarray:
        return graded_positions(length, self.size, self.horn_size, self.gradient, order)


def graded_positions(
    length: float, size: float, end_size: float | None = None, gradient: float = DEFAULT_HORN_GRADIENT, order: int = 1
) -> np.ndarray:
    """Return positions of nodes along a length, (elements * order + 1,) from 0 to length, edges about size apart or graded toward its ends.

    Without end_size the edges are equal, round(length / size) of them. With
    it, the target edge length h is end_size at both ends and changes
    linearly by gradient per unit of distance from the nearer end to size,
    which it reaches abs(size - end_size) / gradient in. The element count is
    the integral of 1 / h along the length, rounded, and the nodes divide
    that integral equally, so each edge is about h where it lies. The middle
    nodes of high-order elements divide their element's share equally too.
    """
    if end_size is None or end_size == size:
        elements = max(1, round(length / size))
        return np.linspace(0.0, length, elements * order + 1)
    along = np.linspace(0.0, length, _GRADING_SAMPLES)
    density = 1 / graded_size(np.minimum(along, length - along), size, end_size, gradient)
    counts = np.concatenate(([0.0], np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(along))))
    elements = max(1, round(float(counts[-1])))
    return np.interp(np.linspace(0.0, counts[-1], elements * order + 1), counts, along)


def _block_mesh(
    volumes: list[int], caps: list[int], transverse_size: float, grading: _Grading, radial: int | None, order: int, incomplete: bool
) -> Mesh:
    """Mesh the current model's six-sided blocks with transfinite hexahedra of about the sizes given, radial along the spokes.

    Graded along the meniscus, the curves between the caps are meshed first
    and their nodes moved to the graded positions, each curve's share of
    its own length, before the faces and volumes are meshed.
    """
    six_sided = all(len(gmsh.model.getBoundary([(3, volume)], oriented=False)) == 6 for volume in volumes)
    if not six_sided or len(caps) != 2 * len(volumes):
        raise ValueError(
            "Hexahedral meshing needs a lofted solid with planar caps, as contours_to_brep makes, "
            + "or a solid of six-sided blocks with planar caps, as contours_to_hex_blocks makes"
        )
    families, length = _cap_curve_families(caps)
    positions = grading.positions(length)
    along = len(positions) - 1
    divisions = [radial if radial is not None and family.spokes else max(1, round(family.length / transverse_size)) for family in families]
    counts = {curve: count for family, count in zip(families, divisions, strict=True) for curve in family.curves}
    logger.debug(
        "Meshing butterfly blocks {} elements along, for a length of {:.3g}, and across, {}",
        along,
        length,
        ", ".join(
            f"{count} per {'spoke' if family.spokes else 'arc'} of {family.length:.3g}" for family, count in zip(families, divisions, strict=True)
        ),
    )
    for _, curve in gmsh.model.getEntities(1):
        gmsh.model.mesh.setTransfiniteCurve(curve, counts.get(curve, along) + 1)
    for _, face in gmsh.model.getEntities(2):
        gmsh.model.mesh.setTransfiniteSurface(face)
        gmsh.model.mesh.setRecombine(2, face)
    for volume in volumes:
        gmsh.model.mesh.setTransfiniteVolume(volume)
    gmsh.model.add_physical_group(3, volumes, name="solid")
    groups = meniscus_face_groups()

    if grading.horn_size is not None:
        # Linear first: high-order nodes would be placed on the curves before their corner nodes move.
        gmsh.model.mesh.generate(1)
        _place_curve_nodes([curve for _, curve in gmsh.model.getEntities(1) if curve not in counts], positions / length)
    with gmsh_options({"Mesh.ElementOrder": order, "Mesh.SecondOrderIncomplete": incomplete}):
        gmsh.model.mesh.generate(3)
        return gmsh_mesh(3, groups)


def _place_curve_nodes(curves: list[int], fractions: np.ndarray) -> None:
    """Move the inner nodes of meshed curves to fractions of each curve's length, which must be symmetric about 1/2.

    Symmetric fractions need no curve's direction: both run from one cap to the other.
    """
    for curve in curves:
        tags, _, parameters = gmsh.model.mesh.getNodes(1, curve, includeBoundary=False, returnParametricCoord=True)
        if len(tags) != len(fractions) - 2:
            raise ValueError(f"Curve {curve} has {len(tags)} inner nodes, expected {len(fractions) - 2}")
        low, high = gmsh.model.getParametrizationBounds(1, curve)
        samples = np.linspace(low[0], high[0], _GRADING_SAMPLES)
        points = np.reshape(gmsh.model.getValue(1, curve, samples.tolist()), (-1, 3))
        lengths = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
        placed = np.interp(fractions[1:-1] * lengths[-1], lengths, samples)
        coordinates = np.reshape(gmsh.model.getValue(1, curve, placed.tolist()), (-1, 3))
        for tag, parameter, point in zip(np.asarray(tags)[np.argsort(parameters)], placed, coordinates, strict=True):
            gmsh.model.mesh.setNode(int(tag), point.tolist(), [float(parameter)])


@dataclass(frozen=True)
class _CurveFamily:
    """Curves on the blocks' caps that must have equal divisions, as opposite sides of the caps' and the side faces' grids."""

    curves: set[int]
    spokes: bool  # whether they are the spokes, between the boundary and the inner block
    length: float  # length midway between the caps: of the longest boundary arc, or the spokes' mean


def _cap_curve_families(caps: list[int]) -> tuple[list[_CurveFamily], float]:
    """Return the families of curves on the butterfly blocks' caps, and the blocks' mean length along the outer faces.

    Curves opposite each other in a cap, or at the two ends of a side face,
    belong together: a butterfly has two families of two opposite boundary
    arcs and the inner block's sides facing them, and one of its spokes. Each
    side face spans one curve from cap to cap, whose length midway is its
    shorter iso-parameter line's there.
    """

    def curves_of(face: int) -> set[int]:
        return {abs(tag) for _, tag in gmsh.model.getBoundary([(2, face)], oriented=False)}

    ends = {curve: {tag for _, tag in gmsh.model.getBoundary([(1, curve)], oriented=False)} for cap in caps for curve in curves_of(cap)}
    sides = [face for _, face in gmsh.model.getEntities(2) if face not in caps]
    linked: list[set[int]] = [curves_of(face) & ends.keys() for face in sides]
    for cap in caps:
        linked += [{curve, other} for curve in curves_of(cap) for other in curves_of(cap) if other != curve and not ends[curve] & ends[other]]
    groups: list[set[int]] = []
    for link in linked:
        touching = [group for group in groups if group & link]
        groups = [group for group in groups if not group & link] + [link.union(*touching)]
    measured = {face: _midway_lengths(face) for face in sides}
    outer = [face for face in sides if len(gmsh.model.getAdjacencies(2, face)[0]) == 1]
    families = []
    for group in groups:
        arcs = [measured[face][0] for face in outer if curves_of(face) & group]
        spokes = [measured[face][0] for face in sides if face not in outer and curves_of(face) & group]
        families.append(_CurveFamily(group, not arcs, max(arcs) if arcs else float(np.mean(spokes))))
    return families, float(np.mean([measured[face][1] for face in outer]))


def _midway_lengths(face: int) -> tuple[float, float]:
    """Return the lengths of a face's shorter and longer iso-parameter lines through its parametric middle."""
    samples = np.linspace(0.0, 1.0, _BLOCK_SAMPLES)
    low, high = (np.asarray(bound) for bound in gmsh.model.getParametrizationBounds(2, face))
    grid = np.stack(np.meshgrid(low[0] + samples * (high[0] - low[0]), low[1] + samples * (high[1] - low[1]), indexing="ij"), axis=-1)
    points = np.reshape(gmsh.model.getValue(2, face, grid.reshape(-1).tolist()), (_BLOCK_SAMPLES, _BLOCK_SAMPLES, 3))
    middle = _BLOCK_SAMPLES // 2
    first = float(np.linalg.norm(np.diff(points[:, middle], axis=0), axis=1).sum())
    second = float(np.linalg.norm(np.diff(points[middle], axis=0), axis=1).sum())
    return min(first, second), max(first, second)


@dataclass(frozen=True)
class _Wall:
    """One side face of a swept solid, running around its section from start to end and along it from cap to cap."""

    face: int
    around: int  # index of the face's parameter around the section
    start: float  # parameter around where the wall begins, going around
    end: float
    first: float  # parameter along at the first cap
    last: float  # parameter along at the other cap

    def evaluate(self, turns: np.ndarray, stations: np.ndarray) -> np.ndarray:
        """Evaluate the wall at fractions of the way around it and along the solid, (N, 3)."""
        around = self.start + (self.end - self.start) * turns
        along = self.first + (self.last - self.first) * stations
        parameters = np.column_stack((around, along) if self.around == 0 else (along, around))
        return np.reshape(gmsh.model.getValue(2, self.face, parameters.ravel().tolist()), (-1, 3))


def _walls(sides: list[int], caps: list[int]) -> list[_Wall]:
    """Return a swept solid's side faces in order around its section, all running the same way.

    A face's parameter along the solid is the one whose ends lie on the
    caps; the first cap is caps[0]. A single closed face, the loft of
    unclipped contours, runs around its whole parameter range; several, as
    with a clipped inner edge, are chained where their ends meet midway
    along.
    """
    walls = []
    for face in sides:
        low, high = gmsh.model.getParametrizationBounds(2, face)
        middle = [(low[axis] + high[axis]) / 2 for axis in range(2)]
        gaps = []
        for axis in range(2):
            ends = [list(middle), list(middle)]
            ends[0][axis], ends[1][axis] = low[axis], high[axis]
            points = np.reshape(gmsh.model.getValue(2, face, [*ends[0], *ends[1]]), (2, 3))
            gaps.append([[_distance_to(cap, point) for cap in caps] for point in points])
        distances = np.array(gaps)  # (axis, end, cap)
        along = int(np.argmin(distances.min(axis=2).sum(axis=1)))
        on_first = distances[along, 0, 0] <= distances[along, 1, 0]
        first, last = (low[along], high[along]) if on_first else (high[along], low[along])
        walls.append(_Wall(face, 1 - along, low[1 - along], high[1 - along], first, last))
    if len(walls) == 1:
        return walls

    ordered = [walls.pop(0)]
    while walls:
        end = ordered[-1].evaluate(np.array([1.0]), np.array([0.5]))[0]
        gaps = [[float(np.linalg.norm(wall.evaluate(np.array([fraction]), np.array([0.5]))[0] - end)) for fraction in (0.0, 1.0)] for wall in walls]
        index, side = np.unravel_index(int(np.argmin(gaps)), (len(walls), 2))
        wall = walls.pop(int(index))
        ordered.append(wall if side == 0 else replace(wall, start=wall.end, end=wall.start))
    return ordered


def _distance_to(face: int, point: np.ndarray) -> float:
    """Return the distance from a point to its closest point on a face."""
    closest = np.asarray(gmsh.model.getClosestPoint(2, face, point.tolist())[0])
    return float(np.linalg.norm(closest - point))


def _swept_layers(walls: list[_Wall], transverse_size: float, grading: _Grading, order: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the swept nodes' positions at every station, (stations, N, 3), and the cross-section's quadrilaterals.

    Each station is a ring of about _RING_SAMPLES points around the walls,
    shared among them by length. The stations are evenly spaced in length
    along the curve through the rings' centroids, about the grading's size
    apart, or graded toward the caps, with order - 1 more between each pair
    for high-order nodes. The largest end station's section is meshed with
    quadrilaterals of transverse_size, each wall's stretch of its boundary
    a curve of its own, so nodes lie on the corners between walls. Its
    boundary nodes keep their wall and fraction of the way around it at
    every station and lie exactly on the walls. Its interior nodes keep
    their mean value coordinates in the ring, which reproduce the largest
    section exactly and deform it smoothly with the others, and which lie
    in a station's plane wherever its ring does: the end stations are the
    caps' rims.
    """
    samples = np.linspace(0.0, 1.0, _LENGTH_SAMPLES)
    lengths = [float(np.linalg.norm(np.diff(wall.evaluate(samples, np.full(len(samples), 0.5)), axis=0), axis=1).sum()) for wall in walls]
    counts = np.maximum(_MIN_WALL_SAMPLES, np.round(np.array(lengths) / sum(lengths) * _RING_SAMPLES)).astype(np.int64)
    offsets = np.concatenate(([0], np.cumsum(counts)))

    def rings_at(stations: np.ndarray) -> np.ndarray:
        rings = []
        for wall, count in zip(walls, counts, strict=True):
            turns = np.arange(count) / count
            rings.append(wall.evaluate(np.tile(turns, len(stations)), np.repeat(stations, count)).reshape(len(stations), count, 3))
        return np.concatenate(rings, axis=1)

    centroids = rings_at(samples).mean(axis=1)
    distances = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(centroids, axis=0), axis=1))))
    stations = np.interp(grading.positions(float(distances[-1]), order), distances, samples)
    elements = (len(stations) - 1) // order
    rings = rings_at(stations)
    station_count = len(stations)

    perimeters = np.linalg.norm(np.roll(rings, -1, axis=1) - rings, axis=2).sum(axis=1)
    # Among the elements' end stations only, so high-order meshes share the linear mesh's section.
    reference = rings[order * int(np.argmax(perimeters[::order]))]
    center = reference.mean(axis=0)
    axes = np.linalg.svd(reference - center)[2][:2]
    polygon = (reference - center) @ axes.T
    with gmsh_session():
        points, quadrangles, boundary = _section_quadrangles(polygon, offsets, transverse_size, order)

    interior = np.setdiff1d(np.arange(len(points)), boundary)
    layers = np.zeros((station_count, len(points), 3))
    layers[:, interior] = np.einsum("np,spd->snd", _mean_value_coordinates(points[interior], polygon), rings)
    fractions = _polygon_fractions(points[boundary], polygon) % offsets[-1]
    which = np.searchsorted(offsets, fractions, side="right") - 1
    for index, (wall, count) in enumerate(zip(walls, counts, strict=True)):
        nodes = boundary[which == index]
        turns = (fractions[which == index] - offsets[index]) / count
        on_wall = wall.evaluate(np.tile(turns, station_count), np.repeat(stations, len(nodes)))
        layers[:, nodes] = on_wall.reshape(station_count, len(nodes), 3)
    logger.debug(
        "Meshed the meniscus's cross-section, bounded by {} faces, with {} quadrilaterals, {} nodes on its boundary, "
        + "for {} elements along its length of {:.3g}",
        len(walls),
        len(quadrangles),
        len(boundary),
        elements,
        distances[-1],
    )
    return layers, quadrangles


def _section_quadrangles(polygon: np.ndarray, offsets: np.ndarray, size: float, order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mesh a closed 2D polygon's interior with quadrilaterals in the current model.

    The polygon's points from each offset to the next are one curve, a
    spline through them to the next curve's first point, so mesh nodes lie
    where curves meet; a single stretch is one closed spline.

    Returns:
        The nodes' (N, 2) coordinates, the (Q, 4 or 9) quadrilaterals in
        gmsh's node ordering, and the indices of the nodes on the boundary.
    """
    occ = gmsh.model.occ
    tags = [occ.addPoint(x, y, 0.0) for x, y in polygon]
    if len(offsets) == 2:
        curves = [occ.addSpline([*tags, tags[0]])]
    else:
        curves = [occ.addSpline([*tags[begin:finish], tags[finish % len(tags)]]) for begin, finish in pairwise(offsets.tolist())]
    surface = occ.addPlaneSurface([occ.addCurveLoop(curves)])
    occ.synchronize()
    quadrangulate([surface], size, "frontal_delaunay", "the meniscus's cross-section")
    if order == 2:
        with gmsh_options({"Mesh.SecondOrderIncomplete": 0}):
            gmsh.model.mesh.setOrder(2)
    element_tags, element_nodes = gmsh.model.mesh.getElementsByType(_QUADRANGLE_TYPES[order], surface)
    # Only the quadrilaterals' nodes: the points the splines pass through are free vertices with nodes of their own.
    used, quadrangles = np.unique(np.asarray(element_nodes, dtype=np.int64), return_inverse=True)
    points = np.reshape([gmsh.model.mesh.getNode(int(tag))[0] for tag in used], (-1, 3))[:, :2]
    on_curves = np.concatenate([gmsh.model.mesh.getNodes(1, curve, includeBoundary=True)[0] for curve in curves])
    boundary = np.flatnonzero(np.isin(used, on_curves))
    return points, quadrangles.reshape(len(element_tags), -1), boundary


def _mean_value_coordinates(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Return the (N, P) mean value coordinates of 2D points inside a closed polygon of P vertices.

    Each row sums to 1 and reproduces its point from the polygon's vertices.
    tan(a / 2) is computed as sin(a) / (1 + cos(a)), which stays finite for
    points in line with an edge.
    """
    offsets = polygon[np.newaxis] - points[:, np.newaxis]
    distances = np.linalg.norm(offsets, axis=2)
    following = np.roll(offsets, -1, axis=1)
    sines = offsets[..., 0] * following[..., 1] - offsets[..., 1] * following[..., 0]
    cosines = np.einsum("npd,npd->np", offsets, following)
    half_tangents = sines / (distances * np.roll(distances, -1, axis=1) + cosines)
    weights = (np.roll(half_tangents, 1, axis=1) + half_tangents) / distances
    return weights / weights.sum(axis=1, keepdims=True)


def _polygon_fractions(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Return where points lie around a closed polygon, as fractional vertex indices of their nearest points on it."""
    edges = np.roll(polygon, -1, axis=0) - polygon
    offsets = points[:, np.newaxis] - polygon[np.newaxis]
    along = np.clip(np.einsum("npd,pd->np", offsets, edges) / np.einsum("pd,pd->p", edges, edges), 0.0, 1.0)
    distances = np.linalg.norm(offsets - along[..., np.newaxis] * edges, axis=2)
    nearest = np.argmin(distances, axis=1)
    return nearest + along[np.arange(len(points)), nearest]


def _swept_mesh(layers: np.ndarray, quadrangles: np.ndarray, order: int, incomplete: bool) -> Mesh:
    """Join the section's nodes at every station into hexahedra, naming the caps by the stations at either end."""
    mesh, layer = stack_layers(layers, quadrangles, order, incomplete)
    faces = boundary_faces(mesh.elements)
    ends = [np.concatenate([np.all(layer[connectivity] == end, axis=1) for connectivity in faces.values()]) for end in (0, len(layers) - 1)]
    anterior, posterior = sorted(ends, key=lambda on_cap: float(_cap_y(mesh, faces, on_cap)))
    groups = {ANTERIOR_HORN: anterior, POSTERIOR_HORN: posterior, BODY: ~(anterior | posterior)}
    logger.debug("Swept {} hexahedra through {} layers", sum(len(rows) for rows in mesh.elements.values()), (len(layers) - 1) // order)
    return mesh.with_face_sets(groups, faces)


def _cap_y(mesh: Mesh, faces: dict[str, np.ndarray], on_cap: np.ndarray) -> float:
    """Return the mean y of the nodes of the faces on a cap."""
    connectivity = np.concatenate([rows[:, :4] for rows in faces.values()])
    return float(mesh.nodes[np.unique(connectivity[on_cap]), 1].mean())


ANTERIOR_HORN = "anterior_horn"
"""Name of a meniscus mesh's set of the faces on the cap at its anterior end, and of their nodes."""
POSTERIOR_HORN = "posterior_horn"
"""Name of a meniscus mesh's set of the faces on the cap at its posterior end, and of their nodes."""
BODY = "body"
"""Name of a meniscus mesh's set of the faces on its surface between the horns' caps, and of their nodes."""


def meniscus_face_groups() -> dict[str, list[int]]:
    """Name the current model's meniscus faces, for tet_meshing.tetrahedral_mesh's face_groups: its horns' caps and its body.

    The caps are the planar boundary faces, as on hexahedral blocks and
    planar-capped solids, or, with smooth caps, every boundary face but the
    largest, the loft. Caps sharing curves make one horn. The anterior horn
    is the one at lower y: SimpleITK's physical space is LPS, so y grows
    toward the patient's back.

    Raises:
        ValueError: If the caps do not form two horns.
    """
    boundary = [tag for _, tag in gmsh.model.getEntities(2) if len(gmsh.model.getAdjacencies(2, tag)[0]) == 1]
    planar = [face for face in boundary if gmsh.model.getType(2, face) == "Plane"]
    caps = planar or sorted(boundary, key=lambda face: gmsh.model.occ.getMass(2, face))[:-1]
    curves = {face: {abs(tag) for _, tag in gmsh.model.getBoundary([(2, face)], combined=False, oriented=False)} for face in caps}
    horns: list[set[int]] = []
    for face in caps:
        joined = [horn for horn in horns if any(curves[face] & curves[other] for other in horn)]
        horns = [horn for horn in horns if horn not in joined] + [set().union({face}, *joined)]
    if len(horns) != 2:
        raise ValueError(f"A meniscus's caps should form two horns, got {len(horns)}")

    def y(horn: set[int]) -> float:
        masses = np.array([gmsh.model.occ.getMass(2, face) for face in horn])
        centers = np.array([gmsh.model.occ.getCenterOfMass(2, face) for face in horn])
        return float(masses @ centers[:, 1] / masses.sum())

    anterior, posterior = sorted(horns, key=y)
    return {ANTERIOR_HORN: sorted(anterior), POSTERIOR_HORN: sorted(posterior), BODY: sorted(set(boundary) - set(caps))}
