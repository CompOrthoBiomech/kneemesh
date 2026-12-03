"""Removing overclosure: where built structures' geometry overlaps, moving it apart after every structure is built.

Every structure is built from its own label, and smoothing, thickening, and
fitting let neighbors overlap by a few tenths of a millimeter: on the example
knee the medial meniscus reaches 0.45 mm into its tibial cartilage, the
cartilages 0.15 mm into their bones, and the femoral and tibial cartilages
0.1 mm into each other. resolve_overclosure moves them apart by a priority:

- Cartilage is thin, so it never yields to a meniscus or bone. Where two
  cartilages overlap, both articular sides are lowered toward their bones,
  each by its share of the two local thicknesses, t_a / (t_a + t_b), and the
  sheets rebuilt (geo.sheet.lower_articular).
- Every other structure, in priority order, is pushed out of the union of
  every structure ranked above it: a meniscus by moving its contour points
  out within their slice planes, by a smooth field of moves so its surface
  gets no dents, and lofting them again, which keeps its planar caps and both
  hexahedral designs, and a bone by moving its surface's vertices.

Overlaps are measured against each B-rep's outer boundary, triangulated
finely (brep_boundary), and each bone's surface.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

import gmsh
import numpy as np
from loguru import logger
from scipy.interpolate import BSpline
from scipy.optimize import nnls
from scipy.sparse import block_diag, csc_array, eye_array, kron, vstack
from scipy.sparse.linalg import splu
from scipy.spatial import KDTree
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkFiltersCore import vtkCleanPolyData, vtkImplicitPolyDataDistance, vtkPolyDataNormals

from kneemesh.brep import BRep, clamped_interpolation, gmsh_session, open_chord_parameters
from kneemesh.geo.bone import surface_arrays
from kneemesh.geo.meniscus import second_differences
from kneemesh.geo.sheet import CartilageSheet, lower_articular, plate_bending, sheet_to_brep, surface_grid
from kneemesh.tet_meshing import gmsh_options, import_solid
from kneemesh.vol import ContourSlice

# Edge length, in physical units, of the triangles measuring a B-rep's boundary. Its chordal error on the
# cartilage's and menisci's curvature is about a thousandth of a millimeter.
_TESSELLATION_SIZE = 0.5
# Overlap, in physical units, left unresolved.
_TOLERANCE = 1e-3
# Rounds of measuring and moving.
_ITERATIONS = 10
_CARTILAGE_ITERATIONS = 6
_LOFT_ROUNDS = 4
# A pushed point of a meniscus's lofted boundary also pushes the contour points within this fraction of the diagonal
# of the gaps between them: the corners of the gap it lies in.
_NEIGHBOR_REACH = 0.75
# A contour point's push is projected into its slice's plane; projections shorter than this fraction of the push
# are lengthened only as far as it, so a push nearly along the curve cannot fling a point across the section.
_MIN_IN_PLANE = 0.3
# A meniscus's smooth moves bend freely around the section at a ridge: where a contour turns this many degrees at a
# point, the moves' bending there counts half, falling with the turn's fourth power.
_RIDGE_TURN = 20.0
# Compliance of the demands on a meniscus's smooth moves, relative to the moves' own: opposite demands, where the
# meniscus is squeezed between two structures, then share the shortfall instead of having no solution.
_DEMAND_COMPLIANCE = 1e-3

# Restoring a squeezed inner wall: its cut moves back at most _MAX_RECESSION of the curved part's length from either end,
# found among _RECESSION_SAMPLES steps, where it is within _WALL_TOLERANCE of its height, and the contour's points shift
# with it out to _RECESSION_FADE of the curved part, over twice _MAX_RECESSION so they keep their order.
_MAX_RECESSION = 0.12
_RECESSION_SAMPLES = 241
_WALL_TOLERANCE = 0.02
_RECESSION_FADE = 0.3

# Cartilage is lowered over this fraction of the menisci's smoothing length: a wider field lowers more of the thin sheet.
_LOWERING_LENGTH = 1 / 3

DEFAULT_OVERCLOSURE_SMOOTHING = 3.0
"""Default length scale, in physical units, over which a meniscus's moves out of other structures fade (see push_meniscus_out)."""
# Overlap left after moving, in physical units, above which a warning is logged: below it lies within the
# tessellations' accuracy, a few thousandths of a millimeter on the example knee.
_RESIDUAL_WARNING = 0.01
# A point of a cartilage's boundary counts as on its articular side within this height of it, in physical units.
_ARTICULAR_MATCH = 0.05
# A lowered cartilage warns when it ends thinner than this fraction of its minimum thickness.
_THIN_WARNING = 0.5


@dataclass(frozen=True, eq=False)
class Adjustable:
    """A structure's geometry and what it was built from, so it can be moved and built again.

    Give sheet for a cartilage, slices and loft for a meniscus, and neither
    for a bone, whose geometry is its surface. A B-rep with neither is never
    moved.

    Attributes:
        geometry: The B-rep, or a bone's closed triangulated surface.
        sheet: The cartilage sheet the B-rep was built from (geo.sheet.sheet_to_brep).
        slices: The contours the meniscus's B-rep was lofted through.
        loft: Builds the meniscus's B-rep from contours again, as it was built.
    """

    geometry: BRep | vtkPolyData
    sheet: CartilageSheet | None = None
    slices: list[ContourSlice] | None = None
    loft: Callable[[list[ContourSlice]], BRep] | None = None


class Obstacle:
    """A closed triangulated surface whose inside other geometry must leave, with signed distances to it."""

    def __init__(self, surface: vtkPolyData) -> None:
        """Orient a closed surface's normals outward and prepare distance queries."""
        clean = vtkCleanPolyData()
        clean.SetInputData(surface)
        normals = vtkPolyDataNormals()
        normals.SetInputConnection(clean.GetOutputPort())
        normals.AutoOrientNormalsOn()
        normals.ConsistencyOn()
        normals.SplittingOff()
        normals.ComputeCellNormalsOn()
        normals.Update()
        self.surface: vtkPolyData = normals.GetOutput()
        self._distance: vtkImplicitPolyDataDistance = vtkImplicitPolyDataDistance()
        self._distance.SetInput(self.surface)
        bounds = np.array(self.surface.GetBounds())
        self._low: np.ndarray = bounds[0::2]
        self._high: np.ndarray = bounds[1::2]

    def distances(self, points: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
        """Return each of (N, 3) points' signed distance to the surface, negative inside, and its nearest point on it.

        Points farther than reach outside the surface's bounding box are not
        measured: their distance is infinite and their nearest point their own.
        """
        signed = np.full(len(points), np.inf)
        nearest = points.copy()
        near = np.all((points > self._low - reach) & (points < self._high + reach), axis=1)
        closest = [0.0, 0.0, 0.0]
        for index in np.flatnonzero(near):
            signed[index] = self._distance.EvaluateFunctionAndGetClosestPoint(points[index].tolist(), closest)
            nearest[index] = closest
        return signed, nearest

    @property
    def points(self) -> np.ndarray:
        """The surface's (N, 3) vertices."""
        return vtk_to_numpy(self.surface.GetPoints().GetData()).astype(np.float64)

    def pushes(self, points: np.ndarray, clearance: float) -> np.ndarray:
        """Return the (N, 3) moves that take each point inside, or within clearance outside, to clearance outside; zero for the rest."""
        short, nearest, outward = self._short(points, clearance)
        moves = np.zeros_like(points)
        moves[short] = nearest + clearance * outward - points[short]
        return moves

    def recessions(self, points: np.ndarray, clearance: float) -> tuple[np.ndarray, np.ndarray]:
        """Return where this surface must move so that (N, 3) points lie clearance outside it, and how.

        Returns:
            The (M, 3) nearest surface points of the points inside or within
            clearance outside, and the (M, 3) moves that take the surface
            there clearance past them, inward.
        """
        short, nearest, outward = self._short(points, clearance)
        return nearest, points[short] - nearest - clearance * outward

    def _short(self, points: np.ndarray, clearance: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return which points lie inside or within clearance outside, and their nearest surface points and outward normals there."""
        signed, nearest = self.distances(points, clearance + _TOLERANCE)
        short = signed < clearance - _TOLERANCE
        nearest = nearest[short]
        offset = points[short] - nearest
        length = np.linalg.norm(offset, axis=1, keepdims=True)
        # Outward is from the nearest point to an outside point, and the reverse for one inside; a point on the surface takes its normal.
        outward = np.where(length > 1e-12, offset / np.maximum(length, 1e-12) * np.sign(signed[short])[:, np.newaxis], 0.0)
        on_surface = length[:, 0] <= 1e-12
        if on_surface.any():
            outward[on_surface] = self._normals_near(nearest[on_surface])
        return short, nearest, outward

    def depth(self, points: np.ndarray) -> float:
        """Return how far the deepest of (N, 3) points lies inside the surface, 0 if none does."""
        signed, _ = self.distances(points, _TOLERANCE)
        return float(max(0.0, -signed.min())) if len(signed) else 0.0

    def _normals_near(self, points: np.ndarray) -> np.ndarray:
        normals = np.empty_like(points)
        for index, point in enumerate(points):
            gradient = [0.0, 0.0, 0.0]
            self._distance.EvaluateGradient(point.tolist(), gradient)
            normals[index] = np.asarray(gradient) / max(float(np.linalg.norm(gradient)), 1e-12)
        return normals


def brep_boundary(brep: BRep, size: float = _TESSELLATION_SIZE) -> vtkPolyData:
    """Triangulate a solid B-rep's outer boundary, leaving out faces between its volumes, such as a meniscus's butterfly blocks'."""
    with gmsh_session():
        import_solid(brep)
        boundary = {abs(tag) for _, tag in gmsh.model.getBoundary(gmsh.model.getEntities(3), combined=True, oriented=False)}
        options = {"Mesh.MeshSizeMax": size, "Mesh.MeshSizeMin": size / 4, "Mesh.Algorithm": 6, "Mesh.MeshSizeFromCurvature": 0}
        with gmsh_options(options):
            gmsh.model.mesh.generate(2)
        node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
        index = np.zeros(int(np.max(node_tags)) + 1, dtype=np.int64)
        index[np.asarray(node_tags, dtype=np.int64)] = np.arange(len(node_tags))
        triangles = []
        for face in sorted(boundary):
            _, element_nodes = gmsh.model.mesh.getElementsByType(2, face)
            triangles.append(index[np.asarray(element_nodes, dtype=np.int64)].reshape(-1, 3))
    return _polydata(np.asarray(coordinates, dtype=np.float64).reshape(-1, 3), np.vstack(triangles))


def surface_obstacle(geometry: BRep | vtkPolyData) -> Obstacle:
    """Return a structure's geometry as an Obstacle: a B-rep's outer boundary, or a bone's surface."""
    return Obstacle(brep_boundary(geometry) if isinstance(geometry, BRep) else geometry)


def resolve_overclosure(
    structures: Mapping[str, Adjustable], priority: Sequence[str], clearance: float = 0.0, smoothing_length: float = DEFAULT_OVERCLOSURE_SMOOTHING
) -> dict[str, Adjustable]:
    """Move overlapping structures apart, leaving clearance between them.

    Cartilages, those with a sheet, share each overlap between them by
    thickness whatever their order in priority. Every other structure, in
    priority order, highest first, is pushed out of every structure ranked
    above it, as moved. A structure missing from priority, or a B-rep with
    neither sheet nor slices, is never moved, but still pushes others ranked
    below it. Menisci move
    smoothly, over smoothing_length (push_meniscus_out), and cartilages are
    lowered over a third of it.

    Returns:
        Every structure, moved where it overlapped.

    Raises:
        ValueError: If a cartilage ranks below a structure that can be moved, a meniscus or bone.
    """
    ranked = [name for name in priority if name in structures] + [name for name in structures if name not in priority]
    cartilages = [name for name in ranked if structures[name].sheet is not None]
    if cartilages and (movers := [name for name in ranked[: ranked.index(cartilages[-1])] if _movable(structures[name])]):
        raise ValueError(f"Cartilage is never moved for another structure, so it must rank above {', '.join(movers)}; got {ranked}")
    resolved = dict(structures)
    resolved.update(_share_cartilage_overlaps({name: structures[name] for name in cartilages}, clearance, smoothing_length))
    obstacles: dict[str, Obstacle] = {}
    for rank, name in enumerate(ranked):
        if name in cartilages:
            continue
        above = ranked[:rank]
        if above:
            for other in above:
                if other not in obstacles:
                    obstacles[other] = surface_obstacle(resolved[other].geometry)
            resolved[name] = _push_out(name, resolved[name], {other: obstacles[other] for other in above}, clearance, smoothing_length)
    return resolved


def _movable(structure: Adjustable) -> bool:
    """Whether a structure other than a cartilage can be moved: a bone's surface, or a meniscus with its contours."""
    return isinstance(structure.geometry, vtkPolyData) or (structure.slices is not None and structure.loft is not None)


def push_surface_out(surface: vtkPolyData, obstacles: Sequence[Obstacle], clearance: float = 0.0) -> vtkPolyData:
    """Move a closed triangulated surface's vertices so it lies clearance outside the obstacles, keeping its triangles.

    Each round moves the vertices inside an obstacle out of it, and where an
    obstacle's own vertices lie inside the surface, between its vertices,
    the surface's vertices around them that face them inward (_spread).
    """
    points, triangles = surface_arrays(surface)
    points = points.copy()
    reach = _NEIGHBOR_REACH * 2 * float(np.median(np.linalg.norm(points[triangles[:, 0]] - points[triangles[:, 1]], axis=1)))
    for _ in range(_ITERATIONS):
        current = _polydata(points, triangles)
        pushes = _combined_pushes(points, obstacles, clearance)
        locations, demands = _recessions(Obstacle(current), obstacles, clearance)
        if not pushes.any() and not len(demands):
            break
        points += _spread(points, _vertex_normals(current), pushes, locations, demands, reach)
    return _polydata(points, triangles)


def push_meniscus_out(
    slices: list[ContourSlice],
    loft: Callable[[list[ContourSlice]], BRep],
    obstacles: Sequence[Obstacle],
    clearance: float = 0.0,
    smoothing_length: float = DEFAULT_OVERCLOSURE_SMOOTHING,
) -> tuple[list[ContourSlice], BRep]:
    """Move a meniscus's contours so its loft lies clearance outside the obstacles, lofting them again in rounds.

    Each contour point moves within its slice's plane. The loft interpolates
    the contours but can still reach into an obstacle between them, so each
    round also measures the lofted boundary, both its points inside
    obstacles and obstacles' points inside it, and those demand moves of the
    contour points around them that face them (_spread).

    Moving only the points with demands would dent the surface, with an edge
    around each dent. Instead every point moves by the smoothest field of
    moves that meets the demands of every round so far (_SmoothMoves), which
    fades over about smoothing_length around them. The moves are always
    taken from the original contours, so rounds do not add up their edges.

    Pushing one side of the wedge toward the other also squeezes a clipped
    contour's cut, the inner wall, to a fraction of its height within a few
    slices. The cut is then moved back along the wedge to where it has its
    height again, as smoothly along the curve (_restore_walls).

    Args:
        slices: The contours the meniscus was lofted through.
        loft: Builds its B-rep from contours.
        obstacles: The structures to leave.
        clearance: Gap to leave, in physical units.
        smoothing_length: Length scale of the moves, in physical units. 0 moves only the points with demands.

    Returns:
        The moved contours and their loft.
    """
    moved, brep = _clear(slices, loft, obstacles, clearance, smoothing_length)
    if moved is slices or slices[0].straight_from is None:
        return moved, brep
    recut = _restore_walls(moved, _wall_heights(slices), smoothing_length)
    # Recutting only removes material, but the loft between the new contours can differ slightly, so clear it again.
    return (moved, brep) if recut is moved else _clear(recut, loft, obstacles, clearance, smoothing_length)


def _clear(
    slices: list[ContourSlice], loft: Callable[[list[ContourSlice]], BRep], obstacles: Sequence[Obstacle], clearance: float, smoothing_length: float
) -> tuple[list[ContourSlice], BRep]:
    """Move contours out of the obstacles as push_meniscus_out does, without restoring the cut's height."""
    reach = _NEIGHBOR_REACH * _contour_spacing(slices)
    field = _SmoothMoves(slices, smoothing_length)
    moved, brep = slices, loft(slices)
    for _ in range(_LOFT_ROUNDS):
        points = np.vstack([contour.points for contour in moved])
        boundary = Obstacle(brep_boundary(brep))
        pushes = _combined_pushes(points, obstacles, clearance)
        boundary_points = boundary.points
        boundary_pushes = _combined_pushes(boundary_points, obstacles, clearance)
        pushed = np.linalg.norm(boundary_pushes, axis=1) > 0
        locations, demands = _recessions(boundary, obstacles, clearance)
        locations, demands = np.vstack((boundary_points[pushed], locations)), np.vstack((boundary_pushes[pushed], demands))
        if not pushes.any() and not len(demands):
            break
        normals = np.vstack([_outward_normals(contour) for contour in moved])
        field.demand(_spread(points, normals, pushes, locations, demands, reach))
        moved = field.moved()
        brep = loft(moved)
        logger.debug(
            "Moved {} contour points by up to {:.3g} and lofted them again", *_move_summary(points, np.vstack([contour.points for contour in moved]))
        )
    return moved, brep


def _wall_heights(slices: Sequence[ContourSlice]) -> np.ndarray:
    """Return the length of each clipped contour's cut."""
    return np.array([float(np.linalg.norm(contour.points[0] - contour.points[contour.straight_from])) for contour in slices])


def _restore_walls(slices: list[ContourSlice], heights: np.ndarray, length: float) -> list[ContourSlice]:
    """Cut clipped contours off again farther back, where their cuts are as long as heights, and the recession fades smoothly along the curve.

    Each new cut joins the points one recession, an arc length, in from the
    old cut's two corners. The recessions are the smoothest that reach every
    contour's own, over length along the curve, at most _MAX_RECESSION of the
    curved part. The curved part's points shift with its ends, less and less
    up to _RECESSION_FADE of it inward, so corners tracked through the slices
    beyond keep their places.
    """
    end = slices[0].straight_from
    assert end is not None
    fractions = np.linspace(0.0, _MAX_RECESSION, _RECESSION_SAMPLES)
    curves, sizes, needed = [], np.zeros(len(slices)), np.zeros(len(slices))
    for index, (contour, height) in enumerate(zip(slices, heights, strict=True)):
        curved = contour.points[: end + 1]
        parameters = open_chord_parameters(curved)
        degree = min(3, end)
        curve = BSpline(*clamped_interpolation(parameters, curved, degree), degree)
        chords = np.linalg.norm(curve(fractions) - curve(1 - fractions), axis=1)
        reached = np.flatnonzero(chords >= height - _WALL_TOLERANCE * height)
        curves.append((curve, parameters))
        sizes[index] = np.linalg.norm(np.diff(curved, axis=0), axis=1).sum()
        needed[index] = fractions[reached[0] if len(reached) else np.argmax(chords)] * sizes[index]
    if not needed.any():
        return slices
    centers = np.array([contour.center for contour in slices])
    bending = second_differences(np.linalg.norm(np.diff(centers, axis=0), axis=1)) if len(slices) > 2 else np.zeros((0, len(slices)))
    responses = np.linalg.inv(np.eye(len(slices)) + length**4 * bending.T @ bending)
    where = np.flatnonzero(needed)
    recessions = responses[:, where] @ _demand_forces(responses[np.ix_(where, where)], needed[where])
    shares = np.clip(recessions / sizes, 0.0, _MAX_RECESSION)
    logger.debug(
        "Moved the inner wall back by up to {:.3g} where it was squeezed to as little as {:.0%} of its height",
        *_wall_summary(slices, heights, shares * sizes),
    )
    restored = []
    for contour, (curve, parameters), share in zip(slices, curves, shares, strict=True):
        fade = np.maximum(1 - parameters / _RECESSION_FADE, 0.0) ** 2 - np.maximum(1 - (1 - parameters) / _RECESSION_FADE, 0.0) ** 2
        points = _cut_interpolation(contour) @ curve(parameters + share * fade)
        restored.append(replace(contour, points=points, area=_contour_area(contour, points)))
    return restored


def _wall_summary(slices: Sequence[ContourSlice], heights: np.ndarray, recessions: np.ndarray) -> tuple[float, float]:
    return float(recessions.max()), float((_wall_heights(slices) / heights).min())


def _demand_forces(compliance: np.ndarray, amounts: np.ndarray) -> np.ndarray:
    """Return the nonnegative forces at demands that move each at least its amount with the least energy.

    compliance is how far each demand moves under a unit force at each other.
    This is the dual of the quadratic program, as nonnegative least squares.
    Each demand gives way a little (_DEMAND_COMPLIANCE), so opposite ones
    share the shortfall instead of having no solution.
    """
    yielding = compliance.copy()
    yielding[np.diag_indices_from(yielding)] *= 1 + _DEMAND_COMPLIANCE
    factor = np.linalg.cholesky(yielding)
    return nnls(factor.T, np.linalg.solve(factor, amounts), maxiter=30 * len(amounts))[0]


class _SmoothMoves:
    """The smoothest in-plane moves of a meniscus's contour points that meet demands on some of them.

    The moves minimize the sum of their squares plus length^4 times that of
    their second derivatives along the curve and around the sections, as a
    thin plate's bending, subject to each demand: that a point move at least
    so far in a direction. Around a section the bending counts less where
    the contour turns sharply (_RIDGE_TURN), so that pushing the lower side
    up does not push the upper side with it across the thin inner edge.

    A clipped contour's cut moves with its two corners, so it stays straight.
    """

    def __init__(self, slices: list[ContourSlice], length: float) -> None:
        self._slices: list[ContourSlice] = slices
        self._u: np.ndarray = np.repeat([contour.u_axis for contour in slices], [len(contour.points) for contour in slices], axis=0)
        self._v: np.ndarray = np.repeat([contour.v_axis for contour in slices], [len(contour.points) for contour in slices], axis=0)
        # Moves of every point from those of the free ones, which leave out the inside of the cuts.
        self._free: csc_array = csc_array(kron(eye_array(len(slices)), _cut_interpolation(slices[0])))
        bending = length**2 * (_bending(slices) @ self._free)
        self._solve: Callable[[np.ndarray], np.ndarray] = splu(csc_array(self._free.T @ self._free + bending.T @ bending)).solve
        self._moves: np.ndarray = np.zeros((len(self._u), 2))
        self._points: np.ndarray = np.zeros(0, dtype=np.int64)
        self._directions: np.ndarray = np.zeros((0, 2))
        self._amounts: np.ndarray = np.zeros(0)

    def demand(self, moves: np.ndarray) -> None:
        """Demand that each point with a nonzero (N, 3) move go at least that much farther along it than now, and solve for the moves.

        A point can only go along its plane, so it goes farther there, as
        far as _MIN_IN_PLANE allows.
        """
        lengths = np.linalg.norm(moves, axis=1)
        points = np.flatnonzero(lengths)
        in_plane = np.column_stack((np.einsum("ij,ij->i", moves, self._u), np.einsum("ij,ij->i", moves, self._v)))[points]
        planar = np.linalg.norm(in_plane, axis=1)
        points, in_plane, planar = (array[planar > 1e-12] for array in (points, in_plane, planar))
        if not len(points):
            return
        directions = in_plane / planar[:, np.newaxis]
        # Along the plane the point must go length^2 / planar to go length along its move.
        amounts = lengths[points] ** 2 / np.maximum(planar, _MIN_IN_PLANE * lengths[points])
        self._amounts = np.concatenate((self._amounts, np.einsum("ij,ij->i", self._moves[points], directions) + amounts))
        self._points = np.concatenate((self._points, points))
        self._directions = np.vstack((self._directions, directions))
        self._update()

    def moved(self) -> list[ContourSlice]:
        """Return the original contours moved."""
        moves = self._moves[:, :1] * self._u + self._moves[:, 1:] * self._v
        sizes = [len(contour.points) for contour in self._slices]
        return [
            replace(contour, points=points, area=_contour_area(contour, points))
            for contour, move in zip(self._slices, np.split(moves, np.cumsum(sizes)[:-1]), strict=True)
            for points in [contour.points + move]
        ]

    def _update(self) -> None:
        """Solve the quadratic program by its dual, the forces that the demands exert (_demand_forces)."""
        rows = self._free[self._points].toarray()
        responses = self._solve(rows.T)
        forces = _demand_forces((rows @ responses) * (self._directions @ self._directions.T), self._amounts)
        self._moves = self._free @ (responses @ (forces[:, np.newaxis] * self._directions))


def _cut_interpolation(contour: ContourSlice) -> np.ndarray:
    """Return the matrix giving values at all of a contour's points from those at all but the inside of its cut, linear along the cut."""
    count = len(contour.points)
    if contour.straight_from is None:
        return np.eye(count)
    end = contour.straight_from
    matrix = np.eye(count, end + 1)
    fractions = np.arange(1, count - end) / (count - end)
    matrix[end + 1 :, end] = 1 - fractions
    matrix[end + 1 :, 0] = fractions
    return matrix


def _bending(slices: Sequence[ContourSlice]) -> csc_array:
    """Return the matrix taking a value at every contour point to its second derivatives along the curve and around each contour."""
    count = len(slices[0].points)
    centers = np.array([contour.center for contour in slices])
    along = kron(second_differences(np.linalg.norm(np.diff(centers, axis=0), axis=1)), eye_array(count))
    around = []
    index = np.arange(count)
    for contour in slices:
        edges = np.roll(contour.points, -1, axis=0) - contour.points
        after = np.linalg.norm(edges, axis=1)
        before = np.roll(after, 1)
        cosines = np.einsum("ij,ij->i", edges, np.roll(edges, 1, axis=0)) / (before * after)
        weights = 1 / np.sqrt(1 + (np.degrees(np.arccos(np.clip(cosines, -1, 1))) / _RIDGE_TURN) ** 4)
        block = np.zeros((count, count))
        block[index, index - 1] = weights * 2 / (before * (before + after))
        block[index, index] = -weights * 2 / (before * after)
        block[index, (index + 1) % count] = weights * 2 / (after * (before + after))
        around.append(csc_array(block))
    return csc_array(vstack((along, block_diag(around))))


def _recessions(surface: Obstacle, obstacles: Sequence[Obstacle], clearance: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the points of a surface the obstacles' vertices lie inside, or within clearance of, and the inward moves each needs."""
    found = [surface.recessions(obstacle.points, clearance) for obstacle in obstacles]
    if not found:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.vstack([locations for locations, _ in found]), np.vstack([moves for _, moves in found])


def _spread(points: np.ndarray, normals: np.ndarray, pushes: np.ndarray, locations: np.ndarray, demands: np.ndarray, reach: float) -> np.ndarray:
    """Return each point's move: its own push, or the longest of the demands within reach of it that push it inward.

    A demand at a location on the surface between the points moves the
    points around it. Only points facing the demand take it, those whose
    outward normals it opposes: across a thin edge, such as a meniscus's
    inner edge, a point on the other side would be pushed into the obstacle
    there.
    """
    moves = pushes.copy()
    if not len(demands):
        return moves
    lengths = np.linalg.norm(moves, axis=1)
    tree = KDTree(points)
    for demand, neighbors in zip(demands, tree.query_ball_point(locations, reach), strict=True):
        length = float(np.linalg.norm(demand))
        for neighbor in neighbors:
            if length > lengths[neighbor] and demand @ normals[neighbor] < 0:
                moves[neighbor], lengths[neighbor] = demand, length
    return moves


def _combined_pushes(points: np.ndarray, obstacles: Sequence[Obstacle], clearance: float) -> np.ndarray:
    """Return one round's moves out of every obstacle in turn, each measured from where the previous left the points."""
    total = np.zeros_like(points)
    for obstacle in obstacles:
        total += obstacle.pushes(points + total, clearance)
    return total


def _push_out(name: str, structure: Adjustable, obstacles: Mapping[str, Obstacle], clearance: float, smoothing_length: float) -> Adjustable:
    """Move a meniscus or bone out of the obstacles, logging how far it reached into each before and after."""
    geometry = structure.geometry
    if isinstance(geometry, vtkPolyData):
        own = Obstacle(geometry)
    else:
        own = Obstacle(brep_boundary(geometry))
    if not (depths := _overlaps(own, obstacles)):
        return structure
    _log_depths(name, depths)
    if isinstance(geometry, vtkPolyData):
        points = surface_arrays(geometry)[0]
        moved = push_surface_out(geometry, list(obstacles.values()), clearance)
        count, largest = _move_summary(points, surface_arrays(moved)[0])
        logger.info("Moved {} of the {} vertices of {} by up to {:.3g}", count, len(points), name, largest)
        result = replace(structure, geometry=moved)
    elif structure.slices is not None and structure.loft is not None:
        points = np.vstack([contour.points for contour in structure.slices])
        slices, brep = push_meniscus_out(structure.slices, structure.loft, list(obstacles.values()), clearance, smoothing_length)
        count, largest = _move_summary(points, np.vstack([contour.points for contour in slices]))
        logger.info("Moved {} of the {} contour points of {} by up to {:.3g} and lofted them again", count, len(points), name, largest)
        result = replace(structure, geometry=brep, slices=slices)
    else:
        logger.warning("{} cannot be moved, so it still overlaps", name)
        return structure
    if residual := _overlaps(surface_obstacle(result.geometry), obstacles):
        _log_residual(name, residual)
    return result


def _overlaps(surface: Obstacle, obstacles: Mapping[str, Obstacle]) -> dict[str, float]:
    """Return how deep a surface and each obstacle it overlaps reach into each other: the deeper of its vertices in the obstacle and the reverse."""
    depths = {name: max(obstacle.depth(surface.points), surface.depth(obstacle.points)) for name, obstacle in obstacles.items()}
    return {name: depth for name, depth in depths.items() if depth > _TOLERANCE}


def _vertex_normals(surface: vtkPolyData) -> np.ndarray:
    """Return a closed surface's unit outward normal at each vertex, in its own point order."""
    normals = vtkPolyDataNormals()
    normals.SetInputData(surface)
    normals.AutoOrientNormalsOn()
    normals.ConsistencyOn()
    normals.SplittingOff()
    normals.Update()
    output = normals.GetOutput()
    if output.GetNumberOfPoints() != surface.GetNumberOfPoints():
        raise ValueError("The surface's vertex normals do not match its vertices")
    return vtk_to_numpy(output.GetPointData().GetNormals()).astype(np.float64)


def _outward_normals(contour: ContourSlice) -> np.ndarray:
    """Return the unit outward normal, in its plane, at each point of a contour, which runs counterclockwise about the plane's normal."""
    tangents = np.roll(contour.points, -1, axis=0) - np.roll(contour.points, 1, axis=0)
    normals = np.cross(tangents, contour.normal)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def _contour_spacing(slices: Sequence[ContourSlice]) -> float:
    """Return the diagonal of a typical gap between contour points: the median spacing along the curve and around the contours."""
    centers = np.array([contour.center for contour in slices])
    along = float(np.median(np.linalg.norm(np.diff(centers, axis=0), axis=1))) if len(slices) > 1 else 0.0
    around = float(np.median(np.concatenate([np.linalg.norm(contour.points - np.roll(contour.points, 1, axis=0), axis=1) for contour in slices])))
    return float(np.hypot(along, around))


def _share_cartilage_overlaps(cartilages: Mapping[str, Adjustable], clearance: float, smoothing_length: float) -> dict[str, Adjustable]:
    """Lower overlapping cartilages' articular sides, each by its share of the local thicknesses, until none overlaps another.

    Each side is lowered by the smoothest field that reaches every grid
    point's share in every round so far (_smooth_lowering), over a third of
    smoothing_length.
    """
    if len(cartilages) < 2:
        return dict(cartilages)
    base = {name: structure.sheet for name, structure in cartilages.items() if structure.sheet is not None}
    grids = {name: _articular_grid(sheet) for name, sheet in base.items()}
    lowering = {name: np.zeros((len(grid[0]), len(grid[1]))) for name, grid in grids.items()}
    required = {name: np.zeros((len(grid[0]), len(grid[1]))) for name, grid in grids.items()}
    current = dict(cartilages)
    sheets = dict(base)
    for iteration in range(_CARTILAGE_ITERATIONS):
        obstacles = {name: surface_obstacle(structure.geometry) for name, structure in current.items()}
        changed: set[str] = set()
        for name in base:
            s, _, domain, covered = grids[name]
            sheet = sheets[name]
            nodes = domain[covered]
            points = sheet.points(nodes, "articular")
            thickness = sheet.thickness(nodes)
            added = np.zeros(len(points))
            tree = KDTree(nodes)
            reach = _NEIGHBOR_REACH * np.sqrt(2) * float(s[1] - s[0])
            for other, obstacle in obstacles.items():
                if other == name or other not in sheets:
                    continue
                other_sheet = sheets[other]
                # Grid points of this articular side inside the other cartilage lower by their share of the overlap.
                signed, nearest = obstacle.distances(points, clearance + _TOLERANCE)
                short = signed < clearance - _TOLERANCE
                if short.any():
                    if iteration == 0:
                        logger.info("{} overlaps {} by up to {:.3g}", name, other, float(max(0.0, -signed.min())))
                    other_thickness = np.maximum(other_sheet.thickness(other_sheet.frame.local(nearest[short])[0]), 0.0)
                    share = thickness[short] / np.maximum(thickness[short] + other_thickness, 1e-12)
                    added[short] = np.maximum(added[short], share * (clearance - signed[short]))
                # The other's points inside this cartilage, between its grid points, lower the grid points around them.
                locations, moves = obstacles[name].recessions(obstacle.points, clearance)
                if not len(moves):
                    continue
                domain_points, heights = sheet.frame.local(locations)
                on_articular = np.abs(heights - sheet.articular.ev(domain_points[:, 0], domain_points[:, 1])) < _ARTICULAR_MATCH
                demands = np.linalg.norm(moves[on_articular], axis=1)
                own_thickness = np.maximum(sheet.thickness(domain_points[on_articular]), 0.0)
                other_thickness = np.maximum(other_sheet.thickness(other_sheet.frame.local(locations[on_articular])[0]), 0.0)
                demands *= own_thickness / np.maximum(own_thickness + other_thickness, 1e-12)
                for demand, neighbors in zip(demands, tree.query_ball_point(domain_points[on_articular], reach), strict=True):
                    for neighbor in neighbors:
                        added[neighbor] = max(added[neighbor], demand)
            if added.any():
                where = np.flatnonzero(covered)[added > 0]
                required[name].reshape(-1)[where] = lowering[name].reshape(-1)[where] + added[added > 0]
                lowering[name] = _smooth_lowering(required[name], covered, float(s[1] - s[0]), _LOWERING_LENGTH * smoothing_length)
                changed.add(name)
        logger.debug("Round {} of sharing overlaps lowers {}", iteration + 1, ", ".join(sorted(changed)) or "nothing")
        if not changed:
            break
        for name in sorted(changed):
            s, t, _, _ = grids[name]
            sheets[name] = lower_articular(base[name], s, t, lowering[name])
            current[name] = replace(current[name], sheet=sheets[name], geometry=sheet_to_brep(sheets[name]))
    for name in base:
        if lowering[name].any():
            _, _, domain, covered = grids[name]
            sheet = sheets[name]
            thinnest = float(sheet.thickness(domain[covered]).min())
            logger.info("Lowered the articular side of {} by up to {:.3g}; it is at least {:.3g} thick", name, float(lowering[name].max()), thinnest)
            if thinnest < _THIN_WARNING * sheet.min_thickness:
                logger.warning("{} is thinner than half its minimum thickness where it was lowered", name)
    if any(lowering[name].any() for name in base):
        obstacles = {name: surface_obstacle(structure.geometry) for name, structure in current.items()}
        names = list(obstacles)
        for first, name in enumerate(names):
            later = {other: obstacles[other] for other in names[first + 1 :]}
            if residual := _overlaps(obstacles[name], later):
                _log_residual(name, residual)
    return current


def _smooth_lowering(required: np.ndarray, covered: np.ndarray, spacing: float, length: float) -> np.ndarray:
    """Return the smoothest lowering over a domain grid, bending as a thin plate over length, that is at least what is required where any is.

    Only the covered grid points, flattened, are lowered.
    """
    region = covered.reshape(required.shape)
    demands = np.flatnonzero(required[region] > 0)
    bending = length**2 * plate_bending(region, spacing)
    forces = np.zeros((int(region.sum()), len(demands)))
    forces[demands, np.arange(len(demands))] = 1.0
    responses = splu(csc_array(eye_array(len(forces)) + bending.T @ bending)).solve(forces)
    lowering = np.zeros_like(required)
    lowering[region] = responses @ _demand_forces(responses[demands], required[region][demands])
    return lowering


def _articular_grid(sheet: CartilageSheet) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the sheet's surface grid's s and t, its (len(s) * len(t), 2) domain points, s-major, and which of them the sheet covers.

    Points within two grid spacings outside the perimeter count, so a
    lowering reaching the rim does not step down to zero across it.
    """
    s, t = surface_grid(sheet)
    domain = np.stack(np.meshgrid(s, t, indexing="ij"), axis=-1).reshape(-1, 2)
    return s, t, domain, sheet.covers(domain, margin=2 * float(s[1] - s[0]))


def _describe(depths: Mapping[str, float]) -> str:
    return ", ".join(f"{name} by up to {depth:.3g}" for name, depth in depths.items())


def _log_residual(name: str, residual: Mapping[str, float]) -> None:
    """Log what a moved structure still overlaps, warning if any is deeper than _RESIDUAL_WARNING."""
    level = "WARNING" if max(residual.values()) > _RESIDUAL_WARNING else "INFO"
    logger.log(level, "{} still overlaps {}", name, _describe(residual))


def _log_depths(name: str, depths: Mapping[str, float]) -> None:
    logger.info("{} overlaps {}", name, _describe(depths))


def _move_summary(before: np.ndarray, after: np.ndarray) -> tuple[int, float]:
    moves = np.linalg.norm(after - before, axis=1)
    return int(np.count_nonzero(moves > 0)), float(moves.max())


def _contour_area(contour: ContourSlice, points: np.ndarray) -> float:
    u = (points - contour.center) @ contour.u_axis
    v = (points - contour.center) @ contour.v_axis
    return 0.5 * abs(float(np.sum(u * np.roll(v, -1) - np.roll(u, -1) * v)))


def _polydata(points: np.ndarray, triangles: np.ndarray) -> vtkPolyData:
    surface = vtkPolyData()
    vtk_points = vtkPoints()
    vtk_points.SetData(numpy_to_vtk(np.ascontiguousarray(points, dtype=np.float64), deep=True))
    surface.SetPoints(vtk_points)
    cells = vtkCellArray()
    cells.SetData(3, numpy_to_vtk(np.ascontiguousarray(triangles, dtype=np.int64).ravel(), deep=True))
    surface.SetPolys(cells)
    return surface
