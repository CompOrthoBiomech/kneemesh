from collections import Counter

import gmsh
import numpy as np
import pytest

from kneemesh.config import DEFAULT_MENISCUS_ASPECT_WEIGHT
from kneemesh.disk import write_brep
from kneemesh.geo.meniscus import contours_to_hex_blocks
from kneemesh.mesh.meniscus import _mean_value_coordinates, graded_positions, hexahedral_mesh, meniscus_face_groups
from kneemesh.mesh_optimization import mesh_quality, optimize_hexahedral_mesh
from kneemesh.tet_meshing import tetrahedral_mesh
from kneemesh.vol import extract_isocontour, signed_distance_field, smooth_isocontour

# Neighbors of each corner of a gmsh hexahedron, ordered so the corner's
# Jacobian determinant is positive for a valid element.
HEXAHEDRON_CORNER_NEIGHBORS = [(1, 3, 4), (2, 0, 5), (3, 1, 6), (0, 2, 7), (7, 5, 0), (4, 6, 1), (5, 7, 2), (6, 4, 3)]
# A hexahedron as six tetrahedra around its 0-6 diagonal.
HEXAHEDRON_TETRAHEDRA = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
# Elements along each butterfly spoke of meniscus_hexahedra, sized by the spokes' length over 1.8.
RADIAL = 1


def tetrahedron_volumes(nodes, corners):
    a, b, c, d = (nodes[corners[:, index]] for index in range(4))
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6


def hexahedron_volumes(mesh, name) -> np.ndarray:
    corners = mesh.elements[name][:, :8]
    volumes = sum(tetrahedron_volumes(mesh.nodes, corners[:, list(tetrahedron)]) for tetrahedron in HEXAHEDRON_TETRAHEDRA)

    return np.array([volumes]).ravel()


def scaled_corner_jacobians(mesh, name):
    corners = mesh.nodes[mesh.elements[name][:, :8]]
    values = []
    for corner, neighbors in enumerate(HEXAHEDRON_CORNER_NEIGHBORS):
        edges = [corners[:, neighbor] - corners[:, corner] for neighbor in neighbors]
        lengths = np.prod([np.linalg.norm(edge, axis=1) for edge in edges], axis=0)
        values.append(np.einsum("ij,ij->i", edges[0], np.cross(edges[1], edges[2])) / lengths)
    return np.array(values)


def brep_volume(brep, tmp_path):
    from kneemesh.brep import gmsh_session

    path = tmp_path / "shape.brep"
    write_brep(brep, path)
    with gmsh_session():
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        return sum(gmsh.model.occ.getMass(3, volume) for _, volume in gmsh.model.getEntities(3))


def block_counts(mesh):
    """Return a butterfly mesh's elements per boundary arc, the fewer and the more of the two pairs', per spoke, and along.

    With a and b elements per arc of each pair, a horn's boundary has
    2 (a + b) edges, and its faces are the inner block's a by b and the outer
    blocks' 2 (a + b) m. Each interior node of the horn has four faces but the
    inner block's corners, which have three and lie a and b edges apart.
    """
    ((_, faces),) = mesh.faces.items()
    first = sum(len(connectivity) for connectivity in mesh.elements.values())
    horn = faces[mesh.element_sets["anterior_horn"] - first, :4]
    edges = Counter(frozenset(edge) for quad in horn.tolist() for edge in zip(quad, quad[1:] + quad[:1], strict=True))
    half = sum(count == 1 for count in edges.values()) // 2
    solutions = [
        (a, half - a, (len(horn) - a * (half - a)) // (2 * half))
        for a in range(1, half // 2 + 1)
        if len(horn) > a * (half - a) and (len(horn) - a * (half - a)) % (2 * half) == 0
    ]
    boundary = {node for edge, count in edges.items() if count == 1 for node in edge}
    valence = Counter(horn.ravel().tolist())
    corners = [node for node, count in valence.items() if count == 3 and node not in boundary]
    assert len(corners) == 4
    neighbors: dict[int, set[int]] = {}
    for edge in edges:
        one, other = edge
        neighbors.setdefault(one, set()).add(other)
        neighbors.setdefault(other, set()).add(one)
    distances, frontier = {corners[0]: 0}, [corners[0]]
    while frontier:
        frontier = [
            other for node in frontier for other in neighbors[node] if distances.setdefault(other, distances[node] + 1) == distances[node] + 1
        ]
    apart = sorted(distances[corner] for corner in corners[1:])
    ((fewer, more, radial),) = [solution for solution in solutions if solution[0] == apart[0]]
    total = len(mesh.elements[next(iter(mesh.elements))])
    assert total % len(horn) == 0
    return fewer, more, radial, total // len(horn)


def edge_lengths(mesh):
    """Return the mean length of the hexahedra's edges along the meniscus, and the median across it.

    Of each hexahedron's three groups of four parallel edges, the one closest
    to the fixture's tangent about the z axis runs along it.
    """
    corners = mesh.nodes[mesh.elements[next(iter(mesh.elements))][:, :8]]
    groups = [((0, 1), (3, 2), (4, 5), (7, 6)), ((0, 3), (1, 2), (4, 7), (5, 6)), ((0, 4), (1, 5), (2, 6), (3, 7))]
    edges = np.stack([np.stack([corners[:, end] - corners[:, start] for start, end in group], axis=1) for group in groups], axis=1)
    centers = corners.mean(axis=1)
    tangents = np.column_stack((-centers[:, 1], centers[:, 0], np.zeros(len(centers))))
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    alignment = (np.abs(np.einsum("egkd,ed->egk", edges, tangents)) / np.linalg.norm(edges, axis=-1)).mean(axis=2)
    along = np.argmax(alignment, axis=1)
    lengths = np.linalg.norm(edges, axis=-1)
    rows = np.arange(len(corners))
    across = np.concatenate([lengths[rows, (along + shift) % 3] for shift in (1, 2)])
    return float(lengths[rows, along].mean()), float(np.median(across))


def test_hexahedral_mesh_is_structured_blocks(meniscus_hexahedra):
    assert list(meniscus_hexahedra.elements) == ["Hexahedron 8"]
    # The triangular section's three long sides are about 8 to 10: the outer arc's count also divides the short inner edge, and
    # the upper and lower arcs have the other.
    fewer, more, radial, _ = block_counts(meniscus_hexahedra)
    assert 3 <= fewer <= more <= 6
    assert radial == RADIAL


def test_hexahedral_mesh_takes_radial_divisions(meniscus_hex_blocks, meniscus_hexahedra):
    mesh = hexahedral_mesh(meniscus_hex_blocks, transverse_size=1.8, circumferential_size=2.5, radial_divisions=4)

    fewer, more, _, along = block_counts(meniscus_hexahedra)
    assert block_counts(mesh) == (fewer, more, 4, along)
    assert scaled_corner_jacobians(mesh, "Hexahedron 8").min() > 0.05
    with pytest.raises(ValueError, match="radial_divisions"):
        hexahedral_mesh(meniscus_hex_blocks, radial_divisions=0)


def test_smaller_inner_block_lengthens_the_spokes(meniscus_hex_slices, meniscus_hex_blocks):
    small, default = (
        hexahedral_mesh(blocks, transverse_size=0.9, circumferential_size=2.5)
        for blocks in (contours_to_hex_blocks(meniscus_hex_slices, inner_block_scale=0.2), meniscus_hex_blocks)
    )

    assert block_counts(small)[:2] == block_counts(default)[:2]
    assert block_counts(small)[2] > block_counts(default)[2]
    assert scaled_corner_jacobians(small, "Hexahedron 8").min() > 0


# The butterfly's longer arcs take transverse_size, but its inner edge, inner block, and short spokes are smaller.
@pytest.mark.parametrize(("mesh", "smallest"), [("meniscus_hexahedra", 0.3), ("swept_hexahedra", 0.6)])
def test_hexahedral_mesh_targets_the_sizes(request, mesh, smallest):
    along, across = edge_lengths(request.getfixturevalue(mesh))

    assert along == pytest.approx(2.5, rel=0.1)
    assert smallest * 1.8 < across < 1.2 * 1.8


def test_hexahedral_mesh_has_no_inverted_elements(meniscus_hexahedra):
    assert scaled_corner_jacobians(meniscus_hexahedra, "Hexahedron 8").min() > 0.05


def test_hexahedral_mesh_fills_the_solid(meniscus_hexahedra, meniscus_hex_blocks, tmp_path):
    volumes = hexahedron_volumes(meniscus_hexahedra, "Hexahedron 8")

    # Only 16 linear faces span each section's curved boundary, so the chords cut off about 3.5%.
    assert volumes.sum() == pytest.approx(brep_volume(meniscus_hex_blocks, tmp_path), rel=0.05)


@pytest.mark.parametrize(("transverse", "circumferential"), [(3.6, 5.0), (0.9, 1.25)])
def test_hexahedral_mesh_is_valid_at_other_sizes(meniscus_hex_blocks, meniscus_hexahedra, transverse, circumferential):
    mesh = hexahedral_mesh(meniscus_hex_blocks, transverse_size=transverse, circumferential_size=circumferential)

    *arcs, _, along = block_counts(mesh)
    *base_arcs, _, base_along = block_counts(meniscus_hexahedra)
    assert arcs == pytest.approx([count * 1.8 / transverse for count in base_arcs], abs=1)
    assert along == pytest.approx(base_along * 2.5 / circumferential, abs=1)
    assert scaled_corner_jacobians(mesh, "Hexahedron 8").min() > 0


@pytest.mark.parametrize(("incomplete", "name", "nodes"), [(False, "Hexahedron 27", 27), (True, "Hexahedron 20", 20)])
def test_hexahedral_mesh_second_order(meniscus_hex_blocks, incomplete, name, nodes):
    linear = hexahedral_mesh(meniscus_hex_blocks, transverse_size=3.6, circumferential_size=7.5)
    mesh = hexahedral_mesh(meniscus_hex_blocks, transverse_size=3.6, circumferential_size=7.5, element_order=2, second_order_incomplete=incomplete)

    assert list(mesh.elements) == [name]
    assert mesh.elements[name].shape == (len(linear.elements["Hexahedron 8"]), nodes)


def test_mesh_records_gmsh_element_types(meniscus_tetrahedra, meniscus_hexahedra):
    assert meniscus_tetrahedra.element_types == {"Tetrahedron 4": 4, "Triangle 3": 2}
    assert meniscus_hexahedra.element_types == {"Hexahedron 8": 5, "Quadrilateral 4": 3}


def test_hexahedral_mesh_rejects_smooth_caps(meniscus_domed_solid):
    with pytest.raises(ValueError, match="planar caps"):
        hexahedral_mesh(meniscus_domed_solid)


@pytest.fixture(scope="module")
def swept_hexahedra(meniscus_solid):
    """Swept hexahedra of the planar-capped meniscus_solid, about 1.8 mm across and 2.5 mm along."""
    return hexahedral_mesh(meniscus_solid, transverse_size=1.8, circumferential_size=2.5)


def test_swept_hexahedral_mesh_stacks_one_section(swept_hexahedra):
    assert swept_hexahedra.element_types == {"Hexahedron 8": 5, "Quadrilateral 4": 3}
    hexahedra = swept_hexahedra.elements["Hexahedron 8"]
    # One section's quadrilaterals per layer, each cap one section.
    section = len(swept_hexahedra.element_sets["anterior_horn"])
    assert len(swept_hexahedra.element_sets["posterior_horn"]) == section
    assert len(hexahedra) % section == 0
    assert len(swept_hexahedra.nodes) % (len(hexahedra) // section + 1) == 0
    # Frontal-Delaunay fills the section with fewer quadrilaterals than the butterfly's 5 * 4 * 4 at the same size.
    assert 8 <= section < 5 * 16


def test_swept_hexahedral_mesh_fills_the_solid(swept_hexahedra, meniscus_solid, tmp_path):
    volumes = hexahedron_volumes(swept_hexahedra, "Hexahedron 8")

    # As for the butterfly, about 16 linear faces span each section's curved boundary, and the chords cut off about 4%.
    assert volumes.sum() == pytest.approx(brep_volume(meniscus_solid, tmp_path), rel=0.05)


def test_swept_hexahedral_mesh_optimizes_to_valid_elements(swept_hexahedra):
    quality = mesh_quality(optimize_hexahedral_mesh(swept_hexahedra))

    assert quality.inverted == 0
    assert quality.minimum > 0.3


def test_swept_hexahedral_mesh_names_the_horns_and_body(swept_hexahedra):
    check_horns(swept_hexahedra)


@pytest.mark.parametrize(("incomplete", "name", "nodes"), [(False, "Hexahedron 27", 27), (True, "Hexahedron 20", 20)])
def test_swept_hexahedral_mesh_second_order(meniscus_solid, incomplete, name, nodes):
    linear = hexahedral_mesh(meniscus_solid, transverse_size=3.6, circumferential_size=7.5)
    mesh = hexahedral_mesh(meniscus_solid, transverse_size=3.6, circumferential_size=7.5, element_order=2, second_order_incomplete=incomplete)

    assert list(mesh.elements) == [name]
    assert mesh.elements[name].shape == (len(linear.elements["Hexahedron 8"]), nodes)
    # The corners are the linear mesh's nodes, and the middle nodes lie between them.
    assert np.isin(np.round(mesh.nodes[mesh.elements[name][:, :8]], 9).reshape(-1, 3), np.round(linear.nodes, 9)).all()
    check_horns(mesh)


def distances_to_brep(brep, points, tmp_path):
    """Distance from each point to its nearest face of a B-rep."""
    from kneemesh.brep import gmsh_session

    path = tmp_path / "shape.brep"
    write_brep(brep, path)
    with gmsh_session():
        gmsh.model.occ.importShapes(str(path))
        gmsh.model.occ.synchronize()
        faces = [face for _, face in gmsh.model.getEntities(2)]
        closest = [np.reshape(gmsh.model.getClosestPoint(2, face, points.ravel().tolist())[0], (-1, 3)) for face in faces]
    return np.min([np.linalg.norm(points - near, axis=1) for near in closest], axis=0)


@pytest.mark.parametrize("solid", ["meniscus_solid", "meniscus_clipped_solid"])
def test_swept_hexahedra_lie_on_the_loft(request, solid, tmp_path):
    brep = request.getfixturevalue(solid)
    mesh = hexahedral_mesh(brep, transverse_size=1.8, circumferential_size=2.5)

    surface = mesh.nodes[mesh.node_sets["surface"]]
    assert distances_to_brep(brep, surface, tmp_path).max() < 1e-6


def test_swept_hexahedra_of_a_clipped_loft_have_nodes_on_the_cut_edges(meniscus_clipped_solid, meniscus_clipped_slices):
    mesh = hexahedral_mesh(meniscus_clipped_solid, transverse_size=1.8, circumferential_size=2.5)
    quality = mesh_quality(optimize_hexahedral_mesh(mesh))

    assert quality.inverted == 0
    assert quality.minimum > 0.3
    check_horns(mesh)
    # Each cap's rim has a node at both corners of the cut.
    nodes = mesh.nodes[mesh.node_sets["surface"]]
    for contour in (meniscus_clipped_slices[0], meniscus_clipped_slices[-1]):
        end = contour.straight_from
        assert end is not None
        for corner in (contour.points[0], contour.points[end]):
            assert np.linalg.norm(nodes - corner, axis=1).min() < 1e-6


def test_warp_term_flattens_the_swept_surface_of_a_real_meniscus(real_medial_label):
    from kneemesh.config import DEFAULT_MENISCUS_WARP_WEIGHT
    from kneemesh.geo.meniscus import centerline, contours_to_brep, slice_isocontour

    surface = smooth_isocontour(extract_isocontour(signed_distance_field(real_medial_label)))
    brep = contours_to_brep(slice_isocontour(surface, centerline(real_medial_label), spacing=5.0, clip_ratio=0.25), cap="planar")
    mesh = hexahedral_mesh(brep)

    plain, flattened = (
        mesh_quality(optimize_hexahedral_mesh(mesh, aspect_weight=DEFAULT_MENISCUS_ASPECT_WEIGHT, warp_weight=weight))
        for weight in (0.0, DEFAULT_MENISCUS_WARP_WEIGHT)
    )

    assert flattened.warp_99 < 0.75 * plain.warp_99
    assert flattened.inverted == 0
    assert flattened.minimum > plain.minimum - 0.1


def test_mean_value_coordinates_reproduce_points():
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    points = np.array([[0.5, 0.5], [0.1, 0.8], [0.9, 0.05]])

    weights = _mean_value_coordinates(points, square)

    assert np.allclose(weights.sum(axis=1), 1.0)
    assert np.allclose(weights @ square, points)
    assert np.all(weights > 0)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [({"transverse_size": 0.0}, "positive"), ({"circumferential_size": -1.0}, "positive"), ({"element_order": 0}, "element_order")],
)
def test_hexahedral_mesh_rejects_invalid_arguments(meniscus_hex_blocks, arguments, message):
    with pytest.raises(ValueError, match=message):
        hexahedral_mesh(meniscus_hex_blocks, **arguments)


def test_tetrahedral_mesh_of_real_meniscus(real_label, tmp_path):
    from kneemesh.geo.meniscus import centerline, contours_to_brep, slice_isocontour

    slices = slice_isocontour(extract_isocontour(signed_distance_field(real_label)), centerline(real_label), spacing=5.0)
    brep = contours_to_brep(slices, cap="planar")

    mesh = tetrahedral_mesh(brep, max_size=1.0)

    volumes = tetrahedron_volumes(mesh.nodes, mesh.elements["Tetrahedron 4"])
    assert np.all(volumes > 0)
    assert volumes.sum() == pytest.approx(brep_volume(brep, tmp_path), rel=0.03)


def test_hexahedral_mesh_of_real_meniscus_has_no_inverted_elements(real_label):
    from kneemesh.geo.meniscus import centerline, contours_to_hex_blocks, slice_isocontour

    surface = smooth_isocontour(extract_isocontour(signed_distance_field(real_label)))
    slices = slice_isocontour(surface, centerline(real_label), spacing=5.0, points_per_slice=10)

    mesh = hexahedral_mesh(contours_to_hex_blocks(slices))

    assert scaled_corner_jacobians(mesh, "Hexahedron 8").min() > 0.1


def test_swept_hexahedral_mesh_of_real_meniscus_optimizes_well(real_medial_label):
    from kneemesh.geo.meniscus import centerline, contours_to_brep, slice_isocontour

    surface = smooth_isocontour(extract_isocontour(signed_distance_field(real_medial_label)))
    slices = slice_isocontour(surface, centerline(real_medial_label), spacing=5.0)

    mesh = hexahedral_mesh(contours_to_brep(slices, cap="planar"))
    quality = mesh_quality(optimize_hexahedral_mesh(mesh, aspect_weight=DEFAULT_MENISCUS_ASPECT_WEIGHT))

    # The section starts with a few barely inverted elements, which untangle.
    assert quality.inverted == 0
    assert quality.minimum > 0.3
    assert quality.mean > 0.88
    assert quality.max_aspect < 10


def face_centers(mesh, name):
    """The centroid of each face in an element set of a mesh with one kind of face."""
    ((kind, faces),) = mesh.faces.items()
    first = sum(len(connectivity) for connectivity in mesh.elements.values())
    return mesh.nodes[faces[mesh.element_sets[name] - first, : 3 if kind.startswith("Triangle") else 4]].mean(axis=1)


def check_horns(mesh):
    surface = set(mesh.element_sets["surface"].tolist())
    anterior, posterior, body = (set(mesh.element_sets[name].tolist()) for name in ("anterior_horn", "posterior_horn", "body"))
    assert list(mesh.element_sets) == ["surface", "anterior_horn", "posterior_horn", "body"]
    assert anterior and posterior and body
    assert anterior | posterior | body == surface
    assert not (anterior & posterior or anterior & body or posterior & body)
    # The horns are the ends: the fixture's arc spans 270 degrees about z with its gap facing -x.
    for name, sign in (("anterior_horn", -1), ("posterior_horn", 1)):
        centers = face_centers(mesh, name)
        assert np.all(sign * centers[:, 1] > 0)
        assert np.all(centers[:, 0] < 0)
        assert set(mesh.node_sets[name].tolist()) <= set(mesh.node_sets["surface"].tolist())


def test_hexahedral_mesh_names_the_horns_and_body(meniscus_hexahedra):
    check_horns(meniscus_hexahedra)
    # Each horn is a cap of an inner block and four outer blocks RADIAL deep.
    fewer, more, _, _ = block_counts(meniscus_hexahedra)
    horn = fewer * more + 2 * (fewer + more) * RADIAL
    assert len(meniscus_hexahedra.element_sets["anterior_horn"]) == len(meniscus_hexahedra.element_sets["posterior_horn"]) == horn


@pytest.mark.parametrize("solid", ["meniscus_solid", "meniscus_domed_solid"])
def test_tetrahedral_mesh_names_the_horns_and_body(request, solid):
    check_horns(tetrahedral_mesh(request.getfixturevalue(solid), max_size=2.0, face_groups=meniscus_face_groups))


def horn_edge_lengths(mesh):
    """Return the mean length of the hexahedra's edges leaving each horn's cap, along the meniscus."""
    corners = mesh.elements[next(iter(mesh.elements))][:, :8]
    edges = np.concatenate([corners[:, [start, end]] for start, end in HEXAHEDRON_EDGES])
    lengths = []
    for name in ("anterior_horn", "posterior_horn"):
        on_cap = np.isin(edges, mesh.node_sets[name])
        leaving = edges[on_cap.sum(axis=1) == 1]
        lengths.append(float(np.linalg.norm(mesh.nodes[leaving[:, 0]] - mesh.nodes[leaving[:, 1]], axis=1).mean()))
    return lengths


HEXAHEDRON_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def test_graded_positions_are_uniform_without_an_end_size():
    np.testing.assert_allclose(graded_positions(10.0, 2.0), np.linspace(0.0, 10.0, 6))
    np.testing.assert_allclose(graded_positions(10.0, 2.0, order=2), np.linspace(0.0, 10.0, 11))
    np.testing.assert_allclose(graded_positions(10.0, 2.0, 2.0), np.linspace(0.0, 10.0, 6))


@pytest.mark.parametrize("end_size", [0.5, 4.0])
def test_graded_positions_grade_symmetrically_toward_both_ends(end_size):
    positions = graded_positions(60.0, 2.0, end_size, 0.25)
    edges = np.diff(positions)

    assert positions[0] == 0.0
    assert positions[-1] == pytest.approx(60.0)
    np.testing.assert_allclose(edges, edges[::-1], rtol=1e-6)
    assert edges[0] == pytest.approx(end_size, rel=0.15)
    assert edges[len(edges) // 2] == pytest.approx(2.0, rel=0.05)
    # Neighbors differ by about the gradient times their length, never abruptly.
    assert np.abs(np.diff(edges) / edges[:-1]).max() < 0.3


def test_graded_positions_place_middle_nodes_midway_through_their_elements():
    linear = graded_positions(30.0, 2.0, 0.5, 0.25)
    quadratic = graded_positions(30.0, 2.0, 0.5, 0.25, order=2)

    np.testing.assert_allclose(quadratic[::2], linear)
    assert np.all(np.diff(quadratic) > 0)


@pytest.mark.parametrize("solid", ["meniscus_hex_blocks", "meniscus_solid"])
def test_hexahedral_mesh_grades_toward_the_horns(request, solid):
    brep = request.getfixturevalue(solid)
    uniform = hexahedral_mesh(brep, transverse_size=1.8, circumferential_size=2.5)
    graded = hexahedral_mesh(brep, transverse_size=1.8, circumferential_size=2.5, horn_size=1.0, horn_gradient=0.25)

    for length in horn_edge_lengths(graded):
        assert length == pytest.approx(1.0, rel=0.2)
    for length in horn_edge_lengths(uniform):
        assert length == pytest.approx(2.5, rel=0.15)
    assert len(graded.elements["Hexahedron 8"]) > len(uniform.elements["Hexahedron 8"])
    assert scaled_corner_jacobians(graded, "Hexahedron 8").min() > 0
    check_horns(graded)


@pytest.mark.parametrize("solid", ["meniscus_hex_blocks", "meniscus_solid"])
def test_hexahedral_mesh_grades_second_order_elements(request, solid):
    brep = request.getfixturevalue(solid)
    linear = hexahedral_mesh(brep, transverse_size=3.6, circumferential_size=7.5, horn_size=2.0)
    mesh = hexahedral_mesh(brep, transverse_size=3.6, circumferential_size=7.5, element_order=2, horn_size=2.0)

    assert mesh.elements["Hexahedron 27"].shape == (len(linear.elements["Hexahedron 8"]), 27)
    assert np.isin(np.round(mesh.nodes[mesh.elements["Hexahedron 27"][:, :8]], 9).reshape(-1, 3), np.round(linear.nodes, 9)).all()
    # Swept hexahedra can start inverted, for optimization to untangle; transfinite blocks start valid.
    if solid == "meniscus_hex_blocks":
        assert mesh_quality(mesh).inverted == 0


@pytest.mark.parametrize(("arguments", "message"), [({"horn_size": 0.0}, "horn_size"), ({"horn_size": 1.0, "horn_gradient": 0.0}, "horn_gradient")])
def test_hexahedral_mesh_rejects_invalid_grading(meniscus_hex_blocks, arguments, message):
    with pytest.raises(ValueError, match=message):
        hexahedral_mesh(meniscus_hex_blocks, **arguments)
