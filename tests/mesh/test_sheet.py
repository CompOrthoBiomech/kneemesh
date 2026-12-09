import gmsh
import numpy as np
import pytest

from kneemesh.brep import gmsh_session
from kneemesh.geo.sheet import fit_sheet, sheet_to_brep
from kneemesh.mesh.sheet import (
    _base_complex,
    hexahedral_mesh,
    layer_positions,
    sheet_face_groups,
    sheet_partition_brep,
)
from kneemesh.mesh_optimization import mesh_quality, optimize_hexahedral_mesh, scaled_jacobians
from kneemesh.tet_meshing import import_solid, tetrahedral_mesh

# A hexahedron as six tetrahedra around its 0-6 diagonal.
HEXAHEDRON_TETRAHEDRA = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def max_bend(mesh):
    """The largest distance of a straight line's node from the segment between its ends, relative to its length."""
    points = mesh.nodes[mesh.straight_lines]
    first, last = points[:, :1], points[:, -1:]
    direction = (last - first) / np.linalg.norm(last - first, axis=-1, keepdims=True)
    offsets = points - first
    across = offsets - np.sum(offsets * direction, axis=-1, keepdims=True) * direction
    return float((np.linalg.norm(across, axis=-1).max(axis=1) / np.linalg.norm(last - first, axis=-1)[:, 0]).max())


def hexahedra_volume(mesh):
    corners = mesh.nodes[mesh.elements["Hexahedron 8"]]
    total = 0.0
    for tetrahedron in HEXAHEDRON_TETRAHEDRA:
        a, b, c, d = (corners[:, index] for index in tetrahedron)
        total += float(np.sum(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)))) / 6
    return total


def tetrahedra_volume(brep):
    """The solid's volume from tetrahedra; occ.getMass is unreliable with ruled walls."""
    mesh = tetrahedral_mesh(brep)
    corners = mesh.nodes[mesh.elements["Tetrahedron 4"]]
    return float(np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])).sum() / 6)


def hexahedron_count(mesh):
    return sum(len(connectivity) for connectivity in mesh.elements.values())


def block_sides(brep):
    """The number of faces of each volume and of sides of each of those faces."""
    with gmsh_session():
        import_solid(brep)
        faces = [gmsh.model.getBoundary([(3, volume)], oriented=False) for _, volume in gmsh.model.getEntities(3)]
        return [sorted(len(gmsh.model.getBoundary([face], combined=False)) for face in block) for block in faces]


def test_hexahedral_mesh_is_valid_and_fills_the_solid(cartilage_hexahedra, cartilage_hex_solid):
    assert cartilage_hexahedra.element_types == {"Hexahedron 8": 5, "Quadrilateral 4": 3}
    assert scaled_jacobians(cartilage_hexahedra).min() > 0.3
    assert mesh_quality(cartilage_hexahedra).mean > 0.8
    # Linear faces cut chords off the curved perimeter.
    assert hexahedra_volume(cartilage_hexahedra) == pytest.approx(tetrahedra_volume(cartilage_hex_solid), rel=0.03)


def test_hexahedral_mesh_follows_the_size_and_layers(cartilage_hex_solid, cartilage_hexahedra):
    count = hexahedron_count(cartilage_hexahedra)

    fine = hexahedral_mesh(cartilage_hex_solid, 1.0)
    thin = hexahedral_mesh(cartilage_hex_solid, 2.0, elements_through=1)

    assert 3 < hexahedron_count(fine) / count < 5
    assert hexahedron_count(thin) * 3 == count


def test_hexahedral_mesh_keeps_a_straight_column_through_the_wall_at_every_rim_node(cartilage_hexahedra):
    lines = cartilage_hexahedra.straight_lines
    # Rim nodes are on exactly one boundary face of the bottom layer, the wall, besides the bottom side itself.
    corners = cartilage_hexahedra.elements["Hexahedron 8"]
    bottom = np.unique(corners[:, :4])

    assert lines.shape[1] == 4
    assert len(np.unique(lines)) == lines.size
    assert np.isin(lines[:, 0], bottom).all() or np.isin(lines[:, -1], bottom).all()
    assert len(lines) >= 30
    assert max_bend(cartilage_hexahedra) < 1e-9


@pytest.mark.parametrize(("incomplete", "name", "nodes"), [(False, "Hexahedron 27", 27), (True, "Hexahedron 20", 20)])
def test_hexahedral_mesh_second_order(cartilage_hex_solid, incomplete, name, nodes):
    mesh = hexahedral_mesh(cartilage_hex_solid, 3.0, elements_through=1, element_order=2, second_order_incomplete=incomplete)

    connectivity = mesh.elements[name]
    assert connectivity.shape[1] == nodes
    assert scaled_jacobians(mesh).min() > 0
    # Every node is used, and each edge's middle node lies near its ends' midpoint, off it where the sheet curves.
    assert len(np.unique(connectivity)) == len(mesh.nodes)
    first, middle, last = (mesh.nodes[connectivity[:, index]] for index in (0, 8, 1))
    assert (np.linalg.norm(middle - 0.5 * (first + last), axis=1) / np.linalg.norm(last - first, axis=1)).max() < 0.15


def test_hexahedral_mesh_of_a_sheet_with_a_hole(cartilage_defect_sides):
    sheet = fit_sheet(cartilage_defect_sides, perimeter_radius=1.0, min_thickness=0.1, hole_thickness=0.05)
    brep = sheet_to_brep(sheet)

    mesh = hexahedral_mesh(brep, 1.5)
    optimized = optimize_hexahedral_mesh(mesh, aspect_weight=0.5)

    assert len(sheet.holes) == 1
    # One element beside the hole starts barely inverted, and optimization untangles it.
    assert mesh_quality(mesh).minimum > -0.05
    assert mesh_quality(optimized).inverted == 0
    assert hexahedra_volume(optimized) == pytest.approx(tetrahedra_volume(brep), rel=0.05)


@pytest.mark.parametrize("algorithm", ["quasi_structured", "frontal_delaunay"])
def test_hexahedral_mesh_with_either_quadrilateral_algorithm(cartilage_hex_solid, algorithm):
    mesh = hexahedral_mesh(cartilage_hex_solid, 2.0, quad_algorithm=algorithm)

    assert scaled_jacobians(mesh).min() > 0.2


def test_hexahedral_mesh_of_the_tetrahedral_solid(cartilage_solid):
    assert scaled_jacobians(hexahedral_mesh(cartilage_solid, 2.0)).min() > 0


def test_tetrahedral_mesh_of_the_solid(cartilage_solid):
    mesh = tetrahedral_mesh(cartilage_solid)

    assert list(mesh.elements) == ["Tetrahedron 4"]


def test_hexahedral_mesh_needs_a_sheet(meniscus_solid):
    with pytest.raises(ValueError, match="sheet's solid"):
        hexahedral_mesh(meniscus_solid, 2.0)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"element_size": 0.0}, "element_size"),
        ({"elements_through": 0}, "at least 1"),
        ({"element_order": 0}, "element_order"),
        ({"element_order": 3}, "linear or quadratic"),
        ({"layer_fractions": [1, 1]}, "layer_fractions"),
        ({"layer_fractions": [1, 0, 1]}, "layer_fractions"),
        ({"perimeter_size": 0.0}, "perimeter_size"),
        ({"perimeter_size": 1.0, "perimeter_gradient": 0.0}, "perimeter_gradient"),
    ],
)
def test_hexahedral_mesh_rejects_invalid_arguments(cartilage_hex_solid, arguments, message):
    with pytest.raises(ValueError, match=message):
        hexahedral_mesh(cartilage_hex_solid, **({"element_size": 2.0} | arguments))


@pytest.mark.parametrize("structure", ["lateral_tibial_cartilage", "medial_tibial_cartilage", "patellar_cartilage"])
def test_real_cartilage_hexahedra_are_valid_and_optimize(real_cartilage_hex_solids, structure):
    mesh = hexahedral_mesh(real_cartilage_hex_solids[structure], 2.0)

    before = mesh_quality(mesh)
    optimized = optimize_hexahedral_mesh(mesh, aspect_weight=0.5)
    after = mesh_quality(optimized)

    assert before.minimum > 0.1
    assert after.minimum > 0.4
    assert after.mean > before.mean
    assert after.max_aspect < min(before.max_aspect, 4.0)
    assert max_bend(optimized) < 1e-9


def test_scaled_jacobian_alone_stretches_real_cartilage_elements(real_cartilage_hex_solids):
    mesh = hexahedral_mesh(real_cartilage_hex_solids["patellar_cartilage"], 2.0)

    alone = mesh_quality(optimize_hexahedral_mesh(mesh))
    combined = mesh_quality(optimize_hexahedral_mesh(mesh, aspect_weight=0.5))

    # It squares up corners by stretching elements along the rim: 8 against 2.3.
    assert alone.max_aspect > 2 * combined.max_aspect


def test_femoral_hexahedra_are_valid(femoral_hexahedra):
    assert femoral_hexahedra.element_types == {"Hexahedron 8": 5, "Quadrilateral 4": 3}
    assert scaled_jacobians(femoral_hexahedra).min() > 0.2
    assert max_bend(femoral_hexahedra) < 1e-9


def test_real_femoral_hexahedra_are_valid_and_optimize(real_femoral_hex_solid):
    mesh = hexahedral_mesh(real_femoral_hex_solid, 2.0)

    before = mesh_quality(mesh)
    after = mesh_quality(optimize_hexahedral_mesh(mesh, aspect_weight=0.5))

    assert before.minimum > 0.2
    assert after.minimum > 0.4
    assert after.mean > 0.9
    assert after.max_aspect < min(before.max_aspect, 4.0)


def test_base_complex_of_a_regular_grid_is_one_patch():
    # A 3 by 2 grid of quadrilaterals; every boundary node is regular but the four corners.
    nodes = np.arange(12).reshape(4, 3)
    quads = np.array([[nodes[i, j], nodes[i + 1, j], nodes[i + 1, j + 1], nodes[i, j + 1]] for i in range(3) for j in range(2)])
    rim = np.setdiff1d(nodes, nodes[1:-1, 1:-1])

    grids = _base_complex(quads, rim)

    assert len(grids) == 1
    assert sorted(grids[0].shape) == [3, 4]
    assert sorted(grids[0].ravel().tolist()) == list(range(12))


def test_base_complex_splits_at_an_irregular_node():
    # Three quadrilaterals around a central node of valence 3, as at a triangle's center.
    center, middles, corners = 0, [1, 2, 3], [4, 5, 6]
    quads = np.array([[center, middles[k], corners[k], middles[k - 1]] for k in range(3)])
    rim = np.array(middles + corners)

    grids = _base_complex(quads, rim)

    assert len(grids) == 3
    assert all(grid.shape == (2, 2) for grid in grids)


def test_sheet_partition_is_six_sided_blocks(cartilage_hex_solid):
    partition = sheet_partition_brep(cartilage_hex_solid, 3.0)

    sides = block_sides(partition)
    assert len(sides) >= 1
    assert all(block == [4] * 6 for block in sides)


def check_sides(mesh, distance_from_bone):
    """The articular side lies farther from the bone than the bone side, and the sides and walls make the surface."""
    articular, bone = (set(mesh.element_sets[name].tolist()) for name in ("articular_side", "bone_side"))
    assert list(mesh.element_sets) == ["surface", "articular_side", "bone_side"]
    assert articular and bone and not articular & bone
    assert articular | bone < set(mesh.element_sets["surface"].tolist())
    heights = {name: distance_from_bone(mesh.nodes[mesh.node_sets[name]]) for name in ("articular_side", "bone_side")}
    assert np.median(heights["articular_side"]) > np.median(heights["bone_side"]) + 1.0


def above_tibia(points):
    """Distance from the cartilage fixture's spherical tibia, of radius 40 mm centered 40 mm below z = 0."""
    return np.linalg.norm(points - [0.0, 0.0, -40.0], axis=1) - 40.0


def above_femur(points):
    """Distance from the femoral fixture's cylindrical femur, of radius 20 mm along x."""
    return np.hypot(points[:, 1], points[:, 2]) - 20.0


def test_hexahedral_mesh_names_the_sides(cartilage_hexahedra):
    check_sides(cartilage_hexahedra, above_tibia)
    # Each side is one layer of the columns' ends.
    assert len(cartilage_hexahedra.element_sets["articular_side"]) == len(cartilage_hexahedra.element_sets["bone_side"])


def test_hexahedral_mesh_names_the_sides_of_second_order_elements(cartilage_hex_solid):
    mesh = hexahedral_mesh(cartilage_hex_solid, 3.0, 2, element_order=2)

    check_sides(mesh, above_tibia)
    assert list(mesh.faces) == ["Quadrilateral 9"]


def test_femoral_hexahedral_mesh_names_the_sides(femoral_hexahedra):
    check_sides(femoral_hexahedra, above_femur)


@pytest.mark.parametrize(("solid", "distance"), [("cartilage_solid", above_tibia), ("femoral_solid", above_femur)])
def test_tetrahedral_mesh_names_the_sides(request, solid, distance):
    check_sides(tetrahedral_mesh(request.getfixturevalue(solid), face_groups=sheet_face_groups), distance)


def test_layer_positions_divide_columns_evenly_or_by_fractions():
    np.testing.assert_allclose(layer_positions(3, 1), [0.0, 1 / 3, 2 / 3, 1.0])
    np.testing.assert_allclose(layer_positions(3, 1, [1, 2, 1]), [0.0, 0.25, 0.75, 1.0])
    np.testing.assert_allclose(layer_positions(2, 2, [0.2, 0.6]), [0.0, 0.125, 0.25, 0.625, 1.0])
    for fractions in ([1, 2], [1, 0, 1], [1, -1, 1]):
        with pytest.raises(ValueError, match="layer_fractions"):
            layer_positions(3, 1, fractions)


def layer_thicknesses(mesh, through):
    """Return each column's layer thicknesses as fractions of its length, from the articular side, (columns, through)."""
    # stack_layers keeps every node, layer by layer, from the meshed side or reversed.
    layers = mesh.nodes.reshape(through + 1, -1, 3)
    if np.isin(np.arange(layers.shape[1]), mesh.node_sets["articular_side"]).sum() == 0:
        layers = layers[::-1]
    gaps = np.linalg.norm(np.diff(layers, axis=0), axis=2).T
    return gaps / gaps.sum(axis=1, keepdims=True)


@pytest.mark.parametrize("fractions", [[1, 2, 3], [3, 1, 1]])
def test_hexahedral_mesh_divides_the_thickness_by_layer_fractions(cartilage_hex_solid, cartilage_hexahedra, fractions):
    mesh = hexahedral_mesh(cartilage_hex_solid, 2.0, layer_fractions=fractions)

    expected = np.array(fractions) / sum(fractions)
    np.testing.assert_allclose(layer_thicknesses(mesh, 3), np.broadcast_to(expected, (len(mesh.nodes) // 4, 3)), atol=1e-6)
    np.testing.assert_allclose(layer_thicknesses(cartilage_hexahedra, 3), 1 / 3, atol=1e-6)
    assert hexahedron_count(mesh) == hexahedron_count(cartilage_hexahedra)
    assert scaled_jacobians(mesh).min() > 0.2
    assert max_bend(mesh) < 1e-9


def test_hexahedral_mesh_of_second_order_divides_the_thickness_by_layer_fractions(cartilage_hex_solid):
    mesh = hexahedral_mesh(cartilage_hex_solid, 3.0, elements_through=2, element_order=2, layer_fractions=[1, 3])

    np.testing.assert_allclose(layer_thicknesses(mesh, 4)[:, :2], 0.125, atol=1e-6)
    assert scaled_jacobians(mesh).min() > 0


def rim_distances_and_sizes(mesh):
    """Return each articular face's distance from the rim, whether it touches the rim, and its mean edge length."""
    faces = mesh.faces["Quadrilateral 4"][mesh.element_sets["articular_side"] - sum(len(rows) for rows in mesh.elements.values())]
    corners = mesh.nodes[faces]
    sizes = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2).mean(axis=1)
    rim = mesh.nodes[np.unique(mesh.straight_lines)]
    distances = np.linalg.norm(corners.mean(axis=1)[:, np.newaxis] - rim[np.newaxis], axis=2).min(axis=1)
    return distances, np.isin(faces, mesh.straight_lines).any(axis=1), sizes


def rim_row_sizes(mesh):
    """Return the lengths of the articular faces' edges at the rim: across it, from a rim node inward, and along it."""
    faces = mesh.faces["Quadrilateral 4"][mesh.element_sets["articular_side"] - sum(len(rows) for rows in mesh.elements.values())][:, :4]
    edges = np.stack([faces, np.roll(faces, -1, axis=1)], axis=-1).reshape(-1, 2)
    on_rim = np.isin(edges, mesh.straight_lines).sum(axis=1)
    lengths = np.linalg.norm(mesh.nodes[edges[:, 0]] - mesh.nodes[edges[:, 1]], axis=1)
    return lengths[on_rim == 1], lengths[on_rim == 2]


def irregular_nodes(mesh):
    """Count the articular side's irregular nodes: interior ones of other than four faces, rim ones of other than two."""
    faces = mesh.faces["Quadrilateral 4"][mesh.element_sets["articular_side"] - sum(len(rows) for rows in mesh.elements.values())][:, :4]
    nodes, valences = np.unique(faces, return_counts=True)
    on_rim = np.isin(nodes, mesh.straight_lines)
    return int(np.sum(on_rim & (valences != 2)) + np.sum(~on_rim & (valences != 4)))


def test_hexahedral_mesh_grades_frontal_delaunay_toward_the_perimeter(cartilage_hex_solid):
    uniform = hexahedral_mesh(cartilage_hex_solid, 2.0, quad_algorithm="frontal_delaunay")
    mesh = hexahedral_mesh(cartilage_hex_solid, 2.0, quad_algorithm="frontal_delaunay", perimeter_size=0.75, perimeter_gradient=0.25)
    distances, on_rim, sizes = rim_distances_and_sizes(mesh)
    _, uniform_on_rim, uniform_sizes = rim_distances_and_sizes(uniform)

    assert sizes[on_rim].mean() == pytest.approx(0.75, rel=0.25)
    assert sizes[on_rim].mean() < 0.6 * uniform_sizes[uniform_on_rim].mean()
    assert sizes[distances > 5.0].mean() > 1.4
    assert scaled_jacobians(mesh).min() > 0.2
    assert max_bend(mesh) < 1e-9


# Quasi-structured quadrilaterals keep their layout and their size along the rim, and are graded across it only.
def test_hexahedral_mesh_grades_quasi_structured_rows_across_the_perimeter(cartilage_hex_solid):
    uniform = hexahedral_mesh(cartilage_hex_solid, 2.0)
    mesh = hexahedral_mesh(cartilage_hex_solid, 2.0, perimeter_size=0.75, perimeter_gradient=0.25)
    across, along = rim_row_sizes(mesh)
    uniform_across, uniform_along = rim_row_sizes(uniform)

    assert np.quantile(across, 0.75) <= 0.75 * 1.15
    assert across.mean() < 0.6 * uniform_across.mean()
    np.testing.assert_allclose(np.sort(along), np.sort(uniform_along), rtol=1e-6)
    assert irregular_nodes(mesh) == irregular_nodes(uniform)
    assert hexahedron_count(mesh) > hexahedron_count(uniform)
    assert scaled_jacobians(mesh).min() > 0.2
    assert max_bend(mesh) < 1e-9


def test_hexahedral_mesh_grades_quasi_structured_rows_of_second_order(cartilage_hex_solid):
    linear = hexahedral_mesh(cartilage_hex_solid, 3.0, elements_through=1, perimeter_size=1.0)
    mesh = hexahedral_mesh(cartilage_hex_solid, 3.0, elements_through=1, element_order=2, perimeter_size=1.0)

    assert len(mesh.elements["Hexahedron 27"]) == len(linear.elements["Hexahedron 8"])
    assert scaled_jacobians(mesh).min() > 0


def test_hexahedral_mesh_grades_the_partition_alike(cartilage_hex_solid):
    blocks = block_sides(sheet_partition_brep(cartilage_hex_solid, 2.0, perimeter_size=1.0))

    assert blocks
    assert all(len(block) == 6 and all(sides == 4 for sides in block) for block in blocks)
