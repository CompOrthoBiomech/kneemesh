import numpy as np
import plotly.graph_objects as go

from kneemesh import tutorial
from kneemesh.mesh.bone import surface_mesh
from kneemesh.mesh_optimization import MIN_DIHEDRAL_ANGLE, SCALED_JACOBIAN, WARP
from kneemesh.vol import extract_isocontour, signed_distance_field


def test_figure_flattens_lists_of_traces(meniscus_smoothed_mesh, meniscus_slices):
    figure = tutorial.figure(tutorial.surface_trace(meniscus_smoothed_mesh, "surface"), tutorial.contour_traces(meniscus_slices), title="t")

    assert [type(trace) for trace in figure.data] == [go.Mesh3d, go.Scatter3d, go.Scatter3d]
    assert figure.layout.scene.aspectmode == "data"


def test_surface_trace_triangulates_the_surface(meniscus_smoothed_mesh):
    trace = tutorial.surface_trace(meniscus_smoothed_mesh, "surface")

    assert len(trace.i) == meniscus_smoothed_mesh.GetNumberOfPolys()
    assert len(trace.x) == meniscus_smoothed_mesh.GetNumberOfPoints()


def test_label_surface_is_the_exact_isocontour_unless_smoothed(meniscus_label, meniscus_smoothed_mesh):
    exact = extract_isocontour(signed_distance_field(meniscus_label, sigma=0))

    assert tutorial.label_surface(meniscus_label).GetNumberOfPoints() == exact.GetNumberOfPoints()
    assert tutorial.label_surface(meniscus_label, smoothing=True).GetNumberOfPoints() == meniscus_smoothed_mesh.GetNumberOfPoints()


def test_contour_traces_separate_closed_loops_by_gaps(meniscus_slices):
    lines, markers = tutorial.contour_traces(meniscus_slices)

    assert np.isnan(np.asarray(lines.x, dtype=float)).sum() == len(meniscus_slices)
    assert len(markers.x) == sum(len(contour.points) for contour in meniscus_slices)


def test_brep_traces_count_volumes_and_faces(meniscus_hex_blocks, meniscus_solid):
    faces, edges = tutorial.brep_traces(meniscus_hex_blocks, "blocks")
    solid = tutorial.brep_traces(meniscus_solid, "solid")[0]

    assert isinstance(faces, go.Mesh3d) and isinstance(edges, go.Scatter3d) and isinstance(solid, go.Mesh3d)
    assert "5 volumes" in faces.name
    assert len(faces.i) > 0 and len(edges.x) > 0
    assert "1 volume," in solid.name


def test_mesh_traces_draw_outer_faces_or_those_of_a_cut(meniscus_hexahedra):
    whole, edges = tutorial.mesh_traces(meniscus_hexahedra, "mesh")
    cut, _ = tutorial.mesh_traces(meniscus_hexahedra, "mesh", cut=(0, 5.0))
    surface = len(meniscus_hexahedra.faces["Quadrilateral 4"])
    assert isinstance(whole, go.Mesh3d) and isinstance(cut, go.Mesh3d) and isinstance(edges, go.Scatter3d)

    assert len(whole.i) == 2 * surface
    assert len(cut.i) < len(whole.i)
    assert edges.mode == "lines"
    assert tutorial.mesh_traces(meniscus_hexahedra, "mesh", cut=(0, -100.0)) == []


def test_mesh_traces_color_faces_by_their_elements_quality(meniscus_hexahedra, meniscus_tetrahedra):
    (trace,) = tutorial.mesh_traces(meniscus_hexahedra, "mesh", metric=SCALED_JACOBIAN, edges=False)
    quality = tutorial.quality_of(meniscus_hexahedra)[SCALED_JACOBIAN]
    assert isinstance(trace, go.Mesh3d)

    assert len(trace.intensity) == len(trace.i)
    assert set(np.round(trace.intensity, 9)) <= set(np.round(quality, 9))
    (warps,) = tutorial.mesh_traces(meniscus_hexahedra, "mesh", metric=WARP, edges=False)
    assert isinstance(warps, go.Mesh3d)
    assert np.all(np.asarray(warps.intensity) >= 0)
    (angles,) = tutorial.mesh_traces(meniscus_tetrahedra, "mesh", metric=MIN_DIHEDRAL_ANGLE, edges=False)
    assert isinstance(angles, go.Mesh3d)
    assert 0 < min(angles.intensity) < 70.6


def test_mesh_traces_draw_a_surface_mesh_itself(bone_surface):
    mesh = surface_mesh(bone_surface, 2.0)
    (trace, _) = tutorial.mesh_traces(mesh, "bone")
    assert isinstance(trace, go.Mesh3d)

    assert len(trace.i) == len(next(iter(mesh.elements.values())))


def test_quality_summary_and_histogram_cover_each_mesh(meniscus_hexahedra, meniscus_tetrahedra):
    meshes = {"hex": meniscus_hexahedra, "tet": meniscus_tetrahedra}
    table = tutorial.quality_summary(meshes)
    histogram = tutorial.quality_histogram(meshes)

    assert table.count("| hex |") == 4 and table.count("| tet |") == 4
    assert "Smallest dihedral angle" in table and "Face warp" in table
    assert [trace.name for trace in histogram.data] == ["hex", "tet"]
