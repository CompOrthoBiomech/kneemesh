import numpy as np
import plotly.graph_objects as go
import pytest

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
    text = str(table.data)

    assert text.count("<td style='padding: 2px 10px; text-align: left'>hex</td>") == 4
    assert text.count("<td style='padding: 2px 10px; text-align: left'>tet</td>") == 4
    assert "Smallest dihedral angle" in text and "Face warp" in text
    assert [trace.name for trace in histogram.data] == ["hex", "tet"]


def test_show_displays_figures_outside_explore_as_explore_does(monkeypatch, meniscus_smoothed_mesh):
    import ipywidgets

    shown: list[object] = []
    monkeypatch.setattr(tutorial, "display", shown.append)
    figure = tutorial.figure(tutorial.surface_trace(meniscus_smoothed_mesh, "surface"))

    tutorial.show(figure)
    (box,) = shown
    assert isinstance(box, ipywidgets.Box) and isinstance(box.children[0], go.FigureWidget)
    assert box.layout.width == "100%"
    assert box.children[0].layout.width == tutorial.FIGURE_WIDTH


def test_show_collects_widgets_inside_explore_and_raises_its_first_error(monkeypatch, meniscus_smoothed_mesh):
    import ipywidgets

    shown: list[object] = []
    monkeypatch.setattr(tutorial, "display", shown.append)
    figure = tutorial.figure(tutorial.surface_trace(meniscus_smoothed_mesh, "surface"))

    def draw(count: int = 1) -> None:
        tutorial.show(*[figure] * count, "text", tutorial.HTML("<b>table</b>"))

    tutorial.explore(draw, "Go", count=ipywidgets.IntSlider(value=2))
    # The controls and the results are separate outputs, so a figure cannot overlap the controls.
    controls, results = shown
    assert isinstance(controls, ipywidgets.VBox) and isinstance(results, ipywidgets.VBox)
    slider, button = controls.children
    assert isinstance(slider, ipywidgets.IntSlider) and isinstance(button, ipywidgets.Button)

    def kinds() -> list[str]:
        return [type(child.children[0]).__name__ if isinstance(child, ipywidgets.Box) else type(child).__name__ for child in results.children]

    assert kinds() == ["FigureWidget", "FigureWidget", "HTML", "HTML"]
    assert results.children[0].layout.height == f"{figure.layout.height + 10}px"

    slider.value = 1
    button.click()
    assert kinds() == ["FigureWidget", "HTML", "HTML"]

    def fail() -> None:
        raise ValueError("bad")

    with pytest.raises(ValueError, match="bad"):
        tutorial.explore(fail)


def test_mesh_traces_leave_a_mesh_plain_where_the_metric_does_not_apply(meniscus_hexahedra, meniscus_tetrahedra):
    (hexahedra,) = tutorial.mesh_traces(meniscus_hexahedra, "hex", metric=MIN_DIHEDRAL_ANGLE, edges=False)
    (tetrahedra,) = tutorial.mesh_traces(meniscus_tetrahedra, "tet", metric=WARP, edges=False)

    for trace, missing in ((hexahedra, "no smallest dihedral angle"), (tetrahedra, "no face warp")):
        assert isinstance(trace, go.Mesh3d)
        assert trace.intensity is None and trace.color == tutorial.SERIES[0]
        assert trace.name is not None and missing in trace.name
