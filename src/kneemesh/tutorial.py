"""Plotly figures of label maps, surfaces, B-reps, and meshes, for the tutorial notebooks.

Needs the optional ``tutorials`` extra (plotly and ipywidgets). Each
function returns Plotly traces or figures built from numpy arrays, so the
notebooks run the same in Jupyter and in Google Colab.
"""

import html
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence

import gmsh
import ipywidgets
import numpy as np
import plotly.graph_objects as go
import SimpleITK as sitk
from IPython.display import HTML, display
from plotly.basedatatypes import BaseTraceType
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkFiltersCore import vtkTriangleFilter

from kneemesh.brep import BRep, gmsh_session
from kneemesh.mesh_optimization import (
    EDGE_RATIO,
    FROBENIUS_ASPECT,
    MIN_DIHEDRAL_ANGLE,
    SCALED_JACOBIAN,
    WARP,
    _warps,
    element_quality,
)
from kneemesh.mesh_sets import unshared
from kneemesh.tet_meshing import Mesh, gmsh_options, import_solid
from kneemesh.vol import ContourSlice, extract_isocontour, signed_distance_field, smooth_isocontour

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
"""Categorical colors, assigned in this order to the structures or series of one figure."""

INK = "#191919"
"""Color of lines drawn over surfaces: mesh edges, B-rep edges, and curves."""

# One blue hue from light to dark, for magnitudes such as element quality.
_SEQUENTIAL = ((0.0, "#cce3fd"), (0.25, "#84b9f3"), (0.5, "#338ced"), (0.75, "#1b64be"), (1.0, "#0e3d7e"))

METRICS: dict[str, tuple[str, float, float, bool]] = {
    SCALED_JACOBIAN: ("Scaled Jacobian (1 is ideal)", 0.0, 1.0, True),
    FROBENIUS_ASPECT: ("Aspect ratio (1 is ideal)", 1.0, 4.0, False),
    EDGE_RATIO: ("Edge ratio (1 is ideal)", 1.0, 4.0, False),
    MIN_DIHEDRAL_ANGLE: ("Smallest dihedral angle (degrees)", 0.0, 70.53, True),
    WARP: ("Face warp (degrees, 0 is flat)", 0.0, 40.0, False),
}
"""Each quality metric's title and color range, and whether low values are the poor ones, drawn dark."""

# Corners of each face of a volume element, in gmsh's corner numbering (as mesh_sets orders them).
_FACES = {
    "Tetrahedron": ((0, 2, 1), (0, 1, 3), (0, 3, 2), (3, 1, 2)),
    "Hexahedron": ((0, 3, 2, 1), (0, 1, 5, 4), (0, 4, 7, 3), (1, 2, 6, 5), (2, 3, 7, 6), (4, 5, 6, 7)),
}
_CORNERS = {"Tetrahedron": 4, "Hexahedron": 8, "Triangle": 3, "Quadrilateral": 4}
# Plotly's height for a figure that sets none.
_DEFAULT_FIGURE_HEIGHT = 450
# Width of every figure in pixels. Left to Plotly, a figure took its output's width when drawn, which varied: on Colab
# some cells' figures stretched across the page while others stayed at Plotly's 700.
FIGURE_WIDTH = 700
# Triangles across the shortest side of a B-rep's bounding box when it is drawn.
_BREP_DIVISIONS = 12


# Widgets collected by show while explore runs a function, or None outside explore.
_collected: list[ipywidgets.Widget | go.FigureWidget] | None = None


def show(*items: go.Figure | HTML | str) -> None:
    """Show Plotly figures, HTML such as quality_summary's tables, and text.

    Figures are live Plotly FigureWidgets everywhere, so every figure fills
    the output's width as explore's do: Plotly's own renderer drew figures
    outside explore at another width. Inside a function explore runs, they
    are collected and shown in the explore cell's results, replacing the
    previous run's. Elsewhere they are displayed in the cell.
    """
    for item in items:
        if _collected is not None:
            _collected.append(_as_widget(item))
        elif isinstance(item, go.Figure):
            display(_as_widget(item))
        elif isinstance(item, str):
            print(item)
        else:
            display(item)


def explore(function: Callable[..., None], button: str = "Build", **controls: ipywidgets.ValueWidget) -> None:
    """Show controls for function's arguments, a button, and the results of function, which the button replaces.

    function runs at once with the controls' starting values, and again with
    their current values on every press of the button. What it passes to show
    becomes widgets that replace the last run's. No ipywidgets.Output is
    involved: Colab misrouted figures drawn into Output widgets, dropping some
    and mixing cells' results, and nbclient waited out its whole timeout for
    large ones. An error in the first run is raised in the cell; later ones
    show their traceback in place of the results.

    Args:
        function: Shows its results with show, taking each control's value by its name.
        button: The button's label.
        controls: A widget per argument of function, by the argument's name.
    """
    results = ipywidgets.VBox()
    run = ipywidgets.Button(description=button, button_style="primary", icon="play")

    def values() -> dict[str, object]:
        return {name: control.value for name, control in controls.items()}

    def update(_: object) -> None:
        run.disabled, run.description = True, "Working..."
        try:
            results.children = _collect(function, values())
        except Exception:  # noqa: BLE001 - shown in place of the results, as the cell would show it
            results.children = (ipywidgets.HTML(f"<pre style='color: #dc3c3d'>{html.escape(traceback.format_exc())}</pre>"),)
        finally:
            run.disabled, run.description = False, button

    run.on_click(update)
    # Two outputs rather than one box: Colab drew figures over the controls when both shared a box.
    display(ipywidgets.VBox([*controls.values(), run]))
    display(results)
    results.children = _collect(function, values())


def _collect(function: Callable[..., None], values: Mapping[str, object]) -> tuple[ipywidgets.Widget | go.FigureWidget, ...]:
    """Run function with values, returning what it passes to show as widgets."""
    global _collected
    collected: list[ipywidgets.Widget | go.FigureWidget] = []
    _collected = collected
    try:
        function(**values)
    finally:
        _collected = None
    return tuple(collected)


def _as_widget(item: go.Figure | HTML | str) -> ipywidgets.Widget | go.FigureWidget:
    if isinstance(item, go.Figure):
        # A box of the figure's own height holds its place before Plotly draws it, so it cannot overlap its neighbors.
        height = item.layout.height or _DEFAULT_FIGURE_HEIGHT
        return ipywidgets.Box([go.FigureWidget(item)], layout=ipywidgets.Layout(height=f"{height + 10}px", width="100%", overflow="auto hidden"))
    if isinstance(item, HTML):
        return ipywidgets.HTML(item.data)
    return ipywidgets.HTML(f"<pre>{html.escape(str(item))}</pre>")


def figure(*traces: BaseTraceType | Iterable[BaseTraceType], title: str | None = None, height: int = 520, width: int = FIGURE_WIDTH) -> go.Figure:
    """A 3D figure of traces, or lists of them, with equal axis scales and the axes hidden.

    Args:
        traces: Traces from this module, each alone or in a list.
        title: Text above the figure.
        height: Height in pixels.
        width: Width in pixels.
    """
    flat: list[BaseTraceType] = []
    for trace in traces:
        flat.extend([trace] if isinstance(trace, BaseTraceType) else trace)
    result = go.Figure(flat)
    hidden = {"visible": False}
    result.update_layout(
        title=title,
        height=height,
        width=width,
        margin={"l": 0, "r": 0, "t": 40 if title else 10, "b": 0},
        scene={"aspectmode": "data", "xaxis": hidden, "yaxis": hidden, "zaxis": hidden},
        legend={"itemsizing": "constant", "x": 0.0, "y": 1.0},
        paper_bgcolor="#ffffff",
        font={"color": INK},
    )
    return result


def label_surface(image: sitk.Image, label: int = 1, smoothing: bool = False) -> vtkPolyData:
    """The surface of a label's voxels: their exact faces, or with smoothing the surface the pipelines build from.

    Without smoothing the distance field is exact (sigma 0), so the surface
    shows the voxel staircase; with it, the field's Gaussian and the
    surface's windowed sinc smoothing are the pipelines' defaults.
    """
    if smoothing:
        return smooth_isocontour(extract_isocontour(signed_distance_field(image, label)))
    return extract_isocontour(signed_distance_field(image, label, sigma=0))


def surface_trace(surface: vtkPolyData, name: str, color: str = SERIES[0], opacity: float = 1.0) -> go.Mesh3d:
    """A triangulated VTK surface as one Mesh3d."""
    triangles = vtkTriangleFilter()
    triangles.SetInputData(surface)
    triangles.PassLinesOff()
    triangles.PassVertsOff()
    triangles.Update()
    output = triangles.GetOutput()
    points = vtk_to_numpy(output.GetPoints().GetData())
    cells = vtk_to_numpy(output.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    return _mesh3d(points, cells, name, color, opacity)


def points_trace(points: np.ndarray, name: str, color: str = SERIES[0], size: float = 2.0) -> go.Scatter3d:
    """(N, 3) points as markers."""
    points = np.asarray(points, dtype=float)
    return go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers", name=name, marker={"size": size, "color": color})


def curve_trace(points: np.ndarray, name: str, color: str = INK, width: float = 4.0, closed: bool = False) -> go.Scatter3d:
    """(N, 3) points joined as a polyline, closed back to the first point if closed."""
    points = np.asarray(points, dtype=float)
    if closed:
        points = np.vstack([points, points[:1]])
    return go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines", name=name, line={"color": color, "width": width})


def contour_traces(slices: Sequence[ContourSlice], name: str = "contours", color: str = INK, markers: bool = True) -> list[go.Scatter3d]:
    """A meniscus's cross-section contours as closed lines, with their points as markers if markers."""
    loops = [np.vstack([contour.points, contour.points[:1]]) for contour in slices]
    lines = _segments(loops)
    traces = [go.Scatter3d(x=lines[:, 0], y=lines[:, 1], z=lines[:, 2], mode="lines", name=name, line={"color": color, "width": 3})]
    if markers:
        every = np.vstack([contour.points for contour in slices])
        traces.append(points_trace(every, f"{name} points", color, 2.5))
    return traces


def brep_traces(brep: BRep, name: str, color: str = SERIES[0], opacity: float = 1.0) -> list[go.Mesh3d | go.Scatter3d]:
    """A solid B-rep's faces, triangulated finely enough to show their shape, and its edges as lines.

    The edges show how the shape is divided into faces and blocks, which is
    what a structured mesher has to follow.
    """
    with gmsh_session():
        import_solid(brep)
        x_min, y_min, z_min, x_max, y_max, z_max = gmsh.model.getBoundingBox(-1, -1)
        size = max(min(x_max - x_min, y_max - y_min, z_max - z_min), 1e-6) / _BREP_DIVISIONS
        options = {"Mesh.MeshSizeMax": size, "Mesh.MeshSizeMin": size / 10, "Mesh.MeshSizeFromCurvature": 24, "Mesh.Algorithm": 6}
        with gmsh_options(options):
            gmsh.model.mesh.generate(2)
        tags, coordinates, _ = gmsh.model.mesh.getNodes()
        index = np.zeros(int(np.max(tags)) + 1, dtype=np.int64)
        index[np.asarray(tags, dtype=np.int64)] = np.arange(len(tags))
        points = np.asarray(coordinates, dtype=float).reshape(-1, 3)
        _, triangle_nodes = gmsh.model.mesh.getElementsByType(2)
        _, line_nodes = gmsh.model.mesh.getElementsByType(1)
        faces = len(gmsh.model.getEntities(2))
        volumes = len(gmsh.model.getEntities(3))
    triangles = index[np.asarray(triangle_nodes, dtype=np.int64)].reshape(-1, 3)
    lines = index[np.asarray(line_nodes, dtype=np.int64)].reshape(-1, 2)
    label = f"{name} ({volumes} volume{'s' * (volumes != 1)}, {faces} faces)"
    edges = _segments(points[lines])
    return [
        _mesh3d(points, triangles, label, color, opacity),
        go.Scatter3d(x=edges[:, 0], y=edges[:, 1], z=edges[:, 2], mode="lines", name=f"{name} edges", line={"color": INK, "width": 3}),
    ]


def mesh_traces(
    mesh: Mesh,
    name: str,
    color: str = SERIES[0],
    metric: str | None = None,
    cut: tuple[int, float] | None = None,
    edges: bool = True,
) -> list[go.Mesh3d | go.Scatter3d]:
    """A mesh's outer faces, colored plainly or by an element quality metric, with their edges.

    Args:
        mesh: A volume mesh, or a bone's surface mesh.
        name: Legend name.
        color: Color of the faces when no metric is given.
        metric: A key of METRICS: each face takes its element's value.
        cut: (axis, value): draw only the elements whose centers lie at or
            below value along axis 0, 1, or 2 (x, y, z), showing the layers
            inside the mesh.
        edges: Draw the element edges.
    """
    owners, faces = _outer_faces(mesh, cut)
    if not len(faces):
        return []
    triangles = np.vstack([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]) if faces.shape[1] == 4 else faces
    label = f"{name} ({_element_total(mesh)} elements)"
    values = _face_values(mesh, metric, owners, faces) if metric is not None else None
    if values is None or np.isnan(values).all():
        # A metric that does not apply, such as warp to tetrahedra, leaves the mesh its plain color.
        missing = f", no {METRICS[metric][0].split(' (')[0].lower()}" if metric is not None else ""
        traces: list[go.Mesh3d | go.Scatter3d] = [_mesh3d(mesh.nodes, triangles, label[:-1] + missing + ")", color, 1.0)]
    else:
        assert metric is not None
        title, low, high, low_is_poor = METRICS[metric]
        values = np.concatenate([values, values]) if faces.shape[1] == 4 else values
        traces = [
            go.Mesh3d(
                x=mesh.nodes[:, 0],
                y=mesh.nodes[:, 1],
                z=mesh.nodes[:, 2],
                i=triangles[:, 0],
                j=triangles[:, 1],
                k=triangles[:, 2],
                intensity=np.nan_to_num(values, nan=high if low_is_poor else low),
                intensitymode="cell",
                colorscale=[list(stop) for stop in _SEQUENTIAL],
                reversescale=low_is_poor,
                cmin=low,
                cmax=high,
                colorbar={"title": {"text": title, "side": "right"}, "thickness": 14},
                name=label,
                showlegend=True,
                flatshading=True,
                hovertemplate=f"{title}: %{{intensity:.3f}}<extra></extra>",
            )
        ]
    if edges:
        corner_edges = np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape(-1, 2)
        corner_edges = np.unique(np.sort(corner_edges, axis=1), axis=0)
        segments = _segments(mesh.nodes[corner_edges])
        traces.append(
            go.Scatter3d(x=segments[:, 0], y=segments[:, 1], z=segments[:, 2], mode="lines", name=f"{name} edges", line={"color": INK, "width": 1.5})
        )
    return traces


def quality_of(mesh: Mesh) -> dict[str, np.ndarray]:
    """The mesh's quality metrics: its own, as the meshing pipeline sets them, or else computed (mesh_optimization.element_quality)."""
    return mesh.quality or element_quality(mesh)


def quality_summary(meshes: Mapping[str, Mesh]) -> HTML:
    """A table of each mesh's element count and quality: the worst, 1st percentile, and mean of each metric it has."""
    cell = "<td style='padding: 2px 10px; text-align: {}'>{}</td>"
    head = "".join(f"<th style='padding: 2px 10px'>{name}</th>" for name in ("mesh", "elements", "metric", "worst", "1st percentile", "mean"))
    rows = []
    for name, mesh in meshes.items():
        quality = quality_of(mesh)
        total = _element_total(mesh)
        for metric, (title, _, _, low_is_poor) in METRICS.items():
            values = _metric_values(quality, metric, total)
            if not len(values):
                continue
            worst = values.min() if low_is_poor else values.max()
            percentile = np.percentile(values, 1 if low_is_poor else 99)
            texts = (html.escape(name), str(total), title, f"{worst:.3f}", f"{percentile:.3f}", f"{values.mean():.3f}")
            rows.append("<tr>" + "".join(cell.format("left" if column < 3 else "right", text) for column, text in enumerate(texts)) + "</tr>")
    return HTML(f"<table style='border-collapse: collapse'><tr>{head}</tr>{''.join(rows)}</table>")


def quality_histogram(meshes: Mapping[str, Mesh], metric: str = SCALED_JACOBIAN, height: int = 320, width: int = FIGURE_WIDTH) -> go.Figure:
    """Histograms of one quality metric over each mesh's elements, overlaid, each mesh in its series color."""
    title, low, high, _ = METRICS[metric]
    result = go.Figure()
    for position, (name, mesh) in enumerate(meshes.items()):
        values = _metric_values(quality_of(mesh), metric, _element_total(mesh))
        result.add_trace(
            go.Histogram(
                x=values,
                name=name,
                marker={"color": SERIES[position % len(SERIES)], "line": {"color": "#ffffff", "width": 1}},
                opacity=0.75,
                xbins={
                    "start": min(low, float(values.min(initial=low))),
                    "end": max(high, float(values.max(initial=high))),
                    "size": (high - low) / 40,
                },
            )
        )
    result.update_layout(
        barmode="overlay",
        height=height,
        width=width,
        margin={"l": 50, "r": 10, "t": 30, "b": 40},
        xaxis={"title": title, "gridcolor": "#e7e7e7"},
        yaxis={"title": "elements", "gridcolor": "#e7e7e7"},
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font={"color": INK},
        showlegend=len(meshes) > 1,
    )
    return result


def _face_values(mesh: Mesh, metric: str, owners: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """A metric's value on each drawn face: its element's, or for warp the quadrilateral's own; NaN where it does not apply."""
    if metric == WARP:
        # Warp belongs to faces, not elements, so it is measured on the faces drawn, inner ones included.
        return _warps(mesh.nodes[faces]) if faces.shape[1] == 4 else np.full(len(faces), np.nan)
    quality = quality_of(mesh)
    return quality[metric][owners] if metric in quality else np.full(len(faces), np.nan)


def _metric_values(quality: Mapping[str, np.ndarray], metric: str, elements: int) -> np.ndarray:
    """A metric's finite values: of the elements, or for warp of the boundary faces, which are numbered after them."""
    if metric not in quality:
        return np.zeros(0)
    values = quality[metric] if metric == WARP else quality[metric][:elements]
    return values[np.isfinite(values)]


def _element_total(mesh: Mesh) -> int:
    return sum(len(connectivity) for connectivity in mesh.elements.values())


def _outer_faces(mesh: Mesh, cut: tuple[int, float] | None) -> tuple[np.ndarray, np.ndarray]:
    """Element numbers and corner nodes of the faces of the drawn elements that no other drawn element shares.

    A mesh mixing triangles and quadrilaterals, which no mesher here makes,
    would need two traces; quadrilaterals win and triangles are dropped.
    """
    owners: dict[int, list[np.ndarray]] = {}
    candidates: dict[int, list[np.ndarray]] = {}
    offset = 0
    for name, connectivity in mesh.elements.items():
        shape = name.split()[0]
        corners = connectivity[:, : _CORNERS[shape]]
        numbers = offset + np.arange(len(corners))
        offset += len(corners)
        keep = np.ones(len(corners), dtype=bool)
        if cut is not None:
            axis, value = cut
            keep = mesh.nodes[corners, axis].mean(axis=1) <= value
        if shape in _FACES:
            for face in _FACES[shape]:
                candidates.setdefault(len(face), []).append(corners[keep][:, face])
                owners.setdefault(len(face), []).append(numbers[keep])
        else:
            candidates.setdefault(corners.shape[1], []).append(corners[keep])
            owners.setdefault(corners.shape[1], []).append(numbers[keep])
    size = 4 if 4 in candidates else 3
    if size not in candidates:
        return np.zeros(0, dtype=np.int64), np.zeros((0, size), dtype=np.int64)
    faces = np.concatenate(candidates[size])
    numbers = np.concatenate(owners[size])
    volume = any(name.split()[0] in _FACES for name in mesh.elements)
    outer = unshared(faces) if volume else np.ones(len(faces), dtype=bool)
    return numbers[outer], faces[outer]


def _segments(pieces: Iterable[np.ndarray]) -> np.ndarray:
    """Polylines, each (K, 3), joined into one array with a NaN row between them, which Plotly draws as gaps."""
    parts = []
    for piece in pieces:
        parts.extend([np.asarray(piece, dtype=float), np.full((1, 3), np.nan)])
    return np.vstack(parts) if parts else np.zeros((0, 3))


def _mesh3d(points: np.ndarray, triangles: np.ndarray, name: str, color: str, opacity: float) -> go.Mesh3d:
    return go.Mesh3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        i=triangles[:, 0],
        j=triangles[:, 1],
        k=triangles[:, 2],
        color=color,
        opacity=opacity,
        name=name,
        showlegend=True,
        flatshading=False,
        lighting={"ambient": 0.45, "diffuse": 0.7, "specular": 0.15, "roughness": 0.6},
        hoverinfo="name",
    )
