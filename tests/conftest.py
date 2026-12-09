from pathlib import Path

import pytest
import SimpleITK as sitk
from scipy.interpolate import BSpline
from vtkmodules.vtkCommonDataModel import vtkPolyData

from kneemesh import synthetic
from kneemesh.brep import BRep, contours_to_polydata
from kneemesh.cartilage import CartilageSides, classify_sides
from kneemesh.config import DEFAULT_CARTILAGE_ELEMENT_SIZE
from kneemesh.disk import read_label_map
from kneemesh.geo.bone import bone_mask, decimate_surface
from kneemesh.geo.femur import fit_femoral_sheet
from kneemesh.geo.meniscus import (
    centerline,
    contours_to_brep,
    contours_to_hex_blocks,
    slice_isocontour,
)
from kneemesh.geo.sheet import CartilageSheet, fit_sheet, sheet_to_brep
from kneemesh.mesh import sheet
from kneemesh.mesh.meniscus import hexahedral_mesh
from kneemesh.segmentation import Segmentation, assemble_label_maps
from kneemesh.tet_meshing import Mesh, tetrahedral_mesh
from kneemesh.vol import ContourSlice, extract_isocontour, signed_distance_field, smooth_isocontour


@pytest.fixture(scope="session")
def meniscus_label() -> sitk.Image:
    """Approximate knee meniscus as a sitkUInt8 LabelMap with label 1; see kneemesh.synthetic.meniscus_label."""
    return synthetic.meniscus_label()


@pytest.fixture(scope="session")
def meniscus_centerline(meniscus_label: sitk.Image) -> BSpline:
    """Centerline of meniscus_label."""
    return centerline(meniscus_label)


@pytest.fixture(scope="session")
def meniscus_distance_field(meniscus_label: sitk.Image) -> sitk.Image:
    """Signed distance field of meniscus_label."""
    return signed_distance_field(meniscus_label)


@pytest.fixture(scope="session")
def meniscus_mesh(meniscus_distance_field: sitk.Image) -> vtkPolyData:
    """Surface mesh on the boundary of meniscus_label."""
    return extract_isocontour(meniscus_distance_field)


@pytest.fixture(scope="session")
def meniscus_smoothed_mesh(meniscus_mesh: vtkPolyData) -> vtkPolyData:
    """meniscus_mesh after default windowed sinc smoothing."""
    return smooth_isocontour(meniscus_mesh)


@pytest.fixture(scope="session")
def meniscus_slices(meniscus_mesh: vtkPolyData, meniscus_centerline: BSpline) -> list[ContourSlice]:
    """Slices of meniscus_mesh every 5 mm along meniscus_centerline."""
    return slice_isocontour(meniscus_mesh, meniscus_centerline, spacing=5.0)


@pytest.fixture(scope="session")
def meniscus_contours(meniscus_slices: list[ContourSlice]) -> vtkPolyData:
    """Slices of meniscus_mesh every 5 mm along meniscus_centerline."""
    return contours_to_polydata(meniscus_slices)


@pytest.fixture(scope="session")
def meniscus_surface(meniscus_slices: list[ContourSlice]) -> BRep:
    """Open cubic surface lofted through meniscus_slices."""
    return contours_to_brep(meniscus_slices)


@pytest.fixture(scope="session")
def meniscus_solid(meniscus_slices: list[ContourSlice]) -> BRep:
    """Cubic solid lofted through meniscus_slices with planar caps."""
    return contours_to_brep(meniscus_slices, cap="planar")


@pytest.fixture(scope="session")
def meniscus_clipped_slices(meniscus_mesh: vtkPolyData, meniscus_centerline: BSpline) -> list[ContourSlice]:
    """Slices of meniscus_mesh every 5 mm with the thin inner edge cut off 2 mm high."""
    return slice_isocontour(meniscus_mesh, meniscus_centerline, spacing=5.0, clip_height=2.0)


@pytest.fixture(scope="session")
def meniscus_clipped_solid(meniscus_clipped_slices: list[ContourSlice]) -> BRep:
    """Solid lofted through meniscus_clipped_slices with planar caps: a curved face, the cut's face, and the caps."""
    return contours_to_brep(meniscus_clipped_slices, cap="planar")


@pytest.fixture(scope="session")
def meniscus_domed_solid(meniscus_slices: list[ContourSlice]) -> BRep:
    """Cubic solid lofted through meniscus_slices with smooth caps."""
    return contours_to_brep(meniscus_slices, cap="smooth")


@pytest.fixture(scope="session")
def meniscus_hex_slices(meniscus_mesh: vtkPolyData, meniscus_centerline: BSpline) -> list[ContourSlice]:
    """10-point slices of meniscus_mesh every 5 mm, for building hexahedral blocks."""
    return slice_isocontour(meniscus_mesh, meniscus_centerline, spacing=5.0, points_per_slice=10)


@pytest.fixture(scope="session")
def meniscus_hex_blocks(meniscus_hex_slices: list[ContourSlice]) -> BRep:
    """Three-block solid for hexahedral meshing, built from meniscus_hex_slices."""
    return contours_to_hex_blocks(meniscus_hex_slices)


@pytest.fixture(scope="session")
def real_label() -> sitk.Image:
    """A real lateral meniscus LabelMap (label 1) whose arc touches the edge of the image."""
    return read_label_map(Path(__file__).parent / "dat" / "lateral_meniscus.nii")


@pytest.fixture(scope="session")
def meniscus_tetrahedra(meniscus_solid: BRep) -> Mesh:
    """Linear tetrahedral mesh of meniscus_solid with a 2 mm maximum size."""
    return tetrahedral_mesh(meniscus_solid, max_size=2.0)


@pytest.fixture(scope="session")
def meniscus_hexahedra(meniscus_hex_blocks: BRep) -> Mesh:
    """Linear hexahedral mesh of meniscus_hex_blocks, about 1.8 mm across, 4 elements per cap edge, and 2.5 mm along."""
    return hexahedral_mesh(meniscus_hex_blocks, transverse_size=1.8, circumferential_size=2.5)


@pytest.fixture(scope="session")
def real_medial_label() -> sitk.Image:
    """A real medial meniscus LabelMap (label 1) from the same knee as real_label, on its own grid."""
    return read_label_map(Path(__file__).parent / "dat" / "medial_meniscus.nii")


def _sides(segmentation: Segmentation) -> CartilageSides:
    surface = smooth_isocontour(extract_isocontour(signed_distance_field(segmentation.image, 2)))
    return classify_sides(surface, signed_distance_field(segmentation.image, 1))


@pytest.fixture(scope="session")
def cartilage_segmentation() -> Segmentation:
    """A synthetic tibial cartilage on its bone, with a thin dip; see kneemesh.synthetic.tibial_cartilage."""
    return synthetic.tibial_cartilage()


@pytest.fixture(scope="session")
def cartilage_defect_segmentation() -> Segmentation:
    """cartilage_segmentation with a full-thickness defect."""
    return synthetic.tibial_cartilage(defect=True)


@pytest.fixture(scope="session")
def cartilage_sides(cartilage_segmentation: Segmentation) -> CartilageSides:
    """The articular and bone sides of cartilage_segmentation's smoothed surface."""
    return _sides(cartilage_segmentation)


@pytest.fixture(scope="session")
def cartilage_defect_sides(cartilage_defect_segmentation: Segmentation) -> CartilageSides:
    """The articular and bone sides of cartilage_defect_segmentation's smoothed surface."""
    return _sides(cartilage_defect_segmentation)


@pytest.fixture(scope="session")
def cartilage_sheet(cartilage_sides: CartilageSides) -> CartilageSheet:
    """The sheet of cartilage_sides with the defaults for hexahedra."""
    return fit_sheet(cartilage_sides)


@pytest.fixture(scope="session")
def cartilage_hex_solid(cartilage_sheet: CartilageSheet) -> BRep:
    """The solid of cartilage_sheet, with the defaults for hexahedra."""
    return sheet_to_brep(cartilage_sheet)


@pytest.fixture(scope="session")
def cartilage_hexahedra(cartilage_hex_solid: BRep) -> Mesh:
    """Linear hexahedral mesh of cartilage_hex_solid at the default size."""
    return sheet.hexahedral_mesh(cartilage_hex_solid, DEFAULT_CARTILAGE_ELEMENT_SIZE)


@pytest.fixture(scope="session")
def cartilage_solid(cartilage_sides: CartilageSides) -> BRep:
    """The solid of cartilage_sides's sheet with the defaults for tetrahedra."""
    return sheet_to_brep(fit_sheet(cartilage_sides, perimeter_radius=1.0, min_thickness=0.1))


@pytest.fixture(scope="session")
def real_cartilage() -> dict[str, CartilageSides]:
    """The articular and bone sides of each real tibial and patellar cartilage, assembled with its bone by nearest neighbor."""
    data = Path(__file__).parent / "dat"
    sides = {}
    for cartilage, bone in (("lateral_tibial_cartilage", "tibia"), ("medial_tibial_cartilage", "tibia"), ("patellar_cartilage", "patella")):
        images = {bone: read_label_map(data / f"{bone}.nii"), cartilage: read_label_map(data / f"{cartilage}.nii")}
        sides[cartilage] = _sides(assemble_label_maps(images, "nearest_neighbor"))
    return sides


@pytest.fixture(scope="session")
def real_cartilage_hex_solids(real_cartilage: dict[str, CartilageSides]) -> dict[str, BRep]:
    """The solid of each real cartilage's sheet with the defaults for hexahedra."""
    return {structure: sheet_to_brep(fit_sheet(sides)) for structure, sides in real_cartilage.items()}


@pytest.fixture(scope="session")
def femoral_segmentation() -> Segmentation:
    """A synthetic femoral cartilage on its femur; see kneemesh.synthetic.femoral_cartilage."""
    return synthetic.femoral_cartilage()


@pytest.fixture(scope="session")
def femoral_sides(femoral_segmentation: Segmentation) -> CartilageSides:
    """The articular and bone sides of femoral_segmentation's smoothed surface."""
    return _sides(femoral_segmentation)


@pytest.fixture(scope="session")
def femoral_sheet(femoral_sides: CartilageSides) -> CartilageSheet:
    """The sheet of femoral_sides over its cylinder, with the defaults for hexahedra."""
    return fit_femoral_sheet(femoral_sides)


@pytest.fixture(scope="session")
def femoral_hex_solid(femoral_sheet: CartilageSheet) -> BRep:
    """The solid of femoral_sheet, with the defaults for hexahedra."""
    return sheet_to_brep(femoral_sheet)


@pytest.fixture(scope="session")
def femoral_hexahedra(femoral_hex_solid: BRep) -> Mesh:
    """Linear hexahedral mesh of femoral_hex_solid at the default size."""
    return sheet.hexahedral_mesh(femoral_hex_solid, DEFAULT_CARTILAGE_ELEMENT_SIZE)


@pytest.fixture(scope="session")
def femoral_solid(femoral_sides: CartilageSides) -> BRep:
    """The solid of femoral_sides's sheet with the defaults for tetrahedra."""
    return sheet_to_brep(fit_femoral_sheet(femoral_sides, perimeter_radius=1.0, min_thickness=0.1, hole_thickness=0.05))


@pytest.fixture(scope="session")
def real_femoral_sides() -> CartilageSides:
    """The articular and bone sides of the real femoral cartilage, assembled with the femur by nearest neighbor."""
    data = Path(__file__).parent / "dat"
    images = {"femur": read_label_map(data / "femur.nii"), "femoral_cartilage": read_label_map(data / "femoral_cartilage.nii")}
    segmentation = assemble_label_maps(images, "nearest_neighbor")
    surface = smooth_isocontour(extract_isocontour(signed_distance_field(segmentation.image, segmentation.value("femoral_cartilage"))))
    return classify_sides(surface, signed_distance_field(segmentation.image, segmentation.value("femur")))


@pytest.fixture(scope="session")
def real_femoral_sheet(real_femoral_sides: CartilageSides) -> CartilageSheet:
    """The real femoral cartilage's sheet with the defaults for hexahedra."""
    return fit_femoral_sheet(real_femoral_sides)


@pytest.fixture(scope="session")
def real_femoral_hex_solid(real_femoral_sheet: CartilageSheet) -> BRep:
    """The real femoral cartilage's solid at the defaults for hexahedra."""
    return sheet_to_brep(real_femoral_sheet)


def bone_surface_of(label_map: sitk.Image, label: int = 1, shaft_cut_fraction: float = 0.0) -> vtkPolyData:
    """A bone's decimated surface, made as the B-rep pipeline makes it."""
    distance_field = signed_distance_field(bone_mask(label_map, label, shaft_cut_fraction), 1)
    return decimate_surface(smooth_isocontour(extract_isocontour(distance_field)))


@pytest.fixture(scope="session")
def bone_label() -> sitk.Image:
    """A synthetic bone (label 1) cut off by the image; see kneemesh.synthetic.bone_label."""
    return synthetic.bone_label()


@pytest.fixture(scope="session")
def bone_surface(bone_label: sitk.Image) -> vtkPolyData:
    """The closed surface of bone_label, its cavity filled."""
    return bone_surface_of(bone_label)


@pytest.fixture(scope="session")
def real_patella_surface() -> vtkPolyData:
    """The closed surface of the real patella."""
    return bone_surface_of(read_label_map(Path(__file__).parent / "dat" / "patella.nii"))
