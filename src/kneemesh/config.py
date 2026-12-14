"""Configuration models and parsing them from JSON."""

import json
from os import PathLike
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Self, cast, get_args

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from kneemesh.cartilage import DEFAULT_SIDE_COSINE
from kneemesh.disk import BREP_SUFFIXES, MESH_SET_SUFFIXES, SURFACE_SUFFIXES
from kneemesh.geo.bone import DEFAULT_TRIANGLE_SIZE
from kneemesh.geo.meniscus import DEFAULT_GROOVE_RATIO, DEFAULT_INNER_BLOCK_SCALE
from kneemesh.geo.sheet import (
    DEFAULT_HOLE_THICKNESS,
    DEFAULT_MIN_THICKNESS_HEXAHEDRAL,
    DEFAULT_MIN_THICKNESS_TETRAHEDRAL,
    DEFAULT_PERIMETER_RADIUS_HEXAHEDRAL,
    DEFAULT_PERIMETER_RADIUS_TETRAHEDRAL,
)
from kneemesh.mesh.bone import (
    DEFAULT_BONE_ELEMENT_SIZE,
    DEFAULT_BONE_MAX_SIZE,
    DEFAULT_CANCELLOUS_GRAD,
    DEFAULT_CORTICAL_DISTANCE,
    DEFAULT_CORTICAL_ELEMENT_SIZE,
)
from kneemesh.mesh.meniscus import DEFAULT_HORN_GRADIENT
from kneemesh.mesh.sheet import DEFAULT_PERIMETER_GRADIENT, QuadAlgorithm
from kneemesh.mesh_optimization import (
    DEFAULT_FEATURE_ANGLE,
    DEFAULT_LAPLACIAN_ITERATIONS,
    DEFAULT_OPTIMIZATION_ITERATIONS,
    DEFAULT_SURFACE_TRAVEL,
)
from kneemesh.overclosure import DEFAULT_OVERCLOSURE_SMOOTHING
from kneemesh.segmentation import DEFAULT_PADDING_VOXELS, Interpolator
from kneemesh.tet_meshing import Algorithm2D, Algorithm3D
from kneemesh.vol import DEFAULT_SMOOTHING_ITERATIONS, DEFAULT_SMOOTHING_PASS_BAND


class BaseConfig(BaseModel):
    """Base class for configuration models.

    Unknown fields are rejected so that misspelled options fail at load time
    instead of being silently ignored.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")

    @classmethod
    def from_json(cls, path: str | PathLike[str]) -> Self:
        """Parse and validate a configuration from a JSON file."""
        return cls.model_validate_json(Path(path).read_bytes())


def _none_from_text(value: Any) -> Any:
    """Read "none" or "null" as None, so command-line overrides can clear optional values."""
    return None if isinstance(value, str) and value.strip().lower() in ("none", "null") else value


def _json_from_text(value: Any) -> Any:
    """Parse JSON text, so command-line overrides can give mappings such as '{"tibia": 1}', and read "none" as None."""
    value = _none_from_text(value)
    return json.loads(value) if isinstance(value, str) else value


def _numbers_from_text(value: Any) -> Any:
    """Parse a list of numbers from JSON text such as "[0.2, 0.3, 0.5]" or comma-separated text, and read "none" or "" as None."""
    value = _none_from_text(value)
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return None
    return json.loads(text) if text.startswith("[") else [item.strip() for item in text.split(",")]


Structure = Literal[
    "lateral_meniscus",
    "medial_meniscus",
    "patellar_cartilage",
    "femoral_cartilage",
    "lateral_tibial_cartilage",
    "medial_tibial_cartilage",
    "femur",
    "tibia",
    "patella",
]
"""Names of the knee structures. Keys of labels, label_maps, and breps must be among them, and each picks its pipeline."""

STRUCTURES: tuple[Structure, ...] = get_args(Structure)

BONES: dict[Structure, Structure] = {
    "patellar_cartilage": "patella",
    "femoral_cartilage": "femur",
    "lateral_tibial_cartilage": "tibia",
    "medial_tibial_cartilage": "tibia",
}
"""The bone under each cartilage, which must be in the same segmentation to orient it."""

BONE_STRUCTURES: tuple[Structure, ...] = ("femur", "tibia", "patella")
"""The bones, whose geometry is a triangulated surface rather than a B-rep, meshed with their own element types."""

STRUCTURE_SECTIONS: dict[Structure, str] = {
    "lateral_meniscus": "meniscus",
    "medial_meniscus": "meniscus",
    "lateral_tibial_cartilage": "cartilage",
    "medial_tibial_cartilage": "cartilage",
    "patellar_cartilage": "cartilage",
    "femoral_cartilage": "femoral_cartilage",
    "femur": "femur",
    "tibia": "tibia",
    "patella": "patella",
}
"""The section of the B-rep and mesh configurations whose settings each structure takes, unless it has its own (OWN_SECTION_STRUCTURES)."""

CARTILAGE_STRUCTURES: tuple[Structure, ...] = ("patellar_cartilage", "femoral_cartilage", "lateral_tibial_cartilage", "medial_tibial_cartilage")
"""The cartilages, which overclosure removal never moves for a meniscus or bone, only for each other."""

DEFAULT_OVERCLOSURE_PRIORITY: tuple[Structure, ...] = (
    *CARTILAGE_STRUCTURES,
    "lateral_meniscus",
    "medial_meniscus",
    "femur",
    "tibia",
    "patella",
)
"""Default order in which overclosure removal keeps structures in place: cartilage, then the menisci, then the bones."""

OWN_SECTION_STRUCTURES: tuple[Structure, ...] = (
    "lateral_meniscus",
    "medial_meniscus",
    "lateral_tibial_cartilage",
    "medial_tibial_cartilage",
    "patellar_cartilage",
)
"""The structures that share a section, meniscus or cartilage, and can have their own instead: a section named for the structure."""

ElementType = Literal["hex8", "hex20", "hex27", "tet4", "tet10"]
"""Element shape and node count: 8-node, 20-node serendipity, or 27-node hexahedra, or 4- or 10-node tetrahedra."""

BoneElementType = Literal["tri3", "tri6", "quad4", "quad8", "quad9", "tet4", "tet10"]
"""A bone's element shape and node count: 3- or 6-node triangles or 4-, 8-, or 9-node quadrilaterals on its surface, or 4- or 10-node tetrahedra."""

OptionalFloat = Annotated[float | None, BeforeValidator(_none_from_text)]
OptionalInt = Annotated[int | None, BeforeValidator(_none_from_text)]
OptionalPath = Annotated[Path | None, BeforeValidator(_none_from_text)]
OptionalFloatList = Annotated[list[float] | None, BeforeValidator(_numbers_from_text)]
LabelValues = Annotated[dict[Structure, int] | None, BeforeValidator(_json_from_text)]
StructurePaths = Annotated[dict[Structure, Path] | None, BeforeValidator(_json_from_text)]
StructureList = Annotated[list[Structure], BeforeValidator(_json_from_text)]
StructureElementTypes = Annotated[dict[Structure, ElementType] | None, BeforeValidator(_json_from_text)]


def _label_maps_field(summary: str) -> Any:
    return Field(
        default=None,
        description=f'{summary}, by structure name, as JSON such as {{"tibia": "tibia.nii"}}. Each file\'s nonzero voxels are its structure',
    )


def _interpolator_field() -> Any:
    return Field(default="label_gaussian", description="Resampling interpolator for assembling label_maps: label_gaussian or nearest_neighbor")


def _padding_field() -> Any:
    return Field(default=DEFAULT_PADDING_VOXELS, ge=0, description="Background voxels around the assembled label_maps on each side")


def _output_directory_field() -> Any:
    return Field(default=Path("."), description="Directory to write the output files in, created if missing")


def _own_section_field(structure: Structure) -> Any:
    shared = STRUCTURE_SECTIONS[structure]
    return Field(
        default=None,
        description=f"Settings of the {structure.replace('_', ' ')} alone, in place of {shared}. Fields it leaves out take {shared}'s values; "
        + f"None takes {shared} as it is",
    )


class _StructureSections(BaseConfig):
    """A configuration with a section per kind of structure, which some structures can replace with their own.

    A structure's own section, such as lateral_meniscus, is layered over the
    shared one, meniscus, field by field as it is read, so it need only give
    the fields that differ. To set a field the shared section sets but the
    own section must leave unset, such as one of two exclusive fields, give
    it as null there.
    """

    @model_validator(mode="before")
    @classmethod
    def _layer_own_sections(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        layered = dict(cast(dict[str, Any], data))
        for structure in OWN_SECTION_STRUCTURES:
            own, shared = (
                value.model_dump(exclude_unset=True) if isinstance(value, BaseModel) else value
                for value in (layered.get(structure), layered.get(STRUCTURE_SECTIONS[structure]))
            )
            if isinstance(own, dict) and isinstance(shared, dict):
                layered[structure] = {**cast(dict[str, Any], shared), **cast(dict[str, Any], own)}
        return layered

    def section[Section: BaseConfig](self, structure: Structure, kind: type[Section]) -> Section:
        """The settings of a structure: its own section if it has one, or else the section it shares, such as meniscus.

        Raises:
            TypeError: If the structure's section is not a kind, such as asking for a meniscus's settings for a cartilage.
        """
        own = getattr(self, structure) if structure in OWN_SECTION_STRUCTURES else None
        section = own if own is not None else getattr(self, STRUCTURE_SECTIONS[structure])
        if not isinstance(section, kind):
            raise TypeError(f"The settings of {structure} are {type(section).__name__}, not {kind.__name__}")
        return section

    def own_sections(self) -> tuple[Structure, ...]:
        """The structures with their own section."""
        return tuple(structure for structure in OWN_SECTION_STRUCTURES if getattr(self, structure) is not None)


def _check_suffix(suffix: str, extensions: frozenset[str] | None = None) -> None:
    """Raise ValueError unless suffix is a file name ending with an extension, from extensions if given."""
    if "/" in suffix or "\\" in suffix:
        raise ValueError(f"The output suffix is appended to each structure's name and cannot hold a directory, got {suffix!r}")
    extension = Path(f"structure{suffix}").suffix
    if not extension:
        raise ValueError(f"The output suffix needs a file extension, got {suffix!r}")
    if extensions is not None and extension not in extensions:
        raise ValueError(f"The output suffix needs extension {' or '.join(sorted(extensions))}, got {suffix!r}")


class LabelMapAssembly(BaseConfig):
    """Settings for assembling single-label LabelMaps into one multilabel LabelMap.

    Structures get label values 1, 2, ... in the order of label_maps.
    """

    label_maps: StructurePaths = _label_maps_field("Single-label LabelMaps to assemble")
    interpolator: Interpolator = _interpolator_field()
    padding: int = _padding_field()
    output: Path = Field(
        default=Path("label_map.nrrd"),
        description="Multilabel LabelMap to write: .nii, .nrrd, or .mhd, with its labels in <stem>_labels.json beside it",
    )


class SurfaceBrep(BaseConfig):
    """Settings shared by every structure for extracting a smooth surface from its label."""

    sigma: OptionalFloat = Field(
        default=None,
        description="Gaussian smoothing of the distance field in physical units. None spans 3 voxel edges per axis, 0 disables",
    )
    level: float = Field(default=0.0, description="Distance of the surface from the label boundary; positive is outside")
    smoothing_iterations: int = Field(
        default=DEFAULT_SMOOTHING_ITERATIONS, ge=0, description="Windowed sinc smoothing iterations on the surface before slicing; 0 disables"
    )
    smoothing_pass_band: float = Field(
        default=DEFAULT_SMOOTHING_PASS_BAND, gt=0, le=2, description="Windowed sinc pass band in (0, 2]; lower smooths and shrinks more"
    )


DEFAULT_INNER_CLIP_RATIO = 0.25
"""Default height of the cut off the meniscus's thin inner edge for swept hexahedra, as a fraction of its sections' mean greatest height."""

DEFAULT_INNER_ROUND_RATIO = 0.5
"""Default radius of the circle rounding the meniscus's thin inner edge for butterfly hexahedra, as a fraction of each section's half-thickness."""

type MeniscusHexDesign = Literal["swept_quads", "butterfly"]
"""The solid a meniscus's hexahedra are made from: the lofted solid to sweep quadrilaterals through, or five butterfly blocks."""


DEFAULT_SLICE_SMOOTHING = 3.0
"""Default length scale, in physical units, over which a meniscus's sections are smoothed along its centerline."""


class MeniscusBrep(SurfaceBrep):
    """Settings for building the lateral and medial meniscus B-reps, with the defaults of each step."""

    spacing: float = Field(default=5.0, description="Arc-length distance between slices along the centerline, in physical units")
    points_per_slice: int = Field(default=32, description="Points on each slice contour")
    spline_order: int = Field(default=3, description="Polynomial degree of the B-spline geometry")
    cap: Literal["none", "planar", "smooth"] = Field(default="planar", description="How to close the ends; hex_blocks are always planar")
    cap_offset: OptionalFloat = Field(
        default=None, description="Apex offset of smooth caps in physical units. None is a quarter of the equivalent radius"
    )
    hex_blocks: bool = Field(default=False, description="Build a solid for hexahedral meshing, as hex_design says, with planar caps")
    inner_clip_height: OptionalFloat = Field(
        default=None,
        ge=0,
        description="Height in physical units at which to cut the sections' thin inner edge off straight, making the cut's top "
        + "and bottom feature edges, or None to use inner_clip_ratio",
    )
    inner_clip_ratio: OptionalFloat = Field(
        default=None,
        ge=0,
        description="Height at which to cut the sections' thin inner edge off straight, as a fraction of the mean of the sections' "
        + "greatest heights, measured across the direction from each section's centroid to its inner edge, so near its outer side. "
        + f"None is {DEFAULT_INNER_CLIP_RATIO} for swept_quads hex_blocks and 0, no cut, otherwise. Each cut is at most half its "
        + "section's greatest height",
    )
    inner_round_ratio: OptionalFloat = Field(
        default=None,
        ge=0,
        description="Radius of a circle rounding the sections' thin inner edge, tangent to the faces either side of it, as a fraction "
        + "of each section's half-thickness (its largest inscribed radius along the line from the edge through its centroid), "
        + f"smoothed along the meniscus. None is {DEFAULT_INNER_ROUND_RATIO} for butterfly hex_blocks and 0, a sharp edge, "
        + "otherwise. On the example and OKS menisci, 0.5 gave radii of about 1 mm and kept 97-99.8% of the volume; optimized "
        + "butterfly hexahedra's 1st-percentile scaled Jacobians rose from 0.61 to 0.65 on average and their minima stayed at 0.49, "
        + "and no 20-node hexahedra started inverted, against 4 elements. 0.75 kept 90-97%. Sections rounder than the circle keep "
        + "their shape. Not with a clipped inner edge",
    )
    groove_ratio: float = Field(
        default=DEFAULT_GROOVE_RATIO,
        ge=0,
        description="Depth, as a fraction of its width, up to which a concavity of a section is treated as noise and filled in to "
        + "the section's convex hull, partly filled up to twice that. The real menisci's grooves are at most 0.15 of their width "
        + "deep, at most 1.1 mm. 0 keeps every concavity",
    )
    slice_smoothing: float = Field(
        default=DEFAULT_SLICE_SMOOTHING,
        ge=0,
        description="Length scale in physical units over which to smooth the sections along the centerline, flattening the surface's "
        + "waviness from slice to slice, which roughens contact, while keeping ridges and thickness. Waves about 6 times as long are "
        + "halved and longer ones kept. 3 roughly halves the waviness of real menisci sliced every 5 mm, changing their mean thickness by at most 0.04 mm and "
        + "moving points by about 0.1 mm, up to 0.8 at the horns. 0 does not smooth",
    )
    hex_design: MeniscusHexDesign = Field(
        default="butterfly",
        description="With hex_blocks, which hexahedra the solid is for: butterfly, five blocks of structured hexahedra, whose regular "
        + "layout makes the more simulation-ready mesh, or swept_quads, the lofted solid, whose cross-section is meshed "
        + "with unstructured quadrilaterals swept along it. Swept quadrilaterals "
        + "optimized to higher scaled Jacobians and lower aspect ratios on the real menisci, with a quarter of the elements",
    )
    inner_block_scale: float = Field(
        default=DEFAULT_INNER_BLOCK_SCALE,
        gt=0,
        lt=1,
        description="Butterfly hex_blocks only: fraction of the way from each section's centroid to its outer corners at which the "
        + "inner block's corners lie; those toward the thin inner edge lie half of the rest of the way farther out. Smaller values shrink the inner block toward the centerline and lengthen the spokes from the "
        + "boundary to it; the inner block keeps the boundary arcs' divisions, so its elements shrink with it",
    )

    @model_validator(mode="after")
    def _check_clipping(self) -> Self:
        if self.inner_clip_height is not None and self.inner_clip_ratio is not None:
            raise ValueError("Give inner_clip_height or inner_clip_ratio, not both")
        clipped = bool(self.inner_clip_height) or bool(self.resolved_inner_clip_ratio)
        if clipped and not self.hex_blocks and self.cap == "smooth":
            raise ValueError("A clipped inner edge takes planar caps or none, not smooth ones")
        if clipped and self.inner_round_ratio:
            raise ValueError("Clip the inner edge or round it, not both")
        return self

    @property
    def resolved_inner_clip_ratio(self) -> float:
        """inner_clip_ratio, or its default: DEFAULT_INNER_CLIP_RATIO for swept_quads hex_blocks and 0 otherwise."""
        if self.inner_clip_ratio is not None:
            return self.inner_clip_ratio
        return DEFAULT_INNER_CLIP_RATIO if self.hex_blocks and self.hex_design == "swept_quads" and self.inner_clip_height is None else 0.0

    @property
    def resolved_inner_round_ratio(self) -> float:
        """inner_round_ratio, or its default: DEFAULT_INNER_ROUND_RATIO for butterfly hex_blocks with an unclipped inner edge and 0 otherwise."""
        if self.inner_round_ratio is not None:
            return self.inner_round_ratio
        clipped = bool(self.inner_clip_height) or bool(self.resolved_inner_clip_ratio)
        return DEFAULT_INNER_ROUND_RATIO if self.hex_blocks and self.hex_design == "butterfly" and not clipped else 0.0


DEFAULT_ARTICULAR_SMOOTHING = 1.0
"""Default length scale, in physical units, over which cartilage's articular sides are smoothed."""


class CartilageBrep(SurfaceBrep):
    """Settings for building the B-reps of the lateral and medial tibial and the patellar cartilage, with the defaults of each step.

    Each is a sheet over the plane normal to its thinnest direction, between
    its articular side and the side against its bone, within a smooth
    perimeter. Defaults left as None depend on hex_blocks. Either way the
    B-rep is one solid, which hexahedral meshing partitions itself.
    """

    side_cosine: float = Field(
        default=DEFAULT_SIDE_COSINE,
        gt=0,
        lt=1,
        description="Cosine between a surface normal and the direction away from the bone beyond which a point is on the articular "
        + "or bone side. Higher values cut off more of the steep rim between them",
    )
    perimeter_radius: OptionalFloat = Field(
        default=None,
        gt=0,
        description="Smallest radius of curvature of the perimeter and hole outlines, in physical units. None is "
        + f"{DEFAULT_PERIMETER_RADIUS_HEXAHEDRAL} for hex_blocks, enough for hexahedra to follow the real lateral tibial cartilage's "
        + f"notch, and {DEFAULT_PERIMETER_RADIUS_TETRAHEDRAL} otherwise",
    )
    perimeter_inset: float = Field(
        default=0.0, ge=0, description="How far inside the overlap of the two sides to put the perimeter, in physical units"
    )
    min_thickness: OptionalFloat = Field(
        default=None,
        gt=0,
        lt=1,
        description="Minimum thickness as a fraction of the mean; thinner regions are thickened by lowering the bone side. None is "
        + f"{DEFAULT_MIN_THICKNESS_HEXAHEDRAL} for hex_blocks and {DEFAULT_MIN_THICKNESS_TETRAHEDRAL} otherwise",
    )
    hole_thickness: float = Field(
        default=DEFAULT_HOLE_THICKNESS,
        ge=0,
        lt=1,
        description="Thickness as a fraction of the mean below which the sheet gets a hole, as do regions with no cartilage. "
        + "Ignored for hex_blocks, which are only thickened; 0 makes no holes",
    )
    articular_smoothing: float = Field(
        default=DEFAULT_ARTICULAR_SMOOTHING,
        ge=0,
        description="Length scale in physical units over which to smooth the articular side, flattening fine bumps, which roughen "
        + "contact, while keeping the mean thickness. Bumps about 6 times as wide are halved and wider ones kept. From 1.5 it "
        + "visibly flattened the real cartilage's own shape. 0 does not smooth",
    )
    hex_blocks: bool = Field(
        default=False,
        description="Build the solid for hexahedral meshing: the perimeter rounded more, thin regions thickened more, and no holes",
    )

    @model_validator(mode="after")
    def _check_thicknesses(self) -> Self:
        if not self.hex_blocks and self.hole_thickness >= self.resolved_min_thickness:
            raise ValueError(f"hole_thickness {self.hole_thickness} must be below min_thickness {self.resolved_min_thickness}")
        return self

    @property
    def resolved_perimeter_radius(self) -> float:
        """perimeter_radius, or its default for hex_blocks."""
        if self.perimeter_radius is not None:
            return self.perimeter_radius
        return DEFAULT_PERIMETER_RADIUS_HEXAHEDRAL if self.hex_blocks else DEFAULT_PERIMETER_RADIUS_TETRAHEDRAL

    @property
    def resolved_min_thickness(self) -> float:
        """min_thickness, or its default for hex_blocks."""
        if self.min_thickness is not None:
            return self.min_thickness
        return DEFAULT_MIN_THICKNESS_HEXAHEDRAL if self.hex_blocks else DEFAULT_MIN_THICKNESS_TETRAHEDRAL

    @property
    def resolved_hole_thickness(self) -> float:
        """hole_thickness, or 0 for hex_blocks."""
        return 0.0 if self.hex_blocks else self.hole_thickness


class FemoralCartilageBrep(CartilageBrep):
    """Settings for building the femoral cartilage's B-rep, with the defaults of each step.

    It is a sheet over the cylinder its bone side wraps, unrolled into a
    U-shaped domain, between its articular side and the side against the
    femur. Defaults left as None depend on hex_blocks, as for the other cartilage.
    """


class BoneBrep(SurfaceBrep):
    """Settings for building a bone's surface, with the defaults of each step: the femur, tibia, and patella each have a section.

    A bone's geometry is not a B-rep but its closed, triangulated surface,
    written as .stl: the isocontour of its label with cavities filled,
    smoothed, and decimated. gmsh
    reparametrizes it when meshing.
    """

    shaft_cut_fraction: float = Field(
        default=0.0,
        ge=0,
        lt=1,
        description="Fraction of the bone's length along each shaft the scan cuts off, such as the femur's and tibia's, to remove "
        + "from that end, cut square in the voxel map, making the mesh smaller. 0 keeps the shaft as scanned",
    )
    triangle_size: float = Field(
        default=DEFAULT_TRIANGLE_SIZE,
        gt=0,
        description="Edge length the surface's triangles are decimated to, in physical units. At 1 the real bones move at most 0.02",
    )
    output: str = Field(
        default=".stl", description="Suffix of each bone's surface file, appended to its name, such as _surface.stl for femur_surface.stl"
    )

    @model_validator(mode="after")
    def _check_output(self) -> Self:
        _check_suffix(self.output, SURFACE_SUFFIXES)
        return self


DEFAULT_CONTACT_SURFACE_DEVIATION = 0.03
"""Default distance, as a fraction of the local element size, hexahedra's surface nodes may move off menisci and cartilage when optimizing."""

DEFAULT_ROUGHNESS_WEIGHT = 100.0
"""Default weight of the roughness of the surface nodes' offsets when optimizing meniscus and cartilage hexahedra."""

DEFAULT_SHAPE_WEIGHT = 3.0
"""Default weight of the surface quadrilaterals' shape when optimizing meniscus and cartilage hexahedra."""


class StructureMesh(BaseConfig):
    """Settings shared by every structure for tetrahedral meshing and for optimizing hexahedral meshes."""

    # The section's hexahedral lengths, which min_scaled_jacobian's retries scale (scaled_sizes).
    _HEXAHEDRAL_SIZES: ClassVar[tuple[str, ...]] = ()

    min_size: OptionalFloat = Field(
        default=None,
        description="Smallest tetrahedron size in physical units. None is 1/20 of the shortest side of the B-rep's oriented bounding box, "
        + "but no more than max_size. 0 sets no limit",
    )
    max_size: OptionalFloat = Field(
        default=None,
        description="Largest tetrahedron size in physical units. None is 1/4 of the shortest side of the B-rep's oriented bounding box, "
        + "but no less than min_size",
    )
    min_scaled_jacobian: OptionalFloat = Field(
        default=None,
        gt=0,
        le=1,
        description="Hexahedra only: least scaled Jacobian every element must reach. If one falls below it, the structure is meshed "
        + "again with every length of its section scaled by 1.02, 0.98, 1.04, 0.96, 1.06, then 0.94, keeping the first mesh that "
        + "reaches it, or if none does the one with the highest least scaled Jacobian, with a warning either way. Paving leaves a "
        + "few poor elements at scattered sizes, which a change of a few percent avoids. None accepts any mesh. Tetrahedra ignore "
        + "it: their measure is the smallest dihedral angle",
    )
    elements_per_circle: int = Field(default=0, description="Tetrahedra per circle of surface curvature; 0 disables curvature sizing")
    algorithm_2d: Algorithm2D = Field(default=Algorithm2D.FRONTAL_DELAUNAY, description="gmsh surface algorithm for tetrahedral meshing")
    algorithm_3d: Algorithm3D = Field(default=Algorithm3D.DELAUNAY, description="gmsh volume algorithm for tetrahedral meshing")
    optimize: bool = Field(
        default=False, description="Move hexahedral mesh nodes to raise the elements' scaled Jacobians after meshing; ignored for tetrahedra"
    )
    laplacian_iterations: int = Field(default=DEFAULT_LAPLACIAN_ITERATIONS, ge=0, description="Smart Laplacian sweeps when optimizing")
    optimization_iterations: int = Field(
        default=DEFAULT_OPTIMIZATION_ITERATIONS,
        ge=0,
        description="Gradient steps minimizing the sum of 1 / scaled Jacobian when optimizing, and at most as many untangling inverted elements first",
    )
    surface_deviation: float = Field(
        default=DEFAULT_CONTACT_SURFACE_DEVIATION,
        ge=0,
        description="How far boundary nodes may move off the surface when optimizing, as a fraction of the local element size. "
        + "Menisci and cartilage are in contact, so it is small: at 0.1 real meshes' nodes moved up to 0.2 mm into their neighbors, "
        + "at 0.03 at most 0.09 mm, for minimum scaled Jacobians about 0.05 lower",
    )
    surface_travel: float = Field(
        default=DEFAULT_SURFACE_TRAVEL,
        ge=0,
        description="How far boundary nodes may slide along the surface when optimizing, as a fraction of the local element size",
    )
    feature_angle: float = Field(
        default=DEFAULT_FEATURE_ANGLE,
        gt=0,
        lt=180,
        description="Angle in degrees between boundary faces above which their shared edge is kept as a feature when optimizing",
    )
    preserve_volume: bool = Field(default=True, description="Keep the mesh's volume when optimizing by cancelling the net outward surface offset")
    aspect_weight: float = Field(
        default=0.0,
        ge=0,
        description="Weight of the elements' squared Frobenius aspect ratios against 1 / scaled Jacobian when optimizing. "
        + "0 optimizes the scaled Jacobian alone, which can stretch elements",
    )
    warp_weight: float = Field(
        default=0.0,
        ge=0,
        description="Weight, per boundary quadrilateral, of its warp out of plane against 1 / scaled Jacobian when optimizing. "
        + "0 leaves warped surface faces, which scaled Jacobians and aspect ratios do not measure, as they are",
    )
    roughness_weight: float = Field(
        default=DEFAULT_ROUGHNESS_WEIGHT,
        ge=0,
        description="Weight, per surface node, of the difference between its offset off the surface and its neighbors' against "
        + "1 / scaled Jacobian when optimizing, which spreads offsets smoothly rather than leaving dents; surface_deviation limits "
        + "their size. 0 lets each node move off on its own",
    )
    shape_weight: float = Field(
        default=DEFAULT_SHAPE_WEIGHT,
        ge=0,
        description="Weight, per boundary quadrilateral corner, of how far it is from a right angle between edges in their starting "
        + "proportions against 1 / scaled Jacobian when optimizing. Sliding along the surface lets the optimizer square up "
        + "elements by shearing and stretching the surface's quadrilaterals; this keeps them square and in proportion while the "
        + "grid slides. On the example and OKS menisci's butterfly hexahedra at 1 by 2 mm, 3 raised minimum scaled Jacobians "
        + "from 0.47 to 0.49 on average and 1st percentiles from 0.59 to 0.61, where surface_travel 0.1 lowered the mean scaled "
        + "Jacobian from 0.88 to 0.85; swept hexahedra's surface quadrilaterals, stretched to edge ratios of 14 at the 99th "
        + "percentile, kept 6, at minimum scaled Jacobians of 0.41 against 0.46. 0 leaves them free within surface_travel",
    )

    def scaled_sizes(self, factor: float) -> Self:
        """These settings with every hexahedral length that is set (such as element_size and perimeter_size) multiplied by factor."""
        return self.model_copy(update={name: getattr(self, name) * factor for name in self._HEXAHEDRAL_SIZES if getattr(self, name) is not None})


DEFAULT_MENISCUS_ASPECT_WEIGHT = 0.02
"""Default weight of the squared Frobenius aspect ratios when optimizing meniscus hexahedra."""

DEFAULT_MENISCUS_WARP_WEIGHT = 50.0
"""Default weight of the surface quadrilaterals' warp when optimizing meniscus hexahedra."""


class MeniscusMesh(StructureMesh):
    """Settings for meshing the lateral and medial meniscus B-reps, with the defaults of each meshing function.

    Hexahedral element types need B-reps with planar caps, which hex_blocks
    gives: a lofted solid is swept with unstructured quadrilaterals, and
    butterfly blocks are meshed with structured hexahedra (see hex_design).
    """

    _HEXAHEDRAL_SIZES: ClassVar[tuple[str, ...]] = ("transverse_size", "circumferential_size", "horn_size")

    transverse_size: float = Field(
        default=1.0,
        gt=0,
        description="Target edge length of the hexahedra across the meniscus, in physical units: the swept cross-section's "
        + "quadrilaterals at its largest section, smaller toward the horns, or for a butterfly, the edges of the longer of "
        + "each two opposite boundary arcs at the middle section, and the spokes. The shorter arc has as many edges, so they are much "
        + "smaller across the thin inner edge",
    )
    circumferential_size: float = Field(
        default=2.0, gt=0, description="Target edge length of the hexahedra along the meniscus, in physical units, through its sections' centroids"
    )
    radial_divisions: OptionalInt = Field(
        default=None,
        ge=1,
        description="Butterfly blocks only: hexahedra along each spoke, from the boundary to the inner block, or None to size them "
        + "by the spokes' length over transverse_size. The inner block's divisions always equal those of the boundary arcs facing it",
    )
    horn_size: OptionalFloat = Field(
        default=None,
        gt=0,
        description="Hexahedra only: target edge length along the meniscus at the horns' caps, in physical units, changing by "
        + "horn_gradient per unit of length from the nearer cap to circumferential_size. None keeps circumferential_size throughout",
    )
    horn_gradient: float = Field(
        default=DEFAULT_HORN_GRADIENT,
        gt=0,
        description="Change of the hexahedra's edge length along the meniscus per unit of length from a horn's cap, from horn_size "
        + "to circumferential_size; smaller makes a smoother transition over a longer stretch",
    )
    optimize: bool = Field(
        default=True,
        description="Move hexahedral mesh nodes to raise the elements' scaled Jacobians after meshing; ignored for tetrahedra. "
        + "Swept hexahedra can start inverted",
    )
    aspect_weight: float = Field(
        default=DEFAULT_MENISCUS_ASPECT_WEIGHT,
        ge=0,
        description="Weight of the elements' squared Frobenius aspect ratios against 1 / scaled Jacobian when optimizing. "
        + "0 optimizes the scaled Jacobian alone, which stretched the real menisci's elements near the horns to aspect ratios of 90",
    )
    warp_weight: float = Field(
        default=DEFAULT_MENISCUS_WARP_WEIGHT,
        ge=0,
        description="Weight, per boundary quadrilateral, of its warp out of plane against 1 / scaled Jacobian when optimizing. "
        + "Tuned for the default butterfly blocks: at 50 the real menisci's 99th percentile of surface warp fell from 20-33 "
        + "degrees to 17-23 at the same or higher minimum scaled Jacobians, the mean falling at most 0.025; from 100 the mean "
        + "falls faster. Swept hexahedra were tuned at 30. 0 leaves the surface crumpled where the sections change shape",
    )


DEFAULT_CARTILAGE_ASPECT_WEIGHT = 0.5
"""Default weight of the squared Frobenius aspect ratios when optimizing cartilage hexahedra."""

DEFAULT_CARTILAGE_ELEMENT_SIZE = 2.0
"""Default size of cartilage hexahedra along the sheet, in physical units."""


class CartilageMesh(StructureMesh):
    """Settings for meshing the B-reps of the lateral and medial tibial and the patellar cartilage.

    Hexahedra are a quadrilateral mesh of one side of the sheet, stacked
    elements_through deep along straight columns to the other side.
    """

    _HEXAHEDRAL_SIZES: ClassVar[tuple[str, ...]] = ("element_size", "perimeter_size")

    element_size: float = Field(
        default=DEFAULT_CARTILAGE_ELEMENT_SIZE, gt=0, description="Target size of the hexahedra along the sheet, in physical units"
    )
    elements_through: int = Field(default=3, ge=1, description="Hexahedra through the thickness")
    layer_fractions: OptionalFloatList = Field(
        default=None,
        description="Relative thicknesses of the hexahedra's layers through the cartilage, from the articular side to the bone "
        + "side, one per elements_through, scaled to sum to 1: [0.2, 0.3, 0.5] makes the articular layer thinnest. "
        + "None divides the thickness evenly",
    )
    perimeter_size: OptionalFloat = Field(
        default=None,
        gt=0,
        description="Hexahedra only: target edge length at the sheet's perimeter, in physical units, changing by perimeter_gradient "
        + "per unit of distance from it to element_size, to resolve the sharp edge where the articular side meets the wall. "
        + "frontal_delaunay grades the quadrilaterals' size in every direction. quasi_structured keeps its layout and its size "
        + "along the perimeter, and grades only the rows across it, on the articular side; a perimeter with a concave corner "
        + "falls back to a size field, with a warning. None keeps element_size throughout",
    )
    perimeter_gradient: float = Field(
        default=DEFAULT_PERIMETER_GRADIENT,
        gt=0,
        description="Change of the hexahedra's edge length along the sheet per unit of distance from its perimeter, from "
        + "perimeter_size to element_size; smaller makes a smoother transition over a wider band",
    )
    quad_algorithm: QuadAlgorithm = Field(
        default="quasi_structured",
        description="gmsh algorithm for the quadrilaterals on the sheet's side: quasi_structured aligns them with a cross field, "
        + "leaving few irregular nodes, but varies their size, down to 0.3 of element_size on the real patellar cartilage, and "
        + "takes longer; frontal_delaunay keeps their size closest to element_size and optimizes to slightly better metrics, "
        + "but leaves many irregular nodes",
    )
    save_partition: bool = Field(
        default=False,
        description="Also write the blocks the hexahedral mesh's irregular nodes partition the sheet into, one volume each, to "
        + "<output_directory>/<structure>_partition.brep. quasi_structured gives about 10 to 30 blocks; frontal_delaunay "
        + "gives hundreds, mostly single elements",
    )
    aspect_weight: float = Field(
        default=DEFAULT_CARTILAGE_ASPECT_WEIGHT,
        ge=0,
        description="Weight of the elements' squared Frobenius aspect ratios against 1 / scaled Jacobian when optimizing. "
        + "0 optimizes the scaled Jacobian alone, which can stretch elements",
    )

    @model_validator(mode="after")
    def _check_layer_fractions(self) -> Self:
        if self.layer_fractions is not None:
            if len(self.layer_fractions) != self.elements_through:
                raise ValueError(f"layer_fractions needs {self.elements_through} values, one per elements_through, got {len(self.layer_fractions)}")
            if not all(fraction > 0 for fraction in self.layer_fractions):
                raise ValueError(f"layer_fractions must be positive, got {self.layer_fractions}")
        return self


class FemoralCartilageMesh(CartilageMesh):
    """Settings for meshing the femoral cartilage's B-rep.

    Hexahedra are made as for the other cartilage, and tetrahedra default to element_size.
    """

    max_size: OptionalFloat = Field(
        default=None,
        description="Largest tetrahedron size in physical units. None is element_size: the default from the oriented bounding box, "
        + "which the wrapped cartilage makes about 30 mm across, gave nearly flat tetrahedra",
    )

    @property
    def resolved_max_size(self) -> float:
        """max_size, or element_size."""
        return self.max_size if self.max_size is not None else self.element_size


class OverclosureBrep(BaseConfig):
    """Settings for removing overclosure: moving built structures apart where their geometry overlaps.

    After every structure is built, each is moved out of the structures that
    rank above it in priority. Cartilage is thin, so it ranks above every
    meniscus and bone and never moves for them. Where two cartilages overlap,
    both articular sides are lowered toward their bones, each by its share
    of the two local thicknesses, whatever their order. A meniscus moves its
    contour points out within their slice planes, smoothly, and is lofted
    again, keeping its caps and hexahedral blocks; a bone moves its surface's
    vertices.
    """

    enabled: bool = Field(default=False, description="Move overlapping structures apart after building them all")
    clearance: float = Field(default=0.0, ge=0, description="Gap left between structures moved apart, in physical units. 0 leaves them touching")
    smoothing_length: float = Field(
        default=DEFAULT_OVERCLOSURE_SMOOTHING,
        ge=0,
        description="Length scale in physical units over which a meniscus's moves fade around where it overlapped, so its surface is not "
        + "dented there. Overlapping cartilages are lowered over a third of it. 0 moves only the points that overlap",
    )
    priority: StructureList = Field(
        default_factory=lambda: list(DEFAULT_OVERCLOSURE_PRIORITY),
        description="Every structure, from the one kept in place first to the one moved first, as JSON such as "
        + '["femoral_cartilage", ..., "patella"]. Each is moved out of those before it. Cartilage must come before every other structure',
    )

    @model_validator(mode="after")
    def _check_priority(self) -> Self:
        if sorted(self.priority) != sorted(STRUCTURES):
            raise ValueError(f"priority must name every structure once: {list(STRUCTURES)}; got {self.priority}")
        if max(self.priority.index(cartilage) for cartilage in CARTILAGE_STRUCTURES) >= len(CARTILAGE_STRUCTURES):
            raise ValueError(f"Cartilage is never moved for a meniscus or bone, so it must come first in priority; got {self.priority}")
        return self


class LabelMapBrep(_StructureSections):
    """Settings for building a B-rep of every structure in a segmented LabelMap.

    The segmentation is either one multilabel LabelMap, label_map, with labels
    naming its values, or several single-label LabelMaps, label_maps, that are
    assembled onto one grid. Give one or the other. Each structure named in
    labels or label_maps is built by its own pipeline, with the settings of
    its section such as meniscus, or its own such as lateral_meniscus, and
    written to <output_directory>/<structure><output>. Bones, including those named only
    to orient their cartilage, are written as surfaces with their own section's output, such as femur.output, instead.
    """

    label_map: OptionalPath = Field(default=None, description="Multilabel LabelMap to read: .nii, .nrrd, or .mhd")
    labels: LabelValues = Field(
        default=None,
        description='Label value of each structure in label_map by name, as JSON such as {"tibia": 1, "medial_tibial_cartilage": 2}',
    )
    label_maps: StructurePaths = _label_maps_field("Single-label LabelMaps to assemble instead of label_map")
    interpolator: Interpolator = _interpolator_field()
    padding: int = _padding_field()
    assembled_label_map: OptionalPath = Field(
        default=None,
        description="Where to write the multilabel LabelMap assembled from label_maps, with its labels in <stem>_labels.json beside it. "
        + "None does not write it",
    )
    output: str = Field(
        default=".brep", description="Suffix of each B-rep file, appended to its structure's name, such as _hex.brep for lateral_meniscus_hex.brep"
    )
    output_directory: Path = _output_directory_field()
    meniscus: MeniscusBrep = Field(
        default_factory=MeniscusBrep, description="Settings for the lateral and medial menisci, but one with its own section"
    )
    cartilage: CartilageBrep = Field(
        default_factory=CartilageBrep,
        description="Settings for the lateral and medial tibial and the patellar cartilage, but one with its own section",
    )
    lateral_meniscus: MeniscusBrep | None = _own_section_field("lateral_meniscus")
    medial_meniscus: MeniscusBrep | None = _own_section_field("medial_meniscus")
    lateral_tibial_cartilage: CartilageBrep | None = _own_section_field("lateral_tibial_cartilage")
    medial_tibial_cartilage: CartilageBrep | None = _own_section_field("medial_tibial_cartilage")
    patellar_cartilage: CartilageBrep | None = _own_section_field("patellar_cartilage")
    femoral_cartilage: FemoralCartilageBrep = Field(default_factory=FemoralCartilageBrep, description="Settings for the femoral cartilage")
    femur: BoneBrep = Field(default_factory=BoneBrep, description="Settings for the femur, whose output is a surface")
    tibia: BoneBrep = Field(default_factory=BoneBrep, description="Settings for the tibia, whose output is a surface")
    patella: BoneBrep = Field(default_factory=BoneBrep, description="Settings for the patella, whose output is a surface")
    overclosure: OverclosureBrep = Field(
        default_factory=OverclosureBrep, description="Settings for moving overlapping structures apart after they are all built"
    )

    @model_validator(mode="after")
    def _check_sources(self) -> Self:
        if self.label_map is not None and self.label_maps is not None:
            raise ValueError("Give label_map or label_maps, not both")
        if self.labels is not None and self.label_maps is not None:
            raise ValueError("labels names the values in label_map; label_maps are named by their keys")
        if self.label_map is not None and self.labels is None:
            raise ValueError("Give labels naming the structures in label_map")
        if self.assembled_label_map is not None and self.label_maps is None:
            raise ValueError("assembled_label_map is written only when assembling label_maps")
        structures = self.structures
        for structure in structures:
            bone = BONES.get(structure)
            if bone is not None and bone not in structures:
                raise ValueError(f"{structure} needs its bone, {bone}, in the segmentation; got {list(structures)}")
        _check_suffix(self.output, BREP_SUFFIXES)
        return self

    @property
    def structures(self) -> tuple[Structure, ...]:
        """The structures named in labels or label_maps, in order, or none if neither is given."""
        if self.labels is not None:
            return tuple(self.labels)
        return tuple(self.label_maps) if self.label_maps is not None else ()

    def output_path(self, structure: Structure) -> Path:
        """The B-rep file to write for structure, or the surface file for a bone."""
        return self.output_directory / f"{structure}{self.bone(structure).output if structure in BONE_STRUCTURES else self.output}"

    def bone(self, structure: Structure) -> BoneBrep:
        """The settings of a bone: femur, tibia, or patella."""
        return _bone_section(self, structure, BoneBrep)


class BoneMesh(BaseConfig):
    """Settings for meshing a bone's surface, which gmsh reparametrizes: the femur, tibia, and patella each have a section.

    Bones are meshed on their surface with triangles or quadrilaterals, or
    through their volume with tetrahedra, by their own element_type; the
    mesh's element_type does not apply to them. Bones are not meshed with hexahedra.
    """

    element_type: BoneElementType = Field(
        default="tri3",
        description="Element shape and node count: tri3 or tri6 triangles or quad4, quad8, or quad9 quadrilaterals on the surface, "
        + "or tet4 or tet10 tetrahedra through the volume",
    )
    element_size: float = Field(
        default=DEFAULT_BONE_ELEMENT_SIZE,
        gt=0,
        description="Target edge length of surface elements, in physical units; tetrahedra use the cortical sizes",
    )
    cortical_element_size: float = Field(
        default=DEFAULT_CORTICAL_ELEMENT_SIZE,
        gt=0,
        description="Edge length of tetrahedra within cortical_distance of the surface, the surface's triangles included, in physical units",
    )
    cortical_distance: float = Field(
        default=DEFAULT_CORTICAL_DISTANCE, ge=0, description="Depth below the surface of the shell of cortical_element_size tetrahedra"
    )
    cancellous_grad: float = Field(
        default=DEFAULT_CANCELLOUS_GRAD,
        gt=0,
        description="Growth of the tetrahedra's edge length per unit of depth beyond cortical_distance, up to max_size; "
        + "smaller makes a smoother transition",
    )
    max_size: float = Field(default=DEFAULT_BONE_MAX_SIZE, gt=0, description="Largest edge length of tetrahedra, deep in the cancellous bone")
    algorithm_2d: Algorithm2D = Field(default=Algorithm2D.FRONTAL_DELAUNAY, description="gmsh surface algorithm for triangles")
    algorithm_3d: Algorithm3D = Field(default=Algorithm3D.DELAUNAY, description="gmsh volume algorithm for tetrahedra")

    @model_validator(mode="after")
    def _check_sizes(self) -> Self:
        if self.max_size < self.cortical_element_size:
            raise ValueError(f"max_size {self.max_size} must be at least cortical_element_size {self.cortical_element_size}")
        return self

    @property
    def element_shape(self) -> Literal["triangle", "quadrilateral", "tetrahedral"]:
        """The shape of element_type."""
        return BONE_ELEMENT_TYPES[self.element_type][0]

    @property
    def element_order(self) -> int:
        """The polynomial order of element_type."""
        return BONE_ELEMENT_TYPES[self.element_type][1]

    @property
    def second_order_incomplete(self) -> bool:
        """Whether element_type omits the middle node of second-order quadrilaterals."""
        return BONE_ELEMENT_TYPES[self.element_type][2]


# Each bone element type's shape, polynomial order, and whether second-order quadrilaterals omit their middle node.
BONE_ELEMENT_TYPES: dict[BoneElementType, tuple[Literal["triangle", "quadrilateral", "tetrahedral"], int, bool]] = {
    "tri3": ("triangle", 1, False),
    "tri6": ("triangle", 2, False),
    "quad4": ("quadrilateral", 1, False),
    "quad8": ("quadrilateral", 2, True),
    "quad9": ("quadrilateral", 2, False),
    "tet4": ("tetrahedral", 1, False),
    "tet10": ("tetrahedral", 2, False),
}


# Each element type's shape, polynomial order, and whether high-order elements omit face and interior nodes.
ELEMENT_TYPES: dict[ElementType, tuple[Literal["tetrahedral", "hexahedral"], int, bool]] = {
    "hex8": ("hexahedral", 1, False),
    "hex20": ("hexahedral", 2, True),
    "hex27": ("hexahedral", 2, False),
    "tet4": ("tetrahedral", 1, False),
    "tet10": ("tetrahedral", 2, False),
}


class BrepMesh(_StructureSections):
    """Settings for meshing the B-rep of each structure.

    Each structure in breps is meshed by its own pipeline, with the settings
    of its section such as meniscus, or its own such as lateral_meniscus, and written to
    <output_directory>/<structure><output>. Bones are meshed from their
    surfaces with their own section's element_type, such as femur.element_type.
    Every other structure takes element_type unless element_types gives it
    its own, and the element_shape, element_order, and
    second_order_incomplete properties describe element_type itself; use
    for_structure for a structure's settings.
    """

    breps: StructurePaths = Field(
        default=None,
        description="B-rep file of each structure to mesh, or .stl surface of each bone, by structure name, as JSON such as "
        + '{"medial_meniscus": "medial_meniscus.brep", "tibia": "tibia.stl"}',
    )
    element_type: ElementType = Field(
        default="tet4",
        description="Element shape and node count: hex8, hex20, or hex27 hexahedra, or tet4 or tet10 tetrahedra, for every structure "
        + "element_types does not name. Bones use their own, such as femur.element_type",
    )
    element_types: StructureElementTypes = Field(
        default=None,
        description="Element type of individual structures in place of element_type, by structure name, as JSON such as "
        + '{"medial_meniscus": "hex8", "patellar_cartilage": "tet10"}. Bones are set in their own sections, such as femur.element_type',
    )
    output: str = Field(
        default="_{element_type}.msh",
        description="Suffix of each mesh file, appended to its structure's name, where {element_type} is replaced by the element type, "
        + "a bone's own for bones. .vtu and .vtkhdf hold the mesh's node and element sets; gmsh infers other formats from the extension",
    )
    output_directory: Path = _output_directory_field()
    assembled_mesh: OptionalPath = Field(
        default=None,
        description="Where to also write every structure's mesh as one, with nodes, elements, and sets numbered on through the "
        + "structures and sets named <structure>_<set>: .vtu for one grid, or .vtkhdf for a multiblock of the structures. None does not",
    )
    meniscus: MeniscusMesh = Field(
        default_factory=MeniscusMesh, description="Settings for the lateral and medial menisci, but one with its own section"
    )
    cartilage: CartilageMesh = Field(
        default_factory=CartilageMesh,
        description="Settings for the lateral and medial tibial and the patellar cartilage, but one with its own section",
    )
    lateral_meniscus: MeniscusMesh | None = _own_section_field("lateral_meniscus")
    medial_meniscus: MeniscusMesh | None = _own_section_field("medial_meniscus")
    lateral_tibial_cartilage: CartilageMesh | None = _own_section_field("lateral_tibial_cartilage")
    medial_tibial_cartilage: CartilageMesh | None = _own_section_field("medial_tibial_cartilage")
    patellar_cartilage: CartilageMesh | None = _own_section_field("patellar_cartilage")
    femoral_cartilage: FemoralCartilageMesh = Field(default_factory=FemoralCartilageMesh, description="Settings for the femoral cartilage")
    femur: BoneMesh = Field(default_factory=BoneMesh, description="Settings for the femur")
    tibia: BoneMesh = Field(default_factory=BoneMesh, description="Settings for the tibia")
    patella: BoneMesh = Field(default_factory=BoneMesh, description="Settings for the patella")

    @model_validator(mode="after")
    def _check_mesh(self) -> Self:
        try:
            suffix = self.output_suffix
        except (KeyError, IndexError, ValueError) as error:
            raise ValueError(f"The output suffix may hold only the {{element_type}} placeholder, got {self.output!r}") from error
        _check_suffix(suffix)
        if self.assembled_mesh is not None and self.assembled_mesh.suffix.lower() not in MESH_SET_SUFFIXES:
            raise ValueError(f"assembled_mesh needs extension {' or '.join(sorted(MESH_SET_SUFFIXES))}, got {self.assembled_mesh.name!r}")
        if bones := sorted(set(self.element_types or {}) & set(BONE_STRUCTURES)):
            raise ValueError(f"Bones take their own section's element_type, such as femur.element_type, not element_types: {bones}")
        # Each sheet section's structures: those that take it, and a structure with its own section alone.
        sheets: dict[str, list[Structure]] = {}
        for structure in BONES:
            name = structure if structure in self.own_sections() else STRUCTURE_SECTIONS[structure]
            sheets.setdefault(name, []).append(structure)
        for name, structures in sheets.items():
            section = getattr(self, name)
            hexahedral = any(ELEMENT_TYPES[self.structure_element_type(structure)][0] == "hexahedral" for structure in structures)
            if isinstance(section, CartilageMesh) and section.save_partition and not hexahedral:
                raise ValueError(f"{name}.save_partition applies only to hexahedral meshes")
        return self

    def structure_element_type(self, structure: Structure) -> ElementType:
        """The element type of a structure other than a bone: its entry in element_types, or element_type."""
        return (self.element_types or {}).get(structure, self.element_type)

    def for_structure(self, structure: Structure) -> Self:
        """These settings with element_type set to the structure's own, so element_shape and the other properties describe it."""
        element_type = self.structure_element_type(structure)
        return self if element_type == self.element_type else self.model_copy(update={"element_type": element_type})

    @property
    def element_shape(self) -> Literal["tetrahedral", "hexahedral"]:
        """The shape of element_type."""
        return ELEMENT_TYPES[self.element_type][0]

    @property
    def element_order(self) -> int:
        """The polynomial order of element_type."""
        return ELEMENT_TYPES[self.element_type][1]

    @property
    def second_order_incomplete(self) -> bool:
        """Whether element_type omits face and interior nodes."""
        return ELEMENT_TYPES[self.element_type][2]

    @property
    def output_suffix(self) -> str:
        """output with its {element_type} placeholder replaced."""
        return self.output.format(element_type=self.element_type)

    def output_path(self, structure: Structure) -> Path:
        """The mesh file to write for structure, named with its own element type, a bone's from its section."""
        element_type = self.bone(structure).element_type if structure in BONE_STRUCTURES else self.structure_element_type(structure)
        suffix = self.output.format(element_type=element_type)
        return self.output_directory / f"{structure}{suffix}"

    def bone(self, structure: Structure) -> BoneMesh:
        """The settings of a bone: femur, tibia, or patella."""
        return _bone_section(self, structure, BoneMesh)

    def partition_path(self, structure: Structure) -> Path:
        """The B-rep of a sheet's hexahedral partition to write for structure, with save_partition."""
        return self.output_directory / f"{structure}_partition.brep"


def _bone_section[Section: BaseConfig](config: BaseConfig, structure: Structure, kind: type[Section]) -> Section:
    if structure not in BONE_STRUCTURES:
        raise ValueError(f"{structure} is not a bone; bones are {list(BONE_STRUCTURES)}")
    section = getattr(config, structure)
    assert isinstance(section, kind)
    return section
