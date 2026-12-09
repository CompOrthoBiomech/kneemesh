"""Synthetic LabelMaps of simplified knee structures, for tests and tutorials.

Each shape is analytic, so its true size and form are known, and small
enough to build and mesh in seconds. Physical units are mm.
"""

import math

import numpy as np
import SimpleITK as sitk

from kneemesh.segmentation import Segmentation

INNER_RADIUS = 10.0
"""Inner radius of the meniscus's triangular cross section."""
OUTER_RADIUS = 20.0
"""Outer radius of the meniscus's triangular cross section."""
HEIGHT = 8.0
"""Height of the meniscus's cross section at its outer radius."""
SWEEP_DEGREES = 270.0
"""Angle the meniscus's cross section sweeps about the z axis."""

BONE_RADIUS = 40.0
"""Radius of the tibial cartilage's spherical bone."""
CARTILAGE_THICKNESS = 3.0
"""Thickness of the tibial cartilage at its center."""
CARTILAGE_SEMI_AXES = (15.0, 10.0)
"""Semi-axes in x and y of the tibial cartilage's elliptical outline."""
THIN_CENTER = (-6.0, 0.0)
"""Center in x and y of the tibial cartilage's thin dip."""
DEFECT_CENTER = (6.0, 0.0)
"""Center in x and y of the tibial cartilage's optional defect."""
DEFECT_RADIUS = 2.5
"""Radius of the tibial cartilage's optional defect."""

SHAFT_RADIUS = 6.0
"""Radius of the bone's shaft."""
SHAFT_LENGTH = 25.0
"""Length of the bone's shaft from the image's edge to its hemispherical end."""
CAVITY_RADIUS = 2.0
"""Radius of the bone's internal cavity."""

FEMUR_RADIUS = 20.0
"""Radius of the femoral cartilage's cylindrical femur."""
FEMORAL_THICKNESS = 2.0
"""Thickness of the femoral cartilage's shell."""
TROCHLEA_DEGREES = 68.0
"""Angle the trochlea spans about the femur's axis."""
CONDYLE_DEGREES = 136.0
"""Angle the condyles span beyond the trochlea."""
NOTCH_HALF_WIDTH = 6.0
"""Half the width of the notch between the condyles."""
FEMORAL_HALF_WIDTH = 18.0
"""Half the femoral cartilage's width along the femur's axis."""


def _grid(origin: tuple[float, float, float], size: tuple[int, int, int], spacing: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Broadcastable z, y, x voxel center coordinates of a grid, in numpy's (z, y, x) order."""
    z, y, x = (
        origin[axis] + spacing * np.arange(size[axis])[shape]
        for axis, shape in ((2, np.s_[:, None, None]), (1, np.s_[None, :, None]), (0, np.s_[None, None, :]))
    )
    return z, y, x


def _image(values: np.ndarray, origin: tuple[float, float, float], spacing: float) -> sitk.Image:
    image = sitk.GetImageFromArray(values.astype(np.uint8))
    image.SetSpacing((spacing,) * 3)
    image.SetOrigin(origin)
    return image


def meniscus_label(center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> sitk.Image:
    """An approximate meniscus as a sitkUInt8 LabelMap with label 1.

    A triangular (r, z) cross section, with vertices (INNER_RADIUS, -HEIGHT / 2),
    (OUTER_RADIUS, -HEIGHT / 2), and (OUTER_RADIUS, HEIGHT / 2), swept
    SWEEP_DEGREES about the z axis through center, which is the image's center.
    The sweep is centered on +x, leaving the gap facing -x. Its thin edge
    faces inward, as a meniscus's does.

    Args:
        center: Physical point the cross section sweeps about.
    """
    spacing = (0.5, 0.5, 1.0)
    origin = (center[0] - 25.0, center[1] - 25.0, center[2] - 8.0)
    z, y, x = (
        origin[axis] + spacing[axis] * np.arange(count)[shape] - center[axis]
        for axis, count, shape in ((2, 17, np.s_[:, None, None]), (1, 101, np.s_[None, :, None]), (0, 101, np.s_[None, None, :]))
    )
    radius = np.sqrt(x**2 + y**2)
    angle = np.abs(np.arctan2(y, x))
    height_above_base = z + HEIGHT / 2
    rim_fraction = (radius - INNER_RADIUS) / (OUTER_RADIUS - INNER_RADIUS)
    cross_section = (radius <= OUTER_RADIUS) & (height_above_base >= 0.0) & (height_above_base <= HEIGHT * rim_fraction)
    image = sitk.GetImageFromArray((cross_section & (angle <= math.radians(SWEEP_DEGREES / 2))).astype(np.uint8))
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    return image


def tibial_cartilage(defect: bool = False) -> Segmentation:
    """A tibial cartilage cap (lateral_tibial_cartilage, value 2) on a spherical bone (tibia, value 1).

    The bone is a sphere of radius BONE_RADIUS whose top touches z = 0. The
    cartilage lies on it, over an ellipse with CARTILAGE_SEMI_AXES in x and
    y, with a thickness of CARTILAGE_THICKNESS at its center tapering to 0 at
    its rim like an ellipsoid's. A Gaussian dip of sigma 2.5 mm around
    THIN_CENTER thins it to 15% there.

    Args:
        defect: Leave a cylinder of DEFECT_RADIUS around DEFECT_CENTER without cartilage.
    """
    spacing, origin, size = 0.5, (-18.75, -13.75, -6.0), (76, 56, 22)
    z, y, x = _grid(origin, size, spacing)
    radius = np.sqrt(x**2 + y**2 + (z + BONE_RADIUS) ** 2)
    semi_x, semi_y = CARTILAGE_SEMI_AXES
    taper = np.sqrt(np.clip(1 - (x / semi_x) ** 2 - (y / semi_y) ** 2, 0, None))
    dip = 1 - 0.85 * np.exp(-((x - THIN_CENTER[0]) ** 2 + (y - THIN_CENTER[1]) ** 2) / (2 * 2.5**2))
    cartilage = (radius >= BONE_RADIUS) & (radius <= BONE_RADIUS + CARTILAGE_THICKNESS * taper * dip)
    if defect:
        cartilage &= (x - DEFECT_CENTER[0]) ** 2 + (y - DEFECT_CENTER[1]) ** 2 > DEFECT_RADIUS**2
    image = _image(np.where(cartilage, 2, np.where(radius < BONE_RADIUS, 1, 0)), origin, spacing)
    return Segmentation(image, {"tibia": 1, "lateral_tibial_cartilage": 2})


def femoral_cartilage() -> Segmentation:
    """A femoral cartilage (femoral_cartilage, value 2) on a cylindrical femur (femur, value 1).

    The femur is a cylinder of radius FEMUR_RADIUS along x. The cartilage is
    a shell FEMORAL_THICKNESS thick on it: a trochlea over TROCHLEA_DEGREES
    from the +y axis toward +z across abs(x) <= FEMORAL_HALF_WIDTH, continued
    by two condyles over a further CONDYLE_DEGREES where NOTCH_HALF_WIDTH <=
    abs(x) <= FEMORAL_HALF_WIDTH, so unrolled it is a U around the notch.
    """
    spacing, origin, size = 0.5, (-22.0, -24.0, -24.0), (89, 97, 97)
    z, y, x = _grid(origin, size, spacing)
    radius = np.sqrt(y**2 + z**2)
    angle = np.degrees(np.arctan2(z, y)) % 360
    across = np.abs(x)
    trochlea = (angle <= TROCHLEA_DEGREES) & (across <= FEMORAL_HALF_WIDTH)
    condyles = (
        (angle > TROCHLEA_DEGREES) & (angle <= TROCHLEA_DEGREES + CONDYLE_DEGREES) & (across >= NOTCH_HALF_WIDTH) & (across <= FEMORAL_HALF_WIDTH)
    )
    cartilage = (radius >= FEMUR_RADIUS) & (radius <= FEMUR_RADIUS + FEMORAL_THICKNESS) & (trochlea | condyles)
    bone = (radius < FEMUR_RADIUS) & (across <= FEMORAL_HALF_WIDTH + 4.0)
    image = _image(np.where(cartilage, 2, np.where(bone, 1, 0)), origin, spacing)
    return Segmentation(image, {"femur": 1, "femoral_cartilage": 2})


def bone_label() -> sitk.Image:
    """A bone (label 1): a shaft of radius SHAFT_RADIUS along x, cut off by the image at x = 0.

    The shaft runs SHAFT_LENGTH from the image's edge to a hemispherical end,
    and holds a spherical cavity of radius CAVITY_RADIUS at its middle.
    """
    spacing, origin, size = 0.5, (0.25, -8.75, -8.75), (66, 36, 36)
    z, y, x = _grid(origin, size, spacing)
    radial = y**2 + z**2
    shaft = (radial <= SHAFT_RADIUS**2) & (x <= SHAFT_LENGTH)
    end = radial + (x - SHAFT_LENGTH) ** 2 <= SHAFT_RADIUS**2
    cavity = radial + (x - SHAFT_LENGTH / 2) ** 2 <= CAVITY_RADIUS**2
    return _image((shaft | end) & ~cavity, origin, spacing)
