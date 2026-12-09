import numpy as np
import SimpleITK as sitk

from kneemesh import synthetic


def test_meniscus_label_moves_with_its_center():
    moved = synthetic.meniscus_label(center=(1.0, -2.0, 8.0))
    original = synthetic.meniscus_label()

    assert np.array_equal(sitk.GetArrayFromImage(moved), sitk.GetArrayFromImage(original))
    assert np.allclose(np.subtract(moved.GetOrigin(), original.GetOrigin()), (1.0, -2.0, 8.0))


def test_segmentations_name_their_structures():
    assert synthetic.tibial_cartilage().labels == {"tibia": 1, "lateral_tibial_cartilage": 2}
    assert synthetic.femoral_cartilage().labels == {"femur": 1, "femoral_cartilage": 2}


def test_defect_removes_cartilage_only_within_its_radius():
    whole, defect = (sitk.GetArrayFromImage(synthetic.tibial_cartilage(defect).image) for defect in (False, True))
    removed = (whole == 2) & (defect != 2)
    voxel = 0.5**3
    # Up to the full 3 mm thickness of a cylinder of the defect's radius.
    assert 0 < removed.sum() * voxel < np.pi * synthetic.DEFECT_RADIUS**2 * synthetic.CARTILAGE_THICKNESS
