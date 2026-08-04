"""Regression tests for the actuator registry.

The XL330 profile must keep reproducing the constants the paper's hands were
fabricated with. If one of these fails, a design generated today no longer
matches a design generated before motors were configurable.
"""

import numpy as np
import pytest

from design_gen import treemesh_gen as tg
from script import motors


# Values hardcoded in ktree_rotbnt_offsetfix.py and treemesh_gen.joint_params()
# before script/motors.py existed.
LEGACY_BOUNDS = {
    "link_width": 0.01,
    "min_link_length": 0.025,
    "min_mimic_link_length": 0.02,
    "max_link_length": 0.15,
}

LEGACY_JOINT_PARAMS = {
    "thickness": 0.004,
    "shaft_radius": 0.003,
    "clearance": 0.00025,
    "wall": 0.002,
    "ring_len": 0.005,
    "shaft_len": 0.010,
    "link_parent_gap": 0.001,
    "link_child_gap": 0.000,
}


def test_xl330_bounds_match_legacy_constants():
    spec = motors.get_motor("xl330")
    for name, expected in LEGACY_BOUNDS.items():
        assert getattr(spec, name) == expected, name


def test_xl330_joint_params_match_legacy():
    assert tg.joint_params("xl330") == LEGACY_JOINT_PARAMS


def test_default_motor_is_xl330():
    """No --motor must behave exactly as the code did before."""
    assert motors.get_motor(None).name == "xl330"
    assert tg.joint_params() == LEGACY_JOINT_PARAMS


def test_module_constants_track_the_default_profile():
    from script import ktree_rotbnt_offsetfix as k

    spec = motors.get_motor(None)
    assert k.LINK_WIDTH == spec.link_width
    assert k.MIN_LINK_LENGTH == spec.min_link_length
    assert k.MIN_MIMIC_LINK_LENGTH == spec.min_mimic_link_length
    assert k.MAX_LINK_LENGTH == spec.max_link_length
    # Kinematic, not actuator-dependent.
    assert k.MIN_JOINT_ANGLE == 0.3


def test_sts3215_published_dimensions():
    spec = motors.get_motor("sts3215")
    assert spec.body_length == pytest.approx(0.0452)
    assert spec.body_width == pytest.approx(0.0247)
    assert spec.body_height == pytest.approx(0.0350)
    assert spec.mass_kg == pytest.approx(0.055)
    assert spec.horn_spline_teeth == 25
    assert spec.bus.protocol == motors.PROTOCOL_FEETECH_STS
    assert spec.bus.resolution == 4096
    assert spec.bus.default_baudrate == 1_000_000
    assert spec.bus.model_number == 777


def test_sts3215_is_larger_than_xl330_everywhere_it_matters():
    """The whole point of the profile: a bigger servo needs more room."""
    xl = motors.get_motor("xl330")
    sts = motors.get_motor("sts3215")

    assert sts.link_width > xl.link_width
    assert sts.min_link_length > xl.min_link_length
    assert sts.min_mimic_link_length > xl.min_mimic_link_length
    assert sts.joint_mesh.thickness > xl.joint_mesh.thickness
    # Overall hand size is a design choice, not a motor property.
    assert sts.max_link_length == xl.max_link_length
    # Printer tolerance likewise.
    assert sts.joint_mesh.clearance == xl.joint_mesh.clearance


def test_sts3215_shaft_radius_matches_its_spline():
    spec = motors.get_motor("sts3215")
    assert spec.joint_mesh.shaft_radius == pytest.approx(spec.horn_outer_diameter / 2)


def test_counts_per_rad():
    spec = motors.get_motor("sts3215")
    assert spec.counts_per_rad == pytest.approx(4096 / (2 * np.pi))


@pytest.mark.parametrize("alias", ["sts3215", "STS3215", "sts-3215", "sts_3215"])
def test_lookup_is_forgiving_about_formatting(alias):
    assert motors.get_motor(alias).name == "sts3215"


def test_unknown_motor_names_the_alternatives():
    with pytest.raises(KeyError, match="sts3215"):
        motors.get_motor("nonexistent-servo")
