"""Tests for mapping an optimized design onto physical servos."""

import json
import math

import numpy as np
import pytest

from hand_control import feetech
from hand_control.hand import (
    HandConfig,
    HandController,
    JointCalibration,
    actuated_joint_indices,
    default_config,
    load_design,
)
from script.motors import get_motor
from tests.test_feetech import FakeSerial


# --------------------------------------------------------------------------
# Which joints get a servo
# --------------------------------------------------------------------------

def test_fully_actuated_design_actuates_every_joint():
    assert actuated_joint_indices([1, 2, 2], None) == [0, 1, 2, 3, 4]


def test_mimic_joints_are_excluded():
    """mimic_arr indexes joints 1.. -- a set bit means linkage-driven."""
    # joints 2 and 4 mimic their parents
    assert actuated_joint_indices([1, 2, 2], [0, 1, 0, 1]) == [0, 1, 3]


def test_joint_zero_is_always_actuated():
    assert actuated_joint_indices([1, 2, 2], [1, 1, 1, 1]) == [0]


def test_mismatched_mimic_array_is_rejected():
    with pytest.raises(ValueError, match="expected 4"):
        actuated_joint_indices([1, 2, 2], [0, 1])


# --------------------------------------------------------------------------
# Angle <-> encoder counts
# --------------------------------------------------------------------------

CPR = get_motor("sts3215").counts_per_rad  # 4096 / 2pi


def test_zero_angle_maps_to_home():
    cal = JointCalibration(joint_index=0, servo_id=1, home_counts=2048)
    assert cal.to_counts(0.0, CPR) == 2048


def test_quarter_turn_is_a_quarter_of_the_encoder_range():
    cal = JointCalibration(joint_index=0, servo_id=1, home_counts=2048)
    assert cal.to_counts(math.pi / 2, CPR) == 2048 + 1024


def test_direction_mirrors_the_mapping():
    fwd = JointCalibration(joint_index=0, servo_id=1, home_counts=2048, direction=1)
    rev = JointCalibration(joint_index=0, servo_id=1, home_counts=2048, direction=-1)
    assert fwd.to_counts(0.5, CPR) - 2048 == -(rev.to_counts(0.5, CPR) - 2048)


@pytest.mark.parametrize("angle", [-1.2, -0.3, 0.0, 0.75, 1.5])
@pytest.mark.parametrize("direction", [1, -1])
def test_angle_counts_round_trip(angle, direction):
    cal = JointCalibration(joint_index=0, servo_id=1, home_counts=2048, direction=direction)
    back = cal.to_angle(cal.to_counts(angle, CPR), CPR)
    assert back == pytest.approx(angle, abs=2 / CPR)


def test_soft_limits_clamp_before_commanding():
    cal = JointCalibration(joint_index=0, servo_id=1, home_counts=2048,
                           min_angle=-0.5, max_angle=0.5)
    assert cal.to_counts(10.0, CPR) == cal.to_counts(0.5, CPR)
    assert cal.to_counts(-10.0, CPR) == cal.to_counts(-0.5, CPR)


# --------------------------------------------------------------------------
# Config persistence
# --------------------------------------------------------------------------

def test_config_round_trips_through_disk(tmp_path):
    cfg = HandConfig(
        motor="sts3215",
        joints=[
            JointCalibration(0, 1, home_counts=2000, direction=-1),
            JointCalibration(3, 2, home_counts=2100, min_angle=-1.0),
        ],
    )
    path = tmp_path / "hand.json"
    cfg.save(str(path))
    loaded = HandConfig.load(str(path))

    assert loaded.motor == "sts3215"
    assert [j.servo_id for j in loaded.joints] == [1, 2]
    assert loaded.joints[0].direction == -1
    assert loaded.joints[1].min_angle == -1.0
    # Human-editable on purpose.
    assert json.loads(path.read_text())["joints"][0]["home_counts"] == 2000


# --------------------------------------------------------------------------
# Design files
# --------------------------------------------------------------------------

@pytest.fixture
def design_npz(tmp_path):
    path = tmp_path / "design.npz"
    np.savez(
        path,
        joint_list=np.array([1, 2, 2]),
        mimic_arr=np.array([False, True, False, True]),
        motor="sts3215",
        joint_angles=np.zeros((10, 5), dtype=np.float32),
        link_lengths=np.full(5, 0.04, dtype=np.float32),
    )
    return str(path)


def test_load_design_reads_motor_and_actuated_set(design_npz):
    d = load_design(design_npz)
    assert d["motor"] == "sts3215"
    assert d["actuated"] == [0, 1, 3]
    assert d["joint_angles"].shape == (10, 5)


def test_default_config_assigns_ids_to_actuated_joints_only(design_npz):
    cfg = default_config(design_npz)
    assert cfg.motor == "sts3215"
    assert [(j.joint_index, j.servo_id) for j in cfg.joints] == [(0, 1), (1, 2), (3, 3)]
    assert all(j.home_counts == 2048 for j in cfg.joints)


def test_design_without_motor_field_falls_back_to_default(tmp_path):
    path = tmp_path / "legacy.npz"
    np.savez(
        path,
        joint_list=np.array([1, 2, 2]),
        joint_angles=np.zeros((4, 5), dtype=np.float32),
        link_lengths=np.full(5, 0.04, dtype=np.float32),
    )
    d = load_design(str(path))
    assert d["motor"] is None
    assert d["actuated"] == [0, 1, 2, 3, 4]
    assert default_config(str(path)).motor == "xl330"


# --------------------------------------------------------------------------
# Controller
# --------------------------------------------------------------------------

@pytest.fixture
def controller(monkeypatch):
    cfg = HandConfig(
        motor="sts3215",
        joints=[
            JointCalibration(0, 1, home_counts=2048),
            JointCalibration(1, 2, home_counts=2048),
            JointCalibration(3, 3, home_counts=2048),
        ],
    )
    holder = {}

    def factory(port, baudrate, timeout=None):
        holder["serial"] = FakeSerial(
            port, baudrate, timeout,
            registers={3: 777, 56: 2048},
            present_ids={1, 2, 3},
        )
        return holder["serial"]

    monkeypatch.setattr(feetech.serial, "Serial", factory)
    ctl = HandController(cfg, "/dev/fake")
    ctl.bus.open()
    ctl.fake = holder["serial"]
    return ctl


def test_verify_accepts_a_correct_bus(controller):
    controller.verify()  # must not raise


def test_verify_reports_missing_servos(controller):
    controller.fake.present_ids = {1, 2}
    with pytest.raises(feetech.FeetechError, match=r"no reply from servo id\(s\) \[3\]"):
        controller.verify()


def test_verify_rejects_the_wrong_servo_model(controller):
    controller.fake.registers[3] = 1284  # an SCS0009, not an STS3215
    with pytest.raises(feetech.FeetechError, match="expected model 777"):
        controller.verify()


def test_move_to_commands_only_actuated_joints(controller):
    controller.move_to(np.zeros(5))
    frame = controller.fake.sent[-1]
    assert frame[2] == feetech.BROADCAST_ID       # a single sync-write...
    assert frame[4] == feetech.INST_SYNC_WRITE
    assert [frame[7], frame[10], frame[13]] == [1, 2, 3]   # ...to these ids only


def test_move_to_uses_one_frame_so_joints_start_together(controller):
    before = len(controller.fake.sent)
    controller.move_to(np.array([0.1, -0.1, 0.0, 0.2, 0.0]))
    assert len(controller.fake.sent) - before == 1


def test_out_of_range_angle_is_refused_not_wrapped(controller):
    """A bad calibration must fail loudly rather than silently wrap."""
    with pytest.raises(ValueError, match="outside the servo's 0..4095 range"):
        controller.move_to(np.array([100.0, 0.0, 0.0, 0.0, 0.0]))


def test_short_angle_vector_is_an_error(controller):
    with pytest.raises(IndexError, match="joint 3 was configured"):
        controller.move_to(np.zeros(2))


def test_read_angles_marks_passive_joints_nan(controller):
    angles = controller.read_angles()
    assert angles.shape == (4,)
    assert np.isnan(angles[2])                      # mimic joint, no encoder
    assert angles[[0, 1, 3]] == pytest.approx(0.0, abs=1e-6)


def test_capture_home_records_current_positions(controller):
    controller.fake.registers[56] = 1500
    controller.capture_home()
    assert [j.home_counts for j in controller.config.joints] == [1500, 1500, 1500]


def test_controller_rejects_a_non_feetech_profile():
    cfg = HandConfig(motor="xl330", joints=[JointCalibration(0, 1)])
    with pytest.raises(ValueError, match="speaks dynamixel2"):
        HandController(cfg, "/dev/fake")


def test_replay_sends_one_frame_per_trajectory_row(controller):
    before = len(controller.fake.sent)
    controller.replay(np.zeros((5, 5)), hz=1000.0)
    assert len(controller.fake.sent) - before == 5


def test_replay_rejects_a_non_2d_trajectory(controller):
    with pytest.raises(ValueError, match=r"got \(5,\)"):
        controller.replay(np.zeros(5))
