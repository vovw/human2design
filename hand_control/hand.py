"""Drive a fabricated hand from an optimized design.

Bridges the design pipeline's output (a ``.npz`` written by
``ktree_rotbnt_offsetfix.py``) to servos on a Feetech bus: it works out which
joints are actually actuated, converts joint angles in radians to encoder
counts, and replays a trajectory.

Only non-mimic joints get a servo. A mimic joint is driven mechanically by
its parent through the Bennett linkage, so it has no actuator of its own --
commanding one would fight the linkage. The actuated set is derived from the
design's ``mimic_arr`` rather than assumed.

Calibration
-----------
The design is expressed in joint angles about each joint's own Z axis, but a
physical servo has an arbitrary horn indexing and may be mounted mirrored.
:class:`JointCalibration` carries the per-joint ``home_counts`` (the encoder
reading corresponding to a design angle of zero) and ``direction`` (+1/-1).
Capture them once with :meth:`HandController.capture_home` after posing the
assembled hand at its zero configuration.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from hand_control.feetech import FeetechBus, FeetechError
from script.motors import MotorSpec, get_motor


@dataclass
class JointCalibration:
    """Maps one design joint onto one physical servo."""

    joint_index: int
    servo_id: int
    #: Encoder count read when the joint sits at design angle 0.
    home_counts: int = 2048
    #: +1 if increasing design angle increases the count, -1 if mirrored.
    direction: int = 1
    #: Optional soft limits in radians, applied before commanding.
    min_angle: float | None = None
    max_angle: float | None = None

    def to_counts(self, angle_rad: float, counts_per_rad: float) -> int:
        if self.min_angle is not None:
            angle_rad = max(angle_rad, self.min_angle)
        if self.max_angle is not None:
            angle_rad = min(angle_rad, self.max_angle)
        return int(round(self.home_counts + self.direction * angle_rad * counts_per_rad))

    def to_angle(self, counts: int, counts_per_rad: float) -> float:
        return (counts - self.home_counts) / (self.direction * counts_per_rad)


@dataclass
class HandConfig:
    """Everything needed to drive one assembled hand."""

    motor: str
    joints: list[JointCalibration] = field(default_factory=list)

    def save(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(
                {"motor": self.motor, "joints": [asdict(j) for j in self.joints]},
                fh,
                indent=2,
            )

    @classmethod
    def load(cls, path: str) -> "HandConfig":
        with open(path) as fh:
            raw = json.load(fh)
        return cls(
            motor=raw["motor"],
            joints=[JointCalibration(**j) for j in raw["joints"]],
        )


def actuated_joint_indices(joint_list, mimic_arr) -> list[int]:
    """Indices of the joints that carry a servo.

    ``mimic_arr`` has one entry per joint *after* the first, so joint 0 is
    always actuated and joint ``i+1`` is actuated when ``mimic_arr[i]`` is
    false. A design with no mimic joints is fully actuated.
    """
    total = int(np.sum(joint_list))
    if mimic_arr is None:
        return list(range(total))
    mimic = np.asarray(mimic_arr).astype(bool).ravel()
    if mimic.size != total - 1:
        raise ValueError(
            f"mimic_arr has {mimic.size} entries, expected {total - 1} for a "
            f"{total}-joint design"
        )
    return [0] + [i + 1 for i, is_mimic in enumerate(mimic) if not is_mimic]


def load_design(npz_path: str) -> dict:
    """Read the parts of a design file that matter for driving hardware."""
    data = np.load(npz_path, allow_pickle=True)

    mimic_arr = None
    if "mimic_arr" in data.files:
        raw = data["mimic_arr"]
        if raw.dtype != object and raw.size:
            mimic_arr = raw.astype(bool).ravel()

    motor_name = None
    if "motor" in data.files:
        raw = data["motor"]
        name = str(raw.item() if getattr(raw, "ndim", 0) == 0 else raw)
        if name and name != "None":
            motor_name = name

    joint_list = np.asarray(data["joint_list"]).astype(int).ravel()
    return {
        "joint_list": joint_list,
        "mimic_arr": mimic_arr,
        "motor": motor_name,
        "joint_angles": np.asarray(data["joint_angles"], dtype=np.float64),
        "link_lengths": np.asarray(data["link_lengths"], dtype=np.float64),
        "actuated": actuated_joint_indices(joint_list, mimic_arr),
    }


def default_config(npz_path: str, motor: str | None = None, first_id: int = 1) -> HandConfig:
    """Build a starting config that assigns servo IDs in joint order.

    IDs run ``first_id, first_id+1, ...`` over the actuated joints only. Home
    positions default to mid-scale and must be calibrated on the real hand
    before the numbers mean anything.
    """
    design = load_design(npz_path)
    spec = get_motor(motor or design["motor"])
    home = spec.bus.resolution // 2
    return HandConfig(
        motor=spec.name,
        joints=[
            JointCalibration(joint_index=j, servo_id=first_id + n, home_counts=home)
            for n, j in enumerate(design["actuated"])
        ],
    )


class HandController:
    """Commands the actuated joints of a hand over a Feetech bus."""

    def __init__(
        self,
        config: HandConfig,
        port: str,
        baudrate: int | None = None,
        motor: MotorSpec | None = None,
    ):
        self.config = config
        self.motor = motor if isinstance(motor, MotorSpec) else get_motor(config.motor)
        if self.motor.bus.protocol != "feetech_sts":
            raise ValueError(
                f"{self.motor.name} speaks {self.motor.bus.protocol}, not feetech_sts; "
                "this controller only drives Feetech STS/SMS servos"
            )
        self.bus = FeetechBus(
            port, baudrate if baudrate is not None else self.motor.bus.default_baudrate
        )
        self.counts_per_rad = self.motor.counts_per_rad

    # -- lifecycle ---------------------------------------------------------

    def __enter__(self) -> "HandController":
        self.bus.open()
        return self

    def __exit__(self, *exc_info) -> None:
        try:
            self.disable_torque()
        finally:
            self.bus.close()

    @property
    def servo_ids(self) -> list[int]:
        return [j.servo_id for j in self.config.joints]

    # -- checks ------------------------------------------------------------

    def verify(self) -> None:
        """Confirm every configured servo is present and is the expected model."""
        expected = self.motor.bus.model_number
        missing, wrong = [], []
        for joint in self.config.joints:
            if not self.bus.ping(joint.servo_id):
                missing.append(joint.servo_id)
                continue
            if expected is not None:
                found = self.bus.model_number(joint.servo_id)
                if found != expected:
                    wrong.append((joint.servo_id, found))

        problems = []
        if missing:
            problems.append(f"no reply from servo id(s) {missing}")
        if wrong:
            detail = ", ".join(f"id {i} reports model {m}" for i, m in wrong)
            problems.append(f"expected model {expected} but {detail}")
        if problems:
            raise FeetechError("; ".join(problems))

    # -- torque ------------------------------------------------------------

    def enable_torque(self) -> None:
        self.bus.set_torque_all(self.servo_ids, True)

    def disable_torque(self) -> None:
        try:
            self.bus.set_torque_all(self.servo_ids, False)
        except FeetechError:
            # Releasing torque is best-effort; never mask the original error.
            pass

    # -- calibration -------------------------------------------------------

    def capture_home(self) -> HandConfig:
        """Record the current pose as design-angle zero for every joint.

        Back-drive the hand into its zero configuration with torque off, then
        call this and save the returned config.
        """
        for joint in self.config.joints:
            joint.home_counts = self.bus.present_position(joint.servo_id)
        return self.config

    # -- motion ------------------------------------------------------------

    def _angles_to_counts(self, angles: np.ndarray) -> dict[int, int]:
        angles = np.asarray(angles, dtype=np.float64).ravel()
        limit = self.motor.bus.resolution - 1
        commands: dict[int, int] = {}

        for joint in self.config.joints:
            if joint.joint_index >= angles.size:
                raise IndexError(
                    f"design angle vector has {angles.size} entries but joint "
                    f"{joint.joint_index} was configured"
                )
            counts = joint.to_counts(float(angles[joint.joint_index]), self.counts_per_rad)
            if not 0 <= counts <= limit:
                raise ValueError(
                    f"joint {joint.joint_index} (servo {joint.servo_id}) maps to "
                    f"{counts} counts, outside the servo's 0..{limit} range -- "
                    f"check home_counts/direction or add soft limits"
                )
            commands[joint.servo_id] = counts
        return commands

    def move_to(self, angles: np.ndarray) -> None:
        """Command every actuated joint to the given design angles, in radians.

        ``angles`` is indexed by design joint index; entries for mimic joints
        are ignored, since those are driven by the linkage.
        """
        self.bus.move_all(self._angles_to_counts(angles))

    def read_angles(self) -> np.ndarray:
        """Read back the actuated joints, as design angles in radians.

        Mimic joints have no encoder, so their slots come back as NaN rather
        than a fabricated value.
        """
        total = max(j.joint_index for j in self.config.joints) + 1
        out = np.full(total, np.nan)
        for joint in self.config.joints:
            counts = self.bus.present_position(joint.servo_id)
            out[joint.joint_index] = joint.to_angle(counts, self.counts_per_rad)
        return out

    def replay(self, trajectory: np.ndarray, hz: float = 30.0, verbose: bool = False) -> None:
        """Play a ``(T, n_joints)`` joint-angle trajectory at a fixed rate.

        Frames are paced against a monotonic clock, so a slow bus write
        shortens the following sleep instead of accumulating drift. If the bus
        cannot keep up the replay runs late rather than skipping frames.
        """
        trajectory = np.asarray(trajectory, dtype=np.float64)
        if trajectory.ndim != 2:
            raise ValueError(f"expected a (T, n_joints) trajectory, got {trajectory.shape}")

        period = 1.0 / float(hz)
        start = time.monotonic()
        late_frames = 0

        for frame_idx, angles in enumerate(trajectory):
            self.move_to(angles)
            target = start + (frame_idx + 1) * period
            remaining = target - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            else:
                late_frames += 1

        if verbose and late_frames:
            print(
                f"[replay] {late_frames}/{len(trajectory)} frames ran late at "
                f"{hz:g} Hz -- lower the rate or raise the baud rate"
            )


def degrees(rad: float) -> float:
    return rad * 180.0 / math.pi
