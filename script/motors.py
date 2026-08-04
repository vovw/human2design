"""Actuator specifications for the generated hands.

The design pipeline used to hardcode the geometry of a single servo (the
Dynamixel XL330) in three different places: the collision/length bounds in
``ktree_rotbnt_offsetfix.py``, the printable joint geometry in
``treemesh_gen.py:joint_params()``, and the link/inertial values written by
``ktree_to_urdf.py``. This module collects all of it into one profile per
actuator so a hand can be generated for a different servo by name.

Provenance of the numbers
-------------------------
Two very different kinds of value live in a ``MotorSpec``:

``measured``
    Published datasheet values (body envelope, mass, stall torque, horn
    spline, encoder resolution, bus protocol). These are quoted directly
    from the vendor and are marked with their source in the profile below.

``derived``
    The design-optimization bounds (``link_width``, ``min_link_length``, ...)
    and the printable-joint dimensions. These are *not* published by anyone;
    for the XL330 they are the values the paper's hands were actually
    fabricated and validated with. For any other actuator they are scaled
    from the XL330 baseline by the ratio of the relevant body dimension, via
    :func:`scaled_from`.

    Ratio-scaling is a starting point, not a validated design. Print one
    joint and check the fit before committing to a full hand. Every derived
    field can be overridden per-profile or from the command line.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

# --------------------------------------------------------------------------
# Bus protocol families
# --------------------------------------------------------------------------

PROTOCOL_FEETECH_STS = "feetech_sts"
PROTOCOL_DYNAMIXEL_2 = "dynamixel2"


@dataclass(frozen=True)
class BusSpec:
    """How to talk to the actuator over its serial bus."""

    protocol: str
    #: Encoder counts per full output revolution.
    resolution: int
    #: Baud rate the servo ships with from the factory.
    default_baudrate: int
    #: Value of the read-only model-number register, used to confirm that the
    #: servo on the bus is the one the design assumed. ``None`` = unchecked.
    model_number: int | None = None


@dataclass(frozen=True)
class JointMeshSpec:
    """Printable joint geometry, in meters.

    Mirrors the dict that ``treemesh_gen.joint_params()`` used to return.
    For mimic (passive) joints this is a real print-in-place pivot; for
    actuated joints the disk is the alignment marker the motor holder is
    mated to in CAD.
    """

    thickness: float          # link cross-section
    shaft_radius: float       # centre cylinder radius (child attachment)
    clearance: float          # shaft-to-ring running clearance
    wall: float               # ring wall thickness
    ring_len: float           # outer ring length
    shaft_len: float          # centre cylinder length
    link_parent_gap: float    # pull-back from parent cylinder tip
    link_child_gap: float     # pull-back from child ring plane

    def as_dict(self) -> dict[str, float]:
        """Return the legacy ``joint_params()`` dict."""
        return {
            "thickness": self.thickness,
            "shaft_radius": self.shaft_radius,
            "clearance": self.clearance,
            "wall": self.wall,
            "ring_len": self.ring_len,
            "shaft_len": self.shaft_len,
            "link_parent_gap": self.link_parent_gap,
            "link_child_gap": self.link_child_gap,
        }


@dataclass(frozen=True)
class MotorSpec:
    """Everything the pipeline needs to know about one actuator."""

    name: str
    vendor: str
    part: str

    # --- measured: body envelope (meters) ---------------------------------
    body_length: float
    body_width: float
    body_height: float
    mass_kg: float

    # --- measured: performance --------------------------------------------
    stall_torque_nm: float
    no_load_speed_rad_s: float
    nominal_voltage: float

    # --- measured: output horn --------------------------------------------
    horn_spline_teeth: int
    horn_outer_diameter: float

    # --- measured: bus ----------------------------------------------------
    bus: BusSpec

    # --- derived: design-optimization bounds (meters) ---------------------
    #: Minimum permitted separation between two link segments. Drives the
    #: collision penalty; effectively the link cross-section envelope.
    link_width: float
    #: A link must be at least this long to physically host the actuator.
    min_link_length: float
    #: Same, for the shorter coupler links of a Bennett mimic joint.
    min_mimic_link_length: float
    #: Upper bound on link length. Bounds overall hand size rather than
    #: anything about the motor, so it is shared across profiles.
    max_link_length: float

    # --- derived: printable joint geometry --------------------------------
    joint_mesh: JointMeshSpec

    #: Free-text note on where the derived numbers came from.
    provenance: str = ""
    #: Human-readable source URLs for the measured values.
    sources: tuple[str, ...] = field(default_factory=tuple)

    @property
    def counts_per_rad(self) -> float:
        """Encoder counts per radian of output rotation."""
        return self.bus.resolution / (2.0 * 3.141592653589793)

    def summary(self) -> str:
        mm = lambda x: f"{x * 1e3:.1f}"  # noqa: E731
        return (
            f"{self.name} ({self.vendor} {self.part}): "
            f"body {mm(self.body_length)}x{mm(self.body_width)}x{mm(self.body_height)} mm, "
            f"{self.mass_kg * 1e3:.0f} g, {self.stall_torque_nm:.2f} N.m @ {self.nominal_voltage} V, "
            f"bus={self.bus.protocol} res={self.bus.resolution} | "
            f"link_width {mm(self.link_width)} mm, "
            f"min_link {mm(self.min_link_length)} mm"
        )


# --------------------------------------------------------------------------
# Baseline profile: Dynamixel XL330
# --------------------------------------------------------------------------
#
# Every ``derived`` value here is exactly the constant the code used before
# this module existed, so selecting --motor xl330 reproduces the paper's
# pipeline bit-for-bit. Do not "clean up" these numbers: they correspond to
# hands that were actually printed and assembled.

XL330 = MotorSpec(
    name="xl330",
    vendor="ROBOTIS",
    part="XL330-M288-T",
    # measured -- https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/
    body_length=0.034,
    body_width=0.020,
    body_height=0.026,
    mass_kg=0.018,
    stall_torque_nm=0.52,
    no_load_speed_rad_s=10.79,     # 103 RPM
    nominal_voltage=5.0,
    horn_spline_teeth=0,          # XL330 uses a screw-on horn, not a spline
    horn_outer_diameter=0.0,
    bus=BusSpec(
        protocol=PROTOCOL_DYNAMIXEL_2,
        resolution=4096,
        default_baudrate=57_600,
        model_number=1200,
    ),
    # derived -- the pre-existing hardcoded constants, validated by fabrication
    link_width=0.010,
    min_link_length=0.025,
    min_mimic_link_length=0.020,
    max_link_length=0.150,
    joint_mesh=JointMeshSpec(
        thickness=0.004,
        shaft_radius=0.003,
        clearance=0.00025,
        wall=0.002,
        ring_len=0.005,
        shaft_len=0.010,
        link_parent_gap=0.001,
        link_child_gap=0.000,
    ),
    provenance=(
        "Derived values are the original hardcoded constants from "
        "ktree_rotbnt_offsetfix.py and treemesh_gen.joint_params(); these "
        "correspond to hands that were printed and assembled for the paper."
    ),
    sources=("https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/",),
)


def scaled_from(
    base: MotorSpec,
    *,
    name: str,
    vendor: str,
    part: str,
    body_length: float,
    body_width: float,
    body_height: float,
    mass_kg: float,
    stall_torque_nm: float,
    no_load_speed_rad_s: float,
    nominal_voltage: float,
    horn_spline_teeth: int,
    horn_outer_diameter: float,
    bus: BusSpec,
    shaft_radius: float | None = None,
    provenance: str = "",
    sources: tuple[str, ...] = (),
) -> MotorSpec:
    """Build a profile by ratio-scaling ``base``'s derived values.

    Two independent ratios are used, because the two families of derived
    value are governed by different body dimensions:

    * ``width_ratio`` scales anything that controls how close two links may
      pass each other (``link_width``, and the printable joint cross-section).
    * ``length_ratio`` scales anything that controls how much room a link
      must leave to host a motor (``min_link_length``).

    ``max_link_length`` is deliberately *not* scaled: it bounds overall hand
    size, which is a design choice rather than a motor property.
    """
    width_ratio = body_width / base.body_width
    length_ratio = body_length / base.body_length

    bm = base.joint_mesh
    mesh = JointMeshSpec(
        thickness=bm.thickness * width_ratio,
        # The actuated-joint disk mates to the output horn, so when the servo
        # publishes a spline diameter, use it directly instead of scaling.
        shaft_radius=shaft_radius if shaft_radius is not None else bm.shaft_radius * width_ratio,
        # Printer tolerance, not a motor property -- leave alone.
        clearance=bm.clearance,
        wall=bm.wall * width_ratio,
        ring_len=bm.ring_len * width_ratio,
        shaft_len=bm.shaft_len * width_ratio,
        link_parent_gap=bm.link_parent_gap * width_ratio,
        link_child_gap=bm.link_child_gap,
    )

    return MotorSpec(
        name=name,
        vendor=vendor,
        part=part,
        body_length=body_length,
        body_width=body_width,
        body_height=body_height,
        mass_kg=mass_kg,
        stall_torque_nm=stall_torque_nm,
        no_load_speed_rad_s=no_load_speed_rad_s,
        nominal_voltage=nominal_voltage,
        horn_spline_teeth=horn_spline_teeth,
        horn_outer_diameter=horn_outer_diameter,
        bus=bus,
        link_width=base.link_width * width_ratio,
        min_link_length=base.min_link_length * length_ratio,
        min_mimic_link_length=base.min_mimic_link_length * length_ratio,
        max_link_length=base.max_link_length,
        joint_mesh=mesh,
        provenance=provenance,
        sources=sources,
    )


# --------------------------------------------------------------------------
# Feetech STS3215
# --------------------------------------------------------------------------
#
# The STS3215 is markedly larger and ~3x heavier than the XL330 (45.2x24.7x35
# mm / 55 g against 34x20x26 mm / 18 g), so a design optimized under XL330
# clearances will physically interfere if the servos are simply swapped. That
# is the whole reason the bounds are motor-dependent.

STS3215 = scaled_from(
    XL330,
    name="sts3215",
    vendor="FeeTech",
    part="STS3215 (12V, 30kg.cm)",
    # measured -- vendor listing, see `sources`
    body_length=0.0452,
    body_width=0.0247,
    body_height=0.0350,
    mass_kg=0.055,
    stall_torque_nm=2.94,          # 30 kgf.cm at 12 V
    no_load_speed_rad_s=4.72,      # 0.222 s / 60 deg at 12 V
    nominal_voltage=12.0,
    horn_spline_teeth=25,
    horn_outer_diameter=0.0059,    # 25T spline, OD 5.9 mm
    shaft_radius=0.0059 / 2.0,     # disk matches the spline it mates to
    bus=BusSpec(
        protocol=PROTOCOL_FEETECH_STS,
        resolution=4096,
        default_baudrate=1_000_000,
        model_number=777,
    ),
    provenance=(
        "Body envelope, mass, torque, horn spline and bus parameters are "
        "published vendor values. The design bounds and printable-joint "
        "dimensions are ratio-scaled from the fabrication-validated XL330 "
        "baseline (width x1.235, length x1.329) and have NOT been verified "
        "on printed hardware -- print a single joint and check the fit."
    ),
    sources=(
        "https://www.robotshop.com/products/feetech-12v-30kgcm-magnetic-encoding-servo-sts3215",
        "https://www.feetechrc.com/2020-05-13_56655.html",
        "http://doc.feetech.cn/#/prodinfodownload?srcType=FT-SMS-STS-emanual-229f4476422d4059abfb1cb0",
    ),
)


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

MOTORS: dict[str, MotorSpec] = {
    XL330.name: XL330,
    STS3215.name: STS3215,
}

#: Profile used when no ``--motor`` is given. Keeps every existing command
#: line reproducing the paper's results unchanged.
DEFAULT_MOTOR = XL330.name


def get_motor(name: str | None) -> MotorSpec:
    """Look up a profile by name (case-insensitive)."""
    if name is None:
        name = DEFAULT_MOTOR
    key = str(name).strip().lower().replace("-", "").replace("_", "")
    for motor_name, spec in MOTORS.items():
        if motor_name.replace("-", "").replace("_", "") == key:
            return spec
    raise KeyError(
        f"Unknown motor {name!r}. Available: {', '.join(sorted(MOTORS))}"
    )


def available_motors() -> list[str]:
    return sorted(MOTORS)


def add_motor_arg(parser, *, flag: str = "--motor"):
    """Register the shared ``--motor`` argument on an argparse parser."""
    parser.add_argument(
        flag,
        type=str,
        default=DEFAULT_MOTOR,
        choices=available_motors(),
        help=(
            f"Actuator profile driving link bounds and joint geometry "
            f"(default: {DEFAULT_MOTOR})."
        ),
    )
    return parser


def override(spec: MotorSpec, **kwargs) -> MotorSpec:
    """Return a copy of ``spec`` with individual fields replaced."""
    return replace(spec, **kwargs)


if __name__ == "__main__":
    for motor_name in available_motors():
        spec = MOTORS[motor_name]
        print(spec.summary())
        if spec.provenance:
            print(f"    {spec.provenance}")
        print()
