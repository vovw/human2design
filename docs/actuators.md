# Actuator support

How the pipeline became servo-aware, and what you need to know before
generating a hand for an actuator other than the XL330.

## Why the servo is not just a CAD detail

Before this change, one servo — the Dynamixel XL330 — was baked into three
separate places:

| Where | What was hardcoded |
|---|---|
| `script/ktree_rotbnt_offsetfix.py` | `LINK_WIDTH`, `MIN_LINK_LENGTH`, `MIN_MIMIC_LINK_LENGTH`, `MAX_LINK_LENGTH` |
| `design_gen/treemesh_gen.py` | `joint_params()` — printable joint dimensions |
| `script/ktree_to_urdf.py` | link mass `0.01`, inertia `1e-6`, joint `effort`/`velocity` |

Only the third is cosmetic. The first two feed the optimizer directly:

- `LINK_WIDTH` is the minimum permitted separation between two link segments.
  It is the threshold in the collision penalty
  (`relu(link_width - d_seg).sum()`), so it defines how close two links may
  pass — i.e. the cross-section envelope the servos must fit inside.
- `MIN_LINK_LENGTH` is the shortest a link may be while still physically
  hosting a motor. It is enforced both at initialization and as a hard clamp
  every optimization step.

The STS3215 is markedly larger and about three times heavier than the XL330:

| | XL330-M288-T | STS3215 (12 V) |
|---|---|---|
| Body | 34 × 20 × 26 mm | 45.2 × 24.7 × 35 mm |
| Mass | 18 g | 55 g |
| Stall torque | 0.52 N·m @ 5 V | 2.94 N·m @ 12 V |
| Bus | Dynamixel 2.0 | Feetech STS |

So a design optimized under XL330 clearances will physically interfere if
STS3215 servos are simply dropped in. Making the bounds motor-dependent is
the whole point — the CAD swap is the easy part.

## The registry

Profiles live in `script/motors.py`. Select one with `--motor` on any stage:

```bash
python -m hand_control.cli motors    # list profiles with provenance
```

The chosen profile is written into the design `.npz` as a `motor` field, so
`ktree_to_urdf.py`, `finger_gen_offset.py` and the control tools pick it up
automatically. Pass `--motor` downstream only to override.

`treemesh_gen.py` is the exception: it consumes a URDF, which carries no
profile, so pass `--motor` explicitly there.

### Measured vs derived — read this before trusting a number

Each `MotorSpec` deliberately separates two kinds of value.

**Measured** — published datasheet values: body envelope, mass, stall torque,
no-load speed, horn spline, encoder resolution, bus parameters. Quoted from
the vendor, with source URLs in the profile's `sources` field.

**Derived** — the optimization bounds and printable-joint dimensions. Nobody
publishes these. For the XL330 they are the exact constants the paper's hands
were fabricated and assembled with, which makes that profile the only
validated baseline. For any other actuator, `scaled_from()` ratio-scales them
off that baseline using two separate ratios:

- `width_ratio = body_width / base.body_width` scales anything governing how
  close two links may pass (`link_width`, joint cross-section).
- `length_ratio = body_length / base.body_length` scales anything governing
  how much room a link must leave to host a motor (`min_link_length`).

`max_link_length` is deliberately **not** scaled — it bounds overall hand
size, which is a design choice, not a motor property. Neither is
`joint_mesh.clearance`, which is printer tolerance.

For the STS3215 that works out to width ×1.235 and length ×1.329, giving
`link_width` 12.3 mm (from 10.0) and `min_link_length` 33.2 mm (from 25.0).

> **The STS3215's derived numbers have not been verified on printed
> hardware.** Ratio-scaling is a defensible starting point, not a validated
> design. Print a single joint and check the fit before committing to a full
> hand. Every field can be overridden in `script/motors.py`, or per-instance
> via `motors.override(spec, link_width=...)`.

One value is not scaled but measured: the STS3215's `shaft_radius` is taken
from its published 25T spline (OD 5.9 mm), because the actuated-joint disk
mates to that spline directly.

### Backwards compatibility

`xl330` is the default. Omitting `--motor` reproduces the paper's pipeline
exactly — `tests/test_motors.py` pins every derived value against the
pre-existing hardcoded constants, so a regression here fails loudly.

Designs written before this change have no `motor` field; they fall back to
the default profile.

## Adding another actuator

```python
MY_SERVO = scaled_from(
    XL330,
    name="my_servo",
    vendor="...", part="...",
    body_length=..., body_width=..., body_height=...,   # meters
    mass_kg=..., stall_torque_nm=..., no_load_speed_rad_s=...,
    nominal_voltage=...,
    horn_spline_teeth=..., horn_outer_diameter=...,
    shaft_radius=...,          # optional; defaults to width-scaled
    bus=BusSpec(protocol=..., resolution=..., default_baudrate=...,
                model_number=...),
    provenance="where these numbers came from",
    sources=("https://...",),
)
MOTORS[MY_SERVO.name] = MY_SERVO
```

If the servo is not a Feetech STS/SMS part, `hand_control` will refuse to
drive it — `HandController` checks `bus.protocol` and raises rather than
speaking the wrong protocol at your hardware.

## Running on GPU

The design optimization is the only GPU-bound stage. `--device cuda` is the
default:

```bash
cd script
python ktree_rotbnt_offsetfix.py \
    --seq_name <sequence> \
    --tree_struct 1-2-2 --mimic_arr 0101 \
    --steps 20000 --motor sts3215 --save
```

Two notes if you are benchmarking:

- `torch.autograd.set_detect_anomaly(True)` is still enabled at
  `ktree_rotbnt_offsetfix.py:669`. It is a debugging aid that typically costs
  2–4× on the backward pass. Nothing in this branch changed it, but it is the
  single largest easy win if the run feels slow.
- The convergence check calls `tracking_loss.item()` every step, which forces
  a device synchronization each iteration.

Neither is addressed here; both are noted so the numbers are not surprising.

## Hardware bring-up

See the "Driving a fabricated hand" section of the README for the full
sequence. The two things worth repeating:

**Only non-mimic joints are actuated.** A mimic joint is driven mechanically
through its Bennett linkage; commanding it would fight the linkage. The
actuated set is derived from the design's `mimic_arr`, never assumed. For a
`1-2-2 / 0101` design that is 3 servos across 5 joints.

**Calibrate before moving anything.** `home_counts` and `direction` in
`hand.json` are placeholders until `calibrate` has recorded a real zero pose.
Every motion command requires `--yes` for that reason, and any angle mapping
outside the servo's 0–4095 count range is refused rather than silently
wrapped.

## Protocol notes

`hand_control/feetech.py` implements the Feetech STS/SMS wire protocol
directly on `pyserial`. The vendor SDK is not on PyPI, and the community fork
that is needs a monkey-patch for a packet-timeout bug, so a direct
implementation was simpler than depending on either.

Two details differ from Dynamixel and are the usual source of porting bugs:

- **Byte order.** STS/SMS stores 16-bit registers little-endian. The older
  SCS series stores them big-endian. This module implements STS/SMS.
- **Sign-magnitude.** Several registers put the sign in a dedicated high bit
  rather than using two's complement — `Present_Load` bit 10,
  `Homing_Offset` bit 11, position/velocity bit 15.

The framing tests in `tests/test_feetech.py` use golden byte sequences
derived by hand from the protocol specification rather than captured from
this implementation, so they fail if the framing drifts.
