"""Command-line tools for bringing up and driving a fabricated hand.

    python -m hand_control.cli scan      --port /dev/tty.usbserial-XXXX
    python -m hand_control.cli setup     --design design.npz --out hand.json
    python -m hand_control.cli calibrate --port PORT --config hand.json
    python -m hand_control.cli home      --port PORT --config hand.json
    python -m hand_control.cli replay    --port PORT --config hand.json --design design.npz

Anything that moves hardware requires ``--yes``, since a mis-calibrated hand
can drive itself into its own linkage.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from script.motors import available_motors, get_motor


def _require_confirmation(args, action: str) -> None:
    if not args.yes:
        sys.exit(
            f"Refusing to {action} without --yes. Check the calibration in "
            f"{getattr(args, 'config', '<config>')} first: a wrong home_counts "
            f"or direction will drive the hand into itself."
        )


def cmd_motors(args) -> None:
    for name in available_motors():
        spec = get_motor(name)
        print(spec.summary())
        if spec.provenance:
            print(f"    {spec.provenance}")
        for url in spec.sources:
            print(f"    source: {url}")
        print()


def cmd_scan(args) -> None:
    from hand_control.feetech import FeetechBus

    with FeetechBus(args.port, args.baudrate) as bus:
        found = bus.scan(range(args.min_id, args.max_id + 1))
        if not found:
            print(f"No servos answered on {args.port} at {args.baudrate} baud.")
            print("Check power, the data line, and try another --baudrate.")
            return
        print(f"Found {len(found)} servo(s) on {args.port}:")
        for servo_id in found:
            model = bus.read(servo_id, "Model_Number")
            pos = bus.read(servo_id, "Present_Position")
            volts = bus.read(servo_id, "Present_Voltage") / 10.0
            temp = bus.read(servo_id, "Present_Temperature")
            print(f"  id {servo_id:3d}  model {model:5d}  pos {pos:5d}  {volts:4.1f} V  {temp:3d} C")


def cmd_info(args) -> None:
    from hand_control.feetech import CONTROL_TABLE, FeetechBus

    with FeetechBus(args.port, args.baudrate) as bus:
        if not bus.ping(args.id):
            sys.exit(f"No servo answered at id {args.id} on {args.port}.")
        for name in CONTROL_TABLE:
            try:
                print(f"  {name:<32} {bus.read(args.id, name)}")
            except Exception as exc:  # a few registers are model-dependent
                print(f"  {name:<32} <unreadable: {exc}>")


def cmd_setup(args) -> None:
    from hand_control.hand import default_config, load_design

    design = load_design(args.design)
    config = default_config(args.design, motor=args.motor, first_id=args.first_id)
    config.save(args.out)

    total = int(np.sum(design["joint_list"]))
    actuated = design["actuated"]
    passive = sorted(set(range(total)) - set(actuated))
    print(f"Design: {total} joints, {len(actuated)} actuated {actuated}")
    if passive:
        print(f"        {len(passive)} passive (mimic, linkage-driven) {passive}")
    print(f"Motor:  {config.motor}")
    print(f"Wrote   {args.out}")
    print()
    print("Next: set each servo's ID to match, then run `calibrate` with the")
    print("hand back-driven to its zero pose.")


def cmd_calibrate(args) -> None:
    from hand_control.hand import HandConfig, HandController

    config = HandConfig.load(args.config)
    with HandController(config, args.port, args.baudrate) as hand:
        hand.verify()
        hand.disable_torque()
        input(
            "Torque is off. Pose the hand at its ZERO configuration, "
            "then press Enter to record it..."
        )
        hand.capture_home().save(args.config)
        print(f"Recorded home positions to {args.config}:")
        for joint in config.joints:
            print(
                f"  joint {joint.joint_index} -> servo {joint.servo_id}: "
                f"{joint.home_counts} counts"
            )


def cmd_home(args) -> None:
    from hand_control.hand import HandConfig, HandController

    _require_confirmation(args, "move the hand to its zero pose")
    config = HandConfig.load(args.config)
    with HandController(config, args.port, args.baudrate) as hand:
        hand.verify()
        hand.enable_torque()
        total = max(j.joint_index for j in config.joints) + 1
        hand.move_to(np.zeros(total))
        print("Commanded all actuated joints to design angle 0.")


def cmd_replay(args) -> None:
    from hand_control.hand import HandConfig, HandController, load_design

    _require_confirmation(args, "replay a trajectory on the hand")

    design = load_design(args.design)
    trajectory = design["joint_angles"]
    if args.max_frames > 0:
        trajectory = trajectory[: args.max_frames]

    config = HandConfig.load(args.config)
    if design["motor"] and design["motor"] != config.motor:
        sys.exit(
            f"Design was optimized for {design['motor']} but the config is for "
            f"{config.motor}. Re-run setup, or pass a matching design."
        )

    with HandController(config, args.port, args.baudrate) as hand:
        hand.verify()
        hand.enable_torque()

        # Reach the first pose before starting the clock, so replay does not
        # begin with a full-speed jump from wherever the hand happens to sit.
        hand.move_to(trajectory[0])
        import time

        time.sleep(args.settle)

        print(f"Replaying {len(trajectory)} frames at {args.hz:g} Hz...")
        hand.replay(trajectory, hz=args.hz, verbose=True)
        print("Done. Torque released on exit.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hand_control.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def add_bus_args(sp):
        sp.add_argument("--port", required=True, help="Serial port, e.g. /dev/tty.usbserial-XXXX")
        sp.add_argument("--baudrate", type=int, default=1_000_000)
        return sp

    sp = sub.add_parser("motors", help="List known actuator profiles.")
    sp.set_defaults(func=cmd_motors)

    sp = add_bus_args(sub.add_parser("scan", help="Find servos on the bus."))
    sp.add_argument("--min_id", type=int, default=0)
    sp.add_argument("--max_id", type=int, default=20)
    sp.set_defaults(func=cmd_scan)

    sp = add_bus_args(sub.add_parser("info", help="Dump one servo's control table."))
    sp.add_argument("--id", type=int, required=True)
    sp.set_defaults(func=cmd_info)

    sp = sub.add_parser("setup", help="Generate a hand config from a design file.")
    sp.add_argument("--design", required=True, help="Design .npz from ktree_rotbnt_offsetfix.py")
    sp.add_argument("--out", default="hand.json")
    sp.add_argument("--motor", default=None, help="Override the design's recorded motor.")
    sp.add_argument("--first_id", type=int, default=1)
    sp.set_defaults(func=cmd_setup)

    sp = add_bus_args(sub.add_parser("calibrate", help="Record the zero pose."))
    sp.add_argument("--config", required=True)
    sp.set_defaults(func=cmd_calibrate)

    sp = add_bus_args(sub.add_parser("home", help="Move to design angle zero."))
    sp.add_argument("--config", required=True)
    sp.add_argument("--yes", action="store_true", help="Confirm hardware motion.")
    sp.set_defaults(func=cmd_home)

    sp = add_bus_args(sub.add_parser("replay", help="Replay a design's trajectory."))
    sp.add_argument("--config", required=True)
    sp.add_argument("--design", required=True)
    sp.add_argument("--hz", type=float, default=30.0)
    sp.add_argument("--settle", type=float, default=1.0,
                    help="Seconds to reach the first pose before replay starts.")
    sp.add_argument("--max_frames", type=int, default=-1)
    sp.add_argument("--yes", action="store_true", help="Confirm hardware motion.")
    sp.set_defaults(func=cmd_replay)

    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
