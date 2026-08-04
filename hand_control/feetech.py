"""Feetech STS/SMS serial bus driver.

A dependency-light implementation of the Feetech serial servo protocol,
sufficient to drive a fabricated hand: ping, read, write, and sync-write over
the half-duplex TTL bus. Only ``pyserial`` is required -- the vendor SDK is
not, because it is unpublished on PyPI and the community fork carries a
timeout bug that has to be monkey-patched.

Protocol
--------
The frame is Dynamixel Protocol 1.0 derived::

    FF FF  ID  LEN  INST  P1..Pn  CHK
                    ^ status packets carry ERR in this position

``LEN`` counts the parameters plus the instruction and checksum bytes
(``n + 2``), and ``CHK`` is the bitwise complement of the sum of every byte
from ``ID`` up to (but not including) the checksum itself.

Two details differ from Dynamixel and bite anyone porting code across:

* **Byte order.** The STS/SMS series stores 16-bit registers little-endian.
  The older SCS series stores them big-endian. This module implements the
  STS/SMS ordering.
* **Sign-magnitude.** Several registers encode sign in a dedicated high bit
  rather than as two's complement -- ``Present_Load`` uses bit 10,
  ``Homing_Offset`` bit 11, and the position/velocity registers bit 15.

References
----------
FeeTech SMS/STS e-manual (control table) and the SCServo SDK reference
implementation; see ``script/motors.py`` for the URLs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

try:
    import serial
except ImportError as exc:  # pragma: no cover - exercised only without pyserial
    raise ImportError(
        "hand_control.feetech needs pyserial. Install it with: pip install pyserial"
    ) from exc


# --------------------------------------------------------------------------
# Protocol constants
# --------------------------------------------------------------------------

BROADCAST_ID = 0xFE
MAX_ID = 0xFC

INST_PING = 0x01
INST_READ = 0x02
INST_WRITE = 0x03
INST_REG_WRITE = 0x04
INST_ACTION = 0x05
INST_RESET = 0x06
INST_SYNC_READ = 0x82
INST_SYNC_WRITE = 0x83

#: Hardware error bits reported in the status packet's error byte.
ERROR_BITS = {
    0x01: "input voltage",
    0x02: "angle limit",
    0x04: "overheat",
    0x08: "overcurrent",
    0x20: "overload",
}

#: ``name -> (address, size_bytes)`` for the STS/SMS control table.
CONTROL_TABLE: dict[str, tuple[int, int]] = {
    # --- EPROM (persistent) ---
    "Firmware_Major_Version": (0, 1),
    "Firmware_Minor_Version": (1, 1),
    "Model_Number": (3, 2),
    "ID": (5, 1),
    "Baud_Rate": (6, 1),
    "Return_Delay_Time": (7, 1),
    "Response_Status_Level": (8, 1),
    "Min_Position_Limit": (9, 2),
    "Max_Position_Limit": (11, 2),
    "Max_Temperature_Limit": (13, 1),
    "Max_Voltage_Limit": (14, 1),
    "Min_Voltage_Limit": (15, 1),
    "Max_Torque_Limit": (16, 2),
    "Phase": (18, 1),
    "Unloading_Condition": (19, 1),
    "LED_Alarm_Condition": (20, 1),
    "P_Coefficient": (21, 1),
    "D_Coefficient": (22, 1),
    "I_Coefficient": (23, 1),
    "Minimum_Startup_Force": (24, 2),
    "CW_Dead_Zone": (26, 1),
    "CCW_Dead_Zone": (27, 1),
    "Protection_Current": (28, 2),
    "Angular_Resolution": (30, 1),
    "Homing_Offset": (31, 2),
    "Operating_Mode": (33, 1),
    "Protective_Torque": (34, 1),
    "Protection_Time": (35, 1),
    "Overload_Torque": (36, 1),
    "Over_Current_Protection_Time": (38, 1),
    # --- SRAM (volatile) ---
    "Torque_Enable": (40, 1),
    "Acceleration": (41, 1),
    "Goal_Position": (42, 2),
    "Goal_Time": (44, 2),
    "Goal_Velocity": (46, 2),
    "Torque_Limit": (48, 2),
    "Lock": (55, 1),
    "Present_Position": (56, 2),
    "Present_Velocity": (58, 2),
    "Present_Load": (60, 2),
    "Present_Voltage": (62, 1),
    "Present_Temperature": (63, 1),
    "Status": (65, 1),
    "Moving": (66, 1),
    "Present_Current": (69, 2),
}

#: Registers encoded sign-magnitude, mapped to the bit index holding the sign.
SIGN_MAGNITUDE_BITS: dict[str, int] = {
    "Present_Load": 10,
    "Homing_Offset": 11,
    "Goal_Position": 15,
    "Goal_Velocity": 15,
    "Present_Position": 15,
    "Present_Velocity": 15,
}

#: ``baud rate -> Baud_Rate register value``.
BAUDRATE_TABLE: dict[int, int] = {
    1_000_000: 0,
    500_000: 1,
    250_000: 2,
    128_000: 3,
    115_200: 4,
    57_600: 5,
    38_400: 6,
    19_200: 7,
}


class OperatingMode:
    POSITION = 0
    VELOCITY = 1
    PWM = 2
    STEP = 3


class FeetechError(RuntimeError):
    """Bus-level failure: no reply, corrupt frame, or a servo error bit."""


# --------------------------------------------------------------------------
# Encoding helpers
# --------------------------------------------------------------------------

def encode_sign_magnitude(value: int, sign_bit: int) -> int:
    """Encode a signed int with its sign in ``sign_bit`` rather than two's complement."""
    magnitude = abs(int(value))
    if magnitude >= (1 << sign_bit):
        raise ValueError(
            f"magnitude {magnitude} does not fit in {sign_bit} bits"
        )
    return magnitude | (1 << sign_bit) if value < 0 else magnitude


def decode_sign_magnitude(value: int, sign_bit: int) -> int:
    """Inverse of :func:`encode_sign_magnitude`."""
    mask = 1 << sign_bit
    magnitude = value & (mask - 1)
    return -magnitude if value & mask else magnitude


def _split_le(value: int, size: int) -> list[int]:
    if size == 1:
        return [value & 0xFF]
    if size == 2:
        return [value & 0xFF, (value >> 8) & 0xFF]
    raise ValueError(f"unsupported register size: {size}")


def _join_le(data: list[int] | bytes, size: int) -> int:
    if size == 1:
        return data[0]
    if size == 2:
        return data[0] | (data[1] << 8)
    raise ValueError(f"unsupported register size: {size}")


def _checksum(payload: list[int]) -> int:
    """Frame checksum: complement of the sum of ID..last-parameter."""
    return (~sum(payload)) & 0xFF


# --------------------------------------------------------------------------
# Bus
# --------------------------------------------------------------------------

@dataclass
class StatusPacket:
    servo_id: int
    error: int
    params: bytes

    def raise_for_error(self) -> None:
        if not self.error:
            return
        flags = [text for bit, text in ERROR_BITS.items() if self.error & bit]
        raise FeetechError(
            f"servo {self.servo_id} reported: {', '.join(flags) or hex(self.error)}"
        )


class FeetechBus:
    """A half-duplex Feetech STS/SMS servo bus on one serial port.

    Usage::

        with FeetechBus("/dev/tty.usbserial-XXXX") as bus:
            print(bus.scan())
            bus.set_torque(1, True)
            bus.write(1, "Goal_Position", 2048)
            print(bus.read(1, "Present_Position"))
    """

    def __init__(
        self,
        port: str,
        baudrate: int = 1_000_000,
        timeout: float = 0.05,
        retries: int = 2,
    ):
        self.port_name = port
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self.retries = int(retries)
        self._serial: serial.Serial | None = None

    # -- lifecycle ---------------------------------------------------------

    def open(self) -> "FeetechBus":
        if self._serial is None:
            self._serial = serial.Serial(
                self.port_name, self.baudrate, timeout=self.timeout
            )
            self._serial.reset_input_buffer()
            self._serial.reset_output_buffer()
        return self

    def close(self) -> None:
        if self._serial is not None:
            self._serial.close()
            self._serial = None

    def __enter__(self) -> "FeetechBus":
        return self.open()

    def __exit__(self, *exc_info) -> None:
        self.close()

    @property
    def serial(self) -> serial.Serial:
        if self._serial is None:
            raise FeetechError("bus is not open -- call open() or use it as a context manager")
        return self._serial

    # -- framing -----------------------------------------------------------

    def _send(self, servo_id: int, instruction: int, params: list[int]) -> None:
        body = [servo_id & 0xFF, len(params) + 2, instruction & 0xFF, *params]
        frame = bytes([0xFF, 0xFF, *body, _checksum(body)])
        self.serial.reset_input_buffer()
        self.serial.write(frame)
        self.serial.flush()

    def _receive(self) -> StatusPacket:
        """Read one status packet, resynchronising on the 0xFF 0xFF header."""
        deadline = time.monotonic() + max(self.timeout, 0.01) * 4
        buf = bytearray()

        while time.monotonic() < deadline:
            chunk = self.serial.read(max(1, self.serial.in_waiting))
            if chunk:
                buf.extend(chunk)

            # Drop bytes preceding a header so a stale reply cannot desync us.
            start = buf.find(b"\xff\xff")
            if start < 0:
                if len(buf) > 1:
                    del buf[:-1]
                continue
            if start > 0:
                del buf[:start]

            if len(buf) < 4:
                continue
            length = buf[3]
            total = length + 4
            if len(buf) < total:
                continue

            frame = bytes(buf[:total])
            if _checksum(list(frame[2:total - 1])) != frame[total - 1]:
                # Corrupt frame: drop this header and keep resynchronising.
                del buf[:2]
                continue

            return StatusPacket(servo_id=frame[2], error=frame[4], params=frame[5:total - 1])

        raise FeetechError(
            f"no status packet on {self.port_name} within {self.timeout * 4:.3f}s "
            f"(got {bytes(buf)!r})"
        )

    def _transact(self, servo_id: int, instruction: int, params: list[int]) -> StatusPacket:
        last: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                self._send(servo_id, instruction, params)
                packet = self._receive()
                if packet.servo_id != servo_id:
                    raise FeetechError(
                        f"reply came from servo {packet.servo_id}, expected {servo_id}"
                    )
                packet.raise_for_error()
                return packet
            except FeetechError as exc:
                last = exc
        raise last  # type: ignore[misc]

    # -- register access ---------------------------------------------------

    @staticmethod
    def _lookup(register: str) -> tuple[int, int]:
        try:
            return CONTROL_TABLE[register]
        except KeyError:
            raise KeyError(
                f"unknown register {register!r}; known: {', '.join(sorted(CONTROL_TABLE))}"
            ) from None

    def read(self, servo_id: int, register: str) -> int:
        """Read one register, decoding sign-magnitude fields."""
        address, size = self._lookup(register)
        packet = self._transact(servo_id, INST_READ, [address, size])
        if len(packet.params) != size:
            raise FeetechError(
                f"servo {servo_id} returned {len(packet.params)} bytes for "
                f"{register}, expected {size}"
            )
        raw = _join_le(packet.params, size)
        sign_bit = SIGN_MAGNITUDE_BITS.get(register)
        return decode_sign_magnitude(raw, sign_bit) if sign_bit is not None else raw

    def write(self, servo_id: int, register: str, value: int) -> None:
        """Write one register, encoding sign-magnitude fields."""
        address, size = self._lookup(register)
        sign_bit = SIGN_MAGNITUDE_BITS.get(register)
        raw = encode_sign_magnitude(value, sign_bit) if sign_bit is not None else int(value)
        self._transact(servo_id, INST_WRITE, [address, *_split_le(raw, size)])

    def sync_write(self, register: str, values: dict[int, int]) -> None:
        """Write one register on many servos in a single broadcast frame.

        This is the only way to make several joints start moving together;
        issuing individual writes staggers them by one round-trip each.
        Broadcast frames are unacknowledged, so there is nothing to verify.
        """
        if not values:
            return
        address, size = self._lookup(register)
        sign_bit = SIGN_MAGNITUDE_BITS.get(register)

        params = [address, size]
        for servo_id, value in values.items():
            raw = encode_sign_magnitude(value, sign_bit) if sign_bit is not None else int(value)
            params += [servo_id & 0xFF, *_split_le(raw, size)]

        self._send(BROADCAST_ID, INST_SYNC_WRITE, params)

    # -- convenience -------------------------------------------------------

    def ping(self, servo_id: int) -> bool:
        """True if a servo answers at this ID."""
        try:
            self._transact(servo_id, INST_PING, [])
            return True
        except FeetechError:
            return False

    def scan(self, id_range: range | None = None) -> list[int]:
        """Return the IDs of every servo answering on the bus."""
        return [i for i in (id_range or range(MAX_ID + 1)) if self.ping(i)]

    def set_torque(self, servo_id: int, enabled: bool) -> None:
        self.write(servo_id, "Torque_Enable", 1 if enabled else 0)

    def set_torque_all(self, servo_ids, enabled: bool) -> None:
        self.sync_write("Torque_Enable", {i: 1 if enabled else 0 for i in servo_ids})

    def model_number(self, servo_id: int) -> int:
        return self.read(servo_id, "Model_Number")

    def present_position(self, servo_id: int) -> int:
        return self.read(servo_id, "Present_Position")

    def move(self, servo_id: int, position: int, velocity: int | None = None) -> None:
        """Command one servo to a goal position, in encoder counts."""
        if velocity is not None:
            self.write(servo_id, "Goal_Velocity", velocity)
        self.write(servo_id, "Goal_Position", position)

    def move_all(self, positions: dict[int, int]) -> None:
        """Command several servos to goal positions simultaneously."""
        self.sync_write("Goal_Position", positions)
