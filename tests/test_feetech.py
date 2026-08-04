"""Protocol-level tests for the Feetech STS/SMS driver.

The golden byte sequences are derived by hand from the frame definition
(``FF FF ID LEN INST P.. CHK``, ``LEN = nparams + 2``, ``CHK = ~sum(ID..P)``)
rather than captured from this implementation, so they fail if the framing
drifts.
"""

import pytest

from hand_control import feetech
from hand_control.feetech import (
    FeetechBus,
    FeetechError,
    decode_sign_magnitude,
    encode_sign_magnitude,
)


# --------------------------------------------------------------------------
# A fake servo on a fake serial port
# --------------------------------------------------------------------------

class FakeSerial:
    """Minimal STS servo emulator speaking the real wire format."""

    def __init__(self, port, baudrate, timeout=None, registers=None, present_ids=(1,)):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.present_ids = set(present_ids)
        self.registers = dict(registers or {})
        self.sent = []            # every frame written by the driver
        self._rx = bytearray()
        self.error_byte = 0

    # -- serial.Serial surface used by the driver --------------------------
    @property
    def in_waiting(self):
        return len(self._rx)

    def reset_input_buffer(self):
        self._rx.clear()

    def reset_output_buffer(self):
        pass

    def flush(self):
        pass

    def close(self):
        pass

    def read(self, n):
        chunk = bytes(self._rx[:n])
        del self._rx[:n]
        return chunk

    def write(self, frame):
        self.sent.append(bytes(frame))
        self._respond(bytes(frame))
        return len(frame)

    # -- emulation ---------------------------------------------------------
    def _reply(self, servo_id, params=b""):
        body = [servo_id, len(params) + 2, self.error_byte, *params]
        self._rx.extend(bytes([0xFF, 0xFF, *body, (~sum(body)) & 0xFF]))

    def _respond(self, frame):
        servo_id, _length, inst = frame[2], frame[3], frame[4]
        params = frame[5:-1]

        if servo_id == feetech.BROADCAST_ID:
            return  # sync-write is unacknowledged
        if servo_id not in self.present_ids:
            return  # silence, like an absent servo

        if inst == feetech.INST_PING:
            self._reply(servo_id)
        elif inst == feetech.INST_READ:
            addr, size = params[0], params[1]
            value = self.registers.get(addr, 0)
            self._reply(servo_id, bytes([value & 0xFF, (value >> 8) & 0xFF][:size]))
        elif inst == feetech.INST_WRITE:
            addr, data = params[0], params[1:]
            self.registers[addr] = data[0] if len(data) == 1 else data[0] | (data[1] << 8)
            self._reply(servo_id)


@pytest.fixture
def bus(monkeypatch):
    """A FeetechBus wired to a fake servo at id 1."""
    fake = {}

    def factory(port, baudrate, timeout=None):
        fake["serial"] = FakeSerial(
            port, baudrate, timeout,
            registers={3: 777, 56: 2048, 62: 121, 63: 34},
        )
        return fake["serial"]

    monkeypatch.setattr(feetech.serial, "Serial", factory)
    b = FeetechBus("/dev/fake", 1_000_000).open()
    b.fake = fake["serial"]
    return b


# --------------------------------------------------------------------------
# Framing
# --------------------------------------------------------------------------

def test_ping_frame_bytes(bus):
    bus.ping(1)
    assert bus.fake.sent[0] == bytes([0xFF, 0xFF, 0x01, 0x02, 0x01, 0xFB])


def test_read_frame_bytes(bus):
    bus.read(1, "Present_Position")
    # addr 56 (0x38), size 2
    assert bus.fake.sent[0] == bytes([0xFF, 0xFF, 0x01, 0x04, 0x02, 0x38, 0x02, 0xBE])


def test_write_frame_bytes_are_little_endian(bus):
    bus.write(1, "Goal_Position", 2048)
    # addr 42 (0x2A), value 0x0800 low byte first
    assert bus.fake.sent[0] == bytes([0xFF, 0xFF, 0x01, 0x05, 0x03, 0x2A, 0x00, 0x08, 0xC4])


def test_sync_write_frame_bytes(bus):
    bus.sync_write("Goal_Position", {1: 100, 2: 200})
    assert bus.fake.sent[0] == bytes(
        [0xFF, 0xFF, 0xFE, 0x0A, 0x83, 0x2A, 0x02,
         0x01, 0x64, 0x00,
         0x02, 0xC8, 0x00,
         0x19]
    )


def test_sync_write_of_nothing_sends_nothing(bus):
    bus.sync_write("Goal_Position", {})
    assert bus.fake.sent == []


# --------------------------------------------------------------------------
# Round trips
# --------------------------------------------------------------------------

def test_read_returns_register_value(bus):
    assert bus.read(1, "Model_Number") == 777
    assert bus.read(1, "Present_Position") == 2048
    assert bus.read(1, "Present_Temperature") == 34


def test_write_then_read_round_trip(bus):
    bus.write(1, "Goal_Position", 1234)
    assert bus.read(1, "Goal_Position") == 1234


def test_ping_distinguishes_present_from_absent(bus):
    assert bus.ping(1) is True
    assert bus.ping(9) is False


def test_scan_finds_only_present_servos(bus):
    bus.fake.present_ids = {1, 4}
    assert bus.scan(range(0, 8)) == [1, 4]


def test_servo_error_bits_are_raised(bus):
    bus.fake.error_byte = 0x04 | 0x20
    with pytest.raises(FeetechError, match="overheat"):
        bus.read(1, "Present_Position")


def test_missing_servo_raises_after_retries(bus):
    with pytest.raises(FeetechError, match="no status packet"):
        bus.read(7, "Present_Position")


def test_corrupt_leading_bytes_are_resynchronised(bus):
    """A stale partial frame must not desync the next read."""
    original_respond = bus.fake._respond

    def noisy(frame):
        bus.fake._rx.extend(b"\x00\xff\x13")  # junk ahead of the real reply
        original_respond(frame)

    bus.fake._respond = noisy
    assert bus.read(1, "Present_Position") == 2048


def test_unknown_register_lists_valid_names(bus):
    with pytest.raises(KeyError, match="Present_Position"):
        bus.read(1, "Not_A_Register")


def test_using_a_closed_bus_is_an_error():
    with pytest.raises(FeetechError, match="not open"):
        FeetechBus("/dev/fake").read(1, "Present_Position")


# --------------------------------------------------------------------------
# Sign-magnitude encoding
# --------------------------------------------------------------------------

@pytest.mark.parametrize("value,bit", [(0, 15), (1, 15), (-1, 15), (2047, 15),
                                       (-2047, 15), (-500, 10), (500, 10),
                                       (-1000, 11)])
def test_sign_magnitude_round_trip(value, bit):
    assert decode_sign_magnitude(encode_sign_magnitude(value, bit), bit) == value


def test_sign_magnitude_sets_the_sign_bit_not_twos_complement():
    assert encode_sign_magnitude(-100, 15) == 100 | (1 << 15)
    assert encode_sign_magnitude(100, 15) == 100


def test_sign_magnitude_rejects_overflow():
    with pytest.raises(ValueError, match="does not fit"):
        encode_sign_magnitude(40000, 15)


def test_negative_position_round_trips_over_the_wire(bus):
    bus.write(1, "Homing_Offset", -300)
    assert bus.read(1, "Homing_Offset") == -300


def test_only_declared_registers_use_sign_magnitude():
    # Present_Voltage is a plain unsigned byte; treating it as signed would
    # turn a 12.1 V reading into a negative number.
    assert "Present_Voltage" not in feetech.SIGN_MAGNITUDE_BITS
    assert feetech.SIGN_MAGNITUDE_BITS["Present_Load"] == 10
