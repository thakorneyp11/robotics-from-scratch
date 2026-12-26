"""The serial protocol and client, against Luwu's published examples and the fake dog."""

import struct
import time
from dataclasses import replace

import numpy as np
import pytest
from rfs10.core import dog
from rfs10.link import client, fake_dog
from rfs10.link import protocol as p


def hexed(b: bytes) -> str:
    return b.hex(" ").upper()


def telemetry(angles=None, battery=80, rpy=(1.0, -2.0, 30.0)) -> bytes:
    angles = np.linspace(-50, 50, 16) if angles is None else angles
    return p.encode_telemetry(
        battery, rpy, (0.1, 0.2, 9.8), (1, 2, 3), angles, [0] * 16, [0] * 4, [7, -8, 9, 0]
    )


# the complete requests printed in api_en.md section 7
@pytest.mark.parametrize(
    ("made", "published"),
    [
        (p.read_version(), "55 00 09 02 07 0A E3 00 AA"),
        (p.set_baud(1), "55 00 09 01 02 01 F2 00 AA"),
        (p.stream(True), "55 00 09 01 08 01 EC 00 AA"),
        (p.stream(False), "55 00 09 01 08 00 ED 00 AA"),
        (p.wheels_stop(), "55 00 0C 01 B1 80 80 80 80 41 00 AA"),
        (p.read_imu(1, 2, 3), "55 00 0B 04 3C 01 02 03 AE 00 AA"),
        (p.read_joints(), "55 00 09 04 28 FF CB 00 AA"),
    ],
)
def test_requests_match_the_published_bytes(made, published):
    assert hexed(made) == published


def test_telemetry_fields_land_at_the_documented_offsets():
    raw = telemetry()
    assert len(raw) == 254 and raw[2] == 80
    assert struct.unpack_from("<3f", raw, 22) == pytest.approx((1, -2, 30))  # RPY
    assert struct.unpack_from("<f", raw, 58)[0] == pytest.approx(-50)  # servo 11
    assert struct.unpack_from("<4i", raw, 202) == (7, -8, 9, 0)
    t = p.decode_telemetry(raw)
    assert t.battery == 80 and t.angle_deg[54] == pytest.approx(50) and t.wheel_counts[20] == -8


@pytest.mark.parametrize("chunk", [1, 7, 100, 4096])
def test_parser_separates_telemetry_and_replies_in_any_chunking(chunk):
    # an angle whose float bytes contain 55 00 and 00 AA, i.e. a fake header and a fake tail
    tricky = np.linspace(-50, 50, 16)
    tricky[3] = struct.unpack("<f", b"\x55\x00\x12\x42")[0]
    tricky[4] = struct.unpack("<f", b"\x01\x00\xaa\x41")[0]
    # battery 18 = 0x12 and 20 = 0x14 are the values that look most like a reply's command
    reply = p.frame(p.REPLY, 0x07, b"MW-1.2.3\0\0")
    wire = telemetry(tricky, 18) + reply + telemetry(tricky, 20) + p.SHUTDOWN + telemetry(tricky, 0)
    parser, got = p.Parser(), []
    for i in range(0, len(wire), chunk):
        got += parser.feed(wire[i : i + chunk])
    assert [type(g).__name__ for g in got] == [
        "Telemetry", "Reply", "Telemetry", "Reply", "Telemetry"]  # fmt: skip
    assert [g.battery for g in got if isinstance(g, p.Telemetry)] == [18, 20, 0]
    assert parser.skipped == 0


def test_parser_recovers_after_joining_mid_frame_and_after_noise():
    parser = p.Parser()
    tricky = np.linspace(-50, 50, 16)
    tricky[8] = struct.unpack("<f", b"\x55\x00\x12\x42")[0]
    wire = telemetry(tricky)[100:] + telemetry(battery=41) + b"\x55\x00\x99" + telemetry(battery=42)
    got = parser.feed(wire + telemetry(battery=43) + telemetry(battery=44))
    assert [g.battery for g in got][-2:] == [43, 44]
    assert {41, 42} & {g.battery for g in got}
    assert all(isinstance(g, p.Telemetry) for g in got)


def test_a_damaged_reply_is_dropped():
    bad = bytearray(p.frame(p.REPLY_MAIN, 40, p.floats({11: 12.0})))
    bad[7] ^= 0x10
    assert p.Parser().feed(bytes(bad) + p.frame(p.REPLY, 1, b"\x50")) == [
        p.Reply(p.REPLY, 1, b"\x50")
    ]


def test_telemetry_that_cannot_be_real_is_dropped():
    angles = np.zeros(16)
    angles[0] = np.nan
    assert p.decode_telemetry(telemetry(angles)) is None
    angles[0] = 1e6
    assert p.decode_telemetry(telemetry(angles)) is None


# --- the client against the fake dog ----------------------------------------------------------
FOLDED = {12: 57.3, 22: 57.3, 32: 57.3, 42: 57.3, 53: -60.0, 52: 60.0}


@pytest.fixture
def fake():
    with fake_dog.FakeDog(seed_angles=FOLDED) as f:
        yield f


def wait_for(condition, seconds=2.0):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


def sent(fake) -> list[tuple[int, int, bytes]]:
    return [(f[3], f[4], f[5:-3]) for _, f in fake.received]


def test_watcher_reads_everything_and_never_writes_a_motion(fake):
    with client.Watcher(client.SerialPort(fake.path)) as d:
        assert d.version() == "MW-FAKE"
        assert d.joints()[12] == pytest.approx(57.3)
        d.fast(1)
        d.start_stream()
        wait_for(lambda: d.poll(0.05) is not None and d.frames > 5)
        assert d.latest.angle_deg[53] == pytest.approx(-60.0)
    wait_for(lambda: not fake.streaming)
    writes = {(c, a) for c, a, _ in sent(fake) if c not in (p.READ, p.READ_MAIN)}
    assert writes == {(p.WRITE, 0x02), (p.WRITE, 0x08)}  # baud and stream, nothing else
    assert fake.mode == "body"


def test_reads_still_answer_while_streaming(fake):
    with client.Watcher(client.SerialPort(fake.path)) as d:
        d.start_stream()
        start, asked = d.frames, 0
        while d.frames < start + 4:
            assert d.joints()[12] == pytest.approx(57.3)
            asked += 1
        assert asked > 4 and d.parser.skipped == 0


def test_begin_stops_the_wheels_first_and_moves_nothing(fake):
    fake.wheels = [0.5] * 4
    fake.goal[12] = 10.0  # an old target the firmware would jump to
    fake.enabled = dict.fromkeys(fake.enabled, False)
    with client.Mover(client.SerialPort(fake.path)) as d:
        d.begin()
        wait_for(lambda: fake.mode == "joint" and all(fake.enabled.values()))
        time.sleep(0.1)
        assert fake.wheels == [0.0] * 4
        assert fake.angle[12] == pytest.approx(57.3, abs=0.01)
        log = [(c, a) for c, a, _ in sent(fake)]
        order = [(p.WRITE_MAIN, 20), (p.WRITE, 0xB1), (p.WRITE_MAIN, 40), (p.WRITE, 0x20)]
        assert [log.index(x) for x in order] == sorted(log.index(x) for x in order)
    wait_for(lambda: not any(fake.enabled.values()))  # leaving the block releases them


def test_move_is_gated_by_range_and_step(fake):
    with client.Mover(client.SerialPort(fake.path)) as d:
        with pytest.raises(client.Stopped):
            d.move({12: 58.0})  # no begin() yet
        d.begin()
        d.move({12: 59.0})
        wait_for(lambda: abs(fake.angle[12] - 59.0) < 0.01)
        with pytest.raises(ValueError, match="more than one step"):
            d.move({12: 70.0})
        with pytest.raises(ValueError, match="not one we command"):
            d.move({51: 1.0})
        d.target[13] = 31.0
        with pytest.raises(ValueError, match="outside"):
            d.move({13: 33.0})
        with pytest.raises(ValueError):
            d.move({12: float("nan")})
        assert fake.goal[12] == pytest.approx(59.0)


@pytest.mark.parametrize("fault", ["silent", "tipped", "shutdown"])
def test_faults_release_every_servo(fake, fault):
    with client.Mover(client.SerialPort(fake.path)) as d:
        d.begin()
        wait_for(lambda: all(fake.enabled.values()))
        if fault == "silent":
            fake.stream_blocked = True
        elif fault == "tipped":
            fake.rpy = [60.0, 0.0, 0.0]
        else:
            fake.noise = p.SHUTDOWN
        time.sleep(0.25)
        with pytest.raises(client.Stopped):
            d.move({12: 58.0})
        wait_for(lambda: not any(fake.enabled.values()))
        with pytest.raises(client.Stopped):  # and stays stopped
            d.move({12: 58.0})


def test_an_exception_in_the_callers_code_releases_the_servos(fake):
    with pytest.raises(KeyError), client.Mover(client.SerialPort(fake.path)) as d:
        d.begin()
        raise KeyError("bug")
    wait_for(lambda: not any(fake.enabled.values()))


def test_every_commandable_servo_has_limits_inside_the_firmwares():
    limits = client.safe_limits()
    assert set(limits) == {s.id for s in dog.SERVOS if s.joint}
    for i, (lo, hi) in limits.items():
        flo, fhi = dog.BY_ID[i].firmware_deg
        assert flo <= lo < hi <= fhi


# --- the three sets of limits ------------------------------------------------------------------
LYING = [90.0, 0.0, 0.0]  # on its side


def test_first_releases_a_lying_dog_and_recovery_does_not(fake):
    fake.rpy = LYING
    with client.Mover(client.SerialPort(fake.path)) as d:
        with pytest.raises(client.Stopped, match="tilted 90"):
            d.begin()
    with client.Mover(client.SerialPort(fake.path), rules=client.RECOVERY) as d:
        d.begin()
        assert d.move({12: 61.0}) == {12: 61.0}  # 3.7 degrees: more than FIRST's step, inside 5
        wait_for(lambda: abs(fake.angle[12] - 61.0) < 0.01)


@pytest.mark.parametrize("rules", [client.RECOVERY, client.WITH_CATCH])
@pytest.mark.parametrize("fault", ["silent", "shutdown"])
def test_recovery_still_releases_when_blind_or_shutting_down(fake, fault, rules):
    fake.rpy = LYING
    with client.Mover(client.SerialPort(fake.path), rules=rules) as d:
        d.begin()
        wait_for(lambda: all(fake.enabled.values()))
        if fault == "silent":
            fake.stream_blocked = True
        else:
            fake.noise = p.SHUTDOWN
        time.sleep(0.25)
        with pytest.raises(client.Stopped):
            d.move({12: 58.0}, fast=True)
        wait_for(lambda: not any(fake.enabled.values()))


def test_recovery_cuts_a_target_short_instead_of_refusing_it(fake):
    with client.Mover(client.SerialPort(fake.path), rules=client.RECOVERY) as d:
        d.begin()
        assert d.move({12: 90.0}) == {12: pytest.approx(57.3 + 5.0)}  # one step at most
        lo, hi = d.limits[12]
        while d.target[12] < hi:
            d.move({12: 1000.0})
        assert d.target[12] == pytest.approx(hi)
        wait_for(lambda: abs(fake.goal[12] - hi) < 0.01)
        with pytest.raises(ValueError, match="not an angle"):
            d.move({12: float("nan")})
        with pytest.raises(ValueError, match="not one we command"):
            d.move({51: 1.0})


def test_a_target_outside_the_range_is_walked_back_in_steps(fake):
    with client.Mover(client.SerialPort(fake.path), rules=client.RECOVERY) as d:
        d.begin()
        lo, hi = d.limits[12]
        d.target[12] = hi + 12.0  # where begin() found a servo pushed past the range
        sent_now = d.move({12: hi + 12.0})[12]
        assert sent_now == pytest.approx(hi + 7.0)  # back towards the range by one step, no jump


def test_large_steps_only_with_catch_and_only_inside_one_window(fake):
    big = {12: 57.3 - 60.0}
    with client.Mover(client.SerialPort(fake.path)) as d:  # FIRST
        d.begin()
        with pytest.raises(ValueError, match="more than one step"):
            d.move(big, fast=True)
    with client.Mover(client.SerialPort(fake.path), rules=client.RECOVERY) as d:
        d.begin()
        assert d.move(big, fast=True) == {12: pytest.approx(57.3 - 5.0)}
    rules = replace(client.WITH_CATCH, fast_s=0.3, fast_gap_s=1.0)
    with client.Mover(client.SerialPort(fake.path), rules=rules) as d:
        d.begin()
        assert d.move(big, fast=True) == big  # the window opens
        assert d.move({12: 57.3}, fast=True) == {12: 57.3}  # and stays open for fast_s
        assert d.move(big) == {12: pytest.approx(57.3 - 5.0)}  # an ordinary move stays ordinary
        time.sleep(0.35)
        assert d.move(big, fast=True) == {12: pytest.approx(52.3 - 5.0)}  # closed, too soon
        time.sleep(0.7)
        assert d.move(big, fast=True) == big  # a new window, fast_gap_s after the first
