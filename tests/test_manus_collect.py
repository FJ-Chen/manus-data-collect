"""Unit tests for MANUS full raw data collection, export, and playback loaders."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from manus_collect.recorder import (  # noqa: E402
    ERGONOMICS_NAMES,
    MANUS_SKELETON_LANDMARKS,
    MAX_RAW_DEVICE_SENSORS,
    ManusFullRecorder,
    _canonical_landmark_name,
    capture_manus_session,
    save_manus_capture,
)
from export_manus import export_csv_bundle, summarize_npz  # noqa: E402
from play_manus import load_manus_npz  # noqa: E402


def _make_sample(index: int, *, rate_hz: float = 50.0) -> dict:
    t_ns = 1_000_000_000 + int(index * (1e9 / rate_hz))
    skel = np.zeros((2, len(MANUS_SKELETON_LANDMARKS), 7), dtype=np.float64)
    skel[:, :, 3] = 1.0
    skel[:, :, 0] = np.linspace(0.0, 0.1, len(MANUS_SKELETON_LANDMARKS))
    ergo = np.full((2, len(ERGONOMICS_NAMES)), 10.0 + index, dtype=np.float64)
    raw = np.zeros((2, MAX_RAW_DEVICE_SENSORS, 7), dtype=np.float64)
    raw[:, :, 3] = 1.0
    raw[0, :, :3] = [[0.03, -0.07, -0.06 - 0.005 * index]] * MAX_RAW_DEVICE_SENSORS
    raw[1, :, :3] = [[0.03, +0.07, -0.06 - 0.005 * index]] * MAX_RAW_DEVICE_SENSORS
    return {
        "timestamp_monotonic_ns": t_ns,
        "manus_skeleton_poses": skel,
        "manus_skeleton_present": np.array([True, True]),
        "manus_skeleton_glove_id": np.array([3270019853, 3226541965], dtype=np.int64),
        "manus_skeleton_received_monotonic_ns": np.array([t_ns, t_ns], dtype=np.int64),
        "manus_skeleton_publish_time": np.array([100 + index, 100 + index], dtype=np.int64),
        "manus_ergonomics_angles": ergo,
        "manus_ergonomics_present": np.array([True, True]),
        "manus_ergonomics_received_monotonic_ns": np.array([t_ns, t_ns], dtype=np.int64),
        "manus_ergonomics_publish_time": np.array([101 + index, 101 + index], dtype=np.int64),
        "manus_raw_sensor_poses": raw,
        "manus_raw_sensor_count": np.array([5, 5], dtype=np.int32),
        "manus_raw_device_rotation": np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=np.float64),
        "manus_raw_device_present": np.array([True, True]),
        "manus_raw_device_id": np.array([3270019853, 3226541965], dtype=np.int64),
        "manus_raw_device_received_monotonic_ns": np.array([t_ns, t_ns], dtype=np.int64),
        "manus_raw_device_publish_time": np.array([102 + index, 102 + index], dtype=np.int64),
    }


def test_canonical_landmark_mapping():
    assert _canonical_landmark_name(SimpleNamespace(chainType=13, fingerJointType=0)) == "wrist"
    assert _canonical_landmark_name(SimpleNamespace(chainType=5, fingerJointType=5)) == "thumb_tip"
    assert _canonical_landmark_name(SimpleNamespace(chainType=9, fingerJointType=5)) == "pinky_tip"
    assert _canonical_landmark_name(SimpleNamespace(chainType=6, fingerJointType=2)) == "index_finger_mcp"


def test_ergonomics_user_and_device_callbacks_resolve_sides():
    rec = ManusFullRecorder(stale_after_s=1.0)
    rec._started = True

    class FakeFFI:
        def new(self, ctype):
            if ctype == "RawDeviceData*":
                return SimpleNamespace(
                    id=0,
                    sensorCount=0,
                    sensorData=[
                        SimpleNamespace(
                            position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                            rotation=SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0),
                        )
                        for _ in range(5)
                    ],
                    rotation=SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0),
                )
            raise AssertionError(ctype)

    class FakeLib:
        def CoreSdk_GetRawDeviceData(self, idx, out):
            out.id = 111 if idx == 0 else 222
            out.sensorCount = 5
            for s in range(5):
                out.sensorData[s].position = SimpleNamespace(x=0.05 + 0.01 * s, y=0.0, z=-0.02)
                out.sensorData[s].rotation = SimpleNamespace(w=1.0, x=0.0, y=0.0, z=0.0)
            out.rotation = SimpleNamespace(w=0.0, x=1.0, y=0.0, z=0.0)
            return 0

    rec.ffi = FakeFFI()
    rec.lib = FakeLib()

    imu = [SimpleNamespace(mag=3, acc=3, gyr=3, sys=3) for _ in range(6)]
    landscape = SimpleNamespace(
        gloveDevices=SimpleNamespace(
            gloveCount=2,
            dongleCount=1,
            dongles=[SimpleNamespace(id=99, channel=3, leftGloveID=111, rightGloveID=222)],
            gloves=[
                SimpleNamespace(
                    id=111, side=1, dongleID=99, pairedState=1, batteryPercentage=88,
                    transmissionStrength=-50, isHaptics=False,
                    firmwareVersion=SimpleNamespace(major=3, minor=2, patch=1),
                    iMUCalibrationInfo=imu,
                ),
                SimpleNamespace(
                    id=222, side=2, dongleID=99, pairedState=1, batteryPercentage=77,
                    transmissionStrength=-52, isHaptics=False,
                    firmwareVersion=SimpleNamespace(major=3, minor=2, patch=1),
                    iMUCalibrationInfo=imu,
                ),
            ],
        ),
        users=SimpleNamespace(
            userCount=1,
            users=[SimpleNamespace(id=7, leftGloveID=111, rightGloveID=222)],
        ),
    )
    rec._on_landscape(landscape)
    rec._on_raw_device_data(SimpleNamespace(rawDeviceDataCount=2, publishTime=SimpleNamespace(time=123)))
    rec._on_ergonomics(
        SimpleNamespace(
            publishTime=SimpleNamespace(time=124),
            dataCount=1,
            data=[SimpleNamespace(id=7, isUserID=True, data=list(range(40)))],
        )
    )

    snap = rec.read_latest()
    assert snap["manus_raw_device_present"].tolist() == [True, True]
    assert snap["manus_ergonomics_present"].tolist() == [True, True]
    assert snap["manus_raw_sensor_count"].tolist() == [5, 5]
    assert snap["manus_raw_device_rotation"][0].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert snap["manus_ergonomics_angles"][0, 0] == 0.0
    assert snap["manus_ergonomics_angles"][1, 0] == 20.0
    meta = rec.metadata()
    assert meta["gloves"]["111"]["battery_percentage"] == 88


def test_capture_save_export_csv_and_load_playback():
    class FakeRecorder:
        def __init__(self):
            self.closed = False
            self.step = 0

        def init(self):
            pass

        def read_latest(self):
            s = _make_sample(self.step)
            self.step += 1
            return s

        def metadata(self):
            return {"gloves": {"3270019853": {"side": "left"}}}

        def close(self):
            self.closed = True

    now = [0.0]
    rec = FakeRecorder()
    with tempfile.TemporaryDirectory() as td:
        npz_path = Path(td) / "capture.npz"
        count = capture_manus_session(
            npz_path,
            seconds=0.1,
            timeout=5.0,
            rate_hz=50.0,
            require_both=True,
            recorder=rec,
            clock=lambda: now[0],
            sleep=lambda d: now.__setitem__(0, now[0] + max(d, 0.04)),
        )
        assert count >= 3
        assert rec.closed
        assert npz_path.with_suffix(".meta.json").is_file()

        summary = summarize_npz(npz_path)
        assert summary["frames"] == count
        assert summary["raw_6dof_max_sensors_lr"] == [5, 5]

        loaded = load_manus_npz(npz_path)
        assert loaded.frame_count == count
        assert loaded.raw_sensor_poses.shape == (count, 2, 5, 7)

        csv_dir = Path(td) / "csv"
        files = export_csv_bundle(npz_path, csv_dir)
        assert (csv_dir / "raw_fingertip_6dof.csv").is_file()
        assert (csv_dir / "glove_imu_rotation.csv").is_file()
        assert (csv_dir / "ergonomics_angles.csv").is_file()
        assert (csv_dir / "skeleton_landmarks.csv").is_file()
        assert (csv_dir / "summary.json").is_file()

        with (csv_dir / "raw_fingertip_6dof.csv").open() as f:
            rows = list(csv.reader(f))
        assert len(rows) == 1 + count * 2 * 5

        with pytest.raises(FileExistsError):
            save_manus_capture(npz_path, [_make_sample(0)])
