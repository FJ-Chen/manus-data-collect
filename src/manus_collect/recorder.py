"""Capture all raw MANUS Core 3.2.1 streams (skeleton, ergonomics, fingertip 6DoF, glove IMU, landscape)."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable

import numpy as np


DEFAULT_MANUS_SDK_PATH = Path(
    os.environ.get("MANUS_SDK_PATH", "/home/lenovo/下载/MANUS_Core_3.2.1_SDK_Linux/Python")
)
MANUS_SIDES = ("left", "right")
FINGERTIP_NAMES = ("thumb", "index", "middle", "ring", "pinky")
MAX_RAW_DEVICE_SENSORS = len(FINGERTIP_NAMES)

MANUS_SKELETON_LANDMARKS = (
    "wrist",
    "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
    "index_finger_mcp", "index_finger_pip", "index_finger_dip", "index_finger_tip",
    "middle_finger_mcp", "middle_finger_pip", "middle_finger_dip", "middle_finger_tip",
    "ring_finger_mcp", "ring_finger_pip", "ring_finger_dip", "ring_finger_tip",
    "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
)
_LANDMARK_INDEX = {name: index for index, name in enumerate(MANUS_SKELETON_LANDMARKS)}

ERGONOMICS_NAMES = (
    "thumb_cmc_spread", "thumb_cmc_stretch", "thumb_mcp_stretch", "thumb_ip_stretch",
    "index_mcp_spread", "index_mcp_stretch", "index_pip_stretch", "index_dip_stretch",
    "middle_mcp_spread", "middle_mcp_stretch", "middle_pip_stretch", "middle_dip_stretch",
    "ring_mcp_spread", "ring_mcp_stretch", "ring_pip_stretch", "ring_dip_stretch",
    "pinky_mcp_spread", "pinky_mcp_stretch", "pinky_pip_stretch", "pinky_dip_stretch",
)
NUM_ERGONOMICS_PER_HAND = len(ERGONOMICS_NAMES)

_SIDE_FROM_ENUM = {1: "left", 2: "right"}
_FINGER_PREFIX = {
    5: "thumb",
    6: "index_finger",
    7: "middle_finger",
    8: "ring_finger",
    9: "pinky",
}
_JOINT_SUFFIX = {
    2: "mcp",
    3: "pip",
    4: "dip",
    5: "tip",
}


def _enum_value(value: Any) -> int:
    return int(getattr(value, "value", value))


def _canonical_landmark_name(info: Any) -> str | None:
    chain = _enum_value(info.chainType)
    if chain == 13:
        return "wrist"
    prefix = _FINGER_PREFIX.get(chain)
    joint = _enum_value(info.fingerJointType)
    if prefix == "thumb":
        suffix = {1: "cmc", 2: "mcp", 4: "ip", 5: "tip"}.get(joint)
    else:
        suffix = _JOINT_SUFFIX.get(joint)
    if prefix is None or suffix is None:
        return None
    return f"{prefix}_{suffix}"


def _node_id(value: Any) -> int:
    return int(getattr(value, "nodeId", getattr(value, "id", -1)))


@dataclass
class _SideSkeleton:
    glove_id: int
    poses: np.ndarray  # (21, 7) [x, y, z, qw, qx, qy, qz]
    publish_time: int
    received_monotonic_ns: int


@dataclass
class _RawDeviceSnapshot:
    device_id: int
    sensor_count: int
    sensor_poses: np.ndarray  # (5, 7) [x, y, z, qw, qx, qy, qz]
    device_rotation: np.ndarray  # (4,) [qw, qx, qy, qz]
    publish_time: int
    received_monotonic_ns: int


@dataclass
class _ErgonomicsSnapshot:
    angles: np.ndarray  # (20,) float64 degrees/radians reported by Core
    source_id: int
    is_user_id: bool
    publish_time: int
    received_monotonic_ns: int


class ManusFullRecorder:
    """Subscribe to all MANUS Core 3.2.1 raw streams in one Integrated SDK session."""

    def __init__(
        self,
        sdk_path: str | Path | None = None,
        *,
        stale_after_s: float = 0.5,
        coordinate_world: bool = True,
    ):
        self.sdk_path = Path(sdk_path).expanduser() if sdk_path is not None else DEFAULT_MANUS_SDK_PATH
        self.stale_after_s = float(stale_after_s)
        if not math.isfinite(self.stale_after_s) or self.stale_after_s <= 0:
            raise ValueError("stale_after_s must be finite and positive")
        self.coordinate_world = bool(coordinate_world)

        self.ffi = self.lib = self.enums = self.wrapper = None
        self._lock = threading.Lock()
        self._stopping = False
        self._started = False

        self._glove_side_by_id: dict[int, str] = {}
        self._user_gloves_by_id: dict[int, tuple[int, int]] = {}
        self._landscape_info: dict[str, Any] = {"dongles": {}, "gloves": {}, "users": {}}
        self._skeleton_by_side: dict[str, _SideSkeleton] = {}
        self._raw_device_by_id: dict[int, _RawDeviceSnapshot] = {}
        self._ergonomics_by_side: dict[str, _ErgonomicsSnapshot] = {}

    @staticmethod
    def _ok(result: Any) -> bool:
        return int(result) == 0

    def init(self) -> None:
        if self._started:
            return
        if not self.sdk_path.is_dir():
            raise ImportError(f"MANUS SDK Python path does not exist: {self.sdk_path}")
        sdk_dir = str(self.sdk_path.resolve())
        if sdk_dir not in sys.path:
            sys.path.insert(0, sdk_dir)
        try:
            sdk = importlib.import_module("manus_sdk")
            self.enums = importlib.import_module("manus_sdk.generated._enums")
        except (ImportError, OSError) as error:
            raise ImportError(
                f"Unable to load MANUS Python SDK 3.2.1 from {self.sdk_path}: {error}"
            ) from error
        self.ffi, self.lib = sdk.ffi, sdk.lib
        if self.ffi is None or self.lib is None:
            raise ImportError("MANUS CFFI bindings are not built or loadable")

        result = self.lib.CoreSdk_InitializeIntegrated()
        if not self._ok(result):
            raise RuntimeError(
                f"MANUS Integrated initialization failed ({int(result)}); "
                "verify SDK path, Integrated license dongle, and Linux features"
            )
        self._stopping = False
        try:
            self.wrapper = sdk.ManusSDK()
            for name, reg_fn in (
                ("landscape", lambda: self.wrapper.register_landscape_callback(self._on_landscape)),
                ("raw skeleton", lambda: self.wrapper.register_raw_skeleton_callback(self._on_raw_skeleton)),
                ("ergonomics", lambda: self.wrapper.register_ergonomics_callback(self._on_ergonomics)),
                ("raw device data", lambda: self.wrapper.register_raw_device_data_callback(self._on_raw_device_data)),
            ):
                res = reg_fn()
                if not self._ok(res):
                    raise RuntimeError(f"MANUS {name} callback registration failed ({int(res)})")

            coordinate = self.ffi.new("CoordinateSystemVUH*")
            coordinate.view = self.enums.AxisView.XFromViewer
            coordinate.up = self.enums.AxisPolarity.PositiveZ
            coordinate.handedness = self.enums.Side.Right
            coordinate.unitScale = 1.0
            result = self.lib.CoreSdk_InitializeCoordinateSystemWithVUH(
                coordinate[0], self.coordinate_world
            )
            if not self._ok(result):
                raise RuntimeError(f"MANUS coordinate initialization failed ({int(result)})")

            host = None
            for _ in range(10):
                result = self.lib.CoreSdk_LookForHosts(1, False)
                if not self._ok(result):
                    raise RuntimeError(f"MANUS host discovery failed ({int(result)})")
                count = self.ffi.new("uint32_t*")
                result = self.lib.CoreSdk_GetNumberOfAvailableHostsFound(count)
                if not self._ok(result):
                    raise RuntimeError(f"MANUS host count failed ({int(result)})")
                if count[0]:
                    hosts = self.ffi.new("ManusHost[]", count[0])
                    result = self.lib.CoreSdk_GetAvailableHostsFound(hosts, count[0])
                    if not self._ok(result):
                        raise RuntimeError(f"MANUS host list failed ({int(result)})")
                    host = hosts[0]
                    break
            if host is None:
                raise RuntimeError("MANUS Integrated host not found after 10 seconds")
            result = self.lib.CoreSdk_ConnectToHost(host)
            if not self._ok(result):
                raise RuntimeError(f"MANUS Integrated host connection failed ({int(result)})")

            result = self.lib.CoreSdk_SetRawSkeletonHandMotion(self.enums.HandMotion.Auto)
            if not self._ok(result):
                raise RuntimeError(f"MANUS hand motion setup failed ({int(result)})")
            self._started = True
        except BaseException:
            self.close()
            raise

    def _on_landscape(self, landscape: Any) -> None:
        if self._stopping:
            return
        try:
            glove_count = int(landscape.gloveDevices.gloveCount)
            dongle_count = int(landscape.gloveDevices.dongleCount)
            user_count = int(landscape.users.userCount)
            if not (0 <= glove_count <= 32 and 0 <= dongle_count <= 32 and 0 <= user_count <= 16):
                return

            side_map: dict[int, str] = {}
            gloves_meta: dict[str, Any] = {}
            for i in range(glove_count):
                g = landscape.gloveDevices.gloves[i]
                gid = int(g.id)
                side = _SIDE_FROM_ENUM.get(_enum_value(g.side))
                if side is not None:
                    side_map[gid] = side
                imu_cal = [
                    {
                        "mag": int(g.iMUCalibrationInfo[k].mag),
                        "acc": int(g.iMUCalibrationInfo[k].acc),
                        "gyr": int(g.iMUCalibrationInfo[k].gyr),
                        "sys": int(g.iMUCalibrationInfo[k].sys),
                    }
                    for k in range(6)
                ]
                gloves_meta[str(gid)] = {
                    "id": gid,
                    "side": side or f"enum:{_enum_value(g.side)}",
                    "dongle_id": int(g.dongleID),
                    "paired_state": _enum_value(g.pairedState),
                    "battery_percentage": int(g.batteryPercentage),
                    "transmission_strength": int(g.transmissionStrength),
                    "is_haptics": bool(g.isHaptics),
                    "firmware_version": (
                        f"{int(g.firmwareVersion.major)}."
                        f"{int(g.firmwareVersion.minor)}."
                        f"{int(g.firmwareVersion.patch)}"
                    ),
                    "imu_calibration": imu_cal,
                }

            dongles_meta: dict[str, Any] = {}
            for i in range(dongle_count):
                d = landscape.gloveDevices.dongles[i]
                did = int(d.id)
                dongles_meta[str(did)] = {
                    "id": did,
                    "channel": int(d.channel),
                    "left_glove_id": int(d.leftGloveID),
                    "right_glove_id": int(d.rightGloveID),
                }

            users_map: dict[int, tuple[int, int]] = {}
            users_meta: dict[str, Any] = {}
            for i in range(user_count):
                u = landscape.users.users[i]
                uid = int(u.id)
                l_id, r_id = int(u.leftGloveID), int(u.rightGloveID)
                users_map[uid] = (l_id, r_id)
                if l_id > 0:
                    side_map[l_id] = "left"
                if r_id > 0:
                    side_map[r_id] = "right"
                users_meta[str(uid)] = {
                    "id": uid,
                    "left_glove_id": l_id,
                    "right_glove_id": r_id,
                }

            with self._lock:
                self._glove_side_by_id.update(side_map)
                self._user_gloves_by_id.update(users_map)
                self._landscape_info["gloves"].update(gloves_meta)
                self._landscape_info["dongles"].update(dongles_meta)
                self._landscape_info["users"].update(users_meta)
        except Exception:
            pass

    def _on_raw_skeleton(self, stream_info: Any) -> None:
        if self._stopping:
            return
        receipt = time.monotonic_ns()
        publish_time = int(stream_info.publishTime.time)
        parsed: list[tuple[str, _SideSkeleton]] = []
        for index in range(int(stream_info.skeletonsCount)):
            info = self.ffi.new("RawSkeletonInfo*")
            if not self._ok(self.lib.CoreSdk_GetRawSkeletonInfo(index, info)):
                continue
            count = int(info.nodesCount)
            if count <= 0:
                continue
            nodes = self.ffi.new("SkeletonNode[]", count)
            if not self._ok(self.lib.CoreSdk_GetRawSkeletonData(index, nodes, count)):
                continue
            metadata = self.ffi.new("NodeInfo[]", count)
            glove_id = int(info.gloveId)
            if not self._ok(self.lib.CoreSdk_GetRawSkeletonNodeInfoArray(glove_id, metadata, count)):
                continue
            side = _SIDE_FROM_ENUM.get(_enum_value(metadata[0].side))
            if side is None:
                continue
            info_by_id = {_node_id(item): item for item in metadata}
            poses = np.full((len(MANUS_SKELETON_LANDMARKS), 7), np.nan, dtype=np.float64)
            for node in nodes:
                node_info = info_by_id.get(_node_id(node))
                if node_info is None:
                    continue
                name = _canonical_landmark_name(node_info)
                idx = _LANDMARK_INDEX.get(name) if name is not None else None
                if idx is None:
                    continue
                t = node.transform
                vals = (
                    float(t.position.x), float(t.position.y), float(t.position.z),
                    float(t.rotation.w), float(t.rotation.x), float(t.rotation.y), float(t.rotation.z),
                )
                if all(math.isfinite(v) for v in vals):
                    poses[idx] = vals
            if np.isfinite(poses).all():
                parsed.append((side, _SideSkeleton(glove_id, poses, publish_time, receipt)))
        if parsed:
            with self._lock:
                for side, snap in parsed:
                    self._glove_side_by_id[snap.glove_id] = side
                    self._skeleton_by_side[side] = snap

    def _on_ergonomics(self, stream: Any) -> None:
        if self._stopping:
            return
        receipt = time.monotonic_ns()
        publish_time = int(stream.publishTime.time)
        with self._lock:
            side_map = dict(self._glove_side_by_id)
            user_map = dict(self._user_gloves_by_id)
        parsed: list[tuple[str, _ErgonomicsSnapshot]] = []
        count = int(stream.dataCount)
        for index in range(count):
            entry = stream.data[index]
            entry_id = int(entry.id)
            is_user_id = bool(entry.isUserID)
            raw_vals = np.asarray([float(entry.data[k]) for k in range(40)], dtype=np.float64)
            if is_user_id:
                l_id, r_id = user_map.get(entry_id, (0, 0))
                left_vals = raw_vals[:NUM_ERGONOMICS_PER_HAND]
                right_vals = raw_vals[NUM_ERGONOMICS_PER_HAND:40]
                if (l_id > 0 or len(user_map) <= 1) and np.isfinite(left_vals).all():
                    parsed.append(("left", _ErgonomicsSnapshot(left_vals, entry_id, True, publish_time, receipt)))
                if (r_id > 0 or len(user_map) <= 1) and np.isfinite(right_vals).all():
                    parsed.append(("right", _ErgonomicsSnapshot(right_vals, entry_id, True, publish_time, receipt)))
            else:
                side = side_map.get(entry_id)
                if side == "left":
                    vals = raw_vals[:NUM_ERGONOMICS_PER_HAND]
                elif side == "right":
                    vals = raw_vals[NUM_ERGONOMICS_PER_HAND:40]
                else:
                    continue
                if np.isfinite(vals).all():
                    parsed.append((side, _ErgonomicsSnapshot(vals, entry_id, False, publish_time, receipt)))
        if parsed:
            with self._lock:
                for side, snap in parsed:
                    self._ergonomics_by_side[side] = snap

    def _on_raw_device_data(self, raw_device_info: Any) -> None:
        if self._stopping:
            return
        receipt = time.monotonic_ns()
        publish_time = int(raw_device_info.publishTime.time)
        parsed: list[_RawDeviceSnapshot] = []
        for index in range(int(raw_device_info.rawDeviceDataCount)):
            raw_device = self.ffi.new("RawDeviceData*")
            if not self._ok(self.lib.CoreSdk_GetRawDeviceData(index, raw_device)):
                continue
            device_id = int(raw_device.id)
            sensor_count = min(int(raw_device.sensorCount), MAX_RAW_DEVICE_SENSORS)
            sensor_poses = np.full((MAX_RAW_DEVICE_SENSORS, 7), np.nan, dtype=np.float64)
            for s_idx in range(sensor_count):
                t = raw_device.sensorData[s_idx]
                vals = (
                    float(t.position.x), float(t.position.y), float(t.position.z),
                    float(t.rotation.w), float(t.rotation.x), float(t.rotation.y), float(t.rotation.z),
                )
                if all(math.isfinite(v) for v in vals):
                    sensor_poses[s_idx] = vals
            rot = raw_device.rotation
            dev_rot = np.asarray((float(rot.w), float(rot.x), float(rot.y), float(rot.z)), dtype=np.float64)
            if not np.isfinite(dev_rot).all():
                dev_rot = np.full(4, np.nan, dtype=np.float64)
            parsed.append(_RawDeviceSnapshot(
                device_id=device_id,
                sensor_count=sensor_count,
                sensor_poses=sensor_poses,
                device_rotation=dev_rot,
                publish_time=publish_time,
                received_monotonic_ns=receipt,
            ))
        if parsed:
            with self._lock:
                for snap in parsed:
                    self._raw_device_by_id[snap.device_id] = snap

    def metadata(self) -> dict[str, Any]:
        with self._lock:
            return {
                "coordinate_system": {
                    "view": "XFromViewer",
                    "up": "PositiveZ",
                    "handedness": "Right",
                    "unit": "meters",
                    "world_coordinates": self.coordinate_world,
                },
                "glove_side_by_id": dict(self._glove_side_by_id),
                "dongles": dict(self._landscape_info["dongles"]),
                "gloves": dict(self._landscape_info["gloves"]),
                "users": dict(self._landscape_info["users"]),
            }

    def read_latest(self, *, now_ns: int | None = None) -> dict[str, Any]:
        now_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        stale_ns = int(self.stale_after_s * 1e9)
        with self._lock:
            side_map = dict(self._glove_side_by_id)
            skeletons = dict(self._skeleton_by_side)
            raw_devices = dict(self._raw_device_by_id)
            ergos = dict(self._ergonomics_by_side)

        raw_by_side: dict[str, _RawDeviceSnapshot] = {}
        for dev_id, snap in raw_devices.items():
            side = side_map.get(dev_id)
            if side is not None:
                prev = raw_by_side.get(side)
                if prev is None or snap.received_monotonic_ns >= prev.received_monotonic_ns:
                    raw_by_side[side] = snap

        skel_poses = np.full((2, len(MANUS_SKELETON_LANDMARKS), 7), np.nan, dtype=np.float64)
        skel_present = np.zeros(2, dtype=bool)
        skel_glove_id = np.full(2, -1, dtype=np.int64)
        skel_rx_ns = np.zeros(2, dtype=np.int64)
        skel_pub = np.zeros(2, dtype=np.int64)

        ergo_angles = np.full((2, NUM_ERGONOMICS_PER_HAND), np.nan, dtype=np.float64)
        ergo_present = np.zeros(2, dtype=bool)
        ergo_rx_ns = np.zeros(2, dtype=np.int64)
        ergo_pub = np.zeros(2, dtype=np.int64)

        raw_sensor_poses = np.full((2, MAX_RAW_DEVICE_SENSORS, 7), np.nan, dtype=np.float64)
        raw_sensor_count = np.zeros(2, dtype=np.int32)
        raw_device_rot = np.full((2, 4), np.nan, dtype=np.float64)
        raw_present = np.zeros(2, dtype=bool)
        raw_device_id = np.full(2, -1, dtype=np.int64)
        raw_rx_ns = np.zeros(2, dtype=np.int64)
        raw_pub = np.zeros(2, dtype=np.int64)

        for side_idx, side in enumerate(MANUS_SIDES):
            skel = skeletons.get(side)
            if skel is not None and 0 <= now_ns - skel.received_monotonic_ns <= stale_ns:
                skel_poses[side_idx] = skel.poses
                skel_present[side_idx] = True
                skel_glove_id[side_idx] = skel.glove_id
                skel_rx_ns[side_idx] = skel.received_monotonic_ns
                skel_pub[side_idx] = skel.publish_time

            ergo = ergos.get(side)
            if ergo is not None and 0 <= now_ns - ergo.received_monotonic_ns <= stale_ns:
                ergo_angles[side_idx] = ergo.angles
                ergo_present[side_idx] = True
                ergo_rx_ns[side_idx] = ergo.received_monotonic_ns
                ergo_pub[side_idx] = ergo.publish_time

            raw = raw_by_side.get(side)
            if raw is not None and 0 <= now_ns - raw.received_monotonic_ns <= stale_ns:
                raw_sensor_poses[side_idx] = raw.sensor_poses
                raw_sensor_count[side_idx] = raw.sensor_count
                raw_device_rot[side_idx] = raw.device_rotation
                raw_present[side_idx] = True
                raw_device_id[side_idx] = raw.device_id
                raw_rx_ns[side_idx] = raw.received_monotonic_ns
                raw_pub[side_idx] = raw.publish_time

        return {
            "timestamp_monotonic_ns": now_ns,
            "manus_skeleton_poses": skel_poses,
            "manus_skeleton_present": skel_present,
            "manus_skeleton_glove_id": skel_glove_id,
            "manus_skeleton_received_monotonic_ns": skel_rx_ns,
            "manus_skeleton_publish_time": skel_pub,
            "manus_ergonomics_angles": ergo_angles,
            "manus_ergonomics_present": ergo_present,
            "manus_ergonomics_received_monotonic_ns": ergo_rx_ns,
            "manus_ergonomics_publish_time": ergo_pub,
            "manus_raw_sensor_poses": raw_sensor_poses,
            "manus_raw_sensor_count": raw_sensor_count,
            "manus_raw_device_rotation": raw_device_rot,
            "manus_raw_device_present": raw_present,
            "manus_raw_device_id": raw_device_id,
            "manus_raw_device_received_monotonic_ns": raw_rx_ns,
            "manus_raw_device_publish_time": raw_pub,
        }

    def close(self) -> None:
        self._stopping = True
        if self.lib is not None:
            try:
                self.lib.CoreSdk_ShutDown()
            finally:
                self.lib = None
                self.ffi = None
                self.wrapper = None
        self._started = False


def save_manus_capture(
    path: Path,
    samples: list[dict[str, Any]],
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save recorded MANUS streams to a compressed .npz and write a sibling .meta.json."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Recording already exists: {path}")
    if not samples:
        raise ValueError("No MANUS samples were captured")

    timestamps_ns = np.asarray([s["timestamp_monotonic_ns"] for s in samples], dtype=np.int64)
    timestamps_s = (timestamps_ns - timestamps_ns[0]) * 1e-9

    payload: dict[str, Any] = {
        "manus_sides": np.asarray(MANUS_SIDES),
        "manus_landmark_names": np.asarray(MANUS_SKELETON_LANDMARKS),
        "manus_ergonomics_names": np.asarray(ERGONOMICS_NAMES),
        "manus_fingertip_names": np.asarray(FINGERTIP_NAMES),
        "timestamp_monotonic_ns": timestamps_ns,
        "timestamp_monotonic": timestamps_s,
        "manus_skeleton_poses": np.asarray([s["manus_skeleton_poses"] for s in samples], dtype=np.float64),
        "manus_skeleton_present": np.asarray([s["manus_skeleton_present"] for s in samples], dtype=bool),
        "manus_skeleton_glove_id": np.asarray([s["manus_skeleton_glove_id"] for s in samples], dtype=np.int64),
        "manus_skeleton_received_monotonic_ns": np.asarray([s["manus_skeleton_received_monotonic_ns"] for s in samples], dtype=np.int64),
        "manus_skeleton_publish_time": np.asarray([s["manus_skeleton_publish_time"] for s in samples], dtype=np.int64),
        "manus_ergonomics_angles": np.asarray([s["manus_ergonomics_angles"] for s in samples], dtype=np.float64),
        "manus_ergonomics_present": np.asarray([s["manus_ergonomics_present"] for s in samples], dtype=bool),
        "manus_ergonomics_received_monotonic_ns": np.asarray([s["manus_ergonomics_received_monotonic_ns"] for s in samples], dtype=np.int64),
        "manus_ergonomics_publish_time": np.asarray([s["manus_ergonomics_publish_time"] for s in samples], dtype=np.int64),
        "manus_raw_sensor_poses": np.asarray([s["manus_raw_sensor_poses"] for s in samples], dtype=np.float64),
        "manus_raw_sensor_count": np.asarray([s["manus_raw_sensor_count"] for s in samples], dtype=np.int32),
        "manus_raw_device_rotation": np.asarray([s["manus_raw_device_rotation"] for s in samples], dtype=np.float64),
        "manus_raw_device_present": np.asarray([s["manus_raw_device_present"] for s in samples], dtype=bool),
        "manus_raw_device_id": np.asarray([s["manus_raw_device_id"] for s in samples], dtype=np.int64),
        "manus_raw_device_received_monotonic_ns": np.asarray([s["manus_raw_device_received_monotonic_ns"] for s in samples], dtype=np.int64),
        "manus_raw_device_publish_time": np.asarray([s["manus_raw_device_publish_time"] for s in samples], dtype=np.int64),
        "metadata_json": np.asarray(json.dumps(metadata or {}, ensure_ascii=False)),
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **payload)

    meta_path = path.with_suffix(".meta.json")
    meta_payload = {
        "frame_count": len(samples),
        "duration_s": float(timestamps_s[-1]) if len(timestamps_s) else 0.0,
        "manus_sides": list(MANUS_SIDES),
        "manus_landmark_names": list(MANUS_SKELETON_LANDMARKS),
        "manus_ergonomics_names": list(ERGONOMICS_NAMES),
        "manus_fingertip_names": list(FINGERTIP_NAMES),
        **(metadata or {}),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False) + "\n")
    return meta_path


def _streams_ready(snap: dict[str, Any], *, require_both: bool) -> tuple[bool, str]:
    skel = snap["manus_skeleton_present"]
    raw = snap["manus_raw_device_present"]
    ergo = snap["manus_ergonomics_present"]
    status = f"skel={skel.tolist()} raw6dof={raw.tolist()} ergo={ergo.tolist()}"
    if require_both:
        return bool(skel.all() and raw.all()), status
    return bool(skel.any() and raw.any()), status


def capture_manus_session(
    output: Path,
    *,
    seconds: float = 30.0,
    timeout: float = 30.0,
    rate_hz: float = 90.0,
    require_both: bool = False,
    recorder: ManusFullRecorder | None = None,
    sdk_path: Path | None = None,
    stale_after_s: float = 0.5,
    coordinate_world: bool = True,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Connect to MANUS SDK and sample all raw streams at fixed rate into .npz."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Recording already exists: {output}")
    if not math.isfinite(rate_hz) or rate_hz <= 0:
        raise ValueError("rate_hz must be positive")
    if recorder is None:
        recorder = ManusFullRecorder(
            sdk_path=sdk_path,
            stale_after_s=stale_after_s,
            coordinate_world=coordinate_world,
        )

    samples: list[dict[str, Any]] = []
    started = None
    first_seen = None
    waiting_since = clock()
    last_report = float("-inf")
    period_s = 1.0 / float(rate_hz)
    next_tick = None

    print(
        "等待 MANUS 手套数据（21点骨架 + 关节Ergonomics + 指尖6DoF磁传感器 + 手背IMU）"
        "；按 Ctrl+C 结束并保存。",
        flush=True,
    )
    recorder.init()
    try:
        while True:
            now = clock()
            if started is None and now - waiting_since >= timeout:
                raise TimeoutError("等待 MANUS 手套数据超时，请确认加密狗、接收器与手套电源已开启")
            if started is not None and seconds > 0 and now - started >= seconds:
                break

            snap = recorder.read_latest()
            both_ready, _ = _streams_ready(snap, require_both=True)
            any_ready, status_text = _streams_ready(snap, require_both=False)

            ready = False
            if started is not None:
                ready = True
            elif require_both:
                ready = both_ready
            elif both_ready:
                ready = True
            elif any_ready:
                if first_seen is None:
                    first_seen = now
                ready = (now - first_seen) >= 1.5

            if ready:
                if started is None:
                    started = now
                    next_tick = now
                    print(f"开始录制（{status_text}），目标采样率 {rate_hz:.1f} Hz。", flush=True)
                samples.append(snap)
                next_tick = (next_tick if next_tick is not None else now) + period_s
                wait_s = next_tick - clock()
                if wait_s > 0:
                    sleep(wait_s)
            else:
                if now - last_report >= 2.0:
                    print(f"[MANUS waiting] {status_text}", flush=True)
                    last_report = now
                sleep(0.01)
    except KeyboardInterrupt:
        print("收到 Ctrl+C，保存已采集 MANUS 数据。", flush=True)
    finally:
        meta = recorder.metadata()
        recorder.close()
        if samples:
            meta_path = save_manus_capture(output, samples, metadata=meta)
            skel_cnt = np.sum([s["manus_skeleton_present"] for s in samples], axis=0).tolist()
            raw_cnt = np.sum([s["manus_raw_device_present"] for s in samples], axis=0).tolist()
            ergo_cnt = np.sum([s["manus_ergonomics_present"] for s in samples], axis=0).tolist()
            print(f"已保存 {len(samples)} 帧：{output.resolve()}", flush=True)
            print(f"已保存设备元数据：{meta_path.resolve()}", flush=True)
            print(
                f"有效帧统计 L/R -> 骨架:{skel_cnt}, 指尖6DoF/IMU:{raw_cnt}, Ergonomics:{ergo_cnt}",
                flush=True,
            )

    if not samples:
        raise RuntimeError("未采集到任何 MANUS 帧")
    return len(samples)
