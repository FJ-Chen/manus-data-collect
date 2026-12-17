#!/usr/bin/env python3
"""Inspect or export recorded MANUS .npz data into standalone CSV and JSON files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from manus_collect.recorder import (  # noqa: E402
    ERGONOMICS_NAMES,
    FINGERTIP_NAMES,
    MANUS_SIDES,
    MANUS_SKELETON_LANDMARKS,
    MAX_RAW_DEVICE_SENSORS,
)


def summarize_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        times = np.asarray(z["timestamp_monotonic"], dtype=np.float64)
        n = len(times)
        diffs = np.diff(times)
        fps = float(1.0 / np.median(diffs)) if len(diffs) and np.median(diffs) > 0 else 0.0
        summary: dict[str, Any] = {
            "file": str(path),
            "frames": n,
            "duration_s": float(times[-1] - times[0]) if n else 0.0,
            "est_fps": round(fps, 2),
            "keys": list(z.files),
        }
        if "manus_skeleton_present" in z.files:
            summary["skeleton_valid_frames_lr"] = np.asarray(z["manus_skeleton_present"], dtype=bool).sum(axis=0).tolist()
        if "manus_ergonomics_present" in z.files:
            summary["ergonomics_valid_frames_lr"] = np.asarray(z["manus_ergonomics_present"], dtype=bool).sum(axis=0).tolist()
        if "manus_raw_device_present" in z.files:
            summary["raw_6dof_imu_valid_frames_lr"] = np.asarray(z["manus_raw_device_present"], dtype=bool).sum(axis=0).tolist()
            summary["raw_6dof_max_sensors_lr"] = np.asarray(z["manus_raw_sensor_count"], dtype=np.int32).max(axis=0).tolist()
        if "metadata_json" in z.files:
            summary["metadata"] = json.loads(str(z["metadata_json"].item()))
    return summary


def export_csv_bundle(npz_path: Path, out_dir: Path) -> list[Path]:
    """Export each MANUS stream in an .npz file to separate readable CSVs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    with np.load(npz_path, allow_pickle=False) as z:
        times = np.asarray(z["timestamp_monotonic"], dtype=np.float64)
        n = len(times)

        # 1) Raw fingertip magnetic 6DoF poses + glove IMU quaternion
        if "manus_raw_sensor_poses" in z.files:
            raw_poses = np.asarray(z["manus_raw_sensor_poses"], dtype=np.float64)
            raw_cnt = np.asarray(z["manus_raw_sensor_count"], dtype=np.int32)
            raw_rot = np.asarray(z["manus_raw_device_rotation"], dtype=np.float64)
            raw_ok = np.asarray(z["manus_raw_device_present"], dtype=bool)
            raw_id = np.asarray(z["manus_raw_device_id"], dtype=np.int64)
            raw_rx = np.asarray(z["manus_raw_device_received_monotonic_ns"], dtype=np.int64)

            p_sensors = out_dir / "raw_fingertip_6dof.csv"
            with p_sensors.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "frame", "time_s", "side", "device_id", "present", "rx_monotonic_ns",
                    "sensor_idx", "sensor_name", "x", "y", "z", "qw", "qx", "qy", "qz",
                ])
                for i in range(n):
                    for s_idx, side in enumerate(MANUS_SIDES):
                        cnt = int(raw_cnt[i, s_idx]) if raw_ok[i, s_idx] else 0
                        for k in range(MAX_RAW_DEVICE_SENSORS):
                            if k >= cnt and not np.isfinite(raw_poses[i, s_idx, k]).all():
                                continue
                            vals = raw_poses[i, s_idx, k]
                            w.writerow([
                                i, f"{times[i]:.6f}", side, int(raw_id[i, s_idx]),
                                int(raw_ok[i, s_idx]), int(raw_rx[i, s_idx]),
                                k, FINGERTIP_NAMES[k], *(f"{float(v):.8f}" for v in vals),
                            ])
            written.append(p_sensors)

            p_imu = out_dir / "glove_imu_rotation.csv"
            with p_imu.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame", "time_s", "side", "device_id", "present", "rx_monotonic_ns", "qw", "qx", "qy", "qz"])
                for i in range(n):
                    for s_idx, side in enumerate(MANUS_SIDES):
                        vals = raw_rot[i, s_idx]
                        w.writerow([
                            i, f"{times[i]:.6f}", side, int(raw_id[i, s_idx]),
                            int(raw_ok[i, s_idx]), int(raw_rx[i, s_idx]),
                            *(f"{float(v):.8f}" for v in vals),
                        ])
            written.append(p_imu)

        # 2) Ergonomics (20 finger joint angles per hand)
        if "manus_ergonomics_angles" in z.files:
            ergo = np.asarray(z["manus_ergonomics_angles"], dtype=np.float64)
            ergo_ok = np.asarray(z["manus_ergonomics_present"], dtype=bool)
            ergo_rx = np.asarray(z["manus_ergonomics_received_monotonic_ns"], dtype=np.int64)
            p_ergo = out_dir / "ergonomics_angles.csv"
            with p_ergo.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame", "time_s", "side", "present", "rx_monotonic_ns", *ERGONOMICS_NAMES])
                for i in range(n):
                    for s_idx, side in enumerate(MANUS_SIDES):
                        w.writerow([
                            i, f"{times[i]:.6f}", side, int(ergo_ok[i, s_idx]), int(ergo_rx[i, s_idx]),
                            *(f"{float(v):.8f}" for v in ergo[i, s_idx]),
                        ])
            written.append(p_ergo)

        # 3) 21-landmark Raw Skeleton
        if "manus_skeleton_poses" in z.files:
            skel = np.asarray(z["manus_skeleton_poses"], dtype=np.float64)
            skel_ok = np.asarray(z["manus_skeleton_present"], dtype=bool)
            skel_id = np.asarray(z["manus_skeleton_glove_id"], dtype=np.int64)
            skel_rx = np.asarray(z["manus_skeleton_received_monotonic_ns"], dtype=np.int64)
            p_skel = out_dir / "skeleton_landmarks.csv"
            with p_skel.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "frame", "time_s", "side", "glove_id", "present", "rx_monotonic_ns",
                    "landmark_idx", "landmark_name", "x", "y", "z", "qw", "qx", "qy", "qz",
                ])
                for i in range(n):
                    for s_idx, side in enumerate(MANUS_SIDES):
                        if not skel_ok[i, s_idx]:
                            continue
                        for k, lm_name in enumerate(MANUS_SKELETON_LANDMARKS):
                            vals = skel[i, s_idx, k]
                            w.writerow([
                                i, f"{times[i]:.6f}", side, int(skel_id[i, s_idx]),
                                1, int(skel_rx[i, s_idx]), k, lm_name,
                                *(f"{float(v):.8f}" for v in vals),
                            ])
            written.append(p_skel)

    p_sum = out_dir / "summary.json"
    p_sum.write_text(json.dumps(summarize_npz(npz_path), indent=2, ensure_ascii=False) + "\n")
    written.append(p_sum)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True, help="Input .npz recording")
    parser.add_argument("--export-dir", type=Path, default=None, help="Directory to write CSVs + summary.json")
    args = parser.parse_args()

    summary = summarize_npz(args.recording)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.export_dir is not None:
        files = export_csv_bundle(args.recording, args.export_dir)
        print("Exported:")
        for p in files:
            print(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
