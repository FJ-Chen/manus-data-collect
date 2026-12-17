#!/usr/bin/env python3
"""Play back recorded MANUS data (fingertip 6DoF trackers, glove IMU, 21-landmark skeleton, ergonomics) in Viser."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from manus_collect.recorder import FINGERTIP_NAMES, MAX_RAW_DEVICE_SENSORS  # noqa: E402

MAX_SENSORS = MAX_RAW_DEVICE_SENSORS


MANUS_HAND_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (0, 9), (9, 10), (10, 11), (11, 12),     # middle
    (0, 13), (13, 14), (14, 15), (15, 16),   # ring
    (0, 17), (17, 18), (18, 19), (19, 20),   # pinky
)
FINGERTIP_COLORS = np.array(
    [
        [255, 90, 90],
        [255, 190, 50],
        [80, 220, 120],
        [70, 180, 255],
        [210, 110, 255],
    ],
    dtype=np.uint8,
)


@dataclass(frozen=True)
class ManusPlaybackData:
    frame_count: int
    rate_hz: float
    timestamps_s: np.ndarray
    skeleton_poses: np.ndarray | None
    skeleton_present: np.ndarray | None
    ergonomics_angles: np.ndarray | None
    ergonomics_present: np.ndarray | None
    raw_sensor_poses: np.ndarray | None
    raw_sensor_count: np.ndarray | None
    raw_device_rot: np.ndarray | None
    raw_present: np.ndarray | None


def load_manus_npz(path: Path) -> ManusPlaybackData:
    with np.load(path, allow_pickle=False) as z:
        times = np.asarray(z["timestamp_monotonic"], dtype=np.float64)
        n = len(times)
        if n == 0:
            raise ValueError(f"Empty recording: {path}")
        rel_times = times - times[0]
        diffs = np.diff(rel_times)
        med = float(np.median(diffs)) if len(diffs) else (1.0 / 90.0)
        rate_hz = (1.0 / med) if med > 1e-6 else 90.0

        return ManusPlaybackData(
            frame_count=n,
            rate_hz=rate_hz,
            timestamps_s=rel_times,
            skeleton_poses=np.asarray(z["manus_skeleton_poses"], dtype=np.float64) if "manus_skeleton_poses" in z.files else None,
            skeleton_present=np.asarray(z["manus_skeleton_present"], dtype=bool) if "manus_skeleton_present" in z.files else None,
            ergonomics_angles=np.asarray(z["manus_ergonomics_angles"], dtype=np.float64) if "manus_ergonomics_angles" in z.files else None,
            ergonomics_present=np.asarray(z["manus_ergonomics_present"], dtype=bool) if "manus_ergonomics_present" in z.files else None,
            raw_sensor_poses=np.asarray(z["manus_raw_sensor_poses"], dtype=np.float64) if "manus_raw_sensor_poses" in z.files else None,
            raw_sensor_count=np.asarray(z["manus_raw_sensor_count"], dtype=np.int32) if "manus_raw_sensor_count" in z.files else None,
            raw_device_rot=np.asarray(z["manus_raw_device_rotation"], dtype=np.float64) if "manus_raw_device_rotation" in z.files else None,
            raw_present=np.asarray(z["manus_raw_device_present"], dtype=bool) if "manus_raw_device_present" in z.files else None,
        )


def _unit_quat_wxyz(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / np.linalg.norm(q)


def _edges_to_segments(points: np.ndarray, edges: tuple[tuple[int, int], ...]) -> np.ndarray:
    return np.asarray([[points[a], points[b]] for a, b in edges], dtype=np.float32)


def run_viser(data: ManusPlaybackData, *, host: str, port: int, rate_hz: float | None) -> None:
    import viser

    play_hz = float(data.rate_hz if rate_hz is None else rate_hz)
    server = viser.ViserServer(host=host, port=port)
    server.scene.add_grid("/grid", width=0.6, height=0.6, cell_size=0.05)

    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        client.camera.position = (0.35, 0.0, 0.30)
        client.camera.look_at = (0.04, 0.0, 0.14)

    with server.gui.add_folder("MANUS Playback"):
        playing = server.gui.add_checkbox("Playing", initial_value=True)
        frame_slider = server.gui.add_slider(
            "Frame", min=0, max=max(0, data.frame_count - 1), step=1, initial_value=0
        )
        speed_slider = server.gui.add_slider("Speed", min=0.1, max=2.0, step=0.1, initial_value=1.0)
        hand_mode = server.gui.add_dropdown("View Hand", options=("Both", "Left", "Right"), initial_value="Both")
        show_raw_6dof = server.gui.add_checkbox("Show Fingertip 6DoF Trackers", initial_value=data.raw_sensor_poses is not None)
        show_trails = server.gui.add_checkbox("Show Fingertip Trails", initial_value=True)
        trail_len = server.gui.add_slider("Trail Frames", min=5, max=120, step=5, initial_value=30)
        apply_imu = server.gui.add_checkbox("Apply Glove IMU to Fingertips", initial_value=False)
        show_skeleton = server.gui.add_checkbox("Show 21-Landmark Skeleton", initial_value=data.skeleton_poses is not None)
        status_md = server.gui.add_markdown("Initializing...")

    emitter_frames: dict[str, Any] = {}
    tip_points: dict[str, Any] = {}
    tip_frames: dict[str, list[Any]] = {}
    tip_rays: dict[str, Any] = {}
    tip_trails: dict[str, list[Any]] = {}
    skel_pts: dict[str, Any] = {}
    skel_bones: dict[str, Any] = {}

    skel_colors = {"left": (60, 180, 240), "right": (240, 100, 150)}
    for side in ("left", "right"):
        emitter_frames[side] = server.scene.add_frame(
            f"/manus/{side}/emitter_imu", axes_length=0.045, axes_radius=0.0022
        )
        tip_points[side] = server.scene.add_point_cloud(
            f"/manus/{side}/fingertip_points",
            points=np.zeros((MAX_SENSORS, 3), dtype=np.float32),
            colors=FINGERTIP_COLORS,
            point_size=0.009,
        )
        tip_rays[side] = server.scene.add_line_segments(
            f"/manus/{side}/emitter_rays",
            points=np.zeros((MAX_SENSORS, 2, 3), dtype=np.float32),
            colors=(170, 170, 180),
            line_width=1.5,
        )
        tip_frames[side] = [
            server.scene.add_frame(
                f"/manus/{side}/tip_{idx}_{FINGERTIP_NAMES[idx]}",
                axes_length=0.025,
                axes_radius=0.0016,
            )
            for idx in range(MAX_SENSORS)
        ]
        tip_trails[side] = [
            server.scene.add_line_segments(
                f"/manus/{side}/trail_{idx}_{FINGERTIP_NAMES[idx]}",
                points=np.zeros((1, 2, 3), dtype=np.float32),
                colors=tuple(int(c) for c in FINGERTIP_COLORS[idx]),
                line_width=1.5,
            )
            for idx in range(MAX_SENSORS)
        ]
        col = skel_colors[side]
        skel_pts[side] = server.scene.add_point_cloud(
            f"/manus/{side}/skeleton_points",
            points=np.zeros((21, 3), dtype=np.float32),
            colors=np.tile(np.array([col], dtype=np.uint8), (21, 1)),
            point_size=0.008,
        )
        skel_bones[side] = server.scene.add_line_segments(
            f"/manus/{side}/skeleton_bones",
            points=np.zeros((len(MANUS_HAND_EDGES), 2, 3), dtype=np.float32),
            colors=col,
            line_width=2.0,
        )

    def _anchor_for(side: str) -> np.ndarray | None:
        mode = hand_mode.value
        if mode == "Left":
            return np.array([0.0, 0.0, 0.16]) if side == "left" else None
        if mode == "Right":
            return np.array([0.0, 0.0, 0.16]) if side == "right" else None
        return np.array([0.0, 0.14 if side == "left" else -0.14, 0.16], dtype=np.float64)

    def render_frame(idx: int) -> None:
        idx = max(0, min(data.frame_count - 1, int(idx)))
        lines = [f"**Frame {idx}/{data.frame_count - 1}** | `t = {data.timestamps_s[idx]:.2f}s`"]
        k_trail = int(trail_len.value)
        t_start = max(0, idx - k_trail + 1)

        for s_idx, side in enumerate(("left", "right")):
            anchor = _anchor_for(side)
            if anchor is None:
                emitter_frames[side].visible = False
                tip_points[side].visible = False
                tip_rays[side].visible = False
                skel_pts[side].visible = False
                skel_bones[side].visible = False
                for fh in tip_frames[side]:
                    fh.visible = False
                for th in tip_trails[side]:
                    th.visible = False
                continue

            # Fingertip 6DoF & Glove IMU
            raw_ok = (
                data.raw_sensor_poses is not None
                and data.raw_present is not None
                and bool(data.raw_present[idx, s_idx])
                and show_raw_6dof.value
            )
            emitter_frames[side].visible = raw_ok or (data.skeleton_present is not None and bool(data.skeleton_present[idx, s_idx]))
            emitter_frames[side].position = tuple(anchor)
            dev_rot = None
            if data.raw_device_rot is not None and np.isfinite(data.raw_device_rot[idx, s_idx]).all():
                dev_rot = _unit_quat_wxyz(data.raw_device_rot[idx, s_idx])
            emitter_frames[side].wxyz = tuple(dev_rot) if (apply_imu.value and dev_rot is not None) else (1.0, 0.0, 0.0, 0.0)

            if raw_ok:
                assert data.raw_sensor_poses is not None and data.raw_sensor_count is not None
                cnt = min(int(data.raw_sensor_count[idx, s_idx]), MAX_SENSORS)
                r_dev = Rotation.from_quat(dev_rot, scalar_first=True) if (apply_imu.value and dev_rot is not None) else None
                pts_buf = np.repeat(anchor[None, :], MAX_SENSORS, axis=0)
                valid_any = False
                lines.append(f"**{side.upper()}** (raw sensors={cnt})")
                for f_idx in range(MAX_SENSORS):
                    pose = data.raw_sensor_poses[idx, s_idx, f_idx]
                    ok = f_idx < cnt and np.isfinite(pose).all()
                    tip_frames[side][f_idx].visible = ok
                    if ok:
                        p_loc = pose[:3]
                        q_loc = Rotation.from_quat(_unit_quat_wxyz(pose[3:]), scalar_first=True)
                        if r_dev is not None:
                            p_loc = r_dev.apply(p_loc)
                            q_loc = r_dev * q_loc
                        p_disp = anchor + p_loc
                        pts_buf[f_idx] = p_disp
                        tip_frames[side][f_idx].position = tuple(p_disp)
                        tip_frames[side][f_idx].wxyz = tuple(q_loc.as_quat(scalar_first=True))
                        valid_any = True
                        mm = pose[:3] * 1000.0
                        lines.append(f"- `{FINGERTIP_NAMES[f_idx]:6s}`: ({mm[0]:+6.1f}, {mm[1]:+6.1f}, {mm[2]:+6.1f}) mm")
                    tr_h = tip_trails[side][f_idx]
                    if show_trails.value and ok and idx > t_start:
                        seq_list = []
                        for t_i in range(t_start, idx + 1):
                            if not (data.raw_present[t_i, s_idx] and data.raw_sensor_count[t_i, s_idx] > f_idx):
                                continue
                            pt_i = data.raw_sensor_poses[t_i, s_idx, f_idx, :3]
                            if not np.isfinite(pt_i).all():
                                continue
                            if apply_imu.value and data.raw_device_rot is not None and np.isfinite(data.raw_device_rot[t_i, s_idx]).all():
                                rt = Rotation.from_quat(_unit_quat_wxyz(data.raw_device_rot[t_i, s_idx]), scalar_first=True)
                                pt_i = rt.apply(pt_i)
                            seq_list.append(anchor + pt_i)
                        if len(seq_list) >= 2:
                            seq = np.asarray(seq_list, dtype=np.float32)
                            tr_h.visible = True
                            tr_h.points = np.stack([seq[:-1], seq[1:]], axis=1)
                        else:
                            tr_h.visible = False
                    else:
                        tr_h.visible = False
                tip_points[side].visible = valid_any
                tip_points[side].points = pts_buf.astype(np.float32)
                tip_rays[side].visible = valid_any
                tip_rays[side].points = np.stack([np.repeat(anchor[None, :], MAX_SENSORS, axis=0), pts_buf], axis=1).astype(np.float32)
            else:
                tip_points[side].visible = False
                tip_rays[side].visible = False
                for fh in tip_frames[side]:
                    fh.visible = False
                for th in tip_trails[side]:
                    th.visible = False

            # 21-landmark MANUS skeleton
            skel_ok = (
                data.skeleton_poses is not None
                and data.skeleton_present is not None
                and bool(data.skeleton_present[idx, s_idx])
                and show_skeleton.value
            )
            if skel_ok:
                assert data.skeleton_poses is not None
                lm = data.skeleton_poses[idx, s_idx, :, :3]
                if np.isfinite(lm).all():
                    # Offset skeleton slightly along X=-0.22 when raw 6DoF is also on so they don't overlap.
                    skel_origin = anchor + (np.array([-0.22, 0.0, 0.0]) if raw_ok else np.zeros(3))
                    pts_s = lm - lm[0:1] + skel_origin[None, :]
                    skel_pts[side].points = pts_s.astype(np.float32)
                    skel_bones[side].points = _edges_to_segments(pts_s, MANUS_HAND_EDGES)
                else:
                    skel_ok = False
            skel_pts[side].visible = skel_ok
            skel_bones[side].visible = skel_ok

            if data.ergonomics_angles is not None and data.ergonomics_present is not None and bool(data.ergonomics_present[idx, s_idx]):
                e_vals = data.ergonomics_angles[idx, s_idx]
                lines.append(
                    f"- `{side}` ergo MCP stretch (T/I/M/R/P): "
                    f"[{e_vals[2]:+.1f}, {e_vals[5]:+.1f}, {e_vals[9]:+.1f}, {e_vals[13]:+.1f}, {e_vals[17]:+.1f}]"
                )

        status_md.content = "\n".join(lines)

    render_frame(0)
    print(f"Viser MANUS playback listening on http://{host}:{port}  (Ctrl+C to quit)", flush=True)
    last_step = time.monotonic()
    last_rendered = 0
    try:
        while True:
            now = time.monotonic()
            if playing.value and data.frame_count > 1:
                step_dt = 1.0 / max(1e-3, play_hz * float(speed_slider.value))
                if now - last_step >= step_dt:
                    frame_slider.value = (int(frame_slider.value) + 1) % data.frame_count
                    last_step = now
            cur = int(frame_slider.value)
            if cur != last_rendered:
                render_frame(cur)
                last_rendered = cur
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\nPlayback stopped.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True, help="Recorded .npz file")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--rate-hz", type=float, default=None, help="Override playback FPS")
    args = parser.parse_args()
    if args.rate_hz is not None and (not np.isfinite(args.rate_hz) or args.rate_hz <= 0):
        parser.error("--rate-hz must be positive")
    data = load_manus_npz(args.recording)
    run_viser(data, host=args.host, port=args.port, rate_hz=args.rate_hz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
