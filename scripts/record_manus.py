#!/usr/bin/env python3
"""Record all raw MANUS streams (skeleton, ergonomics, fingertip 6DoF, glove IMU, landscape)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from manus_collect.recorder import DEFAULT_MANUS_SDK_PATH, capture_manus_session  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Output .npz path (never overwrites)")
    parser.add_argument("--seconds", type=float, default=0.0, help="Recording duration in seconds; 0 = until Ctrl+C")
    parser.add_argument("--timeout", type=float, default=30.0, help="Max wait seconds for first MANUS frames")
    parser.add_argument("--rate-hz", type=float, default=90.0, help="Sampling rate in Hz (default: 90.0)")
    parser.add_argument(
        "--manus-sdk-path", type=Path, default=DEFAULT_MANUS_SDK_PATH,
        help="Path to MANUS_Core_3.2.1_SDK_Linux/Python (or set MANUS_SDK_PATH)",
    )
    parser.add_argument("--stale-ms", type=float, default=500.0, help="Mark stream absent if older than this (ms)")
    parser.add_argument("--require-both", action="store_true", help="Wait for both left and right gloves before starting")
    parser.add_argument(
        "--local-coords", action="store_true",
        help="Use MANUS local coordinates instead of world coordinates in CoreSdk_InitializeCoordinateSystemWithVUH",
    )
    args = parser.parse_args()
    if (
        not np.isfinite((args.seconds, args.timeout, args.rate_hz, args.stale_ms)).all()
        or args.seconds < 0
        or args.timeout <= 0
        or args.rate_hz <= 0
        or args.stale_ms <= 0
    ):
        parser.error("seconds must be >= 0 and timeout/rate-hz/stale-ms must be > 0")

    try:
        capture_manus_session(
            args.output,
            seconds=args.seconds,
            timeout=args.timeout,
            rate_hz=args.rate_hz,
            require_both=args.require_both,
            sdk_path=args.manus_sdk_path,
            stale_after_s=args.stale_ms / 1000.0,
            coordinate_world=not args.local_coords,
        )
    except (ImportError, OSError, RuntimeError, ValueError, TimeoutError) as error:
        parser.exit(1, f"录制失败：{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
