# manus-data-collect

Standalone Python toolkit for recording, exporting, and visualizing raw data streams from **MANUS Gloves** via the **MANUS Core 3.2.1 SDK** (`CoreSdk_InitializeIntegrated`).

## Supported Data Streams

1. **Raw Fingertip Magnetic Trackers (6DoF)** (`RawDeviceData.sensorData`): Up to 5 fingertip 6DoF poses `[x, y, z, qw, qx, qy, qz]` per hand in the back-of-glove emitter frame.
2. **Glove IMU Orientation** (`RawDeviceData.rotation`): Fused orientation quaternion `[qw, qx, qy, qz]` per glove.
3. **21-Landmark Hand Skeleton** (`RawSkeleton`): World-frame (or local-frame with `--local-coords`) poses `[x, y, z, qw, qx, qy, qz]` for `wrist` and 4 joints per finger across all 5 fingers.
4. **Ergonomics Joint Angles** (`ErgonomicsStream`): 20 joint angles per hand (thumb to pinky: Spread, MCP, PIP, DIP).
5. **Device & Hardware Metadata** (`Landscape`): Glove IDs, left/right assignment, dongle channel, battery level, RF signal strength, firmware version, and per-IMU calibration status (`mag`, `acc`, `gyr`, `sys`), saved alongside the recording in `.meta.json`.

> **SDK Hardware Note**: MANUS Core 3.2.1 `RawDeviceData` exposes the fused glove IMU quaternion (`rotation`) and the 5 fingertip magnetic 6DoF poses (`sensorData`), along with `IMUCalibrationInfo` status codes in landscape updates. Unfused 3-axis accelerometer/gyroscope vectors (`ax, ay, az, gx, gy, gz`) are not exposed by `RawDeviceData` in Core 3.2.1.

---

## Requirements & Dependencies

### System & Hardware
- **OS**: Linux (`x86_64` or `aarch64`, tested on Ubuntu 22.04+)
- **Python**: `3.10` – `3.14`
- **Hardware**:
  - MANUS Gloves + wireless dongle
  - **MANUS USB License Dongle** with **`Integrated`** and Linux features enabled

### Python Dependencies

Install dependencies from [requirements.txt](requirements.txt):

```bash
git clone https://github.com/FJ-Chen/manus-data-collect.git
cd manus-data-collect

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Packages in `requirements.txt`:
- `numpy>=1.24`
- `scipy>=1.10`
- `cffi>=1.15` (required by the MANUS Python CFFI bindings)
- `viser>=0.2.0` (required for 3D web playback)
- `pytest>=7.0` (for running unit tests)

### MANUS Core 3.2.1 SDK Setup

The proprietary MANUS SDK is not bundled in this repository:

1. Download **`MANUS_Core_3.2.1_SDK_Linux`** from the MANUS Developer Portal and locate its `Python/` directory (containing `manus_sdk/`).
2. Point the recorder to the SDK `Python/` directory using either:
   - **Environment variable (recommended)**:
     ```bash
     export MANUS_SDK_PATH=/path/to/MANUS_Core_3.2.1_SDK_Linux/Python
     ```
   - **CLI flag**:
     ```bash
     python scripts/record_manus.py \
       --manus-sdk-path /path/to/MANUS_Core_3.2.1_SDK_Linux/Python \
       --output outputs/manus_raw_01.npz
     ```
   *(You can also edit `DEFAULT_MANUS_SDK_PATH` on line 19 of [src/manus_collect/recorder.py](src/manus_collect/recorder.py).)*

---

## Quick Start

### 1. Record Raw MANUS Streams

Plug in the MANUS license dongle and glove receiver, power on the gloves, and run:

```bash
export MANUS_SDK_PATH=/path/to/MANUS_Core_3.2.1_SDK_Linux/Python

# Record continuously at 90 Hz until Ctrl+C
python scripts/record_manus.py --output outputs/manus_raw_01.npz --seconds 0
```

Useful options:
- `--seconds 30`: Record for a fixed duration (`0` records until `Ctrl+C`).
- `--rate-hz 90`: Target sampling frequency in Hz (default: `90.0`).
- `--require-both`: Wait until both left and right gloves are streaming before recording starts.
- `--local-coords`: Pass `world=False` to `CoreSdk_InitializeCoordinateSystemWithVUH`.
- Existing `.npz` files are never overwritten; the script exits with an error if `--output` already exists.

Outputs:
- `outputs/manus_raw_01.npz`: Compressed NumPy archive containing all time-series streams.
- `outputs/manus_raw_01.meta.json`: Hardware/device metadata captured from the landscape stream.

### 2. Inspect Summary & Export to CSV / JSON

```bash
# Print recording summary
python scripts/export_manus.py --recording outputs/manus_raw_01.npz

# Export per-stream CSV files + summary.json
python scripts/export_manus.py \
  --recording outputs/manus_raw_01.npz \
  --export-dir outputs/manus_raw_01_csv
```

Exported files:
- `raw_fingertip_6dof.csv`
- `glove_imu_rotation.csv`
- `ergonomics_angles.csv`
- `skeleton_landmarks.csv`
- `summary.json`

### 3. 3D Playback with Viser

```bash
python scripts/play_manus.py --recording outputs/manus_raw_01.npz
```

Open `http://127.0.0.1:8080` in a browser to inspect:
- Real-time 6DoF poses and motion trails of all 5 fingertip magnetic trackers per hand
- Back-of-glove IMU orientation toggle (`Apply Glove IMU to Fingertips`)
- 21-landmark hand skeleton and live ergonomic joint-angle readouts
- Frame scrubber, play/pause, playback speed (`0.1x`–`2.0x`), and left/right hand isolation

---

## `.npz` Data Schema

Coordinate convention: `AxisView.XFromViewer`, `AxisPolarity.PositiveZ`, `Side.Right` (right-handed Z-up, meters, quaternions in `wxyz` order). Left hand is index `0`, right hand is index `1`.

| Key | Shape | Dtype | Description |
|---|---|---|---|
| `timestamp_monotonic` | `(N,)` | `float64` | Elapsed capture time in seconds from frame 0 |
| `timestamp_monotonic_ns` | `(N,)` | `int64` | Host monotonic clock timestamp per sample (ns) |
| `manus_raw_sensor_poses` | `(N, 2, 5, 7)` | `float64` | Fingertip magnetic tracker 6DoF `[x, y, z, qw, qx, qy, qz]` |
| `manus_raw_sensor_count` | `(N, 2)` | `int32` | Active fingertip sensor count per glove |
| `manus_raw_device_rotation` | `(N, 2, 4)` | `float64` | Glove IMU orientation quaternion `[qw, qx, qy, qz]` |
| `manus_raw_device_present` / `_id` / `_received_monotonic_ns` / `_publish_time` | `(N, 2)` | `bool` / `int64` | `RawDeviceData` validity flag, device ID, and timestamps |
| `manus_ergonomics_angles` | `(N, 2, 20)` | `float64` | Joint angles per hand (names in `manus_ergonomics_names`) |
| `manus_ergonomics_present` / `_received_monotonic_ns` / `_publish_time` | `(N, 2)` | `bool` / `int64` | `ErgonomicsStream` validity flag and timestamps |
| `manus_skeleton_poses` | `(N, 2, 21, 7)` | `float64` | 21 hand landmarks `[x, y, z, qw, qx, qy, qz]` (names in `manus_landmark_names`) |
| `manus_skeleton_present` / `_glove_id` / `_received_monotonic_ns` / `_publish_time` | `(N, 2)` | `bool` / `int64` | `RawSkeleton` validity flag, glove ID, and timestamps |
| `metadata_json` | scalar | `str` | Serialized device/dongle/calibration metadata JSON |

---

## Tests

Run offline unit tests without hardware attached:

```bash
pytest tests/
```
