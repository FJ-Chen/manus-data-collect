# manus-data-collect

独立的 **MANUS 手套全量原始数据采集、导出与 3D 回放工具库**（基于 MANUS Core 3.2.1 Python SDK）。

本仓库不依赖 PICO 或任何机器人策略权重，专注于同步采集并导出 MANUS 手套提供的全部原始数据流：

1. **手型与手指关节角度（Ergonomics）**：`20` 维/手（拇指到小指的 Spread / MCP / PIP / DIP 弯曲与外展角）。
2. **21 节点手部原始骨架（RawSkeleton）**：`wrist` + 每指 4 节共 `21` 个节点的三维位置与朝向 `[x, y, z, qw, qx, qy, qz]`。
3. **指尖磁传感器原始 6DoF（RawDeviceData.sensorData）**：每只手最多 `5` 个指尖电磁追踪传感器的 6DoF 位姿 `[x, y, z, qw, qx, qy, qz]`（位于手背发射器局部空间）。
4. **手背手套本体 IMU 朝向（RawDeviceData.rotation）**：每只手套的融合四元数 `[qw, qx, qy, qz]`。
5. **设备状态与硬件元数据（Landscape）**：手套 ID、左右手归属、Dongle 信道、电量百分比、无线信号强度、固件版本与 IMU 校准状态（保存为旁路 `.meta.json`）。

> **重要说明（SDK 硬件接口边界）**：
> MANUS Core 3.2.1 SDK 的 `RawDeviceData` 对外暴露的是**手背 IMU 融合姿态四元数（`rotation`）**以及**指尖磁追踪器 6DoF 位姿（`sensorData[0..4]`）**，SDK 本身不直接输出未经融合的原始加速度计/陀螺仪三轴矢量（`ax, ay, az, gx, gy, gz`）。若需分析各通道含义，请参考下文数据结构表。

---

## 1. 环境与依赖准备

### 1.1 系统与硬件要求
- **操作系统**：Linux（推荐 Ubuntu 22.04+，x86_64 或 aarch64）
- **Python**：3.10 – 3.14
- **MANUS 硬件**：
  - MANUS 手套及配套无线 Dongle
  - 插在运行主机上的 **MANUS USB 授权加密狗（License Dongle）**，且授权包含 **`Integrated`** 与 Linux 特性

### 1.2 Python 依赖安装

```bash
git clone https://github.com/FJ-Chen/manus-data-collect.git
cd manus-data-collect

# 方式 A：使用 pip / venv
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 方式 B：使用已有 Conda 环境（例如 bcteleop）
pip install -r requirements.txt
```

主要依赖（见 [requirements.txt](requirements.txt)）：
- `numpy>=1.24`
- `scipy>=1.10`
- `cffi>=1.15`（MANUS Python SDK 底层绑定必需）
- `viser>=0.2.0`（3D 网页端回放查看器必需）
- `pytest>=7.0`（运行单元测试）

### 1.3 安装与配置 MANUS Core 3.2.1 SDK（闭源，需单独获取）

1. 从 MANUS 官方开发者门户下载 **`MANUS_Core_3.2.1_SDK_Linux`**（本工具直接通过其中的 `Python/` 目录调用 `CoreSdk_InitializeIntegrated`，无需额外启动 Windows Core 服务）。
2. 确保该目录下包含 `manus_sdk/`（已预编译好 `.so` 与 CFFI 扩展）。
3. 通过环境变量或命令行参数指定 SDK 路径（二选一）：
   - **方法 A（推荐）**：设置环境变量
     ```bash
     export MANUS_SDK_PATH=/你的实际路径/MANUS_Core_3.2.1_SDK_Linux/Python
     ```
   - **方法 B**：在运行录制命令时通过 `--manus-sdk-path` 传入：
     ```bash
     python scripts/record_manus.py \
       --manus-sdk-path /你的实际路径/MANUS_Core_3.2.1_SDK_Linux/Python \
       --output outputs/manus_raw_01.npz
     ```
   *(若未传入参数且未设置 `MANUS_SDK_PATH`，默认查找 `/home/lenovo/下载/MANUS_Core_3.2.1_SDK_Linux/Python`，可在 [src/manus_collect/recorder.py](src/manus_collect/recorder.py) 第 19 行自行修改默认路径。)*

---

## 2. 使用方法（Quick Start）

### 2.1 录制全量 MANUS 原始数据

插好 MANUS 加密狗和无线接收器，开启左右手套电源后执行：

```bash
export MANUS_SDK_PATH=/你的实际路径/MANUS_Core_3.2.1_SDK_Linux/Python

# 持续录制直到按 Ctrl+C 保存（默认采样率 90 Hz）
python scripts/record_manus.py --output outputs/manus_raw_01.npz --seconds 0
```

常用参数：
- `--seconds 30`：固定录制 30 秒自动停止并保存（`0` 表示持续录制直到 `Ctrl+C`）。
- `--rate-hz 90`：采样输出频率（默认 `90.0` Hz）。
- `--require-both`：强制等待左右两只手套全部就绪后再开始录制（默认等待任意一侧就绪后留 1.5 秒等待另一侧）。
- `--local-coords`：将 `CoreSdk_InitializeCoordinateSystemWithVUH` 的 `world` 标志改为 `False`。
- 默认输出为保护模式：**如果目标 `.npz` 已存在会直接报错拒绝覆盖**。

录制完成后会同时生成：
- `outputs/manus_raw_01.npz`（压缩 NumPy 归档，包含全部时间序列）
- `outputs/manus_raw_01.meta.json`（手套电量、信道、固件版本、IMU 校准质量等信息）

### 2.2 查看统计摘要并导出为 CSV / JSON

```bash
# 仅查看录制文件统计摘要
python scripts/export_manus.py --recording outputs/manus_raw_01.npz

# 拆解并导出为独立 CSV + summary.json
python scripts/export_manus.py \
  --recording outputs/manus_raw_01.npz \
  --export-dir outputs/manus_raw_01_csv
```

导出目录包含：
- `raw_fingertip_6dof.csv`：每帧左右手 5 个指尖传感器的 6DoF 位姿
- `glove_imu_rotation.csv`：每帧左右手套本体 IMU 四元数
- `ergonomics_angles.csv`：每帧左右手 20 个关节角度
- `skeleton_landmarks.csv`：每帧左右手 21 个骨架节点 6DoF 位姿
- `summary.json`：帧率、时长、有效帧数与硬件元信息

### 2.3 Viser 3D 交互回放

```bash
python scripts/play_manus.py --recording outputs/manus_raw_01.npz
```

启动后浏览器访问 `http://127.0.0.1:8080`：
- 直观对比查看 **5 个指尖磁传感器 6DoF 坐标轴 + 运动轨迹弧线（Trails）** 与 **21 节点手部骨架**。
- 支持勾选 **Apply Glove IMU to Fingertips**，对比手背发射器纯局部坐标系与叠加手套 IMU 姿态后的空间运动。
- 右侧实时显示指尖毫米坐标与 Ergonomics 关节角度，可单看左手 / 右手、倍速播放或逐帧拖拽进度条。

---

## 3. `.npz` 数据字段说明

坐标系约定：`AxisView.XFromViewer`、`AxisPolarity.PositiveZ`、`Side.Right`（右手系 Z-up，单位米，四元数顺序 `wxyz`）。

| 字段名 | Shape | Dtype | 说明 |
|---|---|---|---|
| `timestamp_monotonic` | `(N,)` | `float64` | 相对第 0 帧的时间（秒） |
| `timestamp_monotonic_ns` | `(N,)` | `int64` | 本机单调时钟采样时间戳（ns） |
| `manus_raw_sensor_poses` | `(N, 2, 5, 7)` | `float64` | 指尖原始 6DoF `[x, y, z, qw, qx, qy, qz]`（`0=left, 1=right`） |
| `manus_raw_sensor_count` | `(N, 2)` | `int32` | 每只手有效指尖传感器数量（通常为 `5`） |
| `manus_raw_device_rotation` | `(N, 2, 4)` | `float64` | 手套本体 IMU 四元数 `[qw, qx, qy, qz]` |
| `manus_raw_device_present` / `_id` / `_received_monotonic_ns` / `_publish_time` | `(N, 2)` | `bool` / `int64` | RawDeviceData 有效性、设备 ID 与硬件/回调时间戳 |
| `manus_ergonomics_angles` | `(N, 2, 20)` | `float64` | 手型动作角度（见 `manus_ergonomics_names`） |
| `manus_ergonomics_present` / `_received_monotonic_ns` / `_publish_time` | `(N, 2)` | `bool` / `int64` | Ergonomics 有效性及时间戳 |
| `manus_skeleton_poses` | `(N, 2, 21, 7)` | `float64` | 21 节点手部骨架 `[x, y, z, qw, qx, qy, qz]`（见 `manus_landmark_names`） |
| `manus_skeleton_present` / `_glove_id` / `_received_monotonic_ns` / `_publish_time` | `(N, 2)` | `bool` / `int64` | RawSkeleton 有效性、手套 ID 及时间戳 |
| `metadata_json` | scalar | `str` | 硬件状态、信道、电量与 IMU 校准状态 JSON |

---

## 4. 单元测试

在无需连接真实 MANUS 手套的环境下可直接运行离线测试：

```bash
pytest tests/
```
