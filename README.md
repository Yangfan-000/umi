# UMI — 天机 Marvin Pro 双臂轨迹重定向、仿真与实机跟踪验证

本项目面向 **天机 Marvin Pro (CCS-696 4.0)** 双臂机器人，提供一套从 **UMI 双手位姿轨迹（CSV）** 到 **离线逆运动学求解、MuJoCo 3D 网格碰撞审计与可视化仿真**，再到 **双臂实机 50 Hz 流式位置跟踪验证** 的完整脚本工具链。

---

## 目录结构

```text
.
├── sim_long_trajectory.py       # 完整长轨迹离线 IK、MuJoCo 3D 碰撞审计、视频渲染与交互仿真
├── run_short_tracking_test.py   # 前 3.0s 短片段双臂实机慢速跟踪验证脚本
├── run_long_tracking_test.py    # 完整长轨迹（基于已校验 .npz）双臂实机自适应限速跟踪脚本
├── .gitignore                   # 忽略本地大体积轨迹数据、视频、缓存与日志
└── README.md
```

> **说明**：`*.csv`、`*.npz`、`*.mp4` 与 `trajectories/` 已在 `.gitignore` 中排除，不在仓库中存放大体积数据与录制文件。

---

## 工作流程

```mermaid
flowchart LR
    A["双手位姿轨迹 CSV<br/>(100 Hz, left/right)"] --> B["sim_long_trajectory.py<br/>离线 IK + MuJoCo 碰撞审计"]
    B --> C["long_traj_verified.npz<br/>(零碰撞校验缓存)"]
    B --> D["sim_long_trajectory.mp4<br/>/ 3D 交互预览"]
    C --> E["run_long_tracking_test.py<br/>安全过渡 + 50 Hz 限速实机跟踪"]
    E --> F["long_tracking_test_log.csv"]

    A --> G["run_short_tracking_test.py<br/>前 3.0s 离线 IK + 0.15x 实机跟踪"]
    G --> H["tracking_test_log.csv"]
```

---

## 环境依赖与路径配置

### 1. Python 依赖

- Python 3
- `numpy`
- `mujoco`（用于 `sim_long_trajectory.py` 碰撞检测、离屏渲染与 3D 交互窗口）
- `imageio`（及 `imageio-ffmpeg` / `libx264`，用于 `--render` 导出 MP4 视频）

### 2. 外部 SDK 与模型资产

脚本依赖天机控制 SDK 与双臂 URDF 模型，在不同机器上运行前请先检查并修改各脚本顶部的路径与网络配置常量：

| 配置项 | 说明 | 涉及脚本 |
| --- | --- | --- |
| `SDK_ROOT` | 天机控制 SDK 根目录（含 `SDK_PYTHON/fx_robot.py`、`fx_kine.py`） | 全部脚本 |
| `CFG_PATH` | 机器人运动学配置文件（默认 `CommonConfig/ccs_m6_40.MvKDCfg`） | `sim_long_trajectory.py`、`run_short_tracking_test.py` |
| `URDF_PATH` / `MESH_DIR` | 双臂模型 `505_696_with_jiazhao.urdf` 及 `meshes/`（含简化版 `meshes_simplified/base_link.STL`） | `sim_long_trajectory.py` |
| `ROBOT_IP` | 实机控制器 IP（默认 `6.6.7.190`） | `run_short_tracking_test.py`、`run_long_tracking_test.py` |
| `CSV_PATH` | 输入双手位姿 CSV 文件路径 | `sim_long_trajectory.py`、`run_short_tracking_test.py` |
| `NPZ_PATH` | 仿真校验通过的关节轨迹缓存路径（`long_traj_verified.npz`） | `sim_long_trajectory.py`、`run_long_tracking_test.py` |

---

## 快速开始

建议遵循 **先仿真审计 → 再短片段验证 → 最后完整长轨迹实机跟踪** 的顺序执行：

### 1. 完整轨迹离线 IK、碰撞审计与仿真预览

```bash
# 1) 求解全帧逆解、执行 MuJoCo 3D 网格碰撞审计，生成 long_traj_verified.npz 并渲染 MP4 视频
python3 sim_long_trajectory.py --render

# 2) 打开本地 MuJoCo 3D 交互窗口循环播放（默认 1.0x，可调速）
python3 sim_long_trajectory.py --view --speed 1.0

# 3) 忽略已有 .npz 缓存，强制重新求解逆解与碰撞审计
python3 sim_long_trajectory.py --recompute --render
```

**功能要点**：
- 对输入 CSV 的全量帧（示例中 3636 帧，36.35 s @ 100 Hz）使用 `Marvin_Kine` 逐帧求解双臂逆解，检查关节限位、超程、奇异及腕部耦合约束（`BD67 < 110.5°`）。
- 在工作空间施加零碰撞锚点偏移（向前 `+80 mm`、向上 `+160 mm`、两侧各外展 `+40 mm`）。
- 在 MuJoCo 中逐帧执行 3D 网格碰撞检测（穿透阈值 `> 2 mm`，排除同臂相邻/腕部固定贴合及肩部安装座），并统计双臂法兰最近间距、高度范围与前伸距离。
- 支持渲染 `1280×720 @ 30 fps` MP4 视频及 3D 交互窗口（带左臂绿色 / 右臂橙色末端轨迹尾迹与 `Z = 0.70 m` 半透明参考桌面）。

### 2. 短片段双臂实机跟踪验证（前 3.0 s）

```bash
python3 run_short_tracking_test.py
```

**功能要点**：
- 截取 CSV 前 `3.0 s`（300 帧 @ 100 Hz），以**机械臂当前实测关节角**作为锚点进行相对位姿重定向与全帧离线 IK + 关节跳变（`<= 3°`）校验。
- 以 `0.15x` 慢速重采样至 `50 Hz` 流式轨迹（带起止各 `1.0 s` 余弦加减速，总计约 21 s），并校验峰值关节速度不超过 `25°/s`。
- 控制器限速 `15%` 下发位置指令，实时监控状态码、错误码与跟踪误差，执行完毕输出双臂 RMSE / MAX 误差并保存至 `tracking_test_log.csv`。

### 3. 完整长轨迹双臂实机跟踪

```bash
python3 run_long_tracking_test.py
```

**功能要点**：
- 加载 `sim_long_trajectory.py` 生成的 `long_traj_verified.npz`，**强制检查 `collision_count == 0`**，否则拒绝上机。
- 对 100 Hz 双臂关节序列执行**自适应限速平滑重采样**（50 Hz 下发、25 帧滑动窗口平滑、起止各 `1.5 s` 余弦斜坡），确保全部 14 个关节速度严格 `<= 15.0°/s` 且局部速度不超过原速 `0.35x`。
- 上使能后先以极低速（`5%`）经预设安全过渡点（`SAFE_MID_A` / `SAFE_MID_B`）平滑移动至长轨迹起点并确认到位，再切至 `15%` 限速执行完整同步跟踪。
- 全程记录指令与实测关节角至 `long_tracking_test_log.csv` 并输出统计结果。

---

## 数据格式与坐标系约定

### 1. 输入位姿 CSV（`*_poses.csv`）

原始轨迹为 `100 Hz` 左右手成对记录，脚本读取的关键列如下：

| 列名 | 说明 |
| --- | --- |
| `time_s` | 时间戳（秒） |
| `hand` | 左右手标识：`left`（映射到 A 臂）/ `right`（映射到 B 臂） |
| `gripper_x_m`, `gripper_y_m`, `gripper_z_m` | 世界坐标系下夹爪位置（米，脚本内部转换为毫米） |
| `qx`, `qy`, `qz`, `qw` | 世界坐标系下末端姿态四元数（XYZW 顺序） |

### 2. 坐标系映射

CSV 世界坐标系约定为 **Forward = `-X`、Right = `+Y`、Up = `+Z`**，通过以下旋转矩阵分别对齐到 Marvin 双臂基座坐标系：

- **A 臂（左臂，Forward=`+X`, Down=`+Y`, Left=`+Z`）**：
  `R_MAP_A = [[-1, 0, 0], [0, 0, -1], [0, -1, 0]]`
- **B 臂（右臂，Forward=`+X`, Up=`+Y`, Right=`+Z`）**：
  `R_MAP_B = [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]`

### 3. 缓存文件（`long_traj_verified.npz`）

由 `sim_long_trajectory.py` 生成，包含键：`t_arr`、`qL_deg`、`qR_deg`、`tcp_L`、`tcp_R`、`anchor_shift`、`collision_count`。

### 4. 实机跟踪日志 CSV

`tracking_test_log.csv` 与 `long_tracking_test_log.csv` 均按以下列保存（单位：秒 / 度）：

```text
t_s, cmd_a_1..cmd_a_7, fb_a_1..fb_a_7, cmd_b_1..cmd_b_7, fb_b_1..fb_b_7
```

---

## 关键参数速查

| 参数 | `run_short_tracking_test.py` | `run_long_tracking_test.py` | 说明 |
| --- | --- | --- | --- |
| `STREAM_HZ` | `50.0 Hz` | `50.0 Hz` | 实机流式位置指令下发频率 |
| `VEL_ACC_RATIO` / `STREAM_VEL_ACC` | `15%` | 过渡 `5%` / 跟踪 `15%` | 控制器速度与加速度百分比限制 |
| `SPEED_SCALE` / `MAX_SPEED_SCALE` | 固定 `0.15x` | 上限 `0.35x`（自适应限速） | 轨迹时间缩放比例 |
| `MAX_JOINT_VEL_DPS` | 离线校验上限 `25.0°/s` | 规划上限 `15.0°/s`（校验 `<20°/s`） | 单关节峰值角速度保护 |
| `RAMP_S` | `1.0 s` | `1.5 s` | 起止余弦加减速斜坡时长 |
| `MAX_TRACK_ERR_DEG` | `15.0°` | `15.0°` | 实时关节跟踪超差紧急中止阈值 |

---

## 实机安全须知

1. **硬件安全优先**：上机前请确保急停开关触手可及，双臂工作空间及桌面周边无人员和障碍物。
2. **上使能前全量核验**：实机脚本在上使能前会依次校验 UDP `frame_serial` 刷新、双臂清错状态、离线逆解/碰撞结果及关节速度上限。
3. **运行期实时保护**：执行过程中若检测到任一臂报错（`cur_state == 100` 或 `err_code != 0`）或关节跟踪误差超过 `15°`，会立即打印伺服错误码并中止下发。
4. **异常兜底**：所有实机脚本均在 `try ... finally` 中自动执行双臂下使能（`state=0`）并调用 `release_robot()` 释放连接。
