# UMI — 天机 Marvin Pro 双臂轨迹重定向、MuJoCo 仿真与实机跟踪

本项目面向 **天机 Marvin Pro (CCS-696 4.0)** 双臂 7 自由度机器人，提供一套从 **UMI 双手位姿轨迹（100 Hz CSV）** 到 **离线逆运动学（IK）求解、MuJoCo 3D 网格碰撞审计与视频渲染**，再到 **双臂实机 50 Hz 流式位置跟踪验证** 的完整可复现工具链。

---

## 目录结构

```text
.
├── common.py                           # 统一路径/环境变量解析、坐标映射、CSV 读取与误差统计
├── sim_long_trajectory.py              # 完整长轨迹离线 IK、MuJoCo 3D 碰撞审计、视频渲染与交互仿真
├── run_short_tracking_test.py          # 前 3.0s 短片段双臂实机慢速跟踪验证（支持 --dry-run）
├── run_long_tracking_test.py           # 完整长轨迹双臂实机自适应限速跟踪（支持 --dry-run）
├── scripts/
│   └── generate_sample_poses.py        # 合成 100 Hz 双手示例位姿 CSV 生成器（用于无真机一键复现）
├── docs/
│   └── marvin_pro_696_reference.md     # 天机 Marvin Pro CCS-696 4.0 硬件、DH 与腕部约束参考
├── requirements.txt                    # Python 依赖清单
├── .env.example                        # 本机路径与控制器 IP 配置模板
├── .gitignore                          # 忽略本地 .env 与大体积轨迹数据、视频、缓存和日志
└── README.md
```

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

## 参考代码与上游依赖（References & Credits）

本项目的控制协议、运动学求解与仿真框架主要参考并依赖以下项目与代码：

1. **天机-孚晞 MARVIN 机器人控制与运动学 SDK**：[`cynthia-you/TJ_FX_ROBOT_CONTRL_SDK`](https://github.com/cynthia-you/TJ_FX_ROBOT_CONTRL_SDK)（实测基于 `master` 分支 commit `2d4c45b`，适配控制器版本 `>= 100343`）
   - **实机位置控制流程**：参考 `SDK_PYTHON/fx_robot.py`（`Marvin_Robot`、`DCSS`）、`DEMO_PYTHON/showcase_position.py`、`DEMO_PYTHON/showcase_servo_error.py`、`python_doc_contrl.md` 与 `DCSS_README.md`，实现「连接 → UDP `frame_serial` 刷新确认 → 双臂清错 → 设置速度/加速度并切位置模式（`state=1`）→ 50 Hz `set_joint_cmd_pose` 同步流式下发 → `finally` 下使能（`state=0`）并 `release_robot()`」。
   - **双臂运动学正逆解与限位校验**：参考 `SDK_PYTHON/fx_kine.py`（`Marvin_Kine`、`FX_InvKineSolvePara`）、`DEMO_PYTHON/showcase_kine_two_arms.py`、`DEMO_PYTHON/showcase_kinematics_all_functions.py`、`python_doc_kine.md` 以及 4.0 机型配置文件 `CommonConfig/ccs_m6_40.MvKDCfg`（含 `BD67` 腕部耦合约束校验）。
   - **Linux 动态库编译脚本**：直接使用上游 `marvinSDK_ubuntu_100343.sh` 编译 `libMarvinSDK.so`、`libKine.so` 与 `libInterfCheck.so`。
2. **MuJoCo 物理与可视化引擎**：[`google-deepmind/mujoco`](https://github.com/google-deepmind/mujoco)
   - 使用 `mujoco.MjSpec` 动态载入并修正 URDF（替换简化网格、补充参考桌面与灯光）、`mujoco.mj_forward` 逐帧执行 3D 网格碰撞检测（`data.contact`），以及 `mujoco.Renderer` / `mujoco.viewer.launch_passive` 完成离屏 MP4 渲染与实时 3D 交互预览。
3. **UMI（Universal Manipulation Interface）双手位姿采集约定**：参考 [UMI](https://umi-gripper.github.io/) 手持夹爪双手位姿数据表示（100 Hz 左右手 `gripper_x/y/z_m` + 四元数 `qx/qy/qz/qw`），通过相对位姿重定向映射至双臂机器人基座坐标系。
4. **双臂 URDF 模型资产（`505_696URDF`）**：使用天机 Marvin Pro（505/696 带夹爪构型）厂商提供的 `urdf/505_696_with_jiazhao.urdf` 与 `meshes/*.STL`（及简化网格 `meshes/meshes_simplified/base_link.STL`）。由于模型资产体积较大且归属设备厂商，仓库不包含 STL 文件，需按下方步骤放入本地目录。

---

## 完整复现指南（Step-by-Step）

### 推荐目录布局

将本仓库、天机 SDK 与双臂 URDF 模型放在同一父目录下，脚本即可**零配置自动识别路径**（也可通过 `.env` 或命令行参数自由指定任意路径）：

```text
workspace/
├── umi/                        # 本仓库 (https://github.com/Yangfan-000/umi)
├── TJ_FX_ROBOT_CONTRL_SDK/     # 天机控制与运动学 SDK
└── 505_696URDF/                # 双臂 URDF 模型（仅仿真/碰撞审计需要）
    ├── urdf/505_696_with_jiazhao.urdf
    └── meshes/
        ├── meshes_simplified/base_link.STL   # 可选，优先加载以加速渲染
        └── *.STL
```

### Step 1：创建 Python 环境并安装依赖

实测环境：Ubuntu 24.04 x86_64、`g++ 13.3.0`、Python `3.10.22`（`numpy 2.2.6`、`mujoco 3.17.0`、`imageio 2.38.0`、`imageio-ffmpeg 0.8.2`）。

```bash
conda create -n marvin python=3.10 -y
conda activate marvin

git clone https://github.com/Yangfan-000/umi.git
cd umi
pip install -r requirements.txt
```

### Step 2：获取并编译天机 SDK（`TJ_FX_ROBOT_CONTRL_SDK`）

```bash
cd ..
git clone https://github.com/cynthia-you/TJ_FX_ROBOT_CONTRL_SDK.git
cd TJ_FX_ROBOT_CONTRL_SDK

# 1) 编译 Linux x86_64 动态库并复制到 SDK_PYTHON/
bash marvinSDK_ubuntu_100343.sh

# 2) 关键：CommonConfig/ 下只保留与 Marvin Pro 4.0 匹配的唯一 .MvKDCfg 文件
mkdir -p unused_cfg_backup
find CommonConfig -maxdepth 1 -name '*.MvKDCfg' ! -name 'ccs_m6_40.MvKDCfg' -exec mv {} unused_cfg_backup/ \;
```

> 更多 Marvin Pro 4.0 硬件参数、DH 连杆尺寸与网络配置见 [docs/marvin_pro_696_reference.md](docs/marvin_pro_696_reference.md)。

### Step 3：配置路径（可选）

如果 SDK、URDF 或控制器 IP 不在默认位置，复制 `.env.example` 为 `.env` 并修改：

```bash
cd ../umi
cp .env.example .env
# 按需编辑 MARVIN_SDK_ROOT / MARVIN_URDF_DIR / MARVIN_ROBOT_IP / UMI_POSES_CSV
```

所有路径同样支持通过脚本命令行参数覆盖（优先级：`命令行参数 > 环境变量 / .env > 相对默认路径`）。

### Step 4：无硬件一键复现（合成示例轨迹全链路验证）

即使当前未连接实机或没有自有 UMI 采集数据，也可以用内置生成器 1 分钟跑通完整离线流程：

```bash
# 1) 生成 5.0s (501 帧/手 @ 100 Hz) 合成双臂示例轨迹
python3 scripts/generate_sample_poses.py --output examples/sample_poses.csv --duration 5.0

# 2) 离线全帧 IK + MuJoCo 3D 网格碰撞审计 + 离屏渲染 MP4（无显示器环境建议加 MUJOCO_GL=egl）
MUJOCO_GL=egl python3 sim_long_trajectory.py \
  --csv examples/sample_poses.csv \
  --npz examples/sample_verified.npz \
  --mp4 examples/sample_sim.mp4 \
  --recompute --render --no-view

# 3) 若有本地桌面显示器，打开 MuJoCo 3D 交互窗口循环预览
python3 sim_long_trajectory.py --npz examples/sample_verified.npz --view --speed 1.0

# 4) 短片段实机脚本离线预检（不连接实机）
python3 run_short_tracking_test.py --csv examples/sample_poses.csv --dry-run

# 5) 完整长轨迹实机脚本离线预检（校验 collision_count==0 及自适应限速，不连接实机）
python3 run_long_tracking_test.py --npz examples/sample_verified.npz --dry-run
```

### Step 5：接入真实 UMI 位姿 CSV 并上机验证

确保上位机与控制器网络连通（如 `ping 6.6.7.190`），且已关闭 `MarvinPlatform` 等其他占用程序：

```bash
# 1) 先在仿真中对真实长轨迹做全帧 IK 与 3D 网格碰撞审计，确认 collision_count == 0
MUJOCO_GL=egl python3 sim_long_trajectory.py \
  --csv /path/to/your_poses.csv \
  --npz long_traj_verified.npz \
  --mp4 sim_long_trajectory.mp4 \
  --recompute --render --no-view

# 2) 短片段实机验证（截取前 3.0s，以当前实测姿态为锚点，0.15x 慢速 50 Hz 跟踪）
python3 run_short_tracking_test.py --ip 6.6.7.190 --csv /path/to/your_poses.csv

# 3) 完整长轨迹实机跟踪（经安全过渡点低速到位，自适应限速 <=15°/s，50 Hz 同步跟踪）
python3 run_long_tracking_test.py --ip 6.6.7.190 --npz long_traj_verified.npz
```

---

## 实测基准结果

在天机 Marvin Pro (CCS-696 4.0) 上的实测验证数据：

- **完整长轨迹仿真审计（3636 帧，36.35 s @ 100 Hz）**
  - 双臂全量 3636/3636 帧逆解通过（无超限、无奇异、满足 `BD67 < 110.5°`）。
  - MuJoCo 3D 网格碰撞数：`0`（穿透阈值 `> 2 mm`）。
  - 自适应限速重采样后流式长度：`8650` 步（`173.0 s @ 50 Hz`），A/B 臂峰值关节速度严格限制在 `15.00°/s`。
- **前 3.0 s 短片段双臂实机跟踪（`0.15x`，1048 步，20.94 s @ 50 Hz）**
  - A 臂关节跟踪：`RMSE = 0.301°`，`MAX = 1.651°`
  - B 臂关节跟踪：`RMSE = 0.279°`，`MAX = 1.858°`

---

## 数据格式与坐标系约定

### 1. 输入位姿 CSV（`*_poses.csv`）

原始轨迹为 `100 Hz` 左右手成对记录，必需列如下：

| 列名 | 说明 |
| --- | --- |
| `time_s` | 时间戳（秒） |
| `hand` | 左右手标识：`left`（映射到 A 臂）/ `right`（映射到 B 臂） |
| `gripper_x_m`, `gripper_y_m`, `gripper_z_m` | 世界坐标系下夹爪位置（米，脚本内部转换为毫米） |
| `qx`, `qy`, `qz`, `qw` | 世界坐标系下末端姿态四元数（XYZW 顺序） |

### 2. 坐标系映射与工作空间锚点偏移

CSV 世界坐标系约定为 **Forward = `-X`、Right = `+Y`、Up = `+Z`**，旋转对齐矩阵定义在 `common.py`：

- **A 臂（左臂，Forward=`+X`, Down=`+Y`, Left=`+Z`）**：`R_MAP_A = [[-1, 0, 0], [0, 0, -1], [0, -1, 0]]`
- **B 臂（右臂，Forward=`+X`, Up=`+Y`, Right=`+Z`）**：`R_MAP_B = [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]`

长轨迹在 `sim_long_trajectory.py` 中默认叠加零碰撞工作空间锚点偏移（可通过 `--shift-fwd` / `--shift-up` / `--shift-out` 调整）：向前 `+80 mm`、向上 `+160 mm`、两侧各外展 `+40 mm`。

### 3. 缓存与实机日志格式

- **`long_traj_verified.npz`**：包含键 `t_arr`、`qL_deg`、`qR_deg`、`tcp_L`、`tcp_R`、`anchor_shift`、`collision_count`。
- **实机跟踪日志 CSV**（`tracking_test_log.csv` / `long_tracking_test_log.csv`，单位：秒 / 度）：
  ```text
  t_s, cmd_a_1..cmd_a_7, fb_a_1..fb_a_7, cmd_b_1..cmd_b_7, fb_b_1..fb_b_7
  ```

---

## 关键参数速查

| 参数 | `run_short_tracking_test.py` | `run_long_tracking_test.py` | 说明 |
| --- | --- | --- | --- |
| `--stream-hz` | `50.0 Hz` | `50.0 Hz` | 实机流式位置指令下发频率 |
| `--vel-acc` / `--approach-vel-acc` / `--stream-vel-acc` | `15%` | 过渡 `5%` / 跟踪 `15%` | 控制器速度与加速度百分比限制 |
| `--speed-scale` / `--max-speed-scale` | 固定 `0.15x` | 上限 `0.35x`（自适应限速） | 轨迹时间缩放比例 |
| `--max-joint-vel` | 离线校验上限 `25.0°/s` | 规划上限 `15.0°/s`（校验 `<20°/s`） | 单关节峰值角速度保护 |
| `--ramp-s` | `1.0 s` | `1.5 s` | 起止余弦加减速斜坡时长 |
| `--max-err` | `15.0°` | `15.0°` | 实时关节跟踪超差紧急中止阈值 |

---

## 实机安全须知与常见问题排查

### 安全机制
1. **硬件安全优先**：上机前请确保急停开关触手可及，双臂工作空间及桌面周边无人员和障碍物。
2. **上使能前全量核验**：实机脚本在上使能前会依次校验 UDP `frame_serial` 刷新、双臂清错状态、离线逆解/碰撞结果（长轨迹强制要求 `collision_count == 0`）及关节速度上限。
3. **运行期实时保护**：若检测到任一臂报错（`cur_state == 100` 或 `err_code != 0`）或关节跟踪误差超过 `15°`，立即打印伺服错误码并中止下发。
4. **异常兜底**：所有实机脚本均在 `try ... finally` 中自动执行双臂下使能（`state=0`）并调用 `release_robot()` 释放连接。

### 常见问题排查
- **报错 `UDP frame_serial 未刷新`**：确认与控制器同网段、关闭防火墙阻断，且已关闭 `MarvinPlatform` 或其他占用 SDK 的进程（控制器同一时间仅支持单连接）。
- **离线 IK 报错或 `BD67` 异常**：检查 `TJ_FX_ROBOT_CONTRL_SDK/CommonConfig/` 下是否混入了旧版 `.MvKDCfg`，务必只保留 `ccs_m6_40.MvKDCfg`。
- **SSH / 无头服务器运行 `--render` 失败**：在命令前指定 `MUJOCO_GL=egl`（或 `MUJOCO_GL=osmesa`）并添加 `--no-view`。
- **未提供 `meshes_simplified/base_link.STL`**：`sim_long_trajectory.py` 会自动回退加载原始 `base_link.STL`，若网格面数超过 MuJoCo 限制，请先用 Blender/MeshLab 对 `base_link.STL` 抽稀后放入 `meshes/meshes_simplified/base_link.STL`。
