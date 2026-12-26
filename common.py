#!/usr/bin/env python3
"""
公共配置、路径解析、坐标变换与日志统计模块。

支持通过 命令行参数 > 环境变量 / 本地 .env > 项目相对默认路径 三级优先级解析外部依赖，
避免在代码中硬编码个人本机路径。
"""
import csv
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 实机标定默认参考起始关节角（天机 Marvin Pro CCS-696 4.0，单位：度）
Q_INIT_A = [97.404, -63.026, -63.025, -114.590, -21.200, 7.449, 31.511]
Q_INIT_B = [-97.404, -63.026, 63.023, -114.589, 21.200, 7.449, -31.513]

# 坐标轴对齐矩阵（CSV 世界系：Forward=-X, Right=+Y, Up=+Z）
# A 臂（左臂）基座：Forward=+X, Down=+Y (Gravity=[0, +9.81, 0]), Left=+Z
R_MAP_A = np.array([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], dtype=float)
# B 臂（右臂）基座：Forward=+X, Up=+Y (Gravity=[0, -9.81, 0]), Right=+Z
R_MAP_B = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=float)

REQUIRED_POSE_COLUMNS = (
    "time_s",
    "hand",
    "gripper_x_m",
    "gripper_y_m",
    "gripper_z_m",
    "qx",
    "qy",
    "qz",
    "qw",
)


def load_dotenv(env_path: Optional[str] = None) -> None:
    """轻量读取项目根目录 .env 文件（仅补充未在系统环境中设置的变量）。"""
    path = env_path or os.path.join(PROJECT_ROOT, ".env")
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


load_dotenv()


def resolve_sdk_root(sdk_root: Optional[str] = None) -> str:
    raw = sdk_root or os.environ.get("MARVIN_SDK_ROOT") or os.path.join(PROJECT_ROOT, "..", "TJ_FX_ROBOT_CONTRL_SDK")
    return os.path.abspath(os.path.expanduser(raw))


def resolve_cfg_path(sdk_root: str, cfg_path: Optional[str] = None) -> str:
    raw = cfg_path or os.environ.get("MARVIN_CFG_PATH") or os.path.join(sdk_root, "CommonConfig", "ccs_m6_40.MvKDCfg")
    return os.path.abspath(os.path.expanduser(raw))


def resolve_urdf_paths(
    urdf_path: Optional[str] = None,
    mesh_dir: Optional[str] = None,
) -> Tuple[str, str]:
    urdf_dir = os.environ.get("MARVIN_URDF_DIR") or os.path.join(PROJECT_ROOT, "..", "505_696URDF")
    urdf_dir = os.path.abspath(os.path.expanduser(urdf_dir))

    raw_urdf = urdf_path or os.environ.get("MARVIN_URDF_PATH") or os.path.join(
        urdf_dir, "urdf", "505_696_with_jiazhao.urdf"
    )
    raw_mesh = mesh_dir or os.environ.get("MARVIN_MESH_DIR") or os.path.join(urdf_dir, "meshes")
    return os.path.abspath(os.path.expanduser(raw_urdf)), os.path.abspath(os.path.expanduser(raw_mesh))


def resolve_default_robot_ip() -> str:
    return os.environ.get("MARVIN_ROBOT_IP", "6.6.7.190")


def resolve_default_csv_path() -> str:
    raw = os.environ.get("UMI_POSES_CSV") or os.path.join(PROJECT_ROOT, "20261212_230356_IAQEB26044T64Y_poses.csv")
    return os.path.abspath(os.path.expanduser(raw))


def resolve_default_npz_path() -> str:
    raw = os.environ.get("UMI_VERIFIED_NPZ") or os.path.join(PROJECT_ROOT, "long_traj_verified.npz")
    return os.path.abspath(os.path.expanduser(raw))


def resolve_default_mp4_path() -> str:
    raw = os.environ.get("UMI_SIM_MP4") or os.path.join(PROJECT_ROOT, "sim_long_trajectory.mp4")
    return os.path.abspath(os.path.expanduser(raw))


def _ensure_sdk_on_path(sdk_root: str) -> None:
    if not os.path.isdir(sdk_root):
        raise FileNotFoundError(
            f"找不到天机 SDK 目录: {sdk_root}\n"
            "请先克隆 https://github.com/cynthia-you/TJ_FX_ROBOT_CONTRL_SDK 并编译 .so，"
            "然后通过 --sdk-root 或环境变量 MARVIN_SDK_ROOT 指定路径。"
        )
    if sdk_root not in sys.path:
        sys.path.insert(0, sdk_root)


def import_marvin_kine(sdk_root: str):
    _ensure_sdk_on_path(sdk_root)
    from SDK_PYTHON.fx_kine import FX_InvKineSolvePara, Marvin_Kine

    return Marvin_Kine, FX_InvKineSolvePara


def import_marvin_robot(sdk_root: str):
    _ensure_sdk_on_path(sdk_root)
    from SDK_PYTHON.fx_robot import DCSS, Marvin_Robot

    return Marvin_Robot, DCSS


def quat_xyzw_to_R(x: float, y: float, z: float, w: float) -> np.ndarray:
    """将 XYZW 顺序四元数归一化并转换为 3x3 旋转矩阵。"""
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        raise ValueError("检测到零模长四元数，无法转换为旋转矩阵")
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def load_pose_csv(
    csv_path: str,
    n_frames: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Tuple[np.ndarray, List[np.ndarray]]]]:
    """
    读取 100 Hz 双手位姿 CSV，返回 (相对时间轴 t_arr, {'left': (pos_mm, R_list), 'right': (pos_mm, R_list)})。
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"找不到轨迹 CSV 文件: {csv_path}\n"
            "可通过 --csv 指定自有 UMI 轨迹，或先运行 `python3 scripts/generate_sample_poses.py` 生成合成示例轨迹。"
        )
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        missing = [c for c in REQUIRED_POSE_COLUMNS if c not in fieldnames]
        if missing:
            raise ValueError(f"CSV 缺少必需列: {missing} (文件: {csv_path})")
        rows = list(reader)

    hands_rows = {
        "left": [r for r in rows if r["hand"] == "left"],
        "right": [r for r in rows if r["hand"] == "right"],
    }
    available = min(len(hands_rows["left"]), len(hands_rows["right"]))
    if available == 0:
        raise ValueError(f"CSV 中未找到完整的 left/right 双手位姿数据: {csv_path}")

    if n_frames is None:
        use_n = available
    else:
        if available < n_frames:
            raise RuntimeError(f"可用双手帧数不足: {available} < {n_frames}")
        use_n = n_frames

    t_arr = np.array([float(r["time_s"]) for r in hands_rows["left"][:use_n]], dtype=float)
    t_arr = t_arr - t_arr[0]

    out: Dict[str, Tuple[np.ndarray, List[np.ndarray]]] = {}
    for hand in ("left", "right"):
        hrows = hands_rows[hand][:use_n]
        gpos_mm = (
            np.array(
                [[float(r["gripper_x_m"]), float(r["gripper_y_m"]), float(r["gripper_z_m"])] for r in hrows],
                dtype=float,
            )
            * 1000.0
        )
        R_list = [
            quat_xyzw_to_R(float(r["qx"]), float(r["qy"]), float(r["qz"]), float(r["qw"]))
            for r in hrows
        ]
        out[hand] = (gpos_mm, R_list)

    return t_arr, out


def save_and_summarize_log(
    log_path: str,
    log_rows: List[List[float]],
    total_steps: int,
    aborted: bool,
    final_a: List[float],
    final_b: List[float],
    title: str,
) -> None:
    """保存双臂跟踪 CSV 日志并打印 RMSE / MAX 误差统计。"""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = (
            ["t_s"]
            + [f"cmd_a_{j}" for j in range(1, 8)]
            + [f"fb_a_{j}" for j in range(1, 8)]
            + [f"cmd_b_{j}" for j in range(1, 8)]
            + [f"fb_b_{j}" for j in range(1, 8)]
        )
        w.writerow(header)
        w.writerows(log_rows)

    arr = np.array(log_rows, dtype=float)
    ea = arr[:, 1:8] - arr[:, 8:15]
    eb = arr[:, 15:22] - arr[:, 22:29]
    print(f"{title}:")
    print(f"   状态: {'中途异常中止' if aborted else '完整执行完成'} ({len(log_rows)}/{total_steps} 步)")
    print(f"   A 臂关节跟踪: RMSE={np.sqrt(np.mean(ea**2)):.3f}°, MAX={np.max(np.abs(ea)):.3f}°")
    print(f"   B 臂关节跟踪: RMSE={np.sqrt(np.mean(eb**2)):.3f}°, MAX={np.max(np.abs(eb)):.3f}°")
    print(f"   最终位置 A={final_a}")
    print(f"   最终位置 B={final_b}")
    print(f"   日志已保存至: {log_path}")
