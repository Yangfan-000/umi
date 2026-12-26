#!/usr/bin/env python3
"""
生成符合 UMI 位姿格式的合成双臂示例轨迹 CSV（100 Hz），用于无采集数据时的一键复现与功能验证。

用法:
  python3 scripts/generate_sample_poses.py
  python3 scripts/generate_sample_poses.py --output examples/sample_poses.csv --duration 5.0
"""
import argparse
import csv
import math
import os


def euler_xyz_to_quat_xyzw(rx: float, ry: float, rz: float):
    """ZYX/XYZ 小角度合成测试用欧拉角 -> 单位四元数 (qx, qy, qz, qw)。"""
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    qx = sx * cy * cz + cx * sy * sz
    qy = cx * sy * cz - sx * cy * sz
    qz = cx * cy * sz + sx * sy * cz
    qw = cx * cy * cz - sx * sy * sz
    return qx, qy, qz, qw


def main():
    parser = argparse.ArgumentParser(description="生成合成双臂 100 Hz UMI 位姿示例 CSV")
    parser.add_argument(
        "--output",
        default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "sample_poses.csv"),
        help="输出 CSV 路径（默认 examples/sample_poses.csv）",
    )
    parser.add_argument("--duration", type=float, default=5.0, help="轨迹时长 (s，默认 5.0)")
    parser.add_argument("--hz", type=float, default=100.0, help="采样频率 (Hz，默认 100.0)")
    args = parser.parse_args()

    out_path = os.path.abspath(os.path.expanduser(args.output))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    n_frames = int(round(args.duration * args.hz)) + 1
    fieldnames = [
        "time_s",
        "row",
        "hand",
        "camera_slot",
        "gripper_x_m",
        "gripper_y_m",
        "gripper_z_m",
        "qx",
        "qy",
        "qz",
        "qw",
        "tcp_x_m",
        "tcp_y_m",
        "tcp_z_m",
        "opening_rad",
    ]

    # 平滑双向协同运动：使用 (1 - cos(2*pi*u))/2 包络确保起止位置/速度平滑归零
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for k in range(n_frames):
            t = k / args.hz
            u = t / max(args.duration, 1e-6)
            env = 0.5 * (1.0 - math.cos(2.0 * math.pi * u))
            s1 = math.sin(2.0 * math.pi * u)
            s2 = math.sin(4.0 * math.pi * u)

            for hand, cam, base_y, side_sign in [
                ("left", "cam01", 0.32, -1.0),
                ("right", "cam00", 0.64, +1.0),
            ]:
                # CSV 世界系：Forward=-X, Right=+Y, Up=+Z
                gx = -0.65 - 0.045 * env
                gy = base_y + side_sign * 0.030 * env + 0.015 * s1 * env
                gz = -0.28 + 0.040 * env + 0.012 * s2 * env

                rx = math.radians(6.0 * s1 * env)
                ry = math.radians(5.0 * env)
                rz = math.radians(side_sign * 8.0 * env)
                qx, qy, qz, qw = euler_xyz_to_quat_xyzw(rx, ry, rz)

                writer.writerow(
                    {
                        "time_s": f"{t:.4f}",
                        "row": k,
                        "hand": hand,
                        "camera_slot": cam,
                        "gripper_x_m": f"{gx:.6f}",
                        "gripper_y_m": f"{gy:.6f}",
                        "gripper_z_m": f"{gz:.6f}",
                        "qx": f"{qx:.6f}",
                        "qy": f"{qy:.6f}",
                        "qz": f"{qz:.6f}",
                        "qw": f"{qw:.6f}",
                        "tcp_x_m": f"{gx - 0.10:.6f}",
                        "tcp_y_m": f"{gy:.6f}",
                        "tcp_z_m": f"{gz - 0.02:.6f}",
                        "opening_rad": f"{0.65 - 0.25 * env:.4f}",
                    }
                )

    print(f"已生成合成双臂示例轨迹: {out_path} ({n_frames} 帧/手, {args.duration:.1f}s @ {args.hz:.0f} Hz)")


if __name__ == "__main__":
    main()
