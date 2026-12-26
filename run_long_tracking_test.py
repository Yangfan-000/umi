#!/usr/bin/env python3
"""
天机 Marvin Pro (696) 完整双臂长轨迹实机跟踪测试脚本。

安全流程:
1. 连接控制器 -> 验证 UDP frame_serial 刷新 -> 双臂清错并核验
2. 加载已在 MuJoCo 通过零碰撞 & IK 校验的关节轨迹 long_traj_verified.npz
3. 先以极低速 (vel=5%, acc=5%) 经安全过渡点平滑移动到轨迹起点 q_start，确认到位
4. 对 100 Hz 轨迹做自适应限速平滑重采样（峰值关节速度严格 <= 15.0°/s，50 Hz 流式下发，带起止平滑加减速）
5. 切 vel/acc=15% 同步流式跟踪，实时监控状态/错误码/跟踪超差(>15°)，异常立即中止
6. 结束或任何异常路径均在 finally 中对双臂下使能 (state=0) 并调用 release_robot()
"""
import argparse
import math
import os
import time

import numpy as np

from common import (
    PROJECT_ROOT,
    import_marvin_robot,
    resolve_default_npz_path,
    resolve_default_robot_ip,
    resolve_sdk_root,
    save_and_summarize_log,
)

# 过渡安全中间点（先平稳抬升并外展离开机身，再进入轨迹起点）
SAFE_MID_A = [45.0, -35.0, -20.0, -70.0, -40.0, 0.0, 20.0]
SAFE_MID_B = [-45.0, -35.0, 20.0, -70.0, 40.0, 0.0, -20.0]

APPROACH_VEL_ACC = 5       # 过渡阶段极低速 5%
STREAM_VEL_ACC = 15        # 流式跟踪阶段控制器限速 15%（≈27°/s 上限）
MAX_JOINT_VEL_DPS = 15.0   # 轨迹自身严格关节限速 15.0°/s
MAX_SPEED_SCALE = 0.35     # 轨迹局部最快不超过原速 0.35x
STREAM_HZ = 50.0           # 50 Hz 下发节拍 (20 ms)
RAMP_S = 1.5               # 起止各 1.5 秒平滑加减速
MAX_TRACK_ERR_DEG = 15.0   # 实时跟踪超差保护阈值 (度)


def build_adaptive_stream(
    qL_100: np.ndarray,
    qR_100: np.ndarray,
    max_joint_vel_dps: float = MAX_JOINT_VEL_DPS,
    max_speed_scale: float = MAX_SPEED_SCALE,
    stream_hz: float = STREAM_HZ,
    ramp_s: float = RAMP_S,
):
    """对 100 Hz 双臂关节轨迹做平滑限速重采样 -> 50 Hz 流式轨迹，保证所有 14 轴速度 <= max_joint_vel_dps。"""
    n = len(qL_100)
    dqL = np.max(np.abs(np.diff(qL_100, axis=0)), axis=1)
    dqR = np.max(np.abs(np.diff(qR_100, axis=0)), axis=1)
    dq = np.maximum(dqL, dqR)  # 每 100Hz 步的最大单轴位移 (deg)

    # 每步所需的最小物理时间 (s)
    dts_raw = np.maximum(0.01 / max_speed_scale, dq / max_joint_vel_dps)
    # 用滑动窗口平滑 dt 曲线（消除加速度突变），窗口 25 帧 (0.25s 原始时间)
    win = min(25, len(dts_raw))
    if win % 2 == 0 and win > 1:
        win -= 1
    if win >= 3:
        kernel = np.ones(win) / win
        dts_smooth = np.convolve(np.pad(dts_raw, (win // 2, win // 2), mode="edge"), kernel, mode="valid")
        dts = np.maximum(dts_raw, dts_smooth)
    else:
        dts = dts_raw

    t_nonlin = np.zeros(n, dtype=float)
    t_nonlin[1:] = np.cumsum(dts)
    T_core = t_nonlin[-1]

    # 叠加起止余弦斜坡（使起止速度严格从 0 起步并平滑归 0）
    T_total = T_core + ramp_s
    n_steps = int(round(T_total * stream_hz)) + 1
    t_real = np.linspace(0.0, T_total, n_steps)

    v = np.ones_like(t_real)
    mask_in = t_real < ramp_s
    v[mask_in] = 0.5 * (1.0 - np.cos(math.pi * t_real[mask_in] / ramp_s))
    mask_out = t_real > (T_total - ramp_s)
    v[mask_out] = 0.5 * (1.0 - np.cos(math.pi * (T_total - t_real[mask_out]) / ramp_s))

    s = np.zeros_like(t_real)
    s[1:] = np.cumsum(0.5 * (v[:-1] + v[1:]) * np.diff(t_real))
    if s[-1] > 0:
        s = s * (T_core / s[-1])

    qL_out = np.zeros((n_steps, 7), dtype=float)
    qR_out = np.zeros((n_steps, 7), dtype=float)
    for j in range(7):
        qL_out[:, j] = np.interp(s, t_nonlin, qL_100[:, j])
        qR_out[:, j] = np.interp(s, t_nonlin, qR_100[:, j])
    return qL_out, qR_out


def move_and_wait(robot, dcss, target_a: list, target_b: list, label: str, timeout_s: float = 45.0):
    robot.clear_set()
    robot.set_joint_cmd_pose(arm="A", joints=target_a)
    robot.set_joint_cmd_pose(arm="B", joints=target_b)
    robot.send_cmd()
    print(f"   -> 移动至 {label} ...")

    t0 = time.time()
    step = 0
    while time.time() - t0 < timeout_s:
        time.sleep(0.2)
        step += 1
        data = robot.subscribe(dcss)
        st_a, st_b = data["states"][0], data["states"][1]
        if st_a["cur_state"] == 100 or st_a["err_code"] != 0 or st_b["cur_state"] == 100 or st_b["err_code"] != 0:
            robot.get_servo_error_code("A", lang="CN")
            robot.get_servo_error_code("B", lang="CN")
            raise RuntimeError(
                f"移动至 {label} 报错: A(state={st_a['cur_state']},err={st_a['err_code']}), "
                f"B(state={st_b['cur_state']},err={st_b['err_code']})"
            )
        pos_a = [float(x) for x in data["outputs"][0]["fb_joint_pos"]]
        pos_b = [float(x) for x in data["outputs"][1]["fb_joint_pos"]]
        ea = max(abs(p - t) for p, t in zip(pos_a, target_a))
        eb = max(abs(p - t) for p, t in zip(pos_b, target_b))
        if step % 10 == 0:
            print(f"      [{time.time()-t0:4.1f}s] 距 {label} 最大偏差 A={ea:.2f}°, B={eb:.2f}°")
        if (
            ea < 0.2
            and eb < 0.2
            and data["outputs"][0]["low_speed_flag"] == b"\x01"
            and data["outputs"][1]["low_speed_flag"] == b"\x01"
        ):
            print(f"   ✓ 已到位 {label}（用时 {time.time()-t0:.1f}s）")
            return
    raise RuntimeError(f"移动至 {label} 超时 ({timeout_s}s)")


def parse_args():
    parser = argparse.ArgumentParser(description="Marvin Pro 完整双臂长轨迹实机跟踪测试脚本")
    parser.add_argument("--ip", default=None, help="机械臂控制器 IP（默认读 MARVIN_ROBOT_IP 或 6.6.7.190）")
    parser.add_argument("--npz", default=None, help="已校验轨迹缓存 .npz 路径")
    parser.add_argument("--log", default=os.path.join(PROJECT_ROOT, "long_tracking_test_log.csv"), help="跟踪日志输出路径")
    parser.add_argument("--sdk-root", default=None, help="TJ_FX_ROBOT_CONTRL_SDK 根目录")
    parser.add_argument("--approach-vel-acc", type=int, default=APPROACH_VEL_ACC, help="过渡阶段速度/加速度百分比 (默认 5)")
    parser.add_argument("--stream-vel-acc", type=int, default=STREAM_VEL_ACC, help="流式跟踪阶段速度/加速度百分比 (默认 15)")
    parser.add_argument("--max-joint-vel", type=float, default=MAX_JOINT_VEL_DPS, help="轨迹严格单轴限速 (°/s，默认 15.0)")
    parser.add_argument("--max-speed-scale", type=float, default=MAX_SPEED_SCALE, help="轨迹局部最大倍率 (默认 0.35)")
    parser.add_argument("--stream-hz", type=float, default=STREAM_HZ, help="流式下发频率 (Hz，默认 50.0)")
    parser.add_argument("--ramp-s", type=float, default=RAMP_S, help="起止平滑加减速时长 (s，默认 1.5)")
    parser.add_argument("--max-err", type=float, default=MAX_TRACK_ERR_DEG, help="实时跟踪超差保护阈值 (度，默认 15.0)")
    parser.add_argument("--dry-run", action="store_true", help="仅做 .npz 零碰撞校验与自适应限速重采样预检，不连接实机")
    return parser.parse_args()


def main():
    args = parse_args()
    sdk_root = resolve_sdk_root(args.sdk_root)
    robot_ip = args.ip or resolve_default_robot_ip()
    npz_path = os.path.abspath(os.path.expanduser(args.npz)) if args.npz else resolve_default_npz_path()
    log_path = os.path.abspath(os.path.expanduser(args.log))

    if not os.path.exists(npz_path):
        raise SystemExit(
            f"找不到已校验轨迹文件: {npz_path}\n"
            "请先运行 `python3 sim_long_trajectory.py --recompute --no-view` 生成零碰撞缓存文件。"
        )

    cached = np.load(npz_path)
    qL_100 = cached["qL_deg"]
    qR_100 = cached["qR_deg"]
    col_cnt = int(cached["collision_count"])
    if col_cnt != 0:
        raise SystemExit(f"轨迹存在仿真碰撞 ({col_cnt})，拒绝上机")

    print(f"1. 加载已校验轨迹 ({len(qL_100)} 帧, 仿真碰撞={col_cnt}) 并生成 {args.stream_hz:.0f} Hz 限速平滑轨迹...")
    qL_stream, qR_stream = build_adaptive_stream(
        qL_100,
        qR_100,
        max_joint_vel_dps=args.max_joint_vel,
        max_speed_scale=args.max_speed_scale,
        stream_hz=args.stream_hz,
        ramp_s=args.ramp_s,
    )
    max_vL = np.max(np.abs(np.diff(qL_stream, axis=0))) * args.stream_hz
    max_vR = np.max(np.abs(np.diff(qR_stream, axis=0))) * args.stream_hz
    dur_s = len(qL_stream) / args.stream_hz
    print(f"   流式轨迹共 {len(qL_stream)} 步 ({dur_s:.1f}s @ {args.stream_hz:.0f}Hz)")
    print(f"   实测峰值关节速度: A={max_vL:.2f}°/s, B={max_vR:.2f}°/s")
    if max_vL > 20.0 or max_vR > 20.0:
        raise SystemExit("流式峰值速度超限 (>20°/s)，中止")

    if args.dry_run:
        print(f"   [--dry-run] 预检通过！轨迹起点 A={np.round(qL_stream[0], 3).tolist()}, B={np.round(qR_stream[0], 3).tolist()}")
        return

    Marvin_Robot, DCSS = import_marvin_robot(sdk_root)
    robot = Marvin_Robot()
    dcss = DCSS()
    if not robot.connect(robot_ip):
        raise SystemExit(f"连接 {robot_ip} 失败")

    enabled = False
    try:
        # 2. 验证 UDP 帧刷新
        last_serial = None
        refreshed = False
        for _ in range(50):
            data = robot.subscribe(dcss)
            s = data["outputs"][0]["frame_serial"]
            if s != 0 and last_serial is not None and s != last_serial:
                refreshed = True
                break
            last_serial = s
            time.sleep(0.02)
        if not refreshed:
            raise SystemExit("UDP frame_serial 未刷新，终止")

        # 3. 双臂清错并核验
        robot.clear_set()
        robot.clear_error("A")
        robot.clear_error("B")
        robot.send_cmd()
        time.sleep(0.8)

        data = robot.subscribe(dcss)
        for i, (arm, name) in enumerate([("A", "A 臂"), ("B", "B 臂")]):
            st = data["states"][i]
            if st["err_code"] != 0 or st["cur_state"] == 100:
                robot.get_servo_error_code(arm, lang="CN")
                raise SystemExit(f"{name} 清错后仍有错误: state={st['cur_state']}, err={st['err_code']}")

        # 4. 极低速切位置模式并经安全过渡点移动到轨迹起点
        robot.clear_set()
        robot.set_vel_acc(arm="A", velRatio=args.approach_vel_acc, AccRatio=args.approach_vel_acc)
        robot.set_vel_acc(arm="B", velRatio=args.approach_vel_acc, AccRatio=args.approach_vel_acc)
        robot.send_cmd()
        time.sleep(0.2)

        robot.clear_set()
        robot.set_state(arm="A", state=1)
        robot.set_state(arm="B", state=1)
        robot.send_cmd()
        enabled = True
        time.sleep(1.0)

        data = robot.subscribe(dcss)
        for i, name in enumerate(["A 臂", "B 臂"]):
            st = data["states"][i]
            if st["cur_state"] != 1 or st["err_code"] != 0:
                raise SystemExit(f"{name} 进入位置模式失败: state={st['cur_state']}, err={st['err_code']}")

        print(f"2. 极低速 ({args.approach_vel_acc}%) 安全过渡至轨迹起点...")
        move_and_wait(robot, dcss, SAFE_MID_A, SAFE_MID_B, "安全过渡点")
        move_and_wait(robot, dcss, qL_stream[0].tolist(), qR_stream[0].tolist(), "长轨迹起点")
        time.sleep(0.5)

        # 5. 切至跟踪速度上限并开始 50 Hz 同步流式跟踪
        robot.clear_set()
        robot.set_vel_acc(arm="A", velRatio=args.stream_vel_acc, AccRatio=args.stream_vel_acc)
        robot.set_vel_acc(arm="B", velRatio=args.stream_vel_acc, AccRatio=args.stream_vel_acc)
        robot.send_cmd()
        time.sleep(0.2)

        print(f"3. 开始完整长轨迹双臂实机跟踪（共 {len(qL_stream)} 步, 约 {dur_s:.1f}s, 限速 {args.max_joint_vel:.0f}°/s）...")
        dt = 1.0 / args.stream_hz
        t_start = time.perf_counter()
        log_rows = []
        aborted = False

        for k in range(len(qL_stream)):
            cmd_a = qL_stream[k].tolist()
            cmd_b = qR_stream[k].tolist()

            robot.clear_set()
            robot.set_joint_cmd_pose(arm="A", joints=cmd_a)
            robot.set_joint_cmd_pose(arm="B", joints=cmd_b)
            robot.send_cmd()

            data = robot.subscribe(dcss)
            st_a, st_b = data["states"][0], data["states"][1]
            fb_a = [float(x) for x in data["outputs"][0]["fb_joint_pos"]]
            fb_b = [float(x) for x in data["outputs"][1]["fb_joint_pos"]]

            err_a = [abs(c - f) for c, f in zip(cmd_a, fb_a)]
            err_b = [abs(c - f) for c, f in zip(cmd_b, fb_b)]
            elapsed = time.perf_counter() - t_start
            log_rows.append([round(elapsed, 4)] + cmd_a + fb_a + cmd_b + fb_b)

            if st_a["cur_state"] == 100 or st_a["err_code"] != 0 or st_b["cur_state"] == 100 or st_b["err_code"] != 0:
                print(
                    f"[紧急中止 @ step {k}/{len(qL_stream)}, t={elapsed:.2f}s] "
                    f"A(state={st_a['cur_state']}, err={st_a['err_code']}) "
                    f"B(state={st_b['cur_state']}, err={st_b['err_code']})"
                )
                robot.get_servo_error_code("A", lang="CN")
                robot.get_servo_error_code("B", lang="CN")
                aborted = True
                break

            if max(err_a) > args.max_err or max(err_b) > args.max_err:
                print(
                    f"[跟踪超差中止 @ step {k}/{len(qL_stream)}, t={elapsed:.2f}s] "
                    f"max_err A={max(err_a):.2f}°, B={max(err_b):.2f}°"
                )
                aborted = True
                break

            if (k + 1) % 500 == 0 or k == len(qL_stream) - 1:
                pct = 100.0 * (k + 1) / len(qL_stream)
                print(
                    f"   [{elapsed:5.1f}s] {pct:5.1f}% ({k+1}/{len(qL_stream)}) | "
                    f"实时误差 max A={max(err_a):.2f}°, B={max(err_b):.2f}°"
                )

            target_t = t_start + (k + 1) * dt
            sleep_t = target_t - time.perf_counter()
            if sleep_t > 0:
                time.sleep(sleep_t)

        time.sleep(0.5)
        data = robot.subscribe(dcss)
        final_a = [round(float(x), 3) for x in data["outputs"][0]["fb_joint_pos"]]
        final_b = [round(float(x), 3) for x in data["outputs"][1]["fb_joint_pos"]]

        save_and_summarize_log(log_path, log_rows, len(qL_stream), aborted, final_a, final_b, "4. 完整长轨迹实机跟踪统计")
    finally:
        if enabled:
            robot.clear_set()
            robot.set_state(arm="A", state=0)
            robot.set_state(arm="B", state=0)
            robot.send_cmd()
            time.sleep(0.5)
            print("双臂已下使能 (state=0)")
        robot.release_robot()
        print("已释放连接")


if __name__ == "__main__":
    main()
