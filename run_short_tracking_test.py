#!/usr/bin/env python3
"""
双臂短片段轨迹跟踪验证脚本（天机 Marvin Pro CCS-696 4.0）。

功能流程:
- 读取双手位姿 CSV 前 3.0 秒（300 帧 @ 100 Hz）
- 以机械臂当前实测关节角（或 --dry-run 模式下的默认参考姿态）作为锚点，进行相对位姿重定向 + 离线全帧 IK 校验
- 降速至 0.15x（约 21 秒实际播放，带起止平滑加减速），以 50 Hz 位置跟随模式双臂同步执行
- 实时监控状态/错误码/跟踪偏差，异常立即停机下使能，并保存跟踪误差日志
"""
import argparse
import math
import os
import time

import numpy as np

from common import (
    PROJECT_ROOT,
    Q_INIT_A,
    Q_INIT_B,
    R_MAP_A,
    R_MAP_B,
    import_marvin_kine,
    import_marvin_robot,
    load_pose_csv,
    resolve_cfg_path,
    resolve_default_csv_path,
    resolve_default_robot_ip,
    resolve_sdk_root,
    save_and_summarize_log,
)

SEG_DURATION_S = 3.0      # 截取原始轨迹前 3.0 秒（300 帧 @ 100 Hz）
SPEED_SCALE = 0.15        # 0.15x 慢速播放（实际约 21 秒）
STREAM_HZ = 50.0          # 50 Hz 下发节拍（20 ms）
RAMP_S = 1.0              # 起止各 1.0 秒平滑加减速
VEL_ACC_RATIO = 15        # 控制器速度/加速度百分比限制（15% ≈ 27°/s）
MAX_TRACK_ERR_DEG = 15.0  # 实时跟踪超差保护阈值（度）


def solve_offline_ik(
    arm_idx: int,
    q_start: list,
    gpos: np.ndarray,
    R_list: list,
    R_map: np.ndarray,
    sdk_root: str,
    cfg_path: str,
) -> np.ndarray:
    Marvin_Kine, FX_InvKineSolvePara = import_marvin_kine(sdk_root)
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"找不到运动学配置文件: {cfg_path}")

    kk = Marvin_Kine()
    kk.log_switch(0)
    cfg = kk.load_config(arm_type=arm_idx, config_path=cfg_path)
    kk.initial_kine(cfg["TYPE"][arm_idx], cfg["DH"][arm_idx], cfg["PNVA"][arm_idx], cfg["BD"][arm_idx])

    T0 = np.array(kk.fk(q_start), dtype=float)
    dp_arm = (R_map @ (gpos - gpos[0]).T).T
    R0 = R_list[0]

    ref = list(q_start)
    qs = []
    for k in range(len(gpos)):
        dR_arm = R_map @ (R_list[k] @ R0.T) @ R_map.T
        Tk = np.eye(4)
        Tk[:3, :3] = dR_arm @ T0[:3, :3]
        Tk[:3, 3] = T0[:3, 3] + dp_arm[k]

        sp = FX_InvKineSolvePara()
        sp.set_input_ik_target_tcp(Tk.flatten().tolist())
        sp.set_input_ik_ref_joint(ref)
        sp.set_input_ik_zsp_type(0)
        res = kk.ik(sp)
        if not (res and not sp.m_Output_IsOutRange and not sp.m_Output_IsJntExd and not any(sp.m_Output_IsDeg)):
            raise RuntimeError(
                f"Arm {arm_idx} 离线 IK 失败 @ step {k}: outRange={sp.m_Output_IsOutRange}, "
                f"jntExd={sp.m_Output_IsJntExd}, deg={list(sp.m_Output_IsDeg)}, tags={list(sp.m_Output_JntExdTags)}"
            )
        q = list(sp.get_output_ret_joint())
        if max(abs(a - b) for a, b in zip(q, ref)) > 3.0:
            raise RuntimeError(f"Arm {arm_idx} 离线 IK 在 step {k} 出现关节跳变 (>3°)")
        ref = q
        qs.append(q)
    return np.array(qs, dtype=float)


def build_smooth_stream(qs_100hz: np.ndarray, speed_scale: float, stream_hz: float, ramp_s: float) -> np.ndarray:
    """将 100 Hz 关节序列重采样为 50 Hz，并在起止加平滑梯形-余弦速度包络。"""
    n_orig = len(qs_100hz)
    t_orig = np.arange(n_orig) * 0.01  # 原始时间轴 (s)
    total_orig_t = t_orig[-1]

    # 恒速段速度 = speed_scale，起止余弦斜坡各占 ramp_s（平均速度 speed_scale/2）
    # 总面积 = speed_scale * (T_total - ramp_s) = total_orig_t => T_total = total_orig_t / speed_scale + ramp_s
    T_total = total_orig_t / speed_scale + ramp_s
    n_steps = int(round(T_total * stream_hz)) + 1
    t_real = np.linspace(0.0, T_total, n_steps)

    v = np.full_like(t_real, speed_scale)
    mask_in = t_real < ramp_s
    v[mask_in] = speed_scale * 0.5 * (1.0 - np.cos(math.pi * t_real[mask_in] / ramp_s))
    mask_out = t_real > (T_total - ramp_s)
    v[mask_out] = speed_scale * 0.5 * (1.0 - np.cos(math.pi * (T_total - t_real[mask_out]) / ramp_s))

    s = np.zeros_like(t_real)
    s[1:] = np.cumsum(0.5 * (v[:-1] + v[1:]) * np.diff(t_real))
    if s[-1] > 0:
        s = s * (total_orig_t / s[-1])

    out = np.zeros((n_steps, 7), dtype=float)
    for j in range(7):
        out[:, j] = np.interp(s, t_orig, qs_100hz[:, j])
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Marvin Pro 双臂短片段轨迹跟踪验证脚本")
    parser.add_argument("--ip", default=None, help="机械臂控制器 IP（默认读 MARVIN_ROBOT_IP 或 6.6.7.190）")
    parser.add_argument("--csv", default=None, help="输入双手位姿 CSV 路径")
    parser.add_argument("--log", default=os.path.join(PROJECT_ROOT, "tracking_test_log.csv"), help="跟踪日志输出路径")
    parser.add_argument("--sdk-root", default=None, help="TJ_FX_ROBOT_CONTRL_SDK 根目录")
    parser.add_argument("--cfg", default=None, help="机型运动学配置文件路径 (.MvKDCfg)")
    parser.add_argument("--duration", type=float, default=SEG_DURATION_S, help="截取原始轨迹时长 (s，默认 3.0)")
    parser.add_argument("--speed-scale", type=float, default=SPEED_SCALE, help="慢速播放倍率 (默认 0.15)")
    parser.add_argument("--stream-hz", type=float, default=STREAM_HZ, help="下发频率 (Hz，默认 50.0)")
    parser.add_argument("--ramp-s", type=float, default=RAMP_S, help="起止平滑加减速时长 (s，默认 1.0)")
    parser.add_argument("--vel-acc", type=int, default=VEL_ACC_RATIO, help="控制器速度/加速度百分比限制 (默认 15)")
    parser.add_argument("--max-err", type=float, default=MAX_TRACK_ERR_DEG, help="实时跟踪超差保护阈值 (度，默认 15.0)")
    parser.add_argument("--dry-run", action="store_true", help="仅做离线 IK 与速度限幅预检，不连接实机")
    return parser.parse_args()


def main():
    args = parse_args()
    sdk_root = resolve_sdk_root(args.sdk_root)
    cfg_path = resolve_cfg_path(sdk_root, args.cfg)
    robot_ip = args.ip or resolve_default_robot_ip()
    csv_path = os.path.abspath(os.path.expanduser(args.csv)) if args.csv else resolve_default_csv_path()
    log_path = os.path.abspath(os.path.expanduser(args.log))

    n_frames = int(round(args.duration * 100))
    print(f"1. 加载 CSV 前 {args.duration:.1f}s ({n_frames} 帧 @ 100 Hz): {csv_path}")
    _, seg = load_pose_csv(csv_path, n_frames=n_frames)

    if args.dry_run:
        print("2. [--dry-run] 使用默认参考姿态执行离线 IK 与速度限幅校验（不连接实机）...")
        qa_100 = solve_offline_ik(0, Q_INIT_A, seg["left"][0], seg["left"][1], R_MAP_A, sdk_root, cfg_path)
        qb_100 = solve_offline_ik(1, Q_INIT_B, seg["right"][0], seg["right"][1], R_MAP_B, sdk_root, cfg_path)
        qa_stream = build_smooth_stream(qa_100, args.speed_scale, args.stream_hz, args.ramp_s)
        qb_stream = build_smooth_stream(qb_100, args.speed_scale, args.stream_hz, args.ramp_s)
        max_va = np.max(np.abs(np.diff(qa_stream, axis=0))) * args.stream_hz
        max_vb = np.max(np.abs(np.diff(qb_stream, axis=0))) * args.stream_hz
        print(
            f"   [--dry-run] 离线校验 100% 通过！共 {len(qa_stream)} 步 ({len(qa_stream)/args.stream_hz:.1f}s @ {args.stream_hz:.0f}Hz)\n"
            f"   峰值关节速度: A={max_va:.2f}°/s, B={max_vb:.2f}°/s"
        )
        if max_va > 25.0 or max_vb > 25.0:
            raise SystemExit("规划峰值关节速度过高 (>25°/s)，出于安全中止执行")
        return

    Marvin_Robot, DCSS = import_marvin_robot(sdk_root)
    robot = Marvin_Robot()
    dcss = DCSS()
    if not robot.connect(robot_ip):
        raise SystemExit(f"连接 {robot_ip} 失败")

    enabled = False
    try:
        # 2. 验证 UDP 数据刷新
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

        # 3. 清错并读取当前实际起始姿态
        robot.clear_set()
        robot.clear_error("A")
        robot.clear_error("B")
        robot.send_cmd()
        time.sleep(0.5)

        data = robot.subscribe(dcss)
        for i, (arm, name) in enumerate([("A", "A 臂"), ("B", "B 臂")]):
            st = data["states"][i]
            if st["err_code"] != 0 or st["cur_state"] == 100:
                robot.get_servo_error_code(arm, lang="CN")
                raise SystemExit(f"{name} 清错后仍有错误: state={st['cur_state']}, err={st['err_code']}")

        q0_a = [float(x) for x in data["outputs"][0]["fb_joint_pos"]]
        q0_b = [float(x) for x in data["outputs"][1]["fb_joint_pos"]]
        print(f"2. 当前起始姿态:\n   A={np.round(q0_a, 3).tolist()}\n   B={np.round(q0_b, 3).tolist()}")

        # 4. 离线全帧 IK + 速度限幅校验（上使能前完成）
        print("3. 离线逆解与限位校验中...")
        qa_100 = solve_offline_ik(0, q0_a, seg["left"][0], seg["left"][1], R_MAP_A, sdk_root, cfg_path)
        qb_100 = solve_offline_ik(1, q0_b, seg["right"][0], seg["right"][1], R_MAP_B, sdk_root, cfg_path)

        qa_stream = build_smooth_stream(qa_100, args.speed_scale, args.stream_hz, args.ramp_s)
        qb_stream = build_smooth_stream(qb_100, args.speed_scale, args.stream_hz, args.ramp_s)

        max_va = np.max(np.abs(np.diff(qa_stream, axis=0))) * args.stream_hz
        max_vb = np.max(np.abs(np.diff(qb_stream, axis=0))) * args.stream_hz
        print(
            f"   离线校验 100% 通过！流式轨迹共 {len(qa_stream)} 步 ({len(qa_stream)/args.stream_hz:.1f}s @ {args.stream_hz:.0f}Hz)"
            f"\n   峰值关节速度: A={max_va:.2f}°/s, B={max_vb:.2f}°/s"
        )
        if max_va > 25.0 or max_vb > 25.0:
            raise SystemExit("规划峰值关节速度过高 (>25°/s)，出于安全中止执行")

        # 5. 设置速度/加速度并切位置模式
        robot.clear_set()
        robot.set_vel_acc(arm="A", velRatio=args.vel_acc, AccRatio=args.vel_acc)
        robot.set_vel_acc(arm="B", velRatio=args.vel_acc, AccRatio=args.vel_acc)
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

        # 6. 50 Hz 同步下发并记录跟踪日志
        print(f"4. 开始双臂轨迹跟踪验证（{len(qa_stream)/args.stream_hz:.1f}s，vel/acc={args.vel_acc}%）...")
        dt = 1.0 / args.stream_hz
        t_start = time.perf_counter()
        log_rows = []
        aborted = False

        for k in range(len(qa_stream)):
            cmd_a = qa_stream[k].tolist()
            cmd_b = qb_stream[k].tolist()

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
                    f"[紧急中止 @ step {k}, t={elapsed:.2f}s] "
                    f"A(state={st_a['cur_state']}, err={st_a['err_code']}) "
                    f"B(state={st_b['cur_state']}, err={st_b['err_code']})"
                )
                robot.get_servo_error_code("A", lang="CN")
                robot.get_servo_error_code("B", lang="CN")
                aborted = True
                break

            if max(err_a) > args.max_err or max(err_b) > args.max_err:
                print(
                    f"[跟踪超差中止 @ step {k}, t={elapsed:.2f}s] "
                    f"max_err A={max(err_a):.2f}°, B={max(err_b):.2f}°"
                )
                aborted = True
                break

            if (k + 1) % 150 == 0 or k == len(qa_stream) - 1:
                print(
                    f"   [{elapsed:5.1f}s] step {k+1:4d}/{len(qa_stream)} | "
                    f"跟踪误差 max A={max(err_a):.2f}°, B={max(err_b):.2f}°"
                )

            target_t = t_start + (k + 1) * dt
            sleep_t = target_t - time.perf_counter()
            if sleep_t > 0:
                time.sleep(sleep_t)

        # 7. 等待末端稳定并统计跟踪精度
        time.sleep(0.5)
        data = robot.subscribe(dcss)
        final_a = [round(float(x), 3) for x in data["outputs"][0]["fb_joint_pos"]]
        final_b = [round(float(x), 3) for x in data["outputs"][1]["fb_joint_pos"]]

        save_and_summarize_log(log_path, log_rows, len(qa_stream), aborted, final_a, final_b, "5. 跟踪结果统计")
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
