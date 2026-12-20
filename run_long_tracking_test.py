#!/usr/bin/env python3
"""
天机 Marvin Pro (696) 完整 36.35s 双臂长轨迹实机跟踪测试脚本

安全流程:
1. 连接 6.6.7.190 -> 验证 UDP frame_serial 刷新 -> 双臂清错并核验
2. 加载已在 MuJoCo 通过全 3636 帧零碰撞 & IK 校验的关节轨迹 long_traj_verified.npz
3. 先以极低速 (vel=5%, acc=5%) 经安全过渡点平滑移动到轨迹起点 q_start，确认到位
4. 对 3636 帧 100 Hz 轨迹做自适应限速平滑重采样（峰值关节速度严格 <= 15.0°/s，50 Hz 流式下发，带起止平滑加减速）
5. 切 vel/acc=15% 同步流式跟踪，实时监控状态/错误码/跟踪超差(>15°)，异常立即中止
6. 结束或任何异常路径均在 finally 中对双臂下使能 (state=0) 并调用 release_robot()
"""
import csv
import math
import os
import sys
import time
import numpy as np

SDK_ROOT = "/home/yf/yangfan/504/TJ_FX_ROBOT_CONTRL_SDK"
sys.path.insert(0, SDK_ROOT)
from SDK_PYTHON.fx_robot import Marvin_Robot, DCSS

ROBOT_IP = "6.6.7.190"
NPZ_PATH = "/home/yf/yangfan/504/test_tracking/long_traj_verified.npz"
LOG_PATH = "/home/yf/yangfan/504/test_tracking/long_tracking_test_log.csv"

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


def build_adaptive_stream(qL_100: np.ndarray, qR_100: np.ndarray):
    """对 100 Hz 双臂关节轨迹做平滑限速重采样 -> 50 Hz 流式轨迹，保证所有 14 轴速度 <= MAX_JOINT_VEL_DPS"""
    n = len(qL_100)
    dqL = np.max(np.abs(np.diff(qL_100, axis=0)), axis=1)
    dqR = np.max(np.abs(np.diff(qR_100, axis=0)), axis=1)
    dq = np.maximum(dqL, dqR)  # 每 100Hz 步的最大单轴位移 (deg)

    # 每步所需的最小物理时间 (s)
    dts_raw = np.maximum(0.01 / MAX_SPEED_SCALE, dq / MAX_JOINT_VEL_DPS)
    # 用滑动窗口平滑 dt 曲线（消除加速度突变），窗口 25 帧 (0.25s 原始时间)
    win = 25
    kernel = np.ones(win) / win
    dts_smooth = np.convolve(np.pad(dts_raw, (win // 2, win // 2), mode="edge"), kernel, mode="valid")
    # 保证平滑后不突破限速
    dts = np.maximum(dts_raw, dts_smooth)

    t_nonlin = np.zeros(n, dtype=float)
    t_nonlin[1:] = np.cumsum(dts)
    T_core = t_nonlin[-1]

    # 叠加起止余弦斜坡（使起止速度严格从 0 起步并平滑归 0）
    T_total = T_core + RAMP_S
    n_steps = int(round(T_total * STREAM_HZ)) + 1
    t_real = np.linspace(0.0, T_total, n_steps)

    v = np.ones_like(t_real)
    mask_in = t_real < RAMP_S
    v[mask_in] = 0.5 * (1.0 - np.cos(math.pi * t_real[mask_in] / RAMP_S))
    mask_out = t_real > (T_total - RAMP_S)
    v[mask_out] = 0.5 * (1.0 - np.cos(math.pi * (T_total - t_real[mask_out]) / RAMP_S))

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


def move_and_wait(robot: Marvin_Robot, dcss: DCSS, target_a: list, target_b: list, label: str, timeout_s: float = 45.0):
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
        if ea < 0.2 and eb < 0.2 and data["outputs"][0]["low_speed_flag"] == b"\x01" and data["outputs"][1]["low_speed_flag"] == b"\x01":
            print(f"   ✓ 已到位 {label}（用时 {time.time()-t0:.1f}s）")
            return
    raise RuntimeError(f"移动至 {label} 超时 ({timeout_s}s)")


def main():
    if not os.path.exists(NPZ_PATH):
        raise SystemExit(f"找不到已校验轨迹文件: {NPZ_PATH}")

    cached = np.load(NPZ_PATH)
    qL_100 = cached["qL_deg"]
    qR_100 = cached["qR_deg"]
    col_cnt = int(cached["collision_count"])
    if col_cnt != 0:
        raise SystemExit(f"轨迹存在仿真碰撞 ({col_cnt})，拒绝上机")

    print(f"1. 加载已校验轨迹 ({len(qL_100)} 帧, 仿真碰撞={col_cnt}) 并生成 50 Hz 限速平滑轨迹...")
    qL_stream, qR_stream = build_adaptive_stream(qL_100, qR_100)
    max_vL = np.max(np.abs(np.diff(qL_stream, axis=0))) * STREAM_HZ
    max_vR = np.max(np.abs(np.diff(qR_stream, axis=0))) * STREAM_HZ
    dur_s = len(qL_stream) / STREAM_HZ
    print(f"   流式轨迹共 {len(qL_stream)} 步 ({dur_s:.1f}s @ {STREAM_HZ:.0f}Hz)")
    print(f"   实测峰值关节速度: A={max_vL:.2f}°/s, B={max_vR:.2f}°/s")
    if max_vL > 20.0 or max_vR > 20.0:
        raise SystemExit(f"流式峰值速度超限 (>20°/s)，中止")

    robot = Marvin_Robot()
    dcss = DCSS()
    if not robot.connect(ROBOT_IP):
        raise SystemExit(f"连接 {ROBOT_IP} 失败")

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

        # 4. 极低速 (5%) 切位置模式并经安全过渡点移动到轨迹起点
        robot.clear_set()
        robot.set_vel_acc(arm="A", velRatio=APPROACH_VEL_ACC, AccRatio=APPROACH_VEL_ACC)
        robot.set_vel_acc(arm="B", velRatio=APPROACH_VEL_ACC, AccRatio=APPROACH_VEL_ACC)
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

        print(f"2. 极低速 ({APPROACH_VEL_ACC}%) 安全过渡至轨迹起点...")
        move_and_wait(robot, dcss, SAFE_MID_A, SAFE_MID_B, "安全过渡点")
        move_and_wait(robot, dcss, qL_stream[0].tolist(), qR_stream[0].tolist(), "长轨迹起点")
        time.sleep(0.5)

        # 5. 切至 15% 速度上限并开始 50 Hz 同步流式跟踪
        robot.clear_set()
        robot.set_vel_acc(arm="A", velRatio=STREAM_VEL_ACC, AccRatio=STREAM_VEL_ACC)
        robot.set_vel_acc(arm="B", velRatio=STREAM_VEL_ACC, AccRatio=STREAM_VEL_ACC)
        robot.send_cmd()
        time.sleep(0.2)

        print(f"3. 开始完整长轨迹双臂实机跟踪（共 {len(qL_stream)} 步, 约 {dur_s:.1f}s, 限速 {MAX_JOINT_VEL_DPS:.0f}°/s）...")
        dt = 1.0 / STREAM_HZ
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

            if max(err_a) > MAX_TRACK_ERR_DEG or max(err_b) > MAX_TRACK_ERR_DEG:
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

        with open(LOG_PATH, "w", newline="") as f:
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
        print("4. 完整长轨迹实机跟踪统计:")
        print(f"   状态: {'中途异常中止' if aborted else '完整执行完成'} ({len(log_rows)}/{len(qL_stream)} 步)")
        print(f"   A 臂关节跟踪: RMSE={np.sqrt(np.mean(ea**2)):.3f}°, MAX={np.max(np.abs(ea)):.3f}°")
        print(f"   B 臂关节跟踪: RMSE={np.sqrt(np.mean(eb**2)):.3f}°, MAX={np.max(np.abs(eb)):.3f}°")
        print(f"   最终位置 A={final_a}")
        print(f"   最终位置 B={final_b}")
        print(f"   完整日志已保存至: {LOG_PATH}")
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
